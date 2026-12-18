"""Train two candidates on one sample, freeze the choice, then measure test once."""

from __future__ import annotations

import csv
import io
import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from .annotation import pair_predictions, prepare_pairs
from .model import (
    Transform,
    assign,
    calibrate,
    features,
    fit_centers,
    load_model,
    nearest,
    save_model,
    statistics,
)
from .sample import split_rows
from .storage import atomic, load_json, require_local, save_json
from .vectors import fingerprint, text_key

METHODS = ("tfidf", "minilm")


class Monitor:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.base = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.measure, daemon=True)
        self.started = time.perf_counter()
        self.thread.start()

    def measure(self):
        while not self.stop.wait(0.04):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def finish(self, engine):
        self.stop.set()
        self.thread.join()
        gpu = 0
        if (
            engine.spec["method"] == "minilm"
            and engine.device == "cuda"
            and engine._encoder is not None
        ):
            gpu = engine._encoder.torch.cuda.max_memory_allocated()
        return {
            "total_seconds": time.perf_counter() - self.started,
            "peak_rss_bytes": self.peak,
            "baseline_rss_bytes": self.base,
            "peak_gpu_bytes": gpu,
        }


def result_dir(root: Path, sample: dict) -> Path:
    return require_local(root) / "experiments" / sample["sample_id"]


def _texts(root, sample, split):
    return [r["normalized"] for r in split_rows(root, sample, split)]


def _verify_config(root, sample, config):
    plan = load_json(root / "samples" / sample["sample_id"] / "experiment_config.json")
    if (
        fingerprint(plan) != sample["sample_id"]
        or plan["parameters"] != config
        or not sample["complete"]
    ):
        raise ValueError("Restore the sampled configuration first")
    if config["annotation"]["independent_labels"]:
        raise ValueError("This protocol is for an unlabelled sample only")


def compare(root, models, sample, config, pilot, method, device="cuda"):
    """Run each method in a fresh process for comparable RSS figures."""
    _verify_config(root, sample, config)
    if method not in METHODS or pilot["sample_id"] != sample["sample_id"]:
        raise ValueError("Check method and pilot")
    dest = result_dir(root, sample)
    folder = dest / method
    path = folder / "validation.json"
    if path.exists():
        return load_json(path)
    if (dest / "selection.json").exists():
        raise ValueError("Selection already frozen")
    prepare_pairs(root, sample, config)
    train = _texts(root, sample, "train")
    validation = _texts(root, sample, "validation")
    if not set(train).isdisjoint(validation):
        raise ValueError("Train and validation overlap")
    cfg = config["method"]
    cleaning = sample["parts"][0]["cleaning"]
    measurement = Monitor()
    start = time.perf_counter()
    spec = features(method, config, cleaning, folder, train, pilot)
    engine = Transform(root, models, folder, spec, device)
    x_train, train_cache = engine.vectors(train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    x_val, validation_cache = engine.vectors(validation)
    transform_seconds = time.perf_counter() - start
    experiment = {
        "method": method,
        "sample_id": sample["sample_id"],
        "train_cache": train_cache,
        "validation_cache": validation_cache,
        "train_transform_seconds": train_seconds,
        "validation_transform_seconds": transform_seconds,
        "features": spec,
        "results": [],
    }
    for k in cfg["candidates"]:
        labels = []
        runs = []
        for seed in (config["random_state"], config["stability_seed"]):
            progress = folder / f"fit-{k}-{seed}.json"
            if progress.exists():
                run = load_json(progress)
                data, centers = load_model(folder, run["model"])
                if (
                    data["features"] != spec
                    or data["fit_sample"] != sample["sample_id"]
                ):
                    raise ValueError("Incompatible checkpoint")
                y = assign(nearest(x_val, centers), data["limit"])
            else:
                start = time.perf_counter()
                centers, details = fit_centers(x_train, k, seed, cfg)
                training = time.perf_counter() - start
                start = time.perf_counter()
                distances = nearest(x_val, centers)
                threshold = calibrate(distances, cfg["quantile"])
                y = assign(distances, threshold)
                elapsed = time.perf_counter() - start
                record = save_model(
                    folder, spec, centers, threshold, seed, sample["sample_id"]
                )
                data, reloaded = load_model(folder, record)
                if not np.array_equal(
                    y, assign(nearest(x_val, reloaded), data["limit"])
                ):
                    raise ValueError("Assignments changed after reload")
                run = {
                    "seed": seed,
                    "k": k,
                    "limit": threshold,
                    "model": record,
                    "fit_seconds": training,
                    "predict_seconds": elapsed,
                    "zero_validation": int((~distances[2]).sum()),
                    **details,
                }
                save_json(progress, run)
            labels.append(y)
            runs.append(run)
        scores = statistics(*labels)
        experiment["results"].append(
            {
                "k": k,
                "runs": runs,
                **scores,
                "cost_seconds": train_seconds
                + transform_seconds
                + runs[0]["fit_seconds"]
                + runs[0]["predict_seconds"],
            }
        )
    experiment.update(measurement.finish(engine))
    save_json(path, experiment)
    return experiment


def choose(benchmarks, config):
    candidates = config["method"]["candidates"]
    table = {
        method: {row["k"]: row for row in benchmarks[method]["results"]}
        for method in METHODS
    }
    if any(set(table[m]) != set(candidates) for m in METHODS):
        raise ValueError("Both methods must use the same candidates")
    mean = {
        str(k): sum(table[m][k]["score"] for m in METHODS) / len(METHODS)
        for k in candidates
    }
    selected_k = min(candidates, key=lambda k: (-mean[str(k)], k))
    selected = {m: table[m][selected_k] for m in METHODS}
    method = min(
        METHODS, key=lambda m: (-selected[m]["score"], selected[m]["cost_seconds"])
    )
    return {
        "k": selected_k,
        "method": method,
        "mean_scores": mean,
        "selected": selected,
    }


def select(root, sample, config):
    _verify_config(root, sample, config)
    dest = result_dir(root, sample)
    path = dest / "selection.json"
    if path.exists():
        return load_json(path)
    measured = {m: load_json(dest / m / "validation.json") for m in METHODS}
    for name, item in measured.items():
        if item["method"] != name or item["sample_id"] != sample["sample_id"]:
            raise ValueError("Invalid benchmark")
    result = {
        **choose(measured, config),
        "sample_id": sample["sample_id"],
        "rules": config["method"],
        "labelled": False,
        "benchmarks": {m: fingerprint(measured[m]) for m in METHODS},
    }
    save_json(path, result)
    return result


def evaluate_once(root, models, sample, config, device="cuda"):
    _verify_config(root, sample, config)
    folder = result_dir(root, sample)
    selection = load_json(folder / "selection.json")
    experiment_id = fingerprint(selection)
    path = folder / "test.json"
    if path.exists():
        result = load_json(path)
        if result["selection_id"] != experiment_id:
            raise ValueError("Test is already closed for this sample")
        return result
    lock = folder / "evaluation-started.json"
    if lock.exists() and load_json(lock)["selection_id"] != experiment_id:
        raise ValueError("Cannot change a frozen evaluation")
    for m in METHODS:
        if (
            fingerprint(load_json(folder / m / "validation.json"))
            != selection["benchmarks"][m]
        ):
            raise ValueError("Validation results changed")
    save_json(lock, {"selection_id": experiment_id})
    pairs = load_json(root / "samples" / sample["sample_id"] / "review" / "pairs.json")
    result = {
        "selection_id": experiment_id,
        "methods": {},
        "sample_id": sample["sample_id"],
        "pair_id": pairs["pair_id"],
    }
    test = _texts(root, sample, "test")
    for method in METHODS:
        directory = folder / method
        checkpoint = directory / "test-checkpoint.json"
        if checkpoint.exists():
            current = load_json(checkpoint)
            if current["selection_id"] != experiment_id:
                raise ValueError("Stale test checkpoint")
            result["methods"][method] = current
            continue
        runs = selection["selected"][method]["runs"]
        primary, center = load_model(directory, runs[0]["model"])
        alternative, repeated = load_model(directory, runs[1]["model"])
        if (
            primary["features"] != alternative["features"]
            or primary["fit_sample"] != sample["sample_id"]
        ):
            raise ValueError("Models disagree")
        engine = Transform(root, models, directory, primary["features"], device)
        start = time.perf_counter()
        matrix, usage = engine.vectors(test)
        transform_seconds = time.perf_counter() - start
        start = time.perf_counter()
        measured = nearest(matrix, center)
        y = assign(measured, primary["limit"])
        predict_seconds = time.perf_counter() - start
        y_alt = assign(nearest(matrix, repeated), alternative["limit"])
        summary = {
            "selection_id": experiment_id,
            **statistics(y, y_alt),
            "cache": usage,
            "zero_test": int((~measured[2]).sum()),
            "transform_seconds": transform_seconds,
            "predict_seconds": predict_seconds,
            "matching_pairs": pair_predictions(pairs, "test", test, y),
        }
        save_json(
            directory / "predictions.json",
            {
                "model": primary["model_id"],
                "assignments": {
                    text_key(t): int(a) for t, a in zip(test, y, strict=True)
                },
            },
        )
        save_json(checkpoint, summary)
        result["methods"][method] = summary
    save_json(path, result)
    return result


def report_table(root, sample):
    dest = result_dir(root, sample)
    selected = load_json(dest / "selection.json")
    test = load_json(dest / "test.json")
    buf = io.StringIO(newline="")
    cols = [
        "method",
        "k",
        "split",
        "rows",
        "assigned",
        "rejected",
        "coverage",
        "refusal",
        "joint",
        "ari",
        "score",
        "limit",
        "train_transform_s",
        "fit_s",
        "transform_s",
        "predict_s",
        "peak_rss_bytes",
        "peak_gpu_bytes",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for method in METHODS:
        costs = load_json(dest / method / "validation.json")
        for data in costs["results"]:
            fit = data["runs"][0]
            rows = [
                (
                    "validation",
                    data,
                    costs["validation_transform_seconds"],
                    fit["predict_seconds"],
                )
            ]
            if data["k"] == selected["k"]:
                t = test["methods"][method]
                rows.append(("test", t, t["transform_seconds"], t["predict_seconds"]))
            for split, row, elapsed, pred in rows:
                writer.writerow(
                    dict(
                        method=method,
                        k=data["k"],
                        split=split,
                        limit=fit["limit"],
                        **{k: row[k] for k in cols[3:11]},
                        train_transform_s=costs["train_transform_seconds"],
                        fit_s=fit["fit_seconds"],
                        transform_s=elapsed,
                        predict_s=pred,
                        peak_rss_bytes=costs["peak_rss_bytes"],
                        peak_gpu_bytes=costs["peak_gpu_bytes"],
                    )
                )
    atomic(dest / "methods.csv", buf.getvalue().encode("utf-8-sig"))
