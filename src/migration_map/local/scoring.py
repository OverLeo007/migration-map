"""Independent scoring after delivery of labels. Never read the holdout while selecting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ..bundle import digest
from ..model import assign, calibrate, nearest
from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import SEED, Corpus, check
from .grouping import labels_summary, signature, variants
from .review import PRIMARY, audit_parts, metrics, validated
from .update import fit_rule, predict

SIMPLE = ("kmeans", "hdbscan", "louvain", "bertopic")
MARGIN = 0.02


def macro(report):
    check(
        all(0 < report[k]["positive"] < report[k]["n"] for k in PRIMARY),
        "Both classes required per stratum",
    )
    return sum(report[k]["f1"] for k in PRIMARY) / len(PRIMARY)


def choose(records, baseline):
    candidates = [
        r for r in records if r["eligible"] and r["macro"] > baseline + MARGIN + 1e-12
    ]
    if not candidates:
        return None
    best = max(r["macro"] for r in candidates)
    return min(
        (r for r in candidates if best - r["macro"] <= MARGIN + 1e-12),
        key=lambda r: (SIMPLE.index(r["config"]["method"]), -r["macro"], r["run"]),
    )


def masks(c, plan):
    check(
        plan["config"]["source"] == fingerprint(c.meta)
        and plan["config"]["protocol"] == digest(Path("docs/local_review.md")),
        "Corpus or evaluation protocol changed",
    )
    dev = np.isin(c.ids, plan["development"]["ids"])
    control = np.isin(c.ids, plan["control"]["ids"])
    check((dev ^ control).all())
    return dev, control


def prepare_scores(c):
    folder = c.out / "review"
    stamp = folder / "selection.json"
    check(not stamp.exists(), "Selection already frozen")
    plan = load_json(folder / "plan.json")
    audit_parts(plan)
    dev, control = masks(c, plan)
    ids = c.ids[dev]
    answers = validated(folder, "development")
    pairs = plan["development"]["pairs"]
    labels = np.full(len(c.texts), -1)
    labels[ids] = 0
    baseline = metrics(pairs, answers, labels)
    records = []
    configs = variants() + variants(True)
    for path in sorted((c.out / "experiments").glob("*.json")):
        data = load_json(path)
        spec = data["spec"]
        check(spec["source"] == fingerprint(plan))
        config = spec["config"]
        check(config in configs)
        configs.remove(config)
        y = np.load(path.with_suffix(".npy"), allow_pickle=False)
        check(len(y) == len(ids) and signature(y) == data["partition"])
        labels[ids] = y
        report = metrics(pairs, answers, labels)
        records.append(
            {
                "metrics": report,
                "macro": macro(report),
                "config": config,
                "eligible": data["eligible"],
                "run": path.stem,
                "partition": signature(y),
            }
        )
    check(not configs, "Incomplete experiment grid")
    selected = choose(records, macro(baseline))
    labels[ids] = 0
    # Freeze all predictions before the reviewer releases a single control answer.
    if selected:
        path = c.out / "experiments" / (selected["run"] + ".npy")
        y = np.load(path, allow_pickle=False)
        cfg = selected["config"]
        labels[ids] = y
        if cfg["method"] == "kmeans":
            centers = (
                KMeans(n_clusters=cfg["k"], random_state=SEED, n_init=3)
                .fit(c.x[ids])
                .cluster_centers_
            )
            train = nearest(c.x[ids], centers)
            distances = nearest(c.x[c.ids[control]], centers)
            if cfg["quantile"] is None:
                check(np.array_equal(y, train[0]), "Changed training assignments")
                labels[c.ids[control]] = distances[0]
            else:
                threshold = calibrate(train, cfg["quantile"])
                check(
                    np.array_equal(y, assign(train, threshold)),
                    "Changed training assignments",
                )
                labels[c.ids[control]] = assign(distances, threshold)
        else:
            labels[c.ids[control]] = predict(c.x[c.ids[control]], fit_rule(c.x[ids], y))
    else:
        labels[c.ids[control]] = 0
    path = folder / "locked.npy"
    np.save(path, labels, allow_pickle=False)
    save_json(
        stamp,
        {
            "data": fingerprint(plan),
            "records": records,
            "baseline": baseline,
            "selection": selected,
            "predicted": digest(path),
            "review": digest(folder / "development-filled.csv"),
            "rule": "development only, fixed assignment for new texts",
        },
    )
    return selected


def final_scores(c):
    folder = c.out / "review"
    stamp = folder / "selection.json"
    check(stamp.exists(), "Development selection required before control")
    check(not (folder / "final.json").exists(), "Already evaluated")
    plan = load_json(folder / "plan.json")
    decision = load_json(stamp)
    check(
        decision["data"] == fingerprint(plan) and decision["selection"] is not None,
        "No method frozen",
    )
    check(
        digest(folder / "development-filled.csv") == decision["review"]
        and digest(folder / "locked.npy") == decision["predicted"]
    )
    predictions = np.load(folder / "locked.npy", allow_pickle=False)
    _, control = masks(c, plan)
    summary = labels_summary(predictions[c.ids[control]], c.weights[control])
    answers = validated(folder, "control")
    pairs = plan["control"]["pairs"]
    report = metrics(pairs, answers, predictions)
    base = np.full(len(predictions), -1)
    base[c.ids] = 0
    baseline = metrics(pairs, answers, base)
    passed = (
        summary["coverage"] >= 0.9
        and summary["largest"] < 0.5
        and min(v["coverage"] for v in summary["messages"].values()) >= 0.9
        and macro(report) > macro(baseline) + MARGIN + 1e-12
    )
    save_json(
        folder / "final.json",
        {
            "decision": digest(stamp),
            "passed": passed,
            "metrics": report,
            "baseline": baseline,
            "coverage": summary,
        },
    )
    return passed


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        corpus = Corpus(Path("../map-work/private/next").resolve())
        if sys.argv[1:] == ["freeze", "--reviewer-confirmed-both-classes"]:
            print("Selected:", bool(prepare_scores(corpus)))
        elif sys.argv[1:] == ["final"]:
            print("Confirmed:", final_scores(corpus))
        else:
            raise SystemExit("freeze --reviewer-confirmed-both-classes | final")
