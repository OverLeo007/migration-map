"""Local-only orchestration. Use the same frozen transform for every occurrence."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .annotation import prepare_pairs
from .atlas import compose, store_map
from .encoder import pilot
from .experiment import compare, evaluate_once, report_table, result_dir, select
from .inference import predict, selected_model
from .ingest import import_config
from .model import Transform, assign, nearest
from .sample import sample, split_rows
from .storage import load_json, require_local, save_json
from .verify import partial_months, verify_map
from .warehouse import (
    balances,
    coverage,
    discover_pair,
    install_pair,
    open_warehouse,
    period_table,
)


def prepare(
    root: Path, inputs: dict, months: list[str], cutoff: str, *, freeze_pair=True
):
    """Call before training. Unknown deliveries are compared but cannot be promoted."""
    root = require_local(root)
    state = import_config(inputs, root)
    out = root / "audit"
    known = all(entry["config"]["delivery"] != "unknown" for entry in state["inputs"])
    pairfile = out / "pair.json"
    if not known:
        results = {}
        pair = load_json(pairfile) if pairfile.exists() else None
        for variant in ["independent", "snapshot"]:
            with open_warehouse(root, state, unknown=variant) as db:
                if not pairfile.exists() and variant == "independent":
                    pair = discover_pair(db)
                install_pair(db, pair)
                results[variant] = balances(db)
        save_json(out / ("unresolved-" + state["dataset_id"] + ".json"), results)
        raise ValueError(
            "Both alternatives saved. Resolve unknown deliveries before continuing."
        )
    with open_warehouse(root, state) as db:
        pair = (
            load_json(pairfile)
            if freeze_pair and pairfile.exists()
            else discover_pair(db)
        )
        install_pair(db, pair)
        folder = out / state["dataset_id"]
        save_json(folder / "coverage.json", coverage(db))
        save_json(folder / "balance-pre.json", balances(db, cutoff))
        save_json(folder / "balance-full.json", balances(db))
        save_json(folder / "partial.json", partial_months(db))
        save_json(folder / "pair.json", pair)
        weights = period_table(db, pair, months, root, state)
        save_json(folder / "period.json", weights)
    save_json(pairfile, pair)
    save_json(root / "input-state.json", state)
    return state


def prepare_sample(root, config, cutoff):
    state = load_json(root / "input-state.json")
    weights = load_json(root / "audit" / state["dataset_id"] / "period.json")
    if (
        not weights["complete"]
        or weights["config"]["dataset_id"] != state["dataset_id"]
    ):
        raise ValueError("Save the monthly multiplicities before drawing a sample")
    result = sample(root, state, config, cutoff)
    prepare_pairs(root, result, config)
    save_json(root / "sample.json", result)
    return result


def benchmark(root, models, config, stage, device, hashes):
    data = load_json(root / "sample.json")
    pilotfile = root / "pilot.json"
    if stage == "pilot":
        cfg = config["method"]["minilm"]
        texts = sorted({r["normalized"] for r in split_rows(root, data, "train")})
        examples = random.Random(config["random_state"]).sample(
            texts, min(2048, len(texts))
        )
        measurements = pilot(
            models / cfg["revision"], cfg, examples, load_json(hashes), device
        )
        save_json(pilotfile, {**measurements, "sample_id": data["sample_id"]})
    elif stage in ("tfidf", "minilm"):
        compare(root, models, data, config, load_json(pilotfile), stage, device)
    elif stage == "select":
        select(root, data, config)
    elif stage == "evaluate":
        evaluate_once(root, models, data, config, device)
        report_table(root, data)
    elif stage == "review":
        folder, model, centers = selected_model(root, data)
        texts = [r["normalized"] for r in split_rows(root, data, "train")]
        transform = Transform(root, models, folder, model["features"], device)
        matrix, _ = transform.vectors(texts)
        measured = nearest(matrix, centers)
        labels = assign(measured, model["limit"])
        cards = []
        for i in range(len(centers)):
            ix = np.flatnonzero(labels == i)
            order = ix[np.argsort(measured[1][ix])]
            examples = list(dict.fromkeys(texts[j] for j in order))
            cards.append(
                {
                    "cluster": i,
                    "rows": len(ix),
                    "near": examples[:10],
                    "border": examples[-5:],
                }
            )
        save_json(
            result_dir(root, data) / "review.json",
            {"model": model["model_id"], "clusters": cards},
        )
    else:
        raise ValueError("Unknown experiment stage")


def render(
    root,
    models,
    months,
    previous_months,
    labels,
    device="cuda",
    *,
    check_union=False,
    activate=True,
):
    """Regenerate covered months after an overlap. Combine only disjoint partitions."""
    root = require_local(root)
    if not months or set(months).intersection(previous_months):
        raise ValueError("Specify disjoint periods")
    state = load_json(root / "input-state.json")
    pair = load_json(root / "audit" / "pair.json")
    folder, model, centers = selected_model(root, load_json(root / "sample.json"))
    with open_warehouse(root, state) as db:
        partial = partial_months(db)
        periods = [
            period_table(db, pair, chunk, root, state)
            for chunk in (previous_months, months)
            if chunk
        ]
        union = (
            period_table(db, pair, previous_months + months, root, state)
            if check_union and previous_months
            else None
        )

    def compute(weights):
        plans = []
        usage = []
        for part in weights:
            matches, stats = predict(
                root,
                models,
                folder,
                model,
                centers,
                part,
                device=device,
                reuse=tuple(plans),
            )
            plans.append(matches)
            usage.append(stats)
        atlas, projection = compose(
            root,
            model,
            centers,
            labels,
            list(zip(weights, plans, strict=True)),
            partial,
        )
        verification = verify_map(root, state, pair, model, atlas, plans)
        return atlas, projection, verification, usage

    atlas, projection, evidence, usage = compute(periods)
    report = {
        "periods": [p["id"] for p in periods],
        "assignments": usage,
        "map": atlas["runId"],
    }
    if union:
        single, project, check, stats = compute([union])
        if (
            single != {**atlas, "runId": single["runId"]}
            or project != projection
            or check != {**evidence, "map_sha256": check["map_sha256"]}
        ):
            raise ValueError("Incremental and full results disagree")
        report.update(
            union=store_map(root, single, project, check),
            union_usage=stats,
            equivalent=True,
        )
    save_json(root / "audit" / ("render-" + atlas["runId"] + ".json"), report)
    return store_map(root, atlas, projection, evidence, activate=activate)
