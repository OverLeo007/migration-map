"""Run a new, declared delivery through the same encoder and grouping implementations."""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..bundle import digest
from ..contract import MODES, PLATFORMS
from ..encoder import MiniLM
from ..storage import load_json, require_local, save_json
from ..vectors import fingerprint
from .corpus import check
from .grouping import describe, labels_summary, stability
from .hierarchy import density
from .private import WORD, common, masked
from .transfer import Layout, combine, read_csv
from .trees import export, make_nodes
from .whole import fit_whole, indices

METHODS = ("kmeans", "louvain", "pca-leaf", "pca-eom", "umap-leaf", "umap-eom")


def example(out):
    """Invented CSV, written privately so real inputs can use exactly this code path."""
    series = [
        (
            "испечь",
            ["хлеб", "пирог", "кекс", "печенье", "булочки", "пряники"],
            ["в печи", "с мукой", "на закваске", "в духовке"],
        ),
        (
            "отремонтировать",
            ["велосипед", "цепь", "руль", "колесо", "насос", "седло"],
            ["в мастерской", "перед гонкой", "без инструмента", "в гараже"],
        ),
        (
            "посадить",
            ["сосну", "ель", "яблоню", "грушу", "вишню", "сливу"],
            ["в саду", "на даче", "после заморозков", "в питомнике"],
        ),
    ]
    rows = []
    for action, things, conditions in series:
        for intro, thing, condition in itertools.product(
            ["Как", "Когда лучше", "Кто поможет", "Можно ли"], things, conditions
        ):
            rows.append(f"{intro} {action} {thing} {condition}?")
    sources = []
    for i, layout in enumerate(
        [Layout(), Layout(time="date", body="text", author="user", group="chat")]
    ):
        path = out / f"example-{i}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    layout.time,
                    layout.author,
                    layout.group,
                    layout.body,
                    layout.message_id,
                ]
            )
            for j, text in enumerate(rows):
                writer.writerow(
                    [
                        "2025-11-01T04:30:00+07:00" if i else "2025-10-31T21:30:00Z",
                        f"person{j % 15}",
                        "training",
                        text,
                        str(j),
                    ]
                )
        sources.append(
            {
                "file": path.name,
                "layout": vars(layout),
                "scope": "training",
                "platform": "telegram",
                "kind": "snapshot",
            }
        )
    save_json(out / "example.json", sources)
    return out / "example.json"


def dataset(path):
    deliveries = []
    for entry in load_json(path):
        item = (path.parent / entry["file"]).resolve()
        source = entry["platform"]
        check(source in PLATFORMS)
        layout = Layout(**entry.get("layout", {}))
        batch = entry.get("batch", digest(item))
        deliveries.append(
            (batch, entry["kind"], read_csv(item, source, entry["scope"], layout))
        )
    data = combine(deliveries)
    texts = sorted({m.normalized for _, _, m in data})
    index = {t: i for i, t in enumerate(texts)}
    check(len(texts) >= 20, "Not enough distinct texts for this experiment")
    rows = []
    blocked = set()
    seen = set()
    overlap = defaultdict(set)
    for batch, num, m in data:
        blocked.update(WORD.findall(m.group.casefold()))
        first = m.event not in seen
        rows.append(
            (batch, num, m.platform, m.month, index[m.normalized], True, first, first)
        )
        seen.add(m.event)
        if m.platform == "telegram":
            overlap[(m.scope, m.moment, m.author, m.body)].add(m.group)
    frame = pd.DataFrame(
        rows,
        columns=[
            "batch",
            "row_id",
            "platform",
            "month",
            "idx",
            "all",
            "exact",
            "mirror",
        ],
    )
    # No mirror assumption for a new corpus. Report only anonymous overlap statistics.
    pairs = Counter(
        pair
        for items in overlap.values()
        for pair in itertools.combinations(sorted(items), 2)
    )
    diagnostics = {
        "records": len(rows),
        "texts": len(texts),
        "maxPairOverlap": max(pairs.values(), default=0),
        "assumedMirror": False,
        "months": sorted(frame.month.unique()),
    }
    return SimpleNamespace(rows=frame, texts=texts), blocked, diagnostics


def run(settings, root):
    data, blocked, report = dataset(settings)
    spec = load_json(root / "next/index.json")["features"]
    cfg = spec["settings"]
    experiment = {"version": 2, "methods": list(METHODS), "features": spec}
    identity = fingerprint(
        [data.texts, data.rows.values.tolist(), experiment, sorted(blocked)]
    )
    out = require_local(root / "next/independent" / identity[:16])
    if (out / "report.json").is_file():
        saved = load_json(out / "report.json")
        check(saved["identity"] == identity and saved["experiment"] == experiment)
        for name in METHODS:
            check(digest(out / (name + ".json")) == saved[name]["export"])
        return saved
    path = root.parent / "models" / cfg["revision"]
    x = MiniLM(path, cfg, spec["batch"], spec["files"], device="cpu").encode(data.texts)
    weights = np.stack(
        [
            np.bincount(data.rows.loc[data.rows[m], "idx"], minlength=len(x))
            for m in MODES
        ],
        axis=1,
    )
    frequency = Counter(w for t in data.texts for w in set(WORD.findall(t)))
    allowed = {
        w for w, n in frequency.items() if n >= 3 and w not in blocked and common(w)
    }
    docs = [masked(t, allowed) for t in data.texts]
    runs = {name: [] for name in METHODS}
    for i, (ids, seed) in enumerate(indices(len(x))):
        subset = x[ids]
        fits = {}
        parents = {}
        for method in ("kmeans", "louvain"):
            fits[method], _ = fit_whole(method, subset, seed)
        for reduction in ("pca", "umap"):
            labels, branches = density(subset, seed, reduction)
            for kind, y in labels.items():
                fits[f"{reduction}-{kind}"] = y
            parents[f"{reduction}-leaf"] = [frozenset(g) for g in branches["density"]]
        for method, classes in fits.items():
            if i:
                runs[method].append((ids, classes))
                continue
            groups = np.unique(classes[classes >= 0]).tolist()
            words = {}
            if groups and any(
                sum(1 for w in WORD.findall(s) if len(w) >= 4) > 0 for s in docs
            ):
                try:
                    words = describe(docs, classes, min_df=2)
                except ValueError:
                    words = {}
            nodes = make_nodes(groups, parents.get(method, []), words)
            result = export(data, classes, nodes, method, identity)
            destination = out / (method + ".json")
            save_json(destination, result)
            report[method] = labels_summary(classes, weights)
            report[method]["export"] = digest(destination)
    for name, v in runs.items():
        report[name]["stability"] = stability(v)
    report.update(identity=identity, encoder=cfg["revision"], experiment=experiment)
    save_json(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("settings", type=Path, nargs="?")
    args = parser.parse_args()
    root = Path("../map-work/private").resolve()
    fixture = require_local(root / "next/independent")
    with threadpool_limits(limits=2):
        report = run(args.settings or example(fixture), root)
    print(
        "new data records, texts, potential overlap",
        report["records"],
        report["texts"],
        report["maxPairOverlap"],
    )
    for method in METHODS:
        print(
            method,
            report[method]["groups"],
            report[method]["coverage"],
            report[method]["stability"]["joint"],
            report[method]["stability"]["valid"],
            report[method]["stability"]["ari"],
        )
