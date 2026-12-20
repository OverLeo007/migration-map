"""Density leaves, branch reproducibility and two navigations over the very same leaves."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .grouping import SEEDS, describe, labels_summary, signature, stability
from .private import masked, verify
from .trees import (
    branches_agglomerative,
    branches_density,
    export,
    make_nodes,
    reproducibility,
)
from .whole import indices, neighbors_exact


def project(x, method, seed):
    if method == "pca":
        return PCA(
            n_components=5, svd_solver="randomized", random_state=seed
        ).fit_transform(x)
    import torch
    from umap import UMAP

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, distance, _ = neighbors_exact(x, 14, device)
    knn = (
        np.column_stack((np.arange(len(x), dtype=np.int32), ids)),
        np.column_stack((np.zeros(len(x), dtype=np.float32), distance)),
        None,
    )

    return UMAP(
        n_components=5,
        n_neighbors=15,
        min_dist=0,
        metric="cosine",
        random_state=seed,
        n_jobs=1,
        low_memory=True,
        precomputed_knn=knn,
        init="random",
        n_epochs=100,
    ).fit_transform(x)


def density(x, seed, method):
    from hdbscan import HDBSCAN

    size = max(5, math.ceil(len(x) ** 0.4))
    reduced = project(x, method, seed)
    summary = {}
    labels = {}
    for select in ("leaf", "eom"):
        model = HDBSCAN(
            min_cluster_size=size,
            min_samples=5,
            cluster_selection_method=select,
            metric="euclidean",
            core_dist_n_jobs=1,
            algorithm="boruvka_kdtree",
        ).fit(reduced)
        labels[select] = model.labels_.astype(np.int32)
        if select == "leaf":
            frame = model.condensed_tree_.to_pandas()
            summary["density"] = branches_density(frame, model.labels_)
            summary["average"] = branches_agglomerative(x, model.labels_)
    return labels, {
        name: [sorted(g) for g in sorted(groups, key=lambda g: (len(g), sorted(g)))]
        for name, groups in summary.items()
    }


def run(c, method):
    folder = c.out / "whole" / method
    folder.mkdir(exist_ok=True, parents=True)
    spec = {
        "data": fingerprint(c.meta),
        "method": method,
        "dim": 5,
        "minimum": "ceil(n**0.4)",
        "samples": 5,
        "metric": "euclidean",
        "seeds": list(SEEDS),
        "version": 1,
    }
    if method == "umap":
        spec["projection"] = {
            "metric": "cosine",
            "neighbors": 15,
            "epochs": 100,
            "init": "random",
            "min_dist": 0,
            "knn": "exact",
        }
    weights = np.stack(
        [
            np.bincount(c.rows.loc[c.rows[m], "idx"], minlength=len(c.texts))
            for m in ["all", "exact", "mirror"]
        ],
        axis=1,
    )
    trials = []
    for j, (ids, seed) in enumerate(indices(len(c.texts))):
        dest = folder / f"run-{j}.json"
        file = dest.with_suffix(".npz")
        if dest.exists():
            data = load_json(dest)
            check(data["config"] == spec)
            with np.load(file, allow_pickle=False) as store:
                labels = {k: store[k] for k in ("leaf", "eom")}
            check(all(signature(y) == data["signatures"][k] for k, y in labels.items()))
        else:
            start = perf_counter()
            labels, branches = density(c.x[ids], seed, method)
            data = {
                "config": spec,
                "seed": seed,
                "branches": branches,
                "seconds": perf_counter() - start,
                "stats": {
                    k: labels_summary(y, weights[ids]) for k, y in labels.items()
                },
                "signatures": {k: signature(y) for k, y in labels.items()},
            }
            np.savez(file, **labels)
            save_json(dest, data)
        trials.append((ids, labels, data))
        print(
            method,
            j,
            {
                k: (v["groups"], round(v["coverage"], 3))
                for k, v in data["stats"].items()
            },
            "branches",
            *[len(b) for b in data["branches"].values()],
            "s",
            round(data["seconds"], 2),
            flush=True,
        )
    _, full, first = trials[0]
    scores = {
        name: stability([(ids, p[name]) for ids, p, _ in trials[1:]]) for name in full
    }
    keep = {}
    branch_scores = {}
    for kind, groups in first["branches"].items():
        matches = [
            reproducibility(
                full["leaf"][ids], groups, y["leaf"], data["branches"][kind]
            )
            for ids, y, data in trials[1:]
        ]
        medians = np.median(matches, axis=0)
        keep[kind] = [g for g, v in zip(groups, medians) if v >= 0.5]
        branch_scores[kind] = {
            "groups": len(groups),
            "kept": len(keep[kind]),
            "medians": medians.tolist(),
            "median": float(np.median(medians)) if groups else None,
        }
    summary = {
        "spec": spec,
        "stability": scores,
        "branches": branch_scores,
        "retain": keep,
    }
    save_json(folder / "summary.json", summary)
    print(
        "branch medians", {k: s["median"] for k, s in branch_scores.items()}, flush=True
    )
    return full["leaf"], keep


def trees(c, y, keep, method, compare=False):
    allowed = verify(c)
    groups = np.unique(y[y >= 0]).tolist()
    docs = [masked(t, allowed, 600) for t in c.texts]
    words = describe(docs, y, compare=compare, min_df=20) if groups else {}
    save_json(c.out / "whole" / method / "words.json", words)
    source = fingerprint(
        [c.meta["source"]["pin"], load_json(c.out / "questions.json")["version"]]
    )
    output = []
    for kind, title in [
        ("flat", "Плоский список"),
        ("density", "Ветви HDBSCAN"),
        ("average", "Объединение центров"),
    ]:
        nodes = make_nodes(groups, [frozenset(g) for g in keep.get(kind, [])], words)
        result = export(c, y, nodes, title, source)
        if all(r["version"] != result["version"] for r in output):
            output.append(result)
    save_json(c.out / "whole" / method / "trees.json", output)
    return output


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        c = Corpus(Path("../map-work/private/next").resolve())
        method = "umap" if "--umap" in sys.argv else "pca"
        y, keep = run(c, method)
        results = trees(c, y, keep, method, compare=method == "umap")
        if "--use" in sys.argv:
            np.save(c.out / "tree-labels.npy", y, allow_pickle=False)
            save_json(c.out / "trees.json", results)
