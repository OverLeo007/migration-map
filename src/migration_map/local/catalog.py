"""Supplement the three paired tree views with data-driven flat controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .grouping import describe
from .private import masked, verify
from .trees import export, make_nodes, validate_export


def catalog(c, with_umap=False):
    base = load_json(c.out / "trees.json")
    source = fingerprint(
        [c.meta["source"]["pin"], load_json(c.out / "questions.json")["version"]]
    )
    items = []
    cached = []
    allowed = verify(c)
    controls = [
        ("louvain", "Louvain · плоский список"),
        ("kmeans", "KMeans · плоский список"),
        ("pca", "PCA и HDBSCAN · EOM"),
    ]
    if with_umap:
        controls.append(("umap", "UMAP и HDBSCAN · EOM"))
    for method, title in controls:
        directory = c.out / "whole" / method
        if method in ("pca", "umap"):
            with np.load(directory / "run-0.npz", allow_pickle=False) as arrays:
                y = arrays["eom"]
        else:
            y = np.load(directory / "sample-0.npy", allow_pickle=False)
        dest = directory / "flat.json"
        if dest.exists():
            tree = load_json(dest)
            validate_export(tree, c.atlas["series"])
            check(
                tree == export(c, y, tree["nodes"], title, source),
                "Changed flat partition",
            )
        else:
            if not cached:
                cached = [masked(t, allowed, 600) for t in c.texts]
            words = describe(cached, y, min_df=20)
            nodes = make_nodes(np.unique(y[y >= 0]).tolist(), [], words)
            tree = export(c, y, nodes, title, source)
            save_json(dest, tree)
        items.append(tree)
    if with_umap:
        variants = load_json(c.out / "whole/umap/trees.json")
        for t in variants:
            validate_export(t, c.atlas["series"])
            check(t["source"] == source)
            t["title"] = "UMAP · " + t["title"]
            items.append(t)
    check(len({t["version"] for t in base + items}) == len(base) + len(items))
    save_json(c.out / "extra-trees.json", items)
    print(
        "verified views",
        len(base + items),
        "nodes, slices",
        [(len(t["nodes"]), len(t["series"])) for t in base + items],
    )


if __name__ == "__main__":
    catalog(Corpus(Path("../map-work/private/next").resolve()), "--umap" in sys.argv)
