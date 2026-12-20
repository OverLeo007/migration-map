"""Version-to-version lineage, with recalculated series for every compared month."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .trees import make_nodes
from .update import lineage, same_slices


def compare_versions(c, method):
    src = c.out / "updates" / method
    dest = c.out / "whole" / method
    old = np.load(src / "labels.npy", allow_pickle=False)
    if method in ("pca", "umap"):
        new = np.load(dest / "run-0.npz", allow_pickle=False)["leaf"]
    else:
        new = np.load(dest / "sample-0.npy", allow_pickle=False)
    old_info = load_json(src / "summary.json")
    edges = lineage(old, new, c.x)
    clusters = np.unique(new[new >= 0]).tolist()
    old_classes = np.unique(old[old >= 0]).tolist()
    prior = "base-" + old_info["version"][:8]
    version = "rebuild-" + fingerprint([method, new.tolist(), fingerprint(c.meta)])[:8]
    fresh = {str(k): f"{version}-g{k}" for k in clusters}
    for edge in edges:
        if edge["stable"] is not None:
            fresh[str(edge["new"])] = f"{prior}-g{edge['old']}"
    check(len(set(fresh.values())) == len(clusters))
    nodes = make_nodes(clusters, [], {})
    recalculated = same_slices(c, new, new, nodes)
    original = load_json(src / "slices.json")
    check(
        [(r["month"], r["platform"], r["mode"], r["total"]) for r in original]
        == [(r["month"], r["platform"], r["mode"], r["total"]) for r in recalculated]
    )
    info = {
        "old": prior,
        "new": version,
        "newIds": fresh,
        "edges": edges,
        "minimumOverlap": 0.2,
        "minimumCosine": 0.7,
        "split": len({e["old"] for e in edges if e["split"]}),
        "merge": len({e["new"] for e in edges if e["merge"]}),
        "matched": sum(e["stable"] is not None for e in edges),
        "removed": len(set(old_classes) - {e["old"] for e in edges}),
        "added": len(set(clusters) - {e["new"] for e in edges}),
        "slices": recalculated,
    }
    save_json(src / "lineage.json", info)
    print(
        method,
        len(original),
        len(recalculated),
        {k: info[k] for k in ["split", "merge", "matched", "removed", "added"]},
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        c = Corpus(Path("../map-work/private/next").resolve())
        for method in sys.argv[1:] or ["kmeans", "louvain", "pca"]:
            compare_versions(c, method)
