"""Whole-corpus controls. No topic vocabulary, centroids or prescribed number of groups."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from ..model import assign, calibrate, nearest
from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .grouping import SEEDS, graph_labels, labels_summary, signature, stability


def automatic_kmeans(x, seed):
    """Compare a growing sequence up to sqrt(n), stopping after two non-improvements."""
    n = len(x)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(n, min(n, 2500), replace=False))
    best, model, tried = 0.0, None, []
    k, stale = 2, 0
    while k <= math.isqrt(n) and stale < 2:
        estimator = MiniBatchKMeans(
            n_clusters=k,
            random_state=seed,
            n_init=3,
            batch_size=min(n, 4096),
            max_iter=100,
        ).fit(x)
        y = estimator.labels_[sample]
        score = (
            float(silhouette_score(x[sample], y, metric="cosine"))
            if 1 < len(set(y)) < len(sample)
            else -1.0
        )
        tried.append({"k": k, "score": score})
        if score > best:
            best, model, stale = score, estimator, 0
        else:
            stale += 1
        k *= 2
    if model is None:
        return np.full(n, -1), {"scores": tried}
    distances = nearest(x, model.cluster_centers_)
    limit = calibrate(distances, 0.95) if np.any(distances[1] > 0) else 0
    return assign(distances, limit), {
        "scores": tried,
        "threshold": limit,
        "k": len(model.cluster_centers_),
    }


def neighbors_exact(x, k, device):
    """Exact block dot products over unit vectors, without an n-by-n array."""
    import torch

    a = torch.from_numpy(np.array(x, order="C", dtype=np.float32, copy=True)).to(device)
    n = len(x)
    block = min(1024, max(1, (160 * 1024**2) // (4 * n)))
    parts = []
    distances = []
    for i in range(0, n, block):
        scores = a[i : i + block] @ a.T
        b = torch.arange(len(scores), device=device)
        scores[b, b + i] = -torch.inf
        values, ids = scores.topk(k)
        parts.append(ids.cpu().numpy().astype(np.int32))
        distances.append(np.clip(1 - values.cpu().numpy(), 0, 2))
        del scores
    return np.vstack(parts), np.vstack(distances), block


def graph(x, k, device):
    n = len(x)
    neighbors, _, block = neighbors_exact(x, k, device)
    edges = csr_matrix(
        (np.ones(n * k, dtype=np.uint8), neighbors.ravel(), np.arange(0, n * k + 1, k)),
        shape=(n, n),
    )
    return edges, block


def indices(n):
    yield np.arange(n), 42
    for seed in SEEDS:
        yield (
            np.sort(np.random.default_rng(seed).choice(n, int(n * 0.8), replace=False)),
            seed,
        )


def fit_whole(method, x, seed):
    if method == "kmeans":
        return automatic_kmeans(x, seed)
    if method == "louvain":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        start = perf_counter()
        edges, block = graph(x, min(20, len(x) - 1), device)
        seconds = perf_counter() - start
        size = max(2, math.ceil(len(x) ** 0.4))
        return graph_labels(edges, size, seed), {
            "device": device,
            "neighborsSeconds": seconds,
            "block": block,
            "mutualEdges": int(edges.minimum(edges.T).nnz // 2),
            "size": size,
            "neighbors": min(20, len(x) - 1),
            "resolution": 1,
        }
    raise ValueError("Invalid method")


def run(c, method):
    out = c.out / "whole" / method
    out.mkdir(exist_ok=True, parents=True)
    spec = {
        "study": fingerprint(c.meta),
        "method": method,
        "version": 1,
        "seeds": list(SEEDS),
        "fraction": 0.8,
    }
    weights = np.stack(
        [
            np.bincount(c.rows.loc[c.rows[m], "idx"], minlength=len(c.texts))
            for m in ["all", "exact", "mirror"]
        ],
        axis=1,
    )
    results, details = [], []
    for j, (ids, seed) in enumerate(indices(len(c.texts))):
        dest = out / f"sample-{j}.json"
        file = dest.with_suffix(".npy")
        if dest.exists():
            data = load_json(dest)
            y = np.load(file, allow_pickle=False)
            check(data["config"] == spec and data["partition"] == signature(y))
        else:
            start = perf_counter()
            y, info = fit_whole(method, c.x[ids], seed)
            data = {
                "config": spec,
                "stats": labels_summary(y, weights[ids]),
                "time": perf_counter() - start,
                "info": info,
                "partition": signature(y),
                "seed": seed,
            }
            np.save(file, y, allow_pickle=False)
            save_json(dest, data)
        details.append(data)
        print(
            method,
            j,
            data["stats"]["groups"],
            data["stats"]["coverage"],
            round(data["time"], 2),
            flush=True,
        )
        if j:
            results.append((ids, y))
    stats = stability(results)
    save_json(out / "summary.json", {"runs": details, "stability": stats})
    print("ARI, jointly assigned", stats["ari"], stats["joint"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        c = Corpus(Path("../map-work/private/next").resolve())
        for method in sys.argv[1:] or ["kmeans", "louvain"]:
            run(c, method)
