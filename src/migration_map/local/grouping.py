"""Question experiments on development only. No human answers are loaded here."""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from ..contract import MODES
from ..model import assign, calibrate, nearest
from ..storage import load_json, save_json
from ..vectors import fingerprint
from .contributions import table
from .corpus import SEED, Corpus, check
from .private import masked, verify
from .review import audit_parts

SEEDS = (42, 73, 101, 173)


def signature(y):
    """Fingerprint a partition independently of label permutations, retaining noise."""
    renumber = {}
    return fingerprint(
        [renumber.setdefault(int(k), len(renumber)) if k >= 0 else -1 for k in y]
    )


def labels_summary(y, weights):
    assigned = y >= 0
    sizes = Counter(map(int, y[assigned]))
    return {
        "groups": len(sizes),
        "texts": int(assigned.sum()),
        "rejected": int((~assigned).sum()),
        "coverage": float(assigned.mean()),
        "largest": max(sizes.values(), default=0) / max(1, int(assigned.sum())),
        "messages": {
            mode: {
                "coverage": float(w[assigned].sum() / w.sum()),
                "residual": int(w[~assigned].sum()),
            }
            for mode, w in zip(MODES, weights.T, strict=True)
        },
    }


def agreement(a, b):
    joint = (a >= 0) & (b >= 0)
    valid = min(len(np.unique(y[joint])) for y in [a, b]) >= 2
    return {
        "joint": float(joint.mean()),
        "ari": float(adjusted_rand_score(a[joint], b[joint])) if valid else None,
    }


def stability(replicas):
    results = []
    for (ia, ya), (ib, yb) in itertools.combinations(replicas, 2):
        _, a, b = np.intersect1d(ia, ib, return_indices=True)
        results.append(agreement(ya[a], yb[b]))
    valid = [r["ari"] for r in results if r["ari"] is not None]
    return {
        "joint": float(np.median([r["joint"] for r in results])),
        "valid": len(valid),
        "degenerate": len(results) - len(valid),
        "ari": float(np.median(valid)) if valid else None,
        "details": results,
    }


def graph_labels(edges, size, seed, resolution=1.0):
    graph = nx.from_scipy_sparse_array(edges.minimum(edges.T))
    groups = nx.community.louvain_communities(
        graph, weight=None, resolution=resolution, seed=seed
    )
    y = np.full(edges.shape[0], -1, dtype=np.int32)
    for i, group in enumerate(g for g in groups if len(g) >= size):
        y[list(group)] = i
    return y


def describe(docs, y, *, compare=False, min_df=5):
    """Binary lift * sqrt(df) used by MVP, plus class TF-IDF on identical groups."""
    terms = CountVectorizer(
        token_pattern=r"\b[а-яё]{4,}\b", ngram_range=(1, 2), min_df=min_df, max_df=0.65
    )
    x = terms.fit_transform(docs)
    binary = x.sign()
    freq = np.asarray(binary.sum(axis=0)).ravel()
    vocab = terms.get_feature_names_out()
    groups = [int(k) for k in np.unique(y) if k >= 0]
    result = {}
    if compare and groups:
        from bertopic.vectorizers import ClassTfidfTransformer
        from scipy.sparse import csr_matrix

        counter = csr_matrix(
            np.stack([np.asarray(x[y == k].sum(axis=0)).ravel() for k in groups])
        )
        used = np.asarray(counter.sum(axis=0)).ravel() > 0
        ctf = (
            ClassTfidfTransformer().fit_transform(counter[:, used])
            if used.any()
            else None
        )
    for n, k in enumerate(groups):
        count = np.asarray(binary[y == k].sum(axis=0)).ravel()
        lift = (count + 1) / ((freq + 1) * (y == k).sum() / len(y))

        def top(scores, count=count):
            ranked = np.argsort(-scores)
            return [str(vocab[j]) for j in ranked if count[j] >= 2 and scores[j] > 0][
                :6
            ]

        words = top(np.log(lift) * np.sqrt(count))
        result[str(k)] = {"words": words}
        if compare:
            score = np.zeros(len(vocab))
            if ctf is not None:
                score[used] = ctf.getrow(n).toarray().ravel()
            alt = top(score)
            result[str(k)].update(ctfidf=alt, overlap=len(set(words) & set(alt)))
    return result


def variants(extended=False):
    if extended:
        return [
            {
                "method": "bertopic",
                "reduction": kind,
                "dim": 5,
                "size": 15,
                "samples": 5,
                "select": "eom",
            }
            for kind in ["pca", "umap"]
        ]
    return (
        [{"method": "kmeans", "k": 8, "quantile": q} for q in (None, 0.95, 0.90)]
        + [
            {"method": "hdbscan", "dim": d, "size": s, "samples": m, "select": sel}
            for d, s, m, sel in itertools.product(
                (0, 32), (15, 40), (5, 12), ("eom", "leaf")
            )
        ]
        + [
            {"method": "louvain", "neighbors": k, "resolution": r, "size": s}
            for k, r, s in [
                (10, 1, 15),
                (20, 1, 15),
                (20, 0.7, 15),
                (20, 1.4, 15),
                (20, 1, 30),
            ]
        ]
    )


def fit(x, seed, cfg, docs=None):
    info = {}
    name = cfg["method"]
    start = perf_counter()
    if name == "kmeans":
        centers = (
            KMeans(n_clusters=cfg["k"], random_state=seed, n_init=3)
            .fit(x)
            .cluster_centers_
        )
        measured = nearest(x, centers)
        limit = calibrate(measured, cfg["quantile"]) if cfg["quantile"] else None
        y = measured[0] if limit is None else assign(measured, limit)
        info["threshold"] = limit
    elif name == "louvain":
        nn = NearestNeighbors(
            n_neighbors=cfg["neighbors"], metric="cosine", algorithm="brute"
        ).fit(x)
        edges = nn.kneighbors_graph(mode="connectivity")
        info.update(
            neighborsSeconds=perf_counter() - start,
            mutualEdges=int(edges.minimum(edges.T).nnz // 2),
        )
        y = graph_labels(edges, cfg["size"], seed, cfg["resolution"])
    else:
        cluster = HDBSCAN(
            min_cluster_size=cfg["size"],
            min_samples=cfg["samples"],
            metric="euclidean",
            algorithm="brute",
            cluster_selection_method=cfg["select"],
            n_jobs=1,
        )
        if cfg["dim"]:
            reducer = PCA(
                n_components=cfg["dim"], svd_solver="randomized", random_state=seed
            )
        if name == "bertopic":
            from bertopic import BERTopic

            if cfg["reduction"] == "umap":
                from umap import UMAP

                reducer = UMAP(
                    n_components=cfg["dim"],
                    metric="cosine",
                    min_dist=0,
                    n_neighbors=15,
                    random_state=seed,
                    n_jobs=1,
                )
            model = BERTopic(
                language="multilingual",
                umap_model=reducer,
                hdbscan_model=cluster,
                verbose=False,
                vectorizer_model=CountVectorizer(token_pattern=r"\b[а-яё]{4,}\b"),
            )
            y = np.asarray(model.fit_transform(docs, embeddings=np.asarray(x))[0])
        else:
            reduced = reducer.fit_transform(x) if cfg["dim"] else x
            y = cluster.fit_predict(reduced)
    info["seconds"] = perf_counter() - start
    return y, info


def pilot(c, extended=False, pca_only=False):
    plan = load_json(c.out / "review/plan.json")
    audit_parts(plan)
    check(
        plan["config"]["source"] == fingerprint(c.meta), "Different development corpus"
    )
    ids = c.ids[np.isin(c.ids, plan["development"]["ids"])]
    weights = c.weights[np.searchsorted(c.ids, ids)]
    check(not np.isin(ids, plan["control"]["ids"]).any())
    x = c.x[ids]
    allowed = verify(c)
    docs = [masked(c.texts[i], allowed, 2000) for i in ids]
    folder = c.out / "experiments"
    folder.mkdir(exist_ok=True)
    preview_labels = None
    for cfg in variants(extended):
        if pca_only and cfg.get("reduction") != "pca":
            continue
        spec = {
            "config": cfg,
            "source": fingerprint(plan),
            "seeds": list(SEEDS),
            "fraction": 0.8,
            "version": 1,
        }
        run = fingerprint(spec)[:14]
        path = folder / f"{run}.json"
        if path.exists():
            cached = load_json(path)
            y = np.load(path.with_suffix(".npy"), allow_pickle=False)
            check(
                cached["spec"] == spec
                and y.shape == (len(ids),)
                and cached["partition"] == signature(y),
                "Invalid cached partition",
            )
            if cfg.get("quantile") == 0.95:
                preview_labels = y
            continue
        y, info = fit(x, SEED, cfg, docs)
        replicas = []
        for seed in SEEDS:
            idx = np.sort(
                np.random.default_rng(seed).choice(
                    len(x), int(0.8 * len(x)), replace=False
                )
            )
            labels, _ = fit(x[idx], seed, cfg, [docs[i] for i in idx])
            replicas.append((idx, labels))
        scores = stability(replicas)
        summary = labels_summary(y, weights)
        eligible = (
            summary["coverage"] >= 0.9
            and summary["largest"] < 0.5
            and scores["valid"] == 6
            and all(m["coverage"] >= 0.9 for m in summary["messages"].values())
        )
        data = {
            "spec": spec,
            "stats": summary,
            "stability": scores,
            "eligible": eligible,
            "timing": info,
            "partition": signature(y),
        }
        if extended:
            data["terms"] = describe(docs, y, compare=True)
        np.save(folder / f"{run}.npy", y, allow_pickle=False)
        save_json(path, data)
        if cfg.get("quantile") == 0.95:
            preview_labels = y
        print(
            cfg,
            summary["groups"],
            round(summary["coverage"], 3),
            scores["ari"],
            eligible,
            flush=True,
        )
    if not extended:
        check(preview_labels is not None)
        if (c.out / "questions.json").exists():
            verify_preview(c, ids, preview_labels)
        else:
            preview(c, ids, x, docs, weights)
            verify_preview(c, ids, preview_labels)


def verify_preview(c, ids, expected):
    """Reuse the fitted preview only when the inputs, predictions and totals agree."""
    data = load_json(c.out / "questions.json")
    check(data["study"] == fingerprint(c.meta) and data["development"] == len(ids))
    with np.load(c.out / "questions.npz", allow_pickle=False) as arrays:
        labels, distances, centers = (
            arrays[k] for k in ("labels", "distances", "centers")
        )
    check(centers.shape == (8, c.x.shape[1]))
    check(labels.shape == distances.shape == (len(c.texts),))
    check(np.array_equal(labels[ids], expected))
    measured = nearest(c.x[c.ids], centers)
    limit = calibrate(nearest(c.x[ids], centers), 0.95)
    check(np.isclose(data["threshold"], limit, rtol=1e-6))
    check(np.allclose(distances[c.ids], measured[1], rtol=1e-6))
    check(np.array_equal(labels[c.ids], assign(measured, data["threshold"])))
    check(
        data["version"] == signature(labels[c.ids])
        and data["slices"] == table(c, labels)
    )


def preview(c, ids, x, docs, weights):
    centers = KMeans(n_clusters=8, random_state=SEED, n_init=3).fit(x).cluster_centers_
    measured = nearest(x, centers)
    limit = calibrate(measured, 0.95)
    y = assign(measured, limit)
    comparisons = {}
    for mode, w in zip(MODES, weights.T, strict=True):
        changed = (
            KMeans(n_clusters=8, random_state=SEED, n_init=3)
            .fit(x, sample_weight=w)
            .cluster_centers_
        )
        comparisons[mode] = agreement(y, assign(nearest(x, changed), limit))
    labels = np.full(len(c.texts), -1, dtype=np.int32)
    d = nearest(c.x[c.ids], centers)
    labels[c.ids] = assign(d, limit)
    check(np.array_equal(labels[ids], y))
    distances = np.full(len(c.texts), np.nan, dtype=np.float32)
    distances[c.ids] = d[1]
    result = {
        "threshold": limit,
        "development": len(x),
        "residual": int((labels[c.ids] < 0).sum()),
        "terms": describe(docs, y),
        "repeatSensitivity": comparisons,
        "slices": table(c, labels),
        "study": fingerprint(c.meta),
        "version": signature(labels[c.ids]),
    }
    np.savez(
        c.out / "questions.npz", labels=labels, distances=distances, centers=centers
    )
    save_json(c.out / "questions.json", result)
    for mode, data in result["slices"].items():
        print(
            mode,
            data["topic"],
            data["pp"],
            "flips",
            sum(r["flip"] for r in data["rows"]),
        )


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=2):
        pilot(
            Corpus(Path("../map-work/private/next").resolve()),
            "--bertopic" in sys.argv,
            "--pca-only" in sys.argv,
        )
