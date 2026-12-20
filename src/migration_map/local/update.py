"""Two separate operations: replay a frozen map, then probe for candidate novelty."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from ..contract import MODES
from ..inference import assignments, selected_model
from ..model import assign, nearest
from ..storage import load_json, save_json
from ..vectors import fingerprint, text_key
from .corpus import Corpus, check, check_slices
from .grouping import signature
from .trees import branches_agglomerative, make_nodes, order_nodes, rollup
from .whole import fit_whole


def fit_rule(x, labels):
    groups = np.unique(labels[labels >= 0])
    if not groups.size:
        return groups, np.empty((0, x.shape[1])), np.empty(0)
    centers = np.stack([x[labels == k].mean(axis=0, dtype=np.float64) for k in groups])
    limits = np.array(
        [
            np.quantile(np.linalg.norm(x[labels == k] - center, axis=1), 0.95)
            for k, center in zip(groups, centers)
        ]
    )
    return groups, centers, limits


def predict(x, rule):
    groups, centers, limits = rule
    if not len(groups):
        return np.full(len(x), -1)
    labels, dist, ok = nearest(x, centers)
    return np.where(ok & (dist <= limits[labels]), groups[labels], -1)


def apply_fixed(x, ids, anchors, rule):
    result = anchors[ids].copy()
    new = result == -2
    if new.any():
        result[new] = predict(x[ids[new]], rule)
    return result


def same_slices(c, step, full, nodes):
    order = order_nodes(nodes, np.unique(step[step >= 0]).tolist())
    result = []
    for (platform, month), rows in c.rows.groupby(["platform", "month"]):
        for mode in MODES:
            ids = rows[rows[mode]].idx
            incremental = Counter(map(int, step[ids]))
            values, n = np.unique(full[ids], return_counts=True)
            independent = dict(zip(values.tolist(), n.tolist()))
            check(incremental == independent)
            a, _ = rollup(order, incremental)
            b, _ = rollup(order, independent)
            check(a == b and sum(incremental.values()) == len(ids))
            result.append(
                {
                    "platform": platform,
                    "month": month,
                    "mode": mode,
                    "counts": a,
                    "unassigned": incremental[-1],
                    "total": len(ids),
                }
            )
    return result


def split(c):
    month_ids = {month: np.unique(rows.idx) for month, rows in c.rows.groupby("month")}
    check(list(month_ids) == [f"2025-{month:02}" for month in range(5, 12)])
    base = np.unique(np.concatenate(list(month_ids.values())[:-1]))
    new = np.setdiff1d(month_ids["2025-11"], base)
    check(len(base) + len(new) == len(c.texts))
    return month_ids, base, new


def audit_mvp(c):
    month_ids, base, new = split(c)
    sample = load_json(c.root / "sample.json")
    db = duckdb.connect()
    db.read_parquet([str(c.root / f["path"]) for f in sample["parts"]]).create_view(
        "training"
    )
    start, end, before = (
        db.execute("""select min(month),max(month),count(*) filter(where month<'2025-05')
                                   from training where split='train'""").fetchone()
    )
    db.close()
    _, model, centers = selected_model(c.root, sample)
    known = {}
    for name in ("base", "update"):
        values = assignments(c.root, load_json(c.root / f"assigned-{name}.json"))
        for k, v in values.items():
            check(known.setdefault(k, v) == v)
    check(len(known) == len(c.texts))
    step = np.array([known[text_key(t)] for t in c.texts])
    full = assign(nearest(c.x, centers), model["limit"])
    check(np.array_equal(step, full) and np.array_equal(full, c.labels))
    check_slices(c.rows, step, c.atlas)
    check_slices(c.rows, full, c.atlas)
    nov = month_ids["2025-11"]
    repeat = assign(nearest(c.x[nov], centers), model["limit"])
    check(np.array_equal(repeat, step[nov]))
    result = {
        "trainFirstMonth": start,
        "trainLastMonth": end,
        "trainBeforeMay": before,
        "display": ["2025-05", "2025-11"],
        "rule": "MVP",
        "all": len(step),
        "base": len(base),
        "new": len(new),
        "newRejected": int((step[new] < 0).sum()),
        "newAssigned": int((step[new] >= 0).sum()),
        "refusals": int((step < 0).sum()),
        "slices": len(c.atlas["series"]),
        "equal": True,
        "replayed": len(nov),
        "model": model["model_id"],
    }
    save_json(c.out / "updates/mvp.json", result)
    print("MVP", {k: v for k, v in result.items() if k != "model"}, flush=True)


def update(c, method):
    months, base, new = split(c)
    out = c.out / "updates" / method
    out.mkdir(exist_ok=True, parents=True)
    spec = {
        "method": method,
        "trainFrom": "2025-05-01T00:00:00Z",
        "trainUntil": "2025-11-01T00:00:00Z",
        "showUntil": "2025-12-01T00:00:00Z",
        "modes": list(MODES),
        "source": fingerprint(c.meta),
        "rule": "fixed anchors + nearest training mean, per-group training p95",
        "seed": 42,
        "version": 1,
    }
    dest = out / "frozen.json"
    if dest.exists():
        info = load_json(dest)
        check(info["spec"] == spec)
        with np.load(out / "model.npz", allow_pickle=False) as store:
            anchors = store["anchors"]
            rule = (store["groups"], store["centers"], store["limits"])
        nodes = info["nodes"]
    else:
        matrix = c.x[base]
        if method in ("pca", "umap"):
            from .hierarchy import density

            labels, _ = density(matrix, 42, method)
            y = labels["leaf"]
        else:
            y, _ = fit_whole(method, matrix, 42)
        anchors = np.full(len(c.texts), -2, dtype=np.int32)
        anchors[base] = y
        rule = fit_rule(matrix, y)
        groups, centers, limits = rule
        nodes = make_nodes(groups.tolist(), branches_agglomerative(matrix, y), {})
        np.savez(
            out / "model.npz",
            anchors=anchors,
            groups=groups,
            centers=centers,
            limits=limits,
        )
        info = {
            "spec": spec,
            "nodes": nodes,
            "version": fingerprint(
                [spec, nodes, signature(y), centers.tolist(), limits.tolist()]
            ),
        }
        save_json(dest, info)
    groups, centers, limits = rule
    check(
        info["version"]
        == fingerprint(
            [spec, nodes, signature(anchors[base]), centers.tolist(), limits.tolist()]
        )
    )
    step = np.full(len(c.texts), -2, dtype=np.int32)
    seen = set()
    for month, ids in months.items():
        fresh = ids[step[ids] == -2]
        step[fresh] = apply_fixed(c.x, fresh, anchors, rule)
        seen.update(
            c.rows[c.rows.month == month][["batch", "row_id"]].itertuples(
                index=False, name=None
            )
        )
    check(len(seen) == len(c.rows))
    seen.update(
        c.rows[c.rows.month == "2025-11"][["batch", "row_id"]].itertuples(
            index=False, name=None
        )
    )
    check(len(seen) == len(c.rows))
    nov = months["2025-11"]
    check(np.array_equal(step[nov], apply_fixed(c.x, nov, anchors, rule)))
    full = apply_fixed(c.x, np.arange(len(c.texts)), anchors, rule)
    check(np.array_equal(full, step) and -2 not in full)
    slices = same_slices(c, step, full, nodes)
    summary = {
        "version": info["version"],
        "slices": len(slices),
        "all": len(step),
        "replayAdded": 0,
        "new": len(new),
        "acceptedNew": int((step[new] >= 0).sum()),
        "rejectedNew": int((step[new] < 0).sum()),
        "totalRejected": int((step < 0).sum()),
        "groups": len(groups),
        "equal": True,
    }
    save_json(out / "slices.json", slices)
    save_json(out / "summary.json", summary)
    np.save(out / "labels.npy", full, allow_pickle=False)
    print(method, {k: v for k, v in summary.items() if k != "version"}, flush=True)


def candidate_labels(
    x, recent, reference, *, min_size=10, similarity=0.82, margin=0.04
):
    """A cohort must have dense neighbours and be closer to them than to the old sample."""
    if len(recent) < min_size:
        return np.full(len(recent), -1)
    from sklearn.neighbors import NearestNeighbors

    sample = x[recent]
    nbr = NearestNeighbors(
        n_neighbors=min_size, metric="cosine", algorithm="brute"
    ).fit(sample)
    scores = 1 - nbr.kneighbors(sample)[0][:, -1]
    if len(reference):
        prev = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(
            x[reference]
        )
        nearest_old = 1 - prev.kneighbors(sample)[0][:, 0]
    else:
        nearest_old = np.full(len(sample), -1.0)
    keep = (scores >= similarity) & (scores - nearest_old >= margin)
    y = np.full(len(sample), -1)
    if keep.sum() >= min_size:
        y[keep] = DBSCAN(
            eps=1 - similarity, min_samples=min_size, metric="cosine", algorithm="brute"
        ).fit_predict(sample[keep])
    return y


def discover(x, y, base, new, **params):
    result = {}
    for k in sorted(set(y[new])):
        recent = new[y[new] == k]
        reference = base[y[base] == k]
        result[int(k)] = (recent, candidate_labels(x, recent, reference, **params))
    return result


def novelty(c):
    _, base, new = split(c)
    params = {"min_size": 10, "similarity": 0.82, "margin": 0.04}
    results = discover(c.x, c.labels, base, new, **params)
    summary = {
        "inside": {"texts": 0, "candidates": 0, "members": 0},
        "outside": {"texts": 0, "candidates": 0, "members": 0},
    }
    for k, (ids, y) in results.items():
        row = summary["outside" if k < 0 else "inside"]
        row["texts"] += len(y)
        row["candidates"] += len(set(y[y >= 0]))
        row["members"] += int((y >= 0).sum())
    check(sum(v["texts"] for v in summary.values()) == len(new))
    save_json(c.out / "updates/novelty.json", {"summary": summary, "params": params})
    print("candidates", summary, flush=True)


def lineage(old, new, x, minimum=0.2, close=0.7):
    """Retain ID for a one-to-one link. Record every supported split and merge."""
    check(len(old) == len(new) == len(x))
    a, na = np.unique(old[old >= 0], return_counts=True)
    b, nb = np.unique(new[new >= 0], return_counts=True)
    if not len(a) or not len(b):
        return []
    ca = np.stack([x[old == i].mean(0) for i in a])
    cb = np.stack([x[new == j].mean(0) for j in b])
    similarity = cosine_similarity(ca, cb)
    # Count intersections once, retaining rejected points in the respective
    # single-version denominators. Label numbers can be noncontiguous.
    common = (old >= 0) & (new >= 0)
    cells = np.searchsorted(a, old[common]) * len(b) + np.searchsorted(b, new[common])
    matches = np.bincount(cells, minlength=len(a) * len(b)).reshape(len(a), len(b))
    overlap = matches / np.minimum(na[:, None], nb[None, :])
    edges = [
        {
            "old": int(a[i]),
            "new": int(b[j]),
            "overlap": float(overlap[i, j]),
            "cosine": float(similarity[i, j]),
        }
        for i, j in np.argwhere((overlap >= minimum) & (similarity >= close))
    ]
    left = Counter(e["old"] for e in edges)
    right = Counter(e["new"] for e in edges)
    for e in edges:
        e["split"] = left[e["old"]] > 1
        e["merge"] = right[e["new"]] > 1
        e["stable"] = None if e["split"] or e["merge"] else e["old"]
    return edges


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        c = Corpus(Path("../map-work/private/next").resolve())
        for method in sys.argv[1:] or ["mvp", "kmeans", "louvain", "pca", "novelty"]:
            if method == "mvp":
                audit_mvp(c)
            elif method == "novelty":
                novelty(c)
            else:
                update(c, method)
