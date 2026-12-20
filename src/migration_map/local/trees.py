"""Version 2 local export. Leaves are a partition. Internal totals are derived."""

from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from datetime import date

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix

from ..contract import ID, MODES, PLATFORMS
from ..vectors import fingerprint
from .corpus import check


def leaf_numbers(tree):
    """View-specific numbers for manual navigation, independent of leaf identifiers."""
    keys = sorted(n["id"] for n in tree["nodes"] if n["cluster"] is not None)
    random.Random(tree["version"]).shuffle(keys)
    return {key: i for i, key in enumerate(keys, 1)}


def order_nodes(nodes, clusters):
    check(all(type(k) is int and k >= 0 for k in clusters))
    by_id = {}
    children = defaultdict(list)
    for n in nodes:
        check(set(n) == {"id", "parent", "title", "cluster"}, "Unexpected node data")
        key = n["id"]
        check(
            isinstance(key, str) and ID.fullmatch(key) and key not in by_id,
            "Bad or duplicate node",
        )
        check(
            isinstance(n["title"], str)
            and n["title"].strip()
            and len(n["title"]) <= 200,
            "Invalid title",
        )
        check(n["parent"] is None or isinstance(n["parent"], str))
        by_id[key] = n
        children[n["parent"]].append(key)
    queue = deque(children[None])
    order, leaves = [], []
    while queue:
        key = queue.popleft()
        order.append(key)
        node = by_id[key]
        cls = node["cluster"]
        if children.get(key):
            check(cls is None, "A parent cannot receive a leaf assignment")
            queue.extend(children[key])
        else:
            check(type(cls) is int and cls >= 0, "Invalid leaf")
            leaves.append(cls)
    check(len(order) == len(nodes), "Cycle or unknown parent")
    check(
        sorted(leaves) == sorted(set(clusters)) and len(clusters) == len(leaves),
        "Missing or duplicate cluster",
    )
    return [by_id[k] for k in reversed(order)]


def rollup(order, leaves, local=None):
    """Residuals at interior nodes stay local. -1 is outside the tree."""
    residual = dict.fromkeys((n["id"] for n in order), 0)
    check(
        set(leaves) <= {n["cluster"] for n in order if n["cluster"] is not None} | {-1},
        "Unknown cluster",
    )
    check(set(local or {}) <= residual.keys(), "Unknown residual")
    residual.update(local or {})
    check(
        all(type(v) is int and v >= 0 for v in [*leaves.values(), *residual.values()])
    )
    counts = residual.copy()
    for node in order:
        k = node["id"]
        if node["cluster"] is not None:
            check(not residual[k], "A leaf cannot have a child residual")
            counts[k] = leaves.get(node["cluster"], 0)
        if node["parent"] is not None:
            counts[node["parent"]] += counts[k]
    return counts, residual


def validate_export(data, reference=None):
    check(data["formatVersion"] == 2 and isinstance(data["series"], list))
    order = order_nodes(data["nodes"], data["clusters"])
    seen = set()
    for row in data["series"]:
        key = row["platform"], row["month"], row["mode"]
        check(key not in seen and key[0] in PLATFORMS and key[2] in MODES)
        check(len(key[1]) == 7 and date.fromisoformat(key[1] + "-01").day == 1)
        check(type(row["total"]) is int and row["total"] >= 0)
        check(all(type(v) is int and v >= 0 for v in row["counts"].values()))
        seen.add(key)
        check(set(row["counts"]) == set(row["residual"]) == {n["id"] for n in order})
        leaves = {
            n["cluster"]: row["counts"][n["id"]]
            for n in order
            if n["cluster"] is not None
        }
        leaves[-1] = row["unassigned"]
        expected, _ = rollup(order, leaves, row["residual"])
        check(
            row["counts"] == expected
            and row["total"] == sum(leaves.values()) + sum(row["residual"].values()),
            "Inconsistent hierarchy totals",
        )
    if reference is not None:

        def populations(series):
            return {(r["platform"], r["month"], r["mode"]): r["total"] for r in series}

        check(
            populations(data["series"]) == populations(reference),
            "Missing slice or changed population",
        )


def branches_agglomerative(x, y):
    clusters = np.unique(y[y >= 0])
    if len(clusters) < 3:
        return set()
    centers = np.stack([x[y == k].mean(axis=0) for k in clusters])
    merge = linkage(centers, method="average", metric="cosine")
    groups = [frozenset([int(k)]) for k in clusters]
    for a, b, _, _ in merge:
        groups.append(groups[int(a)] | groups[int(b)])
    return set(groups[len(clusters) : -1])


def branches_density(condensed, y):
    """Recover branch leaf sets from the fitted HDBSCAN condensed tree, dropping noise."""
    children = defaultdict(list)
    members = defaultdict(set)
    for parent, child, _, size in condensed.itertuples(index=False, name=None):
        if size > 1:
            children[int(parent)].append(int(child))
        elif y[int(child)] >= 0:
            members[int(parent)].add(int(y[int(child)]))
    for parent in sorted(children, reverse=True):
        for child in children[parent]:
            check(child > parent, "Invalid condensed tree")
            members[parent].update(members[child])
    total = len(np.unique(y[y >= 0]))
    return {frozenset(g) for g in members.values() if 1 < len(g) < total}


def membership(y, groups):
    """Sparse point by branch membership matrix, restricted to aligned common texts."""
    by_label = defaultdict(list)
    for col, group in enumerate(groups):
        for cls in group:
            by_label[cls].append(col)
    lengths = np.array([len(by_label[int(k)]) for k in y])
    indices = np.fromiter((i for k in y for i in by_label[int(k)]), np.int32)
    return csr_matrix(
        (np.ones(len(indices), np.int32), indices, np.r_[0, np.cumsum(lengths)]),
        shape=(len(y), len(groups)),
    )


def reproducibility(a, ga, b, gb):
    if not ga or not gb:
        return np.zeros(len(ga))
    x, z = membership(a, ga), membership(b, gb)
    intersection = (x.T @ z).toarray()
    union = np.asarray(x.sum(axis=0)).T + np.asarray(z.sum(axis=0)) - intersection
    scores = intersection / np.maximum(1, union)
    return scores.max(axis=1)


def make_nodes(clusters, branches, words):
    groups = sorted(set(branches), key=lambda s: (len(s), sorted(s)))
    leaves = [frozenset([int(k)]) for k in sorted(clusters)]
    for i, group in enumerate(groups):
        check(len(group) > 1 and group <= set(clusters))
        check(
            all(not (group & other) or group <= other for other in groups[i + 1 :]),
            "Crossing branches",
        )

    def ident(group):
        return (
            "g" + str(next(iter(group)))
            if len(group) == 1
            else "b" + fingerprint(sorted(group))[:16]
        )

    nodes = []
    for group in leaves + groups:
        parent = next((g for g in groups if group < g), None)
        cls = int(next(iter(group))) if len(group) == 1 else None
        titles = [words.get(str(k), {}).get("words", []) for k in sorted(group)]
        terms = [
            t
            for row in zip(*[a[:3] + [""] * (3 - len(a[:3])) for a in titles])
            for t in row
            if t
        ]
        title = " · ".join(list(dict.fromkeys(terms))[:3])[:190] or "Группа " + ident(
            group
        )
        nodes.append(
            {
                "id": ident(group),
                "parent": ident(parent) if parent else None,
                "cluster": cls,
                "title": title,
            }
        )
    order_nodes(nodes, clusters)
    return nodes


def export(c, y, nodes, title, source):
    check(len(y) == len(c.texts) and int(y.min()) >= -1)
    clusters = np.unique(y[y >= 0]).tolist()
    order = order_nodes(nodes, clusters)
    series = []
    for (platform, month), rows in c.rows.groupby(["platform", "month"]):
        for mode in MODES:
            subset = rows[rows[mode]]
            leaves = Counter(map(int, y[subset.idx]))
            counts, residual = rollup(order, leaves)
            series.append(
                {
                    "platform": platform,
                    "month": month,
                    "mode": mode,
                    "total": len(subset),
                    "counts": counts,
                    "residual": residual,
                    "unassigned": leaves[-1],
                    "partial": False,
                }
            )
    version = fingerprint(
        [source, [(n["id"], n["parent"], n["cluster"]) for n in nodes], y.tolist()]
    )[:12]
    result = {
        "formatVersion": 2,
        "version": version,
        "title": title,
        "source": source,
        "clusters": clusters,
        "nodes": nodes,
        "series": series,
    }
    validate_export(result)
    return result
