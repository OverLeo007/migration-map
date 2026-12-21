"""Local support checks for small groups and differences."""

from collections import Counter, defaultdict

import numpy as np

from .corpus import check

THRESHOLD = 10


def support(periods, labels, mirror, actors, previous=()):
    """Refine all known partitions jointly. Every releasable sum is a union of atoms."""
    check(
        len(periods) == len(labels) == len(mirror) == len(actors)
        and all(len(a) == len(labels) for a in previous)
    )
    counts, observed = Counter(), defaultdict(set)
    for i, (month, q, kept, author) in enumerate(
        zip(periods, labels, mirror, actors, strict=True)
    ):
        old = tuple(p[i] for p in previous)
        for mode in ("all", "mirror" if kept else "difference"):
            key = (month, mode, q, *old)
            counts[key] += 1
            if author and author.strip():
                observed[key].add(author)
    for month in set(periods):
        for q in set(labels):
            for mode in ("all", "mirror", "difference"):
                sub = [k for k in counts if k[:3] == (month, mode, q)]
                if not sub:
                    counts[(month, mode, q)] = 0
    return {k: (n, len(observed[k])) for k, n in counts.items()}


def audit_partition(periods, labels, mirror, actors, previous):
    proof = support(periods, labels, mirror, actors, previous)
    return {
        "minimum": min(v[1] for v in proof.values()),
        "groups": len(set(labels)),
        "cells": len(proof),
        "failed": sum(v[1] < THRESHOLD for v in proof.values()),
        "failedByMode": {
            mode: sum(v[1] < THRESHOLD and k[1] == mode for k, v in proof.items())
            for mode in ["all", "mirror", "difference"]
        },
        "support": [[*k, n, s] for k, (n, s) in sorted(proof.items())],
    }


def merge_small(periods, labels, mirror, actors, previous):
    """Apply one partition for both months. Accumulate small groups in the residual."""
    y = np.asarray(labels).copy()
    history = []
    while True:
        evidence = audit_partition(periods, y.tolist(), mirror, actors, previous)
        history.append(evidence)
        if not evidence["failed"] or len(set(y)) == 1:
            return history
        minimum = {
            k: min(row[-1] for row in evidence["support"] if row[2] == k)
            for k in set(y)
        }
        source = min((v for v in minimum if v != -1), key=lambda v: (minimum[v], v))
        y[y == source] = -1
