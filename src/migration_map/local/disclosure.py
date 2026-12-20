"""Conservative local disclosure audit. This module has no export or publication action."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..aggregates import AREAS, THRESHOLD, summary
from ..bundle import digest
from ..contract import canonical
from ..demo import demo_map
from ..offline import _page
from ..storage import load_json, save_json
from .corpus import Corpus, check
from .private import author_value, indexed

RELEASE = "4f77af085714fde37bc4472dc06587ba38f283a0"
APPROVED = "6d5494f7db226b17f1cff82bdeb51edd7e833c13b299246b32f37416c38472bf"


def public_cells(c, authors):
    semantics = {
        child: parent for parent, (_, children) in AREAS.items() for child in children
    }
    counts, actor_sets = Counter(), defaultdict(set)
    for row in c.rows.itertuples():
        k = c.labels[row.idx]
        leaf = "unassigned" if k < 0 else f"t{k:02}"
        modes = (
            ["all", "mirror" if row.mirror else "difference"]
            if row.platform == "telegram"
            else ["all"]
        )
        for mode in modes:
            for topic in [leaf, semantics[leaf]] if k >= 0 else [leaf]:
                key = (row.platform, mode, row.month, topic)
                counts[key] += 1
                if authors[row.Index]:
                    actor_sets[key].add(authors[row.Index])
    return {k: (n, len(actor_sets[k])) for k, n in counts.items()}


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


def authors_from_source(c):
    authors = [""] * len(c.rows)
    for batch, (path, platform) in c.inputs().items():
        df = c.rows[c.rows.batch == batch]
        needed = dict(zip(df.row_id, df.index))
        for row, _, fields in indexed(path, platform, batch):
            if row in needed:
                who = author_value(fields[1])
                # Equality only, in memory. No author labels or digests leave this process.
                authors[needed.pop(row)] = (
                    hashlib.sha256(who.encode()).digest() if who else b""
                )
        check(not needed)
    return authors


def verify_package(directory, support_data, checked):
    """Compare every byte, including hidden fields, with the frozen source and synthetic build."""
    receipt = load_json(directory / "attempt-01.json")
    check(receipt["commit"] == RELEASE)

    def git(*args):
        return subprocess.check_output(
            ["git", "--git-dir=" + str(directory / "site-git"), *args],
            stderr=subprocess.DEVNULL,
        )

    names = git("ls-tree", "--name-only", "-r", RELEASE).decode().splitlines()
    expected = receipt["files"]
    check(len(names) == 9 and set(names) == set(expected) | {".nojekyll"})
    check(
        git("diff", "--name-only", receipt["before"], RELEASE).decode().splitlines()
        == ["research/index.html"]
    )
    files = {name: git("show", RELEASE + ":" + name) for name in names}
    check(not files[".nojekyll"])
    check(
        all(hashlib.sha256(files[n]).hexdigest() == sha for n, sha in expected.items())
    )
    demo = json.loads(files["map.json"])
    check(demo == demo_map(demo["mapVersion"]))
    research = files["research/index.html"]
    check(hashlib.sha256(research).hexdigest() == APPROVED)
    check(
        research == (directory / "site/migration-map/research/index.html").read_bytes()
    )
    match = re.search(
        rb'<script id="offline-map" type="application/json">(.*?)</script>',
        research,
        re.DOTALL,
    )
    check(bool(match))
    data = json.loads(match[1])
    approved = {t["id"]: t["title"] for t in data["topics"]}
    payload = summary(checked, support_data, approved)
    check(data == payload)
    rebuilt = _page(
        directory / "source/map-ui/dist",
        canonical(payload),
        "Обсуждения жизни в Таиланде · Май–ноябрь 2025",
    )
    check(research == rebuilt, "Unexpected HTML, script, font or hidden payload")
    check(
        not any(
            b"X-Local-Session" in raw or b"/api" in raw or b"questions.npz" in raw
            for raw in files.values()
        )
    )
    return {
        "files": len(files),
        "syntheticUnchanged": True,
        "researchExactBytes": True,
        "onlyApprovedFields": True,
        "releasedCells": len(data["series"]),
        "release": RELEASE,
    }


def run(c):
    folder = c.root.parent / "checks/aggregate-v1"
    authors = authors_from_source(c)
    proof = public_cells(c, authors)
    pin = c.meta["source"]["pin"]
    check(
        digest(c.root / pin["path"] / "verification.json")
        == pin["files"]["verification.json"]
    )
    checked = load_json(c.root / pin["path"] / "verification.json")["checked_cells"]
    # Previous real release partitions this entire pilot as t03. All earlier maps are synthetic.
    package = verify_package(folder, proof, checked)
    frame = c.pilot
    labels = np.load(c.out / "questions.npz", allow_pickle=False)["labels"][frame.idx]
    history = merge_small(
        frame.month.tolist(),
        labels,
        frame.mirror.tolist(),
        [authors[i] for i in frame.index],
        [c.labels[frame.idx].tolist()],
    )
    released = {
        k: v
        for k, v in proof.items()
        if k[3] == "unassigned"
        or (k[0] == "telegram" and k[3] not in AREAS)
        or (k[0] == "youtube" and k[3] in AREAS)
    }
    check(len(released) == 448 and min(v[1] for v in released.values()) >= THRESHOLD)
    report = {
        "package": package,
        "threshold": THRESHOLD,
        "attempts": history,
        "priorCells": len(released),
        "priorMinimum": min(v[1] for v in released.values()),
        "approved": False,
        "keepCurrentLevel": True,
    }
    save_json(c.out / "disclosure.json", report)
    print(package, "prior minimum", report["priorMinimum"])
    for step in history:
        print({k: v for k, v in step.items() if k != "support"})


if __name__ == "__main__":
    run(Corpus(Path("../map-work/private/next").resolve()))
