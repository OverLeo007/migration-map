"""Expand only the invented scenario. No model, network, GPU or research files."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .contract import FORMAT, MODES, PLATFORMS, validate

FIXTURES = (
    Path(__file__).resolve().parents[2] / "examples" / "migration_map" / "prompts.csv"
)
VERSIONS = ("demo-A", "demo-B", "demo-1.0")
MONTHS = tuple(f"2026-{m:02}" for m in range(1, 8))
ROOTS = {
    "home": ("Жильё", 0.29, 0.39),
    "papers": ("Документы", 0.68, 0.25),
    "travel": ("Транспорт", 0.52, 0.66),
    "money": ("Деньги", 0.85, 0.62),
    "rest": ("Досуг", 0.16, 0.79),
    "health": ("Здоровье", 0.45, 0.13),
}
CHILD_POSITIONS = [(0.24, 0.38), (0.73, 0.36), (0.5, 0.76)]


def _occurrences(rows: list[dict], platform: str, i: int):
    for j, prompt in enumerate(rows):
        for n in range(int(prompt[platform].split()[i])):
            record = (
                f"{MONTHS[i]}-08T10:{j:02}:{n:02}Z",
                f"actor{n}",
                "a",
                prompt["question"],
            )
            yield record
            if (j + n + i) % 7 == 0:
                yield record
            if platform == "telegram" and (n + j) % 3 == 0:
                yield (*record[:2], "b", record[3])


def _totals(rows: list[dict], platform: str, i: int, mode: str) -> dict:
    by_question = {r["question"]: r["topic"] for r in rows}
    keys = list(_occurrences(rows, platform, i))
    if mode == "mirror" and platform == "telegram":
        keys = [(d, a, "ab", q) for d, a, _, q in keys]
    if mode != "all":
        keys = sorted(set(keys))
    counts = Counter(by_question[key[-1]] for key in keys)
    return {
        "platform": platform,
        "month": MONTHS[i],
        "mode": mode,
        "partial": i == len(MONTHS) - 1,
        "total": len(keys),
        "unassigned": counts["unknown"],
        "counts": {
            key: counts[key] for key in by_question.values() if key != "unknown"
        },
    }


def demo_map(version: str) -> dict:
    if version not in VERSIONS:
        raise ValueError("Invalid fixture version")
    with FIXTURES.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    topics = []
    for key, (title, x, y) in ROOTS.items():
        if version == "demo-1.0" and key == "papers":
            x, y = 0.73, 0.31
        topics.append(
            {"id": key, "parent": None, "title": title, "x": x, "y": y, "example": None}
        )
        children = [r for r in rows if r["parent"] == key]
        for row, (cx, cy) in zip(children, CHILD_POSITIONS, strict=True):
            topics.append(
                {
                    "id": row["topic"],
                    "parent": key,
                    "title": row["title"],
                    "x": cx,
                    "y": cy,
                    "example": row["question"],
                }
            )
    data = {
        "formatVersion": FORMAT,
        "projectId": "migration-map",
        "datasetId": "fictional-coast",
        "runId": f"build-{version}",
        "mapVersion": version,
        "source": "synthetic",
        "coverage": "months",
        "method": "fixture",
        "topics": topics,
        "series": [
            _totals(rows, p, i, m)
            for i in range(len(MONTHS))
            for p in PLATFORMS
            for m in MODES
        ],
    }
    validate(data)
    return data
