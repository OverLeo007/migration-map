"""Build the separate, owner-approved monthly summary. No raw fields are copied."""

from __future__ import annotations

import re

from .contract import canonical
from .storage import atomic, require_local

MONTHS = tuple(f"2025-{m:02}" for m in range(5, 12))
THRESHOLD = 10
# Fixed display slots. No vectors, fitted coordinates or private model IDs.
AREAS = {
    "daily": ((0.20, 0.17), ("t03", "t08", "t13")),
    "move": ((0.17, 0.82), ("t05", "t04", "t12", "t15")),
    "leisure": ((0.39, 0.46), ("t14", "t07", "t02")),
    "replies": ((0.82, 0.51), ("t01", "t09", "t16")),
    "personal": ((0.74, 0.12), ("t00", "t06", "t11")),
    "chat": ((0.65, 0.87), ("t10", "t17")),
}
SLOTS = {
    2: ((0.72, 0.33), (0.28, 0.67)),
    3: ((0.25, 0.68), (0.75, 0.68), (0.5, 0.26)),
    4: ((0.24, 0.26), (0.24, 0.75), (0.76, 0.75), (0.76, 0.26)),
}
LEAVES = tuple(key for _, keys in AREAS.values() for key in keys)


def _topics(approved: dict):
    if set(approved) != set(AREAS) | set(LEAVES) or not all(
        isinstance(title, str) and re.fullmatch(r"[А-Яа-яЁё -]{1,48}", title)
        for title in approved.values()
    ):
        raise ValueError("Check approved topic dictionary")
    for area, ((x, y), children) in AREAS.items():
        yield {"id": area, "title": approved[area], "parent": None, "x": x, "y": y}
        for key, (x, y) in zip(children, SLOTS[len(children)], strict=True):
            yield {"id": key, "title": approved[key], "parent": area, "x": x, "y": y}


def summary(checked_cells, support, approved):
    """Use a reviewed title dictionary and private evidence (rows, distinct labels).

    The only overlapping partitions are all and mirror. Check their set difference
    directly, including the unassigned residual recoverable from the denominator.
    The number of distinct labels is never included in the returned object.
    """
    cells = {(c["platform"], c["mode"], c["month"]): c for c in checked_cells}
    if len(cells) != len(checked_cells):
        raise ValueError("Duplicate evidence")
    topics = list(_topics(approved))

    def verify(key, value):
        measured, distinct = support.get(key, (None, None))
        if not (
            type(value) is int
            and type(measured) is int
            and type(distinct) is int
            and THRESHOLD <= distinct <= measured == value < 2**53
        ):
            raise ValueError("Missing or inadequate private support")

    series = []
    for platform, mode in (
        ("telegram", "all"),
        ("telegram", "mirror"),
        ("youtube", "all"),
    ):
        for month in MONTHS:
            key = platform, mode, month
            if key not in cells:
                raise ValueError("Incomplete month")
            row = cells[key]
            ids = LEAVES if platform == "telegram" else AREAS
            counts = {topic: row["counts"][topic] for topic in ids}
            for topic, value in {**counts, "unassigned": row["unassigned"]}.items():
                verify((*key, topic), value)
                if mode == "mirror":
                    full = cells[platform, "all", month]
                    before = (
                        full["unassigned"]
                        if topic == "unassigned"
                        else full["counts"][topic]
                    )
                    verify((platform, "difference", month, topic), before - value)
            if platform == "telegram":
                for area, (_, children) in AREAS.items():
                    if sum(counts[child] for child in children) != row["counts"][area]:
                        raise ValueError("Wrong area total")
            total = sum(counts.values()) + row["unassigned"]
            if total != row["total"] or total >= 2**53:
                raise ValueError("Wrong denominator")
            series.append(
                {
                    "platform": platform,
                    "mode": mode,
                    "month": month,
                    "total": total,
                    "unassigned": row["unassigned"],
                    "partial": False,
                    "counts": counts,
                }
            )
    return {
        "formatVersion": 1,
        "mapVersion": "research-1.0",
        "source": "aggregate",
        "coverage": "months",
        "method": "minilm",
        "topics": topics,
        "series": series,
    }


def export_summary(dist, output, checked_cells, support, approved):
    """Generate an offline candidate outside Git. This function never publishes."""
    from .offline import _page

    data = summary(checked_cells, support, approved)
    if output.name != "index.html" or output.is_symlink() or output.exists():
        raise ValueError("Use a new local index.html")
    target = require_local(output.parent) / output.name
    atomic(
        target,
        _page(dist, canonical(data), "Обсуждения жизни в Таиланде · Май–ноябрь 2025"),
    )
    return target
