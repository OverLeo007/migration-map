"""Closed map contract. Only released, synthetic fixtures can pass the public gate."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

PLATFORMS = ("telegram", "youtube")
MODES = ("all", "exact", "mirror")
FORMAT = 1
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")
META = "formatVersion projectId datasetId runId mapVersion source coverage method topics series"
TOPIC = "id parent title x y example"
CELL = "month platform mode partial total counts unassigned"


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _fields(obj: dict, expected: str) -> None:
    _check(isinstance(obj, dict) and set(obj) == set(expected.split()), "Unexpected map fields")


def _number(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**53


def _label(value: str, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and value.isprintable()
        and not re.search(r"[@<>\\]|https?://|www\.|\d{6}", value, re.IGNORECASE)
    )


def validate(data: dict, *, public: bool = False) -> None:
    _fields(data, META)
    _check(type(data["formatVersion"]) is int and data["formatVersion"] == FORMAT, "Unknown map format")
    for field in ("projectId", "datasetId", "runId", "mapVersion"):
        _check(isinstance(data[field], str) and ID.fullmatch(data[field]) is not None, "Invalid map ID")
    synthetic = data["source"] == "synthetic"
    _check(synthetic or data["source"] == "local", "Unknown source")
    _check(data["method"] in (("fixture",) if synthetic else ("tfidf", "minilm")), "Invalid method")
    _check(data["coverage"] in ("months", "sample"), "Unknown coverage")
    _check(isinstance(data["topics"], list) and isinstance(data["series"], list), "Expected arrays")
    roots, children = set(), {}
    seen = set()
    for topic in data["topics"]:
        _fields(topic, TOPIC)
        key = topic["id"]
        _check(isinstance(key, str) and ID.fullmatch(key) is not None and key not in seen, "Invalid topic ID")
        seen.add(key)
        for coord in ("x", "y"):
            value = topic[coord]
            _check(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1, "Invalid position")
        _check(_label(topic["title"], 56), "Invalid title")
        if topic["parent"] is None:
            _check(topic["example"] is None, "Root hint")
            roots.add(key)
        else:
            _check(isinstance(topic["parent"], str), "Invalid parent")
            _check(_label(topic["example"], 140), "Invalid example")
            children[key] = topic["parent"]
    _check(bool(roots) and set(children.values()) == roots, "Invalid topic hierarchy")

    cells = defaultdict(dict)
    periods = set()
    for row in data["series"]:
        _fields(row, CELL)
        platform, month, mode = row["platform"], row["month"], row["mode"]
        _check(platform in PLATFORMS and mode in MODES, "Unknown filter")
        _check(isinstance(month, str) and re.fullmatch(r"\d{4}-\d{2}", month) is not None, "Invalid month")
        date.fromisoformat(month + "-01")
        periods.add(month)
        _check(type(row["partial"]) is bool, "Invalid period flag")
        _check(_number(row["total"]) and _number(row["unassigned"]), "Invalid denominator")
        counts = row["counts"]
        _check(isinstance(counts, dict) and set(counts) == children.keys(), "Missing or unexpected topic")
        _check(all(_number(i) for i in counts.values()), "Invalid count")
        _check(sum(counts.values()) + row["unassigned"] == row["total"], "Unbalanced counts")
        series = cells[month, platform]
        _check(mode not in series, "Duplicate series")
        series[mode] = row
    _check(bool(periods) and len(cells) == len(periods) * len(PLATFORMS), "Incomplete platform grid")
    modes = MODES if data["coverage"] == "months" else ("all",)
    for (month, platform), group in cells.items():
        _check(set(group) == set(modes), "Incomplete duplicate modes")
        for a, b in itertools.pairwise(modes):
            lo, hi = group[b], group[a]
            _check(lo["partial"] == hi["partial"], "Conflicting coverage")
            _check(
                lo["unassigned"] <= hi["unassigned"]
                and all(n <= hi["counts"][key] for key, n in lo["counts"].items()),
                "Inconsistent duplicate counts",
            )
            if platform == "youtube" and b == "mirror":
                _check(lo["total"] == hi["total"], "Invalid mirror platform")
    if public:
        from .demo import demo_map

        _check(synthetic and canonical(data) == canonical(demo_map(data["mapVersion"])), "Unapproved demo")


def read_map(path: Path, *, public: bool = False) -> dict:
    raw = path.read_bytes()
    data = json.loads(raw)
    validate(data, public=public)
    _check(raw == canonical(data), "Map encoding or duplicate fields")
    return data
