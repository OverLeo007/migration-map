"""Additive differences. N always includes messages without a topic."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from ..contract import MODES
from ..storage import save_json
from .corpus import MONTHS, Corpus, check


def ratio(a, b):
    return Fraction(int(a), int(b)) if b else None


def percent(n, d):
    return 100 * n / d if d else None


def contribution(q, n):
    if not all(n):
        return None
    return 100 * (ratio(q[1], n[1]) - ratio(q[0], n[0]))


def stratum(q, sizes, n):
    """Split a product change only if both within-stratum rates are defined."""
    check(len(q) == len(sizes) == len(n) == 2)
    check(all(0 <= a <= s <= t for a, s, t in zip(q, sizes, n)))
    w = [ratio(s, t) for s, t in zip(sizes, n)]
    p = [100 * ratio(amount, s) if s else None for amount, s in zip(q, sizes)]
    pp = contribution(q, n)
    within = composition = None
    if None not in w and None not in p:
        within = sum(w) * (p[1] - p[0]) / 2
        composition = sum(p) * (w[1] - w[0]) / 2
        check(within + composition == pp)
    return {
        "count": q,
        "population": sizes,
        "weight": [None if v is None else float(v) for v in w],
        "rates": [None if v is None else float(v) for v in p],
        "within": None if within is None else float(within),
        "composition": None if composition is None else float(composition),
        "pp": None if pp is None else float(pp),
    }


def strata(c):
    result = {}
    for mode in MODES:
        rows = c.slice[c.slice[mode]]
        by_month = [rows[rows.month == m] for m in MONTHS]
        n = list(map(len, by_month))
        effects = {}
        for tag, flag in [("pair", True), ("other", False)]:
            parts = [df[df.in_pair == flag] for df in by_month]
            sizes = list(map(len, parts))
            q = [int((c.labels[df.idx] == 3).sum()) for df in parts]
            effects[tag] = stratum(q, sizes, n)
        result[mode] = effects
    return result


def breakdown(counts, denominators, topic):
    check(set(counts) == set(denominators) == set(topic) == set(MODES))
    table = {}
    for mode in MODES:
        rows = []
        values = counts[mode]
        n, t = denominators[mode], topic[mode]
        check(
            -1 in values
            and all(values.keys() == other.keys() for other in counts.values())
        )
        check([sum(q[m] for q in values.values()) for m in range(2)] == t)
        check(
            all(0 <= t[i] <= n[i] for i in range(2))
            and all(min(q) >= 0 for q in values.values())
        )
        changes = {k: contribution(v, n) for k, v in values.items()}
        total = contribution(t, n)
        if total is not None:
            check(sum(changes.values()) == total)
        for k, q in values.items():
            pp = changes[k]
            signs = [
                contribution(counts[r][k], denominators[r]) for r in ("all", "mirror")
            ]
            rows.append(
                {
                    "id": int(k),
                    "counts": q,
                    "change": q[1] - q[0],
                    "shares": [percent(a, b) for a, b in zip(q, t)],
                    "pp": None if pp is None else float(pp),
                    "flip": all(v is not None for v in signs)
                    and signs[0] * signs[1] < 0,
                }
            )
        rows.sort(key=lambda r: (-abs(r["pp"] or 0), r["id"]))
        table[mode] = {
            "rows": rows,
            "topic": t,
            "total": n,
            "pp": None if total is None else float(total),
        }
    return table


def table(c, questions):
    counts, totals, topic = {}, {}, {}
    labels = set(questions[c.ids].tolist()) | {-1}
    for mode in MODES:
        parts = [c.pilot[(c.pilot.month == m) & c.pilot[mode]] for m in MONTHS]
        totals[mode] = [
            len(c.slice[(c.slice.month == m) & c.slice[mode]]) for m in MONTHS
        ]
        topic[mode] = list(map(len, parts))
        counts[mode] = {
            k: [int(np.sum(questions[p.idx] == k)) for p in parts] for k in labels
        }
    return breakdown(counts, totals, topic)


if __name__ == "__main__":
    c = Corpus(Path("../map-work/private/next").resolve())
    data = strata(c)
    save_json(c.out / "strata.json", data)
    print(data)
