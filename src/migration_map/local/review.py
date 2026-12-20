"""Blinded pair review. Preparation never reads a filled file."""

from __future__ import annotations

import csv
import io
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..annotation import same_topic
from ..bundle import digest
from ..storage import atomic, load_json, save_json
from ..vectors import fingerprint, text_key
from .corpus import MONTHS, PILOT, SEED, Corpus, check
from .private import WORD, masked, morph, verify

COLUMNS = [
    "Номер",
    "Текст 1",
    "Текст 2",
    "Объект",
    "Намерение",
    "Мало контекста",
    "Несколько задач",
    "Перепроверено",
]
PARTS = ("development", "control")
PRIMARY = ("random", "lexical", "semantic")
PLAN = {
    "random": 12,
    "lexical": 12,
    "semantic": 12,
    "contrast": 5,
    "adjacent": 5,
    "rejected": 5,
}
WINDOWS = ((0, 0), (1, 1), (0, 1))


def development(text):
    return int(text_key("questions-v1|" + text), 16) % 100 < 70


def write_sheet(path, header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(header)
    writer.writerows(rows)
    raw = buf.getvalue().encode("utf-8-sig")
    if path.exists():
        check(path.read_bytes() == raw, "Sheet changed. Keep reviewed files intact")
    else:
        atomic(path, raw)


def read_sheet(path, header, expected, fixed):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        it = csv.reader(stream, delimiter=";")
        check(next(it, None) == header, "Check header and delimiter")
        result = {}
        for n, row in enumerate(it, 2):
            check(
                len(row) == len(header)
                and row[0] in expected
                and row[0] not in result
                and row[1:fixed] == expected[row[0]],
                f"Changed or duplicate row {n}",
            )
            result[row[0]] = [s.strip() for s in row[fixed:]]
    check(result.keys() == expected.keys(), "Missing rows")
    return result


@lru_cache(maxsize=30000)
def _pos(w):
    p = morph().parse(w)[0]
    return p.normal_form, p.tag.POS


def roles(text):
    words = [_pos(w) for w in WORD.findall(text) if len(w) >= 4]
    return (
        {w for w, pos in words if pos == "NOUN"},
        {w for w, pos in words if pos in {"VERB", "INFN"}},
    )


def draw(c, allowed, split, rng):
    eligible = np.flatnonzero(split)
    chosen = set(eligible.tolist())
    pools = [
        np.array(sorted(set(c.slice[c.slice.month == m].idx) & chosen)) for m in MONTHS
    ]
    inside = [p[c.labels[p] == PILOT] for p in pools]
    ids = np.union1d(*inside)
    position = {i: n for n, i in enumerate(ids)}
    lexical = TfidfVectorizer(
        ngram_range=(1, 2), dtype=np.float32, sublinear_tf=True
    ).fit_transform([c.texts[i] for i in ids])
    previews = {}

    def preview(i):
        if i not in previews:
            previews[i] = masked(c.texts[i], allowed, 2000)
        return previews[i]

    pairs, seen = [], set()
    for a, b in WINDOWS:
        for category, count in PLAN.items():
            lefts = inside[a].tolist()
            rng.shuffle(lefts)
            targets = inside[b]
            if category == "adjacent":
                targets = pools[b][
                    (c.labels[pools[b]] >= 0) & (c.labels[pools[b]] != PILOT)
                ]
            if category == "rejected":
                targets = pools[b][c.labels[pools[b]] < 0]
            if category in ("semantic", "adjacent", "rejected"):
                vectors = c.x[targets]
            elif category in ("lexical", "contrast"):
                terms = lexical[[position[i] for i in targets]]
            added = 0
            for i in lefts:
                if len(WORD.findall(preview(i))) < 3:
                    continue
                if category == "random":
                    candidates = rng.sample(targets.tolist(), min(len(targets), 30))
                elif category in ("lexical", "contrast"):
                    scores = (terms @ lexical[position[i]].T).toarray().ravel()
                    candidates = targets[np.argsort(-scores)[:40]]
                else:
                    scores = vectors @ c.x[i]
                    candidates = targets[np.argsort(-scores)[:20]]
                for j in map(int, candidates):
                    key = tuple(sorted((i, j)))
                    if (
                        i == j
                        or key in seen
                        or len(WORD.findall(preview(j))) < 3
                        or preview(i) == preview(j)
                    ):
                        continue
                    if category == "contrast":
                        obj, verb = roles(preview(i))
                        other, goal = roles(preview(j))
                        if not (
                            obj & other and verb and goal and verb.isdisjoint(goal)
                        ):
                            continue
                    seen.add(key)
                    l, r = (i, j) if rng.random() < 0.5 else (j, i)
                    pairs.append(
                        {"left": l, "right": r, "window": [a, b], "category": category}
                    )
                    added += 1
                    break
                if added == count:
                    break
            check(added == count, "Insufficient candidates for " + category)
    rng.shuffle(pairs)
    return pairs, previews


def audit_parts(manifest):
    populations = [set(manifest[p]["ids"]) for p in PARTS]
    check(not populations[0].intersection(populations[1]), "Split leakage")
    for p, population in zip(PARTS, populations, strict=True):
        pairs = manifest[p]["pairs"]
        check(
            all(
                {r["left"], r["right"]} <= population and r["left"] != r["right"]
                for r in pairs
            )
        )
        check(len({frozenset([r["left"], r["right"]]) for r in pairs}) == len(pairs))
        check(
            Counter((r["category"], tuple(r["window"])) for r in pairs)
            == Counter({(k, w): n for k, n in PLAN.items() for w in WINDOWS})
        )


def prepare(c):
    folder = c.out / "review"
    stamp = folder / "plan.json"
    cfg = {
        "seed": SEED,
        "split": "questions-v1|",
        "plan": PLAN,
        "source": fingerprint(c.meta),
        "protocol": digest(Path("docs/local_review.md")),
    }
    if stamp.exists():
        data = load_json(stamp)
        check(data["config"] == cfg)
        audit_parts(data)
        for part in PARTS:
            check(digest(folder / f"{part}.csv") == data[part]["sha256"])
        return
    allowed = verify(c)
    dev = np.array([development(t) for t in c.texts])
    data = {"config": cfg}
    for part, split in zip(PARTS, [dev, ~dev], strict=True):
        pairs, previews = draw(c, allowed, split, random.Random(SEED))
        rows = []
        for n, pair in enumerate(pairs, 1):
            ident = f"P{n:04}"
            pair["id"] = ident
            rows.append(
                [
                    ident,
                    *["'" + previews[pair[s]] for s in ["left", "right"]],
                    *[""] * 5,
                ]
            )
        path = folder / f"{part}.csv"
        write_sheet(path, COLUMNS, rows)
        ids = np.unique(c.slice.idx)
        data[part] = {
            "ids": ids[split[ids]].tolist(),
            "pairs": pairs,
            "sha256": digest(path),
        }
        print(part, "pilot texts, pairs", int(split[c.ids].sum()), len(rows))
    audit_parts(data)
    save_json(stamp, data)


def answers(rows):
    result = {}
    for n, (key, values) in enumerate(rows.items(), 2):
        obj, intent, missing, multiple, reviewed = values
        check(
            all(v in ("0", "1", "?") for v in values[:2])
            and all(v in ("0", "1") for v in values[2:]),
            f"Invalid answer in row {n}",
        )
        excluded = missing == "1" or multiple == "1" or "?" in (obj, intent)
        check(not excluded or reviewed == "1", f"Repeat review in row {n}")
        result[key] = None if excluded else (obj == intent == "1")
    return result


def validated(folder, part):
    check(part in PARTS)
    plan = load_json(folder / "plan.json")[part]
    path = folder / f"{part}.csv"
    check(digest(path) == plan["sha256"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        expected = {
            r[COLUMNS[0]]: [r[s] for s in COLUMNS[1:3]]
            for r in csv.DictReader(stream, delimiter=";")
        }
    result = answers(read_sheet(folder / f"{part}-filled.csv", COLUMNS, expected, 3))
    check(
        all(
            {result[p["id"]] for p in plan["pairs"] if p["category"] == category}
            >= {True, False}
            for category in PRIMARY
        ),
        "Both classes required in each primary stratum. Do not change judgments to meet the condition.",
    )
    return result


def metrics(pairs, truth, labels):
    report = {}
    for category in PLAN:
        selected = [p for p in pairs if p["category"] == category]
        scores = [
            (truth[p["id"]], same_topic(labels[p["left"]], labels[p["right"]]))
            for p in selected
            if truth[p["id"]] is not None
        ]
        hits = sum(t and y for t, y in scores)
        positive = sum(t for t, _ in scores)
        predicted = sum(y for _, y in scores)
        report[category] = {
            "n": len(scores),
            "excluded": len(selected) - len(scores),
            "positive": positive,
            "predicted": predicted,
            "hits": hits,
            "precision": hits / predicted if predicted else None,
            "recall": hits / positive if positive else None,
            "f1": 2 * hits / (positive + predicted) if positive + predicted else None,
        }
    return report


if __name__ == "__main__":
    out = Path("../map-work/private/next").resolve()
    if sys.argv[1:] == ["prepare"]:
        prepare(Corpus(out))
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        validated(out / "review", sys.argv[2])
        print("Valid. Both classes present.")
    else:
        raise SystemExit("prepare | check development | check control")
