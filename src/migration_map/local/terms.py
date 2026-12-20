"""Report development experiments and compare word selectors on frozen partitions."""

from __future__ import annotations

import csv
import io
import random
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..storage import atomic, load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .grouping import signature
from .naming import evidence
from .private import WORD, masked, verify
from .review import read_sheet, write_sheet

HEADER = ["Номер", "Примеры", "Слова", "Подходят"]


def summarize(c):
    plan = load_json(c.out / "review/plan.json")
    dev = np.intersect1d(c.ids, plan["development"]["ids"])
    allowed = verify(c)
    preview = [masked(c.texts[i], allowed, 2000) for i in dev]
    words = []
    for s in preview:
        w = [t for t in WORD.findall(s) if len(t) >= 4]
        words.append(set(w) | {a + " " + b for a, b in pairwise(w)})
    rows, hidden = [], {}
    terms = {}
    table = io.StringIO(newline="")
    writer = csv.writer(table, delimiter=";")
    writer.writerow(
        [
            "Метод",
            "Параметры",
            "Групп",
            "Охват текстов",
            "Охват всех сообщений",
            "Охват с зеркалом",
            "Крупнейшая доля",
            "Остаток текстов",
            "Остаток сообщений",
            "Остаток с зеркалом",
            "Совместный охват",
            "ARI",
            "Пригодных сравнений",
            "Секунд на соседей",
            "Секунд всего",
            "Проходит ограничения без оценки смысла",
        ]
    )
    experiments = []
    for path in (c.out / "experiments").glob("*.json"):
        sample = load_json(path)
        check(sample["spec"]["source"] == fingerprint(plan))
        y = np.load(path.with_suffix(".npy"), allow_pickle=False)
        check(len(y) == len(dev) and signature(y) == sample["partition"])
        cfg = sample["spec"]["config"]
        s = sample["stats"]
        a, m = s["messages"]["all"], s["messages"]["mirror"]
        r = sample["stability"]
        params = ", ".join(f"{k}={v}" for k, v in cfg.items() if k != "method")
        experiments.append(
            [
                cfg["method"],
                params,
                s["groups"],
                s["coverage"],
                a["coverage"],
                m["coverage"],
                s["largest"],
                s["rejected"],
                a["residual"],
                m["residual"],
                r["joint"],
                r["ari"],
                r["valid"],
                sample["timing"].get("neighborsSeconds"),
                sample["timing"]["seconds"],
                int(sample["eligible"]),
            ]
        )
        if "terms" not in sample:
            continue
        name = cfg["reduction"]
        scores = {"words": [], "ctfidf": []}
        overlap = []
        for k, variants in sample["terms"].items():
            subset = np.flatnonzero(y == int(k))
            exemplars = evidence(c, dev[subset], allowed)
            examples = exemplars["center"] + exemplars["boundary"]
            overlap.append(variants["overlap"])
            for approach, counts in scores.items():
                selected = variants[approach]
                counts.extend(bool(set(selected) & words[j]) for j in subset)
                if selected and examples:
                    rows.append(
                        (
                            name,
                            k,
                            approach,
                            "'" + " / ".join(examples),
                            "'" + ", ".join(selected),
                        )
                    )
        terms[name] = {
            "overlap": float(np.mean(overlap)),
            "groups": len(overlap),
            "hasTerm": {k: float(np.mean(v)) for k, v in scores.items()},
        }
    for row in sorted(experiments):
        writer.writerow(
            [f"{v:.6f}".replace(".", ",") if type(v) is float else v for v in row]
        )
    atomic(c.out / "comparison.csv", table.getvalue().encode("utf-8-sig"))
    random.Random(42).shuffle(rows)
    sheet = []
    for i, (name, group, method, examples, title) in enumerate(rows):
        code = f"W{i + 1:04}"
        hidden[code] = [name, group, method]
        sheet.append([code, examples, title, ""])
    write_sheet(c.out / "review/terms.csv", HEADER, sheet)
    save_json(c.out / "review/terms.json", {"summary": terms, "hidden": hidden})
    print("development experiments, term judgments", len(experiments), len(rows))
    print(terms)


def score(folder):
    spec = load_json(folder / "terms.json")
    with (folder / "terms.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected = {
            r[HEADER[0]]: [r[k] for k in HEADER[1:3]]
            for r in csv.DictReader(stream, delimiter=";")
        }
    result = read_sheet(folder / "terms-filled.csv", HEADER, expected, 3)
    check(all(v in (["1"], ["0"]) for v in result.values()))
    for reduction in spec["summary"]:
        for method in ["words", "ctfidf"]:
            values = [
                int(result[code][0])
                for code, (m, _, a) in spec["hidden"].items()
                if m == reduction and a == method
            ]
            print(
                reduction,
                method,
                len(values),
                sum(values) / len(values) if values else None,
            )


if __name__ == "__main__":
    path = Path("../map-work/private/next").resolve()
    if sys.argv[1:] == ["score"]:
        score(path / "review")
    else:
        summarize(Corpus(path))
