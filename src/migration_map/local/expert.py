"""Navigation tasks and blinded parent-child judgments. No automatic human answers."""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from statistics import median

import numpy as np

from ..storage import load_json, save_json
from ..vectors import fingerprint
from .corpus import Corpus, check
from .naming import evidence
from .private import verify
from .review import read_sheet, write_sheet
from .trees import leaf_numbers, order_nodes, validate_export

LINKS = ["Номер", "Родитель", "Дочерняя тема", "Связь обоснована"]
SEARCH = ["Номер", "Вид", "Пример для поиска", "Найдена нужная группа", "Секунд"]
ROUTES = [*SEARCH[:3], "Номер найденной группы", "Секунд"]
CONTEXT = ["Номер", "Примеры дочерней темы", "Другие примеры того же родителя"]


def sheet(folder, name, header, rows):
    rows = list(rows)
    rng = random.Random(42)
    rng.shuffle(rows)
    key = {}
    result = []
    for j, (version, cluster, values) in enumerate(rows):
        code = f"E{j + 1:04}"
        key[code] = [version, cluster]
        result.append([code, *values])
    write_sheet(folder / f"{name}.csv", header, result)
    return key


def link_context(tree, examples):
    """Keep the other descendants separate so an edge can be judged without its label."""
    children = {}
    samples = {}
    for node in order_nodes(tree["nodes"], tree["clusters"]):
        key = node["id"]
        children.setdefault(node["parent"], []).append(key)
        if node["cluster"] is None:
            samples[key] = [s for child in children[key] for s in samples[child]]
        else:
            ex = examples[node["cluster"]]
            ranked = ex["center"] + ex["boundary"]
            samples[key] = ranked[1:] or ranked

    def format_examples(items):
        visible = list(dict.fromkeys(items))
        chosen = visible[:: max(1, len(visible) // 2)][:2]
        return "'" + " / ".join(chosen) if chosen else "Нет доступных примеров"

    context = {}
    for n in tree["nodes"]:
        if n["parent"] is None:
            continue
        own = samples[n["id"]]
        other = [
            s
            for child in children[n["parent"]]
            if child != n["id"]
            for s in samples[child]
        ]
        context[(tree["version"], n["id"])] = (
            format_examples(own),
            format_examples(other),
        )
    return context


def tasks(c, method):
    src = c.out / "whole" / method
    trees = load_json(src / "trees.json")
    y = np.load(src / "run-0.npz", allow_pickle=False)["leaf"]
    allowed = verify(c)
    folder = c.out / "review" / method
    examples = {}
    links = []
    search = []
    context = {}
    routes = []
    for tree in trees:
        validate_export(tree)
        titles = {n["id"]: n["title"] for n in tree["nodes"]}
        numbers = leaf_numbers(tree)
        for n in tree["nodes"]:
            if n["parent"]:
                links.append(
                    (
                        tree["version"],
                        n["id"],
                        ["'" + titles[n["parent"]], "'" + n["title"], ""],
                    )
                )
            if n["cluster"] is None:
                continue
            k = n["cluster"]
            if k not in examples:
                examples[k] = evidence(c, np.flatnonzero(y == k), allowed)
            choices = examples[k]["center"] + examples[k]["boundary"]
            if choices:
                search.append(
                    (tree["version"], k, [tree["title"], "'" + choices[0], "", ""])
                )
                routes.append((tree["version"], numbers[n["id"]], search[-1][2]))
        context.update(link_context(tree, examples))
    spec = {
        "trees": {t["version"]: t["title"] for t in trees},
        "links": sheet(folder, "links", LINKS, links),
        "navigation": sheet(folder, "navigation", SEARCH, search),
        "routes": sheet(folder, "routes", ROUTES, routes),
        "limits": {t["version"]: len(t["clusters"]) for t in trees},
        "study": fingerprint(c.meta),
    }
    contexts = [[code, *context[tuple(pair)]] for code, pair in spec["links"].items()]
    write_sheet(folder / "context.csv", CONTEXT, contexts)
    save_json(folder / "tasks.json", spec)
    print(method, "parent links, navigation tasks", len(links), len(search))
    print(
        "identical labels, missing evidence",
        sum(v[0] == v[1] for _, _, v in links),
        sum(any(s == "Нет доступных примеров" for s in r[1:]) for r in contexts),
    )


def score(folder):
    spec = load_json(folder / "tasks.json")
    report = {}
    for task, header, n in [
        ("links", LINKS, 1),
        ("navigation", SEARCH, 2),
        ("routes", ROUTES, 2),
    ]:
        filled = folder / f"{task}-filled.csv"
        if not filled.is_file():
            continue
        with (folder / f"{task}.csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = {
                r[header[0]]: [r[k] for k in header[1:-n]]
                for r in csv.DictReader(stream, delimiter=";")
            }
        check(expected.keys() == spec[task].keys())
        values = read_sheet(filled, header, expected, len(header) - n)
        if task == "routes":
            for key, row in values.items():
                version, correct = spec[task][key]
                check(
                    row[0].isdecimal() and 0 <= int(row[0]) <= spec["limits"][version],
                    "Invalid group number",
                )
                row[0] = str(int(int(row[0]) == correct))
        else:
            check(all(r[0] in ("0", "1") for r in values.values()))
        report[task] = {}
        for v in spec["trees"]:
            rows = [r for k, r in values.items() if spec[task][k][0] == v]
            if not rows:
                continue
            result = {"n": len(rows), "rate": sum(int(r[0]) for r in rows) / len(rows)}
            if n == 2:
                times = [float(r[1].replace(",", ".")) for r in rows]
                check(all(0 <= t < float("inf") for t in times))
                result["medianSeconds"] = median(times)
            report[task][spec["trees"][v]] = result
    check(report, "No reviewed file")
    return report


if __name__ == "__main__":
    path = Path("../map-work/private/next").resolve()
    name = sys.argv[1]
    check(name in ("pca", "umap"))
    if sys.argv[2:] == ["score"]:
        print(score(path / "review" / name))
    else:
        tasks(Corpus(path), name)
