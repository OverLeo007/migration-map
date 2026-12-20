import csv

import pytest

from src.migration_map.bundle import digest
from src.migration_map.ingest import normalize
from src.migration_map.local.contributions import breakdown, stratum
from src.migration_map.local.private import common, indexed, masked, original
from src.migration_map.local.review import (
    COLUMNS,
    PARTS,
    PLAN,
    WINDOWS,
    answers,
    audit_parts,
    development,
    metrics,
    read_sheet,
    validated,
    write_sheet,
)
from src.migration_map.storage import save_json
from src.migration_map.vectors import text_key


def test_no_shared_normalized_texts():
    sample = [normalize(f"Текст номер {n}") for n in range(400)]
    repeated = sample + [normalize(t.upper()) for t in reversed(sample)]
    dev = {t for t in repeated if development(t)}
    control = {t for t in repeated if not development(t)}
    assert dev and control and not dev & control
    plan = {}
    for i, part in enumerate(PARTS):
        categories = [
            (k, w) for k, n in PLAN.items() for w in WINDOWS for _ in range(n)
        ]
        ids = list(range(200 * i, 200 * i + len(categories) + 1))
        plan[part] = {
            "ids": ids,
            "pairs": [
                {"left": ids[j], "right": ids[j + 1], "category": k, "window": w}
                for j, (k, w) in enumerate(categories)
            ],
        }
    audit_parts(plan)
    plan["control"]["ids"].append(0)
    with pytest.raises(ValueError, match="leakage"):
        audit_parts(plan)


def test_review_does_not_replace_manual_work(tmp_path):
    path = tmp_path / "blind.csv"
    row = ["N1", "'=1", "'вопрос", "1", "1", "0", "0", "0"]
    write_sheet(path, COLUMNS, [row])
    with pytest.raises(ValueError):
        write_sheet(path, COLUMNS, [])
    assert answers(read_sheet(path, COLUMNS, {"N1": row[1:3]}, 3)) == {"N1": True}
    with pytest.raises(ValueError):
        answers({"N1": ["?", "1", "0", "0", "0"]})
    assert answers({"N1": ["?", "1", "0", "0", "1"]}) == {"N1": None}
    pairs = [
        {"id": str(n), "left": 2 * n, "right": 2 * n + 1, "category": "random"}
        for n in range(4)
    ]
    scores = metrics(
        pairs, {"0": True, "1": True, "2": False, "3": None}, [-1, -1, 1, 1, 2, 2, 1, 2]
    )["random"]
    assert scores["excluded"] == 1 and scores["f1"] == 0.5


@pytest.mark.parametrize("both", [False, True])
def test_review_checks_each_primary_category(tmp_path, both):
    pairs, source, filled = [], [], []
    for category in ("random", "lexical", "semantic"):
        for i in range(2):
            number = str(len(pairs))
            pairs.append({"id": number, "category": category})
            fixed = [number, "Вымышленный вопрос", "Вымышленный ответ"]
            source.append([*fixed, *([""] * 5)])
            positive = i and (both or category != "lexical")
            filled.append([*fixed, "1", str(int(positive)), "0", "0", "0"])
    sheet = tmp_path / "development.csv"
    write_sheet(sheet, COLUMNS, source)
    write_sheet(tmp_path / "development-filled.csv", COLUMNS, filled)
    save_json(
        tmp_path / "plan.json",
        {"development": {"pairs": pairs, "sha256": digest(sheet)}},
    )
    if both:
        assert len(validated(tmp_path, "development")) == 6
    else:
        with pytest.raises(ValueError, match="Both classes required"):
            validated(tmp_path, "development")


def test_exact_contributions_zero_flip_and_sum():
    counts = {"all": {0: [2, 3], -1: [1, 1]}, "mirror": {0: [2, 1], -1: [0, 1]}}
    counts["exact"] = counts["all"]
    n = {k: [10, 10] for k in counts}
    t = {"all": [3, 4], "exact": [3, 4], "mirror": [2, 2]}
    table = breakdown(counts, n, t)
    assert table["all"]["rows"][0]["flip"] and table["all"]["pp"] == 10
    t["mirror"][0] = 0
    with pytest.raises(ValueError):
        breakdown(counts, n, t)
    counts["mirror"][0][0] = 0
    n["mirror"][0] = 0
    table = breakdown(counts, n, t)
    assert table["mirror"]["pp"] is None
    assert all(
        r["shares"][0] is None and r["pp"] is None for r in table["mirror"]["rows"]
    )


def test_missing_stratum_is_not_a_zero_rate():
    empty = stratum([0, 4], [0, 10], [0, 100])
    assert empty["pp"] is None and empty["weight"][0] is None
    assert empty["rates"] == [None, 40.0]
    appearing = stratum([0, 4], [0, 10], [100, 100])
    assert appearing["pp"] == 4 and appearing["weight"][0] == 0
    assert appearing["within"] is appearing["composition"] is None
    zero = stratum([0, 4], [10, 10], [100, 100])
    assert zero["within"] == 4 and zero["composition"] == 0
    assert zero["rates"][0] == 0


def test_checked_multiline_and_multiple_originals(tmp_path):
    path = tmp_path / "file.csv"
    raw = ["Где\nкупить хлеб?", "ГДЕ купить хлеб?"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["datetime", "author", "group", "comment"])
        for t in raw:
            writer.writerow(["2025-11-02T00:00Z", "Вася", "Дом", t])
    sha = digest(path)
    rows = list(indexed(path, "telegram", sha))
    assert normalize(raw[0]) == normalize(raw[1])
    assert [
        original(path, "telegram", sha, offset, normalize(raw[0]), text_key(raw[i - 1]))
        for i, offset, _ in rows
    ] == raw
    path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        original(path, "telegram", sha, 0, "", "")


def test_mask():
    text = "Анна Петрова, Клуб Друзья, @person a@b.test +7 900 222 55 11 https://foo.test/купить где хлеб"
    allowed = {w for w in ("анна", "петрова", "где", "хлеб", "купить") if common(w)}
    preview = masked(text, allowed)
    assert preview.endswith("где хлеб")
    assert all(
        w not in preview
        for w in ["анна", "петрова", "клуб", "друзья", "@", "900", "купить", "test"]
    )
