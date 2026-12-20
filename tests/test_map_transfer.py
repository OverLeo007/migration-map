import csv
from collections import Counter
from dataclasses import replace

import pytest

from src.migration_map.local.independent import dataset, example
from src.migration_map.local.transfer import Layout, adapt, combine, read_csv
from src.migration_map.storage import load_json, save_json


def test_both_formats_have_the_same_rows_and_populations(tmp_path):
    settings = example(tmp_path)
    entries = load_json(settings)
    original, _, totals = dataset(settings)
    assert totals["months"] == ["2025-10"]
    assert totals["texts"] == totals["records"] == 288
    assert not totals["assumedMirror"] and totals["maxPairOverlap"] == 0
    for delivery in entries:
        save_json(tmp_path / "one.json", [delivery])
        one, _, stats = dataset(tmp_path / "one.json")
        assert one.texts == original.texts and stats == totals
        assert one.rows.drop(columns="batch").equals(
            original.rows.drop(columns="batch")
        )
    save_json(tmp_path / "both.json", [{**e, "kind": "independent"} for e in entries])
    combined, _, stats = dataset(tmp_path / "both.json")
    assert stats["records"] == 576 and stats["texts"] == 288
    assert combined.rows["all"].sum() == 576
    assert combined.rows["exact"].sum() == combined.rows["mirror"].sum() == 288


def test_format_utc_replay_and_independent_batches(tmp_path):
    a = {
        "datetime": "2025-11-01T04:30:00+07:00",
        "author": "Максим",
        "group": "Пример",
        "comment": "Где найти\nпекарню?",
    }
    b = {
        "date": "2025-10-31T21:30:00Z",
        "user": "Максим",
        "chat": "Пример",
        "text": "Где найти\nпекарню?",
    }
    layouts = [Layout(), Layout(time="date", author="user", group="chat", body="text")]
    data = []
    for i, rec in enumerate((a, b)):
        path = tmp_path / f"{i}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rec)
            writer.writeheader()
            writer.writerow(rec)
        data.append(list(read_csv(path, "telegram", "same", layouts[i])))
    assert data[0] == data[1] and data[0][0].month == "2025-10"
    assert data[0][0].event == data[1][0].event
    totals = lambda batches: Counter(
        (m.month, m.normalized) for _, _, m in combine(batches)
    )
    x = ("A", "snapshot", data[0])
    y = ("B", "snapshot", data[1])
    assert totals([x]) == totals([y]) == totals([x, y, x])
    assert len(combine([x, ("B", "independent", data[1])])) == 2
    assert len(combine([x, ("B", "snapshot", data[1] * 2)])) == 2
    assert len(combine([("A", "independent", data[0])] * 2)) == 1
    assert (
        len(combine([("A", "independent", data[0]), ("B", "independent", data[1])]))
        == 2
    )
    assert (
        len(combine([x, ("B", "snapshot", [replace(data[0][0], scope="other")])])) == 2
    )


def test_stable_ids_and_fallback_uses_uncleaned_text():
    fields = {
        "datetime": "2025-10-31T21:30:00Z",
        "author": "Вася",
        "group": "Дом",
        "comment": "Куда пойти?",
    }
    a = adapt(fields, "telegram", "one")
    b = replace(a, body=a.body.upper())
    assert a.normalized == b.normalized and a.event != b.event
    assert a.event != replace(a, platform="youtube").event
    assert a.event != replace(a, author="").event
    a, b = replace(a, message_id="1"), replace(b, message_id="1")
    assert a.event == b.event and a.event != replace(a, group="two").event
    with pytest.raises(ValueError, match="Conflicting"):
        combine([("a", "snapshot", [a]), ("b", "snapshot", [b])])
    with pytest.raises(ValueError):
        adapt(fields, "unknown", "one")
    with pytest.raises(ValueError):
        adapt(dict(fields, datetime="2025-10-01"), "telegram", "one")
