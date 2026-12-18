from __future__ import annotations

import csv
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from src.migration_map.ingest import Delivery, import_config, import_csv
from src.migration_map.storage import load_json
from src.migration_map.warehouse import (
    balances,
    discover_pair,
    install_pair,
    open_warehouse,
    period_table,
)

ROW = ("2026-03-01T04:12:07Z", "actor", "one", "Invented text")


def make(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["datetime", "author", "group", "comment"])
        writer.writerows(rows)
    return path


def test_rejections_multiline_and_utc(tmp_path):
    p = make(
        tmp_path / "events.csv",
        [
            ("01.02.2026 01:00:00 UTC+07:00", "x", "a", "A field\non two lines"),
            ("bad-time", "x", "a", "x"),
            ("missing", "fields"),
            (*ROW[:3], "www.example.com"),
            (*ROW[:3], ""),
        ],
    )
    result = import_csv(tmp_path, Delivery(p, "telegram", "first"), size=2)
    assert result["rows"] == 5
    assert result["balance"] == {
        "accepted": 1,
        "parse_time": 1,
        "parse_fields": 1,
        "clean_short": 1,
        "clean_empty": 1,
    }
    with open_warehouse(tmp_path, {"inputs": [result]}, unknown="independent") as db:
        assert db.execute(
            "select month,normalized from records where reason is null"
        ).fetchall() == [("2026-01", "a field on two lines")]


@pytest.mark.parametrize(
    "kind,total", [("snapshot", 3), ("independent", 5), ("unknown", None)]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_delivery_semantics_and_alias(tmp_path, kind, total, reverse):
    inputs = [
        {
            "path": str(make(tmp_path / f"part{n}.csv", [ROW] * n)),
            "source": "telegram",
            "scope": "one",
            "delivery": kind,
        }
        for n in (2, 3)
    ]
    inputs[0]["path"] = str(Path(inputs[0]["path"]).resolve())
    clone = make(tmp_path / "copy.csv", [ROW] * 2)
    config = {"inputs": inputs[::-1] if reverse else inputs}
    result = import_config(config, tmp_path)
    assert result["imported"] == 5
    config["inputs"].append({**inputs[0], "path": str(clone)})
    repeated = import_config(config, tmp_path)
    assert repeated["imported"] == 0 and result["dataset_id"] == repeated["dataset_id"]
    choices = [(None, total)] if total else [("snapshot", 3), ("independent", 5)]
    if not total:
        with pytest.raises(ValueError):
            open_warehouse(tmp_path, result)
    for choice, expected in choices:
        with open_warehouse(tmp_path, result, unknown=choice) as db:
            install_pair(db, None)
            balance = balances(db)[0]
            assert (
                balance["n_all"] == expected
                and balance["n_exact"] == balance["n_mirror"] == 1
            )
            if not total:
                with pytest.raises(ValueError):
                    period_table(db, None, ["2026-03"], tmp_path, result)


def test_two_quote_styles_and_bad_row(tmp_path):
    p = tmp_path / "renamed.csv"
    p.write_text(
        "datetime,author,group,comment\n"
        '"2026-03-01T04:12:07Z,x,g,""With, comma"""\n'
        "2026-03-01T04:12:07Z,x,g,Plain text\nshort,row\n",
        encoding="utf-8",
    )
    result = import_csv(tmp_path, Delivery(p, "youtube", "two"))
    assert result["balance"] == {"accepted": 2, "parse_fields": 1}


def test_mirror_preserves_exclusive_triples_and_outsiders(tmp_path):
    p = make(
        tmp_path / "events.csv",
        [
            ROW,
            ROW,
            (*ROW[:2], "two", ROW[3]),
            (*ROW[:3], "just one"),
            (*ROW[:2], "two", "just two"),
            (*ROW[:2], "three", "not in pair"),
        ],
    )
    data = import_config(
        {
            "inputs": [
                {
                    "path": p,
                    "source": "telegram",
                    "scope": "one",
                    "delivery": "snapshot",
                }
            ]
        },
        tmp_path,
    )
    with open_warehouse(tmp_path, data) as db:
        pair = discover_pair(db)
        assert pair["common"] == pair["lhs_only"] == pair["rhs_only"] == 1
        assert pair["union"] == 3
        state = period_table(db, pair, ["2026-03"], tmp_path, data)
        assert state["parts"][0]["counts"] == [
            {"platform": "telegram", "n_all": 6, "n_exact": 5, "n_mirror": 4}
        ]


def test_recover_interrupted_part_keep_good_parts(tmp_path, monkeypatch):
    from src.migration_map import ingest

    p = make(tmp_path / "events.csv", [ROW] * 7)
    delivery = Delivery(p, "telegram", "zone", "independent")
    expected = import_csv(tmp_path / "baseline", delivery, size=3)
    root = tmp_path / "resumed"
    original = ingest.pq.write_table

    def interrupt(table, tmp, **kwargs):
        if tmp.name == "00001.parquet.part":
            tmp.write_bytes(b"partial")
            raise OSError("test interruption")
        original(table, tmp, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ingest.pq, "write_table", interrupt)
        with pytest.raises(OSError):
            import_csv(root, delivery, size=3)
    meta = load_json(next(root.rglob("run_manifest.json")))
    assert not meta["complete"] and len(meta["parts"]) == 1
    ready = root / meta["parts"][0]["path"]
    stamp = ready.stat().st_mtime_ns
    result = import_csv(root, delivery, size=3)
    assert result["reused_parts"] == 1 and ready.stat().st_mtime_ns == stamp
    assert result["parts"] == expected["parts"]
    ready.write_bytes(b"corrupt")
    recovered = import_csv(root, delivery, size=3)
    assert recovered["reused_parts"] == 2 and recovered["parts"] == expected["parts"]
