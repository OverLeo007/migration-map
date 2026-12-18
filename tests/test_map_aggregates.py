from pathlib import Path

import pytest

from src.migration_map.aggregates import AREAS, LEAVES, MONTHS, export_summary, summary
from src.migration_map.contract import canonical, validate


def fixtures():
    cells, support = [], {}
    labels = dict.fromkeys([*AREAS, *LEAVES], "Тест")
    for month in MONTHS:
        for platform, mode, n in (
            ("telegram", "all", 28),
            ("telegram", "mirror", 17),
            ("youtube", "all", 1),
        ):
            leaf = dict.fromkeys(LEAVES, n)
            # The small leaves are deliberately absent from the allowed YouTube partitions.
            roots = {
                area: (len(ids) * n if platform == "telegram" else 23)
                for area, (_, ids) in AREAS.items()
            }
            row = {
                "platform": platform,
                "mode": mode,
                "month": month,
                "total": sum(roots.values()) + max(n, 12),
                "unassigned": max(n, 12),
                "counts": {**roots, **leaf},
                "comment": "never export",
            }
            cells.append(row)
            for topic, amount in {
                **(leaf if platform == "telegram" else roots),
                "unassigned": row["unassigned"],
            }.items():
                support[platform, mode, month, topic] = (amount, 10)
                if mode == "mirror":
                    support[platform, "difference", month, topic] = (11, 10)
    return cells, support, labels


def test_only_safe_partitions_are_serialized():
    data = summary(*fixtures())
    assert len(data["series"]) == 21
    assert b"never export" not in canonical(data)
    for row in data["series"]:
        assert set(row["counts"]) == set(
            LEAVES if row["platform"] == "telegram" else AREAS
        )
        assert set(row) == {
            "platform",
            "mode",
            "month",
            "total",
            "counts",
            "partial",
            "unassigned",
        }
        assert row["mode"] == "all" or (row["platform"], row["mode"]) == (
            "telegram",
            "mirror",
        )
    assert all(set(t) == {"id", "parent", "title", "x", "y"} for t in data["topics"])
    with pytest.raises(ValueError):
        validate(data, public=True)


@pytest.mark.parametrize(
    "mode,topic",
    [
        ("all", "t02"),
        ("mirror", "unassigned"),
        ("difference", "t03"),
        ("difference", "unassigned"),
    ],
)
def test_small_or_missing_partition_blocks_the_whole_export(tmp_path, mode, topic):
    rows, support, labels = fixtures()
    key = "telegram", mode, MONTHS[-1], topic
    support[key] = support[key][0], 9
    path = tmp_path / "index.html"
    with pytest.raises(ValueError, match="support"):
        export_summary(Path("unused"), path, rows, support, labels)
    assert not path.exists()
    del support[key]
    with pytest.raises(ValueError, match="support"):
        summary(rows, support, labels)


def test_inconsistent_totals_and_unapproved_labels_are_rejected():
    rows, support, labels = fixtures()
    with pytest.raises(ValueError):
        summary(rows, support, {**labels, "t00": "@contact"})
    with pytest.raises(ValueError):
        summary(rows + rows[:1], support, labels)
    with pytest.raises(ValueError):
        summary(rows[:-1], support, labels)
    rows[-1]["total"] += 1
    with pytest.raises(ValueError, match="denominator"):
        summary(rows, support, labels)
    rows[0]["counts"]["t03"] -= 1
    with pytest.raises(ValueError, match="support"):
        summary(rows, support, labels)
