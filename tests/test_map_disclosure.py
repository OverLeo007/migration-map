from src.migration_map.local.disclosure import audit_partition, merge_small
from src.migration_map.local.private import author_value


def test_nested_release_must_check_difference_and_empty_author():
    periods = ["m"] * 40
    labels = [0] * 20 + [-1] * 20
    kept = [True] * 10 + [False] * 10 + [True] * 10 + [False] * 10
    actors = [str(i) for i in range(40)]
    actors[12] = "  "
    report = audit_partition(periods, labels, kept, actors, [])
    assert report["minimum"] == 9 and report["failedByMode"] == {
        "all": 0,
        "mirror": 0,
        "difference": 1,
    }
    assert merge_small(periods, labels, kept, actors, [])[-1]["failed"] == 0
    assert author_value(" Ａ ") == author_value("a")


def test_cross_release_intersections_and_residual():
    periods = ["m"] * 80
    labels = [0] * 40 + [-1] * 40
    kept = ([True] * 20 + [False] * 20) * 2
    actors = [str(i) for i in range(80)]
    previous = [([0] * 19 + [1]) * 2 + ([1] * 19 + [0]) * 2]
    assert not audit_partition(periods, labels, kept, actors, [])["failed"]
    assert audit_partition(periods, labels, kept, actors, previous)["minimum"] == 1
    assert audit_partition(periods, labels, [True] * 80, actors, [])["minimum"] == 0
