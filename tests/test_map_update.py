import numpy as np
from sklearn.preprocessing import normalize

from src.migration_map.local.naming import generate, valid_answer
from src.migration_map.local.update import (
    apply_fixed,
    discover,
    fit_rule,
    lineage,
    predict,
)


def test_new_group_both_inside_and_outside_and_no_spurious_group():
    rng = np.random.default_rng(42)

    def cloud(center, n, sigma):
        return normalize(np.asarray(center) + rng.normal(0, sigma, (n, len(center))))

    base = np.vstack([cloud([1, 0, 0, 0], 120, 0.035), cloud([0, 1, 0, 0], 120, 0.035)])
    ordinary = cloud([1, 0, 0, 0], 45, 0.035)
    inside = cloud([1, 0, 0.65, 0], 30, 0.01)
    outside = cloud([0, 0, 0, 1], 30, 0.01)
    x = np.vstack([base, ordinary, inside, outside])
    anchors = np.full(len(x), -2)
    anchors[:120] = 0
    anchors[120:240] = 1
    groups, centers, _ = fit_rule(base, anchors[:240])
    rule = (groups, centers, np.array([0.7, 0.7]))
    y = apply_fixed(x, np.arange(len(x)), anchors, rule)
    assert (y[240:315] == 0).all() and (y[315:] == -1).all()
    assert np.array_equal(y[240:], predict(x[240:], rule))
    without = discover(x, y, np.arange(240), np.arange(240, 285))
    assert not (without[0][1] >= 0).any()
    both = discover(x, y, np.arange(240), np.arange(240, len(x)))
    assert (both[-1][1] >= 0).sum() == 30
    assert (both[0][1] >= 0).sum() == 30
    assert np.array_equal(both[0][0][both[0][1] >= 0], np.arange(285, 315))
    assert np.all(predict(x, fit_rule(base, np.full(240, -1))) == -1)


def test_lineage_and_rename():
    a = np.repeat(np.arange(2), 4)
    b = np.repeat(np.arange(4), 2)
    x = np.repeat(np.eye(2), 4, axis=0)
    assert all(e["split"] and not e["merge"] for e in lineage(a, b, x))
    assert all(e["merge"] and not e["split"] for e in lineage(b, a, x))
    assert [e["stable"] for e in lineage(a, a + 10, x)] == [0, 1]


def test_lineage_with_refusals_and_sparse_labels():
    old = np.array([3, 3, 3, 3, -1, -1, 200])
    new = np.array([9, 9, -1, -1, 9, 9, -1])
    x = np.ones((len(old), 2))
    edges = lineage(old, new, x, minimum=0.5)
    assert len(edges) == 1
    assert edges[0]["stable"] == 3 and edges[0]["new"] == 9
    assert edges[0]["overlap"] == 0.5
    assert not lineage(old, new, x, minimum=0.51)
    assert not lineage(old, np.full_like(new, -1), x)
    assert not lineage(old, np.where(old < 0, 900, -1), x)


def test_naming_rejects_contacts_and_falls_back(tmp_path):
    answer = {
        "title": "Выпечка хлеба",
        "explanation": "Группа о выпечке хлеба и булочек.",
        "uncertain": False,
    }
    assert valid_answer(answer)
    assert not valid_answer(answer, {"хлеба"})
    for name in [
        "Анна",
        "@baker",
        "8 900 000 00 00",
        "https://example.test",
        "Тесто <script>",
    ]:
        assert not valid_answer(dict(answer, title=name))
    assert not valid_answer(dict(answer, uncertain="yes"))
    assert (
        generate(
            tmp_path / "absent", tmp_path / "model", tmp_path, {"words": "пекарня"}
        )
        is None
    )
