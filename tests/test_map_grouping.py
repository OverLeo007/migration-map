from types import SimpleNamespace

import numpy as np
import pytest

from src.migration_map.local.grouping import (
    agreement,
    labels_summary,
    signature,
    stability,
    variants,
)
from src.migration_map.local.review import PRIMARY
from src.migration_map.local.scoring import choose, final_scores, macro
from src.migration_map.local.whole import automatic_kmeans, graph


def test_repeated_samples_and_degenerate_stability():
    a = np.array([0, 1, -1, 1, 1])
    b = np.array([1, 0, 1, 0, 0])
    assert signature(a) == signature(np.array([2, 4, -1, 4, 4]))
    assert signature(a) != signature(b)
    score = agreement(a, b)
    assert score["ari"] == 1 and score["joint"] == 0.8
    trial = [(np.arange(len(a)), v) for v in [a, b, a, np.zeros_like(b)]]
    scores = stability(trial)
    assert scores["degenerate"] == 3 and scores["valid"] == 3 and scores["ari"] == 1
    assert len(variants() + variants(True)) == 26
    data = labels_summary(
        a, np.array([[1, 1, 1], [1, 1, 1], [5, 4, 2], [1, 1, 1], [1, 1, 1]])
    )
    assert data["messages"]["all"]["residual"] == 5
    assert data["messages"]["mirror"]["residual"] == 2


def test_selection_guard_and_tie_break(tmp_path):
    with pytest.raises(ValueError, match="Development selection"):
        final_scores(SimpleNamespace(out=tmp_path))
    report = {k: {"n": 5, "positive": 2, "f1": 0.5} for k in PRIMARY}
    assert macro(report) == 0.5
    report["lexical"]["positive"] = 0
    with pytest.raises(ValueError, match="Both classes"):
        macro(report)
    records = [
        {"config": {"method": m}, "eligible": eligible, "macro": f1, "run": m}
        for m, eligible, f1 in [
            ("kmeans", True, 0.72),
            ("louvain", True, 0.74),
            ("hdbscan", False, 0.95),
        ]
    ]
    assert choose(records, 0.55)["run"] == "kmeans"
    assert choose(records, 0.73) is None


def test_block_search_and_no_forced_partition():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    edges, _ = graph(x, 1, "cpu")
    assert edges.diagonal().sum() == 0
    assert list(edges.indices[:2]) == [3, 3]
    assert list(automatic_kmeans(x[:3], 42)[0]) == [-1, -1, -1]
