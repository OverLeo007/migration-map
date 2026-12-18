"""Small invented data only. No weights, network, or GPU needed for this suite."""

from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import sparse

pytest.importorskip("duckdb")

from src.migration_map.annotation import draw_pairs, review_text, same_topic
from src.migration_map.atlas import store_map
from src.migration_map.experiment import choose, evaluate_once
from src.migration_map.inference import predict, selected_model
from src.migration_map.model import (
    Transform,
    assign,
    features,
    nearest,
    save_model,
    statistics,
)
from src.migration_map.research import prepare, render
from src.migration_map.sample import allocate, split_for
from src.migration_map.storage import load_json, require_local, save_json, writer_lock
from src.migration_map.vectors import cached_vectors, fingerprint
from src.migration_map.verify import verify_map
from src.migration_map.warehouse import open_warehouse, period_table

CONFIG = Path(__file__).resolve().parents[1] / "experiments" / "migration_map.yaml"


def source(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["datetime", "author", "group", "comment"])
        out.writerows(rows)
    return {
        "path": str(path),
        "source": "telegram",
        "scope": "local",
        "delivery": "independent",
    }


def test_quotas_splits_and_pairs():
    assert allocate([1, 1, 1], 10) == [1, 1, 1]
    assert allocate([10, 1, 5], 7) == [4, 1, 2]
    with pytest.raises(ValueError):
        allocate([4, 8], 1)
    pairs = draw_pairs(sparse.csr_matrix([[1, 0], [1, 0.1], [0, 1], [0.2, 1]]), 4, 42)
    assert len({key for key, origin in pairs}) == 4
    assert sum(origin == "lexical" for key, origin in pairs) == 2
    assert same_topic(3, 3) and not same_topic(-1, -1) and not same_topic(1, -1)
    assert review_text("=formula@example.org").startswith(
        "'"
    ) and "@" not in review_text("@mail")
    values = ["train word " + str(i) for i in range(400)]
    splits = [split_for(t, 42, [70, 15, 15]) for t in values]
    assert len(set(splits)) == 3 and splits * 2 == [
        split_for(t, 42, [70, 15, 15]) for t in values * 2
    ]


def test_empty_vectors_and_distance_limit():
    centers = np.eye(2)
    measured = nearest(
        sparse.csr_matrix([[0.0, 0.0], [1, 0], [0, 1], [0.5, 0.5]]), centers
    )
    y = assign(measured, 0.5)
    assert y.tolist() == [-1, 0, 1, -1]
    assert assign(measured, measured[1][-1])[-1] == 0
    assert statistics(y, y)["joint"] == 2
    assert statistics(y, y)["coverage"] == 0.5
    with pytest.raises(ValueError):
        assign(measured, float("nan"))


@pytest.mark.parametrize("as_sparse", [True, False])
def test_vector_resume_after_interruption_corruption_and_version_change(
    tmp_path, as_sparse
):
    spec = {"width": 2, "cleaning": "c1", "settings": {"version": 1}}
    texts = ["apple", "pear", "plum", "kiwi", "melon", "pear"]
    calls = []

    def transform(words):
        calls.extend(words)
        a = np.array([[len(w), ord(w[0])] for w in words], dtype=np.float32)
        return sparse.csr_matrix(a) if as_sparse else a

    expected, _ = cached_vectors(tmp_path / "reference", spec, texts, transform, 2)
    root = tmp_path / "work"
    calls.clear()

    def interrupt(_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        cached_vectors(root, spec, texts, transform, 2, after_commit=interrupt)
    original = calls[:]
    path = next(root.rglob("*.parquet"))
    stamp = path.stat().st_mtime_ns
    values, usage = cached_vectors(root, spec, texts, transform, 2)
    assert usage["created"] == 3 and usage["hits"] == 2 and usage["within_batch"] == 1
    assert path.stat().st_mtime_ns == stamp and len(set(calls)) == len(calls) == 5

    def dense(matrix):
        return matrix.toarray() if sparse.issparse(matrix) else matrix

    np.testing.assert_array_equal(dense(values), dense(expected))
    calls.clear()
    path.write_bytes(b"broken")
    recovered, usage = cached_vectors(root, spec, texts, transform, 2)
    assert usage["created"] == 2 and calls == original
    np.testing.assert_array_equal(dense(recovered), dense(expected))
    for change in ({"cleaning": "other"}, {"settings": {"version": 2}}):
        _, usage = cached_vectors(root, {**spec, **change}, texts, transform, 2)
        assert usage["hits"] == 0 and usage["created"] == 5


def test_select_only_common_candidate_then_lock_test(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["method"]["candidates"] = [3, 4]
    data = {
        name: {
            "results": [
                {"k": 3, "score": 0.9, "cost_seconds": s},
                {"k": 4, "score": 0.8, "cost_seconds": s},
            ]
        }
        for name, s in (("tfidf", 2), ("minilm", 5))
    }
    decision = choose(data, cfg)
    assert decision["method"] == "tfidf" and decision["k"] == 3
    plan = {"parameters": cfg}
    sid = fingerprint(plan)
    save_json(tmp_path / "samples" / sid / "experiment_config.json", plan)
    folder = tmp_path / "experiments" / sid
    save_json(folder / "selection.json", decision)
    save_json(folder / "test.json", {"selection_id": fingerprint(decision)})
    frozen = {"complete": True, "sample_id": sid}
    assert evaluate_once(tmp_path, tmp_path, frozen, cfg)[
        "selection_id"
    ] == fingerprint(decision)
    save_json(folder / "selection.json", {**decision, "k": 4})
    with pytest.raises(ValueError, match="closed"):
        evaluate_once(tmp_path, tmp_path, frozen, cfg)


def test_unknown_snapshots_require_decision(tmp_path):
    row = ["2026-03-04T00:00:00Z", "a", "g", "Invented phrase"]
    files = [
        {**source(tmp_path / f"{i}.csv", [row] * i), "delivery": "unknown"}
        for i in [2, 3]
    ]
    pointer = tmp_path / "maps" / "example" / "current.json"
    save_json(pointer, {"version": 1})
    cutoff = "2026-04-01T00:00:00Z"
    with pytest.raises(ValueError, match="alternatives"):
        prepare(tmp_path, {"inputs": files}, ["2026-03"], cutoff)
    result = load_json(next((tmp_path / "audit").glob("unresolved-*")))
    assert (
        result["snapshot"][0]["n_all"] == 3 and result["independent"][0]["n_all"] == 5
    )
    assert not (tmp_path / "input-state.json").exists() and load_json(pointer) == {
        "version": 1
    }
    for item in files:
        item["delivery"] = "snapshot"
    confirmed = prepare(tmp_path, {"inputs": files}, ["2026-03"], cutoff)
    assert confirmed["imported"] == 0


def example(root):
    first = ("2026-03-15T01:00:00Z", "x", "A", "price for apples")
    second = ("2026-04-12T03:00:00Z", "y", "B", "delivery by bike")
    rows = [
        first,
        first,
        (*first[:2], "B", first[3]),
        second,
        (*second[:3], first[3]),
        (*second[:3], "unknown phrase"),
    ]
    state = prepare(
        root,
        {"inputs": [source(root / "mock.csv", rows)]},
        ["2026-03", "2026-04"],
        "2026-04-01T00:00:00Z",
    )
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["method"]["tfidf"].update(min_df=1, max_df=1.0)
    sid = "example-sample"
    folder = root / "experiments" / sid / "tfidf"
    train = [first[3], second[3]]
    spec = features(
        "tfidf", cfg, state["inputs"][0]["config"]["cleaning"], folder, train, {}
    )
    matrix = Transform(root, root, folder, spec, "cpu").encode(train)
    record = save_model(folder, spec, matrix.toarray(), 0.05, 42, sid)
    choice = {
        "method": "tfidf",
        "k": 2,
        "selected": {"tfidf": {"runs": [{"model": record}]}},
    }
    save_json(folder.parent / "selection.json", choice)
    save_json(root / "sample.json", {"sample_id": sid})
    labels = {
        "model": record["id"],
        "project_id": "fiction",
        "groups": [
            {
                "id": "food",
                "title": "Shopping",
                "topics": [[0, "Cost", "How much is a basket?"]],
            },
            {
                "id": "bike",
                "title": "Trucks",
                "topics": [[1, "Delivery", "When does the bike arrive?"]],
            },
        ],
    }
    return labels, state, load_json(root / "audit" / "pair.json")


def test_incremental_atlas_same_as_union_and_old_snapshot_retained(tmp_path):
    labels, state, pair = example(tmp_path)
    base = render(tmp_path, tmp_path, ["2026-03"], [], labels)
    updated = render(
        tmp_path, tmp_path, ["2026-04"], ["2026-03"], labels, check_union=True
    )
    pointer = tmp_path / "maps" / "fiction" / "current.json"
    assert updated["map"] == base["map"] and updated["run"] != base["run"]
    assert load_json(pointer.with_name("previous.json")) == base
    assert load_json(pointer) == updated
    atlas = load_json(tmp_path / updated["path"] / "map.json")
    assert [r["total"] for r in atlas["series"]] == [3, 2, 1, 0, 0, 0, 3, 3, 3, 0, 0, 0]
    assert atlas["series"][6]["unassigned"] == 1
    stamp = pointer.stat().st_mtime_ns
    assert render(tmp_path, tmp_path, ["2026-04"], ["2026-03"], labels) == updated
    report = load_json(tmp_path / "audit" / ("render-" + updated["run"] + ".json"))
    assert [s["new_vectors"] + s["new_assignments"] for s in report["assignments"]] == [
        0,
        0,
    ]
    assert stamp == pointer.stat().st_mtime_ns
    changed = deepcopy(labels)
    changed["groups"][1]["title"] = "Bikes"
    alternative = render(
        tmp_path, tmp_path, ["2026-04"], ["2026-03"], changed, activate=False
    )
    assert updated["map"] != alternative["map"] and load_json(pointer) == updated
    with pytest.raises(ValueError, match="disjoint"):
        render(tmp_path, tmp_path, ["2026-04"], ["2026-04"], labels)
    folder, data, centers = selected_model(
        tmp_path, load_json(tmp_path / "sample.json")
    )
    with open_warehouse(tmp_path, state) as db:
        period = period_table(db, pair, ["2026-03", "2026-04"], tmp_path, state)
    matches, _ = predict(tmp_path, tmp_path, folder, data, centers, period)
    atlas["series"][0].update(counts={"t00": 2, "t01": 1})
    with pytest.raises(ValueError, match="Independent"):
        verify_map(tmp_path, state, pair, data, atlas, [matches])
    proof = load_json(tmp_path / updated["path"] / "verification.json")
    with pytest.raises(ValueError, match="not verified"):
        store_map(tmp_path, atlas, {"topics": atlas["topics"]}, proof, activate=True)
    (folder / data["centers"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Damaged"):
        render(tmp_path, tmp_path, ["2026-04"], ["2026-03"], labels)
    assert load_json(pointer) == updated


def test_exclusive_local_writer_and_git_guard(tmp_path):
    with writer_lock(tmp_path), pytest.raises(RuntimeError), writer_lock(tmp_path):
        pass
    with writer_lock(tmp_path):
        pass
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="outside Git"):
        require_local(tmp_path / "demo")
