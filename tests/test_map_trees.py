import numpy as np
import pytest

from src.migration_map.local.expert import ROUTES, link_context, score, sheet
from src.migration_map.local.review import write_sheet
from src.migration_map.local.trees import (
    branches_agglomerative,
    leaf_numbers,
    make_nodes,
    order_nodes,
    reproducibility,
    rollup,
    validate_export,
)
from src.migration_map.storage import save_json


def test_one_empty_and_many():
    for classes in [[], [0], list(range(15))]:
        nodes = make_nodes(classes, [], {})
        order = order_nodes(nodes, classes)
        counts, rest = rollup(order, {-1: 1, **{k: 1 for k in classes}})
        assert sum(counts.values()) == len(classes)
        assert not any(rest.values())
        if nodes:
            nodes[0]["title"] = "Новое название"
        assert order_nodes(nodes, classes) == order


def test_nested_totals_reject_cycles_gaps_unknowns_and_duplicates():
    clusters = [0, 1, 2, 3]
    groups = [frozenset([0, 1]), frozenset([0, 1, 2])]
    nodes = make_nodes(clusters, groups, {})
    order = order_nodes(nodes, clusters)
    root = nodes[-1]["id"]
    inner = nodes[-2]["id"]
    counts, residual = rollup(
        order, {0: 2, 1: 3, 2: 4, 3: 5, -1: 2}, {inner: 6, root: 1}
    )
    assert counts[root] == 16 and counts[inner] == 11
    data = {
        "formatVersion": 2,
        "clusters": clusters,
        "nodes": nodes,
        "series": [
            {
                "month": "2025-11",
                "platform": "telegram",
                "mode": "all",
                "counts": counts,
                "residual": residual,
                "total": 23,
                "unassigned": 2,
            }
        ],
    }
    validate_export(data)
    with pytest.raises(ValueError, match="Missing slice"):
        validate_export(data, [])
    with pytest.raises(ValueError, match="Unexpected node"):
        order_nodes([dict(nodes[0], unexpected="private"), *nodes[1:]], clusters)
    counts[root] += 1
    with pytest.raises(ValueError):
        validate_export(data)
    for bad in [
        nodes[:-1],
        [*nodes, nodes[0]],
        [*nodes[:-1], dict(nodes[-1], parent=inner)],
        [*nodes[:-1], dict(nodes[-1], parent="none")],
        [dict(nodes[0], cluster=2), *nodes[1:]],
    ]:
        with pytest.raises(ValueError):
            order_nodes(bad, clusters)
    with pytest.raises(ValueError):
        rollup(order, {5: 1})
    with pytest.raises(ValueError):
        make_nodes(clusters, [frozenset([0, 1]), frozenset([1, 2])], {})


def test_branch_reproducibility_and_shared_noise():
    x = np.array([[1, 0.1], [1, 0.15], [1, 0.2], [0, 1], [0, 2]])
    y = np.array([0, 0, 1, 2, -1])
    groups = branches_agglomerative(x, y)
    assert groups == {frozenset([0, 1])}
    assert reproducibility(y, groups, y + 1, [{1, 2}])[0] == 1
    assert reproducibility(y, groups, y, [])[0] == 0


def test_blind_context_and_navigation_numbers(tmp_path):
    nodes = make_nodes([2, 4, 8], [frozenset([2, 4])], {})
    tree = {"nodes": nodes, "version": "demo", "clusters": [2, 4, 8]}
    examples = {k: {"center": [str(k)], "boundary": []} for k in tree["clusters"]}
    context = link_context(tree, examples)
    assert context[("demo", "g2")] == ("'2", "'4")
    assert context[("demo", "g4")] == ("'4", "'2")
    numbers = leaf_numbers(tree)
    assert set(numbers.values()) == {1, 2, 3}
    nodes[0]["title"] = "Иное название"
    nodes.reverse()
    assert leaf_numbers(tree) == numbers
    fields = ["Вид", "'Вымышленная реплика"]
    routes = sheet(
        tmp_path, "routes", ROUTES, [("demo", numbers["g2"], fields + ["", ""])]
    )
    save_json(
        tmp_path / "tasks.json",
        {"trees": {"demo": "Вид"}, "routes": routes, "limits": {"demo": 3}},
    )
    write_sheet(
        tmp_path / "routes-filled.csv",
        ROUTES,
        [["E0001", *fields, str(numbers["g2"]), "2,5"]],
    )
    assert score(tmp_path)["routes"]["Вид"] == {"n": 1, "rate": 1, "medianSeconds": 2.5}
    save_json(
        tmp_path / "tasks.json",
        {
            "trees": {"demo": "Вид"},
            "routes": {"E0001": ["demo", numbers["g4"]]},
            "limits": {"demo": 3},
        },
    )
    assert score(tmp_path)["routes"]["Вид"]["rate"] == 0
