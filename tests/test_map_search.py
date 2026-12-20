import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.migration_map.local.search import Index, rank_fusion, relevance
from src.migration_map.local.server import create_server


def example(tmp_path):
    idx = Index.__new__(Index)
    frame = pd.DataFrame(
        {
            "batch": ["source"] * 7,
            "row_id": list(range(7)),
            "idx": [0, 0, 1, 2, 3, 4, 0],
            "all": [True] * 7,
            "exact": [True] * 7,
            "mirror": [True, False, True, True, True, True, True],
        }
    )
    idx.c = SimpleNamespace(
        out=tmp_path,
        labels=np.array([3, 3, 3, 2, -1]),
        rows=frame,
        texts=[
            "пример слова",
            "пример совета",
            "пример дела",
            "пример работы",
            "совета нет",
        ],
        x=np.array([[1, 0], [0.9, 0.1], [0.5, 0.5], [1, 0], [0.9, 0.1]], np.float32),
        distance=np.arange(5) / 10,
        meta={"limit": 0.32},
    )
    idx.study = {"terms": {"1": {}}, "threshold": 0.35}
    idx.handles = {}
    idx.distances = idx.c.distance
    idx.allowed = {"пример", "слова", "совета", "дела", "работы", "нет"}
    idx.lexical = None
    idx.version = "demo-1"
    idx.frames = {("telegram", "2025-11"): frame.iloc[:-1]}
    idx.topics = {"t03": [3], "t02": [2], "unassigned": [-1]}
    idx.leaves = {"t03": 3, "t02": 2, "unassigned": -1}
    idx.questions = np.array([1, 1, -1, -1, -1])
    return idx, {
        "platform": "telegram",
        "month": "2025-11",
        "mode": "all",
        "topic": "t03",
    }


def test_scope_and_self_removal(tmp_path):
    idx, f = example(tmp_path)
    results = idx.browse(f)
    token = results["items"][0]["ref"]
    assert results["total"] == 3 and results["messages"] == 4
    assert idx.browse(f, copies=token)["total"] == 2
    for m in ["tfidf", "minilm", "hybrid"]:
        rows = idx.browse(f, similar=token, method=m)["items"]
        assert len(rows) == 2 and all(
            r["preview"] != "пример слова" and r["cluster"] == 3 for r in rows
        )
    assert idx.browse(dict(f, mode="mirror"))["messages"] == 3
    assert idx.browse(dict(f, question=-1))["messages"] == 1
    assert idx.browse(dict(f, topic="unassigned"))["messages"] == 1
    for altered in [
        dict(f, platform="youtube"),
        dict(f, month="2025-10"),
        dict(f, topic="t02"),
        dict(f, mode="mirror"),
    ]:
        with pytest.raises(ValueError):
            idx.reveal(altered, token)


def test_proposals_are_versioned(tmp_path):
    idx, f = example(tmp_path)
    token = idx.browse(f)["items"][0]["ref"]
    for scope in ("node", "text", "occurrence"):
        idx.propose(f, token, scope, "t02")
    edits = [
        json.loads(path.read_bytes())
        for path in (tmp_path / "proposals").glob("*.json")
    ]
    assert len(edits) == 3 and all(idx.applicable(e) for e in edits)
    idx.version = "demo-2"
    assert not any(idx.applicable(e) for e in edits)
    assert rank_fusion([[0, 1, 2], [2, 1, 3]]) == [2, 1, 0, 3]
    assert (
        relevance(
            [{"tfidf": ["a"], "minilm": ["b"], "hybrid": ["b", "a"]}], {"a": 0, "b": 1}
        )["tfidf"]["empty"]
        == 1
    )


def test_loopback_rejects_untrusted_access_and_does_not_log(tmp_path, capsys):
    idx, f = example(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_bytes(b"fixture")
    server, url = create_server(idx, tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base, token = url.split("#")
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps(
        {
            "action": "browse",
            "filters": f,
            "options": {"method": "tfidf", "query": "secretTest"},
        }
    ).encode()
    headers = {
        "Content-Type": "application/json",
        "Origin": base.rstrip("/"),
        "X-Local-Session": token,
    }
    try:
        for overrides in [
            {"Origin": "https://invalid.invalid"},
            {"Host": "wrong"},
            {"X-Local-Session": "no"},
        ]:
            req = urllib.request.Request(
                base + "api", data=body, headers={**headers, **overrides}
            )
            with pytest.raises(urllib.error.HTTPError) as err:
                http.open(req, timeout=5)
            assert err.value.code == 403
        req = urllib.request.Request(base + "api", data=body, headers=headers)
        with http.open(req, timeout=5) as response:
            assert response.headers["Cache-Control"] == "no-store"
            assert json.load(response)["total"] == 0
        with pytest.raises(urllib.error.HTTPError):
            http.open(base + "locations.parquet", timeout=5)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert "secretTest" not in str(capsys.readouterr())
