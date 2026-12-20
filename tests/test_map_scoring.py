from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.migration_map.bundle import digest
from src.migration_map.local import scoring
from src.migration_map.local.grouping import signature
from src.migration_map.local.review import PARTS, PLAN, WINDOWS
from src.migration_map.storage import save_json
from src.migration_map.vectors import fingerprint


def test_freeze_is_blind_then_holdout_is_single_use(monkeypatch, tmp_path):
    c = SimpleNamespace(
        out=tmp_path,
        ids=np.arange(360),
        weights=np.ones((360, 3), dtype=int),
        texts=["fixture"] * 360,
        meta={"test": 1},
    )
    c.x = np.eye(3)[np.arange(360) % 3]
    review = tmp_path / "review"
    plan = {
        "config": {
            "source": fingerprint(c.meta),
            "protocol": digest(Path("docs/local_review.md")),
        }
    }
    truth = {}
    for i, part in enumerate(PARTS):
        ids = list(range(i * 180, (i + 1) * 180))
        pairs = []
        labels = {}
        for cat, n in PLAN.items():
            for window in WINDOWS:
                for j in range(n):
                    t = len(pairs)
                    step = 1 if t % 2 else 3
                    pairs.append(
                        {
                            "id": str(t),
                            "left": ids[t],
                            "right": ids[t + step],
                            "category": cat,
                            "window": window,
                        }
                    )
                    labels[str(t)] = step == 3
        plan[part] = {"ids": ids, "pairs": pairs}
        truth[part] = labels
    save_json(review / "plan.json", plan)
    (review / "development-filled.csv").write_text("fiction", encoding="utf-8")
    grid = tmp_path / "experiments"
    grid.mkdir()
    cfg = {"method": "louvain"}
    y = np.arange(180) % 3
    save_json(
        grid / "example.json",
        {
            "spec": {"source": fingerprint(plan), "config": cfg},
            "eligible": True,
            "partition": signature(y),
        },
    )
    np.save(grid / "example.npy", y)
    monkeypatch.setattr(
        scoring, "variants", lambda extended=False: [] if extended else [cfg]
    )
    opened = []

    def validated(folder, part):
        if part == "control":
            assert (folder / "selection.json").exists() and (
                folder / "locked.npy"
            ).exists()
        opened.append(part)
        return truth[part]

    monkeypatch.setattr(scoring, "validated", validated)
    assert scoring.prepare_scores(c)["config"] == cfg
    assert opened == ["development"]
    c.meta["test"] = 2
    with pytest.raises(ValueError, match="Corpus or evaluation protocol"):
        scoring.final_scores(c)
    assert opened == ["development"]
    c.meta["test"] = 1
    assert scoring.final_scores(c)
    assert opened == ["development", "control"]
    with pytest.raises(ValueError, match="Already evaluated"):
        scoring.final_scores(c)
    assert len(opened) == 2
