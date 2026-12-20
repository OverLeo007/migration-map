"""Read the pinned MVP without modifying its tables, cache, labels or active map."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..bundle import digest
from ..contract import MODES, validate
from ..inference import assignments, selected_model
from ..model import assign, nearest
from ..storage import compatible, load_json, require_local, save_json
from ..vectors import fingerprint, text_key
from ..warehouse import install_pair, open_warehouse

MONTHS = ("2025-10", "2025-11")
PILOT = 3
SEED = 42


def check(ok, message="Inconsistent local input"):
    if not ok:
        raise ValueError(message)


def read_vectors(root, spec, keys):
    directory = root / "vectors" / fingerprint(spec)
    cache = load_json(directory / "run_manifest.json")
    check(cache["descriptor"] == spec)
    index = {k: i for i, k in enumerate(keys)}
    result = np.empty((len(keys), spec["width"]), dtype=np.float32)
    found = np.zeros(len(keys), dtype=bool)
    for part in cache["parts"]:
        check(compatible(root, part, {"model": fingerprint(spec)}))
        tab = pq.read_table(root / part["path"], columns=["key", "vector"])
        names = tab["key"].to_pylist()
        check(fingerprint(names) == part["input"])
        take = [i for i, k in enumerate(names) if k in index]
        ids = [index[names[i]] for i in take]
        check(not found[ids].any() and len(set(ids)) == len(ids))
        found[ids] = True
        result[ids] = (
            tab["vector"]
            .combine_chunks()
            .values.to_numpy()
            .reshape(len(names), -1)[take]
        )
    check(found.all() and np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5))
    return result


def compare_csv(path, atlas):
    lookup = {
        (r["month"], r["mode"]): r
        for r in atlas["series"]
        if r["platform"] == "telegram"
    }
    names = dict(
        zip(("Все записи", "Без точных копий", "С учётом зеркала"), MODES, strict=True)
    )
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream, delimiter=";"):
            if (
                r["Месяц UTC"] not in MONTHS
                or r["Площадка"] != "Telegram"
                or r["Подтема"] != "Деньги и обмен"
            ):
                continue
            key = r["Месяц UTC"], names[r["Повторы"]]
            ref = lookup[key]
            check(
                key not in seen
                and (int(r["Сообщения"]), int(r["Знаменатель"]), int(r["Без темы"]))
                == (ref["counts"]["t03"], ref["total"], ref["unassigned"]),
                "CSV disagrees with active map",
            )
            seen.add(key)
    check(len(seen) == 6)


def check_slices(rows, labels, atlas):
    for cell in atlas["series"]:
        frame = rows[
            (rows.platform == cell["platform"])
            & (rows.month == cell["month"])
            & rows[cell["mode"]]
        ]
        cls = labels[frame.idx]
        check(len(cls) == cell["total"] and (cls == -1).sum() == cell["unassigned"])
        check(all((cls == int(k[1:])).sum() == n for k, n in cell["counts"].items()))


def prepare(root: Path, slices: Path):
    out = require_local(root / "next")
    pin = load_json(root / "maps/migration-map/current.json")
    atlas_path = root / pin["path"] / "map.json"
    check(digest(atlas_path) == pin["files"]["map.json"])
    atlas = load_json(atlas_path)
    validate(atlas)
    compare_csv(slices, atlas)
    state = load_json(root / "input-state.json")
    sample = load_json(root / "sample.json")
    _, model, centers = selected_model(root, sample)
    merged = load_json(root / "assigned-merged.json")
    period = load_json(root / "periods" / merged["period"] / "run_manifest.json")[
        "config"
    ]
    check(model["model_id"] == merged["model"] == pin["model"])
    check(
        state["dataset_id"] == period["dataset_id"]
        and fingerprint(period) == merged["period"]
    )
    source = {
        "pin": pin,
        "period": merged["period"],
        "inputs": fingerprint(state),
        "version": 1,
    }
    if (out / "index.json").exists():
        check(
            load_json(out / "index.json")["source"] == source,
            "Use a fresh output directory for a changed study",
        )
        corpus = Corpus(out)
        check_slices(corpus.rows, corpus.labels, atlas)
        return
    saved = assignments(root, merged)
    keys = sorted(saved)
    labels = np.array([saved[k] for k in keys], dtype=np.int32)
    vectors = read_vectors(root, model["features"], keys)
    measured = nearest(vectors, centers)
    check(
        np.array_equal(assign(measured, model["limit"]), labels),
        "MVP prediction changed",
    )
    db = open_warehouse(root, state)
    install_pair(db, period["pair"])
    frame = db.execute(
        """
        SELECT platform, month, batch, row_id, in_pair, normalized, true AS "all",
           row_number() OVER (PARTITION BY platform,exact_key ORDER BY batch,row_id)=1 AS exact,
           row_number() OVER (PARTITION BY platform,mirror_key ORDER BY batch,row_id)=1 AS mirror
        FROM keyed WHERE reason IS NULL AND month IN (SELECT unnest(?))
        ORDER BY platform,month,batch,row_id
    """,
        [period["months"]],
    ).df()
    db.close()
    strings = {text_key(t): t for t in frame.normalized.unique()}
    check(strings.keys() == saved.keys(), "Occurrence set differs from map")
    texts = [strings[k] for k in keys]
    frame["idx"] = (
        frame.pop("normalized").map({t: i for i, t in enumerate(texts)}).astype("int32")
    )
    check_slices(frame, labels, atlas)
    frame.to_parquet(out / "occurrences.parquet", index=False, compression="zstd")
    pd.DataFrame(
        {"text": texts, "cluster": labels, "distance": measured[1]}
    ).to_parquet(out / "texts.parquet", index=False, compression="zstd")
    np.save(out / "vectors.npy", vectors, allow_pickle=False)
    save_json(
        out / "index.json",
        {
            "source": source,
            "limit": model["limit"],
            "features": model["features"],
            "files": {
                f: digest(out / f)
                for f in ("texts.parquet", "occurrences.parquet", "vectors.npy")
            },
            "cleaning": period["cleaning"],
            "months": period["months"],
            "slices": len(atlas["series"]),
        },
    )
    print(
        "verified occurrences, unique texts, slices, CSV:",
        len(frame),
        len(keys),
        len(atlas["series"]),
        6,
    )


class Corpus:
    def __init__(self, out: Path):
        self.out = require_local(out)
        self.root = out.parent
        self.meta = load_json(out / "index.json")
        pin = self.meta["source"]["pin"]
        check(
            pin == load_json(self.root / "maps/migration-map/current.json"),
            "Active map changed",
        )
        check(all(digest(out / f) == sha for f, sha in self.meta["files"].items()))
        path = self.root / pin["path"] / "map.json"
        check(digest(path) == pin["files"]["map.json"])
        self.atlas = load_json(path)
        self.rows = pd.read_parquet(out / "occurrences.parquet")
        data = pd.read_parquet(out / "texts.parquet")
        self.labels = data.cluster.to_numpy()
        self.distance = data.distance.to_numpy()
        self.texts = data.text.tolist()
        self.x = np.load(out / "vectors.npy", mmap_mode="r", allow_pickle=False)
        self.slice = self.rows[
            (self.rows.platform == "telegram") & self.rows.month.isin(MONTHS)
        ]
        self.pilot = self.slice[self.labels[self.slice.idx] == PILOT]
        self.ids = np.unique(self.pilot.idx)
        self.weights = np.stack(
            [
                np.bincount(self.pilot.loc[self.pilot[m], "idx"], minlength=len(data))[
                    self.ids
                ]
                for m in MODES
            ],
            axis=1,
        )

    def inputs(self):
        state = load_json(self.root / "input-state.json")
        check(fingerprint(state) == self.meta["source"]["inputs"])
        return {
            entry["config"]["sha256"]: (
                Path(entry["input_path"]),
                entry["config"]["source"],
            )
            for entry in state["inputs"]
        }


if __name__ == "__main__":
    prepare(Path("../map-work/private").resolve(), Path("../Research/Срезы.csv"))
