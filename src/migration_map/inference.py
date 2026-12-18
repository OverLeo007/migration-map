"""Assign equal normalized texts once, independently of monthly occurrence counts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .experiment import result_dir
from .model import Transform, assign, load_model, nearest
from .storage import commit_part, compatible, load_json, require_local, save_json
from .vectors import fingerprint, text_key


def selected_model(root: Path, sample: dict):
    dest = result_dir(root, sample)
    selection = load_json(dest / "selection.json")
    method = selection["method"]
    folder = dest / method
    data, centers = load_model(
        folder, selection["selected"][method]["runs"][0]["model"]
    )
    if (
        data["fit_sample"] != sample["sample_id"]
        or data["features"]["method"] != method
        or data["k"] != selection["k"]
    ):
        raise ValueError("Selected model is not the saved model")
    return folder, data, centers


def texts_for(root: Path, period: dict) -> list[str]:
    if not period["complete"] or fingerprint(period["config"]) != period["id"]:
        raise ValueError("Invalid period manifest")
    texts = set()
    if [p["month"] for p in period["parts"]] != period["config"]["months"]:
        raise ValueError("Incomplete months")
    for p in period["parts"]:
        if not compatible(
            root, p, {"input": period["id"], "cleaning": period["config"]["cleaning"]}
        ):
            raise ValueError("Invalid monthly part")
        data = pq.read_table(root / p["path"], columns=["normalized"])
        if len(data) != p["rows"]:
            raise ValueError("Incomplete monthly weights")
        texts.update(data["normalized"].to_pylist())
    return sorted(texts)


def predict(
    root: Path,
    models: Path,
    folder: Path,
    data: dict,
    centers: np.ndarray,
    period: dict,
    *,
    device="cuda",
    reuse: tuple[dict, ...] = (),
    after_commit=None,
):
    """Reuse identical assignments across deliveries. A separate period can recalculate for comparison."""
    root = require_local(root)
    if period["config"]["cleaning"] != data["features"]["cleaning"]:
        raise ValueError("Model uses different preprocessing")
    strings = texts_for(root, period)
    ident = fingerprint(
        {"period": period["id"], "model": data["model_id"], "assignment_version": 1}
    )
    base = root / "assignments" / ident
    status = base / "run_manifest.json"
    previous = load_json(status) if status.exists() else {}
    common = {"model": data["model_id"], "cleaning": data["features"]["cleaning"]}
    shared = {}
    for earlier in reuse:
        if earlier["model"] != data["model_id"]:
            raise ValueError("Incompatible assignments")
        for key, label in assignments(root, earlier).items():
            if shared.setdefault(key, label) != label:
                raise ValueError("Inconsistent prior assignment")
    known = {text_key(t): t for t in strings}
    if len(known) != len(strings):
        raise ValueError("Inconsistent normalized keys")
    old = {p["first"]: p for p in previous.get("parts", [])}
    chunk = 16384
    plans = []
    missing = []
    usage = {
        "vector_hits": 0,
        "new_vectors": 0,
        "assignment_hits": 0,
        "new_assignments": 0,
        "rows": len(known),
    }
    keys = list(known)
    for start in range(0, len(keys), chunk):
        group = keys[start : start + chunk]
        info = {
            **common,
            "input": period["id"],
            "first": start + 1,
            "last": start + len(group),
            "rows": len(group),
            "keys": fingerprint(group),
            "path": (base / f"{start + 1:08}.parquet").relative_to(root).as_posix(),
        }
        hit = old.get(start + 1)
        if compatible(root, hit, info):
            usage["assignment_hits"] += len(group)
            plans.append((hit, None))
            continue
        plans.append((info, group))
        for key in group:
            if key not in shared:
                missing.append(key)
            else:
                usage["assignment_hits"] += 1
    if missing:
        engine = Transform(root, models, folder, data["features"], device)
        vectors, stats = engine.vectors([known[k] for k in missing])
        usage.update(
            vector_hits=stats["hits"],
            new_vectors=stats["created"],
            new_assignments=len(missing),
        )
        labels = assign(nearest(vectors, centers), data["limit"])
        shared.update(zip(missing, labels.tolist(), strict=True))
    manifest = {
        **common,
        "id": ident,
        "period": period["id"],
        "rows": len(known),
        "parts": [],
        "complete": False,
        "k": data["k"],
    }
    for entry, group in plans:
        if group is not None:
            rows = pa.table(
                {
                    "key": group,
                    "cluster": pa.array([shared[k] for k in group], type=pa.int32()),
                }
            )
            entry = commit_part(
                root,
                entry,
                lambda f, rows=rows: pq.write_table(rows, f, compression="zstd"),
                lambda f: pq.read_metadata(f).num_rows,
            )
        manifest["parts"].append(entry)
        if group is not None:
            save_json(status, manifest)
            if after_commit:
                after_commit(entry)
    manifest["complete"] = True
    if usage["assignment_hits"] + usage["new_assignments"] != len(known):
        raise ValueError("Assignment usage mismatch")
    if set(assignments(root, manifest)) != known.keys():
        raise ValueError("Unexpected text IDs")
    if manifest != previous:
        save_json(status, manifest)
    return manifest, usage


def assignments(root: Path, manifest: dict) -> dict[str, int]:
    if not manifest["complete"]:
        raise ValueError("Incomplete predictions")
    result = {}
    for p in manifest["parts"]:
        if not compatible(
            root,
            p,
            {
                "model": manifest["model"],
                "input": manifest["period"],
                "cleaning": manifest["cleaning"],
                "first": len(result) + 1,
            },
        ):
            raise ValueError("Bad assignment part")
        data = pq.read_table(root / p["path"])
        keys = data["key"].to_pylist()
        values = data["cluster"].to_pylist()
        if (
            len(data) != p["rows"]
            or fingerprint(keys) != p["keys"]
            or min(values) < -1
            or max(values) >= manifest["k"]
        ):
            raise ValueError("Invalid assignment")
        result.update(zip(keys, values, strict=True))
        if p["last"] != len(result):
            raise ValueError("Duplicate keys")
    if manifest["rows"] != len(result):
        raise ValueError("Wrong number of assignments")
    return result
