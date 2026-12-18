"""Allocate the training sample independently of the complete monthly counts."""

from __future__ import annotations

import hashlib
import random
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .contract import canonical
from .storage import commit_part, compatible, load_json, require_local, save_json
from .warehouse import open_warehouse, table

SPLITS = ("train", "validation", "test")


def allocate(sizes: list[int], budget: int) -> list[int]:
    """One per nonempty stratum, then proportional largest remainders."""
    if not sizes:
        return []
    if min(sizes) < 1 or budget < len(sizes):
        raise ValueError("Need a slot for each nonempty group-month")
    extra = min(budget, sum(sizes)) - len(sizes)
    remaining = sum(sizes) - len(sizes)
    if not remaining:
        return [1] * len(sizes)
    shares = [divmod((size - 1) * extra, remaining) for size in sizes]
    quotas = [1 + base for base, _ in shares]
    order = sorted(range(len(sizes)), key=lambda i: (-shares[i][1], i))
    for idx in order[: extra + len(sizes) - sum(quotas)]:
        quotas[idx] += 1
    return quotas


def split_for(value: str, seed: int, portions: list[int]) -> str:
    if len(portions) != 3 or sum(portions) != 100 or min(portions) < 1:
        raise ValueError("Expected three positive split percentages")
    draw = (
        int.from_bytes(hashlib.sha256(f"{seed}\0{value}".encode()).digest()[:8], "big")
        % 100
    )
    return (
        SPLITS[0]
        if draw < portions[0]
        else SPLITS[1]
        if draw < sum(portions[:2])
        else SPLITS[2]
    )


def sample(root: Path, dataset: dict, config: dict, cutoff: str) -> dict:
    if datetime.fromisoformat(cutoff).tzinfo is None:
        raise ValueError("Expected UTC cutoff")
    if any(entry["config"]["delivery"] == "unknown" for entry in dataset["inputs"]):
        raise ValueError("Resolve delivery metadata before fitting")
    root = require_local(root)
    plan = {
        "dataset_id": dataset["dataset_id"],
        "cutoff": cutoff,
        "parameters": config,
        "sample_version": 1,
    }
    tag = hashlib.sha256(canonical(plan)).hexdigest()
    dest = root / "samples" / tag
    save_json(dest / "experiment_config.json", plan)
    path = dest / "run_manifest.json"
    old = load_json(path) if path.exists() else {}
    if old.get("complete") and all(
        compatible(root, p, {"input": tag}) for p in old["parts"]
    ):
        return old
    seed = config["random_state"]
    parts = []
    strata = []
    with open_warehouse(root, dataset) as db:
        for platform, amount in config["sample"].items():
            args = [platform, cutoff]
            groups = table(
                db,
                """SELECT month,group_id,count(*) AS n FROM records
                WHERE platform=? AND reason IS NULL AND event_time < ?::TIMESTAMPTZ
                GROUP BY 1,2 ORDER BY 1,2""",
                args,
            )
            counts = allocate([g["n"] for g in groups], amount)
            if not counts:
                raise ValueError("No training data for a platform")
            choices = []
            generator = random.Random(seed)
            for group, quota in zip(groups, counts, strict=True):
                strata.append({**group, "platform": platform, "sampled": quota})
                for position in generator.sample(range(1, group["n"] + 1), quota):
                    choices.append(
                        {
                            "month": group["month"],
                            "group_id": group["group_id"],
                            "ordinal": position,
                        }
                    )
            db.register("choices", pa.Table.from_pylist(choices))
            rows = table(
                db,
                """WITH numbered AS (
                SELECT batch,row_id,platform,month,group_id,normalized,
                  row_number() OVER (PARTITION BY group_id,month ORDER BY batch,row_id) AS ordinal
                FROM records WHERE platform=? AND reason IS NULL AND event_time < ?::TIMESTAMPTZ
             ) SELECT batch,row_id,platform,month,group_id,normalized FROM numbered
               JOIN choices USING(month,group_id,ordinal) ORDER BY batch,row_id""",
                args,
            )
            db.unregister("choices")
            if len(rows) != sum(counts):
                raise ValueError("Quota mismatch")
            for row in rows:
                row["split"] = split_for(
                    row["normalized"], seed, config["split_percent"]
                )
            for split in SPLITS:
                subset = [row for row in rows if row["split"] == split]
                if not subset:
                    raise ValueError("Empty split")
                info = {
                    "input": tag,
                    "first": 1,
                    "last": len(subset),
                    "rows": len(subset),
                    "platform": platform,
                    "split": split,
                    "cleaning": dataset["inputs"][0]["config"]["cleaning"],
                    "model": None,
                    "path": (dest / f"{platform}-{split}.parquet")
                    .relative_to(root)
                    .as_posix(),
                }
                part = commit_part(
                    root,
                    info,
                    lambda p, subset=subset: pq.write_table(
                        pa.Table.from_pylist(subset), p, compression="zstd"
                    ),
                    lambda p: pq.read_metadata(p).num_rows,
                )
                parts.append(part)
                save_json(path, {"parts": parts, "complete": False})
    save_json(dest / "strata.json", strata)
    manifest = {
        "parts": parts,
        "complete": True,
        "sample_id": tag,
        "cutoff": cutoff,
        "rows": sum(p["rows"] for p in parts),
        "strata": len(strata),
    }
    save_json(path, manifest)
    return manifest


def split_rows(root: Path, manifest: dict, split: str) -> list[dict]:
    rows = []
    for p in manifest["parts"]:
        if p["split"] == split:
            if not compatible(root, p, {"input": manifest["sample_id"]}):
                raise ValueError("Invalid sample part")
            rows.extend(pq.read_table(root / p["path"]).to_pylist())
    return rows
