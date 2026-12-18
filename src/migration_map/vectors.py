"""Content-addressed, restartable shards for dense or sparse features."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

from .contract import canonical
from .storage import commit_part, compatible, load_json, require_local, save_json


def fingerprint(config: object) -> str:
    return hashlib.sha256(canonical(config)).hexdigest()


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _to_table(keys: list[str], features):
    array = {"key": pa.array(keys, type=pa.string())}
    if sparse.issparse(features):
        csr = features.tocsr()
        csr.sort_indices()
        for name, field in (("indices", csr.indices), ("values", csr.data)):
            array[name] = pa.ListArray.from_arrays(csr.indptr.astype(np.int32), field)
    else:
        array["vector"] = pa.FixedSizeListArray.from_arrays(
            features.ravel(), features.shape[1]
        )
    return pa.table(array)


def _matrix(table, width):
    if "vector" in table.column_names:
        return (
            table["vector"]
            .combine_chunks()
            .values.to_numpy()
            .reshape(len(table), width)
        )
    values = table["values"].combine_chunks()
    return sparse.csr_matrix(
        (
            values.values.to_numpy(),
            table["indices"].combine_chunks().values.to_numpy(),
            values.offsets.to_numpy(),
        ),
        shape=(len(table), width),
    )


def cached_vectors(
    root: Path,
    descriptor: dict,
    texts: list[str],
    transform: Callable,
    chunk_size: int = 4096,
    *,
    after_commit: Callable | None = None,
):
    """Only call transform on unseen keys. Restore duplicates in caller order.

    All shards of a descriptor belong to one writer. A missing, damaged or
    uncommitted shard is excluded before finding cache hits. Unrequested keys
    from that shard are rebuilt on demand.
    """
    if not texts or chunk_size < 1:
        raise ValueError("Expected texts and a positive chunk size")
    root = require_local(root)
    signature = fingerprint(descriptor)
    folder = root / "vectors" / signature
    path = folder / "run_manifest.json"
    manifest = (
        load_json(path) if path.exists() else {"parts": [], "descriptor": descriptor}
    )
    if manifest["descriptor"] != descriptor:
        raise ValueError("Incompatible vector cache")
    common = {
        "model": signature,
        "cleaning": descriptor["cleaning"],
        "width": descriptor["width"],
    }
    by_key = {text_key(t): t for t in texts}
    missing = set(by_key)
    confirmed = []
    arrays = []
    positions = {}

    def collect(table):
        keys = table["key"].to_pylist()
        selected = [i for i, k in enumerate(keys) if k in missing]
        if not selected:
            return
        start = len(positions)
        for offset, i in enumerate(selected):
            key = keys[i]
            positions[key] = start + offset
            missing.remove(key)
        arrays.append(_matrix(table.take(pa.array(selected)), descriptor["width"]))

    for part in manifest["parts"]:
        if not compatible(root, part, common):
            continue
        file = root / part["path"]
        keys = pq.read_table(file, columns=["key"])["key"].to_pylist()
        if len(keys) != part["rows"] or fingerprint(keys) != part["input"]:
            continue
        confirmed.append(part)
        if not missing.isdisjoint(keys):
            collect(pq.read_table(file))

    to_create = sorted(missing)
    manifest["parts"] = confirmed
    first = max((p["last"] for p in confirmed), default=0) + 1
    for offset in range(0, len(to_create), chunk_size):
        keys = to_create[offset : offset + chunk_size]
        feat = transform([by_key[k] for k in keys])
        if feat.shape != (len(keys), descriptor["width"]):
            raise ValueError("Feature shape mismatch")
        if not np.isfinite(feat.data if sparse.issparse(feat) else feat).all():
            raise ValueError("Non-finite features")
        table = _to_table(keys, feat)
        tag = fingerprint(keys)
        meta = {
            **common,
            "first": first,
            "last": first + len(keys) - 1,
            "rows": len(keys),
            "input": tag,
            "path": (folder / f"{tag}.parquet").relative_to(root).as_posix(),
        }
        part = commit_part(
            root,
            meta,
            lambda p, table=table: pq.write_table(table, p, compression="zstd"),
            lambda p: pq.read_metadata(p).num_rows,
        )
        confirmed.append(part)
        save_json(path, manifest)
        if after_commit:
            after_commit(part)
        collect(table)
        first += len(keys)

    if missing or len(positions) != len(by_key):
        raise ValueError("Incomplete feature cache")
    matrix = (
        sparse.vstack(arrays, format="csr")
        if sparse.issparse(arrays[0])
        else np.vstack(arrays)
    )
    order = [positions[text_key(t)] for t in texts]
    return matrix[order], {
        "requests": len(texts),
        "unique": len(by_key),
        "created": len(to_create),
        "hits": len(by_key) - len(to_create),
        "within_batch": len(texts) - len(by_key),
        "cache": signature,
    }
