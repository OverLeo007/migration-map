"""Streaming import with recoverable chunks and a first-rejection ledger."""

from __future__ import annotations

import csv
import hashlib
import itertools
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import ftfy
import pyarrow as pa
import pyarrow.parquet as pq

from ..data_loader import REQUIRED_COLUMNS, _parse_malformed_csv_line
from ..preprocess import clean_text, fix_encoding
from .bundle import digest
from .contract import PLATFORMS, canonical
from .storage import commit_part, compatible, load_json, require_local, save_json

CLEANING = f"nfkc-ftfy{ftfy.__version__}-url-casefold-v1"
SCHEMA = pa.schema(
    [
        ("row_id", pa.int64()),
        ("event_time", pa.timestamp("us", tz="UTC")),
        ("month", pa.string()),
        ("group_id", pa.string()),
        ("exact_key", pa.binary(32)),
        ("triple", pa.binary(32)),
        ("normalized", pa.string()),
        ("reason", pa.string()),
    ]
)


@dataclass(frozen=True)
class Delivery:
    path: Path
    source: str
    scope: str
    kind: str = "unknown"


def _records(item: Delivery) -> Iterator[list[str] | None]:
    csv.field_size_limit(2**25)
    with item.path.open("r", encoding="utf-8-sig", newline="") as stream:
        if next(csv.reader([next(stream, "")]), []) != REQUIRED_COLUMNS:
            raise ValueError("Invalid CSV header")
        if item.source == "youtube":
            # Use explicit metadata even if a copy of the file has been renamed.
            for line in stream:
                try:
                    record = _parse_malformed_csv_line(line)
                    yield [record[k] for k in REQUIRED_COLUMNS] if record else None
                except csv.Error:
                    yield None
        else:
            reader = csv.reader(stream, strict=True)
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error:
                    yield None
                    continue
                yield row if len(row) == len(REQUIRED_COLUMNS) else None


@lru_cache(maxsize=16384)
def normalize(text: str) -> str:
    return clean_text(fix_encoding(text)).casefold()


def parse_time(raw: str) -> datetime:
    if raw[2:3] == "." and raw[5:6] == ".":
        value = datetime.strptime(raw, "%d.%m.%Y %H:%M:%S UTC%z")
    else:
        value = datetime.fromisoformat(raw)
    if value.tzinfo is None:
        raise ValueError("An explicit offset is required")
    return value.astimezone(UTC)


def _row(i: int, record: list[str] | None, minimum: int) -> dict:
    row = dict.fromkeys(SCHEMA.names)
    row["row_id"] = i
    if record is None:
        row["reason"] = "parse_fields"
        return row
    raw, author, group, text = record
    # Length-framed fields preserve commas, quotes, empty strings and newlines.
    h = hashlib.sha256()
    for index, part in enumerate((raw, author, text, group)):
        content = part.encode()
        h.update(len(content).to_bytes(8, "big"))
        h.update(content)
        if index == 2:
            row["triple"] = h.digest()
    row["exact_key"] = h.digest()
    row["group_id"] = hashlib.sha256(group.encode()).hexdigest()
    try:
        dt = parse_time(raw)
    except (ValueError, OverflowError):
        row["reason"] = "parse_time"
        return row
    row.update(event_time=dt, month=dt.strftime("%Y-%m"))
    if not group.strip():
        row["reason"] = "clean_group"
    elif not text.strip():
        row["reason"] = "clean_empty"
    else:
        normalized = normalize(text)
        if len(normalized) < minimum:
            row["reason"] = "clean_short"
        else:
            row["normalized"] = normalized
    return row


def import_csv(
    root: Path,
    item: Delivery,
    *,
    minimum: int = 5,
    size: int = 50000,
    expected: int | None = None,
    expected_sha: str | None = None,
) -> dict:
    if (
        item.source not in PLATFORMS
        or not item.scope
        or item.kind not in ("independent", "snapshot", "unknown")
    ):
        raise ValueError("Declare source, collection scope and delivery type")
    if size < 1 or minimum < 1:
        raise ValueError("Invalid import settings")
    root = require_local(root)
    file_id = digest(item.path)
    if expected_sha and file_id != expected_sha:
        raise ValueError("Source checksum changed")
    cleaning = f"{CLEANING}-min{minimum}"
    plan = {
        "sha256": file_id,
        "source": item.source,
        "scope": item.scope,
        "delivery": item.kind,
        "cleaning": cleaning,
        "chunk_size": size,
    }
    path = root / "imports" / file_id / cleaning / "run_manifest.json"
    previous = load_json(path) if path.is_file() else {}
    if previous and previous["config"] == {**plan, "delivery": "unknown"}:
        # A local user can resolve an unknown delivery without editing stored source rows.
        previous = {**previous, "config": plan}
    if previous and previous["config"] != plan:
        raise ValueError("Delivery metadata changed for the same file")
    parts = previous.get("parts", [])
    if (
        previous.get("complete")
        and (expected is None or expected == previous["rows"])
        and parts
        and parts[-1]["last"] == previous["rows"]
        and all(
            compatible(
                root, p, {"input": file_id, "cleaning": cleaning, "first": i * size + 1}
            )
            and p["last"] == i * size + p["rows"]
            for i, p in enumerate(parts)
        )
    ):
        return {**previous, "imported": 0, "reused_parts": len(parts)}
    records = _records(item)
    first, reused, computed = 1, 0, 0
    saved = []
    ledger = {
        "config": plan,
        "parts": saved,
        "complete": False,
        "input_path": str(item.path.resolve()),
    }
    for idx in itertools.count():
        block = list(itertools.islice(records, size))
        if not block:
            break
        info = {
            "first": first,
            "last": first + len(block) - 1,
            "rows": len(block),
            "input": file_id,
            "cleaning": cleaning,
            "model": None,
            "path": (path.parent / f"{idx:05}.parquet").relative_to(root).as_posix(),
        }
        old = parts[idx] if idx < len(parts) else None
        if compatible(root, old, info):
            entry = old
            reused += 1
        else:
            table = pa.Table.from_pylist(
                [_row(first + j, r, minimum) for j, r in enumerate(block)],
                schema=SCHEMA,
            )
            balance = Counter(v or "accepted" for v in table["reason"].to_pylist())
            entry = commit_part(
                root,
                {**info, "balance": dict(balance)},
                lambda tmp, table=table: pq.write_table(table, tmp, compression="zstd"),
                lambda tmp: pq.read_metadata(tmp).num_rows,
            )
            computed += len(block)
        first += len(block)
        saved.append(entry)
        save_json(path, ledger)
    if expected is not None and first - 1 != expected:
        raise ValueError("Independent source count mismatch")
    if file_id != digest(item.path) or not saved:
        raise ValueError("Empty or changed input")
    total = sum((Counter(p["balance"]) for p in saved), Counter())
    if sum(total.values()) != first - 1:
        raise ValueError("Import is not balanced")
    ledger.update(complete=True, rows=first - 1, balance=dict(total))
    save_json(path, ledger)
    return {**ledger, "imported": computed, "reused_parts": reused}


def import_config(config: dict, root: Path) -> dict:
    manifests = {}
    new = 0
    for f in config["inputs"]:
        item = Delivery(
            Path(f["path"]), f["source"], f["scope"], f.get("delivery", "unknown")
        )
        result = import_csv(
            root,
            item,
            minimum=config.get("min_text_length", 5),
            size=config.get("chunk_size", 50000),
            expected=f.get("rows"),
            expected_sha=f.get("sha256"),
        )
        new += result.pop("imported")
        result.pop("reused_parts")
        file_id = result["config"]["sha256"]
        if file_id in manifests and manifests[file_id]["config"] != result["config"]:
            raise ValueError("Conflicting metadata for the same file")
        manifests[file_id] = result
    if not manifests:
        raise ValueError("No inputs")
    fingerprint = hashlib.sha256(
        canonical([manifests[k]["config"] for k in sorted(manifests)])
    ).hexdigest()
    state = {
        "dataset_id": fingerprint,
        "inputs": [manifests[k] for k in sorted(manifests)],
    }
    save_json(root / "datasets" / fingerprint / "run_manifest.json", state)
    return {**state, "imported": new}
