"""Atomic, versioned storage for local research. No network calls."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .bundle import digest
from .contract import canonical


@contextmanager
def writer_lock(root: Path):
    """Keep the one local writer exclusive, even across interrupted CLI calls."""
    with (require_local(root) / ".writer.lock").open("a+b") as handle:
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another process may be writing this local cache"
            ) from exc
        yield


def require_local(path: Path) -> Path:
    root = Path(__file__).resolve().parents[2]
    destination = path.resolve()
    if destination.is_relative_to(root) or any(
        (p / ".git").exists() for p in (destination, *destination.parents)
    ):
        raise ValueError("Keep research output outside Git")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with tmp.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_json(path: Path, data: object) -> None:
    atomic(path, canonical(data))


def load_json(path: Path):
    return json.loads(path.read_bytes())


def compatible(root: Path, entry: dict | None, expected: dict) -> bool:
    if (
        not entry
        or not {"path", "sha256"}.issubset(entry)
        or any(entry.get(k) != v for k, v in expected.items())
    ):
        return False
    path = root / entry["path"]
    return (
        path.resolve().is_relative_to(root.resolve())
        and path.is_file()
        and entry["sha256"] == digest(path)
    )


def commit_part(root: Path, info: dict, write: Callable, count: Callable) -> dict:
    path = root / info["path"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Invalid local part")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    write(tmp)
    if count(tmp) != info["rows"]:
        raise ValueError("Incorrect number of records")
    checksum = digest(tmp)
    tmp.replace(path)
    return {**info, "sha256": checksum}
