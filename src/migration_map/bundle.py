"""Verify the synthetic site before any artifact or Git transfer."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .contract import read_map

TARGET = "OverLeo007/migration-map:refs/heads/gh-pages"
SITE = {"index.html", "map.json", ".nojekyll", "licenses.txt"}
ASSET = re.compile(r"assets/(?:index-[\w-]+\.(?:css|js)|manrope-(?:latin|cyrillic)-wght-normal-[\w-]+\.woff2)")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def site_files(root: Path) -> dict[str, str]:
    if _link(root) or not root.is_dir():
        raise ValueError("Invalid site directory")
    result = {}
    pending = [root]
    while pending:
        for path in sorted(pending.pop().iterdir()):
            name = path.relative_to(root).as_posix()
            if _link(path) or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Links are forbidden")
            if name == "assets" and path.is_dir():
                pending.append(path)
                continue
            if (name not in SITE and not ASSET.fullmatch(name)) or not path.is_file():
                raise ValueError("Unexpected site member")
            if path.stat().st_nlink != 1 or path.stat().st_size > 2_000_000:
                raise ValueError("Invalid asset")
            result[name] = digest(path)
    if not SITE.issubset(result) or not (root / "assets").is_dir():
        raise ValueError("Incomplete site")
    if (root / ".nojekyll").stat().st_size:
        raise ValueError("Unexpected metadata")
    html = (root / "index.html").read_text(encoding="utf-8")
    if html.count("/migration-map/assets/index-") != 2:
        raise ValueError("Wrong base path")
    for suffix in (".js", ".css"):
        paths = [name for name in result if name.endswith(suffix)]
        if len(paths) != 1 or f'"/migration-map/{paths[0]}"' not in html:
            raise ValueError("Invalid entry point")
    if len([name for name in result if name.endswith(".woff2")]) != 2:
        raise ValueError("Wrong fonts")
    return result


def manifest(root: Path, version: str) -> dict:
    files = site_files(root)
    data = read_map(root / "map.json", public=True)
    if data["mapVersion"] != version:
        raise ValueError("Wrong map version")
    return {"target": TARGET, "version": version, "files": files}


def verify(root: Path, expected: dict, target: str = TARGET) -> None:
    if target != TARGET or manifest(root, expected["version"]) != expected:
        raise ValueError("Destination or files changed")
