"""Package a local map as a portable single-page file. Never write into a repository."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

from .bundle import digest, verify
from .contract import canonical, read_map
from .storage import atomic, load_json, require_local


def export_html(dist: Path, output: Path, snapshot: Path | None = None) -> Path:
    """Use only the scripts and styles of a checked synthetic build."""
    if output.suffix.lower() != ".html" or output.is_symlink():
        raise ValueError("Choose a local .html file")
    dest = require_local(output.parent) / output.name
    site = dist / "migration-map"
    expected = load_json(dist / "manifest.json")
    verify(site, expected)
    if snapshot is None:
        data = read_map(site / "map.json", public=True)
    else:
        folder = snapshot.resolve()
        manifest = load_json(folder / "run_manifest.json")
        for name in ("map.json", "projection.json", "verification.json"):
            if digest(folder / name) != manifest["files"][name]:
                raise ValueError("Damaged map snapshot")
        data = read_map(folder / "map.json")
        evidence = load_json(folder / "verification.json")
        if (
            data["source"] != "local"
            or manifest["run"] != data["runId"]
            or not evidence["passed"]
            or evidence["map_sha256"] != manifest["files"]["map.json"]
        ):
            raise ValueError("Expected a verified local run")
    source = (
        "Вымышленные данные" if data["source"] == "synthetic" else "Локальная выгрузка"
    )
    atomic(dest, _page(dist, canonical(data), source))
    return dest


def _page(dist: Path, payload: bytes, source: str) -> bytes:
    """Render a validated payload with scripts and fonts from a checked build."""
    site = dist / "migration-map"
    expected = load_json(dist / "manifest.json")
    verify(site, expected)
    assets = expected["files"]

    def name_for(extension):
        return next(key for key in assets if key.endswith(extension))

    js = (site / name_for(".js")).read_text(encoding="utf-8")
    css = (site / name_for(".css")).read_text(encoding="utf-8")
    for name in assets:
        if name.endswith(".woff2"):
            font = base64.b64encode((site / name).read_bytes()).decode("ascii")
            css = css.replace(
                "/migration-map/" + name, "data:font/woff2;base64," + font
            )
    if "/migration-map/" in css or re.search(
        r"</(?:style|script)", css + js, re.IGNORECASE
    ):
        raise ValueError("Unsafe inline resource")
    licenses = html.escape((site / "licenses.txt").read_text(encoding="utf-8"))
    embedded = (
        payload.decode()
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    body = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; base-uri 'none'; form-action 'none'">
<link rel="icon" href="data:,">
<title>Migration Map · {source}</title><style>{css}</style></head>
<body><div id="root"></div><pre hidden id="licenses">{licenses}</pre>
<script id="offline-map" type="application/json">{embedded}</script>
<script type="module">{js}</script></body></html>
"""
    return body.encode()
