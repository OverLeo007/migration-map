"""Create a fresh public-demo bundle. Never takes a corpus or arbitrary map path."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "map-ui"
sys.path.insert(0, str(ROOT))

from src.migration_map.bundle import manifest, verify
from src.migration_map.contract import canonical
from src.migration_map.demo import VERSIONS, demo_map


def build(version: str, installed: bool = False) -> Path:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Install Node.js with npm first")
    if not installed:
        subprocess.run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=UI, check=True)
    dest = UI / "dist"
    site = dest / "migration-map"
    if dest.is_symlink() or dest.resolve() != UI.resolve() / "dist":
        raise ValueError("Invalid output location")
    dest.mkdir(exist_ok=True)
    # A 0700 temporary directory on Windows would give the resulting site a
    # private ACL even after a rename. Inherit the permissions of this project.
    temp = UI / f"build-{uuid4().hex}"
    temp.mkdir()
    try:
        staging = temp / "migration-map"
        subprocess.run([npm, "run", "build", "--", "--outDir", str(staging.relative_to(UI))], cwd=UI, check=True)
        # Git for Windows can check out templates with CRLF. Pin the served bytes.
        index = staging / "index.html"
        index.write_bytes(index.read_text(encoding="utf-8").encode())
        (staging / "map.json").write_bytes(canonical(demo_map(version)))
        (staging / ".nojekyll").touch()
        licenses = []
        for package in ("@fontsource-variable/manrope", "react", "react-dom", "lucide-react"):
            license_file = UI / "node_modules" / package / "LICENSE"
            licenses.append(package + "\n" + license_file.read_text(encoding="utf-8"))
        (staging / "licenses.txt").write_bytes("\n".join(licenses).encode())
        expected = manifest(staging, version)
        verify(staging, expected)
        backup = temp / "previous"
        if site.exists():
            # Only replace an intact demo previously created by this command.
            verify(site, json.loads((dest / "manifest.json").read_bytes()))
            shutil.make_archive(str(temp / "last"), "zip", site)
            (temp / "last.zip").replace(UI / "build-previous.zip")
            site.rename(backup)
        try:
            staging.rename(site)
            verify(site, expected)
            (temp / "manifest.json").write_bytes(canonical(expected))
            (temp / "manifest.json").replace(dest / "manifest.json")
        except Exception:
            if site.exists() and not staging.exists():
                site.rename(staging)
            if backup.exists():
                backup.rename(site)
            raise
    finally:
        if not (temp / "previous").exists() or site.exists():
            shutil.rmtree(temp)
    return site


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, default=VERSIONS[-1])
    parser.add_argument("--installed", action="store_true", help="Use the existing npm ci installation")
    args = parser.parse_args()
    build(args.version, args.installed)
    print("Verified synthetic site in map-ui/dist/migration-map")
