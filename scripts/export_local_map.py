"""Make a single offline file outside Git. Omit --snapshot for the invented demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.migration_map.offline import export_html

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--snapshot", type=Path, help="Directory of an independently verified local map"
    )
    options = parser.parse_args()
    export_html(ROOT / "map-ui" / "dist", options.out, options.snapshot)
    print("Offline HTML is ready")
