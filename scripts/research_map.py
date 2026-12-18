"""Run one stage of the private, offline experiment. Never called by the demo build."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.migration_map.research import benchmark, prepare, prepare_sample, render
from src.migration_map.storage import load_json, require_local, writer_lock


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Local directory outside all Git checkouts",
    )
    cli.add_argument(
        "--models", type=Path, help="Parent directory of offline model revisions"
    )
    cli.add_argument(
        "--config", type=Path, default=ROOT / "experiments" / "migration_map.yaml"
    )
    cli.add_argument(
        "--checksums", type=Path, default=ROOT / "experiments" / "minilm-checksums.json"
    )
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    stages = cli.add_subparsers(dest="stage", required=True)
    audit = stages.add_parser(
        "prepare", help="Validate deliveries, create group and month tables"
    )
    audit.add_argument("--inputs", type=Path, required=True)
    audit.add_argument("--months", nargs="+", required=True)
    audit.add_argument("--cutoff", required=True)
    stages.add_parser("sample").add_argument("--cutoff", required=True)
    for name in ("pilot", "tfidf", "minilm", "select", "evaluate", "review"):
        stages.add_parser(name)
    atlas = stages.add_parser("render")
    atlas.add_argument("--labels", type=Path, required=True)
    atlas.add_argument("--months", nargs="+", required=True)
    atlas.add_argument("--previous-months", nargs="+", default=[])
    atlas.add_argument("--check-union", action="store_true")
    atlas.add_argument("--no-activate", action="store_true")
    return cli


def main():
    args = parser().parse_args()
    root = require_local(args.root)
    models = (args.models or root.parent / "models").resolve()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with writer_lock(root):
        if args.stage == "prepare":
            inputs = load_json(args.inputs)
            for key in ["min_text_length", "chunk_size"]:
                if inputs.setdefault(key, cfg[key]) != cfg[key]:
                    raise ValueError(
                        "Set the same import parameters in both configurations"
                    )
            for item in inputs["inputs"]:
                item["path"] = str(
                    (args.inputs.resolve().parent / item["path"]).resolve()
                )
            prepare(root, inputs, args.months, args.cutoff)
        elif args.stage == "sample":
            prepare_sample(root, cfg, args.cutoff)
        elif args.stage == "render":
            result = render(
                root,
                models,
                args.months,
                args.previous_months,
                load_json(args.labels),
                args.device,
                check_union=args.check_union,
                activate=not args.no_activate,
            )
            print("Local snapshot", result["path"])
        else:
            benchmark(root, models, cfg, args.stage, args.device, args.checksums)
    print("Completed", args.stage)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    main()
