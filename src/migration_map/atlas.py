"""Build the closed local map from model projections and verified monthly weights."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

from .contract import FORMAT, MODES, PLATFORMS, canonical, validate
from .inference import assignments
from .storage import compatible, require_local, save_json
from .vectors import fingerprint, text_key


def slots(points):
    """Match projected centres to separated positions without using frequencies."""
    n = len(points)
    layouts = {
        1: [(0.5, 0.52)],
        2: [(0.28, 0.61), (0.72, 0.38)],
        3: [(0.25, 0.68), (0.50, 0.26), (0.75, 0.68)],
        4: [(0.24, 0.26), (0.76, 0.26), (0.24, 0.75), (0.76, 0.75)],
        5: [(0.22, 0.2), (0.78, 0.2), (0.50, 0.5), (0.22, 0.8), (0.78, 0.8)],
        6: [
            (0.20, 0.17),
            (0.74, 0.12),
            (0.39, 0.46),
            (0.82, 0.51),
            (0.17, 0.82),
            (0.65, 0.87),
        ],
        7: [
            (0.20, 0.11),
            (0.77, 0.11),
            (0.16, 0.42),
            (0.50, 0.51),
            (0.84, 0.42),
            (0.26, 0.84),
            (0.74, 0.84),
        ],
        8: [
            (0.21, 0.10),
            (0.72, 0.10),
            (0.31, 0.36),
            (0.82, 0.36),
            (0.20, 0.64),
            (0.69, 0.64),
            (0.29, 0.90),
            (0.80, 0.90),
        ],
    }
    if n not in layouts:
        raise ValueError(
            "This two-level map supports between one and eight topics per view"
        )
    targets = np.array(layouts[n])
    norm = (points - points.mean(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-10)
    _, order = linear_sum_assignment(
        ((norm[:, None, :] - (targets - 0.5)) ** 2).sum(axis=2)
    )
    return targets[order].tolist()


def taxonomy(model, centers, labels):
    groups = labels["groups"]
    indices = [[i for i, *_ in g["topics"]] for g in groups]
    if labels["model"] != model["model_id"] or sorted(
        i for group in indices for i in group
    ) != list(range(model["k"])):
        raise ValueError(
            "Every cluster of the selected model must have exactly one label"
        )
    pca = PCA(n_components=2, svd_solver="full")
    projected = pca.fit_transform(centers.astype(np.float64))
    overview = slots(np.stack([projected[idx].mean(axis=0) for idx in indices]))
    topics = []
    for group, idx, (x, y) in zip(groups, indices, overview, strict=True):
        topics.append(
            {
                "id": group["id"],
                "title": group["title"],
                "x": x,
                "y": y,
                "parent": None,
                "example": None,
            }
        )
        children = slots(projected[idx])
        for (i, title, example), (cx, cy) in zip(
            group["topics"], children, strict=True
        ):
            topics.append(
                {
                    "id": model["cluster_ids"][i],
                    "title": title,
                    "x": cx,
                    "y": cy,
                    "parent": group["id"],
                    "example": example,
                }
            )
    return topics, {
        "algorithm": "PCA of unweighted KMeans centers, minimum-cost slot assignment",
        "variance_ratio": pca.explained_variance_ratio_.tolist(),
        "projection": projected.tolist(),
        "model": model["model_id"],
        "labels": fingerprint(labels),
        "topics": topics,
    }


def aggregate(root: Path, model: dict, period: dict, matches: dict, partial: dict):
    if (
        model["model_id"] != matches["model"]
        or period["id"] != matches["period"]
        or not period["complete"]
    ):
        raise ValueError("Mismatched or incomplete inputs")
    lookup = assignments(root, matches)
    rows = []
    for part in period["parts"]:
        if not compatible(
            root,
            part,
            {"input": period["id"], "cleaning": model["features"]["cleaning"]},
        ):
            raise ValueError("Changed weights")
        month = part["month"]
        raw = pq.read_table(root / part["path"]).to_pydict()
        if len(raw["normalized"]) != part["rows"] or any(
            m != month for m in raw["month"]
        ):
            raise ValueError("Month mismatch")
        totals = {p["platform"]: p for p in part["counts"]}
        values = defaultdict(lambda: [0] * (model["k"] + 1))
        for i, (platform, text) in enumerate(
            zip(raw["platform"], raw["normalized"], strict=True)
        ):
            label = lookup[text_key(text)]
            for mode in MODES:
                # The last bin (-1) is the explicit abstention count.
                values[platform, mode][label] += raw["n_" + mode][i]
        for platform in PLATFORMS:
            for mode in MODES:
                bins = values[platform, mode]
                expected = totals.get(platform, {}).get("n_" + mode, 0)
                if sum(bins) != expected:
                    raise ValueError("Counts differ from cleaned records")
                rows.append(
                    {
                        "month": month,
                        "platform": platform,
                        "mode": mode,
                        "partial": month in partial.get(platform, []),
                        "total": expected,
                        "counts": dict(
                            zip(model["cluster_ids"], bins[:-1], strict=True)
                        ),
                        "unassigned": bins[-1],
                    }
                )
    return rows


def compose(
    root: Path, model, centers, labels, periods: list[tuple[dict, dict]], partial: dict
):
    """Combine nonoverlapping calendar partitions. Recompute overlaps from raw inputs."""
    root = require_local(root)
    topics, projection = taxonomy(model, centers, labels)
    series = []
    all_months = set()
    ids = set()
    mirrors = set()
    for period, matches in periods:
        cfg = period["config"]
        months = set(cfg["months"])
        if not months.isdisjoint(all_months):
            raise ValueError("Recompute overlapping months before combining")
        all_months.update(months)
        ids.add(cfg["dataset_id"])
        mirrors.add(fingerprint(cfg["pair"]))
        series.extend(aggregate(root, model, period, matches, partial))
    if len(mirrors) != 1 or len(ids) != 1:
        raise ValueError(
            "Combine periods derived from the same verified inputs and mirror rule"
        )
    version = (
        "map-" + fingerprint([model["model_id"], topics, sorted(mirrors), FORMAT])[:12]
    )
    dataset = "set-" + fingerprint([sorted(ids), sorted(all_months)])[:16]
    run = (
        "run-"
        + fingerprint(
            [version, dataset, [(p["id"], m["id"]) for p, m in periods], partial]
        )[:16]
    )
    atlas = {
        "formatVersion": FORMAT,
        "projectId": labels["project_id"],
        "datasetId": dataset,
        "runId": run,
        "mapVersion": version,
        "source": "local",
        "coverage": "months",
        "method": model["features"]["method"],
        "topics": topics,
        "series": sorted(
            series, key=lambda r: (r["month"], r["platform"], MODES.index(r["mode"]))
        ),
    }
    validate(atlas)
    return atlas, projection


def store_map(root: Path, atlas, projection, evidence, *, activate=False):
    """Only point readers at a completed, independently verified snapshot."""
    from .bundle import digest
    from .contract import read_map

    root = require_local(root)
    validate(atlas)
    if (
        atlas["source"] != "local"
        or evidence.get("map_sha256") != fingerprint(atlas)
        or evidence.get("checked_rows") != len(atlas["series"])
        or not evidence.get("passed")
        or projection["topics"] != atlas["topics"]
    ):
        raise ValueError("Map is not verified")
    directory = root / "maps" / atlas["mapVersion"] / atlas["runId"]
    files = {
        "map.json": atlas,
        "projection.json": projection,
        "verification.json": evidence,
    }
    for name, value in files.items():
        path = directory / name
        if path.exists() and path.read_bytes() == canonical(value):
            continue
        save_json(path, value)
    if read_map(directory / "map.json") != atlas:
        raise ValueError("Inconsistent map after reload")
    info = {
        "project": atlas["projectId"],
        "dataset": atlas["datasetId"],
        "map": atlas["mapVersion"],
        "run": atlas["runId"],
        "model": projection["model"],
        "path": directory.relative_to(root).as_posix(),
        "files": {f: digest(directory / f) for f in files},
    }
    save_json(directory / "run_manifest.json", info)
    if activate:
        entry = root / "maps" / atlas["projectId"] / "current.json"
        if not entry.exists() or entry.read_bytes() != canonical(info):
            if entry.exists():
                from .storage import atomic

                atomic(entry.with_name("previous.json"), entry.read_bytes())
            save_json(entry, info)
    return info
