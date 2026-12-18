"""Independent audit of leaf, parent and unassigned counts from imported records."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from .contract import MODES, PLATFORMS, validate
from .inference import assignments
from .vectors import fingerprint
from .warehouse import literal, open_warehouse, table


def partial_months(db) -> dict:
    # Coverage within an export is unknown. Only flag truncated calendar bounds.
    edges = table(
        db,
        """WITH bounds AS (
         SELECT platform, min(event_time)::DATE AS lo,max(event_time)::DATE AS hi
         FROM records GROUP BY 1)
         SELECT platform,CASE WHEN day(lo)>1 THEN strftime(lo,'%Y-%m') END AS first_month,
          CASE WHEN hi<last_day(hi) THEN strftime(hi,'%Y-%m') END AS last_month
         FROM bounds""",
    )
    return {
        r["platform"]: sorted({m for m in (r["first_month"], r["last_month"]) if m})
        for r in edges
    }


def independent_counts(db, pair, months, lookup):
    """No period weights, projected positions or map cells participate in this query."""
    db.register(
        "predicted",
        pa.table(
            {
                "key": pa.array(list(lookup), type=pa.string()),
                "label": pa.array(list(lookup.values()), type=pa.int32()),
            }
        ),
    )
    condition = (
        "FALSE"
        if not pair
        else (
            f"platform='telegram' AND (group_id={literal(pair['lhs'])} OR group_id={literal(pair['rhs'])})"
        )
    )
    query = f"""CREATE OR REPLACE TEMP TABLE checked AS
        WITH src AS (
            SELECT platform,strftime(event_time,'%Y-%m') AS period,batch,row_id,exact_key,
                CASE WHEN {condition} THEN triple ELSE exact_key END AS merged,
                sha256(normalized) AS key
            FROM records WHERE reason IS NULL AND strftime(event_time,'%Y-%m') IN ({",".join(map(literal, months))})
        ) SELECT src.*,p.label FROM src LEFT JOIN predicted p USING (key)"""
    db.execute(query)
    if db.execute("SELECT COUNT(*) FROM checked WHERE label IS NULL").fetchone()[0]:
        raise ValueError("Missing assignment for an eligible row")
    if db.execute("SELECT COUNT(DISTINCT key) FROM checked").fetchone()[0] != len(
        lookup
    ):
        raise ValueError("Extraneous text assignment")
    evidence = table(
        db,
        """SELECT platform, period,label,
            COUNT(*) AS n_all,COUNT(DISTINCT exact_key) AS n_exact,COUNT(DISTINCT merged) AS n_mirror
            FROM checked GROUP BY GROUPING SETS ((platform,period,label),(platform,period))
            ORDER BY 1,2,3""",
    )
    # Sorted source IDs give the exact logical row membership, independent of weights.
    identities = table(
        db,
        """SELECT platform,period,count(*) AS records,
            sha256(string_agg(batch || ':' || row_id::VARCHAR, ',' ORDER BY batch,row_id)) AS members,
            sha256(string_agg(key || ':' || label::VARCHAR, ',' ORDER BY batch,row_id)) AS assigned
            FROM checked GROUP BY 1,2 ORDER BY 1,2""",
    )
    db.unregister("predicted")
    db.execute("DROP TABLE checked")
    return evidence, identities


def verify_map(
    root: Path, dataset: dict, pair, model: dict, atlas: dict, plans: list[dict]
) -> dict:
    validate(atlas)
    months = sorted({c["month"] for c in atlas["series"]})
    lookup = {}
    for plan in plans:
        if plan["model"] != model["model_id"]:
            raise ValueError("Wrong assignment model")
        for key, value in assignments(root, plan).items():
            if lookup.setdefault(key, value) != value:
                raise ValueError("Conflicting assignments")
    with open_warehouse(root, dataset) as db:
        raw, members = independent_counts(db, pair, months, lookup)
        partial = partial_months(db)
    counts = {(r["platform"], r["period"], r["label"]): r for r in raw}
    topic_ids = model["cluster_ids"]
    parents = {t["id"]: t["parent"] for t in atlas["topics"] if t["parent"]}
    tested = []
    for row in atlas["series"]:
        platform, month, mode = row["platform"], row["month"], row["mode"]
        if row["partial"] != (month in partial.get(platform, [])):
            raise ValueError("Incorrect coverage flag")

        def value(cluster, platform=platform, month=month, mode=mode):
            return counts.get((platform, month, cluster), {}).get("n_" + mode, 0)

        if value(None) != row["total"] or value(-1) != row["unassigned"]:
            raise ValueError("Independent denominator or refusal count differs")
        direct = {key: value(i) for i, key in enumerate(topic_ids)}
        if direct != row["counts"]:
            raise ValueError("Independent counts differ")
        group_totals = {
            parent: sum(n for key, n in direct.items() if parents[key] == parent)
            for parent in sorted(set(parents.values()))
        }
        if sum(group_totals.values()) + value(-1) != value(None):
            raise ValueError("Invalid parent total")
        tested.append(
            {
                "platform": platform,
                "month": month,
                "mode": mode,
                "total": value(None),
                "unassigned": value(-1),
                "counts": {**group_totals, **direct},
            }
        )
    if len(tested) != len(months) * len(PLATFORMS) * len(MODES):
        raise ValueError("Missing cells")
    return {
        "passed": True,
        "map_sha256": fingerprint(atlas),
        "checked_rows": len(tested),
        "identities": members,
        "assignment_sha256": fingerprint(lookup),
        "distinct_texts": len(lookup),
        "partial_bounds": partial,
        "checked_cells": tested,
    }
