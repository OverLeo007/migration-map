"""Occurrence-level queries. Assignment is deliberately independent of multiplicity."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from .contract import canonical
from .storage import commit_part, compatible, load_json, require_local, save_json


def literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def table(db, sql: str, args=()) -> list[dict]:
    cursor = db.execute(sql, args)
    columns = [field[0] for field in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def open_warehouse(root: Path, dataset: dict, *, unknown: str | None = None):
    """Make stable views over a verified collection. One physical batch per digest."""
    root = require_local(root)
    db = duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "6GB",
            "preserve_insertion_order": "false",
        }
    )
    db.execute("SET TimeZone='UTC'")
    db.execute("SET temp_directory=" + literal(root / "scratch"))
    scans, seen, scopes = [], set(), Counter()
    for entry in dataset["inputs"]:
        cfg = entry["config"]
        file_id = cfg["sha256"]
        if file_id in seen:
            continue
        seen.add(file_id)
        kind = cfg["delivery"] if cfg["delivery"] != "unknown" else unknown
        if kind not in ("snapshot", "independent"):
            raise ValueError(
                "Unknown delivery: inspect both variants without promoting the map"
            )
        if kind == "snapshot":
            scopes[cfg["source"], cfg["scope"]] += 1
        paths, start = [], 1
        for part in entry["parts"]:
            expected = {"input": file_id, "cleaning": cfg["cleaning"], "first": start}
            if (
                not compatible(root, part, expected)
                or part["last"] - start + 1 != part["rows"]
            ):
                raise ValueError("Incomplete import part")
            paths.append(literal(root / part["path"]))
            start = part["last"] + 1
        if not entry["complete"] or start != entry["rows"] + 1:
            raise ValueError("Uncommitted import")
        scans.append(f"""SELECT {literal(file_id)} AS batch, {literal(cfg["source"])} AS platform,
            {literal(kind)} AS delivery, {literal(cfg["scope"])} AS scope, *
            FROM read_parquet([{",".join(paths)}])""")
    if len({item["config"]["cleaning"] for item in dataset["inputs"]}) != 1:
        raise ValueError("Mixing text preprocessing versions")
    db.execute("CREATE VIEW raw AS " + " UNION ALL ".join(scans))
    if any(v > 1 for v in scopes.values()):
        # Taking one representative per ordinal realizes MAX, including keys
        # that occur only in one snapshot. Independent batches retain every row.
        db.execute("""CREATE VIEW records AS
          SELECT * FROM raw WHERE delivery='independent' AND event_time IS NOT NULL
          UNION ALL
          SELECT * EXCLUDE (ordinal) FROM (
              SELECT *, row_number() OVER (PARTITION BY batch,exact_key ORDER BY row_id) AS ordinal
              FROM raw WHERE delivery='snapshot' AND event_time IS NOT NULL
          ) QUALIFY row_number() OVER (PARTITION BY platform,scope,exact_key,ordinal ORDER BY batch)=1""")
    else:
        db.execute(
            "CREATE VIEW records AS SELECT * FROM raw WHERE event_time IS NOT NULL"
        )
    return db


def discover_pair(db) -> dict | None:
    db.execute("""CREATE TEMP TABLE distinct_pairs AS
        SELECT DISTINCT group_id,triple FROM records WHERE platform='telegram'""")
    result = table(
        db,
        """SELECT a.group_id AS lhs,b.group_id AS rhs,count(*) AS common
         FROM distinct_pairs a JOIN distinct_pairs b USING(triple)
         WHERE a.group_id < b.group_id GROUP BY 1,2 ORDER BY 3 DESC,1,2 LIMIT 1""",
    )
    if not result:
        db.execute("DROP TABLE distinct_pairs")
        return None
    pair = result[0]
    for key in ("lhs", "rhs"):
        total = db.execute(
            "SELECT count(*) FROM distinct_pairs WHERE group_id=?", [pair[key]]
        ).fetchone()[0]
        pair[key + "_only"] = total - pair["common"]
    pair["union"] = pair["common"] + pair["lhs_only"] + pair["rhs_only"]
    db.execute("DROP TABLE distinct_pairs")
    return pair


def install_pair(db, pair):
    in_pair = (
        "false"
        if not pair
        else (
            f"platform='telegram' AND group_id IN ({literal(pair['lhs'])},{literal(pair['rhs'])})"
        )
    )
    db.execute(f"""CREATE OR REPLACE VIEW keyed AS SELECT *, ({in_pair}) AS in_pair,
                CASE WHEN {in_pair} THEN triple ELSE exact_key END AS mirror_key FROM records""")


BALANCE_SQL = """count(*) AS n_all, count(DISTINCT exact_key) AS n_exact,
    count(DISTINCT mirror_key) AS n_mirror,
    count(DISTINCT exact_key) FILTER (WHERE in_pair) AS pair_exact,
    count(DISTINCT mirror_key) FILTER (WHERE in_pair) AS pair_union"""


def balances(db, cutoff: str | None = None) -> list[dict]:
    before = "true"
    if cutoff:
        if datetime.fromisoformat(cutoff).tzinfo is None:
            raise ValueError("Include a timezone")
        before = f"event_time < TIMESTAMPTZ {literal(cutoff)}"
    results = []
    for phase, clause in [("before", "true"), ("after", "reason IS NULL")]:
        rows = table(
            db,
            f"""SELECT platform, {BALANCE_SQL}
            FROM keyed WHERE {before} AND {clause} GROUP BY 1 ORDER BY 1""",
        )
        results.extend(dict(r, phase=phase, cutoff=cutoff) for r in rows)
    return results


def period_table(
    db, pair: dict | None, months: list[str], output: Path, dataset: dict
) -> dict:
    """Persist all group/month indicators and all eligible multiplicities before sampling."""
    install_pair(db, pair)
    if not months or any(
        datetime.strptime(m, "%Y-%m").strftime("%Y-%m") != m for m in months
    ):
        raise ValueError("Use full UTC months")
    if any(i["config"]["delivery"] == "unknown" for i in dataset["inputs"]):
        raise ValueError("Unverified delivery type")
    root = require_local(output)
    config = {
        "dataset_id": dataset["dataset_id"],
        "pair": pair,
        "months": sorted(set(months)),
        "cleaning": dataset["inputs"][0]["config"]["cleaning"],
        "version": 1,
    }
    tag = hashlib.sha256(canonical(config)).hexdigest()
    directory = root / "periods" / tag
    plan = directory / "run_manifest.json"
    previous = load_json(plan) if plan.is_file() else {}
    save_json(directory / "experiment_config.json", config)
    manifest = {"config": config, "id": tag, "parts": [], "complete": False}
    for month in config["months"]:
        info = {
            "month": month,
            "input": tag,
            "model": None,
            "cleaning": config["cleaning"],
            "path": (directory / f"{month}.parquet").relative_to(root).as_posix(),
        }
        old = next((p for p in previous.get("parts", []) if p["month"] == month), None)
        if compatible(root, old, info):
            manifest["parts"].append(old)
            continue
        db.execute(f"""CREATE TEMP TABLE weighted AS
             SELECT platform,month,normalized,count(*) AS n_all,
                    count(DISTINCT exact_key) AS n_exact, count(DISTINCT mirror_key) AS n_mirror
             FROM keyed WHERE month={literal(month)} AND reason IS NULL GROUP BY 1,2,3""")
        expected = table(
            db,
            f"""SELECT platform,{BALANCE_SQL}
             FROM keyed WHERE month={literal(month)} AND reason IS NULL GROUP BY 1 ORDER BY 1""",
        )
        counts = table(
            db,
            """SELECT platform,sum(n_all) AS n_all,sum(n_exact) AS n_exact,
             sum(n_mirror) AS n_mirror FROM weighted GROUP BY 1 ORDER BY 1""",
        )
        if counts != [
            {k: v for k, v in row.items() if not k.startswith("pair_")}
            for row in expected
        ]:
            raise ValueError("Text weights disagree with record totals")
        n = db.execute("SELECT count(*) FROM weighted").fetchone()[0]
        info.update(rows=n, first=1 if n else 0, last=n, counts=counts)

        def output_part(tmp):
            db.execute(f"""COPY (SELECT * FROM weighted ORDER BY platform,normalized) TO {literal(tmp)}
                     (FORMAT PARQUET, COMPRESSION ZSTD)""")

        part = commit_part(
            root, info, output_part, lambda f: pq.read_metadata(f).num_rows
        )
        db.execute("DROP TABLE weighted")
        manifest["parts"].append(part)
        save_json(plan, manifest)
    manifest["complete"] = True
    save_json(plan, manifest)
    return manifest


def coverage(db) -> list[dict]:
    return table(
        db,
        """WITH groups AS (SELECT DISTINCT platform,group_id FROM records),
          months AS (SELECT DISTINCT unnest(generate_series(
            (SELECT date_trunc('month',min(event_time)) FROM records),
            (SELECT date_trunc('month',max(event_time)) FROM records), INTERVAL '1 month')) AS dt),
          measured AS (SELECT platform, group_id, month,count(*) AS n_source,
            count(*) FILTER (WHERE reason IS NULL) AS accepted,
            count(DISTINCT CAST(event_time AS DATE)) AS days_observed
            FROM records GROUP BY 1,2,3)
          SELECT g.platform,g.group_id,strftime(dt,'%Y-%m') AS period,n_source,accepted,days_observed,
            (n_source IS NOT NULL) AS observed
          FROM groups g CROSS JOIN months m LEFT JOIN measured c
          ON c.platform=g.platform AND c.group_id=g.group_id AND c.month=strftime(m.dt,'%Y-%m')
          ORDER BY 1,2,3""",
    )
