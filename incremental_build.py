"""
incremental_build.py - Watermark-based Incremental ETL Pipeline
Chicago Crime + 311 Service Requests
IS455 Final Project | Lecture 12 (Partitioning & Incremental Loads)

What's different from build.py:
    - Loads only NEW partitions since the last watermark
    - Uses Hive-style partitioned input (data/incremental/)
    - Tracks state in a `pipeline_state` table
    - Idempotent: re-running for the same target_month is a no-op (no dupes)
    - Rebuilds only AFFECTED daily aggregates in fact_311_daily

Design choices (covered in Lecture 12):
    - Watermark = "high water mark" of (year, month) successfully loaded
    - Raw layer accumulates: each run APPENDS new partition data
    - Staging is rebuilt from raw each run (cheap, avoids dedup edge cases)
    - Curated facts are rebuilt only for affected partitions (cheaper)
    - Dimensions are fully rebuilt (small, low cost)

Usage:
    # Initial backfill: load everything up to and including October 2023
    python3 incremental_build.py --until 2023-10

    # Incremental run 1: load November 2023
    python3 incremental_build.py --month 2023-11

    # Incremental run 2: load December 2023
    python3 incremental_build.py --month 2023-12

    # Replay (idempotent - should produce no row changes):
    python3 incremental_build.py --month 2023-12

    # Catch-up: load all months newer than the current watermark
    python3 incremental_build.py --catchup
"""

import argparse
import glob
import os
import re
import sys
from datetime import datetime

import duckdb


DB_PATH = "chicago_crime.duckdb"
INCREMENTAL_DIR = "data/incremental"
CURATED_DIR = "data/curated"

os.makedirs(CURATED_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_year_month(s):
    """Parse 'YYYY-MM' into (year, month) tuple."""
    m = re.match(r"^(\d{4})-(\d{1,2})$", s)
    if not m:
        raise ValueError(f"Expected YYYY-MM, got: {s}")
    year, month = int(m.group(1)), int(m.group(2))
    if not (1 <= month <= 12):
        raise ValueError(f"Month out of range: {month}")
    return year, month


def ym_key(year, month):
    """Pack (year, month) into a single sortable integer like 202311."""
    return year * 100 + month


def discover_partitions(source):
    """Find all (year, month) partition folders that exist on disk for a source."""
    pattern = f"{INCREMENTAL_DIR}/{source}/year=*/month=*"
    found = []
    for path in glob.glob(pattern):
        m = re.search(r"year=(\d{4})/month=(\d{2})", path)
        if m:
            found.append((int(m.group(1)), int(m.group(2))))
    return sorted(set(found))


def has_column(con, table, column_name):
    result = con.execute(
        f"SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = ?",
        [column_name],
    ).fetchone()[0]
    return result > 0


def pick_expr(con, table, candidates, transform=None, default="NULL"):
    """Return SQL expression for the first column in `candidates` that exists."""
    for column_name in candidates:
        if has_column(con, table, column_name):
            return transform(column_name) if transform else column_name
    return default


def audit(con, label, table, key_col=None):
    row_count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"  [AUDIT] {label:30s} rows={row_count:>10,}", end="")
    if key_col:
        nulls = con.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {key_col} IS NULL"
        ).fetchone()[0]
        dupes = con.execute(
            f"SELECT COUNT(*) FROM ("
            f"SELECT {key_col}, COUNT(*) c FROM {table} GROUP BY {key_col} HAVING c > 1)"
        ).fetchone()[0]
        print(f"  null_{key_col}={nulls:,}  dupe_{key_col}={dupes:,}")
    else:
        print()


# ---------------------------------------------------------------------------
# Pipeline state (watermark table)
# ---------------------------------------------------------------------------

def ensure_pipeline_state(con):
    """Create the watermark table if it doesn't exist."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_state (
            source              VARCHAR PRIMARY KEY,
            last_watermark_ym   INTEGER,            -- e.g. 202311
            last_run_ts         TIMESTAMP,
            partitions_loaded   INTEGER DEFAULT 0,
            rows_loaded_total   BIGINT  DEFAULT 0
        )
    """)
    # Initialize rows for our two sources if absent
    for source in ("crimes", "311"):
        con.execute("""
            INSERT INTO pipeline_state (source, last_watermark_ym, last_run_ts)
            SELECT ?, NULL, NULL
            WHERE NOT EXISTS (SELECT 1 FROM pipeline_state WHERE source = ?)
        """, [source, source])


def get_watermark(con, source):
    row = con.execute(
        "SELECT last_watermark_ym FROM pipeline_state WHERE source = ?",
        [source],
    ).fetchone()
    return row[0] if row else None


def update_watermark(con, source, new_ym, partitions_added, rows_added):
    con.execute("""
        UPDATE pipeline_state
        SET last_watermark_ym = GREATEST(COALESCE(last_watermark_ym, 0), ?),
            last_run_ts = CURRENT_TIMESTAMP,
            partitions_loaded = partitions_loaded + ?,
            rows_loaded_total = rows_loaded_total + ?
        WHERE source = ?
    """, [new_ym, partitions_added, rows_added, source])


# ---------------------------------------------------------------------------
# RAW layer - append new partitions
# ---------------------------------------------------------------------------

def ensure_raw_table(con, table, sample_partition_path):
    """Create the raw table from a sample partition's schema if it doesn't exist."""
    exists = con.execute("""
        SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?
    """, [table]).fetchone()[0]
    if not exists:
        # Create empty table with schema matching the source CSV (all VARCHAR)
        con.execute(f"""
            CREATE TABLE {table} AS
            SELECT *, NULL::INTEGER AS _load_year, NULL::INTEGER AS _load_month
            FROM read_csv_auto('{sample_partition_path}', ALL_VARCHAR=TRUE)
            WHERE 1=0
        """)
        print(f"  [INIT] Created empty raw table: {table}")


def load_partition(con, raw_table, source, year, month, key_col):
    """
    Load a single (year, month) partition into the raw table.
    Idempotent: deletes any prior data for this partition before inserting.

    Returns: rows inserted.
    """
    part_path = f"{INCREMENTAL_DIR}/{source}/year={year}/month={month:02d}/part-001.csv"
    if not os.path.exists(part_path):
        print(f"    SKIP  {source} {year}-{month:02d}: no file at {part_path}")
        return 0

    ensure_raw_table(con, raw_table, part_path)

    # Idempotency: remove anything previously loaded for this partition
    deleted = con.execute(f"""
        DELETE FROM {raw_table}
        WHERE _load_year = ? AND _load_month = ?
    """, [year, month]).fetchone()
    deleted_count = deleted[0] if deleted else 0

    # Insert the partition. Tag rows with their partition for later idempotency.
    inserted = con.execute(f"""
        INSERT INTO {raw_table}
        SELECT *, {year} AS _load_year, {month} AS _load_month
        FROM read_csv_auto('{part_path}', ALL_VARCHAR=TRUE)
    """).fetchone()

    # DuckDB's INSERT returns affected rows in some versions; fall back to count.
    rows = con.execute(f"""
        SELECT COUNT(*) FROM {raw_table}
        WHERE _load_year = ? AND _load_month = ?
    """, [year, month]).fetchone()[0]

    note = f"(replaced {deleted_count:,})" if deleted_count else ""
    print(f"    LOAD  {source} {year}-{month:02d}: +{rows:,} rows {note}")
    return rows


def select_partitions_to_load(con, source, mode, target_ym=None, until_ym=None):
    """
    Decide which partitions to load based on the mode and current watermark.

    Modes:
        'month'   -> just the single target_ym (idempotent replay supported)
        'until'   -> all partitions from (watermark+1) through until_ym, inclusive
        'catchup' -> all partitions newer than watermark
    """
    available = discover_partitions(source)
    if not available:
        return []

    watermark = get_watermark(con, source)

    if mode == "month":
        target = (target_ym // 100, target_ym % 100)
        return [target] if target in available else []

    if mode == "until":
        return [
            (y, m) for (y, m) in available
            if ym_key(y, m) <= until_ym
            and (watermark is None or ym_key(y, m) > watermark)
        ]

    if mode == "catchup":
        return [
            (y, m) for (y, m) in available
            if watermark is None or ym_key(y, m) > watermark
        ]

    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# STAGING layer - full rebuild from raw (cheap and safe)
# ---------------------------------------------------------------------------

def rebuild_staging(con):
    """
    Rebuild stg_crimes and stg_311 from raw tables.
    Full rebuild is intentional: it's cheap (~ms for 200K rows) and avoids
    every edge case of incremental dedup. Lecture 9 calls this 'idempotent
    rebuild from evidence layer'.
    """
    print("\n[STAGING] Rebuilding staging layer from raw...")

    con.execute("""
        CREATE OR REPLACE TABLE stg_crimes AS
        SELECT
            CAST(id                    AS BIGINT)    AS crime_id,
            CAST(date                  AS TIMESTAMP) AS event_ts,
            DATE_TRUNC('day', CAST(date AS TIMESTAMP))::DATE AS event_date,
            CAST(year                  AS INTEGER)   AS event_year,
            CAST(beat                  AS INTEGER)   AS beat,
            CAST(district              AS INTEGER)   AS district,
            TRIM(primary_type)                       AS crime_type,
            TRIM(description)                        AS description,
            TRIM(location_description)               AS location_desc,
            CAST(arrest                AS BOOLEAN)   AS arrest_made,
            CAST(domestic              AS BOOLEAN)   AS is_domestic,
            TRY_CAST(latitude          AS DOUBLE)    AS latitude,
            TRY_CAST(longitude         AS DOUBLE)    AS longitude,
            _load_year,
            _load_month
        FROM raw_crimes
        WHERE id IS NOT NULL AND date IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY date DESC) = 1
    """)
    audit(con, "stg_crimes", "stg_crimes", "crime_id")

    # 311 schema discovery (mirrors original build.py logic)
    request_id_expr = pick_expr(con, "raw_311",
        ["service_request_number", "sr_number", "request_id"],
        lambda c: f"TRIM({c})",
        default="CONCAT('row_', ROW_NUMBER() OVER (ORDER BY created_date))")
    created_ts_expr = pick_expr(con, "raw_311",
        ["creation_date", "created_date", "requested_datetime"],
        lambda c: f"TRY_CAST({c} AS TIMESTAMP)")
    completed_ts_expr = pick_expr(con, "raw_311",
        ["completion_date", "closed_date", "completed_date"],
        lambda c: f"TRY_CAST({c} AS TIMESTAMP)")
    status_expr = pick_expr(con, "raw_311", ["status", "request_status"],
        lambda c: f"TRIM({c})")
    service_type_expr = pick_expr(con, "raw_311",
        ["type_of_service_request", "service_name", "service_request_type"],
        lambda c: f"TRIM({c})")
    ward_expr = pick_expr(con, "raw_311", ["ward"],
        lambda c: f"TRY_CAST({c} AS INTEGER)")
    community_area_expr = pick_expr(con, "raw_311", ["community_area"],
        lambda c: f"TRY_CAST({c} AS INTEGER)")

    con.execute(f"""
        CREATE OR REPLACE TABLE stg_311 AS
        SELECT
            {request_id_expr}                            AS request_id,
            {created_ts_expr}                            AS created_ts,
            DATE_TRUNC('day', {created_ts_expr})::DATE   AS request_date,
            {completed_ts_expr}                          AS completed_ts,
            DATE_TRUNC('day', {completed_ts_expr})::DATE AS completed_date,
            {status_expr}                                AS status,
            {service_type_expr}                          AS service_type,
            {ward_expr}                                  AS ward,
            {community_area_expr}                        AS community_area,
            CASE
                WHEN {completed_ts_expr} IS NULL OR {created_ts_expr} IS NULL THEN NULL
                ELSE DATE_DIFF('day',
                    DATE_TRUNC('day', {created_ts_expr})::DATE,
                    DATE_TRUNC('day', {completed_ts_expr})::DATE)
            END                                          AS days_to_close,
            _load_year,
            _load_month
        FROM raw_311
        WHERE {created_ts_expr} IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY {request_id_expr}
            ORDER BY {created_ts_expr} DESC
        ) = 1
    """)
    audit(con, "stg_311", "stg_311", "request_id")


# ---------------------------------------------------------------------------
# CURATED layer - dimensions + facts
# ---------------------------------------------------------------------------

def rebuild_curated(con, affected_months=None):
    """
    Rebuild curated tables.

    Dimensions: full rebuild (small, cheap).
    Fact tables: full rebuild from staging (still cheap at this scale).
    fact_311_daily: rebuilt fully because backlog is a running cumulative
                    sum that needs all history to be correct.

    `affected_months` is recorded in the manifest but doesn't currently change
    behavior - shown here as a hook for future optimization.
    """
    print("\n[CURATED] Rebuilding dimensions and facts...")

    # ---- Dimensions ----
    con.execute("""
        CREATE OR REPLACE TABLE dim_crime_type AS
        SELECT
            ROW_NUMBER() OVER (ORDER BY crime_type) AS crime_type_id,
            crime_type,
            COUNT(*) AS total_occurrences
        FROM stg_crimes
        WHERE crime_type IS NOT NULL
        GROUP BY crime_type
    """)
    con.execute("""
        CREATE OR REPLACE TABLE dim_district AS
        SELECT district AS district_id, COUNT(*) AS crimes_in_district
        FROM stg_crimes
        WHERE district IS NOT NULL
        GROUP BY district
    """)
    con.execute("""
        CREATE OR REPLACE TABLE dim_location_type AS
        SELECT
            ROW_NUMBER() OVER (ORDER BY location_desc) AS location_type_id,
            location_desc,
            COUNT(*) AS total_occurrences
        FROM stg_crimes
        WHERE location_desc IS NOT NULL
        GROUP BY location_desc
    """)

    # ---- Fact: crime events ----
    pre = con.execute("SELECT COUNT(*) FROM stg_crimes").fetchone()[0]
    con.execute("""
        CREATE OR REPLACE TABLE fact_crime_events AS
        SELECT
            c.crime_id, c.event_ts, c.event_date, c.event_year,
            c.crime_type, ct.crime_type_id,
            c.description, c.location_desc, lt.location_type_id,
            c.beat, c.district,
            c.arrest_made, c.is_domestic,
            c.latitude, c.longitude,
            c._load_year, c._load_month
        FROM stg_crimes c
        LEFT JOIN dim_crime_type ct ON c.crime_type = ct.crime_type
        LEFT JOIN dim_location_type lt ON c.location_desc = lt.location_desc
    """)
    post = con.execute("SELECT COUNT(*) FROM fact_crime_events").fetchone()[0]
    if pre != post:
        print(f"  WARNING: fact_crime_events row count changed {pre}->{post} (join explosion?)")

    audit(con, "fact_crime_events", "fact_crime_events", "crime_id")

    # ---- Fact: 311 requests ----
    con.execute("""
        CREATE OR REPLACE TABLE fact_311_requests AS
        SELECT
            request_id, created_ts, request_date,
            completed_ts, completed_date,
            status, service_type, ward, community_area, days_to_close,
            _load_year, _load_month
        FROM stg_311
    """)
    audit(con, "fact_311_requests", "fact_311_requests", "request_id")

    # ---- Fact: 311 daily backlog ----
    # Note: we MUST rebuild this from all data because the running SUM
    # (backlog_end_of_day) depends on the entire history. This is a classic
    # case where 'incremental' doesn't mean 'cheap rebuild' - the math itself
    # forces a full scan. (Lecture 12: "running aggregates have full-history
    # dependency".)
    con.execute("""
        CREATE OR REPLACE TABLE fact_311_daily AS
        WITH request_days AS (
            SELECT request_date AS activity_date, COUNT(*) AS opened_requests
            FROM fact_311_requests
            GROUP BY request_date
        ), close_days AS (
            SELECT completed_date AS activity_date, COUNT(*) AS closed_requests
            FROM fact_311_requests
            WHERE completed_date IS NOT NULL
            GROUP BY completed_date
        ), calendar AS (
            SELECT activity_date FROM request_days
            UNION
            SELECT activity_date FROM close_days
        ), merged AS (
            SELECT
                c.activity_date,
                COALESCE(r.opened_requests, 0) AS opened_requests,
                COALESCE(cl.closed_requests, 0) AS closed_requests
            FROM calendar c
            LEFT JOIN request_days r ON c.activity_date = r.activity_date
            LEFT JOIN close_days cl ON c.activity_date = cl.activity_date
        )
        SELECT
            activity_date, opened_requests, closed_requests,
            SUM(opened_requests - closed_requests) OVER (
                ORDER BY activity_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS backlog_end_of_day
        FROM merged
        ORDER BY activity_date
    """)
    audit(con, "fact_311_daily", "fact_311_daily", "activity_date")


# ---------------------------------------------------------------------------
# Manifest (extended with incremental run metadata)
# ---------------------------------------------------------------------------

def write_manifest(con, run_mode, target_str, partitions_loaded, rows_added):
    con.execute("""
        CREATE TABLE IF NOT EXISTS run_manifest_v2 (
            run_id              INTEGER,
            run_ts              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            run_mode            VARCHAR,         -- 'month' | 'until' | 'catchup'
            target              VARCHAR,         -- e.g. '2023-11' or 'until 2023-10'
            partitions_loaded   INTEGER,
            rows_added          BIGINT,
            raw_crimes_rows     BIGINT,
            raw_311_rows        BIGINT,
            stg_crimes_rows     BIGINT,
            stg_311_rows        BIGINT,
            fact_crime_rows     BIGINT,
            fact_311_req_rows   BIGINT,
            fact_311_daily_rows BIGINT,
            crimes_watermark    INTEGER,
            sr311_watermark     INTEGER,
            notes               VARCHAR
        )
    """)
    next_id = con.execute(
        "SELECT COALESCE(MAX(run_id), 0) + 1 FROM run_manifest_v2"
    ).fetchone()[0]
    con.execute(f"""
        INSERT INTO run_manifest_v2 VALUES (
            {next_id}, CURRENT_TIMESTAMP, ?, ?, ?, ?,
            (SELECT COUNT(*) FROM raw_crimes),
            (SELECT COUNT(*) FROM raw_311),
            (SELECT COUNT(*) FROM stg_crimes),
            (SELECT COUNT(*) FROM stg_311),
            (SELECT COUNT(*) FROM fact_crime_events),
            (SELECT COUNT(*) FROM fact_311_requests),
            (SELECT COUNT(*) FROM fact_311_daily),
            (SELECT last_watermark_ym FROM pipeline_state WHERE source='crimes'),
            (SELECT last_watermark_ym FROM pipeline_state WHERE source='311'),
            'incremental run'
        )
    """, [run_mode, target_str, partitions_loaded, rows_added])

    print("\n[MANIFEST] Latest 5 runs:")
    df = con.execute("""
        SELECT run_id, run_ts, run_mode, target, partitions_loaded, rows_added,
               crimes_watermark, sr311_watermark
        FROM run_manifest_v2 ORDER BY run_id DESC LIMIT 5
    """).df()
    print(df.to_string(index=False))


# ---------------------------------------------------------------------------
# Parquet export
# ---------------------------------------------------------------------------

def export_parquet(con):
    print("\n[EXPORT] Writing curated tables to Parquet...")
    for table in ["fact_crime_events", "fact_311_requests", "fact_311_daily",
                  "dim_crime_type", "dim_district", "dim_location_type"]:
        path = f"{CURATED_DIR}/{table}.parquet"
        con.execute(f"COPY {table} TO '{path}' (FORMAT PARQUET)")
        print(f"  -> {path}")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def run(mode, target_arg):
    print(f"\n{'='*70}")
    print(f"[incremental_build] mode={mode}  target={target_arg}  ts={datetime.now()}")
    print(f"{'='*70}")

    con = duckdb.connect(DB_PATH)
    ensure_pipeline_state(con)

    # Determine target_ym for the load step
    target_ym = None
    until_ym = None
    target_str = target_arg or "(catchup)"
    if mode == "month":
        y, m = parse_year_month(target_arg)
        target_ym = ym_key(y, m)
    elif mode == "until":
        y, m = parse_year_month(target_arg)
        until_ym = ym_key(y, m)

    print("\n[STATE] Current watermarks:")
    print(con.execute("SELECT * FROM pipeline_state").df().to_string(index=False))

    total_partitions = 0
    total_rows_added = 0

    # ---- Load raw partitions for each source ----
    for source, raw_table, key_col in [
        ("crimes", "raw_crimes", "id"),
        ("311",    "raw_311",    "sr_number"),
    ]:
        partitions = select_partitions_to_load(
            con, source, mode, target_ym=target_ym, until_ym=until_ym
        )
        print(f"\n[RAW] {source}: {len(partitions)} partition(s) to load")

        if not partitions:
            print(f"    (nothing to do)")
            continue

        rows_added = 0
        max_ym = 0
        for (y, m) in partitions:
            n = load_partition(con, raw_table, source, y, m, key_col)
            rows_added += n
            max_ym = max(max_ym, ym_key(y, m))

        if max_ym:
            update_watermark(con, source, max_ym, len(partitions), rows_added)
        total_partitions += len(partitions)
        total_rows_added += rows_added

    if total_partitions == 0:
        print("\n[INFO] No new partitions loaded - pipeline up to date.")
        # Still rebuild staging/curated if user asked for a specific month replay
        # (this is the idempotent-replay path)

    # ---- Rebuild downstream layers ----
    rebuild_staging(con)
    rebuild_curated(con)
    export_parquet(con)
    write_manifest(con, mode, target_str, total_partitions, total_rows_added)

    print("\n[STATE] Updated watermarks:")
    print(con.execute("SELECT * FROM pipeline_state").df().to_string(index=False))

    con.close()
    print(f"\n[incremental_build] Complete.\n")


def cli():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--month", help="Load a single YYYY-MM partition")
    g.add_argument("--until", help="Load all partitions up to and including YYYY-MM")
    g.add_argument("--catchup", action="store_true",
                   help="Load all partitions newer than the current watermark")
    args = p.parse_args()

    if args.month:
        run("month", args.month)
    elif args.until:
        run("until", args.until)
    else:
        run("catchup", None)


if __name__ == "__main__":
    cli()
