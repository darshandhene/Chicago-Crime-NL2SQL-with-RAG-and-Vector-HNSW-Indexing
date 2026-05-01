"""
split_to_partitions.py - One-time prep for incremental ingestion demo
IS455 Final Project | Chicago Crime + 311

Reads the existing data/raw/*.csv files (full 2023 data) and splits them
into monthly Hive-style partitions under data/incremental/.

Output layout:
    data/incremental/crimes/year=2023/month=01/part-001.csv
    data/incremental/crimes/year=2023/month=02/part-001.csv
    ...
    data/incremental/311/year=2023/month=01/part-001.csv
    ...

Why this exists:
    Our raw CSVs are static (all of 2023 in one file). To demonstrate
    incremental ingestion (Lecture 12), we need data physically separated
    by partition so the pipeline can load "just November" as if it were
    arriving fresh. This script does that splitting one time.

Usage:
    python3 split_to_partitions.py

This script is idempotent: re-running overwrites the partition files
deterministically. The original data/raw/*.csv files are never modified.
"""

import os
import shutil

import duckdb


RAW_DIR = "data/raw"
INCREMENTAL_DIR = "data/incremental"

CRIMES_SRC = f"{RAW_DIR}/crimes.csv"
SR311_SRC = f"{RAW_DIR}/311_service_requests.csv"


def require_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required input file not found: {path}. "
            "Make sure the original raw CSVs are downloaded before splitting."
        )


def reset_partition_dir(subdir):
    """Wipe any existing partition output for a given source so re-runs are clean."""
    target = f"{INCREMENTAL_DIR}/{subdir}"
    if os.path.exists(target):
        shutil.rmtree(target)
        print(f"  Cleaned existing partitions at {target}")


def split_source(con, source_label, src_path, date_col, out_subdir):
    """
    Read a CSV with all-varchar columns, derive year+month from date_col,
    and write one CSV per (year, month) partition into Hive-style folders.
    """
    print(f"\n[SPLIT] {source_label}")
    print(f"  source : {src_path}")

    # Load as a temp view. ALL_VARCHAR preserves original strings exactly,
    # which matters because the raw layer should not lose precision.
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW src AS
        SELECT *,
               TRY_CAST(SUBSTR("{date_col}", 1, 4) AS INTEGER) AS _year,
               TRY_CAST(SUBSTR("{date_col}", 6, 2) AS INTEGER) AS _month
        FROM read_csv_auto('{src_path}', ALL_VARCHAR=TRUE)
    """)

    # Find all (year, month) combos present in the data
    partitions = con.execute("""
        SELECT _year, _month, COUNT(*) AS n
        FROM src
        WHERE _year IS NOT NULL AND _month IS NOT NULL
        GROUP BY _year, _month
        ORDER BY _year, _month
    """).fetchall()

    total = 0
    for year, month, n in partitions:
        out_dir = f"{INCREMENTAL_DIR}/{out_subdir}/year={year}/month={month:02d}"
        os.makedirs(out_dir, exist_ok=True)
        out_path = f"{out_dir}/part-001.csv"

        # Write the partition. Drop the helper columns so partition files
        # match the original schema exactly.
        con.execute(f"""
            COPY (
                SELECT * EXCLUDE (_year, _month)
                FROM src
                WHERE _year = {year} AND _month = {month}
            ) TO '{out_path}' (FORMAT CSV, HEADER TRUE)
        """)
        print(f"  year={year} month={month:02d} -> {n:,} rows -> {out_path}")
        total += n

    # Sanity check: did we account for every row that had a parseable date?
    checked = con.execute("""
        SELECT COUNT(*) FROM src WHERE _year IS NOT NULL AND _month IS NOT NULL
    """).fetchone()[0]
    skipped = con.execute("SELECT COUNT(*) FROM src").fetchone()[0] - checked

    print(f"  TOTAL  : {total:,} rows written across {len(partitions)} partitions")
    if skipped > 0:
        print(f"  SKIPPED: {skipped:,} rows had unparseable {date_col} values")


def main():
    require_file(CRIMES_SRC)
    require_file(SR311_SRC)

    os.makedirs(INCREMENTAL_DIR, exist_ok=True)
    reset_partition_dir("crimes")
    reset_partition_dir("311")

    # In-memory DuckDB is fine here; we're just shuffling files.
    con = duckdb.connect(":memory:")

    split_source(con, "Crimes", CRIMES_SRC, date_col="date", out_subdir="crimes")
    split_source(con, "311 Requests", SR311_SRC, date_col="created_date", out_subdir="311")

    con.close()
    print("\n[split_to_partitions.py] Done. Partitions written to data/incremental/")


if __name__ == "__main__":
    main()
