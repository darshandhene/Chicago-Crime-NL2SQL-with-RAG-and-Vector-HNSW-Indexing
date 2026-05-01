"""
benchmark_search.py - Exact vs ANN search comparison
IS455 Final Project | Lectures 14-15

Demonstrates:
    - Exact search: brute-force scan over all vectors (correctness baseline)
    - ANN search:   HNSW-indexed retrieval (fast, approximate)
    - Recall@k:     fraction of exact top-k results recovered by ANN
    - Latency:      p50 / p95 over a query workload

Why this matters (from Lecture 15):
    Exact search is the correctness baseline - it always returns the true
    top-k. ANN trades a small amount of recall for a large speedup. For
    most production RAG, recall@10 of 0.9+ is acceptable.

Usage:
    python3 benchmark_search.py
    python3 benchmark_search.py --queries 100 --k 10
"""

import argparse
import os
import time
from statistics import median

import duckdb
import numpy as np


DB_PATH = "chicago_crime.duckdb"

# Query set chosen to span the kinds of issues real Chicago residents file.
# These will be embedded with the same backend used to build the index.
DEFAULT_QUERIES = [
    "loud noise complaint at night",
    "pothole damaging cars",
    "garbage not picked up",
    "graffiti on building wall",
    "street light not working",
    "abandoned vehicle on street",
    "tree branch fallen blocking road",
    "rats in alley",
    "water leak from main",
    "dangerous building condition",
]


def get_backend_info(con):
    """Read what backend was used to build the index."""
    row = con.execute("""
        SELECT backend, dim FROM vec_311_manifest
        ORDER BY run_id DESC LIMIT 1
    """).fetchone()
    if not row:
        raise RuntimeError("No embeddings found. Run embed_and_index.py first.")
    return row[0], row[1]


def embed_queries(queries, backend, dim, con):
    """Embed query strings using the same backend used at index time."""
    if backend == "sbert":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return model.encode(queries, normalize_embeddings=True).astype(np.float32)

    elif backend == "tfidf":
        # For TF-IDF we'd need to persist the fitted vectorizer + SVD.
        # Simplest demo: re-fit on the corpus and transform queries.
        # (In production you'd pickle the vectorizer alongside the index.)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize

        corpus_texts = [r[0] for r in con.execute(
            "SELECT text FROM vec_311_corpus ORDER BY chunk_id"
        ).fetchall()]
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                              stop_words="english", min_df=2)
        X = vec.fit_transform(corpus_texts)
        svd = TruncatedSVD(n_components=dim, random_state=42)
        svd.fit(X)
        Q = svd.transform(vec.transform(queries))
        return normalize(Q, norm="l2", axis=1).astype(np.float32)

    raise ValueError(f"Unknown backend: {backend}")


def _format_vec_literal(vec):
    """
    Inline a query vector as a SQL ARRAY literal.

    Why: DuckDB's HNSW optimizer ONLY rewrites ORDER BY array_cosine_distance(...)
    into HNSW_INDEX_SCAN when the second argument is a CONSTANT array. If we
    pass the vector via a parameterized `?` placeholder, the planner can't see
    its value, so it falls back to a brute-force seq_scan. Inlining the vector
    as a literal solves this.

    Yes, inlining numbers into SQL is normally a security smell - here it's a
    benchmark on local data with float values we generated ourselves, so it's
    fine.
    """
    return "[" + ",".join(f"{float(x):.7f}" for x in vec) + "]"


def exact_search(con, query_vec, k):
    """
    Brute-force scan (the correctness baseline).

    To force a true sequential scan even though an HNSW index exists, we
    wrap the distance calculation in a CTE and ORDER BY the alias in the
    outer query. The HNSW optimizer pattern-matches the
    `ORDER BY array_cosine_distance(col, const) LIMIT k` shape directly;
    when the ORDER BY references a CTE column instead, the rewrite is
    skipped and we get the brute-force baseline we want.

    Why not `disabled_optimizers='hnsw_index_scan'`? That pragma only knows
    DuckDB-core optimizer names; HNSW is provided by the VSS extension and
    isn't in that list. The query-shape trick is portable.
    """
    qv = _format_vec_literal(query_vec)
    dim = len(query_vec)
    sql = f"""
        WITH scored AS (
            SELECT chunk_id, text,
                   array_cosine_distance(embedding, {qv}::FLOAT[{dim}]) AS dist
            FROM vec_311_corpus
        )
        SELECT chunk_id, text, dist
        FROM scored
        ORDER BY dist
        LIMIT {k}
    """
    rows = con.execute(sql).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def ann_search(con, query_vec, k):
    """
    HNSW-indexed search. The vector is inlined as a literal AND the query
    matches the exact pattern the optimizer expects:
        ORDER BY array_cosine_distance(col, <const_array>) LIMIT k
    """
    qv = _format_vec_literal(query_vec)
    dim = len(query_vec)
    sql = f"""
        SELECT chunk_id, text,
               array_cosine_distance(embedding, {qv}::FLOAT[{dim}]) AS dist
        FROM vec_311_corpus
        ORDER BY array_cosine_distance(embedding, {qv}::FLOAT[{dim}])
        LIMIT {k}
    """
    rows = con.execute(sql).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def verify_index_used(con, query_vec, k):
    """
    Run EXPLAIN to confirm the ANN query gets HNSW_INDEX_SCAN and the
    exact-baseline query gets a SEQ_SCAN. Both plans get returned.
    """
    qv = _format_vec_literal(query_vec)
    dim = len(query_vec)

    # ANN-style: should use HNSW_INDEX_SCAN
    ann_plan = "\n".join(row[1] for row in con.execute(f"""
        EXPLAIN
        SELECT chunk_id
        FROM vec_311_corpus
        ORDER BY array_cosine_distance(embedding, {qv}::FLOAT[{dim}])
        LIMIT {k}
    """).fetchall())

    # Exact-style: CTE-wrapped, should NOT use HNSW
    exact_plan = "\n".join(row[1] for row in con.execute(f"""
        EXPLAIN
        WITH scored AS (
            SELECT chunk_id,
                   array_cosine_distance(embedding, {qv}::FLOAT[{dim}]) AS dist
            FROM vec_311_corpus
        )
        SELECT chunk_id FROM scored ORDER BY dist LIMIT {k}
    """).fetchall())

    ann_ok = "HNSW_INDEX_SCAN" in ann_plan
    exact_ok = "HNSW_INDEX_SCAN" not in exact_plan
    return ann_ok, exact_ok, ann_plan, exact_plan


def recall_at_k(exact_results, ann_results):
    """Fraction of exact top-k chunk_ids that ANN also returned."""
    exact_ids = {r[0] for r in exact_results}
    ann_ids = {r[0] for r in ann_results}
    if not exact_ids:
        return 0.0
    return len(exact_ids & ann_ids) / len(exact_ids)


def time_search(fn, *args, repeat=3):
    """Run a search function multiple times, return min latency in ms."""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return min(times)  # min = least noise


def benchmark(queries, k):
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"{DB_PATH} not found.")

    con = duckdb.connect(DB_PATH)
    con.execute("INSTALL vss")
    con.execute("LOAD vss")
    con.execute("SET hnsw_enable_experimental_persistence = true")

    backend, dim = get_backend_info(con)
    n_corpus = con.execute("SELECT COUNT(*) FROM vec_311_corpus").fetchone()[0]
    print(f"\n[CONFIG] backend={backend} dim={dim} corpus_size={n_corpus:,} k={k}")
    print(f"         queries={len(queries)}\n")

    print("[EMBED] Embedding queries...")
    Q = embed_queries(queries, backend, dim, con)

    # Verify HNSW is actually being used before benchmarking.
    # Without this check, ANN can be slower than exact (which means the
    # planner is doing brute-force scans through the ANN code path).
    print("\n[VERIFY] Checking query plans...")
    ann_ok, exact_ok, ann_plan, exact_plan = verify_index_used(con, Q[0], k)

    if not ann_ok:
        print("  WARNING: ANN query plan did NOT use HNSW_INDEX_SCAN.")
        print("  ANN plan:\n" + ann_plan + "\n")
    else:
        print("  OK - ANN query uses HNSW_INDEX_SCAN")

    if not exact_ok:
        print("  WARNING: Exact baseline IS using HNSW (should be brute force).")
        print("  Exact plan:\n" + exact_plan + "\n")
    else:
        print("  OK - Exact baseline uses brute-force scan (no HNSW)")
    print()

    print("\n" + "="*90)
    print(f"{'#':>3}  {'query':40s}  {'exact_ms':>9}  {'ann_ms':>8}  "
          f"{'speedup':>8}  {'recall':>7}")
    print("="*90)

    exact_times, ann_times, recalls = [], [], []
    for i, (q, qv) in enumerate(zip(queries, Q)):
        exact_ms = time_search(exact_search, con, qv, k)
        ann_ms = time_search(ann_search, con, qv, k)

        e_results = exact_search(con, qv, k)
        a_results = ann_search(con, qv, k)
        r = recall_at_k(e_results, a_results)

        exact_times.append(exact_ms)
        ann_times.append(ann_ms)
        recalls.append(r)

        speedup = exact_ms / ann_ms if ann_ms > 0 else 0.0
        print(f"{i:>3}  {q[:40]:40s}  {exact_ms:>9.2f}  {ann_ms:>8.2f}  "
              f"{speedup:>7.1f}x  {r:>7.2%}")

    print("="*90)
    print(f"\n[SUMMARY]")
    print(f"  Exact search    median: {median(exact_times):>7.2f} ms")
    print(f"  ANN search      median: {median(ann_times):>7.2f} ms")
    print(f"  Speedup         median: {median(exact_times)/median(ann_times):>7.1f}x")
    print(f"  Recall@{k}        mean  : {sum(recalls)/len(recalls):>7.2%}")

    # Persist results for the report
    con.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_results (
            run_ts        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            query         VARCHAR,
            k             INTEGER,
            exact_ms      DOUBLE,
            ann_ms        DOUBLE,
            recall        DOUBLE
        )
    """)
    for q, et, at, r in zip(queries, exact_times, ann_times, recalls):
        con.execute(
            "INSERT INTO benchmark_results VALUES (CURRENT_TIMESTAMP, ?, ?, ?, ?, ?)",
            [q, k, et, at, r]
        )
    con.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=10, help="Top-k for retrieval")
    p.add_argument("--queries-file", help="Path to file with one query per line")
    args = p.parse_args()

    queries = DEFAULT_QUERIES
    if args.queries_file:
        with open(args.queries_file) as f:
            queries = [line.strip() for line in f if line.strip()]

    benchmark(queries, args.k)


if __name__ == "__main__":
    main()
