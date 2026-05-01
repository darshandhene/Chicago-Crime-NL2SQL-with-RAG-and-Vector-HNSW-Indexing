"""
embed_and_index.py - Vector embeddings + HNSW index
IS455 Final Project | Lectures 13-15 (Vector DB, Exact Search, ANN)

What this does:
    1. Loads 311 service request descriptions (the searchable corpus)
    2. Generates dense vector embeddings for each description
    3. Stores them in a DuckDB table with FLOAT[] columns
    4. Builds an HNSW index using DuckDB's VSS extension
    5. Records embedding metadata in a manifest

Three embedding backends:
    - 'sbert' (default): sentence-transformers all-MiniLM-L6-v2 (384-dim)
                          Best quality, requires ~500MB download on first run
    - 'tfidf':           Lightweight TF-IDF + SVD to 128 dims (sklearn)
                          Faster setup, weaker semantic understanding
    - 'gemini':          Google gemini-embedding-001 via the new google-genai SDK
                          Default 768-dim (also supports 1536, 3072)
                          Requires GEMINI_API_KEY env var
                          pip install google-genai
                          (NOTE: the old `google-generativeai` package is
                           deprecated and `text-embedding-004` is gone -
                           use the new SDK + `gemini-embedding-001`.)

Usage:
    # First-time install:
    pip install duckdb sentence-transformers numpy
    # OR for tfidf only:
    pip install duckdb scikit-learn numpy
    # OR for gemini:
    pip install duckdb google-genai numpy

    # Build embeddings + index (default backend = sbert):
    python3 embed_and_index.py

    # Use TF-IDF instead:
    python3 embed_and_index.py --backend tfidf

    # Use Gemini free tier:
    export GEMINI_API_KEY=your_key_here
    python3 embed_and_index.py --backend gemini

    # Limit corpus size for fast iteration:
    python3 embed_and_index.py --limit 5000

What the curated layer adds:
    - vec_311_corpus      : (chunk_id, request_id, text, dim, embedding, metadata...)
    - vec_311_manifest    : (run_id, backend, dim, n_chunks, build_secs, ...)
    - HNSW index on vec_311_corpus.embedding
"""

import argparse
import os
import time

import duckdb
import numpy as np


DB_PATH = "chicago_crime.duckdb"


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------

def embed_sbert(texts, batch_size=64):
    """Generate embeddings using sentence-transformers (best quality)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print(f"  Model loaded. Encoding {len(texts):,} texts...")
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # unit vectors -> cosine == dot product
    )
    return np.asarray(embs, dtype=np.float32), embs.shape[1]


def embed_gemini(texts, batch_size=100, output_dim=768,
                 task_type="RETRIEVAL_DOCUMENT"):
    """
    Generate embeddings using Google's gemini-embedding-001 via the new
    google-genai SDK. Default output dimension = 768 (also supports 1536, 3072).

    Why 768: HNSW build/query time grows with dim, and 768 is enough quality
    for our ~50k corpus while staying snappy. Bump to 1536/3072 only if recall
    against exact baseline is poor.

    Free tier (Gemini Developer API): see https://ai.google.dev/pricing
    Get a free key at: https://aistudio.google.com/apikey

    NOTE on the SDK migration:
        The old `google.generativeai` package is deprecated and the model
        `text-embedding-004` is no longer reachable on v1beta. We use the
        new `google-genai` package and `gemini-embedding-001` instead.

        Install:    pip install google-genai
        Uninstall:  pip uninstall google-generativeai   (optional cleanup)
    """
    import os
    import time

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError(
            "Run: pip install google-genai\n"
            "(The old `google-generativeai` package is deprecated.)"
        )

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) not set.\n"
            "Get a free key at https://aistudio.google.com/apikey\n"
            "Then: export GEMINI_API_KEY=your_key_here"
        )

    client = genai.Client(api_key=api_key)
    model = "gemini-embedding-001"

    print(f"  Encoding {len(texts):,} texts via {model} "
          f"(dim={output_dim}, batch_size={batch_size})...")

    all_embeddings = []
    n_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # New SDK call shape: client.models.embed_content(...)
        # Config carries output_dimensionality + task_type.
        try:
            resp = client.models.embed_content(
                model=model,
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=output_dim,
                    task_type=task_type,
                ),
            )
        except Exception as e:
            # Surface a clearer error if the API key/region is wrong, then re-raise
            print(f"    ERROR on batch {i//batch_size + 1}/{n_batches}: {e}")
            raise

        # resp.embeddings is a list of ContentEmbedding objects, each with .values
        for emb in resp.embeddings:
            all_embeddings.append(emb.values)

        batch_num = i // batch_size + 1
        if batch_num % 10 == 0 or batch_num == n_batches:
            print(f"    {min(i + batch_size, len(texts)):,} / {len(texts):,} "
                  f"({batch_num}/{n_batches} batches)")

        # Pace ourselves under free-tier rate limits.
        if i + batch_size < len(texts):
            time.sleep(0.05)

    embs = np.array(all_embeddings, dtype=np.float32)

    # gemini-embedding-001 returns NON-normalized vectors when output_dimensionality
    # is set to anything other than the model default (3072). Even when it returns
    # normalized, we re-normalize defensively so downstream cosine math is consistent.
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-9)
    return embs, output_dim


def embed_tfidf(texts, dim=128):
    """Lightweight TF-IDF + Truncated SVD reduction to dense vectors."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    print(f"  Fitting TF-IDF vectorizer...")
    vec = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
    )
    X = vec.fit_transform(texts)

    print(f"  Reducing to {dim} dimensions via SVD...")
    svd = TruncatedSVD(n_components=dim, random_state=42)
    X_dense = svd.fit_transform(X)
    X_dense = normalize(X_dense, norm="l2", axis=1)
    return X_dense.astype(np.float32), dim


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------

def build_corpus(con, limit=None):
    """
    Build the text corpus for embedding from 311 requests.

    Each chunk = one 311 request's combined text fields. We're not splitting
    individual requests further because they're already short (one sentence
    each). For longer documents you'd want recursive character chunking.

    Note: stg_311 stores service_type as an INTEGER code. The human-readable
    label (sr_type) lives in the raw CSV, so we join against that directly.
    """
    print("[CORPUS] Building 311 text corpus...")
    limit_clause = f"LIMIT {limit}" if limit else ""

    RAW_311 = "data/raw/311_service_requests.csv"

    corpus = con.execute(f"""
        SELECT
            f.request_id,
            f.request_date,
            r.sr_type        AS service_type,
            f.status,
            f.ward,
            f.community_area,
            CONCAT_WS(' | ',
                COALESCE(r.sr_type, ''),
                CASE WHEN f.status IS NOT NULL
                     THEN 'Status: ' || f.status ELSE NULL END,
                CASE WHEN f.ward IS NOT NULL
                     THEN 'Ward ' || f.ward::VARCHAR ELSE NULL END
            ) AS text
        FROM fact_311_requests f
        JOIN (
            SELECT DISTINCT sr_number AS request_id, sr_type
            FROM read_csv_auto('{RAW_311}', ALL_VARCHAR=TRUE)
            WHERE sr_type IS NOT NULL AND TRIM(sr_type) <> ''
        ) r ON f.request_id = r.request_id
        ORDER BY f.request_date
        {limit_clause}
    """).df()

    print(f"  Corpus size: {len(corpus):,} requests")
    if len(corpus) == 0:
        raise RuntimeError(
            "Corpus is empty. Check that data/raw/311_service_requests.csv exists "
            "and that request_ids match between fact_311_requests and the raw CSV."
        )
    print(f"  Sample text: {corpus['text'].iloc[0]!r}")
    return corpus


# ---------------------------------------------------------------------------
# Storage + indexing
# ---------------------------------------------------------------------------

def store_embeddings(con, corpus, embeddings, backend, dim):
    """Persist embeddings as FLOAT[dim] arrays in DuckDB."""
    print(f"\n[STORE] Persisting {len(embeddings):,} vectors of dim={dim}")

    # DuckDB's HNSW index requires fixed-size FLOAT[N] arrays, not VARCHAR.
    # We register a pandas DataFrame and let DuckDB cast.
    rows = []
    for i, (_, row) in enumerate(corpus.iterrows()):
        rows.append({
            "chunk_id":      i,
            "request_id":    row["request_id"],
            "request_date":  row["request_date"],
            "service_type":  row["service_type"],
            "status":        row["status"],
            "ward":          row["ward"],
            "community_area": row["community_area"],
            "text":          row["text"],
            "embedding":     embeddings[i].tolist(),
        })

    import pandas as pd
    df = pd.DataFrame(rows)
    con.register("staging_embeddings", df)

    # Drop any prior index/table so this is idempotent
    con.execute("DROP INDEX IF EXISTS idx_vec_311")
    con.execute("DROP TABLE IF EXISTS vec_311_corpus")

    con.execute(f"""
        CREATE TABLE vec_311_corpus AS
        SELECT
            chunk_id,
            request_id,
            request_date,
            service_type,
            status,
            ward,
            community_area,
            text,
            embedding::FLOAT[{dim}] AS embedding
        FROM staging_embeddings
    """)
    con.unregister("staging_embeddings")
    print(f"  Stored: {con.execute('SELECT COUNT(*) FROM vec_311_corpus').fetchone()[0]:,} rows")


def build_hnsw_index(con):
    """
    Build an HNSW index over the embedding column.

    HNSW (Hierarchical Navigable Small World) is the graph-based ANN index
    from Lecture 15. Tradeoffs vs IVF:
        - HNSW: better recall at high speed, more memory
        - IVF: less memory, requires a 'probe count' tuning knob
    DuckDB's VSS extension currently supports HNSW only.
    """
    print("\n[INDEX] Loading VSS extension and building HNSW index...")

    con.execute("INSTALL vss")
    con.execute("LOAD vss")

    # Persistent HNSW indexes are experimental in DuckDB - opt in.
    con.execute("SET hnsw_enable_experimental_persistence = true")

    t0 = time.time()
    # Default HNSW params: ef_construction=128, M=16. These are reasonable
    # for ~50k vectors. Cosine because we normalized embeddings to unit length.
    con.execute("""
        CREATE INDEX idx_vec_311
        ON vec_311_corpus
        USING HNSW (embedding)
        WITH (metric = 'cosine')
    """)
    elapsed = time.time() - t0
    print(f"  HNSW index built in {elapsed:.2f}s")
    return elapsed


def write_embedding_manifest(con, backend, dim, n_chunks, embed_secs, index_secs):
    con.execute("""
        CREATE TABLE IF NOT EXISTS vec_311_manifest (
            run_id        INTEGER,
            run_ts        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            backend       VARCHAR,
            dim           INTEGER,
            n_chunks      INTEGER,
            embed_secs    DOUBLE,
            index_secs    DOUBLE,
            notes         VARCHAR
        )
    """)
    next_id = con.execute(
        "SELECT COALESCE(MAX(run_id), 0) + 1 FROM vec_311_manifest"
    ).fetchone()[0]
    con.execute("""
        INSERT INTO vec_311_manifest VALUES (
            ?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?
        )
    """, [next_id, backend, dim, n_chunks, embed_secs, index_secs,
          "embed_and_index.py"])

    print("\n[MANIFEST] Embedding runs:")
    print(con.execute("""
        SELECT run_id, run_ts, backend, dim, n_chunks,
               ROUND(embed_secs, 2) AS embed_s,
               ROUND(index_secs, 2) AS index_s
        FROM vec_311_manifest ORDER BY run_id DESC LIMIT 5
    """).df().to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["sbert", "tfidf", "gemini"], default="sbert")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit corpus size (useful for fast iteration)")
    args = p.parse_args()

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"{DB_PATH} not found. Run incremental_build.py first."
        )

    con = duckdb.connect(DB_PATH)
    corpus = build_corpus(con, limit=args.limit)

    print(f"\n[EMBED] Backend: {args.backend}")
    t0 = time.time()
    if args.backend == "sbert":
        embeddings, dim = embed_sbert(corpus["text"].tolist())
    elif args.backend == "gemini":
        embeddings, dim = embed_gemini(corpus["text"].tolist())
    else:
        embeddings, dim = embed_tfidf(corpus["text"].tolist(), dim=128)
    embed_secs = time.time() - t0
    print(f"  Embedded {len(embeddings):,} chunks (dim={dim}) in {embed_secs:.2f}s")

    store_embeddings(con, corpus, embeddings, args.backend, dim)
    index_secs = build_hnsw_index(con)
    write_embedding_manifest(con, args.backend, dim, len(corpus),
                             embed_secs, index_secs)

    con.close()
    print("\n[embed_and_index] Done.")


if __name__ == "__main__":
    main()
