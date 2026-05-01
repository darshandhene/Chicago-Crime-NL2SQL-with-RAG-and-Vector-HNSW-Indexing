"""
rag_query.py - RAG pipeline over Chicago 311 corpus
IS455 Final Project | Lecture 16 (RAG as a Database System)

Architecture (as taught in Lecture 16):
    1. Question         -> embed query
    2. Retrieve         -> HNSW top-k, optionally with metadata filter
    3. Pack context     -> structured context packet with provenance
    4. Generate         -> LLM call (or rule-based fallback)
    5. Cite             -> every claim links back to source request_ids

Two answer modes:
    - 'rules' (default): Deterministic aggregation over retrieved chunks.
                         Doesn't require an API key. Good for demo/grading.
    - 'llm':             Calls Anthropic's API (requires ANTHROPIC_API_KEY).

Usage:
    # Rule-based answer (no API needed):
    python3 rag_query.py "What are common noise complaints?"

    # With ward filter:
    python3 rag_query.py "potholes" --ward 42

    # With status filter:
    python3 rag_query.py "graffiti reports" --status "Open"

    # LLM-backed:
    export ANTHROPIC_API_KEY=...
    python3 rag_query.py "summarize street light issues" --mode llm
"""

import argparse
import os
from collections import Counter
import pandas as pd

import duckdb
import numpy as np


DB_PATH = "chicago_crime.duckdb"


# ---------------------------------------------------------------------------
# Embedding (must match index)
# ---------------------------------------------------------------------------

def get_backend(con):
    row = con.execute("""
        SELECT backend, dim FROM vec_311_manifest
        ORDER BY run_id DESC LIMIT 1
    """).fetchone()
    if not row:
        raise RuntimeError("No embeddings found. Run embed_and_index.py first.")
    return row[0], row[1]


def embed_query(query, backend, dim, con):
    if backend == "sbert":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
    elif backend == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize
        corpus = [r[0] for r in con.execute(
            "SELECT text FROM vec_311_corpus ORDER BY chunk_id"
        ).fetchall()]
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                              stop_words="english", min_df=2)
        X = vec.fit_transform(corpus)
        svd = TruncatedSVD(n_components=dim, random_state=42)
        svd.fit(X)
        Q = svd.transform(vec.transform([query]))
        return normalize(Q, norm="l2", axis=1).astype(np.float32)[0]
    raise ValueError(f"Unknown backend: {backend}")


# ---------------------------------------------------------------------------
# Retrieval with metadata filters (Lecture 16 - "metadata gates")
# ---------------------------------------------------------------------------

def retrieve(con, query_vec, k=10, ward=None, status=None, service_type=None,
             date_after=None):
    """
    Retrieve top-k chunks with optional metadata filters.

    Lecture 16 stresses that metadata filters narrow the candidate set
    BEFORE ranking, which improves precision dramatically. DuckDB applies
    the WHERE clause and HNSW index together; the planner picks ordering.

    Note: the query vector is inlined as a SQL literal (not a `?` parameter)
    because DuckDB's HNSW optimizer only triggers when the vector is a
    constant. Other filter values (ward, status, etc.) stay parameterized.
    """
    dim = len(query_vec)
    qv_literal = "[" + ",".join(f"{float(x):.7f}" for x in query_vec) + "]"

    where_clauses = []
    params = []
    if ward is not None:
        where_clauses.append("ward = ?")
        params.append(ward)
    if status is not None:
        where_clauses.append("LOWER(status) = LOWER(?)")
        params.append(status)
    if service_type is not None:
        where_clauses.append("LOWER(service_type) LIKE LOWER(?)")
        params.append(f"%{service_type}%")
    if date_after is not None:
        where_clauses.append("request_date >= ?")
        params.append(date_after)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    sql = f"""
        SELECT
            chunk_id,
            request_id,
            request_date,
            service_type,
            status,
            ward,
            community_area,
            text,
            array_cosine_distance(embedding, {qv_literal}::FLOAT[{dim}]) AS dist
        FROM vec_311_corpus
        {where_sql}
        ORDER BY array_cosine_distance(embedding, {qv_literal}::FLOAT[{dim}])
        LIMIT {k}
    """
    return con.execute(sql, params).df()


# ---------------------------------------------------------------------------
# Context packet (Lecture 16 - structured provenance)
# ---------------------------------------------------------------------------

def build_context_packet(query, retrieved_df):
    """
    Pack retrieved chunks into a structured object the LLM (or rules engine)
    can consume. Each chunk carries provenance so we can cite later.
    """
    chunks = []
    for i, row in retrieved_df.iterrows():
        chunks.append({
            "rank":         i + 1,
            "request_id":   row["request_id"],
            "date":         str(row["request_date"]),
            "service_type": row["service_type"],
            "status":       row["status"],
            "ward":         row["ward"],
            "text":         row["text"],
            "similarity":   round(1 - row["dist"], 4),  # cos sim = 1 - cos dist
        })
    return {
        "query": query,
        "retrieved_at": str(np.datetime64("now")),
        "n_chunks": len(chunks),
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# Answer generation - rules-based (no LLM needed)
# ---------------------------------------------------------------------------

def answer_rules(packet):
    """
    Generate a deterministic summary by aggregating over retrieved chunks.
    This shows what RAG looks like WITHOUT an LLM - useful when grading
    and for understanding what 'context' actually contains.
    """
    chunks = packet["chunks"]
    if not chunks:
        return "No matching service requests found for this query."

    service_types = Counter(c["service_type"] for c in chunks)
    statuses = Counter(c["status"] for c in chunks if c["status"])
    wards = Counter(c["ward"] for c in chunks if c["ward"] is not None and not pd.isna(c["ward"]))


    avg_sim = sum(c["similarity"] for c in chunks) / len(chunks)

    lines = [
        f"Query: {packet['query']!r}",
        f"Retrieved {len(chunks)} matching 311 requests "
        f"(avg similarity {avg_sim:.3f}).",
        "",
        "Most common service types in results:",
    ]
    for st, n in service_types.most_common(5):
        lines.append(f"  - {st}: {n}")

    if statuses:
        lines.append("\nStatus distribution:")
        for st, n in statuses.most_common(3):
            lines.append(f"  - {st}: {n}")

    if wards:
        lines.append("\nTop wards:")
        for w, n in wards.most_common(5):
            lines.append(f"  - Ward {int(w)}: {n}")


    lines.append("\nSources (request_ids):")
    for c in chunks[:5]:
        lines.append(f"  [{c['rank']}] {c['request_id']}  "
                     f"({c['service_type']}, {c['date']}, ward {c['ward']})")
    if len(chunks) > 5:
        lines.append(f"  ... and {len(chunks)-5} more")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Answer generation - LLM (Anthropic API)
# ---------------------------------------------------------------------------

def answer_llm(packet):
    """Call Anthropic's API with the packed context."""
    try:
        import anthropic
    except ImportError:
        raise RuntimeError(
            "anthropic package not installed. Run: pip install anthropic"
        )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY not set. Use --mode rules to skip LLM."
        )

    # Format context as a readable block. Each chunk gets a citation marker.
    context_block = "\n\n".join(
        f"[{c['rank']}] (request_id={c['request_id']}, "
        f"date={c['date']}, ward={c['ward']})\n{c['text']}"
        for c in packet["chunks"]
    )

    prompt = (
        f"You are answering a question about Chicago 311 service requests. "
        f"Use ONLY the provided context. Cite each claim using the [N] markers. "
        f"If the context doesn't support an answer, say so.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {packet['query']}\n\n"
        f"Answer:"
    )

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


# ---------------------------------------------------------------------------
# Logging (Lecture 16 - monitoring retrievals)
# ---------------------------------------------------------------------------

def log_query(con, query, packet, mode, filters):
    con.execute("""
        CREATE TABLE IF NOT EXISTS rag_query_log (
            run_ts        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            query         VARCHAR,
            mode          VARCHAR,
            n_retrieved   INTEGER,
            avg_similarity DOUBLE,
            filters       VARCHAR,
            top_request_ids VARCHAR
        )
    """)
    avg_sim = (sum(c["similarity"] for c in packet["chunks"]) / len(packet["chunks"])
               if packet["chunks"] else 0.0)
    top_ids = ",".join(str(c["request_id"]) for c in packet["chunks"][:5])
    con.execute("""
        INSERT INTO rag_query_log VALUES (
            CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?
        )
    """, [query, mode, len(packet["chunks"]), avg_sim, str(filters), top_ids])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("query", help="Natural-language question")
    p.add_argument("--k", type=int, default=10, help="Top-k chunks to retrieve")
    p.add_argument("--mode", choices=["rules", "llm"], default="rules")
    p.add_argument("--ward", type=int, help="Filter by ward number")
    p.add_argument("--status", help="Filter by status (e.g. 'Open', 'Completed')")
    p.add_argument("--service-type", help="Filter by service type substring")
    p.add_argument("--date-after", help="Filter by request_date >= YYYY-MM-DD")
    args = p.parse_args()

    con = duckdb.connect(DB_PATH)
    con.execute("INSTALL vss")
    con.execute("LOAD vss")
    con.execute("SET hnsw_enable_experimental_persistence = true")

    backend, dim = get_backend(con)
    print(f"[INFO] backend={backend}, dim={dim}")

    qv = embed_query(args.query, backend, dim, con)
    retrieved = retrieve(con, qv, k=args.k, ward=args.ward, status=args.status,
                         service_type=args.service_type, date_after=args.date_after)
    print(f"[RETRIEVE] {len(retrieved)} chunks (filters: ward={args.ward}, "
          f"status={args.status}, service_type={args.service_type})")

    packet = build_context_packet(args.query, retrieved)

    print("\n" + "="*70)
    print(f"  ANSWER ({args.mode} mode)")
    print("="*70)

    if args.mode == "rules":
        print(answer_rules(packet))
    else:
        print(answer_llm(packet))

    print("\n" + "="*70)
    print("  RETRIEVED CHUNKS")
    print("="*70)
    for c in packet["chunks"][:5]:
        print(f"\n[{c['rank']}] sim={c['similarity']:.3f}  "
              f"id={c['request_id']}  date={c['date']}")
        print(f"    text: {c['text']}")

    filters = {"ward": args.ward, "status": args.status,
               "service_type": args.service_type, "date_after": args.date_after}
    log_query(con, args.query, packet, args.mode, filters)
    con.close()


if __name__ == "__main__":
    main()
