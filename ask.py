"""
ask.py - Unified natural-language query interface
Chicago Crime + 311 | IS455 Final Project

Architecture:
    1. ROUTER   - LLM classifies the question as 'sql' or 'rag'
    2. SQL PATH - LLM writes DuckDB SQL, we run it safely, LLM narrates result
    3. RAG PATH - embed → HNSW retrieve → LLM answers with citations

Why a router matters (Lecture 16):
    Vector search and structured SQL solve different problems. A question like
    "how many weapons violations?" needs aggregation over fact_crime_events.
    A question like "find noise complaints near downtown" needs semantic
    similarity over embedded 311 text. A router dispatches correctly so the
    user never has to think about which path applies.

Tables the SQL path can query (read-only, allow-listed):
    fact_crime_events, fact_311_requests, fact_311_daily
    dim_crime_type, dim_district, dim_location_type

Usage:
    # Set API key once:
    export ANTHROPIC_API_KEY=sk-ant-...

    # Ask anything:
    python3 ask.py "What are the top 10 most common crimes?"
    python3 ask.py "How many weapons violations were there?"
    python3 ask.py "Which district has the most arrests?"
    python3 ask.py "What is the arrest rate for theft?"
    python3 ask.py "Find noise complaints near downtown"
    python3 ask.py "How long does it take to close 311 requests on average?"
    python3 ask.py "What day of the week has the most crime?"
    python3 ask.py "Show me open 311 requests in ward 42"

    # Force a specific path (bypass router):
    python3 ask.py "top crimes" --path sql
    python3 ask.py "noisy neighborhood" --path rag

    # Show the generated SQL before running it:
    python3 ask.py "top 5 crimes" --show-sql

    # Verbose: show full context packet for RAG path
    python3 ask.py "noise complaints" --verbose
"""

import argparse
import json
import os
import re
import textwrap
import time

import duckdb
import numpy as np


DB_PATH = "chicago_crime.duckdb"

# ---------------------------------------------------------------------------
# Model config — change GROQ_MODEL here to try different options:
#   "llama-3.3-70b-versatile"   best quality for SQL + reasoning (recommended)
#   "llama-3.1-8b-instant"      fastest, good for routing
#   "llama4-scout-17b-16e-instruct"  Meta Llama 4, strong alternative
# ---------------------------------------------------------------------------
GROQ_MODEL = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Allowed tables (read-only allowlist - never let the LLM touch raw/staging)
# ---------------------------------------------------------------------------
ALLOWED_TABLES = {
    "fact_crime_events",
    "fact_311_requests",
    "fact_311_daily",
    "dim_crime_type",
    "dim_district",
    "dim_location_type",
}

BLOCKED_KEYWORDS = {
    "drop", "delete", "update", "insert", "alter", "create",
    "truncate", "replace", "attach", "detach", "copy", "export",
    "import", "pragma", "vacuum",
}

# ---------------------------------------------------------------------------
# Schema context (auto-built from DB; given to LLM for SQL generation)
# ---------------------------------------------------------------------------

SCHEMA_DESCRIPTION = """
You are querying a Chicago crime and 311 service request database in DuckDB.

TABLES AND COLUMNS:

fact_crime_events
  crime_id        BIGINT      -- unique crime identifier
  event_ts        TIMESTAMP   -- exact date/time of crime
  event_date      DATE        -- date only
  event_year      INTEGER     -- 2023
  crime_type      VARCHAR     -- e.g. 'THEFT', 'BATTERY', 'WEAPONS VIOLATION'
  crime_type_id   INTEGER     -- FK to dim_crime_type
  description     VARCHAR     -- sub-type detail (e.g. 'PLAIN VIEW')
  location_desc   VARCHAR     -- e.g. 'STREET', 'APARTMENT'
  location_type_id INTEGER    -- FK to dim_location_type
  beat            INTEGER     -- police beat
  district        INTEGER     -- police district number (1-25)
  arrest_made     BOOLEAN     -- whether an arrest was made
  is_domestic     BOOLEAN     -- whether domestic-related
  latitude        DOUBLE
  longitude       DOUBLE

fact_311_requests
  request_id      VARCHAR     -- unique service request ID
  created_ts      TIMESTAMP
  request_date    DATE
  completed_ts    TIMESTAMP
  completed_date  DATE
  status          VARCHAR     -- e.g. 'Completed', 'Open', 'In Progress'
  service_type    VARCHAR     -- e.g. 'Pothole in Street', 'Graffiti Removal'
  ward            INTEGER     -- Chicago ward (1-50)
  community_area  INTEGER
  days_to_close   INTEGER     -- NULL if not yet closed

fact_311_daily
  activity_date       DATE
  opened_requests     BIGINT
  closed_requests     BIGINT
  backlog_end_of_day  BIGINT  -- running cumulative backlog

dim_crime_type
  crime_type_id       INTEGER
  crime_type          VARCHAR
  total_occurrences   BIGINT

dim_district
  district_id         INTEGER
  crimes_in_district  BIGINT

dim_location_type
  location_type_id    INTEGER
  location_desc       VARCHAR
  total_occurrences   BIGINT

DUCKDB SQL NOTES:
- Use DATE_PART('dow', event_date) for day of week (0=Sunday, 6=Saturday)
- Use DATE_PART('month', event_date) for month number
- Use STRFTIME(date_col, '%A') for day name
- BOOLEAN columns: use "arrest_made = true" not "arrest_made = 1"
- For percentages: ROUND(100.0 * numerator / NULLIF(denominator, 0), 1)
- Always add LIMIT (default 20 unless the user specifies)
- Only query the tables listed above

FEW-SHOT EXAMPLES:
Q: What are the top 5 most common crimes?
A: SELECT crime_type, COUNT(*) AS total
   FROM fact_crime_events
   GROUP BY crime_type
   ORDER BY total DESC
   LIMIT 5;

Q: What is the arrest rate by crime type?
A: SELECT crime_type,
          COUNT(*) AS total,
          SUM(CASE WHEN arrest_made THEN 1 ELSE 0 END) AS arrests,
          ROUND(100.0 * SUM(CASE WHEN arrest_made THEN 1 ELSE 0 END)
                / NULLIF(COUNT(*), 0), 1) AS arrest_rate_pct
   FROM fact_crime_events
   GROUP BY crime_type
   ORDER BY total DESC
   LIMIT 10;

Q: Which district has the most crime?
A: SELECT district, COUNT(*) AS total_crimes
   FROM fact_crime_events
   WHERE district IS NOT NULL
   GROUP BY district
   ORDER BY total_crimes DESC
   LIMIT 5;

Q: How many weapons violations were there?
A: SELECT COUNT(*) AS total
   FROM fact_crime_events
   WHERE UPPER(crime_type) = 'WEAPONS VIOLATION';

Q: What day of the week has the most crime?
A: SELECT STRFTIME(event_date, '%A') AS day_name,
          COUNT(*) AS total_crimes
   FROM fact_crime_events
   GROUP BY day_name
   ORDER BY total_crimes DESC;

Q: What is the average time to close a 311 request by service type?
A: SELECT service_type,
          COUNT(*) AS total,
          ROUND(AVG(days_to_close), 1) AS avg_days_to_close
   FROM fact_311_requests
   WHERE days_to_close IS NOT NULL
   GROUP BY service_type
   ORDER BY avg_days_to_close DESC
   LIMIT 10;
"""

# ---------------------------------------------------------------------------
# Groq client helper
# ---------------------------------------------------------------------------

def get_client():
    """
    Returns a configured Groq client.

    Setup:
        pip install groq
        export GROQ_API_KEY=gsk_...   (free at console.groq.com)
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("Run: pip install groq")
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY not set.\n"
            "Get a free key at https://console.groq.com\n"
            "Then: export GROQ_API_KEY=gsk_..."
        )
    return Groq(api_key=key)


def llm(client, system, user, max_tokens=1024):
    """
    Single-turn LLM call via Groq. Returns the text response.

    Groq's API is OpenAI-compatible: system + user messages,
    response in choices[0].message.content.
    temperature=0.0 keeps SQL generation deterministic.
    """
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# STEP 1: ROUTER
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = """You are a query router for a Chicago crime analytics system.

Classify the user's question as either:
  sql  - requires counting, aggregating, ranking, filtering, or comparing
         structured data (crime counts, arrest rates, district stats, etc.)
  rag  - requires finding similar text descriptions, narratives, or
         service request descriptions (311 complaints, open requests, etc.)

Rules:
- Questions with "how many", "top N", "most common", "which district",
  "average", "rate", "count", "rank", "compare", "trend" → sql
- Questions asking to "find", "show me examples of", "what do people say
  about", "describe", "similar to" → rag
- Questions about 311 service REQUEST DESCRIPTIONS or complaints → rag
- Questions about 311 COUNTS, WAIT TIMES, BACKLOGS → sql
- When unsure, prefer sql

Respond with ONLY the word: sql
OR the word: rag
No explanation, no punctuation."""


def route(client, question):
    """Classify question as 'sql' or 'rag'. Returns 'sql' as fallback."""
    result = llm(client, ROUTER_SYSTEM, question, max_tokens=10).lower().strip()
    return "sql" if "sql" in result else "rag" if "rag" in result else "sql"


# ---------------------------------------------------------------------------
# STEP 2A: SQL PATH
# ---------------------------------------------------------------------------

SQL_GEN_SYSTEM = SCHEMA_DESCRIPTION + """

Your job: Write a single valid DuckDB SQL query that answers the question.

Rules:
- Output ONLY the SQL query. No explanation, no markdown, no backticks.
- Always include a LIMIT clause (default 20, less if the question implies it)
- Use only the tables listed above
- Never use DROP, DELETE, UPDATE, INSERT, CREATE, ALTER, TRUNCATE, COPY
- Prefer readable column aliases
- For percentage calculations use ROUND(..., 1)
"""

SQL_NARRATE_SYSTEM = """You are a data analyst presenting results to a
non-technical audience. You will receive:
1. A natural-language question
2. The SQL query that was run
3. The query results as JSON

Write a clear, concise natural-language answer (2-5 sentences). Lead with
the direct answer. Include specific numbers from the results. Do not explain
the SQL. Do not use bullet points for simple results; use prose. For ranked
lists (top 5, etc.), a short bulleted list is fine."""


def validate_sql(sql):
    """
    Safety check: reject anything that modifies data or touches
    tables outside our allowlist.
    """
    sql_lower = sql.lower()

    # Block destructive keywords
    for kw in BLOCKED_KEYWORDS:
        # Word-boundary check so 'select' doesn't trip on 'inserted'
        if re.search(rf'\b{kw}\b', sql_lower):
            raise ValueError(
                f"SQL contains blocked keyword '{kw}'. "
                "Only SELECT queries are allowed."
            )

    # Extract table names from FROM and JOIN clauses
    table_refs = re.findall(
        r'(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)',
        sql_lower
    )
    for ref in table_refs:
        if ref not in ALLOWED_TABLES:
            raise ValueError(
                f"Query references disallowed table '{ref}'. "
                f"Allowed: {sorted(ALLOWED_TABLES)}"
            )

    return True


def run_sql(con, sql):
    """Execute a validated SQL query with a row cap."""
    df = con.execute(sql).df()
    # Cap at 100 rows to avoid flooding the LLM context
    return df.head(100)


def format_results_for_llm(df):
    """Convert a DataFrame to compact JSON for the LLM."""
    records = df.to_dict(orient="records")
    # Round floats for readability
    for row in records:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 2)
    return json.dumps(records, default=str, indent=2)


def answer_sql(con, client, question, show_sql=False, verbose=False):
    """Full SQL path: generate → validate → run → narrate."""

    # Step 1: Generate SQL
    t0 = time.perf_counter()
    sql = llm(client, SQL_GEN_SYSTEM, question, max_tokens=512)

    # Strip any accidental markdown fences the model may add
    sql = re.sub(r"```(?:sql)?", "", sql).replace("```", "").strip()
    gen_ms = (time.perf_counter() - t0) * 1000

    if show_sql or verbose:
        print(f"\n[SQL GENERATED in {gen_ms:.0f}ms]\n{sql}\n")

    # Step 2: Validate
    try:
        validate_sql(sql)
    except ValueError as e:
        return f"[SAFETY] Query blocked: {e}"

    # Step 3: Run
    try:
        t0 = time.perf_counter()
        df = run_sql(con, sql)
        run_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        # If first attempt fails, send error back to LLM for one retry
        print(f"  [SQL ERROR] {e} — asking LLM to fix...")
        fix_prompt = (
            f"This DuckDB SQL query failed:\n\n{sql}\n\n"
            f"Error: {e}\n\n"
            f"Write a corrected version. Output ONLY the SQL."
        )
        sql = llm(client, SQL_GEN_SYSTEM, fix_prompt, max_tokens=512)
        sql = re.sub(r"```(?:sql)?", "", sql).replace("```", "").strip()
        if show_sql:
            print(f"[SQL RETRY]\n{sql}\n")
        try:
            validate_sql(sql)
            df = run_sql(con, sql)
            run_ms = 0
        except Exception as e2:
            return f"[ERROR] Could not generate a valid query: {e2}"

    if verbose:
        print(f"[SQL RESULT in {run_ms:.0f}ms]\n{df.to_string(index=False)}\n")

    if df.empty:
        return "The query returned no results. This may mean there is no data matching that criteria."

    # Step 4: Narrate
    results_json = format_results_for_llm(df)
    narrate_prompt = (
        f"Question: {question}\n\n"
        f"SQL: {sql}\n\n"
        f"Results:\n{results_json}"
    )
    t0 = time.perf_counter()
    answer = llm(client, SQL_NARRATE_SYSTEM, narrate_prompt, max_tokens=400)
    narrate_ms = (time.perf_counter() - t0) * 1000

    if verbose:
        print(f"[NARRATION in {narrate_ms:.0f}ms]")

    return answer, sql, df


# ---------------------------------------------------------------------------
# STEP 2B: RAG PATH (reuses logic from rag_query.py)
# ---------------------------------------------------------------------------

RAG_ANSWER_SYSTEM = """You are answering questions about Chicago 311 service
requests using retrieved examples as context. Use ONLY the provided context.
Cite each claim using [N] markers. If the context doesn't contain enough
information, say so clearly. Write in clear prose, 3-6 sentences."""


def get_embedding_backend(con):
    row = con.execute("""
        SELECT backend, dim FROM vec_311_manifest
        ORDER BY run_id DESC LIMIT 1
    """).fetchone()
    if not row:
        raise RuntimeError(
            "No embeddings found. Run embed_and_index.py first."
        )
    return row[0], row[1]


def embed_question(question, backend, dim, con):
    if backend == "sbert":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return model.encode([question], normalize_embeddings=True)[0].astype(np.float32)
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
        Q = svd.transform(vec.transform([question]))
        return normalize(Q, norm="l2", axis=1).astype(np.float32)[0]
    raise ValueError(f"Unknown backend: {backend}")


def rag_retrieve(con, query_vec, k=10):
    """Retrieve top-k semantically similar 311 chunks using HNSW."""
    dim = len(query_vec)
    qv_lit = "[" + ",".join(f"{float(x):.7f}" for x in query_vec) + "]"
    return con.execute(f"""
        SELECT chunk_id, request_id, request_date, service_type,
               status, ward, text,
               array_cosine_distance(embedding, {qv_lit}::FLOAT[{dim}]) AS dist
        FROM vec_311_corpus
        ORDER BY array_cosine_distance(embedding, {qv_lit}::FLOAT[{dim}])
        LIMIT {k}
    """).df()


def answer_rag(con, client, question, verbose=False):
    """Full RAG path: embed → retrieve → pack context → LLM answer."""
    backend, dim = get_embedding_backend(con)
    qv = embed_question(question, backend, dim, con)
    retrieved = rag_retrieve(con, qv, k=10)

    if retrieved.empty:
        return "No relevant 311 service requests found for this query.", None

    # Build context packet with provenance
    context_lines = []
    chunks = []
    for i, row in retrieved.iterrows():
        sim = round(1 - row["dist"], 4)
        line = (
            f"[{i+1}] request_id={row['request_id']}  "
            f"date={row['request_date']}  ward={row['ward']}\n"
            f"     {row['text']}  (similarity={sim})"
        )
        context_lines.append(line)
        chunks.append({
            "rank": i + 1,
            "request_id": row["request_id"],
            "date": str(row["request_date"]),
            "service_type": row["service_type"],
            "status": row["status"],
            "ward": row["ward"],
            "text": row["text"],
            "similarity": sim,
        })

    context_block = "\n\n".join(context_lines)
    prompt = (
        f"Context (retrieved 311 service requests):\n\n{context_block}\n\n"
        f"Question: {question}"
    )
    answer = llm(client, RAG_ANSWER_SYSTEM, prompt, max_tokens=400)

    if verbose:
        print(f"\n[RAG CHUNKS RETRIEVED: {len(chunks)}]")
        for c in chunks[:3]:
            print(f"  [{c['rank']}] sim={c['similarity']:.3f}  {c['text']}")

    return answer, chunks


# ---------------------------------------------------------------------------
# Query logging
# ---------------------------------------------------------------------------

def log_query(con, question, path_used, answer_text, sql=None,
              n_rows=None, n_chunks=None):
    con.execute("""
        CREATE TABLE IF NOT EXISTS ask_query_log (
            run_ts        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            question      VARCHAR,
            path_used     VARCHAR,   -- 'sql' or 'rag'
            sql_generated VARCHAR,
            rows_returned INTEGER,
            chunks_used   INTEGER,
            answer_length INTEGER
        )
    """)
    con.execute("""
        INSERT INTO ask_query_log VALUES (
            CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?
        )
    """, [question, path_used, sql, n_rows, n_chunks, len(answer_text)])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Ask natural-language questions about Chicago crime + 311 data"
    )
    p.add_argument("question", help="Your question in plain English")
    p.add_argument("--path", choices=["sql", "rag", "auto"], default="auto",
                   help="Force a specific path (default: auto-route)")
    p.add_argument("--show-sql", action="store_true",
                   help="Print the generated SQL query")
    p.add_argument("--verbose", action="store_true",
                   help="Show retrieved chunks / raw results")
    p.add_argument("--k", type=int, default=10,
                   help="Top-k for RAG retrieval")
    args = p.parse_args()

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"{DB_PATH} not found. Run incremental_build.py first."
        )

    con = duckdb.connect(DB_PATH)

    # Load VSS for RAG path (no-op if question goes SQL)
    try:
        con.execute("LOAD vss")
        con.execute("SET hnsw_enable_experimental_persistence = true")
    except Exception:
        pass  # VSS not needed if sql path is forced

    client = get_client()

    # ---- Route ----
    if args.path == "auto":
        print("[ROUTER] Classifying question...", end=" ", flush=True)
        path = route(client, args.question)
        print(f"→ {path.upper()} path")
    else:
        path = args.path
        print(f"[PATH] Forced → {path.upper()}")

    # ---- Execute ----
    print(f"\n{'='*65}")
    print(f"  Q: {args.question}")
    print(f"{'='*65}\n")

    sql_used = None
    rows_returned = None
    chunks_used = None

    if path == "sql":
        result = answer_sql(
            con, client, args.question,
            show_sql=args.show_sql,
            verbose=args.verbose,
        )
        if isinstance(result, str):
            # Error/safety message returned as plain string
            answer_text = result
        else:
            answer_text, sql_used, df = result
            rows_returned = len(df)
            if args.verbose or args.show_sql:
                print(f"[RESULTS — {rows_returned} rows]\n"
                      f"{df.to_string(index=False)}\n")

    else:  # rag
        result = answer_rag(
            con, client, args.question,
            verbose=args.verbose,
        )
        if isinstance(result, str):
            answer_text = result
        else:
            answer_text, chunks = result
            chunks_used = len(chunks) if chunks else 0

    print(f"A: {answer_text}\n")

    # ---- Log ----
    log_query(con, args.question, path, answer_text,
              sql=sql_used, n_rows=rows_returned, n_chunks=chunks_used)

    con.close()


if __name__ == "__main__":
    main()
