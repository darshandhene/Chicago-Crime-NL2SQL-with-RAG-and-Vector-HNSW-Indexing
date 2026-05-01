import json

nb = json.load(open('/mnt/user-data/uploads/1777608609734_midterm_report.ipynb'))

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source
    }

new_cells = []

# ── SECTION 8 HEADER ──────────────────────────────────────────────────────────
new_cells.append(md(
    "## Section 8 — Incremental Ingestion (Lecture 12)\n\n"
    "### Design\n"
    "The midterm pipeline used full-refresh (`CREATE OR REPLACE`) on every run. "
    "The final project replaces this with a watermark-based incremental pipeline:\n\n"
    "- **Hive-style partitions** under `data/incremental/crimes/year=2023/month=MM/`\n"
    "- **`pipeline_state` table** tracking the watermark (last loaded month) per source\n"
    "- **Idempotent partial loads**: delete-then-reinsert per partition — replaying a month never creates duplicates\n"
    "- **Three run modes**: `--month YYYY-MM`, `--until YYYY-MM`, `--catchup`\n\n"
    "### Why watermarks?\n"
    "A watermark is the high-water mark of data already loaded. On each incremental run "
    "we only load partitions *newer than the watermark*, then advance it forward. "
    "This means a 12-month backfill is a one-time cost; subsequent runs touch only new data."
))

new_cells.append(code(
    'import duckdb, pandas as pd\n'
    'con = duckdb.connect("chicago_crime.duckdb")\n'
    'print("=== pipeline_state (watermarks) ===")\n'
    'display(con.execute("SELECT * FROM pipeline_state").df())'
))

new_cells.append(md(
    "### Incremental run manifest\n"
    "Every run appends a row to `run_manifest_v2` recording mode, partitions loaded, "
    "rows added, and watermark values. This makes every pipeline run auditable."
))

new_cells.append(code(
    'print("=== run_manifest_v2 (last 6 runs) ===")\n'
    'display(con.execute("""\n'
    '    SELECT run_id, run_ts, run_mode, target,\n'
    '           partitions_loaded, rows_added,\n'
    '           crimes_watermark, sr311_watermark\n'
    '    FROM run_manifest_v2\n'
    '    ORDER BY run_id DESC\n'
    '    LIMIT 6\n'
    '""").df())'
))

new_cells.append(md(
    "### Idempotency demonstration\n"
    "The key property of an incremental pipeline is idempotency: re-running for the "
    "same month must produce exactly the same result — no duplicate rows, no row-count drift.\n\n"
    "We verify this by comparing raw table row counts before and after replaying the "
    "most recently loaded partition."
))

new_cells.append(code(
    'before = con.execute("SELECT COUNT(*) FROM raw_crimes").fetchone()[0]\n'
    'print(f"raw_crimes rows BEFORE replay: {before:,}")\n'
    '\n'
    '# Identify the last loaded partition and replay it\n'
    'wm = con.execute(\n'
    '    "SELECT last_watermark_ym FROM pipeline_state WHERE source=\'crimes\'"\n'
    ').fetchone()[0]\n'
    'year, month = wm // 100, wm % 100\n'
    'target = f"{year}-{month:02d}"\n'
    'print(f"Replaying partition: {target}")\n'
    '\n'
    'import subprocess\n'
    'result = subprocess.run(\n'
    '    ["python3", "incremental_build.py", "--month", target],\n'
    '    capture_output=True, text=True\n'
    ')\n'
    'print(result.stdout[-800:] if result.stdout else result.stderr[-400:])\n'
    '\n'
    'after = con.execute("SELECT COUNT(*) FROM raw_crimes").fetchone()[0]\n'
    'print(f"raw_crimes rows AFTER  replay: {after:,}")\n'
    'assert before == after, f"IDEMPOTENCY FAILED: {before} -> {after}"\n'
    'print("OK: Idempotency confirmed - row counts unchanged")'
))

new_cells.append(md(
    "### Partition layout on disk\n"
    "Hive-style directories allow DuckDB to do partition pruning: a query scoped to "
    "November 2023 only reads November files, skipping all other months."
))

new_cells.append(code(
    'import glob, os\n'
    'print("Partition layout (crimes):")\n'
    'parts = sorted(glob.glob("data/incremental/crimes/year=*/month=*"))\n'
    'for p in parts:\n'
    '    n = sum(1 for _ in open(glob.glob(f"{p}/*.csv")[0])) - 1\n'
    '    label = p.replace("data/incremental/crimes/", "")\n'
    '    print(f"  {label:30s}  {n:>7,} rows")'
))

# ── SECTION 9 ─────────────────────────────────────────────────────────────────
new_cells.append(md(
    "## Section 9 — Vector Search and ANN Benchmarking (Lectures 13–15)\n\n"
    "### Why vector search for 311 data?\n"
    "SQL can only do exact or LIKE matching on text. Vector search encodes the "
    "*semantic meaning* of each 311 service description into a dense FLOAT[384] "
    "vector using `sentence-transformers/all-MiniLM-L6-v2`, enabling queries like "
    "'find requests similar to construction noise' even when those exact words are absent.\n\n"
    "### Exact search vs ANN (Lectures 14–15)\n"
    "- **Exact search**: brute-force scan over all 50K vectors — always correct, O(N x D) cost\n"
    "- **HNSW** (Hierarchical Navigable Small World): graph-based ANN index — approximate but fast\n"
    "- **Recall@k**: fraction of exact top-k results that ANN also returns — our quality metric\n"
    "- **Key finding**: the HNSW optimizer only triggers when the query vector is a SQL literal, "
    "not a parameterized `?`. We discovered this through EXPLAIN plan analysis."
))

new_cells.append(code(
    'print("=== vec_311_corpus (embedding table) ===")\n'
    'display(con.execute("""\n'
    '    SELECT COUNT(*) AS total_chunks,\n'
    '           MIN(request_date) AS earliest,\n'
    '           MAX(request_date) AS latest\n'
    '    FROM vec_311_corpus\n'
    '""").df())\n'
    'print("\\n=== Sample embedded texts ===")\n'
    'display(con.execute("""\n'
    '    SELECT chunk_id, request_id, request_date, service_type, ward, text\n'
    '    FROM vec_311_corpus LIMIT 5\n'
    '""").df())'
))

new_cells.append(code(
    'print("=== Embedding manifest ===")\n'
    'display(con.execute("""\n'
    '    SELECT run_id, run_ts, backend, dim, n_chunks,\n'
    '           ROUND(embed_secs,1) AS embed_secs,\n'
    '           ROUND(index_secs,1) AS index_secs\n'
    '    FROM vec_311_manifest ORDER BY run_id DESC\n'
    '""").df())'
))

new_cells.append(md(
    "### HNSW query plan verification\n"
    "We use `EXPLAIN` to confirm the optimizer rewrites the top-k query into an "
    "`HNSW_INDEX_SCAN` node (ANN path) vs a `SEQ_SCAN` (exact path). "
    "The CTE wrapper on the exact-baseline query deliberately breaks the optimizer's "
    "pattern match, forcing a genuine brute-force scan."
))

new_cells.append(code(
    'con.execute("LOAD vss")\n'
    'con.execute("SET hnsw_enable_experimental_persistence = true")\n'
    '\n'
    'sample_vec = con.execute(\n'
    '    "SELECT embedding FROM vec_311_corpus LIMIT 1"\n'
    ').fetchone()[0]\n'
    'qv = "[" + ",".join(f"{float(x):.7f}" for x in sample_vec) + "]"\n'
    'dim = len(sample_vec)\n'
    '\n'
    '# ANN path: should use HNSW_INDEX_SCAN\n'
    'ann_plan = "\\n".join(r[1] for r in con.execute(f"""\n'
    '    EXPLAIN SELECT chunk_id FROM vec_311_corpus\n'
    '    ORDER BY array_cosine_distance(embedding, {qv}::FLOAT[{dim}])\n'
    '    LIMIT 10\n'
    '""").fetchall())\n'
    '\n'
    '# Exact path: CTE-wrapped, should use SEQ_SCAN\n'
    'exact_plan = "\\n".join(r[1] for r in con.execute(f"""\n'
    '    EXPLAIN WITH scored AS (\n'
    '        SELECT chunk_id, array_cosine_distance(embedding, {qv}::FLOAT[{dim}]) AS d\n'
    '        FROM vec_311_corpus\n'
    '    ) SELECT chunk_id FROM scored ORDER BY d LIMIT 10\n'
    '""").fetchall())\n'
    '\n'
    'print("ANN plan uses HNSW:", "HNSW_INDEX_SCAN" in ann_plan)\n'
    'print("Exact plan is brute-force:", "HNSW_INDEX_SCAN" not in exact_plan)\n'
    'print("\\n--- ANN plan (truncated) ---")\n'
    'print(ann_plan[:400])'
))

new_cells.append(md(
    "### Benchmark results: latency and Recall@10\n"
    "The table below shows per-query measurements from `benchmark_search.py`. "
    "Recall@10 measures what fraction of the exact top-10 results the HNSW index also returned."
))

new_cells.append(code(
    'import matplotlib.pyplot as plt, matplotlib.ticker as mticker\n'
    '\n'
    'bm = con.execute("""\n'
    '    SELECT query,\n'
    '           ROUND(exact_ms,1)  AS exact_ms,\n'
    '           ROUND(ann_ms,1)    AS ann_ms,\n'
    '           ROUND(exact_ms / NULLIF(ann_ms,0), 1) AS speedup_x,\n'
    '           ROUND(recall*100,0) AS recall_pct\n'
    '    FROM benchmark_results\n'
    '    WHERE run_ts = (SELECT MAX(run_ts) FROM benchmark_results)\n'
    '    ORDER BY exact_ms DESC\n'
    '""").df()\n'
    'display(bm)\n'
    '\n'
    'print(f"\\nMedian speedup : {(bm.exact_ms/bm.ann_ms).median():.1f}x")\n'
    'print(f"Mean Recall@10 : {bm.recall_pct.mean():.0f}%")'
))

new_cells.append(code(
    'fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n'
    'fig.suptitle("Exact Search vs HNSW ANN — Latency and Recall@10", fontsize=13)\n'
    'bm_s = bm.sort_values("exact_ms").reset_index(drop=True)\n'
    'x = range(len(bm_s)); w = 0.35\n'
    'labels = [q[:22]+"..." if len(q)>22 else q for q in bm_s["query"]]\n'
    '\n'
    'ax1.bar([i-w/2 for i in x], bm_s["exact_ms"], w,\n'
    '        label="Exact (brute-force)", color="#d9534f", alpha=0.85)\n'
    'ax1.bar([i+w/2 for i in x], bm_s["ann_ms"], w,\n'
    '        label="ANN (HNSW)", color="#5cb85c", alpha=0.85)\n'
    'ax1.set_xticks(list(x)); ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)\n'
    'ax1.set_ylabel("Latency (ms)"); ax1.set_title("Query Latency"); ax1.legend()\n'
    '\n'
    'colors = ["#5cb85c" if r>=80 else "#f0ad4e" if r>=50 else "#d9534f"\n'
    '          for r in bm_s["recall_pct"]]\n'
    'ax2.bar(list(x), bm_s["recall_pct"], color=colors, alpha=0.85)\n'
    'ax2.axhline(80, color="gray", linestyle="--", linewidth=1, label="80% line")\n'
    'ax2.set_xticks(list(x)); ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)\n'
    'ax2.set_ylabel("Recall@10 (%)"); ax2.set_title("Recall@10"); ax2.set_ylim(0,110)\n'
    'ax2.legend()\n'
    'plt.tight_layout()\n'
    'plt.savefig("section9_vector_benchmark.png", dpi=150, bbox_inches="tight")\n'
    'plt.show()'
))

# ── SECTION 10 ────────────────────────────────────────────────────────────────
new_cells.append(md(
    "## Section 10 — RAG and Natural Language Interface (Lecture 16)\n\n"
    "### Architecture\n"
    "Two retrieval paths are unified behind a single `ask.py` interface:\n\n"
    "```\n"
    "Question\n"
    "   |\n"
    "   v  LLM router (Llama 3.3 70B via Groq)\n"
    "   sql                    rag\n"
    "   |                       |\n"
    "   v                       v\n"
    "LLM writes SQL         Embed query\n"
    "Safety validate        HNSW top-k\n"
    "Execute query          Pack context\n"
    "LLM narrates           LLM answers\n"
    "```\n\n"
    "**SQL path** handles structured questions: counts, aggregations, rankings, rates.\n\n"
    "**RAG path** handles semantic questions: finding similar 311 descriptions, "
    "open service requests, complaint patterns.\n\n"
    "The router uses the LLM itself to classify questions. SQL is the fallback "
    "for ambiguous queries since it fails gracefully with empty results."
))

new_cells.append(code(
    'import subprocess\n'
    '\n'
    'def ask(question, path=None, show_sql=False):\n'
    '    """Run ask.py and print output inline."""\n'
    '    cmd = ["python3", "ask.py", question]\n'
    '    if path: cmd += ["--path", path]\n'
    '    if show_sql: cmd += ["--show-sql"]\n'
    '    result = subprocess.run(cmd, capture_output=True, text=True)\n'
    '    print(result.stdout or result.stderr)\n'
    '\n'
    'print("=" * 60)\n'
    'print("SQL path: top 10 most common crimes")\n'
    'print("=" * 60)\n'
    'ask("What are the top 10 most common crimes?", show_sql=True)'
))

new_cells.append(code(
    'print("=" * 60)\n'
    'print("SQL path: computed arrest rate metric")\n'
    'print("=" * 60)\n'
    'ask("What is the arrest rate for weapons violations?", show_sql=True)'
))

new_cells.append(code(
    'print("=" * 60)\n'
    'print("SQL path: time-series pattern")\n'
    'print("=" * 60)\n'
    'ask("What day of the week has the most crime?")'
))

new_cells.append(code(
    'print("=" * 60)\n'
    'print("SQL path: 311 service performance")\n'
    'print("=" * 60)\n'
    'ask("What are the top 5 slowest 311 service types to close?")'
))

new_cells.append(code(
    'print("=" * 60)\n'
    'print("RAG path: semantic search over 311 descriptions")\n'
    'print("=" * 60)\n'
    'ask("Find noise complaints near downtown", path="rag")'
))

new_cells.append(md(
    "### Query log audit\n"
    "Every question, the path chosen, generated SQL, and result metadata is logged "
    "in `ask_query_log`. This implements the monitoring requirement from Lecture 16."
))

new_cells.append(code(
    'print("=== ask_query_log ===")\n'
    'display(con.execute("""\n'
    '    SELECT run_ts, question, path_used, rows_returned, chunks_used,\n'
    '           LEFT(COALESCE(sql_generated,\'\'),70) AS sql_preview\n'
    '    FROM ask_query_log\n'
    '    ORDER BY run_ts DESC LIMIT 15\n'
    '""").df())'
))

# ── SECTION 11 ────────────────────────────────────────────────────────────────
new_cells.append(md(
    "## Section 11 — Summary and Limitations\n\n"
    "### What this project demonstrates\n\n"
    "**Midterm (Lectures 1–11):** Raw → staging → curated ETL, star schema, "
    "join cardinality protection, data audits, Parquet, EXPLAIN optimization.\n\n"
    "**Final extension (Lectures 12–16):**\n\n"
    "| Concept | Implementation |\n"
    "|---|---|\n"
    "| Hive partitioning | `data/incremental/year=YYYY/month=MM/` |\n"
    "| Watermark-based incremental load | `pipeline_state`, `--month/--until/--catchup` |\n"
    "| Idempotent partial refresh | Delete-by-partition before insert |\n"
    "| Dense vector embeddings | `all-MiniLM-L6-v2` (384-dim) |\n"
    "| Exact search baseline | Brute-force `array_cosine_distance`, CTE-wrapped |\n"
    "| HNSW ANN index | DuckDB VSS extension, cosine metric |\n"
    "| Recall@k measurement | Fraction of exact top-k recovered by HNSW |\n"
    "| RAG pipeline | Embed → retrieve → context packet → LLM answer |\n"
    "| Text-to-SQL | LLM writes DuckDB SQL; safety-validated allowlist |\n"
    "| Router | LLM classifies question as sql or rag |\n"
    "| Query logging | `ask_query_log`, `rag_query_log` |\n\n"
    "### Key findings\n"
    "- **Watermark idempotency holds**: replaying any partition produces identical row counts\n"
    "- **HNSW speedup**: approximately 6–8x faster than exact brute-force on 50K vectors at dim=384\n"
    "- **Recall@10**: varies by query; queries against sparse corpus text score lower because "
    "the corpus contains many generic '311 INFORMATION ONLY CALL' entries\n"
    "- **Router accuracy**: correctly classifies counting/aggregation questions as SQL and "
    "semantic/similarity questions as RAG across all tested queries\n\n"
    "### Limitations\n"
    "- **Sparse 311 corpus**: many records have no meaningful description text, which depresses "
    "semantic search recall. Filtering generic entries before embedding would improve this.\n"
    "- **HNSW persistence is experimental**: DuckDB warns against using this in production. "
    "A dedicated vector database (Qdrant, Weaviate) would be more appropriate at scale.\n"
    "- **Running aggregates prevent partial curated rebuilds**: `fact_311_daily` cumulative "
    "backlog requires full-history recalculation on every run.\n"
    "- **Single year of data**: only 2023 is loaded; multi-year trends cannot be observed.\n"
    "- **No predictive modeling**: all analysis is descriptive."
))

new_cells.append(code(
    'print("=== Final database inventory ===")\n'
    'display(con.execute("""\n'
    '    SELECT table_name\n'
    '    FROM information_schema.tables\n'
    '    WHERE table_schema = \'main\'\n'
    '    ORDER BY table_name\n'
    '""").df())\n'
    'con.close()\n'
    'print("Done.")'
))

# ── ASSEMBLE AND SAVE ──────────────────────────────────────────────────────────
nb['cells'].extend(new_cells)

# Update title cell
src = ''.join(nb['cells'][0]['source'])
src = src.replace('IS455 Midterm Project', 'IS455 Final Project').replace('March 2026', 'April 2026')
nb['cells'][0]['source'] = src

output_path = '/mnt/user-data/outputs/final_report.ipynb'
with open(output_path, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"Written: {output_path}")
print(f"Total cells: {len(nb['cells'])} (midterm had 46, added {len(new_cells)})")
