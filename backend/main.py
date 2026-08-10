"""
Dual-Mode Agentic RAG Chatbot — FastAPI Backend
Stack: LangChain (Groq client only) + NumPy TF-IDF (vector search) + SQLite (structured data)

NOTE: This deliberately avoids faiss-cpu / scikit-learn / pandas / langchain-community.
Those pulled in ~590MB of compiled deps (scipy, faiss .so files, sklearn, pandas...),
which is well over Vercel's 250MB unzipped serverless-function size limit and caused
FUNCTION_INVOCATION_FAILED on every request. The corpus here is tiny (a few markdown
docs, ~200 CSV rows) so a plain NumPy TF-IDF + cosine-similarity implementation and
the stdlib csv/sqlite3 modules do the same job in a fraction of the size (~170MB).
"""

import os
import re
import json
import csv
import pickle
import sqlite3
import asyncio
from pathlib import Path
from typing import AsyncGenerator, Optional

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ─── Config ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DOCS_DIR  = BASE_DIR / "data" / "docs"
CSV_PATH  = BASE_DIR / "data" / "orders.csv"

# On Vercel (and other serverless platforms) the project filesystem is read-only —
# only /tmp is writable. Build the vector index and SQLite DB there at cold start.
WRITABLE_DIR = Path("/tmp/rag-chatbot") if os.getenv("VERCEL") else BASE_DIR
DB_PATH   = WRITABLE_DIR / "data" / "db" / "orders.db"
INDEX_DIR = WRITABLE_DIR / "data" / "index"

def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(BASE_DIR / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL_NAME   = "llama-3.1-8b-instant"
CURRENT_DATE = "15 June 2026"

# ─── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Dual-Mode RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ─── Globals ───────────────────────────────────────────────────────────────────
llm: Optional[ChatGroq]  = None
vocab: dict[str, int] = {}          # term -> column index
idf: Optional[np.ndarray] = None    # (vocab_size,)
doc_matrix: Optional[np.ndarray] = None  # (n_chunks, vocab_size), L2-normalised
index_docs: list[Document] = []
db_schema: str = ""
db_columns: list[str] = []

# Lazy initialisation state. On serverless (Vercel) we must NOT do heavy work at
# import/startup time — it makes cold starts crash the whole function. Instead we
# build the index + DB on the first request that actually needs them.
_init_lock = asyncio.Lock()
_initialized = False
_init_error: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


# ═══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE  (pure NumPy TF-IDF + cosine similarity, no faiss/sklearn)
# ═══════════════════════════════════════════════════════════════════════════════

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(
            page_content=text,
            metadata={"source": path.name,
                      "title": path.stem.replace("_", " ").title()}
        ))
    return docs


def _build_tfidf(texts: list[str]) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Fit a minimal TF-IDF matrix over `texts`. Returns (vocab, idf, matrix)."""
    tokenized = [tokenize(t) for t in texts]

    local_vocab: dict[str, int] = {}
    for tokens in tokenized:
        for tok in set(tokens):
            if tok not in local_vocab:
                local_vocab[tok] = len(local_vocab)

    n_docs, n_terms = len(texts), len(local_vocab)
    tf = np.zeros((n_docs, n_terms), dtype="float32")
    for row, tokens in enumerate(tokenized):
        for tok in tokens:
            tf[row, local_vocab[tok]] += 1.0

    df_counts = (tf > 0).sum(axis=0)  # document frequency per term
    local_idf = np.log((1.0 + n_docs) / (1.0 + df_counts)) + 1.0  # smoothed idf

    matrix = tf * local_idf
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    return local_vocab, local_idf.astype("float32"), matrix.astype("float32")


def _vectorize_query(question: str) -> np.ndarray:
    vec = np.zeros((1, len(vocab)), dtype="float32")
    for tok in tokenize(question):
        col = vocab.get(tok)
        if col is not None:
            vec[0, col] += 1.0
    vec = vec * idf
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def build_index(docs: list[Document]):
    global vocab, idf, doc_matrix, index_docs

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    print(f"  {len(docs)} docs → {len(chunks)} chunks")

    texts = [c.page_content for c in chunks]
    vocab, idf, doc_matrix = _build_tfidf(texts)
    index_docs = chunks

    # Persist
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(INDEX_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump({"vocab": vocab, "idf": idf}, f)
    with open(INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    np.save(INDEX_DIR / "doc_matrix.npy", doc_matrix)
    print("  Index saved.")


def load_index():
    global vocab, idf, doc_matrix, index_docs
    with open(INDEX_DIR / "vectorizer.pkl", "rb") as f:
        state = pickle.load(f)
    vocab, idf = state["vocab"], state["idf"]
    with open(INDEX_DIR / "chunks.pkl", "rb") as f:
        index_docs = pickle.load(f)
    doc_matrix = np.load(INDEX_DIR / "doc_matrix.npy")


def retrieve_docs(question: str, k: int = 4) -> list[Document]:
    if doc_matrix is None or doc_matrix.shape[0] == 0:
        return []
    qvec = _vectorize_query(question)
    scores = (doc_matrix @ qvec[0])
    top_k = min(k, len(index_docs))
    top_idx = np.argsort(-scores)[:top_k]
    return [index_docs[i] for i in top_idx if scores[i] > 0]


def setup_vectorstore():
    # Old deployments may have leftover faiss-based index files (index.faiss) from
    # before this rewrite — those are incompatible with the new format, so only
    # trust a cached index if it matches the current (npy-based) format.
    if (INDEX_DIR / "doc_matrix.npy").exists() and (INDEX_DIR / "vectorizer.pkl").exists():
        print("Loading existing TF-IDF index …")
        load_index()
    else:
        print("Building TF-IDF index from documents …")
        raw_docs = load_documents()
        build_index(raw_docs)


# ═══════════════════════════════════════════════════════════════════════════════
# SQLITE  (stdlib csv + sqlite3, no pandas)
# ═══════════════════════════════════════════════════════════════════════════════

def _infer_sql_type(values: list[str]) -> str:
    """Guess a SQLite column affinity from a sample of raw CSV string values."""
    non_empty = [v for v in values if v not in ("", None)]
    if not non_empty:
        return "TEXT"
    try:
        for v in non_empty:
            int(v)
        return "INTEGER"
    except ValueError:
        pass
    try:
        for v in non_empty:
            float(v)
        return "REAL"
    except ValueError:
        return "TEXT"


def build_sqlite_db():
    global db_columns
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    columns = [h.strip() for h in header]
    col_types = []
    for i, _ in enumerate(columns):
        sample = [row[i] for row in rows if i < len(row)]
        col_types.append(_infer_sql_type(sample))

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS orders")
    col_defs = ", ".join(f'"{c}" {t}' for c, t in zip(columns, col_types))
    cur.execute(f"CREATE TABLE orders ({col_defs})")

    placeholders = ", ".join("?" for _ in columns)

    def _cast(val: str, typ: str):
        if val == "":
            return None
        if typ == "INTEGER":
            return int(val)
        if typ == "REAL":
            return float(val)
        return val

    cast_rows = [
        tuple(_cast(row[i], col_types[i]) if i < len(row) else None
              for i in range(len(columns)))
        for row in rows
    ]
    cur.executemany(f"INSERT INTO orders VALUES ({placeholders})", cast_rows)
    conn.commit()
    conn.close()

    db_columns = columns
    print(f"SQLite DB built: {len(rows)} rows in 'orders' table")


def get_schema() -> str:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute("PRAGMA table_info(orders)")
    cols = cursor.fetchall()
    conn.close()
    col_defs = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
    return f"Table: orders\nColumns: {col_defs}"


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════════

async def ensure_initialized():
    """Build the vector store + SQLite DB on first use. Safe to call repeatedly.

    Runs inside a lock so concurrent requests during a cold start don't build the
    index twice. Heavy CPU work is offloaded to a thread so the event loop is not
    blocked. Raises HTTPException with a clear message if setup fails.
    """
    global llm, db_schema, _initialized, _init_error

    if _initialized:
        return

    async with _init_lock:
        if _initialized:
            return
        try:
            if GROQ_API_KEY:
                llm = ChatGroq(
                    api_key=GROQ_API_KEY,
                    model_name=MODEL_NAME,
                    temperature=0,
                    streaming=True,
                )
            else:
                llm = None

            def _build():
                setup_vectorstore()
                build_sqlite_db()
                return get_schema()

            db_schema = await asyncio.to_thread(_build)
            _initialized = True
            _init_error = None
            print(f"Initialization complete ✓  schema={db_schema[:60]}…")
        except Exception as e:  # noqa: BLE001
            _init_error = f"{type(e).__name__}: {e}"
            print(f"Initialization FAILED: {_init_error}")
            raise HTTPException(status_code=500, detail=f"Backend init failed: {_init_error}")


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTING
# ═══════════════════════════════════════════════════════════════════════════════

ROUTER_SYSTEM = """You are a routing agent for a company chatbot (Acme Corp).
Decide which tool(s) to invoke for the user question:

- "rag"  : questions about company policies, product info, FAQs, HR rules, returns/refunds
- "sql"  : questions about orders, revenue, customers, order counts, order status, amounts
- "both" : needs both policy/document info AND order/data at the same time
- "none" : completely unrelated to Acme Corp

Reply with ONLY a JSON object — no other text:
{"tools": ["rag"], "reason": "brief reason"}
"""

def sync_llm() -> ChatGroq:
    """Non-streaming LLM for routing and SQL generation."""
    return ChatGroq(api_key=GROQ_API_KEY, model_name=MODEL_NAME, temperature=0, streaming=False)


async def route_question(question: str) -> dict:
    msgs = [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=question)]
    resp = sync_llm().invoke(msgs)
    raw  = resp.content.strip()
    m = re.search(r'\{.*?\}', raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {"tools": ["rag"], "reason": "fallback"}


# ═══════════════════════════════════════════════════════════════════════════════
# RAG TOOL
# ═══════════════════════════════════════════════════════════════════════════════

def format_rag_context(docs: list[Document]) -> tuple[str, list[dict]]:
    parts, citations = [], []
    for i, doc in enumerate(docs):
        src   = doc.metadata.get("source", "unknown")
        title = doc.metadata.get("title", src)
        parts.append(f"[{i+1}] Source: {title}\n{doc.page_content}")
        citations.append({"id": i + 1, "source": src, "title": title})
    return "\n\n---\n\n".join(parts), citations


# ═══════════════════════════════════════════════════════════════════════════════
# SQL TOOL
# ═══════════════════════════════════════════════════════════════════════════════

def generate_sql(question: str) -> str:
    system = f"""You are a SQL expert. Generate a valid SQLite SELECT query.
Today's date is {CURRENT_DATE}.

Database schema:
{db_schema}

Rules:
- Use ONLY the columns listed in the schema above. Never invent columns.
- Use strftime('%Y-%m', order_date) for month-level date filters.
- "last month" relative to {CURRENT_DATE} is May 2026 → '2026-05'
- "this month" is June 2026 → '2026-06'
- Return ONLY the raw SQL query. No markdown, no explanation, no backticks.
"""
    msgs = [SystemMessage(content=system), HumanMessage(content=question)]
    resp = sync_llm().invoke(msgs)
    sql  = resp.content.strip()
    sql  = re.sub(r"```(?:sql)?", "", sql).strip("`").strip()
    return sql


def _format_rows_as_table(columns: list[str], rows: list[tuple]) -> str:
    str_rows = [[("" if v is None else str(v)) for v in row] for row in rows]
    widths = [len(c) for c in columns]
    for row in str_rows:
        for i, v in enumerate(row):
            widths[i] = max(widths[i], len(v))
    header = "  ".join(c.rjust(widths[i]) for i, c in enumerate(columns))
    lines = [header]
    for row in str_rows:
        lines.append("  ".join(v.rjust(widths[i]) for i, v in enumerate(row)))
    return "\n".join(lines)


def execute_sql(sql: str) -> tuple[str, str]:
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return "No results found.", ""

        if len(rows) > 20:
            table = _format_rows_as_table(columns, rows[:20])
            return f"{table}\n… ({len(rows)} rows total, showing first 20)", ""
        return _format_rows_as_table(columns, rows), ""
    except Exception as e:
        return "", str(e)


# ═══════════════════════════════════════════════════════════════════════════════
# ANSWER GENERATION (streaming)
# ═══════════════════════════════════════════════════════════════════════════════

def build_answer_messages(
    question: str,
    history: list[dict],
    rag_context: str = "",
    sql_query: str   = "",
    sql_result: str  = "",
    sql_error: str   = "",
) -> list:
    sys_parts = [
        f"You are a helpful assistant for Acme Corp. Today is {CURRENT_DATE}.",
        "Answer the user clearly and concisely using ONLY the provided context.",
        "Cite document sources as [1], [2], etc. when answering from documents.",
        "For out-of-scope questions say exactly: \"I don't have that information.\"",
        "Never hallucinate policy details or SQL column names.",
    ]

    if rag_context:
        sys_parts.append(f"\n## Document Context\n{rag_context}")

    if sql_query and not sql_error:
        sys_parts.append(f"\n## SQL Query Used\n{sql_query}")
        sys_parts.append(f"\n## Query Result\n{sql_result}")
    elif sql_error:
        sys_parts.append(f"\n## SQL Error (do not answer from data)\n{sql_error}")

    messages = [SystemMessage(content="\n".join(sys_parts))]
    for h in history[-6:]:
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        else:
            messages.append(AIMessage(content=h["content"]))
    messages.append(HumanMessage(content=question))
    return messages


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMING ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set.")

    question = req.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Empty message.")

    await ensure_initialized()

    async def event_generator() -> AsyncGenerator[str, None]:
        # 1. Route
        route = await route_question(question)
        tools = route.get("tools", ["rag"])
        if "both" in tools:
            tools = ["rag", "sql"]

        meta = {"tools_used": tools, "citations": [], "sql": ""}

        rag_context, citations, sql_query, sql_result, sql_error = "", [], "", "", ""

        # 2. RAG
        if "rag" in tools:
            docs = retrieve_docs(question)
            rag_context, citations = format_rag_context(docs)
            meta["citations"] = citations

        # 3. SQL
        if "sql" in tools:
            sql_query = generate_sql(question)
            meta["sql"] = sql_query
            if sql_query:
                sql_result, sql_error = execute_sql(sql_query)

        # 4. Emit metadata
        yield f"data: {json.dumps({'type': 'meta', **meta})}\n\n"

        # 5. Stream answer
        if "none" in tools:
            msg = "I don't have that information. I can only help with Acme Corp policies, product info, and order data."
            yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
        else:
            messages = build_answer_messages(
                question=question, history=req.history,
                rag_context=rag_context, sql_query=sql_query,
                sql_result=sql_result, sql_error=sql_error,
            )
            async for chunk in llm.astream(messages):
                token = chunk.content
                if token:
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "embeddings": "TF-IDF (pure NumPy, offline)",
        "groq_key_set": bool(GROQ_API_KEY),
        "initialized": _initialized,
        "init_error": _init_error,
    }


# ─── Serve frontend ────────────────────────────────────────────────────────────
# NOTE: we deliberately do NOT use app.mount(StaticFiles(...)) here. On Vercel a
# StaticFiles mount promotes the directory to the CDN at build time and strips it
# from the function bundle, which then makes FileResponse() crash at runtime.
# Serving the single HTML file directly from the bundled frontend/ dir is reliable.
FRONTEND_DIR = BASE_DIR / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"


@app.get("/")
def root():
    if INDEX_HTML.exists():
        return FileResponse(str(INDEX_HTML))
    return HTMLResponse(
        "<h1>Dual-Mode RAG Chatbot</h1><p>Frontend asset not found in bundle. "
        "API is available at <code>/health</code> and <code>/chat/stream</code>.</p>",
        status_code=200,
    )
