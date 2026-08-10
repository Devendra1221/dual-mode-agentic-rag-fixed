# Dual-Mode Agentic RAG Chatbot

A production-grade chatbot for **Acme Corp** that answers questions from two distinct knowledge sources using LangChain, Groq, ChromaDB, and SQLite.

---

## Architecture

```
User Question
     │
     ▼
┌─────────────┐
│  Router LLM │  ← Groq Llama-3.1-8b-instant
│  (JSON out) │     decides: rag / sql / both / none
└──────┬──────┘
       │
  ┌────┴────┐
  │         │
  ▼         ▼
RAG Tool  SQL Tool
  │         │
ChromaDB  SQLite
  │   (text-to-SQL)
Markdown    │
  docs      │
  │         │
  └────┬────┘
       │
       ▼
┌─────────────┐
│  Answer LLM │  ← streams token-by-token via SSE
│  (streamed) │
└─────────────┘
       │
       ▼
  FastAPI SSE → Browser
```

### Components

| Layer | Choice | Reason |
|---|---|---|
| LLM | Groq `llama-3.1-8b-instant` | Fast inference, free tier, good instruction following |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) | OSS, runs on CPU, 384-dim, great quality/speed tradeoff |
| Vector store | ChromaDB (local) | Zero-ops, persists to disk, simple Python API |
| Structured store | SQLite | Lightweight, no server needed, pandas integration |
| Backend | FastAPI + SSE | Token streaming with `text/event-stream` |
| Frontend | Vanilla HTML/JS | No build step, served directly by FastAPI |

---

## Routing Logic

The agent uses a **two-step LLM call** strategy:

1. **Router call** (non-streamed): A small prompt asks the LLM to classify the question and return JSON `{"tools": [...], "reason": "..."}`. Options:
   - `"rag"` — question is about policies, product info, HR rules
   - `"sql"` — question is about order data, revenue, counts
   - `"both"` — mixed (e.g. "did order 1234 qualify for a refund per policy?")
   - `"none"` — out-of-scope

2. **Execution**: The selected tools run in parallel (RAG retrieval + SQL generation/execution), then results are injected into the answer prompt context.

3. **Answer call** (streamed): The LLM generates a final answer using only the retrieved context. It is explicitly instructed not to hallucinate policy text or SQL columns.

---

## Setup & Run

### Local (no Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Groq API key
export GROQ_API_KEY=gsk_your_key_here

# 3. Start the server
uvicorn backend.main:app --reload --port 8000

# 4. Open http://localhost:8000
```

### Docker

```bash
docker build -t rag-chatbot .
docker run -e GROQ_API_KEY=gsk_your_key -p 8000:8000 rag-chatbot
```

---

## Dataset

| Source | Details |
|---|---|
| `data/docs/hr_leave_policy.md` | Annual leave, sick leave, maternity/paternity, etc. |
| `data/docs/product_faq.md` | Product specs, shipping, support info |
| `data/docs/returns_refund_policy.md` | 30-day return window, refund process, exclusions |
| `data/orders.csv` | 200 synthetic orders: order_id, customer, product, amount, status, order_date |

Current date for the agent: **15 June 2026**

---

## Example Questions

| Question | Tool Used |
|---|---|
| "What is the refund window?" | RAG |
| "How many orders are pending?" | SQL |
| "What was total revenue last month?" | SQL |
| "Does the policy cover digital products?" | RAG |
| "Our policy allows 30-day returns; did order 1042 qualify?" | Both |
| "What's the weather in London?" | None (out of scope) |

---

## Known Limitations

- **No persistent chat history** across browser sessions (in-memory only).
- **Router accuracy** depends on the LLM; complex ambiguous questions may occasionally be misrouted.
- **ChromaDB** is local/file-based — not suitable for multi-instance deployments (use Pinecone or pgvector for scale).
- **SQLite** is single-file — fine for demo, use PostgreSQL for production.
- The embedding model runs on CPU; first startup takes ~15s to load the model.
