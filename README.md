# Research Agent

A production-grade research agent built with **FastAPI**, **LangGraph**, and **LangChain**.  
Documents are ingested into an in-process FAISS vector store; a LangGraph `StateGraph` reasons over them using three independently testable tools.

---

## Setup

### Prerequisites

- Python 3.11+
- An OpenAI or Anthropic API key

### Step-by-step

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd research_agent

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — set AGENT_OPENAI_API_KEY (or AGENT_ANTHROPIC_API_KEY)
# and AGENT_LLM_PROVIDER accordingly

# 5. Start the server
uvicorn app.main:app --reload --port 8000
```

Interactive docs available at `http://localhost:8000/docs`.

---

## Running Tests

Tests are deterministic — all LLM calls are mocked.  
**No API keys are required to run the test suite.**

```bash
# From the project root
pytest -v
```

---

## LangGraph Diagram

```
[START]
   │
   ▼
┌────────────────────────────────────────────────────────────────────────┐
│  reason                                                                │
│                                                                        │
│  • Increments iteration counter                                        │
│  • Guards: iteration > MAX_ITERATIONS  → emit ceiling message → END   │
│  •         tool_failures ≥ BUDGET      → emit budget message  → END   │
│  • Invokes LLM-with-tools                                              │
└──────────────────────────┬─────────────────────────────────────────────┘
                           │
          ┌────────────────┴───────────────────┐
          │ tool_calls present?                │
          │                                    │
          ▼ YES                                ▼ NO
   ┌─────────────┐                          [END]
   │   execute   │
   │             │
   │ • Runs each │
   │   tool_call │
   │ • Harvests  │
   │   sources   │
   │ • Tracks    │
   │   failures  │
   └──────┬──────┘
          │
          └──────────► [reason]   (loop)
```

**Nodes:** `reason`, `execute`  
**Termination conditions:**
1. LLM emits no tool call → `END`
2. `iteration > AGENT_MAX_ITERATIONS` → structured timeout → `END`
3. `tool_failures ≥ AGENT_TOOL_FAILURE_BUDGET` → structured error → `END`

**State fields:**

| Field | Type | Purpose |
|---|---|---|
| `messages` | `list[BaseMessage]` | Full conversation history (managed by `add_messages`) |
| `iteration` | `int` | Current loop count |
| `tool_failures` | `int` | Accumulated failed tool calls |
| `tools_used` | `list[str]` | Tool names called this turn |
| `sources` | `list[str]` | Source excerpts harvested from retrieval |

---

## Endpoints

### `POST /documents`

Ingest plain-text documents into the vector store.

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      "Acme Corp Refund Policy\nCustomers may request a full refund within 30 days..."
    ]
  }'
```

### `POST /chat`

Synchronous agent invocation.

```bash
# Query 1 — triggers search_documents + calculate
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "abc-123",
    "message": "What is the refund window and calculate total refunds for Q4 assuming 120 refunds averaging $45"
  }'

# Query 2 — triggers search_documents + summarize
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "abc-123",
    "message": "Give me a full summary of the refund policy"
  }'
```

### `POST /chat/stream`

SSE streaming endpoint.  Events fire per node completion, not buffered.

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id": "stream-test", "message": "What is the refund window?"}'
```

SSE event types:
- `progress` — emitted after each `reason` node
- `tool_result` — emitted after each tool execution
- `final_message` — full response with sources and turn count
- `error` — emitted if the agent fails, includes `recovered` flag

---

## Project Structure

```
research_agent/
├── app/
│   ├── main.py              # FastAPI app, middleware, lifespan
│   ├── core/
│   │   ├── config.py        # Pydantic BaseSettings (AGENT_ prefix)
│   │   ├── logging_config.py# Structured JSON logging
│   │   ├── llm.py           # LLM + embeddings factory (provider-agnostic)
│   │   └── vector_store.py  # In-process FAISS singleton
│   ├── tools/
│   │   ├── search.py        # search_documents — semantic retrieval
│   │   ├── summarize.py     # summarize — grounded LLM summaries
│   │   ├── calculate.py     # calculate — safe arithmetic (AST whitelist)
│   │   └── __init__.py      # ALL_TOOLS registry
│   ├── agent/
│   │   └── graph.py         # LangGraph StateGraph, nodes, routing
│   └── api/
│       ├── routes.py        # Thin route handlers (no business logic)
│       └── schemas.py       # Pydantic request/response models
└── tests/
    └── test_agent.py        # All tests — mocked LLM, real tools
```

---

## Known Limitations

- **In-memory vector store** — FAISS is wiped on restart.  A production deployment would swap `app/core/vector_store.py` for Pinecone, Qdrant, or pgvector.
- **Embeddings always use OpenAI** — even when `AGENT_LLM_PROVIDER=anthropic`.  A future refactor would decouple the embeddings provider.
- **Single process** — `MemorySaver` is not safe for horizontally scaled deployments.  Replace with `PostgresSaver` or `RedisSaver` without touching graph code.
- **No auth** — the API is unauthenticated.  Add OAuth2/JWT at the FastAPI middleware layer.

---

## Trade-offs

**FAISS over a managed vector store** — eliminates an external dependency for the assignment; the abstraction boundary in `core/vector_store.py` makes swapping trivial.

**Synchronous `_invoke_agent` run in an executor** — LangGraph's synchronous `invoke` is wrapped in `asyncio.get_event_loop().run_in_executor` to avoid blocking the FastAPI event loop.  The cleaner solution is to use `astream` throughout, which `POST /chat/stream` already does.

**MemorySaver over a manual session dict** — the idiomatic LangGraph pattern; session state is managed by the checkpointer, not by hand.  Swapping to a persistent backend requires only passing a different checkpointer to `build_graph`.

**Flat state schema** — keeping `AgentState` flat (no nested dicts) makes state deltas from graph updates straightforward to inspect and log.

---

## What I Would Redesign With Another Week

1. **Async graph throughout** — replace the `run_in_executor` workaround in `POST /chat` with a fully async invocation path using `agent_graph.ainvoke`.
2. **Streaming token deltas** — the current SSE stream fires per node.  Adding `stream_mode="messages"` would emit individual LLM token deltas for a smoother UX.
3. **Persistent vector store** — plug in Qdrant (self-hostable, async client) behind the `core/vector_store.py` interface.
4. **Retrieval quality metrics** — log chunk relevance score distributions to a time-series store; alert if average score drops (indicates corpus drift or embedding issues).
5. **Retry with prompt adjustment** — the `summarize` tool currently returns a structured error on LLM failure.  A retry decorator with exponential backoff and a simplified prompt on the second attempt would handle transient failures more gracefully.
6. **Multi-document ingestion** — chunk-level metadata (source document ID, page number) would allow the agent to cite sources more precisely rather than returning raw text excerpts.
