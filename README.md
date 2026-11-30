## Pretrieve: pre-decided retrieval

Phase 1 provides the scaffold described below. The project design describes planned functionality.

### Problem
Most RAG systems figure out how to retrieve from scratch for every query, even when the query is the same type they've already handled. That repeated decision-making wastes time and tokens for no real benefit.

### What pre-decided retrieval is
Pretrieve caches retrieval plans instead of answers. A plan is the set of decisions a system makes before it searches: which document subset to use, how many chunks to pull, which search mode to run. Once a plan exists for a query type, a new query of that type reuses it instead of triggering a fresh decision.

### How it works
Each incoming query gets classified into one of a small set of predefined types. If a cached plan exists for that type, Pretrieve reuses it directly. If not, it runs the normal retrieval decision process, then saves the result as that type's plan for next time.

### Architecture

![Pretrieve architecture diagram](preretrieve-architecture.svg)

### Corpus
Pretrieve retrieves over the [OWASP ASVS v5.0](https://github.com/OWASP/ASVS) and [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries) — formal application-security documentation, licensed CC BY-SA 4.0. The corpus naturally splits into the five query types Pretrieve classifies against:

| Query type | Maps to |
|---|---|
| Policy | ASVS verification requirements |
| Deadline | Time-bound constraints (session/token lifetimes, key-rotation windows) |
| How-to | Cheat Sheet implementation guides |
| Definition | AppSec terminology/glossary |
| Comparison | Cross-standard mappings and in-sheet defensive trade-offs |

### Tech stack

| Component | Tool |
|---|---|
| Language | Python |
| Orchestration | LangChain + LCEL |
| LLM | Gemini 3.5 Flash (primary) + Groq Llama 3.3 70B (fallback) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | Qdrant |
| Query-type classifier | Few-shot LLM call or embedding similarity |
| Plan cache store | Redis |
| Plan format | YAML/JSON |
| Observability | LangFuse |
| API layer | FastAPI |

### Phase 1 status

The scaffold provides configuration, a FastAPI liveness endpoint, and Docker Compose services for Qdrant and Redis. The architecture above describes the planned retrieval system.

#### Run locally

Install Python 3.12 and [uv 0.13.9](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, run:

```bash
uv sync --frozen
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

#### Run with Docker Compose

Install Docker with the Compose plugin and start the Docker engine. Run this instead of the local Uvicorn command to free port 8000 for Compose.

```bash
docker compose up --build -d
docker compose ps
```

Compose waits for Qdrant and Redis health checks before starting the API. Qdrant and Redis publish ports on host loopback and persist data in named volumes.

#### Verify liveness

```bash
curl http://localhost:8000/health
```

Expected HTTP status is `200 OK` with `{"status":"ok"}`. The endpoint checks whether the API can respond. Compose checks Qdrant and Redis individually.

#### Configure the environment

Use `.env.example` as a template for an optional `.env` file at the repository root. Environment variables take precedence over `.env` values. Leave `GEMINI_API_KEY`, `GROQ_API_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` blank for Phase 1.

| Variable | Local default | Compose value |
| --- | --- | --- |
| `QDRANT_URL` | `http://localhost:6333` | `http://qdrant:6333` |
| `REDIS_URL` | `redis://localhost:6379` | `redis://redis:6379` |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Uses the local default unless overridden |

#### Check changes

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
docker compose config --quiet
```
