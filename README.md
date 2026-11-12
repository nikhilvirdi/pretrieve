## Pretrieve: pre-decided retrieval

### Problem
Most RAG systems figure out how to retrieve from scratch for every query, even when the query is the same type they've already handled. That repeated decision-making wastes time and tokens for no real benefit.

### What pre-decided retrieval is
Pretrieve caches retrieval plans instead of answers. A plan is the set of decisions a system makes before it searches: which document subset to use, how many chunks to pull, which search mode to run. Once a plan exists for a query type, a new query of that type reuses it instead of triggering a fresh decision.

### How it works
Each incoming query gets classified into one of a small set of predefined types. If a cached plan exists for that type, Pretrieve reuses it directly. If not, it runs the normal retrieval decision process, then saves the result as that type's plan for next time.

### Tech stack

| Component | Tool |
|---|---|
| LLM | OpenAI (gpt-4o-mini) |
| Orchestration | LangChain + LCEL |
| Vector DB | FAISS |
| Embeddings | OpenAI text-embedding-3-small |
| Query-type classifier | Few-shot LLM call or embedding similarity |
| Plan cache store | Redis |
| Plan format | YAML/JSON |
| Observability | LangFuse |
| API layer | FastAPI |

