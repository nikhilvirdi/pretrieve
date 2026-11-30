## Pretrieve: pre-decided retrieval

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