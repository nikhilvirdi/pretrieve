## Pretrieve: pre-decided retrieval

### Problem

Most RAG systems decide how to retrieve documents for every incoming query, even when they've handled similar queries before. Repeating these decisions consumes time and tokens without providing much benefit.

### What pre-decided retrieval is

Pretrieve caches retrieval plans instead of answers. A retrieval plan defines which documents to search, how many chunks to retrieve, and which search method to use. Once a plan is available for a particular query type, subsequent queries of that type can reuse it.

### How it works

Pretrieve classifies each incoming query into one of five predefined types and checks whether a retrieval plan already exists for that type. If it does, the system uses the cached plan. Otherwise, it generates a new plan and stores it for future queries.

### Architecture

![Pretrieve architecture diagram](preretrieve-architecture.svg)

### Corpus

Pretrieve searches the [OWASP ASVS v5.0](https://github.com/OWASP/ASVS) and [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries), both licensed under CC BY-SA 4.0. The five query types map to different information needs within this application security documentation.

| Query type | Maps to |
|---|---|
| Policy | ASVS verification requirements |
| Deadline | Time-bound constraints (session/token lifetimes, key-rotation windows) |
| How-to | Cheat Sheet implementation guides |
| Definition | Application security terminology |
| Comparison | Cross-standard mappings and trade-offs between security approaches |

### Tech stack

| Component | Tool |
|---|---|
| Language | Python |
| Orchestration | LangChain + LCEL |
| LLM | Gemini 3.5 Flash (primary) + Groq Llama 3.3 70B (fallback) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector database | Qdrant |
| Query-type classifier | Few-shot LLM call or embedding similarity |
| Plan cache | Redis |
| Plan format | YAML/JSON |
| Observability | Langfuse |
| API layer | FastAPI |
