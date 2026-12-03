## Pretrieve: Pre-decided Retrieval

*An empirical study of retrieval-plan caching and retrieval optimization in RAG systems.*

Pretrieve is an information retrieval and retrieval-augmented generation (RAG) research project built on OWASP application security documentation. It evaluates retrieval-plan caching and alternative retrieval strategies in controlled experiments.

### Problem

Dynamic RAG systems can introduce additional latency and token consumption by generating retrieval decisions for every incoming query. Pretrieve was originally designed to investigate whether retrieval plans could be reused across structurally similar queries without compromising evidence coverage.

Subsequent experiments evaluated retrieval-plan caching, lexical and dense retrieval, chunking strategies, adaptive routing, query decomposition and answer grounding.

### Approach

The original implementation cached retrieval plans rather than retrieved documents or generated answers. Experiments showed that plan reuse reduced planning overhead but degraded retrieval quality and was sensitive to cache-population order.

The current application uses BM25 parent-child retrieval, selected through controlled experiments and holdout evaluation. This architecture eliminates query classification, dynamic retrieval planning and distributed plan caching from the serving pipeline.

### How it works

- Tokenizes the incoming query and ranks context-enriched child chunks using BM25.
- Selects the 20 highest-ranked child chunks across both OWASP corpora.
- Maps retrieved children to their parent passages and removes duplicate parents.
- Returns up to eight complete passages within a 1,200-token context budget.
- Generates a structured, evidence-constrained answer using the configured inference provider.
- Validates citation identifiers and returns revision-aware source provenance.

### Architecture

See the [production architecture](docs/architecture.md) for the serving pipeline, lexical index construction and parent-child retrieval diagrams.

### Corpus

Pretrieve uses 162 English-language documents from two open-source application security projects maintained by the Open Worldwide Application Security Project (OWASP).

| Source | Content | Documents |
|---|---|---:|
| [OWASP ASVS v5.0](https://github.com/OWASP/ASVS/tree/5cf9b032440be53ce345ab3c130fda46ba1ce7a2) | Application security verification requirements, applicability conditions and verification levels | 20 |
| [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries/tree/f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89) | Security implementation guidance, technical recommendations and best practices | 142 |
| **Total** | | **162** |

The corpus is distributed under [`data/corpus/`](data/corpus/) at pinned upstream revisions to ensure reproducibility. Historical versions, translations, unpublished drafts and unrelated assets are excluded.

The lexical index uses structure-aware chunking and deterministic parent-passage mappings to preserve source context and mandatory conditions.

All credit for the original corpus content belongs to the OWASP Foundation and the respective project contributors. Both corpora are redistributed under the [Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/), with their original licensing information preserved.

See the [ASVS license](data/corpus/asvs/LICENSE.md), [Cheat Sheet Series license](data/corpus/cheatsheets/LICENSE.md) and [third-party attribution](docs/attribution.md) for further details.

### Evaluation

The final evaluation compares four retrieval architectures on a frozen 60-question holdout dataset.

| Architecture | Anchored recall | Required-condition coverage |
|---|---:|---:|
| Original Static RAG | 66.6% | 66.2% |
| Original Dynamic RAG | 60.1% | 60.6% |
| Original Pretrieve | 53.1% | 47.1% |
| **Optimized Static BM25** | **84.3%** | **86.3%** |

The optimized architecture achieved a 17.69 percentage-point paired recall improvement over original static dense retrieval and a 32.63 percentage-point improvement over the original Pretrieve architecture.

Retrieval-plan caching reduced planner calls from 59 to five and known token consumption from 87,232 to 56,540 relative to fresh planning, but reduced evidence coverage.

See the [research report](docs/research.md) for experimental methodology, controlled ablations, statistical comparisons and architectural decisions.

### Tech stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| API | FastAPI |
| Retrieval | BM25 |
| Chunking | Structure-aware parent-child chunking |
| Tokenization | MiniLM tokenizer |
| Inference | Groq (`openai/gpt-oss-120b`) |
| Structured output | Pydantic |
| Observability | Structured logging, Langfuse (optional) |
| Dependency management | uv |
| Containerization | Docker |
| Testing | pytest |
| Linting and formatting | Ruff |

### Getting started

Follow the [offline index build](docs/local-deployment.md#offline-index-build) instructions to construct the lexical retrieval artifact.

Copy `.env.example` to `.env` and configure the inference provider:

```env
INFERENCE_PROVIDER=groq
GROQ_API_KEY=your_api_key
```

Install dependencies and start the API:

```sh
uv sync --locked --no-default-groups
uv run --locked --no-default-groups uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Check application readiness:

```sh
curl -fsS http://127.0.0.1:8000/ready
```

Submit a query:

```sh
curl -fsS http://127.0.0.1:8000/v2/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does ASVS require for business logic validation?"}'
```

The query endpoint transmits the question and selected evidence to the configured inference provider. Cross-provider fallback and external telemetry are opt-in.

### Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | Production architecture, lexical indexing and retrieval mechanisms |
| [API Reference](docs/api.md) | Endpoint contracts, response schemas, validation and error handling |
| [Deployment](docs/local-deployment.md) | Installation, configuration, Docker and local execution |
| [Research](docs/research.md) | Experimental methodology, benchmark results and research conclusions |
| [Reproducibility](docs/research-environment.md) | Historical environments and experimental reproduction |
| [Attribution](docs/attribution.md) | Third-party licensing and corpus provenance |

### Limitations

- Retrieval is restricted to the pinned English-language OWASP corpora.
- Lexical retrieval depends on terminology overlap between queries and indexed content.
- Improved retrieval performance did not establish superior end-to-end answer reliability.
- Answer evaluation was conducted on a balanced 10-question subset using model-assisted judgments without independent human adjudication.
- Citation-ID validation establishes reference integrity, not semantic entailment.
- The default deployment configuration is intended for trusted local environments.

### Licensing

Pretrieve's original source code, technical documentation, and architecture diagrams are licensed under the [Apache License, Version 2.0](LICENSE). OWASP corpus content and bundled tokenizer assets retain their upstream terms. Research artifact licensing is handled separately.

See [third-party attribution](docs/attribution.md) for licensing and redistribution requirements.