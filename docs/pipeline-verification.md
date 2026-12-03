## Historical pipeline verification

The endpoints, limits, and verification commands below refer to the original dense retrieval application. Run them only against the matching archived checkout. The current `/query` alias implements the [version 2 contract](api.md).

### API

`POST /query` accepts a JSON object with one `question` field. Questions must contain non-whitespace text, fit within 1,000 characters, and fit MiniLM's 256-token input window including special tokens.

```bash
curl -fsS http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  --data '{"question":"Does ASVS require the application to invalidate session data at the backend when a user logs out?"}'
```

The response includes `answer`, `query_type`, `cache_hit`, `plan`, `sources`, and `latency_ms`. Each source includes a citation ID, corpus, relative file, section title, and chunk ID. Invalid requests return `422`. Redis and retrieval failures return `503`. Provider failures return `502`. Error responses use fixed messages.

### Retrieval and generation

The API executes the stored plan against `pretrieve_docs` with the same pinned CPU MiniLM embedding model as ingestion. It filters on `metadata.source` and uses the plan's `top_k`. MMR uses a candidate pool of 20 and a diversity parameter of 0.5. The API reuses model weights through the Compose `model_cache` volume.

Generation receives the original question and the selected excerpts with their metadata. The provider supplies answer prose and structured citation IDs. The application validates those IDs against the actual retrieved chunks and renders markers like `[S1]`. Empty retrieval returns an insufficient-context answer without calling the generator.

Each request classifies and retrieves fresh results. A cache hit skips planning. Stage timings and provider events are logged without question, excerpt, or answer text.

### Live smoke procedure

The temporary verification API used the same Compose image and existing Redis and Qdrant volumes. Gemini quota exhaustion was simulated in that process, which exercised the normal fallback path with real `openai/gpt-oss-120b` requests. The default Compose API retains Gemini-first routing.

For every type, the harness invalidated its matching plan key, issued two different HTTP requests, compared the plans and their UTC creation timestamps, and checked source metadata against Qdrant. Test pacing stayed outside reported request latency.

### Results

All ten requests on November 30, 2026 returned HTTP 200. Each pair reused the complete plan, including its creation time. The second question in each pair returned different chunks and a different answer.

| Type | Path | Question | Search | Plan sources | Chunks | Citations | Planner calls | Latency (ms) |
| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: |
| policy | Miss | Does ASVS require the application to invalidate session data at the backend when a user logs out? | similarity | asvs | 4 / 4 | S1, S3 | 1 | 11815.95 |
| policy | Hit | Does ASVS require CSRF protections for authenticated state-changing requests? | similarity | asvs | 4 / 4 | S1, S2 | 0 | 1147.03 |
| deadline | Miss | What are the inactivity and absolute session timeout requirements under ASVS? | similarity | asvs | 4 / 4 | S1, S3 | 1 | 2617.90 |
| deadline | Hit | What is the maximum validity period for out-of-band authentication codes under ASVS? | similarity | asvs | 4 / 4 | S2 | 0 | 2084.29 |
| howto | Miss | How do I configure secure session cookies? | mmr | cheatsheets | 6 / 6 | S2, S3, S4, S6 | 1 | 2216.94 |
| howto | Hit | How do I store user passwords securely? | mmr | cheatsheets | 6 / 6 | S4, S5 | 0 | 1387.54 |
| definition | Miss | What is a self-contained token in ASVS terminology? | similarity | asvs | 3 / 3 | S1, S2 | 1 | 1851.41 |
| definition | Hit | What is CSRF? | similarity | asvs | 3 / 3 | S1 | 0 | 1424.46 |
| comparison | Miss | What are the trade-offs between JWTs and server-side sessions? | mmr | asvs, cheatsheets | 7 / 7 | S1, S2, S3, S4, S6 | 1 | 5107.56 |
| comparison | Hit | How do passkeys compare with TOTP for browser authentication? | mmr | asvs, cheatsheets | 7 / 7 | S1, S2, S3, S5 | 0 | 1223.97 |

The first request spent 9,588.31 ms in retrieval, including lazy model initialization. These are single-request timings from a smoke test.

Stage logs recorded five planner calls across the five misses, zero across the five hits, and ten calls each for classification and generation. Groq returned HTTP 200 for all 25 strict JSON Schema requests. No live Gemini requests were sent.

All 5 Redis keys retained byte-identical plans with TTL `-1` across the API restarts. A policy request after the verification API restarted reused its stored plan in 13836.98 ms and made zero planner calls. Its classification and generation each made one successful Groq request.

Qdrant retained 5,195 points. SHA-256 of sorted point IDs joined by newlines remained `8a69f5ab2988789bb1a406579552eb6788f971aca9b2181b10fdf4a3a59f0934`.

### Grounding review

The review matched every citation ID to its retrieved chunk. The answers gave the ASVS Level 2 session timeouts and the 10-minute out-of-band code limit. The revised comparison kept the 30-second TOTP limit separate from the entropy rule for out-of-band codes and lookup secrets.

The review found remaining wording gaps. The CSRF answer omitted the CORS preflight condition from ASVS 3.5.1. The cookie example omitted the explicit no-Domain requirement for the `__Host-` prefix. The JWT answer presented a denylist as required, while the excerpt presented it as one way to invalidate a JWT session. Valid citation IDs establish source identity. They do not guarantee that the answer preserves every qualification.

### Example response

The first policy request returned the following response.

```json
{
  "answer": "Yes. ASVS requires that when logout (or other session termination) is triggered, the application must invalidate the session data at the backend for stateful sessions. [S1] [S3]",
  "query_type": "policy",
  "cache_hit": false,
  "plan": {
    "doc_subset": [
      "asvs"
    ],
    "top_k": 4,
    "search_mode": "similarity",
    "query_type": "policy",
    "created_at": "2026-11-30T08:12:04.345073Z"
  },
  "sources": [
    {
      "citation_id": "S1",
      "source": "asvs",
      "file": "5.0/en/0x16-V7-Session-Management.md",
      "section_title": "V7.4 Session Termination",
      "chunk_id": "8b2ea6b0-21d6-5912-b50b-4317e7be3323"
    },
    {
      "citation_id": "S2",
      "source": "asvs",
      "file": "5.0/en/0x23-V14-Data-Protection.md",
      "section_title": "V14.3 Client-side Data Protection",
      "chunk_id": "56fd5505-76b0-53f8-9b27-31ffd15eaef3"
    },
    {
      "citation_id": "S3",
      "source": "asvs",
      "file": "5.0/en/0x16-V7-Session-Management.md",
      "section_title": "V7.4 Session Termination",
      "chunk_id": "ae7ecebb-7031-5aee-9059-e3161b147dfd"
    },
    {
      "citation_id": "S4",
      "source": "asvs",
      "file": "5.0/en/0x16-V7-Session-Management.md",
      "section_title": "V7.5 Defenses Against Session Abuse",
      "chunk_id": "ce9b2270-dc6d-5d5b-aaff-09593358e566"
    }
  ],
  "latency_ms": 11815.95
}
```

### Build and checks

- `uv sync --frozen` succeeded with the existing lockfile.
- `uv run ruff check .` passed.
- `uv run ruff format --check .` passed with 41 files formatted.
- `uv run pytest -q` passed all 128 tests using mocked external services.
- `docker compose up --build -d` succeeded. `docker compose ps` showed API, Redis, and Qdrant healthy.
- The default Compose API returned HTTP 200 for `/health` and HTTP 422 for a whitespace-only `/query` request.
- The configured credential values did not appear in tracked or unignored files. The API image did not contain `.env`.

The six pending Gemini classification cases and the live Gemini planner check were outside this run.
