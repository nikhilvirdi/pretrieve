## Historical dense corpus ingestion

These commands build the historical dense collection. Use an isolated research project for ingestion and rebuilds. See the [offline lexical build](local-deployment.md#offline-index-build) for the production index.

Run from the repository root with Python 3.12, uv, and Docker Compose.

```bash
uv sync --locked --group research
docker compose -p pretrieve-research -f compose.research.yml -f compose.local-data.yml up -d qdrant
uv run --locked --group research python -m app.ingestion.corpus
uv run --locked --group research python -m app.ingestion.ingest
```

The verification command checks the 162 bundled documents and both upstream license files. Ingestion uses the same corpus. For historical tools that read Git objects, restore the upstream checkouts in the archived research workspace. The verification module can also fetch the pins into an empty archive directory with `--fetch-upstream ARCHIVE_CORPUS_ROOT`.

Ingestion uses `QDRANT_URL` from the environment or `.env`. Its local default is `http://127.0.0.1:6333`. Set `--batch-size` on the ingestion command to change the default of 32.

### Sources and attribution

| Source | Pinned revision | Included English Markdown | Files | Chunks |
| --- | --- | --- | ---: | ---: |
| OWASP Application Security Verification Standard 5.0.0 | `5cf9b032440be53ce345ab3c130fda46ba1ce7a2` | `5.0/en/` chapters V1–V17 and appendices A, C, and D | 20 | 351 |
| OWASP Cheat Sheet Series, snapshot dated 2026-11-29 | `f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89` | Published `*_Cheat_Sheet.md` files under `cheatsheets/` | 142 | 4,844 |

The selection excludes earlier ASVS editions, translations, front matter, reference and contributor inventories, duplicate index pages, drafts, templates, repository and build files, and assets.

- OWASP Application Security Verification Standard 5.0.0 © 2008–2025 The OWASP Foundation. [Official release](https://github.com/OWASP/ASVS/releases/tag/v5.0.0_release) · [Upstream license](https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/LICENSE.md)
- OWASP Cheat Sheet Series by the OWASP project and its contributors. [Published cheat sheets](https://cheatsheetseries.owasp.org/) · [Pinned source](https://github.com/OWASP/CheatSheetSeries/tree/f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89) · [Upstream license](https://github.com/OWASP/CheatSheetSeries/blob/f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89/LICENSE.md)

Both corpora use CC BY-SA 4.0. When sharing excerpts or exports, retain the project and contributor credit, source and license links, and supplied notices. Identify the excerpts as chunked selections and mark further changes. Share adapted material under CC BY-SA 4.0 or a compatible license. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

### Chunking and indexing

`MarkdownHeaderTextSplitter` finds section boundaries and heading hierarchy. `RecursiveCharacterTextSplitter` splits longer sections while preserving the original text spans. It targets 250 WordPiece content tokens with up to 50 tokens of overlap within a section. The model accepts 256 tokens including two special tokens. Ingestion counts tokens with the model's tokenizer and checks each chunk before embedding.

The CPU embedder is `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The first run downloads the model into `.cache/pretrieve/huggingface/`. Later runs reuse the cache. [Pinned model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

Qdrant collection `pretrieve_docs` holds 5,195 dense 384-dimensional vectors with cosine distance. LangChain writes `page_content` and `metadata`. Filter using the keyword index `metadata.source` with `asvs` or `cheatsheets`. Metadata also records the relative file path, section title, headings, chunk ID, source revision, source URL, and license.

Reruns upsert the same deterministic IDs. If the corpus changes and leaves obsolete points in the dedicated collection, run the explicit rebuild. It writes the current corpus before removing stale points.

```bash
uv run --locked --group research python -m app.ingestion.ingest --rebuild
```

### Inspect Qdrant

Open `http://127.0.0.1:6333/dashboard` or run the following commands to inspect the collection and count ASVS points.

```bash
curl -fsS http://127.0.0.1:6333/collections/pretrieve_docs
curl -fsS http://127.0.0.1:6333/collections/pretrieve_docs/points/count \
  -H 'Content-Type: application/json' \
  --data '{"exact":true,"filter":{"must":[{"key":"metadata.source","match":{"value":"asvs"}}]}}'
```
