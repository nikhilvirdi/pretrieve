## Research reproduction

The archived environment preserves the original evaluated source, dependency lock, corpus revisions, frozen inputs, and saved measurements. Current production starts at `app.main:app`. The evaluation runners and historical dense components retain their import paths in the research checkout. Runners that enforce original source fingerprints require the matching archived checkout and lockfile.

### Dependency groups

Run the commands from the root of the relevant checkout with Python 3.12 and uv. The full research test suite and development parity diagnostic require the complete research checkout, including the frozen records.

| Environment | Install | Purpose |
| --- | --- | --- |
| Serving only | `uv sync --locked --no-default-groups` | FastAPI service and verified lexical ZIP |
| Development | `uv sync --locked` | Serving tests and Ruff |
| Offline artifact build | `uv sync --locked --no-default-groups --group index-build` | Chunking and WordPiece token counts with pinned local assets |
| Current research and full suite | `uv sync --locked --group research` | Research adapters, lexical parity checks, and the complete test suite |

```sh
uv run --locked --group research python -m diagnostics.lexical_parity
uv run --locked --group research pytest
```

The parity diagnostic checks the frozen development questions and archived generation fixtures locally. It requires the [built lexical ZIP](local-deployment.md#offline-index-build), the corresponding development records, and the archived upstream Git checkouts used by the historical comparator.

### Reproduce saved results

The [verification workflow](../.github/workflows/ci.yml) runs on pushes to `main` and can also run on demand from that branch. It builds the lexical artifact offline from the bundled OWASP files and previously downloaded pinned tokenizer assets, checks the serving tests and documentation links, and exercises the Docker image with a local provider double. The historical suite and saved-result replay require the matching research environment and authorized access to the private archive. GitHub Actions does not receive those records or inference credentials.

The archived frozen v1 release contains 50 development questions and 60 holdout questions. Versioned package manifests bind the dataset, evaluation configuration, evidence mappings, ordered candidate pools, judgments, and verification records to exact digests. Evidence mappings identify normalized source spans and retain authority, applicability and allowable alternatives. The [annotation protocol](../eval/annotation-guidelines.md) describes the provenance of the model-assisted and inherited labels.

In the archive, the holdout protocol, release manifest, and native capture manifest identify the experimental inputs under `eval/results/final-evaluation/`. The corpus and MiniLM [revisions](attribution.md) are fixed. For the dense runs, the archived settings also record the original Qdrant collection fingerprint, runtime library versions, and model revision. The holdout report was derived from saved ordered returns, provider outcomes, and reviewed judgments.

The exact historical execution environment and raw records are held in a restricted archive. Full replay requires authorized access to that archive and the pinned upstream Git checkouts. The bundled corpus supplies the production index inputs. The [research report](research.md#final-holdout-study) presents the aggregate comparison. Public availability of a full reproduction bundle is pending review.

With authorized archive access, verify the archive against its `SHA256SUMS` and member manifest. Restore it into a disposable directory. Restore and verify the pinned local corpus checkouts and any assets named by the archive, then install from the lock in that checkout. Run the saved-record pipeline in the order below. These modules read saved results and judgments and regenerate files under `eval/results/final-evaluation/` in the disposable copy. Verify the regenerated report, comparison statistics, retrieval scores and answer scores against the archived SHA-256 values.

```sh
uv sync --locked
uv run --locked python -m eval.final_evaluation.retrieval_scores
uv run --locked python -m eval.final_evaluation.answer_scores score
uv run --locked python -m eval.final_evaluation.report
```

The scoring and report steps require neither a live provider nor running Redis or Qdrant services. The historical ablation archive also preserves original byte digests and replay seeds under `eval/results/historical-ablation/`.

### Historical services and live reruns

The original dense experiments require the pinned local MiniLM embedding weights and tokenizer, and a Qdrant collection populated with the original chunker. Cache trials also require Redis. The historical adapters use `app.config.Settings`. Their `QDRANT_URL`, `REDIS_URL`, and `PLANNER_GROQ_ONLY` settings are separate from the serving settings. Use dedicated data volumes for a rerun.

```sh
docker compose -p pretrieve-research -f compose.research.yml up -d qdrant redis
# For host-side Python, bind the research services to loopback.
docker compose -p pretrieve-research -f compose.research.yml -f compose.local-data.yml up -d qdrant redis
```

Use the [historical ingestion instructions](ingestion.md) when reconstructing the dense collection. The [historical plan cache guide](plan-cache.md) documents the retained cache interface. A live rerun needs a compatible provider account, access to the specified model, authorization for provider data transfer, and sufficient quota. Restore the original cache initial state and follow the frozen protocol for ordering, fallback, retries and review. Live outputs and timings can differ from the saved draws. Serving the current API follows the [local deployment guide](local-deployment.md).
