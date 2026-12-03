# Installation and trusted local deployment

Use Python 3.12, the version pinned in [`.python-version`](../.python-version), and uv. The source package declares Python 3.12 or later. The verified environment uses 3.12. Git is required to provision the corpus. Docker with the Compose plugin is required for container deployment. The [locked dependency groups](research-environment.md#dependency-groups) keep the index-building and research dependencies out of the serving image.

The default Compose deployment publishes one API service on `127.0.0.1:8000`. The container runs as UID 10001 with a read-only filesystem and an index baked into the image. This configuration is intended for trusted local users. Shared or internet-facing deployment requires reviewed ingress, authentication, transport security, and operational limits across workers.

## Offline index build

Run the following commands from the repository root. The first two commands provision the pinned corpus and tokenizer assets. They may require network access. The final command reads only the local sources and validates the ZIP before atomically replacing the destination. An existing verified tokenizer cache can be used by omitting `--tokenizer`. Use `--corpus` to point the builder at another directory containing both pinned checkouts.

```sh
uv run --locked --no-default-groups python -m app.ingestion.corpus
uv run --locked --no-default-groups --group index-build hf download \
  sentence-transformers/all-MiniLM-L6-v2 README.md config.json tokenizer.json \
  tokenizer_config.json vocab.txt special_tokens_map.json \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir build/lexical/tokenizer
uv run --locked --no-default-groups --group index-build python -m app.lexical.build \
  build/lexical/pretrieve-v1.zip --tokenizer build/lexical/tokenizer
```

The ZIP contains the index, manifest, tokenizer assets, and upstream notices. Its manifest identifies the source blobs and hashes the artifact members. Keep the verified ZIP at `build/lexical/pretrieve-v1.zip` for the Docker build. A host deployment can set `LEXICAL_INDEX_PATH` to another ZIP. Replace the artifact through a new image build or a host restart, as applicable. See the [artifact and retrieval architecture](architecture.md#index-construction-and-process-startup) and [redistribution terms](attribution.md).

## Provider and runtime configuration

Copy [`.env.example`](../.env.example) to `.env`. For the evaluated Groq configuration, set `INFERENCE_PROVIDER=groq` and provide `GROQ_API_KEY`. The application defaults to `GROQ_MODEL=openai/gpt-oss-120b`. It requests temperature zero, low reasoning effort, and a maximum of 768 output tokens for this model. Other accepted model IDs are `openai/gpt-oss-20b` for Groq and `gemini-3.5-flash` for Gemini. A Gemini profile uses `INFERENCE_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_MODEL`.

Generation sends the question and selected evidence to the configured provider. `INFERENCE_FALLBACK_PROVIDER` is empty by default. When set, it requires a different configured provider and its credential. Only eligible transient failures can trigger fallback. The primary provider's rate-limit response bypasses same-provider retries. Provider transport uses approved HTTPS origins with redirects and ambient proxies disabled.

| Setting | Default | Scope |
| --- | --- | --- |
| `INFERENCE_TIMEOUT_SECONDS` | `12` | Provider attempt timeout, capped by the remaining request budget |
| `INFERENCE_RETRIES` | `0` | Additional same-provider attempts for eligible failures |
| `QUERY_BODY_BYTES` | `16384` | Query request-body cap in bytes |
| `QUERY_BODY_TIMEOUT_SECONDS` | `5` | Query body-read timeout in seconds |
| `QUERY_CONCURRENCY` | `4` | Query worker limit per process |
| `QUERY_DEADLINE_SECONDS` | `30` | Query deadline in seconds, including body ingestion |
| `LEXICAL_INDEX_PATH` | `build/lexical/pretrieve-v1.zip` | Runtime artifact path |
| `API_STOP_GRACE_PERIOD` | `150s` | Compose container stop grace period |
| `LOG_LEVEL` | `INFO` | Local log level, with `WARNING` and `ERROR` also accepted |

External telemetry is disabled by default. See [query observability](observability.md#langfuse-export) for opt-in settings and export scope.

## Start and check the application

Start and check the container with these commands.

```sh
docker compose up --build -d --wait api
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
```

For direct execution on the host, install the serving dependencies and start Uvicorn.

```sh
uv sync --locked --no-default-groups
uv run --locked --no-default-groups uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

`/health` checks HTTP process liveness. `/ready` requires a verified index and an initialized provider profile. Neither check calls an inference provider. Send `{"question":"?!"}` to [the query API](api.md) to exercise the no-evidence path without making an inference request.

If Compose cannot copy the ZIP, build it at the expected path first. If `/health` responds but `/ready` returns 503, inspect startup logs and check the artifact path, provider selection, and required credential. If readiness succeeds but the first substantive query reports `upstream_authentication_failed`, verify the provider credential or its permissions. For `busy`, reduce concurrent requests or observe the `Retry-After` header. See [the API error table](api.md#errors-and-request-limits).

## Tests

```sh
uv sync --locked
uv run --locked pytest tests/test_health.py tests/test_query.py tests/test_lexical_production.py tests/test_production_boundary.py tests/test_serving_reliability.py
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The [research environment](research-environment.md) covers the full regression suite, archived measurements, and historical Redis and Qdrant services.
