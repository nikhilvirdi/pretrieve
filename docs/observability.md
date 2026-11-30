# Query observability

Pretrieve sends metadata-only traces to Langfuse Cloud using the pinned Python SDK. Configure the project endpoint and credentials in the environment or the local `.env` file. Docker Compose forwards the same settings to the API service.

| Variable | Purpose |
| --- | --- |
| `LANGFUSE_PUBLIC_KEY` | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | Langfuse project secret key |
| `LANGFUSE_HOST` | HTTPS endpoint for the project's Cloud region. Defaults to `https://cloud.langfuse.com`. |
| `LANGFUSE_TRACING_ENABLED` | Set to `false` to disable export. Defaults to `true` when both keys are configured. |

## Trace structure

```text
query
├── classification
│   └── gemini / groq (generation observations)
├── plan_cache
│   └── planning (cache miss only)
│       └── gemini / groq (generation observations)
├── retrieval
└── generation
    └── gemini / groq (generation observations)
```

The root records HTTP status, elapsed time, and fallback use. As the request progresses, it adds the classified query type, cache hit, plan sources, requested chunk count, retrieval mode, and retrieved chunk count. Failed requests record a fixed failure category or stage where available. Request validation failures have a root and no pipeline stages.

Each stage has its own elapsed time. The cache stage includes lock, planning, and write time where applicable. Its `lookup_ms` sums the Redis reads and plan validation separately. A cache hit still retrieves documents and generates an answer. Empty retrieval can skip the generation provider.

One generation observation represents one provider invocation. When fallback runs, the primary and fallback appear as siblings. The provider observation includes model, provider, operation, fallback flag, and status. `http_attempts` lists observed SDK HTTP attempts and their durations and status codes. `retry_count` counts the extra attempts without counting redirects. It is absent if the invocation made no observable HTTP attempt.

## Usage and estimated cost

Generations use provider-reported input, output, and total token counts from LangChain's chat completion callback. HTTP failures contribute token counts when the response explicitly reports them. A generation with `usage_available=false` has no reported usage. An explicit zero remains a zero.

When input and output counts and a model price are available, `cost_kind=estimated_list_price_usd` identifies a USD list-price estimate for reported tokens. The estimate applies the published cache-read rate when the provider supplies a cache-read count. It can undercount when usage is missing for an attempt. Langfuse cost fields do not represent billing for Free-tier requests or charges on the provider account. [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Groq models and pricing](https://console.groq.com/docs/models)

## Privacy and failure handling

Observations contain structured operational fields. User questions, retrieved text, answers, prompts, provider response bodies, credentials, and exception messages are excluded. The LangChain callback extracts token counters and produces no observations itself. A separate OpenTelemetry provider exports only Pretrieve's marked spans. Langfuse credentials are used for HTTPS authentication and omitted from span attributes and instrumentation scope.

The API starts with tracing disabled or missing credentials. Observations enqueue for background export. Langfuse setup, observation, and export failures do not change query responses. A failed export batch can leave a partial trace. The API flushes pending observations during shutdown.

## Inspect traces

1. Find a `query_trace` log event and copy its `trace_id`.
2. Open that trace in the configured Langfuse project. Inspect the root metadata and expand each stage for latency and provider details.
3. Compare a miss and a hit for the same query type. The miss contains a planning span under `plan_cache`. The hit has fresh retrieval and generation and has no planning span.

For programmatic inspection, query the Langfuse Observations API v2 with the trace ID and include the `core,basic,io,metadata,model,usage` field groups. The I/O fields should be empty. [Langfuse Observations API](https://langfuse.com/docs/api-and-data-platform/features/public-api#v2)
