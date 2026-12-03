## Query observability

Local structured logs use the server-generated request ID to correlate stages. `query_complete` records the HTTP status, input validation state, outcome, and elapsed milliseconds through the ASGI response. `retrieval_complete` records ranking and parent selection times, passage count, and context tokens. `generation_metrics` records provider invocations, failures and fallback invocations, observed transport attempts and retries, known total tokens, and completeness flags. A total without any reported usage remains null. A known total can be incomplete when only some invocations reported their usage.

Request log duration includes body ingestion and response serialization. The API's `latency.request_ms` stops at response construction. [API latency fields](api.md#answers-and-abstentions)

### Langfuse export

Set `LANGFUSE_TRACING_ENABLED=true`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to opt in. `LANGFUSE_HOST` accepts the approved HTTPS origin for the project, `https://cloud.langfuse.com` or `https://us.cloud.langfuse.com`. The Compose API service forwards these settings. Rejected tracing configuration leaves queries available.

```text
query
├── retrieval
└── generation
    └── groq / gemini
```

An invalid question records a root with the validation failure. Empty retrieval skips the generation span. Each provider observation records one logical invocation, with its model, provider, operation, fallback flag and status. Application retries and fallback appear as sibling observations. `http_attempts` contains observed SDK requests with durations and HTTP status. Token counts come from the provider response or SDK callback, and `usage_coverage` records their completeness by field.

When provider-reported tokens and a model price are available, `cost_kind=estimated_list_price_usd` identifies a list-price estimate. Incomplete usage can undercount the estimate.

### Privacy

The exporter accepts known span names and reconstructs attributes from a typed allowlist. Questions, retrieved text, answers, prompts, credentials, response bodies and exception messages are excluded. The exporter replaces resource and instrumentation scope metadata and strips trace state and events. The transport pins the destination and ignores ambient proxy, redirect and header settings.

Generation is a separate data flow. The configured inference provider receives the question and selected passages when generation runs. See [provider configuration](local-deployment.md#provider-and-runtime-configuration).
