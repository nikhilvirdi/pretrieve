## Query API

`POST /v2/query` accepts a JSON object with one field. `question` must be a string of 1 to 1,000 Unicode characters, contain non-whitespace text, and encode as UTF-8. Extra fields are rejected. A valid question is passed through unchanged. `POST /query` is a deprecated alias for the same contract. Both query paths return a server-generated `X-Request-ID`.

```json
{
  "question": "What does ASVS require for business logic validation?"
}
```

`GET /openapi.json` exposes the machine-readable schema. `GET /health` returns `{"status":"ok"}`. `GET /ready` returns `{"status":"ready"}` when the index and provider client are initialized, or 503 with `unavailable` otherwise. Readiness performs no provider network check.

### Answers and abstentions

An HTTP 200 response has outcome `answered` or `insufficient_evidence`. The answered example uses the verified local index and a deterministic provider stub. Its timing values are illustrative.

```json
{
  "api_version": "2",
  "answer": "ASVS section V2.3 covers business logic security. [S3]",
  "outcome": "answered",
  "citations": [
    "S3"
  ],
  "passages": [
    {
      "citation_id": "S1",
      "source": "asvs",
      "file": "5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "section_title": "V2.1 Validation and Business Logic Documentation",
      "chunk_id": "75d17b51-5257-552c-832e-653c3e4d6347",
      "source_revision": "5cf9b032440be53ce345ab3c130fda46ba1ce7a2",
      "source_url": "https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "license": "CC-BY-SA-4.0",
      "source_span": {
        "start": 685,
        "end": 1687,
        "sha256": "5f584d8bbb629a955e9d9cb355af897a3aa5f0b0a44d26642718f8d6abe9a69c"
      },
      "context_tokens": 224
    },
    {
      "citation_id": "S2",
      "source": "asvs",
      "file": "5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "section_title": "V2.4 Anti-automation",
      "chunk_id": "20090de2-4232-538e-97d2-4e4da0c9a5ee",
      "source_revision": "5cf9b032440be53ce345ab3c130fda46ba1ce7a2",
      "source_url": "https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "license": "CC-BY-SA-4.0",
      "source_span": {
        "start": 5644,
        "end": 6290,
        "sha256": "db3e2cb0969db449278addd74241bdd994ee0b8dfb7d5b02394fcb52caeb5be5"
      },
      "context_tokens": 154
    },
    {
      "citation_id": "S3",
      "source": "asvs",
      "file": "5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "section_title": "V2.3 Business Logic Security",
      "chunk_id": "162ea582-d0bb-5d24-842d-53824f7e3fc7",
      "source_revision": "5cf9b032440be53ce345ab3c130fda46ba1ce7a2",
      "source_url": "https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "license": "CC-BY-SA-4.0",
      "source_span": {
        "start": 4286,
        "end": 5643,
        "sha256": "dfe461f922e97c3c096fcbf8caa2f2d0d9d054e0eff178fab724dfce589e302a"
      },
      "context_tokens": 304
    },
    {
      "citation_id": "S4",
      "source": "asvs",
      "file": "5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "section_title": "V2.2 Input Validation",
      "chunk_id": "8587b7f3-84e9-58d0-b6aa-219e2c919ee5",
      "source_revision": "5cf9b032440be53ce345ab3c130fda46ba1ce7a2",
      "source_url": "https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x11-V2-Validation-and-Business-Logic.md",
      "license": "CC-BY-SA-4.0",
      "source_span": {
        "start": 1688,
        "end": 3434,
        "sha256": "1dce8b52596323cf0675c6cc9a7c6754eb99503a2d605215e6f5f7e2ed6681fe"
      },
      "context_tokens": 354
    }
  ],
  "index_version": "7ad53242ec5f4f8c4bc7e7669402ece3eaeb4fa886c7d1eb7f760f6337e9ee41",
  "latency": {
    "request_ms": 54.07,
    "retrieval_ms": 18.65,
    "generation_ms": 33.79
  }
}
```

The `citations` array lists the IDs referenced by the answer. Every ID resolves to a record in `passages`, which includes all selected parents. In this example `S3` is cited and the remaining passages were also supplied to the generator. Passage metadata identifies the corpus, file, section and stable chunk ID. `source_url` links to the pinned revision. `source_span` uses zero-based offsets into the decoded, newline-normalized text, with an exclusive end offset and a SHA-256 digest of the original span. The digest excludes injected heading and table context.

`index_version` is the verified manifest's SHA-256 digest. `latency.request_ms` measures elapsed time through response construction. `retrieval_ms` and `generation_ms` measure their stages separately. The local request log includes response serialization. Citation validation establishes reference integrity. It does not verify that the passage supports the claim or that the claim is factually correct.

The question `?!` yields no indexed terms. The API returns `insufficient_evidence` with empty citations and passages and `generation_ms: null`. An explicit abstention from the generator can preserve retrieved passage metadata.

```json
{
  "api_version": "2",
  "answer": "The retrieved documentation does not provide enough information to answer this question.",
  "outcome": "insufficient_evidence",
  "citations": [],
  "passages": [],
  "index_version": "7ad53242ec5f4f8c4bc7e7669402ece3eaeb4fa886c7d1eb7f760f6337e9ee41",
  "latency": {
    "request_ms": 1.75,
    "retrieval_ms": 0.11,
    "generation_ms": null
  }
}
```

### Errors and request limits

Error bodies contain `detail` and `code`. For example, `{"question":" "}` produces HTTP 422.

```json
{
  "detail": "Provide a nonblank question of at most 1000 characters.",
  "code": "invalid_request"
}
```

| HTTP status | Code | Condition |
| --- | --- | --- |
| 400 | `invalid_request` | Invalid body framing or a body the application cannot parse |
| 408 | `body_timeout` | The request body did not arrive within its time limit |
| 413 | `body_too_large` | The query request exceeded the byte cap |
| 422 | `invalid_request` | Invalid JSON or a request that fails schema validation |
| 500 | `internal_error` | Unexpected processing or response-validation failure |
| 502 | `upstream_failure` | Other provider failure |
| 502 | `invalid_upstream_response` | Invalid structured draft or citation |
| 502 | `upstream_authentication_failed` | The provider rejected its configured credential |
| 503 | `busy` | All query worker slots are occupied. The API sends `Retry-After: 1` |
| 503 | `unavailable` | Query resources are uninitialized |
| 503 | `rate_limit` | The provider is rate limited |
| 504 | `query_timeout` | The query deadline expired |
| 504 | `upstream_timeout` | The provider timed out |

The body cap defaults to 16,384 bytes and the read timeout to five seconds. The API admits up to four query workers per process and enforces a 30-second query deadline by default. The deadline includes body ingestion, retrieval, and provider work. A disconnected request is recorded as `client_disconnected` (499), even when the client can no longer receive a response. A synchronous worker may retain its slot until it exits after a timeout or disconnect. The [deployment guide](local-deployment.md#provider-and-runtime-configuration) lists the settings.
