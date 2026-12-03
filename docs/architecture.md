## Production architecture

Pretrieve serves a static lexical retrieval pipeline over an immutable local artifact. The retrieval path has no external service calls. Generation uses the configured inference provider after evidence selection. The original classifier, planner, dense retriever, and Redis cache belong to the [research environment](research-environment.md).

### Request execution

```mermaid
flowchart TD
    Q["POST /v2/query or /query"] --> L["Bound the body, validate the question, and admit a worker"]
    L --> R["Rank child chunks with BM25"]
    R --> P["Map children to parents and deduplicate"]
    P --> B["Pack a prefix of complete parent passages"]
    B --> E{"Passages available?"}
    E -- No --> A["Return insufficient_evidence"]
    E -- Yes --> G["Generate a structured draft from the supplied evidence"]
    G --> V["Validate the draft schema"]
    V --> C["Validate citation IDs and abstention rules"]
    C --> S["Return answered or insufficient_evidence"]
    G -.-> F["Return a typed provider error"]
    V -.-> I["Return invalid upstream response"]
    C -.-> I
```

The application assigns citation IDs in packed passage order. It sends the question and passages to the configured provider under an evidence-constrained prompt. The provider returns an `AnswerDraft` with answer text, citation IDs, and an explicit abstention flag. For a substantive draft, the application validates declared and inline citation IDs against the supplied passages. When retrieval yields no passages, the application returns an abstention without invoking the provider. An explicit generation abstention renders the standard abstention text and can retain retrieved passage metadata.

Citation checks establish reference integrity. Assessing whether a passage entails a claim requires a separate judgment. The generator has no tools for executing retrieved content. See the [API reference](api.md) for error codes and [observability](observability.md) for data boundaries.

### Index construction and process startup

```mermaid
flowchart TD
    S["Bundled ASVS and Cheat Sheet Series documents"] --> D["Verify pinned bytes and normalize line endings"]
    D --> C["Split sections and ASVS requirement tables"]
    T["Pinned local WordPiece assets"] --> C
    C --> P["Build parent passages, child chunks, and source spans"]
    P --> B["Compute WordPiece counts and lexical term frequencies"]
    B --> Z["Write ZIP, manifest, checksums, and notices"]
    Z --> V["Server verifies archive and constructs the in-memory index"]
    G["Validate serving configuration"] --> V
    V --> F["Construct the configured provider client"]
    F --> R["Mark query resources ready"]
```

The builder verifies the bundled corpus against its frozen inventory of paths, revisions, and file hashes. The inventory covers 20 English ASVS 5.0.0 files and 142 OWASP Cheat Sheet Series files. The builder also verifies both upstream license texts. Markdown headings and ASVS table structure guide segmentation. Index text includes heading context and, where applicable, ASVS table headers. Children target 180 WordPiece tokens with a ceiling of 254. Parents target 450 tokens. The reference artifact contains 8,749 children and 4,031 parents. Token counts come from the pinned MiniLM WordPiece tokenizer during the offline build. At startup, the application verifies the bundled tokenizer files as archive members. Retrieval uses the stored counts and runs neither the tokenizer nor an embedding model. See [source pins and attribution](attribution.md).

At startup, the loader checks the expected ZIP members, payload bounds, manifest, checksums, and index invariants before constructing the in-memory index. The manifest SHA-256 becomes the API's `index_version`. Readiness also requires a configured provider client. Client construction does not verify provider credentials or upstream availability. See [artifact preparation and startup](local-deployment.md).

### Child ranking and parent selection

The lexical analyzer applies Unicode case folding and extracts terms with `\b\w+\b`. BM25 uses term-frequency saturation with `k1 = 1.5` and document-length normalization with `b = 0.75`. It replaces negative inverse document frequency values with one quarter of the corpus mean raw inverse document frequency. Repeated query terms scale their contribution. If at least one query term occurs in the index, all children sort by descending score, with chunk ID as the deterministic tie breaker. A child without a matching term scores zero.

The retriever considers the first 20 ranked children. The first child encountered for a parent establishes that parent's rank. Later children with the same parent do not create additional passages. The packer takes a prefix of at most eight whole parents under a budget of 1,200 stored WordPiece content tokens, including the heading and table context supplied in the passage. It stops at the first parent that would exceed the remaining budget. The limit applies to evidence passage text. The question, prompt instructions, and provider message format contribute separately to provider input usage.

```mermaid
flowchart LR
    C1["Child rank 1"] --> A["Parent A, first in parent order"]
    C2["Child rank 2"] -.->|Duplicate parent| A
    C3["Child rank 3"] --> B["Parent B, second in parent order"]
    A --> P["Pack a whole-parent prefix in order"]
    B --> P
```

Each passage retains a stable chunk ID, the upstream Git revision and URL, the section title, and the digest of its original source span. The offset interval is measured in decoded, newline-normalized characters. The source span excludes added context.

### Request budgets and deployment boundary

The query middleware bounds request bytes and body-read time. Admission limits concurrent query workers per process, and a request deadline covers body intake, retrieval, and generation. Work already running can retain its slot after a client disconnect or an HTTP timeout. Shutdown drains workers and closes provider resources. See [limits and error handling](api.md#errors-and-request-limits).

For the evaluated corpus and workload, the static BM25 configuration gave higher evidence coverage than the tested dense and planner-based configurations. Removing those components from serving also removes the runtime dependencies on classification, dynamic planning, Redis, Qdrant, and embedding models. The [research report](research.md) gives the comparison and its limits.
