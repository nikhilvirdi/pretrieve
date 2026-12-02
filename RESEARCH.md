# Pretrieve research log

## The problem

Given a question about application security, find the evidence in OWASP's documentation and answer with citations. Pretrieve tests whether a retrieval plan chosen for one question can serve the next question with the same intent.

A plan chooses which sources are eligible, how to rank chunks, and how many chunks to return. Reuse saves a planner call. The new question still runs through classification, retrieval, and answer generation. Cache hits pay for classification, so a fixed retriever is an important baseline.

Three questions motivated the work. Does a cheap cache lookup save enough planner time and tokens to matter? Do questions with the same intent need similar retrieval settings? Does either adaptive system beat a fixed policy once retrieval quality and end-to-end cost are counted together?

## The corpus

ASVS supplies numbered requirements and assurance levels. The Cheat Sheet Series supplies implementation guidance, examples, and exceptions. Some questions need both. The index contains nearly fourteen times as many Cheat Sheet chunks as ASVS chunks, so searching one source can change the candidate pool substantially.

| Corpus | Included material | Pinned Git revision | Files | Chunks |
| --- | --- | --- | ---: | ---: |
| OWASP Application Security Verification Standard 5.0.0 | English V1–V17 and appendices A, C, and D | `5cf9b032440be53ce345ab3c130fda46ba1ce7a2` | 20 | 351 |
| OWASP Cheat Sheet Series | Published English `*_Cheat_Sheet.md` files | `f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89` | 142 | 4,844 |
| Total | Normative requirements and supporting technical guidance | | 162 | 5,195 |

The sources use CC BY-SA 4.0. The [ingestion notes](docs/ingestion.md) record exclusions, upstream licenses, and attribution. See the [ingestion entry](#2026-11-30-indexing-the-owasp-corpus) for chunking and index construction and the [integrity audit](#asvs-requirement-rows-and-point-identity) for the stored evidence.

## What existing research tells us

Lewis et al.'s RAG combines retrieved passages with generation. Pretrieve's fixed baseline uses that retrieve-and-generate pattern at the application level with a prompted model. Jeong et al.'s Adaptive-RAG selects a retrieval workflow based on question complexity. Some workflows retrieve iteratively. Pretrieve uses one retrieval pass and varies its scope, ranking mode, and depth. [Lewis et al., 2020](https://arxiv.org/abs/2005.11401) · [Jeong et al., 2024](https://aclanthology.org/2024.naacl-long.389/)

A semantic cache such as GPTCache uses input similarity to reuse a response. Groq prompt caching reuses inference work for matching input prefixes. Both affect RAG cost through different mechanisms from the Redis cache used here. PostgreSQL prepared statements offer a closer analogy. They can choose a generic plan or one sensitive to parameter values. A valid database plan still preserves query semantics. Changing a source filter in Pretrieve changes which evidence the query can reach. [GPTCache](https://gptcache.readthedocs.io/en/dev/) · [Groq prompt caching](https://console.groq.com/docs/prompt-caching) · [PostgreSQL PREPARE](https://www.postgresql.org/docs/current/sql-prepare.html)

Zhang, Wornow, and Olukotun's *Cost-Efficient Serving of LLM Agents via Test-Time Plan Caching* extracts templates from past executions, matches work by keyword, and adapts the template with lightweight inference. The 2025 version reports 46.62% lower serving cost. The revised paper, *Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents*, adds Wan and reports 50.31% lower cost and 27.28% lower latency. Those figures come from the paper's own workloads. [Original preprint](https://arxiv.org/abs/2506.14852v1) · [Revised paper](https://arxiv.org/abs/2506.14852v2)

Pretrieve stores three retrieval settings under an exact intent key. The first query supplies the plan, and the next question binds its text at search time. There is no trajectory extraction, learned template matching, or model call to adapt a hit. The overlap with test-time plan caching is the reuse question. Here the risk is applying a coarse plan to a question that needs different evidence. The project history records the design but does not identify a paper as its original influence.

## The initial approach

Classify each question as policy, deadline, how-to, definition, or comparison. On a cache miss, give the question to the planner as an example of its intent. Save the validated plan in Redis. On a hit, use that plan with the new question. Retrieve from Qdrant using local MiniLM embeddings, then give the ranked excerpts to a structured answer generator.

```mermaid
flowchart LR
    Q[Question] --> C[Classify intent]
    C --> K{Redis plan lookup}
    K -->|hit| P[Use validated plan]
    K -->|miss| L[Generate and publish plan]
    L --> P
    P --> R[Embed question and retrieve chunks]
    R --> G[Generate answer and validate citations]
    G --> A[Answer, sources, plan and latency]
```

The main assumption was that intent predicts useful retrieval settings. Intent describes what the question asks for. Whether the answer lives in ASVS, a Cheat Sheet, or both is a separate question. The [scope audit](#source-filtering-depth-and-mmr) shows what happened when the plans coupled the two.

## Results

In the controlled comparison, Static RAG had the best labeled retrieval and the lowest latency and estimated cost. Pretrieve cut planner calls and cost compared with Dynamic RAG. It recovered less labeled evidence than either baseline. The strongest evidence of a cache-specific loss came from three definition questions. Their reused plan filtered out ASVS passages that fresh planning had found.

The saved benchmark covers one live order. Its warm pass hit all five cached policies and then lost one generation to quota. The retrieval-only replay changed which questions seeded the plans and changed some ranks. Both orders scored the same at depth five.

[Full comparative results](#2026-11-30-controlled-groq-benchmark-and-answer-review) · [Replay](#2026-11-30-first-query-plan-replay) · [Cache reuse audit](#what-cached-plans-changed)

## Ideas

### Retained

**A fixed two-source baseline.** Its results make it the comparison for any adaptive policy. Keeping one corpus, embedder, executor, and generator exposes what changes when retrieval policy changes.

**Plan caching as a way to cut planner calls.** Redis reuse worked, including across an API restart. The controlled run showed the savings and supplied examples of plans that transfer poorly. Those questions remain useful regression cases for reuse.

**Structured outputs and metadata-only tracing.** Citation IDs can be validated separately from answer prose. Provider attempts, stage latency, usage, and missing usage can be audited without sending document text to Langfuse.

### Rejected

**Inline citation markers as the only reference contract.** The first attempt failed when the provider omitted markers. The generator now validates a structured citation list and fills in missing markers. Claim-level citation support still needs review.

**A hard one-source preference as a general rule for an intent.** It cut off known evidence even for some correctly classified queries. The current executor still honors hard source scope. The evidence rules out treating the intent label alone as proof that a source can be excluded.

### Untested

**Scope, MMR, and depth.** The saved runs changed these together. A provider-free comparison could hold Dynamic labels and plans fixed, with two plan origins for each question. One uses its fresh recorded plan. The other uses the first recorded plan for that label. A replay of actual cold Pretrieve plans would check the reconstruction separately.

| Factor | Adaptive setting | Control |
| --- | --- | --- |
| Scope | Plan's source set | Both sources |
| Ranker | Plan's mode | Similarity |
| Depth | Plan's chunk budget | 5 |

Crossing the three factors gives eight conditions per origin. The useful contrasts are within the same question, with interactions read as differences of paired effects. Single-source cases reveal the effect of widening scope. A separate similarity/MMR crossover at common scope and depth would include questions the planner assigned to similarity. Depths 3 through 8 would show how results and context size move together. With final depth 5, candidate pools of 10, 20, and 40 and native diversity of .25, .5, and .75 would separate candidate access from MMR's diversity setting. The main comparison holds candidate depth at 20 and diversity at .5. Compare results at fixed cutoffs and actual depth, with source eligibility, candidate hits, overlap, delivered counts, and context size. Empty rankings and execution failures need separate counts. Paired uncertainty belongs at question level, including when a question appears in several orders. Small intent groups support descriptive comparisons. Pooled judgments would record source, requirement, and facet identity across all compared retrievers. None of these comparisons has run.

With all three overrides, ordered chunk IDs should match a fresh Static retrieval for every question. That check uses the same query vector, source filter, backend settings, and collection. Scores, counts, and cutoff metrics are secondary checks. An unfiltered `filter=None` search is a separate equivalence question. Static passes a two-source filter, and removing that filter can admit data with unexpected tags. A fixed result count alone would miss rank and identity changes.

**The Windows timing gap.** Host alias (`localhost` vs. `127.0.0.1`) and keepalive (on vs. off) have separable effects. A matched comparison would hold the collection, query vectors, scopes, depths, process warmup, and pacing constant and check the Docker service endpoint separately. Address order, TCP setup, reuse, server processing, and response transfer would distinguish transport costs from embedding, metadata validation, and payload conversion. A native MMR parity comparison with one-time validation and no returned vectors would test how much overhead the adapter adds.

**Smaller evidence units.** Every ASVS table row audited survived chunking. A row can still be hard to find inside a multi-row embedding. Dense X Retrieval evaluated proposition-sized units. A comparison here could use intact requirement rows with IDs, levels, headings, and qualifiers, plus heading-aware Cheat Sheet passages and complete examples. Context could include the surrounding section after retrieval. Evidence-unit labels would allow comparison across changed chunk IDs, with original revision and provenance kept for expanded passages. Requirement and facet recall, repeated evidence, context size, and answer support would show whether the smaller units help. [Chen et al., 2024](https://aclanthology.org/2024.emnlp-main.845/)

**BM25 and dense/lexical fusion.** BM25 can match ASVS identifiers, `TOTP`, and `SameSite` exactly if the analyzer preserves them. Dense retrieval can match paraphrases. A common BM25 term contribution is `IDF(t) × (k1 + 1)f / [f + k1(1 − b + b × dl/avgdl)]`. Here `f` is term frequency, `dl` is analyzed document length, `avgdl` is the mean, and `k1` and `b` control saturation and length normalization. BEIR found BM25 a strong baseline across domains, though its rankings give no result for this corpus. [Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019) · [Thakur et al., 2021](https://arxiv.org/abs/2104.08663)

Reciprocal rank fusion combines dense and lexical lists using `score(d) = Σⱼ 1 / (c + rankⱼ(d))`, with one-based ranks and a contribution only where the document appears. It avoids comparing raw scores from different retrievers. Cormack, Clarke, and Büttcher used `c = 60` in their 2009 study. Pretrieve has no measured setting. Equal candidate and final budgets with evidence deduplicated by ID would let dense, lexical, and fused ranking share a fair comparison. Candidate recall before truncation would show whether fusion actually finds more. The current hybrid enum is reserved. This comparison needs a verified lexical scoring path or a separate experimental index. [Reciprocal rank fusion](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

**Cross-encoder reranking.** A joint query-passage score could improve the ordering of the available pool. Anything excluded upstream would still be missing. At fixed candidate and final depths and a pinned reranker revision, comparison with dense ranking, fusion, and MMR would show which passages enter the final list, changes in NDCG and recall, and the CPU cost. Near-duplicate and contradictory passages are useful test cases. [Nogueira and Cho, 2019](https://arxiv.org/abs/1901.04085)

**Retrieval confidence and query decomposition.** Cronen-Townsend, Zhou, and Croft's clarity score compares a query language model with the collection distribution. Score margins, dense/lexical agreement, requirement ID matches, and source or facet coverage are possible signals to test. A confidence threshold checked on held-out queries could identify questions that benefit from expanded scope or a larger pool. Recovered evidence, unnecessary expansions, and added latency would reveal its trade-off. Classifier accuracy and uncalibrated cosine scores do not establish that threshold. Separately, prewritten subqueries could isolate whether distinct searches for mechanisms, requirements, or examples improve facet coverage at an equal budget. The question stays intact for answering. Repetition, qualifiers, and missed facets affect the result. [Query clarity, 2002](https://ciir-publications.cs.umass.edu/getpdf.php?id=250) · [Trivedi et al., 2023](https://arxiv.org/abs/2212.10509)

**Oracles and reusable recipes.** An intent oracle uses the expected label to test label routing. A plan oracle picks the best measured policy per question from a declared set with equal budgets. A candidate oracle puts known relevant eligible passages first, which separates access from ranking. The latter two use relevance labels and give optimistic bounds within the judged evidence. A parameterized cache entry might bind source preferences, depth bands, and fallback conditions from an explicit requirement ID or another feature of the new question. It would need comparison against fixed, fresh, and exact-label policies, including the cost of binding. Versions for corpus, prompts, and embeddings would make validity explicit. Source preference and authorization would need separate treatment. [Prepared statements](https://www.postgresql.org/docs/current/sql-prepare.html) · [Test-time template adaptation](https://arxiv.org/abs/2506.14852v2)

## Open questions

- How much of the retrieval gap is source exclusion, depth, or MMR ordering? Does widening scope recover the known passages after their ranks are recomputed?
- Do pooled and independently adjudicated labels change which system looks best? The current labels miss some potentially valid evidence, and several chunks can cover the same requirement or facet.
- How stable are time, cost, answer quality, and first-query plan choice across live runs? The alternate live order never ran. The warm `policy-04` generation and later Gemini operations returned no usable answers.
- Where does the Windows retrieval time go? The archive lacks address, connection, embedding, and server timing breakdowns. Current point IDs also cannot prove the historical vectors and payloads were byte-identical.
- What makes a cached policy reusable beyond the query that created it? The current keys have no version or expiry, and the run did not test a corpus or policy update.

## Experiment log

Entries are ordered by the work they record. Dates come from the retained evidence or the corresponding implementation commit. Follow-up audits without a saved timestamp are listed after their source runs. Smoke artifacts linked under `tmp/` are local and may be absent from a new clone.

### 2026-11-12 The first plan-caching proposal

The first design listed GPT-4o-mini, FAISS, OpenAI embeddings, and several classifier options. The November 30 design update moved to Gemini, local MiniLM, and Qdrant and proposed a Groq backup. The implemented route became a few-shot classifier with structured Gemini and Groq outputs. The earlier stack survives as design notes. There is no comparative trial for it.

[Original proposal at `57f91db`](https://github.com/nikhilvirdi/pretrieve/blob/57f91db/README.md) · [Revised design at `92b00a3`](https://github.com/nikhilvirdi/pretrieve/blob/92b00a3/README.md)

### 2026-11-30 Indexing the OWASP corpus

Acquisition pinned both checkouts, checked their commit and cleanliness, and rejected symlinked or ineligible files. Ingestion read the selected English Markdown as UTF-8, accepting a BOM. The header splitter tracked H1 through H6. Temporary line markers mapped its normalized output back to original source spans, so the recursive split retained Markdown structure.

The chunker targeted 250 WordPieces of content with up to 50 of overlap within a section. The pinned tokenizer counted content and special tokens before embedding. The total had to fit the 256-token window. Overlap is a splitter target, so row preservation was checked separately.

The CPU model was `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It loaded safetensors from a local weight cache and produced normalized 384-dimensional embeddings. Ingestion checked vector dimensions and finite values. Qdrant's `pretrieve_docs` collection stores one unnamed cosine vector per point, plus `page_content` and metadata for source, path, section title, heading hierarchy, chunk ID, revision, source URL, and license. The `metadata.source` field has a keyword payload index.

A point ID is UUIDv5 in the URL namespace over serialized `[source, relative_path, section_index, chunk_index, chunk_text]`. The same inputs produce the same ID. Editing a chunk, moving its file, or shifting a section or chunk ordinal can change it. The source revision is metadata outside the UUID input.

Normal ingestion upserts stable IDs and fails when stale points exist. The explicit rebuild path upserts current points before deleting stale ones. Ingestion tests cover repeat runs and stale-point handling. The later [requirement audit](#asvs-requirement-rows-and-point-identity) checked the actual stored payloads.

[Corpus selection](app/ingestion/corpus.py) · [Splitter and indexing](app/ingestion/ingest.py) · [Pinned model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [Ingestion tests](tests/test_ingestion.py) · [Commit `187b449`](https://github.com/nikhilvirdi/pretrieve/commit/187b449)

### 2026-11-30 Classifier checks and the Groq 403

The classifier uses an LCEL prompt with a definition and examples for each label. The schema accepts one `query_type` value and rejects extra fields. The prompt treats embedded instructions as data, takes the dominant intent, and uses the first substantive request to break a tie. A question asking for a time limit stays a deadline even if it describes a requirement.

| Label | Dominant information need |
| --- | --- |
| Policy | Whether a requirement permits, forbids, or requires an action |
| Deadline | A duration, limit, frequency, or expiration |
| How-to | An implementation procedure |
| Definition | The meaning of a term or mechanism |
| Comparison | Differences, alternatives, or trade-offs |

The default primary is `gemini-3.5-flash` with native JSON Schema, temperature 0, and minimal thinking. When configured, `openai/gpt-oss-120b` on Groq uses strict native JSON Schema, temperature 0, and low reasoning effort. The router also accepts `openai/gpt-oss-20b`. There are no comparative results for it. Classification and planning each cap output at 256 tokens, and generation caps it at 768.

The shared router handles provider errors, timeouts, rate limits, and invalid structured results. Groq fallback runs after the configured Gemini behavior, with a nominal 12-second timeout and SDK retry settings of 2 for Gemini and 1 for Groq. Actual HTTP attempts and elapsed time depend on the SDK and server. Configuration errors can occur before fallback. A planner-only flag and the evaluation runner can select a single provider.

The original Groq model lookup returned HTTP 403 from Python `urllib`. The preserved verification note identifies Cloudflare 1010, a client-signature block. Authenticated HTTPX requests returned HTTP 200 for both the model list and the exact model using the same key. An unauthenticated list request returned 401. These controls point to client-dependent rejection. The raw 403 response was unavailable.

A simulated Gemini timeout then triggered a real Groq request with `strict: true` and one allowed enum field. Groq returned HTTP 200 with the correct `deadline` label in 721.84 ms end to end. The fallback model was set to `openai/gpt-oss-120b` in local and example configuration.

The Gemini-only smoke test returned 19 correct labels from 25 attempts. That's 76% over all attempts and 100% over returned labels. Five requests hit the rate limit and one returned a generic provider error. Successful request latency had a 1,440.22 ms median and ranged from 1,111.25 to 19,455.80 ms. A retry of case 12 found HTTP 429 and the 20-request daily limit. The six cases without a label carried into the separate [provider follow-up](#2026-11-30-gemini-completion-follow-up). These smoke questions differ from the controlled benchmark.

[Prompt](app/classifier/classifier.py) · [Router](app/llm/llm_router.py) · [Classifier verification and original 403 summary](docs/classifier-verification.md) · [Raw smoke attempts](tmp/phase3-smoke.json) · [Cloudflare 1010](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-1xxx-errors/error-1010/) · [Groq strict schemas](https://console.groq.com/docs/structured-outputs) · [Gemini lifecycle](https://aistudio.google.com/docs/deprecations)

### 2026-11-30 Planning once per predicted label

The plan records one or two distinct corpus tags, a strict integer `top_k` from 3 to 8, a search mode, the query type, and a UTC creation time. The planner gets the first question as an example and is asked for a policy it can reuse across the label.

Its prompt favors short ASVS similarity lists for policy, ASVS or both sources for deadlines, Cheat Sheets with MMR for how-to, either scope with short similarity lists for definitions, and usually both sources with MMR for comparisons. These are preferences. Code validates source tags, depth, timestamp, and executable mode. The schema reserves hybrid. The planner, cache, and retriever reject it until a hybrid path exists.

Redis stores one JSON plan per predicted type in each namespace. Reads validate both the plan and its type. On a miss the cache takes a per-type lease and reads again. Lua checks lease ownership before publishing with `SET NX`, so an expired creator cannot overwrite a newer owner's plan. The lease is 120 seconds. Acquisition can wait 60 seconds. Redis connect and operation timeouts are two seconds without automatic retries. Explicit invalidation acquires the same lock and can delete one plan or all five. The key has no TTL or corpus, classifier, or planner version. Evaluation uses an isolated namespace.

The five-type verification made one successful Groq planner call per cold key and zero on hits. Redis returned TTL `-1` on all five values. Misses took 552.57–963.84 ms. Hits took 0.61–1.49 ms in this small check.

[Plan schema](app/models/plan.py) · [Planner](app/planning/planner.py) · [Cache](app/cache/plan_cache.py) · [Cache notes](docs/plan-cache.md) · [Cache verification rows](tmp/phase4-cache-verification.json) · [Commit `afff4c8`](https://github.com/nikhilvirdi/pretrieve/commit/afff4c8)

### 2026-11-30 Executing plans and checking citations

FastAPI accepts a nonblank question of at most 1,000 characters in a worker thread. Retrieval also checks its 256-token budget, including special tokens. Requests with invalid input get 422. Unusable provider or plan output gets 502. Cache and retrieval failures get 503, and unexpected errors get 500. `/health` is a liveness check. The response includes the classified label, cache hit, executed plan, answer, sources, and latency. The process reuses its provider chains and retrieval resources. The architecture diagram at `1194818` records classification, plan lookup, and miss routing as separate steps.

The executor embeds the current question. Qdrant applies `metadata.source MatchAny` before selecting results. Similarity uses cosine order. Both modes take the plan's final depth. Returning too many documents or a source outside the plan raises a retrieval error. An empty ranking can reach abstention. The executor makes one search pass with no automatic widening.

With `langchain-qdrant` 1.1.0, MMR uses Qdrant's native query with `candidates_limit=20`, `diversity=0.5`, and the plan's final limit. It takes the closest eligible candidate first. Then it maximizes `(1 − δ) × query similarity − δ × maximum similarity to a selected point` for each additional candidate. The adapter passes `lambda_mult` directly as native diversity `δ`. The conventional relevance weight is `1 − δ`, which matters when testing values away from .5. Qdrant returns query-similarity scores in selection order. Sorting by those scores would undo that order.

The generator labels excerpts `S1`, `S2`, and so on in retrieval order. It sends the question, text, and excerpt identity metadata as JSON. The prompt covers instruction isolation, requirement levels, examples versus rules, exceptions, and insufficient evidence. The structured result contains answer text, citation IDs, and an insufficiency flag. Validation checks listed IDs and recognized inline markers against the supplied excerpts. If a listed marker is missing from the text, the application appends it. The flag selects a fixed abstention response. The generator makes no provider call when retrieval is empty.

Inline markers alone failed in the first generation attempt because the provider omitted them. The raw failed response was unavailable. Follow-up answer checks found overbroad claims about what a cookie prefix enforces and how an entropy rule applies to TOTP. Prompt revisions stressed conditions, scope, and specific mechanisms. The final responses still omit the CORS preflight condition in one CSRF answer and the no-`Domain` constraint in a cookie answer. A JWT answer also overstates one revocation mechanism. Valid markers establish excerpt identity. These examples show why they cannot verify each claim.

[Architecture diagram](preretrieve-architecture.svg) · [API](app/main.py) · [Request schema](app/models/query.py) · [Pipeline](app/pipeline.py) · [Retriever](app/retriever/retriever.py) · [Generator](app/llm/generator.py) · [Citation tests](tests/test_generator.py) · [Carbonell and Goldstein, 1998](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) · [Native MMR](https://qdrant.tech/documentation/search/search-relevance/#maximal-marginal-relevance-mmr) · [First answer set](tmp/phase5-first-pass.json) · [Revised answer set](tmp/phase5-second-pass.json) · [Commit `a842620`](https://github.com/nikhilvirdi/pretrieve/commit/a842620)

### 2026-11-30 Container smoke test and cache restart

The container ran ten requests with simulated Gemini quota exhaustion and real Groq fallback. Each intent had a miss and a hit on different questions. On hits, Redis returned the same plan and UTC timestamp. The API still selected new chunks and generated a fresh answer. The run recorded 25 successful strict-schema Groq calls: ten classifications, five plans, and ten generations. The first retrieval span took 9,588.31 ms and included model initialization.

| Intent | Miss (ms) | Hit (ms) | Search | Scope | Returned chunks |
| --- | ---: | ---: | --- | --- | ---: |
| Policy | 11,815.95 | 1,147.03 | Similarity | ASVS | 4 |
| Deadline | 2,617.90 | 2,084.29 | Similarity | ASVS | 4 |
| How-to | 2,216.94 | 1,387.54 | MMR | Cheat Sheets | 6 |
| Definition | 1,851.41 | 1,424.46 | Similarity | ASVS | 3 |
| Comparison | 5,107.56 | 1,223.97 | MMR | Both | 7 |

After restart, all five cached values remained. A policy query hit the stored key and made two more successful Groq calls for classification and generation. There was no planner call. The cache hit did not remove provider or retrieval time.

[Container timings](tmp/phase5-summary.json) · [Saved responses](tmp/phase5-api-live.json) · [Post-restart request](tmp/phase5-restart-result.json) · [Pipeline verification](docs/pipeline-verification.md)

### 2026-11-30 Adding trace and usage records

Langfuse 5.2.0 receives a request root and spans for classification, cache, miss-only planning, retrieval, and generation. A provider invocation has its own observation. An HTTP hook records individual SDK attempts and timings, so one generation observation can include several HTTP responses. A token-only LangChain callback extracts usage. The evaluator can collect the same stage and usage data locally with export disabled.

The API uses a separate OpenTelemetry provider and exports only marked Pretrieve spans. It omits questions, prompts, answers, excerpt text, raw response bodies, credential values, and exception messages. Credentials authenticate over HTTPS and the exporter strips the SDK key from exported instrumentation scope. Export runs in the background and flushes on shutdown. Tracing can be disabled or inactive without credentials. Export failures can leave a partial trace while the request succeeds.

[Tracing code](app/observability/tracing.py) · [Privacy and configuration](docs/observability.md) · [Version locks](uv.lock) · [Commit `ebaec90`](https://github.com/nikhilvirdi/pretrieve/commit/ebaec90)

### 2026-11-30 Gemini completion follow-up

A separate primary-provider check retried the six classifications left unresolved by the smoke test, plus one planning and one answer request. All eight failed. The saved attempts include HTTP 503 and 504, with one HTTP 429 during planning. The model metadata endpoint had been reachable, but it did not establish completion access. These requests contributed no observations to the Groq benchmark. The archive has no successful primary-only planner or answer from this follow-up.

[Eight provider records](eval/results/gemini-verification.json)

### 2026-11-30 Controlled Groq benchmark and answer review

The benchmark asked whether the saved planner work translated to lower request cost without giving up evidence. It used a frozen set of 25 questions, five per intent. Each row has a stable ID, question, expected intent, reference answer, source and file labels, section title, applicable ASVS requirement IDs, and relevant chunk IDs. There are 38 binary query–chunk judgments over 34 unique chunks, 16 from ASVS and 18 from Cheat Sheets. Each question has one to three judgments. Some questions need evidence from a different source than their label's suggested scope.

| System | Classification | Plan | Retrieval |
| --- | --- | --- | --- |
| Static RAG | None | Fixed schema-compatible configuration | Both sources, similarity, depth 5 |
| Dynamic RAG | Per question | Fresh planner invocation | Plan's scope, ranker, and depth |
| Pretrieve | Per question | Per-intent Redis hit or a new plan | Plan's scope, ranker, and depth |

All three systems shared the corpus, embedder, raw question strings, executor, and generator. Every model operation used `openai/gpt-oss-120b` with fallback disabled. The Windows host ran Python 3.12.16 on 12 logical CPUs with OMP and MKL limited to four threads. Model load and one untimed warmup retrieval took 15,505.56 ms. Seed `20261130` shuffled questions and arm order rotated across questions. Warm Pretrieve ran in a separately shuffled pass using the same isolated keys. Reported request times include classification where used, retrieval, and generation. Pacing and checkpoint writes sit outside those times.

The runner checkpoints each request atomically, including its plan, ordered IDs, source metadata, answer, provider observations, and failure category. Resume validates the schedule and manifest and reconstructs evaluation keys from the saved prefix. It retains a saved failure and can continue with the next row. The run checked that production Redis values were unchanged. The manifest records the source commits, embedding revision, runtime, and code and dataset hashes. The dataset SHA-256 is `a2b7319595c91bead1a3c0249485c81d3f8f03eaef1f64648faae649095dab0a`.

The saved data can regenerate the report without provider calls. This command writes a separate copy.

```bash
uv run python -m eval.report eval/results/groq-controlled.json --review eval/results/answer-review.json --replay eval/results/retrieval-replay.json --output recomputed-evaluation.md
```

#### How the run scored retrieval

Scores are macro-averages of query-level results. Let `L` be the labeled relevant IDs, `R` the returned ranking, and `r_i` binary relevance at rank `i`.

| Metric | Benchmark definition |
| --- | --- |
| Recall at cutoff `k` | Number of distinct labeled hits in the prefix divided by the number of labeled chunks. |
| Precision at cutoff `k` | Labeled hits in the prefix divided by `k`, including any unfilled positions. |
| Precision among returned chunks | Labeled hits divided by the actual returned count. An empty ranking scores zero when labels exist. |
| Reciprocal rank | Inverse rank of the first labeled hit within the cutoff. A miss contributes zero. |
| Hit | One if the prefix contains at least one labeled chunk, otherwise zero. |
| Binary NDCG | `DCG@k = Σᵢ rᵢ / log₂(i + 1)`, normalized by the same sum for up to `min(k, |L|)` ideal relevant positions. |
| Source-file coverage | Fraction of annotated corpus-and-file pairs represented anywhere in returned chunks. It can count a different section from the annotated one. |

Actual-depth metrics use the returned count. A plan requesting four gives a fixed-cutoff metric only four ranks to score. Fixed-cutoff precision divides by five in this case, while precision among returned chunks divides by four. The scorer compacts duplicate IDs before calculating rank metrics. The preserved runs had none. A query without labels has unavailable retrieval metrics. Percentiles use inclusive interpolation, and end-to-end latency summarizes successes. Failed requests can still contribute any ranking they produced.

The labels cover a small set of known relevant passages. A missing judgment can concern a retrieved or unreturned passage, changing both the numerator and denominator of measured recall. The direction of the bias is unknown. Overlapping chunks can count the same evidence separately. The results support comparisons on the frozen labels, with room for differences under pooled judgments or requirement- and facet-level assessment.

#### Cold comparison

| Metric | Static RAG | Dynamic RAG | Pretrieve, cold |
| --- | ---: | ---: | ---: |
| Completed requests | 25/25 | 25/25 | 25/25 |
| Mean latency (ms) | 3,100.07 | 5,547.26 | 5,232.12 |
| Median latency (ms) | 2,899.33 | 5,171.42 | 4,954.89 |
| P95 latency (ms) | 4,160.50 | 7,747.04 | 7,649.07 |
| Latency range (ms) | 2,571.43–5,213.87 | 3,619.19–7,924.96 | 3,120.71–8,197.23 |
| Classification / planning / generation calls | 0 / 0 / 25 | 25 / 25 / 25 | 25 / 5 / 25 |
| Total reported tokens | 40,596 | 67,875 | 56,860 |
| Provider-cached input tokens | 4,096 | 9,984 | 11,008 |
| Estimated list-price cost (USD) | $0.007379 | $0.012672 | $0.009989 |
| Recall, actual depth / at 5 | .520 / .520 | .347 / .320 | .287 / .260 |
| Precision, actual depth / at 5 | .152 / .152 | .113 / .088 | .085 / .072 |
| MRR, actual depth / at 5 | .498 / .498 | .313 / .313 | .310 / .310 |
| NDCG, actual depth / at 5 | .467 / .467 | .276 / .264 | .256 / .243 |
| Hit rate, actual depth / at 5 | .600 / .600 | .440 / .440 | .360 / .360 |
| Annotated source-file coverage | 78% | 64% | 56% |
| Abstention rate among successful requests | 20% | 40% | 44% |

Static had the lowest cost and higher recovery among all three. Relative to Static, Dynamic averaged 2,447.19 ms more per request (78.9%), 27,279 more reported tokens (67.2%), and $0.005292 more at list rates (71.7%). Pretrieve averaged 2,132.06 ms more (68.8%), 16,264 more tokens (40.1%), and $0.002610 more (35.4%). Against Dynamic, cold Pretrieve saved 315.14 ms on average (5.7%), 11,015 tokens (16.2%), and $0.002683 (21.2%). Each paired difference covers 25 successes.

Each cell below gives mean milliseconds, Recall@5, MRR@5, and NDCG@5 for five questions grouped by expected intent. Dynamic did better on definition retrieval than Static. Static had higher labeled recall for the other four groups. Both adaptive arms had matching Recall@5, MRR@5, and NDCG@5 for policy, deadline, and how-to.

| Intent | Static RAG | Dynamic RAG | Pretrieve, cold |
| --- | --- | --- | --- |
| Policy | 3,541.51 / .600 / .450 / .486 | 5,025.18 / .400 / .300 / .326 | 3,954.15 / .400 / .300 / .326 |
| Deadline | 3,171.72 / .400 / .400 / .400 | 5,087.67 / .200 / .050 / .086 | 5,819.12 / .200 / .050 / .086 |
| How-to | 3,007.00 / .633 / .600 / .516 | 7,067.59 / .067 / .200 / .094 | 6,946.06 / .067 / .200 / .094 |
| Definition | 2,874.47 / .300 / .240 / .247 | 4,863.83 / .600 / .417 / .425 | 4,054.61 / .200 / .200 / .200 |
| Comparison | 2,905.64 / .667 / .800 / .687 | 5,692.03 / .333 / .600 / .388 | 5,386.68 / .433 / .800 / .510 |

Both classifiers assigned 21 of 25 labels correctly and returned a label on every attempt. Macro F1 was .836 for Dynamic and .828 for cold Pretrieve. Deadline questions sometimes read like policy or definition questions, and comparison sometimes became definition. The arms disagreed on `deadline-01` and `comparison-04`. Each pair in the matrix gives Dynamic / cold Pretrieve counts.

| Expected intent | Policy | Deadline | How-to | Definition | Comparison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Policy | 5/5 | 0/0 | 0/0 | 0/0 | 0/0 |
| Deadline | 1/1 | 3/2 | 0/0 | 1/2 | 0/0 |
| How-to | 0/0 | 0/0 | 5/5 | 0/0 | 0/0 |
| Definition | 0/0 | 0/0 | 0/0 | 5/5 | 0/0 |
| Comparison | 0/0 | 0/0 | 0/0 | 2/1 | 3/4 |

#### Warm cache and failed generation

The cold namespace began empty. It recorded five misses and 20 hits (80%). End-to-end mean latency was 5,336.12 ms for misses and 5,206.13 ms for hits. Different questions, contexts, and provider durations went into those means.

The first cold query for each predicted label supplied these values.

| Creator | Source | Mode | Depth |
| --- | --- | --- | ---: |
| `policy-05` | ASVS | Similarity | 4 |
| `deadline-02` | ASVS | Similarity | 4 |
| `howto-01` | Cheat Sheets | MMR | 6 |
| `definition-04` | Cheat Sheets | Similarity | 4 |
| `comparison-05` | Both | MMR | 7 |

The warm pass kept those values. All 25 requests hit a plan and none called the planner. There were 24 successful responses. Their mean, median, and P95 durations were 4,595.98, 4,242.34, and 6,530.24 ms. All 25 produced retrieval lists, so the scoring denominator includes the final failed answer. Annotated file coverage was 56%.

| Warm retrieval metric | Actual depth | At 5 |
| --- | ---: | ---: |
| Recall | .307 | .280 |
| Precision | .100 | .080 |
| MRR | .310 | .310 |
| NDCG | .271 | .259 |
| Hit rate | .360 | .360 |

The final `policy-04` generation returned HTTP 429 after successful classification and retrieval. End-to-end time was 2,885.35 ms. Classification reported 577 tokens. The failed HTTP attempt took 128.61 ms inside a 135.55 ms generation span and reported no usage.

The historical report's headline counts 100 completed schedule records. The checkpoint records 100 rows and 99 successful requests. There were 205 model invocations and 205 HTTP attempts. Of those attempts, 204 returned 200 and one returned 429, with zero retries. Total reported usage was 216,974 tokens, including 37,632 provider-cached input tokens. The list-price estimate for that usage is $0.038846. The failed generation's consumption is unknown.

Before the run, a Free-plan probe reported 991 of 1,000 daily requests remaining and an 8,000-token-per-minute limit. The published daily allowance was 200,000 tokens. The runner targeted 7,100 tokens per minute. The complete live schedule called for 260 nominal invocations. The saved run stopped before alternate seed `20261131`. The specific quota bucket behind the 429 was unavailable. The scheduled hit mix gives no deployment hit-rate estimate.

#### Answer and citation audit

One reviewer inspected ten preselected answers per system, two per intent, without blinding. The rubric assigns 1, .5, or 0 where applicable. An abstention earns zero correctness and completeness credit and has no grounding or citation support score. Those means therefore use different subsets of answered questions across systems.

| Judgment | Static RAG | Dynamic RAG | Pretrieve, cold |
| --- | ---: | ---: | ---: |
| Correctness | .550 | .450 | .600 |
| Completeness | .500 | .400 | .450 |
| Grounding among answered cases | .786 | .750 | .929 |
| Citation support among answered cases | .786 | .750 | .929 |
| Abstention appropriateness among reviewed abstentions | 1.000 | 1.000 | 1.000 |
| Valid citation markers among non-abstentions | 100% | 100% | 100% |

Every non-abstention had valid citation markers. Several claims still failed review. Answers gave the right PBKDF2 iteration counts while overstating the normative force of ASVS Appendix C. One redirect answer attributed Cheat Sheet advice to ASVS. The logging answers omitted an explicit UTC or offset condition. A key-separation answer used potentially valid alternative evidence absent from the judgments. Pretrieve's higher grounding mean describes the answers it chose to give. It abstained on 44% of the successful requests.

The verification records report 48 passing tests at the classifier checkpoint, 128 at the retrieval and API checkpoint, and 146 by the evaluation checkpoint. Frozen dependency sync, Ruff lint and formatting, healthy Compose services, and HTTP 200 liveness were also recorded. Tests cover provider fallback, plan validation, concurrent cache fills, retrieval filters, citations, trace isolation, checkpoint recovery, and metrics. Contract checks with mocked services are separate from the live timings and rankings.

[Questions and judgments](eval/test_questions.yaml) · [Runner](eval/run_eval.py) · [Scorer](eval/metrics.py) · [Report generator](eval/report.py) · [Raw requests and manifest](eval/results/groq-controlled.json) · [Historical report](eval/results.md) · [Answer review](eval/results/answer-review.json) · [Incomplete relevance judgments](https://doi.org/10.1145/1008992.1009000) · [Groq limits](https://console.groq.com/docs/rate-limits) · [Tests](tests/)

### 2026-11-30 First-query plan replay

The live comparison had one ordering, and the two adaptive systems sometimes predicted different labels. The replay held the recorded Dynamic labels and fresh plans fixed. For each shuffled order, the first question of each predicted type lent its recorded plan to all questions of that type. Retrieval and scoring ran again. The replay made no LLM calls and changed no Redis keys.

| Predicted label | Seed 20261130 creator | Seed 20261137 creator | Recall@5 in both orders |
| --- | --- | --- | ---: |
| Policy | `policy-05` | `policy-04` | .333 |
| Deadline | `deadline-01` | `deadline-02` | .333 |
| How-to | `howto-01` | `howto-04` | .067 |
| Definition | `definition-04` | `definition-02` | .375 |
| Comparison | `comparison-05` | `comparison-03` | .222 |

Seed `20261137` changed all five creators relative to `20261130`. Eleven queries changed effective plans and seven changed ranked chunk lists. All five cutoff-five metrics remained identical per query. Definition widened from Cheat Sheets to both sources at similarity depth four. Comparison kept two-source MMR and increased depth from six to seven. This shows first-query dependence for these orders. A new provider draw and live alternate-order cost, latency, and answer quality remain unmeasured.

[Replay code](eval/replay.py) · [Saved ranks and creators](eval/results/retrieval-replay.json)

### Langfuse trace verification

The stored observations were checked through the Langfuse Observations API. Every listed record had empty input and output fields. Trace IDs are usable by readers with access to the configured project.

| Scenario | Root HTTP | Observations | Planning | Root latency (ms) | Trace ID |
| --- | ---: | ---: | --- | ---: | --- |
| Invalid request | 422 | 1 | None | 2.25 | `be3637e4156530617ed1b3c2efb427e2` |
| Actual Gemini failure and Groq fallback, cache hit | 200 | 9 | None | 64,097.10 | `5db37d148909932957538407bcc0b97b` |
| Simulated Gemini 429 and real Groq, cache miss | 200 | 12 | Present | 22,579.39 | `e9b7bba3686955f0f1045fc29dc15500` |
| Simulated Gemini 429 and real Groq, cache hit | 200 | 9 | None | 5,079.56 | `801b8962afa52b5ecd75a29d4fb9ed01` |
| Local fallback with partial export | 200 | 8 | None | 70,969.18 | `872f27161aa4f426537eceb0caf2b4fe` |

In the real fallback trace, Gemini returned 504 twice for classification and 504 then 503 for generation. Groq succeeded at both. The simulated paths each recorded the failed Gemini operation and live structured Groq success. The four complete traces contain seven Groq calls and 6,764 reported tokens, estimated at about $0.00133 at list rates. Failed Gemini attempts reported no usage. The last trace has no cache span. A separate tracing-disabled API check returned 200 and emitted no trace. These are routing checks outside the controlled timing comparison.

[Trace lookup and field definitions](docs/observability.md#inspect-traces) · [Langfuse Observations API](https://langfuse.com/docs/api-and-data-platform/features/public-api#v2)

### Where the benchmark time and tokens went

The table gives mean, median, and P95 in milliseconds from the saved request records. Cold conditions each have 25 requests. Cold Pretrieve planning uses only the five misses. The warm stage distributions include the failed generation. Request percentiles cannot be reconstructed by adding stage percentiles.

| Stage | Static RAG | Dynamic RAG | Pretrieve, cold | Pretrieve, warm |
| --- | ---: | ---: | ---: | ---: |
| Classification | — | 952.76 / 644.62 / 2,077.47 | 952.10 / 628.21 / 2,299.52 | 747.31 / 632.17 / 1,250.95 |
| Redis lookup only | — | — | 3.02 / 2.35 / 6.40 | — |
| Entire cache span | — | — | 140.07 / 2.38 / 718.68 | 3.45 / 3.18 / 6.34 |
| Cache span less nested planner | — | — | 5.45 / 2.38 / 18.48 | 3.45 / 3.18 / 6.34 |
| Planning, misses only for Pretrieve | — | 938.16 / 760.03 / 1,702.21 | 673.12 / 691.85 / 779.21 | — |
| Retrieval | 2,078.41 / 2,080.86 / 2,108.62 | 2,740.65 / 2,086.09 / 4,190.59 | 2,813.68 / 2,084.54 / 4,146.05 | 2,757.32 / 2,091.48 / 4,222.40 |
| Generation | 1,021.31 / 813.27 / 2,105.96 | 915.43 / 873.89 / 1,389.59 | 1,326.02 / 1,157.11 / 2,474.41 | 1,019.11 / 804.12 / 2,055.01 |

The whole cache span includes planning on a miss. Its cold mean was 140.07 ms. Subtracting the nested planner leaves 5.45 ms, and the actual Redis lookup averaged 3.02 ms. The descriptive model is `C + L + (1 − H)P + R + G` plus residual request time. `C` is classification, `L` cache time excluding planning, `H` the hit indicator, `P` planning, `R` retrieval, and `G` generation. Estimating savings as hit rate times planner duration requires a representative counterfactual planner time.

The five misses averaged 673.12 ms in planning, or 134.62 ms when spread across all 25 requests. Dynamic paid 938.16 ms per question. Cold Pretrieve saved 803.54 ms of planner time per request. Its retrieval averaged 73.03 ms more and its generation 410.59 ms more. Cache overhead excluding planning was 5.45 ms. Classification differed by less than 1 ms between the cold adaptive arms. Relative to Static, Pretrieve still paid about 952 ms for classification. The sample of planner calls changed with the call count. There are no counterfactual timings for the 20 skipped calls. Context and provider load were not independently varied, so the longer generation times have no isolated cause.

The cost tables use historical rates of $0.15 per million uncached input tokens, $0.075 per million cached input tokens, and $0.60 per million output tokens. Cached input is part of total input. For input `I`, cached input `I_c`, and output `O`, cost is `((I − I_c) × 0.15 + I_c × 0.075 + O × 0.60) / 1,000,000`. A failed operation without usage cannot add to this estimate.

| Condition and stage | Input | Output | Total | Cached input | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static generation | 37,047 | 3,549 | 40,596 | 4,096 | .00737925 |
| Dynamic classification | 12,797 | 1,363 | 14,160 | 3,584 | .00246855 |
| Dynamic planning | 11,277 | 2,756 | 14,033 | 2,560 | .00315315 |
| Dynamic generation | 36,603 | 3,079 | 39,682 | 3,840 | .00704985 |
| Cold Pretrieve classification | 12,797 | 1,388 | 14,185 | 4,096 | .00244515 |
| Cold Pretrieve planning | 2,262 | 545 | 2,807 | 0 | .00066630 |
| Cold Pretrieve generation | 36,722 | 3,146 | 39,868 | 6,912 | .00687750 |
| Warm Pretrieve classification | 12,797 | 1,404 | 14,201 | 5,888 | .00232035 |
| Warm Pretrieve generation, reported usage | 34,401 | 3,041 | 37,442 | 6,656 | .00648555 |
| Warm Pretrieve total, reported usage | 47,198 | 4,445 | 51,643 | 12,544 | .00880590 |

The planner accounts for 11,226 fewer tokens in cold Pretrieve. Classification used 25 more and generation used 186 more, leaving 11,015 fewer reported tokens. Prefix-cache usage also changes the estimate independently of Redis. Redis reads and local retrieval consume no provider tokens.

[Stage and usage records](eval/results/groq-controlled.json) · [Stage boundaries](app/pipeline.py) · [Usage extraction](app/observability/tracing.py) · [Cost calculation](eval/report.py)

### Windows host versus container retrieval

The Windows benchmark spent about 2,079.0 ms at the similarity median and 4,146.2 ms at the MMR median across all conditions. Static only used similarity, with a range of 2,036.43–2,122.28 ms. MMR ran on eight cold Dynamic and nine cold Pretrieve questions.

After initialization in the container smoke test, the five similarity spans took 14.95–31.49 ms with a median of 25.59 ms. The four MMR spans took 44.03–67.61 ms with a median of 49.59 ms. These timings include embedding and adapter work. The runs used different questions, transports, pacing, and process environments. They show a large gap and a consistent association between MMR and longer retrieval, but lack a matched transport comparison.

The retriever keeps one Qdrant client and vector store per process. In `qdrant-client` 1.20.0, the client sets `max_keepalive_connections=0` for `localhost` and `127.0.0.1` when no explicit `limits` are supplied. The application supplies a URL and timeout only. The current Windows URL uses `localhost` and Compose publishes Qdrant at `127.0.0.1:6333`. The application container calls `http://qdrant:6333`, which does not hit that loopback branch. The archive cannot show which requests reused sockets.

The installed sync HTTPcore backend uses `socket.create_connection`. It can try IPv4 and IPv6 addresses in sequence. If `localhost` resolves to `::1` first and that connection fails, the IPv4 attempt can follow it. The saved timings lack address order and per-attempt connection evidence. Using a literal IPv4 address would remove host address selection and leave the keepalive override in place. Port forwarding, proxy behavior, client setup, server work, and local runtime costs are other possible contributors.

There is a separate source of extra MMR work in the installed adapter. Its string-query path calls `_validate_collection_for_dense` even when collection validation is disabled at construction. That obtains collection metadata and embeds `dummy_text` to check dimensions before embedding the real query. The Qdrant MMR call also asks for vectors that application document conversion never uses. Source inspection confirms the extra request, embedding, and response fields. Their timing shares are unknown.

[Windows records](eval/results/groq-controlled.json) · [Container timings](tmp/phase5-summary.json) · [Retriever setup](app/retriever/retriever.py#L31) · [Pinned integration](uv.lock) · [Keepalive branch](https://github.com/qdrant/qdrant-client/blob/v1.20.0/qdrant_client/qdrant_remote.py#L123) · [Compose](docker-compose.yml) · [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/) · [Python socket behavior](https://docs.python.org/3.12/library/socket.html#socket.create_connection)

### ASVS requirement rows and point identity

The two corpus checkouts matched their pinned commits. The audit compared numbered ASVS verification-table rows in chapter files against stored payloads for the corresponding source files. Every one of the **345** recognized rows with a bold numeric ID and terminal level 1–3 had both its ID and its full stripped row in at least one chunk. This check covers the recognized table format. It gives no retrieval or answer score.

All 5,195 point IDs were unique and matched `metadata.chunk_id`. Sorted IDs joined with newlines gave the same SHA-256 as the benchmark.

```text
8a69f5ab2988789bb1a406579552eb6788f971aca9b2181b10fdf4a3a59f0934
```

The current Qdrant 1.20.2 collection has one unnamed 384-dimensional cosine vector per point and a source keyword index. It reported zero indexed vectors at inspection. The archive lacks a per-query exact-versus-default comparison, so approximate search has no demonstrated role in the misses. The ID fingerprint does not check vectors or unrelated payload fields. Full historical payload and vector snapshots were unavailable.

The benchmark integrity function also retrieves annotated IDs and checks the expected source, file, section, and ASVS requirement markers. Replay calls that live check and copies the checkpoint dataset digest and fingerprint into its output. It does not compare a fresh dataset digest with the checkpoint. Replaying faithfully therefore also depends on matching query IDs and text, collection and dataset fingerprints, and the embedding, adapter, and Qdrant versions. Saved final ranks alone cannot recover candidates filtered out or never fetched.

[Chunk ID derivation](app/ingestion/ingest.py#L137) · [Benchmark integrity check](eval/run_eval.py#L283) · [Saved fingerprint](eval/results/groq-controlled.json) · [Replay entry point](eval/replay.py#L58) · [Qdrant exact-search diagnostic](https://qdrant.tech/documentation/tutorials-search-engineering/ann-recall/)

### Source filtering, depth, and MMR

Hard source filters make some of the known evidence unreachable. If `L` contains labeled relevant IDs and `E` contains eligible IDs, the labeled Recall@k ceiling is `min(k, |L ∩ E|) / |L|`. There are at most three labels per question, so any permitted planned depth can fit the entire labeled set. The ceiling loss below comes from source scope.

| Condition | Questions with all labels blocked | Unreachable query–chunk judgments | Mean labeled recall ceiling |
| --- | ---: | ---: | ---: |
| Static | 0 | 0 of 38 | 1.000 |
| Dynamic | 7 | 9 of 38 | .720 |
| Pretrieve, cold | 8 | 11 of 38 | .680 |

For Dynamic, the blocked questions were `deadline-05`, `policy-03`, `deadline-01`, `policy-04`, `deadline-02`, `comparison-04`, and `howto-03`. For cold Pretrieve they were `deadline-05`, `policy-03`, `policy-04`, `definition-05`, `deadline-02`, `definition-03`, `definition-01`, and `howto-03`. In five questions per adaptive arm, Static found a labeled hit the adaptive filter made ineligible. Widening the filter would make the evidence reachable. Its exact rank under the wider search remains unknown.

Seventeen Dynamic plans and sixteen cold Pretrieve plans asked for fewer than five chunks. Clipping each saved Static ranking to the corresponding adaptive budget, capped at five, moves its mean labeled recall from .520 to .500 for both arms. Only `definition-01` changes. This isolates prefix length in Static's existing results. Changing an adaptive plan's depth also requires rerunning its search. `comparison-03` and `comparison-01` found labeled hits after rank five in both adaptive arms. A common cutoff misses those gains. Actual-depth metrics give larger budgets more retrieval opportunities and more context.

Native MMR reranks an eligible nearest-neighbor pool of up to 20. It cannot recover a chunk missing from that pool. Diversification can reduce repeated evidence, and it may displace a nearby normative passage. Saved plans vary mode, depth, and scope, along with two labels. The contribution of ranking mode by itself is unmeasured.

[Plan and rank records](eval/results/groq-controlled.json) · [Labeled evidence](eval/test_questions.yaml) · [Source gate and ranker settings](app/retriever/retriever.py#L40)

### What cached plans changed

Sixteen cold Dynamic/Pretrieve pairs had the same source set, ranker, and depth. All sixteen returned the same ordered chunk IDs. Creation time did not enter this comparison.

On the 23 questions with the same predicted label, Pretrieve lost two units of summed query-level recall, about .087 on average. Three definition questions account for the loss.

| Question | Fresh plan | Reused plan | Labeled recall |
| --- | --- | --- | --- |
| `definition-05` | ASVS similarity, 3 | Cheat Sheets similarity, 4 | .5 to 0 |
| `definition-03` | ASVS similarity, 4 | Cheat Sheets similarity, 4 | 1 to 0 |
| `definition-01` | ASVS similarity, 4 | Cheat Sheets similarity, 4 | .5 to 0 |

The last two keep ranker and depth fixed. They isolate the loss of access to the ASVS labels. A different classifier assignment for `comparison-04` gained .5 in the cold comparison and partially offset the loss. That question moved again from comparison to definition on the warm pass. Its recall rose from .5 to 1, accounting for the +.020 difference in warm versus cold Recall@5.

The matching ranks show no sign that Redis serialization itself changed retrieval. The failure came from reusing another definition question's choice of source. Cache staleness after changing corpus, model, or prompts remains a separate question because the current plan records have no version or expiry.

[Cold and warm rows](eval/results/groq-controlled.json) · [Cache value format](app/cache/plan_cache.py)

### 2026-12-01 Isolating the Windows Qdrant delay

The saved Windows benchmark averaged 2,076.71 ms for similarity across 75 searches and 4,159.94 ms for MMR across 25. The earlier container smoke test recorded 14.95–31.49 ms for five warmed similarity searches and 44.03–67.61 ms for four warmed MMR searches. The original runs differed in workload and runtime. A transport experiment used four of the benchmark questions, one stored Qdrant 1.20.2 collection, the same precomputed query vectors, scopes and depths, and both rankers. It ran six repetitions per question with a warmed CPU embedder and rotated and reversed condition order. It timed the real embedding before submitting the frozen vector. There were 624 timing trials and 256 additional frozen-vector trials. All 880 returned the same ordered chunk IDs within each question and ranker. The snapshot of all 5,195 point IDs, payloads, vectors, and collection settings matched across environments and before and after timing.

Each cell gives mean / median / p95 / sample standard deviation in milliseconds over 24 trials. The reuse column counts HTTP requests across both rankers.

| Endpoint and pooling | Similarity | MMR | Reused |
| --- | ---: | ---: | ---: |
| Windows `localhost`, client default | 2,072.40 / 2,070.98 / 2,097.05 / 15.55 | 4,158.54 / 4,156.97 / 4,191.29 / 23.56 | 0/72 |
| Windows `localhost`, explicit pool | 538.69 / 29.10 / 2,076.48 / 904.28 | 1,078.13 / 1,060.24 / 2,131.01 / 1,053.81 | 54/72 |
| Windows `127.0.0.1`, client default | 39.09 / 33.24 / 52.36 / 25.08 | 59.32 / 59.02 / 77.71 / 10.46 | 0/72 |
| Windows `127.0.0.1`, explicit pool | 33.23 / 28.52 / 45.98 / 21.07 | 49.93 / 45.58 / 62.91 / 14.45 | 72/72 |
| Docker `qdrant`, client default | 16.60 / 14.94 / 29.13 / 5.79 | 27.45 / 25.73 / 37.12 / 5.19 | 72/72 |
| Docker `qdrant`, explicit pool | 16.31 / 14.52 / 25.99 / 5.79 | 30.31 / 26.12 / 49.06 / 9.23 | 72/72 |

Socket instrumentation saw `localhost` return `::1` before `127.0.0.1`. Resolution took 0.67 ms at the median. Each of the 72 new connections in the default `localhost` condition spent a median 2,035.48 ms on the refused IPv6 attempt (Windows error 10061) and 0.61 ms connecting to IPv4. The IPv4-only Compose port publisher and the loopback keepalive override in `qdrant-client` 1.20.0 explain why the same sequence happened on every request. Similarity used one HTTP request. LangChain MMR used two, starting with a metadata GET. Its median TCP setup was 4,083.53 ms per retrieval. The running server logged a five-second keepalive. Socket probes at 0.1 and 2.5 seconds reused the connection. At 5.5 and 8.5 seconds the peer had already closed it, on Windows and in Docker. Even a client pool configured to retain idle sockets for 240 seconds paid for new connections after that closure. The reason Windows took about two seconds to report refusal remains unknown. The historical benchmark lacks socket traces.

With pooled IPv4, the original MMR path had median 19.63 ms for the question embedding, 15.51 ms for the dummy embedding, and 8.32 ms in HTTP, including 1.81 ms reported by Qdrant. JSON parsing and document mapping took 0.45 and 0.07 ms. In Docker the same medians were 9.29, 9.17, 5.24, 1.78, 0.32, and 0.05 ms respectively. The remaining HTTP time after TCP setup and reported server time had medians of 6.45 ms on Windows and 3.44 ms in Docker. That remainder includes transfer, HTTP work, and scheduling. The metadata GET itself took 2.95 and 1.64 ms at the median.

| Adapter comparison | Windows pooled IPv4 | Docker default |
| --- | ---: | ---: |
| Direct similarity | 33.18 / 26.70 / 75.58 / 17.54 | 16.92 / 15.51 / 25.76 / 4.11 |
| LangChain MMR by vector, skip repeated validation | 34.98 / 31.01 / 58.65 / 11.57 | 16.98 / 16.67 / 21.64 / 2.95 |
| Same MMR path with metadata GET | 34.57 / 31.33 / 45.22 / 14.73 | 19.90 / 18.27 / 33.80 / 6.26 |
| Same MMR path with dummy embedding | 51.83 / 46.38 / 71.08 / 22.09 | 27.82 / 24.37 / 38.08 / 7.79 |
| Direct native MMR, live embedding and payload only | 30.73 / 28.50 / 41.79 / 6.50 | 16.05 / 15.87 / 19.10 / 2.12 |
| Direct native MMR, frozen vector, return vectors | 6.91 / 6.66 / 8.48 / 0.92 | 5.28 / 4.69 / 9.15 / 2.04 |
| Direct native MMR, frozen vector, omit vectors | 6.37 / 6.28 / 7.36 / 0.73 | 4.37 / 4.26 / 5.98 / 0.87 |

The last two rows used 64 trials per environment and selector. Omitting vectors reduced the median compressed response from about 13,750 to 2,697 bytes, and saved 0.55 ms on Windows and 0.91 ms in Docker at the paired mean. The live-embedding rows are noisier. Their differences include variation in embedding time. Similarity showed no consistent benefit from bypassing LangChain. The earlier smoke test used a different workload, so its container timing difference remains unisolated.

[Historical benchmark](eval/results/groq-controlled.json) · [Pinned Qdrant client loopback settings](https://github.com/qdrant/qdrant-client/blob/v1.20.0/qdrant_client/qdrant_remote.py#L123) · [Qdrant REST settings](https://github.com/qdrant/qdrant/blob/v1.20.2/src/actix/mod.rs#L174)

### 2026-12-02 Exact source-to-chunk integrity audit

Read the two pinned OWASP checkouts and all 5,195 stored payloads. For each chunk, locate the exact text in the source file named in its metadata after UTF-8 BOM removal and newline normalization. Keep all matching source spans when the same text recurs. Compare source-unit intervals against those spans. A unit is intact when one chunk covers its whole trimmed interval. A partial copy overlaps that interval without covering it. A unit is fragmented when no one chunk covers it. Check the union of spans for missing non-whitespace content. This audit compares text and metadata. It does not judge whether retrieval finds all the pieces needed to answer a question.

The ASVS chapter scan took the full lines with a bold three-part requirement ID and a terminal level of 1, 2, or 3. It kept the entire description, including any punctuation, qualifiers, and additional level conditions inside the cell. All **345 rows** were intact, for 362 stored copies. Their source levels were 70 at L1, 183 at L2, and 92 at L3. Each complete copy retained matching section title and heading metadata. The 155 descriptions flagged by a broad condition-word search were also complete. This check establishes that row-level wording survived. It does not make the condition-word count a manual count of normative requirements.

| ASVS check | Result |
| --- | ---: |
| Exactly one complete stored copy | 328 rows |
| Exactly two complete stored copies | 17 rows |
| Partial copies of the source row | 0 rows |
| Fragmented requirement rows | 0 rows |
| Row and its own table header plus separator in one chunk | 220 of 345 |
| Header and all rows of its table in one chunk | 37 of 80 |
| Tables spanning chunks, each with one stored header copy | 43 of 80 |
| Complete pre-table section text and row in one chunk | 50 of 345 |
| Row and all cue-matched pre-table lines in one chunk | 17 of 151 rows with cue-matched lines |

The 17 duplicated bold IDs were `1.3.11`, `3.3.3`, `3.4.7`, `3.5.7`, `3.7.3`, `6.2.11`, `6.4.4`, `6.6.3`, `6.8.3`, `10.4.3`, `10.4.8`, `11.1.3`, `12.1.4`, `13.4.5`, `15.3.6`, `16.2.4`, and `17.2.4`. Each pair held the full text and level. Counting bare numbers raised the same-file result to 18 and the corpus-wide result to 24 because plain references can look like requirement IDs. For example, `6.1.2` also appears in a NIST link in its own ASVS chapter. That occurrence does not contain a second ASVS row.

The header result leaves 125 complete rows without their own header in any copy. Every ASVS requirement table had one real header and separator in the stored content. For example, `5.2.3` retains its level and description at file-handling line 23, while the header at line 19 is in another chunk. `5.2.2` retains its separate L1 and L2-and-up applicability in the row text. Section and chapter context can be elsewhere. Both complete copies of `17.2.4` preserve the L2 media-server rule. Neither includes the V17.2 introduction limiting these controls to self-hosted media servers and excluding browser-only peer-to-peer media. By contrast, the chunk with `17.1.1` also contains the V17.1 introduction. The cue-matched context count checks lines before each table that include words such as `if`, `unless`, `when`, `only`, or `apply` and is a screen for context loss. Section and chapter scope still have to be inspected in the source.

Additional exact checks located the V3 machine-to-machine exclusion in a different chunk from `3.4.2` and the chapter-wide WebRTC CPaaS exclusion in a different chunk from `17.1.1`. The local TURN-server scope and `17.1.1` do share a chunk. The V10.6 ID Token flow caveat also shares a chunk with `10.6.1`. These cases distinguish missing context from missing source text. Every checked scope line is present somewhere in the stored chapter.

The Cheat Sheet pass used three source units. Plain-prose blocks were contiguous lines outside headings, markup blocks, lists, and code fences. Fenced examples included both delimiters and all text between them. Numbered runs were at least two consecutive same-indent item-start lines, allowing blank lines, with numbering equal to 1 or the previous item plus one. The numbered check stops at other text, so its denominator excludes procedures whose step structure requires a full Markdown parse.

| Cheat Sheet unit | Units | Intact in one chunk | Split across chunks | Units missing non-whitespace text |
| --- | ---: | ---: | ---: | ---: |
| Plain paragraphs | 5,772 | 5,746 | 26 | 0 |
| Fenced code blocks | 782 | 732 | 50 | 0 |
| Numbered item runs | 116 | 100 | 16 | 0 |

The Authorization Cheat Sheet paragraph at line 93 crosses two chunks. The Authorization Testing Automation Cheat Sheet XML example at lines 49–121 crosses five. No one chunk contains both fences and the full XML. The Key Management Cheat Sheet sequence at lines 153–162 crosses two chunks, with line 157 in both. In each case the union covers the full non-whitespace source span. A retrieved fragment alone can still omit the qualifying sentence, surrounding code, or earlier step. HTML, indentation-only code, nested procedures, and other semantic units fall outside these counts. No chunking or indexing settings changed.

[Ingestion and metadata](app/ingestion/ingest.py) · [ASVS file handling](https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x14-V5-File-Handling.md#L19) · [ASVS WebRTC](https://github.com/OWASP/ASVS/blob/5cf9b032440be53ce345ab3c130fda46ba1ce7a2/5.0/en/0x26-V17-WebRTC.md#L32) · [Pinned Cheat Sheets](https://github.com/OWASP/CheatSheetSeries/tree/f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89/cheatsheets)

### 2026-12-02 Changing the host transport and MMR path

The Windows default, example configuration, and local override now use `http://127.0.0.1:6333`. The Compose service still uses `http://qdrant:6333`. Explicit endpoint overrides keep their meaning. The retriever sets a ceiling of ten open connections and ten retained connections for loopback clients. Container and remote destinations keep the client's default pool behaviour.

On the first eligible search, the retriever checks that the configured collection exposes the unnamed 384-dimensional cosine vector. Successful initialization is cached for the process. If initialization fails, the client closes and the next request can retry. The embedding token limit is checked before that collection request. An overlong question therefore still gets the existing 422 path if the backend is unavailable. The code does not create a collection or change its configuration.

The similarity path still uses the LangChain adapter. The MMR path now calls `query_points` once using `NearestQuery` and `Mmr`, requesting payloads with `with_vectors=False`. The original source filter, plan depth, candidate limit of 20, and native diversity of 0.5 are unchanged. It keeps the order Qdrant returns and uses the same point-to-document mapping, including the stored metadata and the adapter's identity fields. Per-request collection validation, the dummy embedding, and vector downloads are gone. A later collection schema change would require resource reinitialization to recheck it. No such change was part of this experiment.

Before any source edits, the previous executor captured results for all 25 benchmark questions with both rankers, all three source sets, and depths 3, 5, and 8. The 450 comparisons used the same frozen MiniLM embeddings and collection in each execution. The transport was IPv4 for rank capture so failed IPv6 connections could not dominate the test. The comparison checked each ordered chunk ID list and hashed the full ordered documents, including text and metadata.

For timing, four questions covered ASVS at depth 4, Cheat Sheets at depth 6, and both sources at depths 7 and 5. Two isolated module instances ran the previous and new source against the same server, embedding runtime, filters, depths, and frozen vectors. The embedder ran live on each timed call and the frozen vector went to Qdrant so platform-specific floating-point differences could not affect ranks. Six repetitions per question gave 24 observations per ranker and implementation. The harness rotated and reversed question order and alternated ranker and implementation order. Timings exclude embedder load and first collection validation. The Windows baseline used `localhost` and the new path used pooled IPv4. Docker used the internal service name on both runs. Docker measurements executed the patched source in a separate diagnostic process in the existing container.

Both Windows and Docker matched the pre-change ordered IDs in all 450 cases. The ordered document digest was `a94cd5bb8e25af3857d41c0da24cf868ee8f2eadcc510f62b1d4ca4e8dad80de` on all three captures. The timing runs also matched ordered IDs within every pair.

Times below are mean / median / p95 / sample standard deviation in milliseconds. Each cell has 24 observations.

| Execution | Before | After |
| --- | ---: | ---: |
| Windows similarity | 2,073.33 / 2,069.32 / 2,114.80 / 23.87 | 23.53 / 22.41 / 34.27 / 5.43 |
| Windows MMR | 4,137.74 / 4,137.71 / 4,151.78 / 21.69 | 26.01 / 21.21 / 57.07 / 12.24 |
| Docker similarity | 13.98 / 13.78 / 16.21 / 1.26 | 14.27 / 14.02 / 16.71 / 1.41 |
| Docker MMR | 25.98 / 24.62 / 35.51 / 4.33 | 17.44 / 14.86 / 39.60 / 8.69 |

Windows removed the seconds-long delays in both rankers. With transport held constant in Docker, MMR saved 8.54 ms at the paired mean. The Docker MMR p95 rose. The two slowest patched trials were 43.25 and 46.83 ms, with 39.50 and 42.54 ms spent in question embedding and 2.64 and 3.17 ms in HTTP. The experiment does not establish why those embedding calls ran long. Similarity moved by 0.29 ms at the Docker mean.

The pre-change Windows client opened a connection for every HTTP request (24 similarity queries and 48 MMR calls). The patched client reused 23 of 24 similarity connections and 12 of 24 MMR connections in the alternating schedule. On the Docker service path, both implementations reused all timed connections. The MMR path went from two requests to one on both platforms. Its median compressed query response fell from approximately 13.75 kB to 2.70 kB. After a warmed request, both patched clients reused the socket at 0.1 seconds and opened a new connection at 5.5 seconds in both repeats. Windows IPv4 reconnects took 0.58 and 1.66 ms of TCP setup. Docker reconnects took 1.04 and 3.53 ms.

The suite passed 159 tests. Ruff lint and formatting checks passed. Fingerprints of all 5,195 Qdrant point IDs, payloads, vectors, collection configuration, and payload schema matched before and after. Redis had the same five plan keys, serialized values, and expiration state. All queries used the local embedding model with offline weights. The preserved benchmark output and historical research entries were held fixed.

The separate verification archive contains both sets of raw transport timings, the rank files, the state fingerprints, the exact source comparisons, and the diagnostic scripts. Its SHA-256 is `1eb65bee79e643219df81f474d10c673f4ef8e33f289b3e8f7236f1dd02df723`. The corpus audit script needs the pinned checkouts and read access to the live collection. It writes its report to a caller-supplied directory.

[Host default](app/config.py) · [Retriever](app/retriever/retriever.py) · [Configuration tests](tests/test_config.py) · [Retriever regression tests](tests/test_retriever.py)

### 2026-12-02 Rebuilding and verifying the API image

Compose rebuilt and recreated the API only. The running image ID was `sha256:35be06c5f26a2826c4122906ba82aff45830b6ef0a11728a627f8a0f65309499`. The Qdrant and Redis container IDs stayed the same. The API's local health endpoint returned HTTP 200, and the installed retriever matched the workspace source hash `e3a71bdbb01c67a70bf6c7768898d166da88c48ff234d2d8906bcebd938c871b`.

A process inside the new API container ran the installed retriever with live MiniLM embeddings across all 450 saved question, source, ranker, and depth combinations. The ordered IDs, document content, and metadata matched the pre-change baseline. With one similarity warmup included, Qdrant received one collection validation, 226 similarity searches, and 225 native MMR searches. Each search requested payloads without vectors. The health check used the serving HTTP process. Retrieval checks used the installed code directly and made no provider calls.

| Installed retriever | Trials | Mean (ms) | Median (ms) | p95 (ms) | SD (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Similarity | 225 | 34.54 | 33.01 | 48.14 | 6.69 |
| MMR | 225 | 35.88 | 33.40 | 52.00 | 8.18 |

The verification process spent 36.81 seconds loading the model and completing its first retrieval. The warm timings above exclude it. The deployed check covers a larger rank matrix with live embeddings and no paired control. The earlier paired measurements remain the comparison for the optimization.

The transport traces, rank reference, read-only scripts, and source span results now live under `diagnostics/qdrant/`. The archived traces retain numeric timings and use labels for transient connection ports and the container bridge IP. The corpus archive retains anchors and chunk IDs without copied excerpts. The state comparison still matches the 5,195-point collection and the five Redis plans.

[Deployment receipt](diagnostics/qdrant/deployment.json) · [Diagnostic records and reproduction](diagnostics/qdrant/notes.md)

### 2026-12-02 Scoring source-anchored evidence

The historical benchmark scores named chunks. Changes in chunk boundaries can change those IDs even when the indexed source evidence is the same. The new evaluator stores gold evidence separately from the mapping for a particular collection. A unit identifies the corpus, exact Git revision, POSIX document path, source interval, and SHA-256. Clauses have stable names and their own anchored intervals and hashes. ASVS labels include the requirement number and level and are checked against the pinned table row. Offsets are zero-based Unicode code points in the UTF-8-decoded Git blob, after removing a BOM and normalizing line endings to LF. End offsets are exclusive. Hashes cover the UTF-8 encoding of the exact normalized slices.

The mapping file identifies the stored chunk span and explicitly assigns fragments of it to named clauses. The verifier checks both spans against the same pinned source, and scoring checks the returned chunk's metadata and hash against its mapping. Coverage can accumulate across adjacent or overlapping fragments in several retrieved chunks. A gap in a clause leaves it incomplete. There is no automatic evidence credit from overlap or similar wording. The annotator defines what a clause means and which conditions belong with it.

Each question declares required, supporting, and optional groups. A group can have alternative sets of valid clauses. Completing any one full alternative credits the group once. Mandatory applicability clauses must be complete in that same alternative. An aspect lists the groups needed to cover it. Intent, topic, and other query attributes are recorded independently of the explicit retrieval configuration. Queries are assigned to one train, dev, or test split. The schema rejects a family or normalized wording that crosses splits. Paraphrase isolation still depends on the supplied family IDs.

| Metric | Definition at cutoff `K` |
| --- | --- |
| Evidence Recall | Fraction of required groups completed. Alternatives and duplicate chunks cannot earn another hit for the same group. |
| Precision | Returned positions with explicitly mapped relevant fragments divided by `K`, even if the search delivers fewer chunks. This includes partial evidence. |
| NDCG | Discounted first-completion gains. Required, supporting, and optional groups have grades 3, 2, and 1. A rank completing several groups takes its highest new grade. The ideal uses the highest distinct group grades. |
| MRR | Inverse of the first rank at which any relevant group completes. |
| Aspect Coverage | Fraction of aspects for which all listed groups complete. |
| Conditional Completeness | Fraction of applicable required groups whose conditions are satisfied, among those with a content-complete alternative and at least one declared conditional alternative. |
| Evidence Redundancy | Fraction of relevant returned positions that add no new mapped span toward an unfinished group. |
| Context Tokens | MiniLM content tokens summed per returned chunk. Repeated text still consumes tokens. |
| Judgment Coverage | Relevant or judged-irrelevant positions divided by returned positions. Empty rankings and other undefined denominators are reported as null. |

A chunk can be judged irrelevant by explicit chunk judgment, or when explicitly irrelevant clause mappings cover the entire chunk. Missing mappings and mixed negative and unjudged text remain unjudged. Every returned position keeps its original rank. The report shows the three judgment counts beside the metrics.

The CLI runs one selected split with a fixed source set, search mode, depth, cutoffs, seed, and repeat count. It warms the retriever outside timing and records ordered chunk IDs, clause and group completion, per-query latency, and aggregate results. The report includes checksums for all three input files and the evaluator and retriever code, corpus and model pins, package versions, and a collection fingerprint covering configuration, IDs, vectors, and payloads. The runner checks that fingerprint before and after retrieval. Classification, planning, answer generation, and report-time provider calls are outside this evaluation.

```bash
python -m eval.run_evidence fingerprint
python -m eval.run_evidence run --dataset labels.json --mappings chunks.json --config run.json --output scores.json
```

The first command prints the collection fingerprint for `collection_sha256` in `run.json`. The remaining configuration fields are `split`, `plan` (with `doc_subset`, `search_mode`, and `top_k`), `cutoffs`, `seed`, and `repeats`. The run requires a locally cached embedder and the pinned Git blobs. It writes to a new output path. The synthetic tests show the complete shapes of the labels and chunk mappings.

A one-question CLI smoke test used a synthetic redirect query and an exact mapping of ASVS 4.1.2 plus its applicability clause. All three repetitions ranked the mapped evidence first. At K=8 the search returned five chunks, one judged relevant and four unjudged. Recall and conditional completeness were 1.0, precision was 0.125, judgment coverage was 0.20, and the context held 607 MiniLM content tokens. Retrieval averaged 33.56 ms, with median 32.43 ms, p95 35.79 ms, and SD 2.25 ms. This checks the runner. Retrieval comparisons on a human-judged pilot remain open.

The complete test suite passed 183 tests. The 24 new synthetic cases cover duplicate and alternative evidence, gaps and cross-chunk composition, applicability, multi-aspect coverage, negative and unjudged results, source integrity, split leakage, variable depths, and empty rankings. Ruff lint and formatting passed.

[Schema](eval/evidence_schema.py) · [Source and chunk verification](eval/evidence_mapping.py) · [Metrics](eval/evidence_metrics.py) · [Runner](eval/run_evidence.py) · [Synthetic tests](tests/test_evidence_evaluation.py)

### 2026-12-02 Validating the ten-question evidence pilot

The supplied v2.1 ZIP contained 42 evidence-unit annotations, 58 candidate judgments, five top-five fixtures, and selected rank witnesses. The embedded YAML and exported YAML parsed to the same data. The export lacked full ranked lists and candidate pools. The preserved report described its labels as model judgments. This review retains that provenance and marks the pilot provisionally validated.

The verification read the pinned Git blobs and mapped reviewed whole clauses to their exact positions in the stored chunks. Forty-one of the 42 supplied unit spans matched the recorded hash prefix and line range. The P08 supporting span pointed at sanitization and failed its hash, offset, and token checks. The revised V1.2 context passage is at line 22. Reused IDs were split by anchor and claim, including in P01, P02, P03, P08, P09, and P10. For P09, E2 now contains the two Appendix C occurrences with identical parameter rules. The Cheat Sheet's five choices and Argon2i exclusions remain in E3. Its t=4 and t=5 options do not satisfy the Appendix C t≥3 memory floor.

The review tightened scope and exceptions in the reference answers. P04 ties code-reuse rejection and revocation to an otherwise valid second request after a code issued an access token. P06 treats the L1 file scope as an allowance, keeps the L2+ requirement, includes the omitted bad-regex bullet, and reclassifies a standalone pointer as irrelevant. P10 separates preconditions for audience restrictions and dynamic audience validation. Its REST passages supply corroboration without substituting for the full ASVS allowlisting control.

Local reconstruction ran cosine, native MMR, BM25, and source-restricted cosine at depth ten with three seeded passes. It saved all ordered IDs, scores, MiniLM token counts, settings, and latencies. Exact source anchors provided additional candidates. The primary pool union had 18–25 candidates per question. The full inventory contains 283 query–candidate pairs and 264 distinct chunks, with 50 relevant, 10 explicitly irrelevant, and 223 unjudged pairs. The 58 supplied chunk token counts matched. All exported dense and MMR rank witnesses matched. BM25 matched 21 of 32, and the report did not specify the analyzer or tie-breaking rule.

| Method | Evidence recall@5 | Aspect coverage@5 | Judgment coverage@5 | Mean tokens@5 | Mean retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Similarity | .7950 | .7333 | .6600 | 864.9 | 12.79 |
| Native MMR | .5200 | .4667 | .3200 | 859.7 | 13.47 |
| BM25 | .7100 | .6667 | .5400 | 845.5 | 23.50 |

The dense runs reproduce the report's recall, aspect coverage, and token load. BM25 produced a different order. Precision, MRR, NDCG, conditional completeness, and redundancy also have different definitions in the supplied report and the canonical evaluator. The canonical conditional score was 1.0 on 7 similarity, 6 MMR, and 9 BM25 queries with applicable denominators. Missing content still lowers recall and aspect coverage. The five fixtures matched independently calculated canonical expectations. Their reported linear NDCGs also match their stated gain vectors. The two sets of scores and the wrong-branch P02 flag are preserved separately.

The standard runner requested five results and matched the saved ranking prefixes in 19 of 20 runs. The exception was P09 similarity, where two identical Appendix C chunks shared a cosine score of `0.52990067` and swapped ranks two and three. Three repeated requests at each combination of depth and source filter confirmed that depth changed their order. The swap left all scores unchanged. The complete suite passed 188 tests, and Ruff lint and formatting passed. Qdrant fingerprints for all 5,195 points and the collection configuration matched the baseline, as did the Redis fingerprint for all five cached plans.

[Pilot report and per-query scores](eval/pilot_v2_1/report.md) · [Reviewed answers](eval/pilot_v2_1/review.yaml) · [Rankings and timing](eval/pilot_v2_1/pools.json) · [All metric and fixture witnesses](eval/pilot_v2_1/results.json) · [Live runner verification](eval/pilot_v2_1/live-verification.json) · [Annotation guidelines](eval/annotation-guidelines.md)
