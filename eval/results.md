# Retrieval-plan caching evaluation

## Method

The benchmark compares three retrieval strategies on identical questions and documents. Static RAG uses similarity search across ASVS and Cheat Sheets with `top_k=5`. Dynamic RAG classifies and plans every request. Pretrieve classifies every request and uses the production Redis plan selection logic in a dedicated evaluation namespace.

All systems share the application retriever, pinned CPU MiniLM embeddings, Qdrant collection, generation prompt, and structured LLM settings. Controlled Groq runs pin `openai/gpt-oss-120b` across classification, planning, and generation. They use temperature 0, low reasoning, and output limits of 256 tokens for classification and planning and 768 for generation. They disable cross-provider fallback. Separate Gemini verification results are excluded from the comparison. Static RAG records a placeholder type solely to satisfy the shared plan schema.

### Dataset and labels

The frozen dataset contains 25 questions, five for each intent. Labels reflect the dominant information need, including questions that combine a procedure with a rule or a deadline. Some policy and deadline questions require Cheat Sheet evidence. An ASVS-only plan can miss that evidence. Some how-to items require an ASVS section, and some comparison items draw from both corpora.

Reference answers were written before execution from the indexed OWASP text. Annotators matched evidence phrases to the actual Qdrant payloads and recorded file, section, applicable ASVS requirement IDs, and chunk IDs. Relevant chunks receive binary relevance. Multiple indexed chunks can contain overlapping evidence. The labels represent known support and do not exhaust every valid chunk. Retrieval metrics measure overlap with these labels, so they can penalize valid alternative evidence.

### Controls

- The dataset, runtime, schedule, provider, code hashes, and Qdrant fingerprint are saved with each run. Resume rejects incompatible configurations.
- Each seeded order shuffles questions and rotates the order of the three systems. The initial pass starts with an empty evaluation namespace. The warm pass reuses that namespace. The alternate order creates its own namespace and uses no preselected plans.
- The retrieval-only replay uses two seeded orders and fixes the recorded classifier labels. Each order uses the recorded dynamic plan from its first query of each label. The alternate replay seed was selected to vary the first query for all five labels without using retrieval or answer scores. The replay does not populate Redis or make model requests.
- Model initialization and one untimed retrieval warm the embedding model and infrastructure. Startup warmup time is listed separately and includes model load and one retrieval. End-to-end timings include classification where it runs. They exclude pacing and checkpoint writes.
- Before execution, a Free-plan probe reported 991 of 1,000 daily requests remaining and an 8,000-token-per-minute limit. Groq publishes a 200,000-token daily limit for this model on the Free plan. The comparison, warm replay, and first alternate order require 260 successful LLM invocations at the expected hit rate, plus bounded SDK retries. Pacing targets 7,100 tokens per minute using provider-reported usage from completed requests. Missing usage uses a pacing estimate only. Recorded usage remains missing.
- Each completed request is saved atomically. A quota failure is saved and pauses the run. Resume continues with the next scheduled request and restores evaluation plans from the recorded prefix. Use one process per output file. Existing application plan keys and the corpus stay outside the evaluation namespace.

The expected cold-pass hit rate is 20 of 25, or 80%, if all five labels appear and each initial plan is stored successfully. A warm pass over those labels expects 25 hits. These figures follow from the fixed taxonomy and this workload.

### Metrics and review

Latency summaries use successful requests with inclusive P95 interpolation. The paired comparisons use matching successful questions. Token and cost comparisons require complete usage for both members of the pair. Cost uses published list prices and provider-reported cache-read tokens when available. Groq prompt caching can affect cost and latency independently of Redis plan caching. The figures are estimates for comparison and are separate from actual Free-tier billing. [Groq limits](https://console.groq.com/docs/rate-limits) · [Groq pricing](https://console.groq.com/docs/model/openai/gpt-oss-120b)

Retrieval metrics include recall, precision, MRR, binary NDCG and hit rate. Actual-K precision uses the returned chunk count. Precision@5 divides by five and counts empty slots as misses. Source coverage uses the fraction of annotated files returned. Classification reports unknown labels separately from wrong predictions. Per-class recall and macro F1 include failed classification requests in their denominators.

Citation ID validity and exact abstentions are checked automatically for all answers. Semantic review uses an a priori subset of two questions per query type, covering the same cold-pass outputs across systems. The review list is `policy-02`, `policy-03`, `deadline-01`, `deadline-04`, `howto-03`, `howto-04`, `definition-02`, `definition-04`, `comparison-03`, and `comparison-04`.

- **Correctness** compares material claims to the reference and checks conditions, numbers, and normative scope.
- **Grounding** checks support for material claims across the retrieved passages. **Citation support** checks whether the cited passages provide that support.
- **Completeness** measures coverage of the requested reference elements. Score each measure 1 for full, 0.5 for partial, or 0 for absent, unsupported, or materially wrong.
- **Abstention** is appropriate when the retrieved evidence cannot answer the question. A refusal lacks answer correctness and completeness credit. Grounding and citation support are inapplicable to an abstention.

The implementing assistant rated answers by inspecting each response against the reference and retrieved text. This unblinded audit uses a single reviewer and no separate judge API. Reviewer judgments can favor explicit phrasing and can miss valid paraphrases. The small question sample, incomplete relevance labels, and provider variability limit comparisons. This evaluation does not test statistical significance or represent real-world user traffic.

### Reproduce the tables

```bash
uv run python -m eval.run_eval --output eval/results/groq-controlled.json
uv run python -m eval.replay eval/results/groq-controlled.json --seed 20261137 --output eval/results/retrieval-replay.json
uv run python -m eval.report eval/results/groq-controlled.json --review eval/results/answer-review.json --replay eval/results/retrieval-replay.json
```

Use new output paths for an independent run. Add `--resume` with identical options to continue an existing run. Optional Langfuse export is available with `--trace`. Local usage capture and checkpointing operate independently of the exporter.

The deferred live alternate order uses `--systems pretrieve --seed 20261131 --mode cold` with its own output file. Include that file in the report using `--alternate` after it has been collected.

## Results

Completed 100 of 100 scheduled requests using `openai/gpt-oss-120b` through groq.
Recorded 205 model invocations with 216,974 reported tokens and a USD 0.038846 list-price estimate. Token usage was missing for 1 of them.

| Metric | Static RAG | Dynamic RAG | Pretrieve |
| --- | ---: | ---: | ---: |
| Completed cold-pass requests | 25 | 25 | 25 |
| Mean latency (ms) | 3,100.07 | 5,547.26 | 5,232.12 |
| Median latency (ms) | 2,899.33 | 5,171.42 | 4,954.89 |
| P95 latency (ms) | 4,160.50 | 7,747.04 | 7,649.07 |
| Total reported tokens | 40,596 | 67,875 | 56,860 |
| Estimated USD on reported tokens | 0.007379 | 0.012672 | 0.009989 |
| Provider-reported cached input tokens | 4,096 | 9,984 | 11,008 |
| Planner calls | 0 | 25 | 5 |
| RECALL (actual K) | 0.520 | 0.347 | 0.287 |
| RECALL (@5) | 0.520 | 0.320 | 0.260 |
| PRECISION (actual K) | 0.152 | 0.113 | 0.085 |
| PRECISION (@5) | 0.152 | 0.088 | 0.072 |
| MRR (actual K) | 0.498 | 0.313 | 0.310 |
| MRR (@5) | 0.498 | 0.313 | 0.310 |
| NDCG (actual K) | 0.467 | 0.276 | 0.256 |
| NDCG (@5) | 0.467 | 0.264 | 0.243 |
| HIT (actual K) | 0.600 | 0.440 | 0.360 |
| HIT (@5) | 0.600 | 0.440 | 0.360 |
| Relevant source-file coverage | 78.0% | 64.0% | 56.0% |
| Answer correctness (manual subset) | 0.550 | 0.450 | 0.600 |
| Answer grounding (manual subset) | 0.786 | 0.750 | 0.929 |
| Answer completeness (manual subset) | 0.500 | 0.400 | 0.450 |
| Answer citation support (manual subset) | 0.786 | 0.750 | 0.929 |
| Answer abstention appropriate (manual subset) | 1.000 | 1.000 | 1.000 |
| Valid citations among non-abstentions | 100.0% | 100.0% | 100.0% |
| Abstention rate among successes | 20.0% | 40.0% | 44.0% |
| Request success rate | 100.0% | 100.0% | 100.0% |

### Paired differences

| System minus baseline | Paired successes | Mean delta (ms) | Relative latency | Token delta | Relative tokens | USD delta | Relative USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dynamic − static | 25 | 2,447.19 | 78.9% | 27,279 (n=25) | 67.2% | 0.005292 (n=25) | 71.7% |
| pretrieve − static | 25 | 2,132.06 | 68.8% | 16,264 (n=25) | 40.1% | 0.002610 (n=25) | 35.4% |
| pretrieve − dynamic | 25 | -315.14 | -5.7% | -11,015 (n=25) | -16.2% | -0.002683 (n=25) | -21.2% |

### Stages and provider usage

| System | Stage | Mean (ms) | Median (ms) | P95 (ms) | Stages | LLM invocations | Input tokens | Output tokens | Missing total usage | SDK retries | Provider failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| static | retrieval | 2,078.41 | 2,080.86 | 2,108.62 | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| static | generation | 1,021.31 | 813.27 | 2,105.96 | 25 | 25 | 37047 | 3549 | 0 | 0 | 0 |
| dynamic | classification | 952.76 | 644.62 | 2,077.47 | 25 | 25 | 12797 | 1363 | 0 | 0 | 0 |
| dynamic | planning | 938.16 | 760.03 | 1,702.21 | 25 | 25 | 11277 | 2756 | 0 | 0 | 0 |
| dynamic | retrieval | 2,740.65 | 2,086.09 | 4,190.59 | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| dynamic | generation | 915.43 | 873.89 | 1,389.59 | 25 | 25 | 36603 | 3079 | 0 | 0 | 0 |
| pretrieve | classification | 952.10 | 628.21 | 2,299.52 | 25 | 25 | 12797 | 1388 | 0 | 0 | 0 |
| pretrieve | plan_cache | 3.02 | 2.35 | 6.40 | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| pretrieve | planning | 673.12 | 691.85 | 779.21 | 5 | 5 | 2262 | 545 | 0 | 0 | 0 |
| pretrieve | retrieval | 2,813.68 | 2,084.54 | 4,146.05 | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| pretrieve | generation | 1,326.02 | 1,157.11 | 2,474.41 | 25 | 25 | 36722 | 3146 | 0 | 0 | 0 |

### Per-query-type comparison

| Type | System | Successful / attempted | Mean latency (ms) | Recall@5 | MRR@5 | NDCG@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| policy | static | 5 / 5 | 3,541.51 | 0.600 | 0.450 | 0.486 |
| policy | dynamic | 5 / 5 | 5,025.18 | 0.400 | 0.300 | 0.326 |
| policy | pretrieve | 5 / 5 | 3,954.15 | 0.400 | 0.300 | 0.326 |
| deadline | static | 5 / 5 | 3,171.72 | 0.400 | 0.400 | 0.400 |
| deadline | dynamic | 5 / 5 | 5,087.67 | 0.200 | 0.050 | 0.086 |
| deadline | pretrieve | 5 / 5 | 5,819.12 | 0.200 | 0.050 | 0.086 |
| howto | static | 5 / 5 | 3,007.00 | 0.633 | 0.600 | 0.516 |
| howto | dynamic | 5 / 5 | 7,067.59 | 0.067 | 0.200 | 0.094 |
| howto | pretrieve | 5 / 5 | 6,946.06 | 0.067 | 0.200 | 0.094 |
| definition | static | 5 / 5 | 2,874.47 | 0.300 | 0.240 | 0.247 |
| definition | dynamic | 5 / 5 | 4,863.83 | 0.600 | 0.417 | 0.425 |
| definition | pretrieve | 5 / 5 | 4,054.61 | 0.200 | 0.200 | 0.200 |
| comparison | static | 5 / 5 | 2,905.64 | 0.667 | 0.800 | 0.687 |
| comparison | dynamic | 5 / 5 | 5,692.03 | 0.333 | 0.600 | 0.388 |
| comparison | pretrieve | 5 / 5 | 5,386.68 | 0.433 | 0.800 | 0.510 |

### Failures and variability

- pretrieve warm: 1 GenerationError in generation.
The controlled comparison ran once. Repeated-run latency variability is unavailable.

### Classification

**dynamic.** Accuracy 84.0% among returned labels and 84.0% across attempts. Macro F1 0.836. No label on 0 requests. Provider failure rate 0.0%.

| Expected ↓ / Predicted → | Policy | Deadline | How-to | Definition | Comparison | No label | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| policy | 5 | 0 | 0 | 0 | 0 | 0 | 0.833 | 1.000 | 0.909 |
| deadline | 1 | 3 | 0 | 1 | 0 | 0 | 1.000 | 0.600 | 0.750 |
| howto | 0 | 0 | 5 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| definition | 0 | 0 | 0 | 5 | 0 | 0 | 0.625 | 1.000 | 0.769 |
| comparison | 0 | 0 | 0 | 2 | 3 | 0 | 1.000 | 0.600 | 0.750 |

**pretrieve.** Accuracy 84.0% among returned labels and 84.0% across attempts. Macro F1 0.828. No label on 0 requests. Provider failure rate 0.0%.

| Expected ↓ / Predicted → | Policy | Deadline | How-to | Definition | Comparison | No label | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| policy | 5 | 0 | 0 | 0 | 0 | 0 | 0.833 | 1.000 | 0.909 |
| deadline | 1 | 2 | 0 | 2 | 0 | 0 | 1.000 | 0.400 | 0.571 |
| howto | 0 | 0 | 5 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| definition | 0 | 0 | 0 | 5 | 0 | 0 | 0.625 | 1.000 | 0.769 |
| comparison | 0 | 0 | 0 | 1 | 4 | 0 | 1.000 | 0.800 | 0.889 |


### Cache and order sensitivity

| Pass | Rows | Classified | Hits | Hit rate | Miss mean (ms) | Hit mean (ms) | Recall@5 | Planner calls | Reported tokens | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial cold | 25 | 25 | 20 | 80.0% | 5,336.12 | 5,206.13 | 0.260 | 5 | 56,860 | 0.009989 |
| Initial warm | 25 | 25 | 25 | 100.0% | — | 4,595.98 | 0.280 | 0 | 51,643 | 0.008806 |

Each hit avoided one planner call relative to rerunning the planner for that classified request.

| Pass | Repetition | Predicted type | First query | Sources | K | Mode |
| --- | ---: | --- | --- | --- | ---: | --- |
| Initial cold | 1 | comparison | comparison-05 | asvs, cheatsheets | 7 | mmr |
| Initial cold | 1 | policy | policy-05 | asvs | 4 | similarity |
| Initial cold | 1 | definition | definition-04 | cheatsheets | 4 | similarity |
| Initial cold | 1 | howto | howto-01 | cheatsheets | 6 | mmr |
| Initial cold | 1 | deadline | deadline-02 | asvs | 4 | similarity |

### Retrieval-only first-query replay

This replay fixes the recorded dynamic classifier labels and reuses the recorded fresh plan for the first query of each type. It repeats Qdrant retrieval with each seeded order. It performs no new LLM calls and changes no Redis keys.

| Type | Seed 20261130 creator | Seed 20261137 creator | Recall@5, initial | Recall@5, alternate |
| --- | --- | --- | ---: | ---: |
| policy | policy-05 | policy-04 | 0.333 | 0.333 |
| deadline | deadline-01 | deadline-02 | 0.333 | 0.333 |
| howto | howto-01 | howto-04 | 0.067 | 0.067 |
| definition | definition-04 | definition-02 | 0.375 | 0.375 |
| comparison | comparison-05 | comparison-03 | 0.222 | 0.222 |

Across 25 matched questions, 11 used a different plan configuration, 7 returned a different ranked chunk list, and 0 changed recall@5.

### Runtime and integrity

Python 3.12.16 on Windows-11-10.0.26300-SP0. CPU Intel64 Family 6 Model 186 Stepping 2, GenuineIntel with 12 logical processors. OMP and MKL thread limits were 4 and 4.
Untimed retrieval warmups (ms): 15505.56.
MiniLM revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Corpus revisions: asvs `5cf9b032440be53ce345ab3c130fda46ba1ce7a2`, cheatsheets `f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89`.
Dataset SHA-256: `a2b7319595c91bead1a3c0249485c81d3f8f03eaef1f64648faae649095dab0a`. Qdrant point fingerprint: `8a69f5ab2988789bb1a406579552eb6788f971aca9b2181b10fdf4a3a59f0934`.

## Interpretation

The cold-pass comparison supports the latency and token-saving part of the hypothesis against Dynamic RAG. Pretrieve avoided 20 of 25 fresh planning calls. The paired mean request was 315 ms faster, used 16.2% fewer tokens, and had a 21.2% lower list-price estimate. Quality preservation remains unsupported. Recall@5 fell from 0.320 to 0.260, and Pretrieve abstained on 44% of completed requests versus 40% for Dynamic RAG. Definition questions accounted for the largest per-type recall reduction.

Static RAG had the best mean latency, token count, list-price estimate, and annotated recall on this set. Pretrieve's classification averaged 952 ms per request. Avoided planning reduced mean planning time per request by about 804 ms. Both adaptive systems pay classification overhead, and they also differ from Static RAG in their retrieval settings. The measured end-to-end differences include those effects and provider variation.

The source audit distinguished valid citation IDs from support for a claim. The PBKDF2 answers reproduced the two iteration counts and described the appendix's approved configuration as unconditional. The static API redirect answer attributed a Cheat Sheet recommendation to ASVS. The adaptive logging answers omitted ASVS's explicit UTC or time-zone-offset requirement. Valid answers can also use alternative evidence omitted from the labels, as seen in the key-separation case.

Plan caching is most promising when one plan covers the evidence needs of a category and the saved planner work matters to the request budget. A source preference is risky when questions within a category need different corpora. The relative performance and quality rankings apply to this dataset, hardware, and provider configuration.

The warm pass hit Redis on all 25 requests and skipped every planner call. It returned 24 answers and one HTTP 429 during generation. The checkpoint retains the failed request and its classification tokens. One question changed classification between the cold and warm passes. The full live alternate order and one successful warm generation for `policy-04` remain unmeasured.

Retrieval-only replay changed the first query for all five types. It found sensitivity in plan settings and ranked chunks, with identical annotated recall@5 across the two orders. This checks retrieval with fixed classifier labels. It leaves live alternate-order latency, token usage, and answer quality open.

The separate Gemini check attempted all six pending classifications, retrieval planning, and answer generation. All eight failed upstream. The recorded attempts contain HTTP 503 and 504, and planning also received HTTP 429. These requests contributed no observations to the controlled Groq comparison.
