## Retrieval-plan caching and evidence coverage

Pretrieve investigates whether a retrieval plan can be reused across questions with the same intent. A plan specifies corpus scope, retrieval depth and search mode. The hypothesis was that caching these decisions could reduce external planner calls and resource consumption while preserving enough evidence to answer. The final comparison also asked whether a static lexical configuration could improve evidence coverage under a bounded context budget.

### Corpus, questions and evidence judgments

The corpus comprises 162 English documents from pinned revisions of OWASP ASVS 5.0.0 and the OWASP Cheat Sheet Series. Pretrieve includes those documents and their upstream licenses under [`data/corpus/`](../data/corpus/). ASVS states verification requirements. The Cheat Sheet Series provides implementation guidance. The annotation distinguishes those authorities, particularly when a question asks what a named standard requires. See the [source revisions and license terms](attribution.md).

The initial benchmark contained 25 questions, five per intent. Diagnostic pilot sets tested clause decomposition, alternative evidence and applicability. The frozen v1 release has 50 development and 60 holdout questions, balanced across policy, deadline, how-to, definition and comparison. It incorporated earlier validated questions and replaced two holdout items that overlapped historical evidence. Within this release, the split audit found no development-to-holdout conflicts under the implemented checks for families, phrasing and shared evidence. The closest semantic matches received model-assisted review. Selection and tuning used development questions. Holdout candidate ranks prepared for annotation were excluded from configuration selection. The frozen validation record is part of the restricted archive.

Annotations define required evidence groups, independently sufficient alternatives, and fixed applicability conditions. A group earns credit when retrieved passages jointly witness one complete authorized alternative. Required-condition coverage uses all annotated obligations for the question as the denominator, even if retrieval misses the underlying rule. The evidence mappings use pinned source offsets, content hashes, and ASVS requirement identifiers where applicable. They allow consistent scoring across original dense chunks and BM25 parents. Candidate pools preserve rank and distinguish reviewed negatives from unjudged passages. Review of new frozen candidates hid retrieval identity, scores and ranks. Inherited and new judgments remain provisional. See the [annotation protocol](../eval/annotation-guidelines.md).

### Historical architecture

The original system classified each question into one of the five intents. A fresh plan selected corpus scope, depth, and either cosine similarity or maximum marginal relevance (MMR) over MiniLM embeddings in Qdrant. The cached variant used the same classifier on every question and stored the first valid plan for each intent in Redis. Subsequent questions reused that plan and retrieved new evidence using their own query. The cache therefore amortized planner work across different questions with the same label. Its suitability depended on whether the creator's plan carried over to later information needs.

![Historical Pretrieve architecture with intent classification, retrieval planning, and plan caching](../preretrieve-architecture.svg)

The historical diagram shows the classifier, planner, cache and dense retriever. Its provider labels record an earlier configuration. The controlled holdout pinned Groq for all model operations. The [serving diagrams](architecture.md) describe current execution.

### Development experiments

Controlled dense retrieval ablations varied depth, source restrictions and MMR. Unrestricted cosine retrieval at depth eight improved anchored recall by 7.7 percentage points over depth five in the exploratory comparison. Some questions lost required evidence under source restrictions because they needed material from both corpora. MMR at the original depth of five underperformed the corresponding similarity configuration. These findings informed the static controls.

Chunking experiments varied segmentation, metadata enrichment and context budget. At a shared 750-token ceiling, structure-aware parent retrieval reached 82.0% anchored recall and 83.3% condition coverage, compared with 71.1% and 73.8% for the original chunks in that comparison. Merely shortening chunks did not reproduce the parent result. The selected BM25 parents reached 88.3% recall and 96.8% required-condition coverage at the 1,200-token ceiling on development. A dense parent comparator reached 87.7% and 83.3%. Reciprocal rank fusion (RRF) and cross-encoder reranking could recover further evidence in some configurations. A reranked RRF configuration reached 92.3% recall and 98.4% condition coverage at a median of 291.2 ms, compared with 48.7 ms for the BM25 comparator in the same measurement. These development comparisons informed selection and are exploratory.

A gold single-step oracle estimated the headroom from selecting retrieval configurations with the same work budget. Gold selection improved recall by 5.0 points. A selector evaluated out of fold with grouped questions lost 1.5 points of recall and 4.8 points of required-condition coverage at nearly unchanged median latency. The oracle used evidence labels unavailable at runtime.

The decomposition experiment compared one-step BM25, two searches over the whole question, and two branches that emphasized different spans of the question. The best deployable decomposition improved recall over BM25 by 0.3 points (paired 95% CI −2.0 to 3.0) and trailed fixed multi-search score fusion by 0.5 points. Global rank fusion across branches lost recall and condition coverage. Retrospective evidence-informed wording recovered some missing evidence, but the experiment did not establish the benefit of a deployable decomposition policy or identify a need for dependent searches.

Evidence sufficiency was investigated using retrieval and query signals with grouped development folds. The results did not support a calibrated policy for triggering corrective retrieval. A stricter generation prompt and a structured-claim variant failed the minimum paired-review requirements for selection. In replay over 24 reviewed answers, removing claims with unmatched numeric literals rejected four supported claims and caught zero unsupported claims. Structural citation checks remain in the selected system. The study did not validate a semantic verifier or targeted regeneration policy.

### Final holdout study

The protocol was frozen before holdout access. The study rotated the order of the four arms across 60 questions, kept corpus revisions fixed, and used the same Groq `openai/gpt-oss-120b` provider profile for LLM operations, with retries and fallback disabled. Two questions per intent were selected for generation before outcomes, with one draw per arm. The native retrieval comparison allows each arm's own context rules. The matched comparison takes whole native prefixes under a common ceiling of five passages and 600 WordPiece content tokens. The matched comparison can leave different amounts of the token budget unused.

| Arm | Native retrieval configuration | Successful retrievals | Native recall | Native conditions | Matched recall | Matched conditions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A Original Static RAG | Dense cosine, both corpora, five chunks | 60/60 | 66.6% | 66.2% | 61.0% | 63.0% |
| B Original Dynamic RAG | Dense, fresh classifier and planner | 59/60 | 60.1% | 60.6% | 58.4% | 56.6% |
| C Original Pretrieve | Dense, fresh classifier and Redis plan reuse | 59/60 | 53.1% | 47.1% | 50.2% | 43.1% |
| D Optimized Static BM25 | 20 children, up to eight parents and 1,200 tokens | 60/60 | 84.3% | 86.3% | 71.4% | 71.8% |

Recall is the macro mean anchored evidence recall over successful retrievals. Condition coverage is a macro mean over successful cases with applicable conditions. B lost one retrieval to a classifier connection error and C lost one to classifier rate limiting. D averaged 1,045.22 native context tokens versus 765.18 for A. Under the matched ceiling, D averaged 437.63 tokens versus 509.00 for A.

| Native contrast | Measure | Pairs | Difference (pp) | 95% cluster CI (pp) | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| D minus A | Anchored recall | 60 | +17.69 | 8.11 to 27.32 | 0.0087 |
| D minus C | Anchored recall | 59 | +32.63 | 22.08 to 43.28 | 0.0020 |
| D minus A | Required-condition coverage | 34 | +20.10 | 7.07 to 34.69 | 0.1620 |
| D minus C | Required-condition coverage | 34 | +39.22 | 24.48 to 53.81 | 0.0037 |
| C minus B | Anchored recall | 58 | −8.91 | −17.84 to −1.44 | 0.3543 |
| C minus B | Required-condition coverage | 33 | −15.15 | −28.57 to −3.23 | 0.3907 |

Intervals use paired bootstrap resampling of clusters connected by question family or reused evidence. The adjusted p-values come from paired cluster sign tests with Holm correction across available predeclared primary tests. Under the matched ceiling, D minus C recall was +22.46 points (59 pairs, 95% CI 10.67 to 35.90). The shared evidence scoring retained 2,204 unresolved query-passage pairs. At the native ceiling, 43.2% of D's returned passages had determinate judgments, yielding precision bounds of 43.2% to 100.0%. The anchored evidence improvements leave passage-level precision uncertain.

#### Latency, usage and plan reuse

| Arm | Median retrieval (ms) | Median active E2E (ms) | Classifier calls | Planner calls | Known tokens | Estimated list price (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 22.20 | 876.72 | 0 | 0 | 16,186 | 0.003133 |
| B | 57.37 | 2,774.05 | 60 | 59 | 87,232 | 0.018619 |
| C | 49.75 | 1,774.51 | 60 | 5 | 56,540 | 0.011301 |
| D | 75.33 | 1,015.77 | 0 | 0 | 20,527 | 0.003897 |

Active end-to-end latency covers the valid generation cases and excludes quota waits, candidate probes and artifact writes. The first dense retrieval includes initialization. Usage includes all classification and planning calls plus 10 generation calls per arm. Two failed attempts, one each in B and C, omitted usage. List-price estimates use the protocol's input and output rates. Paid cost was zero on the Free plan. The frozen report gives separate sensitivity estimates for provider-reported prompt-cache discounts.

The measured cache run produced five plan creators and 54 hits, a 91.5% reduction in planner calls compared with B. Twenty hit cases covered every anchored group and condition. C used fewer known tokens and returned less complete evidence. Its paired active-latency difference versus B was −1,077.96 ms across 10 questions (95% CI −1,776.24 to −404.63 ms, Holm-adjusted p = 0.1620). The adjusted test did not establish a latency reduction.

Two cold order replays fixed B's recorded labels and used different first successful creators. Each produced 54 hits. Their recall differences relative to B were −1.13 and −18.79 points. A warm replay reached 59 hits and lost 9.60 points. The replays ran retrieval with recorded classifier and planner outputs. They identify sensitivity to the cache's first-writer policy under this design.

#### Answer quality

| Arm | Valid / scheduled | Substantive | Groundedness | Required-answer coverage | Abstentions | Partial answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 10/10 | 7 | 85.7% | 50.0% | 3 | 3 |
| B | 10/10 | 7 | 85.7% | 45.0% | 3 | 3 |
| C | 10/10 | 7 | 85.7% | 40.0% | 3 | 3 |
| D | 10/10 | 9 | 79.6% | 50.0% | 1 | 5 |

Groundedness uses reviewed substantive claim units. Coverage includes abstentions at zero. The reviews recorded zero unsupported or contradicted claim units under the report's unsupported-content measure across the sample. Partially supported claims, omitted conditions and incomplete citation support remained. D minus A required-answer coverage was 0.00 points (10 pairs, 95% CI −30.00 to 30.00). The balanced subset, single draws and model-assisted review without independent human adjudication limit conclusions about end-to-end reliability.

### Architectural decision and reproducibility

Static BM25 achieved the predeclared practical retrieval gain over static dense retrieval and Original Pretrieve. It also met the required-condition preservation threshold. Its native retrieval latency and context cost were higher than those of static dense retrieval. The study supports a deterministic local retrieval path with the original evidence-constrained generator and citation-ID checks. It did not establish superior answer reliability or rule out other cache keys, retrieval policies, domains or workloads.

The restricted archive contains the frozen comparison report with the full metrics, cluster comparisons, and resource accounting. See [offline recomputation and historical environment requirements](research-environment.md#reproduce-saved-results) for the archive contents and replay procedure.
