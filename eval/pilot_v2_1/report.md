# Evidence pilot v2.1 validation

**Status: model-annotated and provisionally validated.** The review checked pinned sources and stored chunks. It used no independent human judgments and provides no inter-annotator agreement.

The five supplied files are preserved verbatim in the restricted research archive under their original paths. The source ZIP's SHA-256 is `0c2b409f4eabccfcc0d621d58eb53a681db5a21a2eccdf4014ba8ee8457d114f`. This report retains the measurement comparison. The preserved export included selected rank positions. Complete original rankings, candidate pools, judgment logs, and latency measurements were absent. The replay uses the supplied YAML and regression fixtures retained in this checkout.

## Corrections

- **Clause identity.** P01 now distinguishes the restricted-authenticator diagnosis from carrier mitigations. P03 distinguishes the server-side seed facts from ASVS's one-use requirement. P10 separates key-type confusion, issuer/audience substitution, and MAC key management. P02, P08, and P09 also had shared identifiers across different anchors. They now use anchor-specific IDs. P02's two simple-request passages are labeled as alternatives for the same supporting claim.
- **Authority and equivalence.** P09 E2 permits either Appendix C occurrence for the identical parameter rule. Heading metadata disambiguates the two identical stored texts. P09 E3 uses the Password Storage Cheat Sheet's five choices and its two Argon2i exclusions. The t=2 summary can support only that one clause. The Cheat Sheet's t=4 and t=5 memory values fall below the Appendix C t≥3 floor. The answer distinguishes the two authorities.
- **Provenance.** The supplied source pins matched. Forty-one of 42 supplied unit prefixes and offsets matched the claimed source intervals. P08-sup2 pointed at a sanitization passage, and the supplied hash prefix and reported 110 tokens did not match the declared slice, which contained 115 tokens. The reviewed support passage is the V1.2 context at line 22. All retained ASVS requirement numbers and levels, all 102 clause anchors, and all 264 chunk mappings passed the source and SHA-256 checks. The exact counts and full unit audit are in the results.
- **Applicability and partial alternatives.** P02 retains the exact non-preflight guard and flags 3.5.2 separately. P04's reuse answer retains the authorization-response and second-valid-request guards. P06 distinguishes the narrower L1 allowance from the L2+ requirement and includes the separate bad-regex bullet at line 58. The other sheet's decoding rule can satisfy that specific condition. Its generic metadata warning does not establish spoofability or the full Content-Type limitation. The original pointer-only judgment was corrected. P08 SQL alternatives can satisfy that clause alone. P10 REST snippets support context without satisfying ASVS 9.1.2. The reviewed answer keeps the dynamic audience validation condition separate from the private-key reuse trigger.

[Reviewed answers and negative judgments](review.yaml) · [Exact clause decisions](anchors.yaml) · [Validated dataset](dataset.json) · [Verified mappings](mappings.json) · [Unit audit](results.json)

## Reconstructed pools

Three reproducible passes on the same pinned 5,195-point Qdrant collection recorded each method's ordered top ten, scores, source, and MiniLM content tokens. The seed was 20261202. Query and method order varied between passes. All passes reproduced the same ordered IDs. The saved rankings use unfiltered Qdrant cosine and native MMR (20 candidates, 0.5 diversity), in-memory Okapi BM25, and separate ASVS-only and Cheat-Sheets-only cosine runs. BM25 uses casefolded Unicode word tokens, k1=1.5, b=0.75, an epsilon floor of 0.25 times mean IDF for negative weights, and ascending UUID tie-breaking. The reported BM25 analyzer, precise parameters, and tie-breaking are unknown. Retrieval time includes a fresh query embedding for dense runs and excludes warmup, index building, judgment, and token counting.

Exact source-span hits provided an additional inspection pool and were never scored as a retriever. The primary rerun union of dense, MMR, BM25, and source anchors had 18–25 candidates per question. The report claimed 17–23. Adding source-restricted runs, fixture items, and original labels produced 283 query–candidate pairs over 264 stored chunks. The export supplied 58 judgments and left 225 pairs without one. The corrected record has 50 relevant pairs, 10 explicitly irrelevant, and 223 unjudged. All 58 supplied candidate token counts matched local MiniLM counts. The provisional labels extend only to exact anchors reviewed for each claim or individually checked negatives.

All 41 exported similarity positions, all 30 exported MMR positions, and the one ASVS-filtered position matched. BM25 matched 21 of 32 positions. On P10 the source-restricted ASVS repeat again placed 9.1.2 eighth, while 9.2.4 stayed outside its top ten. These checks support partial agreement with the supplied ranking witnesses. They cannot recover unexported rankings.

[Rankings, scores, timing, and settings](pools.json) · [Pool judgments](judgments.json)

## Live runner check

The standard retrieval-only runner used an explicit both-sources filter and requested five results. Its ordered IDs matched the saved top-five prefixes for all ten MMR queries and nine of ten similarity queries. P09 swapped the two copies of the same Appendix C passage at ranks two and three. Both had cosine score `0.52990067` and identical text hashes. A separate test held the query vector fixed and repeated each combination of depth five or ten and no source filter or the both-sources filter three times. The order changed with depth and was stable across filters at each depth. All metric values matched for all 20 live runs. [Live rankings and tie tests](live-verification.json)

The complete suite passed 188 tests, including the five pilot fixture regressions. Ruff lint and formatting passed. The Qdrant fingerprints for point IDs, payloads, vectors, collection configuration, and payload schema matched the prior baseline for all 5,195 points. The Redis fingerprint, including the five plan values and their expiry timestamps, also matched.

## Canonical results at five

The existing scorer uses mapped relevant positions for precision, first completed groups for MRR, and first-completion gains by group role for NDCG. The supplied report instead used a grade ≥2 threshold for precision and MRR, and linear graded chunks with an ideal from the judged pool for NDCG. The canonical conditional score only includes required groups with a content-complete alternative and a declared condition. The report used all named mandatory conditions. Wrong-branch P02 results are flagged separately. Shortfall is visible in recall and aspects even when conditional completeness is 1.0 on its eligible subset. Redundancy also uses the canonical count of positions adding no new mapped span toward an unfinished group.

At five positions the canonical figures and reported figures are both retained below. Comparison of ranking metrics needs the different definitions and missing pool judgments in view. Canonical dense SIM and MMR reproduce supplied mean recall, aspect coverage, and token load. Canonical BM25 differs in ranking, so its scores and token load differ as well. None of these observations establishes performance on human-adjudicated judgments.

Canonical / supplied.

| Method | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIM | 0.7950 / 0.7950 | 0.5200 / 0.3800 | 0.6764 / 0.6831 | 0.9000 / 0.7667 | 0.7333 / 0.7333 | 1.0000 / 0.7407 | 0.1000 / 0.1500 | 864.9 / 864.9 |
| MMR | 0.5200 / 0.5200 | 0.2800 / 0.2000 | 0.4834 / 0.4322 | 0.8833 / 0.6750 | 0.4667 / 0.4667 | 1.0000 / 0.4556 | 0.0000 / 0.0000 | 859.7 / 859.7 |
| BM25 | 0.7100 / 0.7433 | 0.5000 / 0.3800 | 0.6257 / 0.6969 | 0.9000 / 0.9000 | 0.6667 / 0.7167 | 1.0000 / 0.8111 | 0.1574 / 0.1783 | 845.5 / 857.4 |

| Method | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Conditional n | Mean ms | Median ms | p95 ms | SD ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIM | 0.7950 | 0.5200 | 0.6764 | 0.9000 | 0.7333 | 1.0000 | 0.1000 | 864.9 | 0.6600 | 7 | 12.79 | 12.77 | 16.12 | 2.37 |
| MMR | 0.5200 | 0.2800 | 0.4834 | 0.8833 | 0.4667 | 1.0000 | 0.0000 | 859.7 | 0.3200 | 6 | 13.47 | 12.93 | 17.42 | 2.68 |
| BM25 | 0.7100 | 0.5000 | 0.6257 | 0.9000 | 0.6667 | 1.0000 | 0.1574 | 845.5 | 0.5400 | 9 | 23.50 | 24.23 | 30.07 | 5.18 |
| ASVS SIM | 0.4917 | 0.2800 | 0.4535 | 0.7000 | 0.4833 | 1.0000 | 0.0417 | 893.2 | 0.3400 | 4 | 13.22 | 12.20 | 16.48 | 4.85 |
| Cheat Sheets SIM | 0.3700 | 0.3600 | 0.3937 | 0.7333 | 0.3000 | 1.0000 | 0.0625 | 756 | 0.4400 | 5 | 12.72 | 12.61 | 16.27 | 2.01 |

Latency is measured at retrieval depth ten while quality is scored on the top-five prefix. Conditional coverage displays the number of questions with an applicable denominator. A dash marks an undefined metric. Percentiles use inclusive interpolation and SD is the sample standard deviation over 30 observations per system.

## Five supplied fixtures

All five abbreviated lists resolved uniquely to full stored UUIDs. They ran through the existing scorer. A separate whole-clause set calculation independently reproduced the canonical metric vectors and records the group completions after each rank. Independent linear discounting also reproduced the report's NDCGs from its stated gain vectors to four decimal places. Each reported fixture token total matched.

| Fixture | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| REG-01 | 1.0000 | 0.4000 | 0.7872 | 1.0000 | 1.0000 | — | 0.5000 | 965 | 0.4000 |
| REG-02 | 0.7500 | 0.8000 | 0.7537 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 616 | 1.0000 |
| REG-03 | 1.0000 | 1.0000 | 0.8588 | 1.0000 | 1.0000 | 1.0000 | 0.4000 | 1186 | 1.0000 |
| REG-04 | 0.0000 | 0.6000 | 0.3265 | 0.5000 | 0.0000 | — | 0.3333 | 982 | 0.8000 |
| REG-05 | 0.6000 | 1.0000 | 0.8416 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 993 | 1.0000 |

REG-01 credits the duplicate glossary row once. Three remaining slots have no judgment. REG-02 misses the filename-decoding group. The canonical conditional score is calculated only on the three other content-complete required groups, whereas the report counts four of five condition checks. REG-03 credits the duplicate Appendix C row once and the summary contributes no extra recall. Its standalone KDF and five-setting evidence still complete their own groups. REG-04 preserves the opposing CORS branch and leaves one unverified rank unjudged. Supporting CORS context qualifies for canonical precision and MRR. No content-complete required group makes the canonical conditional metric applicable. REG-05 covers three required groups, but neither of its two multi-group aspects. The REST passage corroborates separate JWT concerns and cannot supply the distinct-secret rule or ASVS algorithm control by itself.

[Fixture source](supplied/regression-fixtures.md) · [Complete fixture inputs and score witnesses](results.json) · [Regression tests](../../tests/test_pilot_evaluation.py)

## Per-query results

Every method below uses the same validated model-derived judgments. The full JSON adds rank labels, completed groups and clauses, wrong-branch flags, all per-query latency statistics, and aggregate denominators.

### SIM

| Question | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Unjudged | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 1.0000 | 0.8000 | 0.8176 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 899 | 1.0000 | 0 | 10.51 |
| P02 | 1.0000 | 0.6000 | 0.9422 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 962 | 0.8000 | 1 | 11.04 |
| P03 | 1.0000 | 0.6000 | 0.5829 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 966 | 0.8000 | 1 | 13.75 |
| P04 | 1.0000 | 0.4000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1085 | 0.6000 | 2 | 14.32 |
| P05 | 0.6667 | 0.4000 | 0.7044 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 813 | 0.4000 | 3 | 14.05 |
| P06 | 0.7500 | 0.8000 | 0.7877 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 646 | 0.8000 | 1 | 14.01 |
| P07 | 1.0000 | 0.4000 | 0.6064 | 0.5000 | 1.0000 | — | 0.0000 | 628 | 0.8000 | 1 | 9.06 |
| P08 | 1.0000 | 0.4000 | 0.6735 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 638 | 0.4000 | 3 | 12.64 |
| P09 | 0.3333 | 0.4000 | 0.2543 | 0.5000 | 0.0000 | — | 0.5000 | 1040 | 0.6000 | 2 | 14.47 |
| P10 | 0.2000 | 0.4000 | 0.3954 | 1.0000 | 0.0000 | — | 0.0000 | 972 | 0.4000 | 3 | 14.00 |

### MMR

| Question | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Unjudged | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 0.0000 | 0.2000 | 0.2567 | 1.0000 | 0.0000 | — | 0.0000 | 841 | 0.2000 | 4 | 11.50 |
| P02 | 1.0000 | 0.4000 | 0.7979 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 919 | 0.4000 | 3 | 12.05 |
| P03 | 0.0000 | 0.2000 | 0.1727 | 1.0000 | 0.0000 | — | 0.0000 | 1026 | 0.2000 | 4 | 15.33 |
| P04 | 0.5000 | 0.2000 | 0.6131 | 1.0000 | 0.5000 | 1.0000 | 0.0000 | 989 | 0.2000 | 4 | 16.91 |
| P05 | 0.3333 | 0.2000 | 0.4319 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 785 | 0.2000 | 4 | 13.46 |
| P06 | 0.5000 | 0.4000 | 0.5856 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 638 | 0.4000 | 3 | 14.04 |
| P07 | 1.0000 | 0.4000 | 0.5077 | 0.3333 | 1.0000 | — | 0.0000 | 725 | 0.6000 | 2 | 10.18 |
| P08 | 1.0000 | 0.2000 | 0.6735 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 894 | 0.2000 | 4 | 12.47 |
| P09 | 0.6667 | 0.4000 | 0.4558 | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 895 | 0.6000 | 2 | 14.74 |
| P10 | 0.2000 | 0.2000 | 0.3392 | 1.0000 | 0.0000 | — | 0.0000 | 885 | 0.2000 | 4 | 13.98 |

### BM25

| Question | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Unjudged | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 1.0000 | 0.6000 | 0.8894 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 830 | 0.6000 | 2 | 19.52 |
| P02 | 1.0000 | 0.4000 | 0.8179 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 872 | 0.6000 | 2 | 20.54 |
| P03 | 0.6667 | 0.2000 | 0.4030 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 778 | 0.2000 | 4 | 26.84 |
| P04 | 1.0000 | 0.4000 | 0.6131 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 987 | 0.4000 | 3 | 24.90 |
| P05 | 0.6667 | 0.6000 | 0.7760 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 963 | 0.6000 | 2 | 28.88 |
| P06 | 0.5000 | 0.8000 | 0.5856 | 1.0000 | 0.3333 | 1.0000 | 0.2500 | 862 | 0.8000 | 1 | 26.26 |
| P07 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 537 | 0.2000 | 4 | 12.47 |
| P08 | 1.0000 | 0.6000 | 0.6735 | 1.0000 | 1.0000 | 1.0000 | 0.6667 | 612 | 0.6000 | 2 | 22.60 |
| P09 | 0.6667 | 0.4000 | 0.6573 | 1.0000 | 0.5000 | 1.0000 | 0.0000 | 1025 | 0.4000 | 3 | 27.46 |
| P10 | 0.6000 | 1.0000 | 0.8416 | 1.0000 | 0.5000 | 1.0000 | 0.0000 | 989 | 1.0000 | 0 | 25.49 |

### ASVS SIM

| Question | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Unjudged | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 1.0000 | 0.4000 | 0.6347 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 819 | 0.4000 | 3 | 11.36 |
| P02 | 1.0000 | 0.4000 | 0.8179 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 920 | 0.6000 | 2 | 10.88 |
| P03 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 1162 | 0.2000 | 4 | 14.29 |
| P04 | 1.0000 | 0.4000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1085 | 0.6000 | 2 | 21.49 |
| P05 | 0.0000 | 0.2000 | 0.1168 | 0.5000 | 0.0000 | — | 0.0000 | 756 | 0.2000 | 4 | 13.68 |
| P06 | 0.2500 | 0.2000 | 0.3904 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 664 | 0.2000 | 4 | 13.94 |
| P07 | 1.0000 | 0.4000 | 0.8340 | 1.0000 | 1.0000 | — | 0.0000 | 679 | 0.4000 | 3 | 9.07 |
| P08 | 0.0000 | 0.2000 | 0.1821 | 0.5000 | 0.0000 | — | 0.0000 | 693 | 0.2000 | 4 | 10.93 |
| P09 | 0.6667 | 0.6000 | 0.5589 | 1.0000 | 0.5000 | — | 0.3333 | 1173 | 0.6000 | 2 | 13.43 |
| P10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 981 | 0.0000 | 5 | 13.08 |

### Cheat Sheets SIM

| Question | Recall | Precision | NDCG | MRR | Aspect | Conditional | Redundancy | Tokens | Judged | Unjudged | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 0.0000 | 0.4000 | 0.3851 | 1.0000 | 0.0000 | — | 0.0000 | 657 | 0.6000 | 2 | 11.25 |
| P02 | 0.0000 | 0.2000 | 0.2887 | 1.0000 | 0.0000 | — | 0.0000 | 864 | 0.2000 | 4 | 11.57 |
| P03 | 1.0000 | 0.6000 | 0.6285 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 806 | 0.6000 | 2 | 14.14 |
| P04 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 773 | 0.0000 | 5 | 14.48 |
| P05 | 0.6667 | 0.4000 | 0.7044 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 805 | 0.4000 | 3 | 13.16 |
| P06 | 0.5000 | 0.8000 | 0.5856 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 394 | 0.8000 | 1 | 14.53 |
| P07 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | — | 708 | 0.4000 | 3 | 9.69 |
| P08 | 1.0000 | 0.4000 | 0.6735 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 753 | 0.4000 | 3 | 11.61 |
| P09 | 0.3333 | 0.4000 | 0.2759 | 0.3333 | 0.0000 | 1.0000 | 0.0000 | 828 | 0.6000 | 2 | 13.10 |
| P10 | 0.2000 | 0.4000 | 0.3954 | 1.0000 | 0.0000 | — | 0.0000 | 972 | 0.4000 | 3 | 13.68 |

## Reproduce

Run with the pinned local corpus checkouts, the existing Qdrant collection, and the cached local MiniLM model. Choose fresh output paths. The temporary payload export supplies local verification and is excluded from the repository.

```bash
python -m eval.pilot_v2_1.pool --output tmp/pilot-pools.json --payload-output tmp/pilot-payloads.json
python -m eval.pilot_v2_1.validate --pools tmp/pilot-pools.json --payloads tmp/pilot-payloads.json --output tmp
```

The annotation and rank files are separate. This pilot has its own split. No development or holdout labels were built. Further judgments are needed for the 223 unjudged pairs and for the semantic equivalence decisions. The pool and scoring scripts make no external model calls.

[Candidate collection](pool.py) · [Validation and scoring](validate.py) · [Annotation guidelines](../annotation-guidelines.md)
