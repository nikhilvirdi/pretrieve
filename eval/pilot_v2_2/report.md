# Reviewed evidence pilot v2.2

The pilot remains **model-annotated and provisionally validated**. All 283 query–candidate pairs are judged across 264 unique chunks. The review records 56 relevant pairs and 227 irrelevant pairs. It resolved the 223 previously unjudged pairs and changed three previously relevant calls to irrelevant. The 57 of 60 prior judgments that agreed and the 55 of 58 supplied judgments that agreed are model-to-model comparisons. Neither establishes human agreement.

The six supplied files are byte-preserved in [supplied](supplied/). The compact export reconstructs the reviewed evidence units, groups, and labels from v2.1. The validator checks the compact and full exports against the audit log, prior labels, pinned Git blobs, and mapped fragments. A read-only Qdrant check matched all chunk IDs, revisions, document paths, text hashes, and 283 candidate token counts. The integrated labels contain 117 clauses. The original v2.1 dataset, rankings, and saved scores retain their historical meanings. [Original pilot](../pilot_v2_1/report.md) · [Export audit log](supplied/judgments_audit_log.json) · [Integrated judgments](judgments.json)

## Decisions on disputed evidence

- **P01 and P07.** The Cheat Sheet's high-risk SMS guidance supports P01 without supplying ASVS 6.6.1 applicability. Carrier mitigation alone lacks a substantive answer, and the generic ASVS architecture chapter does not answer P07's glossary query.
- **P02.** ASVS 3.5.2 describes the opposite preflight branch. It remains an explicit negative with a wrong-branch flag. The origin and anti-forgery checks are required content. The non-reliance premise is the single scored condition.
- **P03, P04, P05, and P06.** Drift handling, replay mechanics, residual risk, revocation, verifier handling, and upload-signal limitations are ordinary required content. The condition ledger instead records scopes such as the OAuth levels and second valid use, read-only exposure, and which uploads fall under each ASVS level.
- **P08.** SQL value scope can come from a verified equivalent witness. Structural SQL input and interpreter fallback address different claims. General safer-API guidance is supporting. Escaping when an interpreter lacks a parameterized API is optional context and grants no credit against the SQL recommendation.
- **P09.** The ASVS Appendix C floor and the Cheat Sheet's configurations stay attributed to their respective authorities. Their values for higher iteration counts differ. The two Argon2i exclusions remain required sub-answers.
- **P10.** A JWT MAC checklist remains supporting. It cannot replace the per-audience rule and key-publication trade-off. Verifier-side audience checks do not replace ASVS 9.2.4's issuer requirement. The three conditions are mixed key types, reused private keys across audiences, and dynamically provisioned audiences. The pinned JWT passage supports the post-quantum implication for traditional signatures. This pilot has no separately graded claim about MAC post-quantum strength.

## Metric and replay

The primary metric divides the count of covered required conditions by the fixed applicable condition inventory. An equivalent witness counts once, and a condition-only passage cannot complete an answer group. A missing applicable condition scores zero. A query with no applicable conditions has a null score. The seven applicable pilot queries have 17 conditions in total at either cutoff. The conditioned diagnostic uses the subset of required groups with retrieved primary content from a conditional alternative. Only conditions from a matching alternative can complete that group.

The archived baseline and reviewed results replay exactly under their original evaluator, including five fixtures and 100 query/method/cutoff cases per annotation version. The table below uses the corrected definitions and labels on the same frozen rankings. Only NDCG among the unchanged metric definitions moved relative to the reviewed export. Splitting P08's grouped guidance changed its grade or ideal ranking. The stored timing belongs to the original depth-ten pool retrieval. K=5 is a prefix, so it has no independent latency measurement. [Raw audited results](supplied/audit_results.json) · [Corrected per-query and aggregate results](results.json) · [Historical timings](../pilot_v2_1/pools.json)

| K | Method | Recall | Precision | NDCG | MRR | Aspect | Required conditions | Conditioned | Redundancy | Mean tokens | Judged |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Dense similarity | 0.7950 | 0.5200 | 0.6671 | 0.8833 | 0.7333 | 0.8571 (14/17) | 7/7 | 0.0833 | 864.9 | 100% |
| 5 | Native MMR | 0.5200 | 0.2800 | 0.4716 | 0.8750 | 0.4667 | 0.6429 (8/17) | 5/5 | 0.0000 | 859.7 | 100% |
| 5 | BM25 | 0.7100 | 0.5200 | 0.6411 | 0.9000 | 0.6667 | 0.8571 (14/17) | 7/7 | 0.1278 | 845.5 | 100% |
| 5 | ASVS-only similarity | 0.4917 | 0.3200 | 0.4903 | 0.8000 | 0.4833 | 0.5714 (12/17) | 5/5 | 0.0370 | 893.2 | 100% |
| 5 | Cheat Sheets-only similarity | 0.3700 | 0.3600 | 0.3768 | 0.7333 | 0.3000 | 0.2857 (2/17) | 2/2 | 0.0625 | 756.0 | 100% |
| 10 | Dense similarity | 0.8617 | 0.3600 | 0.7089 | 0.8833 | 0.8333 | 0.8571 (14/17) | 7/7 | 0.0600 | 1662.4 | 100% |
| 10 | Native MMR | 0.7283 | 0.2800 | 0.5716 | 0.8750 | 0.6833 | 0.7143 (10/17) | 6/6 | 0.0250 | 1581.6 | 100% |
| 10 | BM25 | 0.7683 | 0.3600 | 0.6825 | 0.9000 | 0.7333 | 0.8571 (14/17) | 7/7 | 0.1500 | 1692.8 | 100% |
| 10 | ASVS-only similarity | 0.5117 | 0.1800 | 0.4980 | 0.8100 | 0.4833 | 0.6190 (13/17) | 6/6 | 0.0333 | 1785.8 | 100% |
| 10 | Cheat Sheets-only similarity | 0.3700 | 0.2400 | 0.3833 | 0.7333 | 0.3000 | 0.2857 (2/17) | 2/2 | 0.0625 | 1513.5 | 100% |

Each required-condition column cell gives the macro value and the covered count out of 17. Each conditioned cell gives the complete conditional group count out of the eligible group count, pooled across questions. All runs had full judgment coverage within these saved rankings.

## Regression fixtures

| Fixture | Query | Evidence recall | Required conditions | Conditioned diagnostic | Tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| REG-01 | P07 | 1.00 | — (0/0) | — (0/0) | 965 |
| REG-02 | P06 | 0.75 | 3/3 | 1/1 | 616 |
| REG-03 | P09 | 1.00 | — (0/0) | — (0/0) | 1,186 |
| REG-04 | P02 | 0.00 | 0/1 | — (0/0) | 982 |
| REG-05 | P10 | 0.60 | 1/3 | 1/1 | 993 |

REG-04 includes the wrong CORS branch and misses the single applicable premise. REG-05 retrieves the mixed-key-type guard. The issuer-side audience applicability guards are absent. REG-03 covers the Argon2i exclusions as required content, so it has no condition denominator.

## Reproduce

```bash
python -m eval.pilot_v2_2.validate --output tmp/pilot-v2-2-replay
```

The replay needs the pinned corpus Git blobs. It uses saved ranks and tokens, with no provider or index calls. Full judgment coverage applies to this frozen candidate pool. A new search can surface unjudged chunks, and the model review remains provisional.

[Integrated dataset](dataset.json) · [Chunk mappings](mappings.json) · [Annotation and split contract](../annotation-guidelines.md)
