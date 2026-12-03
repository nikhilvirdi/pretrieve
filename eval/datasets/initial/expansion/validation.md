# Expanded development and holdout datasets

The release is **model-annotated and provisionally validated**. The original 10-question packages and their annotations remain in `initial/packages/`. The new releases are independently fingerprinted under `initial/expanded/dev/` and `initial/expanded/holdout/`. The evidence schema calls the holdout split `test`. Holdout rankings were captured to build annotation pools. No holdout ranking metrics were computed or used for parameter selection.

## Draft lineage

Five development drafts (D01, D02, D05, D06, D14) and four holdout drafts (H01, H08, H15, H17) kept their wording and frozen V3 rankings. D09 and D12 were narrowed to their named defensive controls. H11 was revised to distinguish representative cryptoperiods from the scoped AES-GCM usage bound. The three revised questions have fresh pools. H02 remains outside the release. Its payments premise depends on legal applicability that the pinned corpus does not establish. The remaining 28 questions were authored for this release.

Each split has six questions for each intent (policy, deadline, how-to, definition and comparison). The prompts include named-document and exact row lookups, multi-aspect requests, explicit applicability branches, near-topic distractors and questions whose exact answers are weakly represented in the candidate pool. A topic can occur in several questions within its own split.

## Pool and judgment checks

| Check | Development | Holdout |
| --- | ---: | ---: |
| Questions | 30 | 30 |
| Ordered candidate occurrences | 1,500 | 1,500 |
| Distinct question–candidate pairs | 839 | 830 |
| Relevant / irrelevant | 116 / 723 | 119 / 711 |
| Unjudged / mapping-review flags | 0 / 0 | 0 / 0 |
| Verified source evidence units | 150 | 145 |
| Verified chunk mappings, including source witnesses | 623 | 601 |

Each question has five depth-10 rankings (dense, native MMR, local BM25, ASVS-only dense and Cheat Sheets-only dense). The pool contains the retrieval settings, original ordering, scores, token counts and a full collection fingerprint. MMR and BM25 settings were inherited. Live capture read the same collection snapshot before and after retrieval and checked the candidate token counts against the pinned local tokenizer.

The review view used stable hash order with the retrieval method, rank and score hidden. The model reviewed candidates by source and section using excerpts, with full passages consulted for close cases. The review files preserve the ordinal decisions and scope reasons. The compiler reconciles the accepted evidence with exact source anchors and uses those mappings to resolve duplicate and overlapping witnesses. All pairs have provisional judgments. Zero conflicts in the ledger count unresolved conflicting votes and do not measure agreement.

Required evidence follows the authority named in the question. Corroboration has its own group when it supplies a useful part of the answer from another authority. D09 and H29 include independently usable alternative passages for one required claim. Conditions mark when a requirement applies. Requested controls and comparisons are separate required aspects. The packager verifies the Git revisions, exact spans, hashes, ASVS identifiers and levels, clause membership and chunk fragments against the pinned corpus.

The 900 cross-split pairs passed the topic, family, lexical near-duplicate, positive evidence and positive source-section checks. The maximum word-set Jaccard was 0.259. The two splits share 119 candidate IDs, with zero positive in both. Model comparison of topic and required claims supplemented the lexical check. All required clauses have indexed witnesses. Some of those witnesses are outside the pooled candidate union. Validation reports retain those gaps even when another member of the same equivalence group has a pooled witness.

## Rebuild and audit

From the repository root, use the checked-in capture and two fresh output paths with the locally available pinned corpus:

```powershell
.\.venv\Scripts\python.exe -B -m eval.datasets.initial.expansion.package package --work tmp/expansion-audit-work --output tmp/expansion-audit-output
```

This rebuild requires no services. It verifies source blobs and compares both splits before writing separate packages. The original package files, capture inputs, design selectors and review ledgers are fingerprinted through the verification and manifest files. Fresh pool capture is separate. `capture.py` reads the original Antigravity V3 exports, local model and Qdrant collection. Its frozen output is included here so release reconstruction does not depend on that scratch directory.

## Human adjudication

The model labels are a single-review record. Human review remains open for partial corroboration and scope edges, particularly D02 production versus internal GraphQL introspection, D09 the separation-only Java alternative, D25 glossary wording versus practical validation guidance, H11 representative key lifetimes, H15 issuer trade-offs versus rotation guidance, and H29 the amount of context needed to treat the alternative STRIDE passages as complete. H02 needs separate subject-matter review before admission. A human audit should also confirm semantic isolation and provenance wording independently. Candidate pools cannot establish exhaustive relevance across the collection.
