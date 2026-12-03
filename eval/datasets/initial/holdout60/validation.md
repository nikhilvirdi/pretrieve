# Expanded holdout validation

The package in `package/` contains 60 questions, with 12 per intent. It preserves the earlier 30 questions, evidence units, ranking entries, and review histories from `../expanded/holdout/`. That earlier release stays available with its original provenance. Development remains at 30 questions.

The new batch has 13 questions that name an exact ASVS requirement, 15 with mandatory applicability conditions, and 21 with multiple required aspects. Four require both corpus sources. The remaining questions include descriptive prompts that use different wording from their evidence. Repeated or equivalent evidence is grouped at the clause level. For example, the DNS retirement checklist and procedural passage express the same minimum wait. The procedural passage also supplies an illustrative range.

## Source and judgment checks

The frozen collection supplied five depth-10 lists per question: dense, native MMR, local BM25, ASVS-only dense, and Cheat Sheets-only dense. Existing pool settings and the cached MiniLM model were used. The capture verified the collection fingerprint before and after retrieval, plus candidate IDs, payload text, source revisions and token counts. Repeated identical Markdown was resolved back to the indexed occurrence by reconstructing its ingestion UUID from the pinned source.

| Scope | Questions | Ordered occurrences | Judged pairs | Relevant | Irrelevant | Unjudged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Preserved | 30 | 1,500 | 830 | 119 | 711 | 0 |
| New | 30 | 1,500 | 858 | 72 | 786 | 0 |
| Combined | 60 | 3,000 | 1,688 | 191 | 1,497 | 0 |

The model reviewed source and section excerpts in deterministic hash order. Method, rank and score were hidden. Close candidates were examined as full passages. The review ledger records explicit decisions and gives separate reasons for selected boundary cases, including wrong protocol branches. The packager verifies exact source slices, full SHA-256 hashes, ASVS identifiers and levels, authority, equivalent alternatives, mandatory conditions, and all 1,030 mapped chunks against 248 evidence units. All required clauses have indexed witnesses. Three new questions had at least one required clause outside the combined pool (H38, H50 and H59). The witnesses remain part of the mappings and were kept out of the ranked lists. No holdout retrieval performance scores were computed.

## Isolation

| Comparison set | Pairs checked for the additions | Conflicts in additions |
| --- | ---: | ---: |
| Development | 900 | 0 |
| Historical benchmark | 750 | 0 |
| Original anchored pilot | 300 | 0 |
| Reviewed pilot | 300 | 0 |

The checker compared topics, exact and lexical near-duplicates, positive source sections and exact evidence. Historical checks used the declared sections and requirements and verified source spans for 34 legacy positive chunks. The maximum lexical Jaccard against the reference questions was 0.303. Cached MiniLM question-to-question cosine suggested potentially close claims for model review. The highest similarities were 0.629 for development, 0.644 for historical, and 0.572 for the pilot. The higher-similarity pairs had distinct expected claims. This comparison only used question text. It did not score retrieved results or select retrieval settings.

One draft was replaced before packaging because a useful candidate came from a source section already used as positive development evidence. The isolated manual-review shortlist records the decision. The benchmark audit also found three *inherited* overlapping pairs. H25 shares a positive source passage with historical howto-05. H30 shares a requirement and section with policy-01 and shares a section with deadline-04. They remain in the preserved 30. Any retrospective comparison against that benchmark needs to account for those pairs.

## Reproduce the package

From the repository root, choose fresh working and output paths. Offline reproduction uses the checked-in capture, design and review records, the pinned local Git corpus, and the original release.

```powershell
.\.venv\Scripts\python.exe -B -m eval.datasets.initial.holdout60.build package --work tmp/holdout60-audit-work --output tmp/holdout60-audit-package
```

Both offline builds produced the same seven files byte-for-byte. The manifest fingerprints the data, mappings, pool, ledger, config and verification report. The verification report also records the raw hashes of the capture inputs and the earlier release. Live recapture, if needed, uses `eval.datasets.initial.holdout60.capture` with a fresh output directory and the pinned index.

## Human adjudication

The labels are **model-generated and provisionally validated**. No independent human labels or agreement measure are available. Review H33's cookie-prefix corroboration where guidance differs by context, H38's distinction between an exact ASVS row and corroboration, H40's equivalence boundary for the illustrative TTL range, H41's normal-success versus duplicate/rejected acknowledgment, and H51's inventory-attestation versus provenance scope. Confirm the semantic isolation shortlist independently, and decide how inherited historical overlap will affect any later comparison. Pool judgments do not establish exhaustive relevance across the full collection.
