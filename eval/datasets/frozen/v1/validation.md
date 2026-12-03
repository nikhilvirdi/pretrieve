# Frozen evaluation datasets v1

The two packages under `packages/` contain 50 development questions and 60 holdout questions. Development has ten questions per intent and holdout has twelve. The release carries forward all 30 development questions and 58 of the 60 prior holdout questions with their original evidence, ordered rankings and judgment histories. The prior releases remain available at `../../initial/expanded/dev/` and `../../initial/holdout60/package/`.

The 20 development additions include six exact ASVS identifiers, six questions with mandatory applicability conditions, 13 with multiple required aspects and two requiring both corpus sources. The rest include descriptive prompts that use different wording from the evidence. Required, supporting and alternate spans have explicit roles. For example, the timing of email verification is supported by two independently sufficient activation passages. Sources from another authority can corroborate a named requirement without replacing it.

## Historical overlap decisions

| Prior holdout | Historical item | Finding | Release decision |
| --- | --- | --- | --- |
| H25 | howto-05 | Signature verification and signing-secret rollover ask for different actions, but a corroborating holdout clause overlaps a positive historical chunk from the signature-verification section. | Retired for evidence leakage. H63 replaces it in the how-to intent. |
| H30 | policy-01 | Both require the exact ASVS 6.2.5 password-composition rule. This is a shared claim as well as shared evidence. | Retired for topic and evidence leakage. H64 replaces it in the comparison intent. |
| H30 | deadline-04 | Both use V6.2, but ASVS 6.2.10 covers rotation and the holdout's separate rule covers breach checking. Their required spans and claims differ. | Recorded as section-level overlap. H30 is already retired for the policy-01 conflict. |

## Isolation

| Comparison | Pairs checked | Findings |
| --- | ---: | --- |
| Development and holdout | 3,000 | 0 conflicts |
| Holdout and historical | 1,500 | 0 conflicts |
| Holdout and pilots | 600 per pilot version | 0 conflicts |
| Development and historical | 1,250 | 15 inherited flags, 0 among additions |
| Development and pilots | 500 per pilot version | 4 inherited flags per version, 0 among additions |

Development's historical flags come from three retained glossary questions and five historical questions citing the same appendix heading. Three of those pairs also overlap at the boundaries of legacy positive chunks. The requested definitions are distinct. This physical reuse still matters if historical results are treated as independent of development. The pilots' flags reflect the same broad glossary heading plus an injection-prevention section shared by different claims about OS commands and SQL escaping. The prior development records were retained as requested. The verification reports record these flags explicitly.

The automated checks use topic and family identifiers, lexical similarity, source sections, source intervals, hashes and ASVS identifiers. The historical comparator also checks the verified positive chunk spans and declared relevant sections. A cached MiniLM question-to-question shortlist supplemented the lexical screen. The closest pairs were reviewed by expected claim. This part remains model validation and needs independent human confirmation.

## Candidate coverage and provenance

| Split | Questions | Ordered candidate occurrences | Judged pairs | Relevant | Irrelevant | Unjudged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 50 | 2,500 | 1,406 | 162 | 1,244 | 0 |
| Holdout | 60 | 3,000 | 1,690 | 190 | 1,500 | 0 |

The 22 new questions use the existing five depth-10 retrieval lists and cached local embedder. Candidate review hid methods, scores and ranks and used deterministic hash order. The review used source and section excerpts for screening, with full passages checked for close cases. Each label has a recorded scope or evidence rationale. The packager verifies exact normalized source spans, full SHA-256 hashes, ASVS row identifiers and levels, declared authorities, alternatives and condition mappings. Every required clause has an indexed witness. Six development questions and 11 holdout questions each have at least one required clause outside the candidate union. These counts include missing witnesses for one alternative when another alternative may be present. Holdout rankings served annotation only.

The datasets are **model-annotated and provisionally validated**. Independent human adjudication remains open for close supporting evidence, equivalence after passage splitting, candidate coverage outside the judged pool, and semantic isolation. Examples include D32's framework-level redirect guidance versus the named ASVS obligations, D43's generic sender-constraining references versus the precise DPoP binding, the partial precedent for H63, and environmental assumptions in H64's hardware guidance. Judgment counts describe the pooled annotations and provide no estimate of exhaustive relevance in the collection.

## Offline rebuild

Use the checked-in inputs, earlier release packages and pinned local corpus. Choose fresh work and output paths.

```powershell
.\.venv\Scripts\python.exe -B -m eval.datasets.freeze --work tmp/frozen-v1-audit-work --output tmp/frozen-v1-audit
```

Each split has a manifest with artifact fingerprints and a verification report with raw hashes of the parent release and exact inputs. Two builds matched across all 14 files byte-for-byte. The earlier packages and four historical ablation payloads also passed fingerprint checks. All 235 tests passed, along with Ruff lint and formatting. The saved fingerprints matched all 5,195 Qdrant points and five Redis plans. The read-only `python -m eval.datasets.freeze_capture` command can regenerate the new-question pools against the same collection snapshot.
