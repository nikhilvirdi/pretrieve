# Initial development and holdout datasets

Both packages are **model-annotated and provisionally validated**. They contain two questions per intent across policy, deadline, how-to, definition, and comparison. Human adjudication is pending. There is no inter-annotator agreement measurement.

| Split | Questions | Judged pairs | Relevant | Irrelevant | Unjudged | Required groups | Required conditions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 10 | 267 | 74 | 193 | 0 | 41 | 11 |
| Holdout | 10 | 274 | 58 | 216 | 0 | 39 | 17 |

[Development manifest](packages/dev/manifest.json) · [Development verification](packages/dev/verification.json) · [Holdout manifest](packages/holdout/manifest.json) · [Holdout verification](packages/holdout/verification.json)

## Recovered artifacts

The dataset construction artifacts were in Antigravity session `152a533f-2b5d-49bb-a503-4de2de291b4c` under `scratch/`. The corpus inventory and draft scripts were present. `work_dev_v3` and `work_holdout_v3` each held `specs.json`, `pool_req.json`, and `pool.json`, for 17 development and 16 holdout drafts. The adjacent workload included `pooled_chunks_v3.json`, `draft_queries_v3.py`, and `analyze_v3_conflicts.py`. The later `v4_holdout_howto_dump.txt` was a source excerpt. There was no completed V4 pool, full annotation set, or validated package.

The checks compared the complete V3 pool requests with their original drafts, confirmed the stored corpus snapshot and settings, and verified all 697 saved chunk texts and hashes against pinned Git blobs and Qdrant. All original ranking token counts matched the locally cached MiniLM tokenizer. The packaged rankings are unchanged subsets of the originals. Every split records the hashes of its three original V3 inputs.

## Annotation and isolation

Reference answers and exact clause anchors were checked locally against the pinned sources. Candidate labels were assigned from text and source in a deterministic hash order, with retrieval method, original rank, and score withheld. Every reviewed pair has an explicit decision and explanation. The packager then checked those decisions against the source spans and chunk mappings. It found no unresolved mapping reviews or unjudged candidates in either package. This procedure cannot establish human agreement or coverage beyond the pooled rankings.

The original isolation script compared all retrieved sections and would reject pairs that merely shared irrelevant retrieval results. The corrected packager checks positive evidence, including supporting and optional groups. All 100 selected cross-split pairs passed. Eight candidate IDs appeared in both pools, and zero were positive on both sides. The maximum lexical Jaccard similarity was 0.18. Declared topics, query families, positive evidence and source sections were also reviewed for semantic overlap. The result applies to these packages.

Three required claims needed extra exact indexed witnesses. Two witnesses are in development and one in holdout. Their spans and checksums are mapped without adding those points to any saved ranking. The verification files record what was incomplete in the candidate pool and the compiler checks that all required clause spans are complete with the additional witnesses.

## Reproduce and verify

Recompile from the recovered V3 scratch folder using fresh work and output paths. The compiler reads pinned Git blobs and saved pools. It does not call a provider or rerun retrieval.

```powershell
python -m eval.datasets.initial.build --scratch <recovered-scratch-directory> --work tmp/initial-work --output tmp/initial-packages
```

Each package includes its own dataset, mappings, pool, judgment ledger, evaluation config, verification report, and manifest. The holdout config uses split `test`. Keep its judgments and scores outside parameter selection. No holdout ranking metrics were computed. The package tests exercise individual candidate-label consistency without comparing retrieval runs.

## Remaining review and expansion

- Development has **40** questions left to reach 50. Seven are saved V3 drafts and 33 still need drafting if those seven qualify.
- Holdout has **50** questions left to reach the provisional 60. Six are saved V3 drafts and 44 still need drafting if those six qualify.
- Remaining drafts need scope review, rank-blind judgments, source mapping, and the same cross-split validation. The per-split verification files list exactly which drafts were deferred.
- Independent human reviewers should check relevance, applicability, and equivalence before treating these labels as definitive. Item-specific review notes are kept with their respective split.

[Builder](build.py) · [Annotation contract](../../annotation-guidelines.md)
