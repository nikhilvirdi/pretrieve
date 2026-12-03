## Evidence annotation guidelines

### Review status

Record who or what produced the labels and who checked them. Use **model-annotated, provisionally validated** for model labels checked against the corpus by another model. Record human review or inter-annotator agreement only when separate human judgments and the agreement calculation are available.

Keep the supplied export, the corrected annotations, and the decision log distinct. A decision should identify the query, the changed label, the pinned source passage, and why the change was made. Leave unresolved or missing judgments unjudged.

### Anchor and review each claim

- Read the pinned source around the passage, including preceding applicability notes, table headings, verification levels, and exceptions. Check the reference answer against that source before inspecting the supplied relevance labels. Verify its conditions and partial or out-of-scope claims separately.
- Anchor every evidence unit and clause to its repository-relative document path and pinned Git revision. Use half-open Unicode code-point offsets into the UTF-8-decoded source after BOM removal and LF normalization. Hash the exact normalized slice as UTF-8 with SHA-256. Store ASVS requirement numbers and levels only when the unit contains the corresponding requirement row.
- Give each distinct claim its own stable clause ID. Reuse an ID only for the same anchored clause. Use distinct IDs for equivalent passages at different anchors and put them in separate alternatives of one group. Matching topic words, a shared document, and similar scores are insufficient evidence of equivalence.
- Build an alternative from all its necessary content and applicability clauses. Verify that it supports the same answer claim under the same conditions as the other alternatives in its group. Evidence that addresses only part of a claim belongs in a partial mapping, supporting group, or separate aspect, as appropriate.
- Use required groups for answer essentials, supporting groups for corroboration or explanation, and optional groups for useful extra context. List the groups needed for each aspect. Check group membership against the actual clause IDs, especially after splitting a reused ID or moving an evidence unit.

### Map retrieved chunks and record judgments

Verify a chunk's ID, source revision, path, exact text, and hash before assigning fragments. Map only the precise fragments reviewed against named clauses. Several mapped chunks can complete one clause, but a gap leaves it incomplete. Combining fragments from separate alternatives cannot substitute for completing one alternative. A chunk with a mapped clause fragment may be relevant even when it cannot complete the answer.

Mark a chunk irrelevant only when an explicit judgment covers it or explicitly irrelevant clause fragments cover its full mapped span. An omitted judgment, unrelated mapping, or partial negative mapping leaves the result unjudged. Preserve duplicates and unjudged results at their original ranks. The evaluator counts a completed group once, even if the ranking contains several complete alternatives.

### Required conditions and relevance roles

Declare `required_conditions` for every development and holdout query. Use an empty object when review finds no applicable conditions. Each key is a distinct mandatory scope, prerequisite, or exception. Its value lists exact clause IDs that independently express the same condition. Omit branches that do not apply to the question. If the question expressly compares branches, such as ASVS L1/L2 and L3, record the scopes it asks to distinguish. Every required alternative must cover the same condition obligations as its peers. Add an independent scope anchor when the pinned source puts a condition and the required action in one sentence.

Put requested controls, parameter limits, procedural steps, and residual limitations in ordinary required content. A clause can be an essential sub-answer without being an applicability condition. Give required groups explicit `authority_sources`. A different authority can corroborate an answer, but cannot substantiate a requirement attributed to a named source unless that alternative is authorized and equivalent. A source name in a question may refer to a particular document within the corpus. Check the actual path manually.

| Role or judgment | Decision |
| --- | --- |
| Required | The reference answer loses an essential claim without it. Full credit requires one complete, permitted alternative, including that alternative's scope. |
| Supporting | It adds substantive corroboration, rationale, or a meaningful part of an answer from another authority. It cannot replace required evidence unless it satisfies the same claim, scope, and authority. |
| Optional | It adds useful, distinct context whose omission leaves the requested answer and its rationale intact. General topical overlap is insufficient. |
| Irrelevant | Explicitly reviewed as providing no usable evidence for the requested answer. This includes pointer-only chunks and wrong branches that do not help answer the selected branch. |
| Unjudged | Missing or unresolved candidate judgment. Do not use as a synonym for irrelevant. Keep all ranked positions. |

If a passage contains a useful fragment and a conflicting claim, map only the valid fragment. Flag the conflict with its affected condition, branch, or source in the audit log. Evidence for the opposite branch cannot satisfy the requested condition. When authorities legitimately differ, represent each rule separately and retain the source attribution. Do not combine isolated parts of mutually exclusive alternatives to complete a group.

Report two completeness measures. **Required-condition coverage** divides the number of witnessed mandatory obligations by the fixed number annotated for that question. Several equivalent witnesses count once. A condition can be found alone, but it cannot complete an evidence group without the matching content. An applicable condition missed by retrieval scores zero. **Primary-evidence-conditioned completeness** divides the number of complete conditional required groups by the number whose conditional alternative content was retrieved. It is a secondary diagnostic. Report both counts and the macro mean with its query count. A zero denominator yields null. A retrieval failure is a separate outcome.

### Preserve retrieval pools and compare results

For each query and run, save the complete ordered list with chunk IDs, scores where available, source, token count, and judgment status. Record the collection fingerprint, corpus and model pins, runtime, warmup, repeat count, and seed. For dense and MMR searches, retain the source filters, depth, and MMR pool size and diversity. For BM25, retain the tokenizer, normalization, index scope, formula and parameters, and tie-breaking rule. Record source-restricted runs separately and identify the source used for each. A deduplicated pool with method and rank links can serve as a review inventory. Keep every original ranked list for scoring.

Reconcile each reported pool with its exported candidates. Report the total retrieved, distinct, judged relevant, judged irrelevant, and unjudged counts. Keep candidates missing from the supplied export unjudged until reviewed. Use the same rank cutoff, context token convention, and aggregation denominator to compare measurements. The current runner sums local MiniLM content tokens and keeps scores undefined when a metric has no applicable denominator. Report those denominators, judgment coverage, and retrieval latency alongside the relevance metrics.

Calculate regression expectations before running the scorer. Record which clauses complete at which ranks and which groups and aspects that satisfies. Compare the resulting scores to the fixture expectations and document disagreements with the metric definitions. Preserve both values when the supplied definition differs.

For a document-named question, keep evidence from other sources as corroboration unless the reference answer and the declared alternative allow it to carry the requirement. A pointer-only chunk does not provide a substantive clause. A different applicability branch can be correct in its own context and still be irrelevant to the selected branch. Record that distinction in the judgment reason and preserve any wrong-branch flag separately from the metric score.

[Evidence schema](evidence_schema.py) · [Source and mapping checks](evidence_mapping.py) · [Scoring](evidence_metrics.py) · [Runner](run_evidence.py)

### Build separate development and holdout packages

Use the source-anchored schema for evidence and mappings. Set the development split to `dev` and the holdout split to `test`. Give each item a stable family and an `attributes.topic` string or list. Use one consistent topic vocabulary across both splits. Keep annotations from the holdout package out of development reviews and parameter selection.

Each pool request takes a split, the Qdrant fingerprint, and a mapping from query IDs to questions. Obtain the fingerprint from `python -m eval.run_evidence fingerprint`. The local embedder must already be cached.

```json
{
  "split": "dev",
  "collection_sha256": "<64-character SHA-256 from the fingerprint command>",
  "questions": {"query-id": "Question to retrieve evidence for"}
}
```

Run the pool command once per split. It uses the existing pilot methods and depth, records full ordered rankings, and verifies the collection fingerprint before and after retrieval. It sends no requests to a generation provider.

```bash
python -m eval.candidate_pool --request work/dev-pool-request.json --output work/dev-pool.json
python -m eval.candidate_pool --request work/holdout-pool-request.json --output work/holdout-pool.json
```

Collect reviews in a JSON array with a query ID, chunk ID, blinded reviewer ID, label (`relevant`, `irrelevant`, or `unjudged`), and reason. A separate adjudicator can add a decision with `"adjudication": true`. The packager keeps conflicting votes in the record after adjudication. Use an empty array before reviews start. Relevant votes without a positive mapped clause and negative votes without confirmed provenance are flagged for mapping review.

```json
[
  {"query": "query-id", "chunk": "chunk-id", "reviewer": "reviewer-1",
   "label": "relevant", "reason": "Provides the required applicability rule."}
]
```

For each split, create a recipe listing its input paths relative to the recipe.

```json
{
  "dataset": "dev-labels.json",
  "mappings": "dev-mappings.json",
  "pool": "dev-pool.json",
  "judgments": "dev-reviews.json",
  "config": "dev-run.json"
}
```

```bash
python -m eval.dataset_tools --dev work/dev.json --holdout work/holdout.json --output work/validated
python -m eval.run_evidence run --dataset work/validated/dev/dataset.json --mappings work/validated/dev/mappings.json --config work/validated/dev/config.json --dataset-manifest work/validated/dev/manifest.json --output work/dev-scores.json
```

The packager checks both splits before creating separate directories. It checks declared topics and families, exact or near-identical questions, and source sections, spans, hashes, and ASVS identifiers used as positive evidence. Neutral, irrelevant, and unjudged candidates may appear in both pools. Source sections use the ATX heading hierarchy outside fenced blocks. Near-duplicate screening uses case-folded word-set Jaccard at 0.8. Review paraphrases, topic aliases, and semantic equivalence manually. A valid package can still contain unjudged candidates and unresolved disputes. Its manifest reports those counts, the input and artifact hashes, corpus pins, collection fingerprint, and retrieval settings.

[Pool generator](candidate_pool.py) · [Dataset packager](dataset_tools.py) · [Manifest-aware runner](run_evidence.py)
