# Evidence annotation guidelines

## Review status

Record who or what produced the labels and who checked them. Use **model-annotated, provisionally validated** for model labels checked against the corpus by another model. Record human review or inter-annotator agreement only when separate human judgments and the agreement calculation are available.

Keep the supplied export, the corrected annotations, and the decision log distinct. A decision should identify the query, the changed label, the pinned source passage, and why the change was made. Leave unresolved or missing judgments unjudged.

## Anchor and review each claim

- Read the pinned source around the passage, including preceding applicability notes, table headings, verification levels, and exceptions. Check the reference answer against that source before inspecting the supplied relevance labels. Verify its conditions and partial or out-of-scope claims separately.
- Anchor every evidence unit and clause to its repository-relative document path and pinned Git revision. Use half-open Unicode code-point offsets into the UTF-8-decoded source after BOM removal and LF normalization. Hash the exact normalized slice as UTF-8 with SHA-256. Store ASVS requirement numbers and levels only when the unit contains the corresponding requirement row.
- Give each distinct claim its own stable clause ID. Reuse an ID only for the same anchored clause. Use distinct IDs for equivalent passages at different anchors and put them in separate alternatives of one group. Matching topic words, a shared document, and similar scores are insufficient evidence of equivalence.
- Build an alternative from all its necessary content and applicability clauses. Verify that it supports the same answer claim under the same conditions as the other alternatives in its group. Evidence that addresses only part of a claim belongs in a partial mapping, supporting group, or separate aspect, as appropriate.
- Use required groups for answer essentials, supporting groups for corroboration or explanation, and optional groups for useful extra context. List the groups needed for each aspect. Check group membership against the actual clause IDs, especially after splitting a reused ID or moving an evidence unit.

## Map retrieved chunks and record judgments

Verify a chunk's ID, source revision, path, exact text, and hash before assigning fragments. Map only the precise fragments reviewed against named clauses. Several mapped chunks can complete one clause, but a gap leaves it incomplete. Combining fragments from separate alternatives cannot substitute for completing one alternative. A chunk with a mapped clause fragment may be relevant even when it cannot complete the answer.

Mark a chunk irrelevant only when an explicit judgment covers it or explicitly irrelevant clause fragments cover its full mapped span. An omitted judgment, unrelated mapping, or partial negative mapping leaves the result unjudged. Preserve duplicates and unjudged results at their original ranks. The evaluator counts a completed group once, even if the ranking contains several complete alternatives.

## Preserve retrieval pools and compare results

For each query and run, save the complete ordered list with chunk IDs, scores where available, source, token count, and judgment status. Record the collection fingerprint, corpus and model pins, runtime, warmup, repeat count, and seed. For dense and MMR searches, retain the source filters, depth, and MMR pool size and diversity. For BM25, retain the tokenizer, normalization, index scope, formula and parameters, and tie-breaking rule. Record source-restricted runs separately and identify the source used for each. A deduplicated pool with method and rank links can serve as a review inventory. Keep every original ranked list for scoring.

Reconcile each reported pool with its exported candidates. Report the total retrieved, distinct, judged relevant, judged irrelevant, and unjudged counts. Keep candidates missing from the supplied export unjudged until reviewed. Use the same rank cutoff, context token convention, and aggregation denominator to compare measurements. The current runner sums local MiniLM content tokens and keeps scores undefined when a metric has no applicable denominator. Report those denominators, judgment coverage, and retrieval latency alongside the relevance metrics.

Calculate regression expectations before running the scorer. Record which clauses complete at which ranks and which groups and aspects that satisfies. Compare the resulting scores to the fixture expectations and document disagreements with the metric definitions. Preserve both values when the supplied definition differs.

For a document-named question, keep evidence from other sources as corroboration unless the reference answer and the declared alternative allow it to carry the requirement. A pointer-only chunk does not provide a substantive clause. A different applicability branch can be correct in its own context and still be irrelevant to the selected branch. Record that distinction in the judgment reason and preserve any wrong-branch flag separately from the metric score.

[Evidence schema](evidence_schema.py) · [Source and mapping checks](evidence_mapping.py) · [Scoring](evidence_metrics.py) · [Runner](run_evidence.py)
