## Third-party attribution and distribution

Pretrieve's original source code, technical documentation, and architecture diagrams are licensed under the [Apache License, Version 2.0](../LICENSE). The [project notice](../NOTICE) records copyright and applicable attribution. Third-party material retains its upstream terms. Licensing for research datasets, annotations, and generated research artifacts is handled separately.

### OWASP corpus

| Material and attribution | Revision | License |
| --- | --- | --- |
| OWASP Application Security Verification Standard 5.0.0, © 2008–2025 The OWASP Foundation | [`5cf9b032440be53ce345ab3c130fda46ba1ce7a2`](https://github.com/OWASP/ASVS/tree/5cf9b032440be53ce345ab3c130fda46ba1ce7a2) | [CC BY-SA 4.0](../data/corpus/asvs/LICENSE.md) |
| OWASP Cheat Sheet Series, the OWASP project and its contributors | [`f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89`](https://github.com/OWASP/CheatSheetSeries/tree/f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89) | [CC BY-SA 4.0](../data/corpus/cheatsheets/LICENSE.md) |

The [bundled corpus](../data/corpus/) contains 20 ASVS documents, 142 cheat sheets, and the two original licenses linked above. The documents retain the content and line endings of the pinned upstream revisions.

The lexical builder normalizes line endings and segments the documents into children and parents. Index and context text can repeat heading or table context. The resulting ZIP contains OWASP text alongside derived index data. Its `notices/` directory includes both upstream license files and an attribution and modification statement.

When sharing corpus excerpts or adapted material, retain the supplied attribution and notices, identify the source and license, and indicate modifications. Apply CC BY-SA 4.0 or a compatible license to shared adaptations as required under the upstream terms. Preserve per-passage revision and source attribution in derived exports. See [CC BY-SA 4.0, sections 3(a) and 3(b)](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en).

### MiniLM assets

The builder uses the WordPiece tokenizer from `sentence-transformers/all-MiniLM-L6-v2`, revision [`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). The pinned model card declares Apache License 2.0. The artifact preserves the tokenizer files unchanged and includes the model card and Apache license. The serving ZIP does not contain model weights. Historical dense retrieval uses weights separately under the model's upstream terms. Preserve applicable notices and license text when redistributing these assets. [Pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) · [Apache License 2.0, section 4](https://www.apache.org/licenses/LICENSE-2.0)

### Dependencies and research exports

Installed Python distributions retain their own licenses. The source lockfile records dependency versions. The license and notice files in the resolved distributions govern redistribution. For a shared image, review the exact platform's installed packages, bundled native libraries, Python base image and OS packages. Carry forward the relevant notices and satisfy any source-availability conditions. Apply the same review to any separately distributed build or research environment.

Evidence annotations and evaluation exports can combine original research material with OWASP excerpts or adaptations, model-assisted judgments, and provider outputs. Determine the applicable rights for each component before release. Exports that reproduce or adapt OWASP material carry the corresponding attribution and any applicable ShareAlike obligations. Independent annotations and generated research artifacts require separate distribution approval. Historical bundles can also contain dependency, model, source, or provider materials and remain subject to separate review.
