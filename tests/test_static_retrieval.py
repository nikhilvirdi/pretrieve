from pathlib import Path

import numpy as np
import pytest

from eval.candidate_pool import BM25, words
from eval.evidence_mapping import digest
from eval.evidence_schema import ChunkManifest, Dataset, DocumentRef, Span
from eval.static_retrieval.ablate import BASELINE, treatments
from eval.static_retrieval.algorithms import (
    Reranker,
    identifier_tokens,
    reciprocal_rank_fusion,
    score_fusion,
)
from eval.static_retrieval.baseline import StaticRetriever, load_config
from eval.static_retrieval.chunk_experiment import expanded
from eval.static_retrieval.chunking import sections, structured_passages, windows
from eval.static_retrieval.common import (
    Development,
    checkpoint,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.index import DenseIndex, save_matrix
from eval.static_retrieval.passages import Passage, fit_context
from eval.static_retrieval.score import Review, Trial, paired


def test_ablation_uses_complete_development_grid_and_production_control():
    arms = treatments()
    assert len(arms) == 41
    for scope in ("all", "asvs", "cheatsheets"):
        for mode in ("similarity", "mmr"):
            assert {arms[f"{scope}/{mode}/k{k}"].depth for k in range(3, 9)} == set(
                range(3, 9)
            )
    assert arms[BASELINE].sources == ("asvs", "cheatsheets")
    assert arms[BASELINE].depth == 5
    assert arms["all/mmr/k5"].sources is None
    assert arms["mmr/candidates-10"].candidate_depth == 10
    assert arms["mmr/diversity-0.75"].diversity == 0.75


def test_checkpoints_are_immutable_and_bound_to_manifest(tmp_path: Path):
    target = tmp_path / "record.json.gz"
    record = {"manifest_sha256": "experiment-a", "rank": ["a", "b"]}
    checkpoint(target, record)
    checkpoint(target, record)
    assert (
        read_checkpoint(target) == replay_checkpoint(target, "experiment-a") == record
    )
    with pytest.raises(ValueError, match="provenance"):
        replay_checkpoint(target, "experiment-b")
    with pytest.raises(ValueError, match="Checkpoint differs"):
        checkpoint(target, {**record, "rank": ["b", "a"]})
    assert read_checkpoint(target) == record


def test_paired_statistics_preserve_ties_and_undefined_metrics():
    assert paired([])["mean_delta"] is None
    result = paired([1.0, 1.0, 0.0, 1.0], draws=512)
    assert result["mean_delta"] == 0.75
    assert (result["wins"], result["losses"], result["ties"]) == (3, 0, 1)
    assert result["sign_test_p"] == 0.25
    assert result["ci95"][0] <= 0.75 <= result["ci95"][1]


def test_structured_asvs_rows_preserve_identity_level_and_table_context():
    document = DocumentRef(source="asvs", revision="a" * 40, path="asvs.md")
    text = (
        "# Document\n\n## Applicability\n\nUse this section for web deployments.\n\n"
        "| # | Description | Level |\n| --- | --- | --- |\n"
        "| **1.1.1** | First requirement | 2 |\n"
        "| **1.1.2** | Second requirement | 3 |\n"
    )
    args = {"target": 110, "maximum": 230, "parent_target": 450}
    chunks = structured_passages([(document, text)], len, **args)
    assert chunks == structured_passages([(document, text)], len, **args)
    row = next(p for p in chunks.enriched.values() if "**1.1.1**" in p.body)
    assert row.body == "| **1.1.1** | First requirement | 2 |\n"
    assert "| # | Description | Level |" in row.prefix
    assert "Document / Applicability" in row.prefix
    assert text[row.span.start : row.span.end] == row.body
    parent = chunks.parents[chunks.parent_by_child[row.id]]
    assert "Use this section for web deployments" in parent.body
    assert "**1.1.2**" in parent.body


def test_markdown_structure_keeps_fences_and_blank_separated_list_items():
    document = DocumentRef(source="cheatsheets", revision="b" * 40, path="guide.md")
    code = "```text\n# Inside a fence\n\nexample\n```\n"
    items = "1. First step\n\n2. Second step\n    Continue.\n"
    text = f"# Guide\n\n{code}\n## Steps\n\n{items}"
    chunks = structured_passages(
        [(document, text)], len, target=100, maximum=230, parent_target=450
    )
    assert [item.headings[-1] for item in sections(text)] == ["Guide", "Steps"]
    assert code in {p.body for p in chunks.enriched.values()}
    assert items in {p.body for p in chunks.enriched.values()}
    assert all(len(p.text) <= 230 for p in chunks.enriched.values())


def test_overlong_block_splits_losslessly_and_parent_expansion_deduplicates():
    text = "long source line without a fence\n" * 15
    ranges = windows(text, 0, len(text), 40, len)
    assert all(end - start <= 40 for start, end in ranges)
    assert "".join(text[start:end] for start, end in ranges) == text
    assert expanded(
        [("a", 0.9), ("b", 0.8), ("c", 0.7)], {"a": "p", "b": "p", "c": "q"}
    ) == [("p", 0.9), ("q", 0.7)]


def test_rank_blind_review_scores_anchored_recall_and_keeps_open_precision():
    revision = "b" * 40
    text = "Known. Unjudged."
    document = DocumentRef(source="cheatsheets", revision=revision, path="guide.md")
    known = Span(start=0, end=6, sha256=digest(text[:6]))
    open_span = Span(start=7, end=len(text), sha256=digest(text[7:]))
    dev = Development(
        Dataset.model_validate(
            {
                "sources": {"cheatsheets": revision},
                "evidence": {
                    "unit": {
                        "document": document,
                        "span": known,
                        "clauses": {
                            "clause": {**known.model_dump(), "kind": "content"}
                        },
                    }
                },
                "queries": {
                    "Q": {
                        "question": "What is stated?",
                        "split": "dev",
                        "family": "one",
                        "groups": {
                            "answer": {
                                "role": "required",
                                "alternatives": [{"content": ["clause"]}],
                            }
                        },
                    }
                },
            }
        ),
        ChunkManifest(chunks={}),
        {"Q": {}},
        {},
    )
    review = Review(
        dev,
        {
            "known": Passage("known", document, known, text[:6], "Guide"),
            "open": Passage("open", document, open_span, text[7:], "Guide"),
        },
        len,
    )
    labels = review.expand({("Q", "known"), ("Q", "open")})["Q"]
    assert {key: value["label"] for key, value in labels.items()} == {
        "known": "relevant",
        "open": "unjudged",
    }
    score = review.evaluate(
        Trial("Q", "control", 2, ("open", "known"), ("known", "open"), 1), labels
    )
    assert score["metrics"]["evidence_recall"] == 1
    assert score["metrics"]["precision"] is None
    assert score["metrics"]["precision_lower"] == 0.5
    assert score["metrics"]["precision_upper"] == 1
    assert score["metrics"]["judgment_coverage"] == 0.5
    with pytest.raises(ValueError, match="outside the assigned source scope"):
        review.evaluate(Trial("Q", "filtered", 2, ("known",), (), 1, ("asvs",)), labels)


def test_dense_index_uses_id_order_for_exact_ties_and_immutable_arrays(tmp_path):
    vectors = np.array([[0, 1], [1, 0], [1, 0]], dtype=np.float32)
    index = DenseIndex(("a", "b", "c"), vectors)
    assert index.search([1, 0], 3) == [("b", 1), ("c", 1), ("a", 0)]
    path = tmp_path / "vectors.npy"
    save_matrix(path, vectors)
    save_matrix(path, vectors)
    with pytest.raises(ValueError, match="checkpoint differs"):
        save_matrix(path, -vectors)
    assert np.array_equal(np.load(path, allow_pickle=False), vectors)


def test_bm25_keeps_legacy_defaults_and_indexes_complete_asvs_ids():
    points = {
        "a": {"page_content": "4.4.1 4.4.1 WebSocket transport"},
        "b": {"page_content": "4.4.2 4.4.2 WebSocket transport"},
        "c": {"page_content": "4.4.4 4.4.4 WebSocket transport"},
        "d": {"page_content": "4.4.5 4.4.5 WebSocket transport"},
    }
    assert identifier_tokens("See V4.4.2, frame-ancestors and TLS.") == [
        *words("See V4.4.2, frame-ancestors and TLS."),
        "asvs_req_4_4_2",
    ]
    assert "asvs_req_1_2_3" not in identifier_tokens("1.2.3.4")
    legacy = BM25(points)
    assert legacy.search("V4.4.2") == BM25(points, tokenize=words).search("V4.4.2")
    assert (
        BM25(points, tokenize=identifier_tokens).search("V4.4.2", depth=1)[0][0] == "b"
    )


def test_fusion_aligns_ids_uses_all_candidates_and_resolves_ties():
    dense = [("a", 0.75), ("shared", 0.5), ("d", 0.25)]
    lexical = [("b", 40), ("shared", 20), ("l", 0)]
    rrf = reciprocal_rank_fusion(dense, lexical, constant=60)
    assert [key for key, _ in rrf] == ["shared", "a", "b", "d", "l"]
    assert rrf[0][1] == pytest.approx(2 / 62)
    assert score_fusion(dense, lexical) == [
        ("a", 0.5),
        ("b", 0.5),
        ("shared", 0.5),
        ("d", 0.0),
        ("l", 0.0),
    ]
    assert score_fusion([("only", 1)], []) == [("only", 0.5)]
    with pytest.raises(ValueError, match="Duplicate point"):
        reciprocal_rank_fusion([("a", 1), ("a", 0)])


def test_cross_encoder_preserves_logit_order_and_rejects_overlong_inputs():
    seen = []

    def predict(pairs):
        seen.append(pairs)
        return [0.1, 0.9, 0.9]

    reranker = Reranker(
        lambda question, texts: [len(question) + len(t) + 3 for t in texts],
        predict,
        input_limit=20,
    )
    assert reranker.rank("q", [("a", "first"), ("b", "second"), ("c", "third")]) == [
        ("b", 0.9),
        ("c", 0.9),
        ("a", 0.1),
    ]
    assert seen == [[("q", "first"), ("q", "second"), ("q", "third")]]
    with pytest.raises(ValueError, match="input limit"):
        reranker.rank("q", [("d", "x" * 20)])
    assert len(seen) == 1


def test_static_entry_point_returns_parent_with_source_metadata_and_handles_no_terms():
    config = load_config()
    source = "cheatsheets"
    texts = {
        "transport.md": "# Transport\n\nUse certificate pinning for the scoped service.\n",
        "noise.md": "# Other\n\nPrefer detailed logging.\n",
        "redirect.md": "# Redirects\n\nChoose a safe destination.\n",
    }
    sources = [
        (
            DocumentRef(
                source=source, revision=config.source_revisions[source], path=path
            ),
            body,
        )
        for path, body in texts.items()
    ]
    structure = structured_passages(
        sources,
        len,
        target=config.child_pack_target,
        maximum=config.child_content_limit,
        parent_target=config.parent_target,
    )
    retriever = StaticRetriever(config, structure, len)
    result = retriever.retrieve("certificate pinning")
    first = result.documents[0]
    assert first.metadata["file"] == "transport.md"
    assert first.metadata["source_revision"] == config.source_revisions[source]
    assert first.metadata["license"] == "CC-BY-SA-4.0"
    assert first.metadata["context_tokens"] == len(first.page_content)
    assert retriever.retrieve("zzyquux").documents == []
    with pytest.raises(ValueError, match="non-whitespace"):
        retriever.retrieve("   ")


def test_context_limit_stops_at_first_excluded_rank_and_preserves_whole_passages():
    tokens = {"a": 250, "b": 220, "c": 30}
    assert fit_context(tokens, tokens.__getitem__, 3, 300) == ["a"]
    assert fit_context(tokens, tokens.__getitem__, 1, 1200) == ["a"]
    assert fit_context(tokens, tokens.__getitem__, 3, 500) == ["a", "b", "c"]
