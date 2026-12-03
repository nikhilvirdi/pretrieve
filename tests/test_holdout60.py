from collections import Counter
from pathlib import Path

from app.ingestion.ingest import (
    CHUNK_TOKENS,
    CORPORA,
    OVERLAP_TOKENS,
    RecursiveCharacterTextSplitter,
    chunk_file,
)
from eval.candidate_pool import Pool
from eval.dataset_tools import group_clauses
from eval.datasets.initial.build import read_json
from eval.datasets.initial.holdout60.build import fingerprint
from eval.datasets.initial.holdout60.capture import PREVIOUS, provenance_locator
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import content_fingerprint

PACKAGE = (
    Path(__file__).resolve().parents[1] / "eval/datasets/initial/holdout60/package"
)


def test_repeated_source_text_uses_ingestion_identity():
    source = (
        "# Root\n\nRoot intro.\n\n## One\n\nOne intro.\n\n### Do\n\nSame text."
        "\n\n## Two\n\nTwo intro.\n\n### Do\n\nSame text."
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
        length_function=len,
        strip_whitespace=False,
    )
    chunks = [
        chunk
        for chunk in chunk_file(source, CORPORA[0], "example.md", splitter)
        if chunk.metadata["section_title"] == "Do"
    ]
    assert len(chunks) == 2
    repeated = chunks[0].page_content
    assert repeated == chunks[1].page_content
    locate = provenance_locator(len)
    assert [locate(source, repeated, item.metadata) for item in chunks] == [
        source.index(repeated),
        source.rindex(repeated),
    ]


def test_holdout60_fingerprints_and_inherited_records():
    source = read_json(PREVIOUS / "dataset.json")
    raw = read_json(PACKAGE / "dataset.json")
    dataset = Dataset.model_validate(raw)
    report = read_json(PACKAGE / "verification.json")
    manifest = read_json(PACKAGE / "manifest.json")
    assert len(dataset.queries) == 60
    assert Counter(q.attributes["intent"] for q in dataset.queries.values()) == (
        dict.fromkeys(("policy", "deadline", "howto", "definition", "comparison"), 12)
    )
    for name, expected in manifest["artifacts_sha256"].items():
        assert content_fingerprint(read_json(PACKAGE / name)) == expected
    for name, expected in report["previous_raw_sha256"].items():
        assert fingerprint(PREVIOUS / name) == expected
    for field in ("queries", "evidence"):
        assert {key: raw[field][key] for key in source[field]} == source[field]
    assert report["isolation"]["historical"]["inherited_conflicts"]
    assert all(not row["new_conflicts"] for row in report["isolation"].values())


def test_holdout60_candidate_labels_and_prior_rank_order():
    dataset = Dataset.model_validate_json((PACKAGE / "dataset.json").read_bytes())
    mapping = ChunkManifest.model_validate_json(
        (PACKAGE / "mappings.json").read_bytes()
    )
    raw = read_json(PACKAGE / "pool.json")
    pool = Pool.model_validate(raw)
    prior_ranks = read_json(PREVIOUS / "pool.json")["rankings"]
    prior_reviews = read_json(PREVIOUS / "judgments.json")["queries"]
    reviews = read_json(PACKAGE / "judgments.json")["queries"]
    assert {k: raw["rankings"][k] for k in prior_ranks} == prior_ranks
    assert {k: reviews[k] for k in prior_reviews} == prior_reviews
    assert pool.request.split == "test"
    assert set(dataset.queries) == set(pool.rankings) == set(reviews)
    for qid, rankings in pool.rankings.items():
        candidates = {point.id for points in rankings.values() for point in points}
        assert candidates == reviews[qid].keys()
        eligible = group_clauses(dataset.queries[qid])
        for cid, entry in reviews[qid].items():
            assert not entry["needs_mapping_review"]
            covered = any(f.clause in eligible for f in mapping.chunks[cid].fragments)
            assert entry["judgment"] == ("relevant" if covered else "irrelevant")
