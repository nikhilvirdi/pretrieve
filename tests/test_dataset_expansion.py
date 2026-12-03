import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from eval.candidate_pool import Pool
from eval.dataset_tools import group_clauses
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import content_fingerprint

EVAL = Path(__file__).resolve().parents[1] / "eval"
INITIAL = EVAL / "datasets" / "initial"


def read(path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize(("name", "split"), [("dev", "dev"), ("holdout", "test")])
def test_expanded_package_preserves_initial_records_and_reviews_every_candidate(
    name, split
):
    path = INITIAL / "expanded" / name
    original = INITIAL / "packages" / name
    manifest = read(path / "manifest.json")
    for artifact, fingerprint in manifest["artifacts_sha256"].items():
        assert content_fingerprint(read(path / artifact)) == fingerprint

    raw = read(path / "dataset.json")
    dataset = Dataset.model_validate(raw)
    mapping = ChunkManifest.model_validate(read(path / "mappings.json"))
    raw_pool = read(path / "pool.json")
    pool = Pool.model_validate(raw_pool)
    ledger = read(path / "judgments.json")["queries"]
    old_dataset = read(original / "dataset.json")
    old_rankings = read(original / "pool.json")["rankings"]
    old_ledger = read(original / "judgments.json")["queries"]

    assert len(dataset.queries) == 30
    assert set(dataset.queries) == pool.rankings.keys() == ledger.keys()
    assert (
        {q.split for q in dataset.queries.values()} == {pool.request.split} == {split}
    )
    assert Counter(q.attributes["intent"] for q in dataset.queries.values()) == (
        dict.fromkeys(("policy", "deadline", "howto", "definition", "comparison"), 6)
    )
    for section in ("queries", "evidence"):
        assert {k: raw[section][k] for k in old_dataset[section]} == old_dataset[
            section
        ]
    assert {k: raw_pool["rankings"][k] for k in old_rankings} == old_rankings
    assert {k: ledger[k] for k in old_ledger} == old_ledger

    for qid, rankings in pool.rankings.items():
        candidates = {point.id for points in rankings.values() for point in points}
        assert candidates == ledger[qid].keys()
        eligible = group_clauses(dataset.queries[qid])
        for cid, entry in ledger[qid].items():
            assert not entry["needs_mapping_review"]
            covered = any(f.clause in eligible for f in mapping.chunks[cid].fragments)
            assert entry["judgment"] == ("relevant" if covered else "irrelevant")


def test_historical_ablation_archive_hashes_and_payloads():
    archive = EVAL / "results" / "historical-ablation"
    manifest = read(archive / "manifest.json")
    assert len(manifest["runs"]) == 4
    for record in manifest["runs"].values():
        compressed = (archive / record["archive"]).read_bytes()
        original = gzip.decompress(compressed)
        assert sha256(compressed).hexdigest() == record["archive_sha256"]
        assert sha256(original).hexdigest() == record["original_sha256"]
        assert len(original) == record["bytes_uncompressed"]
