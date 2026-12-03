import json
from collections import Counter
from pathlib import Path

import pytest

from eval.candidate_pool import Pool
from eval.datasets.initial.build import incomplete_clauses
from eval.evidence_mapping import RankedChunk
from eval.evidence_metrics import evaluate
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import content_fingerprint

PACKAGES = Path(__file__).resolve().parents[1] / "eval/datasets/initial/packages"


@pytest.mark.parametrize(("folder", "split"), [("dev", "dev"), ("holdout", "test")])
def test_initial_package_fingerprints_and_candidate_judgments(folder, split):
    package = PACKAGES / folder

    def read(name):
        return json.loads((package / name).read_bytes())

    manifest = read("manifest.json")
    for file, expected in manifest["artifacts_sha256"].items():
        assert content_fingerprint(read(file)) == expected
    dataset = Dataset.model_validate(read("dataset.json"))
    mappings = ChunkManifest.model_validate(read("mappings.json"))
    pool = Pool.model_validate(read("pool.json"))
    judgments = read("judgments.json")["queries"]
    verification = read("verification.json")
    assert manifest["split"] == pool.request.split == split
    assert {query.split for query in dataset.queries.values()} == {split}
    assert Counter(
        query.attributes["intent"] for query in dataset.queries.values()
    ) == {
        "policy": 2,
        "deadline": 2,
        "howto": 2,
        "definition": 2,
        "comparison": 2,
    }
    assert pool.request.questions == {
        qid: query.question for qid, query in dataset.queries.items()
    }
    clauses = {cid: unit.clauses[cid] for cid, unit in dataset.clause_units().items()}
    candidates = {
        point.id: point
        for methods in pool.rankings.values()
        for rank in methods.values()
        for point in rank
    }
    off_pool = mappings.chunks.keys() - candidates.keys()
    assert len(off_pool) == verification["off_pool_source_witnesses"]
    actual_counts = Counter()
    for qid, methods in pool.rankings.items():
        query = dataset.queries[qid]
        expected = {item.id for results in methods.values() for item in results}
        assert expected == judgments[qid].keys()
        positives = set()
        for cid, entry in judgments[qid].items():
            assert entry["judgment"] in {"relevant", "irrelevant"}
            assert not entry["needs_mapping_review"]
            actual_counts[entry["judgment"]] += 1
            chunk = mappings.chunks[cid]
            ranked = RankedChunk(
                cid, candidates[cid].tokens, tuple(chunk.fragments), chunk.span
            )
            # Check candidate label consistency without scoring retrieval rankings.
            assert evaluate(query, clauses, [ranked], 1)["ranks"] == [entry["judgment"]]
            if entry["judgment"] == "relevant":
                positives.add(cid)
        assert incomplete_clauses(dataset, mappings, query, positives | off_pool) == []
    assert dict(actual_counts) == {
        label: manifest["annotations"][label] for label in ("relevant", "irrelevant")
    }
