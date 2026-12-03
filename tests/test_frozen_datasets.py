from collections import Counter
from pathlib import Path

import pytest

from eval.candidate_pool import Pool
from eval.dataset_tools import group_clauses
from eval.datasets.freeze import INTENTS, raw_hash
from eval.datasets.freeze_capture import PREVIOUS
from eval.datasets.initial.build import read_json
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import content_fingerprint

PACKAGES = Path(__file__).resolve().parents[1] / "eval/datasets/frozen/v1/packages"


@pytest.mark.parametrize(
    ("name", "per_intent", "split", "retired"),
    [("dev", 10, "dev", set()), ("holdout", 12, "test", {"H25", "H30"})],
)
def test_frozen_package_preserves_parent_and_has_complete_candidate_judgments(
    name, per_intent, split, retired
):
    path = PACKAGES / name
    previous = PREVIOUS[name]
    manifest = read_json(path / "manifest.json")
    report = read_json(path / "verification.json")
    for file, expected in manifest["artifacts_sha256"].items():
        assert content_fingerprint(read_json(path / file)) == expected
    for file, expected in report["previous_raw_sha256"].items():
        assert raw_hash(previous / file) == expected

    raw = read_json(path / "dataset.json")
    dataset = Dataset.model_validate(raw)
    mapping = ChunkManifest.model_validate(read_json(path / "mappings.json"))
    ranking = read_json(path / "pool.json")
    pool = Pool.model_validate(ranking)
    judgments = read_json(path / "judgments.json")["queries"]
    assert Counter(q.attributes["intent"] for q in dataset.queries.values()) == (
        dict.fromkeys(INTENTS, per_intent)
    )
    assert pool.request.split == manifest["split"] == split
    assert dataset.queries.keys() == pool.rankings.keys() == judgments.keys()
    assert set(report["retired_question_ids"]) == retired
    assert not (dataset.queries.keys() & retired)

    old = read_json(previous / "dataset.json")
    old_ranks = read_json(previous / "pool.json")["rankings"]
    old_judgments = read_json(previous / "judgments.json")["queries"]
    for qid in old["queries"].keys() - retired:
        assert raw["queries"][qid] == old["queries"][qid]
        assert ranking["rankings"][qid] == old_ranks[qid]
        assert judgments[qid] == old_judgments[qid]

    for qid, methods in pool.rankings.items():
        candidates = {point.id for points in methods.values() for point in points}
        assert candidates == judgments[qid].keys()
        eligible = group_clauses(dataset.queries[qid])
        for cid, decision in judgments[qid].items():
            covered = any(f.clause in eligible for f in mapping.chunks[cid].fragments)
            assert decision["judgment"] == ("relevant" if covered else "irrelevant")
            assert not decision["needs_mapping_review"]

    isolation = report["isolation"]
    assert isolation["dev_holdout_pairs_checked"] == 3000
    assert isolation["dev_holdout_conflicts"] == []
    assert all(
        not row["unresolved_new_conflicts"] for row in isolation["references"].values()
    )
    if name == "holdout":
        assert set(report["retirements"]) == retired
        assert set(report["added_question_ids"]) == {"H63", "H64"}
        assert all(
            not row["preserved_development_flags"]
            for row in isolation["references"].values()
        )
