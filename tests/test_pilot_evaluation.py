import json
from pathlib import Path

import pytest

from eval.evidence_mapping import RankedChunk
from eval.evidence_metrics import evaluate_legacy as evaluate
from eval.evidence_schema import ChunkManifest, Dataset

PILOT = Path(__file__).resolve().parents[1] / "eval" / "pilot_v2_1"
FIXTURES = ("REG-01", "REG-02", "REG-03", "REG-04", "REG-05")


@pytest.fixture(scope="module")
def saved_pilot():
    def read(name):
        return json.loads((PILOT / name).read_bytes())

    return (
        Dataset.model_validate(read("dataset.json")),
        ChunkManifest.model_validate(read("mappings.json")),
        read("judgments.json"),
        read("results.json"),
    )


@pytest.mark.parametrize("fixture", FIXTURES)
def test_supplied_rank_fixture_matches_independent_pilot_expectation(
    saved_pilot, fixture
):
    dataset, manifest, judgments, results = saved_pilot
    row = results["fixtures"][fixture]
    qid = row["query"]
    assert dataset.queries[qid].split == "pilot"
    ranks = [
        RankedChunk(
            key,
            judgments[qid][key]["tokens"],
            tuple(manifest.chunks[key].fragments),
            manifest.chunks[key].span,
        )
        for key in row["chunk_ids"]
    ]
    clauses = {cid: unit.clauses[cid] for cid, unit in dataset.clause_units().items()}
    actual = evaluate(dataset.queries[qid], clauses, ranks, 5)
    assert actual["ranks"] == row["independent"]["rank_labels"]
    assert actual["metrics"] == row["independent"]["metrics"]
    assert actual["metrics"]["context_tokens"] == row["supplied_expected"]["Tok"]
    assert row["supplied_vectors_recomputed_linear_ndcg"] == pytest.approx(
        row["supplied_expected"]["nDCG"], abs=0.00005
    )
