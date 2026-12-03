import json
from pathlib import Path

import pytest

from eval.evidence_mapping import RankedChunk
from eval.evidence_metrics import evaluate
from eval.evidence_schema import ChunkManifest, Dataset

PILOT = Path(__file__).resolve().parents[1] / "eval" / "pilot_v2_2"


@pytest.fixture(scope="module")
def pilot():
    dataset = Dataset.model_validate_json((PILOT / "dataset.json").read_bytes())
    mappings = ChunkManifest.model_validate_json((PILOT / "mappings.json").read_bytes())
    ledger = json.loads((PILOT / "judgments.json").read_bytes())
    results = json.loads((PILOT / "results.json").read_bytes())
    return dataset, mappings, ledger, results


@pytest.mark.parametrize(
    (
        "fixture",
        "condition_hits",
        "condition_total",
        "conditioned_hits",
        "conditioned_total",
        "expected_recall",
        "expected_tokens",
    ),
    [
        ("REG-01", [], 0, [], 0, 1, 965),
        (
            "REG-02",
            [
                "accepted-file-or-archive",
                "level-one-file-scope",
                "level-two-and-higher-file-scope",
            ],
            3,
            ["P06-E1"],
            1,
            0.75,
            616,
        ),
        ("REG-03", [], 0, [], 0, 1, 1186),
        ("REG-04", [], 1, [], 0, 0, 982),
        ("REG-05", ["mixed-key-types"], 3, ["P10-E4"], 1, 0.6, 993),
    ],
)
def test_reviewed_fixture(
    pilot,
    fixture,
    condition_hits,
    condition_total,
    conditioned_hits,
    conditioned_total,
    expected_recall,
    expected_tokens,
):
    dataset, mappings, ledger, results = pilot
    expected = results["fixtures"][fixture]
    qid = expected["query"]
    query = dataset.queries[qid]
    ranked = []
    for chunk_id in expected["ranked_ids"]:
        mapping = mappings.chunks[chunk_id]
        ranked.append(
            RankedChunk(
                chunk_id,
                ledger[qid][chunk_id]["tokens"],
                tuple(mapping.fragments),
                mapping.span,
            )
        )
    clauses = {cid: unit.clauses[cid] for cid, unit in dataset.clause_units().items()}
    actual = evaluate(query, clauses, ranked, 5)
    assert actual["ranks"] == expected["ranks"]
    assert actual["metrics"]["evidence_recall"] == expected_recall
    assert actual["metrics"]["context_tokens"] == expected_tokens
    assert actual["metrics"]["judgment_coverage"] == 1
    assert (
        actual["completeness"]["required_condition_coverage"]["covered"]
        == condition_hits
    )
    assert (
        actual["completeness"]["required_condition_coverage"]["denominator"]
        == condition_total
    )
    assert actual["metrics"]["required_condition_coverage"] == (
        len(condition_hits) / condition_total if condition_total else None
    )
    assert (
        actual["completeness"]["primary_evidence_conditioned_completeness"][
            "covered_groups"
        ]
        == conditioned_hits
    )
    assert (
        actual["completeness"]["primary_evidence_conditioned_completeness"][
            "denominator"
        ]
        == conditioned_total
    )
    assert actual["metrics"]["primary_evidence_conditioned_completeness"] == (
        len(conditioned_hits) / conditioned_total if conditioned_total else None
    )
    if fixture == "REG-04":
        assert expected["wrong_branch_conditions"] == ["P02-C1"]
        assert actual["ranks"][0] == "irrelevant"


def test_reviewed_pool_counts_and_fixed_denominators(pilot):
    _, mappings, ledger, results = pilot
    assert len(mappings.chunks) == 264
    assert sum(map(len, ledger.values())) == 283
    assert results["candidate_pairs"] == {"relevant": 56, "irrelevant": 227}
    for cutoff in results["benchmark"].values():
        for settings in cutoff.values():
            summary = settings["aggregate"]
            assert summary["judgments"]["unjudged"] == 0
            assert (
                summary["completeness"]["required_condition_coverage"]["denominator"]
                == 17
            )
            assert summary["metrics"]["required_condition_coverage"]["n"] == 7
