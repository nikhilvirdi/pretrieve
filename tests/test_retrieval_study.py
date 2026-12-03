import pytest

from eval.retrieval_study.decompose import dynamic, emphasized, fixed, interleave, merge
from eval.retrieval_study.decomposition_experiment import (
    METHODS,
    POLICY,
    assess,
    branches,
)
from eval.retrieval_study.oracle import POLICY as ORACLE_POLICY
from eval.retrieval_study.oracle import choose
from eval.retrieval_study.static_validation import relevance


def test_binary_relevance_distinguishes_unjudged_from_negative():
    result = relevance(
        ["unjudged", "relevant"], ["relevant", "unjudged", "irrelevant"], 3
    )
    assert result["p_low"] == pytest.approx(1 / 3)
    assert result["p_high"] == pytest.approx(2 / 3)
    assert (result["mrr_low"], result["mrr_high"]) == (0.5, 1)
    assert result["ndcg_low"] < result["ndcg_high"]
    assert result["coverage"] == pytest.approx(1 / 2)
    assessed = relevance(["irrelevant", "relevant"], ["irrelevant", "relevant"], 2)
    assert assessed["p_low"] == assessed["p_high"] == 0.5
    assert assessed["ndcg_low"] == assessed["ndcg_high"]


def test_fixed_and_dynamic_emphasis_preserve_the_entire_query():
    question = "Which keys must a Level 2 client never store, and how should its 30-day records be checked?"
    choice = fixed(question)
    assert choice is not None
    assert "Level 2" in choice.left and "30-day" in choice.right
    assert dynamic(question, {"keys": 5.0, "records": 4.0}) is not None
    for method in ("fixed-decomposition", "dynamic-decomposition"):
        plan, boundary = branches(method, question, {"keys": 5.0, "records": 4.0}, [])
        assert len(plan) == 2 and boundary
        assert all(
            item.question.startswith(question) and "never" in item.question
            for item in plan
        )
    assert emphasized(question, "") == question


def test_fixed_rejects_unsafe_dependent_clause_and_single_facet():
    assert (
        fixed(
            "Which value should the client keep; unless an outside request replaces it entirely?"
        )
        is None
    )
    assert fixed("What does this one control require?") is None


def test_interleave_gives_each_branch_a_turn_and_deduplicates_ids():
    ranks = [[("shared", 8), ("a", 2), ("z", 1)], [("b", 8), ("shared", 7), ("c", 2)]]
    assert [key for key, _ in interleave(ranks)] == ["shared", "b", "a", "z", "c"]
    assert merge([ranks[0]], "rrf") == ranks[0]
    assert merge(ranks, "rrf")[0][0] == "shared"


def oracle_row(
    name, recall, conditions, latency, *, calls=1, candidates=20, reranked=0
):
    return {
        "arm": name,
        "latency_ms": latency,
        "calls": calls,
        "branch_candidates": candidates,
        "reranked_candidates": reranked,
        "metrics": {
            "evidence_recall": recall,
            "required_condition_coverage": conditions,
            "aspect_coverage": recall,
            "context_tokens": 800,
        },
    }


def test_oracle_respects_work_and_protects_required_conditions():
    base = oracle_row("baseline", 0.6, 1.0, 40)
    direct = oracle_row("dense", 0.8, 1.0, 16)
    lossy = oracle_row("lossy", 1.0, 0.5, 10)
    cheap = oracle_row("cheap", 0.6, 1.0, 12)
    heavy = oracle_row("heavy", 1.0, 1.0, 100, calls=2, candidates=40, reranked=20)
    catalog = [base, direct, lossy, cheap, heavy]
    assert choose(catalog, base, ORACLE_POLICY["matched_work"], savings=False) == direct
    assert choose(catalog, base, ORACLE_POLICY["matched_work"], savings=True) == cheap
    assert (
        choose(catalog, base, ORACLE_POLICY["bounded_quality"], savings=False) == heavy
    )


def test_gate_b_requires_advantage_over_both_controls():
    rows = []
    for query in range(5):
        for method in METHODS:
            value = 0.5 if method == "static" else 0.85
            row = oracle_row(method, value, 1.0, 20) | {"query": str(query)}
            rows.append(row)
    result = assess(rows, POLICY["gate_b"])
    assert result["gate_b_passed"] is False
    assert result["comparisons"]["dynamic-decomposition"]["static"]["material"] == [
        "0",
        "1",
        "2",
        "3",
        "4",
    ]
