from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from eval.rag_reliability.baseline import ReliableConfig, ReliableRAG
from eval.rag_reliability.claims import (
    ReviewClaim,
    Verdict,
    grade,
    numeric_flags,
    units,
)
from eval.rag_reliability.generation import prepare, render, validate_output
from eval.rag_reliability.sufficiency import measures, signals, threshold
from eval.rag_reliability.verify import verify


def document() -> Document:
    return Document(
        page_content="Retain records for at least 30 days.",
        metadata={
            "chunk_id": "p",
            "source": "asvs",
            "file": "test.md",
            "section_title": "Retention",
        },
    )


def test_sufficiency_operates_on_query_and_returned_text_only():
    question = "Under ASVS 4.4.1, which checks apply for 30 days?"
    full = signals(
        question,
        [("asvs", "The ASVS 4.4.1 checks apply for 30 days.")],
        [4.0, 3.0, 2.0],
    )
    missing = signals(
        question, [("cheatsheets", "Unrelated guidance.")], [8.0, 6.0, 4.0]
    )
    assert full["top_gap_risk"] == missing["top_gap_risk"]
    assert full["identifier_gap"] == full["number_gap"] == 0
    assert missing["identifier_gap"] == missing["number_gap"] == 1
    assert missing["source_gap"] == 1


def test_threshold_respects_false_positive_cap_and_never_picks_all_negative():
    training = [(0.9, True), (0.8, False), (0.5, True), (0.1, False)]
    assert threshold(training, 0) == 0.9
    assert threshold([(0.9, False)], 0.2) is None
    assert measures([True, False], [True, True])["fpr"] == 1


def test_grounded_output_checks_per_claim_citations_and_partial_status():
    request = prepare("Retention?", [document()])
    payload = {
        "status": "partial",
        "claims": [{"text": "Retain records for 30 days.", "citation_ids": ["S1"]}],
        "gaps": ["Deletion procedure unclear"],
    }
    assert "[S1]" in render(validate_output("grounded", payload, request))
    invalid = {
        **payload,
        "claims": [{"text": "Retention applies.", "citation_ids": ["S2"]}],
    }
    with pytest.raises(ValidationError, match="absent"):
        validate_output("grounded", invalid, request)
    with pytest.raises(ValidationError, match="unresolved"):
        validate_output("grounded", payload | {"gaps": []}, request)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare("Retention?", [document(), document()])


def test_numeric_screen_does_not_treat_rounded_or_missing_values_as_proven():
    claims = [
        ReviewClaim("Retain it for 30 days.", ("S1",)),
        ReviewClaim("Retain it for 31 days.", ("S1",)),
        ReviewClaim("Scope applies.", ("S2",)),
    ]
    sources = {"S1": "Retain it for 30 days."}
    assert numeric_flags(claims[1], sources)[
        "numeric_literals_without_exact_witness"
    ] == ["31"]
    assert verify(claims, sources, "citation-validation") == {0, 1}
    assert verify(claims, sources, "numeric-screen") == {0}


def test_abstention_carries_no_grounding_credit_or_required_coverage():
    item = {
        "status": "complete",
        "obligations": {
            "required_groups": {"scope": []},
            "mandatory_conditions": {"when": []},
        },
        "claims": [{"citations": ["S1"]}],
        "structural_checks": [{"unknown_citations": []}],
    }
    verdict = Verdict(
        label="direct",
        reason="The cited passage directly supports the statement.",
        required_groups=["scope"],
        mandatory_conditions=["when"],
    )
    assert grade(item, [verdict])["answer_correct"]
    abstain = grade(item, [verdict], set())
    assert abstain["abstained"] and abstain["groundedness"] is None
    assert (
        abstain["required_answer_coverage"]
        == abstain["required_condition_coverage"]
        == 0
    )


def test_legacy_claim_units_distinguish_explicit_evidence_gap():
    status, claims, gaps = units(
        {
            "validated": {
                "answer": "Use an approved algorithm. The evidence does not give a key length.",
                "citation_ids": ["S1"],
                "insufficient_context": False,
            }
        }
    )
    assert status == "partial" and len(claims) == len(gaps) == 1
    assert claims[0].citations == ("S1",)


def test_isolated_baseline_distinguishes_provider_failure_from_insufficiency():
    calls = []

    def generate(mode, request):
        calls.append((mode, request))
        return {"failure": "timeout"}

    config = ReliableConfig(generation_mode="control")
    for returned, expected in zip(
        ([], [document()]), ("insufficient", "unavailable"), strict=True
    ):
        result = ReliableRAG(
            SimpleNamespace(
                retrieve=lambda q, docs=returned: SimpleNamespace(documents=docs)
            ),
            generate,
            config,
        ).answer("Retention?")
        assert result.status == expected
    assert len(calls) == 1
