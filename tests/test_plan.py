from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.models.plan import Plan, PlanDecision, QueryType, SearchMode

DECISION = {"doc_subset": ["asvs", "cheatsheets"], "top_k": 6, "search_mode": "mmr"}


@pytest.mark.parametrize(
    "sources", [["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"]]
)
@pytest.mark.parametrize("mode", list(SearchMode))
def test_schema_accepts_document_sources_and_retains_hybrid(
    sources: list[str], mode: SearchMode
) -> None:
    decision = PlanDecision(doc_subset=sources, top_k=3, search_mode=mode)
    assert decision.doc_subset == sources
    assert decision.search_mode is mode
    assert set(decision.model_dump()) == {"doc_subset", "top_k", "search_mode"}


@pytest.mark.parametrize(
    "changes",
    [
        {"doc_subset": []},
        {"doc_subset": ["asvs", "asvs"]},
        {"doc_subset": ["web"]},
        {"doc_subset": ["asvs", "cheatsheets", "asvs"]},
        {"doc_subset": "asvs"},
        {"top_k": 2},
        {"top_k": 9},
        {"top_k": "4"},
        {"top_k": 4.0},
        {"top_k": True},
        {"search_mode": "keyword"},
        {"query_type": "policy"},
        {"keywords": ["csrf"]},
    ],
)
def test_invalid_plan_decisions(changes: dict) -> None:
    with pytest.raises(ValidationError):
        PlanDecision.model_validate(DECISION | changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"created_at": datetime(2026, 11, 30)},
        {"created_at": "2026-11-30T12:00:00"},
        {"created_at": datetime(2026, 11, 30, tzinfo=timezone(timedelta(hours=1)))},
        {"created_at": "2026-11-30T12:00:00+05:30"},
        {"created_at": 1796040000},
        {"query_type": "unknown"},
        {"unexpected": True},
    ],
)
def test_invalid_full_plans(changes: dict) -> None:
    values = DECISION | {
        "query_type": "comparison",
        "created_at": datetime(2026, 11, 30, tzinfo=UTC),
    }
    with pytest.raises(ValidationError):
        Plan.model_validate(values | changes)


def test_json_round_trip_preserves_creation_time_and_types() -> None:
    created = datetime(2026, 11, 30, 12, 0, 0, 456, tzinfo=UTC)
    plan = Plan(**DECISION, query_type=QueryType.COMPARISON, created_at=created)

    raw = plan.model_dump_json()
    restored = Plan.model_validate_json(raw)

    assert restored == plan
    assert restored.query_type is QueryType.COMPARISON
    assert restored.search_mode is SearchMode.MMR
    assert restored.created_at == created
    assert restored.created_at.utcoffset() == timedelta(0)
