from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app import pipeline
from app.cache import plan_cache
from app.models.plan import Plan, QueryType, SearchMode
from app.models.query import SourceReference
from app.planning.planner import PlanningError


def test_cache_miss_then_hit_both_retrieve_and_generate(monkeypatch, caplog) -> None:
    query_type = QueryType.POLICY
    plan = Plan(
        query_type=query_type,
        doc_subset=["asvs"],
        top_k=4,
        search_mode=SearchMode.SIMILARITY,
        created_at=datetime.now(UTC),
    )
    redis = Mock()
    redis.get.side_effect = [None, None, plan.model_dump_json()]
    redis.eval.return_value = 1
    redis.lock.return_value.acquire.return_value = True
    monkeypatch.setattr(plan_cache, "_redis_client", lambda: redis)
    planner = Mock(return_value=plan)
    monkeypatch.setattr(plan_cache, "decide_plan", planner)
    classifier = Mock(return_value=query_type)
    monkeypatch.setattr(pipeline, "classify", classifier)
    documents = [[Document(page_content="one")], [Document(page_content="two")]]
    retrieval = Mock(side_effect=documents)
    monkeypatch.setattr(pipeline, "execute_plan", retrieval)
    source = SourceReference(
        citation_id="S1",
        source="asvs",
        file="test.md",
        section_title="Test",
        chunk_id="abc",
    )
    generation = Mock(
        side_effect=[
            ("First answer [S1].", [source]),
            ("Second answer [S1].", [source]),
        ]
    )
    monkeypatch.setattr(pipeline, "generate_answer", generation)

    first, second = "  Are tokens required?  ", "Are checks mandatory?"
    with caplog.at_level("INFO"):
        miss = pipeline.run_query(first)
        hit = pipeline.run_query(second)

    assert not miss.cache_hit and hit.cache_hit and miss.plan == hit.plan == plan
    assert miss.answer != hit.answer and miss.sources == hit.sources == [source]
    assert miss.latency_ms >= 0 and hit.latency_ms >= 0
    planner.assert_called_once_with(query_type, first)
    assert [entry.args for entry in classifier.call_args_list] == [(first,), (second,)]
    assert [entry.args for entry in retrieval.call_args_list] == [
        (plan, first),
        (plan, second),
    ]
    assert [entry.args for entry in generation.call_args_list] == [
        (first, documents[0]),
        (second, documents[1]),
    ]
    records = [record for record in caplog.records if record.msg == "query_complete"]
    assert [record.cache_hit for record in records] == [False, True]
    assert all(
        record.retrieved_chunks == 1 and record.retrieval_ms >= 0 for record in records
    )
    assert first not in caplog.text and "First answer" not in caplog.text


def test_planning_failure_stops_pipeline(monkeypatch, caplog) -> None:
    monkeypatch.setattr(pipeline, "classify", Mock(return_value=QueryType.HOWTO))
    monkeypatch.setattr(
        pipeline, "get_or_create_plan", Mock(side_effect=PlanningError("private"))
    )
    retrieval = Mock()
    monkeypatch.setattr(pipeline, "execute_plan", retrieval)

    with pytest.raises(PlanningError):
        pipeline.run_query("Example")

    retrieval.assert_not_called()
    assert "private" not in caplog.text
    assert any(
        getattr(record, "stage", None) == "plan_cache" for record in caplog.records
    )
