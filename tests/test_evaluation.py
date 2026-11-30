from math import log2
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from app.models.plan import QueryType
from app.models.query import SourceReference
from eval import replay, report, run_eval
from eval.metrics import retrieval_scores


def test_frozen_questions_validate_and_duplicate_ids_fail(tmp_path):
    dataset = run_eval.load_dataset()
    assert len(dataset) == 25 and len({item.id for item in dataset}) == 25
    path = tmp_path / "dataset.yaml"
    contents = run_eval.DATASET.read_text(encoding="utf-8")
    path.write_text(contents.replace("policy-02", "policy-01"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate annotation"):
        run_eval.load_dataset(path)


def test_retrieval_metrics_at_actual_and_common_cutoff():
    actual = retrieval_scores(["wrong", "one", "two"], ["one", "two", "three"])
    assert actual["recall"] == pytest.approx(2 / 3)
    assert actual["precision"] == pytest.approx(2 / 3)
    assert actual["mrr"] == 0.5 and actual["hit"] == 1
    assert actual["ndcg"] == pytest.approx(
        (1 / log2(3) + 0.5) / (1 + 1 / log2(3) + 0.5)
    )
    assert (
        retrieval_scores(["wrong", "one", "two"], ["one", "two", "three"], 5)[
            "precision"
        ]
        == 0.4
    )
    assert retrieval_scores([], ["one"])["recall"] == 0
    assert all(value is None for value in retrieval_scores(["one"], []).values())


def test_missing_token_usage_is_counted_separately():
    measured = {"usage": {"total": 0}, "cost": {"total": 0}}
    missing = {"usage": {}, "cost": {}}
    assert report.token_cost([measured]) == (0, 0, 0, 0)
    assert report.token_cost([measured, missing]) == (0, 0, 1, 1)


def test_counterbalanced_order_and_warm_pass():
    dataset = run_eval.load_dataset()
    first = run_eval.build_schedule(dataset, run_eval.SYSTEMS, 12, 2, "cold-warm")
    assert first == run_eval.build_schedule(
        dataset, run_eval.SYSTEMS, 12, 2, "cold-warm"
    )
    assert first != run_eval.build_schedule(
        dataset, run_eval.SYSTEMS, 13, 2, "cold-warm"
    )
    assert len(first) == 200
    for start in range(0, 75, 3):
        assert len({job["id"] for job in first[start : start + 3]}) == 1
        assert {job["system"] for job in first[start : start + 3]} == set(
            run_eval.SYSTEMS
        )
    assert len({job["id"] for job in first[75:100]}) == 25
    assert all(
        job["phase"] == "warm" and job["system"] == "pretrieve" for job in first[75:100]
    )


@pytest.mark.parametrize("system", run_eval.SYSTEMS)
def test_baselines_only_call_their_stages(monkeypatch, system):
    question = run_eval.load_dataset()[0]
    plan = run_eval.static_plan().model_copy(update={"query_type": QueryType.POLICY})
    source = SourceReference(
        citation_id="S1",
        source="asvs",
        file="doc.md",
        section_title="Rule",
        chunk_id=str(question.relevant_chunks[0]),
    )
    document = Document(
        page_content="test", metadata=source.model_dump(exclude={"citation_id"})
    )
    classifier = Mock(return_value=QueryType.POLICY)
    planner = Mock(return_value=plan)
    cached = Mock(return_value=(plan, True))
    retriever = Mock(return_value=[document])
    generator = Mock(return_value=("Conclusion [S1]", [source]))
    monkeypatch.setattr(run_eval, "classify", classifier)
    monkeypatch.setattr(run_eval, "decide_plan", planner)
    monkeypatch.setattr(run_eval.plan_cache, "get_or_create_plan", cached)
    monkeypatch.setattr(run_eval, "execute_plan", retriever)
    monkeypatch.setattr(run_eval, "generate_answer", generator)
    result = run_eval.execute(question, system, "groq", "pretrieve:eval:test")
    assert result["citation_valid"] and result["retrieval"]["actual"]["recall"] == 1
    assert result["cache_hit"] == (True if system == "pretrieve" else None)
    assert classifier.call_count == (system != "static")
    assert planner.call_count == (system == "dynamic")
    assert cached.call_count == (system == "pretrieve")
    if cached.called:
        assert cached.call_args.kwargs["namespace"] == "pretrieve:eval:test"
    if system == "static":
        assert retriever.call_args.args[0].doc_subset == ["asvs", "cheatsheets"]
        assert retriever.call_args.args[0].top_k == 5
    assert generator.call_args.kwargs["provider"] == "groq"


def test_failed_classification_has_no_prediction(monkeypatch):
    monkeypatch.setattr(run_eval, "classify", Mock(side_effect=RuntimeError("private")))
    question = run_eval.load_dataset()[0]
    row = run_eval.execute(question, "dynamic", "groq", "not-used")
    row["job"] = {"id": question.id}
    results = report.classification_scores([row], {question.id: "policy"})
    assert results["accuracy_returned"] is None and results["failed"] == 1
    assert results["matrix"]["policy"]["failed"] == 1
    assert row["failure"] == {"stage": "classification", "category": "RuntimeError"}
    assert "private" not in str(row)


def test_checkpoint_recovery_does_not_accept_data_drift(tmp_path):
    path = tmp_path / "run.json"
    job = {"system": "static", "id": "derive"}
    config = {"schedule": [job], "dataset_sha256": "frozen"}
    checkpoint = run_eval.read_or_create(path, config, False)
    checkpoint["rows"].append({"job": job})
    run_eval.atomic_json(path, checkpoint)
    path.with_suffix(".tmp").write_text("{", encoding="utf-8")
    assert run_eval.read_or_create(path, config, True) == checkpoint
    with pytest.raises(ValueError, match="configuration"):
        run_eval.read_or_create(path, config, False)
    with pytest.raises(ValueError, match="changed"):
        run_eval.read_or_create(path, config | {"dataset_sha256": "changed"}, True)


def test_reconcile_only_touches_the_evaluation_namespace():
    run_id = str(uuid4())
    prefix = run_eval.namespace(run_id, 0)
    plan = run_eval.static_plan()
    known = f"{prefix}:{plan.query_type.value}"
    orphan = f"{prefix}:policy"
    values = {"plan:definition": b"production", orphan: b"unfinished"}
    redis = Mock()
    redis.get.side_effect = values.get
    redis.set.side_effect = values.__setitem__
    redis.delete.side_effect = values.pop
    checkpoint = {
        "run_id": run_id,
        "config": {"systems": ["pretrieve"], "repetitions": 1},
        "rows": [
            {
                "job": {"system": "pretrieve", "rep": 0},
                "plan": plan.model_dump(mode="json"),
            }
        ],
    }
    run_eval.reconcile_cache(redis, checkpoint)
    assert values == {
        "plan:definition": b"production",
        known: plan.model_dump_json().encode(),
    }


def test_plan_replay_uses_the_first_fresh_plan_for_each_order(monkeypatch):
    questions = run_eval.load_dataset()
    plan = run_eval.static_plan()
    fresh = [
        {
            "job": {"id": question.id, "system": "dynamic", "phase": "cold", "rep": 0},
            "classified": plan.query_type.value,
            "plan": plan.model_dump(mode="json"),
        }
        for question in questions
    ]
    checkpoint = {
        "rows": fresh,
        "run_id": "source",
        "config": {"dataset_sha256": "fixed", "fingerprint": "fixed"},
    }
    retrieval = Mock(return_value=[])
    monkeypatch.setattr(replay, "execute_plan", retrieval)
    result = replay.replay(checkpoint, questions, [12, 13])
    first, second = result["orders"]
    for order in (first, second):
        assert all(row["creator"] == order["rows"][0]["id"] for row in order["rows"])
    assert first["rows"][0]["creator"] != second["rows"][0]["creator"]
    assert retrieval.call_count == 50


def test_report_rejects_mixed_provider(tmp_path):
    path = tmp_path / "run.json"
    job = {"system": "static", "id": "example"}
    record = {
        "type": "generation",
        "model": "other",
        "metadata": {"provider": "gemini"},
    }
    run_eval.atomic_json(
        path,
        {
            "config": {
                "schedule": [job],
                "dataset_sha256": run_eval.file_hash(run_eval.DATASET),
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
            },
            "rows": [{"job": job, "observations": [record]}],
        },
    )
    with pytest.raises(ValueError, match="mixture"):
        report.read_results(path)
