"""Verify frozen rankings, production fingerprints and a live development smoke."""

import argparse
from contextlib import closing

from app.cache.plan_cache import _redis_client, get_or_create_plan
from app.ingestion.corpus import CORPUS_ROOT
from app.models.plan import Plan, QueryType
from app.observability.tracing import query_trace
from app.retriever.retriever import execute_plan
from eval.evidence_mapping import map_result, pinned_reader, verify_mapping
from eval.evidence_metrics import evaluate
from eval.final_evaluation.protocol import OUTPUT, historical_inventory, load
from eval.final_evaluation.provider import Inference
from eval.rag_reliability.generation import prepare
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.run_eval import static_plan
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import StaticRetriever, open_tokenizer
from eval.static_retrieval.common import (
    checkpoint,
    client,
    development,
    offline,
    production_state,
    read_checkpoint,
)

STATIC_CONFIG = STUDY / "c-frozen/selected.json"


def run(free_confirmed):
    offline()
    values, key = load()
    target = OUTPUT / "b-preflight.json"
    if target.exists():
        if read_checkpoint(target)["protocol_sha256"] != key:
            raise ValueError("Preflight belongs to a different protocol.")
        return
    inventory = historical_inventory()
    if content_fingerprint(inventory) != values["historical_inventory_sha256"]:
        raise ValueError("Historical results changed before evaluation.")
    with closing(client()) as qdrant:
        before = production_state(qdrant)
    if before != values["preflight_production_snapshot"]:
        raise ValueError(
            "Production fingerprint differs from the archived verification."
        )
    dev = development()
    verify_mapping(dev.dataset, dev.mappings, pinned_reader(CORPUS_ROOT))
    retriever = StaticRetriever.open(config_path=STATIC_CONFIG)
    chosen = sorted(dev.dataset.queries)[0]
    for qid, query in sorted(dev.dataset.queries.items()):
        saved = read_checkpoint(STUDY / "c-frozen/queries" / f"{qid}.json.gz")
        result = retriever.retrieve(query.question)
        if (
            [doc.id for doc in result.documents] != saved["final_ids"]
            or [list(pair) for pair in result.child_ranking] != saved["child_ranking"]
            or [list(pair) for pair in result.parent_ranking] != saved["parent_ranking"]
        ):
            raise ValueError(f"Frozen BM25 development rank differs for {qid}.")
    count = open_tokenizer(retriever.config)
    question = dev.dataset.queries[chosen].question
    calls = Inference(free_confirmed=free_confirmed)
    ns = f"finalv1:{key[:16]}:smoke"
    try:
        if not calls.models():
            raise ValueError("Configured model absent from live model list.")
        classified = calls.classify("smoke-classification", question)
        if classified.get("failure"):
            raise ValueError(f"Classifier smoke failed: {classified['failure']}")
        kind = QueryType(classified["validated"]["query_type"])
        planned = calls.plan("smoke-planning", kind.value, question)
        if planned.get("failure"):
            raise ValueError(f"Planner smoke failed: {planned['failure']}")
        plan = Plan.model_validate(planned["validated"])
        with query_trace(None):
            cache_plan, first_hit = get_or_create_plan(
                kind, question, namespace=ns, planner=lambda *_: plan
            )
            _, second_hit = get_or_create_plan(
                kind, question, namespace=ns, planner=lambda *_: plan
            )
        if cache_plan != plan or first_hit or not second_hit:
            raise ValueError("Cold and warm experimental cache smoke differ.")
        smoke = {
            "A": execute_plan(static_plan(), question),
            "B": execute_plan(plan, question),
            "C": execute_plan(cache_plan, question),
            "D": retriever.retrieve(question).documents,
        }
        if not all(smoke.values()) or [doc.id for doc in smoke["B"]] != [
            doc.id for doc in smoke["C"]
        ]:
            raise ValueError("Development smoke retrieval differs or has no inputs.")
        for docs in (smoke["A"], smoke["B"], smoke["C"]):
            for doc in docs:
                map_result(doc, dev.mappings, count)
        result = calls.generate("smoke-generation", prepare(question, smoke["D"]))
        if result.get("failure"):
            raise ValueError(f"Generation smoke failed: {result['failure']}")
    finally:
        calls.close()
        _redis_client().delete(*(f"{ns}:{kind.value}" for kind in QueryType))
    sample = next(
        query for query in dev.dataset.queries.values() if query.required_conditions
    )
    clauses = {
        cid: unit.clauses[cid] for cid, unit in dev.dataset.clause_units().items()
    }
    condition = evaluate(sample, clauses, [], 5)["completeness"][
        "required_condition_coverage"
    ]
    if (
        condition["denominator"] != len(sample.required_conditions)
        or condition["numerator"] != 0
    ):
        raise ValueError(
            "Required-condition denominator is not fixed to the annotations."
        )
    checkpoint(
        target,
        {
            "protocol_sha256": key,
            "production": before,
            "historical_files": len(inventory),
            "development_bm25_exact_matches": len(dev.dataset.queries),
            "smoke_dev_query": chosen,
            "retrieval_counts": {
                arm: len(documents) for arm, documents in smoke.items()
            },
            "smoke_classification_plan_and_answer": "validated",
            "cache_cold_then_warm": True,
            "quota_headers": result["rate_headers"],
            "condition_zero_evidence_fixture": condition,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-plan-confirmed", action="store_true")
    run(parser.parse_args().free_plan_confirmed)
