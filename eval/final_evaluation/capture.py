"""Capture native retrieval and the predeclared live generation subset."""

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from time import perf_counter

from langchain_core.documents import Document
from qdrant_client import models

from app.cache.plan_cache import _redis_client, get_or_create_plan
from app.ingestion.ingest import COLLECTION, SOURCE_FIELD
from app.llm.generator import INSUFFICIENT_CONTEXT
from app.models.plan import Plan, QueryType
from app.observability.tracing import capture_observations, query_trace
from app.retriever.retriever import _embeddings, _resources, execute_plan
from eval.final_evaluation.preflight import STATIC_CONFIG
from eval.final_evaluation.protocol import OUTPUT, load
from eval.final_evaluation.provider import Inference
from eval.final_evaluation.release import RELEASE, package
from eval.rag_reliability.generation import prepare
from eval.run_eval import static_plan
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import StaticRetriever, open_tokenizer
from eval.static_retrieval.common import checkpoint, offline, read_checkpoint

RAW = OUTPUT / "native"


class StopArm(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason


def namespace(key):
    return f"finalv1:{key[:16]}:primary"


def read_rows():
    return {path.stem: read_checkpoint(path) for path in sorted(RAW.glob("*.json"))}


@contextmanager
def timed(times, stage):
    start = perf_counter()
    try:
        yield
    finally:
        times[stage] = (perf_counter() - start) * 1000


def request_call(result, stages, stage):
    stages[stage] = result
    if result.get("failure"):
        raise StopArm(result["failure"])
    return result["validated"]


def native(
    arm, qid, question, subset, provider, retriever, count: Callable, cache_ns, creators
):
    result = {
        "query": qid,
        "arm": arm,
        "generation_selected": subset,
        "cache_hit": None,
        "cache_creator": None,
        "classified": None,
        "plan": None,
        "candidate_ranking": None,
        "parent_ranking": None,
        "documents": [],
        "source_map": None,
        "question_sha256": content_fingerprint(question),
        "failure": None,
    }
    times, stages = {}, {}
    plan, context_docs = None, None
    state = "classification"
    start = perf_counter()
    with query_trace(None), capture_observations() as observations:
        try:
            if arm in ("B", "C"):
                decision = request_call(
                    provider.classify(f"{qid}-{arm}-classification", question),
                    stages,
                    state,
                )
                kind = QueryType(decision["query_type"])
                result["classified"] = kind.value
                state = "planning"

                def create(*_):
                    record = provider.plan(
                        f"{qid}-{arm}-planning", kind.value, question
                    )
                    return Plan.model_validate(request_call(record, stages, "planning"))

                if arm == "B":
                    plan = create()
                else:
                    state = "cache"
                    with timed(times, state):
                        plan, hit = get_or_create_plan(
                            kind, question, namespace=cache_ns, planner=create
                        )
                    result["cache_hit"] = hit
                    hit_origin = creators.get(kind)
                    if hit_origin is None:
                        pending = provider.read(f"{qid}-C-planning")
                        if hit and (
                            not pending
                            or pending["validated"] != plan.model_dump(mode="json")
                        ):
                            raise StopArm("unknown_cache_creator")
                        hit_origin = qid
                        creators[kind] = qid
                        if hit:
                            result["cache_hit"] = False
                            result["resumed_after_plan_publish"] = True
                            stages["planning"] = pending
                    result["cache_creator"] = hit_origin
            elif arm == "A":
                plan = static_plan()
            if plan is not None:
                result["plan"] = plan.model_dump(mode="json")
            state = "retrieval"
            with timed(times, state):
                if arm == "D":
                    found = retriever.retrieve(question)
                    context_docs = found.documents
                    result["candidate_ranking"] = found.child_ranking
                    result["parent_ranking"] = found.parent_ranking
                else:
                    context_docs = execute_plan(plan, question)
            result["documents"] = [
                doc.model_dump(mode="json")
                | {"content_tokens": count(doc.page_content)}
                for doc in context_docs
            ]
            if subset:
                state = "generation"
                request = prepare(question, context_docs)
                result["source_map"] = request.sources
                result["generation_request_sha256"] = content_fingerprint(
                    request.context
                )
                if context_docs:
                    response = provider.generate(f"{qid}-{arm}-generation", request)
                    stages[state] = response
                    if response.get("failure"):
                        raise StopArm(response["failure"])
                else:
                    stages[state] = {
                        "attempted": False,
                        "answer": INSUFFICIENT_CONTEXT,
                        "failure": None,
                        "validated": {
                            "insufficient_context": True,
                            "answer": "",
                            "citation_ids": [],
                        },
                    }
        except StopArm as error:
            if state == "cache" and stages.get("planning", {}).get("failure"):
                state = "planning"
            result["failure"] = {"stage": state, "reason": error.reason}
        except Exception as error:
            if state not in {"retrieval", "cache"}:
                raise
            result["failure"] = {"stage": state, "reason": type(error).__name__}
    elapsed = (perf_counter() - start) * 1000
    throttle = sum(value.get("throttle_ms", 0) for value in stages.values())
    routing = stages.get("planning", {})
    if "cache" in times and not result.get("resumed_after_plan_publish"):
        times["cache"] = max(
            0.0,
            times["cache"]
            - (routing.get("duration_ms") or 0)
            - routing.get("throttle_ms", 0),
        )
    times.update({name: value.get("duration_ms") for name, value in stages.items()})
    active = sum(value for value in times.values() if value is not None)
    return result | {
        "stages": stages,
        "duration_ms": times,
        "throttle_ms": throttle,
        "wall_ms": elapsed,
        "active_ms": active,
        "cache_observations": observations,
        "retrieval_ok": context_docs is not None,
    }


def candidate_proxy(qid, question, rows):
    scopes = {
        tuple(sorted(row["plan"]["doc_subset"]))
        for row in rows
        if row["retrieval_ok"] and row["plan"]
    }
    if not scopes:
        return {}
    store = _resources()
    start = perf_counter()
    vector = _embeddings().embed_query(question)
    embedded = (perf_counter() - start) * 1000
    result = {}
    for scope in sorted(scopes):
        selected = models.Filter(
            must=[
                models.FieldCondition(
                    key=SOURCE_FIELD, match=models.MatchAny(any=list(scope))
                )
            ]
        )
        start = perf_counter()
        hits = store.client.query_points(
            COLLECTION,
            query=vector,
            query_filter=selected,
            using=store.vector_name,
            limit=20,
            with_payload=False,
            with_vectors=False,
        ).points
        result["/".join(scope)] = {
            "rank": [(str(item.id), item.score) for item in hits],
            "proxy_query_ms": (perf_counter() - start) * 1000,
            "proxy_embedding_ms": embedded,
        }
    return {"query": qid, "scopes": result}


def run(free_confirmed):
    offline()
    _, key = load()
    data = package(key)
    schedule = read_checkpoint(RELEASE)
    if schedule["protocol_sha256"] != key or schedule["holdout"] != data.provenance:
        raise ValueError("Current holdout differs from the release checkpoint.")
    if (OUTPUT / "d-e-native-manifest.json").exists():
        return
    provider = Inference(free_confirmed=free_confirmed)
    retriever = StaticRetriever.open(config_path=STATIC_CONFIG)
    count = open_tokenizer(retriever.config)
    selected = {
        qid for ids in schedule["generation_subset_by_intent"].values() for qid in ids
    }
    cache_ns = namespace(key)
    redis = _redis_client()
    cache_keys = [f"{cache_ns}:{kind.value}" for kind in QueryType]
    records = read_rows()
    creators = {
        QueryType(row["classified"]): row["cache_creator"]
        for row in records.values()
        if row["arm"] == "C" and row["cache_creator"] is not None
    }
    for cache_key, value in zip(cache_keys, redis.mget(cache_keys), strict=True):
        kind = QueryType(cache_key.rsplit(":", 1)[1])
        expected = records.get(f"{creators.get(kind)}-C", {}).get("plan")
        if expected is None and value is not None:
            actual = Plan.model_validate_json(value).model_dump(mode="json")
            matches = [
                candidate
                for candidate in provider.directory.glob("*-C-planning.json")
                if read_checkpoint(candidate).get("validated") == actual
                and candidate.name.removesuffix("-planning.json") not in records
            ]
            if len(matches) != 1:
                raise ValueError("Unexpected existing experimental cache plan.")
        elif expected is not None and (
            value is None
            or Plan.model_validate_json(value).model_dump(mode="json") != expected
        ):
            raise ValueError(
                "Experimental cache differs from the checkpointed creator plan."
            )
    try:
        for qid in schedule["ordered_questions"]:
            question = data.dataset.queries[qid].question
            for arm in schedule["arm_order"][qid]:
                name = f"{qid}-{arm}"
                if name in records:
                    continue
                result = native(
                    arm,
                    qid,
                    question,
                    qid in selected,
                    provider,
                    retriever,
                    count,
                    cache_ns,
                    creators,
                )
                result["protocol_sha256"] = key
                checkpoint(RAW / f"{name}.json", result)
                records[name] = result
                print(
                    f"{name} {'valid retrieval' if result['retrieval_ok'] else result['failure']}",
                    flush=True,
                )
            path = OUTPUT / "candidate-proxy" / f"{qid}.json"
            if not path.exists():
                checkpoint(
                    path,
                    candidate_proxy(
                        qid, question, [records[f"{qid}-{arm}"] for arm in "ABCD"]
                    ),
                )
    finally:
        provider.close()
    checkpoint(
        OUTPUT / "d-e-native-manifest.json",
        {
            "protocol_sha256": key,
            "holdout_manifest_sha256": data.provenance["manifest_sha256"],
            "native_sha256": content_fingerprint(records),
            "native_attempts": len(records),
            "generation_selected": sorted(selected),
            "cache_namespace": cache_ns,
            "candidate_proxy_note": "Native Qdrant MMR internal candidate ranks are unavailable. This is an independent same-scope dense probe.",
        },
    )
    redis.delete(*cache_keys)


def restore_documents(row):
    return [
        Document.model_validate(
            {name: value for name, value in item.items() if name != "content_tokens"}
        )
        for item in row["documents"]
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-plan-confirmed", action="store_true")
    run(parser.parse_args().free_plan_confirmed)
