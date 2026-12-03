"""Replay predeclared cache orders using recorded plans and fresh local retrieval."""

import random
from collections import Counter
from time import perf_counter

from app.models.plan import Plan
from app.retriever.retriever import execute_plan
from eval.evidence_mapping import RankedChunk
from eval.evidence_metrics import evaluate
from eval.final_evaluation.preflight import STATIC_CONFIG
from eval.final_evaluation.protocol import ORDER_SEEDS, OUTPUT, load
from eval.final_evaluation.release import package
from eval.final_evaluation.retrieval_scores import inputs, inventory
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import load_config, open_tokenizer
from eval.static_retrieval.common import checkpoint, offline, read_checkpoint

CACHE = OUTPUT / "g-cache"


def replay():
    offline()
    _, key = load()
    holdout = package(key)
    captured, _, manifest = inputs()
    count = open_tokenizer(load_config(STATIC_CONFIG))
    warm = {
        row["classified"]: {"creator": row["cache_creator"], "plan": row["plan"]}
        for row in captured.values()
        if row["arm"] == "C" and row["cache_hit"] is False and row["plan"]
    }
    dynamic = {row["query"]: row for row in captured.values() if row["arm"] == "B"}
    cases = sorted(dynamic)
    orders = {
        f"cold-{seed}": random.Random(seed).sample(cases, len(cases))
        for seed in ORDER_SEEDS
    }
    orders["warm-primary"] = read_checkpoint(OUTPUT / "c-holdout-release.json")[
        "ordered_questions"
    ]
    ids = set()
    rows = {}
    for run, order in orders.items():
        fixed_warm = run == "warm-primary"
        current = dict(warm) if fixed_warm else {}
        for qid in order:
            baseline = dynamic[qid]
            pred = baseline["classified"]
            hit = pred in current
            if not hit and pred and baseline["plan"] and not fixed_warm:
                current[pred] = {"creator": qid, "plan": baseline["plan"]}
            stored = current.get(pred)
            name = f"{run}-{qid}"
            path = CACHE / "rows" / f"{name}.json"
            if path.exists():
                row = read_checkpoint(path)
                if row["stored"] != stored or row["hit"] != hit:
                    raise ValueError(f"Cache replay drift for {name}.")
            else:
                row = {
                    "order": run,
                    "query": qid,
                    "classification": pred,
                    "hit": hit,
                    "stored": stored,
                    "compared_dynamic_plan": baseline["plan"],
                    "retrieval_ms": None,
                    "documents": None,
                    "failure": None
                    if stored
                    else "no_recorded_classification_or_plan_for_key",
                    "recorded_b_planning_ms": baseline["duration_ms"].get("planning"),
                    "recorded_b_planning_tokens": (
                        baseline["stages"].get("planning") or {}
                    )
                    .get("usage", {})
                    .get("total"),
                }
                if stored is not None:
                    start = perf_counter()
                    try:
                        docs = execute_plan(
                            Plan.model_validate(stored["plan"]),
                            holdout.dataset.queries[qid].question,
                        )
                        row["retrieval_ms"] = (perf_counter() - start) * 1000
                        row["documents"] = [
                            {
                                "id": doc.metadata["chunk_id"],
                                "text": doc.page_content,
                                "tokens": count(doc.page_content),
                            }
                            for doc in docs
                        ]
                    except Exception as error:
                        row["failure"] = type(error).__name__
                checkpoint(path, row)
            rows[name] = row
            ids.update(doc["id"] for doc in row["documents"] or [])
    passages, mappings, tokens, _, _ = inventory(holdout, ids)
    clauses = {
        name: unit.clauses[name]
        for name, unit in holdout.dataset.clause_units().items()
    }
    score = {}
    for name, row in rows.items():
        matched = row["documents"]
        if matched is None:
            score[name] = None
            continue
        for doc in matched:
            if (
                doc["text"] != passages[doc["id"]].text
                or doc["tokens"] != tokens[doc["id"]]
            ):
                raise ValueError(
                    "Replayed passage text differs from source reconstruction."
                )
        rank = [
            RankedChunk(
                doc["id"],
                doc["tokens"],
                tuple(mappings[doc["id"]].fragments),
                mappings[doc["id"]].span,
            )
            for doc in matched
        ]
        score[name] = evaluate(
            holdout.dataset.queries[row["query"]], clauses, rank, max(1, len(rank))
        )["metrics"]
    counts = {}
    for run in orders:
        trials = [row for row in rows.values() if row["order"] == run]
        hits = [row for row in trials if row["hit"]]
        counts[run] = {
            "attempts": len(trials),
            "retrieved": sum(row["documents"] is not None for row in trials),
            "cache_hits": len(hits),
            "cache_hits_with_b_planner_measurement": sum(
                row["recorded_b_planning_ms"] is not None for row in hits
            ),
            "hit_b_planner_ms_sum": sum(
                row["recorded_b_planning_ms"] or 0 for row in hits
            ),
            "hit_b_known_planner_tokens_sum": sum(
                row["recorded_b_planning_tokens"] or 0 for row in hits
            ),
            "cache_hit_types": Counter(row["classification"] for row in hits),
            "creator_queries": sorted(
                {row["stored"]["creator"] for row in trials if row["stored"]}
            ),
        }
    checkpoint(CACHE / "per-query-metrics.json.gz", score)
    checkpoint(
        CACHE / "manifest.json",
        {
            "protocol_sha256": key,
            "native_sha256": manifest["native_sha256"],
            "cache_replays_sha256": content_fingerprint(rows),
            "query_orders": orders,
            "counts": counts,
            "scope": "Recorded B classifications and plans. Fresh Qdrant retrieval. No provider work, end-to-end latency measurement, Redis or gold-driven initialization. Planner work sums are component accounting only.",
        },
    )


if __name__ == "__main__":
    replay()
