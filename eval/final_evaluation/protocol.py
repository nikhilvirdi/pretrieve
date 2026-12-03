"""Freeze the final comparison without opening any holdout artifacts."""

from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path

from app.classifier.classifier import PROMPT as CLASSIFIER
from app.models.plan import Classification, PlanDecision
from app.planning.planner import PROMPT as PLANNER
from eval.rag_reliability.generation import Request, messages
from eval.rag_reliability.live import MAX_COMPLETION, MODEL
from eval.rag_reliability.retrieval import OUTPUT as RELIABILITY
from eval.retrieval_study.freeze_static import frozen_manifest
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.common import ROOT, checkpoint, development, read_checkpoint

OUTPUT = ROOT / "results/final-evaluation"
SEED = 202612031
ORDER_SEEDS = (202612032, 202612033)
ARMS = ("A", "B", "C", "D")
COMPARISONS = (("C", "B"), ("C", "A"), ("D", "A"), ("D", "C"))
MATCHED_CAP = 600
MAX_REQUESTS = 283  # Three smoke calls, at most 240 routing calls, 40 answers.
ANSWER_PER_INTENT = 2
DAILY_RESERVE = 190_000
MINUTE_RESERVE = 7_600
MATCHED_K = 5


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def historical_inventory() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): sha(path)
        for path in sorted((ROOT / "results").rglob("*"))
        if path.is_file() and OUTPUT not in path.parents
    }


def freeze() -> None:
    directory = OUTPUT / "a-protocol"
    if (directory / "manifest.json").exists():
        load()
        return
    dev = development()
    frozen = frozen_manifest(STUDY / "c-frozen")
    selected = read_checkpoint(RELIABILITY / "h-recommendation/manifest.json")
    route = read_checkpoint(
        ROOT / "results/retrieval-routing/g-recommendation/selected.json"
    )
    original = read_checkpoint(ROOT / "results/static-retrieval/a-dev/manifest.json")
    if not (route == frozen["contract"] == selected["retrieval"]):
        raise ValueError("Static retrieval selections differ.")
    if selected["generation"]["mode"] != "control":
        raise ValueError("The selected answer stage is not the original control.")
    dense = original["settings"]["production-static"]
    if dense != {
        "candidate_depth": 20,
        "depth": 5,
        "diversity": 0.5,
        "mode": "similarity",
        "sources": ["asvs", "cheatsheets"],
    }:
        raise ValueError("Historical dense settings differ.")
    inventory = historical_inventory()
    code = (
        "app/classifier/classifier.py",
        "app/planning/planner.py",
        "app/models/plan.py",
        "app/cache/plan_cache.py",
        "app/retriever/retriever.py",
        "app/llm/generator.py",
        "app/llm/llm_router.py",
        "eval/rag_reliability/generation.py",
        "eval/evidence_metrics.py",
        "eval/rag_reliability/claims.py",
        "eval/final_evaluation/protocol.py",
        "uv.lock",
    )
    checkpoint(directory / "historical-sha256.json", inventory)
    values = {
        "version": 1,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "development": dev.provenance,
        "preflight_production_snapshot": original["production_before"],
        "frozen_bm25_manifest_sha256": content_fingerprint(frozen),
        "prior_selected_rag_sha256": content_fingerprint(selected),
        "historical_inventory_sha256": content_fingerprint(inventory),
        "code_sha256": {name: sha(ROOT.parent / name) for name in code},
        "runtime": retrieval_runtime()
        | {
            "warmup": "Dev smoke; use pinned local model with current Qdrant transport, persistent connection pool and native MMR."
        },
        "arms": {
            "A": {
                "name": "Original Static RAG",
                "retrieval": dense,
                "context": "All returned original chunks, no extra token cap.",
            },
            "B": {
                "name": "Original Dynamic RAG",
                "retrieval": "Fresh five-type classification and fresh plan per request; native Qdrant over original chunks; original source/depth/mode, no extra cap.",
            },
            "C": {
                "name": "Original Pretrieve",
                "retrieval": "Fresh five-type classification; original get_or_create_plan with persistent JSON keys, validation, lease and NX publish, fresh evidence and answer. Same native Qdrant settings as B, no extra cap.",
            },
            "D": {
                "name": "Optimized Static RAG",
                "retrieval": route,
                "context": "Enriched child BM25, first ranked child per parent, whole ranked parent prefix.",
            },
        },
        "generation": selected["generation"]
        | {
            "max_output_tokens": MAX_COMPLETION,
            "timeout_seconds": 20,
            "prompt_messages": [
                message.content
                for message in messages(
                    "control", Request("{context}", [])
                ).to_messages()
            ],
            "strict_json_schema": True,
            "empty_context": "Local evidence abstention without provider call.",
        },
        "classification": {
            "provider": "groq",
            "model": MODEL,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_output_tokens": 256,
            "strict_json_schema": True,
            "timeout_seconds": 20,
            "prompt_messages": [
                message.prompt.template for message in CLASSIFIER.messages
            ],
            "schema": Classification.model_json_schema(),
        },
        "planning": {
            "provider": "groq",
            "model": MODEL,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_output_tokens": 256,
            "strict_json_schema": True,
            "timeout_seconds": 20,
            "prompt_messages": [
                message.prompt.template for message in PLANNER.messages
            ],
            "schema": PlanDecision.model_json_schema(),
            "reject": "hybrid",
        },
        "execution": {
            "seed": SEED,
            "primary_queries": "Sort identifiers then shuffle with Python Random(SEED).",
            "rotation": "Rotate A/B/C/D by shuffled query ordinal modulo four. Preflight calls precede holdout release.",
            "generation_subset": "Before outcomes: two IDs per frozen intent via Python Random(SEED+1). Iterate intents and IDs in sorted order and sample without replacement. Generate on native context immediately after retrieval for all selected arms; full 240-generation design does not fit a bounded single Free-plan run with routing.",
            "answer_per_intent": ANSWER_PER_INTENT,
            "candidate_probes": "Same-scope dense top-20 witness for historical arms, excluded from primary request timings. Native MMR does not expose internal candidate ranks. D logs children and deduplicated parents.",
            "matched_budget": {
                "content_tokens": MATCHED_CAP,
                "maximum_passages": MATCHED_K,
                "policy": "Take whole native returned prefix under both ceilings, stop at first overflow. Report actual quota used; no broader rerun or shared depth assumption.",
            },
            "cache": "Cold at primary start. Separate local prefix finalv1:<protocol-digest>:primary; no TTL. Never read or modify production keys. On resume verify stored values against recorded creator plans. Seed no keys from held-out gold. Persist creator query IDs and actual timestamps.",
            "order_sensitivity": {
                "seeds": ORDER_SEEDS,
                "policy": "Replay B recorded labels/plans as first writers by query type, fresh dense retrieval per query. Also replay warm with primary first-writer plans and B labels. Keep timing separate from live end-to-end.",
            },
        },
        "provider_budget": {
            "max_completion_requests": MAX_REQUESTS,
            "smoke": 3,
            "max_generation": 40,
            "minute_projected_tokens": MINUTE_RESERVE,
            "daily_projected_tokens": DAILY_RESERVE,
            "retries": 0,
            "fallback": None,
            "quota_source": "https://console.groq.com/docs/rate-limits",
            "price_source": "https://console.groq.com/docs/model/openai/gpt-oss-120b",
            "usd_per_million": {"input": 0.15, "output": 0.60},
            "paid_expenditure": "Zero on existing user-confirmed Free plan. List estimates exclude usage that the provider did not report.",
            "pacing": "Pace one synchronous request at a time on projected tokens, reconcile against actual known usage, checkpoint reservations. Report throttle wait separately. On authorization, access or rate-limit failure pause later provider calls. Resume only within the same protocol and without retrying failed cells.",
        },
        "analysis": {
            "primary_contrasts": COMPARISONS,
            "primary_metrics": [
                "evidence_recall",
                "required_condition_coverage",
                "active_e2e_ms",
                "required_answer_coverage",
            ],
            "ranking_units": "Use stable evidence-group completion rank (anchored NDCG/MRR). Report conventional passage precision bounds with judgment coverage and unit caveat; do not compare passage NDCG/MRR across representations.",
            "supplementary_judgments": "Freeze outputs first, pool rank-blind query/passage pairs from all arms, verify all common anchors mechanically and retain unknowns. Authority-rule negatives separate. Semantic review if feasible. Unknown precision bounded between no additional relevant passages and all unknowns relevant. Recall conditional on fixed annotated evidence.",
            "grouped_inference": "Use connected groups by frozen family or reused evidence clause; paired cluster bootstrap 95% intervals and paired cluster sign permutation with Holm across predefined contrasts and primary metrics. Point estimates query-weighted. Report standardized paired effects where defined.",
            "minimum_practical": {
                "retrieval_recall_gain_pp": 5,
                "max_required_condition_loss_pp": 5,
                "cache_planner_work_reduction_percent": 50,
                "latency_gain_percent": 10,
                "max_answer_coverage_loss_pp": 5,
                "min_valid_review_pairs": 8,
            },
            "missing": "Treat failed stages as missing quality, report common-valid quality and coverage where failed/abstained attempts carry zero credit. Do not impute usage, latencies or semantic verdicts. Abstention grounds/hallucinates no claim. Mark insufficient samples inconclusive.",
            "review": "Reuse blinded claim rubric and obligations. Model-assisted with recorded provenance unless independent human judgments are available. Report all attempt outcomes independently of verdict coverage.",
            "latency": "Warm holdout run with current transports. Active elapsed for classification, cache, native retrieval and generation excluding quota waits, supplemental candidate probes and checkpoint writes. Record throttle wait and wall elapsed separately. Historical timings remain separate.",
            "privacy": "Disable automatic LangSmith tracing and use only local observations. Groq receives input required for inference. No annotations or gold data in inference requests.",
        },
    }
    checkpoint(directory / "protocol.json", values)
    checkpoint(
        directory / "manifest.json", {"protocol_sha256": content_fingerprint(values)}
    )


def load() -> tuple[dict, str]:
    directory = OUTPUT / "a-protocol"
    values = read_checkpoint(directory / "protocol.json")
    key = content_fingerprint(values)
    if read_checkpoint(directory / "manifest.json")["protocol_sha256"] != key:
        raise ValueError("Protocol fingerprint differs.")
    if any(
        sha(ROOT.parent / name) != digest
        for name, digest in values["code_sha256"].items()
    ):
        raise ValueError("Frozen implementation fingerprint differs.")
    return values, key


if __name__ == "__main__":
    freeze()
