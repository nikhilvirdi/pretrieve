"""Run the bounded, single-provider development generation comparison."""

import argparse
import random
from collections import defaultdict
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, sleep, time

from groq import DefaultHttpxClient
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langsmith import tracing_context

from app.config import Settings
from app.observability.tracing import (
    HTTP_HOOKS,
    capture_observations,
    provider_attempt,
    query_trace,
)
from eval.rag_reliability.generation import (
    Request,
    messages,
    prepare,
    render,
    schema,
    validate_output,
)
from eval.rag_reliability.retrieval import ARMS, OUTPUT
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.retrieval_study.static_validation import read_passages
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.common import (
    SEED,
    checkpoint,
    development,
    read_checkpoint,
    replay_checkpoint,
)

MODEL = "openai/gpt-oss-120b"
MAX_REQUESTS = 40
MAX_COMPLETION = 768
MODES = {
    "d": [(name, "control") for name in ARMS],
    "e": [("frozen-bm25", "evidence-prompt"), ("frozen-bm25", "grounded")],
}
POLICY = {
    "maximum_requests": MAX_REQUESTS,
    "seed": SEED,
    "repetitions": 1,
    "retries": 0,
    "fallback": None,
    "temperature": 0,
    "reasoning_effort": "low",
    "max_output_tokens": MAX_COMPLETION,
    "sampling": "Two questions per intent, one complete and one incomplete frozen BM25 context where available. Seeded selection before generation. The 50-question retrieval study and 10-question generation subset have different failure prevalences.",
    "primary": [
        "unsupported_or_contradicted_claim_fraction",
        "required_answer_coverage",
        "required_condition_coverage",
    ],
    "acceptance": {
        "minimum_unsupported_or_contradicted_drop": 0.05,
        "maximum_required_coverage_loss": 0.05,
        "maximum_required_condition_coverage_loss": 0.05,
        "maximum_additional_failed_or_abstained": 1,
        "minimum_complete_paired_reviews": 8,
    },
    "verification_acceptance": {
        "minimum_unsupported_or_contradicted_drop": 0.05,
        "maximum_required_coverage_loss": 0.05,
        "maximum_supported_claim_rejection": 0.10,
        "maximum_additional_median_latency_ms": 10,
    },
    "telemetry": "No Langfuse client, LangSmith tracing disabled, local metadata capture only. Provider sees question and supplied evidence to generate an answer. No gold inputs.",
}


def sample(queries: dict, audit: dict) -> list[str]:
    by_intent = defaultdict(lambda: defaultdict(list))
    for qid, query in sorted(queries.items()):
        by_intent[str(query.attributes["intent"])][audit[qid]["incomplete"]].append(qid)
    rng = random.Random(SEED)
    selected = []
    for intent, rows in sorted(by_intent.items()):
        if not rows[False] or not rows[True]:
            combined = rows[False] + rows[True]
            if len(combined) < 2:
                raise ValueError(f"Insufficient questions for {intent}.")
            selected.extend(rng.sample(combined, 2))
        else:
            selected.extend([rng.choice(rows[False]), rng.choice(rows[True])])
    return sorted(selected)


def documents(ids: list[str], passages: dict) -> list[Document]:
    return [
        Document(
            page_content=(p := passages[key]).text,
            metadata={
                "chunk_id": key,
                "source": p.document.source,
                "file": p.document.path,
                "section_title": p.heading,
            },
        )
        for key in ids
    ]


def pace(history: list[tuple[float, int]], estimate: int) -> None:
    """Use a conservative local rolling budget. Do not retry provider errors."""
    target = 7000
    if estimate > target:
        raise ValueError("Projected request cannot fit the local token-rate budget.")
    while True:
        now = time()
        recent = [(stamp, used) for stamp, used in history if now - stamp < 61]
        if sum(used for _, used in recent) + estimate <= target:
            return
        sleep(max(0.05, min(10, recent[0][0] + 61 - now)))


def provider() -> tuple[Callable[[str, Request], dict], Callable]:
    settings = Settings()
    if settings.groq_model != MODEL or settings.groq_api_key is None:
        raise ValueError("Expected the existing configured single-provider model.")
    headers = {}

    def quota(response):
        headers.clear()
        headers.update(
            {
                key: value
                for key, value in response.headers.items()
                if key.startswith("x-ratelimit-") or key == "retry-after"
            }
        )

    hooks = HTTP_HOOKS | {"response": [*HTTP_HOOKS["response"], quota]}
    http = DefaultHttpxClient(event_hooks=hooks, follow_redirects=False)
    model = ChatGroq(
        model=MODEL,
        api_key=settings.groq_api_key,
        temperature=0,
        reasoning_effort="low",
        max_tokens=MAX_COMPLETION,
        timeout=20,
        max_retries=0,
        http_client=http,
    )
    chains = {}
    for mode in ("control", "evidence-prompt", "grounded"):
        output = schema(mode)
        # Request the same strict JSON-schema protocol used by app.llm.generator.
        # The raw JSON is retained before local checks so parser failures can be audited.
        structured = model.with_structured_output(
            output.model_json_schema(), method="json_schema", strict=True
        )
        chains[mode] = structured

    def generate(mode: str, request: Request) -> dict:
        headers.clear()
        raw, validated, failure, status = None, None, None, None
        started = perf_counter()
        with (
            tracing_context(enabled=False),
            query_trace(None),
            capture_observations() as observations,
        ):
            with provider_attempt("groq", MODEL, "generation", False) as (
                attempt,
                metrics,
            ):
                try:
                    raw = chains[mode].invoke(
                        messages(mode, request), config={"callbacks": [metrics]}
                    )
                    validated = validate_output(mode, raw, request)
                except Exception as error:
                    status = getattr(error, "status_code", None)
                    failure = "rate_limit" if status == 429 else type(error).__name__
                    attempt.failure = failure
        span = observations[0]
        return {
            "raw": raw,
            "validated": validated.model_dump() if validated else None,
            "answer": render(validated) if validated else None,
            "failure": failure,
            "http_error_status": status,
            "duration_ms": (perf_counter() - started) * 1000,
            "provider": "groq",
            "model": MODEL,
            "provider_observation": span,
            "rate_headers": dict(headers),
            "retries": 0,
            "fallback": False,
        }

    return generate, http.close


def capture(output: Path, stage: str, *, free_plan_confirmed: bool) -> None:
    if not free_plan_confirmed:
        raise ValueError("A confirmed Free-plan key is required for live generation.")
    before = output / "a-retrieval"
    gate = read_checkpoint(output / "b-sufficiency" / "summary.json")
    if gate["gate_a_passed"]:
        raise ValueError(
            "The present schedule assumes the correction gate was skipped."
        )
    if stage == "e" and not (output / "d-generation" / "summary.json").exists():
        raise ValueError(
            "Complete the retrieval-only generation comparison before changing the prompt."
        )
    directory = output / ("d-generation" if stage == "d" else "e-generation")
    experiment = read_checkpoint(before / "manifest.json")
    ranks = read_checkpoint(before / "capture.json.gz")
    audit = read_checkpoint(before / "per-query.json.gz")
    dev = development()
    qids = sample(dev.dataset.queries, audit)
    passages, _ = read_passages(STUDY / "a-annotations")
    order = [(qid, arm, mode) for qid in qids for arm, mode in MODES[stage]]
    random.Random(SEED + ord(stage)).shuffle(order)
    manifest = {
        **experiment,
        "policy": POLICY,
        "dataset_capture_sha256": content_fingerprint(ranks),
        "model": MODEL,
        "provider": "groq",
        "service": "existing Free plan",
        "jobs": order,
        "packages": {
            package: version(package)
            for package in (
                "groq",
                "langchain-groq",
                "langchain-core",
                "pydantic",
                "httpx",
            )
        },
        "prompt_templates": {
            mode: messages(mode, Request("{context}", [])).to_messages()[0].content
            for _, mode in MODES[stage]
        },
        "response_schemas": {
            mode: schema(mode).model_json_schema() for _, mode in MODES[stage]
        },
        "archived_retrieval_timings": "Original and BM25 retrieval latencies were recorded separately and are not part of the measured generation call.",
    }
    key = content_fingerprint(manifest)
    checkpoint(directory / "manifest.json", manifest)
    generator, close = provider()
    try:
        history = []
        for reservation in sorted(output.glob("?-generation/requests/*.json")):
            prior = read_checkpoint(reservation)
            result = reservation.parent.parent / "rows" / reservation.name
            usage = (
                read_checkpoint(result)["provider_observation"]["usage"]
                if result.exists()
                else {}
            )
            history.append(
                (prior["timestamp"], usage.get("total") or prior["estimated_tokens"])
            )
        history.sort()
        for qid, arm, mode in order:
            name = f"{qid}-{arm}-{mode}.json"
            path = directory / "rows" / name
            reserved = directory / "requests" / name
            if path.exists():
                replay_checkpoint(path, key)
                continue
            if reserved.exists():
                raise ValueError(
                    f"Unresolved provider reservation for {name}. Resolve status before another call."
                )
            if len(history) >= MAX_REQUESTS:
                raise ValueError("The generation request budget is exhausted.")
            row = ranks[qid][arm]
            request = prepare(
                dev.dataset.queries[qid].question, documents(row["final"], passages)
            )
            estimated = len(request.context.encode("utf-8")) // 3 + MAX_COMPLETION + 550
            pace(history, estimated)
            stamp = time()
            checkpoint(
                reserved,
                {
                    "manifest_sha256": key,
                    "timestamp": stamp,
                    "estimated_tokens": estimated,
                },
            )
            result = generator(mode, request)
            usage = result["provider_observation"]["usage"]
            history.append((stamp, usage.get("total") or estimated))
            checkpoint(
                path,
                {
                    "manifest_sha256": key,
                    "query": qid,
                    "retrieval": arm,
                    "mode": mode,
                    "ordered_chunk_ids": row["final"],
                    "context_tokens": row["tokens"],
                    "source_map": request.sources,
                    "request_sha256": content_fingerprint(request.context),
                    **result,
                },
            )
            print(f"{stage} {qid} {arm} {mode} {result['failure'] or 'ok'}", flush=True)
            if result["http_error_status"] in (401, 403, 429):
                print(
                    "Provider status stopped the live capture; completed rows are preserved.",
                    flush=True,
                )
                break
    finally:
        close()
    rows = [
        replay_checkpoint(path, key)
        for path in sorted((directory / "rows").glob("*.json"))
    ]
    counts = {}
    for arm, mode in MODES[stage]:
        subset = [row for row in rows if (row["retrieval"], row["mode"]) == (arm, mode)]
        counts[f"{arm}/{mode}"] = {
            "responses": len(subset),
            "failed": sum(bool(row["failure"]) for row in subset),
            "latency": latency_summary([row["duration_ms"] for row in subset]),
            "reported_input_tokens": sum(
                row["provider_observation"]["usage"].get("input", 0) for row in subset
            ),
            "reported_output_tokens": sum(
                row["provider_observation"]["usage"].get("output", 0) for row in subset
            ),
            "estimated_list_price_usd": sum(
                row["provider_observation"]["cost"].get("total", 0) for row in subset
            ),
        }
    summary = {
        "planned": len(order),
        "captured": len(rows),
        "providers": [MODEL],
        "arms": counts,
        "status": "complete"
        if len(rows) == len(order)
        else "provider-blocked partial capture",
        "actual_paid_expenditure": 0,
    }
    checkpoint(
        directory
        / ("summary.json" if len(rows) == len(order) else f"partial-{len(rows)}.json"),
        summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("d", "e"))
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--free-plan-confirmed", action="store_true")
    args = parser.parse_args()
    capture(args.output, args.stage, free_plan_confirmed=args.free_plan_confirmed)
