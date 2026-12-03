"""Freeze the generation choice under the declared paired decision policy."""

import argparse
from pathlib import Path

from eval.rag_reliability.generation import Request, messages, schema
from eval.rag_reliability.live import MODEL, POLICY
from eval.rag_reliability.retrieval import OUTPUT
from eval.retrieval_study.freeze_static import frozen_manifest
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import (
    RESULTS,
    checkpoint,
    client,
    production_state,
    read_checkpoint,
)


def choose(claims: dict) -> tuple[str, dict]:
    criteria = POLICY["acceptance"]
    baseline = claims["metrics"]["frozen-bm25/control"]
    results = {}
    for variant, comparison in (
        ("evidence-prompt", "prompt"),
        ("grounded", "candidate_vs_original"),
    ):
        paired = claims["paired"][comparison]
        stats = paired["comparisons"]
        candidate = claims["metrics"].get(f"frozen-bm25/{variant}", {})
        review_means = candidate.get("grade_means", {})
        candidate_fail = candidate.get("provider_failures", 0) + (
            review_means.get("abstained", {}).get("mean") or 0
        ) * review_means.get("abstained", {}).get("n", 0)
        control_abstain = baseline["grade_means"].get("abstained", {})
        control_fail = baseline["provider_failures"] + (
            control_abstain.get("mean") or 0
        ) * control_abstain.get("n", 0)
        numeric = {
            key: stats[key]["mean_delta"]
            for key in (
                "unsupported_rate",
                "required_answer_coverage",
                "required_condition_coverage",
            )
        }
        gates = {
            "enough_successful_reviewed_pairs": paired["successful_reviewed_pairs"]
            >= criteria["minimum_complete_paired_reviews"],
            "unsupported_reduction": numeric["unsupported_rate"] is not None
            and numeric["unsupported_rate"]
            <= -criteria["minimum_unsupported_or_contradicted_drop"],
            "answer_coverage_retained": numeric["required_answer_coverage"] is not None
            and numeric["required_answer_coverage"]
            >= -criteria["maximum_required_coverage_loss"],
            "condition_coverage_retained": numeric["required_condition_coverage"]
            is not None
            and numeric["required_condition_coverage"]
            >= -criteria["maximum_required_condition_coverage_loss"],
            "failure_and_abstention_guard": candidate.get("attempts", 0)
            == baseline["attempts"]
            and candidate_fail - control_fail
            <= criteria["maximum_additional_failed_or_abstained"],
        }
        results[variant] = {
            "checks": gates,
            "passed": all(gates.values()),
            "paired_effects": numeric,
        }
    for mode in ("evidence-prompt", "grounded"):
        if results[mode]["passed"]:
            return mode, results
    return "control", results


def run(output: Path, *, verify_state: bool) -> None:
    directory = output / "h-recommendation"
    frozen = frozen_manifest(STUDY / "c-frozen")
    detector = read_checkpoint(output / "b-sufficiency" / "summary.json")
    claims = read_checkpoint(output / "f-claims" / "summary.json")
    verification = read_checkpoint(output / "g-verification" / "summary.json")
    if detector["gate_a_passed"] or verification["gate_c_passed"]:
        raise ValueError(
            "An accepted detector or verifier requires separate runtime selection."
        )
    mode, tests = choose(claims)
    checkpoint(directory / "selected.json", {"generation_mode": mode})
    checkpoint(
        directory / "manifest.json",
        {
            "frozen_retrieval_sha256": content_fingerprint(frozen),
            "retrieval": frozen["contract"],
            "judgment_snapshot_sha256": frozen["judgment_snapshot_sha256"],
            "claim_summary_sha256": content_fingerprint(claims),
            "verification_summary_sha256": content_fingerprint(verification),
            "generation": {
                "mode": mode,
                "provider": "groq",
                "model": MODEL,
                "temperature": POLICY["temperature"],
                "reasoning_effort": POLICY["reasoning_effort"],
                "max_output_tokens": POLICY["max_output_tokens"],
                "system_prompt": messages(mode, Request("{context}", []))
                .to_messages()[0]
                .content,
                "response_schema": schema(mode).model_json_schema(),
                "fallback": None,
                "retries": 0,
            },
            "selection": tests,
            "gates": {"a": "failed", "b": "not reached", "c": "failed"},
            "entrypoint": "eval.rag_reliability.baseline.ReliableRAG",
            "structural_checks": "Validate output schema and citation identifiers against the exact retrieved list before rendering.",
            "answer_policy": "Return partial evidence when supplied, cite only returned passages, abstain if no support. Provider failures yield unavailable, distinct from insufficient evidence.",
        },
    )
    if verify_state:
        qdrant = client()
        try:
            state = production_state(qdrant)
        finally:
            qdrant.close()
        archived = (
            RESULTS.parent
            / "retrieval-routing"
            / "g-recommendation"
            / "verified-production.json"
        )
        if state != read_checkpoint(archived):
            raise ValueError(
                "The live production snapshot differs from the earlier verified state."
            )
        checkpoint(directory / "verified-production.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--verify-state", action="store_true")
    args = parser.parse_args()
    run(args.output, verify_state=args.verify_state)
