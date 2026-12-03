"""Compare deterministic validation and claim removal under fixed generation."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from eval.rag_reliability.claims import (
    METRICS,
    ReviewClaim,
    grade,
    numeric_flags,
    review_records,
)
from eval.rag_reliability.live import POLICY
from eval.rag_reliability.retrieval import OUTPUT
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.common import checkpoint, read_checkpoint
from eval.static_retrieval.score import paired

METHODS = ("unchanged", "citation-validation", "numeric-screen")


def verify(claims: list[ReviewClaim], sources: dict[str, str], policy: str) -> set[int]:
    if policy not in METHODS:
        raise ValueError("Unknown verification policy.")
    if policy == "unchanged":
        return set(range(len(claims)))
    kept = set()
    for i, claim in enumerate(claims):
        checks = numeric_flags(claim, sources)
        if not checks["citation_shape_valid"] or checks["unknown_citations"]:
            continue
        if (
            policy == "numeric-screen"
            and checks["numeric_literals_without_exact_witness"]
        ):
            continue
        kept.add(i)
    return kept


def run(output: Path) -> None:
    directory = output / "f-claims"
    queue = read_checkpoint(directory / "blind.json.gz")
    scores = read_checkpoint(directory / "score.json.gz")
    reviews = review_records(directory, queue)
    target = output / "g-verification"
    checkpoint(
        target / "manifest.json",
        {
            "review_sha256": content_fingerprint(scores),
            "blind_sha256": content_fingerprint(queue),
            "methods": METHODS,
            "retries": 0,
            "additional_generation_tokens": 0,
            "timing_repeats": 21,
            "gate": POLICY["verification_acceptance"],
            "candidate_scope": "Validated baseline and grounded outputs. Exact numeric string matching is a mechanical rejection policy, not semantic entailment.",
        },
    )
    raw = {}
    for key, mark in reviews.items():
        saved = target / "capture" / f"{key}.json"
        if saved.exists():
            raw[key] = read_checkpoint(saved)
            continue
        item = queue[key]
        claims = [
            ReviewClaim(row["text"], tuple(row["citations"])) for row in item["claims"]
        ]
        sources = {name: row["text"] for name, row in item["sources"].items()}
        raw[key] = {}
        for policy in METHODS:
            elapsed = []
            for _ in range(21):
                start = perf_counter_ns()
                kept = verify(claims, sources, policy)
                elapsed.append((perf_counter_ns() - start) / 1_000_000)
            rejected = Counter(
                verdict.label for i, verdict in enumerate(mark.claims) if i not in kept
            )
            raw[key][policy] = {
                "kept": sorted(kept),
                "rejected": dict(rejected),
                "latency_ms": elapsed,
                "outcome": grade(item, mark.claims, kept),
                "new_abstention": bool(claims and not kept),
            }
        checkpoint(saved, raw[key])
    report = {}
    baseline = [row["unchanged"]["outcome"] for row in raw.values()]
    direct = sum(row["labels"].get("direct", 0) for row in baseline)
    gate = POLICY["verification_acceptance"]
    for name in METHODS:
        result = [row[name] for row in raw.values()]
        deltas = {
            metric: paired(
                [
                    trial["outcome"][metric] - base[metric]
                    for trial, base in zip(result, baseline, strict=True)
                    if trial["outcome"][metric] is not None and base[metric] is not None
                ]
            )
            for metric in METRICS
        }
        rejected = Counter()
        for row in result:
            rejected.update(row["rejected"])
        latency = latency_summary([median(row["latency_ms"]) for row in result])
        false_reject = rejected["direct"] / direct if direct else None
        keep_rate = sum(row["outcome"]["claims"] for row in result) / max(
            sum(row["claims"] for row in baseline), 1
        )
        accepted = (
            name != "unchanged"
            and bool(result)
            and deltas["unsupported_rate"]["mean_delta"] is not None
            and deltas["unsupported_rate"]["mean_delta"]
            <= -gate["minimum_unsupported_or_contradicted_drop"]
            and deltas["required_answer_coverage"]["mean_delta"]
            >= -gate["maximum_required_coverage_loss"]
            and false_reject is not None
            and false_reject <= gate["maximum_supported_claim_rejection"]
            and latency["median_ms"] <= gate["maximum_additional_median_latency_ms"]
        )
        report[name] = {
            "reviewed": len(result),
            "claim_retention": keep_rate,
            "new_abstentions": sum(row["new_abstention"] for row in result),
            "rejected_by_label": dict(rejected),
            "supported_claim_rejection": false_reject,
            "latency": latency,
            "paired": deltas,
            "mean_required_coverage": mean(
                row["outcome"]["required_answer_coverage"] for row in result
            )
            if result
            else None,
            "gate_c_passed": accepted,
        }
    checkpoint(target / "per-query.json.gz", raw)
    checkpoint(
        target / "summary.json",
        {
            "methods": report,
            "gate_c_passed": any(row["gate_c_passed"] for row in report.values()),
            "regeneration": "Skipped; no accepted trigger and generation budget reserved for controlled prompts.",
            "semantic_verifier": "Skipped; no suitable calibrated local verifier for scoped OWASP requirements. Reviewed verdicts only evaluate outcomes retrospectively.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
