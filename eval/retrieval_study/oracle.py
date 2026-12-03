"""Retrospective upper bounds over a small, resource-bounded static catalog."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from eval.retrieval_study.freeze_static import frozen_manifest
from eval.retrieval_study.static_validation import OUTPUT, Run, read_passages
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.common import (
    checkpoint,
    development,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.score import PRIMARY, Review, Trial, paired

CATALOG = ("bm25", "dense", "original", "hybrid", "rrf-pool10", "rrf-rerank20")
POLICY = {
    "context_cap": 1200,
    "maximum_passages": 8,
    "matched_work": {"calls": 1, "branch_candidates": 20, "reranked_candidates": 0},
    "bounded_quality": {"calls": 2, "branch_candidates": 40, "reranked_candidates": 20},
    "quality_priority": list(PRIMARY),
    "primary_guard": "Eligible choices must preserve every frozen baseline coverage metric per query. Lexicographic quality breaks ties by latency, tokens and stable method name.",
    "cost_objective": "Preserve every frozen coverage metric at matched work. Minimize measured latency, then actual tokens and candidates.",
    "gate": {
        "minimum_mean_gain": 0.05,
        "minimum_improved_queries": 5,
        "meaningful_per_query_gain": 0.2,
        "maximum_median_extra_ms": 15,
        "maximum_p95_extra_ms": 25,
    },
    "decomposition_trigger": {
        "minimum_distinct_residual_queries": 3,
        "required_characteristics": [
            "multi_aspect",
            "terminology_mismatch",
            "cross_source",
        ],
    },
    "threshold_rationale": "Five points of macro coverage and five materially improved queries justify investigating overhead and routing errors on this small set. The latency ceilings reserve headroom for a lightweight selector and reject gains bought chiefly with extra work.",
}


def quality(row: dict) -> tuple[float, ...]:
    return tuple(row["metrics"][key] or 0.0 for key in PRIMARY)


def preserving(row: dict, baseline: dict) -> bool:
    return all(
        left >= right
        for left, right in zip(quality(row), quality(baseline), strict=True)
    )


def eligible(row: dict, bounds: dict) -> bool:
    return all(
        row[key] <= bounds[key]
        for key in ("calls", "branch_candidates", "reranked_candidates")
    )


def cost(row: dict) -> tuple:
    return (
        row["latency_ms"],
        row["metrics"]["context_tokens"],
        row["branch_candidates"],
        row["arm"],
    )


def choose(catalog: list[dict], baseline: dict, bounds: dict, *, savings: bool) -> dict:
    candidates = [
        row for row in catalog if eligible(row, bounds) and preserving(row, baseline)
    ]
    if not candidates:
        raise ValueError("No comparator-preserving strategy meets the resource bound.")
    return (
        min(candidates, key=cost)
        if savings
        else min(
            candidates,
            key=lambda row: (*(-metric for metric in quality(row)), *cost(row)),
        )
    )


def summarize(query_rows: dict[str, dict], objective: str) -> dict:
    rows = [(entry[objective], entry["static"]) for entry in query_rows.values()]
    deltas = {
        key: [
            row["metrics"][key] - base["metrics"][key]
            for row, base in rows
            if row["metrics"][key] is not None and base["metrics"][key] is not None
        ]
        for key in (*PRIMARY, "context_tokens")
    }
    latency = [row["latency_ms"] for row, _ in rows]
    gains = {
        qid: max(
            a - b
            for a, b in zip(
                quality(entry[objective]), quality(entry["static"]), strict=True
            )
        )
        for qid, entry in query_rows.items()
    }
    names = [row["arm"] for row, _ in rows]
    latency_deltas = [row["latency_ms"] - base["latency_ms"] for row, base in rows]
    return {
        "coverage": {
            key: mean(values)
            if (
                values := [
                    row["metrics"][key]
                    for row, _ in rows
                    if row["metrics"][key] is not None
                ]
            )
            else None
            for key in PRIMARY
        },
        "paired": {key: paired(values) for key, values in deltas.items()},
        "latency": latency_summary(latency),
        "paired_latency": paired(latency_deltas),
        "median_paired_extra_ms": median(latency_deltas),
        "meaningful_queries": sorted(
            qid
            for qid, gain in gains.items()
            if gain + 1e-10 >= POLICY["gate"]["meaningful_per_query_gain"]
        ),
        "no_quality_gain": sorted(qid for qid, gain in gains.items() if gain <= 0),
        "strategy_frequency": dict(Counter(names)),
        "mean_context_tokens": mean(
            row["metrics"]["context_tokens"] for row, _ in rows
        ),
        "mean_calls": mean(row["calls"] for row, _ in rows),
        "mean_branch_candidates": mean(row["branch_candidates"] for row, _ in rows),
        "selection_attributes": {
            name: {
                key: dict(
                    Counter(
                        str(entry["attributes"].get(key, "unannotated"))
                        for entry in query_rows.values()
                        if entry[objective]["arm"] == name
                    )
                )
                for key in (
                    "intent",
                    "exact_identifier",
                    "multi_aspect",
                    "source_scope",
                    "terminology_mismatch",
                )
            }
            for name in sorted(set(names))
        },
    }


def run(output: Path) -> None:
    frozen = output / "c-frozen"
    contract = frozen_manifest(frozen)
    verification = read_checkpoint(frozen / "verified.json")
    if (
        verification["manifest_sha256"] != content_fingerprint(contract)
        or verification["exact_candidate_and_final_matches"] != 50
    ):
        raise ValueError("Freeze verification is incomplete.")
    directory = output / "d-oracle"
    checkpoint(directory / "policy.json", POLICY | {"catalog": CATALOG})
    stage_a = output / "a-annotations"
    dev = development()
    labels = read_checkpoint(stage_a / "judgments-v1.json.gz")
    if content_fingerprint(labels) != contract["judgment_snapshot_sha256"]:
        raise ValueError("Oracle and frozen comparator have different judgments.")
    passages, tokens = read_passages(stage_a)
    count = {passage.text: tokens[key] for key, passage in passages.items()}
    review = Review(dev, passages, count.__getitem__)
    runs = [
        Run(**row)
        for row in read_checkpoint(stage_a / "runs.json.gz")
        if row["method"] in CATALOG
    ]
    by = defaultdict(list)
    for run in runs:
        trial = Trial(
            run.query,
            run.method,
            POLICY["maximum_passages"],
            run.ranked,
            run.candidates,
            run.latency_ms,
            budget=POLICY["context_cap"],
        )
        row = review.evaluate(trial, labels[run.query])
        if any(
            labels[run.query][key]["label"] == "unjudged" for key in row["scored_final"]
        ):
            raise ValueError("An oracle return is outside the adjudicated static pool.")
        by[run.query].append(
            row
            | {
                "unit": run.unit,
                "calls": run.calls,
                "branch_candidates": run.processed,
                "reranked_candidates": 20 if run.method == "rrf-rerank20" else 0,
                "candidate_ms": run.candidate_ms,
                "rerank_ms": run.rerank_ms,
                "candidate_order": run.candidates,
                "unbudgeted_order": run.ranked,
            }
        )
    query_rows = {}
    for qid, options in sorted(by.items()):
        static = next(row for row in options if row["arm"] == "bm25")
        expected = replay_checkpoint(
            frozen / "queries" / f"{qid}.json.gz", verification["manifest_sha256"]
        )
        if static["scored_final"] != expected["final_ids"]:
            raise ValueError("Oracle comparator does not match the frozen returns.")
        matched = choose(options, static, POLICY["matched_work"], savings=False)
        expanded = choose(options, static, POLICY["bounded_quality"], savings=False)
        best_each = {
            key: max(values)
            if (
                values := [
                    row["metrics"][key]
                    for row in options
                    if row["metrics"][key] is not None
                ]
            )
            else None
            for key in PRIMARY
        }
        query_rows[qid] = {
            "static": static,
            "matched": matched,
            "bounded": expanded,
            "cheapest": choose(options, static, POLICY["matched_work"], savings=True),
            "best_each": best_each,
            "attributes": dev.dataset.queries[qid].attributes,
            "catalog": options,
            "unavailable_required_groups": sorted(
                set.intersection(
                    *(set(row["candidate_misses"] or ()) for row in options)
                )
            ),
        }
    summaries = {
        name: summarize(query_rows, name)
        for name in ("static", "matched", "bounded", "cheapest")
    }
    matched = summaries["matched"]
    gates = POLICY["gate"]
    practical = (
        max(matched["paired"][key]["mean_delta"] for key in PRIMARY)
        >= gates["minimum_mean_gain"]
        and len(matched["meaningful_queries"]) >= gates["minimum_improved_queries"]
        and matched["median_paired_extra_ms"] <= gates["maximum_median_extra_ms"]
        and matched["latency"]["p95_ms"] - summaries["static"]["latency"]["p95_ms"]
        <= gates["maximum_p95_extra_ms"]
    )
    residual = [
        qid
        for qid, row in query_rows.items()
        if (
            row["best_each"]["evidence_recall"] < 1.0
            or (
                row["best_each"]["required_condition_coverage"] is not None
                and row["best_each"]["required_condition_coverage"] < 1
            )
        )
        and (
            row["attributes"].get("multi_aspect")
            or row["attributes"].get("terminology_mismatch")
            or row["attributes"].get("source_scope") == "cross_source"
        )
    ]
    checkpoint(
        directory / "manifest.json",
        {
            **dev.provenance,
            "judgment_snapshot_sha256": content_fingerprint(labels),
            "static_manifest_sha256": content_fingerprint(contract),
            "policy_sha256": content_fingerprint(POLICY | {"catalog": CATALOG}),
            "latency": "Archived search measurements. Replay times and model/provider routing overhead are excluded.",
        },
    )
    checkpoint(directory / "per-query.json.gz", query_rows)
    checkpoint(
        directory / "summary.json",
        {
            "objectives": summaries,
            "headroom_gate_passed": practical,
            "residual_decomposition_queries": residual,
            "decomposition_justified": len(residual)
            >= POLICY["decomposition_trigger"]["minimum_distinct_residual_queries"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
