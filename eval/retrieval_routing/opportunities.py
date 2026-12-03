"""Audit oracle opportunities without loading or evaluating a holdout split."""

import argparse
from collections import Counter
from pathlib import Path

from eval.retrieval_study.oracle import POLICY, cost, eligible, preserving, quality
from eval.retrieval_study.static_validation import OUTPUT as PRIOR
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import checkpoint, development, read_checkpoint
from eval.static_retrieval.score import PRIMARY

OUTPUT = PRIOR.parent / "retrieval-routing"
STRATEGIES = ("bm25", "dense", "original")
MATERIAL = 0.2
SUPERVISED_MINIMUM = 10


def comparison(row: dict, baseline: dict) -> dict:
    changes = {
        key: left - right
        for key, left, right in zip(
            PRIMARY, quality(row), quality(baseline), strict=True
        )
        if baseline["metrics"][key] is not None
    }
    return {
        "coverage_delta": changes,
        "equivalent": quality(row) == quality(baseline),
        "material_improvement": preserving(row, baseline)
        and any(v + 1e-10 >= MATERIAL for v in changes.values()),
        "anchors_regress": any(v < 0 for v in changes.values()),
        "faster_at_equal_quality": quality(row) == quality(baseline)
        and cost(row)[0] < cost(baseline)[0],
        "extra_tokens": row["metrics"]["context_tokens"]
        - baseline["metrics"]["context_tokens"],
        "extra_retrieval_ms": row["latency_ms"] - baseline["latency_ms"],
        "final_misses": row["final_misses"],
        "candidate_misses": row["candidate_misses"],
        "ranking_misses": row["ranking_misses"],
        "candidate_order": row["candidate_order"],
        "returned_order": row["scored_final"],
        "calls": row["calls"],
        "branch_candidates": row["branch_candidates"],
    }


def run(output: Path) -> None:
    dev = development()
    source = PRIOR / "d-oracle"
    oracle = read_checkpoint(source / "per-query.json.gz")
    manifest = read_checkpoint(source / "manifest.json")
    if set(oracle) != set(dev.dataset.queries) or any(
        manifest[k] != v for k, v in dev.provenance.items()
    ):
        raise ValueError("Oracle records do not match the frozen development data.")
    rows = {}
    summary: dict[str, Counter] = {method: Counter() for method in STRATEGIES[1:]}
    for qid, entry in sorted(oracle.items()):
        base = entry["static"]
        alternatives = {}
        for arm in entry["catalog"]:
            method = arm["arm"]
            if method == "bm25":
                continue
            measures = comparison(arm, base)
            measures["matched_work"] = eligible(arm, POLICY["matched_work"])
            alternatives[method] = measures
            if method in summary:
                summary[method].update(
                    key
                    for key in (
                        "equivalent",
                        "material_improvement",
                        "anchors_regress",
                        "faster_at_equal_quality",
                    )
                    if measures[key]
                )
        if {"dense", "original"} != {
            name for name, row in alternatives.items() if row["matched_work"]
        }:
            raise ValueError("Unexpected matched-work strategy inventory.")
        query = dev.dataset.queries[qid]
        rows[qid] = {
            "question": query.question,
            "family": query.family,
            "attributes_for_analysis_only": query.attributes,
            "baseline": base,
            "alternatives": alternatives,
            "matched_oracle": entry["matched"]["arm"],
            "unavailable_groups": entry["unavailable_required_groups"],
        }
    materially_improved = sorted(
        qid
        for qid, row in rows.items()
        if any(
            a["matched_work"] and a["material_improvement"]
            for a in row["alternatives"].values()
        )
    )
    positive_families = {rows[qid]["family"] for qid in materially_improved}
    directory = output / "a-opportunities"
    checkpoint(
        directory / "manifest.json",
        {
            **dev.provenance,
            "oracle_manifest_sha256": content_fingerprint(manifest),
            "oracle_rows_sha256": content_fingerprint(oracle),
            "judgment_snapshot_sha256": manifest["judgment_snapshot_sha256"],
            "material_threshold": MATERIAL,
            "minimum_independent_positive_families": SUPERVISED_MINIMUM,
            "supervised_screen": "Require at least ten positive families so five outer folds could each hold two positive groups before nesting. Shared evidence can only decrease effective support.",
        },
    )
    checkpoint(directory / "per-query.json.gz", rows)
    checkpoint(
        directory / "summary.json",
        {
            "matched_work_strategies": STRATEGIES,
            "materially_improved_queries": materially_improved,
            "positive_family_upper_bound": len(positive_families),
            "supervised_justified": len(positive_families) >= SUPERVISED_MINIMUM,
            "alternatives": {name: dict(counts) for name, counts in summary.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
