"""Freeze the chosen architecture and record the independent cache assessment."""

import argparse
from hashlib import file_digest
from pathlib import Path

from eval.retrieval_routing.opportunities import OUTPUT
from eval.retrieval_study.freeze_static import frozen_manifest
from eval.retrieval_study.static_validation import OUTPUT as PRIOR
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import RESULTS as STATIC
from eval.static_retrieval.common import (
    checkpoint,
    client,
    production_state,
    read_checkpoint,
)


def cache_assessment(routing: dict, features: dict, explored: dict) -> dict:
    if routing["gate_a"]["passed"]:
        raise ValueError("An accepted router requires an independent cache experiment.")
    regular = routing["out_of_fold"]["latency"]["feature_and_rule"]
    semantic = explored["arms"]["semantic"]["latency"]["feature_and_rule"]
    return {
        "decision": "reject",
        "implementation_experiment": "skipped after routing failed the prerequisite",
        "selected_decision": "Constant frozen BM25 strategy. No per-query feature extraction or routing.",
        "measured_direct_cost_ms": {
            "only_features": features["feature_latency"],
            "all_query_semantic_route": semantic,
            "fold_selected_route": regular,
        },
        "break_even": {
            "model": "For exact valid hit rate h, direct decision cost C, hit cost Lh, and miss cost Lm plus admission A in addition to C, expected caching time is h·Lh + (1−h)·(Lm + C + A).",
            "threshold": "h > (Lm + A) / (C − Lh + Lm + A) when C > Lh. If C <= Lh, even all valid hits cannot improve decision time.",
            "applies_to_selected_route": "The fixed policy has no per-query decision to eliminate. Lookup and compatibility work therefore cannot reduce its retrieval-decision cost.",
            "hypothetical_lookup_and_admission_parameters": None,
            "measured_cache_break_even": None,
        },
        "reuse_validity": "Exact repetition could reuse only a decision under the same corpus, feature, strategy and rule revisions. Structural keys can alias questions with different requirements; no safe structural equivalence has been established.",
        "historical_context": "Earlier plan caching avoided repeated LLM planner work after classification. Its latency and hit mix do not isolate the value of caching a cheap deterministic decision and do not support a new cache here.",
        "hit_rates_measured": None,
    }


def run(output: Path, *, verify_state: bool) -> None:
    manifest = frozen_manifest(PRIOR / "c-frozen")
    routing = read_checkpoint(output / "e-out-of-fold" / "summary.json")
    features = read_checkpoint(output / "b-features" / "summary.json")
    explored = read_checkpoint(output / "c-rules" / "exploratory-summary.json")
    assessment = cache_assessment(routing, features, explored)
    checkpoint(output / "f-cache" / "assessment.json", assessment)
    directory = output / "g-recommendation"
    configuration = manifest["contract"]
    checkpoint(directory / "selected.json", configuration)
    with Path(__file__).open("rb") as stream:
        conclusion_sha = file_digest(stream, "sha256").hexdigest()
    checkpoint(
        directory / "decision.json",
        {
            "architecture": "frozen static BM25 parent retrieval",
            "entrypoint": "eval.static_retrieval.baseline.StaticRetriever.open",
            "routing": "rejected by out-of-fold gate A",
            "decision_cache": "rejected by gate B; no reusable variable decision in the selected architecture",
            "supervised_routing": "skipped because material positive families are too sparse",
            "frozen_contract_sha256": content_fingerprint(configuration),
            "frozen_manifest_sha256": content_fingerprint(manifest),
            "judgment_snapshot_sha256": manifest["judgment_snapshot_sha256"],
            "routing_summary_sha256": content_fingerprint(routing),
            "cache_assessment_sha256": content_fingerprint(assessment),
            "script_sha256": conclusion_sha,
            "hypothesis_outcome": "This development study does not support retrieval-plan caching for the validated single-step retrieval choices. The previous planner could save LLM calls, but independently useful adaptive decisions and cache reuse were not demonstrated here.",
            "limits": [
                "Repeated use of the same 50 development questions",
                "Model-assisted return judgments await independent adjudication",
                "No cache hit-rate or workload evidence",
                "No independent holdout evaluation",
            ],
        },
    )
    if verify_state:
        qdrant = client()
        try:
            state = production_state(qdrant)
        finally:
            qdrant.close()
        archived = [
            STATIC / stage / "verified-state.json"
            for stage in ("a-dev", "b-chunking", "c-algorithms", "d-static")
        ]
        archived.append(PRIOR / "g-conclusion" / "verified-production.json")
        if any(state != read_checkpoint(path) for path in archived):
            raise ValueError(
                "Live production state differs from the previously verified state."
            )
        checkpoint(directory / "verified-production.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--verify-state", action="store_true")
    args = parser.parse_args()
    run(args.output, verify_state=args.verify_state)
