"""Reconstruct the frozen development retrieval pairs and audit missing evidence."""

import argparse
from collections import Counter
from pathlib import Path

from eval.retrieval_study.freeze_static import frozen_manifest
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.retrieval_study.static_validation import read_passages
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import (
    RESULTS,
    checkpoint,
    development,
    read_checkpoint,
    replay_checkpoint,
)

OUTPUT = RESULTS.parent / "rag-reliability"
ARMS = ("original-dense", "frozen-bm25")


def audit(output: Path) -> None:
    dev = development()
    frozen = frozen_manifest(STUDY / "c-frozen")
    recommendation = RESULTS.parent / "retrieval-routing" / "g-recommendation"
    if read_checkpoint(recommendation / "selected.json") != frozen["contract"]:
        raise ValueError(
            "The selected retrieval recommendation differs from the frozen contract."
        )
    archived = read_checkpoint(STUDY / "d-oracle" / "per-query.json.gz")
    judged = read_checkpoint(STUDY / "a-annotations" / "judgments-v1.json.gz")
    judgment_hash = content_fingerprint(judged)
    if judgment_hash != frozen["judgment_snapshot_sha256"]:
        raise ValueError("Judgment snapshot differs from the frozen study.")
    passages, tokens = read_passages(STUDY / "a-annotations")
    a = RESULTS / "a-dev"
    a_hash = content_fingerprint(read_checkpoint(a / "manifest.json"))
    frozen_hash = content_fingerprint(frozen)
    rows = {}
    catalog = {}
    strata: Counter = Counter()
    for qid, query in sorted(dev.dataset.queries.items()):
        native = replay_checkpoint(a / "queries" / f"{qid}.json.gz", a_hash)
        ranks = replay_checkpoint(
            STUDY / "c-frozen" / "queries" / f"{qid}.json.gz", frozen_hash
        )
        original = [hit["id"] for hit in native["arms"]["production-static"]["final"]]
        score = archived[qid]["static"]
        final = score["scored_final"]
        if ranks["final_ids"] != final or ranks["context_tokens"] != sum(
            tokens[key] for key in final
        ):
            raise ValueError(f"Frozen result differs for {qid}.")
        conditions = score["completeness"]["required_condition_coverage"]["missing"]
        unknown = [
            key for key in final + original if judged[qid][key]["label"] == "unjudged"
        ]
        if unknown:
            raise ValueError("A generation input is outside the adjudicated pool.")
        rows[qid] = {
            "incomplete": bool(score["final_misses"] or conditions),
            "missing_required_groups": score["final_misses"],
            "missing_conditions": conditions,
            "candidate_misses": score["candidate_misses"],
            "context_selection_misses": score["ranking_misses"],
            "negatives": [
                {"rank": i, "id": key, "reason": judged[qid][key]["reason"]}
                for i, key in enumerate(final, 1)
                if judged[qid][key]["label"] == "irrelevant"
            ],
            "positive": score["completed"],
            "complete_clauses": score["complete_clauses"],
            "metrics": score["metrics"],
            "intent": query.attributes.get("intent"),
            "multi_aspect": bool(query.attributes.get("multi_aspect")),
            "potential_generation_error_with_complete_retrieval": not score[
                "final_misses"
            ]
            and not conditions,
            "note": "Anchored diagnoses use pooled frozen evidence; applicability and entailment of generated claims require separate review.",
        }
        catalog[qid] = {
            "original-dense": {
                "final": original,
                "tokens": sum(tokens[key] for key in original),
                "archived_retrieval_ms": native["embedding_ms"]
                + native["arms"]["production-static"]["retrieval_ms"],
            },
            "frozen-bm25": {
                "final": final,
                "tokens": ranks["context_tokens"],
                "child_ranking": ranks["child_ranking"],
                "parent_ranking": ranks["parent_ranking"],
                "archived_retrieval_ms": ranks["latency_ms"],
            },
        }
        if rows[qid]["incomplete"]:
            strata.update(["incomplete_queries", f"intent:{rows[qid]['intent']}"])
            if score["candidate_misses"]:
                strata["with_candidate_miss"] += 1
            if score["ranking_misses"]:
                strata["with_context_selection_miss"] += 1
            if conditions:
                strata["with_mandatory_condition_miss"] += 1
            if rows[qid]["multi_aspect"]:
                strata["multi_aspect_incomplete"] += 1
    directory = output / "a-retrieval"
    checkpoint(
        directory / "manifest.json",
        {
            **dev.provenance,
            "frozen_manifest_sha256": frozen_hash,
            "judgment_snapshot_sha256": judgment_hash,
            "native_capture_sha256": a_hash,
            "historical_answer_audit_sha256": content_fingerprint(
                read_checkpoint(RESULTS.parent / "answer-review.json")
            ),
            "failure_definition": "At least one frozen required group or mandatory condition is absent from the returned contexts.",
            "limits": "Original native dense K=5 versus frozen BM25 K<=8 at 1200 content tokens. Retrieve-and-pack policies differ by design.",
        },
    )
    checkpoint(directory / "capture.json.gz", catalog)
    checkpoint(directory / "per-query.json.gz", rows)
    checkpoint(
        directory / "summary.json",
        {
            "queries": len(rows),
            "failure_counts": dict(strata),
            "irrelevant_returns": sum(len(row["negatives"]) for row in rows.values()),
            "top_rank_irrelevant": sum(
                any(item["rank"] == 1 for item in row["negatives"])
                for row in rows.values()
            ),
            "insufficient": [qid for qid, row in rows.items() if row["incomplete"]],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    audit(parser.parse_args().output)
