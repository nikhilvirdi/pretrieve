"""Verify that sealed evaluation data and the original production stores are intact."""

import argparse
from contextlib import closing
from pathlib import Path

from app.cache.plan_cache import _redis_client
from eval.final_evaluation.capture import namespace
from eval.final_evaluation.protocol import (
    MAX_REQUESTS,
    OUTPUT,
    historical_inventory,
    load,
    sha,
)
from eval.final_evaluation.release import RELEASE, package
from eval.final_evaluation.retrieval_scores import inputs
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import (
    checkpoint,
    client,
    production_state,
    read_checkpoint,
)


def run(*, local=False):
    protocol, key = load()
    holdout = package(key)
    release = read_checkpoint(RELEASE)
    if holdout.provenance != release["holdout"]:
        raise ValueError("Holdout data changed after release.")
    if (
        content_fingerprint(historical_inventory())
        != protocol["historical_inventory_sha256"]
    ):
        raise ValueError("Historical results changed during the final evaluation.")
    with closing(client()) as qdrant:
        state = production_state(qdrant)
    if state != protocol["preflight_production_snapshot"]:
        raise ValueError("Production Qdrant or Redis differs from the preflight.")
    captures, root, manifest = inputs(local)
    per_query = read_checkpoint(root / "retrieval-scores/per-query.json.gz")
    retention = read_checkpoint(root / "retrieval-scores/manifest.json")
    if set(captures) != set(per_query) or retention[
        "per_query_sha256"
    ] != content_fingerprint(per_query):
        raise ValueError("Per-query metric inventory differs from sealed raw capture.")
    all_queries = set(holdout.dataset.queries)
    expected = {
        f"{qid}-{arm}" for qid in all_queries for arm in ("AD" if local else "ABCD")
    }
    if set(captures) != expected or any(
        row["protocol_sha256"] != key for row in captures.values()
    ):
        raise ValueError("Native capture is incomplete or belongs to another protocol.")
    calls = list((OUTPUT / "provider").glob("*-reserved.json"))
    expected_ids = {path.name.removesuffix("-reserved.json") for path in calls}
    outcomes = {
        path.stem
        for path in (OUTPUT / "provider").glob("*.json")
        if not path.stem.endswith("-reserved")
    }
    if outcomes - expected_ids or len(calls) > MAX_REQUESTS:
        raise ValueError(
            "Usage reservation and outcomes do not match the approved budget."
        )
    if not local and list(_redis_client().scan_iter(match=f"{namespace(key)}:*")):
        raise ValueError("Experimental cache namespace should be vacant after capture.")
    inventory = {
        path.relative_to(root).as_posix(): sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "verification.json"
    }
    checkpoint(
        root / "verification.json",
        {
            "protocol_sha256": key,
            "native_sha256": manifest["native_sha256"],
            "production": state,
            "holdout_provenance": holdout.provenance,
            "historical_inventory_sha256": protocol["historical_inventory_sha256"],
            "raw_query_arm_cells": len(captures),
            "provider_reservations": len(calls),
            "provider_outcomes": len(outcomes),
            "provider_reservations_without_outcome": sorted(expected_ids - outcomes),
            "artifacts_sha256": inventory,
            "implementation_sha256": {
                path.name: sha(path)
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-static", action="store_true")
    run(local=parser.parse_args().local_static)
