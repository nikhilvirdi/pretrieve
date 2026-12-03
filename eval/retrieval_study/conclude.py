"""Record observed decision gates and verify the unchanged production snapshot."""

import argparse
from pathlib import Path

from eval.retrieval_study.static_validation import OUTPUT, STATIC
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import (
    checkpoint,
    client,
    production_state,
    read_checkpoint,
)


def run(output: Path) -> None:
    oracle = read_checkpoint(output / "d-oracle" / "summary.json")
    decomposition = read_checkpoint(output / "e-decomposition" / "summary.json")
    if not oracle["decomposition_justified"] or decomposition["gate_b_passed"]:
        raise ValueError(
            "Observed gates differ from the stopped-after-decomposition study."
        )
    directory = output / "g-conclusion"
    qdrant = client()
    try:
        state = production_state(qdrant)
    finally:
        qdrant.close()
    for prior in ("a-dev", "b-chunking", "c-algorithms", "d-static"):
        if state != read_checkpoint(STATIC / prior / "verified-state.json"):
            raise ValueError(f"Production state differs from verified capture {prior}.")
    checkpoint(directory / "verified-production.json", state)
    checkpoint(
        directory / "decision.json",
        {
            "oracle_summary_sha256": content_fingerprint(oracle),
            "decomposition_summary_sha256": content_fingerprint(decomposition),
            "gate_a": "pass at threshold" if oracle["headroom_gate_passed"] else "fail",
            "gate_b": "fail",
            "stage_f": "skipped because deployable decomposition failed the matched-work evidence gate",
            "gate_c": "not reached; no workflow-level headroom estimate",
            "architecture": "Retain the frozen static comparator. Investigate offline whether a small single-step catalog can realize the observed headroom before proposing a selector for deployment.",
            "limitations": [
                "Finite development-only pool",
                "Provisional model-assisted judgments",
                "No independently verified routing accuracy or cache value",
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
