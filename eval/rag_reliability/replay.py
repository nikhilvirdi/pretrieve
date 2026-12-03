"""Validate the selected runtime against its saved generation input and response records."""

import argparse
from pathlib import Path

from eval.rag_reliability.baseline import ReliableRAG
from eval.rag_reliability.generation import Request
from eval.rag_reliability.retrieval import OUTPUT
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import (
    checkpoint,
    development,
    offline,
    read_checkpoint,
)


def run(output: Path) -> None:
    offline()
    target = output / "h-recommendation"
    decision = read_checkpoint(target / "manifest.json")
    selected = decision["generation"]["mode"]
    source = output / ("d-generation" if selected == "control" else "e-generation")
    cases = {
        row["query"]: row
        for path in sorted((source / "rows").glob(f"*-frozen-bm25-{selected}.json"))
        if (row := read_checkpoint(path))
    }
    if len(cases) != 10:
        raise ValueError(
            "Selected generation comparison has an incomplete attempt inventory."
        )
    active = ""

    def response(mode: str, request: Request) -> dict:
        row = cases[active]
        if (
            mode != selected
            or request.sources != row["source_map"]
            or content_fingerprint(request.context) != row["request_sha256"]
        ):
            raise ValueError(
                "Selected runtime context differs from the archived input."
            )
        return row

    app = ReliableRAG.open(target / "selected.json", response)
    dev = development()
    results = {}
    for active in sorted(cases):
        archived = cases[active]
        result = app.answer(dev.dataset.queries[active].question)
        if (
            result.answer != archived["answer"]
            or result.sources != archived["source_map"]
        ):
            raise ValueError(
                f"Selected runtime answer or attribution differs for {active}."
            )
        if bool(archived["failure"]) != (result.status == "unavailable"):
            raise ValueError("The selected runtime masked a saved provider failure.")
        results[active] = {
            "status": result.status,
            "answer_sha256": content_fingerprint(result.answer),
            "request_sha256": archived["request_sha256"],
            "returned_passages": len(result.sources),
        }
    checkpoint(
        target / "runtime-replay.json",
        {
            "mode": selected,
            "cases": results,
            "live_generation_requests": 0,
            "matches": len(results),
            "manifest_sha256": content_fingerprint(decision),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
