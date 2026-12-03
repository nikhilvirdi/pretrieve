"""Freeze the validated static contract and replay its ordinary entry point."""

import argparse
import os
import platform
import random
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

from eval.retrieval_study.static_validation import OUTPUT, STATIC
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import CONFIG, StaticRetriever
from eval.static_retrieval.common import (
    ROOT,
    SEED,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.validate_baseline import capture_baseline

CODE = (
    "eval/static_retrieval/baseline.py",
    "eval/static_retrieval/chunking.py",
    "eval/static_retrieval/passages.py",
    "eval/candidate_pool.py",
    "app/ingestion/corpus.py",
    "app/ingestion/ingest.py",
    "uv.lock",
)
DEPENDENCIES = (
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "pydantic",
    "langchain-core",
)


def runtime() -> dict:
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "packages": {package: version(package) for package in DEPENDENCIES},
    }


def code_fingerprints() -> dict[str, str]:
    hashes = {}
    for relative in CODE:
        with (ROOT.parent / relative).open("rb") as stream:
            hashes[relative] = file_digest(stream, "sha256").hexdigest()
    return hashes


def frozen_manifest(directory: Path) -> dict:
    manifest = read_checkpoint(directory / "manifest.json")
    contract = read_checkpoint(directory / "selected.json")
    if (
        contract != manifest["contract"]
        or content_fingerprint(contract) != manifest["contract_sha256"]
    ):
        raise ValueError("Frozen configuration fingerprint differs.")
    if (
        manifest["code_sha256"] != code_fingerprints()
        or manifest["runtime"]["packages"] != runtime()["packages"]
    ):
        raise ValueError("Frozen code or dependency versions differ.")
    return manifest


def run(output: Path) -> None:
    offline()
    dev = development()
    prior = STATIC / "d-static"
    prior_hash = content_fingerprint(read_checkpoint(prior / "manifest.json"))
    c = STATIC / "c-algorithms"
    c_hash = content_fingerprint(read_checkpoint(c / "manifest.json"))
    summary = read_checkpoint(output / "b-budgets" / "summary.json")
    settings = read_checkpoint(CONFIG)
    directory = output / "c-frozen"
    manifest = {
        **dev.provenance,
        "contract": settings,
        "contract_sha256": content_fingerprint(settings),
        "code_sha256": code_fingerprints(),
        "runtime": runtime(),
        "seed": SEED,
        "entrypoint": "eval.static_retrieval.baseline.StaticRetriever",
        "scope": "both pinned sources; no hard filter",
        "ordering": "BM25 descending, UUID ascending; first child rank per parent",
        "context_policy": "whole ranked prefix with fixed count and content token cap",
        "fusion": None,
        "reranking": None,
        "judgment_snapshot_sha256": summary["snapshot_sha256"],
        "matched_validation": summary["arms"]["frozen/bm25"],
        "prior_quantitative_capture_sha256": prior_hash,
    }
    checkpoint(directory / "selected.json", settings)
    checkpoint(directory / "manifest.json", manifest)
    key = content_fingerprint(frozen_manifest(directory))
    retriever = StaticRetriever.open(config_path=directory / "selected.json")
    qids = sorted(dev.dataset.queries)
    random.Random(SEED).shuffle(qids)
    for qid in qids:
        path = directory / "queries" / f"{qid}.json.gz"
        if path.exists():
            replay_checkpoint(path, key)
            continue
        previous = replay_checkpoint(prior / "queries" / path.name, prior_hash)
        contenders = replay_checkpoint(c / "queries" / path.name, c_hash)
        result = capture_baseline(
            retriever,
            dev.dataset.queries[qid].question,
            contenders["arms"]["bm25"],
            previous["final_ids"],
        )
        checkpoint(path, {"query_id": qid, "manifest_sha256": key, **result})
    checkpoint(
        directory / "verified.json",
        {
            "queries": len(qids),
            "exact_candidate_and_final_matches": len(qids),
            "order": qids,
            "manifest_sha256": key,
        },
    )
    print(f"Verified all {len(qids)} candidate, parent and final rankings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
