import argparse
import json
import os
import random
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from time import perf_counter
from typing import Annotated

from langchain_core.documents import Document
from pydantic import Field, model_validator
from qdrant_client import QdrantClient

from app.models.plan import Plan, PlanDecision, QueryType, SearchMode
from eval.evidence_mapping import map_result, pinned_reader, verify_mapping
from eval.evidence_metrics import evaluate
from eval.evidence_schema import SHA256, ChunkManifest, Dataset, Spec, Split


class RunConfig(Spec):
    split: Split
    plan: PlanDecision
    cutoffs: Annotated[
        list[Annotated[int, Field(strict=True, ge=1)]], Field(min_length=1)
    ]
    repeats: Annotated[int, Field(strict=True, ge=1, le=100)] = 1
    seed: Annotated[int, Field(strict=True)] = 0
    collection_sha256: SHA256

    @model_validator(mode="after")
    def check_run(self):
        if len(set(self.cutoffs)) != len(self.cutoffs):
            raise ValueError("Cutoffs must be distinct.")
        if self.plan.search_mode is SearchMode.HYBRID:
            raise ValueError("The current retriever does not support hybrid.")
        return self

    def execution_plan(self) -> Plan:
        # The executor never consults query_type. The placeholder keeps the production schema.
        return Plan(
            **self.plan.model_dump(),
            query_type=QueryType.POLICY,
            created_at=datetime(1970, 1, 1, tzinfo=UTC),
        )


def json_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def load_input(path: Path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique_keys), sha256(data).hexdigest()


def collection_snapshot(client: QdrantClient, collection: str) -> dict:
    info = client.get_collection(collection)
    digests = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True, with_vectors=True
        )
        for point in points:
            point_id = str(point.id)
            if point_id in digests:
                raise ValueError("Collection snapshot returned duplicate points.")
            digests[point_id] = sha256(
                json_bytes([point.payload, point.vector])
            ).hexdigest()
        if offset is None:
            break
    header = {
        "collection": collection,
        "config": info.config.model_dump(mode="json"),
        "schema": {
            key: value.model_dump(mode="json")
            for key, value in info.payload_schema.items()
        },
        "qdrant_version": client.info().version,
    }
    return {
        "sha256": sha256(json_bytes([header, sorted(digests.items())])).hexdigest(),
        "points": len(digests),
        "qdrant_version": header["qdrant_version"],
    }


def latency_summary(values: list[float]) -> dict:
    return {
        "mean_ms": mean(values),
        "median_ms": median(values),
        "p95_ms": quantiles(values, n=20, method="inclusive")[18]
        if len(values) > 1
        else values[0],
        "sd_ms": stdev(values) if len(values) > 1 else 0.0,
    }


def run(
    dataset: Dataset,
    manifest: ChunkManifest,
    config: RunConfig,
    retrieve: Callable[[Plan, str], list[Document]],
    count_tokens: Callable[[str], int],
) -> dict:
    selected = sorted(
        name for name, query in dataset.queries.items() if query.split == config.split
    )
    if not selected:
        raise ValueError("The selected split is empty.")
    plan = config.execution_plan()
    clauses = {
        name: unit.clauses[name] for name, unit in dataset.clause_units().items()
    }
    rng = random.Random(config.seed)
    rows = []
    for repetition in range(config.repeats):
        order = selected.copy()
        rng.shuffle(order)
        for query_id in order:
            query = dataset.queries[query_id]
            started = perf_counter()
            documents = retrieve(plan, query.question)
            latency_ms = (perf_counter() - started) * 1000
            if len(documents) > plan.top_k:
                raise ValueError("Retriever exceeded configured depth.")
            ranked = [map_result(doc, manifest, count_tokens) for doc in documents]
            rows.append(
                {
                    "query_id": query_id,
                    "repetition": repetition,
                    "attributes": query.attributes,
                    "latency_ms": latency_ms,
                    "ranked_chunks": [chunk.id for chunk in ranked],
                    "at_k": {
                        str(k): evaluate(query, clauses, ranked, k)
                        for k in sorted(config.cutoffs)
                    },
                }
            )

    aggregate = {}
    for cutoff in map(str, sorted(config.cutoffs)):
        scores = [row["at_k"][cutoff] for row in rows]
        summary = {}
        for name in scores[0]["metrics"]:
            values = [
                s["metrics"][name] for s in scores if s["metrics"][name] is not None
            ]
            summary[name] = {"mean": mean(values) if values else None, "n": len(values)}
        aggregate[cutoff] = {
            "metrics": summary,
            "judgments": {
                label: sum(s["judgments"][label] for s in scores)
                for label in ("relevant", "irrelevant", "unjudged")
            },
        }

    return {
        "version": 1,
        "config": config.model_dump(mode="json"),
        "query_count": len(selected),
        "rows": rows,
        "aggregate": aggregate,
        "retrieval_latency": latency_summary([row["latency_ms"] for row in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval against source-anchored evidence."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "fingerprint", help="Print the read-only local collection fingerprint."
    )
    trial = commands.add_parser("run")
    for name in ("dataset", "mappings", "config", "output"):
        trial.add_argument(f"--{name}", type=Path, required=True)
    trial.add_argument("--corpus-root", type=Path)
    args = parser.parse_args()

    # Set offline switches before loading the embedding stack.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from app.config import Settings
    from app.ingestion.corpus import CORPORA, CORPUS_ROOT
    from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION
    from app.retriever.retriever import _embeddings, execute_plan

    if args.command == "fingerprint":
        client = QdrantClient(
            url=str(Settings().qdrant_url), timeout=10, check_compatibility=False
        )
        try:
            print(json.dumps(collection_snapshot(client, COLLECTION), sort_keys=True))
        finally:
            client.close()
        return

    if args.output.exists():
        parser.error("Use a new output path.")
    dataset_data, dataset_sha = load_input(args.dataset)
    mappings_data, mappings_sha = load_input(args.mappings)
    config_data, config_sha = load_input(args.config)
    dataset = Dataset.model_validate(dataset_data)
    manifest = ChunkManifest.model_validate(mappings_data)
    config = RunConfig.model_validate(config_data)
    known = {corpus.source: corpus.revision for corpus in CORPORA}
    if any(known.get(source) != pin for source, pin in dataset.sources.items()):
        raise ValueError("Dataset pins differ from the indexed corpus revisions.")
    verify_mapping(dataset, manifest, pinned_reader(args.corpus_root or CORPUS_ROOT))
    warmup_query = next(
        (q for q in dataset.queries.values() if q.split == config.split), None
    )
    if warmup_query is None:
        raise ValueError("The selected split is empty.")

    client = QdrantClient(
        url=str(Settings().qdrant_url), timeout=10, check_compatibility=False
    )
    try:
        snapshot = collection_snapshot(client, COLLECTION)
        if snapshot["sha256"] != config.collection_sha256:
            raise ValueError(
                "The indexed collection differs from the configured fingerprint."
            )
        embeddings = _embeddings()
        # Warm the same mode and endpoint outside measured calls.
        execute_plan(config.execution_plan(), warmup_query.question)
        report = run(dataset, manifest, config, execute_plan, embeddings.token_count)
        if collection_snapshot(client, COLLECTION) != snapshot:
            raise ValueError("Collection changed during retrieval evaluation.")
    finally:
        client.close()

    report["provenance"] = {
        "dataset_sha256": dataset_sha,
        "mappings_sha256": mappings_sha,
        "config_sha256": config_sha,
        "snapshot": snapshot,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "code_sha256": {
            name: sha256(
                (Path(__file__).resolve().parents[1] / name).read_bytes()
            ).hexdigest()
            for name in (
                "eval/evidence_schema.py",
                "eval/evidence_mapping.py",
                "eval/evidence_metrics.py",
                "eval/run_evidence.py",
                "app/retriever/retriever.py",
            )
        },
        "context_token_definition": "MiniLM content tokens summed per returned chunk",
        "runtime": {
            "python": sys.version.split()[0],
            **{
                name: version(name)
                for name in ("qdrant-client", "langchain-qdrant", "torch")
            },
        },
        "source_revisions": dataset.sources,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, ensure_ascii=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
