"""Use the frozen V3 pools where possible and capture any missing rankings read-only."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

from httpx import Limits
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION
from eval.candidate_pool import Pool, PoolRequest, build_pool, read_points, settings
from eval.datasets.initial.build import (
    CORPUS_ROOT,
    SOURCES,
    cache_source,
    compile_query,
    read_json,
    write_json,
)
from eval.datasets.initial.build import (
    ROOT as INITIAL,
)
from eval.evidence_mapping import digest
from eval.pilot_v2_1.validate import chunk_offset
from eval.run_evidence import (
    collection_snapshot,
    content_fingerprint,
    retrieval_runtime,
)

ROOT = Path(__file__).resolve().parent
NAMES = {"dev": "dev", "holdout": "test"}


def compile_design(name, drafts, designs, read):
    evidence, queries = {}, {}
    for key, design in designs.items():
        prior = drafts.get(key)
        question = design["question"] or prior["question"]
        draft = {
            "id": key,
            "family": prior["family"] if prior else f"{name}-{design['topic']}",
            "question": question,
            "topic": design["topic"],
            "intent": design["intent"],
            "question_provenance": "new_model_draft"
            if prior is None
            else "recovered_v3"
            if question == prior["question"]
            else "revised_v3",
        }
        query = compile_query(key, draft, design, [], {}, read, NAMES[name], evidence)
        clause_units = {
            clause: unit for unit in evidence.values() for clause in unit["clauses"]
        }
        query["attributes"]["exact_identifier"] = any(
            unit["asvs"] and unit["asvs"]["identifier"] in question
            for group in query["groups"].values()
            if group["role"] == "required"
            for alternative in group["alternatives"]
            for unit in (clause_units[c] for c in alternative["content"])
        )
        authority = {
            s
            for group in query["groups"].values()
            if group["role"] == "required"
            for s in group["authority_sources"]
        }
        query["attributes"]["source_scope"] = (
            next(iter(authority)) + "_only" if len(authority) == 1 else "cross_source"
        )
        queries[key] = query
    return queries, evidence


def locate_chunks(points, candidates, evidence, read, locate=None):
    by_doc = defaultdict(list)
    for unit in evidence.values():
        doc = unit["document"]
        by_doc[(doc["source"], doc["revision"], doc["path"])].extend(
            unit["clauses"].values()
        )
    locations = {}
    for key, point in points.items():
        meta = point["metadata"]
        doc = (meta["source"], meta["source_revision"], meta["file"])
        if key not in candidates and doc not in by_doc:
            continue
        if meta["chunk_id"] != key or SOURCES.get(doc[0]) != doc[1]:
            raise ValueError(f"Invalid point identity: {key}")
        source = read(*doc)
        text = point["page_content"]
        if key in candidates:
            candidate = candidates[key]
            expected = candidate.document
            if (
                doc != (expected.source, expected.revision, expected.path)
                or digest(text) != candidate.content_sha256
            ):
                raise ValueError(f"Candidate drift: {key}")
        start = (
            chunk_offset(source, text, meta["section_title"])
            if locate is None
            else locate(source, text, meta)
        )
        end = start + len(text)
        if key not in candidates and not any(
            start < clause["end"] and clause["start"] < end for clause in by_doc[doc]
        ):
            continue
        locations[key] = {
            "id": key,
            "source": doc[0],
            "revision": doc[1],
            "path": doc[2],
            "start": start,
            "end": end,
            "sha256": digest(text),
        }
    if not candidates.keys() <= locations.keys():
        raise ValueError("Candidate cache is missing points.")
    return dict(sorted(locations.items()))


def capture(name, scratch, client, points, embed, snapshot, read):
    folder = scratch / f"work_{name}_v3"
    specs = read_json(folder / "specs.json")
    old = Pool.model_validate(read_json(folder / "pool.json"))
    if old.request.model_dump(mode="json") != read_json(folder / "pool_req.json"):
        raise ValueError("Recovered V3 pool request differs.")
    if (
        old.provenance["retrieval_settings"] != settings()
        or old.request.collection_sha256 != snapshot["sha256"]
    ):
        raise ValueError("Recovered pool uses different retrieval conditions.")
    designs = read_json(ROOT / f"{name}-design.json")
    queries, evidence = compile_design(
        name, {row["id"]: row for row in specs}, designs, read
    )
    reused = {
        key: old.rankings[key]
        for key, query in queries.items()
        if query["question"] == old.request.questions.get(key)
    }
    fresh = {
        key: query["question"] for key, query in queries.items() if key not in reused
    }
    request = PoolRequest(
        split=NAMES[name], questions=fresh, collection_sha256=snapshot["sha256"]
    )
    generated = build_pool(request, client, embed)
    result = Pool(
        request=PoolRequest(
            split=NAMES[name],
            questions={key: query["question"] for key, query in queries.items()},
            collection_sha256=snapshot["sha256"],
        ),
        rankings={**reused, **generated.rankings},
        provenance={
            **generated.provenance,
            "snapshot": snapshot,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "runtime": retrieval_runtime(),
            "reused_v3_query_ids": sorted(reused),
            "generated_query_ids": sorted(fresh),
            "recovered_v3_pool_sha256": content_fingerprint(
                old.model_dump(mode="json")
            ),
        },
    )
    candidates = {
        point.id: point
        for methods in result.rankings.values()
        for ranking in methods.values()
        for point in ranking
    }
    if any(
        embed.token_count(points[key]["page_content"]) != item.tokens
        for key, item in candidates.items()
    ):
        raise ValueError("Candidate tokens differ from the cached tokenizer.")
    locations = locate_chunks(points, candidates, evidence, read)
    return {
        "design_queries": queries,
        "evidence": evidence,
        "pool": result.model_dump(mode="json"),
        "locations": locations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh capture path.")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )

    import torch

    from app.retriever.retriever import _embeddings

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    client = QdrantClient(
        url=str(Settings().qdrant_url),
        check_compatibility=False,
        timeout=10,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        snapshot = collection_snapshot(client, COLLECTION)
        for name in NAMES:
            initial = read_json(INITIAL / "packages" / name / "pool.json")
            if initial["request"]["collection_sha256"] != snapshot["sha256"]:
                raise ValueError(
                    "Active collection differs from the original split snapshot."
                )
        embed = _embeddings()
        embed.embed_query("Application security controls")
        points = read_points(client, COLLECTION)
        read = cache_source(CORPUS_ROOT)
        result = {
            name: capture(name, args.scratch, client, points, embed, snapshot, read)
            for name in NAMES
        }
        if collection_snapshot(client, COLLECTION) != snapshot:
            raise ValueError("The collection changed during capture.")
    finally:
        client.close()
    args.output.mkdir(parents=True)
    for name, item in result.items():
        directory = args.output / name
        directory.mkdir()
        for label, value in item.items():
            write_json(directory / f"{label}.json", value)
        print(
            name,
            len(item["design_queries"]),
            "questions",
            len(item["locations"]),
            "points",
            len(item["pool"]["provenance"]["reused_v3_query_ids"]),
            "pools reused",
        )


if __name__ == "__main__":
    main()
