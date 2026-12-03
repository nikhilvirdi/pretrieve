"""Capture annotation pools for new holdout questions using the pinned index."""

import argparse
import os
import re
from pathlib import Path

import yaml
from httpx import Limits
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.ingest import (
    CHUNK_TOKENS,
    COLLECTION,
    CORPORA,
    MODEL_ID,
    MODEL_REVISION,
    OVERLAP_TOKENS,
    RecursiveCharacterTextSplitter,
    chunk_file,
    markdown_sections,
)
from eval.candidate_pool import Candidate, PoolRequest, build_pool, read_points
from eval.datasets.initial.build import CORPUS_ROOT, cache_source, read_json, write_json
from eval.datasets.initial.expansion.capture import compile_design, locate_chunks
from eval.evidence_mapping import digest
from eval.pilot_v2_1.validate import chunk_offset
from eval.run_evidence import collection_snapshot, retrieval_runtime

ROOT = Path(__file__).resolve().parent
INITIAL = ROOT.parent
PREVIOUS = INITIAL / "expanded" / "holdout"
HISTORY = INITIAL.parents[1] / "test_questions.yaml"


def provenance_locator(length):
    """Resolve repeated chunk text using the original ingestion UUID and scope."""
    corpora = {corpus.source: corpus for corpus in CORPORA}
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
        length_function=length,
        strip_whitespace=False,
    )

    def locate(source, text, metadata):
        try:
            return chunk_offset(source, text, metadata["section_title"])
        except ValueError:
            pass
        corpus = corpora[metadata["source"]]
        relative = metadata["file"]
        offsets = []
        offset = 0
        for section, _ in markdown_sections(source):
            left = source.index(section, offset)
            offset = left + len(section)
            parts = [chunk for chunk in splitter.split_text(section) if chunk == text]
            hits = [m.start() + left for m in re.finditer(re.escape(text), section)]
            if parts and len(hits) != len(parts):
                raise ValueError(f"Ambiguous repeated text inside {relative}.")
            if parts:
                offsets.extend(hits)
        ids = [
            chunk.id
            for chunk in chunk_file(source, corpus, relative, splitter)
            if chunk.page_content == text
        ]
        if len(ids) != len(offsets) or metadata["chunk_id"] not in ids:
            raise ValueError(f"Could not resolve indexed chunk {metadata['chunk_id']}.")
        return offsets[ids.index(metadata["chunk_id"])]

    return locate


def historical_candidates(points, embed):
    items = {}
    for row in yaml.safe_load(HISTORY.read_bytes()):
        for key in row["relevant_chunks"]:
            p = points[key]
            m = p["metadata"]
            items[key] = Candidate(
                id=key,
                document={
                    "source": m["source"],
                    "revision": m["source_revision"],
                    "path": m["file"],
                },
                content_sha256=digest(p["page_content"]),
                tokens=embed.token_count(p["page_content"]),
                score=0.0,
            )
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh capture directory.")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )

    import torch

    from app.retriever.retriever import _embeddings

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    reader = cache_source(CORPUS_ROOT)
    queries, evidence = compile_design(
        "holdout", {}, read_json(ROOT / "design.json"), reader
    )
    client = QdrantClient(
        url=str(Settings().qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        before = collection_snapshot(client, COLLECTION)
        parent = read_json(PREVIOUS / "pool.json")
        if before["sha256"] != parent["request"]["collection_sha256"]:
            raise ValueError(
                "Active index does not match the prior holdout collection."
            )
        embed = _embeddings()
        embed.embed_query("Application security controls")
        request = PoolRequest(
            split="test",
            collection_sha256=before["sha256"],
            questions={key: q["question"] for key, q in queries.items()},
        )
        pool = build_pool(request, client, embed)
        pool.provenance.update(
            snapshot=before,
            model=MODEL_ID,
            model_revision=MODEL_REVISION,
            runtime=retrieval_runtime(),
            generated_query_ids=sorted(queries),
        )
        points = read_points(client, COLLECTION)
        candidates = {
            c.id: c
            for methods in pool.rankings.values()
            for ranking in methods.values()
            for c in ranking
        }
        for key, candidate in candidates.items():
            if embed.token_count(points[key]["page_content"]) != candidate.tokens:
                raise ValueError(f"Tokenizer count drifted for {key}.")
        locate = provenance_locator(embed.token_count)
        locations = locate_chunks(points, candidates, evidence, reader, locate)
        historical = locate_chunks(
            points, historical_candidates(points, embed), {}, reader, locate
        )
        if collection_snapshot(client, COLLECTION) != before:
            raise ValueError("Index changed during capture.")
    finally:
        client.close()

    args.output.mkdir(parents=True)
    for name, data in (
        ("design_queries", queries),
        ("evidence", evidence),
        ("pool", pool.model_dump(mode="json")),
        ("locations", locations),
        ("historical_locations", historical),
    ):
        write_json(args.output / f"{name}.json", data)
    print(
        f"{len(queries)} new questions, {len(candidates)} candidates, {len(locations)} source locations."
    )


if __name__ == "__main__":
    main()
