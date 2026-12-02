"""Reconstruct the pilot's pools without changing the indexed collection."""

import argparse
import json
import os
import random
import re
from collections import Counter
from functools import cache
from hashlib import sha256
from math import log
from pathlib import Path
from time import perf_counter

import yaml
from httpx import Limits
from qdrant_client import QdrantClient, models

from eval.evidence_mapping import canonical_source, pinned_reader
from eval.evidence_schema import DocumentRef
from eval.run_evidence import collection_snapshot, json_bytes

ROOT = Path(__file__).resolve().parent
DEPTH = 10
SEED = 20261202
REPEATS = 3
TOKEN_PATTERN = re.compile(r"\b\w+\b")
METHODS = ("sim", "mmr", "bm25", "asvs_sim", "cheatsheets_sim")
SOURCES = {"asvs_sim": "asvs", "cheatsheets_sim": "cheatsheets"}


def words(text):
    return TOKEN_PATTERN.findall(text.casefold())


class BM25:
    """Okapi scoring with the negative-IDF floor used by rank_bm25."""

    def __init__(self, points):
        self.counts = {
            key: Counter(words(p["page_content"])) for key, p in points.items()
        }
        frequencies = Counter(
            word for counts in self.counts.values() for word in counts
        )
        n = len(points)
        self.idf = {
            word: log((n - df + 0.5) / (df + 0.5)) for word, df in frequencies.items()
        }
        floor = 0.25 * sum(self.idf.values()) / len(self.idf)
        self.idf = {
            word: score if score >= 0 else floor for word, score in self.idf.items()
        }
        sizes = {key: counts.total() for key, counts in self.counts.items()}
        average = sum(sizes.values()) / n
        self.norm = {
            key: 1.5 * (0.25 + 0.75 * size / average) for key, size in sizes.items()
        }

    def search(self, query):
        terms = Counter(word for word in words(query) if word in self.idf)
        scores = {
            key: sum(
                count * self.idf[word] * frequency * 2.5 / (frequency + self.norm[key])
                for word, count in terms.items()
                if (frequency := counts[word])
            )
            for key, counts in self.counts.items()
        }
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:DEPTH]


def read_points(client, collection):
    points = {}
    offset = None
    while True:
        rows, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True
        )
        for row in rows:
            points[str(row.id)] = row.payload
        if offset is None:
            return points


def source_anchors(questions, points, corpus_root):
    """Collect chunks intersecting a supplied source span. This is a pool-only oracle."""
    read = cache_source(corpus_root)
    by_file = {}
    for key, p in points.items():
        meta = p["metadata"]
        by_file.setdefault((meta["source"], meta["file"]), []).append(
            (key, p["page_content"])
        )
    output = {}
    for q in questions:
        hits = []
        for unit in q["evidence_units"]:
            path = unit["file"].split("/", 1)[1]
            source = read(unit["source"], unit["revision"], path)
            starts = [0]
            for line in source.splitlines(keepends=True):
                starts.append(starts[-1] + len(line))
            left, right = starts[unit["lines"][0] - 1], starts[unit["lines"][1]]
            for chunk, text in by_file[unit["source"], path]:
                if any(
                    max(left, match.start()) < min(right, match.end())
                    for match in re.finditer(re.escape(text), source)
                ):
                    hits.append((chunk, unit["eu_id"]))
        output[q["id"]] = {
            key: sorted(unit for candidate, unit in set(hits) if candidate == key)
            for key in sorted({key for key, _ in hits})
        }
    return output


def cache_source(root):
    reader = pinned_reader(root)

    @cache
    def read(source, revision, path):
        return canonical_source(
            reader(DocumentRef(source=source, revision=revision, path=path))
        )

    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--supplied", type=Path, default=ROOT / "supplied" / "pilot-v2.1.yaml"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--payload-output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.payload_output.exists():
        parser.error("Use new output paths.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import torch

    from app.config import Settings
    from app.ingestion.corpus import CORPUS_ROOT
    from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION, SOURCE_FIELD
    from app.retriever.retriever import _embeddings

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    questions = yaml.safe_load(args.supplied.read_bytes())["pilot_questions"]
    exports = {
        q["id"]: [j["chunk_id"] for j in q["baseline_chunk_judgments"]]
        for q in questions
    }
    embed = _embeddings()
    embed.embed_query(questions[0]["question"])
    client = QdrantClient(
        url=str(Settings().qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        before = collection_snapshot(client, COLLECTION)
        points = read_points(client, COLLECTION)
        index = BM25(points)
        anchors = source_anchors(questions, points, CORPUS_ROOT)
        rng = random.Random(SEED)
        runs = {q["id"]: {name: [] for name in METHODS} for q in questions}
        for trial in range(REPEATS):
            order = questions.copy()
            rng.shuffle(order)
            for question in order:
                methods = list(METHODS)
                rng.shuffle(methods)
                for name in methods:
                    started = perf_counter()
                    text = question["question"]
                    if name == "bm25":
                        results = index.search(text)
                    else:
                        vector = embed.embed_query(text)
                        query = (
                            models.NearestQuery(
                                nearest=vector,
                                mmr=models.Mmr(candidates_limit=20, diversity=0.5),
                            )
                            if name == "mmr"
                            else vector
                        )
                        scope = (
                            models.Filter(
                                must=[
                                    models.FieldCondition(
                                        key=SOURCE_FIELD,
                                        match=models.MatchValue(value=SOURCES[name]),
                                    )
                                ]
                            )
                            if name in SOURCES
                            else None
                        )
                        results = [
                            (str(point.id), point.score)
                            for point in client.query_points(
                                COLLECTION,
                                query=query,
                                using="",
                                query_filter=scope,
                                limit=DEPTH,
                                with_vectors=False,
                                with_payload=True,
                            ).points
                        ]
                    elapsed = (perf_counter() - started) * 1000
                    ranks = runs[question["id"]][name]
                    if ranks and [r[0] for r in ranks[0]["ranking"]] != [
                        r[0] for r in results
                    ]:
                        raise RuntimeError(
                            f"Ranking changed between repetitions: {name} {question['id']}"
                        )
                    ranks.append({"latency_ms": elapsed, "ranking": results})
        if collection_snapshot(client, COLLECTION) != before:
            raise ValueError("Collection changed during pool reconstruction.")
    finally:
        client.close()

    @cache
    def describe(key):
        p = points[key]
        m = p["metadata"]
        return dict(
            id=key,
            source=m["source"],
            file=m["file"],
            revision=m["source_revision"],
            tokens=embed.token_count(p["page_content"]),
        )

    output = {}
    for qid, methods in runs.items():
        output[qid] = {
            "methods": {
                name: {
                    "ranked": [
                        dict(describe(key), score=score)
                        for key, score in trials[0]["ranking"]
                    ],
                    "latency_ms": [t["latency_ms"] for t in trials],
                }
                for name, trials in methods.items()
            },
            "source_anchors": [
                dict(describe(key), units=units) for key, units in anchors[qid].items()
            ],
            "supplied_judgment_ids": exports[qid],
        }
    report = {
        "snapshot": before,
        "payload_sha256": sha256(json_bytes(points)).hexdigest(),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "depth": DEPTH,
        "seed": SEED,
        "repeats": REPEATS,
        "torch_threads": 4,
        "mmr": {"candidate_limit": 20, "diversity": 0.5},
        "source_filters": SOURCES,
        "dense_unfiltered": ["sim", "mmr"],
        "bm25": {
            "pattern": TOKEN_PATTERN.pattern,
            "casefold": True,
            "k1": 1.5,
            "b": 0.75,
            "negative_idf_floor": "0.25 * average_idf",
            "ties": "ascending chunk UUID",
        },
        "queries": output,
    }
    # The payload scratch file also permits resolving fixture prefixes independently of the pool.
    for target, data in ((args.output, report), (args.payload_output, points)):
        with target.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=True, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
