import argparse
import json
import os
import platform
import random
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, sleep
from uuid import UUID, uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient

from app.cache import plan_cache
from app.classifier.classifier import _classifier_chain, classify
from app.config import Settings
from app.ingestion.corpus import CORPORA
from app.ingestion.ingest import (
    COLLECTION,
    MODEL_ID,
    MODEL_REVISION,
    existing_point_ids,
)
from app.llm.generator import (
    CITATION,
    INSUFFICIENT_CONTEXT,
    _generation_chain,
    generate_answer,
)
from app.llm.llm_router import (
    GEMINI_ATTEMPTS,
    GEMINI_MODEL,
    GROQ_RETRIES,
    REQUEST_TIMEOUT,
    Provider,
)
from app.models.plan import Plan, QueryType, SearchMode
from app.models.query import QueryRequest
from app.observability.historical import create_client
from app.observability.tracing import (
    PRICES,
    capture_observations,
    flush,
    observe,
    query_trace,
)
from app.planning.planner import _planner_chain, decide_plan
from app.retriever.retriever import execute_plan
from eval.metrics import retrieval_scores
from eval.run_evidence import collection_snapshot, retrieval_runtime, retrieval_settings

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(__file__).with_name("test_questions.yaml")
SYSTEMS = ("static", "dynamic", "pretrieve")
FINGERPRINT = "8a69f5ab2988789bb1a406579552eb6788f971aca9b2181b10fdf4a3a59f0934"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    file: str
    section_title: str
    requirements: list[str] = Field(default_factory=list)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expected_type: QueryType
    reference_answer: str
    relevant_sources: list[Evidence] = Field(min_length=1)
    relevant_chunks: list[UUID] = Field(min_length=1)


def load_dataset(path: Path = DATASET) -> list[Question]:
    questions = [
        Question.model_validate(item)
        for item in yaml.safe_load(path.read_text(encoding="utf-8"))
    ]
    if Counter(item.expected_type for item in questions) != dict.fromkeys(QueryType, 5):
        raise ValueError("The dataset must contain five questions per category.")
    ids, prompts = set(), set()
    for item in questions:
        query = QueryRequest(question=item.question).question
        if (
            not item.id.strip()
            or not item.reference_answer.strip()
            or item.id in ids
            or " ".join(query.casefold().split()) in prompts
            or len(set(item.relevant_chunks)) != len(item.relevant_chunks)
        ):
            raise ValueError(f"Invalid or duplicate annotation for {item.id}.")
        ids.add(item.id)
        prompts.add(" ".join(query.casefold().split()))
    return questions


def build_schedule(questions, systems, seed, repetitions, mode) -> list[dict]:
    jobs = []
    for rep in range(repetitions):
        rng = random.Random(seed + rep)
        order = rng.sample(questions, len(questions))
        arms = rng.sample(systems, len(systems))
        for i, question in enumerate(order):
            for j in range(len(arms)):
                jobs.append(
                    {
                        "rep": rep,
                        "system": arms[(i + j) % len(arms)],
                        "phase": "cold",
                        "id": question.id,
                    }
                )
        if mode == "cold-warm" and "pretrieve" in systems:
            for question in rng.sample(questions, len(questions)):
                jobs.append(
                    {
                        "rep": rep,
                        "system": "pretrieve",
                        "phase": "warm",
                        "id": question.id,
                    }
                )
    return jobs


def static_plan() -> Plan:
    return Plan(
        query_type=QueryType.DEFINITION,
        doc_subset=["asvs", "cheatsheets"],
        top_k=5,
        search_mode=SearchMode.SIMILARITY,
        created_at=datetime.now(UTC),
    )


def execute(
    item: Question, system: str, provider: Provider | None, namespace: str, client=None
) -> dict:
    start = perf_counter()
    output = {
        "classified": None,
        "plan": None,
        "cache_hit": None,
        "chunks": [],
        "failure": None,
    }
    stage = "validation"
    with capture_observations() as observations, query_trace(client) as trace:
        try:
            query = QueryRequest(question=item.question).question
            if system == "static":
                plan = static_plan()
            else:
                stage = "classification"
                with observe(stage):
                    kind = classify(query, provider=provider)
                output["classified"] = kind.value
                stage = "planning"
                if system == "dynamic":
                    with observe(stage):
                        plan = decide_plan(kind, query, provider=provider)
                else:
                    stage = "plan_cache"
                    with observe(stage) as cache:
                        plan, hit = plan_cache.get_or_create_plan(
                            kind,
                            query,
                            namespace=namespace,
                            planner=partial(decide_plan, provider=provider),
                        )
                        cache.metadata["cache_hit"] = hit
                    output["cache_hit"] = hit

            output["plan"] = plan.model_dump(mode="json")
            stage = "retrieval"
            with observe(stage, as_type="retriever"):
                documents = execute_plan(plan, query)
                sources_retrieved = [
                    {
                        key: doc.metadata[key]
                        for key in ("source", "file", "section_title", "chunk_id")
                    }
                    for doc in documents
                ]
            output["retrieved_sources"] = sources_retrieved
            output["chunks"] = [entry["chunk_id"] for entry in sources_retrieved]
            stage = "generation"
            with observe(stage):
                answer, sources = generate_answer(query, documents, provider=provider)
            output["answer"] = answer
            citations = set(CITATION.findall(answer))
            output["abstained"] = answer == INSUFFICIENT_CONTEXT
            output["citation_valid"] = (
                not citations
                if output["abstained"]
                else bool(citations)
                and citations <= {source.citation_id for source in sources}
            )
        except Exception as error:
            trace.failure = type(error).__name__
            output["failure"] = {"stage": stage, "category": trace.failure}
        output["latency_ms"] = round((perf_counter() - start) * 1000, 2)
        trace.metadata["system"] = system
        trace.metadata["benchmark"] = True

    output["observations"] = observations
    if "retrieved_sources" in output:
        chunks = [str(chunk) for chunk in item.relevant_chunks]
        sources = {(entry.source, entry.file) for entry in item.relevant_sources}
        by_file = {
            (entry["source"], entry["file"]) for entry in output["retrieved_sources"]
        }
        output["retrieval"] = {
            "actual": retrieval_scores(output["chunks"], chunks),
            "at_5": retrieval_scores(output["chunks"], chunks, 5),
            "source_coverage": len(sources & by_file) / len(sources),
        }
    return output


def token_counts(
    records: list[dict], reserve: int = 2000
) -> tuple[int | None, int, int]:
    totals = [record["usage"].get("total") for record in records]
    known = sum(count for count in totals if count is not None)
    missing = sum(
        coverage["expected"] - coverage["known"]
        if (coverage := record["metadata"].get("usage_coverage", {}).get("total"))
        else total is None
        for record, total in zip(records, totals, strict=True)
    )
    reported = (
        known if not records or any(count is not None for count in totals) else None
    )
    return reported, missing, known + missing * reserve


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def read_or_create(path: Path, config: dict, resume: bool) -> dict:
    if path.exists():
        if not resume:
            raise ValueError(
                "Results already exist. Use --resume with the same configuration."
            )
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        if checkpoint["config"] != config:
            raise ValueError(
                "Dataset, code, environment, or schedule changed. Use a new output path."
            )
        UUID(checkpoint["run_id"])
        if [row["job"] for row in checkpoint["rows"]] != config["schedule"][
            : len(checkpoint["rows"])
        ]:
            raise ValueError("Checkpoint does not match the scheduled prefix.")
        return checkpoint
    if resume:
        raise ValueError("There is no checkpoint at the output path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "run_id": str(uuid4()),
        "config": config,
        "warmups_ms": [],
        "rows": [],
    }
    atomic_json(path, checkpoint)
    return checkpoint


def namespace(run_id: str, rep: int) -> str:
    return f"pretrieve:eval:{UUID(run_id)}:{rep}"


def reconcile_cache(redis, checkpoint: dict) -> None:
    if "pretrieve" not in checkpoint["config"]["systems"]:
        return
    saved = {}
    for row in checkpoint["rows"]:
        job = row["job"]
        if job["system"] == "pretrieve" and row["plan"]:
            plan = Plan.model_validate(row["plan"])
            key = (
                f"{namespace(checkpoint['run_id'], job['rep'])}:{plan.query_type.value}"
            )
            saved[key] = plan.model_dump_json().encode()

    for rep in range(checkpoint["config"]["repetitions"]):
        prefix = namespace(checkpoint["run_id"], rep)
        for kind in QueryType:
            key = f"{prefix}:{kind.value}"
            current = redis.get(key)
            if current != saved.get(key):
                if key in saved:
                    redis.set(key, saved[key])
                elif current is not None:
                    redis.delete(key)


def integrity(settings: Settings, questions: list[Question]) -> str:
    client = QdrantClient(url=str(settings.qdrant_url))
    try:
        ids = existing_point_ids(client)
        digest = sha256("\n".join(sorted(ids)).encode()).hexdigest()
        if len(ids) != 5195 or digest != FINGERPRINT:
            raise ValueError("Qdrant point IDs differ from the frozen indexed corpus.")
        relevant = {str(chunk) for item in questions for chunk in item.relevant_chunks}
        points = {
            str(point.id): point.payload
            for point in client.retrieve(COLLECTION, list(relevant), with_payload=True)
        }
        if set(points) != relevant:
            raise ValueError("Some annotated chunks do not exist in the collection.")
        for item in questions:
            labels = [points[str(chunk)] for chunk in item.relevant_chunks]
            for source in item.relevant_sources:
                if not any(
                    all(
                        label["metadata"][key] == getattr(source, key)
                        for key in ("source", "file", "section_title")
                    )
                    and all(
                        f"**{tag}**" in label["page_content"]
                        for tag in source.requirements
                    )
                    for label in labels
                ):
                    raise ValueError(f"Qdrant evidence does not match {item.id}.")
        return digest
    finally:
        client.close()


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def retrieval_snapshot(settings: Settings) -> dict:
    client = QdrantClient(
        url=str(settings.qdrant_url), timeout=10, check_compatibility=False
    )
    try:
        return collection_snapshot(client, COLLECTION)
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the frozen evaluation dataset."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--mode", choices=("cold", "cold-warm"), default="cold-warm")
    parser.add_argument(
        "--provider", choices=("groq", "gemini", "auto"), default="groq"
    )
    parser.add_argument("--tokens-per-minute", type=int, default=7100)
    parser.add_argument("--minimum-interval", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1 or args.tokens_per_minute < 1 or args.minimum_interval < 0:
        parser.error(
            "Repetitions and token budget must be positive. Interval must be nonnegative."
        )
    if len(args.systems) != len(set(args.systems)):
        parser.error("Each system may be selected once.")
    settings = Settings()
    provider = None if args.provider == "auto" else args.provider
    models = {}
    if provider != "groq":
        models["gemini"] = GEMINI_MODEL
    if provider == "groq" or (
        provider is None
        and settings.groq_api_key
        and settings.groq_api_key.get_secret_value().strip()
        and settings.groq_model
    ):
        models["groq"] = settings.groq_model
    model = models["groq" if provider == "groq" else "gemini"]
    questions = load_dataset()
    schedule = build_schedule(
        questions, args.systems, args.seed, args.repetitions, args.mode
    )
    code = sorted(ROOT.glob("app/**/*.py")) + [
        Path(__file__),
        Path(__file__).with_name("metrics.py"),
        Path(__file__).with_name("run_evidence.py"),
        ROOT / "uv.lock",
    ]
    config = {
        "instrumentation_version": 2,
        "dataset_sha256": file_hash(DATASET),
        "code_sha256": sha256(
            "".join(file_hash(path) for path in code).encode()
        ).hexdigest(),
        "fingerprint": integrity(settings, questions),
        "collection_snapshot": retrieval_snapshot(settings),
        "retrieval_settings": retrieval_settings(static_plan()),
        "embedding_model": MODEL_ID,
        "embedding_revision": MODEL_REVISION,
        "corpus_revisions": {corpus.source: corpus.revision for corpus in CORPORA},
        "provider": args.provider,
        "model": model,
        "provider_models": models,
        "provider_transport": {
            "timeout_seconds": REQUEST_TIMEOUT,
            **({"gemini_max_attempts": GEMINI_ATTEMPTS} if "gemini" in models else {}),
            **({"groq_max_retries": GROQ_RETRIES} if "groq" in models else {}),
        },
        "price_usd_per_million": {
            key: list(PRICES[key]) for key in models.values() if key in PRICES
        },
        "unreported_attempt_token_reserve": 2000,
        "systems": list(args.systems),
        "schedule": schedule,
        "seed": args.seed,
        "mode": args.mode,
        "repetitions": args.repetitions,
        "tokens_per_minute": args.tokens_per_minute,
        "minimum_interval": args.minimum_interval,
        "trace": args.trace,
        "runtime": {
            **retrieval_runtime(),
            **{
                name: version(name)
                for name in (
                    "google-genai",
                    "groq",
                    "langchain-google-genai",
                    "langchain-groq",
                    "redis",
                )
            },
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "omp_threads": os.getenv("OMP_NUM_THREADS"),
            "mkl_threads": os.getenv("MKL_NUM_THREADS"),
        },
    }
    checkpoint = read_or_create(args.output, config, args.resume)
    redis = plan_cache._redis_client()
    production_keys = [f"plan:{kind.value}" for kind in QueryType]
    production = redis.mget(production_keys)
    client = create_client(settings) if args.trace else None
    try:
        reconcile_cache(redis, checkpoint)
        warmup = perf_counter()
        if not execute_plan(
            static_plan(), "Application security control documentation"
        ):
            raise ValueError("The retrieval warmup returned no documents.")
        checkpoint["warmups_ms"].append(round((perf_counter() - warmup) * 1000, 2))
        if set(args.systems) & {"dynamic", "pretrieve"}:
            _classifier_chain(provider)
            _planner_chain(provider)
        _generation_chain(provider)
        by_id = {item.id: item for item in questions}
        for job in schedule[len(checkpoint["rows"]) :]:
            started = perf_counter()
            row = execute(
                by_id[job["id"]],
                job["system"],
                provider,
                namespace(checkpoint["run_id"], job["rep"]),
                client,
            )
            row["job"] = job
            checkpoint["rows"].append(row)
            atomic_json(args.output, checkpoint)
            generations = [
                record
                for record in row["observations"]
                if record["type"] == "generation"
            ]
            tokens, missing, paced_tokens = token_counts(
                generations, config["unreported_attempt_token_reserve"]
            )
            print(
                f"{len(checkpoint['rows'])}/{len(schedule)} {job['phase']} {job['system']} {job['id']} "
                f"{row['latency_ms']:.0f} ms, {tokens if tokens is not None else 'unknown'} reported tokens, "
                f"{missing} missing attempt totals, {row['failure'] or 'success'}",
                flush=True,
            )
            if row["failure"] and any(
                record["failure"] == "rate_limit" for record in generations
            ):
                print(
                    "Provider quota reached. Checkpoint saved. Resume after quota recovers.",
                    flush=True,
                )
                return 75
            interval = max(
                args.minimum_interval, paced_tokens * 60 / args.tokens_per_minute
            )
            sleep(max(0, interval - (perf_counter() - started)))
    finally:
        if client is not None:
            flush(client)
        if redis.mget(production_keys) != production:
            raise RuntimeError("Production plan keys changed during the benchmark.")
        if retrieval_snapshot(settings) != config["collection_snapshot"]:
            raise RuntimeError("Qdrant collection changed during the benchmark.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
