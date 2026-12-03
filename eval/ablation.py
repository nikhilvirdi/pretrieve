"""Run read-only retrieval ablations on the frozen historical benchmark."""

import argparse
import json
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import combinations, product
from pathlib import Path
from statistics import mean
from time import perf_counter

from httpx import Limits
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION, SOURCE_FIELD
from app.models.plan import Plan, SearchMode
from app.retriever.retriever import MMR_DIVERSITY, MMR_FETCH_K, RetrievalError
from eval.metrics import retrieval_scores
from eval.report import read_results
from eval.run_eval import (
    DATASET,
    build_schedule,
    file_hash,
    integrity,
    load_dataset,
    static_plan,
)
from eval.run_evidence import (
    collection_snapshot,
    content_fingerprint,
    latency_summary,
    load_input,
    retrieval_runtime,
)

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "results/retrieval-replay.json"
CHECKPOINT = ROOT / "results/groq-controlled.json"
SNAPSHOT = ROOT / "pilot_v2_1/pools.json"
FACTORS = ("unrestricted", "dense", "fixed_5")
SUBSETS = ("all", "creator", "non_creator")
SOURCES = ("asvs", "cheatsheets")
CELLS = tuple(product((0, 1), repeat=3))


@dataclass(frozen=True)
class Treatment:
    sources: tuple[str, ...] | None
    mode: SearchMode
    depth: int
    candidate_depth: int = MMR_FETCH_K
    diversity: float = MMR_DIVERSITY

    def __post_init__(self):
        if self.mode not in (SearchMode.SIMILARITY, SearchMode.MMR):
            raise ValueError("Ablations support dense similarity and native MMR.")
        if self.sources is not None and (
            not self.sources
            or len(set(self.sources)) != len(self.sources)
            or not set(self.sources) <= set(SOURCES)
        ):
            raise ValueError(
                "Source scope must name existing corpora or be unrestricted."
            )
        if not 3 <= self.depth <= 8 or self.candidate_depth < self.depth:
            raise ValueError(
                "Final depth must be 3–8 and cannot exceed candidate depth."
            )
        if not 0 <= self.diversity <= 1:
            raise ValueError("Native MMR diversity must be in [0, 1].")


@dataclass(frozen=True)
class Arm:
    name: str
    settings: Treatment
    reference: str
    factors: tuple[int, ...] = ()


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    creator: str
    plan: Plan
    replay_ids: tuple[str, ...]
    labels: dict[str, tuple[str, str]]  # Chunk ID → (source, exact evidence identity).


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    source: str | None = None
    text: str | None = None


class LocalSearch:
    def __init__(self, client: QdrantClient):
        self.client = client

    def __call__(self, vector, treatment: Treatment, *, candidate: bool) -> list[Hit]:
        use_mmr = treatment.mode is SearchMode.MMR
        query = (
            models.NearestQuery(
                nearest=vector,
                mmr=models.Mmr(
                    candidates_limit=treatment.candidate_depth,
                    diversity=treatment.diversity,
                ),
            )
            if use_mmr
            else vector
        )
        scope = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key=SOURCE_FIELD,
                        match=models.MatchAny(any=list(treatment.sources)),
                    )
                ]
            )
            if treatment.sources is not None
            else None
        )
        points = self.client.query_points(
            COLLECTION,
            query=query,
            using="",
            query_filter=scope,
            limit=treatment.candidate_depth if candidate else treatment.depth,
            with_payload=not candidate,
            with_vectors=False,
        ).points
        hits = []
        for point in points:
            if candidate:
                hits.append(Hit(str(point.id), point.score))
                continue
            metadata = point.payload["metadata"]
            source = metadata["source"]
            if str(point.id) != metadata["chunk_id"] or source not in (
                treatment.sources or SOURCES
            ):
                raise ValueError(
                    "Returned point does not match its identity or source scope."
                )
            hits.append(
                Hit(str(point.id), point.score, source, point.payload["page_content"])
            )
        if len({hit.id for hit in hits}) != len(hits):
            raise ValueError("Qdrant returned duplicate point IDs.")
        return hits


def frozen_rows(replay, checkpoint, questions, order_seed):
    config = checkpoint["config"]
    if (
        replay["kind"] != "retrieval_only_plan_replay"
        or any(replay[key] != config[key] for key in ("dataset_sha256", "fingerprint"))
        or replay["source_run"] != checkpoint["run_id"]
    ):
        raise ValueError("Replay inputs do not match their frozen checkpoint.")
    selected = [order for order in replay["orders"] if order["seed"] == order_seed]
    if len(selected) != 1:
        raise ValueError("Select one of the archived replay seeds.")
    fresh = {
        row["job"]["id"]: row
        for row in checkpoint["rows"]
        if row["job"]["system"] == "dynamic"
        and row["job"]["phase"] == "cold"
        and row["job"]["rep"] == 0
        and row["plan"] is not None
    }
    rows = selected[0]["rows"]
    order = [
        job["id"]
        for job in build_schedule(questions, ["pretrieve"], order_seed, 1, "cold")
    ]
    if set(fresh) != set(order) or [row["id"] for row in rows] != order:
        raise ValueError(
            "Replay order or dynamic-plan inventory differs from its manifest."
        )
    creators = {}
    for row in rows:
        original = fresh[row["id"]]
        label = original["classified"]
        creator = creators.setdefault(label, original)
        plan = Plan.model_validate(row["plan"])
        if (
            not label
            or plan.query_type.value != label
            or row["classified"] != label
            or row["creator"] != creator["job"]["id"]
            or row["plan"] != creator["plan"]
            or len(row["chunks"]) > plan.top_k
            or len(set(row["chunks"])) != len(row["chunks"])
        ):
            raise ValueError(
                f"Frozen creator, plan, or ranking differs for {row['id']}."
            )
    return rows


def build_cases(client, questions, rows):
    gold = {str(key) for question in questions for key in question.relevant_chunks}
    points = client.retrieve(
        COLLECTION, sorted(gold), with_payload=True, with_vectors=False
    )
    labels = {}
    for point in points:
        payload = point.payload
        metadata = payload["metadata"]
        source = metadata["source"]
        if source not in SOURCES or metadata["chunk_id"] != str(point.id):
            raise ValueError("Historical gold point has invalid provenance.")
        identity = content_fingerprint(
            [source, metadata["file"], payload["page_content"]]
        )
        labels[str(point.id)] = (source, identity)
    if labels.keys() != gold:
        raise ValueError(
            "Historical gold points are missing from the pinned collection."
        )
    by_id = {q.id: q for q in questions}
    return [
        Case(
            row["id"],
            by_id[row["id"]].question,
            row["creator"],
            Plan.model_validate(row["plan"]),
            tuple(row["chunks"]),
            {str(key): labels[str(key)] for key in by_id[row["id"]].relevant_chunks},
        )
        for row in rows
    ]


def factorial_name(cell):
    return "factorial/" + "".join(map(str, cell))


def build_arms(case, suites, candidate_depths, diversities):
    arms = []
    if "factorial" in suites:
        for cell in CELLS:
            unrestricted, dense, fixed = cell
            arms.append(
                Arm(
                    factorial_name(cell),
                    Treatment(
                        None if unrestricted else tuple(case.plan.doc_subset),
                        SearchMode.SIMILARITY if dense else case.plan.search_mode,
                        5 if fixed else case.plan.top_k,
                    ),
                    factorial_name((0, 0, 0)),
                    cell,
                )
            )
    if "sweeps" in suites:
        for mode in (SearchMode.SIMILARITY, SearchMode.MMR):
            base = Treatment(None, mode, 5)
            reference = f"depth/{mode}/5"
            for tag, sources in (
                ("original", tuple(case.plan.doc_subset)),
                ("asvs", ("asvs",)),
                ("cheatsheets", ("cheatsheets",)),
                ("both-filtered", SOURCES),
                ("unrestricted", None),
            ):
                arms.append(
                    Arm(
                        f"scope/{mode}/{tag}", replace(base, sources=sources), reference
                    )
                )
            for depth in range(3, 9):
                arms.append(
                    Arm(f"depth/{mode}/{depth}", replace(base, depth=depth), reference)
                )
        base = Treatment(None, SearchMode.MMR, 5)
        for depth in candidate_depths:
            arms.append(
                Arm(
                    f"candidates/mmr/{depth}",
                    replace(base, candidate_depth=depth),
                    "depth/mmr/5",
                )
            )
        for diversity in diversities:
            arms.append(
                Arm(
                    f"diversity/mmr/{diversity:g}",
                    replace(base, diversity=diversity),
                    "depth/mmr/5",
                )
            )
    if not arms or len({arm.name for arm in arms}) != len(arms):
        raise ValueError("Expected distinct ablation arms.")
    return arms


def score(case, treatment, final, candidates, count_tokens):
    gold = {key: label[1] for key, label in case.labels.items()}
    required = set(gold.values())
    eligible = {
        label
        for source, label in case.labels.values()
        if treatment.sources is None or source in treatment.sources
    }

    def covered(hits):
        return {gold[hit.id] for hit in hits if hit.id in gold}

    row = {"source_excluded": sorted(required - eligible)}
    metrics = {"source_eligible_recall": len(eligible) / len(required)}
    if final is not None:
        ids = [hit.id for hit in final]
        final_gold = covered(final)
        relevant_ids = sum(key in gold for key in ids)
        metrics.update(
            evidence_recall=len(final_gold) / len(required),
            evidence_recall_at_5=len(covered(final[:5])) / len(required),
            evidence_redundancy=(relevant_ids - len(final_gold)) / relevant_ids
            if relevant_ids
            else None,
            context_tokens=sum(count_tokens(hit.text) for hit in final),
            returned=len(final),
        )
        for name, cutoff in (("actual", treatment.depth), ("at_5", 5)):
            metrics.update(
                {
                    f"{metric}_{name}": value
                    for metric, value in retrieval_scores(
                        ids, list(gold), cutoff
                    ).items()
                }
            )
    if candidates is not None:
        candidate_gold = covered(candidates)
        metrics["candidate_recall"] = len(candidate_gold) / len(required)
        metrics["candidate_recall_of_eligible"] = (
            len(candidate_gold) / len(eligible) if eligible else None
        )
        if final is not None:
            candidate_ids = [hit.id for hit in candidates]
            outside = sorted({hit.id for hit in final} - set(candidate_ids))
            prefix_agrees = [hit.id for hit in final] == candidate_ids[: len(final)]
            if outside or (treatment.mode is SearchMode.MMR and not prefix_agrees):
                row.update(
                    stage_attribution="probe_mismatch",
                    final_outside_probe=outside,
                    ordered_prefix_agrees=prefix_agrees,
                )
            else:
                # Similarity has no reranker. Its deeper dense probe diagnoses truncation.
                row.update(
                    stage_attribution="compatible_probe",
                    ordered_prefix_agrees=prefix_agrees,
                    candidate_selection_misses=sorted(eligible - candidate_gold),
                    final_ranking_misses=sorted(candidate_gold - final_gold),
                    final_ranking_stage="native_mmr"
                    if treatment.mode is SearchMode.MMR
                    else "dense_cutoff",
                )
                metrics["candidate_selection_miss_count"] = len(
                    row["candidate_selection_misses"]
                )
                metrics["final_ranking_miss_count"] = len(row["final_ranking_misses"])
    row["metrics"] = metrics
    return row


def balanced_jobs(cases, arms, seed, repetition):
    rng = random.Random(seed + repetition)
    questions = rng.sample(cases, len(cases))
    names = rng.sample(range(len(arms[cases[0].id])), len(arms[cases[0].id]))
    for offset, case in enumerate(questions):
        for index in names[offset % len(names) :] + names[: offset % len(names)]:
            yield case, arms[case.id][index]


def timed_search(search, vector, treatment, *, candidate):
    start = perf_counter()
    try:
        hits = search(vector, treatment, candidate=candidate)
    except (ApiException, TimeoutError) as error:
        return None, (perf_counter() - start) * 1000, type(error).__name__
    return hits, (perf_counter() - start) * 1000, None


def ranks(hits):
    return (
        None
        if hits is None
        else [
            {
                "id": hit.id,
                "score": hit.score,
                **({"source": hit.source} if hit.source else {}),
            }
            for hit in hits
        ]
    )


def execute(
    cases,
    vectors,
    search,
    count_tokens,
    *,
    suites,
    candidate_depths,
    diversities,
    seed,
    repeats,
):
    arms = {
        case.id: build_arms(case, suites, candidate_depths, diversities)
        for case in cases
    }
    rows = []
    for repetition in range(repeats):
        jobs = list(balanced_jobs(cases, arms, seed, repetition))
        # Finish measured final calls before probing candidates in a separate pass.
        finals = [
            timed_search(search, vectors[case.id], arm.settings, candidate=False)
            for case, arm in jobs
        ]
        probes = {}
        for (case, arm), (final, latency, failure) in zip(jobs, finals, strict=True):
            treatment = arm.settings
            # Probe identity ignores the final limit. Identical probes in this repetition share one observation.
            key = (
                case.id,
                treatment.sources,
                treatment.mode,
                treatment.candidate_depth,
                treatment.diversity if treatment.mode is SearchMode.MMR else None,
            )
            reused = key in probes
            if not reused:
                probes[key] = timed_search(
                    search, vectors[case.id], treatment, candidate=True
                )
            candidate, probe_latency, probe_failure = probes[key]
            rows.append(
                {
                    "query_id": case.id,
                    "creator_id": case.creator,
                    "creator": case.id == case.creator,
                    "repetition": repetition,
                    "arm": arm.name,
                    "reference": arm.reference,
                    "factors": arm.factors,
                    "settings": asdict(treatment),
                    "final": ranks(final),
                    "candidate_probe": ranks(candidate),
                    "candidate_probe_reused": reused,
                    "retrieval_latency_ms": latency,
                    "candidate_probe_latency_ms": probe_latency,
                    "retrieval_failure": failure,
                    "candidate_probe_failure": probe_failure,
                    **score(case, treatment, final, candidate, count_tokens),
                }
            )
            if failure is None:
                rows[-1]["metrics"]["retrieval_latency_ms"] = latency
    return rows


def summary(values):
    return {"n": len(values), "mean": mean(values) if values else None}


def by_query(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["query_id"], []).append(record["metrics"])
    metrics = sorted({key for rows in grouped.values() for row in rows for key in row})
    return {
        query: {
            key: mean(values)
            for key in metrics
            if (values := [row[key] for row in rows if row.get(key) is not None])
        }
        for query, rows in grouped.items()
    }


def mean_by_metric(records):
    queries = by_query(records)
    keys = sorted({key for metrics in queries.values() for key in metrics})
    return {
        key: summary([metrics[key] for metrics in queries.values() if key in metrics])
        for key in keys
    }


def paired_differences(rows):
    indexed = {(row["query_id"], row["repetition"], row["arm"]): row for row in rows}
    pairs = []
    for row in rows:
        base = indexed[row["query_id"], row["repetition"], row["reference"]]
        deltas = {
            key: value - base["metrics"][key]
            for key, value in row["metrics"].items()
            if value is not None and base["metrics"].get(key) is not None
        }
        pairs.append(
            {
                key: row[key]
                for key in ("query_id", "repetition", "creator", "arm", "reference")
            }
            | {
                "metrics": deltas,
                "effective_change": row["settings"] != base["settings"],
            }
        )
    return pairs


def interaction_rows(rows):
    blocks = {}
    for row in rows:
        if row["factors"]:
            blocks.setdefault((row["query_id"], row["repetition"]), {})[
                tuple(row["factors"])
            ] = row
    results = []
    for (query, repetition), block in blocks.items():
        if set(block) != set(CELLS):
            raise ValueError("Factorial contrasts require all eight assigned cells.")
        keys = set.intersection(*(set(row["metrics"]) for row in block.values()))
        keys = sorted(
            key
            for key in keys
            if all(row["metrics"][key] is not None for row in block.values())
        )
        for size in (1, 2, 3):
            for cols in combinations(range(3), size):
                # Difference, difference of differences, or third difference, averaged over remaining cells.
                contrast = {
                    key: sum(
                        (-1) ** (size - sum(cell[col] for col in cols))
                        * row["metrics"][key]
                        for cell, row in block.items()
                    )
                    / (2 ** (3 - size))
                    for key in keys
                }
                results.append(
                    {
                        "query_id": query,
                        "repetition": repetition,
                        "creator": block[CELLS[0]]["creator"],
                        "effect": " × ".join(FACTORS[col] for col in cols),
                        "metrics": contrast,
                    }
                )
    return results


def summarize(rows):
    pairs, interactions = paired_differences(rows), interaction_rows(rows)
    summaries = {}
    for subset in SUBSETS:

        def select(records, field):
            groups = {}
            for r in records:
                if subset == "all" or r["creator"] == (subset == "creator"):
                    groups.setdefault(r[field], []).append(r)
            return groups

        summaries[subset] = {
            "arms": {
                name: {
                    "queries": len({r["query_id"] for r in arm}),
                    "trials": len(arm),
                    "metrics": mean_by_metric(arm),
                    "retrieval_latency": latency_summary(
                        [
                            r["retrieval_latency_ms"]
                            for r in arm
                            if r["retrieval_failure"] is None
                        ]
                    ),
                    "retrieval_failures": sum(
                        r["retrieval_failure"] is not None for r in arm
                    ),
                    "probe_failures": sum(
                        r["candidate_probe_failure"] is not None for r in arm
                    ),
                    "stage_attribution": dict(
                        Counter(r.get("stage_attribution", "unavailable") for r in arm)
                    ),
                }
                for name, arm in select(rows, "arm").items()
            },
            "paired_differences": {
                name: {
                    "metrics": mean_by_metric(group),
                    "effective_query_count": len(
                        {r["query_id"] for r in group if r["effective_change"]}
                    ),
                }
                for name, group in select(pairs, "arm").items()
            },
            "factorial_effects": {
                name: mean_by_metric(group)
                for name, group in select(interactions, "effect").items()
            },
        }
    return {
        "subsets": summaries,
        "paired_per_query_repetition": pairs,
        "factorial_effects_per_query_repetition": interactions,
    }


def verify_parity(cases, rows, execute_plan):
    first = {(r["query_id"], r["arm"]): r for r in rows if r["repetition"] == 0}
    results = {}

    def ordered_ids(plan, question):
        try:
            return [
                doc.metadata["chunk_id"] for doc in execute_plan(plan, question)
            ], None
        except RetrievalError as error:
            return None, type(error).__name__

    for case in cases:
        saved = first[case.id, "factorial/000"]["final"]
        unconstrained = first[case.id, "factorial/111"]["final"]
        current, current_failure = ordered_ids(case.plan, case.question)
        static, static_failure = ordered_ids(static_plan(), case.question)
        initial = [point["id"] for point in saved] if saved is not None else None
        all_off = (
            [point["id"] for point in unconstrained]
            if unconstrained is not None
            else None
        )
        results[case.id] = {
            "original_matches_production": current is not None and initial == current,
            "all_off_matches_static": static is not None and all_off == static,
            "original_matches_archived": initial == list(case.replay_ids),
            "production_ids": current,
            "static_ids": static,
            "production_failure": current_failure,
            "static_failure": static_failure,
            "archived_ids": case.replay_ids,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suite", choices=("factorial", "sweeps", "all"), default="all"
    )
    parser.add_argument("--order-seed", type=int, default=20261130)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--candidate-depths", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument(
        "--diversities", type=float, nargs="+", default=[0.25, 0.5, 0.75]
    )
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.repeats <= 30:
        parser.error("Use a fresh output path and 1–30 repetitions.")
    if (
        len(set(args.candidate_depths)) != len(args.candidate_depths)
        or any(not 5 <= value <= 500 for value in args.candidate_depths)
        or len(set(args.diversities)) != len(args.diversities)
        or any(not 0 <= value <= 1 for value in args.diversities)
    ):
        parser.error(
            "Use distinct sweep depths in [5, 500] and diversity values in [0, 1]."
        )
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    import torch

    from app.config import Settings
    from app.retriever.retriever import _embeddings, execute_plan

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    suites = ("factorial", "sweeps") if args.suite == "all" else (args.suite,)
    replay, replay_sha = load_input(REPLAY)
    checkpoint = read_results(CHECKPOINT)
    questions = load_dataset()
    selected = frozen_rows(replay, checkpoint, questions, args.order_seed)
    expected_snapshot, snapshot_source_sha = load_input(SNAPSHOT)
    settings = Settings()
    integrity(settings, questions)
    client = QdrantClient(
        url=str(settings.qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        before = collection_snapshot(client, COLLECTION)
        if before != expected_snapshot["snapshot"]:
            raise ValueError("Collection differs from the frozen full snapshot.")
        cases = build_cases(client, questions, selected)
        embed = _embeddings()
        embed.embed_query(cases[0].question)
        search = LocalSearch(client)
        vectors, embedding = {}, {}
        for case in cases:
            started = perf_counter()
            vectors[case.id] = embed.embed_query(case.question)
            embedding[case.id] = {
                "ms": (perf_counter() - started) * 1000,
                "vector_sha256": content_fingerprint(vectors[case.id]),
            }
        for mode in (SearchMode.SIMILARITY, SearchMode.MMR):
            warmup = Treatment(None, mode, 5)
            search(vectors[cases[0].id], warmup, candidate=False)
            search(vectors[cases[0].id], warmup, candidate=True)
        count_tokens = cache(embed.token_count)
        rows = execute(
            cases,
            vectors,
            search,
            count_tokens,
            suites=suites,
            candidate_depths=args.candidate_depths,
            diversities=args.diversities,
            seed=args.seed,
            repeats=args.repeats,
        )
        parity = (
            verify_parity(cases, rows, execute_plan) if "factorial" in suites else None
        )
        if collection_snapshot(client, COLLECTION) != before:
            raise ValueError("Collection changed during the ablation.")
    finally:
        client.close()

    report = {
        "version": 1,
        "status": "historical diagnostic only",
        "manifest": {
            "dataset_sha256": file_hash(DATASET),
            "checkpoint_sha256": file_hash(CHECKPOINT),
            "replay_sha256": replay_sha,
            "snapshot_source_sha256": snapshot_source_sha,
            "snapshot": before,
            "frozen_order_seed": args.order_seed,
            "schedule_seed": args.seed,
            "repeats": args.repeats,
            "suites": suites,
            "sweep_candidate_depths": args.candidate_depths,
            "sweep_diversities": args.diversities,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "corpus_revisions": checkpoint["config"]["corpus_revisions"],
            "query_settings": {
                "collection": COLLECTION,
                "distance": "cosine",
                "vector_name": "",
                "source_field": SOURCE_FIELD,
                "source_predicate": "MatchAny",
                "search_params": None,
                "with_vectors": False,
                "final_with_payload": True,
                "candidate_with_payload": False,
            },
            "runtime": retrieval_runtime(),
            "code_sha256": {
                str(path.relative_to(ROOT.parent).as_posix()): file_hash(path)
                for path in (
                    Path(__file__).resolve(),
                    ROOT / "metrics.py",
                    ROOT / "run_evidence.py",
                    ROOT.parent / "app/retriever/retriever.py",
                    ROOT.parent / "app/ingestion/ingest.py",
                    ROOT.parent / "uv.lock",
                )
            },
            "candidate_definition": "dense top-C probe or native MMR with final limit equal to configured candidate limit",
            "score_definition": "historical known positives; exact-text, same-document equivalence",
            "latency_definition": "warm final client call and response processing; embedding and probes separate",
            "embedding": embedding,
        },
        "cases": {
            case.id: {
                "creator": case.creator,
                "plan": case.plan.model_dump(mode="json"),
                "known_evidence": case.labels,
            }
            for case in cases
        },
        "parity": parity,
        "rows": rows,
        **summarize(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            report, stream, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        stream.write("\n")
    if parity and any(
        not p["original_matches_production"] or not p["all_off_matches_static"]
        for p in parity.values()
    ):
        raise SystemExit(
            "Current rank parity failed. Inspect the saved diagnostic before interpreting contrasts."
        )


if __name__ == "__main__":
    main()
