"""Rank-blind pool expansion and paired scoring against frozen source anchors."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from eval.dataset_tools import group_clauses
from eval.evidence_mapping import RankedChunk
from eval.evidence_metrics import evaluate
from eval.evidence_schema import Query
from eval.run_evidence import content_fingerprint, latency_summary, summarize_scores
from eval.static_retrieval.common import SEED, Development, checkpoint
from eval.static_retrieval.passages import Passage, fit_context, map_passages

PRIMARY = ("evidence_recall", "required_condition_coverage", "aspect_coverage")


@dataclass(frozen=True)
class Trial:
    query: str
    arm: str
    k: int
    final: tuple[str, ...]
    candidates: tuple[str, ...]
    latency_ms: float
    sources: tuple[str, ...] | None = None
    compatible_probe: bool = True
    failure: str | None = None
    budget: int | None = None


class Review:
    """Reuse exact labels or verified contained negatives and leave open judgments explicit."""

    def __init__(
        self,
        dev: Development,
        passages: dict[str, Passage],
        tokens: Callable[[str], int],
    ):
        self.dev = dev
        self.passages = passages
        self.mappings = map_passages(passages, dev)
        self.chunks = {
            point_id: RankedChunk(
                point_id,
                tokens(p.text),
                tuple(self.mappings[point_id].fragments),
                p.span,
            )
            for point_id, p in passages.items()
        }

    def expand(
        self,
        pool: set[tuple[str, str]],
        audited_negatives: dict[tuple[str, str], str] | None = None,
    ) -> dict[str, dict[str, dict]]:
        records: dict[str, dict[str, dict]] = {}
        # The review input carries no method, rank, score, or experimental arm.
        order = sorted(
            pool, key=lambda pair: content_fingerprint(["rank-blind-v1", *pair])
        )
        for query_id, point_id in order:
            passage = self.passages[point_id]
            query = self.dev.dataset.queries[query_id]
            previous = self.dev.judgments[query_id].get(point_id)
            labels = {
                f.clause for f in self.chunks[point_id].fragments
            } & group_clauses(query)
            frozen_negative = next(
                (
                    key
                    for key in sorted(query.irrelevant_chunks)
                    if (
                        (mapping := self.dev.mappings.chunks[key]).document
                        == passage.document
                        and mapping.span.contains(passage.span)
                    )
                ),
                None,
            )
            if previous and previous["judgment"] == "relevant" and not labels:
                raise ValueError(
                    f"Previously positive passage lost its frozen anchor: {query_id}/{point_id}."
                )
            if labels and previous and previous["judgment"] == "irrelevant":
                raise ValueError(
                    f"New mapping conflicts with frozen judgment: {query_id}/{point_id}."
                )
            if previous and previous["judgment"] != "unjudged":
                label, reason = (
                    previous["judgment"],
                    "frozen judgment for identical chunk ID",
                )
            elif labels:
                label, reason = (
                    "relevant",
                    "verified intersection with a frozen evidence clause",
                )
            elif frozen_negative and not passage.prefix:
                label, reason = (
                    "irrelevant",
                    "whole passage contained in a reviewed negative source span",
                )
            else:
                label, reason = "unjudged", "semantic review required"
            audit_reason = (audited_negatives or {}).get((query_id, point_id))
            if audit_reason:
                if label != "unjudged":
                    raise ValueError(
                        "A semantic review attempted to replace a determined judgment."
                    )
                label, reason = "irrelevant", audit_reason
            records.setdefault(query_id, {})[point_id] = {
                "label": label,
                "reason": reason,
                "source": passage.document.model_dump(mode="json"),
                "span": passage.span.model_dump(mode="json"),
                "indexed_evidence_clauses": sorted(labels),
                "negative_parent_id": frozen_negative
                if label == "irrelevant" and not previous
                else None,
            }
        return records

    def evaluate(self, trial: Trial, judgments: dict[str, dict]) -> dict:
        if trial.sources is not None and any(
            self.passages[point_id].document.source not in trial.sources
            for point_id in trial.final + trial.candidates
        ):
            raise ValueError(
                "Capture returned a passage outside the assigned source scope."
            )
        query = self.dev.dataset.queries[trial.query]
        units = self.dev.dataset.clause_units()
        clauses = {key: unit.clauses[key] for key, unit in units.items()}
        negatives = {
            key for key, record in judgments.items() if record["label"] == "irrelevant"
        }
        query = query.model_copy(
            update={"irrelevant_chunks": negatives | query.irrelevant_chunks}
        )
        retained = fit_context(
            trial.final, lambda key: self.chunks[key].tokens, trial.k, trial.budget
        )
        final = [self.chunks[key] for key in retained]
        score = evaluate(query, clauses, final, trial.k)
        candidate = evaluate(
            query,
            clauses,
            [self.chunks[point_id] for point_id in trial.candidates],
            max(len(trial.candidates), 1),
        )
        required = {
            key for key, group in query.groups.items() if group.role == "required"
        }
        eligible = {
            key
            for key in required
            if any(
                all(
                    trial.sources is None
                    or units[clause].document.source in trial.sources
                    for clause in option.content | option.conditions
                )
                for option in query.groups[key].alternatives
            )
        }
        final_groups, candidate_groups = (
            set(score["completed"]),
            set(candidate["completed"]),
        )
        valid_probe = trial.compatible_probe and trial.failure is None
        score["metrics"].update(
            candidate_evidence_recall=candidate["metrics"]["evidence_recall"]
            if valid_probe
            else None,
            source_eligibility=len(eligible) / len(required),
            precision_lower=score["metrics"]["precision"],
            precision_upper=(
                score["judgments"]["relevant"] + score["judgments"]["unjudged"]
            )
            / trial.k,
        )
        if score["judgments"]["unjudged"]:
            score["metrics"]["precision"] = None
        return {
            **score,
            "query": trial.query,
            "arm": trial.arm,
            "k": trial.k,
            "budget": trial.budget,
            "scored_final": [chunk.id for chunk in final],
            "latency_ms": trial.latency_ms,
            "failure": trial.failure,
            "candidate_probe_valid": valid_probe,
            "candidate_judgments": candidate["judgments"],
            "source_exclusions": sorted(required - eligible),
            "candidate_misses": sorted(eligible - candidate_groups)
            if valid_probe
            else None,
            "ranking_misses": sorted((candidate_groups & required) - final_groups)
            if valid_probe
            else None,
            "final_misses": sorted(required - final_groups),
        }


def paired(deltas: list[float], draws: int = 4096) -> dict:
    """Percentile paired-query bootstrap and exact two-sided sign test."""
    n = len(deltas)
    if n == 0:
        return {"n": 0, "mean_delta": None, "ci95": None, "sign_test_p": None}
    rng = Random(SEED)
    samples = [mean(rng.choices(deltas, k=n)) for _ in range(draws)]
    bounds = quantiles(samples, n=40, method="inclusive")
    wins, losses = (
        sum(delta > 0 for delta in deltas),
        sum(delta < 0 for delta in deltas),
    )
    changed = wins + losses
    probability = min(
        1.0,
        2 * sum(comb(changed, k) for k in range(min(wins, losses) + 1)) / 2**changed,
    )
    return {
        "n": n,
        "mean_delta": mean(deltas),
        "ci95": [bounds[0], bounds[-1]],
        "sign_test_p": probability,
        "wins": wins,
        "losses": losses,
        "ties": n - changed,
    }


def summarize(
    rows: list[dict], queries: dict[str, Query], reference: str | dict[str, str]
) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault(row["arm"], {})[row["query"]] = row
    result = {}
    for arm, items in groups.items():
        baseline = groups[reference if isinstance(reference, str) else reference[arm]]
        valid = [row for row in items.values() if row["failure"] is None]
        deltas = {name: [] for name in PRIMARY}
        strata: dict[str, list[dict]] = {}
        for row in valid:
            peer = baseline.get(row["query"])
            if peer and peer["failure"] is None:
                for metric in PRIMARY:
                    left, right = row["metrics"][metric], peer["metrics"][metric]
                    if left is not None and right is not None:
                        deltas[metric].append(left - right)
            query = queries[row["query"]]
            for key in (
                "intent",
                "source_scope",
                "exact_identifier",
                "multi_aspect",
                "conditional",
                "terminology_mismatch",
            ):
                if key in query.attributes:
                    label = f"{key}={query.attributes[key]}"
                    strata.setdefault(label, []).append(row)
        metric_names = sorted({key for row in valid for key in row["metrics"]})
        result[arm] = {
            **summarize_scores(valid, metric_names),
            "latency": latency_summary([row["latency_ms"] for row in valid]),
            "failures": len(items) - len(valid),
            "probe_mismatches": sum(not row["candidate_probe_valid"] for row in valid),
            "paired_vs_reference": {
                key: paired(values) for key, values in deltas.items()
            },
            "strata": {
                label: summarize_scores(subset, metric_names)
                for label, subset in sorted(strata.items())
            },
        }
    return result


def analyze(
    output: Path,
    review: Review,
    trials: Iterable[Trial],
    reference: str | dict[str, str],
    provenance: dict,
    *,
    audited_negatives: dict[tuple[str, str], str] | None = None,
) -> None:
    trials = list(trials)
    pool = {
        (trial.query, point_id)
        for trial in trials
        for point_id in trial.final + trial.candidates
    }
    records = review.expand(pool, audited_negatives)
    snapshot = {
        "version": 1,
        "provenance": provenance,
        "protocol": "Rank-blind exact-anchor verification and reviewed-negative source-span transfer. Frozen labels are model-derived. Independent human review pending.",
        "query_judgments": records,
        "counts": dict(
            Counter(
                entry["label"] for query in records.values() for entry in query.values()
            )
        ),
    }
    checkpoint(output / "judgments-v1.json.gz", snapshot)
    final_pairs = {
        (trial.query, point_id) for trial in trials for point_id in trial.final
    }
    queue = []
    for query, point_id in sorted(
        pool, key=lambda pair: content_fingerprint(["rank-blind-v1", *pair])
    ):
        if (
            records[query][point_id]["label"] == "unjudged"
            and (query, point_id) in final_pairs
        ):
            queue.append(
                {
                    "query_id": query,
                    "point_id": point_id,
                    "question": review.dev.dataset.queries[query].question,
                    "source": records[query][point_id]["source"],
                    "text": review.passages[point_id].text,
                }
            )
    checkpoint(output / "final-review-queue-v1.json.gz", queue)
    rows = [review.evaluate(trial, records[trial.query]) for trial in trials]
    checkpoint(output / "scores-v1.json.gz", rows)
    checkpoint(
        output / "summary-v1.json",
        {
            "version": 1,
            "reference": reference,
            "judgments_sha256": content_fingerprint(snapshot),
            "open_final_judgments": len(queue),
            "pool_judgments": snapshot["counts"],
            "metrics_note": "Recall, aspect coverage, condition coverage, NDCG and MRR measure frozen anchored evidence. Incomplete precision is reported as an interval. Open judgments may support additional evidence not represented in the frozen anchors.",
            "arms": summarize(rows, review.dev.dataset.queries, reference),
        },
    )
