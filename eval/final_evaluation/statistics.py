"""Grouped paired estimates, multiplicity control and per-arm summaries."""

import itertools
import random
from collections import Counter, defaultdict
from statistics import mean, median, quantiles, stdev

from eval.final_evaluation.protocol import ARMS, COMPARISONS, SEED


def summary(values):
    values = [value for value in values if value is not None]
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "sd": None,
            "p05": None,
            "p95": None,
        }
    cutoffs = (
        quantiles(values, n=20, method="inclusive") if len(values) > 1 else values * 19
    )
    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "sd": stdev(values) if len(values) > 1 else 0.0,
        "p05": cutoffs[0],
        "p95": cutoffs[-1],
    }


def groups(dataset):
    keys = {qid: qid for qid in dataset.queries}
    owners = {}

    def root(qid):
        while qid != keys[qid]:
            qid = keys[qid]
        return qid

    for qid, query in sorted(dataset.queries.items()):
        members = {("family", query.family)} | {
            ("clause", cid)
            for group in query.groups.values()
            for option in group.alternatives
            for cid in option.content | option.conditions
        }
        for member in sorted(members):
            a, b = sorted((root(qid), root(owners.setdefault(member, qid))))
            keys[b] = a
    return {qid: root(qid) for qid in keys}


def paired(left, right, cluster):
    qids = [
        qid
        for qid in sorted(left.keys() & right.keys())
        if left[qid] is not None and right[qid] is not None
    ]
    differences = {qid: left[qid] - right[qid] for qid in qids}
    values = list(differences.values())
    if not values:
        return {
            "n": 0,
            "clusters": 0,
            "delta": None,
            "ci95": None,
            "p_value": None,
            "per_query": {},
        }
    by_group = defaultdict(list)
    for qid, value in differences.items():
        by_group[cluster[qid]].append(value)
    blocks = [(sum(items), len(items)) for items in by_group.values()]
    totals = [value for value, _ in blocks]
    rng = random.Random(SEED + 19)
    size = len(blocks)
    estimate = mean(values)
    interval, p = None, None
    if size > 1:
        samples = []
        for _ in range(4000):
            pick = rng.choices(blocks, k=size)
            samples.append(sum(value for value, _ in pick) / sum(n for _, n in pick))
        ranks = quantiles(samples, n=40, method="inclusive")
        interval = [ranks[0], ranks[-1]]
        threshold = abs(sum(totals)) - 1e-12
        signs = (
            itertools.product((-1, 1), repeat=size)
            if size <= 14
            else (rng.choices((-1, 1), k=size) for _ in range(8000))
        )
        extreme = sum(
            abs(sum(sign * value for sign, value in zip(draw, totals, strict=True)))
            >= threshold
            for draw in signs
        )
        p = extreme / (2**size) if size <= 14 else (extreme + 1) / 8001
    scale = stdev(values) if len(values) > 1 else 0
    baseline = mean(right[qid] for qid in qids)
    return {
        "n": len(values),
        "clusters": size,
        "delta": estimate,
        "relative_delta": estimate / baseline if baseline else None,
        "paired_standardized_delta": estimate / scale if scale else None,
        "ci95": interval,
        "p_value": p,
        "wins": sum(value > 1e-12 for value in values),
        "ties": sum(abs(value) <= 1e-12 for value in values),
        "losses": sum(value < -1e-12 for value in values),
        "per_query": differences,
    }


def holm(results):
    tested = sorted(
        (entry for entry in results if entry["p_value"] is not None),
        key=lambda entry: entry["p_value"],
    )
    adjusted = 0.0
    for i, entry in enumerate(tested):
        adjusted = min(1.0, max(adjusted, (len(tested) - i) * entry["p_value"]))
        entry["p_holm"] = adjusted


def comparative(dataset, captures, retrieved, answers):
    cluster = groups(dataset)
    metrics = {
        name: {arm: {} for arm in ARMS}
        for name in (
            "retrieval_native",
            "retrieval_matched",
            "retrieval_attempt",
            "answer_valid",
            "answer_attempt",
            "time",
        )
    }
    outputs = {arm: {} for arm in ARMS}
    for arm in ARMS:
        records = [row for row in captures.values() if row["arm"] == arm]
        rows = [row for row in retrieved.values() if row["arm"] == arm]
        selected = [row for row in answers.values() if row["arm"] == arm]
        if not records:
            continue
        for name, mode in (
            ("retrieval_native", "native"),
            ("retrieval_matched", "matched"),
        ):
            metrics[name][arm] = {
                row["query"]: row[mode]["metrics"] for row in rows if row.get(mode)
            }
        metrics["retrieval_attempt"][arm] = {
            row["query"]: {
                "evidence_recall": row["native"]["metrics"]["evidence_recall"]
                if row["native"]
                else 0.0,
                "required_condition_coverage": (
                    row["native"]["metrics"]["required_condition_coverage"]
                    if row["native"]
                    else 0.0
                    if dataset.queries[row["query"]].required_conditions
                    else None
                ),
            }
            for row in rows
        }
        metrics["answer_valid"][arm] = {
            row["query"]: row["grades"]
            for row in selected
            if row["valid"] and row["grades"]
        }
        metrics["answer_attempt"][arm] = {
            row["query"]: {
                "required_answer_coverage": row["required_coverage_per_attempt"],
                "required_condition_coverage": row[
                    "required_condition_coverage_per_attempt"
                ],
                "available": float(row["valid"]),
                "abstained": float(row["status"] == "insufficient"),
                "provider_failure": float(row["provider_failure"]),
            }
            for row in selected
        }
        metrics["time"][arm] = {
            row["query"]: row["duration_ms"]
            | {
                "active_e2e_ms": row["active_ms"]
                if row["generation_selected"] and not row["failure"]
                else None,
                "active_selected_attempt_ms": row["active_ms"]
                if row["generation_selected"]
                else None,
                "wall_selected_attempt_ms": row["wall_ms"]
                if row["generation_selected"]
                else None,
                "throttle_selected_attempt_ms": row["throttle_ms"]
                if row["generation_selected"]
                else None,
            }
            for row in records
        }
        counts = Counter()
        usage, costs, cache_discount = Counter(), Counter(), Counter()
        for row in records:
            if row["failure"]:
                counts[f"{row['failure']['stage']}:{row['failure']['reason']}"] += 1
            for stage, item in row["stages"].items():
                if not item.get("attempted"):
                    continue
                counts[f"{stage}_calls"] += 1
                counts["calls"] += 1
                if item.get("failure"):
                    counts["failed_provider_calls"] += 1
                known = item.get("usage", {})
                if not known:
                    counts["calls_with_unknown_usage"] += 1
                for token, amount in known.items():
                    usage[token] += amount
                    usage[f"{stage}_{token}"] += amount
                cost = (
                    known.get("input", 0) * 0.15 + known.get("output", 0) * 0.60
                ) / 1_000_000
                costs[stage] += cost
                cached = (
                    item.get("observation", {})
                    .get("metadata", {})
                    .get("cached_input_tokens")
                )
                if isinstance(cached, int) and 0 <= cached <= known.get("input", 0):
                    usage["provider_prompt_cached_input"] += cached
                    cache_discount[stage] += cached * (0.15 - 0.075) / 1_000_000
                counts["retries"] += item.get("retries", 0)
                counts["fallbacks"] += bool(item.get("fallback"))
        annotations = {row["query"]: row for row in rows}
        outputs[arm] = {
            "questions": len(records),
            "retrieved": sum(row["retrieval_ok"] for row in records),
            "generation_selected": len(selected),
            "generation_sent": counts["generation_calls"],
            "valid_output": sum(row["valid"] for row in selected),
            "provider_failures_selected": sum(
                row["provider_failure"] for row in selected
            ),
            "reviewed_substantive": sum(row["judged_units"] > 0 for row in selected),
            "abstentions": sum(row["status"] == "insufficient" for row in selected),
            "partials": sum(
                bool((row["grades"] or {}).get("partial")) for row in selected
            ),
            "per_stage_and_failure_counts": counts,
            "provider_usage": usage,
            "estimated_list_price_by_stage_usd": costs,
            "estimated_list_price_usd": sum(costs.values()),
            "cache_hits": sum(row["cache_hit"] is True for row in records),
            "cache_creators": sum(row["cache_hit"] is False for row in records),
            "cache_creator_queries": {
                row["classified"]: row["query"]
                for row in records
                if row["cache_hit"] is False
            },
            "predicted_confusion": Counter(
                f"{annotations[row['query']]['intent']}::{row['classified']}"
                for row in records
                if row["classified"]
            ),
            "same_type_cache_witness": Counter(
                f"{row['classified']}:{row['cache_hit']}"
                for row in records
                if row["cache_hit"] is not None
            ),
            "retrieval_categories": Counter(
                flag
                for row in rows
                if row["native"]
                for flag in (
                    name
                    for name, value in {
                        "missing_groups": row["native"]["missing_required_groups"],
                        "missing_conditions": row["native"]["completeness"][
                            "required_condition_coverage"
                        ]["missing"],
                        "candidate_or_proxy_miss": row["native"]["candidate_misses"],
                        "selection_miss": row["native"]["context_selection_misses"],
                    }.items()
                    if value
                )
            ),
            "answer_failure_categories": Counter(
                reason for row in selected for reason in row["failure_categories"]
            ),
        }
        if counts["calls"]:
            outputs[arm]["estimated_prompt_cache_discount_by_stage_usd"] = (
                cache_discount
            )
            outputs[arm][
                "estimated_list_price_after_reported_prompt_cache_discount_usd"
            ] = sum(costs.values()) - sum(cache_discount.values())
    breakdown = {}
    for name, comparisons in metrics.items():
        breakdown[name] = {}
        for arm, rows in comparisons.items():
            keys = sorted({key for row in rows.values() for key in row})
            totals = {
                key: summary(row.get(key) for row in rows.values())
                for key in keys
                if key
                not in {"labels", "flags", "covered_groups", "covered_conditions"}
            }
            by_intent = {
                intent: {
                    key: summary(
                        row.get(key)
                        for qid, row in rows.items()
                        if dataset.queries[qid].attributes["intent"] == intent
                    )
                    for key in totals
                }
                for intent in sorted(
                    {query.attributes["intent"] for query in dataset.queries.values()}
                )
            }
            breakdown[name][arm] = {"all": totals, "intent": by_intent}
    contrast = {}
    selected = []
    for left, right in COMPARISONS:
        pair = f"{left}-{right}"
        contrast[pair] = descendants = {}
        for name, observations in metrics.items():
            a, b = observations[left], observations[right]
            keys = (
                breakdown[name][left]["all"].keys()
                & breakdown[name][right]["all"].keys()
            )
            descendants[name] = {
                key: paired(
                    {qid: row.get(key) for qid, row in a.items()},
                    {qid: row.get(key) for qid, row in b.items()},
                    cluster,
                )
                for key in sorted(keys)
            }
            primary = {
                "retrieval_native": ("evidence_recall", "required_condition_coverage"),
                "answer_valid": ("required_answer_coverage",),
                "time": ("active_e2e_ms",),
            }.get(name, ())
            selected.extend(
                descendants[name][key] for key in primary if key in descendants[name]
            )
    holm(selected)
    return {
        "arms": outputs,
        "summary": breakdown,
        "paired": contrast,
        "cluster_by_query": cluster,
        "primary_tests_with_p_value": sum(
            entry["p_value"] is not None for entry in selected
        ),
    }
