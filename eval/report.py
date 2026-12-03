import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median, pstdev, quantiles

from app.models.plan import QueryType
from eval.run_eval import DATASET, SYSTEMS, file_hash, load_dataset


def average(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def distribution(values) -> tuple:
    values = list(values)
    if not values:
        return None, None, None
    p95 = (
        quantiles(values, n=20, method="inclusive")[18]
        if len(values) > 1
        else values[0]
    )
    return mean(values), median(values), p95


def classification_scores(rows, expected) -> dict:
    labels = [kind.value for kind in QueryType]
    matrix = {label: dict.fromkeys([*labels, "failed"], 0) for label in labels}
    for row in rows:
        matrix[expected[row["job"]["id"]]][row["classified"] or "failed"] += 1
    returned = sum(sum(matrix[label][col] for col in labels) for label in labels)
    correct = sum(matrix[label][label] for label in labels)
    by_class = {}
    for label in labels:
        tp = matrix[label][label]
        predictions = sum(matrix[kind][label] for kind in labels)
        actual = sum(matrix[label].values())
        precision = tp / predictions if predictions else 0.0
        recall = tp / actual if actual else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        by_class[label] = (precision, recall, f1)
    return {
        "accuracy_returned": correct / returned if returned else None,
        "accuracy_all": correct / len(rows) if rows else None,
        "failed": len(rows) - returned,
        "macro_f1": average(item[2] for item in by_class.values()) if rows else None,
        "by_class": by_class,
        "matrix": matrix,
    }


def calls(rows):
    return [
        obs
        for row in rows
        for obs in row["observations"]
        if obs["type"] == "generation"
    ]


def known_sum(values):
    values = list(values)
    known = [value for value in values if value is not None]
    return sum(known) if known or not values else None


def missing_counts(records, field):
    return sum(
        coverage["expected"] - coverage["known"]
        if (coverage := record.get("metadata", {}).get("usage_coverage", {}).get(field))
        else (
            "total" not in record["cost"]
            if field == "cost"
            else field not in record["usage"]
        )
        for record in records
    )


def token_cost(records):
    return (
        known_sum(record["usage"].get("total") for record in records),
        known_sum(record["cost"].get("total") for record in records),
        missing_counts(records, "total"),
        missing_counts(records, "cost"),
    )


def retrieval_average(rows, metric, cutoff="actual"):
    return average(
        row["retrieval"][cutoff][metric] for row in rows if "retrieval" in row
    )


def display(value, decimals=3):
    return "—" if value is None else f"{value:,.{decimals}f}"


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def cell_row(label, cells):
    return "| " + " | ".join([label, *map(str, cells)]) + " |"


def read_results(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    config = result["config"]
    if config["dataset_sha256"] != file_hash(DATASET):
        raise ValueError("Results were produced with a different dataset.")
    if [row["job"] for row in result["rows"]] != config["schedule"][
        : len(result["rows"])
    ]:
        raise ValueError("Results do not match the frozen schedule.")
    models = config.get("provider_models", {config["provider"]: config["model"]})
    for row in result["rows"]:
        for call in calls([row]):
            provider = call["metadata"]["provider"]
            if provider not in models or call["model"] != models[provider]:
                raise ValueError("Provider or model mixture detected.")
    return result


def review_cells(reviews, key, systems):
    return [
        display(
            average(review[key] for review in reviews if review["system"] == system)
        )
        for system in systems
    ]


def render_suite(result, expected, reviews) -> list[str]:
    config, complete = result["config"], result["rows"]
    grouped = {
        system: [
            row
            for row in complete
            if row["job"]["system"] == system and row["job"]["phase"] == "cold"
        ]
        for system in SYSTEMS
    }
    groups = list(grouped.values())
    successes = [[row for row in rows if row["failure"] is None] for rows in groups]
    timing = [distribution(row["latency_ms"] for row in rows) for rows in successes]
    usage = [token_cost(calls(rows)) for rows in groups]
    all_calls = calls(complete)
    tokens, cost, missing_usage, missing_cost = token_cost(all_calls)
    coverage_unit = (
        "attempts" if config.get("instrumentation_version") == 2 else "invocations"
    )
    lines = [
        f"Recorded {len(complete)} of {len(config['schedule'])} scheduled requests in {config['provider']} mode.",
        f"Recorded {len(all_calls)} model invocations with {display(tokens, 0)} known reported tokens and USD {display(cost, 6)} in known list-price estimates. "
        f"Total usage was missing for {missing_usage} {coverage_unit}, and a complete cost estimate was unavailable for {missing_cost} {coverage_unit}.",
        "",
        "| Metric | Static RAG | Dynamic RAG | Pretrieve |",
        "| --- | ---: | ---: | ---: |",
        cell_row("Attempted cold-pass requests", [len(rows) for rows in groups]),
        cell_row("Successful cold-pass requests", [len(rows) for rows in successes]),
        cell_row(
            "Failed cold-pass requests",
            [len(a) - len(b) for a, b in zip(groups, successes, strict=True)],
        ),
    ]
    for index, label in enumerate(("Mean latency", "Median latency", "P95 latency")):
        lines.append(
            cell_row(
                f"{label}, successful requests (ms)",
                [display(value[index], 2) for value in timing],
            )
        )
    lines.append(
        cell_row(
            "Mean latency, failed requests (ms)",
            [
                display(
                    average(
                        row["latency_ms"] for row in rows if row["failure"] is not None
                    ),
                    2,
                )
                for rows in groups
            ],
        )
    )
    lines += [
        cell_row(
            "Known reported tokens, all requests",
            [
                display(value[0], 0) if rows else "—"
                for rows, value in zip(groups, usage, strict=True)
            ],
        ),
        cell_row(
            "Known estimated USD, all requests",
            [
                display(value[1], 6) if rows else "—"
                for rows, value in zip(groups, usage, strict=True)
            ],
        ),
        cell_row(
            "Provider-reported cached input tokens",
            [
                display(
                    known_sum(
                        obs["metadata"].get("cached_input_tokens")
                        for obs in calls(rows)
                    ),
                    0,
                )
                if rows
                else "—"
                for rows in groups
            ],
        ),
        cell_row(
            "Planner calls",
            [
                sum(obs["metadata"]["operation"] == "planning" for obs in calls(rows))
                for rows in groups
            ],
        ),
    ]
    for index, label in (
        (2, "Missing total-token counts"),
        (3, "Incomplete cost estimates"),
    ):
        lines.append(
            cell_row(f"{label} ({coverage_unit})", [value[index] for value in usage])
        )
    for outcome, cohorts in (
        ("successful requests", successes),
        (
            "failed requests",
            [[row for row in rows if row["failure"] is not None] for rows in groups],
        ),
    ):
        measured = [token_cost(calls(rows)) for rows in cohorts]
        lines.append(
            cell_row(
                f"Known tokens, {outcome}",
                [
                    display(value[0], 0) if rows else "—"
                    for rows, value in zip(cohorts, measured, strict=True)
                ],
            )
        )
        lines.append(
            cell_row(
                f"Known estimated USD, {outcome}",
                [
                    display(value[1], 6) if rows else "—"
                    for rows, value in zip(cohorts, measured, strict=True)
                ],
            )
        )
    lines.append(
        cell_row(
            "Requests with successful retrieval",
            [sum("retrieval" in row for row in rows) for rows in groups],
        )
    )
    for metric in ("recall", "precision", "mrr", "ndcg", "hit"):
        for cutoff, name in (("actual", "actual K"), ("at_5", "@5")):
            lines.append(
                cell_row(
                    f"{metric.upper()} ({name})",
                    [
                        display(retrieval_average(rows, metric, cutoff))
                        for rows in groups
                    ],
                )
            )
    lines.append(
        cell_row(
            "Relevant source-file coverage",
            [
                pct(
                    average(
                        row["retrieval"]["source_coverage"]
                        for row in rows
                        if "retrieval" in row
                    )
                )
                for rows in groups
            ],
        )
    )
    for key in (
        "correctness",
        "grounding",
        "completeness",
        "citation_support",
        "abstention_appropriate",
    ):
        lines.append(
            cell_row(
                f"Answer {key.replace('_', ' ')} (manual subset)",
                review_cells(reviews, key, SYSTEMS),
            )
        )
    lines += [
        cell_row(
            "Valid citations among non-abstentions",
            [
                pct(
                    average(
                        row["citation_valid"] for row in rows if not row["abstained"]
                    )
                )
                for rows in successes
            ],
        ),
        cell_row(
            "Abstention rate among successes",
            [pct(average(row["abstained"] for row in rows)) for rows in successes],
        ),
        cell_row(
            "Request success rate",
            [pct(average(row["failure"] is None for row in rows)) for rows in groups],
        ),
        "",
        "### Paired differences",
        "",
        "| System minus baseline | Paired successes | Mean delta (ms) | Relative latency | Token delta | Relative tokens | USD delta | Relative USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for left, right in combinations(range(len(SYSTEMS)), 2):
        reference = {
            (row["job"]["rep"], row["job"]["id"]): row for row in successes[left]
        }
        pairs = [
            (reference[key], row)
            for row in successes[right]
            if (key := (row["job"]["rep"], row["job"]["id"])) in reference
        ]
        latency_base = average(a["latency_ms"] for a, _ in pairs)
        latency_diff = average(b["latency_ms"] - a["latency_ms"] for a, b in pairs)
        paired_usage = [
            (token_cost(calls([a])), token_cost(calls([b]))) for a, b in pairs
        ]
        valid_tokens = [(a[0], b[0]) for a, b in paired_usage if a[2] == b[2] == 0]
        valid_cost = [(a[1], b[1]) for a, b in paired_usage if a[3] == b[3] == 0]

        def delta(values):
            if not values:
                return None, None
            base = sum(a for a, _ in values)
            diff = sum(b - a for a, b in values)
            return diff, diff / base if base else None

        token_delta, token_pct = delta(valid_tokens)
        cost_delta, cost_pct = delta(valid_cost)
        lines.append(
            cell_row(
                f"{SYSTEMS[right]} − {SYSTEMS[left]}",
                [
                    len(pairs),
                    display(latency_diff, 2),
                    pct(latency_diff / latency_base if latency_base else None),
                    f"{display(token_delta, 0)} (n={len(valid_tokens)})",
                    pct(token_pct),
                    f"{display(cost_delta, 6)} (n={len(valid_cost)})",
                    pct(cost_pct),
                ],
            )
        )

    lines.extend(render_stages(grouped, coverage_unit))
    lines += [
        "",
        "### Per-query-type comparison",
        "",
        "| Type | System | Successful / attempted | Mean latency (ms) | Recall@5 | MRR@5 | NDCG@5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in QueryType:
        for system, rows in grouped.items():
            subset = [row for row in rows if expected[row["job"]["id"]] == kind]
            ok = [row for row in subset if row["failure"] is None]
            lines.append(
                cell_row(
                    kind.value,
                    [
                        system,
                        f"{len(ok)} / {len(subset)}",
                        display(average(row["latency_ms"] for row in ok), 2),
                        *[
                            display(retrieval_average(subset, metric, "at_5"))
                            for metric in ("recall", "mrr", "ndcg")
                        ],
                    ],
                )
            )
    lines += ["", "### Failures and variability", ""]
    counts = Counter(
        (
            row["job"]["system"],
            row["job"]["phase"],
            row["failure"]["stage"],
            row["failure"]["category"],
        )
        for row in complete
        if row["failure"]
    )
    lines.extend(
        f"- {system} {phase}: {count} {category} in {stage}."
        for (system, phase, stage, category), count in sorted(counts.items())
    )
    if not counts:
        lines.append("No failed requests in the recorded comparison and warm pass.")
    if config["repetitions"] > 1:
        lines.append("")
        for system, rows in zip(SYSTEMS, successes, strict=True):
            values = [
                average(row["latency_ms"] for row in rows if row["job"]["rep"] == rep)
                for rep in range(config["repetitions"])
            ]
            values = [value for value in values if value is not None]
            if len(values) > 1:
                lines.append(
                    f"- {system} mean latency across {len(values)} repetitions: "
                    f"{display(mean(values), 2)} ms with population SD {display(pstdev(values), 2)} ms."
                )
    else:
        lines.append(
            "The controlled comparison ran once. Repeated-run latency variability is unavailable."
        )
    return lines


def render_stages(grouped, coverage_unit):
    lines = [
        "",
        "### Stage timing",
        "",
        "Cache time includes planning on misses. Lookup time sums reads and validation within that stage. "
        "Planning time is reported separately. Retrieval scores use completed retrievals even if generation later fails.",
        "",
        "| System | Stage | Outcome | Mean (ms) | Median (ms) | P95 (ms) | Measured stages |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for system, rows in grouped.items():
        for name, field in (
            ("classification", "latency_ms"),
            ("plan_cache", "latency_ms"),
            ("plan_cache", "lookup_ms"),
            ("planning", "latency_ms"),
            ("retrieval", "latency_ms"),
            ("generation", "latency_ms"),
        ):
            for failed in (False, True):
                times = [
                    obs["metadata"][field]
                    for row in rows
                    for obs in row["observations"]
                    if obs["name"] == name
                    and (obs["failure"] is not None) == failed
                    and field in obs["metadata"]
                ]
                if times:
                    stage = "cache lookups" if field == "lookup_ms" else name
                    lines.append(
                        cell_row(
                            system,
                            [
                                stage,
                                "failed" if failed else "succeeded",
                                *[display(value, 2) for value in distribution(times)],
                                len(times),
                            ],
                        )
                    )

    lines.extend(
        [
            "",
            "### Provider attempts",
            "",
            "| System | Operation | Provider | Invocations | Provider failures | Fallback invocations | HTTP sends | Retries | Unknown retry counts | Known input | Known output | Missing total usage |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for system, rows in grouped.items():
        groups = {}
        for obs in calls(rows):
            meta = obs["metadata"]
            groups.setdefault((meta["operation"], meta["provider"]), []).append(obs)
        for (operation, provider), records in sorted(groups.items()):
            retry = [obs["metadata"].get("retry_count") for obs in records]
            sends = [
                obs["metadata"].get(
                    "http_attempt_count",
                    len(obs["metadata"]["http_attempts"])
                    if "http_attempts" in obs["metadata"]
                    else None,
                )
                for obs in records
            ]
            lines.append(
                cell_row(
                    system,
                    [
                        operation,
                        provider,
                        len(records),
                        sum(obs["failure"] is not None for obs in records),
                        sum(obs["metadata"].get("fallback", False) for obs in records),
                        display(known_sum(sends), 0),
                        display(known_sum(retry), 0),
                        retry.count(None),
                        *[
                            display(
                                known_sum(obs["usage"].get(field) for obs in records), 0
                            )
                            for field in ("input", "output")
                        ],
                        missing_counts(records, "total"),
                    ],
                )
            )
    lines.extend(
        [
            "",
            f"Missing usage is counted by {coverage_unit}. HTTP sends include redirects. "
            "Retries exclude redirects and fallback invocations.",
        ]
    )
    return lines


def render_classification(result, expected) -> list[str]:
    lines = ["", "### Classification", ""]
    for system in ("dynamic", "pretrieve"):
        group = [
            row
            for row in result["rows"]
            if row["job"]["phase"] == "cold" and row["job"]["system"] == system
        ]
        if not group:
            continue
        stats = classification_scores(group, expected)
        provider = [
            record
            for record in calls(group)
            if record["metadata"]["operation"] == "classification"
        ]
        provider_fail = average(record["failure"] is not None for record in provider)
        lines += [
            f"**{system}.** Accuracy {pct(stats['accuracy_returned'])} among returned labels and "
            f"{pct(stats['accuracy_all'])} across attempts. Macro F1 {display(stats['macro_f1'])}. "
            f"No label on {stats['failed']} requests. Provider failure rate {pct(provider_fail)}.",
            "",
            "| Expected ↓ / Predicted → | Policy | Deadline | How-to | Definition | Comparison | No label | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, counts in stats["matrix"].items():
            lines.append(
                cell_row(
                    label,
                    [*counts.values(), *[display(v) for v in stats["by_class"][label]]],
                )
            )
        lines.append("")
    return lines


def render_cache(primary, alternates) -> list[str]:
    lines = [
        "",
        "### Cache and order sensitivity",
        "",
        "| Pass | Rows | Classified | Hits | Hit rate | Miss mean (ms) | Hit mean (ms) | Recall@5 | Planner calls | Reported tokens | Estimated USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    runs = [("Initial cold", primary, "cold"), ("Initial warm", primary, "warm")]
    runs.extend(
        (f"Alternate {alternate['config']['seed']}", alternate, "cold")
        for alternate in alternates
    )
    creators = {}
    for label, result, phase in runs:
        rows = [
            row
            for row in result["rows"]
            if row["job"]["phase"] == phase and row["job"]["system"] == "pretrieve"
        ]
        classified = sum(row["classified"] is not None for row in rows)
        hits = [row for row in rows if row["cache_hit"] is True]
        misses = [row for row in rows if row["cache_hit"] is False]
        providers = calls(rows)
        tokens, cost, _, _ = token_cost(providers)

        def latency(group):
            return display(
                average(row["latency_ms"] for row in group if row["failure"] is None), 2
            )

        lines.append(
            cell_row(
                label,
                [
                    len(rows),
                    classified,
                    len(hits),
                    pct(
                        len(hits) / (len(hits) + len(misses))
                        if hits or misses
                        else None
                    ),
                    latency(misses),
                    latency(hits),
                    display(retrieval_average(rows, "recall", "at_5")),
                    sum(
                        record["metadata"]["operation"] == "planning"
                        for record in providers
                    ),
                    display(tokens, 0) if rows else "—",
                    display(cost, 6) if rows else "—",
                ],
            )
        )
        if phase == "cold" and rows:
            creators[label] = [row for row in misses if row["plan"]]
    lines += [
        "",
        "Hit rate uses resolved cache outcomes. Planning invocations are counted from observations.",
        "",
        "| Pass | Repetition | Predicted type | First query | Sources | K | Mode |",
        "| --- | ---: | --- | --- | --- | ---: | --- |",
    ]
    for label, rows in creators.items():
        for row in rows:
            plan = row["plan"]
            lines.append(
                cell_row(
                    label,
                    [
                        row["job"]["rep"] + 1,
                        row["classified"],
                        row["job"]["id"],
                        ", ".join(plan["doc_subset"]),
                        plan["top_k"],
                        plan["search_mode"],
                    ],
                )
            )
    if alternates:
        reference = {
            (row["job"]["rep"], row["job"]["id"]): row
            for row in primary["rows"]
            if row["job"]["system"] == "pretrieve" and row["job"]["phase"] == "cold"
        }
        for alternate in alternates:
            pairs = [
                (reference[key], row)
                for row in alternate["rows"]
                if (key := (row["job"]["rep"], row["job"]["id"])) in reference
            ]
            comparable = [
                b["retrieval"]["at_5"]["recall"] - a["retrieval"]["at_5"]["recall"]
                for a, b in pairs
                if a["classified"] == b["classified"]
                and "retrieval" in a
                and "retrieval" in b
            ]
            lines += [
                "",
                f"Seed {alternate['config']['seed']} had {len(comparable)} paired queries with the same returned label. "
                f"The mean recall@5 delta was {display(average(comparable))}. "
                f"{sum(value < 0 for value in comparable)} declined and {sum(value > 0 for value in comparable)} improved.",
            ]
    return lines


def render_replay(data, primary) -> list[str]:
    if (
        data["source_run"] != primary["run_id"]
        or data["fingerprint"] != primary["config"]["fingerprint"]
        or data["dataset_sha256"] != primary["config"]["dataset_sha256"]
    ):
        raise ValueError("Replay does not match the benchmark checkpoint.")
    first, alternate = data["orders"]
    lines = [
        "",
        "### Retrieval-only first-query replay",
        "",
        "This replay fixes the recorded dynamic classifier labels and reuses the recorded fresh plan for the first query of each type. "
        "It repeats Qdrant retrieval with each seeded order. It performs no new LLM calls and changes no Redis keys.",
        "",
        f"| Type | Seed {first['seed']} creator | Seed {alternate['seed']} creator | Recall@5, initial | Recall@5, alternate |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for kind in QueryType:
        groups = [
            [row for row in order["rows"] if row["classified"] == kind]
            for order in (first, alternate)
        ]
        lines.append(
            cell_row(
                kind.value,
                [
                    *(group[0]["creator"] if group else "—" for group in groups),
                    *(
                        display(average(row["at_5"]["recall"] for row in group))
                        for group in groups
                    ),
                ],
            )
        )
    initial = {row["id"]: row for row in first["rows"]}
    if set(initial) != {row["id"] for row in alternate["rows"]}:
        raise ValueError("Replay orders contain different questions.")

    def configuration(row):
        plan = row["plan"]
        return tuple(sorted(plan["doc_subset"])), plan["top_k"], plan["search_mode"]

    later = alternate["rows"]
    changed_plans = sum(
        configuration(initial[row["id"]]) != configuration(row) for row in later
    )
    changed_ranks = sum(initial[row["id"]]["chunks"] != row["chunks"] for row in later)
    changed_recall = sum(
        initial[row["id"]]["at_5"]["recall"] != row["at_5"]["recall"] for row in later
    )
    lines += [
        "",
        f"Across {len(later)} matched questions, {changed_plans} used a different plan configuration, "
        f"{changed_ranks} returned a different ranked chunk list, and {changed_recall} changed recall@5.",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate the benchmark tables from checkpoints."
    )
    parser.add_argument("primary", type=Path)
    parser.add_argument("--alternate", type=Path, action="append", default=[])
    parser.add_argument("--review", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path.")
    primary = read_results(args.primary)
    alternates = [read_results(path) for path in args.alternate]
    for alternate in alternates:
        if any(
            primary["config"].get(key) != alternate["config"].get(key)
            for key in (
                "provider",
                "model",
                "dataset_sha256",
                "code_sha256",
                "fingerprint",
                "runtime",
                "collection_snapshot",
                "retrieval_settings",
                "provider_models",
                "provider_transport",
                "price_usd_per_million",
            )
        ):
            raise ValueError("Comparison configurations differ.")
    reviews = json.loads(args.review.read_text(encoding="utf-8")) if args.review else []
    expected = {item.id: item.expected_type.value for item in load_dataset()}
    lines = render_suite(primary, expected, reviews)
    lines.extend(render_classification(primary, expected))
    lines.extend(render_cache(primary, alternates))
    if args.replay:
        lines.extend(
            render_replay(json.loads(args.replay.read_text(encoding="utf-8")), primary)
        )
    runtime = primary["config"]["runtime"]
    lines += [
        "",
        "### Runtime and integrity",
        "",
        f"Python {runtime['python']} on {runtime['platform']}. CPU {runtime['processor']} with {runtime['logical_cpus']} logical processors. "
        f"OMP and MKL thread limits were {runtime['omp_threads']} and {runtime['mkl_threads']}.",
        f"Untimed retrieval warmups (ms): {', '.join(map(str, primary['warmups_ms']))}.",
        f"MiniLM revision: `{primary['config']['embedding_revision']}`. "
        + "Corpus revisions: "
        + ", ".join(
            f"{source} `{rev}`"
            for source, rev in primary["config"]["corpus_revisions"].items()
        )
        + ".",
        f"Dataset SHA-256: `{primary['config']['dataset_sha256']}`. Qdrant point fingerprint: `{primary['config']['fingerprint']}`.",
    ]
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(
            "# Evaluation\n\n## Results\n\n" + "\n".join(lines).rstrip() + "\n"
        )


if __name__ == "__main__":
    main()
