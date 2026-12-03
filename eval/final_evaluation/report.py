"""Regenerate final comparison tables and conclusions from saved checkpoints."""

import argparse
from collections import Counter
from statistics import median

from eval.final_evaluation.answer_scores import ANSWERS
from eval.final_evaluation.answer_scores import score as score_answers
from eval.final_evaluation.cache_replay import CACHE
from eval.final_evaluation.protocol import ARMS, OUTPUT, load
from eval.final_evaluation.release import package
from eval.final_evaluation.retrieval_scores import inputs
from eval.final_evaluation.statistics import comparative, groups, paired, summary
from eval.static_retrieval.common import checkpoint, read_checkpoint

NAMES = {
    "A": "Original Static RAG",
    "B": "Original Dynamic RAG",
    "C": "Original Pretrieve",
    "D": "Optimized Static RAG",
}


def frontier(points):
    if any(value is None for row in points.values() for value in row):
        return []
    return [
        arm
        for arm, row in points.items()
        if not any(
            all(x >= y for x, y in zip(rival, row, strict=True))
            and any(x > y for x, y in zip(rival, row, strict=True))
            for other, rival in points.items()
            if arm != other
        )
    ]


def collect(local):
    protocol, key = load()
    holdout = package(key)
    captures, root, manifest = inputs(local)
    retrieval = read_checkpoint(root / "retrieval-scores/per-query.json.gz")
    answers = {} if local else score_answers()
    if not local:
        checkpoint(ANSWERS / "per-query.json.gz", answers)
    results = comparative(holdout.dataset, captures, retrieval, answers)
    if local:
        return root, results
    reuse, cache_rows = [], {}
    creator_map = {
        row["query"]: row
        for row in captures.values()
        if row["arm"] == "C" and row["cache_hit"] is False
    }
    for name, row in sorted(captures.items()):
        if row["arm"] != "C" or row["cache_hit"] is None:
            continue
        qid = row["query"]
        dynamic = captures[f"{qid}-B"]
        cached_score, dynamic_score = (
            retrieval[name]["native"],
            retrieval[f"{qid}-B"]["native"],
        )
        origin = creator_map[row["cache_creator"]]
        reuses = row["cache_hit"]
        estimate = {
            metric: cached_score["metrics"][metric] - dynamic_score["metrics"][metric]
            for metric in ("evidence_recall", "required_condition_coverage")
            if cached_score
            and dynamic_score
            and cached_score["metrics"][metric] is not None
            and dynamic_score["metrics"][metric] is not None
        }
        record = {
            "query": qid,
            "creator": origin["query"],
            "created_at": origin["plan"]["created_at"],
            "hit": reuses,
            "same_classification_as_dynamic": row["classified"]
            == dynamic["classified"],
            "cache_ms": row["duration_ms"].get("cache"),
            "creator_plan": origin["plan"],
            "dynamic_plan": dynamic["plan"],
            "paired_delta": estimate,
            "retrieved_required_obligations_complete": bool(
                cached_score
                and not cached_score["missing_required_groups"]
                and not cached_score["completeness"]["required_condition_coverage"][
                    "missing"
                ]
            ),
            "attempted_generation": row["generation_selected"],
        }
        cache_rows[qid] = record
        if reuses:
            reuse.append(record)
    replays = read_checkpoint(CACHE / "per-query-metrics.json.gz")
    cache_manifest = read_checkpoint(CACHE / "manifest.json")
    if cache_manifest["native_sha256"] != manifest["native_sha256"]:
        raise ValueError("Cache replays differ from the sealed native capture.")
    comparisons = {}
    cluster = groups(holdout.dataset)
    for label in cache_manifest["query_orders"]:
        comparisons[label] = {
            metric: paired(
                {
                    qid: (replays[f"{label}-{qid}"] or {}).get(metric)
                    for qid in holdout.dataset.queries
                },
                {
                    qid: (retrieval[f"{qid}-B"]["native"] or {})
                    .get("metrics", {})
                    .get(metric)
                    for qid in holdout.dataset.queries
                },
                cluster,
            )
            for metric in ("evidence_recall", "required_condition_coverage")
        }
    checkpoint(CACHE / "live-cache-by-query.json.gz", cache_rows)
    results["cache"] = {
        "replays_vs_recorded_dynamic": comparisons,
        "replay_counts": cache_manifest["counts"],
        "live_hits": len(reuse),
        "live_creators": len(cache_rows) - len(reuse),
        "hit_is_anchored_complete": sum(
            row["retrieved_required_obligations_complete"] for row in reuse
        ),
        "hit_suitable_paired_vs_dynamic": Counter(
            "loss"
            if row["paired_delta"]["evidence_recall"] < 0
            else "win"
            if row["paired_delta"]["evidence_recall"] > 0
            else "tie"
            for row in reuse
            if "evidence_recall" in row["paired_delta"]
        ),
        "hit_lookup_statistics_ms": summary(row["cache_ms"] for row in reuse),
        "creator_cache_statistics_ms": summary(
            row["cache_ms"] for row in cache_rows.values() if not row["hit"]
        ),
    }
    results["cache"]["live_full_end_to_end_and_cost"] = {
        arm: {
            "known_selected_cost_usd": sum(
                (
                    call.get("usage", {}).get("input", 0) * 0.15
                    + call.get("usage", {}).get("output", 0) * 0.60
                )
                / 1_000_000
                for row in captures.values()
                if row["arm"] == arm and row["generation_selected"]
                for call in row["stages"].values()
            ),
            "cold_selected": sum(
                row["cache_hit"] is False
                for row in captures.values()
                if row["arm"] == arm and row["generation_selected"]
            ),
        }
        for arm in ARMS
    }
    complete = [
        qid
        for qid in holdout.dataset.queries
        if all(retrieval[f"{qid}-{arm}"]["native"] for arm in ARMS)
    ]
    pareto = {}
    for arm in ARMS:
        quality = [retrieval[f"{qid}-{arm}"]["native"]["metrics"] for qid in complete]
        pareto[arm] = [
            summary(row["evidence_recall"] for row in quality)["mean"],
            summary(row["required_condition_coverage"] for row in quality)["mean"],
            -median(
                captures[f"{qid}-{arm}"]["duration_ms"]["retrieval"] for qid in complete
            )
            if complete
            else None,
        ]
    answer_pairs = [
        qid
        for qid in holdout.dataset.queries
        if all(
            answers.get(f"{qid}-{arm}", {}).get("grades") is not None
            and all(
                item.get("usage")
                for item in captures[f"{qid}-{arm}"]["stages"].values()
                if item.get("attempted")
            )
            and not captures[f"{qid}-{arm}"]["failure"]
            for arm in ARMS
        )
    ]
    e2e_points = {}
    for arm in ARMS:
        trials = [captures[f"{qid}-{arm}"] for qid in answer_pairs]
        e2e_points[arm] = [
            summary(
                answers[f"{qid}-{arm}"]["required_coverage_per_attempt"]
                for qid in answer_pairs
            )["mean"],
            -median(row["active_ms"] for row in trials) if trials else None,
            -sum(
                call.get("usage", {}).get("total", 0)
                for row in trials
                for call in row["stages"].values()
            )
            if trials
            else None,
        ]
    results["pareto"] = {
        "native_common_valid_retrieval_only": frontier(pareto),
        "all_arm_pairs": len(complete),
        "coordinates": "Mean anchored recall, mean fixed-condition coverage, negative median retrieval-only latency. Omit provider availability here; attempt outcomes are reported separately.",
        "exploratory_end_to_end": frontier(e2e_points),
        "all_arm_answer_pairs": len(answer_pairs),
        "end_to_end_coordinates": "Mean required answer coverage including valid abstentions, negative median active end-to-end latency, and negative total known provider tokens on common valid cases with complete usage.",
    }
    thresholds = protocol["analysis"]["minimum_practical"]
    gates = {}
    for name, by_mode in results["paired"].items():
        quality = by_mode["retrieval_native"].get("evidence_recall", {})
        conditions = by_mode["retrieval_native"].get("required_condition_coverage", {})
        latency = by_mode["time"].get("active_e2e_ms", {})
        answer = by_mode["answer_valid"].get("required_answer_coverage", {})
        gates[name] = {
            "recall_point_gain_at_least_minimum": quality.get("delta") is not None
            and quality["delta"] * 100 >= thresholds["retrieval_recall_gain_pp"],
            "condition_point_loss_within_limit": conditions.get("delta") is not None
            and conditions["delta"] * 100
            >= -thresholds["max_required_condition_loss_pp"],
            "condition_ci_preserves_limit": conditions.get("ci95") is not None
            and conditions["ci95"][0] * 100
            >= -thresholds["max_required_condition_loss_pp"],
            "latency_point_savings_at_least_minimum": latency.get("relative_delta")
            is not None
            and latency["relative_delta"] * 100 <= -thresholds["latency_gain_percent"],
            "answer_minimum_pairs_met": answer.get("n", 0)
            >= thresholds["min_valid_review_pairs"],
            "answer_ci_preserves_limit": answer.get("ci95") is not None
            and answer["ci95"][0] * 100 >= -thresholds["max_answer_coverage_loss_pp"],
        }
    results["thresholds"] = thresholds
    results["practical_criteria"] = gates
    if (OUTPUT / "candidate-cost.json").exists():
        costs = read_checkpoint(OUTPUT / "candidate-cost.json")
        if costs["raw_sha256"] != manifest["native_sha256"]:
            raise ValueError(
                "Candidate cost measurements differ from the sealed native capture."
            )
        results["candidate_cost"] = {
            "bm25_median_query_median_ms": costs["median_per_query_median_ms"],
            "dense_top20_probe_query_ms": summary(
                probe["proxy_query_ms"]
                for file in (OUTPUT / "candidate-proxy").glob("*.json")
                for probe in read_checkpoint(file).get("scopes", {}).values()
            ),
        }
        if (OUTPUT / "candidate-cost-isolated.json").exists():
            repeat = read_checkpoint(OUTPUT / "candidate-cost-isolated.json")
            if repeat["raw_sha256"] != manifest["native_sha256"]:
                raise ValueError("Isolated candidate timings use a different capture.")
            results["candidate_cost"]["isolated_bm25_median_query_median_ms"] = repeat[
                "median_per_query_median_ms"
            ]
    return root, results


def format_value(value, *, percent=False, digits=2):
    if value is None:
        return "—"
    return f"{100 * value:.1f}%" if percent else f"{value:.{digits}f}"


def render(results, *, local=False):
    arms = results["arms"]
    table = [
        "# Pretrieve final comparative evaluation",
        "",
        "The holdout consists of 60 frozen questions. Results use a protocol saved before holdout access. All configurations use pinned corpus revisions. Frozen annotations and supplementary anchor mappings remain model-assisted or deterministic. Independent human adjudication was unavailable.",
        "",
    ]
    if local:
        table += [
            "This report covers the two local static retrieval arms. Provider-dependent outcomes are outside this capture.",
            "",
        ]

    def add(line):
        table.append(line)

    def row(entries):
        add("| " + " | ".join(map(str, entries)) + " |")

    def header(entries):
        row(entries)
        row(["---"] * len(entries))

    def metric(mode, arm, key, field="mean"):
        return results["summary"][mode][arm]["all"].get(key, {}).get(field)

    for mode, title in (
        ("retrieval_native", "Native retrieval quality"),
        ("retrieval_matched", "Matched context ceiling"),
    ):
        add(f"## {title}")
        add("")
        header(
            (
                "Arm",
                "Retrieved",
                "Recall",
                "Required conditions",
                "Aspects",
                "Anchored nDCG",
                "Anchored MRR",
                "Precision bounds",
                "Judgment coverage",
                "Redundancy",
                "Context tokens",
            )
        )
        for arm, stats in arms.items():
            if not stats:
                continue

            def get(name):
                return format_value(metric(mode, arm, name), percent=True)

            row(
                (
                    f"{arm} {NAMES[arm]}",
                    f"{stats['retrieved']}/{stats['questions']}",
                    get("evidence_recall"),
                    get("required_condition_coverage"),
                    get("aspect_coverage"),
                    get("ndcg"),
                    get("mrr"),
                    f"{get('precision_lower')}–{get('precision_upper')}",
                    get("judgment_coverage"),
                    get("evidence_redundancy"),
                    format_value(metric(mode, arm, "context_tokens")),
                )
            )
        add("")
        add(
            "Anchored recall and ranking credit use fixed evidence groups and clause coverage, conditional on successful retrieval. The matched comparison enforces the same 600-token, five-passage ceiling using whole native prefixes. Actual tokens can differ. Passage judgments remain open outside known anchors and the frozen pool. Precision bounds retain these unknowns. Conventional ranking bounds are saved for original-chunk arms only."
        )
        add("")
    if not local:
        add("## Answer quality")
        add("")
        header(
            (
                "Arm",
                "Valid / scheduled",
                "Reviewed substantive",
                "Groundedness",
                "Required answer coverage",
                "Coverage per attempt",
                "Conditions",
                "Citation correctness",
                "Unsupported incl. contradiction",
                "Abstained",
                "Partial",
            )
        )
        for arm, stats in arms.items():

            def get(name):
                return format_value(metric("answer_valid", arm, name), percent=True)

            row(
                (
                    arm,
                    f"{stats['valid_output']}/{stats['generation_selected']}",
                    stats["reviewed_substantive"],
                    get("groundedness"),
                    get("required_answer_coverage"),
                    format_value(
                        metric("answer_attempt", arm, "required_answer_coverage"),
                        percent=True,
                    ),
                    get("required_condition_coverage"),
                    get("citation_correctness"),
                    get("unsupported_rate"),
                    stats["abstentions"],
                    stats["partials"],
                )
            )
        add("")
        add(
            "Groundedness and semantic support use reviewed substantive units within each answer. Coverage includes valid abstentions at zero. Attempt-level coverage credits failures with zero and leaves outstanding semantic judgments missing. Availability uses every scheduled question. The balanced subset includes two questions per frozen intent and one answer draw per arm."
        )
        add("")
    add("## System performance")
    add("")
    stages = (
        ("classification", "Classifier"),
        ("planning", "Planner"),
        ("cache", "Cache overhead"),
        ("retrieval", "Retrieval"),
        ("generation", "Generation"),
        ("active_e2e_ms", "Active E2E valid"),
        ("wall_selected_attempt_ms", "Wall selected"),
        ("throttle_selected_attempt_ms", "Throttle"),
    )
    header(("Arm", *(title for _, title in stages)))
    for arm, stats in arms.items():
        if stats:
            row(
                (
                    arm,
                    *(
                        format_value(metric("time", arm, name, "median"))
                        for name, _ in stages
                    ),
                )
            )
    add("")
    add(
        "Timing cells are medians in milliseconds. Active E2E sums measured components and excludes local quota waits, probes and artifact writes. The first dense retrieval in the isolated process includes model and transport initialization. Means, standard deviations, percentiles and denominators are saved in the comparison JSON."
    )
    add("")
    if not local:
        add("## Resource consumption")
        add("")
        header(
            (
                "Arm",
                "Classifier calls",
                "Planner calls",
                "Generator calls",
                "Unknown usage calls",
                "Known input",
                "Known output",
                "Retries",
                "Known list price USD",
                "With reported provider prompt discount USD",
                "Paid USD",
            )
        )
        for arm, stats in arms.items():
            counts, usage = (
                stats["per_stage_and_failure_counts"],
                stats["provider_usage"],
            )
            row(
                (
                    arm,
                    counts.get("classification_calls", 0),
                    counts.get("planning_calls", 0),
                    counts.get("generation_calls", 0),
                    counts.get("calls_with_unknown_usage", 0),
                    usage.get("input", 0),
                    usage.get("output", 0),
                    counts.get("retries", 0),
                    format_value(stats["estimated_list_price_usd"], digits=6),
                    format_value(
                        stats.get(
                            "estimated_list_price_after_reported_prompt_cache_discount_usd"
                        ),
                        digits=6,
                    ),
                    "0",
                )
            )
        add("")
        add(
            "The rolling Free-plan budget also includes three development smoke completions. The predeclared list estimate uses full input and output rates. The sensitivity column applies the provider's published cached-input rate only to wire-reported prompt cache tokens. The provider's prompt cache is distinct from Pretrieve’s Redis plan cache. Failed-attempt usage remains unknown when omitted. No fallback model was used."
        )
        add("")
    add("## Architectural complexity")
    add("")
    header(
        (
            "Arm",
            "Index services",
            "External model calls per successful request",
            "Persistent state",
            "Additional failure points",
        )
    )
    row(
        (
            "A",
            "Qdrant and local MiniLM",
            "Answer only",
            "Original vector index",
            "Dense encoding and vector search",
        )
    )
    row(
        (
            "B",
            "Qdrant and local MiniLM",
            "Classifier, planner, answer",
            "Original vector index",
            "Classifier and planner service, plan validation",
        )
    )
    row(
        (
            "C",
            "Qdrant, local MiniLM and Redis",
            "Classifier, answer, planner on miss",
            "Original vector index and five persistent plan keys",
            "B dependencies plus store, leases, serialization and unsuitable plan reuse",
        )
    )
    row(
        (
            "D",
            "Local BM25 with pinned MiniLM tokenizer",
            "Answer only",
            "Pinned corpus and reproducible lexical index",
            "Index initialization and evidence packing",
        )
    )
    add("")
    add("## Paired primary comparisons")
    add("")
    header(
        (
            "Contrast",
            "Measure",
            "Pairs",
            "Left minus right",
            "95% cluster CI",
            "Holm p",
            "Wins / ties / losses",
        )
    )
    primary = {
        "retrieval_native": ("evidence_recall", "required_condition_coverage"),
        "time": ("active_e2e_ms",),
        "answer_valid": ("required_answer_coverage",),
    }
    for comparison, modes in results["paired"].items():
        for mode, keys in primary.items():
            for key in keys:
                pair = modes[mode].get(key)
                if not pair:
                    continue
                factor = 1 if mode == "time" else 100
                interval = (
                    " to ".join(format_value(value * factor) for value in pair["ci95"])
                    if pair["ci95"]
                    else "—"
                )
                row(
                    (
                        comparison,
                        f"{key} ({'ms' if mode == 'time' else 'pp'})",
                        pair["n"],
                        format_value(pair["delta"] * factor)
                        if pair["delta"] is not None
                        else "—",
                        interval,
                        format_value(pair.get("p_holm"), digits=4),
                        f"{pair.get('wins', 0)} / {pair.get('ties', 0)} / {pair.get('losses', 0)}",
                    )
                )
    add("")
    add(
        "Clusters connect shared question families or evidence clauses. Intervals bootstrap whole clusters. Paired sign permutations test the null, with Holm correction across the available predeclared primary tests. Positive latency deltas mean slower. The JSON also contains attempt-level comparisons, matched-budget results, paired standardized effects, intent strata and failure counts."
    )
    add("")
    if not local:
        cache = results["cache"]
        add("## Cache-specific assessment")
        add("")
        add(
            f"Arm C recorded {cache['live_creators']} creators and {cache['live_hits']} hits. {cache['hit_is_anchored_complete']} hit cases covered all anchored required groups and conditions. Paired hit-only recall outcomes against B were {dict(cache['hit_suitable_paired_vs_dynamic'])}. A hit describes plan reuse. Suitability depends on the evidence the plan actually retrieves."
        )
        add("")
        header(
            (
                "Replay",
                "Hits",
                "Retrieval attempts with context",
                "Recall delta vs B (pp)",
                "Condition delta vs B (pp)",
                "Known B planner tokens associated with hits",
            )
        )
        for order, counts in cache["replay_counts"].items():
            metrics = cache["replays_vs_recorded_dynamic"][order]
            deltas = [
                format_value(
                    value * 100
                    if (value := metrics[key]["delta"]) is not None
                    else None
                )
                for key in ("evidence_recall", "required_condition_coverage")
            ]
            row(
                (
                    order,
                    counts["cache_hits"],
                    counts["retrieved"],
                    *deltas,
                    counts["hit_b_known_planner_tokens_sum"],
                )
            )
        add("")
        add(
            "Replay reuses recorded classifier labels, changes the first successful plan creator, and runs fresh retrieval. These timings and token sums are component evidence. The live C versus B comparison includes independent classifier draws and one measured cache population order."
        )
        add("")
        add("## Overall comparison")
        add("")
        add(
            f"Observed native retrieval-only Pareto frontier on {results['pareto']['all_arm_pairs']} common valid questions: {', '.join(results['pareto']['native_common_valid_retrieval_only']) or 'unavailable'}. The frontier considers recall, fixed-condition coverage and median retrieval latency. End-to-end architecture comparisons also depend on availability, provider resources, semantic quality and operational state."
        )
        add("")
        add(
            f"Exploratory end-to-end frontier on {results['pareto']['all_arm_answer_pairs']} common valid cases with known usage: {', '.join(results['pareto']['exploratory_end_to_end']) or 'unavailable'}. This uses answer coverage including abstentions, active latency and total known tokens. The results do not establish equivalence for close or uncertain arms."
        )
        add("")
        conclude(table, results)
        add("")
        add("## Reproducibility")
        add("")
        add(
            "The protocol, preflight, split release and raw capture are immutable checkpoints. The report uses saved records and reviewed judgments. Regenerate it with `python -m eval.final_evaluation.report`. Use `python -m eval.final_evaluation.retrieval_scores` to recompute anchored scores from pinned texts and raw ranks. Neither command sends provider requests."
        )
        add("")
        add(
            "[Protocol](a-protocol/protocol.json) · [Preflight](b-preflight.json) · [Holdout release](c-holdout-release.json) · [Native checkpoint](d-e-native-manifest.json) · [Retrieval scores](retrieval-scores/) · [Claim review](f-answer-review/) · [Cache replay](g-cache/) · [Statistics](comparison.json.gz)"
        )
    return "\n".join(table).rstrip() + "\n"


def conclude(table, results):
    stats = results["arms"]
    diffs = results["paired"]

    def measured(contrast, group, metric, *, scale=100):
        result = diffs[contrast][group].get(metric, {})
        delta = result.get("delta")
        ci = result.get("ci95")
        if delta is None:
            return "unavailable"
        bounds = f", 95% CI {ci[0] * scale:+.2f} to {ci[1] * scale:+.2f}" if ci else ""
        return f"{delta * scale:+.2f} {'pp' if scale == 100 else 'ms'} (n={result['n']}{bounds})"

    plan_b = stats["B"]["per_stage_and_failure_counts"].get("planning_calls", 0)
    plan_c = stats["C"]["per_stage_and_failure_counts"].get("planning_calls", 0)
    coverage = diffs["C-B"]["answer_valid"].get("required_answer_coverage", {})
    decisions = results["practical_criteria"]
    cache_speed = diffs["C-B"]["time"].get("active_e2e_ms", {})
    latency_ci = cache_speed.get("ci95")
    time_outcome = (
        "The unadjusted interval favors lower latency. The Holm-adjusted test does not establish a reduction."
        if latency_ci and latency_ci[1] < 0 and cache_speed.get("p_holm", 1) >= 0.05
        else "The interval supports a latency reduction for this workload."
        if latency_ci and latency_ci[1] < 0
        else "The paired interval does not establish a latency reduction."
    )
    if all(
        decisions[pair]["recall_point_gain_at_least_minimum"]
        and decisions[pair]["condition_ci_preserves_limit"]
        for pair in ("D-A", "D-C")
    ):
        recommendation = "Keep frozen BM25 parents with the original evidence-constrained generator and citation-ID checks. It reaches the practical recall gain against both static dense and original Pretrieve while clearing the required-condition preservation limit. Its local retrieval latency and context cost remain part of the trade-off."
    else:
        recommendation = "The frozen BM25 route remains the simplest optimized candidate. Read its measured recall and condition trade-offs before treating a retrieval gain as established against both comparators."
    table += [
        "## Research conclusions",
        "",
        f"1. **Planner computation.** Original Pretrieve called the planner {plan_c} times versus {plan_b} for Dynamic RAG across 60 scheduled questions. Classifier calls are still required per request.",
        f"2. **End-to-end latency.** The paired active C minus B delta was {measured('C-B', 'time', 'active_e2e_ms', scale=1)}. {time_outcome}",
        f"3. **Tokens and list cost.** C recorded {stats['C']['provider_usage'].get('total', 0):,} known tokens and ${stats['C']['estimated_list_price_usd']:.6f}, versus {stats['B']['provider_usage'].get('total', 0):,} and ${stats['B']['estimated_list_price_usd']:.6f} for B. These totals include classification, planning and the selected answer sample. Missing usage and different valid-output counts affect the experiment-wide comparison.",
        f"4. **Retrieval preservation.** C minus B anchored recall was {measured('C-B', 'retrieval_native', 'evidence_recall')}. Required-condition coverage was {measured('C-B', 'retrieval_native', 'required_condition_coverage')}. Alternate-order replays quantify creator sensitivity under fixed recorded labels.",
        f"5. **Answer reliability.** C minus B required-answer coverage among common valid reviewed outputs was {measured('C-B', 'answer_valid', 'required_answer_coverage')}. {'The pair count falls short of the predeclared minimum.' if coverage.get('n', 0) < 8 else 'Interpret the result jointly with groundedness, availability and attempt-level coverage.'}",
        f"6. **Original Pretrieve versus conventional static RAG.** C minus A recall was {measured('C-A', 'retrieval_native', 'evidence_recall')}. The answer coverage delta was {measured('C-A', 'answer_valid', 'required_answer_coverage')}. C also requires classification, planning and persistent Redis state.",
        f"7. **Original Pretrieve versus optimized static RAG.** D minus C recall was {measured('D-C', 'retrieval_native', 'evidence_recall')}. At the shared context ceiling it was {measured('D-C', 'retrieval_matched', 'evidence_recall')}. Their answer coverage delta was {measured('D-C', 'answer_valid', 'required_answer_coverage')}. Separate native packing gains from evidence ranking and answer reliability.",
        "8. **Adaptive retrieval.** The development-only matched-work oracle gained 5.0 recall points with gold selection. The grouped routing selector lost 1.5 recall and 4.8 condition points at nearly unchanged median timing. The holdout compares frozen architectures and adds no selector.",
        "9. **Rejected interventions.** The development studies failed to justify decomposition or insufficiency-triggered correction. Exact numeric removal rejected four supported claims and caught zero unsupported claims. The final holdout adds no new treatment.",
        f"10. **Simplest supported architecture.** {recommendation}",
        "",
        "The workload, corpus and provider are fixed. These results do not establish universal cache behavior. Frozen evidence recall is conditional on mapped clauses and an open relevance pool. Single draws, bounded generation and model-assisted review limit answer conclusions.",
    ]


def run(local):
    root, results = collect(local)
    checkpoint(root / "comparison.json.gz", results)
    path = root / "comparison-report.md"
    report = render(results, local=local)
    if path.exists() and path.read_text(encoding="utf-8") != report:
        raise ValueError("Regenerated report differs from saved report.")
    path.write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-static", action="store_true")
    run(parser.parse_args().local_static)
