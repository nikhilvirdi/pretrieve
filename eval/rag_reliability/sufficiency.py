"""Evaluate inexpensive query-and-context signals using grouped threshold selection."""

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from eval.candidate_pool import words
from eval.rag_reliability.retrieval import OUTPUT
from eval.retrieval_routing.features import ASVS, CHEAT, REQUIREMENT, SECOND_ASK
from eval.retrieval_routing.folds import assignment, groups
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.retrieval_study.static_validation import read_passages
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.common import (
    DEV,
    SEED,
    checkpoint,
    development,
    read_checkpoint,
)

STOP = frozenset(
    "a an and are as at be by can do does for from how in is it must of on or should that the their this to under use was what when where which why will with would".split()
)
DIGIT = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")
QUALIFIER = re.compile(r"\b(?:if|unless|except|only|when|where|at least|up to)\b", re.I)
POLICY = {
    "folds": 5,
    "seed": SEED,
    "minimum_detection_recall": 0.70,
    "minimum_detection_precision": 0.50,
    "maximum_false_positive_rate": 0.15,
    "maximum_median_overhead_ms": 2.0,
    "threshold_objective": "Training F1 with training false-positive rate <=0.15; prefer higher thresholds on ties and abstain when none score above zero.",
    "combined": "Equal-weight mean of returned term gap, facet gap, identifier gap and source gap; no fitted weights.",
    "target": "At least one required group or mandatory condition missing according to the frozen anchored evaluator.",
}


def fraction_missing(asked: set[str], present: set[str]) -> float:
    return len(asked - present) / len(asked) if asked else 0.0


def signals(
    question: str, contexts: list[tuple[str, str]], candidates: list[float]
) -> dict[str, float]:
    """Larger values indicate hypothesized risk; scores stay relative to one query."""
    terms = lambda text: set(words(text)) - STOP  # noqa: E731
    returned = [terms(text) for _, text in contexts]
    union = set().union(*returned)
    texts = "\n".join(text for _, text in contexts)
    req = set(REQUIREMENT.findall(question)) if ASVS.search(question) else set()
    expected = {
        source
        for source, flag in (("asvs", ASVS), ("cheatsheets", CHEAT))
        if flag.search(question)
    }
    top = candidates[0] if candidates else 0.0
    scale = max(abs(top), 1e-9)
    adjacent = (top - candidates[1]) / scale if len(candidates) > 1 else 0.0
    spread = (
        (top - candidates[min(4, len(candidates) - 1)]) / scale if candidates else 0.0
    )
    term_gap = fraction_missing(terms(question), union)
    clauses = [
        terms(facet) for facet in SECOND_ASK.split(question) if len(terms(facet)) >= 3
    ]
    facet_gap = max(
        (
            min((fraction_missing(asked, p) for p in returned), default=1.0)
            for asked in clauses
        ),
        default=term_gap,
    )
    id_gap = fraction_missing(
        req,
        {
            item
            for source, text in contexts
            if source == "asvs"
            for item in REQUIREMENT.findall(text)
        },
    )
    source_gap = fraction_missing(expected, {source for source, _ in contexts})
    seen: set[str] = set()
    overlaps = []
    for passage in returned:
        if seen:
            overlaps.append(len(passage & seen) / max(len(passage), 1))
        seen.update(passage)
    return {
        "top_gap_risk": -adjacent,
        "top_five_spread_risk": -spread,
        "term_gap": term_gap,
        "facet_gap": facet_gap,
        "identifier_gap": id_gap,
        "source_gap": source_gap,
        "number_gap": fraction_missing(
            set(DIGIT.findall(question)), set(DIGIT.findall(texts))
        ),
        "qualifier_absent": float(
            bool(QUALIFIER.search(question)) and not QUALIFIER.search(texts)
        ),
        "prefix_term_redundancy": mean(overlaps) if overlaps else 0.0,
        "combined": mean((term_gap, facet_gap, id_gap, source_gap)),
    }


def measures(truth: list[bool], flagged: list[bool]) -> dict:
    counts = Counter(
        (expected, found) for expected, found in zip(truth, flagged, strict=True)
    )
    tp, fp, fn, tn = (
        counts[key]
        for key in ((True, True), (False, True), (True, False), (False, False))
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (tp + fn) if tp + fn else 0.0,
        "coverage": (fn + tn) / len(truth),
        "risk_unflagged": fn / (fn + tn) if fn + tn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def threshold(train: list[tuple[float, bool]], fpr_limit: float) -> float | None:
    truth = [label for _, label in train]
    best = None
    best_f1 = 0.0
    for cutoff in sorted({value for value, _ in train}, reverse=True):
        score = measures(truth, [value >= cutoff for value, _ in train])
        if score["fpr"] <= fpr_limit and score["f1"] > best_f1:
            best, best_f1 = cutoff, score["f1"]
    return best


def run(output: Path) -> None:
    directory = output / "b-sufficiency"
    checkpoint(directory / "policy.json", POLICY)
    a = output / "a-retrieval"
    captured = read_checkpoint(a / "capture.json.gz")
    audit = read_checkpoint(a / "per-query.json.gz")
    dev = development()
    passages, _ = read_passages(STUDY / "a-annotations")
    manifest = {
        **read_checkpoint(a / "manifest.json"),
        "retrieval_capture_sha256": content_fingerprint(captured),
        "policy_sha256": content_fingerprint(POLICY),
        "timing_repeats": 21,
    }
    checkpoint(directory / "manifest.json", manifest)
    cache = directory / "signals.json.gz"
    if cache.exists():
        data = read_checkpoint(cache)
    else:
        data = {}
        for qid, query in sorted(dev.dataset.queries.items()):
            row = captured[qid]["frozen-bm25"]
            context = [
                (passages[key].document.source, passages[key].text)
                for key in row["final"]
            ]
            candidates = [score for _, score in row["child_ranking"]]
            values = signals(query.question, context, candidates)
            samples = []
            for _ in range(manifest["timing_repeats"]):
                start = perf_counter_ns()
                signals(query.question, context, candidates)
                samples.append(perf_counter_ns() - start)
            data[qid] = {"values": values, "timing_ns": samples}
        checkpoint(cache, data)
    proof = read_checkpoint(DEV / "verification.json")["isolation"]["references"][
        "historical"
    ]
    inherited = {}
    for link in proof["preserved_development_flags"]:
        inherited.setdefault(link["new"], []).append(link["other"])
    component = groups(dev.dataset, inherited)
    folds = assignment(component, POLICY["folds"])
    checkpoint(
        directory / "folds.json", {"seed": SEED, "components": component, "test": folds}
    )
    qids = sorted(data)
    truth = {qid: audit[qid]["incomplete"] for qid in qids}
    latency = latency_summary(
        [median(data[qid]["timing_ns"]) / 1_000_000 for qid in qids]
    )
    reports, detail = {}, {}
    for key in next(iter(data.values()))["values"]:
        values = {qid: record["values"][key] for qid, record in data.items()}
        decisions = {}
        cuts = []
        for test in folds:
            train = [(values[qid], truth[qid]) for qid in qids if qid not in test]
            cut = threshold(train, POLICY["maximum_false_positive_rate"])
            cuts.append(cut)
            decisions.update(
                {qid: cut is not None and values[qid] >= cut for qid in test}
            )
        score = measures([truth[qid] for qid in qids], [decisions[qid] for qid in qids])
        curve = [
            measures([truth[qid] for qid in qids], [values[qid] >= cut for qid in qids])
            | {"threshold": cut}
            for cut in sorted(set(values.values()), reverse=True)
        ]
        passed = (
            score["recall"] >= POLICY["minimum_detection_recall"]
            and score["precision"] >= POLICY["minimum_detection_precision"]
            and score["fpr"] <= POLICY["maximum_false_positive_rate"]
            and latency["median_ms"] <= POLICY["maximum_median_overhead_ms"]
        )
        reports[key] = score | {
            "passed": passed,
            "thresholds": cuts,
            "descriptive_risk_coverage": curve,
        }
        detail[key] = {
            qid: {
                "value": values[qid],
                "insufficient": truth[qid],
                "flagged": decisions[qid],
            }
            for qid in qids
        }
    checkpoint(
        directory / "summary.json",
        {
            "reports": reports,
            "signal_latency": latency,
            "gate_a_passed": any(row["passed"] for row in reports.values()),
            "calibration_claim": None,
        },
    )
    checkpoint(directory / "per-query.json.gz", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
