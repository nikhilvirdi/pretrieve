"""Interpretable query-only signals for the isolated routing study."""

import argparse
import random
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from eval.candidate_pool import words
from eval.retrieval_routing.opportunities import OUTPUT
from eval.retrieval_study.freeze_static import frozen_manifest, runtime
from eval.retrieval_study.static_validation import OUTPUT as PRIOR
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.baseline import StaticRetriever
from eval.static_retrieval.common import (
    SEED,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)

ASVS = re.compile(r"\bASVS\b", re.I)
REQUIREMENT = re.compile(r"(?<![\w.])(?:V)?([1-9]\d*\.\d+\.\d+)(?!\d|\.\d)", re.I)
LEVEL = re.compile(r"\b(?:levels?\s*|L)([123])\b", re.I)
CHEAT = re.compile(r"\bcheat[ -]?sheets?\b", re.I)
OWASP = re.compile(r"\bOWASP\b", re.I)
STANDARD = re.compile(
    r"\b(?:RFC\s*\d{3,5}|NIST\s+(?:SP\s*)?\d{2,4}(?:-\d+[A-Z]?)?)\b", re.I
)
NUMERIC = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:\s|-)*(?:%|milliseconds?|ms\b|seconds?|minutes?|hours?|days?|weeks?|months?|years?|bytes?|requests?|attempts?)\b|[<>]=?\s*\d+|\b\d+(?:\.\d+)?\s*%)",
    re.I,
)
TECHNICAL = re.compile(
    r"\b(?:[A-Z][A-Z0-9]{1,}|[a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+_[A-Za-z][A-Za-z0-9_]*)\b"
)
COMPARE = re.compile(
    r"\b(?:compar\w+|versus|vs\.?|differ\w*|distinguish\w*|whereas|rather than|contrast\w*)\b",
    re.I,
)
CONDITIONAL = re.compile(
    r"\b(?:if|unless|except|provided that|only when|when|otherwise)\b", re.I
)
INTERROGATIVE = re.compile(r"\b(?:what|which|who|where|why|how|when)\b", re.I)
SECOND_ASK = re.compile(
    r"[?;](?=\s+\w)|\band\s+(?=(?:what|which|who|where|why|how|when)\b)", re.I
)
GLOSSARY = re.compile(r"\b(?:glossary|terminology|definition)\b", re.I)
REPEATS = 31

DEFINITIONS = {
    "length": "Unicode characters, legacy BM25 casefolded word count, and distinct words. No embedding tokenization per query.",
    "asvs_ids": "Dotted requirement numbers only when an ASVS reference is present. Version strings can still collide on mixed-source questions.",
    "source_cues": "Literal ASVS, Cheat Sheet, OWASP, RFC/NIST references and glossary language. These signals express wording rather than required evidence authority.",
    "technical_terms": "Distinct initialisms, mixed-case names and underscore terms, with no domain classifier.",
    "thresholds_levels": "Quantities with units or inequality symbols, explicit L/Level markers.",
    "structure": "Comparison, conditional language, interrogative count and independent-ask punctuation/markers. No query splitting or preliminary retrieval.",
    "specificity": "Mean corpus IDF across distinct in-vocabulary words and out-of-vocabulary fraction. IDF comes from the already-built BM25 corpus index; no feature uses annotated queries.",
}


@dataclass(frozen=True)
class QueryFeatures:
    chars: int
    tokens: int
    distinct: int
    asvs: bool
    cheat_sheet: bool
    owasp: bool
    asvs_ids: tuple[str, ...]
    levels: tuple[str, ...]
    standards: int
    threshold_count: int
    technical_count: int
    comparison: bool
    conditional: bool
    interrogatives: int
    independent_asks: int
    glossary: bool
    mean_idf: float
    oov_fraction: float


def extract(question: str, idf: Mapping[str, float]) -> QueryFeatures:
    terms = words(question)
    unique = tuple(dict.fromkeys(terms))
    weights = [idf[term] for term in unique if term in idf]
    asvs = bool(ASVS.search(question))
    return QueryFeatures(
        chars=len(question),
        tokens=len(terms),
        distinct=len(unique),
        asvs=asvs,
        cheat_sheet=bool(CHEAT.search(question)),
        owasp=bool(OWASP.search(question)),
        asvs_ids=tuple(dict.fromkeys(REQUIREMENT.findall(question))) if asvs else (),
        levels=tuple(dict.fromkeys(LEVEL.findall(question))),
        standards=len(STANDARD.findall(question)),
        threshold_count=len(NUMERIC.findall(question)),
        technical_count=len(set(TECHNICAL.findall(question))),
        comparison=bool(COMPARE.search(question)),
        conditional=bool(CONDITIONAL.search(question)),
        interrogatives=len(INTERROGATIVE.findall(question)),
        independent_asks=(len(SECOND_ASK.findall(question)) + 1) if terms else 0,
        glossary=bool(GLOSSARY.search(question)),
        mean_idf=sum(weights) / len(weights) if weights else 0.0,
        oov_fraction=(len(unique) - len(weights)) / len(unique) if unique else 0.0,
    )


def run(output: Path) -> None:
    offline()
    stage_a = output / "a-opportunities"
    dev = development()
    freeze_dir = PRIOR / "c-frozen"
    frozen = frozen_manifest(freeze_dir)
    if any(
        read_checkpoint(stage_a / "manifest.json")[key] != value
        for key, value in dev.provenance.items()
    ):
        raise ValueError("Opportunity analysis uses different development data.")
    retriever = StaticRetriever.open(config_path=freeze_dir / "selected.json")
    idf = retriever.index.idf
    directory = output / "b-features"
    manifest = {
        **dev.provenance,
        "freeze_sha256": content_fingerprint(frozen),
        "judgment_snapshot_sha256": frozen["judgment_snapshot_sha256"],
        "definitions": DEFINITIONS,
        "idf_sha256": content_fingerprint(idf),
        "idf_vocabulary": len(idf),
        "lexical_index_documents": len(retriever.index.counts),
        "timed_repetitions": REPEATS,
        "seed": SEED,
        "runtime": runtime(),
        "timing": "Warm, individual feature calls measured with perf_counter_ns. No result cache, retrieval or query encoding.",
    }
    fingerprint = content_fingerprint(manifest)
    checkpoint(directory / "manifest.json", manifest)
    questions = {qid: query.question for qid, query in dev.dataset.queries.items()}
    for question in questions.values():
        extract(question, idf)
    for repetition in range(REPEATS):
        target = directory / "capture" / f"{repetition:02}.json.gz"
        if target.exists():
            replay_checkpoint(target, fingerprint)
            continue
        order = sorted(questions)
        random.Random(SEED + repetition).shuffle(order)
        rows = {}
        for qid in order:
            started = perf_counter_ns()
            result = extract(questions[qid], idf)
            duration = perf_counter_ns() - started
            rows[qid] = {"features": asdict(result), "ns": duration}
        checkpoint(
            target, {"manifest_sha256": fingerprint, "order": order, "queries": rows}
        )
    repetitions = [
        replay_checkpoint(directory / "capture" / f"{i:02}.json.gz", fingerprint)[
            "queries"
        ]
        for i in range(REPEATS)
    ]
    by_query = {}
    for qid in sorted(questions):
        features = repetitions[0][qid]["features"]
        if any(rows[qid]["features"] != features for rows in repetitions):
            raise ValueError("Feature extraction was not deterministic.")
        samples = [rows[qid]["ns"] for rows in repetitions]
        by_query[qid] = {
            "features": features,
            "timings_ns": samples,
            "median_ms": median(samples) / 1_000_000,
        }
    checkpoint(directory / "per-query.json.gz", by_query)
    counts = Counter(
        name
        for row in by_query.values()
        for name in (
            "asvs",
            "cheat_sheet",
            "owasp",
            "asvs_ids",
            "levels",
            "comparison",
            "conditional",
            "glossary",
        )
        if row["features"][name]
    )
    checkpoint(
        directory / "summary.json",
        {
            "features_documented": DEFINITIONS,
            "positive_cues": dict(counts),
            "multiple_asks": sum(
                row["features"]["independent_asks"] > 1 for row in by_query.values()
            ),
            "mean_terms": mean(row["features"]["tokens"] for row in by_query.values()),
            "feature_latency": latency_summary(
                [row["median_ms"] for row in by_query.values()]
            ),
            "raw_observation_latency": latency_summary(
                [
                    ns / 1_000_000
                    for row in by_query.values()
                    for ns in row["timings_ns"]
                ]
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
