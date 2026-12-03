"""Construct rank-blind claim review packets and validate subjective judgments."""

import argparse
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import Field

from app.llm.generator import CITATION
from eval.evidence_mapping import verified_span
from eval.evidence_schema import NonBlank, Spec
from eval.rag_reliability.generation import SOURCE_ID
from eval.rag_reliability.retrieval import OUTPUT
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.retrieval_study.static_validation import read_passages
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import checkpoint, development, read_checkpoint
from eval.static_retrieval.passages import documents
from eval.static_retrieval.score import paired

BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`])|\n+|;\s+(?=[A-Z])")
GAP = re.compile(
    r"^(?:the )?(?:supplied |retrieved |provided )?(?:excerpts|context|evidence|documents|passages) (?:do(?:es)? not|don't|doesn't|cannot|lack)\b",
    re.I,
)
NUMBER = re.compile(r"(?<![\w.])\d+(?:(?:,\d{3})+|(?:\.\d+)+)?(?!\w|\.\d)")


@dataclass(frozen=True)
class ReviewClaim:
    text: str
    citations: tuple[str, ...]


def units(row: dict) -> tuple[str, list[ReviewClaim], list[str]]:
    output = row["validated"]
    if output is None:
        return "failed", [], []
    if "claims" in output:
        return (
            output["status"],
            [
                ReviewClaim(item["text"], tuple(item["citation_ids"]))
                for item in output["claims"]
            ],
            output["gaps"],
        )
    if output["insufficient_context"]:
        return "insufficient", [], []
    claims, gaps = [], []
    body = re.sub(r"^[ \t]*(?:[-*]|\d+[.)])[ \t]+", "", output["answer"], flags=re.M)
    for fragment in BOUNDARY.split(body):
        text = CITATION.sub("", fragment).strip()
        if not text or text.endswith(":"):
            continue
        if GAP.search(text):
            gaps.append(text)
        else:
            claims.append(
                ReviewClaim(text, tuple(dict.fromkeys(output["citation_ids"])))
            )
    return (
        ("partial" if gaps and claims else "complete" if claims else "insufficient"),
        claims,
        gaps,
    )


class Verdict(Spec):
    label: Literal["direct", "partial", "unsupported", "contradicted"]
    flags: list[Literal["qualifier", "numeric", "authority", "normative"]] = Field(
        default_factory=list
    )
    reason: NonBlank
    required_groups: list[str] = Field(default_factory=list)
    mandatory_conditions: list[str] = Field(default_factory=list)


class Judgment(Spec):
    id: str
    claims: list[Verdict]
    reviewer: NonBlank


def numeric_flags(claim: ReviewClaim, sources: dict[str, str]) -> dict:
    stated = {value.replace(",", "") for value in NUMBER.findall(claim.text)}
    cited_text = "\n".join(sources[key] for key in claim.citations if key in sources)
    available = {value.replace(",", "") for value in NUMBER.findall(cited_text)}
    return {
        "unknown_citations": sorted(set(claim.citations) - sources.keys()),
        "numeric_literals_without_exact_witness": sorted(stated - available),
        "citation_shape_valid": bool(claim.citations)
        and all(SOURCE_ID.fullmatch(key) for key in claim.citations),
    }


def packet(output: Path) -> None:
    directory = output / "f-claims"
    dev = development()
    sources = {(ref.source, ref.path): text for ref, text in documents()}
    passages, _ = read_passages(STUDY / "a-annotations")
    cases = []
    for stage in ("d-generation", "e-generation"):
        cases.extend(
            (stage, path.name, read_checkpoint(path))
            for path in sorted((output / stage / "rows").glob("*.json"))
        )
    cases.sort(
        key=lambda case: content_fingerprint(["blind-claim-v1", case[0], case[1]])
    )
    queue, join = {}, {}
    units_by_clause = dev.dataset.clause_units()
    for position, (stage, filename, row) in enumerate(cases, 1):
        key = f"R{position:02d}"
        query = dev.dataset.queries[row["query"]]
        status, claims, gaps = units(row)
        ex = {
            source["citation_id"]: {
                "source": source["source"],
                "file": source["file"],
                "heading": source["section_title"],
                "text": passages[source["chunk_id"]].text,
            }
            for source in row["source_map"]
        }

        def evidence(clause: str) -> dict:
            unit = units_by_clause[clause]
            return {
                "source": unit.document.source,
                "text": verified_span(
                    sources[unit.document.source, unit.document.path],
                    unit.clauses[clause],
                ),
                "requirement": unit.asvs.model_dump() if unit.asvs else None,
            }

        groups = {
            name: [
                {
                    "content": [evidence(clause) for clause in sorted(option.content)],
                    "conditions": [
                        evidence(clause) for clause in sorted(option.conditions)
                    ],
                }
                for option in group.alternatives
            ]
            for name, group in query.groups.items()
            if group.role == "required"
        }
        mandatory = {
            name: [evidence(clause) for clause in sorted(witnesses)]
            for name, witnesses in (query.required_conditions or {}).items()
        }
        truth = {"required_groups": groups, "mandatory_conditions": mandatory}
        queue[key] = {
            "qid": row["query"],
            "question": query.question,
            "claims": [asdict(claim) for claim in claims],
            "gaps": gaps,
            "status": status,
            "sources": ex,
            "obligations": truth,
            "structural_checks": [
                numeric_flags(claim, {name: ref["text"] for name, ref in ex.items()})
                for claim in claims
            ],
        }
        join[key] = {
            "stage": stage,
            "file": filename,
            "query": row["query"],
            "retrieval": row["retrieval"],
            "mode": row["mode"],
        }
    checkpoint(directory / "blind.json.gz", queue)
    checkpoint(directory / "join.json", join)
    checkpoint(
        directory / "manifest.json",
        {
            **dev.provenance,
            "judgment_snapshot_sha256": read_checkpoint(
                output / "a-retrieval" / "manifest.json"
            )["judgment_snapshot_sha256"],
            "blind_sha256": content_fingerprint(queue),
            "capture_sha256": content_fingerprint([case[2] for case in cases]),
            "provenance": "Blinded model-assisted review of generated text and pinned corpus excerpts. No independent human validation.",
            "unitization": "Explicit claims for claim schema; deterministic bullet, line or sentence units for answer-wide citations. Composite units receive full support only if all material propositions are supported.",
            "metrics": {
                "groundedness": "direct claims / reviewed substantive units, undefined if none",
                "unsupported": "unsupported or contradicted / reviewed substantive units",
                "citation_correctness": "direct support by the claimed citation set / reviewed cited units; answer-wide set for legacy",
                "citation_completeness": "reviewed units with an assigned and available citation set / reviewed substantive units",
                "required_coverage": "required groups with all content and qualifiers reliably expressed / all required groups",
                "mandatory_coverage": "named conditions reliably expressed / all named conditions, undefined with no annotated conditions",
                "correctness": "all required groups and mandatory conditions covered with no unsupported, contradictory or partial claims",
            },
        },
    )


def review_records(directory: Path, queue: dict) -> dict[str, Judgment]:
    judgments = {}
    for path in sorted((directory / "reviews").glob("*.json")):
        batch = read_checkpoint(path)
        if batch["blind_sha256"] != content_fingerprint(queue):
            raise ValueError("Review corresponds to a different blind packet.")
        for value in batch["reviews"]:
            review = Judgment.model_validate(value)
            item = queue.get(review.id)
            if (
                not item
                or review.id in judgments
                or len(review.claims) != len(item["claims"])
            ):
                raise ValueError(f"Invalid claim inventory for {review.id}.")
            for verdict in review.claims:
                if (
                    not set(verdict.required_groups)
                    <= item["obligations"]["required_groups"].keys()
                    or not set(verdict.mandatory_conditions)
                    <= item["obligations"]["mandatory_conditions"].keys()
                ):
                    raise ValueError(
                        f"Unknown required group or condition in {review.id}."
                    )
                if verdict.label in ("unsupported", "contradicted") and (
                    verdict.required_groups or verdict.mandatory_conditions
                ):
                    raise ValueError(
                        "Unsupported claims cannot complete an answer obligation."
                    )
            judgments[review.id] = review
    return judgments


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def grade(item: dict, verdicts: list[Verdict], keep: set[int] | None = None) -> dict:
    keep = set(range(len(verdicts))) if keep is None else keep
    judged = [verdicts[i] for i in sorted(keep)]
    groups = {key for mark in judged for key in mark.required_groups}
    conditions = {key for mark in judged for key in mark.mandatory_conditions}
    needed = item["obligations"]
    flags = Counter(flag for mark in judged for flag in mark.flags)
    labels = Counter(mark.label for mark in judged)
    cited = [
        i
        for i in sorted(keep)
        if item["claims"][i]["citations"]
        and not item["structural_checks"][i]["unknown_citations"]
    ]
    required = ratio(len(groups), len(needed["required_groups"]))
    mandatory = ratio(len(conditions), len(needed["mandatory_conditions"]))
    return {
        "claims": len(judged),
        "labels": dict(labels),
        "flags": dict(flags),
        "covered_groups": sorted(groups),
        "covered_conditions": sorted(conditions),
        "groundedness": ratio(labels["direct"], len(judged)),
        "unsupported_rate": ratio(
            labels["unsupported"] + labels["contradicted"], len(judged)
        ),
        "contradiction_rate": ratio(labels["contradicted"], len(judged)),
        "citation_correctness": ratio(
            sum(verdicts[i].label == "direct" for i in cited), len(cited)
        ),
        "citation_completeness": ratio(len(cited), len(judged)),
        "required_answer_coverage": required,
        "required_condition_coverage": mandatory,
        "concrete_number_error_rate": ratio(flags["numeric"], len(judged)),
        "qualifier_error_rate": ratio(flags["qualifier"], len(judged)),
        "answer_correct": bool(
            judged
            and required == 1
            and mandatory in (1, None)
            and labels["direct"] == len(judged)
        ),
        "abstained": not judged,
        "partial": bool(
            judged
            and (
                required != 1
                or mandatory not in (1, None)
                or item["status"] == "partial"
            )
        ),
    }


METRICS = (
    "groundedness",
    "unsupported_rate",
    "contradiction_rate",
    "citation_correctness",
    "citation_completeness",
    "required_answer_coverage",
    "required_condition_coverage",
    "concrete_number_error_rate",
    "qualifier_error_rate",
    "answer_correct",
    "abstained",
    "partial",
)


def aggregate(rows: dict[str, dict]) -> dict:
    by = defaultdict(list)
    for row in rows.values():
        by[f"{row['retrieval']}/{row['mode']}"].append(row)
    result = {}
    for mode, subset in by.items():
        reviewed = [row["grades"] for row in subset if row["grades"] is not None]
        result[mode] = {
            "attempts": len(subset),
            "provider_failures": sum(row["status"] == "failed" for row in subset),
            "unreviewed_answers": sum(
                row["grades"] is None and row["status"] != "failed" for row in subset
            ),
            "grade_means": {
                key: {"mean": mean(values) if values else None, "n": len(values)}
                for key in METRICS
                if (
                    values := [
                        grade[key] for grade in reviewed if grade[key] is not None
                    ]
                )
                or reviewed
            },
            "substantive_units": sum(grade["claims"] for grade in reviewed),
        }
    return result


def comparisons(rows: dict[str, dict]) -> dict:
    index = {
        (row["query"], row["retrieval"], row["mode"]): row["grades"]
        for row in rows.values()
    }
    qids = sorted({qid for qid, _, _ in index})
    variants = [
        ("retrieval", ("original-dense", "control"), ("frozen-bm25", "control")),
        ("prompt", ("frozen-bm25", "control"), ("frozen-bm25", "evidence-prompt")),
        (
            "claim_schema",
            ("frozen-bm25", "evidence-prompt"),
            ("frozen-bm25", "grounded"),
        ),
        (
            "candidate_vs_original",
            ("frozen-bm25", "control"),
            ("frozen-bm25", "grounded"),
        ),
    ]
    results = {}
    for name, base, treatment in variants:
        pairs = [
            (left, right)
            for qid in qids
            if (left := index.get((qid, *base))) is not None
            and (right := index.get((qid, *treatment))) is not None
        ]
        results[name] = {
            "successful_reviewed_pairs": len(pairs),
            "comparisons": {
                key: paired(
                    [
                        right[key] - left[key]
                        for left, right in pairs
                        if left[key] is not None and right[key] is not None
                    ]
                )
                for key in METRICS
            },
        }
    return results


def score(output: Path) -> None:
    directory = output / "f-claims"
    queue = read_checkpoint(directory / "blind.json.gz")
    join = read_checkpoint(directory / "join.json")
    judgments = review_records(directory, queue)
    results = {}
    for key, item in queue.items():
        review = judgments.get(key)
        grades = None
        if item["status"] != "failed" and (review is not None or not item["claims"]):
            grades = grade(item, review.claims if review else [])
        results[key] = {
            **join[key],
            "status": item["status"],
            "grades": grades,
            "review": review.model_dump(mode="json") if review else None,
            "structural_checks": item["structural_checks"],
        }
    checkpoint(directory / "score.json.gz", results)
    checkpoint(
        directory / "summary.json",
        {
            "adjudicated_answers": len(judgments),
            "metrics": aggregate(results),
            "paired": comparisons(results),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("packet", "score"))
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    {"packet": packet, "score": score}[args.step](args.output)
