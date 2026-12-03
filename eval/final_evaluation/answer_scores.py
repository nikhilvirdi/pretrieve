"""Prepare blinded answer review and assemble per-attempt claim and coverage scores."""

import argparse
from dataclasses import asdict

from eval.evidence_mapping import verified_span
from eval.final_evaluation.protocol import OUTPUT, load
from eval.final_evaluation.release import package
from eval.final_evaluation.retrieval_scores import inputs
from eval.rag_reliability.claims import grade, numeric_flags, review_records, units
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import checkpoint, read_checkpoint
from eval.static_retrieval.passages import documents

ANSWERS = OUTPUT / "f-answer-review"


def packet():
    _, key = load()
    holdout = package(key)
    captures, _, manifest = inputs()
    texts = {(ref.source, ref.path): text for ref, text in documents()}
    by_clause = holdout.dataset.clause_units()

    def evidence(clause):
        unit = by_clause[clause]
        return {
            "source": unit.document.source,
            "text": verified_span(
                texts[unit.document.source, unit.document.path], unit.clauses[clause]
            ),
            "requirement": unit.asvs.model_dump() if unit.asvs else None,
        }

    queue, join = {}, {}
    selected = sorted(
        (name for name, row in captures.items() if row["generation_selected"]),
        key=lambda name: content_fingerprint(["final-answer-blind-v1", key, name]),
    )
    for i, name in enumerate(selected, 1):
        row = captures[name]
        qid = row["query"]
        query = holdout.dataset.queries[qid]
        result = row["stages"].get("generation", {})
        status, claims, gaps = units({"validated": result.get("validated")})
        sources = {
            ref["citation_id"]: {
                "text": document["page_content"],
                "file": ref["file"],
                "heading": ref["section_title"],
                "source": ref["source"],
            }
            for ref, document in zip(
                row["source_map"] or [],
                row["documents"] if row["source_map"] is not None else [],
                strict=True,
            )
        }
        groups = {
            name: [
                {
                    "content": [evidence(cid) for cid in sorted(alt.content)],
                    "conditions": [evidence(cid) for cid in sorted(alt.conditions)],
                }
                for alt in group.alternatives
            ]
            for name, group in query.groups.items()
            if group.role == "required"
        }
        required = {
            name: [evidence(cid) for cid in sorted(witnesses)]
            for name, witnesses in (query.required_conditions or {}).items()
        }
        blind = f"R{i:02d}"
        queue[blind] = {
            "question": query.question,
            "claims": [asdict(claim) for claim in claims],
            "gaps": gaps,
            "status": status,
            "sources": sources,
            "obligations": {
                "required_groups": groups,
                "mandatory_conditions": required,
            },
            "structural_checks": [
                numeric_flags(
                    claim, {sid: source["text"] for sid, source in sources.items()}
                )
                for claim in claims
            ],
        }
        join[blind] = {"capture": name, "query": qid, "arm": row["arm"]}
    checkpoint(ANSWERS / "blind.json.gz", queue)
    checkpoint(ANSWERS / "join.json", join)
    checkpoint(
        ANSWERS / "manifest.json",
        {
            "protocol_sha256": key,
            "capture_sha256": manifest["native_sha256"],
            "blind_sha256": content_fingerprint(queue),
            "selected_answers": len(queue),
            "provenance": "Model-assisted local rank-blind claim rubric reused from the development study. No independent human review.",
            "units": "Existing AnswerDraft splits into sentence/bullet units and uses the answer-wide citation list. Credit requires all material propositions in a composite unit, per-unit gaps are credited only for fully expressed obligations.",
        },
    )


def score():
    queue = read_checkpoint(ANSWERS / "blind.json.gz")
    join = read_checkpoint(ANSWERS / "join.json")
    judgments = review_records(ANSWERS, queue)
    captures, _, _ = inputs()
    retrieval = read_checkpoint(OUTPUT / "retrieval-scores/per-query.json.gz")
    results = {}
    for blind, item in queue.items():
        name = join[blind]["capture"]
        capture = captures[name]
        route = retrieval[name]["native"]
        verdict = judgments.get(blind)
        failed = item["status"] == "failed"
        valid = not failed
        if verdict:
            scores = grade(item, verdict.claims)
        elif item["status"] == "insufficient":
            scores = grade(item, [])
        else:
            scores = None
        required = set(item["obligations"]["required_groups"])
        conditions = set(item["obligations"]["mandatory_conditions"])
        missing_r = set(route["missing_required_groups"]) if route else set()
        missing_c = (
            set(route["completeness"]["required_condition_coverage"]["missing"])
            if route
            else set()
        )
        failures = []
        if route and (missing_r or missing_c):
            failures.append("retrieval_evidence_missing")
        if scores and route:
            if scores["abstained"]:
                failures.append(
                    "abstention_with_missing_evidence"
                    if missing_r or missing_c
                    else "abstention_with_anchored_evidence"
                )
            elif (required - missing_r - set(scores["covered_groups"])) or (
                conditions - missing_c - set(scores["covered_conditions"])
            ):
                failures.append("available_evidence_not_expressed")
            if scores["claims"]:
                if scores["citation_correctness"] != 1.0:
                    failures.append("citations_insufficient_for_full_support")
                failures.extend(f"claim_flag_{key}" for key in sorted(scores["flags"]))
        failure = capture["failure"]
        unavailable_kind = None
        if failure:
            stage = failure["stage"]
            if stage not in {"classification", "planning", "generation"}:
                unavailable_kind = "local_stage_failure"
            else:
                attempt = capture["stages"].get(stage, {})
                if not attempt.get("attempted"):
                    unavailable_kind = "unattempted_provider_stage"
                elif attempt.get("status") == 200:
                    unavailable_kind = "invalid_provider_output"
                else:
                    unavailable_kind = "provider_failure"
            failures.extend((f"request_failure_{stage}", unavailable_kind))
        results[name] = join[blind] | {
            "blind_id": blind,
            "valid": valid,
            "provider_failure": unavailable_kind == "provider_failure",
            "unavailable_kind": unavailable_kind,
            "unavailable": failed,
            "status": item["status"],
            "reviewed": scores is not None,
            "judged_units": scores["claims"] if scores else 0,
            "verdicts": [value.model_dump(mode="json") for value in verdict.claims]
            if verdict
            else [],
            "grades": scores,
            "failure_categories": failures,
            "required_coverage_per_attempt": scores["required_answer_coverage"]
            if scores
            else 0.0
            if failed
            else None,
            "required_condition_coverage_per_attempt": None
            if not conditions
            else scores["required_condition_coverage"]
            if scores
            else 0.0
            if failed
            else None,
            "retrieval_missing_required_groups": sorted(missing_r),
            "retrieval_missing_conditions": sorted(missing_c),
        }
    return results


def display(ids, *, excerpt):
    queue = read_checkpoint(ANSWERS / "blind.json.gz")
    for blind in ids or sorted(queue):
        row = queue[blind]
        print(f"{blind} {row['status']} {row['question']}")
        for i, claim in enumerate(row["claims"], 1):
            print(f"  {i}. {claim['text']} {','.join(claim['citations'])}")
        if row["claims"]:
            available = {sid for claim in row["claims"] for sid in claim["citations"]}
            for sid in sorted(available):
                source = row["sources"][sid]
                print(
                    f"  {sid} {source['heading']} | {' '.join(source['text'].split())[:excerpt]}"
                )
            for name, variants in row["obligations"]["required_groups"].items():
                for alternative in variants:
                    print(
                        f"  {name}: {' | '.join(' '.join(item['text'].split()) for item in alternative['content'] + alternative['conditions'])}"
                    )
            for name, witnesses in row["obligations"]["mandatory_conditions"].items():
                print(
                    f"  {name}: {' | '.join(' '.join(item['text'].split()) for item in witnesses)}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("packet", "display", "score"))
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--excerpt", type=int, default=1300)
    args = parser.parse_args()
    if args.phase == "packet":
        packet()
    elif args.phase == "display":
        display(args.ids, excerpt=args.excerpt)
    else:
        checkpoint(ANSWERS / "per-query.json.gz", score())
