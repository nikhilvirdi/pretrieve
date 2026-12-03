"""Build the fingerprinted 60-question holdout from frozen annotation inputs."""

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from pathlib import Path

import yaml

from eval.candidate_pool import words
from eval.dataset_tools import (
    NEAR_DUPLICATE_JACCARD,
    canonical_model,
    group_clauses,
    prepare,
    sections,
    split_conflicts,
)
from eval.datasets.initial.build import (
    CORPUS_ROOT,
    SOURCES,
    blind_ids,
    cache_source,
    incomplete_clauses,
    pinned_reader,
    read_json,
    write_json,
)
from eval.datasets.initial.expansion.capture import compile_design
from eval.datasets.initial.expansion.package import merge_release, old_votes
from eval.datasets.initial.holdout60.capture import HISTORY, INITIAL, PREVIOUS, ROOT
from eval.evidence_mapping import digest
from eval.evidence_schema import Dataset
from eval.run_evidence import content_fingerprint

DEVELOPMENT = INITIAL / "expanded" / "dev" / "dataset.json"
PILOTS = {
    version: INITIAL.parents[1] / version / "dataset.json"
    for version in ("pilot_v2_1", "pilot_v2_2")
}
PILOT_TOPICS = {
    "P01": "sms_otp_delivery",
    "P02": "csrf_without_cors_preflight",
    "P03": "totp_seed_drift_and_replay",
    "P04": "oauth_authorization_code_lifetime_and_replay",
    "P05": "hashed_session_token_storage",
    "P06": "uploaded_file_content_validation",
    "P07": "security_architecture_glossary",
    "P08": "escaping_vs_parameterization",
    "P09": "argon2id_password_hash_parameters",
    "P10": "jwt_signature_vs_mac",
}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def historic_conflicts(dataset, locations, reader):
    """Compare positive spans and named source sections in the historical suite."""
    historical = yaml.safe_load(HISTORY.read_bytes())
    units = dataset.clause_units()
    for key, loc in locations.items():
        text = reader(loc["source"], loc["revision"], loc["path"])
        if key != loc["id"] or SOURCES[loc["source"]] != loc["revision"]:
            raise ValueError(f"Historical chunk identity drift: {key}.")
        if digest(text[loc["start"] : loc["end"]]) != loc["sha256"]:
            raise ValueError(f"Historical chunk hash mismatch: {key}.")

    @cache
    def headings(source, revision, path):
        text = reader(source, revision, path)
        entries = sections(text)
        return [
            (start, end, title[-1])
            for (start, title), (end, _) in zip(
                entries, entries[1:] + [(len(text), ())], strict=True
            )
            if title
        ]

    conflicts = []
    for qid, query in dataset.queries.items():
        claims = [(units[cid], units[cid].clauses[cid]) for cid in group_clauses(query)]
        declared_sections = {
            (u.document.source, u.document.path, heading)
            for u, span in claims
            for start, end, heading in headings(
                u.document.source, u.document.revision, u.document.path
            )
            if span.start < end and start < span.end
        }
        qwords = set(words(query.question))
        for row in historical:
            historic_words = set(words(row["question"]))
            reasons = set()
            if (
                len(qwords & historic_words) / max(1, len(qwords | historic_words))
                >= NEAR_DUPLICATE_JACCARD
            ):
                reasons.add("near_duplicate")
            for ref in row["relevant_sources"]:
                section = " ".join(words(ref["section_title"]))
                if (ref["source"], ref["file"], section) in declared_sections:
                    reasons.add("source_section")
                if any(
                    u.asvs and u.asvs.identifier in ref.get("requirements", [])
                    for u, _ in claims
                ):
                    reasons.add("requirement")
            for key in row["relevant_chunks"]:
                loc = locations[key]
                if any(
                    span.sha256 == loc["sha256"]
                    or (
                        (u.document.source, u.document.path)
                        == (loc["source"], loc["path"])
                        and span.start < loc["end"]
                        and loc["start"] < span.end
                    )
                    for u, span in claims
                ):
                    reasons.add("evidence")
            if reasons:
                conflicts.append(
                    {"new": qid, "other": row["id"], "reasons": sorted(reasons)}
                )
    return conflicts, len(historical)


def isolation(dataset, mappings, current_ids, locations, reader):
    current = dataset.model_copy(
        update={"queries": {key: dataset.queries[key] for key in current_ids}}
    )
    inherited = dataset.model_copy(
        update={
            "queries": {
                key: q for key, q in dataset.queries.items() if key not in current_ids
            }
        }
    )
    pinned = pinned_reader(CORPUS_ROOT)
    reports = {}
    for name, path in {"development": DEVELOPMENT, **PILOTS}.items():
        comparison = Dataset.model_validate_json(path.read_bytes())
        if name in PILOTS:
            for key, query in comparison.queries.items():
                query.attributes["topic"] = PILOT_TOPICS[key]
        reports[name] = {
            "input_sha256": fingerprint(path),
            "new_pairs": len(current.queries) * len(comparison.queries),
            "new_conflicts": split_conflicts(
                (current, mappings), (comparison, None), pinned
            ),
            "inherited_conflicts": split_conflicts(
                (inherited, mappings), (comparison, None), pinned
            ),
        }
    new, count = historic_conflicts(current, locations, reader)
    old, _ = historic_conflicts(inherited, locations, reader)
    reports["historical"] = {
        "input_sha256": fingerprint(HISTORY),
        "new_pairs": len(current.queries) * count,
        "new_conflicts": new,
        "inherited_conflicts": old,
    }
    return reports


def adjudications(
    dataset, mappings, pool, keys, reviews, *, reviewer="codex-model-holdout60-blind"
):
    if reviews.keys() != keys:
        raise ValueError("Review does not cover every new question.")
    votes = []
    for key in sorted(keys):
        eligible = group_clauses(dataset.queries[key])
        rank_hidden = blind_ids(key, pool["rankings"][key])
        reviewed = {}
        for decision in reviews[key]:
            for pos in decision["positions"]:
                if pos in reviewed:
                    raise ValueError(f"Duplicate blind position {key}/{pos}.")
                reviewed[pos] = decision
        if reviewed.keys() != set(range(1, len(rank_hidden) + 1)):
            raise ValueError(f"Missing candidate review for {key}.")
        for pos, cid in enumerate(rank_hidden, 1):
            decision = reviewed[pos]
            anchored = sorted(
                {f.clause for f in mappings.chunks[cid].fragments} & eligible
            )
            label = decision["label"]
            if (label == "relevant") != bool(anchored) and label != "unjudged":
                raise ValueError(
                    f"Judgment lacks matching source evidence: {key}/{pos}."
                )
            votes.append(
                {
                    "query": key,
                    "chunk": cid,
                    "reviewer": reviewer,
                    "label": label,
                    "reason": decision["reason"]
                    + (
                        " Anchored clauses: " + ", ".join(anchored) + "."
                        if anchored
                        else ""
                    ),
                }
            )
    return votes


def print_blind(capture, ids):
    reader = cache_source(CORPUS_ROOT)
    raw = read_json(capture / "pool.json")
    locs = read_json(capture / "locations.json")
    for key in ids:
        print(key, raw["request"]["questions"][key])
        for pos, cid in enumerate(blind_ids(key, raw["rankings"][key]), 1):
            loc = locs[cid]
            source = reader(loc["source"], loc["revision"], loc["path"])
            print(f"\n{pos}. {loc['path']}\n{source[loc['start'] : loc['end']]}")


def build(capture, work, output):
    reader = cache_source(CORPUS_ROOT)
    designs = read_json(ROOT / "design.json")
    queries, evidence = compile_design("holdout", {}, designs, reader)
    if queries != read_json(capture / "design_queries.json") or evidence != read_json(
        capture / "evidence.json"
    ):
        raise ValueError("Recompiled source selectors differ from the frozen capture.")
    dataset, mappings, pool, new = merge_release(PREVIOUS, capture, reader)
    counts = Counter(q.attributes["intent"] for q in dataset.queries.values())
    if counts != dict.fromkeys(
        ("policy", "deadline", "howto", "definition", "comparison"), 12
    ):
        raise ValueError("Expected twelve questions per intent.")
    reports = isolation(
        dataset, mappings, new, read_json(capture / "historical_locations.json"), reader
    )
    if conflicts := {
        name: row["new_conflicts"]
        for name, row in reports.items()
        if row["new_conflicts"]
    }:
        raise ValueError(f"New holdout conflicts: {conflicts}")

    previous = read_json(PREVIOUS / "judgments.json")
    votes = old_votes(previous) + adjudications(
        dataset,
        mappings,
        canonical_model(pool),
        new.keys(),
        read_json(ROOT / "review.json"),
    )
    inputs = {
        "dataset": canonical_model(dataset),
        "mappings": canonical_model(mappings),
        "pool": canonical_model(pool),
        "judgments": votes,
        "config": read_json(PREVIOUS / "config.json"),
    }
    work.mkdir(parents=True)
    for name, data in inputs.items():
        write_json(work / f"{name}.json", data)
    recipe = work / "recipe.json"
    write_json(recipe, {name: f"{name}.json" for name in inputs})
    _, files = prepare(recipe, "test", pinned_reader(CORPUS_ROOT))
    ledger = files["judgments.json"]["queries"]
    if any(ledger[qid] != row for qid, row in previous["queries"].items()):
        raise ValueError("Prior judgment history drifted.")
    old_dataset = read_json(PREVIOUS / "dataset.json")
    old_pool = read_json(PREVIOUS / "pool.json")
    for field in ("queries", "evidence"):
        if any(
            files["dataset.json"][field][key] != row
            for key, row in old_dataset[field].items()
        ):
            raise ValueError(f"Prior {field} records changed.")
    if any(
        files["pool.json"]["rankings"][key] != row
        for key, row in old_pool["rankings"].items()
    ):
        raise ValueError("Prior ordered rankings changed.")
    old_mappings = read_json(PREVIOUS / "mappings.json")["chunks"]
    for key, old in old_mappings.items():
        current = files["mappings.json"]["chunks"][key]
        if (
            old["document"] != current["document"]
            or old["span"] != current["span"]
            or any(item not in current["fragments"] for item in old["fragments"])
        ):
            raise ValueError(f"Prior chunk mapping records changed: {key}.")
    coverage = files["manifest.json"]["annotations"]
    if coverage["needs_mapping_review"] or coverage["disagreements"]:
        raise ValueError("Judgment review conflicts remain.")
    by_query = {}
    for qid, query in dataset.queries.items():
        if missing := incomplete_clauses(dataset, mappings, query, mappings.chunks):
            raise ValueError(
                f"No indexed witness for required evidence in {qid}: {missing}"
            )
        relevant = [
            key for key, entry in ledger[qid].items() if entry["judgment"] == "relevant"
        ]
        by_query[qid] = {
            "judgments": dict(
                Counter(entry["judgment"] for entry in ledger[qid].values())
            ),
            "required_clauses_incomplete_in_pool": incomplete_clauses(
                dataset, mappings, query, relevant
            ),
            "provenance": "model-authored in holdout60"
            if qid in new
            else "inherited unchanged",
        }
    verification = {
        "status": "model-annotated, provisionally validated",
        "human_adjudication": "pending",
        "review_protocol": "Deterministic blind-v1 ordering. Method, score and rank withheld.",
        "previous_raw_sha256": {
            p.name: fingerprint(p) for p in PREVIOUS.glob("*.json")
        },
        "input_raw_sha256": {
            p.name: fingerprint(p)
            for p in [
                *(capture.glob("*.json")),
                ROOT / "design.json",
                ROOT / "review.json",
                ROOT / "semantic-review.json",
            ]
        },
        "intent_counts": dict(counts),
        "annotations": coverage,
        "isolation": reports,
        "semantic_review": {
            "input": "semantic-review.json",
            "human_confirmation": "pending",
        },
        "by_query": by_query,
    }
    files["verification.json"] = verification
    manifest = files["manifest.json"]
    manifest["artifacts_sha256"]["verification.json"] = content_fingerprint(
        verification
    )
    manifest["prior_holdout_manifest_raw_sha256"] = verification["previous_raw_sha256"][
        "manifest.json"
    ]
    output.mkdir(parents=True)
    for name, data in files.items():
        write_json(output / name, data)
    print(len(dataset.queries), "holdout queries", coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "capture")
    sub = parser.add_subparsers(dest="command", required=True)
    blind = sub.add_parser("blind")
    blind.add_argument("--query", nargs="+", required=True)
    package = sub.add_parser("package")
    package.add_argument("--work", type=Path, required=True)
    package.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "blind":
        print_blind(args.capture, args.query)
    elif args.work.exists() or args.output.exists():
        parser.error("Use fresh work and output directories.")
    else:
        build(args.capture, args.work, args.output)


if __name__ == "__main__":
    main()
