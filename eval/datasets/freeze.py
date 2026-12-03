"""Compile the frozen evaluation releases from pinned, rank-blind inputs."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from eval.dataset_tools import canonical_model, group_clauses, prepare, split_conflicts
from eval.datasets.freeze_capture import PREVIOUS, RELEASE, SPLITS
from eval.datasets.initial.build import (
    CORPUS_ROOT,
    cache_source,
    incomplete_clauses,
    pinned_reader,
    read_json,
    write_json,
)
from eval.datasets.initial.expansion.capture import compile_design
from eval.datasets.initial.expansion.package import merge_release, old_votes
from eval.datasets.initial.holdout60.build import (
    HISTORY,
    PILOT_TOPICS,
    PILOTS,
    adjudications,
    historic_conflicts,
)
from eval.datasets.initial.holdout60.capture import ROOT as HOLDOUT60
from eval.evidence_schema import Dataset
from eval.run_evidence import content_fingerprint

INTENTS = ("policy", "deadline", "howto", "definition", "comparison")
EXPECTED = {"dev": 10, "holdout": 12}
LEGACY_LOCATIONS = HOLDOUT60 / "capture" / "historical_locations.json"


def raw_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def load_release(name, inputs, read, retired):
    directory = inputs / "capture" / name
    selectors = read_json(inputs / f"{name}-design.json")
    queries, evidence = compile_design(name, {}, selectors, read)
    if queries != read_json(directory / "design_queries.json") or evidence != read_json(
        directory / "evidence.json"
    ):
        raise ValueError(f"{name} source selectors do not match the capture.")
    return merge_release(PREVIOUS[name], directory, read, retired=retired)


def verify_inheritance(name, artifacts, retired):
    parent = PREVIOUS[name]
    before = read_json(parent / "dataset.json")
    after = artifacts["dataset.json"]
    retained = before["queries"].keys() - retired
    active = {
        clause
        for key, query in Dataset.model_validate(before).queries.items()
        if key in retained
        for clause in group_clauses(query)
    }
    if any(after["queries"][key] != before["queries"][key] for key in retained):
        raise ValueError(f"{name} changed an inherited question.")
    for key, unit in before["evidence"].items():
        if unit["clauses"].keys() & active and after["evidence"].get(key) != unit:
            raise ValueError(f"{name} changed inherited evidence {key}.")
    for file, field in (("pool.json", "rankings"), ("judgments.json", "queries")):
        prior = read_json(parent / file)[field]
        current = artifacts[file][field]
        if any(current[key] != prior[key] for key in retained):
            raise ValueError(f"{name} changed inherited {field}.")
    before_mapping = read_json(parent / "mappings.json")["chunks"]
    after_mapping = artifacts["mappings.json"]["chunks"]
    for key, chunk in before_mapping.items():
        required = [f for f in chunk["fragments"] if f["clause"] in active]
        if not required:
            continue
        mapped = after_mapping[key]
        if (
            mapped["document"] != chunk["document"]
            or mapped["span"] != chunk["span"]
            or any(f not in mapped["fragments"] for f in required)
        ):
            raise ValueError(f"{name} changed inherited mapping {key}.")
    if retired & after["queries"].keys():
        raise ValueError(f"{name} still includes a retired question.")
    return retained


def compile_package(name, release, inputs, work, retired):
    dataset, mappings, pool, added = release
    intents = Counter(query.attributes["intent"] for query in dataset.queries.values())
    if intents != dict.fromkeys(INTENTS, EXPECTED[name]):
        raise ValueError(f"Incorrect intent distribution in {name}: {intents}")
    previous = read_json(PREVIOUS[name] / "judgments.json")
    previous["queries"] = {
        key: value for key, value in previous["queries"].items() if key not in retired
    }
    rankings = canonical_model(pool)
    votes = old_votes(previous) + adjudications(
        dataset,
        mappings,
        rankings,
        added.keys(),
        read_json(inputs / f"{name}-review.json"),
        reviewer=f"codex-model-frozen-v1-{name}-blind",
    )
    recipe_inputs = {
        "dataset": canonical_model(dataset),
        "mappings": canonical_model(mappings),
        "pool": rankings,
        "judgments": votes,
        "config": read_json(PREVIOUS[name] / "config.json"),
    }
    work.mkdir(parents=True)
    for key, value in recipe_inputs.items():
        write_json(work / f"{key}.json", value)
    recipe = work / "recipe.json"
    write_json(recipe, {key: f"{key}.json" for key in recipe_inputs})
    _, artifacts = prepare(recipe, SPLITS[name], pinned_reader(CORPUS_ROOT))
    ledger = artifacts["judgments.json"]["queries"]
    coverage = artifacts["manifest.json"]["annotations"]
    if any(coverage[k] for k in ("unjudged", "needs_mapping_review", "disagreements")):
        raise ValueError(f"{name} has incomplete candidate reviews.")
    inherited = verify_inheritance(name, artifacts, retired)
    rows = {}
    for qid, query in dataset.queries.items():
        if absent := incomplete_clauses(dataset, mappings, query, mappings.chunks):
            raise ValueError(f"Missing indexed witnesses for {qid}: {absent}")
        relevant = [
            key for key, entry in ledger[qid].items() if entry["judgment"] == "relevant"
        ]
        rows[qid] = {
            "judgments": dict(
                Counter(entry["judgment"] for entry in ledger[qid].values())
            ),
            "required_clauses_incomplete_in_pool": incomplete_clauses(
                dataset, mappings, query, relevant
            ),
            "provenance": "inherited unchanged"
            if qid in inherited
            else "model-authored for frozen v1",
        }
    capture = inputs / "capture" / name
    report = {
        "release": "frozen-v1",
        "status": "model-annotated, provisionally validated",
        "human_adjudication": "pending",
        "review_protocol": "Deterministic blind-v1 ordering with methods, scores and ranks hidden.",
        "intent_counts": dict(intents),
        "annotations": coverage,
        "inherited_question_ids": sorted(inherited),
        "added_question_ids": sorted(added),
        "retired_question_ids": sorted(retired),
        "previous_raw_sha256": {
            p.name: raw_hash(p) for p in PREVIOUS[name].glob("*.json")
        },
        "input_raw_sha256": {
            p.name: raw_hash(p)
            for p in [
                *capture.glob("*.json"),
                inputs / f"{name}-design.json",
                inputs / f"{name}-review.json",
            ]
        },
        "by_query": rows,
    }
    return artifacts, report


def verify_isolation(releases, read, reference_review):
    dev, holdout = (releases[name][:2] for name in SPLITS)
    pinned = pinned_reader(CORPUS_ROOT)
    if conflicts := split_conflicts(dev, holdout, pinned):
        raise ValueError(f"Development-to-holdout conflicts: {conflicts}")
    manifests = {}
    references = {}
    for version, path in PILOTS.items():
        dataset = Dataset.model_validate_json(path.read_bytes())
        for key, query in dataset.queries.items():
            query.attributes["topic"] = PILOT_TOPICS[key]
        references[version] = (dataset, path)
    locations = read_json(LEGACY_LOCATIONS)
    for name, (dataset, mappings, _, added) in releases.items():
        counts = {}
        historical, size = historic_conflicts(dataset, locations, read)
        counts["historical"] = (historical, size, raw_hash(HISTORY))
        for version, (other, path) in references.items():
            conflicts = split_conflicts((dataset, mappings), (other, None), pinned)
            counts[version] = (conflicts, len(other.queries), raw_hash(path))
        permitted = (
            reference_review["preserved_development_flags"] if name == "dev" else {}
        )
        checked = {}
        for reference, (conflicts, total, fingerprint) in counts.items():
            pairs = {
                (c.get("new", c.get("development")), c.get("other", c.get("holdout")))
                for c in conflicts
            }
            if pairs != {tuple(p) for p in permitted.get(reference, [])} or any(
                left in added for left, _ in pairs
            ):
                raise ValueError(
                    f"{name} has unexpected {reference} overlaps: {conflicts}"
                )
            checked[reference] = {
                "pairs_checked": len(dataset.queries) * total,
                "reference_sha256": fingerprint,
                "preserved_development_flags": conflicts,
                "unresolved_new_conflicts": [],
            }
        manifests[name] = {
            "dev_holdout_pairs_checked": len(dev[0].queries) * len(holdout[0].queries),
            "dev_holdout_conflicts": [],
            "references": checked,
        }
    return manifests


def build(inputs, work, output):
    read = cache_source(CORPUS_ROOT)
    review_path = inputs / "isolation-review.json"
    reference_review = read_json(review_path)
    retirement = {"dev": set(), "holdout": set(reference_review["retirements"])}
    releases = {
        name: load_release(name, inputs, read, retirement[name]) for name in SPLITS
    }
    isolation = verify_isolation(releases, read, reference_review)
    distributions = {}
    for name, release in releases.items():
        artifacts, report = compile_package(
            name, release, inputs, work / name, retirement[name]
        )
        report["isolation"] = isolation[name]
        report["input_raw_sha256"][review_path.name] = raw_hash(review_path)
        report["semantic_isolation"] = {
            "review": "Model review of nearest question pairs and their expected claims",
            "human_confirmation": "pending",
            "input_sha256": raw_hash(inputs / "semantic-review.json"),
        }
        if name == "holdout":
            report["retirements"] = reference_review["retirements"]
        artifacts["verification.json"] = report
        artifacts["manifest.json"]["release"] = "frozen-v1"
        artifacts["manifest.json"]["artifacts_sha256"]["verification.json"] = (
            content_fingerprint(report)
        )
        distributions[name] = artifacts
    for name, artifacts in distributions.items():
        dest = output / name
        dest.mkdir(parents=True)
        for file, data in artifacts.items():
            write_json(dest / file, data)
        print(
            name,
            len(artifacts["dataset.json"]["queries"]),
            artifacts["manifest.json"]["annotations"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=RELEASE / "inputs")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.work.exists() or args.output.exists():
        parser.error("Use fresh work and output paths.")
    build(args.inputs, args.work, args.output)


if __name__ == "__main__":
    main()
