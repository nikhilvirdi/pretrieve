"""Validate and package the expanded splits while preserving the initial release."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from eval.candidate_pool import Pool
from eval.dataset_tools import canonical_model, group_clauses, prepare, split_conflicts
from eval.datasets.initial.build import (
    CORPUS_ROOT,
    blind_ids,
    cache_source,
    chunk_mapping,
    incomplete_clauses,
    pinned_reader,
    read_json,
    write_json,
)
from eval.datasets.initial.build import (
    ROOT as INITIAL,
)
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import content_fingerprint

ROOT = Path(__file__).resolve().parent


def merge_evidence(base, incoming):
    """Reuse an existing exact clause anchor where the complete unit agrees."""
    anchored = {
        content_fingerprint([unit["document"], unit["span"]]): unit
        for unit in base.values()
    }
    aliases = {}
    for eid, unit in incoming.items():
        key = content_fingerprint([unit["document"], unit["span"]])
        if (prior := anchored.get(key)) is None:
            base[eid] = anchored[key] = unit
            continue
        previous = {
            content_fingerprint(clause): cid for cid, clause in prior["clauses"].items()
        }
        replacement = {
            cid: previous.get(content_fingerprint(clause))
            for cid, clause in unit["clauses"].items()
        }
        if (
            None in replacement.values()
            or set(replacement.values()) != set(previous.values())
            or prior["asvs"] != unit["asvs"]
        ):
            raise ValueError(f"Incompatible reuse of evidence unit {eid}.")
        aliases.update(replacement)
    return aliases


def remap_query(query, aliases):
    for group in query["groups"].values():
        for option in group["alternatives"]:
            for key in ("content", "conditions"):
                option[key] = [aliases.get(cid, cid) for cid in option[key]]
    for key, witnesses in query["required_conditions"].items():
        query["required_conditions"][key] = [aliases.get(cid, cid) for cid in witnesses]


def combine_mappings(old_mappings, locations, dataset, read):
    clauses = {}
    for name, unit in dataset.clause_units().items():
        doc = unit.document
        clauses.setdefault((doc.source, doc.revision, doc.path), []).append(
            (name, unit.clauses[name])
        )
    output = old_mappings["chunks"].copy()
    for key, point in locations.items():
        text = read(point["source"], point["revision"], point["path"])
        new = chunk_mapping(
            {**point, "text": text[point["start"] : point["end"]]}, clauses, read
        )
        if key in output:
            old = output[key]
            if (old["document"], old["span"]) != (new["document"], new["span"]):
                raise ValueError(f"Initial chunk provenance drifted: {key}.")
            by_fragment = {
                (r["clause"], r["start"], r["end"]): r
                for r in old["fragments"] + new["fragments"]
            }
            new["fragments"] = [by_fragment[values] for values in sorted(by_fragment)]
        output[key] = new
    return ChunkManifest.model_validate({"chunks": output})


def old_votes(old_ledger):
    return [
        {**vote, "query": qid, "chunk": cid}
        for qid, entries in old_ledger["queries"].items()
        for cid, entry in entries.items()
        for vote in entry["reviews"]
    ]


def read_release(name, capture, read):
    return merge_release(INITIAL / "packages" / name, capture / name, read)


def release_without_queries(dataset, mappings, pool, retired):
    if not retired <= dataset["queries"].keys():
        raise ValueError("Cannot retire a missing query.")
    prior = Dataset.model_validate(dataset)
    active = set()
    removed = set()
    for key, query in prior.queries.items():
        (removed if key in retired else active).update(group_clauses(query))
    dataset["queries"] = {
        key: query for key, query in dataset["queries"].items() if key not in retired
    }
    dropped = set()
    for key, unit in list(dataset["evidence"].items()):
        clauses = unit["clauses"].keys()
        if clauses & removed and not clauses & active:
            dropped.update(clauses)
            del dataset["evidence"][key]
    for key in retired:
        del pool["request"]["questions"][key]
        del pool["rankings"][key]
    ranks = {
        candidate["id"]
        for methods in pool["rankings"].values()
        for ranking in methods.values()
        for candidate in ranking
    }
    for key, chunk in list(mappings["chunks"].items()):
        chunk["fragments"] = [
            f for f in chunk["fragments"] if f["clause"] not in dropped
        ]
        if not chunk["fragments"] and key not in ranks:
            del mappings["chunks"][key]


def merge_release(initial, folder, read, *, retired=frozenset()):
    old = read_json(initial / "dataset.json")
    mappings = read_json(initial / "mappings.json")
    pool_old = read_json(initial / "pool.json")
    original_fingerprint = content_fingerprint(pool_old)
    pool_new = read_json(folder / "pool.json")
    if (
        pool_old["request"]["collection_sha256"]
        != pool_new["request"]["collection_sha256"]
    ):
        raise ValueError("Initial and new rankings have different snapshots.")
    if (
        pool_old["provenance"]["retrieval_settings"]
        != pool_new["provenance"]["retrieval_settings"]
    ):
        raise ValueError("Initial and new rankings have different retrieval settings.")
    new_queries = read_json(folder / "design_queries.json")
    if old["queries"].keys() & new_queries.keys():
        raise ValueError("Expansion would replace a question.")
    if retired:
        release_without_queries(old, mappings, pool_old, retired)
    aliases = merge_evidence(old["evidence"], read_json(folder / "evidence.json"))
    for query in new_queries.values():
        remap_query(query, aliases)
    old["queries"].update(new_queries)
    dataset = Dataset.model_validate(old)
    manifest = combine_mappings(
        mappings,
        read_json(folder / "locations.json"),
        dataset,
        read,
    )
    pool_new["request"]["questions"].update(pool_old["request"]["questions"])
    pool_new["rankings"].update(pool_old["rankings"])
    pool_new["provenance"]["initial_pool_sha256"] = original_fingerprint
    pool_new["provenance"]["initial_query_ids"] = sorted(pool_old["rankings"])
    pool = Pool.model_validate(pool_new)
    return dataset, manifest, pool, new_queries


def review_votes(name, capture, dataset, manifest, pool, new_queries):
    folder = capture / name
    decisions = read_json(ROOT / f"{name}-rank-blind-review.json")
    rankings = read_json(folder / "pool.json")["rankings"]
    if decisions.keys() != new_queries.keys():
        raise ValueError("Missing rank-blind query review.")
    votes = []
    for qid, decision in decisions.items():
        blind = blind_ids(qid, rankings[qid])
        grouped = {}
        for reason, positions in decision.items():
            for n in positions:
                if n in grouped:
                    raise ValueError(f"Duplicate candidate review: {qid}/{n}")
                grouped[n] = reason
        if grouped.keys() != set(range(1, len(blind) + 1)):
            raise ValueError(
                f"Candidate review must cover every blind position: {qid}."
            )
        positive = group_clauses(dataset.queries[qid])
        for n, cid in enumerate(blind, 1):
            mapped = [
                f.clause for f in manifest.chunks[cid].fragments if f.clause in positive
            ]
            reason = grouped[n]
            if bool(mapped) != (reason == "anchored"):
                raise ValueError(f"Review and evidence mapping disagree at {qid}/{n}.")
            votes.append(
                {
                    "query": qid,
                    "chunk": cid,
                    "reviewer": "codex-model-rank-blind-expansion",
                    "label": "relevant" if mapped else "irrelevant",
                    "reason": "Supports source anchor(s): "
                    + ", ".join(sorted(set(mapped)))
                    if mapped
                    else reason,
                }
            )
    return votes


def compile_split(name, capture, work, read):
    initial = INITIAL / "packages" / name
    dataset, mappings, pool, new_queries = read_release(name, capture, read)
    past = read_json(initial / "judgments.json")
    votes = old_votes(past) + review_votes(
        name, capture, dataset, mappings, pool, new_queries
    )
    paths = {
        "dataset": "dataset.json",
        "mappings": "mappings.json",
        "pool": "pool.json",
        "judgments": "reviews.json",
        "config": "config.json",
    }
    work.mkdir()
    for key, value in (
        ("dataset", canonical_model(dataset)),
        ("mappings", canonical_model(mappings)),
        ("pool", canonical_model(pool)),
        ("judgments", votes),
        ("config", read_json(initial / "config.json")),
    ):
        write_json(work / paths[key], value)
    recipe = work / "recipe.json"
    write_json(recipe, paths)
    verified, outputs = prepare(recipe, pool.request.split, pinned_reader(CORPUS_ROOT))
    for qid, entries in past["queries"].items():
        actual = outputs["judgments.json"]["queries"][qid]
        if actual != entries:
            raise ValueError(f"Initial judgment history changed for {qid}.")
    initial_dataset = read_json(initial / "dataset.json")
    for field in ("queries", "evidence"):
        previous = initial_dataset[field]
        current = outputs["dataset.json"][field]
        if {key: current[key] for key in previous} != previous:
            raise ValueError(f"Initial {field} changed for {name}.")
    if any(
        outputs["manifest.json"]["annotations"][i]
        for i in ("unjudged", "needs_mapping_review", "disagreements")
    ):
        raise ValueError(f"Review has unresolved cases in {name}.")
    verified_dataset, verified_mappings = verified
    counts = Counter(q.attributes["intent"] for q in verified_dataset.queries.values())
    if counts != dict.fromkeys(
        ("policy", "deadline", "howto", "definition", "comparison"), 6
    ):
        raise ValueError("Release must have six questions per intent.")
    per_query = {}
    locations = read_json(capture / name / "locations.json")
    for qid, entries in outputs["judgments.json"]["queries"].items():
        q = verified_dataset.queries[qid]
        relevant = {
            cid for cid, entry in entries.items() if entry["judgment"] == "relevant"
        }
        missing_in_pool = incomplete_clauses(*verified, q, relevant)
        if incomplete_clauses(*verified, q, verified_mappings.chunks.keys()):
            raise ValueError(
                f"Required evidence is missing from the verified index for {qid}."
            )
        per_query[qid] = {
            "candidate_pairs": len(entries),
            "relevant": len(relevant),
            "required_clauses_incomplete_in_pool": missing_in_pool,
        }
    outputs["verification.json"] = {
        "status": "model-annotated, provisionally validated",
        "human_adjudication": "pending",
        "review_protocol": "Deterministic hash order with ranks, scores, and methods hidden. Source-anchored evidence and explicit negative decisions reconciled with the mapping.",
        "initial_manifest_sha256": sha256(
            (initial / "manifest.json").read_bytes()
        ).hexdigest(),
        "input_sha256": {
            f.name: sha256(f.read_bytes()).hexdigest()
            for f in [
                *(capture / name).glob("*.json"),
                ROOT / f"{name}-design.json",
                ROOT / f"{name}-rank-blind-review.json",
            ]
        },
        "coverage": outputs["manifest.json"]["annotations"],
        "intent_counts": dict(counts),
        "question_provenance": {
            qid: verified_dataset.queries[qid].attributes.get(
                "question_provenance", "initial-preserved"
            )
            for qid in verified_dataset.queries
        },
        "candidate_and_witness_locations": len(locations),
        "by_query": per_query,
    }
    return verified, outputs


def print_blind(name, capture, query_ids):
    read = cache_source(CORPUS_ROOT)
    dataset, manifest, _, new = read_release(name, capture, read)
    catalog = read_json(capture / name / "locations.json")
    rankings = read_json(capture / name / "pool.json")["rankings"]
    for qid in query_ids:
        query = dataset.queries[qid]
        if qid not in new:
            raise ValueError("Initial questions retain their existing review.")
        ids = blind_ids(qid, rankings[qid])
        print(qid, len(ids), query.question)
        eligible = group_clauses(query)
        for i, cid in enumerate(ids, 1):
            point = catalog[cid]
            c = manifest.chunks[cid]
            gold = [f.clause for f in c.fragments if f.clause in eligible]
            source = read(point["source"], point["revision"], point["path"])
            text = source[point["start"] : point["end"]]
            clean = " ".join(text.split())[:330]
            print(i, "*" if gold else " ", Path(point["path"]).stem, clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "capture")
    commands = parser.add_subparsers(dest="command", required=True)
    blind = commands.add_parser("blind")
    blind.add_argument("--split", choices=("dev", "holdout"), required=True)
    blind.add_argument("--query", nargs="+", required=True)
    package = commands.add_parser("package")
    package.add_argument("--work", type=Path, required=True)
    package.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "blind":
        print_blind(args.split, args.capture, args.query)
        return
    if args.work.exists() or args.output.exists():
        parser.error("Use fresh work and output paths.")
    args.work.mkdir(parents=True)
    reader = cache_source(CORPUS_ROOT)
    dev, dev_outputs = compile_split("dev", args.capture, args.work / "dev", reader)
    holdout, holdout_outputs = compile_split(
        "holdout", args.capture, args.work / "holdout", reader
    )
    if conflicts := split_conflicts(dev, holdout, pinned_reader(CORPUS_ROOT)):
        raise ValueError(f"Cross-split isolation conflicts: {conflicts}")
    args.output.mkdir(parents=True)
    isolation = {
        "compared_query_pairs": len(dev[0].queries) * len(holdout[0].queries),
        "conflicts": [],
        "uses_positive_evidence_only": True,
        "semantic_screen": "Model review of query topics and required claims. Human confirmation pending.",
    }
    for name, artifacts in (("dev", dev_outputs), ("holdout", holdout_outputs)):
        verification = artifacts["verification.json"]
        verification["cross_split_isolation"] = isolation
        artifacts["manifest.json"]["artifacts_sha256"]["verification.json"] = (
            content_fingerprint(verification)
        )
        dest = args.output / name
        dest.mkdir()
        for label, data in artifacts.items():
            write_json(dest / label, data)
        print(name, artifacts["manifest.json"]["annotations"])


if __name__ == "__main__":
    main()
