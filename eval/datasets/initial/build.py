"""Compile source-anchored initial splits from the Antigravity V3 artifacts."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from app.ingestion.corpus import CORPORA, CORPUS_ROOT
from eval.candidate_pool import Pool
from eval.dataset_tools import canonical_model, group_clauses, prepare, split_conflicts
from eval.evidence_mapping import digest, pinned_reader
from eval.evidence_metrics import add_interval
from eval.evidence_schema import ChunkManifest, Dataset
from eval.pilot_v2_1.pool import cache_source
from eval.run_evidence import content_fingerprint, json_bytes

ROOT = Path(__file__).resolve().parent
SOURCES = {corpus.source: corpus.revision for corpus in CORPORA}
REVIEWER = "codex-model-rank-blind"
ASVS_ROW = re.compile(r"^\s*\| \*\*(\d+\.\d+\.\d+)\*\* \|.*\| ([123]) \|$")


def blind_ids(qid, methods):
    ids = {candidate["id"] for method in methods.values() for candidate in method}
    return sorted(
        ids, key=lambda cid: sha256(f"{qid}/{cid}/blind-v1".encode()).digest()
    )


def span(start, text):
    return {"start": start, "end": start + len(text), "sha256": digest(text)}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    with path.open("xb") as stream:
        stream.write(json_bytes(data) + b"\n")


def find_unique(text, value):
    if not value or text.count(value) != 1:
        raise ValueError(f"No unique source anchor for {value!r}.")
    return text.index(value)


def source_anchor(selection, blind, chunks, read):
    """Locate a reviewed source line or line range. Selectors use literal text."""
    witness, selector, *condition_settings = selection
    if isinstance(witness, int):
        chunk = chunks[blind[witness - 1]]
        source, path, revision = (chunk[key] for key in ("source", "path", "revision"))
        text = chunk["text"]
        base = chunk["start"]
    else:
        path = witness
        source = "cheatsheets" if path.startswith("cheatsheets/") else "asvs"
        revision = SOURCES[source]
        text = read(source, revision, path)
        base = 0
    start_token, end_token = (
        (selector, selector) if isinstance(selector, str) else selector
    )
    at = find_unique(text, start_token)
    start = text.rfind("\n", 0, at) + 1
    end_at = at if end_token == start_token else find_unique(text, end_token)
    if end_at < at:
        raise ValueError(f"Source selector ends before it starts: {selection}.")
    end = text.find("\n", end_at + len(end_token))
    excerpt = text[start : len(text) if end == -1 else end]
    doc = {"source": source, "revision": revision, "path": path}
    bounds = span(base + start, excerpt)
    row = ASVS_ROW.fullmatch(excerpt)
    unit = {
        "document": doc,
        "span": bounds,
        "clauses": {},
        "asvs": {"identifier": row[1], "level": int(row[2])} if row else None,
    }
    return unit, excerpt, condition_settings


def compile_query(qid, draft, review, blind, chunks, read, split, evidence):
    query = {
        "question": draft["question"],
        "split": split,
        "family": draft["family"],
        "attributes": {
            k: v for k, v in draft.items() if k not in {"id", "family", "question"}
        },
        "groups": {},
        "required_conditions": {},
        "aspects": {},
    }
    query["attributes"].update(
        annotation_status="model-annotated, provisionally validated",
        reference_answer=review["answer"],
    )
    for role, groups in (
        ("required", review["required"]),
        ("supporting", review.get("supporting", {})),
        ("optional", review.get("optional", {})),
    ):
        for name, selections in groups.items():
            alternatives = (
                selections["alternatives"]
                if isinstance(selections, dict)
                else [selections]
            )
            compiled = []
            authority = set()
            for a_index, alternative in enumerate(alternatives, 1):
                content, conditions = [], []
                for c_index, selection in enumerate(alternative, 1):
                    eid = f"{qid}.{name}.{a_index}.{c_index}"
                    unit, text, guards = source_anchor(selection, blind, chunks, read)
                    authority.add(unit["document"]["source"])
                    content.append(f"{eid}.content")
                    unit["clauses"][content[-1]] = {**unit["span"], "kind": "content"}
                    for condition, phrase in zip(
                        guards[::2], guards[1::2], strict=True
                    ):
                        cid = f"{eid}.{condition}"
                        start = unit["span"]["start"] + find_unique(text, phrase)
                        unit["clauses"][cid] = {
                            **span(start, phrase),
                            "kind": "condition",
                        }
                        conditions.append(cid)
                        if role == "required":
                            query["required_conditions"].setdefault(
                                condition, []
                            ).append(cid)
                    evidence[eid] = unit
                compiled.append({"content": content, "conditions": conditions})
            query["groups"][name] = {
                "role": role,
                "alternatives": compiled,
                "authority_sources": sorted(authority),
            }
            if role == "required":
                query["aspects"][name] = [name]
    query["attributes"]["conditional"] = bool(query["required_conditions"])
    query["attributes"]["multi_aspect"] = len(query["aspects"]) > 1
    return query


def chunk_mapping(chunk, clauses, read):
    doc = {key: chunk[key] for key in ("source", "revision", "path")}
    text = read(doc["source"], doc["revision"], doc["path"])
    start, end = chunk["start"], chunk["end"]
    if text[start:end] != chunk["text"] or digest(text[start:end]) != chunk["sha256"]:
        raise ValueError(f"Cached chunk {chunk['id']} failed source verification.")
    return {
        "document": doc,
        "span": span(start, text[start:end]),
        "fragments": [
            {"clause": name, "start": left, "end": right}
            for name, clause in clauses.get(tuple(doc.values()), [])
            if (left := max(clause.start, start)) < (right := min(clause.end, end))
        ],
    }


def incomplete_clauses(dataset, manifest, query, available):
    required = {
        cid
        for group in query.groups.values()
        if group.role == "required"
        for alt in group.alternatives
        for cid in alt.content | alt.conditions
    }
    coverage = {cid: [] for cid in required}
    for key in available:
        for fragment in manifest.chunks[key].fragments:
            if fragment.clause in required:
                add_interval(coverage[fragment.clause], fragment.start, fragment.end)
    units = dataset.clause_units()
    return sorted(
        cid
        for cid, intervals in coverage.items()
        if intervals != [(units[cid].clauses[cid].start, units[cid].clauses[cid].end)]
    )


def compile_split(scratch, name, work, chunks, read):
    split = "dev" if name == "dev" else "test"
    source = scratch / f"work_{name}_v3"
    artifacts = {
        name: source / name for name in ("specs.json", "pool_req.json", "pool.json")
    }
    drafts = {q["id"]: q for q in read_json(artifacts["specs.json"])}
    raw = read_json(artifacts["pool.json"])
    if raw["request"] != read_json(artifacts["pool_req.json"]) or raw["request"][
        "questions"
    ] != {key: q["question"] for key, q in drafts.items()}:
        raise ValueError("Recovered pool does not match the original draft questions.")
    annotation_file = ROOT / f"{name}-annotation.yaml"
    reviews = yaml.safe_load(annotation_file.read_bytes())
    evidence, queries = {}, {}
    blinds = {qid: blind_ids(qid, raw["rankings"][qid]) for qid in reviews}
    for qid, spec in reviews.items():
        queries[qid] = compile_query(
            qid, drafts[qid], spec, blinds[qid], chunks, read, split, evidence
        )
    dataset = Dataset.model_validate(
        {"sources": SOURCES, "evidence": evidence, "queries": queries}
    )
    clauses = {}
    for cid, unit in dataset.clause_units().items():
        doc = unit.document
        clauses.setdefault((doc.source, doc.revision, doc.path), []).append(
            (cid, unit.clauses[cid])
        )
    witness_file = ROOT / f"{name}-source-witnesses.json"
    witnesses = read_json(witness_file)
    mapped = {
        key: chunk_mapping(chunks[key], clauses, read)
        for key in sorted({cid for blind in blinds.values() for cid in blind})
    }
    for key, witness in witnesses.items():
        if witness["id"] != key or key in mapped:
            raise ValueError("Source witnesses must have unique, off-pool identities.")
        text = read(witness["source"], witness["revision"], witness["path"])
        mapped[key] = chunk_mapping(
            {**witness, "text": text[witness["start"] : witness["end"]]}, clauses, read
        )
        if not mapped[key]["fragments"]:
            raise ValueError(
                f"Off-pool witness {key} does not carry a reviewed clause."
            )
    manifest = ChunkManifest.model_validate({"chunks": mapped})
    votes = []
    for qid, spec in reviews.items():
        by_rank = {}
        for reason, indices in spec.get("irrelevant", {}).items():
            for index in indices:
                if index in by_rank:
                    raise ValueError(f"Duplicate blind judgment: {qid}/{index}")
                by_rank[index] = ("irrelevant", reason)
        for index in spec.get("relevant", []):
            if index in by_rank:
                raise ValueError(f"Duplicate blind judgment: {qid}/{index}")
            positive = group_clauses(dataset.queries[qid])
            matches = [
                fragment.clause
                for fragment in manifest.chunks[blinds[qid][index - 1]].fragments
                if fragment.clause in positive
            ]
            if not matches:
                raise ValueError(
                    f"Reviewed positive {qid}/{index} has no anchored clause."
                )
            by_rank[index] = (
                "relevant",
                "Supports verified clause(s): " + ", ".join(sorted(matches)),
            )
        expected = set(range(1, len(blinds[qid]) + 1))
        if by_rank.keys() != expected:
            raise ValueError(
                f"Blind judgments missing for {qid}: {sorted(expected - by_rank.keys())}; extra {sorted(by_rank.keys() - expected)}"
            )
        for i, key in enumerate(blinds[qid], 1):
            label, reason = by_rank[i]
            votes.append(
                {
                    "query": qid,
                    "chunk": key,
                    "reviewer": REVIEWER,
                    "label": label,
                    "reason": reason,
                }
            )
    parent_request = raw["request"]
    raw["request"] = {
        **parent_request,
        "questions": {qid: parent_request["questions"][qid] for qid in queries},
    }
    raw["rankings"] = {qid: raw["rankings"][qid] for qid in queries}
    raw["provenance"].update(
        imported_from="Antigravity V3",
        original_request_sha256=raw["provenance"].pop("request_sha256"),
        subset_request_sha256=content_fingerprint(raw["request"]),
        original_pool_sha256=sha256(artifacts["pool.json"].read_bytes()).hexdigest(),
    )
    pool = Pool.model_validate(raw)
    work.mkdir()
    names = {
        "dataset": "dataset.json",
        "mappings": "mappings.json",
        "pool": "pool.json",
        "judgments": "reviews.json",
        "config": "config.json",
    }
    write_json(work / names["dataset"], canonical_model(dataset))
    write_json(work / names["mappings"], canonical_model(manifest))
    write_json(work / names["pool"], canonical_model(pool))
    write_json(work / names["judgments"], votes)
    write_json(
        work / names["config"],
        {
            "split": split,
            "collection_sha256": pool.request.collection_sha256,
            "plan": {
                "search_mode": "similarity",
                "top_k": 5,
                "doc_subset": ["asvs", "cheatsheets"],
            },
            "cutoffs": [5],
            "seed": 20261202,
            "repeats": 1,
        },
    )
    recipe = work / "recipe.json"
    write_json(recipe, names)
    bundle, outputs = prepare(recipe, split, pinned_reader(CORPUS_ROOT))
    comments = outputs["manifest.json"]["annotations"]
    if (
        comments["unjudged"]
        or comments["needs_mapping_review"]
        or comments["disagreements"]
    ):
        raise ValueError(f"Unresolved candidate annotations in {name}: {comments}")
    per_query = {}
    for qid, entries in outputs["judgments.json"]["queries"].items():
        query = bundle[0].queries[qid]
        positives = {
            cid for cid, entry in entries.items() if entry["judgment"] == "relevant"
        }
        missed = incomplete_clauses(*bundle, query, positives)
        if missing := incomplete_clauses(*bundle, query, positives | witnesses.keys()):
            raise ValueError(
                f"Required indexed evidence has not been demonstrated for {qid}: {missing}"
            )
        per_query[qid] = {
            "candidate_pairs": len(entries),
            "relevant": sum(x["judgment"] == "relevant" for x in entries.values()),
            "required_clauses_incomplete_in_pool": missed,
        }
    outputs["verification.json"] = {
        "status": "model-annotated, provisionally validated",
        "annotation_provenance": {
            "draft": "Antigravity V3 model-generated questions",
            "reviewer": REVIEWER,
            "blind_protocol": "Candidate text and source in deterministic hash order. Method, score, and rank withheld during labeling.",
            "human_review": False,
            "source_artifact_sha256": {
                key: sha256(path.read_bytes()).hexdigest()
                for key, path in artifacts.items()
            },
            "annotation_sha256": sha256(annotation_file.read_bytes()).hexdigest(),
            "off_pool_witness_sha256": sha256(witness_file.read_bytes()).hexdigest(),
        },
        "included_questions": sorted(queries),
        "remaining_draft_ids": sorted(drafts.keys() - queries.keys()),
        "condition_obligations": sum(
            len(q.required_conditions) for q in bundle[0].queries.values()
        ),
        "off_pool_source_witnesses": len(witnesses),
        "coverage": comments,
        "by_query": per_query,
        "intent_counts": dict(
            Counter(q.attributes["intent"] for q in bundle[0].queries.values())
        ),
    }
    outputs["manifest.json"]["artifacts_sha256"]["verification.json"] = (
        content_fingerprint(outputs["verification.json"])
    )
    return bundle, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.work.exists() or args.output.exists():
        parser.error("Use fresh paths for work and packaged output.")
    chunks = read_json(args.scratch / "pooled_chunks_v3.json")
    read = cache_source(CORPUS_ROOT)
    args.work.mkdir(parents=True)
    dev, dev_outputs = compile_split(
        args.scratch, "dev", args.work / "dev", chunks, read
    )
    holdout, holdout_outputs = compile_split(
        args.scratch, "holdout", args.work / "holdout", chunks, read
    )
    if conflicts := split_conflicts(dev, holdout, pinned_reader(CORPUS_ROOT)):
        sys.exit(json.dumps(conflicts, indent=2))
    args.output.mkdir(parents=True)
    for name, outputs in (("dev", dev_outputs), ("holdout", holdout_outputs)):
        directory = args.output / name
        directory.mkdir()
        for filename, value in outputs.items():
            write_json(directory / filename, value)
        print(name, outputs["manifest.json"]["annotations"])


if __name__ == "__main__":
    main()
