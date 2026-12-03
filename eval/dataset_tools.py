"""Verify and package separate development and holdout evidence datasets."""

import argparse
import json
import re
from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import StrictBool

from eval.candidate_pool import Pool, settings, words
from eval.evidence_mapping import canonical_source, pinned_reader, verify_mapping
from eval.evidence_schema import (
    ChunkManifest,
    Dataset,
    DocumentRef,
    Identifier,
    NonBlank,
    Spec,
)
from eval.run_evidence import (
    SCORING_VERSION,
    RunConfig,
    content_fingerprint,
    json_bytes,
    load_input,
    retrieval_settings,
)

NEAR_DUPLICATE_JACCARD = 0.8
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")


class Inputs(Spec):
    dataset: Path
    mappings: Path
    pool: Path
    judgments: Path
    config: Path


class Judgment(Spec):
    query: Identifier
    chunk: Identifier
    reviewer: Identifier
    label: Literal["relevant", "irrelevant", "unjudged"]
    reason: NonBlank
    adjudication: StrictBool = False


def _canonical(value):
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return value


def canonical_model(model: Spec) -> dict:
    return _canonical(model.model_dump(mode="python"))


def sections(text):
    """Return heading start offsets and paths, skipping fenced Markdown examples."""
    stack = []
    result = [(0, ())]
    offset = 0
    fence = ""
    for line in text.splitlines(keepends=True):
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif marker:
            fence = marker[1]
        elif (heading := HEADING.match(line)) is not None:
            level = len(heading[1])
            stack = [(parent, title) for parent, title in stack if parent < level]
            stack.append((level, " ".join(words(heading[2]))))
            result.append((offset, tuple(title for _, title in stack)))
        offset += len(line)
    return result


def group_clauses(query):
    return {
        clause
        for group in query.groups.values()
        for alternative in group.alternatives
        for clause in alternative.content | alternative.conditions
    }


def validate_equivalence(dataset):
    units = dataset.clause_units()
    for qid, query in dataset.queries.items():
        owners = {}
        for gid, group in query.groups.items():
            for choice in group.alternatives:
                for cid in choice.content:
                    anchor_hash = units[cid].clauses[cid].sha256
                    if owners.setdefault(anchor_hash, gid) != gid:
                        raise ValueError(
                            f"{qid} repeats identical content in different evidence groups."
                        )


def split_conflicts(dev, holdout, read_source):
    @cache
    def section_ranges(source, revision, path):
        text = canonical_source(
            read_source(DocumentRef(source=source, revision=revision, path=path))
        )
        headings = sections(text)
        return [
            (start, end, title)
            for (start, title), (end, _) in zip(
                headings, headings[1:] + [(len(text), ())], strict=True
            )
        ]

    def coverage(dataset, _manifest):
        units = dataset.clause_units()
        result = {}
        for qid, query in dataset.queries.items():
            declared = query.attributes.get("topic")
            topics = [declared] if isinstance(declared, str) else declared
            if (
                not isinstance(topics, list)
                or not topics
                or any(not isinstance(t, str) or not words(t) for t in topics)
            ):
                raise ValueError(
                    f"{qid} needs a topic string or nonempty list of topic strings."
                )
            # Isolation concerns evidence used to answer a query. Shared negative
            # retrieval candidates are expected when both splits use one index.
            claims = group_clauses(query)
            anchors = [(units[cid].document, units[cid].clauses[cid]) for cid in claims]
            covered = set()
            intervals = defaultdict(list)
            for doc, span in anchors:
                key = doc.source, doc.path
                covered.update(
                    (*key, title)
                    for start, end, title in section_ranges(
                        doc.source, doc.revision, doc.path
                    )
                    if span.start < end and start < span.end
                )
                intervals[key].append((span.start, span.end))
            result[qid] = {
                "topics": {" ".join(words(t)) for t in topics},
                "family": query.family.casefold(),
                "sections": covered,
                "hashes": {span.sha256 for _, span in anchors},
                "intervals": intervals,
                "requirement_ids": {
                    units[c].asvs.identifier for c in claims if units[c].asvs
                },
                "word_set": set(words(query.question)),
                "text": " ".join(query.question.casefold().split()),
            }
        return result

    conflicts = []
    for left, a in coverage(*dev).items():
        for right, b in coverage(*holdout).items():
            similarity = len(a["word_set"] & b["word_set"]) / max(
                1, len(a["word_set"] | b["word_set"])
            )
            overlap = any(
                x < v and u < y
                for key in a["intervals"].keys() & b["intervals"].keys()
                for x, y in a["intervals"][key]
                for u, v in b["intervals"][key]
            )
            reasons = [
                reason
                for reason, match in {
                    "query_id": left == right,
                    "family": a["family"] == b["family"],
                    "topic": a["topics"] & b["topics"],
                    "source_section": a["sections"] & b["sections"],
                    "evidence": overlap
                    or a["hashes"] & b["hashes"]
                    or a["requirement_ids"] & b["requirement_ids"],
                    "near_duplicate": a["text"] == b["text"]
                    or similarity >= NEAR_DUPLICATE_JACCARD,
                }.items()
                if match
            ]
            if reasons:
                conflicts.append(
                    {
                        "development": left,
                        "holdout": right,
                        "reasons": reasons,
                        "word_jaccard": similarity,
                    }
                )
    return conflicts


def import_judgments(
    dataset: Dataset, manifest: ChunkManifest, pool: Pool, records: list[Judgment]
):
    questions = {qid: query.question for qid, query in dataset.queries.items()}
    if pool.request.questions != questions or any(
        query.split != pool.request.split for query in dataset.queries.values()
    ):
        raise ValueError("Pool request does not match dataset questions and split.")
    ledger = {}
    for qid, methods in pool.rankings.items():
        for method, ranking in methods.items():
            for rank, candidate in enumerate(ranking, 1):
                key = qid, candidate.id
                doc = candidate.document
                if dataset.sources.get(doc.source) != doc.revision:
                    raise ValueError("Candidate revision differs from its dataset pin.")
                mapped = manifest.chunks.get(candidate.id)
                if mapped and (
                    mapped.document != doc
                    or mapped.span.sha256 != candidate.content_sha256
                ):
                    raise ValueError(
                        "Candidate identity disagrees with its verified chunk mapping."
                    )
                entry = ledger.setdefault(key, {"ranks": {}, "reviews": []})
                entry["ranks"][method] = rank
    seen = set()
    for vote in records:
        key = vote.query, vote.chunk
        if key not in ledger:
            raise ValueError("Judgment refers to a candidate outside the pool.")
        if (*key, vote.reviewer) in seen:
            raise ValueError("A reviewer has multiple labels for one candidate.")
        seen.add((*key, vote.reviewer))
        ledger[key]["reviews"].append(vote)

    disputes = []
    pairwise = defaultdict(lambda: {"compared": 0, "agreed": 0})
    for (qid, cid), entry in sorted(ledger.items()):
        votes = sorted(entry["reviews"], key=lambda vote: vote.reviewer)
        determinate = [
            vote for vote in votes if not vote.adjudication and vote.label != "unjudged"
        ]
        decisions = [vote for vote in votes if vote.adjudication]
        if len(decisions) > 1:
            raise ValueError("Multiple adjudications for one candidate.")
        for a, b in combinations(determinate, 2):
            pair_entry = pairwise[(a.reviewer, b.reviewer)]
            pair_entry["compared"] += 1
            pair_entry["agreed"] += a.label == b.label
        labels = {vote.label for vote in determinate}
        judgment = (
            decisions[0].label
            if decisions
            else (next(iter(labels)) if len(labels) == 1 else "unjudged")
        )
        if len(labels) > 1:
            disputes.append(
                {"query": qid, "chunk": cid, "resolved": judgment != "unjudged"}
            )
        query = dataset.queries[qid]
        mapped = manifest.chunks.get(cid)
        positive = mapped is not None and any(
            f.clause in group_clauses(query) for f in mapped.fragments
        )
        explicitly_negative = cid in query.irrelevant_chunks
        if judgment == "irrelevant" and mapped is not None and not positive:
            query.irrelevant_chunks.add(cid)
            explicitly_negative = True
        needs_mapping_review = (
            judgment == "relevant"
            and not positive
            or judgment == "irrelevant"
            and not explicitly_negative
            or judgment == "unjudged"
            and bool(votes)
            and (positive or explicitly_negative)
        )
        entry.update(
            judgment=judgment,
            needs_mapping_review=needs_mapping_review,
            reviews=[vote.model_dump(mode="json") for vote in votes],
        )
    return {
        "queries": {
            qid: {
                cid: entry
                for (owner, cid), entry in sorted(ledger.items())
                if owner == qid
            }
            for qid in sorted(questions)
        },
        "disagreements": disputes,
        "pairwise": [
            {"reviewers": list(pair), **counts}
            for pair, counts in sorted(pairwise.items())
        ],
    }


def prepare(recipe, split, read_source):
    spec = Inputs.model_validate(load_input(recipe)[0])

    def read(path):
        return load_input(recipe.parent / path)

    dataset_raw, dataset_hash = read(spec.dataset)
    dataset = Dataset.model_validate(dataset_raw)
    if any(query.split != split for query in dataset.queries.values()):
        raise ValueError(f"Expected only the {split} split in {recipe.name}.")
    if any(query.required_conditions is None for query in dataset.queries.values()):
        raise ValueError(
            "Declare reviewed required conditions for every query. Use an empty object when none apply."
        )
    if any(
        group.authority_sources is None
        for query in dataset.queries.values()
        for group in query.groups.values()
        if group.role == "required"
    ):
        raise ValueError(
            "Declare allowed source authorities for every required evidence group."
        )
    mappings_raw, mappings_hash = read(spec.mappings)
    mappings = ChunkManifest.model_validate(mappings_raw)
    verify_mapping(dataset, mappings, read_source)
    validate_equivalence(dataset)
    pool_raw, pool_hash = read(spec.pool)
    pool = Pool.model_validate(pool_raw)
    if (
        pool.provenance.get("snapshot", {}).get("sha256")
        != pool.request.collection_sha256
        or pool.provenance.get("retrieval_settings") != settings()
    ):
        raise ValueError(
            "Pool provenance differs from its snapshot or retrieval settings."
        )
    votes, vote_hash = read(spec.judgments)
    if not isinstance(votes, list):
        raise ValueError("The judgment file must contain a list of reviews.")
    config_raw, config_hash = read(spec.config)
    config = RunConfig.model_validate(config_raw)
    if (
        config.split != split
        or config.collection_sha256 != pool.request.collection_sha256
    ):
        raise ValueError(
            "Evaluation configuration must use the pool split and snapshot."
        )
    ledger = import_judgments(
        dataset, mappings, pool, [Judgment.model_validate(v) for v in votes]
    )
    verify_mapping(dataset, mappings, read_source)
    outputs = {
        "dataset.json": canonical_model(dataset),
        "mappings.json": canonical_model(mappings),
        "config.json": canonical_model(config),
        "pool.json": canonical_model(pool),
        "judgments.json": ledger,
    }
    # Mode values subclass str in the production schema and are JSON serializable.
    provenance = {
        "version": 1,
        "scoring_version": SCORING_VERSION,
        "split": split,
        "source_revisions": dataset.sources,
        "inputs_sha256": {
            "dataset": dataset_hash,
            "mappings": mappings_hash,
            "pool": pool_hash,
            "judgments": vote_hash,
            "config": config_hash,
        },
        "artifacts_sha256": {
            name: content_fingerprint(data) for name, data in outputs.items()
        },
        "fingerprint_encoding": "UTF-8 compact sorted-key JSON",
        "collection_sha256": config.collection_sha256,
        "retrieval_settings": retrieval_settings(config.execution_plan()),
        "split_isolation": {"near_duplicate_word_jaccard": NEAR_DUPLICATE_JACCARD},
        "construction_code_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
            if path.stem
            in {
                "dataset_tools",
                "candidate_pool",
                "evidence_schema",
                "evidence_mapping",
                "evidence_metrics",
                "run_evidence",
            }
        },
    }
    entries = [
        entry
        for candidates in ledger["queries"].values()
        for entry in candidates.values()
    ]
    provenance["annotations"] = {
        "relevant": sum(entry["judgment"] == "relevant" for entry in entries),
        "irrelevant": sum(entry["judgment"] == "irrelevant" for entry in entries),
        "unjudged": sum(entry["judgment"] == "unjudged" for entry in entries),
        "needs_mapping_review": sum(entry["needs_mapping_review"] for entry in entries),
        "disagreements": len(ledger["disagreements"]),
    }
    return (dataset, mappings), {**outputs, "manifest.json": provenance}


def main():
    from app.ingestion.corpus import CORPUS_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, default=CORPUS_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    read = pinned_reader(args.corpus_root)
    dev, dev_outputs = prepare(args.dev, "dev", read)
    holdout, holdout_outputs = prepare(args.holdout, "test", read)
    if dev[0].sources != holdout[0].sources:
        parser.error("Development and holdout must share corpus pins.")
    if (
        dev_outputs["manifest.json"]["collection_sha256"]
        != holdout_outputs["manifest.json"]["collection_sha256"]
    ):
        parser.error("Development and holdout must share a collection snapshot.")
    if conflicts := split_conflicts(dev, holdout, read):
        parser.error("Split leakage: " + json.dumps(conflicts, sort_keys=True))
    args.output.mkdir()
    for name, outputs in (("dev", dev_outputs), ("holdout", holdout_outputs)):
        directory = args.output / name
        directory.mkdir()
        for filename, data in outputs.items():
            with (directory / filename).open("xb") as stream:
                stream.write(json_bytes(data))


if __name__ == "__main__":
    main()
