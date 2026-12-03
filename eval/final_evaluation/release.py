"""Release and verify the holdout after the protocol and preflight are durable."""

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.corpus import CORPUS_ROOT
from eval.dataset_tools import split_conflicts, validate_equivalence
from eval.evidence_mapping import pinned_reader, verify_mapping
from eval.evidence_schema import ChunkManifest, Dataset
from eval.final_evaluation.protocol import ANSWER_PER_INTENT, ARMS, OUTPUT, SEED, load
from eval.run_evidence import (
    RunConfig,
    content_fingerprint,
    load_input,
    verify_dataset_manifest,
)
from eval.static_retrieval.common import ROOT, checkpoint, development, read_checkpoint

HOLDOUT = ROOT / "datasets/frozen/v1/packages/holdout"
RELEASE = OUTPUT / "c-holdout-release.json"


@dataclass(frozen=True)
class Holdout:
    dataset: Dataset
    mappings: ChunkManifest
    judgments: dict
    provenance: dict


def package(key: str, path: Path = HOLDOUT) -> Holdout:
    if read_checkpoint(OUTPUT / "b-preflight.json")["protocol_sha256"] != key:
        raise ValueError("Holdout release requires the completed matching preflight.")
    names = ("config", "dataset", "judgments", "mappings", "pool", "verification")
    inputs = {name: load_input(path / f"{name}.json") for name in names}
    values = {name: value for name, (value, _) in inputs.items()}
    config = RunConfig.model_validate(values["config"])
    manifest_sha = verify_dataset_manifest(
        path / "manifest.json",
        {f"{name}.json": item for name, item in values.items()},
        config,
    )
    dataset = Dataset.model_validate(values["dataset"])
    mappings = ChunkManifest.model_validate(values["mappings"])
    if (
        config.split != "test"
        or len(dataset.queries) != 60
        or {q.split for q in dataset.queries.values()} != {"test"}
    ):
        raise ValueError("Expected the frozen 60-question holdout.")
    return Holdout(
        dataset,
        mappings,
        values["judgments"],
        {
            "manifest_sha256": manifest_sha,
            "file_sha256": {name: digest for name, (_, digest) in inputs.items()},
            "normalized_judgments_sha256": content_fingerprint(values["judgments"]),
            "collection_sha256": config.collection_sha256,
        },
    )


def schedule(dataset: Dataset):
    buckets = defaultdict(list)
    for qid, query in sorted(dataset.queries.items()):
        buckets[str(query.attributes["intent"])].append(qid)
    rng = random.Random(SEED + 1)
    chosen = {
        intent: sorted(rng.sample(ids, ANSWER_PER_INTENT))
        for intent, ids in sorted(buckets.items())
    }
    queries = sorted(dataset.queries)
    random.Random(SEED).shuffle(queries)
    return chosen, {
        qid: list(ARMS[index % 4 :] + ARMS[: index % 4])
        for index, qid in enumerate(queries)
    }


def release() -> None:
    values, key = load()
    holds = package(key)
    dev = development()
    reader = pinned_reader(CORPUS_ROOT)
    verify_mapping(holds.dataset, holds.mappings, reader)
    validate_equivalence(holds.dataset)
    conflicts = split_conflicts(
        (dev.dataset, dev.mappings), (holds.dataset, holds.mappings), reader
    )
    if conflicts:
        raise ValueError(
            f"Holdout and development have {len(conflicts)} split conflicts."
        )
    if (
        holds.dataset.sources != values["development"]["corpus_revisions"]
        or holds.provenance["collection_sha256"]
        != values["preflight_production_snapshot"]["qdrant"]["sha256"]
        or set(holds.judgments["queries"]) != holds.dataset.queries.keys()
    ):
        raise ValueError(
            "The holdout provenance differs from the frozen corpus or question inventory."
        )
    subset, order = schedule(holds.dataset)
    checkpoint(
        RELEASE,
        {
            "protocol_sha256": key,
            "holdout": holds.provenance,
            "question_count": len(order),
            "release_loader_correction": "The initial integrity check expected the directory name holdout as the split label. The package encodes test. Corrected the loader before sampling or executing any outcomes; protocol and data unchanged.",
            "split_conflicts": len(conflicts),
            "generation_subset_by_intent": subset,
            "ordered_questions": list(order),
            "arm_order": order,
            "judgment_provenance": "Frozen anchored annotations include model-generated or model-assisted labels and inherited annotations; independent human review not recorded. Comparative inferences are conditional on the frozen scope.",
        },
    )


if __name__ == "__main__":
    release()
