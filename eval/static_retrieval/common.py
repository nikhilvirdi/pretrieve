"""Shared provenance and checkpoint helpers for the frozen development study."""

import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from httpx import Limits
from qdrant_client import QdrantClient
from redis import Redis

from app.config import Settings
from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import (
    RunConfig,
    collection_snapshot,
    content_fingerprint,
    json_bytes,
    load_input,
    verify_dataset_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "datasets/frozen/v1/packages/dev"
RESULTS = ROOT / "results/static-retrieval"
SEED = 20261203


@dataclass(frozen=True)
class Development:
    dataset: Dataset
    mappings: ChunkManifest
    judgments: dict
    provenance: dict


def development() -> Development:
    names = ("config", "dataset", "judgments", "mappings", "pool")
    inputs = {name: load_input(DEV / f"{name}.json") for name in names}
    data = {name: value for name, (value, _) in inputs.items()}
    config = RunConfig.model_validate(data["config"])
    manifest_hash = verify_dataset_manifest(
        DEV / "manifest.json",
        {f"{key}.json": value for key, value in data.items()},
        config,
    )
    dataset = Dataset.model_validate(data["dataset"])
    if (
        config.split != "dev"
        or len(dataset.queries) != 50
        or any(query.split != "dev" for query in dataset.queries.values())
    ):
        raise ValueError("Expected exactly 50 frozen development questions.")
    return Development(
        dataset,
        ChunkManifest.model_validate(data["mappings"]),
        data["judgments"]["queries"],
        {
            "development_manifest_sha256": manifest_hash,
            "frozen_inputs_sha256": {
                name: digest for name, (_, digest) in inputs.items()
            },
            "corpus_revisions": dataset.sources,
            "collection_sha256": config.collection_sha256,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
        },
    )


def read_checkpoint(path: Path):
    return (
        json.loads(gzip.decompress(path.read_bytes()))
        if path.suffix == ".gz"
        else load_input(path)[0]
    )


def checkpoint(path: Path, value: object) -> None:
    """Publish a complete checkpoint atomically; reject replacement with other data."""
    data = json_bytes(value) + b"\n"
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(
                f"Checkpoint differs: {path.name}. Use a fresh run directory."
            )
        return
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        if os.name == "nt":
            # Windows rename fails if the destination already exists.
            temporary.rename(path)
        else:
            os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Concurrent checkpoint differs: {path.name}.") from None
    finally:
        temporary.unlink(missing_ok=True)


def replay_checkpoint(path: Path, key: str):
    record = read_checkpoint(path)
    if record["manifest_sha256"] != key:
        raise ValueError(f"Checkpoint provenance differs: {path.name}.")
    return record


def client() -> QdrantClient:
    settings = Settings()
    if settings.qdrant_url.host not in ("localhost", "127.0.0.1", "[::1]"):
        raise ValueError("The study requires a local Qdrant service.")
    return QdrantClient(
        url=str(settings.qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )


def production_state(qdrant: QdrantClient) -> dict:
    settings = Settings()
    if settings.redis_url.host not in ("localhost", "127.0.0.1", "[::1]"):
        raise ValueError("The state check requires a local Redis service.")
    with Redis.from_url(str(settings.redis_url), socket_timeout=4) as redis:
        keys = sorted(
            key
            for key in set(redis.scan_iter(match="*plan*"))
            if not key.endswith(b":lock")
        )
        with redis.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.dump(key)
                pipe.pexpiretime(key)
            values = pipe.execute()
    plans = [
        (key.hex(), value.hex() if value is not None else None, expires)
        for key, value, expires in zip(keys, values[::2], values[1::2], strict=True)
    ]
    return {
        "qdrant": collection_snapshot(qdrant, COLLECTION),
        "redis": {"count": len(keys), "sha256": content_fingerprint(plans)},
    }


def offline() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
