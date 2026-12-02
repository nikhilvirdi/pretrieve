import hashlib
import itertools
import json
import os
import sys
import time
import types
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.getcwd())
import httpx
import torch
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from redis import Redis

from app.config import Settings
from app.ingestion.ingest import COLLECTION, load_embeddings
from app.models.plan import Plan, QueryType, SearchMode

stage, location = sys.argv[1:3]
output = Path(sys.argv[3]) if location == "host" else None
config = globals().get("INPUT")
if config is None:
    config = json.loads((output / "input.json").read_text(encoding="utf-8"))
host = "127.0.0.1" if location == "host" else "qdrant"
client = QdrantClient(
    url=f"http://{host}:6333",
    limits=httpx.Limits(max_connections=10, max_keepalive_connections=10),
    check_compatibility=False,
)
T = time.perf_counter
torch.set_num_threads(4)
torch.set_num_interop_threads(4)


def hash_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def collection_state():
    points = []
    offset = None
    while True:
        page, offset = client.scroll(
            COLLECTION, limit=512, offset=offset, with_payload=True, with_vectors=True
        )
        points.extend((str(p.id), p.payload, p.vector) for p in page)
        if offset is None:
            break
    points.sort()
    info = client.get_collection(COLLECTION)
    return {
        "count": len(points),
        "ids": hashlib.sha256("\n".join(p[0] for p in points).encode()).hexdigest(),
        "payloads": hash_json([(i, p) for i, p, _ in points]),
        "vectors": hash_json([(i, v) for i, _, v in points]),
        "config": hash_json(info.config.model_dump(mode="json")),
        "payload_schema": hash_json(
            {k: v.model_dump(mode="json") for k, v in info.payload_schema.items()}
        ),
        "version": client.info().version,
    }


def cache_state():
    c = Redis.from_url(str(Settings().redis_url), socket_timeout=4)
    keys = sorted(k for k in c.scan_iter() if b"plan" in k and not k.endswith(b":lock"))
    with c.pipeline(transaction=False) as p:
        for k in keys:
            p.dump(k)
            p.pexpiretime(k)
        vals = p.execute()
    c.close()
    return {
        "keys": len(keys),
        "sha": hash_json(
            [
                (k.hex(), vals[2 * i].hex() if vals[2 * i] else None, vals[2 * i + 1])
                for i, k in enumerate(keys)
            ]
        ),
    }


def state():
    return {"qdrant": collection_state(), "redis": cache_state()}


def log(kind, data):
    print(json.dumps({"kind": kind, "data": data}, ensure_ascii=True), flush=True)


def save(name, data):
    if output:
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=True)


base = load_embeddings(32)
questions = config["questions"]
vectors = config.get("vectors")
if vectors is None:
    vectors = {q["question"]: base.embed_query(q["question"]) for q in questions}
    config["vectors"] = vectors
    save("input-with-vectors.json", config)
base.embed_documents(["dummy_text"])
for q in questions[:3]:
    base.embed_query(q["question"])


class TimedEmbeddings(Embeddings):
    special_tokens = base.special_tokens
    max_sequence_length = base.max_sequence_length
    token_count = staticmethod(base.token_count)
    freeze = True

    def embed_query(self, text):
        if not self.freeze:
            start = T()
            live = base.embed_query(text)
            self.times.append((T() - start) * 1000)
            assert (
                max(abs(a - b) for a, b in zip(live, vectors[text], strict=True))
                < 0.00001
            )
        return vectors[text]

    def embed_documents(self, texts):
        if not self.freeze:
            return base.embed_documents(texts)
        return [vectors[questions[0]["question"]] for _ in texts]


emb = TimedEmbeddings()


def module(src):
    m = types.ModuleType("retriever_probe")
    exec(compile(src, "retriever_probe", "exec"), m.__dict__)
    return m


before = module(config["before"])
after = module(config["after"]) if "after" in config else None


def setup(m, h):
    m.Settings = lambda: Settings(_env_file=None, qdrant_url=f"http://{h}:6333")
    m.load_embeddings = lambda batch: emb
    return m._resources()


def plan(mode, scope, k):
    return Plan(
        query_type=QueryType.POLICY,
        doc_subset=scope,
        top_k=k,
        search_mode=mode,
        created_at=datetime(2026, 11, 30, tzinfo=UTC),
    )


def parity(m):
    setup(m, host)
    rows = {}
    for q, mode, scope, k in itertools.product(
        questions,
        SearchMode.__members__.values(),
        (["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"]),
        (3, 5, 8),
    ):
        if mode == SearchMode.HYBRID:
            continue
        docs = m.execute_plan(plan(mode, scope, k), q["question"])
        rows["/".join([q["id"], mode.value, ",".join(scope), str(k)])] = [
            [d.metadata["chunk_id"], d.id, d.page_content, d.metadata] for d in docs
        ]
    m._resources.cache_clear()
    result = {
        "ranks": {k: [d[0] for d in ds] for k, ds in rows.items()},
        "docs": hash_json(rows),
    }
    return result


if stage == "baseline":
    log("snapshot", ss := state())
    save("state-before.json", ss)
    p = parity(before)
    save("ranks-before.json", p)
    log(
        "baseline",
        {"cases": len(p["ranks"]), "docs": p["docs"], "vector_sha": hash_json(vectors)},
    )
    sys.exit()
if stage == "docker-parity":
    p = parity(after)
    assert (
        p["docs"] == config["baseline_docs"]
        and hash_json(p["ranks"]) == config["baseline_ranks"]
    )
    log(
        "docker_parity",
        {
            "cases": len(p["ranks"]),
            "docs": p["docs"],
            "rank_sha": hash_json(p["ranks"]),
        },
    )
    sys.exit()
if stage == "parity":
    p = parity(after)
    ref = json.loads((output / "ranks-before.json").read_text(encoding="utf-8"))
    diffs = [k for k, v in ref["ranks"].items() if p["ranks"].get(k) != v]
    assert not diffs and ref["docs"] == p["docs"], (diffs, ref["docs"], p["docs"])
    log(
        "parity",
        {"cases": len(p["ranks"]), "docs": p["docs"], "vector_sha": hash_json(vectors)},
    )
    save("ranks-after.json", p)
    sys.exit()
if stage == "state":
    log("snapshot", ss := state())
    save("state-after.json", ss)
    assert ss == json.loads((output / "state-before.json").read_text(encoding="utf-8"))
    sys.exit()
# Two exact source snapshots, loaded in isolated modules. Both run on the same
# service and process, alternating order for each query and repetition.
assert stage == "timing"
log("collection", collection_state())
emb.freeze = False
emb.times = []
pre_host = "localhost" if location == "host" else host
setup(before, pre_host)
setup(after, host)
panel = [
    next(q for q in questions if q["id"] == qid)
    for qid in ("policy-01", "howto-01", "comparison-05", "definition-01")
]
scopes = [["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"], ["asvs", "cheatsheets"]]
depths = [4, 6, 7, 5]
modes = [SearchMode.SIMILARITY, SearchMode.MMR]
for m in (before, after):
    for mode in modes:
        m.execute_plan(plan(mode, scopes[0], depths[0]), panel[0]["question"])
events = []
orig = httpx.Client.send


def send(self, request, *a, **kw):
    if request.url.port != 6333:
        return orig(self, request, *a, **kw)
    d = {"connect": [], "verb": request.method}

    def trace(name, info):
        if name == "connection.connect_tcp.started":
            d["start"] = T()
        if name == "connection.connect_tcp.complete":
            d["connect"].append(round((T() - d.pop("start")) * 1000, 3))

    request.extensions["trace"] = trace
    start = T()
    res = orig(self, request, *a, **kw)
    d["ms"] = (T() - start) * 1000
    d["bytes"] = res.num_bytes_downloaded
    events.append(d)
    return res


rows = []
rep_count = 6
with patch.object(httpx.Client, "send", send):
    for rep in range(rep_count):
        order = list(range(4))
        if rep % 2:
            order.reverse()
        i = rep // 2
        for idx in order[i:] + order[:i]:
            q = panel[idx]
            mode_order = modes if (idx + rep) % 2 == 0 else modes[::-1]
            for mode in mode_order:
                p = plan(mode, scopes[idx], depths[idx])
                pair = [("before", before), ("after", after)]
                if (rep + idx + (mode == SearchMode.MMR)) % 2:
                    pair.reverse()
                ranks = {}
                for label, m in pair:
                    events.clear()
                    emb.times.clear()
                    start = T()
                    ds = m.execute_plan(p, q["question"])
                    elapsed = (T() - start) * 1000
                    ranks[label] = [doc.metadata["chunk_id"] for doc in ds]
                    rows.append(
                        {
                            "variant": label,
                            "mode": mode.value,
                            "id": q["id"],
                            "rep": rep,
                            "ms": elapsed,
                            "embedding_ms": sum(emb.times),
                            "http": events.copy(),
                        }
                    )
                assert ranks["after"] == ranks["before"], (q["id"], mode, ranks)
    # Scope and k remain fixed for idle probes. Warm the after socket explicitly.
    idle = []
    for wait in (0.1, 5.5, 0.1, 5.5):
        p = plan(SearchMode.MMR, scopes[0], 4)
        known = after.execute_plan(p, panel[0]["question"])
        time.sleep(wait)
        events.clear()
        start = T()
        ds = after.execute_plan(p, panel[0]["question"])
        elapsed = (T() - start) * 1000
        assert [d.metadata["chunk_id"] for d in ds] == [
            d.metadata["chunk_id"] for d in known
        ]
        idle.append({"seconds": wait, "ms": elapsed, "http": events.copy()})
log(
    "timing",
    {
        "location": location,
        "rows": rows,
        "idle": idle,
        "vector_sha": hash_json(vectors),
    },
)
