import base64
import hashlib
import importlib.metadata
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())

import httpx
import torch
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http import api_client

from app.ingestion.ingest import COLLECTION, SOURCE_FIELD, load_embeddings
from app.models.plan import Plan
from app.retriever import retriever

PROBE = None
HTTP = None
TIMER = time.perf_counter_ns
raw_connect = socket.socket.connect
raw_getaddrinfo = socket.getaddrinfo
raw_parse = api_client.parse_response


def ms(start, end=None):
    return ((TIMER() if end is None else end) - start) / 1e6


def publish(kind, **data):
    print(json.dumps(dict(kind=kind, **data), ensure_ascii=True), flush=True)


def connect(self, address):
    if HTTP is None or not isinstance(address, tuple) or address[1] != 6333:
        return raw_connect(self, address)
    start = TIMER()
    err = None
    try:
        return raw_connect(self, address)
    except OSError as exc:
        err = getattr(exc, "winerror", None) or exc.errno
        raise
    finally:
        HTTP["dial"].append([self.family.name, address[0], err, ms(start)])


def resolve(host, port, *args, **kwargs):
    start = TIMER()
    result = raw_getaddrinfo(host, port, *args, **kwargs)
    if HTTP is not None and port == 6333:
        HTTP["dns_ms"] = ms(start)
        HTTP["dns"] = [(family.name, addr[0]) for family, _, _, _, addr in result]
    return result


def parse(content, model):
    start = TIMER()
    result = raw_parse(content, model)
    if PROBE is not None:
        row = PROBE["http"][-1]
        row["parse_ms"] = ms(start)
        if getattr(result, "time", None) is not None:
            row["server_ms"] = result.time * 1000
    return result


socket.socket.connect = connect
socket.getaddrinfo = resolve
api_client.parse_response = parse


def response_hook(response):
    if HTTP is None:
        return
    HTTP["headers_ms"] = ms(HTTP["start"])
    stream = response.extensions.get("network_stream")
    sock = stream.get_extra_info("socket") if stream else None
    if sock is not None:
        HTTP["local_port"] = sock.getsockname()[1]
        HTTP["peer"] = sock.getpeername()[0]


def measure_http(request, call_next):
    global HTTP
    if PROBE is None:
        return call_next(request)
    row = {
        "verb": request.method,
        "path": request.url.path,
        "dial": [],
        "events_ms": {},
        "start": TIMER(),
    }
    starts = {}

    def trace(name, info):
        stem, _, event = name.rpartition(".")
        if event == "started":
            starts[stem] = TIMER()
        elif stem in starts:
            row["events_ms"][stem] = row["events_ms"].get(stem, 0) + ms(starts[stem])

    request.extensions["trace"] = trace
    HTTP = row
    PROBE["http"].append(row)
    try:
        response = call_next(request)
        row["http_ms"] = ms(row["start"])
        row["bytes"] = len(response.content)
        row["encoded_bytes"] = response.num_bytes_downloaded
        row["wire_content_length"] = response.headers.get("content-length")
        row["encoding"] = response.headers.get("content-encoding")
        row["status"] = response.status_code
        return response
    finally:
        row.pop("start")
        HTTP = None


def new_client(host, pool):
    options = {"event_hooks": {"response": [response_hook]}}
    if pool:
        options["limits"] = httpx.Limits(
            max_connections=10,
            max_keepalive_connections=10,
            keepalive_expiry=240,
        )
    return QdrantClient(url=f"http://{host}:6333", timeout=5, **options)


def corpus_state(client):
    info = client.get_collection(COLLECTION)
    payload_hashes = {}
    offset = None
    while True:
        page, offset = client.scroll(
            COLLECTION, limit=512, offset=offset, with_payload=True, with_vectors=True
        )
        for point in page:
            point_id = str(point.id)
            assert point_id not in payload_hashes
            raw = json.dumps(
                [point.payload, point.vector], sort_keys=True, separators=(",", ":")
            ).encode()
            payload_hashes[point_id] = hashlib.sha256(raw).hexdigest()
        if offset is None:
            break
    ids = sorted(payload_hashes)
    return {
        "server": client.info().version,
        "points": len(ids),
        "indexed_vectors": info.indexed_vectors_count,
        "ids": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "data": hashlib.sha256(
            "\n".join(f"{i}:{payload_hashes[i]}" for i in ids).encode()
        ).hexdigest(),
        "config": hashlib.sha256(info.config.model_dump_json().encode()).hexdigest(),
    }


class InstrumentedEmbeddings(Embeddings):
    def __init__(self, base, panel):
        self.base = base
        self.by_question = {row["question"]: row["vector"] for row in panel}

    def token_count(self, text):
        start = TIMER()
        value = self.base.token_count(text)
        if PROBE is not None:
            PROBE["input_token_ms"] += ms(start)
        return value

    @property
    def max_sequence_length(self):
        return self.base.max_sequence_length

    @property
    def special_tokens(self):
        return self.base.special_tokens

    def embed_query(self, text):
        start = TIMER()
        live = self.base.embed_query(text)
        duration = ms(start)
        frozen = self.by_question[text]
        if PROBE is not None:
            PROBE["query_embedding_ms"] += duration
            PROBE["live_error"] = max(
                abs(a - b) for a, b in zip(live, frozen, strict=True)
            )
        return frozen

    def embed_documents(self, texts):
        assert texts == ["dummy_text"]
        start = TIMER()
        live = self.base.embed_documents(texts)
        if PROBE is not None:
            PROBE["dummy_embedding_ms"] += ms(start)
        return live


def selection_filter(row):
    return models.Filter(
        must=[
            models.FieldCondition(
                key=SOURCE_FIELD,
                match=models.MatchAny(any=row["scope"]),
            )
        ]
    )


def balanced_order(items, repetition):
    order = list(items)
    if repetition % 2:
        order.reverse()
    position = (repetition // 2) % len(order)
    return order[position:] + order[:position]


def panel_source(mode, filename, base):
    if mode == "container":
        panel = json.loads(base64.b64decode(globals()["PANEL_JSON_B64"]))
    else:
        import yaml

        all_questions = {
            x["id"]: x["question"]
            for x in yaml.safe_load(
                Path("eval/test_questions.yaml").read_text(encoding="utf-8")
            )
        }
        specs = [
            ("policy-01", ["asvs"], 4),
            ("howto-01", ["cheatsheets"], 6),
            ("comparison-05", ["asvs", "cheatsheets"], 7),
            ("definition-01", ["asvs", "cheatsheets"], 5),
        ]
        panel = [
            {
                "id": name,
                "question": all_questions[name],
                "scope": scope,
                "k": k,
                "vector": base.embed_query(all_questions[name]),
            }
            for name, scope, k in specs
        ]
        with Path(filename).open("x", encoding="utf-8") as output:
            json.dump(panel, output, ensure_ascii=True)
    for row in panel:
        base.embed_query(row["question"])
    base.embed_documents(["dummy_text"])
    return panel


def run():
    global PROBE
    mode, filename = sys.argv[1:3]
    vectors_only = len(sys.argv) > 3 and sys.argv[3] == "vectors-only"
    repetitions = 16 if vectors_only else 6
    fast_only = vectors_only or (len(sys.argv) > 3 and sys.argv[3] == "fast-only")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    base = load_embeddings(32)
    panel = panel_source(mode, filename, base)
    embed = InstrumentedEmbeddings(base, panel)
    first_host = "127.0.0.1" if mode == "host" else "qdrant"
    publish(
        "setup",
        mode=mode,
        python=sys.version.split()[0],
        threads=torch.get_num_threads(),
        deps={
            name: importlib.metadata.version(name)
            for name in (
                "qdrant-client",
                "langchain-qdrant",
                "httpx",
                "httpcore",
                "torch",
                "sentence-transformers",
            )
        },
        addresses={
            host: [
                (f.name, a[0])
                for f, _, _, _, a in socket.getaddrinfo(
                    host, 6333, type=socket.SOCK_STREAM
                )
            ]
            for host in (
                ("localhost", "127.0.0.1", "::1") if mode == "host" else ("qdrant",)
            )
        },
        panel=[{k: v for k, v in q.items() if k != "vector"} for q in panel],
        vector_sha=hashlib.sha256(
            json.dumps([row["vector"] for row in panel]).encode()
        ).hexdigest(),
        snapshot=corpus_state(new_client(first_host, True)),
    )

    endpoints = (
        {
            "localhost/default": ("localhost", False),
            "localhost/pool": ("localhost", True),
            "IPv4/default": ("127.0.0.1", False),
            "IPv4/pool": ("127.0.0.1", True),
        }
        if mode == "host"
        else {"Docker/default": ("qdrant", False), "Docker/pool": ("qdrant", True)}
    )
    fast = "IPv4/pool" if mode == "host" else "Docker/default"
    if fast_only:
        endpoints = {fast: endpoints[fast]}
    resources = {}
    for case, (host, pool) in endpoints.items():
        client = new_client(host, pool)
        client.http.client.add_middleware(measure_http)
        resources[case] = (
            client,
            QdrantVectorStore(
                client, COLLECTION, embedding=embed, validate_collection_config=False
            ),
        )

    # Preserve the production executor and adapter. Only substitute equivalent
    # per-condition local resources and return identical frozen query vectors.
    active = None
    retriever._resources = lambda: (embed, resources[active][1])
    normal_document = QdrantVectorStore._document_from_point.__func__

    def convert(cls, *args, **kwargs):
        start = TIMER()
        result = normal_document(cls, *args, **kwargs)
        if PROBE is not None:
            PROBE["doc_ms"] += ms(start)
        return result

    QdrantVectorStore._document_from_point = classmethod(convert)

    def measure(case, variant, row, rep, kind):
        global PROBE
        nonlocal active
        active = case
        client, store = resources[case]
        related_mode = "similarity" if variant.startswith("sim_") else "mmr"
        plan = Plan.model_validate(
            {
                "doc_subset": row["scope"],
                "top_k": row["k"],
                "search_mode": related_mode,
                "query_type": "policy",
                "created_at": "2026-11-30T00:00:00Z",
            }
        )
        record = dict(
            case=case,
            variant=variant,
            query_id=row["id"],
            repeat=rep,
            http=[],
            query_embedding_ms=0.0,
            dummy_embedding_ms=0.0,
            input_token_ms=0.0,
            doc_ms=0.0,
            live_error=None,
        )
        PROBE = record
        started = TIMER()
        if variant in ("sim_adapter", "mmr_adapter"):
            documents = retriever.execute_plan(plan, row["question"])
        else:
            query = row["question"]
            assert (
                embed.token_count(query) + embed.special_tokens
                <= embed.max_sequence_length
            )
            filters = selection_filter(row)
            if variant == "mmr_metadata":
                client.get_collection(COLLECTION)
            if variant == "mmr_dummy":
                embed.embed_documents(["dummy_text"])
            vector = (
                row["vector"]
                if variant.startswith("mmr_native_frozen")
                else embed.embed_query(query)
            )
            if variant in ("mmr_by_vector", "mmr_metadata", "mmr_dummy"):
                documents = store.max_marginal_relevance_search_by_vector(
                    vector, k=row["k"], filter=filters, fetch_k=20, lambda_mult=0.5
                )
            else:
                query_vector = (
                    vector
                    if variant == "sim_native"
                    else models.NearestQuery(
                        nearest=vector,
                        mmr=models.Mmr(candidates_limit=20, diversity=0.5),
                    )
                )
                results = client.query_points(
                    COLLECTION,
                    query=query_vector,
                    using="",
                    query_filter=filters,
                    with_payload=True,
                    with_vectors=variant
                    in ("mmr_native_vectors", "mmr_native_frozen_vectors"),
                    limit=row["k"],
                    offset=0 if variant == "sim_native" else None,
                ).points
                documents = [
                    store._document_from_point(
                        result,
                        COLLECTION,
                        store.content_payload_key,
                        store.metadata_payload_key,
                    )
                    for result in results
                ]
            assert len(documents) <= row["k"]
            assert all(d.metadata["source"] in row["scope"] for d in documents)
        record["total_ms"] = ms(started)
        PROBE = None
        record["ids"] = [d.metadata["chunk_id"] for d in documents]
        publish(kind, **record)

    variants = (
        "sim_native",
        "mmr_by_vector",
        "mmr_metadata",
        "mmr_dummy",
        "mmr_native_vectors",
        "mmr_native_no_vectors",
        "mmr_native_frozen",
    )
    cells = [
        (case, adapter)
        for case in endpoints
        for adapter in ("sim_adapter", "mmr_adapter")
    ]
    cells += [(fast, variant) for variant in variants]
    if vectors_only:
        cells = [
            (fast, variant)
            for variant in ("mmr_native_frozen", "mmr_native_frozen_vectors")
        ]
    random.Random(634197).shuffle(cells)

    for case, variant in cells:
        measure(case, variant, panel[0], -1, "warmup")

    for rep in range(repetitions):
        for index, row in enumerate(balanced_order(panel, rep)):
            for case, variant in balanced_order(cells, rep * len(panel) + index):
                measure(case, variant, row, rep, "trial")

    publish("snapshot_after", snapshot=corpus_state(new_client(first_host, True)))
    for client, _ in resources.values():
        client.close()


if __name__ == "__main__":
    run()
