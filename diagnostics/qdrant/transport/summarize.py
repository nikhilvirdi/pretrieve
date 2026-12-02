import collections
import json
import statistics as st
import sys
from pathlib import Path

location = Path(sys.argv[1])
files = [location / name for name in ("host.jsonl", "docker.jsonl", "host-fast.jsonl")]
by_env = {}
snapshots = []
rank_sources = collections.defaultdict(list)


def stats(x):
    return tuple(
        round(t, 3)
        for t in (
            st.mean(x),
            st.median(x),
            st.quantiles(x, n=20, method="inclusive")[18],
            st.stdev(x),
            min(x),
            max(x),
        )
    )


def total(rec, name):
    return sum(h.get(name, 0) for h in rec["http"])


def events(rec, name):
    return sum(h["events_ms"].get(name, 0) for h in rec["http"])


for p in files:
    if not p.exists():
        continue
    records = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print("partial / invalid output", p.name, line[:150])
    init = [rec for rec in records if rec["kind"] == "setup"]
    after = [rec for rec in records if rec["kind"] == "snapshot_after"]
    if not init or not after:
        print("unfinished", p.name, len(records))
        continue
    snapshots.append((init[0]["snapshot"], after[0]["snapshot"], init[0]["vector_sha"]))
    print(
        "SNAPSHOT",
        p.name,
        init[0]["snapshot"],
        after[0]["snapshot"],
        init[0]["vector_sha"],
    )
    print("RUNTIME", p.name, init[0]["deps"], init[0]["addresses"])
    print(
        "COLD CONNS",
        p.name,
        [
            (
                r["case"],
                r["variant"],
                [(h["dial"], h.get("local_port")) for h in r["http"]],
            )
            for r in records
            if r["kind"] == "warmup" and any(h["dial"] for h in r["http"])
        ],
    )
    groups = collections.defaultdict(list)
    for r in records:
        if r["kind"] != "trial":
            continue
        groups[r["case"], r["variant"]].append(r)
        rank_sources[r["query_id"], r["variant"].split("_")[0]].append(
            (p.name, r["case"], r["variant"], r["repeat"], tuple(r["ids"]))
        )
    by_env[p.name] = groups
    for (case, variant), g in sorted(groups.items()):
        print("TOTAL", case, variant, len(g), stats([r["total_ms"] for r in g]))
        delays = [h for r in g for h in r["http"]]
        print(
            "CONNECTION",
            len(delays),
            sum(bool(h["dial"]) for h in delays),
            len({h.get("local_port") for h in delays}),
            "dns",
            stats([h.get("dns_ms", 0) for h in delays])[:4],
            "connect attempts",
            dict(
                collections.Counter(
                    (fam, ip, err) for h in delays for fam, ip, err, _ in h["dial"]
                )
            ),
        )
        print(
            "COMPONENTS",
            {
                "TCP": st.median([events(r, "connection.connect_tcp") for r in g]),
                "HTTP": st.median([total(r, "http_ms") for r in g]),
                "body+close": st.median(
                    [events(r, "http11.receive_response_body") for r in g]
                ),
                "Qdrant": st.median([total(r, "server_ms") for r in g]),
                "query_Qdrant": st.median(
                    [
                        h["server_ms"]
                        for r in g
                        for h in r["http"]
                        if h["verb"] == "POST"
                    ]
                ),
                "residual_transport": st.median(
                    [
                        total(r, "http_ms")
                        - events(r, "connection.connect_tcp")
                        - total(r, "server_ms")
                        for r in g
                    ]
                ),
                "embedding": st.median([r["query_embedding_ms"] for r in g]),
                "dummy": st.median([r["dummy_embedding_ms"] for r in g]),
                "input_token": st.median([r["input_token_ms"] for r in g]),
                "JSON_decode_model_parse": st.median([total(r, "parse_ms") for r in g]),
                "Doc_create": st.median([r["doc_ms"] for r in g]),
                "other_adapter": st.median(
                    [
                        r["total_ms"]
                        - sum(
                            r[k]
                            for k in (
                                "dummy_embedding_ms",
                                "query_embedding_ms",
                                "doc_ms",
                                "input_token_ms",
                            )
                        )
                        - total(r, "http_ms")
                        - total(r, "parse_ms")
                        for r in g
                    ]
                ),
                "max_live_vector_delta": max(r["live_error"] or 0 for r in g),
            },
        )
        print(
            "PER_HTTP",
            {
                verb: {
                    item: stats(
                        [h[item] for h in delays if h["verb"] == verb and item in h]
                    )[:4]
                    for item in (
                        "http_ms",
                        "server_ms",
                        "parse_ms",
                        "bytes",
                        "encoded_bytes",
                    )
                    if sum(h["verb"] == verb and item in h for h in delays) > 1
                }
                for verb in ("GET", "POST")
            },
        )
        dialed = collections.defaultdict(list)
        for h in delays:
            for fam, ip, err, elapsed in h["dial"]:
                dialed[fam, ip, err].append(elapsed)
        for (fam, ip, err), ds in dialed.items():
            print("DIAL", fam, ip, err, len(ds), stats(ds) if len(ds) > 1 else ds)
    for case in ("IPv4/pool", "Docker/default"):

        def diffs(left, right):
            a = {
                (r["query_id"], r["repeat"]): r["total_ms"]
                for r in groups.get((case, left), [])
            }
            b = {
                (r["query_id"], r["repeat"]): r["total_ms"]
                for r in groups.get((case, right), [])
            }
            if a and a.keys() == b.keys():
                print(
                    "PAIRED", p.name, case, left, right, stats([a[q] - b[q] for q in a])
                )

        for a, b in [
            ("sim_adapter", "sim_native"),
            ("mmr_adapter", "mmr_by_vector"),
            ("mmr_metadata", "mmr_by_vector"),
            ("mmr_dummy", "mmr_by_vector"),
            ("mmr_by_vector", "mmr_native_vectors"),
            ("mmr_native_vectors", "mmr_native_no_vectors"),
            ("mmr_native_no_vectors", "mmr_native_frozen"),
            ("mmr_adapter", "mmr_native_no_vectors"),
        ]:
            diffs(a, b)
print(
    "SNAPSHOTS_ARE_IDENTICAL",
    bool(
        snapshots
        and all(
            start == end == snapshots[0][0] and vector == snapshots[0][2]
            for start, end, vector in snapshots
        )
    ),
)
print("RANKINGS")
for k, rows in sorted(rank_sources.items()):
    counts = collections.Counter(row[-1] for row in rows)
    print(
        k, "N", len(rows), "DISTINCT_RANKINGS", len(counts), "CHUNKS", len(rows[0][-1])
    )
    if len(counts) > 1:
        for order, count in counts.most_common():
            print(
                "MISMATCH GROUP",
                count,
                order,
                [row[:-1] for row in rows if row[-1] == order][:12],
            )
