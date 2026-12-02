import json
import select
import socket
import sys
import time

import httpx

T = time.perf_counter


def report(**fields):
    print(json.dumps(fields), flush=True)


def request(client, host):
    start = T()
    with client.stream(
        "GET", f"http://{host}:6333/collections/pretrieve_docs"
    ) as response:
        response.raise_for_status()
        sock = response.extensions["network_stream"].get_extra_info("socket")
        local_port = sock.getsockname()[1]
        response.read()
    return sock, local_port, (T() - start) * 1000


def closed(sock):
    if not select.select([sock], [], [], 0)[0]:
        return False
    return sock.recv(1, socket.MSG_PEEK) == b""


hosts = ("localhost", "127.0.0.1") if sys.argv[1] == "host" else ("qdrant",)
clients = {
    host: httpx.Client(
        timeout=5,
        limits=httpx.Limits(
            max_connections=10, max_keepalive_connections=10, keepalive_expiry=240
        ),
    )
    for host in hosts
}
try:
    for repeat, gaps in enumerate(((0.1, 5.5, 2.5, 8.5), (8.5, 2.5, 5.5, 0.1))):
        for gap in gaps:
            warm = {}
            for host in hosts:
                sock, port, prime_ms = request(clients[host], host)
                warm[host] = (sock, port, prime_ms, T())
            time.sleep(gap)
            state = {h: ((T() - w[3]) * 1000, closed(w[0])) for h, w in warm.items()}
            for host in hosts if repeat == 0 else tuple(reversed(hosts)):
                sock, port, elapsed = request(clients[host], host)
                report(
                    host=host,
                    repeat=repeat,
                    nominal_idle_seconds=gap,
                    idle_at_peek_ms=state[host][0],
                    peer_eof=state[host][1],
                    same_port=port == warm[host][1],
                    probe_ms=elapsed,
                    prime_ms=warm[host][2],
                )
finally:
    for c in clients.values():
        c.close()
