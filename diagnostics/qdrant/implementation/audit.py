import bisect
import collections
import json
import re
import sys
from itertools import chain
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from qdrant_client import QdrantClient

from app.ingestion.corpus import CORPORA, CORPUS_ROOT, discover_files, verify_checkout
from app.ingestion.ingest import COLLECTION

client = QdrantClient(url="http://127.0.0.1:6333", check_compatibility=False)
payloads = collections.defaultdict(list)
offset = None
while True:
    page, offset = client.scroll(
        COLLECTION, limit=512, offset=offset, with_payload=True, with_vectors=False
    )
    for p in page:
        m = p.payload["metadata"]
        payloads[m["source"], m["file"]].append(
            (str(p.id), p.payload["page_content"], m)
        )
    if offset is None:
        break
client.close()
groups = {}
for corpus in CORPORA:
    checkout = CORPUS_ROOT / corpus.source
    verify_checkout(checkout, corpus)
    paths, _ = discover_files(checkout, corpus)
    for path in paths:
        file = path.relative_to(checkout).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        chunks = payloads.pop((corpus.source, file))
        spans = []
        for cid, value, m in chunks:
            assert m["source_revision"] == corpus.revision and cid == m["chunk_id"]
            hits = [o.start() for o in re.finditer(re.escape(value), source)]
            assert hits, (file, cid, value[:60])
            spans.extend((a, a + len(value), cid, m) for a in hits)
        lines = source.splitlines(keepends=True)
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line))
        groups[corpus.source, file] = (source, lines, starts, spans, chunks)
assert not payloads
row = re.compile(
    r"^[ \t]*\|\s*\*\*(\d+\.\d+\.\d+)\*\*\s*\|(.+)\|\s*([123])\s*\|[ \t]*$"
)
header = re.compile(r"^\|\s*#\s*\|\s*Description\s*\|\s*Level\s*\|$")
separator = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
cond = re.compile(
    r"\b(?:if|unless|when|where|only|except|applicable|applies|provided|for L[123])\b",
    re.I,
)
hpat = re.compile(r"^(#{1,6})[ \t]+(.+)")


def inside(ss, a, b):
    return [(c, d, i, m) for c, d, i, m in ss if c <= a and d >= b]


def touches(ss, a, b):
    return [(c, d, i, m) for c, d, i, m in ss if max(c, a) < min(d, b)]


def bounds(line, a):
    return a + len(line) - len(line.lstrip()), a + len(line.rstrip())


asvs = []
tables = []
for (kind, file), (s, lines, starts, ss, chunks) in groups.items():
    if kind != "asvs" or not re.search(r"/0x\d+-V\d+-", file):
        continue
    ht = {}
    heading = chapter = None
    headi = hi = None
    for i, line in enumerate(lines):
        h = hpat.match(line)
        if h:
            heading = h[2].strip()
            headi = i
            hi = None
            if h[1] == "#":
                chapter = heading
        if header.match(line.strip()):
            assert separator.match(lines[i + 1].strip()), (file, i, lines[i + 1])
            hi = i
            ht[i] = []
        x = row.match(line.rstrip("\n"))
        if not x:
            continue
        assert hi is not None
        rid, desc, level = x.groups()
        a, b = bounds(line, starts[i])
        cover = inside(ss, a, b)
        good = {p[2] for p in cover}
        both = inside(ss, bounds(lines[hi], starts[hi])[0], b)
        other_parts = [
            (cid, s[max(c, a) : min(d, b)])
            for c, d, cid, _ in touches(ss, a, b)
            if cid not in good and s[max(c, a) : min(d, b)].strip()
        ]
        intro = [
            (j, lines[j].strip()) for j in range(headi + 1, hi) if lines[j].strip()
        ]
        scoped = [(j, text) for j, text in intro if cond.search(text)]
        lit = re.compile(r"(?<![\d.])" + re.escape(rid) + r"(?![\d.])")
        bold = re.compile(r"\*\*" + re.escape(rid) + r"\*\*")
        tokens = []
        for (other_kind, other_file), (_, _, _, _, other_chunks) in groups.items():
            if other_kind == "asvs":
                for ci, v, _ in other_chunks:
                    matches = list(lit.finditer(v))
                    if matches:
                        tokens.append(
                            (
                                other_file,
                                ci,
                                bool(bold.search(v)),
                                ci in good,
                                [
                                    v[max(0, m.start() - 24) : m.end() + 35]
                                    for m in matches
                                ],
                            )
                        )
        asvs.append(
            dict(
                id=rid,
                file=file,
                line=i + 1,
                row=line.strip(),
                level=level,
                condition=bool(cond.search(desc)),
                good=sorted(good),
                partial=other_parts,
                tokens=tokens,
                header_in_row=bool(both),
                has_intro=bool(intro),
                intro_in_row=bool(
                    inside(ss, bounds(lines[intro[0][0]], starts[intro[0][0]])[0], b)
                )
                if intro
                else None,
                scoped_intro=bool(
                    inside(ss, bounds(lines[scoped[0][0]], starts[scoped[0][0]])[0], b)
                )
                if scoped
                else None,
                scoped_lines=[text for _, text in scoped],
                heading=heading,
                chapter=chapter,
                heading_ok=all(
                    c[3]["section_title"] == heading
                    and heading in c[3]["headings"].values()
                    for c in cover
                ),
            )
        )
        ht[hi].append((a, b))
    for hi, rr in ht.items():
        if rr:
            header_ids = {
                i
                for _, _, i, _ in inside(
                    ss,
                    bounds(lines[hi], starts[hi])[0],
                    bounds(lines[hi + 1], starts[hi + 1])[1],
                )
            }
            tables.append(
                dict(
                    file=file,
                    line=hi + 1,
                    row_count=len(rr),
                    header_copies=len(header_ids),
                    same_chunk=bool(inside(ss, starts[hi], rr[-1][1])),
                )
            )


def audit_units(units, ss, s, starts, file, kind):
    for first, last in units:
        a, b = bounds(s[starts[first] : starts[last]], starts[first])
        got = touches(ss, a, b)
        ranges = sorted((max(a, x), min(b, y)) for x, y, _, _ in got)
        cursor = a
        gaps = []
        for x, y in ranges:
            if x > cursor and s[cursor:x].strip():
                gaps.append(s[cursor:x])
            cursor = max(cursor, y)
        if cursor < b and s[cursor:b].strip():
            gaps.append(s[cursor:b])
        yield dict(
            kind=kind,
            file=file,
            line=first + 1,
            end=last,
            nchars=b - a,
            whole=bool(inside(ss, a, b)),
            chunks=len({c[2] for c in got}),
            gap=gaps,
            window=s[a:b][:400],
            ids=[
                (
                    c[2],
                    bisect.bisect_right(starts, max(a, c[0])),
                    bisect.bisect_right(starts, min(b, c[1]) - 1),
                )
                for c in got
            ],
        )


md_fence = re.compile(r"^\s*(\x60{3,}|~{3,})([^\x60~\n]*)$")
ordered = re.compile(r"^( *)(\d+)[.)][ \t]+\S")
plain = re.compile(
    r"^[ \t]*(?:$|#|[>|]|<|[-*+][ \t]|\d+[.)][ \t]|\x60{3,}|~{3,}|[-*_]{3,}[ \t]*$)"
)
units = []
unclosed = []
for (kind, file), (s, lines, starts, ss, _) in groups.items():
    if kind != "cheatsheets":
        continue
    fences = []
    marked = set()
    active = None
    for i, line in enumerate(lines):
        match = md_fence.match(line.rstrip("\n"))
        if not match:
            continue
        run, rest = match.groups()
        if active is None:
            active = (i, run)
        elif run[0] == active[1][0] and len(run) >= len(active[1]) and not rest.strip():
            fences.append((active[0], i + 1))
            marked.update(range(active[0], i + 1))
            active = None
    if active:
        unclosed.append((file, active[0] + 1))
    paras = []
    begin = None
    for i in range(len(lines) + 1):
        good = (
            i < len(lines)
            and i not in marked
            and not plain.match(lines[i])
            and not lines[i].startswith(("    ", "\t"))
        )
        if good and begin is None:
            begin = i
        if not good and begin is not None:
            paras.append((begin, i))
            begin = None
    procedures = []
    run = []
    for i, line in chain(enumerate(lines), [(len(lines), "END")]):
        match = ordered.match(line) if i not in marked else None
        if match:
            indent, num = len(match[1]), int(match[2])
            if run and (run[-1][1] != indent or num not in (1, run[-1][2] + 1)):
                if len(run) >= 2:
                    procedures.append((run[0][0], run[-1][0] + 1))
                run = []
            run.append((i, indent, num))
        elif line.strip():
            if len(run) >= 2:
                procedures.append((run[0][0], run[-1][0] + 1))
            run = []
    for u, k in [
        (fences, "fenced code"),
        (paras, "plain paragraph"),
        (procedures, "numbered item runs"),
    ]:
        units.extend(audit_units(u, ss, s, starts, file, k))
with (Path(sys.argv[1]) / "audit.json").open("x", encoding="utf-8") as output:
    json.dump(
        dict(asvs=asvs, tables=tables, cheatsheets=units, unclosed=unclosed),
        output,
        ensure_ascii=True,
    )
