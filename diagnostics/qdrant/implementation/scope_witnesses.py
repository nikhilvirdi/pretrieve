import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

base = Path(sys.argv[1])
p = json.loads((base / "audit.json").read_text(encoding="utf-8"))
c = QdrantClient(url="http://127.0.0.1:6333", check_compatibility=False)


def source_line(relative, n):
    return (
        (Path("data/corpus/asvs") / relative)
        .read_text(encoding="utf-8-sig")
        .splitlines()[n - 1]
        .strip()
    )


ids = {r["id"]: r for r in p["asvs"]}
tests = [
    ("3.4.2", ids["3.4.2"]["file"], 5, "V3 machine-to-machine exclusion"),
    ("17.1.1", ids["17.1.1"]["file"], 21, "V17 CPaaS exclusion"),
    ("17.1.1", ids["17.1.1"]["file"], 25, "V17.1 own TURN server"),
    ("17.2.4", ids["17.2.4"]["file"], 34, "V17.2 self-hosted scope"),
    ("17.2.4", ids["17.2.4"]["file"], 38, "V17.2 peer-to-peer exclusion"),
    ("10.6.1", ids["10.6.1"]["file"], 124, "V10.6 ID Token flow"),
]
out = []
for rid, relative, lineno, name in tests:
    clause = source_line(relative, lineno)
    assert clause
    f = "pretrieve_docs"
    from qdrant_client import models

    reqs = c.retrieve(f, ids[rid]["good"], with_payload=True, with_vectors=False)
    select = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.file", match=models.MatchValue(value=relative)
            )
        ]
    )
    pages, offset = c.scroll(
        f, scroll_filter=select, limit=512, with_payload=True, with_vectors=False
    )
    assert offset is None
    out.append(
        {
            "requirement": rid,
            "scope": name,
            "source_line": lineno,
            "row_and_context": sorted(
                str(pt.id) for pt in reqs if clause in pt.payload["page_content"]
            ),
            "context_chunks": sorted(
                str(pt.id) for pt in pages if clause in pt.payload["page_content"]
            ),
            "row_chunks": sorted(ids[rid]["good"]),
        }
    )
c.close()
with (base / "scope-witnesses.json").open("x", encoding="utf-8") as output:
    json.dump(out, output, ensure_ascii=True)
print(json.dumps(out))
