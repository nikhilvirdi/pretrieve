"""Read latency signs from a preserved comparison without changing its results."""

import argparse
import gzip
import json
from pathlib import Path


def render_latency_counts(comparison: dict) -> str:
    lines = ["Contrast\tLeft slower\tTie\tLeft faster"]
    for name, groups in sorted(comparison["paired"].items()):
        result = groups["time"].get("active_e2e_ms")
        if result is not None:
            counts = (result["wins"], result["ties"], result["losses"])
            lines.append("\t".join((name, *(str(count) for count in counts))))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    with gzip.open(args.comparison, "rt", encoding="utf-8") as stream:
        print(render_latency_counts(json.load(stream)))
