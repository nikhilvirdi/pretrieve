"""Verify repository-relative Markdown destinations and heading fragments."""

import re
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)(?:\s+#+)?$")
INLINE_LINK = re.compile(r'\]\(<?([^\s)<>]+)>?(?:\s+"[^"]*")?\)')
REFERENCE_LINK = re.compile(r"^\s{0,3}\[[^]]+\]:\s*<?([^\s>]+)")
HTML_ANCHOR = re.compile(r'<a (?:name|id)="([^"]+)"')


@cache
def markdown_lines(path: Path) -> tuple[tuple[int, str], ...]:
    lines = []
    fence = ""
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        match = FENCE.match(line)
        if match:
            marker = match.group(1)
            if not fence:
                fence = marker
            elif marker.startswith(fence) and not line[match.end() :].strip():
                fence = ""
        elif not fence:
            lines.append((number, line))
    return tuple(lines)


@cache
def heading_ids(path: Path) -> set[str]:
    anchors = set()
    counts = Counter()
    for _, line in markdown_lines(path):
        anchors.update(HTML_ANCHOR.findall(line))
        match = HEADING.match(line)
        if match:
            heading = re.sub(r"<[^>]+>|[^\w\s-]", "", match.group(1).lower())
            slug = re.sub(r"\s", "-", heading.strip())
            count = counts[slug]
            anchors.add(f"{slug}-{count}" if count else slug)
            counts[slug] += 1
    return anchors


def link_target(path: Path, link: str) -> tuple[Path, str] | None:
    url = urlsplit(link)
    if url.scheme or url.netloc:
        return None
    target = path.parent / unquote(url.path) if url.path else path
    return target.resolve(), unquote(url.fragment)


def main() -> int:
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
    ).decode("utf-8")
    checked = 0
    failures = 0
    for name in sorted(set(files.split("\0")) - {""}):
        path = ROOT / name
        if path.is_relative_to(ROOT / "data" / "corpus") or not path.is_file():
            continue
        for number, line in markdown_lines(path):
            links = INLINE_LINK.findall(line) + REFERENCE_LINK.findall(line)
            for link in links:
                parsed = link_target(path, link)
                if parsed is None:
                    continue
                checked += 1
                target, fragment = parsed
                valid = target.is_relative_to(ROOT) and target.exists()
                if valid and fragment and target.suffix.lower() == ".md":
                    valid = target.is_file() and fragment in heading_ids(target)
                if not valid:
                    failures += 1
                    print(f"{name}:{number}: unresolved relative link {link!r}")
    print(f"Checked {checked} repository-relative links ({failures} unresolved).")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
