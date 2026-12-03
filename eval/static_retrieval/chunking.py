"""Generate source-aligned structured retrieval passages and larger parent contexts."""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from uuid import NAMESPACE_URL, uuid5

from eval.evidence_mapping import digest
from eval.evidence_schema import DocumentRef, Span
from eval.static_retrieval.passages import Passage

HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(\S.*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
ROW = re.compile(r"^\s*\|\s*\*\*\d+\.\d+\.\d+\*\*\s*\|.*\|\s*[123]\s*\|\s*$")
LIST = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+\S")
TABLE_HEADER = re.compile(
    r"^\s*\|\s*#\s*\|\s*Description\s*\|\s*Level\s*\|", re.IGNORECASE
)


@dataclass(frozen=True)
class Section:
    start: int
    end: int
    headings: tuple[str, ...]


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class Structured:
    plain: dict[str, Passage]
    enriched: dict[str, Passage]
    parents: dict[str, Passage]
    parent_by_child: dict[str, str]
    overlong_blocks: dict[str, int]


def expanded(
    ranking: list[tuple[str, float]], parents: dict[str, str]
) -> list[tuple[str, float]]:
    """Give each parent the score of its first ranked child."""
    unique: dict[str, float] = {}
    for point_id, score in ranking:
        unique.setdefault(parents[point_id], score)
    return list(unique.items())


def fence_change(line: str, opener: str) -> str:
    match = FENCE.match(line)
    if match is None:
        return opener
    marker, suffix = match.groups()
    if not opener:
        return marker
    if marker.startswith(opener) and not suffix.strip():
        return ""
    return opener


def sections(text: str) -> Iterator[Section]:
    path: dict[int, str] = {}
    start, offset, fence = 0, 0, ""
    for line in text.splitlines(keepends=True):
        heading = HEADING.fullmatch(line.rstrip("\r\n")) if not fence else None
        if heading:
            if start < offset:
                yield Section(start, offset, tuple(path.values()))
            level = len(heading[1])
            path = {depth: title for depth, title in path.items() if depth < level}
            path[level] = heading[2].strip()
            start = offset
        fence = fence_change(line, fence)
        offset += len(line)
    if start < len(text):
        yield Section(start, len(text), tuple(path.values()))


def blocks(text: str, section: Section, asvs: bool) -> Iterator[Block]:
    offset = section.start
    start = offset
    kind, fence = "paragraph", ""
    lines = text[section.start : section.end].splitlines(keepends=True)
    for index, line in enumerate(lines):
        end = offset + len(line)
        before = fence
        fence = fence_change(line, before)
        line_type = (
            "fence"
            if not before and fence
            else "row"
            if asvs and not before and ROW.fullmatch(line.rstrip("\r\n"))
            else "list"
            if not before and LIST.match(line)
            else "paragraph"
        )
        if not before and line_type != "paragraph" and line_type != kind:
            if start < offset and text[start:offset].strip():
                yield Block(start, offset, kind)
            start, kind = offset, line_type
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        list_continues = kind == "list" and (
            LIST.match(next_line) or bool(re.match(r"^ {2,}\S", next_line))
        )
        if (
            (before and not fence)
            or kind == "row"
            or (not fence and not line.strip() and not list_continues)
        ):
            if text[start:end].strip():
                yield Block(start, end, kind)
            start, kind = end, "paragraph"
        offset = end
    if text[start:offset].strip():
        yield Block(start, offset, kind)


def windows(
    text: str, start: int, end: int, max_tokens: int, count: Callable[[str], int]
) -> list[tuple[int, int]]:
    """Split an oversized structural block without losing any source characters."""
    if count(text[start:end]) <= max_tokens:
        return [(start, end)]
    if end - start < 2:
        raise ValueError("Even one input character exceeds the token budget.")
    middle = (start + end) // 2
    lower, upper = (start + middle) // 2, (middle + end) // 2
    for delimiter in ("\n", " "):
        split = text.rfind(delimiter, lower, upper)
        if start < split + 1 < end and split != -1:
            middle = split + 1
            break
    return windows(text, start, middle, max_tokens, count) + windows(
        text, middle, end, max_tokens, count
    )


def passage(
    document: DocumentRef,
    text: str,
    span: tuple[int, int],
    heading: str,
    prefix: str,
    role: str,
) -> Passage:
    start, end = span
    body = text[start:end]
    sha = digest(body)
    point_id = str(
        uuid5(
            NAMESPACE_URL,
            f"pretrieve/{role}/{document.source}/{document.revision}/{document.path}/{start}/{end}/{sha}/{digest(prefix)}",
        )
    )
    return Passage(
        point_id,
        document,
        Span(start=start, end=end, sha256=sha),
        body,
        heading,
        prefix,
    )


def add_prefix(
    prefixes: list[str], body: str, limit: int, count: Callable[[str], int]
) -> str:
    result = ""
    for prefix in prefixes:
        candidate = result + prefix + "\n"
        if count(candidate + body) <= limit:
            result = candidate
    return result


def structured_passages(
    sources: list[tuple[DocumentRef, str]],
    count: Callable[[str], int],
    *,
    target: int,
    maximum: int,
    parent_target: int,
) -> Structured:
    plain, enriched, parents, parent_by_child, overlong = {}, {}, {}, {}, {}
    for document, text in sources:
        for section in sections(text):
            heading = section.headings[-1] if section.headings else document.path
            breadcrumb = " / ".join(section.headings)
            table_header = next(
                (
                    line
                    for line in text[section.start : section.end].splitlines()
                    if TABLE_HEADER.match(line)
                ),
                "",
            )
            section_children = []
            for block in blocks(text, section, document.source == "asvs"):
                if count(text[block.start : block.end]) > maximum:
                    overlong[block.kind] = overlong.get(block.kind, 0) + 1
                for start, end in windows(text, block.start, block.end, maximum, count):
                    if not text[start:end].strip():
                        continue
                    if (
                        section_children
                        and block.kind == "paragraph"
                        and section_children[-1][2] == "paragraph"
                    ):
                        previous = section_children[-1][0]
                        if count(text[previous:end]) <= target:
                            section_children[-1] = (previous, end, block.kind)
                            continue
                    section_children.append((start, end, block.kind))
            expanded = []
            for start, end, kind in section_children:
                span = (start, end)
                raw = passage(document, text, span, heading, "", "structured")
                extras = [table_header] if kind == "row" and table_header else []
                if breadcrumb and breadcrumb not in raw.body:
                    extras.append(f"{document.source}: {breadcrumb}")
                prefix = add_prefix(extras, raw.body, maximum, count)
                rich = (
                    passage(document, text, span, heading, prefix, "enriched")
                    if prefix
                    else raw
                )
                plain[raw.id], enriched[rich.id] = raw, rich
                expanded.append(rich)
            if not expanded:
                continue
            # Greedy adjacent groups produce shared, deduplicable parents at natural boundaries.
            groups: list[list[Passage]] = [[expanded[0]]]
            for current in expanded[1:]:
                group = groups[-1]
                if count(text[group[0].span.start : current.span.end]) <= parent_target:
                    group.append(current)
                else:
                    groups.append([current])
            for group in groups:
                span = group[0].span.start, group[-1].span.end
                parent = passage(document, text, span, heading, "", "parent")
                if len(group) == 1:
                    parent = replace(group[0])
                parents[parent.id] = parent
                for child in group:
                    parent_by_child[child.id] = parent.id
            if any(a.span.end > b.span.start for a, b in pairwise(expanded)):
                raise ValueError(
                    f"Structured source intervals overlap in {document.path}."
                )
    return Structured(plain, enriched, parents, parent_by_child, overlong)
