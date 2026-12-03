"""Build the serving index from local pinned Git blobs and tokenizer assets."""

import argparse
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from app.ingestion.corpus import CORPORA, CORPUS_ROOT, discover_files
from app.lexical.artifact import INDEX_MEMBER, MANIFEST_MEMBER, canonical_json
from app.lexical.chunking import structured_passages
from app.lexical.models import (
    BUILD_VERSIONS,
    TOKENIZER_MODEL,
    TOKENIZER_REVISION,
    Child,
    DocumentRef,
    IndexPayload,
    Manifest,
    Parent,
    RetrievalConfig,
    SourceFile,
    is_source_path,
)
from app.lexical.ranking import term_statistics
from app.lexical.retrieval import LexicalRetriever
from app.lexical.tokenization import (
    MODEL_CARD,
    TOKENIZER_FILES,
    verify_tokenizer_file,
    words,
)

TOKENIZER_DIR = (
    CORPUS_ROOT.parents[1]
    / ".cache/pretrieve/huggingface"
    / f"models--{TOKENIZER_MODEL.replace('/', '--')}"
    / "snapshots"
    / TOKENIZER_REVISION
)
SOURCE_COUNTS = {"asvs": 20, "cheatsheets": 142}


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        timeout=20,
        stderr=subprocess.PIPE,
        env=os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def pinned_sources(
    root: Path,
) -> tuple[list[tuple[DocumentRef, str]], list[SourceFile], dict[str, bytes]]:
    sources, files, notices = [], [], {}
    for corpus in CORPORA:
        directory = root / corpus.source
        if git(directory, "rev-parse", "HEAD").decode().strip() != corpus.revision:
            raise ValueError(f"Unexpected {corpus.source} corpus revision.")
        entries = git(
            directory, "ls-tree", "-rz", corpus.revision, "--", corpus.markdown_root
        )
        pinned = []
        for entry in entries.split(b"\0"):
            if not entry:
                continue
            header, name = entry.split(b"\t", 1)
            path = name.decode("utf-8")
            if is_source_path(path, corpus.source):
                if header.split()[0] not in {b"100644", b"100755"}:
                    raise ValueError(
                        "A selected corpus path is not a regular Git blob."
                    )
                pinned.append(path)
        discovered, _ = discover_files(directory, corpus)
        selected = [file.relative_to(directory).as_posix() for file in discovered]
        if sorted(pinned) != selected or len(selected) != SOURCE_COUNTS[corpus.source]:
            raise ValueError(f"Unexpected source file inventory for {corpus.source}.")
        for path in selected:
            local = directory.joinpath(*PurePosixPath(path).parts)
            if local.resolve() != directory.resolve() / path or local.is_symlink():
                raise ValueError("Invalid selected corpus path.")
            raw = git(directory, "show", f"{corpus.revision}:{path}")
            ref = DocumentRef(source=corpus.source, revision=corpus.revision, path=path)
            sources.append(
                (ref, raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n"))
            )
            files.append(SourceFile(document=ref, sha256=sha256(raw).hexdigest()))
        notices[f"notices/{corpus.source}-LICENSE.md"] = git(
            directory, "show", f"{corpus.revision}:LICENSE.md"
        )
    return sources, files, notices


def token_counter(directory: Path) -> Callable[[str], int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("The pinned tokenizer must reserve two special tokens.")

    @cache
    def count(text: str) -> int:
        return len(
            tokenizer.encode(
                text.replace("\n", " "),
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
        )

    return count


def make_payload(
    sources: list[tuple[DocumentRef, str]], tokenizer: Path
) -> IndexPayload:
    config = RetrievalConfig()
    count = token_counter(tokenizer)
    structure = structured_passages(
        sources,
        count,
        target=config.child_pack_target,
        maximum=config.child_content_limit,
        parent_target=config.parent_target,
    )
    children = tuple(
        Child(
            id=child.id,
            parent_id=structure.parent_by_child[child.id],
            terms=tuple(Counter(words(child.text)).items()),
        )
        for child in structure.enriched.values()
    )
    parents = tuple(
        Parent(**asdict(parent), tokens=count(parent.text))
        for parent in structure.parents.values()
    )
    frequencies, total = term_statistics(children)
    return IndexPayload(
        config=config,
        children=children,
        parents=parents,
        document_frequencies=tuple(frequencies.items()),
        total_terms=total,
    )


def build(output: Path, corpus_root: Path, tokenizer: Path) -> str:
    versions = {name: version(name) for name in BUILD_VERSIONS}
    if versions != BUILD_VERSIONS:
        raise ValueError(
            "The index builder requires the frozen tokenizer dependencies."
        )
    sources, files, members = pinned_sources(corpus_root)
    model_card = (tokenizer / "README.md").read_bytes()
    if sha256(model_card).hexdigest() != MODEL_CARD:
        raise ValueError("The tokenizer model card does not match its pinned hash.")
    members["notices/tokenizer-model-card.md"] = model_card
    license_path = Path(__file__).with_name("tokenizer-LICENSE.txt")
    members["notices/tokenizer-LICENSE.txt"] = license_path.read_bytes()
    members["notices/attribution.txt"] = (
        "OWASP Application Security Verification Standard 5.0.0, copyright The OWASP Foundation.\n"
        "OWASP Cheat Sheet Series, by the OWASP project and contributors.\n"
        "The index contains selected excerpts, normalized line endings and enriched headings.\n"
        "Corpus material is licensed under CC BY-SA 4.0. See the included upstream notices.\n"
        + "\n".join(
            f"{corpus.source}: {corpus.url}/tree/{corpus.revision}"
            for corpus in CORPORA
        )
        + f"\nTokenizer: https://huggingface.co/{TOKENIZER_MODEL}/tree/{TOKENIZER_REVISION}\n"
        "The upstream model card identifies Apache-2.0 terms for the tokenizer source.\n"
        "License: https://www.apache.org/licenses/LICENSE-2.0\n"
    ).encode("utf-8")
    with TemporaryDirectory() as scratch:
        clean = Path(scratch)
        for name in TOKENIZER_FILES:
            data = (tokenizer / name).read_bytes()
            verify_tokenizer_file(name, data)
            (clean / name).write_bytes(data)
            members[f"tokenizer/{name}"] = data
        members[INDEX_MEMBER] = canonical_json(
            make_payload(sources, clean).model_dump(mode="json")
        )

    manifest = Manifest(
        schema_version=1,
        files={
            name: {"sha256": sha256(data).hexdigest(), "size": len(data)}
            for name, data in members.items()
        },
        corpus_files=files,
        tokenizer_runtime=versions,
    )
    members[MANIFEST_MEMBER] = canonical_json(manifest.model_dump(mode="json"))
    return _publish(output, members)


def _publish(output: Path, members: dict[str, bytes]) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, data in sorted(members.items()):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(
                    entry, data, compress_type=ZIP_DEFLATED, compresslevel=9
                )
        ready = LexicalRetriever.open(temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        return ready.version
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DIR)
    args = parser.parse_args()
    print(build(args.output, args.corpus, args.tokenizer))
