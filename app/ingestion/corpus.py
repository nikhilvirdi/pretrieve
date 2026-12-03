import argparse
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.lexical.artifact import CORPUS_SHA256, canonical_json
from app.lexical.models import DocumentRef, SourceFile
from app.lexical.sources import CORPORA as CORPORA
from app.lexical.sources import CORPUS_ROOT as CORPUS_ROOT
from app.lexical.sources import Corpus

SOURCE_COUNTS = {"asvs": 20, "cheatsheets": 142}
LICENSE_SHA256 = {
    "asvs": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5",
    "cheatsheets": "2b47ecdd5078e948395bc5980226933854228ff688f10d1dd059208be4956084",
}


class CorpusError(RuntimeError):
    pass


def discover_files(directory: Path, corpus: Corpus) -> tuple[list[Path], int]:
    markdown_root = directory / corpus.markdown_root
    if not markdown_root.is_dir():
        raise CorpusError(f"Missing documentation directory {markdown_root}.")

    candidates = sorted(
        (
            path
            for path in directory.rglob("*.md")
            if path.is_file() and ".git" not in path.relative_to(directory).parts
        ),
        key=lambda path: path.relative_to(directory).as_posix(),
    )
    eligible = [
        path
        for path in candidates
        if path.is_relative_to(markdown_root)
        and not path.is_symlink()
        and re.fullmatch(corpus.filename_pattern, path.name)
    ]
    if not eligible:
        raise CorpusError(f"No eligible Markdown files in {markdown_root}.")
    return eligible, len(candidates) - len(eligible)


def git(directory: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *args],
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout.strip()


def _source_bytes(path: Path, directory: Path, revision: str | None) -> bytes:
    relative = path.relative_to(directory)
    if path.is_symlink() or path.resolve() != directory.resolve() / relative:
        raise CorpusError(f"Invalid corpus file {path}.")
    data = path.read_bytes()
    if revision is None:
        return data
    pinned = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(directory),
            "cat-file",
            "blob",
            f"{revision}:{relative.as_posix()}",
        ],
        timeout=20,
        env=os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )
    # Existing Windows upstream checkouts may convert LF to CRLF.
    if data != pinned and data.replace(b"\r\n", b"\n") != pinned:
        raise CorpusError(f"Corpus file differs from its pinned Git blob: {path}.")
    return pinned


def pinned_sources(
    root: Path,
) -> tuple[list[tuple[DocumentRef, str]], list[SourceFile], dict[str, bytes]]:
    sources, files, notices = [], [], {}
    for corpus in CORPORA:
        directory = root / corpus.source
        revision = corpus.revision if (directory / ".git").exists() else None
        if revision is not None and git(directory, "rev-parse", "HEAD") != revision:
            raise CorpusError(f"Expected checkout {revision} at {directory}.")
        selected, _ = discover_files(directory, corpus)
        if len(selected) != SOURCE_COUNTS[corpus.source]:
            raise CorpusError(f"Unexpected source file inventory for {corpus.source}.")
        for path in selected:
            raw = _source_bytes(path, directory, revision)
            ref = DocumentRef(
                source=corpus.source,
                revision=corpus.revision,
                path=path.relative_to(directory).as_posix(),
            )
            sources.append(
                (ref, raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n"))
            )
            files.append(SourceFile(document=ref, sha256=sha256(raw).hexdigest()))
        license_text = _source_bytes(directory / "LICENSE.md", directory, revision)
        if sha256(license_text).hexdigest() != LICENSE_SHA256[corpus.source]:
            raise CorpusError(
                f"Upstream license checksum mismatch for {corpus.source}."
            )
        notices[f"notices/{corpus.source}-LICENSE.md"] = license_text
    inventory = [entry.model_dump(mode="json") for entry in files]
    if sha256(canonical_json(inventory)).hexdigest() != CORPUS_SHA256:
        raise CorpusError(
            "The corpus paths or file bytes differ from the pinned inputs."
        )
    return sources, files, notices


def verify_checkout(directory: Path, corpus: Corpus) -> None:
    if not (directory / ".git").is_dir():
        raise CorpusError(
            f"Missing upstream Git checkout at {directory}. Restore the archived checkout "
            "or fetch it into an empty archive directory with --fetch-upstream."
        )
    if git(directory, "rev-parse", "HEAD") != corpus.revision:
        raise CorpusError(f"Expected checkout {corpus.revision} at {directory}.")
    if git(directory, "status", "--porcelain", "--untracked-files=all"):
        raise CorpusError(f"Corpus checkout has local changes at {directory}.")


def acquire_corpus(root: Path, corpus: Corpus) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    destination = root / corpus.source
    if not destination.exists():
        with TemporaryDirectory(dir=root) as staging:
            checkout = Path(staging) / corpus.source
            checkout.mkdir()
            git(checkout, "init", "--quiet")
            git(checkout, "remote", "add", "origin", corpus.url)
            git(
                checkout,
                "fetch",
                "--quiet",
                "--depth=1",
                "origin",
                corpus.ref or corpus.revision,
            )
            git(checkout, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            verify_checkout(checkout, corpus)
            checkout.rename(destination)
    verify_checkout(destination, corpus)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the bundled OWASP corpus.")
    parser.add_argument(
        "--fetch-upstream",
        type=Path,
        metavar="ARCHIVE_CORPUS_ROOT",
        help="Fetch complete upstream snapshots into a separate research directory.",
    )
    args = parser.parse_args()
    if args.fetch_upstream is None:
        pinned_sources(CORPUS_ROOT)
    for corpus in CORPORA:
        path = (
            CORPUS_ROOT / corpus.source
            if args.fetch_upstream is None
            else acquire_corpus(args.fetch_upstream, corpus)
        )
        print(
            json.dumps(
                {
                    "event": "corpus_ready",
                    "source": corpus.source,
                    "url": corpus.url,
                    "revision": corpus.revision,
                    "ref": corpus.ref,
                    "license": corpus.license,
                    "path": str(path),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
