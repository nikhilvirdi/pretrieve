import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

CORPUS_ROOT = Path(__file__).resolve().parents[2] / "data" / "corpus"


@dataclass(frozen=True)
class Corpus:
    source: str
    url: str
    revision: str
    markdown_root: str
    filename_pattern: str
    ref: str | None = None
    license: str = "CC-BY-SA-4.0"


CORPORA = (
    Corpus(
        source="asvs",
        url="https://github.com/OWASP/ASVS",
        revision="5cf9b032440be53ce345ab3c130fda46ba1ce7a2",
        markdown_root="5.0/en",
        filename_pattern=r"0x[0-9]+-(?:V[0-9]+-.+|Appendix-[ACD]_.+)\.md",
        ref="refs/tags/v5.0.0_release",
    ),
    Corpus(
        source="cheatsheets",
        url="https://github.com/OWASP/CheatSheetSeries",
        revision="f9bd7a92563e79f8e2e5c5da727ca0929fe4cd89",
        markdown_root="cheatsheets",
        filename_pattern=r".+_Cheat_Sheet\.md",
    ),
)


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


def verify_checkout(directory: Path, corpus: Corpus) -> None:
    if not (directory / ".git").is_dir():
        raise CorpusError(
            f"Missing Git checkout at {directory}. Run uv run python -m app.ingestion.corpus."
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
    for corpus in CORPORA:
        path = acquire_corpus(CORPUS_ROOT, corpus)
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
