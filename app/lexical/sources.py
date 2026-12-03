from dataclasses import dataclass
from pathlib import Path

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
