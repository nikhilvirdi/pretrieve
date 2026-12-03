import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.lexical.sources import CORPORA

type Source = Literal["asvs", "cheatsheets"]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PassageID = Annotated[
    str, StringConstraints(pattern=r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$")
]
Positive = Annotated[int, Field(strict=True, gt=0)]
TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BUILD_VERSIONS = {"transformers": "5.24.1", "tokenizers": "0.23.3"}
SOURCE_REVISIONS = {corpus.source: corpus.revision for corpus in CORPORA}


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def is_source_path(path: str, source: str) -> bool:
    corpus = next(item for item in CORPORA if item.source == source)
    parsed = PurePosixPath(path)
    return (
        parsed.as_posix() == path
        and not {"..", ".git"}.intersection(parsed.parts)
        and "\\" not in path
        and ":" not in path
        and parsed.is_relative_to(corpus.markdown_root)
        and re.fullmatch(corpus.filename_pattern, parsed.name) is not None
    )


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class RetrievalConfig(FrozenModel):
    version: Literal[1] = 1
    algorithm: Literal["bm25"] = "bm25"
    source_revisions: dict[Source, str] = Field(
        default_factory=lambda: dict(SOURCE_REVISIONS)
    )
    tokenizer_model: Literal["sentence-transformers/all-MiniLM-L6-v2"] = TOKENIZER_MODEL
    tokenizer_revision: Literal["1110a243fdf4706b3f48f1d95db1a4f5529b4d41"] = (
        TOKENIZER_REVISION
    )
    child_pack_target: Literal[180] = 180
    child_content_limit: Literal[254] = 254
    parent_target: Literal[450] = 450
    lexical_tokenizer: Literal["casefolded_words"] = "casefolded_words"
    bm25_k1: Literal[1.5] = 1.5
    bm25_b: Literal[0.75] = 0.75
    bm25_negative_idf_fraction: Literal[0.25] = 0.25
    candidate_children: Literal[20] = 20
    top_k: Literal[8] = 8
    context_token_cap: Literal[1200] = 1200

    @field_validator("source_revisions")
    @classmethod
    def require_pins(cls, value: dict[str, str]) -> dict[str, str]:
        if value != SOURCE_REVISIONS:
            raise ValueError("Corpus revisions differ from the frozen configuration.")
        return value


class DocumentRef(FrozenModel):
    source: Source
    revision: str
    path: str

    @model_validator(mode="after")
    def validate_source(self) -> "DocumentRef":
        if self.revision != SOURCE_REVISIONS[self.source] or not is_source_path(
            self.path, self.source
        ):
            raise ValueError("Invalid pinned source reference.")
        return self


class Span(FrozenModel):
    start: Annotated[int, Field(strict=True, ge=0)]
    end: Positive
    sha256: Digest


@dataclass(frozen=True)
class Passage:
    id: str
    document: DocumentRef
    span: Span
    body: str
    heading: str
    prefix: str = ""

    @property
    def text(self) -> str:
        return self.prefix + self.body


class Parent(FrozenModel):
    id: PassageID
    document: DocumentRef
    span: Span
    body: str
    heading: Annotated[str, Field(min_length=1)]
    prefix: str
    tokens: Positive

    @property
    def text(self) -> str:
        return self.prefix + self.body

    @model_validator(mode="after")
    def verify_text(self) -> "Parent":
        if self.span.end - self.span.start != len(
            self.body
        ) or self.span.sha256 != digest(self.body):
            raise ValueError("Parent source span does not match its text.")
        return self


class Child(FrozenModel):
    id: PassageID
    parent_id: PassageID
    terms: tuple[tuple[str, Positive], ...]


class IndexPayload(FrozenModel):
    config: RetrievalConfig
    children: tuple[Child, ...]
    parents: tuple[Parent, ...]
    document_frequencies: tuple[tuple[str, Positive], ...]
    total_terms: Positive


class SourceFile(FrozenModel):
    document: DocumentRef
    sha256: Digest


class FileDigest(FrozenModel):
    sha256: Digest
    size: Positive


class Manifest(FrozenModel):
    schema_version: Literal[1]
    files: dict[str, FileDigest]
    corpus_files: tuple[SourceFile, ...]
    tokenizer_runtime: dict[str, str]
