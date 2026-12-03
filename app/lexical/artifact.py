import json
import os
import stat
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZlibError

from app.lexical.models import BUILD_VERSIONS, IndexPayload, Manifest, RetrievalConfig
from app.lexical.tokenization import MODEL_CARD, TOKENIZER_FILES, verify_tokenizer_file

INDEX_MEMBER = "index.json"
MANIFEST_MEMBER = "manifest.json"
NOTICE_MEMBERS = frozenset(
    {
        "notices/attribution.txt",
        "notices/asvs-LICENSE.md",
        "notices/cheatsheets-LICENSE.md",
        "notices/tokenizer-model-card.md",
        "notices/tokenizer-LICENSE.txt",
    }
)
MEMBERS = NOTICE_MEMBERS | {
    INDEX_MEMBER,
    *(f"tokenizer/{name}" for name in TOKENIZER_FILES),
}
MAX_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
MANIFEST_SHA256 = "7ad53242ec5f4f8c4bc7e7669402ece3eaeb4fa886c7d1eb7f760f6337e9ee41"
CORPUS_SHA256 = "27f0efeefbfb82db5d95a06f5e2d79f100a6b05f8c77f7774b5f2db3250ca04c"
INDEX_SHA256 = "aee1e4fa0b25e92e85e86c78e87232ca5631d0f26cf1b3aae77a66a1a107a7e5"
APACHE_LICENSE_SHA256 = (
    "624b030fd62b8b989dd502d5bb6322cbc0dbb524ab9c9708f32efe33d7275735"
)


class IndexUnavailable(RuntimeError):
    def __init__(self, message: str, *, reason: str = "invalid_index"):
        self.reason = reason
        super().__init__(message)


def _regular_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _open_artifact_file(path: Path) -> BinaryIO:
    if not _regular_file(path.lstat()):
        raise IndexUnavailable(
            "The index path must name a regular file.", reason="invalid_index_path"
        )
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(path, flags), "rb")


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def open_artifact(path: Path) -> tuple[IndexPayload, str]:
    try:
        with _open_artifact_file(path) as stream:
            info = os.fstat(stream.fileno())
            if not _regular_file(info) or not 0 < info.st_size <= MAX_ARCHIVE_BYTES:
                raise IndexUnavailable(
                    "The lexical artifact file is invalid or too large."
                )
            return _read_artifact(stream)
    except FileNotFoundError as error:
        raise IndexUnavailable(
            "The lexical index file is missing.", reason="missing_index"
        ) from error
    except (BadZipFile, ValueError, ZlibError, EOFError) as error:
        raise IndexUnavailable("The lexical index could not be verified.") from error
    except OSError as error:
        raise IndexUnavailable(
            "The lexical index could not be opened.", reason="index_io_error"
        ) from error


def _read_artifact(stream: BinaryIO) -> tuple[IndexPayload, str]:
    with ZipFile(stream) as archive:
        entries = archive.infolist()
        if (
            len(entries) != len(MEMBERS) + 1
            or {entry.filename for entry in entries} != MEMBERS | {MANIFEST_MEMBER}
            or sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES
            or any(
                entry.flag_bits & 1
                or entry.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                for entry in entries
            )
        ):
            raise ValueError("Invalid lexical artifact inventory.")
        manifest_bytes = archive.read(MANIFEST_MEMBER)
        if sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
            raise ValueError("The lexical manifest does not match the pinned artifact.")
        manifest = Manifest.model_validate_json(manifest_bytes)
        if (
            manifest.files.keys() != MEMBERS
            or manifest.tokenizer_runtime != BUILD_VERSIONS
        ):
            raise ValueError("Invalid lexical manifest inventory.")
        data = {}
        for name, entry in manifest.files.items():
            member = archive.read(name)
            if len(member) != entry.size or sha256(member).hexdigest() != entry.sha256:
                raise ValueError("Lexical artifact member failed its checksum.")
            data[name] = member
        for name in TOKENIZER_FILES:
            verify_tokenizer_file(name, data[f"tokenizer/{name}"])
        if sha256(data["notices/tokenizer-model-card.md"]).hexdigest() != MODEL_CARD:
            raise ValueError(
                "Tokenizer attribution does not match the pinned model card."
            )
        if (
            manifest.files["notices/tokenizer-LICENSE.txt"].sha256
            != APACHE_LICENSE_SHA256
        ):
            raise ValueError("Tokenizer license does not match the pinned text.")
        if manifest.files[INDEX_MEMBER].sha256 != INDEX_SHA256:
            raise ValueError(
                "The serving index does not match the frozen corpus index."
            )
        corpus_files = [
            entry.model_dump(mode="json") for entry in manifest.corpus_files
        ]
        if sha256(canonical_json(corpus_files)).hexdigest() != CORPUS_SHA256:
            raise ValueError(
                "The source file inventory does not match the pinned inputs."
            )
        payload = IndexPayload.model_validate_json(data[INDEX_MEMBER])
        if payload.config != RetrievalConfig():
            raise ValueError("Lexical configuration is not compatible.")
        sources = [entry.document for entry in manifest.corpus_files]
        keys = {(ref.source, ref.path) for ref in sources}
        if (
            len(sources) != 162
            or len(keys) != len(sources)
            or {ref.source for ref in sources} != {"asvs", "cheatsheets"}
        ):
            raise ValueError("Lexical corpus manifest is incomplete.")
        if any(
            (parent.document.source, parent.document.path) not in keys
            for parent in payload.parents
        ):
            raise ValueError("Parent source is missing from the corpus manifest.")
        return payload, MANIFEST_SHA256
