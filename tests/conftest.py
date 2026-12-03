import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from app import main
from app.config import Settings
from app.lexical.models import (
    Child,
    DocumentRef,
    IndexPayload,
    Parent,
    RetrievalConfig,
    Span,
    digest,
)
from app.lexical.ranking import term_statistics
from app.lexical.retrieval import LexicalRetriever
from app.lexical.sources import CORPORA
from app.llm.answer import GeneratedAnswer
from app.serving_config import ServingSettings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if (
            name.lower() in ServingSettings.model_fields
            or name.lower() in Settings.model_fields
        ):
            monkeypatch.delenv(name)


@pytest.fixture
def lexical_index():
    source = CORPORA[0]
    ref = DocumentRef(
        source=source.source,
        revision=source.revision,
        path="5.0/en/0x11-V2-Validation-and-Business-Logic.md",
    )
    parents = tuple(
        Parent(
            id=f"00000000-0000-5000-8000-{number:012d}",
            document=ref,
            span=Span(start=0, end=7, sha256=digest("Excerpt")),
            body="Excerpt",
            heading="Example control",
            prefix="",
            tokens=tokens,
        )
        for number, tokens in enumerate((450, 450, 450, 100), 1)
    )
    children = tuple(
        Child(
            id=f"00000000-0000-5000-9000-{number:012d}",
            parent_id=parents[index].id,
            terms=terms,
        )
        for number, (index, terms) in enumerate(
            (
                (0, (("control", 1),)),
                (0, (("control", 1),)),
                (1, (("control", 1),)),
                (2, (("control", 1),)),
                (3, (("another", 1),)),
            ),
            1,
        )
    )
    frequencies, total = term_statistics(children)
    return LexicalRetriever(
        IndexPayload(
            config=RetrievalConfig(),
            children=children,
            parents=parents,
            document_frequencies=tuple(frequencies.items()),
            total_terms=total,
        ),
        "a" * 64,
    )


@pytest.fixture
def serving(monkeypatch, lexical_index):
    monkeypatch.setenv("INFERENCE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    monkeypatch.setattr(main.LexicalRetriever, "open", Mock(return_value=lexical_index))
    generate = Mock(
        return_value=GeneratedAnswer("Use the control. [S1]", ("S1",), False)
    )
    monkeypatch.setattr(
        main, "AnswerGenerator", Mock(return_value=Mock(generate=generate))
    )
    return generate
