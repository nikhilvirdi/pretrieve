from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_QUESTION_LENGTH = 1000


def require_utf8(value: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Text must contain valid Unicode.") from None


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must contain non-whitespace text.")
        require_utf8(value)
        return value


class SourceReference(BaseModel):
    citation_id: str
    source: Literal["asvs", "cheatsheets"]
    file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
