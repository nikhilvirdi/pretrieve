from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_local_defaults() -> None:
    settings = Settings()

    assert str(settings.qdrant_url) == "http://127.0.0.1:6333/"
    assert str(settings.redis_url) == "redis://localhost:6379/0"
    assert str(settings.langfuse_host) == "https://cloud.langfuse.com/"
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None


def test_environment_overrides_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(
        "QDRANT_URL=http://dotenv-qdrant:6333\n"
        "REDIS_URL=redis://dotenv-redis:6379\n"
        "LANGFUSE_HOST=https://dotenv.example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("REDIS_URL", "redis://redis:6379")

    settings = Settings()

    assert str(settings.qdrant_url) == "http://qdrant:6333/"
    assert str(settings.redis_url) == "redis://redis:6379/0"
    assert str(settings.langfuse_host) == "https://dotenv.example/"


def test_blank_credentials_are_optional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=dotenv-test-value\nGROQ_API_KEY=\n"
        "LANGFUSE_PUBLIC_KEY=\nLANGFUSE_SECRET_KEY=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "")

    settings = Settings()

    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("QDRANT_URL", "not-a-url"),
        ("REDIS_URL", "https://localhost:6379"),
        ("LANGFUSE_HOST", "ftp://localhost"),
    ],
)
def test_invalid_url_is_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        Settings()


@pytest.mark.parametrize(
    "name",
    ["GEMINI_API_KEY", "GROQ_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"],
)
def test_credentials_are_redacted(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    value = "credential-redaction-test"
    monkeypatch.setenv(name, value)

    settings = Settings()

    credential = getattr(settings, name.lower())
    assert credential.get_secret_value() == value
    assert value not in repr(settings)
    assert value not in str(settings)
    assert value not in settings.model_dump_json()
