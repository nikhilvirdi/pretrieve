from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type Provider = Literal["gemini", "groq"]
GEMINI_MODEL = "gemini-3.5-flash"
GROQ_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})


@dataclass(frozen=True)
class InferenceEndpoint:
    provider: Provider
    model: str
    key: SecretStr


@dataclass(frozen=True)
class InferenceProfile:
    primary: InferenceEndpoint
    fallback: InferenceEndpoint | None
    timeout: float
    retries: int


class ServingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_parse_none_str="",
        extra="ignore",
        hide_input_in_errors=True,
    )

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str | None = "openai/gpt-oss-120b"
    inference_provider: Provider | None = None
    inference_fallback_provider: Provider | None = None
    gemini_model: Literal["gemini-3.5-flash"] = GEMINI_MODEL
    inference_timeout_seconds: float = Field(default=12.0, ge=0.05, le=60)
    inference_retries: int = Field(default=0, ge=0, le=2)
    query_body_bytes: int = Field(default=16_384, ge=256, le=65_536)
    query_concurrency: int = Field(default=4, ge=1, le=32)
    query_deadline_seconds: float = Field(default=30.0, ge=0.05, le=120)
    query_body_timeout_seconds: float = Field(default=5.0, ge=0.05, le=30)
    lexical_index_path: Path = Path("build/lexical/pretrieve-v1.zip")
    log_level: Literal["INFO", "WARNING", "ERROR"] = "INFO"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: HttpUrl = HttpUrl("https://cloud.langfuse.com")
    langfuse_tracing_enabled: bool = False

    def _endpoint(self, provider: Provider) -> InferenceEndpoint:
        if provider == "gemini":
            key, model = self.gemini_api_key, self.gemini_model
        else:
            key, model = self.groq_api_key, self.groq_model
            if model not in GROQ_MODELS:
                raise ValueError(
                    "The selected Groq provider requires a supported model."
                )
        if key is None or not key.get_secret_value().strip():
            raise ValueError(f"The selected {provider} provider requires an API key.")
        return InferenceEndpoint(provider, model, key)

    def inference_profile(self) -> InferenceProfile | None:
        primary, fallback = self.inference_provider, self.inference_fallback_provider
        if primary is None:
            if fallback is not None:
                raise ValueError(
                    "Select a primary inference provider before configuring fallback."
                )
            return None
        if primary == fallback:
            raise ValueError(
                "The inference fallback must differ from the primary provider."
            )
        return InferenceProfile(
            self._endpoint(primary),
            self._endpoint(fallback) if fallback is not None else None,
            self.inference_timeout_seconds,
            self.inference_retries,
        )

    @model_validator(mode="after")
    def validate_inference(self) -> "ServingSettings":
        self.inference_profile()
        return self
