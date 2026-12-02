from pydantic import HttpUrl, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_parse_none_str="",
        extra="ignore",
        hide_input_in_errors=True,
    )

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    planner_groq_only: bool = False
    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    redis_url: RedisDsn = RedisDsn("redis://localhost:6379")
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: HttpUrl = HttpUrl("https://cloud.langfuse.com")
    langfuse_tracing_enabled: bool = True
