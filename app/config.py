"""Historical application settings for the research entry points."""

from pydantic import HttpUrl, RedisDsn

from app.serving_config import (
    GEMINI_MODEL as GEMINI_MODEL,
)
from app.serving_config import (
    GROQ_MODELS as GROQ_MODELS,
)
from app.serving_config import (
    InferenceEndpoint as InferenceEndpoint,
)
from app.serving_config import (
    InferenceProfile as InferenceProfile,
)
from app.serving_config import (
    Provider as Provider,
)
from app.serving_config import (
    ServingSettings as ServingSettings,
)


class Settings(ServingSettings):
    groq_model: str | None = None
    planner_groq_only: bool = False
    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    redis_url: RedisDsn = RedisDsn("redis://localhost:6379")

    def inference_profile(self) -> InferenceProfile | None:
        profile = super().inference_profile()
        if profile is not None and self.planner_groq_only:
            raise ValueError(
                "The legacy planner override cannot be used with an API inference profile."
            )
        return profile
