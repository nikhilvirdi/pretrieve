"""Historical generation adapter for archived entry points."""

import logging
from functools import cache
from time import perf_counter

from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from app.config import InferenceProfile, Settings
from app.llm.answer import (
    CITATION as CITATION,
)
from app.llm.answer import (
    INSUFFICIENT_CONTEXT as INSUFFICIENT_CONTEXT,
)
from app.llm.answer import (
    PROMPT as PROMPT,
)
from app.llm.answer import (
    AnswerDraft as AnswerDraft,
)
from app.llm.answer import (
    GeneratedAnswer as GeneratedAnswer,
)
from app.llm.answer import (
    GenerationInput as GenerationInput,
)
from app.llm.answer import (
    invoke_generation,
)
from app.llm.answer import (
    prepare_generation as prepare_generation,
)
from app.llm.answer import (
    render_answer as render_answer,
)
from app.llm.llm_router import Provider, RoutedOutput, build_structured_router
from app.models.answer import SourceReference
from app.request_limits import QueryDeadlineExceeded, inference_profile

LOGGER = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    pass


@cache
def _generation_chain(
    provider: Provider | None = None,
    *,
    profile: InferenceProfile | None = None,
) -> Runnable[dict[str, str], RoutedOutput[AnswerDraft]]:
    return PROMPT | build_structured_router(
        profile or Settings(),
        AnswerDraft,
        operation="generation",
        max_output_tokens=768,
        provider=provider,
    )


def generate_answer(
    query: str, documents: list[Document], *, provider: Provider | None = None
) -> tuple[str, list[SourceReference]]:
    if not documents:
        LOGGER.info("generation_skipped", extra={"reason": "no_documents"})
        return INSUFFICIENT_CONTEXT, []

    started = perf_counter()
    try:
        request = prepare_generation(query, documents)
        profile = inference_profile()
        chain = (
            _generation_chain(profile=profile)
            if profile
            else _generation_chain(provider)
        )
        draft, used_provider = invoke_generation(chain, request)
    except QueryDeadlineExceeded:
        raise
    except Exception:
        LOGGER.warning(
            "generation_failed",
            extra={"duration_ms": round((perf_counter() - started) * 1000, 2)},
        )
        raise GenerationError("Answer generation failed.") from None

    LOGGER.info(
        "generation_complete",
        extra={
            "provider": used_provider,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "insufficient_context": draft.insufficient_context,
        },
    )
    return render_answer(draft).answer, list(request.sources)
