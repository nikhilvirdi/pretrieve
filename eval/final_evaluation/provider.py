"""Single-flight Free-plan inference with durable reservations and local usage logs."""

import json
from datetime import UTC, datetime
from time import perf_counter, sleep, time

from groq import DefaultHttpxClient, Groq
from langsmith import tracing_context

from app.classifier.classifier import PROMPT as CLASSIFIER
from app.config import Settings
from app.models.plan import Classification, Plan, PlanDecision, QueryType, SearchMode
from app.observability.tracing import (
    HTTP_HOOKS,
    capture_observations,
    provider_attempt,
    query_trace,
)
from app.planning.planner import PROMPT as PLANNER
from eval.final_evaluation.protocol import (
    DAILY_RESERVE,
    MAX_REQUESTS,
    MINUTE_RESERVE,
    OUTPUT,
)
from eval.rag_reliability.generation import messages, render, schema, validate_output
from eval.rag_reliability.live import MODEL
from eval.static_retrieval.common import checkpoint, read_checkpoint


class Inference:
    def __init__(self, directory=OUTPUT / "provider", *, free_confirmed: bool):
        settings = Settings()
        if (
            not free_confirmed
            or settings.groq_model != MODEL
            or not settings.groq_api_key
        ):
            raise ValueError(
                "Expected user-confirmed configured Groq Free plan and frozen model."
            )
        self.directory = directory
        self.http = DefaultHttpxClient(event_hooks=HTTP_HOOKS, follow_redirects=False)
        self.client = Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=20,
            max_retries=0,
            http_client=self.http,
        )
        self.usage = {}
        self.blocked = None
        for path in sorted(directory.glob("*-reserved.json")):
            key = path.name.removesuffix("-reserved.json")
            reservation = read_checkpoint(path)
            result = self.read(key)
            self.usage[key] = self.window_record(reservation, result)
        # A new invocation may resume after an externally resolved quota issue.
        # Saved failed requests are immutable and are not reissued.

    def close(self):
        self.client.close()

    def read(self, key):
        path = self.directory / f"{key}.json"
        return read_checkpoint(path) if path.exists() else None

    @staticmethod
    def window_record(reservation, result):
        actual = (result or {}).get("usage", {}).get("total")
        return reservation["time"], actual if actual is not None else reservation[
            "tokens"
        ]

    def models(self):
        listed = self.client.models.list()
        return MODEL in {model.id for model in listed.data}

    def throttle(self, estimate):
        if estimate > MINUTE_RESERVE:
            return "above_projected_window"
        while True:
            now = time()
            day = sum(
                tokens for stamp, tokens in self.usage.values() if now - stamp < 86_400
            )
            if day + estimate > DAILY_RESERVE:
                return "daily_budget"
            minutes = sorted(
                (stamp, tokens)
                for stamp, tokens in self.usage.values()
                if now - stamp < 61
            )
            if (
                sum(tokens for _, tokens in minutes) + estimate <= MINUTE_RESERVE
                and len(minutes) < 27
            ):
                return None
            sleep(max(0.05, min(5, minutes[0][0] + 61 - now)))

    def invoke(self, key, stage, prompt, output, parse, cap):
        if (archived := self.read(key)) is not None:
            return archived
        if key in self.usage:
            return {
                "failure": "interrupted_with_reserved_call",
                "attempted": True,
                "usage": {},
                "duration_ms": None,
            }
        if self.blocked or len(self.usage) >= MAX_REQUESTS:
            return {
                "failure": self.blocked or "request_budget",
                "attempted": False,
                "usage": {},
                "duration_ms": None,
            }

        wire = [
            {"role": role, "content": item.content}
            for role, item in zip(("system", "user"), prompt.to_messages(), strict=True)
        ]
        projected = (
            sum(len(entry["content"].encode()) for entry in wire) // 3 + 120 + cap
        )
        wait_started = perf_counter()
        if problem := self.throttle(projected):
            self.blocked = problem
            return {
                "failure": problem,
                "attempted": False,
                "usage": {},
                "duration_ms": None,
            }
        waited = (perf_counter() - wait_started) * 1000
        reservation = {"time": time(), "tokens": projected, "stage": stage}
        checkpoint(self.directory / f"{key}-reserved.json", reservation)
        self.usage[key] = self.window_record(reservation, None)
        raw, parsed, usage, headers = None, None, {}, {}
        failure, status, signature = None, None, None
        started = perf_counter()
        with (
            tracing_context(enabled=False),
            query_trace(None),
            capture_observations() as observations,
        ):
            with provider_attempt("groq", MODEL, stage, False) as (observation, _):
                try:
                    response = self.client.chat.completions.with_raw_response.create(
                        model=MODEL,
                        messages=wire,
                        temperature=0,
                        reasoning_effort="low",
                        max_completion_tokens=cap,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": output.__name__,
                                "strict": True,
                                "schema": output.model_json_schema(),
                            },
                        },
                    )
                    status = response.status_code
                    headers = {
                        name: value
                        for name, value in response.headers.items()
                        if name.startswith("x-ratelimit-") or name == "retry-after"
                    }
                    value = response.parse()
                    signature = value.system_fingerprint
                    if value.usage:
                        usage = {
                            "input": value.usage.prompt_tokens,
                            "output": value.usage.completion_tokens,
                            "total": value.usage.total_tokens,
                        }
                    raw = value.choices[0].message.content
                    parsed = parse(json.loads(raw))
                except Exception as error:
                    status = getattr(error, "status_code", None) or status
                    failure = type(error).__name__
                    observation.failure = failure
        duration = (perf_counter() - started) * 1000
        row = {
            "attempted": True,
            "stage": stage,
            "raw": raw,
            "validated": parsed.model_dump(mode="json") if parsed is not None else None,
            "answer": render(parsed)
            if stage == "generation" and parsed is not None
            else None,
            "usage": usage,
            "duration_ms": duration,
            "throttle_ms": waited,
            "model": MODEL,
            "provider": "groq",
            "system_fingerprint": signature,
            "status": status,
            "failure": failure,
            "rate_headers": headers,
            "retries": 0,
            "fallback": False,
            "observation": observations[0],
        }
        checkpoint(self.directory / f"{key}.json", row)
        self.usage[key] = self.window_record(reservation, row)
        if status in (401, 403, 404, 429):
            self.blocked = f"provider_http_{status}"
        return row

    def classify(self, key, question):
        return self.invoke(
            key,
            "classification",
            CLASSIFIER.invoke({"query": question}),
            Classification,
            Classification.model_validate,
            256,
        )

    def plan(self, key, kind, question):
        def validate(data):
            decision = PlanDecision.model_validate(data)
            if decision.search_mode is SearchMode.HYBRID:
                raise ValueError("Inexecutable plan.")
            return Plan(
                query_type=QueryType(kind),
                created_at=datetime.now(UTC),
                **decision.model_dump(),
            )

        return self.invoke(
            key,
            "planning",
            PLANNER.invoke({"query_type": kind, "query": question}),
            PlanDecision,
            validate,
            256,
        )

    def generate(self, key, request):
        return self.invoke(
            key,
            "generation",
            messages("control", request),
            schema("control"),
            lambda value: validate_output("control", value, request),
            768,
        )
