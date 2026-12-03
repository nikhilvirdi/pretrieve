import ast
from pathlib import Path

from app.serving_config import ServingSettings

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ONLY = (
    "app.cache",
    "app.classifier",
    "app.config",
    "app.ingestion",
    "app.lexical.build",
    "app.lexical.chunking",
    "app.llm.generator",
    "app.llm.llm_router",
    "app.models.plan",
    "app.models.query",
    "app.observability.historical",
    "app.pipeline",
    "app.planning",
    "app.retriever",
    "eval",
    "langchain",
    "langchain_huggingface",
    "langchain_qdrant",
    "langchain_text_splitters",
    "numpy",
    "qdrant_client",
    "redis",
    "sentence_transformers",
    "tokenizers",
    "torch",
    "transformers",
)


def test_serving_import_graph_excludes_build_and_research_components():
    pending = ["app.main"]
    seen = set()
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        file = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        tree = ast.parse(file.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    raise AssertionError(
                        f"Resolve relative imports in graph check: {file.name}"
                    )
                imported = [
                    node.module,
                    *(f"{node.module}.{item.name}" for item in node.names),
                ]
            elif isinstance(node, ast.Import):
                imported = [item.name for item in node.names]
            else:
                continue
            for name in imported:
                assert not any(
                    name == prefix or name.startswith(f"{prefix}.")
                    for prefix in RESEARCH_ONLY
                ), (module, name)
                if (
                    name.startswith("app.")
                    and ROOT.joinpath(*name.split(".")).with_suffix(".py").is_file()
                ):
                    pending.append(name)


def test_serving_ignores_obsolete_research_environment(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "unconfigured historical service")
    monkeypatch.setenv("REDIS_URL", "invalid historical address")
    monkeypatch.setenv("PLANNER_GROQ_ONLY", "true")
    monkeypatch.setenv("INFERENCE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    settings = ServingSettings()
    assert settings.inference_profile().primary.model == "openai/gpt-oss-120b"
    assert {"qdrant_url", "redis_url", "planner_groq_only"}.isdisjoint(
        type(settings).model_fields
    )
