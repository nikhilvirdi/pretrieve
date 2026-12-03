"""Verify the serving artifact against frozen development retrieval and generation records."""

import json
from pathlib import Path

from app.lexical.retrieval import LexicalRetriever
from app.lexical.tokenization import words
from app.llm.answer import PROMPT, AnswerDraft, prepare_generation, render_answer
from eval.candidate_pool import words as frozen_words
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import StaticRetriever
from eval.static_retrieval.common import development, offline, read_checkpoint

ROOT = Path("eval/results")
ARCHIVED = ROOT / "retrieval-study/c-frozen"


def compare(frozen, serving, question):
    assert list(words(question)) == list(frozen_words(question))
    expected = frozen.retrieve(question)
    result = serving.retrieve(question)
    assert result.child_ranking == expected.child_ranking
    assert result.parent_ranking == expected.parent_ranking
    assert result.documents == tuple(expected.documents)
    assert result.tokens == sum(
        doc.metadata["context_tokens"] for doc in expected.documents
    )
    return result


def main():
    offline()
    decision = read_checkpoint(ROOT / "rag-reliability/h-recommendation/manifest.json")
    assert (
        PROMPT.invoke({"context": ""}).messages[0].content
        == decision["generation"]["system_prompt"]
    )
    assert AnswerDraft.model_json_schema() == decision["generation"]["response_schema"]
    frozen = StaticRetriever.open(config_path=ARCHIVED / "selected.json")
    serving = LexicalRetriever.open(Path("build/lexical/pretrieve-v1.zip"))
    development_cases = {}
    generation_cases = {}
    validated_outputs = 0
    for key, query in sorted(development().dataset.queries.items()):
        result = compare(frozen, serving, query.question)
        row = read_checkpoint(ARCHIVED / "queries" / f"{key}.json.gz")
        assert result.tokens == row["context_tokens"], key
        assert [doc.id for doc in result.documents] == row["final_ids"], key
        assert list(map(list, result.child_ranking)) == row["child_ranking"], key
        assert list(map(list, result.parent_ranking)) == row["parent_ranking"], key
        development_cases[key] = {
            "child_count": len(result.child_ranking),
            "parent_count": len(result.parent_ranking),
            "context_tokens": result.tokens,
            "passage_ids": row["final_ids"],
        }
        fixture = (
            ROOT
            / "rag-reliability/d-generation/rows"
            / f"{key}-frozen-bm25-control.json"
        )
        if fixture.exists():
            archived = read_checkpoint(fixture)
            prepared = prepare_generation(query.question, result.documents)
            assert (
                content_fingerprint(prepared.context) == archived["request_sha256"]
            ), key
            assert [source.model_dump() for source in prepared.sources] == archived[
                "source_map"
            ], key
            if archived["validated"] is not None:
                allowed = [source.citation_id for source in prepared.sources]
                draft = AnswerDraft.model_validate(
                    archived["raw"], context={"citation_ids": allowed}
                )
                assert draft.model_dump() == archived["validated"], key
                assert render_answer(draft).answer == archived["answer"], key
                validated_outputs += 1
            generation_cases[key] = archived["request_sha256"]
    edge_cases = (
        "entropy entropy ENTROPY",
        "v5.0.0-2.3.1",
        "zzqvlexicalparityzzz",
        "?!",
    )
    for question in edge_cases:
        compare(frozen, serving, question)
    for retriever in (frozen, serving):
        try:
            retriever.retrieve(" \t")
        except ValueError:
            pass
        else:
            raise AssertionError("Whitespace-only input accepted")
    assert len(development_cases) == 50
    assert len(generation_cases) == 10
    print(
        json.dumps(
            {
                "index_version": serving.version,
                "development": development_cases,
                "generation_request_sha256": generation_cases,
                "validated_archived_outputs": validated_outputs,
                "prompt_and_schema_match": True,
                "edge_cases": [*edge_cases, "whitespace-only query"],
                "score_tolerance": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
