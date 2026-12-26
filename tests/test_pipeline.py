from __future__ import annotations

from typing import Any, cast

import anthropic
import pytest

from asx_grounded import pipeline
from asx_grounded.agent import verify_citations as verify_module
from asx_grounded.agent.generate import GenerationResult
from asx_grounded.agent.verify_citations import Support, verify_citations
from asx_grounded.models import RetrievedChunk
from asx_grounded.pipeline import PipelineResult, answer_question
from asx_grounded.retrieval.filters import MetadataFilter
from asx_grounded.retrieval.hybrid import HybridRetriever, RetrievalResult
from asx_grounded.retrieval.rerank import CrossEncoderReranker
from tests.conftest import make_retrieved

GROUNDED = "CBA declared a dividend of $2.40 per share [CBA_001:3]."
API_ERROR = "<raise>"
UNGROUNDED = "CBA declared a dividend of $2.40 per share."


class FakeRetriever:
    known_codes = frozenset({"CBA"})

    def __init__(self, chunks: list[RetrievedChunk], degraded_reason: str | None = None) -> None:
        self.result = RetrievalResult(chunks, degraded_reason)

    def search(self, query: str, k: int | None = None, mfilter: MetadataFilter | None = None) -> RetrievalResult:
        return self.result

    def page_url(self, chunk_id: str) -> str:
        return f"https://www.asx.com.au/{chunk_id}"


class FakeReranker:
    def __init__(self, keep: bool = True) -> None:
        self.keep = keep
        self.top_k: int | None = None

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        self.top_k = top_k
        return candidates if self.keep else []


def _chunk() -> RetrievedChunk:
    r = make_retrieved("CBA_001:3", "CBA_001", "A dividend of $2.40 per share.")
    r.chunk.headline = "Dividend announcement"
    r.chunk.page_num = 2
    return r


def _run(
    monkeypatch: pytest.MonkeyPatch,
    texts: list[str],
    retriever: FakeRetriever | None = None,
    reranker: FakeReranker | None = None,
    **kwargs: Any,
) -> tuple[PipelineResult, list[str]]:
    """Run the pipeline with scripted model outputs; returns the outputs left unused."""
    remaining = list(texts)

    def fake_generate(query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        text = remaining.pop(0)
        if text == API_ERROR:
            raise anthropic.APIConnectionError(request=cast(Any, None))
        refused = text.startswith("REFUSE:")
        return GenerationResult(
            text=text,
            refused=refused,
            refusal_reason=text.removeprefix("REFUSE:").strip() if refused else "",
            model="test-model",
            latency_ms=1,
            input_tokens=100,
            output_tokens=10,
        )

    monkeypatch.setattr(pipeline, "generate", fake_generate)
    result = answer_question(
        "What dividend did CBA declare?",
        cast(HybridRetriever, retriever or FakeRetriever([_chunk()])),
        cast(CrossEncoderReranker, reranker or FakeReranker()),
        **kwargs,
    )
    return result, remaining


def test_grounded_answer_has_labelled_linked_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    result, unused = _run(monkeypatch, [GROUNDED, "never used"])
    resp = result.response
    assert unused == ["never used"]
    assert not resp.refused
    assert resp.answer == GROUNDED
    [citation] = resp.citations
    assert citation.asx_page_url == "https://www.asx.com.au/CBA_001:3"
    assert (citation.page_num, citation.headline) == (2, "Dividend announcement")
    assert (result.input_tokens, result.output_tokens) == (100, 10)
    assert [s.chunk.chunk_id for s in result.sources] == ["CBA_001:3"]
    assert {
        "filter",
        "candidates",
        "reranked",
        "fabricated_citations",
        "unsupported_claims",
        "input_tokens",
        "output_tokens",
    } <= resp.retrieval_debug.keys()


@pytest.mark.parametrize("retriever", [FakeRetriever([]), FakeRetriever([_chunk()])])
def test_nothing_relevant_refuses_without_generating(monkeypatch: pytest.MonkeyPatch, retriever: FakeRetriever) -> None:
    result, unused = _run(monkeypatch, ["never used"], retriever, FakeReranker(keep=False))
    assert unused == ["never used"]
    assert result.response.refused
    assert result.response.answer.startswith("REFUSE:")
    assert result.sources == []
    assert result.input_tokens == 0


def test_ungrounded_answer_is_retried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, [UNGROUNDED, GROUNDED])
    assert not result.response.refused
    assert len(result.response.citations) == 1
    assert (result.input_tokens, result.output_tokens) == (200, 20)


def test_ungrounded_twice_is_downgraded_to_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    fabricated = "CBA declared a dividend of $9.99 per share [FAKE_001:0]."
    result, unused = _run(monkeypatch, [UNGROUNDED, fabricated, "never used"])
    resp = result.response
    assert unused == ["never used"]
    assert resp.refused
    assert resp.answer.startswith("REFUSE:")
    assert "9.99" not in resp.answer
    assert resp.refusal_reason
    assert resp.citations == []
    assert resp.retrieval_debug["downgraded_to_refusal"] is True
    assert resp.retrieval_debug["discarded_fabricated_citations"] == ["FAKE_001:0"]
    assert result.input_tokens == 200


def test_model_refusal_is_final_and_carries_no_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    result, unused = _run(monkeypatch, ["REFUSE: Only the record date is given [CBA_001:3].", "never used"])
    assert unused == ["never used"]
    assert result.response.refused
    assert result.response.citations == []


def test_top_k_and_degraded_retrieval_are_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = FakeReranker()
    retriever = FakeRetriever([_chunk()], degraded_reason="could not reach http://internal:6333")
    result, _ = _run(monkeypatch, [GROUNDED], retriever, reranker, top_k=3)
    assert reranker.top_k == 3
    assert result.response.retrieval_debug["vector_search_failed"] is True
    assert "internal" not in str(result.response.retrieval_debug)


FABRICATED = "CBA made a $12bn profit [CBA_009:4]."
UNCITED = "CBA is cutting 5,000 jobs."


def test_problem_sentences_are_removed_or_reported_after_a_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    text = f"{FABRICATED} {UNCITED} {GROUNDED}"
    result, unused = _run(monkeypatch, [text, text, "never used"])
    resp = result.response
    assert unused == ["never used"]
    assert not resp.refused
    assert resp.answer == f"{UNCITED} {GROUNDED}"
    assert resp.uncited_claims == [UNCITED]
    assert [c.chunk_id for c in resp.citations] == ["CBA_001:3"]
    assert resp.retrieval_debug["fabricated_citations"] == ["CBA_009:4"]
    assert resp.retrieval_debug["discarded_fabricated_citations"] == ["CBA_009:4"]
    assert result.input_tokens == 200


def test_a_clean_retry_replaces_a_flawed_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, [f"{FABRICATED} {GROUNDED}", GROUNDED])
    assert result.response.answer == GROUNDED
    assert result.response.uncited_claims == []
    assert result.response.retrieval_debug["fabricated_citations"] == []
    assert result.response.retrieval_debug["discarded_fabricated_citations"] == ["CBA_009:4"]


@pytest.mark.parametrize("retry", [UNGROUNDED, "REFUSE: not sure", f"{UNCITED} {UNCITED} {GROUNDED}", API_ERROR])
def test_a_worse_or_failed_retry_does_not_replace_a_cited_answer(monkeypatch: pytest.MonkeyPatch, retry: str) -> None:
    result, _ = _run(monkeypatch, [f"{UNCITED} {GROUNDED}", retry])
    assert result.response.answer == f"{UNCITED} {GROUNDED}"
    assert result.response.uncited_claims == [UNCITED]
    assert result.response.retrieval_debug["retry_failed"] is (retry == API_ERROR)


def test_failed_retry_of_an_ungrounded_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(anthropic.APIConnectionError):
        _run(monkeypatch, [UNGROUNDED, API_ERROR])


def test_refusal_beats_an_ungrounded_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, [UNGROUNDED, "REFUSE: Only the date is given."])
    assert result.response.refusal_reason == "Only the date is given."
    assert result.response.retrieval_debug["downgraded_to_refusal"] is False


def test_support_check_runs_once_on_the_served_text(monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[str] = []

    def spy(text: str, sources: list[RetrievedChunk], verify_with_llm: bool = False) -> Any:
        if verify_with_llm:
            checked.append(text)
        return verify_citations(text, sources)

    monkeypatch.setattr(pipeline, "verify_citations", spy)
    _run(monkeypatch, [f"{FABRICATED} {GROUNDED}"] * 2, verify_with_llm=True)
    assert checked == [GROUNDED]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Keep. Gone. Also kept.", "Keep. Also kept."),
        ("Gone. Kept.", "Kept."),
        ("Overall Gone. Gone. Kept.", "Overall Gone. Kept."),
        ("First.\n\nGone.\n\nLast.", "First.\n\nLast."),
    ],
)
def test_remove_sentences(text: str, expected: str) -> None:
    assert pipeline._remove_sentences(text, ["Gone."]) == expected


def _run_checked(monkeypatch: pytest.MonkeyPatch, text: str, verdicts: dict[str, Support]) -> tuple[Any, int]:
    """Run with ``verify_with_llm``; ``verdicts`` maps a phrase in the claim to the checker's answer."""
    calls = 0

    def judge(claim: str, sources: list[RetrievedChunk]) -> Support:
        nonlocal calls
        calls += 1
        return next(v for phrase, v in verdicts.items() if phrase in claim)

    monkeypatch.setattr(verify_module, "_judge_claim", judge)
    result, _ = _run(monkeypatch, [text, text], verify_with_llm=True)
    return result.response, calls


DOUBLED = "CBA doubled its dividend [CBA_001:3]."


def test_unsupported_answer_becomes_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, _ = _run_checked(monkeypatch, DOUBLED, {"doubled": Support.UNSUPPORTED})
    assert resp.refused
    assert resp.refusal_reason == pipeline.UNSUPPORTED_REASON
    assert "doubled" not in resp.answer
    assert resp.citations == []
    assert resp.retrieval_debug["unsupported_claims"] == [DOUBLED]
    assert resp.retrieval_debug["downgraded_to_refusal"] is True


def test_only_supported_claims_are_served(monkeypatch: pytest.MonkeyPatch) -> None:
    verdicts = {"doubled": Support.UNSUPPORTED, "declared": Support.SUPPORTED}
    resp, calls = _run_checked(monkeypatch, f"1. {DOUBLED}\n2. {GROUNDED}", verdicts)
    assert not resp.refused
    assert resp.answer == f"2. {GROUNDED}"
    assert [c.verified for c in resp.citations] == [True]  # judged on the claims that remain
    assert resp.retrieval_debug["unsupported_claims"] == [DOUBLED]
    assert calls == 2  # nothing is checked twice


def test_uncited_text_alone_does_not_survive_the_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, _ = _run_checked(monkeypatch, f"{DOUBLED} {UNCITED}", {"doubled": Support.UNSUPPORTED})
    assert resp.refused and "jobs" not in resp.answer


@pytest.mark.parametrize(
    ("verdict", "key"),
    [(Support.PARTIAL, "partially_supported_claims"), (Support.UNCHECKED, "unchecked_claims")],
)
def test_partial_and_unchecked_claims_are_served_but_flagged(
    monkeypatch: pytest.MonkeyPatch, verdict: Support, key: str
) -> None:
    resp, _ = _run_checked(monkeypatch, f"{DOUBLED} {GROUNDED}", {"doubled": Support.UNSUPPORTED, "declared": verdict})
    assert resp.answer == GROUNDED
    assert resp.retrieval_debug[key] == [GROUNDED]
    assert [c.verified for c in resp.citations] == [False]


def test_claim_heading_triggers_a_retry_and_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    text = f"{GROUNDED}\n# Revenue fell 20%"
    result, unused = _run(monkeypatch, [text, text])
    assert unused == []
    assert result.response.uncited_claims == ["# Revenue fell 20%"]
