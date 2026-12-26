"""The single question -> answer path, shared by the API and the eval harness.

    extract_filter -> retrieve -> rerank -> generate -> verify_citations -> page URLs

Two guarantees live here rather than in either caller:

* Nothing relevant retrieved means a refusal without a generation call.
* Claims without a valid citation never pass silently. Generation is retried once
  and the better attempt kept. From that one, sentences whose citations were all
  fabricated are removed and other uncited sentences are listed in
  ``uncited_claims``. With ``verify_with_llm``, claims their sources don't support
  are removed too. If nothing cited is left, the response is a refusal.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import anthropic
import structlog

from asx_grounded.agent.generate import GenerationResult, generate
from asx_grounded.agent.verify_citations import VerifiedAnswer, verify_citations
from asx_grounded.config import get_settings
from asx_grounded.models import Citation, QueryResponse, RetrievedChunk
from asx_grounded.observability import trace_query
from asx_grounded.retrieval.filters import MetadataFilter, extract_filter
from asx_grounded.retrieval.hybrid import HybridRetriever
from asx_grounded.retrieval.rerank import CrossEncoderReranker

log = structlog.get_logger()

EMPTY_RETRIEVAL_ANSWER = "REFUSE: No relevant ASX announcements found in the indexed corpus."
UNGROUNDED_REASON = "The generated answer could not be backed by a valid citation from the retrieved announcements."
UNSUPPORTED_REASON = "The cited announcements did not support the generated answer."


@dataclass(slots=True)
class PipelineResult:
    response: QueryResponse
    sources: list[RetrievedChunk]  # reranked chunks shown to the model
    # Generation tokens summed over attempts. The filter-extraction and
    # verify_with_llm calls do not report usage, so they are not counted.
    input_tokens: int
    output_tokens: int


def answer_question(
    question: str,
    retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    *,
    top_k: int | None = None,
    verify_with_llm: bool = False,
) -> PipelineResult:
    """Answer ``question``. Upstream (Anthropic/Qdrant) errors propagate to the caller."""
    with trace_query(question) as trace:
        result = _answer(question, retriever, reranker, top_k=top_k, verify_with_llm=verify_with_llm)
        trace.record(result.response, input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    return result


def _answer(
    question: str,
    retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    *,
    top_k: int | None,
    verify_with_llm: bool,
) -> PipelineResult:
    started = time.perf_counter()
    mfilter = extract_filter(question, retriever.known_codes)
    retrieval = retriever.search(question, mfilter=mfilter)
    candidates = retrieval.chunks
    top = reranker.rerank(question, candidates, top_k=top_k)
    debug: dict[str, Any] = {
        "filter": _filter_debug(mfilter),
        "candidates": len(candidates),
        "reranked": [
            {
                "chunk_id": c.chunk.chunk_id,
                "asx_code": c.chunk.asx_code,
                "score": c.score,
                "rerank_score": c.rerank_score,
            }
            for c in top
        ],
        # The reason stays in the logs: it can name internal hosts.
        "vector_search_failed": retrieval.degraded_reason is not None,
        "filter_failed": mfilter.llm_failed,
    }

    if not top:
        response = QueryResponse(
            query=question,
            answer=EMPTY_RETRIEVAL_ANSWER,
            refused=True,
            refusal_reason="empty retrieval",
            retrieval_debug=debug,
            latency_ms=_elapsed_ms(started),
            model=get_settings().generator_model,
        )
        return PipelineResult(response=response, sources=[], input_tokens=0, output_tokens=0)

    attempts = [_attempt(question, top)]
    retry_failed = False
    if attempts[0].needs_retry:
        log.warning("pipeline.retrying", problems=attempts[0].problems, ungrounded=attempts[0].verified.ungrounded)
        try:
            attempts.append(_attempt(question, top))
        except anthropic.AnthropicError as exc:
            if attempts[0].verified.ungrounded:
                raise
            log.warning("pipeline.retry_failed", error=str(exc))
            retry_failed = True
    best = max(attempts, key=_Attempt.quality)  # the earlier one on a tie
    gen, removed = best.gen, best.verified.fabricated_sentences

    # Checked again after the removal, so citations and claims describe the text
    # that is served. The LLM check runs only here, never on a discarded attempt.
    final = verify_citations(_remove_sentences(best.verified.answer_text, removed), top, verify_with_llm)
    unsupported: list[str] = []
    while final.unsupported_claims:  # normally once: only a sentence changed by the removal is checked anew
        unsupported += final.unsupported_claims
        kept = _remove_sentences(final.answer_text, final.unsupported_claims)
        final = verify_citations(kept, top, verify_with_llm, final.verdicts)
    answer, refused, reason = final.answer_text, gen.refused, gen.refusal_reason
    downgraded = final.ungrounded and not refused
    if downgraded:
        refused, reason = True, UNSUPPORTED_REASON if unsupported else UNGROUNDED_REASON
        answer = f"REFUSE: {reason}"

    input_tokens = sum(a.gen.input_tokens for a in attempts)
    output_tokens = sum(a.gen.output_tokens for a in attempts)
    debug |= {
        "fabricated_citations": best.verified.fabricated_ids,
        "discarded_fabricated_citations": [i for a in attempts if a is not best for i in a.verified.fabricated_ids],
        "removed_sentences": removed,
        "unsupported_claims": unsupported,  # removed from the answer
        "partially_supported_claims": final.partially_supported_claims,
        "unchecked_claims": final.unchecked_claims,
        "uncited_sentences": final.uncited_sentences,
        "truncated": gen.truncated,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "generation_attempts": len(attempts),
        "retry_failed": retry_failed,
        "downgraded_to_refusal": downgraded,
    }
    response = QueryResponse(
        query=question,
        answer=answer,
        citations=[] if refused else _with_source_metadata(final.citations, top, retriever),
        refused=refused,
        refusal_reason=reason,
        uncited_claims=[] if refused else final.uncited_sentences,
        truncated=gen.truncated,
        retrieval_debug=debug,
        latency_ms=_elapsed_ms(started),
        model=gen.model,
    )
    return PipelineResult(response=response, sources=top, input_tokens=input_tokens, output_tokens=output_tokens)


@dataclass(slots=True)
class _Attempt:
    gen: GenerationResult
    verified: VerifiedAnswer

    @property
    def problems(self) -> int:
        return len(self.verified.uncited_sentences) + len(self.verified.fabricated_sentences)

    @property
    def needs_retry(self) -> bool:
        return not self.gen.refused and bool(self.problems or self.verified.fabricated_ids or self.verified.ungrounded)

    def quality(self) -> tuple[int, int, int]:
        """Cited answer, then refusal, then uncited answer; then fewest problems."""
        rank = 1 if self.gen.refused else 0 if self.verified.ungrounded else 2
        return rank, -self.problems, -len(self.verified.fabricated_ids)


def _attempt(question: str, sources: list[RetrievedChunk]) -> _Attempt:
    gen = generate(question, sources)
    return _Attempt(gen, verify_citations(gen.text, sources))


def _remove_sentences(text: str, sentences: list[str]) -> str:
    for sentence in sentences:
        # Prefer a match at a sentence boundary: the same words may end a longer sentence.
        exact = re.escape(sentence)
        text, found = re.subn(rf"^[ \t]*{exact}[ \t]*|(?<=[.!?\]])[ \t]+{exact}", "", text, count=1, flags=re.MULTILINE)
        if not found:
            text = text.replace(sentence, "", 1)
    if sentences:
        text = re.sub(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]*(?:\n|\Z)", "", text, flags=re.MULTILINE)  # emptied list items
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _filter_debug(mfilter: MetadataFilter) -> dict[str, Any]:
    return {
        "asx_codes": sorted(mfilter.asx_codes),
        "released_after": mfilter.released_after.isoformat() if mfilter.released_after else None,
        "released_before": mfilter.released_before.isoformat() if mfilter.released_before else None,
    }


def _with_source_metadata(
    citations: list[Citation], sources: list[RetrievedChunk], retriever: HybridRetriever
) -> list[Citation]:
    """Fill in what the UI needs to label and link each citation."""
    by_id = {s.chunk.chunk_id: s.chunk for s in sources}
    return [
        c.model_copy(
            update={
                "asx_page_url": retriever.page_url(c.chunk_id),
                "page_num": by_id[c.chunk_id].page_num,
                "headline": by_id[c.chunk_id].headline,
            }
        )
        for c in citations
    ]
