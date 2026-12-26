"""Cross-encoder reranker on top of hybrid retrieval.

We over-fetch 50 candidates from hybrid, then rerank with ``reranker_model`` to
keep only the top ``rerank_top_k`` (default 8). The reranker scores each
(query, chunk) pair jointly, which catches semantic relevance the bi-encoder
embedding step misses.

Scores are sigmoid-activated, so ``min_relevance_score`` is on a 0..1 scale. When
nothing reaches it the result is empty and the caller refuses.
"""

from __future__ import annotations

import threading
from typing import Any

import structlog

from asx_grounded.config import get_settings
from asx_grounded.models import RetrievedChunk
from asx_grounded.retrieval.recency import keep_recent, wants_recent

log = structlog.get_logger()


def _passage(candidate: RetrievedChunk) -> str:
    """Chunk text with its headline, which often holds the only mention of the topic."""
    chunk = candidate.chunk
    return f"{chunk.asx_code}: {chunk.headline}\n{chunk.text}" if chunk.headline else chunk.text


class CrossEncoderReranker:
    """Lazy-loaded BGE reranker."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().reranker_model
        self._model: Any | None = None
        self._load_lock = threading.Lock()  # concurrent first requests must not load it twice

    def _ensure(self) -> Any:
        with self._load_lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                from torch.nn import Sigmoid

                log.info("rerank.loading_model", model=self._model_name)
                # Sigmoid is only the library default for single-label models without a
                # saved override; the threshold depends on it, so don't leave it implicit.
                self._model = CrossEncoder(self._model_name, max_length=512, activation_fn=Sigmoid())
            return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Best ``top_k`` candidates at or above the relevance threshold; may be empty.

        For "latest"/"most recent" questions some slots go to the newest of those
        candidates instead, see :mod:`asx_grounded.retrieval.recency`.
        """
        if not candidates:
            return []
        settings = get_settings()
        top_k = top_k or settings.rerank_top_k
        scores = self._ensure().predict([(query, _passage(c)) for c in candidates], show_progress_bar=False)
        ranked = sorted(zip(candidates, map(float, scores), strict=True), key=lambda pair: pair[1], reverse=True)
        kept = [
            c.model_copy(update={"rerank_score": score}) for c, score in ranked if score >= settings.min_relevance_score
        ]
        if not kept:
            log.info("rerank.nothing_relevant", candidates=len(candidates), best=ranked[0][1])
        return keep_recent(kept, top_k) if wants_recent(query) else kept[:top_k]
