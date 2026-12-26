"""Hybrid retrieval: BM25 (lexical) + Qdrant (vector), fused with Reciprocal Rank Fusion.

BM25 catches exact-match terms (ASX codes, regulatory phrases) the embedding model
under-weights; vector catches paraphrases. RRF (k=60) is a parameter-free fuser that
beats weighted-sum in practice and is the default starting point in the literature.

If Qdrant is unavailable, retrieval degrades to BM25-only rather than failing; the
reason is reported on ``RetrievalResult.degraded_reason``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import ApiException
from rank_bm25 import BM25Okapi

from asx_grounded.config import get_settings
from asx_grounded.ingestion.embed import Embedder
from asx_grounded.models import Chunk, RetrievedChunk
from asx_grounded.retrieval.filters import MetadataFilter, parse_released
from asx_grounded.retrieval.recency import keep_recent, wants_recent

log = structlog.get_logger()


RRF_K = 60
# "Latest ..." questions look this many times deeper before the cut to k.
RECENCY_POOL_FACTOR = 4
_QDRANT_TIMEOUT_SECONDS = 5

_POSSESSIVE_RE = re.compile(r"['’]s\b")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3})")
_TOKEN_RE = re.compile(r"[^\W_]+(?:\.\d+)*")


def _tokenize(text: str) -> list[str]:
    """Lowercased words without punctuation; decimals and "3a.1" stay whole."""
    text = _POSSESSIVE_RE.sub("", text.lower())
    return _TOKEN_RE.findall(_THOUSANDS_RE.sub("", text))


class _VectorSearchError(Exception):
    """Qdrant could not answer; embedding errors are deliberately not covered."""


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    degraded_reason: str | None = None  # set when vector search failed and only BM25 was used


@dataclass(slots=True)
class _Doc:
    chunk_id: str
    ann_id: str
    asx_code: str
    chunk_idx: int
    page_num: int | None
    text: str
    headline: str
    released_at: str | None
    asx_page_url: str


class HybridRetriever:
    def __init__(
        self,
        bm25_corpus_path: Path,
        *,
        qdrant: QdrantClient | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        settings = get_settings()
        self._settings = settings
        self._qdrant = qdrant or QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=_QDRANT_TIMEOUT_SECONDS,
        )
        self._embedder = embedder or Embedder(settings.embedding_model)
        self._docs: list[_Doc] = []
        self._by_chunk: dict[str, _Doc] = {}
        self._bm25: BM25Okapi | None = None
        self._load_bm25(bm25_corpus_path)

    def _load_bm25(self, corpus_path: Path) -> None:
        if not corpus_path.exists():
            log.warning("bm25.corpus_missing", path=str(corpus_path))
            self._bm25 = BM25Okapi([["__empty__"]])
            return
        tokens: list[list[str]] = []
        with corpus_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                d = _Doc(
                    chunk_id=rec["chunk_id"],
                    ann_id=rec["ann_id"],
                    asx_code=rec["asx_code"],
                    chunk_idx=rec["chunk_idx"],
                    page_num=rec.get("page_num"),
                    text=rec["text"],
                    headline=rec.get("headline", ""),
                    released_at=rec.get("released_at"),
                    asx_page_url=rec.get("asx_page_url", ""),
                )
                self._docs.append(d)
                self._by_chunk[d.chunk_id] = d
                tokens.append(_tokenize(f"{d.headline}\n{d.text}"))
        if not any(tokens):  # BM25Okapi divides by the corpus length
            tokens.append(["__empty__"])
        self._bm25 = BM25Okapi(tokens)
        log.info("bm25.loaded", docs=len(self._docs))

    @property
    def known_codes(self) -> frozenset[str]:
        """Every ASX code in the loaded corpus."""
        return frozenset(d.asx_code for d in self._docs)

    def _qdrant_filter(self, mfilter: MetadataFilter | None) -> qdrant_models.Filter | None:
        if mfilter is None:
            return None
        must: list[qdrant_models.Condition] = []
        if mfilter.asx_codes:
            must.append(
                qdrant_models.FieldCondition(
                    key="asx_code",
                    match=qdrant_models.MatchAny(any=sorted(mfilter.asx_codes)),
                )
            )
        if mfilter.has_dates:
            must.append(
                qdrant_models.FieldCondition(
                    key="released_at",
                    range=qdrant_models.DatetimeRange(gte=mfilter.released_after, lt=mfilter.released_before),
                )
            )
        return qdrant_models.Filter(must=must) if must else None

    def _vector_search(self, query: str, k: int, mfilter: MetadataFilter | None) -> list[tuple[str, float]]:
        vec = self._embedder.encode_query(query)
        try:
            response = self._qdrant.query_points(
                collection_name=self._settings.qdrant_collection,
                query=vec,
                query_filter=self._qdrant_filter(mfilter),
                limit=k,
                with_payload=["chunk_id"],
            )
        except (ApiException, ValueError, OSError) as exc:  # ValueError: collection missing in local mode
            raise _VectorSearchError(f"{type(exc).__name__}: {exc}") from exc
        return [(h.payload["chunk_id"], float(h.score)) for h in response.points if h.payload]

    def _bm25_search(self, query: str, k: int, mfilter: MetadataFilter | None) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._docs:
            return []
        terms = set(_tokenize(query))
        scores = self._bm25.get_scores(list(terms))
        # Require a shared term rather than score > 0: BM25Okapi's IDF is zero or
        # negative for common terms in small corpora, so a real match can score 0.
        matches = [
            (doc.chunk_id, float(scores[i]))
            for i, doc in enumerate(self._docs)
            if not terms.isdisjoint(self._bm25.doc_freqs[i])
            and (mfilter is None or mfilter.allows(doc.asx_code, doc.released_at))
        ]
        return sorted(matches, key=lambda t: t[1], reverse=True)[:k]

    def _drop_stale(self, hits: list[tuple[str, float]], mfilter: MetadataFilter | None) -> list[tuple[str, float]]:
        """Drop vector hits the local corpus doesn't hold or no longer files under this filter.

        Done before fusion, so an index that has drifted can't take slots from live chunks.
        """
        live = [
            (chunk_id, score)
            for chunk_id, score in hits
            if (doc := self._by_chunk.get(chunk_id)) is not None
            and (mfilter is None or mfilter.allows(doc.asx_code, doc.released_at))
        ]
        if len(live) < len(hits):
            kept = {chunk_id for chunk_id, _ in live}
            stale = [chunk_id for chunk_id, _ in hits if chunk_id not in kept]
            log.warning("retrieve.stale_vector_hits", count=len(stale), sample=stale[:3])
        return live

    @staticmethod
    def _rrf(rankings: Iterable[list[tuple[str, float]]]) -> list[tuple[str, float]]:
        totals: dict[str, float] = defaultdict(float)
        for ranking in rankings:
            for rank, (chunk_id, _) in enumerate(ranking, start=1):
                totals[chunk_id] += 1.0 / (RRF_K + rank)
        return sorted(totals.items(), key=lambda t: t[1], reverse=True)

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        mfilter: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        return self.search(query, k, mfilter).chunks

    def search(
        self,
        query: str,
        k: int | None = None,
        mfilter: MetadataFilter | None = None,
    ) -> RetrievalResult:
        """Like :meth:`retrieve`, but also reports whether vector search was lost."""
        k = k or self._settings.retrieval_top_k
        recent = wants_recent(query)
        depth = k * RECENCY_POOL_FACTOR if recent else k
        degraded_reason: str | None = None
        vec_hits: list[tuple[str, float]] = []
        try:
            vec_hits = self._vector_search(query, depth, mfilter)
        except _VectorSearchError as exc:
            degraded_reason = str(exc)
            log.error("retrieve.degraded_to_bm25_only", error=degraded_reason)
        vec_hits = self._drop_stale(vec_hits, mfilter)
        bm25_hits = self._bm25_search(query, depth, mfilter)
        fused = self._rrf([vec_hits, bm25_hits])[:depth]

        out: list[RetrievedChunk] = []
        for chunk_id, score in fused:
            doc = self._by_chunk[chunk_id]
            out.append(
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id=doc.chunk_id,
                        ann_id=doc.ann_id,
                        asx_code=doc.asx_code,
                        chunk_idx=doc.chunk_idx,
                        page_num=doc.page_num,
                        text=doc.text,
                        headline=doc.headline,
                        released_at=parse_released(doc.released_at),
                    ),
                    score=score,
                )
            )
        return RetrievalResult(keep_recent(out, k) if recent else out[:k], degraded_reason)

    def page_url(self, chunk_id: str) -> str:
        doc = self._by_chunk.get(chunk_id)
        return doc.asx_page_url if doc else ""
