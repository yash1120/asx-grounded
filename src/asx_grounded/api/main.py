"""FastAPI app — single source of truth for the live demo.

Endpoints:
    GET  /healthz            -> liveness, plus whether the corpus is loaded
    POST /query              { "question": "..." }  -> QueryResponse
    GET  /eval/scoreboard    -> latest published scoreboard JSON

/query order: rate limit -> cache -> daily budget -> pipeline. Cached answers cost
nothing, so they count towards the rate limit but not the budget.
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, NoReturn

import anthropic
import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints
from qdrant_client.common.client_exceptions import QdrantException
from qdrant_client.http.exceptions import ApiException as QdrantApiException

from asx_grounded import observability, pipeline
from asx_grounded.agent import prompts, verify_citations
from asx_grounded.api.limits import DailyBudget, RateLimiter, client_id
from asx_grounded.cache import QueryCache, cache_version, corpus_version_from_path
from asx_grounded.config import get_settings
from asx_grounded.models import QueryResponse
from asx_grounded.pipeline import answer_question
from asx_grounded.retrieval import filters, hybrid, recency, rerank
from asx_grounded.retrieval.hybrid import HybridRetriever
from asx_grounded.retrieval.rerank import CrossEncoderReranker

log = structlog.get_logger()

BM25_CORPUS = Path("data/processed/bm25_corpus.jsonl")
SCOREBOARD_PATH = Path("data/processed/scoreboard.json")

# verify_with_llm adds a small call per cited sentence. The number isn't known up
# front, so charge an estimate for a long answer rather than one unit.
VERIFY_BUDGET_UNITS = 5

# retrieval_debug entries that mean asking again could give a better answer.
_TRANSIENT_KEYS = (
    "downgraded_to_refusal",
    "vector_search_failed",
    "filter_failed",
    "retry_failed",
    "unchecked_claims",
)


class _State:
    retriever: HybridRetriever | None = None
    reranker: CrossEncoderReranker | None = None
    cache: QueryCache | None = None
    corpus_version: str = "absent"
    rate_limiter = RateLimiter()
    budget = DailyBudget()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    log.info("api.startup")
    # Read before loading: if the file is replaced later, answers still come from
    # the corpus in memory and must stay keyed to it.
    _State.corpus_version = corpus_version_from_path(BM25_CORPUS)
    _State.retriever = HybridRetriever(BM25_CORPUS)
    _State.reranker = CrossEncoderReranker()
    _State.cache = QueryCache() if get_settings().query_cache_enabled else None
    yield
    observability.flush()
    log.info("api.shutdown")


app = FastAPI(title="asx-grounded", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().allowed_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],
)


class QueryRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
    top_k: int | None = Field(default=None, ge=1, le=20)
    verify_with_llm: bool = False


def _doc_count() -> int:
    return len(_State.retriever._docs) if _State.retriever is not None else 0


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    """Always 200 while the process is up; ``ready`` says whether /query can work."""
    settings = get_settings()
    docs = _doc_count()
    return {
        "status": "ok",
        "model": settings.generator_model,
        "ready": docs > 0 and bool(settings.anthropic_api_key),
        "corpus_loaded": docs > 0,
        "doc_count": docs,
        "generator_configured": bool(settings.anthropic_api_key),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    settings = get_settings()
    if _State.retriever is None or _State.reranker is None or _doc_count() == 0:
        raise HTTPException(status_code=503, detail="The announcement corpus is not loaded.")

    client = client_id(request, trust_proxy_headers=settings.trust_proxy_headers)
    if (wait := _State.rate_limiter.check(client, settings.rate_limit_per_min)) is not None:
        _too_many("Too many questions from your address. Please wait and try again.", wait)

    started = time.perf_counter()
    cache = _State.cache if settings.query_cache_enabled else None
    version = _answer_version(req)
    if cache is not None and (hit := cache.get(req.question, version)) is not None:
        hit.query = req.question
        hit.latency_ms = int((time.perf_counter() - started) * 1000)
        hit.retrieval_debug["cached"] = True
        return hit

    if not settings.anthropic_api_key:
        log.error("query.no_api_key")
        raise HTTPException(status_code=503, detail="Answer generation is not configured.")
    units = VERIFY_BUDGET_UNITS if req.verify_with_llm else 1
    if (wait := _State.budget.spend(settings.daily_query_budget, units)) is not None:
        _too_many("The demo has reached its daily question budget. Please try again tomorrow.", wait)

    try:
        response = answer_question(
            req.question,
            _State.retriever,
            _State.reranker,
            top_k=req.top_k,
            verify_with_llm=req.verify_with_llm,
        ).response
    except (anthropic.AnthropicError, QdrantApiException, QdrantException) as exc:
        _State.budget.refund(units)
        raise _upstream_error(exc) from exc

    # Don't pin a sampling failure or an outage to the question for the day.
    transient = response.truncated or any(response.retrieval_debug.get(key) for key in _TRANSIENT_KEYS)
    if cache is not None and not transient:
        cache.set(req.question, version, response)
    return response


@app.get("/eval/scoreboard")
def scoreboard() -> dict[str, Any]:
    if not SCOREBOARD_PATH.exists():
        return {"status": "no_eval_runs_yet"}
    try:
        # NaN/Infinity parse in Python but cannot be sent as JSON.
        data = json.loads(SCOREBOARD_PATH.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if not isinstance(data, dict):
            raise ValueError("scoreboard is not a JSON object")
    except (OSError, ValueError) as exc:
        log.error("scoreboard.unreadable", error=str(exc))
        raise HTTPException(status_code=503, detail="The scoreboard file could not be read.") from exc
    return data


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"non-finite number: {name}")


def _too_many(detail: str, retry_after: int) -> NoReturn:
    raise HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


def _upstream_error(exc: Exception) -> HTTPException:
    """503 when a retry or operator fix may help, 502 when upstream rejected the request."""
    log.error("query.upstream_failed", kind=type(exc).__name__, error=str(exc))
    if isinstance(exc, QdrantApiException | QdrantException):
        return HTTPException(status_code=503, detail="The search index is unavailable. Please try again shortly.")
    transient = isinstance(exc, anthropic.APIConnectionError | anthropic.RateLimitError) or (
        isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500
    )
    if transient:
        return HTTPException(
            status_code=503,
            detail="The language model is busy or unreachable. Please try again shortly.",
            headers={"Retry-After": "30"},
        )
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return HTTPException(status_code=503, detail="Answer generation is not configured correctly.")
    return HTTPException(status_code=502, detail="The language model could not process this question.")


@lru_cache(maxsize=1)
def _answer_source() -> str:
    # Whole modules: the prompt, retrieval and citation handling all shape the answer.
    return "".join(
        inspect.getsource(m) for m in (prompts, filters, hybrid, recency, rerank, verify_citations, pipeline)
    )


def _answer_version(req: QueryRequest) -> str:
    """Everything besides the question that can change the answer."""
    s = get_settings()
    return cache_version(
        _State.corpus_version,
        s.generator_model,
        s.embedding_model,
        s.reranker_model,
        s.qdrant_collection,
        s.retrieval_top_k,
        s.rerank_top_k,
        s.min_relevance_score,
        _answer_source(),
        req.top_k,
        req.verify_with_llm,
        # "latest" and "last month" move with the date; filters resolve them in Sydney time.
        datetime.now(filters.SYDNEY).date(),
        *_filter_scope(req.question),
    )


def _filter_scope(question: str) -> tuple[object, ...]:
    """What the question filters to. The cache key ignores case, but "ASX:ALL" and "asx:all" differ here."""
    known_codes = _State.retriever.known_codes if _State.retriever is not None else ()
    f = filters._regex_filter(question, known_codes)
    return sorted(f.asx_codes), f.released_after, f.released_before, filters._needs_llm(question, f)
