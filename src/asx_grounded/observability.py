"""Optional Langfuse tracing (``pip install 'asx-grounded[observability]'``).

A no-op unless both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set. Tracing
must never break or fail a request, so every call into the SDK is guarded; the
SDK itself exports spans from a background thread.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import structlog

from asx_grounded.config import get_settings
from asx_grounded.models import QueryResponse

log = structlog.get_logger()


@lru_cache(maxsize=1)
def _get_client() -> Any | None:
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:
        log.warning("observability.disabled", error=str(exc))
        return None


class QueryTrace:
    """One Langfuse observation covering a question end to end."""

    def __init__(self, question: str) -> None:
        self._span: Any | None = None
        client = _get_client()
        if client is None:
            return
        try:
            self._span = client.start_observation(name="query", as_type="generation", input=question)
        except Exception as exc:
            log.warning("observability.start_failed", error=str(exc))

    def record(self, response: QueryResponse, *, input_tokens: int, output_tokens: int) -> None:
        self._update(
            output=response.answer,
            model=response.model,
            usage_details={"input": input_tokens, "output": output_tokens},
            metadata={
                "latency_ms": response.latency_ms,
                "refused": response.refused,
                "refusal_reason": response.refusal_reason,
                "citations": [c.chunk_id for c in response.citations],
                "candidates": response.retrieval_debug.get("candidates"),
            },
        )

    def record_error(self, exc: BaseException) -> None:
        # Type only: upstream error bodies can echo request details.
        self._update(level="ERROR", status_message=type(exc).__name__)

    def end(self) -> None:
        if self._span is None:
            return
        try:
            self._span.end()
        except Exception as exc:
            log.warning("observability.end_failed", error=str(exc))

    def _update(self, **fields: Any) -> None:
        if self._span is None:
            return
        try:
            self._span.update(**fields)
        except Exception as exc:
            log.warning("observability.update_failed", error=str(exc))


@contextmanager
def trace_query(question: str) -> Iterator[QueryTrace]:
    trace = QueryTrace(question)
    try:
        yield trace
    except BaseException as exc:
        trace.record_error(exc)
        raise
    finally:
        trace.end()


def flush() -> None:
    """Send buffered traces; call before the process exits."""
    client = _get_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:
        log.warning("observability.flush_failed", error=str(exc))
