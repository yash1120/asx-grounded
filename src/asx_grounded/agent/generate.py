"""Claude-backed grounded generation."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import structlog

from asx_grounded.agent.llm import get_client, message_text
from asx_grounded.agent.prompts import SYSTEM_PROMPT, build_user_message, normalise_partial, parse_refusal
from asx_grounded.config import get_settings
from asx_grounded.models import RetrievedChunk

log = structlog.get_logger()

_TRUNCATED_STOP_REASONS = {"max_tokens", "model_context_window_exceeded"}
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s*\[[^\[\]]*\])*(?=\s|$)")


@dataclass(slots=True)
class GenerationResult:
    text: str
    refused: bool
    refusal_reason: str
    model: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    truncated: bool = False  # hit the token limit; text is cut back to the last full sentence


def _drop_partial_sentence(text: str) -> str:
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(text)]
    return text[: ends[-1]] if ends else ""


def generate(query: str, chunks: list[RetrievedChunk], max_tokens: int = 1500) -> GenerationResult:
    """Answer ``query`` from ``chunks``, or refuse. API errors propagate as ``anthropic.APIError``."""
    settings = get_settings()
    if not chunks:
        return GenerationResult(
            text="REFUSE: No relevant context found in the corpus.",
            refused=True,
            refusal_reason="empty retrieval",
            model=settings.generator_model,
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
        )
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")

    started = time.perf_counter()
    resp = get_client(settings.anthropic_api_key).messages.create(
        model=settings.generator_model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(query, chunks)}],
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    text = message_text(resp).strip()
    truncated = resp.stop_reason in _TRUNCATED_STOP_REASONS
    refused, reason = parse_refusal(text)
    if resp.stop_reason == "refusal":
        # The API's safety refusal; any text before it is incomplete.
        refused, reason = True, "The model declined to answer this question."
    elif not refused:
        text = normalise_partial(text)
        if truncated:
            text = _drop_partial_sentence(text)
        if not text:
            refused, reason = True, "The model did not return a complete answer."
    if refused:
        text = f"REFUSE: {reason}"

    log.info(
        "generate.done",
        latency_ms=latency_ms,
        refused=refused,
        stop_reason=resp.stop_reason,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
    )
    return GenerationResult(
        text=text,
        refused=refused,
        refusal_reason=reason,
        model=settings.generator_model,
        latency_ms=latency_ms,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        truncated=truncated,
    )
