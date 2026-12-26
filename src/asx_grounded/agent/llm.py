"""Shared Anthropic client plumbing for the generator, verifier and filter parser."""

from __future__ import annotations

from functools import lru_cache

import anthropic
from anthropic.types import Message

# The SDK default is 10 minutes, far too long for an interactive endpoint.
_TIMEOUT_SECONDS = 60.0
_MAX_RETRIES = 2


@lru_cache(maxsize=4)
def get_client(api_key: str) -> anthropic.Anthropic:
    """One client (and so one connection pool) per API key."""
    return anthropic.Anthropic(api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=_MAX_RETRIES)


def message_text(message: Message) -> str:
    """Concatenated text blocks; other block types (e.g. thinking) are skipped."""
    return "".join(block.text for block in message.content if block.type == "text")
