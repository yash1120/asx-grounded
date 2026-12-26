"""Structure-aware chunker for parsed announcement text.

Targets ~400 tokens per chunk with ~60 tokens of overlap. Why not the 600/100 in the original plan:
bge-large-en-v1.5 and the BGE reranker both silently truncate their input at 512 of *their own*
tokens, and the reranker's budget also covers the query. Counts here come from tiktoken's cl100k_base,
not the BGE tokenizers. On a sample of live CBA announcements (512 chunks) the reranker's tokenizer
produced up to 1.19x as many tokens and bge-large's up to 1.01x, so a 400-token chunk plus a query or
a contextual prefix stays under 512, while 600 would not.

Every chunk is a verbatim slice of its page's text. Pages are chunked independently so ``page_num``
is exact for citation deep-links; overlap therefore exists only between chunks of the same page, and
text that runs across a page break is not joined.
"""

from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache

import tiktoken

from asx_grounded.ingestion.parse_pdf import ParsedPdf
from asx_grounded.models import Chunk

DEFAULT_TARGET_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60

# Boundaries from most to least preferred. A unit is split at the next level only if it is oversized.
_BOUNDARIES = [
    re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z\(])"),  # sentences
    re.compile(r"\n+"),  # lines (table rows)
    re.compile(r"\s+"),  # words
]

Span = tuple[int, int]


@lru_cache(maxsize=1)
def _tokenizer() -> tiktoken.Encoding:
    # Lazy: tiktoken downloads the vocabulary on first use, and importing this module must stay offline.
    return tiktoken.get_encoding("cl100k_base")


def token_count(text: str) -> int:
    return len(_tokenizer().encode(text, disallowed_special=()))


def _split_units(text: str, span: Span, max_tokens: int, level: int = 0) -> list[tuple[Span, int]]:
    """Partition ``span`` into contiguous ``(span, tokens)`` units of at most ``max_tokens`` each."""
    start, end = span
    if level > 0:
        n_tokens = token_count(text[start:end])
        if n_tokens <= max_tokens or end - start <= 1:
            return [(span, n_tokens)]
    if level < len(_BOUNDARIES):
        cuts = [m.end() for m in _BOUNDARIES[level].finditer(text, start, end) if start < m.end() < end]
    else:  # one unbroken run of characters: bisect it
        cuts = [(start + end) // 2]
    edges = [start, *cuts, end]
    units: list[tuple[Span, int]] = []
    for piece in zip(edges, edges[1:], strict=False):
        units.extend(_split_units(text, piece, max_tokens, level + 1))
    return units


def _pack(units: list[tuple[Span, int]], target_tokens: int, overlap_tokens: int) -> list[Span]:
    """Greedily merge adjacent units into spans, each repeating up to ``overlap_tokens`` of the last."""
    spans: list[Span] = []
    buf: list[tuple[Span, int]] = []
    total = 0
    for unit in units:
        if buf and total + unit[1] > target_tokens:
            spans.append((buf[0][0][0], buf[-1][0][1]))
            # Keep the tail as overlap, but never so much that the next unit no longer fits.
            budget = min(overlap_tokens, target_tokens - unit[1])
            while buf and total > budget:
                total -= buf.pop(0)[1]
        buf.append(unit)
        total += unit[1]
    if buf:
        spans.append((buf[0][0][0], buf[-1][0][1]))
    return spans


def chunk_pdf(
    parsed: ParsedPdf,
    asx_code: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    headline: str = "",
    released_at: datetime | None = None,
) -> list[Chunk]:
    """Chunk a parsed PDF into retrievable units, page by page."""
    chunks: list[Chunk] = []
    for page in parsed.pages:
        if not page.text.strip():
            continue
        units = _split_units(page.text, (0, len(page.text)), target_tokens)
        for start, end in _pack(units, target_tokens, overlap_tokens):
            text = page.text[start:end].strip()
            if not text:
                continue
            chunk_idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{parsed.ann_id}:{chunk_idx}",
                    ann_id=parsed.ann_id,
                    asx_code=asx_code,
                    chunk_idx=chunk_idx,
                    page_num=page.page_num,
                    text=text,
                    token_count=token_count(text),
                    headline=headline,
                    released_at=released_at,
                )
            )
    return chunks
