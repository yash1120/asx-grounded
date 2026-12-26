"""Keep new announcements in play for "latest" and "most recent" questions.

Relevance scores say nothing about age, so last year's dividend announcement can
crowd out this year's. For a recency question, up to half of the slots at each cut
(candidates, then reranked chunks) go to the newest announcements; the rest still
go to the best-scoring ones. After reranking, a new announcement must also score at
least ``MIN_SHARE_OF_BEST`` of the top score to earn a reserved slot. The relevance
threshold alone is too low a bar: a barely related new notice would push out the
newest one that is on topic.

Limits: an announcement that isn't in the wider candidate pool (see
``hybrid.RECENCY_POOL_FACTOR``), scores under the threshold or has no release date
gets no help, and "newest" means newest in the indexed corpus.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import UTC, datetime

from asx_grounded.models import RetrievedChunk

MIN_SHARE_OF_BEST = 0.3

_RECENCY_RE = re.compile(
    r"\b(?:latest|newest|recent(?:ly)?|current(?:ly)?|last\s+(?:announced|declared|reported|paid|dividend|results?))\b",
    re.IGNORECASE,
)


def wants_recent(query: str) -> bool:
    return _RECENCY_RE.search(query) is not None


def _released(candidate: RetrievedChunk) -> datetime | None:
    released = candidate.chunk.released_at
    return released.replace(tzinfo=UTC) if released and released.tzinfo is None else released


def keep_recent(ranked: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
    """``k`` of ``ranked`` (best first, order kept), reserving slots for the newest announcements.

    Each reserved slot takes an announcement's best chunk. Companies take turns, so
    one frequent announcer can't use up the slots in a comparison.
    """
    if len(ranked) <= k:
        return ranked
    floor = MIN_SHARE_OF_BEST * (ranked[0].rerank_score or 0.0)  # 0 before reranking: no floor
    best_chunk: dict[str, int] = {}
    for i, candidate in enumerate(ranked):
        if _released(candidate) and (candidate.rerank_score or 0.0) >= floor:
            best_chunk.setdefault(candidate.chunk.ann_id, i)
    by_company: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    for i in best_chunk.values():
        if released := _released(ranked[i]):
            by_company[ranked[i].chunk.asx_code].append((released, -i))

    # (turn, newest first): every company's newest comes before anyone's second newest.
    queue: list[tuple[int, float, int]] = []
    for entries in by_company.values():
        for turn, (released, negative_index) in enumerate(sorted(entries, reverse=True)):
            queue.append((turn, -released.timestamp(), -negative_index))
    chosen = {i for _, _, i in sorted(queue)[: max(1, k // 2)]}
    for i in range(len(ranked)):
        if len(chosen) >= k:
            break
        chosen.add(i)
    return [ranked[i] for i in sorted(chosen)]
