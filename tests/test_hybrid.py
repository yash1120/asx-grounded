from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from asx_grounded.config import get_settings
from asx_grounded.ingestion.embed import Embedder
from asx_grounded.models import RetrievedChunk
from asx_grounded.retrieval.filters import MetadataFilter, _regex_filter
from asx_grounded.retrieval.hybrid import RRF_K, HybridRetriever, _tokenize


def _rrf_score(rank: int) -> float:
    """Expected RRF contribution for a single appearance at 1-based ``rank``."""
    return 1.0 / (RRF_K + rank)


# --------------------------------------------------------------------------- #
# _rrf edge cases
# --------------------------------------------------------------------------- #


def test_rrf_empty_input_returns_empty() -> None:
    assert HybridRetriever._rrf([]) == []


def test_rrf_all_rankings_empty_returns_empty() -> None:
    assert HybridRetriever._rrf([[], []]) == []


def test_rrf_single_empty_ranking_returns_empty() -> None:
    assert HybridRetriever._rrf([[]]) == []


def test_rrf_full_overlap_same_order_doubles_scores() -> None:
    # Identical rankings: every id keeps its rank in both lists, so each score
    # is exactly twice the single-appearance contribution, and order is preserved.
    ranking = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    fused = HybridRetriever._rrf([ranking, ranking])

    ids = [cid for cid, _ in fused]
    assert ids == ["a", "b", "c"]
    scores = {cid: score for cid, score in fused}
    assert scores["a"] == 2 * _rrf_score(1)
    assert scores["b"] == 2 * _rrf_score(2)
    assert scores["c"] == 2 * _rrf_score(3)
    # Monotonically decreasing.
    assert scores["a"] > scores["b"] > scores["c"]


def test_rrf_full_overlap_reversed_order_ties_all_ids() -> None:
    # Two members in mirror-image order: each id sits at rank 1 in one list and
    # rank 2 in the other, so both totals are identical -> a tie.
    forward = [("a", 0.9), ("b", 0.8)]
    reverse = [("b", 0.2), ("a", 0.3)]
    fused = HybridRetriever._rrf([forward, reverse])

    scores = [score for _, score in fused]
    expected = _rrf_score(1) + _rrf_score(2)
    assert all(abs(score - expected) < 1e-12 for score in scores)
    assert {cid for cid, _ in fused} == {"a", "b"}


def test_rrf_disjoint_rankings_keeps_all_and_ranks_by_position() -> None:
    # No shared ids: each id scores its single contribution; top of each list
    # outranks lower entries, top-1 entries tie with each other.
    vec = [("a", 0.9), ("b", 0.5)]
    bm25 = [("x", 9.0), ("y", 1.0)]
    fused = HybridRetriever._rrf([vec, bm25])

    assert {cid for cid, _ in fused} == {"a", "b", "x", "y"}
    scores = {cid: score for cid, score in fused}
    # Rank-1 entries score equally; rank-2 entries score equally and lower.
    assert scores["a"] == scores["x"] == _rrf_score(1)
    assert scores["b"] == scores["y"] == _rrf_score(2)
    assert scores["a"] > scores["b"]
    # The two rank-1 ids sort ahead of the two rank-2 ids.
    assert set([cid for cid, _ in fused][:2]) == {"a", "x"}


def test_rrf_tie_breaks_on_insertion_order() -> None:
    # Two ids that never co-occur but land at the same rank tie on score; the
    # sort is stable so the first one inserted (seen) wins the ordering.
    fused = HybridRetriever._rrf([[("first", 1.0)], [("second", 1.0)]])
    assert [cid for cid, _ in fused] == ["first", "second"]
    assert fused[0][1] == fused[1][1] == _rrf_score(1)


def test_rrf_overlapping_id_beats_singletons() -> None:
    # An id present in both rankings accumulates two contributions and should
    # outrank ids that appear only once, even at rank 1.
    vec = [("shared", 0.9), ("only_vec", 0.8)]
    bm25 = [("only_bm25", 5.0), ("shared", 4.0)]
    fused = HybridRetriever._rrf([vec, bm25])

    assert fused[0][0] == "shared"
    scores = {cid: score for cid, score in fused}
    assert scores["shared"] == _rrf_score(1) + _rrf_score(2)
    assert scores["shared"] > scores["only_vec"]
    assert scores["shared"] > scores["only_bm25"]


def test_rrf_score_uses_k_constant() -> None:
    # Pin the exact arithmetic so a change to RRF_K is caught by a test.
    fused = HybridRetriever._rrf([[("a", 0.0)]])
    assert fused[0][1] == 1.0 / (RRF_K + 1)


# --------------------------------------------------------------------------- #
# _tokenize
# --------------------------------------------------------------------------- #


def test_tokenize_lowercases_and_splits_on_whitespace() -> None:
    assert _tokenize("CBA Dividend Announcement") == ["cba", "dividend", "announcement"]


def test_tokenize_collapses_runs_of_whitespace() -> None:
    assert _tokenize("  CBA   \t  dividend\n payment  ") == ["cba", "dividend", "payment"]


def test_tokenize_empty_string_yields_empty_list() -> None:
    assert _tokenize("") == []


def test_tokenize_whitespace_only_yields_empty_list() -> None:
    assert _tokenize("   \t\n  ") == []


def test_tokenize_strips_punctuation_but_keeps_numbers_whole() -> None:
    assert _tokenize("BHP's $2.40 dividend.") == ["bhp", "2.40", "dividend"]
    assert _tokenize("dividend?") == _tokenize("dividend")
    assert _tokenize("Appendix 3A.1: 1,234,567 half-year") == ["appendix", "3a.1", "1234567", "half", "year"]


# --------------------------------------------------------------------------- #
# Retrieval against an in-memory Qdrant
# --------------------------------------------------------------------------- #

_CORPUS: list[dict[str, Any]] = [
    # (13:30 UTC on 28 Feb is already 1 March in Sydney)
    {
        "code": "CBA",
        "headline": "Dividend Announcement",
        "text": "Payment of $2.40.",
        "at": "2026-02-28T13:30:00+00:00",
    },
    {"code": "CBA", "headline": "Trading Update", "text": "Margins were stable.", "at": "2026-05-10T00:00:00Z"},
    {
        "code": "BHP",
        "headline": "Quarterly Report",
        "text": "Iron ore volumes rose.",
        "at": "2026-03-20T00:00:00+00:00",
    },
    {"code": "WBC", "headline": "Notice", "text": "Undated filing.", "at": None},
]


class _FakeEmbedder(Embedder):
    def __init__(self) -> None:
        super().__init__("fake")

    def encode_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _records() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": f"{r['code']}_{i}:0",
            "ann_id": f"{r['code']}_{i}",
            "asx_code": r["code"],
            "chunk_idx": 0,
            "page_num": 1,
            "text": r["text"],
            "headline": r["headline"],
            "released_at": r["at"],
            "asx_page_url": f"https://example.invalid/{i}",
        }
        for i, r in enumerate(_CORPUS)
    ]


@pytest.fixture
def corpus_path(tmp_path: Path) -> Path:
    path = tmp_path / "bm25.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _records()) + "\n\n", encoding="utf-8")
    return path


@pytest.fixture
def retriever(corpus_path: Path) -> HybridRetriever:
    client = QdrantClient(":memory:")
    name = get_settings().qdrant_collection
    client.create_collection(name, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    client.upsert(name, [PointStruct(id=i, vector=[1.0, i / 10], payload=rec) for i, rec in enumerate(_records())])
    return HybridRetriever(corpus_path, qdrant=client, embedder=_FakeEmbedder())


def _ids(chunks: list[RetrievedChunk]) -> set[str]:
    return {c.chunk.chunk_id for c in chunks}


def test_unfiltered_retrieval_returns_the_corpus_with_metadata(retriever: HybridRetriever) -> None:
    result = retriever.search("anything")
    assert result.degraded_reason is None
    assert _ids(result.chunks) == {"CBA_0:0", "CBA_1:0", "BHP_2:0", "WBC_3:0"}
    top = result.chunks[0].chunk
    assert top.headline == "Dividend Announcement"
    assert top.released_at == datetime(2026, 2, 28, 13, 30, tzinfo=UTC)


# Each side is checked on its own: fused, one could mask a mistake in the other.
@pytest.mark.parametrize("vector_only", [True, False])
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("CBA", {"CBA_0:0", "CBA_1:0"}),
        ("announced in March 2026", {"CBA_0:0", "BHP_2:0"}),
        ("CBA announcements in March 2026", {"CBA_0:0"}),
        ("announced since 2026-03-02", {"CBA_1:0", "BHP_2:0"}),
        ("announced before 2026-03-20", {"CBA_0:0"}),
        ("announcements by CBA and BHP released before 2026-05-01", {"CBA_0:0", "BHP_2:0"}),
        ("announced on 2099-12-31", set()),
    ],
)
def test_filters_agree_between_qdrant_and_bm25(
    retriever: HybridRetriever, question: str, expected: set[str], vector_only: bool
) -> None:
    mfilter = _regex_filter(question)
    if vector_only:
        hits = retriever._vector_search("q", 50, mfilter)
    else:
        every_term = " ".join(f"{r['headline']} {r['text']}" for r in _CORPUS)
        hits = retriever._bm25_search(every_term, 50, mfilter)
    assert {cid for cid, _ in hits} == expected


def test_bm25_matches_headline_and_ignores_unrelated_docs(retriever: HybridRetriever) -> None:
    assert [cid for cid, _ in retriever._bm25_search("dividend?", 50, None)] == ["CBA_0:0"]
    assert retriever._bm25_search("zzz", 50, None) == []


def test_bm25_keeps_a_match_whose_idf_is_zero(tmp_path: Path) -> None:
    # A term in exactly half the documents has an IDF of 0 in BM25Okapi.
    path = tmp_path / "two.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _records()[:2]), encoding="utf-8")
    small = HybridRetriever(path, qdrant=QdrantClient(":memory:"), embedder=_FakeEmbedder())
    assert [cid for cid, _ in small._bm25_search("dividend", 50, None)] == ["CBA_0:0"]


def test_missing_collection_degrades_to_bm25_and_says_so(corpus_path: Path) -> None:
    retriever = HybridRetriever(corpus_path, qdrant=QdrantClient(":memory:"), embedder=_FakeEmbedder())
    result = retriever.search("iron ore")
    assert _ids(result.chunks) == {"BHP_2:0"}
    assert result.degraded_reason is not None
    assert _ids(retriever.retrieve("iron ore")) == {"BHP_2:0"}


def test_unreachable_qdrant_degrades_to_bm25(corpus_path: Path) -> None:
    # Port 9 on loopback refuses connections.
    client = QdrantClient(url="http://127.0.0.1:9", timeout=1, check_compatibility=False)
    result = HybridRetriever(corpus_path, qdrant=client, embedder=_FakeEmbedder()).search("iron ore")
    assert _ids(result.chunks) == {"BHP_2:0"}
    assert result.degraded_reason is not None


def test_known_codes_and_page_url(retriever: HybridRetriever) -> None:
    assert retriever.known_codes == {"CBA", "BHP", "WBC"}
    assert retriever.page_url("BHP_2:0") == "https://example.invalid/2"
    assert retriever.page_url("missing:0") == ""


@pytest.mark.parametrize("contents", [None, "", "\n"])
def test_missing_or_empty_corpus_retrieves_nothing(tmp_path: Path, contents: str | None) -> None:
    path = tmp_path / "corpus.jsonl"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    retriever = HybridRetriever(path, qdrant=QdrantClient(":memory:"), embedder=_FakeEmbedder())
    assert retriever.retrieve("dividend") == []


def test_recency_question_pulls_in_a_newer_lower_ranked_announcement(tmp_path: Path) -> None:
    # Ten old announcements outscore the newest one, which sits outside the top k.
    records = [
        {**_records()[0], "chunk_id": f"OLD_{i}:0", "ann_id": f"OLD_{i}", "text": "dividend", "headline": "Dividend"}
        for i in range(10)
    ]
    new = {"chunk_id": "NEW:0", "ann_id": "NEW", "headline": "", "released_at": "2026-08-01T00:00:00Z"}
    records.append({**_records()[0], **new, "text": "dividend " + "unrelated words " * 20})
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    retriever = HybridRetriever(path, qdrant=QdrantClient(":memory:"), embedder=_FakeEmbedder())
    assert "NEW:0" not in _ids(retriever.retrieve("the dividend", k=4))
    recent = retriever.retrieve("the latest dividend", k=4)
    assert "NEW:0" in _ids(recent) and len(recent) == 4


@pytest.mark.parametrize("stale_id", ["DELETED:0", "CBA_0:0"])
def test_stale_vector_hit_does_not_displace_a_live_match(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch, stale_id: str
) -> None:
    # One id is gone locally; the other is here but belongs to a company outside the filter.
    monkeypatch.setattr(retriever, "_vector_search", lambda *_: [(stale_id, 0.9)])
    result = retriever.search("iron ore", k=1, mfilter=MetadataFilter(asx_codes={"BHP"}))
    assert _ids(result.chunks) == {"BHP_2:0"}
