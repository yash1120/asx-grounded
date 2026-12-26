from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from asx_grounded.config import get_settings
from asx_grounded.models import RetrievedChunk
from asx_grounded.retrieval.rerank import CrossEncoderReranker
from tests.conftest import make_retrieved


class _FakeModel:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], **_: Any) -> list[float]:
        self.pairs = pairs
        return self.scores


def _rerank(scores: list[float], top_k: int | None = None) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    candidates = [make_retrieved(f"CBA:{i}", "CBA", f"text {i}") for i in range(len(scores))]
    reranker = CrossEncoderReranker()
    reranker._model = _FakeModel(scores)
    return candidates, reranker.rerank("q", candidates, top_k)


@pytest.fixture
def threshold_030(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "min_relevance_score", 0.30)


@pytest.mark.usefixtures("threshold_030")
def test_orders_by_score_and_drops_irrelevant() -> None:
    _, kept = _rerank([0.4, 0.1, 0.9, 0.30])
    assert [c.chunk.chunk_id for c in kept] == ["CBA:2", "CBA:0", "CBA:3"]
    assert [c.rerank_score for c in kept] == [0.9, 0.4, 0.30]


@pytest.mark.usefixtures("threshold_030")
def test_nothing_relevant_returns_empty_so_the_caller_refuses() -> None:
    assert _rerank([0.29, 0.01])[1] == []


def test_respects_top_k() -> None:
    assert len(_rerank([0.9, 0.8, 0.7], top_k=2)[1]) == 2


def test_does_not_mutate_candidates() -> None:
    candidates, _ = _rerank([0.5, 0.6])
    assert [c.rerank_score for c in candidates] == [1.0, 1.0]


def test_headline_is_scored_with_the_text() -> None:
    candidate = make_retrieved("CBA:0", "CBA", "Payment of $2.40.")
    candidate.chunk.headline = "Dividend Announcement"
    reranker = CrossEncoderReranker()
    model = reranker._model = _FakeModel([0.9])
    reranker.rerank("q", [candidate])
    assert model.pairs == [("q", "CBA: Dividend Announcement\nPayment of $2.40.")]


def test_empty_candidates_never_load_the_model() -> None:
    assert CrossEncoderReranker().rerank("q", []) == []


def test_loads_the_model_with_sigmoid_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers
    from torch.nn import Sigmoid

    seen: dict[str, Any] = {}
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda _name, **kwargs: seen.update(kwargs))
    CrossEncoderReranker()._ensure()
    assert isinstance(seen["activation_fn"], Sigmoid)


def _dated(chunk_id: str, code: str, day: int | None) -> RetrievedChunk:
    candidate = make_retrieved(chunk_id, chunk_id.split(":")[0], "text", code)
    candidate.chunk.released_at = datetime(2026, 1, day, tzinfo=UTC) if day else None
    return candidate


def _rerank_dated(query: str, scored: list[tuple[RetrievedChunk, float]], top_k: int) -> list[str]:
    reranker = CrossEncoderReranker()
    reranker._model = _FakeModel([score for _, score in scored])
    return [c.chunk.chunk_id for c in reranker.rerank(query, [c for c, _ in scored], top_k)]


SCORED = [
    (_dated("A:0", "CBA", 1), 0.9),
    (_dated("A:1", "CBA", 1), 0.8),
    (_dated("B:0", "CBA", 2), 0.7),
    (_dated("U:0", "CBA", None), 0.6),
    (_dated("NEW:0", "CBA", 20), 0.4),
    (_dated("IRRELEVANT:0", "CBA", 30), 0.1),
]


@pytest.mark.parametrize("query", ["What was the most recent dividend?", "latest results", "Has CBA recently paid?"])
def test_recency_question_keeps_the_newest_relevant_announcement(query: str) -> None:
    assert _rerank_dated(query, SCORED, 2) == ["A:0", "NEW:0"]


def test_recency_reservation_is_capped_at_half() -> None:
    assert _rerank_dated("latest dividend", SCORED, 4) == ["A:0", "A:1", "B:0", "NEW:0"]


def test_other_questions_rank_by_relevance_alone() -> None:
    assert _rerank_dated("What was the dividend?", SCORED, 2) == ["A:0", "A:1"]


def test_recency_slots_are_shared_between_companies() -> None:
    scored = [
        (_dated("OLD:0", "CBA", 1), 0.9),
        (_dated("OLD:1", "CBA", 1), 0.9),
        (_dated("OLD:2", "CBA", 1), 0.9),
        (_dated("C1:0", "CBA", 20), 0.5),
        (_dated("C2:0", "CBA", 21), 0.5),
        (_dated("W1:0", "WBC", 5), 0.4),
    ]
    assert _rerank_dated("Compare the latest dividends of CBA and WBC", scored, 4) == ["OLD:0", "OLD:1", "C2:0", "W1:0"]


def test_model_comes_from_settings_unless_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "reranker_model", "some/reranker")
    assert CrossEncoderReranker()._model_name == "some/reranker"
    assert CrossEncoderReranker("other/reranker")._model_name == "other/reranker"
