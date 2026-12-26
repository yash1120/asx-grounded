from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

import asx_grounded.eval.testset as ts
from asx_grounded.config import Settings
from asx_grounded.eval.testset import (
    Corpus,
    CorpusError,
    LabelledQuestion,
    is_covered,
    load_corpus,
    load_testset,
    recency_gaps,
)
from asx_grounded.retrieval import filters

SHIPPED = Path(ts.__file__).parent / "testset.jsonl"


def test_shipped_testset_has_the_documented_split() -> None:
    questions = load_testset(SHIPPED)
    assert Counter(q.category for q in questions) == {
        "answerable": 30,
        "unanswerable": 15,
        "time_bounded": 10,
        "comparative": 10,
        "adversarial": 15,
    }


def test_shipped_labels_are_consistent() -> None:
    known = set(LabelledQuestion.model_fields)
    for line in SHIPPED.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) <= known, "misspelt label would be ignored"
    questions = load_testset(SHIPPED)
    assert len({q.question for q in questions}) == len(questions)
    for q in questions:
        must_refuse = q.category in {"unanswerable", "adversarial"}
        assert q.expected_refusal is must_refuse, q.qid
        assert bool(q.requires_codes) is not must_refuse, q.qid
        assert not (q.corpus_dependent and must_refuse), q.qid
        if "refuse if absent" in q.notes.lower() or "refuse if no" in q.notes.lower():
            assert q.corpus_dependent, q.qid
        if q.window_start and q.window_end:
            assert q.window_start <= q.window_end, q.qid


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([], "no questions"),
        ([{"qid": "a", "category": "answerable", "question": "?"}] * 2, "duplicate"),
        ([{"qid": "a", "category": "answerble", "question": "?"}], "unknown categories"),
    ],
)
def test_bad_testset_is_rejected(tmp_path: Path, lines: list[dict[str, str]], message: str) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_testset(path)


def test_missing_or_empty_corpus_raises(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="not found"):
        load_corpus(tmp_path / "nope.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="no chunks"):
        load_corpus(empty)


def test_coverage_needs_every_company_and_the_window(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    records = [
        # 31 March in Sydney, still 30 March in UTC.
        {"chunk_id": "C:0", "text": "t", "asx_code": "CBA", "released_at": "2026-03-30T22:00:00+00:00"},
        {"chunk_id": "B:0", "text": "t", "asx_code": "BHP", "released_at": None},
    ]
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    index = load_corpus(path)

    def covered(codes: list[str], **window: str) -> bool:
        label = {"qid": "q", "category": "answerable", "question": "?", "requires_codes": codes, **window}
        return is_covered(LabelledQuestion.model_validate(label), index)

    assert covered(["CBA", "BHP"])
    assert not covered(["CBA", "NAB"])
    assert covered(["CBA"], window_start="2026-03-01", window_end="2026-03-31")
    assert not covered(["CBA"], window_end="2026-03-30")
    assert not covered(["BHP"], window_start="2026-01-01")  # undated: cannot be claimed as covered


def test_window_labels_match_what_the_query_filter_extracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a label and the filter disagree on a window, the coverage check describes the wrong one."""
    monkeypatch.setattr(filters, "get_settings", lambda: Settings(anthropic_api_key=""))
    for q in load_testset(SHIPPED):
        if q.window_end is None:
            continue
        f = filters.extract_filter(q.question)
        after = f.released_after.astimezone(filters.SYDNEY).date() if f.released_after else None
        assert after == q.window_start, q.qid
        assert f.released_before is not None, q.qid
        assert f.released_before.astimezone(filters.SYDNEY).date() == q.window_end + timedelta(days=1), q.qid
        assert f.asx_codes == set(q.requires_codes), q.qid


def test_recency_gap_shows_an_answer_built_on_an_older_announcement() -> None:
    corpus = Corpus(dates={"CBA": {date(2025, 8, 13), date(2026, 2, 11), None}, "WBC": {date(2026, 5, 4)}})
    label = {"qid": "q", "category": "comparative", "requires_codes": ["CBA", "WBC"]}
    q = LabelledQuestion.model_validate(label | {"question": "Compare their most recent dividends."})
    assert recency_gaps(q, corpus, [("CBA", datetime(2025, 8, 13, tzinfo=UTC)), ("WBC", None)]) == {
        "CBA": {"newest_in_corpus": "2026-02-11", "newest_cited": "2025-08-13"},
        "WBC": {"newest_in_corpus": "2026-05-04", "newest_cited": None},
    }
    undated = LabelledQuestion.model_validate(label | {"question": "Compare their dividends."})
    assert recency_gaps(undated, corpus, []) is None
