"""Load the hand-labelled test set and check it against the corpus.

Whether "What dividend did NAB declare?" is answerable depends on whether NAB is
in the corpus at all. The labels state what a question needs (companies and,
where the question names one, a date window) so the runner can report which
questions this particular corpus covers instead of silently assuming all of them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from asx_grounded.models import EvalQuestion
from asx_grounded.retrieval.filters import SYDNEY, parse_released

CATEGORIES = frozenset({"answerable", "unanswerable", "time_bounded", "comparative", "adversarial"})


class CorpusError(RuntimeError):
    """The BM25 corpus is missing or empty, so an eval would only measure refusals."""


class LabelledQuestion(EvalQuestion):
    requires_codes: list[str] = Field(default_factory=list)  # every company the answer needs
    window_start: date | None = None
    window_end: date | None = None  # inclusive
    # Asks about an event that may never have happened, so answering and refusing
    # are both acceptable until someone hand-checks the corpus.
    corpus_dependent: bool = False

    def refusal_ok(self, refused: bool) -> bool:
        return self.corpus_dependent or refused == self.expected_refusal


def load_testset(path: Path) -> list[LabelledQuestion]:
    with path.open(encoding="utf-8") as fh:
        questions = [LabelledQuestion.model_validate_json(line) for line in fh if line.strip()]
    if not questions:
        raise ValueError(f"no questions in {path}")
    duplicates = [qid for qid, n in Counter(q.qid for q in questions).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate qids in {path}: {duplicates}")
    unknown = sorted({q.category for q in questions} - CATEGORIES)
    if unknown:
        raise ValueError(f"unknown categories in {path}: {unknown}")
    return questions


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def shared_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """The fields that filtering and citations read, normalised so either index's copy compares equal."""
    return {
        "asx_code": record.get("asx_code"),
        "released_at": parse_released(record.get("released_at")),  # aware, so compares as an instant
        "page_num": record.get("page_num"),
        "asx_page_url": record.get("asx_page_url") or "",
    }


@dataclass(slots=True)
class Corpus:
    n_chunks: int = 0
    texts: dict[str, str] = field(default_factory=dict)  # chunk_id -> text
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)  # chunk_id -> shared_fields
    # asx_code -> Sydney release dates of its chunks (None when the announcement is undated)
    dates: dict[str, set[date | None]] = field(default_factory=dict)

    def dates_in_window(self, code: str, q: LabelledQuestion) -> set[date]:
        start, end = q.window_start or date.min, q.window_end or date.max
        return {d for d in self.dates.get(code, ()) if d is not None and start <= d <= end}


def sydney_date(released: datetime | None) -> date | None:
    return released.astimezone(SYDNEY).date() if released else None


def load_corpus(path: Path) -> Corpus:
    if not path.exists():
        raise CorpusError(f"BM25 corpus not found at {path}; run `make ingest embed` or download it first")
    corpus = Corpus()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            corpus.n_chunks += 1
            corpus.texts[record["chunk_id"]] = record["text"]
            corpus.fields[record["chunk_id"]] = shared_fields(record)
            released_on = sydney_date(parse_released(record.get("released_at")))
            corpus.dates.setdefault(record["asx_code"], set()).add(released_on)
    if not corpus.n_chunks:
        raise CorpusError(f"BM25 corpus at {path} has no chunks")
    return corpus


def is_covered(q: LabelledQuestion, corpus: Corpus) -> bool:
    """True if every required company has an announcement (inside the window, if any).

    Necessary, not sufficient: it cannot tell whether those announcements mention
    the metric being asked about.
    """
    windowed = q.window_start is not None or q.window_end is not None
    return all(corpus.dates_in_window(c, q) if windowed else c in corpus.dates for c in q.requires_codes)


_MOST_RECENT_RE = re.compile(r"\b(?:most[- ]recent(?:ly)?|latest)\b", re.IGNORECASE)


def recency_gaps(
    q: LabelledQuestion, corpus: Corpus, cited: list[tuple[str, datetime | None]]
) -> dict[str, dict[str, str | None]] | None:
    """For a "most recent" question: newest announcement in the corpus vs newest one cited, per company.

    A diagnostic, not a verdict. The newest announcement may be about something
    else, so a gap says "check this one", not "wrong". None if not applicable.
    """
    if not q.requires_codes or not _MOST_RECENT_RE.search(q.question):
        return None
    out: dict[str, dict[str, str | None]] = {}
    for code in q.requires_codes:
        in_corpus = corpus.dates_in_window(code, q)
        in_answer = {d for c, released in cited if c == code and (d := sydney_date(released))}
        out[code] = {
            "newest_in_corpus": max(in_corpus).isoformat() if in_corpus else None,
            "newest_cited": max(in_answer).isoformat() if in_answer else None,
        }
    return out
