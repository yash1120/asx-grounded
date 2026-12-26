from __future__ import annotations

from datetime import UTC, datetime
from itertools import pairwise

from asx_grounded.ingestion.chunk import chunk_pdf
from tests.conftest import make_parsed_pdf


def test_chunks_have_stable_ids_and_metadata() -> None:
    parsed = make_parsed_pdf(ann_id="CBA_2026-02-01_001")
    chunks = chunk_pdf(parsed, asx_code="CBA", target_tokens=80, overlap_tokens=20)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "CBA_2026-02-01_001:0"
    assert chunks[0].ann_id == "CBA_2026-02-01_001"
    assert chunks[0].asx_code == "CBA"
    assert all(c.page_num in {1, 2} for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_oversized_sentence_is_split_to_target() -> None:
    # Anything over the target would be silently truncated by the embedder and reranker.
    parsed = make_parsed_pdf(ann_id="LONG", pages=["Word " * 1500])
    chunks = chunk_pdf(parsed, asx_code="LONG", target_tokens=50, overlap_tokens=10)
    assert len(chunks) > 20
    assert all(0 < c.token_count <= 50 for c in chunks)


def test_table_splits_on_row_boundaries() -> None:
    rows = [f"Segment {i} revenue 1,{i:03d}.5 cost 2,{i:03d}.7" for i in range(100)]
    parsed = make_parsed_pdf(ann_id="TBL", pages=["\n".join(rows)])
    chunks = chunk_pdf(parsed, asx_code="TBL", target_tokens=100, overlap_tokens=30)
    assert all(c.token_count <= 100 for c in chunks)
    assert all(line in rows for c in chunks for line in c.text.splitlines())
    assert {line for c in chunks for line in c.text.splitlines()} == set(rows)
    # Adjacent chunks share whole rows.
    assert all(set(a.text.splitlines()) & set(b.text.splitlines()) for a, b in pairwise(chunks))


def test_unbroken_run_of_characters_is_split() -> None:
    text = "x9Q" * 1000
    chunks = chunk_pdf(make_parsed_pdf(pages=[text]), asx_code="X", target_tokens=50, overlap_tokens=0)
    assert "".join(c.text for c in chunks) == text
    assert all(c.token_count <= 50 for c in chunks)


def test_chunks_are_verbatim_and_overlap_never_exceeds_target() -> None:
    page = " ".join(f"Sentence {i} has {'many ' * (i % 40)}words." for i in range(120))
    chunks = chunk_pdf(make_parsed_pdf(pages=[page]), asx_code="X", target_tokens=60, overlap_tokens=30)
    assert all(c.text in page for c in chunks)
    assert all(c.token_count <= 60 for c in chunks)


def test_special_token_text_does_not_crash() -> None:
    chunks = chunk_pdf(make_parsed_pdf(pages=["See <|endoftext|> marker."]), asx_code="X")
    assert chunks[0].text == "See <|endoftext|> marker."


def test_headline_and_release_date_are_carried() -> None:
    released = datetime(2026, 2, 1, tzinfo=UTC)
    chunks = chunk_pdf(make_parsed_pdf(), asx_code="CBA", headline="Dividend", released_at=released)
    assert all(c.headline == "Dividend" and c.released_at == released for c in chunks)


def test_empty_page_skipped() -> None:
    parsed = make_parsed_pdf(ann_id="EMPTY", pages=["", "Real content goes here. With sentences."])
    chunks = chunk_pdf(parsed, asx_code="EMPTY", target_tokens=80, overlap_tokens=20)
    assert all(c.page_num == 2 for c in chunks)
