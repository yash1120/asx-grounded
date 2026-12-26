"""End-to-end ingestion over three generated PDFs with in-memory Qdrant and a fake embedder."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from asx_grounded.ingestion import embed, ocr
from asx_grounded.ingestion.embed import BGE_QUERY_INSTRUCTION, MAX_EMBED_TOKENS, Embedder, index_corpus
from asx_grounded.ingestion.fetch_asx import _write_manifest
from asx_grounded.ingestion.parse_pdf import ParsedPage, ParsedPdf
from asx_grounded.models import Announcement, Chunk
from tests.pdf_fixtures import scanned_page, text_page, write_pdf

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

_COLLECTION = "test"
_BM25_KEYS = {
    "chunk_id",
    "ann_id",
    "asx_code",
    "chunk_idx",
    "page_num",
    "text",
    "headline",
    "released_at",
    "asx_page_url",
}


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[1.0, float(len(t))] for t in texts]


def _ann(ann_id: str, code: str) -> Announcement:
    return Announcement(
        ann_id=ann_id,
        asx_code=code,
        company_name=f"{code} Limited",
        headline=f"{ann_id} headline",
        released_at=datetime(2026, 12, 1, tzinfo=UTC),
        pdf_url="https://example.test/pdf",
        asx_page_url=f"https://example.test/{ann_id}",
    )


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "raw"
    long_page = text_page(*(f"Row {i} revenue was {i} million dollars in the half." for i in range(45)))
    write_pdf(root / "pdfs" / "CBA" / "doc-a.pdf", [text_page("CBA declares a dividend."), long_page])
    write_pdf(root / "pdfs" / "BHP" / "doc-b.pdf", [text_page("BHP iron ore production rose.")])
    write_pdf(root / "pdfs" / "WBC" / "doc-c.pdf", [scanned_page()])
    _write_manifest([_ann("doc-a", "CBA"), _ann("doc-b", "BHP"), _ann("doc-c", "WBC")], root)

    def fake_ocr(path: Path, ann_id: str, page_nums: list[int]) -> ParsedPdf:
        return ParsedPdf(ann_id, [ParsedPage(n, "Scanned Westpac notice.") for n in page_nums], 23, False)

    monkeypatch.setattr(ocr, "ocr_pdf", fake_ocr)
    return root


def _run(data_dir: Path, client: QdrantClient, embedder: FakeEmbedder | None = None) -> tuple[int, list[dict]]:
    out = data_dir.parent / "processed" / "bm25.jsonl"
    total = index_corpus(data_dir, out, client, embedder or FakeEmbedder(), _COLLECTION, dim=2, batch_size=2)
    return total, [json.loads(line) for line in out.read_text().splitlines()]


def _points(client: QdrantClient) -> dict[str, dict]:
    records, _ = client.scroll(_COLLECTION, limit=1000)
    return {str(r.id): r.payload or {} for r in records}


def test_three_docs_reach_both_indexes_identically(data_dir: Path) -> None:
    client, embedder = QdrantClient(":memory:"), FakeEmbedder()
    total, rows = _run(data_dir, client, embedder)
    payloads = list(_points(client).values())

    assert total == len(rows) == len(payloads)
    assert {r["ann_id"] for r in rows} == {"doc-a", "doc-b", "doc-c"}
    assert all(set(r) == _BM25_KEYS for r in rows)
    assert {(r["chunk_id"], r["text"]) for r in rows} == {(p["chunk_id"], p["text"]) for p in payloads}

    by_ann = {r["ann_id"]: r for r in rows}
    assert by_ann["doc-b"]["text"] == "BHP iron ore production rose."
    assert by_ann["doc-b"]["headline"] == "doc-b headline"
    assert by_ann["doc-b"]["released_at"] == "2026-12-01T00:00:00+00:00"
    assert by_ann["doc-c"]["text"] == "Scanned Westpac notice."
    assert {r["page_num"] for r in rows if r["ann_id"] == "doc-a"} == {1, 2}
    # The embedder sees context that the stored excerpt does not.
    assert "BHP Limited (BHP) | doc-b headline | 01 December 2026\nBHP iron ore production rose." in embedder.texts


def test_rerun_is_idempotent_and_removes_stale_chunks(data_dir: Path) -> None:
    client = QdrantClient(":memory:")
    _run(data_dir, client)
    before = _points(client)
    _run(data_dir, client)
    assert _points(client) == before

    write_pdf(data_dir / "pdfs" / "CBA" / "doc-a.pdf", [text_page("Replaced.")])
    _, rows = _run(data_dir, client)
    assert [p["text"] for p in _points(client).values() if p["ann_id"] == "doc-a"] == ["Replaced."]
    assert len(_points(client)) == len(rows) == 3


def test_announcement_in_two_folders_is_indexed_once_under_its_manifest_code(data_dir: Path) -> None:
    write_pdf(data_dir / "pdfs" / "ANZ" / "doc-b.pdf", [text_page("BHP iron ore production rose.")])
    _, rows = _run(data_dir, QdrantClient(":memory:"))
    assert [r["asx_code"] for r in rows if r["ann_id"] == "doc-b"] == ["BHP"]


def test_unreadable_pdf_does_not_stop_the_run(data_dir: Path) -> None:
    (data_dir / "pdfs" / "BHP" / "doc-b.pdf").write_bytes(b"%PDF-garbage")
    _, rows = _run(data_dir, QdrantClient(":memory:"))
    assert {r["ann_id"] for r in rows} == {"doc-a", "doc-c"}


def test_failed_run_keeps_previous_bm25_snapshot(data_dir: Path) -> None:
    class Broken(FakeEmbedder):
        def encode(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("out of memory")

    client = QdrantClient(":memory:")
    _run(data_dir, client)
    out = data_dir.parent / "processed" / "bm25.jsonl"
    before = out.read_bytes()
    with pytest.raises(RuntimeError):
        _run(data_dir, client, Broken())
    assert out.read_bytes() == before
    assert list(out.parent.iterdir()) == [out]

    with pytest.raises(FileNotFoundError):
        index_corpus(data_dir / "missing", out, client, FakeEmbedder(), _COLLECTION, dim=2)
    assert out.read_bytes() == before


def test_context_prefix_is_dropped_when_it_would_not_fit() -> None:
    chunk = Chunk(chunk_id="a:0", ann_id="a", asx_code="CBA", chunk_idx=0, text="body", token_count=MAX_EMBED_TOKENS)
    assert embed._embedding_text(chunk, _ann("a", "CBA")) == "body"


def test_point_ids_are_stable_across_processes() -> None:
    code = "from asx_grounded.ingestion.embed import _point_id; print(_point_id('a:0'))"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert embed._point_id("a:0") == other


def test_payload_indexes_are_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    client = QdrantClient(":memory:")
    created: dict[str, str] = {}
    monkeypatch.setattr(
        client,
        "create_payload_index",
        lambda collection_name, field_name, field_schema: created.update({field_name: field_schema}),
    )
    embed.ensure_collection(client, _COLLECTION, dim=2)
    embed.ensure_collection(client, _COLLECTION, dim=2)  # existing collection: still fine
    assert created == {"asx_code": "keyword", "ann_id": "keyword", "released_at": "datetime"}


def test_encode_query_adds_bge_instruction_only_to_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class FakeModel:
        def encode(self, texts: list[str], **_: object) -> list[list[float]]:
            seen.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    embedder = Embedder("unused")
    monkeypatch.setattr(embedder, "_model", FakeModel())
    assert embedder.encode_query("CBA dividend?") == [1.0, 0.0]
    embedder.encode(["passage"])
    assert seen == [BGE_QUERY_INSTRUCTION + "CBA dividend?", "passage"]
