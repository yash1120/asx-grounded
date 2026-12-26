"""The eval preflight compares sampled chunks on everything filters and citations depend on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from asx_grounded.eval.preflight import check_vector_index
from asx_grounded.eval.testset import CorpusError, load_corpus
from asx_grounded.ingestion.embed import _point_id

_RECORD = {
    "chunk_id": "a:0",
    "ann_id": "a",
    "asx_code": "CBA",
    "chunk_idx": 0,
    "page_num": 1,
    "text": "Dividend declared.",
    "released_at": "2026-02-11T00:00:00+00:00",
    "asx_page_url": "https://example.test/a",
}


def _check(tmp_path: Path, bm25: dict[str, Any], payload: dict[str, Any]) -> None:
    path = tmp_path / "bm25.jsonl"
    path.write_text(json.dumps(bm25))
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    client.upsert("c", [qm.PointStruct(id=_point_id("a:0"), vector=[1.0, 0.0], payload=payload)])
    check_vector_index(client, "c", load_corpus(path))


@pytest.mark.parametrize(
    "change",
    [
        {"text": "Other."},
        {"asx_code": "BHP"},
        {"released_at": "2026-02-12T00:00:00+00:00"},
        {"released_at": None},
        {"page_num": 2},
        {"asx_page_url": "https://example.test/b"},
    ],
)
def test_any_differing_field_is_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    with pytest.raises(CorpusError, match="out of step"):
        _check(tmp_path, _RECORD, _RECORD | change)


def test_same_instant_in_another_offset_passes(tmp_path: Path) -> None:
    _check(tmp_path, _RECORD, _RECORD | {"released_at": "2026-02-11T11:00:00+11:00"})


def test_announcement_without_metadata_passes(tmp_path: Path) -> None:
    # Ingestion writes null/"" to BM25 but omits these keys from the Qdrant payload.
    payload = {k: v for k, v in _RECORD.items() if k not in {"released_at", "asx_page_url"}}
    _check(tmp_path, _RECORD | {"released_at": None, "asx_page_url": ""}, payload)
