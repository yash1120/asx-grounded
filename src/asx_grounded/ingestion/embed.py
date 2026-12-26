"""Embed chunks with bge-large-en-v1.5, upsert to Qdrant and snapshot the BM25 corpus.

Both indexes are fed from one parse/OCR/chunk pass so they always hold the same chunk ids.

The embedder is loaded lazily so importing this module doesn't pull torch into
processes that don't need it (e.g. the API container in production can use a
pre-built collection without ever loading the model).
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Protocol

import structlog
import typer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from asx_grounded.config import get_settings
from asx_grounded.ingestion._io import atomic_write
from asx_grounded.ingestion.chunk import chunk_pdf, token_count
from asx_grounded.ingestion.fetch_asx import load_manifest
from asx_grounded.ingestion.ocr import fill_scanned_pages
from asx_grounded.ingestion.parse_pdf import parse_pdf
from asx_grounded.models import Announcement, Chunk

log = structlog.get_logger()
app = typer.Typer(help="Embed parsed chunks and push to Qdrant.")

# From the bge-large-en-v1.5 model card: queries take this instruction, passages take none.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# cl100k tokens allowed for context prefix + chunk; see chunk.py for the headroom under BGE's 512.
MAX_EMBED_TOKENS = 440

UPSERT_BATCH = 64  # points per request; keeps bodies well under Qdrant's 32 MB limit


class SupportsEncode(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class Embedder:
    """Lazy wrapper around sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any | None = None
        self._load_lock = threading.Lock()  # concurrent first requests must not load it twice

    def _ensure(self) -> Any:
        with self._load_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                log.info("embed.loading_model", model=self._model_name)
                self._model = SentenceTransformer(self._model_name)
            return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure()
        embs = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, e)) for e in embs]

    def encode_query(self, text: str) -> list[float]:
        """Embed a search query with the instruction bge expects on the query side only."""
        return self.encode([BGE_QUERY_INSTRUCTION + text])[0]


def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    """Create the collection if needed, plus the payload indexes that filtering relies on."""
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=qdrant_models.VectorParams(
                size=dim,
                distance=qdrant_models.Distance.COSINE,
            ),
        )
        log.info("qdrant.collection_created", name=name, dim=dim)
    # Idempotent, so collections created before the indexes existed get them too.
    for field_name, schema in (
        ("asx_code", qdrant_models.PayloadSchemaType.KEYWORD),
        ("ann_id", qdrant_models.PayloadSchemaType.KEYWORD),  # used to delete stale chunks
        ("released_at", qdrant_models.PayloadSchemaType.DATETIME),
    ):
        client.create_payload_index(collection_name=name, field_name=field_name, field_schema=schema)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"asx-grounded:{chunk_id}"))


def _embedding_text(chunk: Chunk, ann: Announcement | None) -> str:
    """Chunk text prefixed with company, headline and date, if that fits the model's input.

    Only the vector sees the prefix; the stored text stays the verbatim excerpt.
    """
    if ann is None:
        return chunk.text
    prefix = f"{ann.company_name} ({chunk.asx_code}) | {ann.headline} | {ann.released_at:%d %B %Y}\n"
    if token_count(prefix) + chunk.token_count > MAX_EMBED_TOKENS:
        return chunk.text
    return prefix + chunk.text


def _to_point(chunk: Chunk, vec: list[float], ann: Announcement | None) -> qdrant_models.PointStruct:
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "ann_id": chunk.ann_id,
        "asx_code": chunk.asx_code,
        "chunk_idx": chunk.chunk_idx,
        "page_num": chunk.page_num,
        "text": chunk.text,
        "token_count": chunk.token_count,
    }
    if ann is not None:
        payload.update(
            {
                "headline": ann.headline,
                "released_at": ann.released_at.isoformat(),
                "announcement_type": ann.announcement_type.value,
                "is_price_sensitive": ann.is_price_sensitive,
                "asx_page_url": ann.asx_page_url,
            }
        )
    return qdrant_models.PointStruct(
        id=_point_id(chunk.chunk_id),
        vector=vec,
        payload=payload,
    )


def _bm25_record(chunk: Chunk, ann: Announcement | None) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "ann_id": chunk.ann_id,
        "asx_code": chunk.asx_code,
        "chunk_idx": chunk.chunk_idx,
        "page_num": chunk.page_num,
        "text": chunk.text,
        "headline": chunk.headline,
        "released_at": chunk.released_at.isoformat() if chunk.released_at else None,
        "asx_page_url": ann.asx_page_url if ann else "",
    }


@dataclass(slots=True)
class _Doc:
    ann_id: str
    ann: Announcement | None
    chunks: list[Chunk]


def _find_pdfs(data_dir: Path, manifest: dict[str, Announcement]) -> list[tuple[str, str, Path]]:
    """Return ``(asx_code, ann_id, path)`` for each announcement on disk, once per ``ann_id``.

    The same announcement can sit under two company folders; the manifest's code decides which wins.
    """
    found: dict[str, tuple[str, str, Path]] = {}
    for path in sorted((data_dir / "pdfs").glob("*/*.pdf")):
        code, ann_id = path.parent.name, path.stem
        ann = manifest.get(ann_id)
        if ann_id not in found or (ann is not None and ann.asx_code == code):
            found[ann_id] = (code, ann_id, path)
    return list(found.values())


def _iter_docs(pdfs: list[tuple[str, str, Path]], manifest: dict[str, Announcement]) -> Iterator[_Doc]:
    for code, ann_id, pdf_path in pdfs:
        try:
            parsed = fill_scanned_pages(parse_pdf(pdf_path, ann_id=ann_id), pdf_path)
        except Exception as exc:  # pdfplumber raises a wide variety
            log.warning("parse.failed", path=str(pdf_path), error=str(exc))
            continue
        ann = manifest.get(ann_id)
        if ann is None:
            log.warning("embed.no_metadata", ann_id=ann_id, path=str(pdf_path))
        chunks = chunk_pdf(
            parsed,
            asx_code=code,
            headline=ann.headline if ann else "",
            released_at=ann.released_at if ann else None,
        )
        log.info("embed.processed", ann_id=ann_id, chunks=len(chunks))
        yield _Doc(ann_id, ann, chunks)


def _upsert_docs(client: QdrantClient, collection: str, embedder: SupportsEncode, docs: list[_Doc]) -> None:
    """Upsert the docs' chunks, then delete any other points those docs left from earlier runs."""
    pairs = [(chunk, doc.ann) for doc in docs for chunk in doc.chunks]
    if pairs:
        vecs = embedder.encode([_embedding_text(chunk, ann) for chunk, ann in pairs])
        points = [_to_point(chunk, vec, ann) for (chunk, ann), vec in zip(pairs, vecs, strict=True)]
        for i in range(0, len(points), UPSERT_BATCH):
            client.upsert(collection_name=collection, points=points[i : i + UPSERT_BATCH])
    for doc in docs:
        stale = qdrant_models.Filter(
            must=[qdrant_models.FieldCondition(key="ann_id", match=qdrant_models.MatchValue(value=doc.ann_id))],
            must_not=[qdrant_models.HasIdCondition(has_id=[_point_id(c.chunk_id) for c in doc.chunks])],
        )
        client.delete(collection_name=collection, points_selector=qdrant_models.FilterSelector(filter=stale))


def index_corpus(
    data_dir: Path,
    bm25_out: Path,
    client: QdrantClient,
    embedder: SupportsEncode,
    collection: str,
    dim: int,
    batch_size: int = 64,
) -> int:
    """Index every PDF under ``data_dir`` into Qdrant and ``bm25_out``; return the chunk count.

    The BM25 snapshot is swapped in only once the whole run succeeds. Raises FileNotFoundError when
    there are no PDFs, rather than replacing a good snapshot with an empty one.
    """
    manifest = load_manifest(data_dir / "announcements.jsonl")
    pdfs = _find_pdfs(data_dir, manifest)
    if not pdfs:
        raise FileNotFoundError(f"no PDFs under {data_dir / 'pdfs'}")
    ensure_collection(client, collection, dim)

    total = 0
    pending: list[_Doc] = []
    with atomic_write(bm25_out) as fh:
        for doc in _iter_docs(pdfs, manifest):
            for chunk in doc.chunks:
                fh.write((json.dumps(_bm25_record(chunk, doc.ann)) + "\n").encode())
            total += len(doc.chunks)
            pending.append(doc)
            if sum(len(d.chunks) for d in pending) >= batch_size:
                _upsert_docs(client, collection, embedder, pending)
                pending = []
        _upsert_docs(client, collection, embedder, pending)
    log.info("embed.done", total=total)
    return total


@app.command()
def cli(
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/raw"),
    bm25_out: Annotated[Path, typer.Option("--bm25-out")] = Path("data/processed/bm25_corpus.jsonl"),
) -> None:
    """Parse all PDFs in ``--data-dir``, embed, upsert to Qdrant, and snapshot BM25 corpus."""
    settings = get_settings()
    try:
        total = index_corpus(
            data_dir,
            bm25_out,
            client=QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None),
            embedder=Embedder(settings.embedding_model),
            collection=settings.qdrant_collection,
            dim=settings.embedding_dim,
        )
    except FileNotFoundError as exc:
        typer.echo(f"{exc}; run asx_grounded.ingestion.fetch_asx first", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Embedded {total} chunks into Qdrant and {bm25_out}")


if __name__ == "__main__":
    app()
