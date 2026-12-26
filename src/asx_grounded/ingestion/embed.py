"""Embed chunks with bge-large-en-v1.5, upsert to Qdrant and snapshot the BM25 corpus.

Both indexes are fed from one parse/OCR/chunk pass, and points that pass didn't produce are deleted
at the end, so they always hold the same chunk ids. An announcement that can't be read this time
keeps the content Qdrant already has for it, copied into the BM25 snapshot as well.

The embedder is loaded lazily so importing this module doesn't pull torch into
processes that don't need it (e.g. the API container in production can use a
pre-built collection without ever loading the model).
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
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


# Refuse a rebuild that would delete more than this share of the collection unless told to go ahead.
MAX_SHRINK = 0.2


class IndexingError(RuntimeError):
    """The rebuild was refused or produced nothing; the BM25 snapshot was not replaced."""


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
        ("ann_id", qdrant_models.PayloadSchemaType.KEYWORD),  # used to look up an announcement's existing chunks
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


def _payload(chunk: Chunk, ann: Announcement | None) -> dict[str, Any]:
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
    return payload


def _to_point(chunk: Chunk, vec: list[float], ann: Announcement | None) -> qdrant_models.PointStruct:
    return qdrant_models.PointStruct(id=_point_id(chunk.chunk_id), vector=vec, payload=_payload(chunk, ann))


def _bm25_record(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The BM25 snapshot row for a Qdrant payload. Deriving one from the other keeps them in step."""
    return {
        "chunk_id": payload["chunk_id"],
        "ann_id": payload["ann_id"],
        "asx_code": payload["asx_code"],
        "chunk_idx": payload["chunk_idx"],
        "page_num": payload["page_num"],
        "text": payload["text"],
        "headline": payload.get("headline", ""),
        "released_at": payload.get("released_at"),
        "asx_page_url": payload.get("asx_page_url", ""),
    }


@dataclass(slots=True)
class _Doc:
    ann_id: str
    ann: Announcement | None
    chunks: list[Chunk]
    problem: str = ""  # why some or all of the text couldn't be read
    failed_pages: list[int] = field(default_factory=list)  # with a problem: the unread pages, or [] for all


@dataclass(slots=True)
class IndexReport:
    chunks: int = 0
    problems: list[str] = field(default_factory=list)  # one line per announcement not fully read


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


def _read_doc(code: str, ann_id: str, pdf_path: Path, ann: Announcement | None) -> _Doc:
    if ann is None:
        log.warning("embed.no_metadata", ann_id=ann_id, path=str(pdf_path))
    try:
        parsed = fill_scanned_pages(parse_pdf(pdf_path, ann_id=ann_id), pdf_path)
    except Exception as exc:  # pdfplumber raises a wide variety
        log.warning("parse.failed", path=str(pdf_path), error=str(exc))
        return _Doc(ann_id, ann, [], problem=f"unreadable PDF ({type(exc).__name__})")
    chunks = chunk_pdf(
        parsed,
        asx_code=code,
        headline=ann.headline if ann else "",
        released_at=ann.released_at if ann else None,
    )
    log.info("embed.processed", ann_id=ann_id, chunks=len(chunks))
    failed = parsed.failed_pages
    return _Doc(ann_id, ann, chunks, f"OCR failed on pages {failed}" if failed else "", failed)


def _existing_points(client: QdrantClient, collection: str) -> dict[int | str, str | None]:
    """Return ``{point id: ann_id}`` for everything in the collection."""
    found: dict[int | str, str | None] = {}
    offset: Any = None
    while True:
        records, offset = client.scroll(collection, limit=1000, offset=offset, with_payload=["ann_id"])
        found.update((_as_id(r.id), (r.payload or {}).get("ann_id")) for r in records)
        if offset is None:
            return found


def _as_id(point_id: Any) -> int | str:
    return point_id if isinstance(point_id, int) else str(point_id)


def _indexed_payloads(client: QdrantClient, collection: str, ann_id: str) -> list[dict[str, Any]]:
    """Payloads Qdrant already holds for ``ann_id``, in chunk order."""
    match = qdrant_models.FieldCondition(key="ann_id", match=qdrant_models.MatchValue(value=ann_id))
    payloads: list[dict[str, Any]] = []
    offset: Any = None
    while True:
        records, offset = client.scroll(
            collection, scroll_filter=qdrant_models.Filter(must=[match]), limit=1000, offset=offset
        )
        # Ignore points under ids from an older scheme; they are deleted at the end of the run.
        payloads += [r.payload for r in records if r.payload and _as_id(r.id) == _point_id(r.payload["chunk_id"])]
        if offset is None:
            return sorted(payloads, key=lambda p: p["chunk_idx"])


def _upsert_docs(client: QdrantClient, collection: str, embedder: SupportsEncode, docs: list[_Doc]) -> None:
    pairs = [(chunk, doc.ann) for doc in docs for chunk in doc.chunks]
    if not pairs:
        return
    vecs = embedder.encode([_embedding_text(chunk, ann) for chunk, ann in pairs])
    points = [_to_point(chunk, vec, ann) for (chunk, ann), vec in zip(pairs, vecs, strict=True)]
    for i in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection_name=collection, points=points[i : i + UPSERT_BATCH])


def index_corpus(
    data_dir: Path,
    bm25_out: Path,
    client: QdrantClient,
    embedder: SupportsEncode,
    collection: str,
    dim: int,
    batch_size: int = 64,
    allow_shrink: bool = False,
) -> IndexReport:
    """Make Qdrant and ``bm25_out`` hold exactly the announcements under ``data_dir``.

    An announcement that can't be fully read doesn't stop the run. If Qdrant already has text for the
    unread pages, its existing chunks are kept in both indexes; otherwise whatever was read is indexed.
    Either way it is listed in the report's ``problems``.

    The BM25 snapshot is swapped in, and leftover points deleted, only once every document is done.
    Raises FileNotFoundError when there are no PDFs, and IndexingError when nothing could be indexed
    or, before writing anything, when over ``MAX_SHRINK`` of the collection belongs to announcements
    that aren't in ``data_dir`` (probably the wrong directory) and ``allow_shrink`` is not set.
    """
    manifest = load_manifest(data_dir / "announcements.jsonl")
    pdfs = _find_pdfs(data_dir, manifest)
    if not pdfs:
        raise FileNotFoundError(f"no PDFs under {data_dir / 'pdfs'}")
    ensure_collection(client, collection, dim)

    existing = _existing_points(client, collection)
    on_disk = {ann_id for _, ann_id, _ in pdfs}
    n_removed = sum(ann_id not in on_disk for ann_id in existing.values())
    if n_removed > MAX_SHRINK * len(existing) and not allow_shrink:
        raise IndexingError(
            f"{n_removed} of {len(existing)} points in {collection!r} are for announcements not under {data_dir}, "
            "and rebuilding would delete them; check --data-dir, or pass --allow-shrink if that is intended"
        )

    report = IndexReport()
    emitted: set[str] = set()
    pending: list[_Doc] = []
    with atomic_write(bm25_out) as fh:
        for code, ann_id, pdf_path in pdfs:
            doc = _read_doc(code, ann_id, pdf_path, manifest.get(ann_id))
            payloads = [_payload(chunk, doc.ann) for chunk in doc.chunks]
            if doc.problem:
                kept = _indexed_payloads(client, collection, ann_id)
                if any(not doc.failed_pages or p["page_num"] in doc.failed_pages for p in kept):
                    payloads, doc.chunks = kept, []
                    outcome = f"kept the {len(kept)} chunks already indexed"
                else:
                    outcome = f"indexed the {len(payloads)} chunks that could be read" if payloads else "NOT indexed"
                report.problems.append(f"{ann_id}: {doc.problem}; {outcome}")
                log.warning("embed.incomplete", ann_id=ann_id, problem=doc.problem, outcome=outcome)
            for payload in payloads:
                fh.write((json.dumps(_bm25_record(payload)) + "\n").encode())
                emitted.add(_point_id(payload["chunk_id"]))
            pending.append(doc)
            if sum(len(d.chunks) for d in pending) >= batch_size:
                _upsert_docs(client, collection, embedder, pending)
                pending = []
        _upsert_docs(client, collection, embedder, pending)
        if not emitted:
            raise IndexingError(f"none of the {len(pdfs)} PDFs under {data_dir} yielded any text")

    # After the swap: if this is interrupted, the extra points are ignored by retrieval and the next run
    # removes them, whereas deleting first could leave BM25 rows with no vector.
    stale = [point_id for point_id in existing if point_id not in emitted]
    for i in range(0, len(stale), 1000):
        client.delete(collection, points_selector=qdrant_models.PointIdsList(points=list(stale[i : i + 1000])))
    report.chunks = len(emitted)
    log.info("embed.done", total=report.chunks, deleted=len(stale), problems=len(report.problems))
    return report


@app.command()
def cli(
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/raw"),
    bm25_out: Annotated[Path, typer.Option("--bm25-out")] = Path("data/processed/bm25_corpus.jsonl"),
    allow_shrink: Annotated[
        bool,
        typer.Option("--allow-shrink", help=f"Proceed even if over {MAX_SHRINK:.0%} of the index would be deleted"),
    ] = False,
) -> None:
    """Parse all PDFs in ``--data-dir``, embed, upsert to Qdrant, and snapshot BM25 corpus."""
    settings = get_settings()
    try:
        report = index_corpus(
            data_dir,
            bm25_out,
            client=QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None),
            embedder=Embedder(settings.embedding_model),
            collection=settings.qdrant_collection,
            dim=settings.embedding_dim,
            allow_shrink=allow_shrink,
        )
    except FileNotFoundError as exc:
        typer.echo(f"{exc}; run asx_grounded.ingestion.fetch_asx first", err=True)
        raise typer.Exit(code=1) from exc
    except IndexingError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Indexed {report.chunks} chunks in Qdrant and {bm25_out}")
    if report.problems:
        typer.echo(f"WARNING: {len(report.problems)} announcements were not fully read:", err=True)
        for problem in report.problems:
            typer.echo(f"  {problem}", err=True)


if __name__ == "__main__":
    app()
