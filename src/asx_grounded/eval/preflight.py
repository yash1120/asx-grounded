"""Check that Qdrant holds the same corpus as the BM25 snapshot, before spending on the API.

The retriever falls back to BM25 alone when vector search fails, which keeps a
live endpoint up. An eval must not: it would publish numbers for a system that
is not the one being described.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from asx_grounded.eval.testset import Corpus, CorpusError, shared_fields
from asx_grounded.ingestion.embed import _point_id

SAMPLE_SIZE = 200
_FIELDS = ["chunk_id", "text", "asx_code", "released_at", "page_num", "asx_page_url"]


def check_vector_index(client: QdrantClient, collection: str, corpus: Corpus) -> None:
    """Raise CorpusError unless ``collection`` matches ``corpus`` in size and on a sample of chunks."""
    chunk_ids = list(corpus.texts)
    sample = chunk_ids[:: max(1, len(chunk_ids) // SAMPLE_SIZE)]
    try:
        n_points = client.count(collection, exact=True).count
        # By point id, not a payload filter: Qdrant Cloud may reject filters on unindexed fields.
        points = client.retrieve(collection, ids=[_point_id(c) for c in sample], with_payload=_FIELDS)
    except (ApiException, ValueError, OSError) as exc:  # ValueError: collection missing in local mode
        raise CorpusError(f"cannot read Qdrant collection {collection!r}: {type(exc).__name__}: {exc}") from exc

    if n_points != corpus.n_chunks:
        raise CorpusError(
            f"Qdrant collection {collection!r} has {n_points} points but the BM25 corpus has {corpus.n_chunks} chunks; "
            "re-run `make embed`, or use the corpus file that matches the collection"
        )
    stored = {p.payload["chunk_id"]: (p.payload["text"], shared_fields(p.payload)) for p in points if p.payload}
    wrong = [c for c in sample if stored.get(c) != (corpus.texts[c], corpus.fields[c])]
    if wrong:
        raise CorpusError(
            f"Qdrant collection {collection!r} is out of step with the BM25 corpus: {len(wrong)} of {len(sample)} "
            f"sampled chunks are missing or have different text or metadata (e.g. {wrong[:3]}); re-run `make embed`"
        )
