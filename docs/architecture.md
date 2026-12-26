# Architecture

`asx-grounded` is a grounded RAG system over ASX continuous-disclosure announcements with hard citation enforcement and a published eval scoreboard. This document describes the runtime, the data flow, and the contracts between modules.

## Runtime view

```
                        +---------------------+
                        |   ASX listing API   |
                        +----------+----------+
                                   |
                                   v
            +------------------------------------------+
            |  ingestion/fetch_asx.py                  |
            |   rate-limited httpx + tenacity retry    |
            +-----+----------------+-------------------+
                  |                |
        announcements.jsonl     PDFs on disk
                  |                |
                  +----+      +----+
                       |      |
                       v      v
                 +----------------+
                 |  parse_pdf +   |
                 |    chunk       |
                 +-------+--------+
                         |
                 +-------+--------+
                 |    embed.py    |
                 |  bge-large +   |
                 |  Qdrant upsert |
                 +-------+--------+
                         |
                         v
                +-------------------+
                |  Qdrant +         |
                |  bm25_corpus.jsonl |
                +---------+----------+
                          |
   user query ----------->+
                          v
              +------------------------+
              |  retrieval/filters.py  |  regex + LLM metadata extraction
              +-----------+------------+
                          v
              +------------------------+
              |  retrieval/hybrid.py   |  BM25 + vector + RRF
              +-----------+------------+
                          v
              +------------------------+
              |  retrieval/rerank.py   |  BGE cross-encoder
              +-----------+------------+
                          v
              +------------------------+
              |  agent/generate.py     |  Claude Sonnet 4.6 + strict citation prompt
              +-----------+------------+
                          v
              +------------------------+
              |  verify_citations.py   |  drop fabricated ids + optional LLM check
              +-----------+------------+
                          v
                    QueryResponse
                          |
              +-----------+------------+
              |   FastAPI /query       |
              +-----------+------------+
                          |
                          v
                +-------------------+
                |   Next.js UI      |
                +-------------------+

eval (offline): same path, scored by Claude Opus 4.7 → scoreboard.json
```

## Module contracts

| Module | Owns | Reads | Writes |
|---|---|---|---|
| `ingestion.fetch_asx` | ASX HTTP integration | ASX listing API | `data/raw/pdfs/`, `data/raw/announcements.jsonl` |
| `ingestion.parse_pdf` | PDF → text per page | PDF bytes | `ParsedPdf` (in-memory) |
| `ingestion.chunk` | Token-aware chunking | `ParsedPdf` | `Chunk` (in-memory) |
| `ingestion.embed` | Embeddings + Qdrant + BM25 snapshot | PDFs, manifest | Qdrant collection, `data/processed/bm25_corpus.jsonl` |
| `retrieval.filters` | Query → metadata filter | query string | `MetadataFilter` |
| `retrieval.hybrid` | BM25 + vector + RRF | Qdrant, BM25 corpus | `list[RetrievedChunk]` |
| `retrieval.rerank` | Cross-encoder rerank | retrieved chunks | reranked + score-thresholded list |
| `agent.prompts` | System prompt + context render | retrieved chunks | prompt strings |
| `agent.generate` | Claude call | prompt + chunks | `GenerationResult` |
| `agent.verify_citations` | Citation extraction + verification | answer text + chunks | `VerifiedAnswer` |
| `pipeline` | The one question → answer path, shared by API and eval | all of the above | `PipelineResult` |
| `api.main` | HTTP surface, cache, limits | `pipeline` | `QueryResponse` JSON |
| `eval.run_eval` | Eval orchestration | testset.jsonl | `data/processed/scoreboard.json` |
| `eval.judge` | LLM-as-judge | Opus 4.7 | `JudgeVerdict` |

## Failure modes & defences

| Failure mode | Defence |
|---|---|
| ASX API returns 5xx / changes shape | tenacity retry; per-code failures don't poison the run |
| PDF is scanned (image-only) | OCR'd per page with Tesseract |
| PDF is corrupt, or OCR fails | chunks already indexed for the unread pages are kept in both indexes; the run finishes and lists the announcement in a `WARNING` |
| Rebuild from the wrong or a partial data folder | refused if it would delete more than 20% of the index; `--allow-shrink` overrides |
| ASX listing is incomplete | falls back to the latest-5 endpoint and prints an `INCOMPLETE` warning |
| Qdrant is unreachable | BM25-only retrieval, logged and exposed as `vector_search_failed` |
| Model fabricates a citation | regex extractor drops any chunk_id not in the retrieved set |
| Answer has no valid citation | one retry, then downgraded to a refusal |
| Only part of a question is supported | supported part is answered, ending with a `NOT FOUND: ...` line |
| Model answers from training data | system prompt forbids it; refusal is graded by the eval |
| Relevance cutoff refuses good questions | `MIN_RELEVANCE_SCORE=0.002` only drops unrelated text. In a small CBA check, off-topic questions peaked at 0.0007 and valid ones at 0.008 or more. Questions about CBA that filings can't answer score as high as valid ones, so the model has to refuse those. The value is specific to `bge-reranker-base` |
| Empty retrieval | API short-circuits with a refusal — no LLM call |
| Retrieval too narrow due to bad filter | filter extraction returns a permissive default when ambiguous |
| Cost runaway | reranker + rerank-top-k cap reduce input tokens; query cache; per-IP rate limit; daily generation budget |

## Non-goals (v1)

- Streaming responses (Sonnet streams; UI consumes the final response for now).
- User accounts, rate limits beyond the demo IP-based throttle.
- Multi-hop reasoning across announcements (the test set explicitly avoids this).
