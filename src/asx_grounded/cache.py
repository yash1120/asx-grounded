"""Query cache for grounded /query responses.

Every /query call hits the Claude API, costing money and latency. This module
caches QueryResponse objects keyed by a hash of (normalised question + version),
where the version (see ``cache_version``) covers everything else that can change
the answer, so repeat and trivially-varied queries are served from a local SQLite
file instead of re-running generation.

Backend is stdlib sqlite3 (no new dependency). A fresh connection is opened per
call so the cache is safe to share across FastAPI's threadpool workers.

The cache is an optimisation: storage errors are logged and behave as a miss.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import structlog

from asx_grounded.models import QueryResponse

log = structlog.get_logger()

DEFAULT_CACHE_PATH = Path("data/processed/query_cache.sqlite")
DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days

_APOSTROPHE_RE = re.compile(r"['\u2019\u2018`]")
# Sentence punctuation, only where no word character follows. Anything that can
# carry meaning is kept: "1.5" is not "15", "-5%" is not "5%", "(5)" is not "5".
_PROSE_PUNCT_RE = re.compile(r"[?!.,;:\u2026]+(?!\w)|[\"\u201c\u201d]")
_WS_RE = re.compile(r"\s+")


def normalise_question(question: str) -> str:
    """Lowercase, drop prose punctuation, and collapse whitespace.

    Used so trivial variants of the same question share a cache key. Where case does
    matter (tickers, some company names), the caller's version must tell them apart.
    Errs towards
    keeping characters: a needless miss costs one call, a collision serves the
    wrong answer.
    """
    text = _APOSTROPHE_RE.sub("", question.casefold())
    text = _PROSE_PUNCT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def cache_version(*parts: object) -> str:
    """Fold every answer-affecting input (corpus, model, prompt, options, date) into one string."""
    return hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()


def _cache_key(question: str, corpus_version: str) -> str:
    """SHA-256 over the normalised question and the caller's corpus version."""
    normalised = normalise_question(question)
    payload = f"{corpus_version}\x00{normalised}".encode()
    return hashlib.sha256(payload).hexdigest()


def corpus_version_from_path(path: Path) -> str:
    """Derive a corpus-version string from a corpus file's size + mtime.

    Convenience helper for callers: the cache self-invalidates whenever the
    underlying corpus file is rebuilt. Missing file -> a stable "absent" token.
    """
    try:
        st = path.stat()
    except OSError:
        return "absent"
    return f"{int(st.st_size)}-{st.st_mtime_ns}"


class QueryCache:
    """SQLite-backed cache mapping (question, corpus_version) -> QueryResponse.

    Thread-safe for FastAPI's threadpool: a new sqlite3 connection is opened for
    every get/set call rather than sharing one across threads.
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_CACHE_PATH,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except (OSError, sqlite3.Error) as exc:
            log.warning("query_cache.init_failed", path=str(self.db_path), error=str(exc))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, and always close it."""
        # A short busy timeout lets concurrent writers serialise without holding
        # a request up for long.
        conn = sqlite3.connect(self.db_path, timeout=2.0)
        try:
            with conn:  # commits or rolls back; does not close
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_cache (
                    key           TEXT PRIMARY KEY,
                    question      TEXT NOT NULL,
                    corpus_version TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at    REAL NOT NULL
                )
                """
            )

    def get(self, question: str, corpus_version: str) -> QueryResponse | None:
        """Return the cached QueryResponse, or None on a miss, expiry or storage error."""
        key = _cache_key(question, corpus_version)
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT response_json, created_at FROM query_cache WHERE key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    return None
                response_json, created_at = row
                if time.time() - created_at > self.ttl_seconds:
                    conn.execute("DELETE FROM query_cache WHERE key = ?", (key,))
                    return None
                try:
                    return QueryResponse.model_validate_json(response_json)
                except ValueError:
                    # Corrupt/stale-schema payload — treat as a miss and drop it.
                    log.warning("query_cache.decode_failed", key=key)
                    conn.execute("DELETE FROM query_cache WHERE key = ?", (key,))
                    return None
        except sqlite3.Error as exc:
            log.warning("query_cache.get_failed", error=str(exc))
            return None

    def set(self, question: str, corpus_version: str, resp: QueryResponse) -> None:
        """Insert or replace the cached response, and purge expired rows.

        Versions change daily, so old rows are never read again and lazy expiry
        alone would let the file grow without bound.
        """
        key = _cache_key(question, corpus_version)
        response_json = resp.model_dump_json()
        now = time.time()
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM query_cache WHERE created_at < ?", (now - self.ttl_seconds,))
                conn.execute(
                    """
                    INSERT INTO query_cache (key, question, corpus_version, response_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        question = excluded.question,
                        corpus_version = excluded.corpus_version,
                        response_json = excluded.response_json,
                        created_at = excluded.created_at
                    """,
                    (key, question, corpus_version, response_json, now),
                )
        except sqlite3.Error as exc:
            log.warning("query_cache.set_failed", error=str(exc))
