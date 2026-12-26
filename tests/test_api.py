from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from asx_grounded.api import main
from asx_grounded.api.limits import DailyBudget, RateLimiter, client_id
from asx_grounded.config import Settings
from asx_grounded.models import QueryResponse
from asx_grounded.pipeline import PipelineResult

ORIGIN = "http://localhost:3000"
QUESTION = {"question": "What was CBA's dividend?"}


class Harness:
    """The app with models, corpus and pipeline replaced; ``calls`` records pipeline runs."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.debug: dict[str, Any] = {}

    def answer(self, question: str, retriever: Any, reranker: Any, **kwargs: Any) -> PipelineResult:
        self.calls.append({"question": question, **kwargs})
        if self.error:
            raise self.error
        resp = QueryResponse(query=question, answer="Yes.", latency_ms=9999, retrieval_debug=dict(self.debug))
        resp.truncated = bool(self.debug.get("truncated"))
        return PipelineResult(response=resp, sources=[], input_tokens=1, output_tokens=1)

    def ask(self, headers: dict[str, str] | None = None, **body: Any) -> httpx.Response:
        return cast(httpx.Response, self.client.post("/query", json=QUESTION | body, headers=headers))


@pytest.fixture
def config() -> Settings:
    return Settings(_env_file=None, anthropic_api_key="test", rate_limit_per_min=0)  # type: ignore[call-arg]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: Settings) -> Iterator[Harness]:
    monkeypatch.chdir(tmp_path)  # cache and data paths are relative
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(main, "HybridRetriever", lambda path: SimpleNamespace(_docs=["doc"], known_codes=frozenset()))
    monkeypatch.setattr(main, "CrossEncoderReranker", lambda: SimpleNamespace())
    monkeypatch.setattr(main._State, "rate_limiter", RateLimiter())
    monkeypatch.setattr(main._State, "budget", DailyBudget())
    with TestClient(main.app) as client:
        h = Harness(client)
        monkeypatch.setattr(main, "answer_question", h.answer)
        yield h


def test_query_passes_options_and_strips_whitespace(harness: Harness) -> None:
    r = harness.ask(question="  What was it?  ", top_k=3, verify_with_llm=True)
    assert r.status_code == 200
    assert harness.calls == [{"question": "What was it?", "top_k": 3, "verify_with_llm": True}]


@pytest.mark.parametrize("question", ["", "    ", "\n\t \n", "ab", "x" * 501])
def test_bad_questions_are_rejected(harness: Harness, question: str) -> None:
    assert harness.ask(question=question).status_code == 422
    assert harness.calls == []


# --- cache ---


def test_repeat_question_is_served_from_cache(harness: Harness) -> None:
    harness.ask()
    r = harness.ask(question="what was cba's dividend").json()
    assert len(harness.calls) == 1
    assert r["query"] == "what was cba's dividend"
    assert r["retrieval_debug"]["cached"] is True
    assert r["latency_ms"] < 9999


def test_cache_key_covers_everything_that_changes_the_answer(
    harness: Harness, config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.ask()
    harness.ask(top_k=3)
    harness.ask(verify_with_llm=True)
    config.generator_model = "another-model"
    harness.ask()
    config.reranker_model = "another-reranker"
    harness.ask()
    monkeypatch.setattr(main, "_answer_source", lambda: "a new prompt")
    harness.ask()
    monkeypatch.setattr(main._State, "corpus_version", "a new corpus")
    harness.ask()
    monkeypatch.setattr(main, "datetime", SimpleNamespace(now=lambda tz: SimpleNamespace(date=lambda: "tomorrow")))
    harness.ask()
    assert len(harness.calls) == 8


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("What did asx:all announce in March 2026?", "What did ASX:ALL announce in March 2026?"),
        ("What did origin report?", "What did Origin report?"),
    ],
)
@pytest.mark.parametrize("swap", [False, True])
def test_questions_with_different_filters_do_not_share_an_answer(
    harness: Harness, first: str, second: str, swap: bool
) -> None:
    for question in (second, first) if swap else (first, second):
        assert "cached" not in harness.ask(question=question).json()["retrieval_debug"]
    assert len(harness.calls) == 2


@pytest.mark.parametrize("variant", ["WHAT DID CBA ANNOUNCE IN MARCH 2026", "what did cba announce in march 2026?!"])
def test_case_variants_with_the_same_filter_still_hit(harness: Harness, variant: str) -> None:
    harness.ask(question="What did CBA announce in March 2026?")
    assert harness.ask(question=variant).json()["retrieval_debug"]["cached"] is True


@pytest.mark.parametrize(
    "debug",
    [
        {"downgraded_to_refusal": True},
        {"vector_search_failed": True},
        {"filter_failed": True},
        {"retry_failed": True},
        {"unchecked_claims": ["A claim."]},
        {"truncated": True},
    ],
)
def test_transient_outcomes_are_not_cached(harness: Harness, debug: dict[str, Any]) -> None:
    harness.debug = debug
    harness.ask()
    harness.ask()
    assert len(harness.calls) == 2


def test_cache_can_be_disabled(harness: Harness, config: Settings) -> None:
    config.query_cache_enabled = False
    harness.ask()
    harness.ask()
    assert len(harness.calls) == 2


def test_broken_cache_does_not_fail_requests(harness: Harness) -> None:
    assert main._State.cache is not None
    main._State.cache.db_path.write_bytes(b"garbage" * 1000)
    assert harness.ask().status_code == 200


# --- limits ---


def test_rate_limit_is_per_client_and_readable_cross_origin(harness: Harness, config: Settings) -> None:
    config.rate_limit_per_min = 2
    config.trust_proxy_headers = True
    alice, bob = {"Fly-Client-IP": "203.0.113.1", "Origin": ORIGIN}, {"Fly-Client-IP": "203.0.113.2"}
    assert [harness.ask(alice).status_code for _ in range(3)] == [200, 200, 429]
    limited = harness.ask(alice)
    assert 1 <= int(limited.headers["retry-after"]) <= 60
    assert limited.headers["access-control-allow-origin"] == ORIGIN
    assert "retry-after" in limited.headers["access-control-expose-headers"].lower()
    assert harness.ask(bob).status_code == 200


def test_proxy_header_is_ignored_unless_trusted(harness: Harness, config: Settings) -> None:
    config.rate_limit_per_min = 1
    codes = [harness.ask({"Fly-Client-IP": f"203.0.113.{i}"}).status_code for i in range(2)]
    assert codes == [200, 429]


def test_daily_budget_counts_only_uncached_questions(harness: Harness, config: Settings) -> None:
    config.daily_query_budget = 1
    assert harness.ask().status_code == 200
    assert harness.ask().status_code == 200  # cached
    r = harness.ask(question="Something else?")
    assert r.status_code == 429
    assert 1 <= int(r.headers["retry-after"]) <= 86_400
    assert len(harness.calls) == 1


def test_llm_verification_uses_more_of_the_budget(harness: Harness, config: Settings) -> None:
    config.daily_query_budget = main.VERIFY_BUDGET_UNITS
    harness.error = anthropic.APIConnectionError(request=REQUEST)
    assert harness.ask(verify_with_llm=True).status_code == 503  # refunded in full
    harness.error = None
    assert harness.ask(verify_with_llm=True).status_code == 200
    assert harness.ask().status_code == 429


def test_window_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000.0
    monkeypatch.setattr("asx_grounded.api.limits.time.monotonic", lambda: now)
    limiter = RateLimiter()
    assert limiter.check("a", 1) is None
    now += 45
    assert limiter.check("a", 1) == 15
    now += 15
    assert limiter.check("a", 1) is None


def test_limiter_memory_is_bounded() -> None:
    limiter = RateLimiter(max_clients=10)
    for i in range(100):
        limiter.check(str(i), 5)
    assert len(limiter._hits) == 10


def test_ipv6_clients_are_grouped_by_subnet() -> None:
    def key(ip: str) -> str:
        request = cast(Any, SimpleNamespace(client=SimpleNamespace(host="10.0.0.1"), headers={"fly-client-ip": ip}))
        return client_id(request, trust_proxy_headers=True)

    assert key("2001:db8:0:1::1") == key("2001:db8:0:1:ffff::9")
    assert key("2001:db8:0:1::1") != key("2001:db8:0:2::1")
    assert key("::ffff:203.0.113.1") == "203.0.113.1"
    assert key("") == "10.0.0.1"


# --- failures ---


# Any: which httpx distribution the SDK's types come from depends on its version.
REQUEST: Any = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    response: Any = httpx.Response(status, request=REQUEST)
    return cls("secret upstream detail", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (anthropic.APIConnectionError(request=REQUEST), 503),
        (_status_error(anthropic.RateLimitError, 429), 503),
        (_status_error(anthropic.InternalServerError, 529), 503),
        (_status_error(anthropic.AuthenticationError, 401), 503),
        (_status_error(anthropic.BadRequestError, 400), 502),
        (ResponseHandlingException(OSError("secret host")), 503),
    ],
)
def test_upstream_errors_are_safe_uncached_and_refunded(
    harness: Harness, config: Settings, error: Exception, status: int
) -> None:
    config.daily_query_budget = 1
    harness.error = error
    r = harness.ask()
    assert r.status_code == status
    assert "secret" not in r.text
    harness.error = None
    assert harness.ask().status_code == 200


def test_missing_api_key_is_503(harness: Harness, config: Settings) -> None:
    config.anthropic_api_key = ""
    assert harness.ask().status_code == 503
    assert harness.calls == []


def test_missing_corpus_is_503_and_reported_by_healthz(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    ready = harness.client.get("/healthz").json()
    assert (ready["status"], ready["ready"], ready["doc_count"]) == ("ok", True, 1)

    monkeypatch.setattr(main._State, "retriever", SimpleNamespace(_docs=[]))
    assert harness.ask().status_code == 503
    r = harness.client.get("/healthz")
    assert r.status_code == 200
    assert (r.json()["ready"], r.json()["corpus_loaded"]) == (False, False)


@pytest.mark.parametrize("content", [b"{truncated", b"[]", b"\xff\xfe", b'{"summary": {"n": NaN}}'])
def test_unreadable_scoreboard_is_503(harness: Harness, content: bytes) -> None:
    main.SCOREBOARD_PATH.write_bytes(content)
    assert harness.client.get("/eval/scoreboard").status_code == 503


def test_scoreboard_absent_and_present(harness: Harness) -> None:
    assert harness.client.get("/eval/scoreboard").json() == {"status": "no_eval_runs_yet"}
    main.SCOREBOARD_PATH.write_text('{"summary": {"n_questions": 1}}')
    assert harness.client.get("/eval/scoreboard").json() == {"summary": {"n_questions": 1}}
