from __future__ import annotations

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from asx_grounded import observability
from asx_grounded.config import Settings
from asx_grounded.models import QueryResponse

RESPONSE = QueryResponse(query="q", answer="REFUSE: no", refused=True, latency_ms=42, model="m")


class FakeLangfuse:
    instances: list[FakeLangfuse] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        FakeLangfuse.instances.append(self)

    def start_observation(self, **kwargs: Any) -> FakeLangfuse:
        self.calls.append(("start", kwargs))
        return self

    def update(self, **kwargs: Any) -> None:
        self.calls.append(("update", kwargs))

    def end(self) -> None:
        self.calls.append(("end", {}))


class BrokenLangfuse(FakeLangfuse):
    def update(self, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    end = flush = update


def _configure(monkeypatch: pytest.MonkeyPatch, sdk: Any, key: str = "k") -> None:
    settings = Settings(_env_file=None, langfuse_public_key=key, langfuse_secret_key=key)  # type: ignore[call-arg]
    monkeypatch.setattr(observability, "get_settings", lambda: settings)
    monkeypatch.setitem(sys.modules, "langfuse", sdk)


@pytest.fixture(autouse=True)
def _fresh_client() -> Iterator[None]:
    FakeLangfuse.instances = []
    observability._get_client.cache_clear()
    yield
    observability._get_client.cache_clear()


def _trace() -> None:
    with observability.trace_query("a question") as trace:
        trace.record(RESPONSE, input_tokens=5, output_tokens=2)


def test_no_client_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, SimpleNamespace(Langfuse=FakeLangfuse), key="")
    _trace()
    observability.flush()
    assert FakeLangfuse.instances == []


def test_records_question_latency_tokens_and_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, SimpleNamespace(Langfuse=FakeLangfuse))
    _trace()
    [client] = FakeLangfuse.instances
    assert [name for name, _ in client.calls] == ["start", "update", "end"]
    assert client.calls[0][1]["input"] == "a question"
    update = client.calls[1][1]
    assert update["usage_details"] == {"input": 5, "output": 2}
    assert update["metadata"]["latency_ms"] == 42
    assert update["metadata"]["refused"] is True


def test_errors_are_recorded_and_reraised(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, SimpleNamespace(Langfuse=FakeLangfuse))
    with pytest.raises(ValueError, match="secret detail"), observability.trace_query("a question"):
        raise ValueError("secret detail")
    calls = FakeLangfuse.instances[0].calls
    assert calls[1] == ("update", {"level": "ERROR", "status_message": "ValueError"})
    assert calls[2][0] == "end"


@pytest.mark.parametrize("sdk", [None, SimpleNamespace(), SimpleNamespace(Langfuse=BrokenLangfuse)])
def test_a_missing_or_failing_sdk_never_raises(monkeypatch: pytest.MonkeyPatch, sdk: Any) -> None:
    _configure(monkeypatch, sdk)
    _trace()
    observability.flush()


def test_calls_match_the_installed_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    langfuse = pytest.importorskip("langfuse")
    warnings: list[str] = []
    client = langfuse.Langfuse(public_key="pk-test", secret_key="sk-test", tracing_enabled=False)
    monkeypatch.setattr(observability, "_get_client", lambda: client)
    monkeypatch.setattr(observability.log, "warning", lambda event, **_: warnings.append(event))
    _trace()
    assert warnings == []
