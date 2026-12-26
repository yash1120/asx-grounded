from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from asx_grounded.agent import generate as generate_module
from asx_grounded.agent.generate import GenerationResult, generate
from asx_grounded.agent.llm import get_client
from asx_grounded.config import Settings
from tests.conftest import make_retrieved

CHUNKS = [make_retrieved("CBA_1:0", "CBA_1", "Dividend of $2.40.")]


def _run(monkeypatch: pytest.MonkeyPatch, *blocks: Any, stop_reason: str = "end_turn") -> GenerationResult:
    content = [SimpleNamespace(type="text", text=b) if isinstance(b, str) else b for b in blocks]
    response = SimpleNamespace(
        content=content, stop_reason=stop_reason, usage=SimpleNamespace(input_tokens=10, output_tokens=5)
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: response))
    monkeypatch.setattr(generate_module, "get_settings", lambda: Settings(anthropic_api_key="test", _env_file=None))
    monkeypatch.setattr(generate_module, "get_client", lambda _key: client)
    return generate("What was the dividend?", CHUNKS)


def test_returns_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, "It was $2.40 [CBA_1:0].")
    assert (result.text, result.refused, result.truncated) == ("It was $2.40 [CBA_1:0].", False, False)
    assert (result.input_tokens, result.output_tokens) == (10, 5)


def test_skips_non_text_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    thinking = SimpleNamespace(type="thinking", thinking="hmm")
    assert _run(monkeypatch, thinking, "It was $2.40 ", "[CBA_1:0].").text == "It was $2.40 [CBA_1:0]."


def test_model_refusal_is_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, "Sorry.\n**REFUSE:** Not disclosed.")
    assert result.refused
    assert (result.text, result.refusal_reason) == ("REFUSE: Not disclosed.", "Not disclosed.")


def test_partial_answer_is_not_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, "CBA paid $2.40 [CBA_1:0].\nREFUSE: Westpac is missing.")
    assert not result.refused
    assert result.text.endswith("\nNOT FOUND: Westpac is missing.")


def test_truncated_answer_is_cut_to_the_last_full_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, "It was $2.40 [CBA_1:0]. It is payable on 28 Mar [CBA_1", stop_reason="max_tokens")
    assert result.truncated and not result.refused
    assert result.text == "It was $2.40 [CBA_1:0]."


@pytest.mark.parametrize(
    ("blocks", "stop_reason"),
    [
        (["It was $2.40 and"], "max_tokens"),
        ([], "end_turn"),
        (["The figure is"], "refusal"),
    ],
)
def test_unusable_responses_become_refusals(
    monkeypatch: pytest.MonkeyPatch, blocks: list[str], stop_reason: str
) -> None:
    result = _run(monkeypatch, *blocks, stop_reason=stop_reason)
    assert result.refused and result.refusal_reason
    assert result.text == f"REFUSE: {result.refusal_reason}"


def test_no_chunks_refuses_without_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate_module, "get_settings", lambda: Settings(anthropic_api_key="", _env_file=None))
    assert generate("q", []).refused
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        generate("q", CHUNKS)


def test_client_is_shared_and_has_a_timeout() -> None:
    client = get_client("test-key")
    assert client is get_client("test-key")
    assert client.timeout == 60.0
    assert client.max_retries == 2
