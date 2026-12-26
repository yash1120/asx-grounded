from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from asx_grounded.agent import verify_citations as verify_module
from asx_grounded.agent.verify_citations import verify_citations
from asx_grounded.config import Settings
from tests.conftest import make_retrieved


def test_extracts_valid_citations() -> None:
    retrieved = [
        make_retrieved("CBA:0", "CBA_2026-02-01", "CBA announced a $2.40 dividend."),
        make_retrieved("CBA:1", "CBA_2026-02-01", "Payment date is 28 March 2026."),
    ]
    answer = "CBA announced a $2.40 dividend [CBA:0]. The payment date is 28 March 2026 [CBA:1]."
    verified = verify_citations(answer, retrieved, verify_with_llm=False)

    assert {c.chunk_id for c in verified.citations} == {"CBA:0", "CBA:1"}
    assert verified.fabricated_ids == []
    assert "CBA:0" in verified.answer_text
    assert "CBA:1" in verified.answer_text


def test_strips_fabricated_citations() -> None:
    retrieved = [make_retrieved("CBA:0", "CBA_2026-02-01", "Real chunk text.")]
    answer = "Claim one [CBA:0]. Fake claim [BHP:99]."
    verified = verify_citations(answer, retrieved, verify_with_llm=False)

    assert "BHP:99" in verified.fabricated_ids
    assert "BHP:99" not in verified.answer_text
    assert "[CBA:0]" in verified.answer_text
    assert {c.chunk_id for c in verified.citations} == {"CBA:0"}


def test_handles_multi_citation_brackets() -> None:
    retrieved = [
        make_retrieved("CBA:0", "CBA_2026-02-01", "Text A."),
        make_retrieved("CBA:1", "CBA_2026-02-01", "Text B."),
    ]
    answer = "Combined claim [CBA:0, CBA:1]."
    verified = verify_citations(answer, retrieved, verify_with_llm=False)
    assert {c.chunk_id for c in verified.citations} == {"CBA:0", "CBA:1"}


def test_no_citations_means_no_verified_citations() -> None:
    retrieved = [make_retrieved("CBA:0", "CBA_2026-02-01", "Text.")]
    verified = verify_citations("Bare claim without any citation.", retrieved, verify_with_llm=False)
    assert verified.citations == []
    assert verified.fabricated_ids == []


# --------------------------------------------------------------------------- #
# Bracket rewriting
# --------------------------------------------------------------------------- #

RETRIEVED = [
    make_retrieved("A_1:0", "A_1", "Profit rose 5%."),
    make_retrieved("A_1:1", "A_1", "Dividend was $2.40."),
]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Profit rose [FAKE:0, A_1:1].", "Profit rose [A_1:1]."),
        ("Profit rose [A_1:0, FAKE:0, A_1:1].", "Profit rose [A_1:0, A_1:1]."),
        ("Profit rose [FAKE:0].", "Profit rose."),
        ("Profit rose [FAKE:0] in 2025.", "Profit rose in 2025."),
        ("Profit rose [A_1:0; A_1:1].", "Profit rose [A_1:0, A_1:1]."),
        ("Profit rose [ A_1:0 A_1:1 ].", "Profit rose [A_1:0, A_1:1]."),
        ("Profit rose [chunk_id: A_1:0].", "Profit rose [A_1:0]."),
        ("Profit rose [A_1 : 0].", "Profit rose [A_1:0]."),
        ('Profit rose [id="A_1:0", p. 3].', "Profit rose [A_1:0]."),
        ("Profit rose[A_1:0].", "Profit rose[A_1:0]."),
        ("They was [sic] pleased at [10:30] [emphasis added] [A_1:0].",) * 2,
    ],
)
def test_rebuilds_each_bracket(answer: str, expected: str) -> None:
    assert verify_citations(answer, RETRIEVED).answer_text == expected


@pytest.mark.parametrize(
    "line",
    [
        "# Revenue fell 20%",
        "# Revenue fell 20%:",
        "## Dividend cut",
        "### CBA will exit New Zealand",
        "**Revenue collapsed**",
    ],
)
def test_a_heading_that_states_a_claim_needs_a_citation(line: str) -> None:
    assert verify_citations(f"Profit rose [A_1:0].\n{line}", RETRIEVED).uncited_sentences == [line]


@pytest.mark.parametrize(
    "line",
    [
        "## Results",
        "# **Dividends**",
        "## FY26 results",
        "### Commonwealth Bank (CBA)",
        "**1H26 Outlook**",
        "## Capital (CET1):",
    ],
)
def test_a_section_label_needs_no_citation(line: str) -> None:
    assert verify_citations(f"{line}\nProfit rose [A_1:0].", RETRIEVED).uncited_sentences == []


def test_known_verdicts_are_not_checked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    first_sentence = "Profit rose 5% [A_1:0]."
    prompts = _stub_llm(monkeypatch, "PARTIAL")
    known = {first_sentence: verify_module.Support.SUPPORTED}
    result = verify_citations(TWO_CLAIMS, RETRIEVED, verify_with_llm=True, known_verdicts=known)
    assert len(prompts) == 1
    assert [c.verified for c in result.citations] == [True, False]


def test_fabricated_ids_are_listed_once() -> None:
    assert verify_citations("One [X_1:0]. Two [X_1:0, X_2:0].", RETRIEVED).fabricated_ids == ["X_1:0", "X_2:0"]


def test_citation_carries_page_and_headline() -> None:
    source = make_retrieved("A_1:0", "A_1", "Text.")
    source.chunk.page_num, source.chunk.headline = 7, "Results"
    citation = verify_citations("Claim [A_1:0].", [source]).citations[0]
    assert (citation.page_num, citation.headline) == (7, "Results")
    assert "not checked" in citation.verification_note


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("answer", "ungrounded"),
    [
        ("Profit rose.", True),
        ("Profit rose [FAKE:0].", True),
        ("Profit rose [sic].", True),
        ("NOT FOUND: The dividend.", True),
        ("Profit rose [A_1:0].", False),
        ("REFUSE: Not in the context.", False),
    ],
)
def test_ungrounded(answer: str, ungrounded: bool) -> None:
    assert verify_citations(answer, RETRIEVED).ungrounded is ungrounded


def test_uncited_sentences() -> None:
    answer = (
        "## Results\n"
        "The main points were:\n"
        "- Profit rose 5.2% at Example Ltd. in 2025 [A_1:0].\n"
        "- Costs fell. Revenue rose. [A_1:1]\n"
        "Margins were flat [FAKE:0].\n"
        "NOT FOUND: Westpac's figures."
    )
    assert verify_citations(answer, RETRIEVED).uncited_sentences == ["- Costs fell."]


@pytest.mark.parametrize(
    ("answer", "fabricated", "uncited"),
    [
        ("Profit rose [FAKE:0]. Jobs cut. Fine [A_1:0].", ["Profit rose."], ["Jobs cut."]),
        ("Profit rose. [FAKE:0] Jobs cut. [FAKE:1][FAKE:2]", ["Profit rose.", "Jobs cut."], []),
        ("Profit [FAKE:0] rose [A_1:0].", [], []),
        ("Profit rose [FAKE:0, A_1:0].", [], []),
        ("Profit rose [FAKE:0].  Jobs   cut [FAKE:1]!\n- [FAKE:2]", ["Profit rose.", "Jobs   cut!"], []),
        ("Same [FAKE:0]. Same.", ["Same."], []),
        ("Fine [A_1:0].\nNOT FOUND: NAB is missing [FAKE:0].", [], []),
        ("Fine. [A_1:0]. Next.", [], ["Next."]),
        ("REFUSE: Missing [FAKE:0].", [], []),
        ("**CBA made $9bn**\n**Outlook**", [], ["**CBA made $9bn**"]),
    ],
)
def test_fabricated_sentences_are_exact_and_separate(answer: str, fabricated: list[str], uncited: list[str]) -> None:
    result = verify_citations(answer, RETRIEVED)
    assert (result.fabricated_sentences, result.uncited_sentences) == (fabricated, uncited)
    assert all(s in result.answer_text for s in fabricated + uncited)
    assert "\0" not in result.answer_text


@pytest.mark.parametrize("separator", ["|---|---|", "| :--- | ---: |"])
def test_table_header_is_not_an_uncited_claim(separator: str) -> None:
    answer = f"| Bank | Div |\n{separator}\n| CBA | $2.25 [A_1:0] |\n| NAB | $9 |"
    assert verify_citations(answer, RETRIEVED).uncited_sentences == ["| NAB | $9 |"]


def test_refusal_has_no_uncited_sentences() -> None:
    assert verify_citations("REFUSE: Not in the context.", RETRIEVED).uncited_sentences == []


# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #


def _stub_llm(monkeypatch: pytest.MonkeyPatch, *replies: str | Exception, api_key: str = "test") -> list[str]:
    """Answer successive support checks with ``replies``; returns the prompts sent."""
    queue, prompts = list(replies), []

    def create(**kwargs: Any) -> Any:
        prompts.append(kwargs["messages"][0]["content"])
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], stop_reason="end_turn")

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(verify_module, "get_settings", lambda: Settings(anthropic_api_key=api_key, _env_file=None))
    monkeypatch.setattr(verify_module, "get_client", lambda _key: client)
    return prompts


TWO_CLAIMS = "Profit rose 5% [A_1:0]. Dividend was $2.40 [A_1:1]."


def test_supported_claims_verify_their_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = _stub_llm(monkeypatch, "SUPPORTED", "Supported.")
    result = verify_citations(TWO_CLAIMS, RETRIEVED, verify_with_llm=True)
    assert all(c.verified for c in result.citations)
    assert not (result.unsupported_claims or result.partially_supported_claims or result.unchecked_claims)
    assert "Profit rose 5%." in prompts[0] and "Dividend was" not in prompts[0]


def test_unsupported_and_partial_claims_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_llm(monkeypatch, "UNSUPPORTED", "PARTIAL")
    result = verify_citations(TWO_CLAIMS, RETRIEVED, verify_with_llm=True)
    assert result.unsupported_claims == ["Profit rose 5% [A_1:0]."]
    assert result.partially_supported_claims == ["Dividend was $2.40 [A_1:1]."]
    assert [c.verified for c in result.citations] == [False, False]


def test_a_failed_check_is_not_treated_as_support(monkeypatch: pytest.MonkeyPatch) -> None:
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid"))
    _stub_llm(monkeypatch, error, "NOT SUPPORTED, I think")
    result = verify_citations(TWO_CLAIMS, RETRIEVED, verify_with_llm=True)
    assert len(result.unchecked_claims) == 2
    assert [c.verified for c in result.citations] == [False, False]
    assert "failed" in result.citations[0].verification_note


def test_missing_api_key_leaves_claims_unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_llm(monkeypatch, api_key="")
    result = verify_citations(TWO_CLAIMS, RETRIEVED, verify_with_llm=True)
    assert len(result.unchecked_claims) == 2
    assert not any(c.verified for c in result.citations)


def test_citation_reports_its_worst_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_llm(monkeypatch, "UNSUPPORTED", "SUPPORTED")
    result = verify_citations("Profit fell [A_1:0]. Profit rose [A_1:0].", RETRIEVED, verify_with_llm=True)
    assert [c.verified for c in result.citations] == [False]
