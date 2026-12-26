from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from asx_grounded.config import Settings
from asx_grounded.ingestion.universe import load_asx50
from asx_grounded.retrieval import filters
from asx_grounded.retrieval.filters import MetadataFilter, _regex_filter, extract_filter

# 10:00 on Wednesday 15 July 2026 in Sydney.
NOW = datetime(2026, 7, 15, 0, 0, tzinfo=UTC)


def _window(query: str, now: datetime = NOW) -> tuple[str | None, str | None]:
    """Filter bounds as Sydney dates: inclusive start, exclusive end."""
    f = _regex_filter(query, now=now)
    for bound in (f.released_after, f.released_before):
        assert bound is None or (bound.hour, bound.minute) == (0, 0)
    return (
        f.released_after.date().isoformat() if f.released_after else None,
        f.released_before.date().isoformat() if f.released_before else None,
    )


# --------------------------------------------------------------------------- #
# Companies
# --------------------------------------------------------------------------- #


def test_extracts_explicit_asx_code() -> None:
    f = _regex_filter("What did CBA announce yesterday?")
    assert "CBA" in f.asx_codes


def test_ignores_common_stopwords() -> None:
    f = _regex_filter("Show ALL announcements for THE company")
    assert "ALL" not in f.asx_codes
    assert "THE" not in f.asx_codes


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Did Commonwealth Bank (CBA) report its net interest margin (NIM)?", {"CBA"}),
        ("What was the NPAT?", set()),
        ("What did ANZ report for its CET1 capital ratio?", {"ANZ"}),
        ("What did Aristocrat Leisure (ALL) report?", {"ALL"}),
        ("What did ASX:ALL report?", {"ALL"}),
        ("What did S32 announce?", {"S32"}),
        ("What did nab announce?", {"NAB"}),
        ("Telstra's dividend", {"TLS"}),
        ("What is the country of origin?", set()),
        ("Origin results", {"ORG"}),
        ("Announcements from ASX 50 companies", set()),
        ("What did (ASX: ZIP) announce?", {"ZIP"}),
        ("Revenue was 100 in AUD", set()),
        ("Which companies updated their mineral resources estimates?", set()),
        ("What did BHP say about its Mineral Resources?", {"BHP"}),
        ("What did Mineral Resources Limited announce?", {"MIN"}),
        ("What did Mineral Resources (MIN) announce?", {"MIN"}),
        ("Did Woodside report an incident in the vicinity of Pluto?", {"WDS"}),
    ],
)
def test_company_recognition(query: str, expected: set[str]) -> None:
    assert _regex_filter(query, now=NOW).asx_codes == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How do the most recent NPAT figures of CBA, NAB and ANZ compare?", {"CBA", "NAB", "ANZ"}),
        ("Compare production by BHP, Rio Tinto and Fortescue", {"BHP", "RIO", "FMG"}),
        ("Between Telstra and Transurban, which paid more?", {"TLS", "TCL"}),
        ("What did the big-4 banks say?", {"CBA", "WBC", "NAB", "ANZ"}),
    ],
)
def test_comparisons_keep_every_company(query: str, expected: set[str]) -> None:
    assert extract_filter(query, now=NOW).asx_codes == expected


def test_every_asx50_company_is_recognised_by_name() -> None:
    missed = {
        name
        for code, name in load_asx50().items()
        if _regex_filter(f"What did {name} say?", now=NOW).asx_codes != {code}
    }
    assert missed == set()


def test_known_codes_extend_the_builtin_list() -> None:
    assert _regex_filter("What did A2M announce?", now=NOW).asx_codes == set()
    assert _regex_filter("What did A2M announce?", {"A2M"}, NOW).asx_codes == {"A2M"}


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #


def test_extracts_iso_date_range() -> None:
    f = _regex_filter("Between 2026-03-01 and 2026-03-31 what did BHP announce?")
    assert f.released_after is not None
    assert f.released_before is not None
    assert f.released_after.year == 2026 and f.released_after.month == 3 and f.released_after.day == 1
    assert "BHP" in f.asx_codes


def test_empty_query_yields_empty_filter() -> None:
    f = _regex_filter("Any announcements about climate?")
    assert f.empty


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("between 2026-03-01 and 2026-03-31", ("2026-03-01", "2026-04-01")),
        ("on 2026-03-01", ("2026-03-01", "2026-03-02")),
        ("since 2026-03-01", ("2026-03-01", None)),
        ("after 2026-03-01", ("2026-03-02", None)),
        ("before 2026-03-01", (None, "2026-03-01")),
        ("until 2026-03-01", (None, "2026-03-02")),
        ("on 1 March 2026", ("2026-03-01", "2026-03-02")),
        ("on March 1st, 2026", ("2026-03-01", "2026-03-02")),
        ("on 3/4/2026", ("2026-04-03", "2026-04-04")),
        ("from 1 to 15 March 2026", ("2026-03-01", "2026-03-16")),
        ("between 1 Feb and 3 Mar", ("2026-02-01", "2026-03-04")),
        ("in the week beginning 2026-05-04", ("2026-05-04", "2026-05-11")),
        ("on 2099-12-31", ("2099-12-31", "2100-01-01")),
        ("in March and in June 2026", ("2026-03-01", "2026-07-01")),
        ("in the week of 4 May 2026", ("2026-05-04", "2026-05-11")),
        ("on 2026-02-31", (None, None)),
    ],
)
def test_explicit_dates(query: str, expected: tuple[str | None, str | None]) -> None:
    assert _window(f"What did CBA announce {query}?") == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("in February 2026", ("2026-02-01", "2026-03-01")),
        ("in March", ("2026-03-01", "2026-04-01")),
        ("in December", ("2025-12-01", "2026-01-01")),  # hasn't happened yet this year
        ("since March", ("2026-03-01", None)),
        ("after March 2026", ("2026-04-01", None)),
        ("between November and February", ("2025-11-01", "2026-03-01")),
        ("between March and June 2026", ("2026-03-01", "2026-07-01")),
        ("in May", ("2026-05-01", "2026-06-01")),
        ("in may", ("2026-05-01", "2026-06-01")),
    ],
)
def test_month_names(query: str, expected: tuple[str | None, str | None]) -> None:
    assert _window(f"What did CBA announce {query}?") == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("yesterday", ("2026-07-14", "2026-07-15")),
        ("in the last 30 days", ("2026-06-15", "2026-07-16")),
        ("last week", ("2026-07-06", "2026-07-13")),
        ("last month", ("2026-06-01", "2026-07-01")),
        ("in the last month", ("2026-06-15", "2026-07-16")),
        ("in the last quarter", ("2026-04-01", None)),
        ("this year", ("2026-01-01", None)),
    ],
)
def test_relative_dates(query: str, expected: tuple[str | None, str | None]) -> None:
    assert _window(f"What did CBA announce {query}?") == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("In March 2026, what did CBA announce?", ("2026-03-01", "2026-04-01")),
        ("Between 2026-03-01 and 2026-03-31 what did BHP announce?", ("2026-03-01", "2026-04-01")),
        ("What were BHP's top 5 March 2026 announcements?", ("2026-03-01", "2026-04-01")),
        ("Santos's announcement dated 1850-06-15", ("1850-06-15", "1850-06-16")),
        ("Announcements by Rio Tinto in May 2026", ("2026-05-01", "2026-06-01")),
        ("Which reports has Coles published since April 2026?", ("2026-04-01", None)),
        ("Did ANZ release any quarterly update before 1 May 2026?", (None, "2026-05-01")),
        ("What dividend did CBA announce on 11 February 2026?", ("2026-02-11", "2026-02-12")),
        ("CBA news since 1 April", ("2026-04-01", None)),
        (
            "Did RIO release a report in the March 2026 quarter (2026-01-01 to 2026-03-31)?",
            ("2026-01-01", "2026-04-01"),
        ),
    ],
)
def test_dates_tied_to_a_release_filter(query: str, expected: tuple[str | None, str | None]) -> None:
    assert _window(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        # reporting periods and balance dates
        "What was CBA's CET1 ratio at 31 December 2025?",
        "What was CBA's CET1 ratio on 30 June 2026?",
        "What did BHP's March 2026 quarterly report say about iron ore?",
        "What was in CBA's June 2026 full-year results?",
        "What was CBA's profit for the FY ended June 2026?",
        "What were CBA's half-year results to 31 December 2025?",
        "What profit did Coles announce in the half-year to 31 December 2025?",
        "What did BHP announce for the March 2026 quarter?",
        "What did RIO announce in its March 2026 quarterly report?",
        "Did CBA release its 30 June 2026 results?",
        "Telstra's 2014 annual report",
        "What did Westpac announce in the most recent FY results?",
        # events
        "What will be voted on at the CBA AGM on 14 October 2026?",
        "Did CBA announce an AGM on 14 October 2026?",
        "Who becomes Woolworths CEO effective 1 July 2026?",
        "Which CBA dividend has the record date 19 February 2026?",
        "Did CBA announce a dividend with a record date of 19 February 2026?",
        "What dividend did CBA pay on 30 March?",
        "Will Santos start production in March 2027?",
        "Did Santos announce the start of production in March 2027?",
        "What rate do Westpac's notes due 15 June 2031 pay?",
        "How has the buy-back announced in August 2024 progressed?",
        "What did NAB say about its $2.5bn buy-back announced in August 2024?",
        # relative phrases with no release, or used as a baseline
        "What sales targets did Woolworths set this year?",
        "What was announced about profit being up on last year?",
        "What did CBA announce about last year's profit?",
        "What profit did CBA announce for the last 12 months?",
        # not dates at all
        "What may CBA announce?",
        "Will the top 10 may release results?",
        "Did it march ahead after the announcement?",
    ],
)
def test_other_dates_do_not_filter(query: str) -> None:
    assert _window(query) == (None, None)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What did CBA announce yesterday?", ("2026-07-14", "2026-07-15")),
        ("What did CBA announce yesterday afternoon about its AGM?", ("2026-07-14", "2026-07-15")),
        ("Yesterday, what did CBA announce?", ("2026-07-14", "2026-07-15")),
        ("Summarise yesterday's announcements", ("2026-07-14", "2026-07-15")),
        ("Did CBA announce a special dividend last week?", ("2026-07-06", "2026-07-13")),
        ("Announcements from last week", ("2026-07-06", "2026-07-13")),
        ("CBA news this month", ("2026-07-01", None)),
        ("What has CBA announced over the past 7 days?", ("2026-07-08", "2026-07-16")),
        ("What has CBA announced since last week?", ("2026-07-06", None)),
        ("What did CBA announce before this month?", (None, "2026-07-01")),
        ("What did CBA announce about yesterday's AGM?", (None, None)),
        ("What did CBA announce about yesterday’s AGM?", (None, None)),
        ("What did CBA announce about the outage yesterday?", (None, None)),
        ("Did CBA announce that its AGM was held last week?", (None, None)),
        ("Did CBA announce profit growth over last year?", (None, None)),
        ("What did CBA say about its buy-back announced last week?", (None, None)),
        ("What did CBA announce about yesterday's AGM today?", (None, None)),
    ],
)
def test_relative_dates_need_the_same_link_to_a_release(query: str, expected: tuple[str | None, str | None]) -> None:
    assert _window(query) == expected


def test_contradictory_window_is_dropped() -> None:
    assert _window("What did BHP announce since June 2026 and before March 2026?") == (None, None)
    assert _window("What has BHP announced since June 2026 about the mine fire in March 2026?") == ("2026-06-01", None)


def test_today_is_the_sydney_date() -> None:
    # 20:00 UTC on the 14th is already the 15th in Sydney.
    assert _window("What was announced today?", datetime(2026, 7, 14, 20, 0, tzinfo=UTC)) == (
        "2026-07-15",
        "2026-07-16",
    )


def test_window_covers_the_whole_sydney_day() -> None:
    f = _regex_filter("announced on 2026-03-31", now=NOW)  # Sydney is UTC+11 in March
    assert f.allows("CBA", "2026-03-30T13:00:00Z")
    assert f.allows("CBA", "2026-03-31T12:59:59+00:00")
    assert not f.allows("CBA", "2026-03-30T12:59:59Z")
    assert not f.allows("CBA", "2026-03-31T13:00:00Z")


def test_allows_treats_naive_datetimes_as_utc() -> None:
    f = _regex_filter("announced on 2026-03-31", now=NOW)
    assert f.allows("CBA", "2026-03-30T13:00:00")
    assert not f.allows("CBA", "2026-03-30T12:59:59")


def test_unknown_release_date_is_excluded_only_under_a_date_filter() -> None:
    dated = _regex_filter("CBA announcements in March 2026", now=NOW)
    assert not dated.allows("CBA", None)
    assert not dated.allows("CBA", "not a date")
    assert MetadataFilter(asx_codes={"CBA"}).allows("CBA", None)


# --------------------------------------------------------------------------- #
# LLM fallback
# --------------------------------------------------------------------------- #


class _FakeClient:
    """Stands in for the Anthropic client; ``reply`` is text or an exception."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def with_options(self, **_: Any) -> _FakeClient:
        return self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)], stop_reason="end_turn")


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(reply: str | Exception) -> _FakeClient:
        client = _FakeClient(reply)
        monkeypatch.setattr(filters, "get_settings", lambda: Settings(anthropic_api_key="test", _env_file=None))
        monkeypatch.setattr(filters, "get_client", lambda _key: client)
        return client

    return install


def test_company_and_month_need_no_llm(fake_llm: Any) -> None:
    client = fake_llm("{}")
    f = extract_filter("What did CBA announce in March?", now=NOW)
    assert f.asx_codes == {"CBA"}
    assert f.released_after is not None and f.released_after.month == 3
    assert client.calls == []


def test_llm_resolves_a_vague_date_and_keeps_the_company(fake_llm: Any) -> None:
    client = fake_llm(
        '```json\n{"asx_codes": ["NIM"], "released_from": "2025-01-01", "released_to": "2025-06-30"}\n```'
    )
    f = extract_filter("What did BHP announce in the first half of 2025?", now=NOW)
    assert f.asx_codes == {"BHP"}
    assert f.released_after == datetime(2025, 1, 1, tzinfo=filters.SYDNEY)
    assert f.released_before == datetime(2025, 7, 1, tzinfo=filters.SYDNEY)
    assert "2026-07-15" in client.calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("name", ["Zip", "zip"])
def test_llm_supplies_the_unrecognised_side_of_a_comparison(fake_llm: Any, name: str) -> None:
    fake_llm('{"asx_codes": ["CBA", "ZIP"]}')
    assert extract_filter(f"Compare CBA and {name}", now=NOW).asx_codes == {"CBA", "ZIP"}


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"asx_codes": ["CBA", "NAB", "BEN"]}', {"CBA", "NAB", "BEN"}),
        ('{"asx_codes": ["CBA", "NAB"], "unknown_companies": ["Bendigo Bank"]}', set()),
        ('{"asx_codes": ["CBA", "NAB"]}', {"CBA", "NAB"}),  # the leftover name wasn't a company
        ("no idea", set()),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid")), set()),
    ],
)
def test_comparison_never_hides_an_unrecognised_company(
    fake_llm: Any, reply: str | Exception, expected: set[str]
) -> None:
    fake_llm(reply)
    assert extract_filter("Compare CBA, NAB and Bendigo Bank margins", now=NOW).asx_codes == expected


@pytest.mark.parametrize(
    "query",
    [
        "Compare the CET1 ratios of Westpac Banking Corporation and ANZ.",
        "Which of Woodside Energy and Santos had higher production in March 2026?",
        "Which paid more, CBA or NAB?",
    ],
)
def test_comparison_of_known_companies_needs_no_llm(fake_llm: Any, query: str) -> None:
    client = fake_llm("{}")
    assert len(extract_filter(query, now=NOW).asx_codes) == 2
    assert client.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot determine the dates.",
        "",
        '["CBA"]',
        "{broken}",
        '{"asx_codes": "CBA"}',
        '{"asx_codes": [5]}',
        '{"released_from": 5}',
        '{"released_from": "early 2025"}',
        '{"released_from": "2025-06-30", "released_to": "2025-01-01"}',
    ],
)
def test_unusable_llm_reply_is_a_failure_that_keeps_the_regex_filter(fake_llm: Any, reply: str) -> None:
    fake_llm(reply)
    f = extract_filter("What did BHP announce in the first half of 2025?", now=NOW)
    assert f.asx_codes == {"BHP"} and not f.has_dates
    assert f.llm_failed


@pytest.mark.parametrize("reply", ["{}", '{"asx_codes": null, "released_from": null}'])
def test_llm_may_have_nothing_to_add(fake_llm: Any, reply: str) -> None:
    fake_llm(reply)
    f = extract_filter("What did BHP announce in the first half of 2025?", now=NOW)
    assert f.asx_codes == {"BHP"} and not f.llm_failed


def test_failed_company_lookup_widens_to_all_companies_but_keeps_the_dates(fake_llm: Any) -> None:
    fake_llm("no idea")
    f = extract_filter("What did CBA and Bendigo Bank announce in March 2026?", now=NOW)
    assert f.asx_codes == set() and f.has_dates
    assert f.llm_failed


def test_unusable_ticker_counts_as_an_unresolved_company(fake_llm: Any) -> None:
    fake_llm('{"asx_codes": ["CBA", "BENDIGO"]}')
    assert extract_filter("What did CBA and Bendigo Bank announce?", now=NOW).asx_codes == set()


def test_llm_api_error_leaves_the_regex_filter(fake_llm: Any) -> None:
    fake_llm(anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid")))
    assert extract_filter("What did BHP announce in the first half of 2025?", now=NOW).asx_codes == {"BHP"}


@pytest.mark.parametrize(
    "query",
    [
        "What did CBA and Bendigo Bank announce?",
        "What did Bendigo Bank and CBA announce?",
        "What did Commonwealth Bank, Bendigo Bank and NAB announce?",
        "What have CBA, NAB & Bendigo Bank said about dividends?",
        "What did Commonwealth Bank (CBA) and Bendigo Bank (BEN) announce?",
        "What did Bendigo Bank (BEN) and ASX:CBA announce?",
        "What did CBA and Bank of Queensland announce?",
        "What were CBA's and Bendigo Bank's profits?",
        "What did the big-4 banks and Bendigo Bank announce?",
        "What did CBA as well as Bendigo Bank announce?",
    ],
)
def test_list_never_hides_an_unrecognised_company(fake_llm: Any, query: str) -> None:
    fake_llm('{"asx_codes": ["CBA"], "unknown_companies": ["Bendigo Bank"]}')
    assert extract_filter(query, now=NOW).asx_codes == set()


@pytest.mark.parametrize(
    "query",
    [
        "What did CBA and NAB announce?",
        "What did Westpac Banking Corporation and ANZ announce about dividends?",
        "What did CBA announce about Matthew Comyn?",
        "What were CBA's CET1 and NPAT?",
        "What did BHP and Rio Tinto announce?",
        "What did CBA say about its dividend and Bankwest?",
        "What did CBA say about its buy-back - and Tier 1 capital?",
        "In March, CBA announced what?",
    ],
)
def test_list_of_known_companies_needs_no_llm(fake_llm: Any, query: str) -> None:
    client = fake_llm("{}")
    assert extract_filter(query, now=NOW).asx_codes
    assert client.calls == []
