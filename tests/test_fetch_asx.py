"""Fetcher tests against trimmed captures of real Markit Digital responses. No network.

``asx_cba_listing.json`` is the latest-5 company endpoint (captured 2026-05-26); the
``asx_cba_search.json`` and ``asx_cba_markets_listing.json`` pair is the entity lookup and
paginated listing (captured 2026-12-26, trimmed to 4 items).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from tenacity import wait_none
from typer.testing import CliRunner

from asx_grounded.ingestion import fetch_asx
from asx_grounded.ingestion.fetch_asx import (
    ASX_LATEST_URL,
    ASX_LISTING_URL,
    ASX_SEARCH_URL,
    AsxClient,
    _parse_item,
    _write_manifest,
    fetch_for_code,
    load_manifest,
)
from asx_grounded.ingestion.universe import load_asx50
from asx_grounded.models import Announcement

_FIXTURES = Path(__file__).parent / "fixtures"
_FIXTURE = _FIXTURES / "asx_cba_listing.json"
_SINCE = datetime(2026, 11, 26, tzinfo=UTC)
_PDF_URL = "https://asx.api.markitdigital.com/asx-research/1.0/file/doc"


def _load_envelope() -> dict:
    # utf-8-sig transparently strips a BOM if the fixture was saved by a
    # BOM-injecting editor (e.g. PowerShell's default Out-File).
    body = json.loads(_FIXTURE.read_text(encoding="utf-8-sig"))
    return body["data"]


def test_fixture_has_expected_top_level_keys() -> None:
    env = _load_envelope()
    assert env["symbol"] == "CBA"
    assert "items" in env and isinstance(env["items"], list)
    assert len(env["items"]) >= 1
    assert env["displayName"]


def test_parse_item_maps_markit_shape_to_announcement() -> None:
    env = _load_envelope()
    item = env["items"][0]
    company = env["displayName"]
    ann = _parse_item(item, "CBA", company)

    assert ann is not None
    assert ann.asx_code == "CBA"
    assert ann.company_name == company
    assert ann.ann_id == item["documentKey"]
    assert ann.headline == item["headline"]
    assert ann.is_price_sensitive == bool(item["isPriceSensitive"])
    assert ann.pdf_url.endswith(item["documentKey"])
    assert "displayAnnouncement.do" in ann.asx_page_url
    assert ann.released_at.year >= 2025  # fixture is from 2026


def test_parse_item_returns_none_on_missing_document_key() -> None:
    bad = {"date": "2026-01-01T00:00:00.000Z", "headline": "x", "isPriceSensitive": False}
    assert _parse_item(bad, "CBA", "Test Co") is None


def test_parse_item_returns_none_on_missing_date() -> None:
    bad = {"documentKey": "abc-123", "headline": "x", "isPriceSensitive": False}
    assert _parse_item(bad, "CBA", "Test Co") is None


def test_all_fixture_items_parse_or_fail_cleanly() -> None:
    env = _load_envelope()
    company = env["displayName"]
    parsed = [_parse_item(item, "CBA", company) for item in env["items"]]
    # Every item in the live fixture should parse successfully.
    assert all(a is not None for a in parsed)
    # ann_ids should be unique.
    ann_ids = [a.ann_id for a in parsed if a is not None]
    assert len(ann_ids) == len(set(ann_ids))


def _fixture(name: str) -> dict:
    return json.loads((_FIXTURES / name).read_text())


def _ann(ann_id: str, headline: str = "h") -> Announcement:
    item = {"documentKey": ann_id, "date": "2026-12-01T00:00:00.000Z", "headline": headline}
    ann = _parse_item(item, "CBA", "Test Co")
    assert ann is not None
    return ann


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsxClient]:
    monkeypatch.setattr(AsxClient._get.retry, "wait", wait_none())
    c = AsxClient("test", rate_limit_per_sec=1e6)
    yield c
    await c.aclose()


def _paged(items: list[dict], page_size: int) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        batch = items[page * page_size : (page + 1) * page_size]
        return httpx.Response(200, json={"data": {"items": batch, "count": len(items)}})

    return handler


@respx.mock
async def test_listing_follows_pages_using_the_entity_id(client: AsxClient) -> None:
    respx.get(ASX_SEARCH_URL).respond(json=_fixture("asx_cba_search.json"))
    items = _fixture("asx_cba_markets_listing.json")["data"]["items"]
    route = respx.get(ASX_LISTING_URL).mock(side_effect=_paged(items, page_size=3))

    listing = await client.list_announcements("cba", _SINCE)

    assert [i["documentKey"] for i in listing.items] == [i["documentKey"] for i in items]
    assert not listing.truncated
    assert listing.company_name == "COMMONWEALTH BANK OF AUSTRALIA."
    assert route.call_count == 2
    params = route.calls[0].request.url.params
    assert params["entityXids[]"] == "204245597"  # xidEntity, not the "70547" xid
    assert params["dateStart"] == "2026-11-25"


@respx.mock
async def test_listing_is_marked_truncated_when_a_page_fails(client: AsxClient) -> None:
    respx.get(ASX_SEARCH_URL).respond(json=_fixture("asx_cba_search.json"))
    page0 = _fixture("asx_cba_markets_listing.json")
    page0["data"]["count"] = 200
    respx.get(ASX_LISTING_URL).mock(side_effect=[httpx.Response(200, json=page0), httpx.Response(400)])

    listing = await client.list_announcements("CBA", _SINCE)

    assert len(listing.items) == 4
    assert listing.truncated


@respx.mock
async def test_listing_is_marked_truncated_at_the_page_cap(client: AsxClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_asx, "MAX_PAGES", 1)
    respx.get(ASX_SEARCH_URL).respond(json=_fixture("asx_cba_search.json"))
    items = _fixture("asx_cba_markets_listing.json")["data"]["items"]
    respx.get(ASX_LISTING_URL).mock(side_effect=_paged(items, page_size=2))

    listing = await client.list_announcements("CBA", _SINCE)

    assert len(listing.items) == 2
    assert listing.truncated


@respx.mock
@pytest.mark.parametrize(
    ("last_page", "n_items", "truncated"), [([200], 200, False), ([], 199, True), ([5], 199, True)]
)
async def test_overlapping_pages_do_not_end_the_listing_early(
    client: AsxClient, last_page: list[int], n_items: int, truncated: bool
) -> None:
    respx.get(ASX_SEARCH_URL).respond(json=_fixture("asx_cba_search.json"))
    pages = [range(1, 101), range(100, 200), last_page]  # key 100 is on both of the first two
    respx.get(ASX_LISTING_URL).mock(
        side_effect=[
            httpx.Response(200, json={"data": {"count": 200, "items": [{"documentKey": str(k)} for k in page]}})
            for page in pages
        ]
    )

    listing = await client.list_announcements("CBA", _SINCE)

    assert len(listing.items) == n_items
    assert listing.truncated is truncated


@respx.mock
async def test_unresolved_entity_falls_back_to_latest_five_and_says_so(client: AsxClient) -> None:
    respx.get(ASX_SEARCH_URL).respond(json={"data": {"items": []}})
    respx.get(ASX_LATEST_URL.format(code="CBA")).respond(json=_fixture("asx_cba_listing.json"))

    listing = await client.list_announcements("CBA", _SINCE)

    assert len(listing.items) >= 1
    assert listing.truncated


@respx.mock
async def test_fetch_for_code_filters_and_reports_failed_pdfs(client: AsxClient, tmp_path: Path) -> None:
    respx.get(ASX_SEARCH_URL).respond(json=_fixture("asx_cba_search.json"))
    items = _fixture("asx_cba_markets_listing.json")["data"]["items"]
    respx.get(ASX_LISTING_URL).mock(side_effect=_paged(items, page_size=100))
    bad_key = items[1]["documentKey"]
    respx.get(url__regex=r".*/file/.*").mock(
        side_effect=lambda req: (
            httpx.Response(404) if bad_key in str(req.url) else httpx.Response(200, content=b"%PDF-1")
        )
    )

    everything = await fetch_for_code(client, "CBA", tmp_path, _SINCE)
    assert len(everything.announcements) == 3
    assert everything.failed_pdfs == [bad_key]

    # The CBA-lodged notice about KAR belongs to KAR when KAR is being fetched as well.
    without_kar = await fetch_for_code(client, "CBA", tmp_path, _SINCE, skip_primary=frozenset({"CBA", "KAR"}))
    assert len(without_kar.announcements) == 2

    recent = await fetch_for_code(client, "CBA", tmp_path, datetime(2026, 12, 10, tzinfo=UTC))
    assert [a.ann_id for a in recent.announcements] == [items[0]["documentKey"]]


@respx.mock
async def test_download_rejects_non_pdf_body(client: AsxClient, tmp_path: Path) -> None:
    respx.get(_PDF_URL).respond(200, html="<html>Access denied</html>")
    dest = tmp_path / "CBA" / "doc.pdf"
    assert not await client.download_pdf(_PDF_URL, dest)
    assert not dest.exists()


@respx.mock
async def test_download_writes_pdf_and_leaves_no_temp_files(client: AsxClient, tmp_path: Path) -> None:
    respx.get(_PDF_URL).respond(200, content=b"%PDF-1.7 body")
    dest = tmp_path / "CBA" / "doc.pdf"
    assert await client.download_pdf(_PDF_URL, dest)
    assert dest.read_bytes() == b"%PDF-1.7 body"
    assert list(dest.parent.iterdir()) == [dest]


@respx.mock
@pytest.mark.parametrize(("status", "calls"), [(404, 1), (403, 1), (429, 4), (503, 4)])
async def test_only_transient_statuses_are_retried(client: AsxClient, tmp_path: Path, status: int, calls: int) -> None:
    route = respx.get(_PDF_URL).respond(status)
    assert not await client.download_pdf(_PDF_URL, tmp_path / "doc.pdf")
    assert route.call_count == calls


def test_parse_item_rejects_document_key_unsafe_as_file_name() -> None:
    bad = {"documentKey": "../../etc/x", "date": "2026-01-01T00:00:00.000Z", "headline": "x"}
    assert _parse_item(bad, "CBA", "Test Co") is None


def test_manifest_merges_by_ann_id_across_runs(tmp_path: Path) -> None:
    _write_manifest([_ann("a"), _ann("b", "old")], tmp_path)
    manifest = _write_manifest([_ann("b", "new"), _ann("c")], tmp_path)

    merged = load_manifest(manifest)
    assert list(merged) == ["a", "b", "c"]
    assert merged["b"].headline == "new"
    assert len(manifest.read_text().splitlines()) == 3


async def test_aborted_run_keeps_companies_already_fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_fetch(client: AsxClient, code: str, *args: object, **kwargs: object) -> fetch_asx.FetchReport:
        if code == "BHP":
            raise RuntimeError("boom")
        return fetch_asx.FetchReport([_ann("a")])

    monkeypatch.setattr(fetch_asx, "fetch_for_code", fake_fetch)
    with pytest.raises(RuntimeError):
        await fetch_asx.fetch_all(["CBA", "BHP"], 30, tmp_path)
    assert list(load_manifest(tmp_path / "announcements.jsonl")) == ["a"]


def test_asx50_universe_has_fifty_valid_codes() -> None:
    companies = load_asx50()
    assert len(companies) == 50
    assert all(fetch_asx._CODE_RE.fullmatch(c) and name for c, name in companies.items())


@pytest.mark.parametrize("args", [[], ["--codes", "CBA", "--universe", "asx50"], ["--codes", "../x"], ["--codes", ","]])
def test_cli_rejects_bad_company_selection(args: list[str]) -> None:
    assert CliRunner().invoke(fetch_asx.app, args).exit_code == 2


def test_cli_universe_and_truncation_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_fetch_all(codes: list[str], days: int, out: Path) -> fetch_asx.FetchReport:
        seen.extend(codes)
        return fetch_asx.FetchReport([_ann("a")], truncated_codes=["CBA"])

    monkeypatch.setattr(fetch_asx, "fetch_all", fake_fetch_all)
    result = CliRunner().invoke(fetch_asx.app, ["--universe", "asx50", "--out", str(tmp_path)])
    assert result.exit_code == 0
    assert seen == list(load_asx50())
    assert "INCOMPLETE" in result.output


def test_parse_item_treats_naive_date_as_utc() -> None:
    ann = _parse_item({"documentKey": "k", "headline": "h", "date": "2026-03-01T01:00:00"}, "CBA", "CBA")
    assert ann is not None
    assert ann.released_at.utcoffset() == timedelta(0)
