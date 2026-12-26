"""Fetch announcement metadata + PDFs for a set of ASX-listed companies.

ASX's public-facing endpoint shape has changed historically; this module isolates
that integration behind a single :class:`AsxClient`. If ASX changes the API,
only this file needs updating.

CLI usage::

    python -m asx_grounded.ingestion.fetch_asx --codes CBA,BHP,WBC --days 30
    python -m asx_grounded.ingestion.fetch_asx --universe asx50 --days 365

Listing strategy: the obvious ``companies/{code}/announcements`` endpoint only ever returns the latest
5 items and ignores ``count``/``page``. The ``markets/announcements`` endpoint does paginate and takes a
start date, but filters by ``entityXids[]``: the ``xidEntity`` from the search endpoint, *not* the
``xid`` in the company listing (which silently matches nothing). If the entity id can't be resolved we
fall back to the 5-item endpoint and report the result as truncated.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx
import structlog
import typer
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from asx_grounded.config import get_settings
from asx_grounded.ingestion._io import atomic_write
from asx_grounded.ingestion.universe import ASX50_AS_OF, load_asx50
from asx_grounded.models import Announcement, AnnouncementType

log = structlog.get_logger()
app = typer.Typer(help="Fetch ASX announcements + PDFs.")


# As of 2026, ASX's old www.asx.com.au/asx/1/company/{code}/announcements endpoint returns 404.
# Live data is served by the Markit Digital backend. Citations link to the human-readable ASX
# viewer page (displayAnnouncement.do) so deep-links work for end users.
ASX_LISTING_URL = "https://asx.api.markitdigital.com/asx-research/1.0/markets/announcements"
ASX_SEARCH_URL = "https://asx.api.markitdigital.com/asx-research/1.0/search/predictive"
ASX_LATEST_URL = "https://asx.api.markitdigital.com/asx-research/1.0/companies/{code}/announcements"
ASX_PDF_URL_TEMPLATE = "https://asx.api.markitdigital.com/asx-research/1.0/file/{key}"
ASX_PAGE_URL_TEMPLATE = "https://www.asx.com.au/asx/statistics/displayAnnouncement.do?display=pdf&idsId={key}"

PAGE_SIZE = 100
MAX_PAGES = 50  # safety cap: 5,000 announcements per company per run

_CODE_RE = re.compile(r"[A-Z0-9]{3,6}")
_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")  # document keys become file names


@dataclass(slots=True)
class Listing:
    """Announcement items for one company. ``truncated`` means some may be missing."""

    company_name: str
    items: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False


@dataclass(slots=True)
class FetchReport:
    announcements: list[Announcement] = field(default_factory=list)
    truncated_codes: list[str] = field(default_factory=list)
    failed_pdfs: list[str] = field(default_factory=list)


def _is_retryable(exc: BaseException) -> bool:
    """Retry transport errors, 429 and 5xx; any other 4xx is permanent."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def _is_pdf(head: bytes) -> bool:
    # The PDF spec's implementation notes allow leading junk before the header within the first 1 KiB.
    return b"%PDF-" in head[:1024]


def _is_valid_pdf_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return _is_pdf(fh.read(1024))


class RateLimiter:
    """Simple async token-bucket-ish limiter — one request per ``min_interval`` seconds."""

    def __init__(self, per_sec: float) -> None:
        self._min_interval = 1.0 / max(per_sec, 0.01)
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


class AsxClient:
    def __init__(self, user_agent: str, rate_limit_per_sec: float) -> None:
        self._client = httpx.AsyncClient(
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
        )
        self._limiter = RateLimiter(rate_limit_per_sec)

    async def aclose(self) -> None:
        await self._client.aclose()

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    async def _get(self, url: str, **params: Any) -> httpx.Response:
        await self._limiter.acquire()
        resp = await self._client.get(url, params=params or None)
        resp.raise_for_status()
        return resp

    async def _get_data(self, url: str, **params: Any) -> dict[str, Any]:
        """GET a Markit envelope and return its ``data`` object, raising ValueError on a bad shape."""
        body = (await self._get(url, **params)).json()
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ValueError("unexpected response shape")
        return data

    async def _resolve_entity(self, code: str) -> tuple[int, str] | None:
        """Look up the ``(xidEntity, display name)`` that the paginated listing filters on."""
        data = await self._get_data(ASX_SEARCH_URL, searchText=code)
        for item in data["items"]:
            if item.get("symbol") == code and item.get("xidEntity"):
                return item["xidEntity"], item.get("displayName") or code
        return None

    async def list_announcements(self, code: str, since: datetime) -> Listing:
        """List every announcement for ``code`` released at or after ``since``, newest first.

        Never raises on HTTP or shape errors: whatever was collected comes back with ``truncated=True``.
        """
        code = code.upper()
        try:
            entity = await self._resolve_entity(code)
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("asx.entity_lookup.failed", code=code, error=str(exc))
            entity = None
        if entity is None:
            return await self._list_latest(code)

        entity_id, company_name = entity
        items: dict[str, dict[str, Any]] = {}  # keyed to drop repeats if new items shift the pages
        reason = "page_cap_reached"
        for page in range(MAX_PAGES):
            try:
                data = await self._get_data(
                    ASX_LISTING_URL,
                    **{
                        "entityXids[]": entity_id,
                        "page": page,
                        "itemsPerPage": PAGE_SIZE,
                        # Dates are day-granular in an undocumented timezone: pad, then filter exactly.
                        "dateStart": (since - timedelta(days=1)).date().isoformat(),
                    },
                )
            except (httpx.HTTPError, ValueError) as exc:
                reason = f"page {page} failed: {exc}"
                break
            batch = data["items"]
            before = len(items)
            for item in batch:
                items.setdefault(str(item.get("documentKey")), item)
            total = data.get("count")
            # Count unique keys, not rows: overlapping pages repeat rows and would end the loop early.
            if len(items) >= total if isinstance(total, int) else not batch:
                return Listing(company_name, list(items.values()))
            if len(items) == before:
                reason = f"page {page} added nothing new at {before} of {total} items"
                break
        log.warning("asx.listing.truncated", code=code, fetched=len(items), reason=reason)
        return Listing(company_name, list(items.values()), truncated=True)

    async def _list_latest(self, code: str) -> Listing:
        """Fallback listing: the latest 5 announcements only, so always marked truncated."""
        try:
            data = await self._get_data(ASX_LATEST_URL.format(code=code))
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("asx.listing.failed", code=code, error=str(exc))
            return Listing(code, truncated=True)
        log.warning("asx.listing.truncated", code=code, fetched=len(data["items"]), reason="latest-5 fallback")
        return Listing(data.get("displayName") or code, data["items"], truncated=True)

    async def download_pdf(self, url: str, dest: Path) -> bool:
        try:
            resp = await self._get(url)
        except httpx.HTTPError as exc:
            log.warning("asx.pdf.failed", url=url, error=str(exc))
            return False
        if not _is_pdf(resp.content):
            log.warning("asx.pdf.not_a_pdf", url=url, content_type=resp.headers.get("content-type"))
            return False
        with atomic_write(dest) as fh:
            fh.write(resp.content)
        return True


def _classify(headline: str, is_price_sensitive: bool) -> AnnouncementType:
    """Heuristic classifier — good enough for filtering; refine later if needed."""
    h = headline.lower()
    if any(k in h for k in ["dividend", "distribution"]):
        return AnnouncementType.DIVIDEND
    if any(k in h for k in ["annual report", "half year", "quarterly", "appendix 4"]):
        return AnnouncementType.PERIODIC_REPORT
    if "substantial" in h and "holder" in h:
        return AnnouncementType.SUBSTANTIAL_HOLDER
    if is_price_sensitive:
        return AnnouncementType.PRICE_SENSITIVE
    return AnnouncementType.GENERAL


def _parse_item(item: dict[str, Any], code: str, company_name: str) -> Announcement | None:
    """Map one Markit Digital announcement item to our :class:`Announcement` model.

    The Markit response uses camelCase keys (``documentKey``, ``isPriceSensitive``,
    ``announcementType``). PDF and human-readable page URLs are constructed from the
    ``documentKey`` since the listing's ``url`` field is empty.
    """
    try:
        document_key = (item.get("documentKey") or "").strip()
        if not _KEY_RE.fullmatch(document_key):
            return None
        headline = (item.get("headline") or "").strip() or "Untitled"
        released = item.get("date")
        if not released:
            return None
        released_at = datetime.fromisoformat(released.replace("Z", "+00:00"))
        if released_at.tzinfo is None:
            released_at = released_at.replace(tzinfo=UTC)
        is_ps = bool(item.get("isPriceSensitive", False))
        return Announcement(
            ann_id=document_key,
            asx_code=code.upper(),
            company_name=company_name or code.upper(),
            headline=headline,
            released_at=released_at,
            announcement_type=_classify(headline, is_ps),
            is_price_sensitive=is_ps,
            pdf_url=ASX_PDF_URL_TEMPLATE.format(key=document_key),
            asx_page_url=ASX_PAGE_URL_TEMPLATE.format(key=document_key),
            pages=0,  # not exposed by the listing; could be backfilled at parse time
        )
    except (AttributeError, ValueError, TypeError) as exc:
        log.warning("asx.parse.failed", code=code, error=str(exc))
        return None


async def fetch_for_code(
    client: AsxClient,
    code: str,
    out_dir: Path,
    since: datetime,
    skip_primary: frozenset[str] = frozenset(),
) -> FetchReport:
    """Fetch one company's listing and PDFs.

    A notice can be listed under two companies (e.g. CBA lodging a substantial-holder notice about
    KAR). It is skipped here when its primary company is in ``skip_primary``, i.e. fetched separately.
    """
    code = code.upper()
    listing = await client.list_announcements(code, since)
    report = FetchReport(truncated_codes=[code] if listing.truncated else [])
    for item in listing.items:
        primary = item.get("symbol") or code
        if primary != code and primary in skip_primary:
            continue
        ann = _parse_item(item, code, listing.company_name)
        if ann is None or ann.released_at < since:
            continue
        pdf_dest = out_dir / "pdfs" / code / f"{ann.ann_id}.pdf"
        if not _is_valid_pdf_file(pdf_dest) and not await client.download_pdf(ann.pdf_url, pdf_dest):
            report.failed_pdfs.append(ann.ann_id)
            continue
        report.announcements.append(ann)
        log.info("ingest.fetched", code=code, ann_id=ann.ann_id, headline=ann.headline[:60])
    return report


async def fetch_all(codes: list[str], days: int, out_dir: Path) -> FetchReport:
    """Fetch every code, merging into the manifest after each so an aborted run keeps its progress."""
    settings = get_settings()
    since = datetime.now(UTC) - timedelta(days=days)
    client = AsxClient(settings.asx_user_agent, settings.asx_rate_limit_per_sec)
    total = FetchReport()
    try:
        for code in codes:
            report = await fetch_for_code(client, code, out_dir, since, skip_primary=frozenset(codes))
            _write_manifest(report.announcements, out_dir)
            total.announcements.extend(report.announcements)
            total.truncated_codes.extend(report.truncated_codes)
            total.failed_pdfs.extend(report.failed_pdfs)
        return total
    finally:
        await client.aclose()


def load_manifest(manifest: Path) -> dict[str, Announcement]:
    """Read ``announcements.jsonl`` as ``{ann_id: Announcement}``; empty if it doesn't exist."""
    if not manifest.exists():
        return {}
    with manifest.open(encoding="utf-8") as fh:
        anns = [Announcement.model_validate_json(line) for line in fh if line.strip()]
    return {ann.ann_id: ann for ann in anns}


def _write_manifest(announcements: list[Announcement], out_dir: Path) -> Path:
    """Merge ``announcements`` into the manifest by ``ann_id``; new metadata wins."""
    manifest = out_dir / "announcements.jsonl"
    merged = load_manifest(manifest) | {ann.ann_id: ann for ann in announcements}
    with atomic_write(manifest) as fh:
        for ann in merged.values():
            fh.write((ann.model_dump_json() + "\n").encode())
    return manifest


class Universe(StrEnum):
    ASX50 = "asx50"


def _resolve_codes(codes: str | None, universe: Universe | None) -> list[str]:
    if (codes is None) == (universe is None):
        raise typer.BadParameter("pass exactly one of --codes or --universe")
    if codes is None:
        return list(load_asx50())
    # dict.fromkeys: de-duplicate, keep order
    out = list(dict.fromkeys(c.strip().upper() for c in codes.split(",") if c.strip()))
    bad = [c for c in out if not _CODE_RE.fullmatch(c)]
    if bad or not out:
        raise typer.BadParameter(f"invalid ASX codes: {', '.join(bad) or '(none given)'}")
    return out


@app.command()
def cli(
    codes: Annotated[str | None, typer.Option("--codes", help="Comma-separated ASX codes, e.g. CBA,BHP,WBC")] = None,
    universe: Annotated[
        Universe | None, typer.Option("--universe", help=f"Bundled company list (S&P/ASX 50 as of {ASX50_AS_OF})")
    ] = None,
    days: Annotated[int, typer.Option("--days", min=1, help="Lookback window in days")] = 30,
    out: Annotated[Path, typer.Option("--out", help="Output directory")] = Path("data/raw"),
) -> None:
    """Fetch announcements + PDFs for the given codes into ``--out``."""
    report = asyncio.run(fetch_all(_resolve_codes(codes, universe), days, out))
    typer.echo(f"Fetched {len(report.announcements)} announcements → {out / 'announcements.jsonl'}")
    if report.failed_pdfs:
        typer.echo(f"WARNING: {len(report.failed_pdfs)} PDFs failed: {', '.join(report.failed_pdfs)}", err=True)
    if report.truncated_codes:
        typer.echo(
            f"WARNING: INCOMPLETE listings, announcements may be missing: {', '.join(report.truncated_codes)}",
            err=True,
        )
    if not report.announcements and (report.failed_pdfs or report.truncated_codes):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
