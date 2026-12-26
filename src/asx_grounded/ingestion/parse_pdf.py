"""PDF → clean text extraction for ASX announcement PDFs.

ASX PDFs are noisy: ASX-template cover page, page-numbered footers, multi-column
tables. We extract per-page text and trim boilerplate. Pages that look scanned
are flagged with ``needs_ocr`` so ``ocr.fill_scanned_pages`` can recover them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber
import structlog

log = structlog.get_logger()


_BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*ASX (?:Market )?Announcement\b.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*page \d+ of \d+\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*©.*all rights reserved.*$", re.IGNORECASE | re.MULTILINE),
]

# A bare page number is the first or last line of a page. Elsewhere a digits-only line is a table value.
_EDGE_PAGE_NUMBER = re.compile(r"\A\s*\d{1,3}[ \t]*(?:\n|\Z)|(?:\A|\n)[ \t]*\d{1,3}\s*\Z")


@dataclass(slots=True)
class ParsedPage:
    page_num: int
    text: str
    needs_ocr: bool = False


@dataclass(slots=True)
class ParsedPdf:
    ann_id: str
    pages: list[ParsedPage]
    total_chars: int
    image_only: bool
    failed_pages: list[int] = field(default_factory=list)  # OCR was needed but errored: text unknown, not absent

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


# ASX stamps "For personal use only" vertically down the left margin of the PDFs it distributes.
# Extracted as-is it becomes "ylno / esu / lanosrep / roF" noise in the body text, and it also makes a
# scanned page look as though it has a text layer.
_STAMP_TEXT = "forpersonaluseonly"
_STAMP_MAX_X = 80  # points from the left edge; live PDFs put the stamp at x = 5-62

# A page with no text counts as scanned if images cover at least this share of it; less is a logo.
_SCAN_MIN_IMAGE_COVERAGE = 0.5


def _drop_margin_stamp(page: Any) -> Any:
    def in_margin(obj: dict[str, Any]) -> bool:
        return obj["object_type"] == "char" and not obj["upright"] and obj["x1"] <= _STAMP_MAX_X

    stamp = "".join(c["text"] for c in page.chars if in_margin(c))
    if _STAMP_TEXT not in re.sub(r"\s+", "", stamp).lower():
        return page
    return page.filter(lambda obj: not in_margin(obj))


def _looks_scanned(page: Any) -> bool:
    covered = sum(float(im["width"]) * float(im["height"]) for im in page.images)
    return covered >= _SCAN_MIN_IMAGE_COVERAGE * float(page.width) * float(page.height)


def _scrub(text: str) -> str:
    out = text
    for pat in _BOILERPLATE_PATTERNS:
        out = pat.sub("", out)
    out = _EDGE_PAGE_NUMBER.sub("", out)
    # collapse 3+ blank lines
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def parse_pdf(pdf_path: Path, ann_id: str) -> ParsedPdf:
    pages: list[ParsedPage] = []
    total_chars = 0
    image_only = True

    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = _drop_margin_stamp(page).extract_text() or ""
            cleaned = _scrub(raw)
            if cleaned:
                image_only = False
            pages.append(ParsedPage(page_num=i, text=cleaned, needs_ocr=not cleaned and _looks_scanned(page)))
            total_chars += len(cleaned)
            page.close()  # release pdfplumber's per-page cache; annual reports run to hundreds of pages

    if image_only:
        log.warning("parse.image_only", ann_id=ann_id, path=str(pdf_path))

    return ParsedPdf(
        ann_id=ann_id,
        pages=pages,
        total_chars=total_chars,
        image_only=image_only,
    )
