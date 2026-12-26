"""OCR fallback for image-only ASX announcement PDFs.

Some ASX announcements are scanned images with no embedded text layer, so
``parse_pdf`` returns no text for those pages. This module renders pages to
bitmaps and runs OCR over them, producing the *same* ``ParsedPage`` /
``ParsedPdf`` shape so the output drops straight into the existing chunker.
``embed.py`` calls :func:`fill_scanned_pages`, which OCRs only what needs it.

Design notes:
  * Rendering uses **pypdfium2** (PDFium bindings) rather than ``pdf2image`` so
    we don't need the separate Poppler binary on the host — only the Tesseract
    binary is an external dependency, and its absence degrades gracefully.
  * OCR text reuses ``parse_pdf._scrub`` so boilerplate (cover-page line,
    "page X of Y", bare page numbers, copyright) is trimmed identically to the
    text-extraction path.
  * OCR never raises. A page that can't be OCR'd (missing engine, render error)
    is left out of the result, whereas a page OCR'd to nothing is returned with
    empty text, so callers can tell "failed" from "blank".

The Tesseract binary must be on PATH (``brew install tesseract`` /
``apt-get install tesseract-ocr``) for OCR to do anything.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path

import structlog

from asx_grounded.ingestion.parse_pdf import ParsedPage, ParsedPdf, _scrub

log = structlog.get_logger()

# Render scale passed to PDFium: 300 DPI / 72 PDF-pt-per-inch ≈ 4.17. Higher
# DPI gives Tesseract cleaner glyphs at the cost of memory/time.
_RENDER_SCALE = 300 / 72


def fill_scanned_pages(parsed: ParsedPdf, pdf_path: Path) -> ParsedPdf:
    """Return ``parsed`` with OCR text filled in for pages that have no text layer.

    An image-only document has every page OCR'd; otherwise only pages flagged ``needs_ocr`` are.
    Pages that already have text are never touched. Pages whose OCR errored are listed in
    ``failed_pages``; whatever the other pages yielded is kept.
    """
    targets = [p.page_num for p in parsed.pages if p.needs_ocr or parsed.image_only]
    if not targets:
        return parsed
    ocr_text = {p.page_num: p.text for p in ocr_pdf(pdf_path, parsed.ann_id, page_nums=targets).pages}
    pages = [
        ParsedPage(page_num=p.page_num, text=ocr_text[p.page_num]) if ocr_text.get(p.page_num) else p
        for p in parsed.pages
    ]
    return replace(
        parsed,
        pages=pages,
        total_chars=sum(len(p.text) for p in pages),
        image_only=not any(p.text for p in pages),
        failed_pages=[n for n in targets if n not in ocr_text],
    )


def ocr_pdf(pdf_path: Path, ann_id: str, page_nums: Collection[int] | None = None) -> ParsedPdf:
    """Render pages of ``pdf_path`` to images and OCR them (all pages unless ``page_nums`` is given).

    Returns a ``ParsedPdf`` with ``image_only=False`` when OCR yields any text.
    Pages that fail are logged and omitted; a missing OCR engine or unreadable
    file therefore gives no pages at all.
    """
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except Exception as exc:  # ImportError, or a broken native install
        log.warning("ocr.unavailable", ann_id=ann_id, path=str(pdf_path), error=str(exc))
        return _empty(ann_id)

    pages: list[ParsedPage] = []
    total_chars = 0
    image_only = True

    failed: list[int] = []
    error = ""
    try:
        document = pdfium.PdfDocument(str(pdf_path))
        try:
            for i in range(1, len(document) + 1):
                if page_nums is not None and i not in page_nums:
                    continue
                try:
                    image = document[i - 1].render(scale=_RENDER_SCALE).to_pil()
                    cleaned = _scrub(pytesseract.image_to_string(image) or "")
                except Exception as exc:  # one bad page must not cost the others
                    failed.append(i)
                    error = str(exc)
                    continue
                if cleaned:
                    image_only = False
                pages.append(ParsedPage(page_num=i, text=cleaned))
                total_chars += len(cleaned)
        finally:
            document.close()
    except Exception as exc:  # unreadable file
        log.warning("ocr.failed", ann_id=ann_id, path=str(pdf_path), error=str(exc))
        return _empty(ann_id)

    if failed:
        log.warning("ocr.pages_failed", ann_id=ann_id, path=str(pdf_path), pages=failed, error=error)
    if image_only and pages:
        log.warning("ocr.no_text", ann_id=ann_id, path=str(pdf_path))
    elif pages:
        log.info("ocr.done", ann_id=ann_id, pages=len(pages), chars=total_chars)

    return ParsedPdf(
        ann_id=ann_id,
        pages=pages,
        total_chars=total_chars,
        image_only=image_only,
    )


def _empty(ann_id: str) -> ParsedPdf:
    """The result when no page could be OCR'd."""
    return ParsedPdf(ann_id=ann_id, pages=[], total_chars=0, image_only=True)
