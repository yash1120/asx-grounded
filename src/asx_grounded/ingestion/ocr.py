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
  * If *any* OCR/render dependency (the ``pytesseract``/``pypdfium2`` imports or
    the Tesseract binary itself) is missing or fails, we log a warning and
    return an empty ``image_only=True`` ``ParsedPdf`` — never raising, so a bad
    scan can never crash the ingestion loop.

The Tesseract binary must be on PATH (``brew install tesseract`` /
``apt-get install tesseract-ocr``) for OCR to do anything.
"""

from __future__ import annotations

from collections.abc import Collection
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
    Pages that already have text are never touched, and OCR failure leaves ``parsed`` as it was.
    """
    targets = [p.page_num for p in parsed.pages if p.needs_ocr or parsed.image_only]
    if not targets:
        return parsed
    recovered = {p.page_num: p.text for p in ocr_pdf(pdf_path, parsed.ann_id, page_nums=targets).pages if p.text}
    if not recovered:
        log.warning("ocr.pages_without_text", ann_id=parsed.ann_id, pages=targets)
        return parsed
    pages = [
        ParsedPage(page_num=p.page_num, text=recovered[p.page_num]) if p.page_num in recovered else p
        for p in parsed.pages
    ]
    return ParsedPdf(
        ann_id=parsed.ann_id,
        pages=pages,
        total_chars=sum(len(p.text) for p in pages),
        image_only=False,
    )


def ocr_pdf(pdf_path: Path, ann_id: str, page_nums: Collection[int] | None = None) -> ParsedPdf:
    """Render pages of ``pdf_path`` to images and OCR them (all pages unless ``page_nums`` is given).

    Returns a ``ParsedPdf`` with ``image_only=False`` when OCR yields any text.
    On a missing/broken OCR engine (or any other failure) logs a warning and
    returns an empty ``image_only=True`` ``ParsedPdf`` so the pipeline never
    crashes on an unreadable scan.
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

    try:
        document = pdfium.PdfDocument(str(pdf_path))
        try:
            for i, page in enumerate(document, start=1):
                if page_nums is not None and i not in page_nums:
                    continue
                bitmap = page.render(scale=_RENDER_SCALE)
                image = bitmap.to_pil()
                raw = pytesseract.image_to_string(image) or ""
                cleaned = _scrub(raw)
                if cleaned:
                    image_only = False
                pages.append(ParsedPage(page_num=i, text=cleaned))
                total_chars += len(cleaned)
        finally:
            document.close()
    except Exception as exc:  # render failure, missing Tesseract binary, etc.
        log.warning("ocr.failed", ann_id=ann_id, path=str(pdf_path), error=str(exc))
        return _empty(ann_id)

    if image_only:
        log.warning("ocr.no_text", ann_id=ann_id, path=str(pdf_path))
    else:
        log.info("ocr.done", ann_id=ann_id, pages=len(pages), chars=total_chars)

    return ParsedPdf(
        ann_id=ann_id,
        pages=pages,
        total_chars=total_chars,
        image_only=image_only,
    )


def _empty(ann_id: str) -> ParsedPdf:
    """A no-text result that keeps the caller's `image_only` skip path intact."""
    return ParsedPdf(ann_id=ann_id, pages=[], total_chars=0, image_only=True)
