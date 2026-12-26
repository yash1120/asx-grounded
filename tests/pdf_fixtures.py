"""Tiny hand-built PDFs for ingestion tests, so no PDF-writing dependency is needed."""

from __future__ import annotations

from pathlib import Path

# ASX's vertical left-margin stamp: large text rotated 90 degrees, spanning about x=5-62 as in live PDFs.
_STAMP = "BT /F1 57 Tf 0 1 -1 0 49 100 Tm (For personal use only) Tj ET"
_SCAN = "q 612 0 0 792 0 0 cm /Im1 Do Q"


def text_page(*lines: str) -> str:
    body = " ".join(f"({line}) Tj T*" for line in lines)
    return f"{_STAMP} BT /F1 11 Tf 14 TL 72 700 Td {body} ET"


def scanned_page() -> str:
    """A full-page image with no text layer except the ASX stamp."""
    return f"{_SCAN} {_STAMP}"


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF whose pages are the given content streams."""
    image = b"\x80"
    kids = " ".join(f"{5 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 "
        b"/Length 1 >>\nstream\n" + image + b"\nendstream",
    ]
    for i, content in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {6 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R >> >> >>".encode()
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())

    out = b"%PDF-1.4\n"
    offsets = []
    for num, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path
