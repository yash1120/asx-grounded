"""Named company universes for ingestion.

``companies.csv`` holds the S&P/ASX 50 constituents as of :data:`ASX50_AS_OF`. Source: the daily
holdings file of the State Street SPDR S&P/ASX 50 ETF (SFY), cross-checked against S&P Dow Jones
Indices' December 2026 rebalance notice (effective 2026-12-21: GMD added, NXT removed). The index is
rebalanced quarterly, so refresh the file and the date together.
"""

from __future__ import annotations

import csv
from importlib.resources import files

ASX50_AS_OF = "2026-12-24"


def load_asx50() -> dict[str, str]:
    """Return ``{asx_code: company_name}`` for the bundled S&P/ASX 50 list."""
    text = files("asx_grounded.ingestion").joinpath("companies.csv").read_text(encoding="utf-8")
    return {row["code"]: row["name"] for row in csv.DictReader(text.splitlines())}
