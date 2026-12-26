"""Published list prices, used to turn measured token usage into USD.

Source: https://platform.claude.com/docs/en/about-claude/pricing (checked
2026-12-26). Standard, uncached, first-party API rates: nothing in this project
uses prompt caching or the Batch API.
"""

from __future__ import annotations

# model id -> (input, output) USD per million tokens
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-7": (5.00, 25.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of a call, or None when we have no verified price for ``model``."""
    price = PRICES_USD_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
