"""Optional model-price estimates for run-log cost accounting.

Prices change. The built-in table is a small, date-stamped list-price snapshot
for the models CaseTrace currently ships. Override it with
``CASETRACE_PRICING_FILE`` when your provider contract differs:

```json
{
  "my-model": {
    "input_per_mtok": 1.0,
    "output_per_mtok": 2.0,
    "as_of": "2026-12-10",
    "source": "internal contract",
    "basis": "configured"
  }
}
```

Unknown models deliberately produce ``cost_basis="unknown"`` instead of a fake
zero-dollar result.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

_AS_OF = "2026-12-10"


@dataclass(frozen=True)
class TokenPrice:
    """USD list price per million input/output tokens."""

    input_per_mtok: float
    output_per_mtok: float
    as_of: str
    source: str
    basis: str = "list_price"


@dataclass(frozen=True)
class CostEstimate:
    """Estimated USD cost plus why the number is known or unknown."""

    usd: float
    basis: str


DEFAULT_PRICES: dict[str, TokenPrice] = {
    "gpt-4o": TokenPrice(
        2.50,
        10.00,
        _AS_OF,
        "OpenAI API pricing",
    ),
    "gpt-4o-mini": TokenPrice(
        0.15,
        0.60,
        _AS_OF,
        "OpenAI API pricing",
    ),
    "gemini-2.5-flash": TokenPrice(
        0.30,
        2.50,
        _AS_OF,
        "Google Gemini API pricing",
    ),
    "claude-3-5-haiku-latest": TokenPrice(
        0.80,
        4.00,
        _AS_OF,
        "Anthropic API pricing",
    ),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": TokenPrice(
        0.0,
        0.0,
        _AS_OF,
        "NVIDIA NIM free tier (account-specific)",
        basis="free_tier",
    ),
}


def _load_pricing_file(path: str | Path) -> dict[str, TokenPrice]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("pricing file must contain a JSON object")

    prices: dict[str, TokenPrice] = {}
    for model, raw in payload.items():
        if not isinstance(model, str) or not isinstance(raw, dict):
            raise ValueError("pricing entries must map model IDs to objects")
        prices[model] = TokenPrice(
            input_per_mtok=float(raw["input_per_mtok"]),
            output_per_mtok=float(raw["output_per_mtok"]),
            as_of=str(raw.get("as_of", "configured")),
            source=str(raw.get("source", os.fspath(path))),
            basis=str(raw.get("basis", "configured")),
        )
    return prices


def _resolved_prices(
    override: Mapping[str, TokenPrice] | None = None,
) -> dict[str, TokenPrice]:
    prices = dict(DEFAULT_PRICES)
    path = os.environ.get("CASETRACE_PRICING_FILE")
    if path:
        try:
            prices.update(_load_pricing_file(path))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _LOGGER.warning(
                "could not read CASETRACE_PRICING_FILE=%s: %s", path, exc
            )
    if override:
        prices.update(override)
    return prices


def price_for(
    model: str,
    *,
    pricing: Mapping[str, TokenPrice] | None = None,
) -> TokenPrice | None:
    """Return the exact or longest-prefix price for ``model``."""

    prices = _resolved_prices(pricing)
    if model in prices:
        return prices[model]
    for candidate in sorted(prices, key=len, reverse=True):
        if model.startswith(candidate):
            return prices[candidate]
    return None


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    pricing: Mapping[str, TokenPrice] | None = None,
) -> CostEstimate:
    """Estimate one run's USD cost, preserving an explicit unknown state."""

    if model == "stub":
        return CostEstimate(0.0, "not_applicable")

    price = price_for(model, pricing=pricing)
    if price is None:
        return CostEstimate(0.0, "unknown")

    usd = (
        max(0, input_tokens) * price.input_per_mtok
        + max(0, output_tokens) * price.output_per_mtok
    ) / 1_000_000
    return CostEstimate(usd, price.basis)


__all__ = [
    "DEFAULT_PRICES",
    "CostEstimate",
    "TokenPrice",
    "estimate_cost_usd",
    "price_for",
]
