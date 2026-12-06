"""Provider protocol and shared types for model-backed judges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class ProviderError(RuntimeError):
    """Raised when a real model provider is unavailable or misconfigured."""


@dataclass(frozen=True)
class Completion:
    """A single model completion plus optional token accounting."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(Protocol):
    """Minimal interface every real model provider implements."""

    name: str
    model: str

    def complete(self, *, system: str, user: str) -> Completion:
        """Return one completion for ``user`` under ``system``."""

        ...


def as_int(value: object) -> int | None:
    """Coerce provider usage values to ``int`` defensively."""

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


__all__ = ["Completion", "Provider", "ProviderError", "as_int"]
