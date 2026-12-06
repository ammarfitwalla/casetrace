"""Anthropic provider backed by the optional ``anthropic`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, as_int


class AnthropicProvider:
    """Call Anthropic Messages."""

    name = "anthropic"

    def __init__(self, *, model: str) -> None:
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderError("set ANTHROPIC_API_KEY to use the anthropic provider")
        try:
            module = importlib.import_module("anthropic")
        except ImportError as exc:
            raise ProviderError(
                'install anthropic support with: pip install "casetrace[anthropic]"'
            ) from exc
        self._client = module.Anthropic(api_key=api_key)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        blocks = getattr(response, "content", None) or []
        text = "".join(str(getattr(block, "text", "")) for block in blocks)
        usage = getattr(response, "usage", None)
        return Completion(
            text=text,
            input_tokens=as_int(getattr(usage, "input_tokens", None)),
            output_tokens=as_int(getattr(usage, "output_tokens", None)),
        )


__all__ = ["AnthropicProvider"]
