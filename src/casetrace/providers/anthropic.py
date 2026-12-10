"""Anthropic provider backed by the optional ``anthropic`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, RetryableProviderError, as_int
from .retry import env_float, env_int, retry_call


class AnthropicProvider:
    """Call Anthropic Messages."""

    name = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderError("set ANTHROPIC_API_KEY to use the anthropic provider")
        try:
            module = importlib.import_module("anthropic")
        except ImportError as exc:
            raise ProviderError(
                'install anthropic support with: pip install "casetrace[anthropic]"'
            ) from exc

        timeout = env_float(
            "ANTHROPIC_TIMEOUT", env_float("CASETRACE_HTTP_TIMEOUT", 600.0)
        )
        self._client = module.Anthropic(api_key=api_key, timeout=timeout)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        max_tokens = max(
            1,
            self._max_tokens
            or env_int(
                "ANTHROPIC_MAX_TOKENS",
                env_int("CASETRACE_MAX_OUTPUT_TOKENS", 4096),
            ),
        )

        def call() -> Completion:
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=0,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            blocks = getattr(response, "content", None) or []
            text = "".join(
                str(block.text)
                for block in blocks
                if getattr(block, "text", None)
            )
            if not text.strip():
                raise RetryableProviderError("Anthropic returned empty content")
            usage = getattr(response, "usage", None)
            return Completion(
                text=text,
                input_tokens=as_int(getattr(usage, "input_tokens", None)),
                output_tokens=as_int(getattr(usage, "output_tokens", None)),
            )

        return retry_call("anthropic messages", call)


__all__ = ["AnthropicProvider"]
