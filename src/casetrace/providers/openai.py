"""OpenAI provider backed by the optional ``openai`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, as_int


class OpenAIProvider:
    """Call OpenAI chat completions in JSON mode."""

    name = "openai"

    def __init__(self, *, model: str) -> None:
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("set OPENAI_API_KEY to use the openai provider")
        try:
            module = importlib.import_module("openai")
        except ImportError as exc:
            raise ProviderError(
                'install openai support with: pip install "casetrace[openai]"'
            ) from exc
        self._client = module.OpenAI(api_key=api_key)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        message = response.choices[0].message
        text = str(getattr(message, "content", "") or "")
        usage = getattr(response, "usage", None)
        return Completion(
            text=text,
            input_tokens=as_int(getattr(usage, "prompt_tokens", None)),
            output_tokens=as_int(getattr(usage, "completion_tokens", None)),
        )


__all__ = ["OpenAIProvider"]
