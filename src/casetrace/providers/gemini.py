"""Gemini provider backed by the optional ``google-genai`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, as_int


class GeminiProvider:
    """Call Gemini through ``google-genai``."""

    name = "gemini"

    def __init__(self, *, model: str) -> None:
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ProviderError(
                "set GOOGLE_API_KEY (or GEMINI_API_KEY) to use the gemini provider"
            )
        try:
            genai = importlib.import_module("google.genai")
        except ImportError as exc:
            raise ProviderError(
                'install gemini support with: pip install "casetrace[gemini]"'
            ) from exc
        self._client = genai.Client(api_key=api_key)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=user,
            config={
                "system_instruction": system,
                "response_mime_type": "application/json",
                "temperature": 0,
            },
        )
        text = str(getattr(response, "text", "") or "")
        usage = getattr(response, "usage_metadata", None)
        return Completion(
            text=text,
            input_tokens=as_int(getattr(usage, "prompt_token_count", None)),
            output_tokens=as_int(getattr(usage, "candidates_token_count", None)),
        )


__all__ = ["GeminiProvider"]
