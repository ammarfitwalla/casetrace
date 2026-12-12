"""Gemini provider backed by the optional ``google-genai`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, RetryableProviderError, as_int
from .retry import env_float, env_int, retry_call


class GeminiProvider:
    """Call Gemini through ``google-genai``."""

    name = "gemini"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._max_output_tokens = max_output_tokens
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = (
            self._api_key
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )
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

        timeout = env_float(
            "GEMINI_TIMEOUT", env_float("CASETRACE_HTTP_TIMEOUT", 600.0)
        )
        kwargs: dict[str, Any] = {"api_key": api_key}
        try:
            types = importlib.import_module("google.genai.types")
            kwargs["http_options"] = types.HttpOptions(
                timeout=int(timeout * 1000)
            )
        except (ImportError, AttributeError, TypeError):
            # Older or mocked SDK builds may not expose HttpOptions. The
            # provider still works; only the configured timeout is skipped.
            pass
        self._client = genai.Client(**kwargs)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        max_tokens = max(
            1,
            self._max_output_tokens
            or env_int(
                "GEMINI_MAX_OUTPUT_TOKENS",
                env_int("CASETRACE_MAX_OUTPUT_TOKENS", 4096),
            ),
        )

        def call() -> Completion:
            response = client.models.generate_content(
                model=self.model,
                contents=user,
                config={
                    "system_instruction": system,
                    "response_mime_type": "application/json",
                    "temperature": 0,
                    "max_output_tokens": max_tokens,
                },
            )
            text = str(getattr(response, "text", "") or "")
            if not text.strip():
                raise RetryableProviderError("Gemini returned empty content")
            usage = getattr(response, "usage_metadata", None)
            return Completion(
                text=text,
                input_tokens=as_int(getattr(usage, "prompt_token_count", None)),
                output_tokens=as_int(getattr(usage, "candidates_token_count", None)),
            )

        return retry_call("gemini generate_content", call)


__all__ = ["GeminiProvider"]
