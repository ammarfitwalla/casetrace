"""OpenAI provider backed by the optional ``openai`` SDK.

The SDK is imported lazily so ``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, RetryableProviderError, as_int
from .retry import env_float, env_int, retry_call


class OpenAIProvider:
    """Call OpenAI chat completions in JSON mode."""

    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._max_tokens = max_tokens
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key and self._base_url:
            api_key = "local"
        if not api_key:
            raise ProviderError(
                "set OPENAI_API_KEY (or OPENAI_BASE_URL for a local server) "
                "to use the openai provider"
            )
        try:
            module = importlib.import_module("openai")
        except ImportError as exc:
            raise ProviderError(
                'install openai support with: pip install "casetrace[openai]"'
            ) from exc

        timeout = env_float(
            "OPENAI_TIMEOUT", env_float("CASETRACE_HTTP_TIMEOUT", 600.0)
        )
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        self._client = module.OpenAI(**kwargs)
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        max_tokens = max(
            1,
            self._max_tokens
            or env_int(
                "OPENAI_MAX_TOKENS",
                env_int("CASETRACE_MAX_OUTPUT_TOKENS", 4096),
            ),
        )

        def call() -> Completion:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=max_tokens,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise RetryableProviderError("OpenAI returned no choices")
            message = choices[0].message
            text = str(getattr(message, "content", "") or "")
            if not text.strip():
                raise RetryableProviderError("OpenAI returned empty content")
            usage = getattr(response, "usage", None)
            return Completion(
                text=text,
                input_tokens=as_int(getattr(usage, "prompt_tokens", None)),
                output_tokens=as_int(getattr(usage, "completion_tokens", None)),
            )

        return retry_call("openai chat completion", call)


__all__ = ["OpenAIProvider"]
