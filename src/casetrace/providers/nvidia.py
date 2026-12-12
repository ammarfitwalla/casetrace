"""NVIDIA NIM provider backed by the OpenAI-compatible API.

Uses ``https://integrate.api.nvidia.com/v1``. The SDK is imported lazily so
``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from .base import Completion, ProviderError, RetryableProviderError, as_int
from .retry import env_float, env_int, retry_call

_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"


class NvidiaProvider:
    """Call NVIDIA NIM chat completions via the OpenAI-compatible endpoint."""

    name = "nvidia"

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
        self._base_url = base_url or _DEFAULT_BASE_URL
        self._max_tokens = max_tokens
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._api_key or os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise ProviderError("set NVIDIA_API_KEY to use the nvidia provider")
        try:
            module = importlib.import_module("openai")
        except ImportError as exc:
            raise ProviderError(
                'install NVIDIA support with: pip install "casetrace[nvidia]" '
                "(or the openai SDK)"
            ) from exc

        timeout = env_float(
            "NVIDIA_TIMEOUT", env_float("CASETRACE_HTTP_TIMEOUT", 600.0)
        )
        self._client = module.OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            timeout=timeout,
        )
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        max_tokens = max(
            1,
            self._max_tokens
            or env_int(
                "NVIDIA_MAX_TOKENS",
                env_int("CASETRACE_MAX_OUTPUT_TOKENS", 8192),
            ),
        )

        def call() -> Completion:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,
                max_tokens=max_tokens,
                top_p=0.95,
                stream=False,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise RetryableProviderError("NVIDIA NIM returned no choices")
            message = choices[0].message
            text = str(getattr(message, "content", "") or "")
            if not text.strip():
                raise RetryableProviderError("NVIDIA NIM returned empty content")
            usage = getattr(response, "usage", None)
            return Completion(
                text=text,
                input_tokens=as_int(getattr(usage, "prompt_tokens", None)),
                output_tokens=as_int(getattr(usage, "completion_tokens", None)),
            )

        return retry_call("nvidia NIM chat completion", call)


__all__ = ["NvidiaProvider"]
