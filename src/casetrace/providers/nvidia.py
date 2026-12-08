"""NVIDIA NIM provider backed by the OpenAI-compatible API.

Uses ``https://integrate.api.nvidia.com/v1``. The SDK is imported lazily so
``import casetrace`` never requires it.
"""

from __future__ import annotations

import importlib
import os
import time
from typing import Any

from .base import Completion, ProviderError, as_int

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
        timeout = float(os.environ.get("NVIDIA_TIMEOUT", "600"))
        self._client = module.OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            timeout=timeout,
        )
        return self._client

    def complete(self, *, system: str, user: str) -> Completion:
        client = self._get_client()
        max_tokens = self._max_tokens or int(
            os.environ.get("NVIDIA_MAX_TOKENS", "8192")
        )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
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
                if not response.choices:
                    raise ProviderError("NVIDIA NIM returned no choices")
                message = response.choices[0].message
                text = str(getattr(message, "content", "") or "")
                usage = getattr(response, "usage", None)
                return Completion(
                    text=text,
                    input_tokens=as_int(getattr(usage, "prompt_tokens", None)),
                    output_tokens=as_int(getattr(usage, "completion_tokens", None)),
                )
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001 - provider SDK errors vary
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise ProviderError(f"NVIDIA NIM request failed after retries: {last_error}")


__all__ = ["NvidiaProvider"]
