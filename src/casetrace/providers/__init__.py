"""Provider factory.

``stub`` is a deterministic offline judge and returns ``None`` here; the
attributor then uses :func:`casetrace.providers.stub.heuristic_verdict`.
"""

from __future__ import annotations

import os

from .base import (
    Completion,
    Provider,
    ProviderError,
    RetryableProviderError,
    RetryExhaustedError,
)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "ollama": "qwen2.5:7b-instruct",
}


def create_provider(name: str, model: str | None = None) -> Provider | None:
    """Return a provider for ``name``, or ``None`` for the offline stub."""

    key = name.strip().lower()
    if key in {"stub", "none", "offline"}:
        return None
    if key == "gemini":
        from .gemini import GeminiProvider

        return GeminiProvider(model=model or DEFAULT_MODELS["gemini"])
    if key == "openai":
        from .openai import OpenAIProvider

        return OpenAIProvider(model=model or DEFAULT_MODELS["openai"])
    if key == "anthropic":
        from .anthropic import AnthropicProvider

        return AnthropicProvider(model=model or DEFAULT_MODELS["anthropic"])
    if key == "nvidia":
        from .nvidia import NvidiaProvider

        return NvidiaProvider(model=model or DEFAULT_MODELS["nvidia"])
    if key == "ollama":
        from .openai import OpenAIProvider

        return OpenAIProvider(
            model=model or DEFAULT_MODELS["ollama"],
            api_key=os.environ.get("OLLAMA_API_KEY", "ollama"),
            base_url=os.environ.get(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            ),
        )
    raise ProviderError(
        f"unknown provider {name!r}; choose one of: stub, gemini, openai, "
        "nvidia, anthropic, ollama"
    )


__all__ = [
    "Completion",
    "DEFAULT_MODELS",
    "Provider",
    "ProviderError",
    "RetryExhaustedError",
    "RetryableProviderError",
    "create_provider",
]
