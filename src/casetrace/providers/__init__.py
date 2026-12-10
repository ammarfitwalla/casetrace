"""Provider factory.

``stub`` is a deterministic offline judge and returns ``None`` here; the
attributor then uses :func:`casetrace.providers.stub.heuristic_verdict`.
"""

from __future__ import annotations

from .base import Completion, Provider, ProviderError, RetryableProviderError

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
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
    raise ProviderError(
        f"unknown provider {name!r}; choose one of: stub, gemini, openai, nvidia, anthropic"
    )


__all__ = [
    "Completion",
    "DEFAULT_MODELS",
    "Provider",
    "ProviderError",
    "RetryableProviderError",
    "create_provider",
]
