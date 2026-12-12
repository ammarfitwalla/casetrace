from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from casetrace.providers import create_provider
from casetrace.providers.anthropic import AnthropicProvider
from casetrace.providers.base import ProviderError, RetryableProviderError, RetryExhaustedError
from casetrace.providers.gemini import GeminiProvider
from casetrace.providers.nvidia import NvidiaProvider
from casetrace.providers.openai import OpenAIProvider
from casetrace.providers.retry import RetryPolicy, retry_call


class FakeHttpError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}


class FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeOpenAIModule(ModuleType):
    def __init__(self, responses: list[object]) -> None:
        super().__init__("openai")
        self.completions = FakeCompletions(responses)
        self.client_kwargs: dict[str, object] = {}

    def OpenAI(self, **kwargs: object) -> object:
        self.client_kwargs = dict(kwargs)
        return SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions)
        )


def _openai_response(
    text: str = '{"verdict":"NO_FAULT"}',
    *,
    prompt_tokens: int = 12,
    completion_tokens: int = 7,
) -> object:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=text)),
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def _set_retry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASETRACE_MAX_RETRIES", "3")
    monkeypatch.setenv("CASETRACE_RETRY_BASE_DELAY", "0")
    monkeypatch.setenv("CASETRACE_RETRY_MAX_DELAY", "1")
    monkeypatch.setenv("CASETRACE_RETRY_JITTER", "0")


def test_openai_provider_returns_completion_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule([_openai_response()])
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    completion = OpenAIProvider(model="gpt-4o-mini").complete(
        system="system",
        user="user",
    )

    assert completion.text == '{"verdict":"NO_FAULT"}'
    assert completion.input_tokens == 12
    assert completion.output_tokens == 7
    assert module.client_kwargs["api_key"] == "test-key"
    assert module.client_kwargs["timeout"] == 600.0
    assert module.completions.calls[0]["response_format"] == {
        "type": "json_object"
    }


def test_openai_provider_retries_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule(
        [
            FakeHttpError("rate limited", status_code=429),
            _openai_response(),
        ]
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    completion = OpenAIProvider(model="gpt-4o-mini").complete(
        system="system",
        user="user",
    )

    assert completion.input_tokens == 12
    assert len(module.completions.calls) == 2


def test_openai_provider_does_not_retry_bad_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule(
        [FakeHttpError("bad request", status_code=400)]
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    with pytest.raises(ProviderError, match="status 400"):
        OpenAIProvider(model="gpt-4o-mini").complete(
            system="system",
            user="user",
        )
    assert len(module.completions.calls) == 1


def test_provider_error_redacts_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule(
        [RuntimeError("authentication failed for sk-secret123456789")]
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    with pytest.raises(ProviderError) as exc_info:
        OpenAIProvider(model="gpt-4o-mini").complete(
            system="system",
            user="user",
        )
    assert "sk-secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_openai_provider_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAIProvider(model="gpt-4o-mini").complete(
            system="system",
            user="user",
        )


def test_provider_reports_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ProviderError, match="pip install"):
        OpenAIProvider(model="gpt-4o-mini").complete(
            system="system",
            user="user",
        )


def test_provider_retries_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule(
        [
            SimpleNamespace(choices=[], usage=SimpleNamespace()),
            _openai_response(),
        ]
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    completion = OpenAIProvider(model="gpt-4o-mini").complete(
        system="system",
        user="user",
    )

    assert completion.input_tokens == 12
    assert len(module.completions.calls) == 2


def test_provider_rejects_empty_choices_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule(
        [
            SimpleNamespace(choices=[], usage=SimpleNamespace()),
            SimpleNamespace(choices=[], usage=SimpleNamespace()),
            SimpleNamespace(choices=[], usage=SimpleNamespace()),
        ]
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _set_retry_env(monkeypatch)

    with pytest.raises(ProviderError, match="no choices"):
        OpenAIProvider(model="gpt-4o-mini").complete(
            system="system",
            user="user",
        )
    assert len(module.completions.calls) == 3


def test_nvidia_provider_uses_openai_compatible_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule([_openai_response()])
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    _set_retry_env(monkeypatch)

    completion = NvidiaProvider(
        model="nvidia/nemotron-test"
    ).complete(system="system", user="user")

    assert completion.text.startswith("{")
    assert completion.input_tokens == 12
    assert completion.output_tokens == 7
    assert module.client_kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert module.client_kwargs["api_key"] == "nvapi-test"
    assert module.completions.calls[0]["temperature"] == 0.1


class FakeGeminiModels:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        return self.response


class FakeGeminiClient:
    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs = dict(kwargs)
        self.models = FakeGeminiModels(
            SimpleNamespace(
                text='{"verdict":"NO_FAULT"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=9,
                    candidates_token_count=4,
                ),
            )
        )


class FakeGeminiModule(ModuleType):
    def __init__(self) -> None:
        super().__init__("google.genai")
        self.client = FakeGeminiClient()

    def Client(self, **kwargs: object) -> object:  # noqa: N802
        self.client.init_kwargs.update(kwargs)
        return self.client


def test_gemini_provider_returns_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    google = ModuleType("google")
    genai = FakeGeminiModule()
    google.genai = genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _set_retry_env(monkeypatch)

    completion = GeminiProvider(model="gemini-2.5-flash").complete(
        system="system",
        user="user",
    )

    assert completion.input_tokens == 9
    assert completion.output_tokens == 4
    assert genai.client.init_kwargs["api_key"] == "google-key"
    assert genai.client.models.calls[0]["config"]["max_output_tokens"] == 4096


class FakeAnthropicModule(ModuleType):
    def __init__(self) -> None:
        super().__init__("anthropic")
        self.client_kwargs: dict[str, object] = {}

    def Anthropic(self, **kwargs: object) -> object:
        self.client_kwargs = dict(kwargs)
        response = SimpleNamespace(
            content=[SimpleNamespace(text='{"verdict":"NO_FAULT"}')],
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        return SimpleNamespace(
            messages=SimpleNamespace(create=lambda **_: response)
        )


def test_anthropic_provider_returns_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeAnthropicModule()
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    _set_retry_env(monkeypatch)

    completion = AnthropicProvider(model="claude-3-5-haiku-latest").complete(
        system="system",
        user="user",
    )

    assert completion.input_tokens == 8
    assert completion.output_tokens == 3
    assert module.client_kwargs["api_key"] == "anthropic-key"
    assert module.client_kwargs["timeout"] == 600.0


def test_retry_call_honors_retry_after() -> None:
    calls = 0

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise FakeHttpError(
                "rate limited",
                status_code=429,
                headers={"retry-after": "7"},
            )
        return "ok"

    sleeps: list[float] = []
    result = retry_call(
        "test",
        flaky,
        policy=RetryPolicy(
            attempts=2,
            base_delay=0,
            max_delay=30,
            jitter=0,
        ),
        sleep=sleeps.append,
    )

    assert result == "ok"
    assert sleeps == [7.0]


def test_retry_call_does_not_wrap_provider_error() -> None:
    def fail() -> str:
        raise ProviderError("already wrapped")

    with pytest.raises(ProviderError, match="already wrapped"):
        retry_call("test", fail, policy=RetryPolicy(attempts=2))


def test_retry_call_retries_timeout_error() -> None:
    calls = 0

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("request timed out")
        return "ok"

    result = retry_call(
        "test",
        flaky,
        policy=RetryPolicy(attempts=2, base_delay=0, max_delay=0, jitter=0),
        sleep=lambda _: None,
    )

    assert result == "ok"
    assert calls == 2


def test_retry_call_marks_exhausted_retryable_error() -> None:
    def fail() -> str:
        raise RetryableProviderError("empty content")

    with pytest.raises(RetryExhaustedError, match="failed after 2 attempt"):
        retry_call(
            "test",
            fail,
            policy=RetryPolicy(attempts=2, base_delay=0, max_delay=0, jitter=0),
            sleep=lambda _: None,
        )


def test_ollama_provider_uses_local_openai_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule([_openai_response()])
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    _set_retry_env(monkeypatch)

    provider = create_provider("ollama", model="qwen2.5:7b-instruct")
    assert provider is not None
    completion = provider.complete(system="system", user="user")

    assert completion.input_tokens == 12
    assert module.client_kwargs["base_url"] == "http://127.0.0.1:11434/v1"
    assert module.client_kwargs["api_key"] == "ollama"


def test_openai_provider_allows_local_base_url_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = FakeOpenAIModule([_openai_response()])
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    _set_retry_env(monkeypatch)

    completion = OpenAIProvider(model="local-model").complete(
        system="system",
        user="user",
    )

    assert completion.input_tokens == 12
    assert module.client_kwargs["base_url"] == "http://127.0.0.1:8000/v1"
    assert module.client_kwargs["api_key"] == "local"
