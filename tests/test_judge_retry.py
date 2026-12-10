from __future__ import annotations

import json

import pytest

from casetrace.attributor import (
    PARSE_RETRY_HINT,
    AttributionError,
    StructureFirstAttributor,
    extract_json,
    parse_verdict,
    run_judge,
    run_provider,
)
from casetrace.providers.base import Completion
from casetrace.schemas import Step, Trajectory, VerdictType

VALID = (
    '{"verdict":"FAULT","agent":"planner","step":1,'
    '"error_mode":"bad_plan","evidence":"wrong plan","confidence":0.8}'
)


class SequenceProvider:
    name = "sequence"
    model = "sequence-v1"

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls: list[str] = []

    def complete(self, *, system: str, user: str) -> Completion:
        self.calls.append(user)
        return Completion(
            text=self.texts.pop(0),
            input_tokens=10,
            output_tokens=5,
        )


def test_extract_json_handles_nested_objects_and_braces_in_strings() -> None:
    text = (
        'The answer is: {"verdict":"FAULT","evidence":"saw {x} and }",'
        '"agent":"planner","step":2,"confidence":0.7} trailing prose'
    )

    payload = json.loads(extract_json(text))

    assert payload["evidence"] == "saw {x} and }"
    assert payload["step"] == 2


def test_extract_json_handles_fenced_json_with_trailing_prose() -> None:
    text = 'Here:\n```json\n{"verdict":"NO_FAULT"}\n```\nDone.'

    assert json.loads(extract_json(text))["verdict"] == "NO_FAULT"


def test_run_judge_retries_unparseable_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASETRACE_PARSE_RETRIES", "2")
    provider = SequenceProvider(["not json", VALID])

    call = run_judge(provider, system="system", user="user")

    assert call.verdict.verdict is VerdictType.FAULT
    assert call.llm_calls == 2
    assert call.parse_failures == 1
    assert call.input_tokens == 20
    assert call.output_tokens == 10
    assert provider.calls[1] == "user" + PARSE_RETRY_HINT


def test_run_judge_abstains_after_exhausting_parse_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASETRACE_PARSE_RETRIES", "2")
    provider = SequenceProvider(["bad", "still bad", "bad again"])

    call = run_judge(provider, system="system", user="user")

    assert call.verdict.verdict is VerdictType.ABSTAIN
    assert call.llm_calls == 3
    assert call.parse_failures == 3
    assert "after 3 attempt(s)" in call.verdict.evidence


def test_run_judge_can_raise_after_exhausting_parse_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASETRACE_PARSE_RETRIES", "1")
    provider = SequenceProvider(["bad", "still bad"])

    with pytest.raises(AttributionError, match="could not parse"):
        run_judge(
            provider,
            system="system",
            user="user",
            fallback=False,
        )


def test_structure_first_records_parse_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASETRACE_PARSE_RETRIES", "1")
    provider = SequenceProvider(["bad", VALID])
    trajectory = Trajectory(
        id="parse-retry",
        steps=[Step(index=0, agent="planner"), Step(index=1, agent="executor")],
    )

    result = StructureFirstAttributor(provider).attribute(trajectory)

    assert result.verdict.verdict is VerdictType.FAULT
    assert result.llm_calls == 2
    assert result.parse_failures == 1


def test_run_provider_compatibility_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASETRACE_PARSE_RETRIES", "0")
    provider = SequenceProvider([VALID])

    verdict, latency_ms, input_tokens, output_tokens = run_provider(
        provider,
        system="system",
        user="user",
    )

    assert verdict.verdict is VerdictType.FAULT
    assert latency_ms >= 0
    assert input_tokens == 10
    assert output_tokens == 5


def test_parse_verdict_fallback_is_abstain() -> None:
    verdict = parse_verdict("not json", fallback=True)

    assert verdict.verdict is VerdictType.ABSTAIN
    assert verdict.confidence == 0.0
