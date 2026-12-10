from pathlib import Path

from casetrace import attribute, load_trajectory
from casetrace.baselines import BinarySearchJudge, StepByStepJudge
from casetrace.providers.base import Completion
from casetrace.schemas import Step, Trajectory, VerdictType

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FAULT = EXAMPLES / "sample_fault_trace.jsonl"


class ScriptedProvider:
    name = "scripted"
    model = "scripted-v1"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> Completion:
        self.calls.append((system, user))
        return Completion(
            text=self.responses.pop(0),
            input_tokens=10,
            output_tokens=5,
        )


def _trajectory(count: int = 8) -> Trajectory:
    steps = [
        Step(index=index, agent="planner" if index % 2 == 0 else "executor")
        for index in range(count)
    ]
    return Trajectory(id="scripted", steps=steps)


def _verdict(
    value: str,
    *,
    agent: str | None = None,
    step: int | None = None,
    error_mode: str | None = None,
) -> str:
    return (
        '{"verdict":"'
        + value
        + '","agent":'
        + (f'"{agent}"' if agent is not None else "null")
        + ',"step":'
        + (str(step) if step is not None else "null")
        + ',"error_mode":'
        + (f'"{error_mode}"' if error_mode is not None else "null")
        + ',"evidence":"scripted","confidence":0.9}'
    )


def _half(contains_fault: bool) -> str:
    return (
        '{"contains_fault":'
        + ("true" if contains_fault else "false")
        + ',"confidence":0.8}'
    )


def test_binary_search_refines_step_and_accounts_for_calls() -> None:
    provider = ScriptedProvider(
        [
            _verdict("FAULT", agent="planner", step=5, error_mode="bad_plan"),
            _half(False),
            _half(True),
            _half(False),
        ]
    )

    result = BinarySearchJudge(provider).attribute(_trajectory())

    assert result.verdict.verdict is VerdictType.FAULT
    assert result.verdict.step == 5
    assert result.verdict.agent == "planner"
    assert result.verdict.error_mode == "bad_plan"
    assert result.llm_calls == 4
    assert result.input_tokens == 40
    assert result.output_tokens == 20
    assert len(provider.calls) == 4


def test_binary_search_stops_after_clean_verdict() -> None:
    provider = ScriptedProvider([_verdict("NO_FAULT")])

    result = BinarySearchJudge(provider).attribute(_trajectory())

    assert result.verdict.verdict is VerdictType.NO_FAULT
    assert result.llm_calls == 1
    assert len(provider.calls) == 1


def test_binary_search_retries_bad_half_query_and_keeps_initial_step() -> None:
    provider = ScriptedProvider(
        [
            _verdict("FAULT", agent="planner", step=3, error_mode="bad_plan"),
            "not json",
            "still not json",
            "not json either",
        ]
    )

    result = BinarySearchJudge(provider).attribute(_trajectory())

    assert result.verdict.step == 3
    assert result.llm_calls == 4
    assert result.parse_failures == 3


def test_step_by_step_returns_first_fault_and_uses_prefixes() -> None:
    provider = ScriptedProvider(
        [
            _verdict("NO_FAULT"),
            _verdict("NO_FAULT"),
            _verdict("FAULT", agent="executor", step=2, error_mode="bad_tool"),
        ]
    )

    result = StepByStepJudge(provider).attribute(_trajectory())

    assert result.verdict.verdict is VerdictType.FAULT
    assert result.verdict.step == 2
    assert result.verdict.agent == "executor"
    assert result.llm_calls == 3
    assert result.input_tokens == 30
    assert result.output_tokens == 15
    assert "[0] planner" in provider.calls[0][1]
    assert "[1] executor" not in provider.calls[0][1]
    assert "[1] executor" in provider.calls[1][1]
    assert "[2] planner" in provider.calls[2][1]
    assert "[3] executor" not in provider.calls[2][1]


def test_step_by_step_returns_no_fault_after_full_scan() -> None:
    provider = ScriptedProvider(
        [_verdict("NO_FAULT"), _verdict("NO_FAULT"), _verdict("NO_FAULT")]
    )

    result = StepByStepJudge(provider).attribute(_trajectory(3))

    assert result.verdict.verdict is VerdictType.NO_FAULT
    assert result.llm_calls == 3


def test_step_by_step_returns_last_abstention() -> None:
    provider = ScriptedProvider(
        [_verdict("ABSTAIN"), _verdict("ABSTAIN")]
    )

    result = StepByStepJudge(provider).attribute(_trajectory(2))

    assert result.verdict.verdict is VerdictType.ABSTAIN
    assert result.llm_calls == 2


def test_new_configs_are_available_offline() -> None:
    for config in ("binary_search", "step_by_step"):
        attribution = attribute(load_trajectory(FAULT), config=config)
        assert attribution.verdict.verdict is VerdictType.FAULT
        assert attribution.result.llm_calls == 0
        assert attribution.model == "stub"
