"""Baseline judges used for comparison against structure-first attribution."""

from __future__ import annotations

import json
import time

from .attributor import (
    ALL_AT_ONCE_SYSTEM_PROMPT,
    PARSE_RETRY_HINT,
    AttributionResult,
    extract_json,
    parse_retry_count,
    run_judge,
)
from .graph import build_graph, count_tokens, render_context
from .providers.base import Provider
from .providers.stub import heuristic_verdict
from .schemas import Step, Trajectory, Verdict, VerdictType

BINARY_SEARCH_SYSTEM_PROMPT = """\
You are CaseTrace, a root-cause attribution judge for multi-agent AI systems.

You receive a contiguous window of steps from a failed execution trace. Decide
whether the decisive error was introduced inside this window. Consider both
steps visible in the window and evidence that an earlier step already went
wrong.

Respond with a single JSON object and no prose:
{"contains_fault": true|false, "confidence": number between 0 and 1}
"""

STEP_BY_STEP_SYSTEM_PROMPT = """\
You are CaseTrace, a root-cause attribution judge for multi-agent AI systems.

You receive an execution prefix ending at the step currently under review. Decide
whether the decisive error has occurred by this step. If the current step is the
first step that introduced the failure, return FAULT with that step index and the
responsible agent, error mode, evidence, and confidence. If the prefix is still
healthy, return NO_FAULT. If the evidence is insufficient, return ABSTAIN.

Respond with a single JSON object and no prose:
{"verdict": "FAULT|NO_FAULT|ABSTAIN", "agent": string|null, "step": integer|null,
 "error_mode": string|null, "evidence": string, "confidence": number between 0 and 1}
"""


class AllAtOnceJudge:
    """Send the entire unpruned trace to the judge in one call."""

    def __init__(self, provider: Provider | None = None) -> None:
        self.provider = provider

    def attribute(self, trajectory: Trajectory) -> AttributionResult:
        graph = build_graph(trajectory)
        context = render_context(trajectory, max_chars=None)
        tokens = count_tokens(context)

        if self.provider is None:
            return AttributionResult(
                verdict=heuristic_verdict(trajectory),
                graph=graph,
                context=context,
                original_tokens=tokens,
                pruned_tokens=tokens,
            )

        call = run_judge(
            self.provider,
            system=ALL_AT_ONCE_SYSTEM_PROMPT,
            user=context,
        )
        return AttributionResult(
            verdict=call.verdict,
            graph=graph,
            context=context,
            original_tokens=tokens,
            pruned_tokens=tokens,
            llm_calls=call.llm_calls,
            latency_ms=call.latency_ms,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            parse_failures=call.parse_failures,
        )


class BinarySearchJudge:
    """Localize a fault with boolean half-window queries.

    The first call asks for a full verdict so the agent and error mode are
    available. If it reports FAULT, boolean queries narrow the candidate step
    to one index, and the initial agent/error mode are retained. This is the
    protocol's cost-reduced localization baseline, not structure-first.
    """

    def __init__(self, provider: Provider | None = None) -> None:
        self.provider = provider

    def attribute(self, trajectory: Trajectory) -> AttributionResult:
        graph = build_graph(trajectory)
        context = render_context(trajectory, max_chars=None)
        tokens = count_tokens(context)

        if self.provider is None:
            return AttributionResult(
                verdict=heuristic_verdict(trajectory),
                graph=graph,
                context=context,
                original_tokens=tokens,
                pruned_tokens=tokens,
            )

        call = run_judge(
            self.provider,
            system=ALL_AT_ONCE_SYSTEM_PROMPT,
            user=context,
        )
        verdict = call.verdict
        calls = call.llm_calls
        total_latency = call.latency_ms
        total_input = call.input_tokens
        total_output = call.output_tokens
        parse_failures = call.parse_failures

        indices = [step.index for step in trajectory.sorted_steps()]
        if verdict.verdict is VerdictType.FAULT and len(indices) > 1:
            low, high = 0, len(indices) - 1
            search_failed = False
            while low < high:
                middle = (low + high) // 2
                window = indices[low : middle + 1]
                window_context = _render_window(trajectory, window)
                response = _query_window(self.provider, window_context)
                calls += response.llm_calls
                parse_failures += response.parse_failures
                total_latency += response.latency_ms
                total_input += response.input_tokens
                total_output += response.output_tokens
                if response.contains_fault is None:
                    search_failed = True
                    break
                if response.contains_fault:
                    high = middle
                else:
                    low = middle + 1
            if not search_failed:
                verdict = verdict.model_copy(update={"step": indices[low]})

        return AttributionResult(
            verdict=verdict,
            graph=graph,
            context=context,
            original_tokens=tokens,
            pruned_tokens=tokens,
            llm_calls=calls,
            latency_ms=total_latency,
            input_tokens=total_input,
            output_tokens=total_output,
            parse_failures=parse_failures,
        )


class StepByStepJudge:
    """Ask the judge once per step, using a growing execution prefix."""

    def __init__(self, provider: Provider | None = None) -> None:
        self.provider = provider

    def attribute(self, trajectory: Trajectory) -> AttributionResult:
        graph = build_graph(trajectory)
        context = render_context(trajectory, max_chars=None)
        tokens = count_tokens(context)
        steps = trajectory.sorted_steps()

        if self.provider is None:
            return AttributionResult(
                verdict=heuristic_verdict(trajectory),
                graph=graph,
                context=context,
                original_tokens=tokens,
                pruned_tokens=tokens,
            )

        calls = 0
        total_latency = 0
        total_input = 0
        total_output = 0
        parse_failures = 0
        abstained: Verdict | None = None

        for step in steps:
            prefix = _render_prefix(trajectory, step)
            user = (
                f"Step under review: [{step.index}] {step.agent} "
                f"({step.kind.value})\n\n{prefix}"
            )
            call = run_judge(
                self.provider,
                system=STEP_BY_STEP_SYSTEM_PROMPT,
                user=user,
            )
            calls += call.llm_calls
            total_latency += call.latency_ms
            total_input += call.input_tokens
            total_output += call.output_tokens
            parse_failures += call.parse_failures
            if call.verdict.verdict is VerdictType.FAULT:
                return AttributionResult(
                    verdict=call.verdict,
                    graph=graph,
                    context=context,
                    original_tokens=tokens,
                    pruned_tokens=tokens,
                    llm_calls=calls,
                    latency_ms=total_latency,
                    input_tokens=total_input,
                    output_tokens=total_output,
                    parse_failures=parse_failures,
                )
            if call.verdict.verdict is VerdictType.ABSTAIN:
                abstained = call.verdict

        final_verdict = abstained or Verdict(
            verdict=VerdictType.NO_FAULT,
            evidence="step-by-step judge found no fault in the trace",
            confidence=0.0,
        )
        return AttributionResult(
            verdict=final_verdict,
            graph=graph,
            context=context,
            original_tokens=tokens,
            pruned_tokens=tokens,
            llm_calls=calls,
            latency_ms=total_latency,
            input_tokens=total_input,
            output_tokens=total_output,
            parse_failures=parse_failures,
        )


class _WindowResponse:
    """One boolean half-window query plus its accounting."""

    def __init__(
        self,
        contains_fault: bool | None,
        *,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        llm_calls: int,
        parse_failures: int,
    ) -> None:
        self.contains_fault = contains_fault
        self.latency_ms = latency_ms
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.llm_calls = llm_calls
        self.parse_failures = parse_failures


def _query_window(provider: Provider, context: str) -> _WindowResponse:
    retries = parse_retry_count()
    latency_ms = 0
    input_tokens = 0
    output_tokens = 0
    llm_calls = 0
    parse_failures = 0
    current_context = context

    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        completion = provider.complete(
            system=BINARY_SEARCH_SYSTEM_PROMPT,
            user=current_context,
        )
        latency_ms += int((time.perf_counter() - started) * 1000)
        input_tokens += completion.input_tokens or 0
        output_tokens += completion.output_tokens or 0
        llm_calls += 1

        parsed = _parse_contains_fault(completion.text)
        if parsed is not None:
            return _WindowResponse(
                parsed,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                llm_calls=llm_calls,
                parse_failures=parse_failures,
            )

        parse_failures += 1
        if attempt <= retries:
            current_context = (
                context
                + PARSE_RETRY_HINT
                + " The object must contain contains_fault true or false."
            )

    return _WindowResponse(
        None,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        llm_calls=llm_calls,
        parse_failures=parse_failures,
    )


def _parse_contains_fault(text: str) -> bool | None:
    candidate = extract_json(text)
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    for key in ("contains_fault", "fault_in_window", "has_fault", "answer"):
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1", "fault", "contains"}:
                return True
            if normalized in {"false", "no", "0", "none", "no_fault"}:
                return False
    return None


def _render_window(trajectory: Trajectory, indices: list[int]) -> str:
    wanted = set(indices)
    steps = [
        step for step in trajectory.sorted_steps() if step.index in wanted
    ]
    window = trajectory.model_copy(
        update={"steps": steps, "final_output": None}
    )
    return render_context(window, max_chars=None)


def _render_prefix(trajectory: Trajectory, current: Step) -> str:
    steps = [
        step
        for step in trajectory.sorted_steps()
        if step.index <= current.index
    ]
    prefix = trajectory.model_copy(
        update={"steps": steps, "final_output": None}
    )
    return render_context(prefix, max_chars=None)


__all__ = [
    "BINARY_SEARCH_SYSTEM_PROMPT",
    "STEP_BY_STEP_SYSTEM_PROMPT",
    "AllAtOnceJudge",
    "BinarySearchJudge",
    "StepByStepJudge",
]
