"""Structure-first attribution: prune the graph, then ask a judge."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from pydantic import ValidationError

from .graph import DependencyGraph, build_graph, prune_trajectory, render_context
from .providers.base import Provider
from .providers.retry import env_int
from .providers.stub import heuristic_verdict
from .schemas import Trajectory, Verdict, VerdictType


class AttributionError(RuntimeError):
    """Raised when a judge response cannot be turned into a verdict."""


STRUCTURE_SYSTEM_PROMPT = """\
You are CaseTrace, a root-cause attribution judge for multi-agent AI systems.

You receive an index-preserving view of a multi-agent execution trace. Each step starts with
[index] and names the agent and step kind. Agent handoffs and tool-output dependencies are
preserved.

Decide whether the run contains a fault. If it does, identify:
- the agent that initiated the failure,
- the exact step index where the decisive error occurred (do not blame a later step that
  only propagated an earlier mistake),
- a short snake_case error mode,
- and a one-sentence evidence string quoting the discriminating detail.

If the run is healthy, return NO_FAULT. If the evidence is insufficient, return ABSTAIN.

Respond with a single JSON object and no prose:
{"verdict": "FAULT|NO_FAULT|ABSTAIN", "agent": string|null, "step": integer|null,
 "error_mode": string|null, "evidence": string, "confidence": number between 0 and 1}
"""

STRUCTURE_SYSTEM_PROMPT_TRUNCATED = STRUCTURE_SYSTEM_PROMPT.replace(
    "Agent handoffs and tool-output dependencies are\npreserved.",
    (
        "Agent handoffs and tool-output dependencies are\npreserved; "
        "some unreferenced tool payloads may be shortened."
    ),
)

ALL_AT_ONCE_SYSTEM_PROMPT = """\
You are CaseTrace, a root-cause attribution judge for multi-agent AI systems.

You receive the full, unpruned execution trace. Each step starts with [index] and names the
agent and step kind. Decide whether the run contains a fault and, if so, the initiating
agent, the exact decisive step index, a short snake_case error mode, and one sentence of
evidence. Do not blame a later step that only propagated an earlier error.

If the run is healthy, return NO_FAULT. If the evidence is insufficient, return ABSTAIN.

Respond with a single JSON object and no prose:
{"verdict": "FAULT|NO_FAULT|ABSTAIN", "agent": string|null, "step": integer|null,
 "error_mode": string|null, "evidence": string, "confidence": number between 0 and 1}
"""

_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

PARSE_RETRY_HINT = (
    "\n\nYour previous response could not be parsed as JSON. "
    "Return exactly one JSON object and no prose."
)


@dataclass(frozen=True)
class JudgeCall:
    """One judge interaction, including corrective parse retries."""

    verdict: Verdict
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    parse_failures: int = 0


@dataclass(frozen=True)
class AttributionResult:
    """A verdict plus the deterministic accounting the CLI and logs need."""

    verdict: Verdict
    graph: DependencyGraph
    context: str
    original_tokens: int
    pruned_tokens: int
    llm_calls: int = 0
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    parse_failures: int = 0
    max_chars: int | None = None
    truncated_steps: tuple[int, ...] = ()
    pruning_warnings: tuple[str, ...] = ()

    @property
    def saved_tokens(self) -> int:
        """Tokens removed by pruning (never negative)."""

        return max(0, self.original_tokens - self.pruned_tokens)

    @property
    def reduction_pct(self) -> float:
        """Percentage of tokens removed, or ``0.0`` for an empty trace."""

        if self.original_tokens == 0:
            return 0.0
        return 100.0 * self.saved_tokens / self.original_tokens


def _decode_object(text: str) -> str | None:
    """Return the first complete JSON object in ``text``, if one exists."""

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        return text

    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return text[index : index + end]
    return None


def extract_json(text: str) -> str:
    """Pull the first complete JSON object out of a model response.

    Models wrap JSON in prose, markdown fences, or both. This function tries the
    whole response, each fenced block, and then a balanced-object scan so nested
    objects and braces inside strings are preserved.
    """

    stripped = text.strip()
    if not stripped:
        return stripped

    for fenced in _FENCED_JSON.finditer(text):
        candidate = _decode_object(fenced.group(1).strip())
        if candidate is not None:
            return candidate

    candidate = _decode_object(stripped)
    if candidate is not None:
        return candidate
    return stripped


def parse_verdict(text: str, *, fallback: bool = False) -> Verdict:
    """Parse and validate a judge response.

    With ``fallback=True`` an unparseable response becomes an ``ABSTAIN``
    verdict instead of raising, which keeps batch runs from crashing.
    """

    candidate = extract_json(text)
    try:
        payload = json.loads(candidate)
        return Verdict.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        if fallback:
            return Verdict(
                verdict=VerdictType.ABSTAIN,
                evidence=f"could not parse judge output: {exc}",
                confidence=0.0,
            )
        raise AttributionError(f"could not parse judge output: {exc}") from exc


def parse_retry_count() -> int:
    """Return the configured number of corrective JSON parse retries."""

    return max(0, env_int("CASETRACE_PARSE_RETRIES", 2))


def run_judge(
    provider: Provider,
    *,
    system: str,
    user: str,
    fallback: bool = True,
) -> JudgeCall:
    """Call a judge with corrective retries for unparseable responses.

    Every attempt is counted. The returned latency and token totals include all
    attempts, which keeps cost accounting honest when a model emits prose before
    valid JSON.
    """

    retries = parse_retry_count()
    latency_ms = 0
    input_tokens = 0
    output_tokens = 0
    llm_calls = 0
    parse_failures = 0
    current_user = user

    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        completion = provider.complete(system=system, user=current_user)
        latency_ms += int((time.perf_counter() - started) * 1000)
        input_tokens += completion.input_tokens or 0
        output_tokens += completion.output_tokens or 0
        llm_calls += 1

        try:
            verdict = parse_verdict(completion.text, fallback=False)
        except AttributionError as exc:
            parse_failures += 1
            if attempt <= retries:
                current_user = user + PARSE_RETRY_HINT
                continue
            if fallback:
                return JudgeCall(
                    verdict=Verdict(
                        verdict=VerdictType.ABSTAIN,
                        evidence=(
                            "could not parse judge output after "
                            f"{attempt} attempt(s): {exc}"
                        ),
                        confidence=0.0,
                    ),
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    llm_calls=llm_calls,
                    parse_failures=parse_failures,
                )
            raise

        return JudgeCall(
            verdict=verdict,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            llm_calls=llm_calls,
            parse_failures=parse_failures,
        )

    raise AssertionError("judge retry loop did not return")


def run_provider(
    provider: Provider,
    *,
    system: str,
    user: str,
    fallback: bool = True,
) -> tuple[Verdict, int, int, int]:
    """Backward-compatible wrapper around :func:`run_judge`.

    Returns ``(verdict, latency_ms, input_tokens, output_tokens)``.
    """

    call = run_judge(provider, system=system, user=user, fallback=fallback)
    return call.verdict, call.latency_ms, call.input_tokens, call.output_tokens


class StructureFirstAttributor:
    """Build the causal graph, then judge a lossless or explicitly pruned trace."""

    def __init__(
        self,
        provider: Provider | None = None,
        *,
        max_chars: int | None = None,
    ) -> None:
        self.provider = provider
        self.max_chars = max_chars

    def attribute(self, trajectory: Trajectory) -> AttributionResult:
        graph = build_graph(trajectory)
        pruned = prune_trajectory(trajectory, max_chars=self.max_chars)
        context = render_context(pruned.trajectory, max_chars=None)

        if self.provider is None:
            return AttributionResult(
                verdict=heuristic_verdict(trajectory),
                graph=graph,
                context=context,
                original_tokens=pruned.original_tokens,
                pruned_tokens=pruned.pruned_tokens,
                max_chars=self.max_chars,
                truncated_steps=pruned.truncated_steps,
                pruning_warnings=pruned.warnings,
            )

        system = (
            STRUCTURE_SYSTEM_PROMPT_TRUNCATED
            if pruned.truncated_steps
            else STRUCTURE_SYSTEM_PROMPT
        )
        call = run_judge(
            self.provider,
            system=system,
            user=context,
        )
        return AttributionResult(
            verdict=call.verdict,
            graph=graph,
            context=context,
            original_tokens=pruned.original_tokens,
            pruned_tokens=pruned.pruned_tokens,
            llm_calls=call.llm_calls,
            latency_ms=call.latency_ms,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            parse_failures=call.parse_failures,
            max_chars=self.max_chars,
            truncated_steps=pruned.truncated_steps,
            pruning_warnings=pruned.warnings,
        )


__all__ = [
    "ALL_AT_ONCE_SYSTEM_PROMPT",
    "PARSE_RETRY_HINT",
    "STRUCTURE_SYSTEM_PROMPT",
    "STRUCTURE_SYSTEM_PROMPT_TRUNCATED",
    "AttributionError",
    "AttributionResult",
    "JudgeCall",
    "StructureFirstAttributor",
    "extract_json",
    "parse_retry_count",
    "parse_verdict",
    "run_judge",
    "run_provider",
]
