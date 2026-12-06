"""Baseline judges used for comparison against structure-first attribution."""

from __future__ import annotations

from .attributor import (
    ALL_AT_ONCE_SYSTEM_PROMPT,
    AttributionResult,
    run_provider,
)
from .graph import build_graph, count_tokens, render_context
from .providers.base import Provider
from .providers.stub import heuristic_verdict
from .schemas import Trajectory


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

        verdict, latency_ms, input_tokens, output_tokens = run_provider(
            self.provider,
            system=ALL_AT_ONCE_SYSTEM_PROMPT,
            user=context,
        )
        return AttributionResult(
            verdict=verdict,
            graph=graph,
            context=context,
            original_tokens=tokens,
            pruned_tokens=tokens,
            llm_calls=1,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


__all__ = ["AllAtOnceJudge"]
