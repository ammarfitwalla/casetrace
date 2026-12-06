"""Deterministic handoff and tool-dependency graph construction and pruning.

This module is intentionally LLM-free: the same trajectory always produces the
same graph, the same pruned context, and the same token counts. That property
is what makes the structure-first approach reproducible and testable.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from math import ceil

from .schemas import Step, StepKind, StepStatus, Trajectory


def estimate_tokens(text: str) -> int:
    """Return a documented character-based token estimate (~4 chars/token).

    This is an estimate, not an exact tokenizer count. Install the optional
    ``tokens`` extra (``tiktoken``) to enable :func:`count_tokens`'s exact path.
    """

    if not text:
        return 0
    return max(1, ceil(len(text) / 4))


def count_tokens(text: str) -> int:
    """Count tokens with ``tiktoken`` when installed, otherwise estimate."""

    try:
        module = importlib.import_module("tiktoken")
    except ImportError:
        return estimate_tokens(text)
    encoding = module.get_encoding("cl100k_base")
    return len(encoding.encode(text))


@dataclass(frozen=True)
class GraphEdge:
    """A directed causal edge between two step indices."""

    source: int
    target: int
    kind: str
    label: str = ""


@dataclass(frozen=True)
class DependencyGraph:
    """Nodes are step indices; edges are handoffs, tool results, and references."""

    nodes: tuple[int, ...]
    edges: tuple[GraphEdge, ...]

    def parents(self, index: int) -> tuple[GraphEdge, ...]:
        """Edges that point at ``index``."""

        return tuple(edge for edge in self.edges if edge.target == index)

    def children(self, index: int) -> tuple[GraphEdge, ...]:
        """Edges that leave ``index``."""

        return tuple(edge for edge in self.edges if edge.source == index)

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        """Return a JSON-serializable representation."""

        return {
            "nodes": [{"step": node} for node in self.nodes],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "kind": edge.kind,
                    "label": edge.label,
                }
                for edge in self.edges
            ],
        }


def build_graph(trajectory: Trajectory) -> DependencyGraph:
    """Extract agent handoffs, tool-call results, and explicit references."""

    steps = trajectory.sorted_steps()
    nodes = tuple(step.index for step in steps)
    by_index = {step.index: step for step in steps}
    edges: set[GraphEdge] = set()

    previous: Step | None = None
    for step in steps:
        if previous is not None and previous.agent != step.agent:
            edges.add(
                GraphEdge(
                    source=previous.index,
                    target=step.index,
                    kind="handoff",
                    label=f"{previous.agent}->{step.agent}",
                )
            )
        previous = step

    pending_calls: dict[str, list[int]] = {}
    for step in steps:
        if step.kind is StepKind.TOOL_CALL and step.tool_name:
            pending_calls.setdefault(step.tool_name, []).append(step.index)
        elif step.kind is StepKind.TOOL_RESULT and step.tool_name:
            callers = pending_calls.get(step.tool_name)
            if callers:
                edges.add(
                    GraphEdge(
                        source=callers.pop(0),
                        target=step.index,
                        kind="tool_result",
                        label=step.tool_name,
                    )
                )

    for step in steps:
        for reference in step.references:
            if reference in by_index and reference != step.index:
                edges.add(
                    GraphEdge(
                        source=reference,
                        target=step.index,
                        kind="reference",
                    )
                )

    ordered = tuple(sorted(edges, key=lambda edge: (edge.source, edge.target, edge.kind)))
    return DependencyGraph(nodes=nodes, edges=ordered)


@dataclass(frozen=True)
class PruneResult:
    """A pruned copy of a trajectory plus the token accounting around it."""

    trajectory: Trajectory
    original_tokens: int
    pruned_tokens: int
    truncated_steps: tuple[int, ...]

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

    @property
    def kept_steps(self) -> int:
        """Number of steps preserved (indices are never dropped)."""

        return len(self.trajectory.steps)


def prune_trajectory(trajectory: Trajectory, *, max_chars: int = 400) -> PruneResult:
    """Truncate large tool outputs that no later step references.

    Step indices, agents, statuses, and causal edges are always preserved; only
    the verbose payload of an unreferenced tool result is shortened.
    """

    steps = trajectory.sorted_steps()
    referenced = {reference for step in steps for reference in step.references}
    truncated: list[int] = []
    new_steps: list[Step] = []

    for step in steps:
        output = step.tool_output
        if (
            step.kind is StepKind.TOOL_RESULT
            and output
            and step.index not in referenced
            and len(output) > max_chars
        ):
            shortened = _truncate(output, max_chars)
            if len(shortened) < len(output):
                new_steps.append(step.model_copy(update={"tool_output": shortened}))
                truncated.append(step.index)
                continue
        new_steps.append(step)

    pruned = trajectory.model_copy(update={"steps": new_steps})
    original_context = render_context(trajectory, max_chars=None)
    pruned_context = render_context(pruned, max_chars=None)
    return PruneResult(
        trajectory=pruned,
        original_tokens=count_tokens(original_context),
        pruned_tokens=count_tokens(pruned_context),
        truncated_steps=tuple(truncated),
    )


def render_context(trajectory: Trajectory, *, max_chars: int | None = None) -> str:
    """Render a compact, index-preserving textual view of a trajectory."""

    lines: list[str] = []
    for step in trajectory.sorted_steps():
        header = f"[{step.index}] {step.agent} ({step.kind.value}"
        if step.tool_name:
            header += f":{step.tool_name}"
        header += ")"
        if step.status is StepStatus.ERROR:
            header += " ERROR"
            if step.error_type:
                header += f" ({step.error_type})"
        if step.references:
            header += f" refs={step.references}"
        lines.append(header)

        payload = _step_payload(step)
        if payload:
            if max_chars is not None:
                payload = _truncate(payload, max_chars)
            lines.extend(f"    {line}" for line in payload.splitlines())

    if trajectory.final_output:
        final = trajectory.final_output
        if max_chars is not None:
            final = _truncate(final, max_chars)
        lines.append("[final output]")
        lines.extend(f"    {line}" for line in final.splitlines())

    return "\n".join(lines)


def step_tokens(step: Step) -> int:
    """Return the token count of one step's rendered payload."""

    return count_tokens(_step_payload(step))


def _step_payload(step: Step) -> str:
    parts: list[str] = []
    if step.content:
        parts.append(step.content)
    if step.tool_input:
        parts.append(json.dumps(step.tool_input, sort_keys=True))
    if step.tool_output:
        parts.append(step.tool_output)
    return "\n".join(parts)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = (max_chars * 2) // 3
    tail = max_chars - head
    omitted = len(text) - max_chars
    head_text = text[:head]
    tail_text = text[-tail:] if tail > 0 else ""
    candidate = f"{head_text}\n...[{omitted} chars pruned]...\n{tail_text}"
    if len(candidate) >= len(text):
        return text
    return candidate


__all__ = [
    "DependencyGraph",
    "GraphEdge",
    "PruneResult",
    "build_graph",
    "count_tokens",
    "estimate_tokens",
    "prune_trajectory",
    "render_context",
    "step_tokens",
]
