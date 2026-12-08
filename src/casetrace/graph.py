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
class ReferenceIssue:
    """One reference that violates the trace's backward-only contract."""

    code: str
    step: int
    reference: int
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return {
            "code": self.code,
            "step": self.step,
            "reference": self.reference,
            "message": self.message,
        }

    def __str__(self) -> str:
        return self.message


class ReferenceValidationError(ValueError):
    """Raised when strict reference validation finds invalid references."""

    def __init__(self, issues: tuple[ReferenceIssue, ...]) -> None:
        self.issues = issues
        preview = "; ".join(str(issue) for issue in issues[:3])
        if len(issues) > 3:
            preview += f"; and {len(issues) - 3} more"
        super().__init__(f"invalid trace references: {preview}")


def validate_references(trajectory: Trajectory) -> tuple[ReferenceIssue, ...]:
    """Return every dangling, self, or forward reference in ``trajectory``.

    A valid reference points at a different, existing step with a lower index.
    This is the contract documented on :class:`~casetrace.schemas.Step`.
    """

    steps = trajectory.sorted_steps()
    by_index = {step.index: step for step in steps}
    issues: list[ReferenceIssue] = []
    for step in steps:
        seen: set[int] = set()
        for reference in step.references:
            if reference in seen:
                continue
            seen.add(reference)
            if reference == step.index:
                issues.append(
                    ReferenceIssue(
                        code="self",
                        step=step.index,
                        reference=reference,
                        message=f"step {step.index} references itself",
                    )
                )
            elif reference not in by_index:
                issues.append(
                    ReferenceIssue(
                        code="dangling",
                        step=step.index,
                        reference=reference,
                        message=(
                            f"step {step.index} references missing step {reference}"
                        ),
                    )
                )
            elif reference > step.index:
                issues.append(
                    ReferenceIssue(
                        code="forward",
                        step=step.index,
                        reference=reference,
                        message=(
                            f"step {step.index} references later step {reference}; "
                            "references must point to earlier steps and must not "
                            "create cycles"
                        ),
                    )
                )
    return tuple(issues)


@dataclass(frozen=True)
class DependencyGraph:
    """Nodes are step indices; edges are handoffs, tool results, and references."""

    nodes: tuple[int, ...]
    edges: tuple[GraphEdge, ...]
    reference_issues: tuple[ReferenceIssue, ...] = ()

    def parents(self, index: int) -> tuple[GraphEdge, ...]:
        """Edges that point at ``index``."""

        return tuple(edge for edge in self.edges if edge.target == index)

    def children(self, index: int) -> tuple[GraphEdge, ...]:
        """Edges that leave ``index``."""

        return tuple(edge for edge in self.edges if edge.source == index)

    def to_dict(self) -> dict[str, object]:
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
            "reference_issues": [
                issue.to_dict() for issue in self.reference_issues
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
            if reference in by_index and reference < step.index:
                edges.add(
                    GraphEdge(
                        source=reference,
                        target=step.index,
                        kind="reference",
                    )
                )

    ordered = tuple(sorted(edges, key=lambda edge: (edge.source, edge.target, edge.kind)))
    return DependencyGraph(
        nodes=nodes,
        edges=ordered,
        reference_issues=validate_references(trajectory),
    )


@dataclass(frozen=True)
class PruneResult:
    """A pruned copy of a trajectory plus the token accounting around it."""

    trajectory: Trajectory
    original_tokens: int
    pruned_tokens: int
    truncated_steps: tuple[int, ...]
    max_chars: int | None = None
    warnings: tuple[str, ...] = ()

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


def prune_trajectory(
    trajectory: Trajectory, *, max_chars: int | None = None
) -> PruneResult:
    """Optionally truncate large tool outputs that no later step references.

    Lossless by default: ``max_chars=None`` leaves every payload untouched.
    Pass a positive ``max_chars`` to opt into lossy truncation. Only valid
    backward references protect a payload; dangling, self, and forward
    references never do.

    Step indices, agents, statuses, and causal edges are always preserved; only
    the verbose payload of an eligible tool result is shortened.
    """

    if max_chars is not None and max_chars < 0:
        raise ValueError("max_chars must be >= 0, or None to disable truncation")

    steps = trajectory.sorted_steps()
    by_index = {step.index: step for step in steps}
    referenced = {
        reference
        for step in steps
        for reference in step.references
        if reference in by_index and reference < step.index
    }
    truncated: list[int] = []
    warnings: list[str] = []
    new_steps: list[Step] = []
    long_unreferenced: list[int] = []

    for step in steps:
        output = step.tool_output
        if (
            max_chars is not None
            and max_chars > 0
            and step.kind is StepKind.TOOL_RESULT
            and output
            and step.index not in referenced
            and len(output) > max_chars
        ):
            long_unreferenced.append(step.index)
            shortened = _truncate(output, max_chars)
            if len(shortened) < len(output):
                new_steps.append(step.model_copy(update={"tool_output": shortened}))
                truncated.append(step.index)
                continue
        new_steps.append(step)

    if max_chars is not None and max_chars > 0 and long_unreferenced and not referenced:
        warnings.append(
            "trace has no valid references; truncating unreferenced tool payloads "
            "may hide decisive evidence"
        )

    pruned = trajectory.model_copy(update={"steps": new_steps})
    original_context = render_context(trajectory, max_chars=None)
    pruned_context = render_context(pruned, max_chars=None)
    return PruneResult(
        trajectory=pruned,
        original_tokens=count_tokens(original_context),
        pruned_tokens=count_tokens(pruned_context),
        truncated_steps=tuple(truncated),
        max_chars=max_chars,
        warnings=tuple(warnings),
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
    "ReferenceIssue",
    "ReferenceValidationError",
    "build_graph",
    "count_tokens",
    "estimate_tokens",
    "prune_trajectory",
    "render_context",
    "step_tokens",
    "validate_references",
]
