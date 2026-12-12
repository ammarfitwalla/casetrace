"""Convenience builder for validated in-code traces.

The schema classes remain the source of truth. This builder only removes the
repetitive ``index=`` bookkeeping when a developer constructs a trace by hand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .schemas import Step, StepKind, StepStatus, Trajectory


class TraceBuilder:
    """Build a :class:`Trajectory` one step at a time.

    Step indices are assigned in insertion order. Every call returns the
    builder so calls can be chained.
    """

    def __init__(
        self,
        *,
        id: str = "trace",
        dataset: str = "generic_jsonl",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.id = id
        self.dataset = dataset
        self.metadata = dict(metadata or {})
        self._steps: list[Step] = []

    def add(
        self,
        agent: str,
        *,
        kind: StepKind | str = StepKind.OTHER,
        content: str = "",
        tool_name: str | None = None,
        tool_input: Mapping[str, Any] | None = None,
        tool_output: str | None = None,
        references: Sequence[int] | None = None,
        status: StepStatus | str = StepStatus.OK,
        error_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TraceBuilder:
        """Append one step and return this builder."""

        self._steps.append(
            Step(
                index=len(self._steps),
                agent=agent,
                kind=StepKind(kind) if isinstance(kind, str) else kind,
                content=content,
                tool_name=tool_name,
                tool_input=dict(tool_input) if tool_input is not None else None,
                tool_output=tool_output,
                references=list(references or ()),
                status=(
                    StepStatus(status) if isinstance(status, str) else status
                ),
                error_type=error_type,
                metadata=dict(metadata or {}),
            )
        )
        return self

    def build(self, *, final_output: str | None = None) -> Trajectory:
        """Return the validated trajectory."""

        return Trajectory(
            id=self.id,
            dataset=self.dataset,
            steps=list(self._steps),
            final_output=final_output,
            metadata=dict(self.metadata),
        )


__all__ = ["TraceBuilder"]
