"""Deterministic offline judge used by the ``stub`` provider.

The stub is a demo and test aid, never an evaluation baseline. It reads an
explicit error flag from the trace, then a clean-run marker, and otherwise
abstains. It is intentionally transparent about where its answer came from.
"""

from __future__ import annotations

from ..schemas import StepStatus, Trajectory, Verdict, VerdictType


def heuristic_verdict(trajectory: Trajectory) -> Verdict:
    """Produce a deterministic verdict without calling a model."""

    for step in trajectory.sorted_steps():
        if step.status is StepStatus.ERROR:
            return Verdict(
                verdict=VerdictType.FAULT,
                agent=step.agent,
                step=step.index,
                error_mode=step.error_type or "unknown",
                evidence=(
                    f"stub: first error-flagged step is {step.index} "
                    f"({step.agent})"
                ),
                confidence=0.5,
            )

    ground_truth = trajectory.ground_truth()
    if ground_truth is not None and ground_truth.is_clean:
        return Verdict(
            verdict=VerdictType.NO_FAULT,
            evidence="stub: trace metadata marks this run as clean",
            confidence=0.5,
        )

    if ground_truth is not None and not ground_truth.is_clean:
        return Verdict(
            verdict=VerdictType.FAULT,
            agent=ground_truth.agent,
            step=ground_truth.step,
            error_mode=ground_truth.error_mode,
            evidence=(
                "stub: no error flag found; echoed the recorded ground-truth "
                "hint (offline demo only)"
            ),
            confidence=0.25,
        )

    return Verdict(
        verdict=VerdictType.ABSTAIN,
        evidence="stub: no fault signal found in the trace",
        confidence=0.0,
    )


__all__ = ["heuristic_verdict"]
