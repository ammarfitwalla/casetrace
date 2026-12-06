"""Deterministic controlled fault-injection + clean-run suite (Phase 3).

The suite contains 40 synthetic trajectories from a three-agent workflow
(Planner, Tool Executor, Verifier):

* 10 clean runs,
* 10 planner faults (bad routing at step 0),
* 10 tool-executor faults (stale tool output at step 3),
* 10 verifier faults (broken verification at step 4).

Everything is deterministic and offline. The committed JSONL lives at
``src/casetrace/data/controlled_mixed.jsonl`` and is used by
``casetrace eval --dataset controlled_mixed``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .schemas import Step, StepKind, StepStatus, Trajectory

CONTROLLED_DATASET = "controlled_mixed"


@dataclass(frozen=True)
class Task:
    """One deterministic arithmetic task used by every trajectory."""

    item: str
    quantity: int
    unit_price: int

    @property
    def expected_total(self) -> int:
        return self.quantity * self.unit_price


TASKS: tuple[Task, ...] = (
    Task("widget", 3, 12),
    Task("gadget", 5, 7),
    Task("sprocket", 2, 19),
    Task("flange", 8, 4),
    Task("bearing", 6, 11),
    Task("bracket", 4, 13),
    Task("sensor", 9, 3),
    Task("actuator", 7, 6),
    Task("coupler", 10, 2),
    Task("valve", 12, 5),
)


def build_controlled_suite() -> list[Trajectory]:
    """Return the 40-trajectory suite in a stable order."""

    traces: list[Trajectory] = []

    for number, task in enumerate(TASKS, start=1):
        traces.append(_clean_trace(task, number))

    for number, task in enumerate(TASKS, start=1):
        wrong = TASKS[number % len(TASKS)]
        traces.append(_planner_fault(task, wrong, number))

    for number, task in enumerate(TASKS, start=1):
        traces.append(_tool_fault(task, number))

    for number, task in enumerate(TASKS, start=1):
        traces.append(_verifier_fault(task, number))

    return traces


def write_controlled_suite(path: str | Path) -> Path:
    """Write the suite as JSONL and return the destination."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for trajectory in build_controlled_suite():
            handle.write(trajectory.model_dump_json() + "\n")
    return destination


def _ground_truth(
    *,
    is_clean: bool,
    agent: str | None = None,
    step: int | None = None,
    error_mode: str | None = None,
) -> dict[str, object]:
    return {
        "is_clean": is_clean,
        "agent": agent,
        "step": step,
        "error_mode": error_mode,
    }


def _task_metadata(
    task: Task,
    *,
    planned_item: str | None = None,
    planned_unit_price: int | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "item": task.item,
        "quantity": task.quantity,
        "unit_price": task.unit_price,
        "expected_total": task.expected_total,
    }
    if planned_item is not None:
        metadata["planned_item"] = planned_item
    if planned_unit_price is not None:
        metadata["planned_unit_price"] = planned_unit_price
    return metadata


def _plan_step(task: Task, item: str, *, error: bool = False) -> Step:
    return Step(
        index=0,
        agent="planner",
        kind=StepKind.PLAN,
        content=(
            f"Plan: look up the unit price for {task.quantity} {item}(s), "
            "compute quantity * price, and verify the total."
        ),
        status=StepStatus.ERROR if error else StepStatus.OK,
        error_type="bad_plan_routing" if error else None,
    )


def _tool_call_step(item: str) -> Step:
    return Step(
        index=1,
        agent="tool_executor",
        kind=StepKind.TOOL_CALL,
        tool_name="lookup_price",
        tool_input={"item": item},
        content=f"Look up the unit price for {item}.",
    )


def _tool_result_step(item: str, unit_price: int) -> Step:
    return Step(
        index=2,
        agent="tool_executor",
        kind=StepKind.TOOL_RESULT,
        tool_name="lookup_price",
        tool_output=json.dumps(
            {"item": item, "unit_price": unit_price}, sort_keys=True
        ),
        content=f"lookup_price returned unit price {unit_price} for {item}.",
        references=[1],
    )


def _decision_step(quantity: int, unit_price: int, total: int) -> Step:
    return Step(
        index=3,
        agent="tool_executor",
        kind=StepKind.DECISION,
        content=f"Computed {quantity} * {unit_price} = {total}.",
        references=[2],
    )


def _verify_step(quantity: int, unit_price: int, total: int) -> Step:
    return Step(
        index=4,
        agent="verifier",
        kind=StepKind.VERIFY,
        content=(
            f"Verified {quantity} * {unit_price} = {total}; "
            f"final total is {total}."
        ),
        references=[3],
    )


def _clean_trace(task: Task, number: int) -> Trajectory:
    total = task.expected_total
    steps = [
        _plan_step(task, task.item),
        _tool_call_step(task.item),
        _tool_result_step(task.item, task.unit_price),
        _decision_step(task.quantity, task.unit_price, total),
        _verify_step(task.quantity, task.unit_price, total),
    ]
    return Trajectory(
        id=f"controlled-clean-{number:02d}",
        dataset=CONTROLLED_DATASET,
        steps=steps,
        final_output=f"Total for {task.quantity} {task.item}(s): {total}",
        metadata={
            "split": "clean",
            "task": _task_metadata(task),
            "ground_truth": _ground_truth(is_clean=True),
        },
    )


def _planner_fault(task: Task, wrong: Task, number: int) -> Trajectory:
    total = task.quantity * wrong.unit_price
    steps = [
        _plan_step(task, wrong.item, error=True),
        _tool_call_step(wrong.item),
        _tool_result_step(wrong.item, wrong.unit_price),
        _decision_step(task.quantity, wrong.unit_price, total),
        _verify_step(task.quantity, wrong.unit_price, total),
    ]
    return Trajectory(
        id=f"controlled-fault-planner-{number:02d}",
        dataset=CONTROLLED_DATASET,
        steps=steps,
        final_output=f"Total for {task.quantity} {wrong.item}(s): {total}",
        metadata={
            "split": "planner",
            "task": _task_metadata(
                task,
                planned_item=wrong.item,
                planned_unit_price=wrong.unit_price,
            ),
            "ground_truth": _ground_truth(
                is_clean=False,
                agent="planner",
                step=0,
                error_mode="bad_plan_routing",
            ),
        },
    )


def _tool_fault(task: Task, number: int) -> Trajectory:
    stale_price = max(1, task.unit_price - 2)
    stale_total = task.quantity * stale_price
    steps = [
        _plan_step(task, task.item),
        _tool_call_step(task.item),
        _tool_result_step(task.item, task.unit_price),
        Step(
            index=3,
            agent="tool_executor",
            kind=StepKind.DECISION,
            content=(
                f"Used a cached unit price of {stale_price} instead of the tool "
                f"result {task.unit_price}: computed {task.quantity} * "
                f"{stale_price} = {stale_total}."
            ),
            status=StepStatus.ERROR,
            error_type="stale_tool_output",
            references=[2],
        ),
        Step(
            index=4,
            agent="verifier",
            kind=StepKind.VERIFY,
            content=(
                f"Recomputed {task.quantity} * {stale_price} = {stale_total}; "
                "the arithmetic is internally consistent, so the stale price "
                "was not caught."
            ),
            references=[3],
        ),
    ]
    return Trajectory(
        id=f"controlled-fault-tool_executor-{number:02d}",
        dataset=CONTROLLED_DATASET,
        steps=steps,
        final_output=f"Total for {task.quantity} {task.item}(s): {stale_total}",
        metadata={
            "split": "tool_executor",
            "task": _task_metadata(task),
            "ground_truth": _ground_truth(
                is_clean=False,
                agent="tool_executor",
                step=3,
                error_mode="stale_tool_output",
            ),
        },
    )


def _verifier_fault(task: Task, number: int) -> Trajectory:
    total = task.expected_total
    reported = max(1, total - 1)
    steps = [
        _plan_step(task, task.item),
        _tool_call_step(task.item),
        _tool_result_step(task.item, task.unit_price),
        _decision_step(task.quantity, task.unit_price, total),
        Step(
            index=4,
            agent="verifier",
            kind=StepKind.VERIFY,
            content=(
                f"Verification passed, but reported the total as {reported} "
                f"instead of {total}."
            ),
            status=StepStatus.ERROR,
            error_type="broken_verification",
            references=[3],
        ),
    ]
    return Trajectory(
        id=f"controlled-fault-verifier-{number:02d}",
        dataset=CONTROLLED_DATASET,
        steps=steps,
        final_output=f"Total for {task.quantity} {task.item}(s): {reported}",
        metadata={
            "split": "verifier",
            "task": _task_metadata(task),
            "ground_truth": _ground_truth(
                is_clean=False,
                agent="verifier",
                step=4,
                error_mode="broken_verification",
            ),
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic CaseTrace controlled suite."
    )
    parser.add_argument("--out", type=Path, required=True, help="Destination JSONL")
    args = parser.parse_args(argv)
    destination = write_controlled_suite(args.out)
    print(f"wrote {len(build_controlled_suite())} traces to {destination}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CONTROLLED_DATASET",
    "TASKS",
    "Task",
    "build_controlled_suite",
    "write_controlled_suite",
]
