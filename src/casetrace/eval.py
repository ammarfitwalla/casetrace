"""Resumable batch evaluation over a trajectory dataset."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .attributor import AttributionResult, StructureFirstAttributor
from .baselines import AllAtOnceJudge, BinarySearchJudge, StepByStepJudge
from .providers.base import Provider
from .runlog import append_run_log, build_run_log
from .schemas import ConfigName, RunLog, Trajectory

ProgressCallback = Callable[[int, int, Trajectory, AttributionResult | None], None]
"""Called as ``(position, total, trajectory, result)``; ``result`` is ``None``
when a run was skipped because it already exists in the output log."""


@dataclass(frozen=True)
class EvalOutcome:
    """How much work one :func:`run_evaluation` call did."""

    processed: int
    skipped: int
    written: int
    run_logs: tuple[RunLog, ...] = ()
    """Run logs produced by this call. Skipped runs are not included."""


def make_judge(
    config: ConfigName,
    provider: Provider | None,
    *,
    max_chars: int | None = None,
) -> (
    StructureFirstAttributor
    | AllAtOnceJudge
    | BinarySearchJudge
    | StepByStepJudge
):
    """Build the judge for a supported configuration."""

    if max_chars is not None and config is not ConfigName.STRUCTURE_FIRST:
        raise ValueError(
            "max_chars is only supported with the structure_first config"
        )
    if config is ConfigName.STRUCTURE_FIRST:
        return StructureFirstAttributor(provider, max_chars=max_chars)
    if config is ConfigName.ALL_AT_ONCE:
        return AllAtOnceJudge(provider)
    if config is ConfigName.BINARY_SEARCH:
        return BinarySearchJudge(provider)
    if config is ConfigName.STEP_BY_STEP:
        return StepByStepJudge(provider)
    raise ValueError(f"config {config.value!r} is not implemented in this release")


def run_id_for(
    trajectory: Trajectory,
    config: ConfigName,
    *,
    max_chars: int | None = None,
) -> str:
    """Return the resumable run ID for one trace/config/pruning policy."""

    base = f"{trajectory.id}:{config.value}"
    if max_chars is not None and max_chars > 0:
        return f"{base}:max_chars={max_chars}"
    return base


def existing_run_keys(path: str | Path) -> set[tuple[str, str, str]]:
    """Return ``(dataset, run_id, model)`` keys already present in a JSONL log."""

    source = Path(path)
    if not source.exists():
        return set()

    keys: set[tuple[str, str, str]] = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # A crashed run can leave a partial final line; ignore it so a
            # resumed run keeps making progress.
            continue
        if not isinstance(record, dict):
            continue
        run_id = record.get("run_id")
        model = record.get("model")
        dataset = record.get("dataset")
        if (
            isinstance(run_id, str)
            and isinstance(model, str)
            and isinstance(dataset, str)
        ):
            keys.add((dataset, run_id, model))
    return keys


def run_evaluation(
    trajectories: Sequence[Trajectory],
    *,
    config: ConfigName,
    provider: Provider | None,
    model: str,
    out: str | Path | None,
    resume: bool = True,
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
    max_chars: int | None = None,
) -> EvalOutcome:
    """Attribute every trajectory and optionally append protocol-shaped logs.

    With ``out=None`` the run is fully in memory and the produced logs are
    returned on :attr:`EvalOutcome.run_logs`. When ``out`` is a path the output
    is append-only by default. With ``resume=True`` any matching
    ``(run_id, model)`` pair already in ``out`` is skipped, which makes a long
    real-provider run restartable. ``overwrite=True`` truncates ``out`` first
    and takes precedence over ``resume``.
    """

    destination = Path(out) if out is not None else None
    if destination is not None and overwrite:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("", encoding="utf-8")

    existing = (
        existing_run_keys(destination)
        if destination is not None and resume and not overwrite
        else set()
    )
    judge = make_judge(config, provider, max_chars=max_chars)

    processed = 0
    skipped = 0
    written = 0
    total = len(trajectories)
    run_logs: list[RunLog] = []

    for position, trajectory in enumerate(trajectories, start=1):
        processed += 1
        run_id = run_id_for(trajectory, config, max_chars=max_chars)
        if (trajectory.dataset, run_id, model) in existing:
            skipped += 1
            if progress is not None:
                progress(position, total, trajectory, None)
            continue

        result = judge.attribute(trajectory)
        run_log = build_run_log(trajectory, config, result, model=model, run_id=run_id)
        if destination is not None:
            append_run_log(destination, run_log)
        run_logs.append(run_log)
        written += 1
        if progress is not None:
            progress(position, total, trajectory, result)

    return EvalOutcome(
        processed=processed,
        skipped=skipped,
        written=written,
        run_logs=tuple(run_logs),
    )


__all__ = [
    "EvalOutcome",
    "ProgressCallback",
    "existing_run_keys",
    "make_judge",
    "run_evaluation",
    "run_id_for",
]
