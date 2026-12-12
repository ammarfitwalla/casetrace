"""Resumable batch evaluation over a trajectory dataset."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .attributor import AttributionResult, StructureFirstAttributor
from .baselines import AllAtOnceJudge, BinarySearchJudge, StepByStepJudge
from .providers.base import Provider, RetryExhaustedError
from .providers.retry import redact_secrets
from .runlog import append_run_log, build_run_log
from .schemas import ConfigName, RunLog, Trajectory

_LOGGER = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, Trajectory, AttributionResult | None], None]
"""Called as ``(position, total, trajectory, result)``; ``result`` is ``None``
when a run was skipped because it already exists in the output log."""


@dataclass(frozen=True)
class EvalFailure:
    """One trace that exhausted its retry budget and was skipped."""

    trace_id: str
    run_id: str
    dataset: str
    config: ConfigName
    model: str
    error: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready representation of the failure."""

        return {
            "trace_id": self.trace_id,
            "run_id": self.run_id,
            "dataset": self.dataset,
            "config": self.config.value,
            "model": self.model,
            "error": self.error,
        }


@dataclass(frozen=True)
class EvalOutcome:
    """How much work one :func:`run_evaluation` call did."""

    processed: int
    skipped: int
    written: int
    failed: int = 0
    run_logs: tuple[RunLog, ...] = ()
    """Run logs produced by this call. Skipped runs are not included."""
    failures: tuple[EvalFailure, ...] = ()
    """Retry-exhausted traces skipped by this call, if continuing on error."""
    failures_path: Path | None = None
    """Sidecar JSONL path for this call's failures, if any."""


def append_failure(path: str | Path, failure: EvalFailure) -> Path:
    """Append ``failure`` as one JSON line, creating parent directories."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(failure.to_dict(), ensure_ascii=False) + "\n")
    return destination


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
    continue_on_error: bool = False,
) -> EvalOutcome:
    """Attribute every trajectory and optionally append protocol-shaped logs.

    With ``out=None`` the run is fully in memory and the produced logs are
    returned on :attr:`EvalOutcome.run_logs`. When ``out`` is a path the output
    is append-only by default. With ``resume=True`` any matching
    ``(run_id, model)`` pair already in ``out`` is skipped, which makes a long
    real-provider run restartable. ``overwrite=True`` truncates ``out`` first
    and takes precedence over ``resume``.

    When ``continue_on_error`` is set, a trace that exhausts the provider's
    retry budget is recorded in ``<out>.failures.jsonl`` and the batch keeps
    going. The main run log stays clean, and a later resumed run retries the
    failed trace because it was never written there. Configuration errors such
    as a missing API key still raise immediately.
    """

    destination = Path(out) if out is not None else None
    failures_destination = (
        destination.with_name(f"{destination.stem}.failures.jsonl")
        if destination is not None
        else None
    )
    if destination is not None and overwrite:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("", encoding="utf-8")
        if failures_destination is not None:
            failures_destination.write_text("", encoding="utf-8")

    existing = (
        existing_run_keys(destination)
        if destination is not None and resume and not overwrite
        else set()
    )
    judge = make_judge(config, provider, max_chars=max_chars)

    processed = 0
    skipped = 0
    written = 0
    failed = 0
    total = len(trajectories)
    run_logs: list[RunLog] = []
    failures: list[EvalFailure] = []

    for position, trajectory in enumerate(trajectories, start=1):
        processed += 1
        run_id = run_id_for(trajectory, config, max_chars=max_chars)
        if (trajectory.dataset, run_id, model) in existing:
            skipped += 1
            if progress is not None:
                progress(position, total, trajectory, None)
            continue

        try:
            result = judge.attribute(trajectory)
        except RetryExhaustedError as exc:
            if not continue_on_error:
                raise
            failure = EvalFailure(
                trace_id=trajectory.id,
                run_id=run_id,
                dataset=trajectory.dataset,
                config=config,
                model=model,
                error=redact_secrets(str(exc)),
            )
            if failures_destination is not None:
                append_failure(failures_destination, failure)
            failures.append(failure)
            failed += 1
            _LOGGER.warning(
                "trace %s (%s) skipped after retry exhaustion: %s",
                trajectory.id,
                run_id,
                failure.error,
            )
            continue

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
        failed=failed,
        run_logs=tuple(run_logs),
        failures=tuple(failures),
        failures_path=failures_destination if failed else None,
    )


__all__ = [
    "EvalFailure",
    "EvalOutcome",
    "ProgressCallback",
    "append_failure",
    "existing_run_keys",
    "make_judge",
    "run_evaluation",
    "run_id_for",
]
