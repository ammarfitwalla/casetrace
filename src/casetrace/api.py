"""Stable Python API for embedding CaseTrace in application code.

The CLI is a thin wrapper over these functions. Import them from the top-level
package::

    from casetrace import attribute, evaluate, build_report

Submodules remain available for advanced use, but the names exported from
``casetrace`` are the documented, stable surface.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import (
    BENCHMARK_DATASETS,
    load_controlled_suite,
    load_named_dataset,
    load_trajectories,
    load_trajectory,
    parse_trajectory,
)
from .attributor import AttributionResult
from .eval import (
    EvalOutcome,
    ProgressCallback,
    make_judge,
    run_evaluation,
    run_id_for,
)
from .graph import (
    DependencyGraph,
    ReferenceIssue,
    ReferenceValidationError,
    validate_references,
)
from .pricing import estimate_cost_usd
from .providers import create_provider
from .providers.base import Provider
from .report import GroupSummary, build_report_markdown, load_run_logs, summarize
from .runlog import append_run_log, build_run_log
from .schemas import ConfigName, RunLog, Trajectory, Verdict
from .splits import filter_by_ids, load_split_ids

TraceSource = Trajectory | Mapping[str, Any] | str | Path
"""A normalized trajectory, a decoded JSON object, or a path to JSON/JSONL."""

DatasetSource = str | Path | Trajectory | Sequence[Trajectory]
"""A named dataset, a JSON/JSONL path, one trajectory, or a trajectory list."""

ReportSource = str | Path | Sequence[str | Path]
"""A run-log file, directory, or sequence of files/directories."""

_SUPPORTED_CONFIGS: dict[str, ConfigName] = {
    "structure_first": ConfigName.STRUCTURE_FIRST,
    "all_at_once": ConfigName.ALL_AT_ONCE,
    "binary_search": ConfigName.BINARY_SEARCH,
    "step_by_step": ConfigName.STEP_BY_STEP,
}

_NAMED_DATASETS: dict[str, Callable[[], list[Trajectory]]] = {
    "controlled_mixed": load_controlled_suite,
}


@dataclass(frozen=True)
class Attribution:
    """One trace, its verdict, and the optional run log that was written."""

    trajectory: Trajectory
    config: ConfigName
    model: str
    result: AttributionResult
    run_log: RunLog | None = None

    @property
    def verdict(self) -> Verdict:
        """The validated judge verdict."""

        return self.result.verdict

    @property
    def graph(self) -> DependencyGraph:
        """The deterministic handoff/tool-dependency graph."""

        return self.result.graph

    @property
    def original_tokens(self) -> int:
        """Tokens in the unpruned rendered context."""

        return self.result.original_tokens

    @property
    def pruned_tokens(self) -> int:
        """Tokens in the pruned rendered context."""

        return self.result.pruned_tokens

    @property
    def saved_tokens(self) -> int:
        """Tokens removed by pruning."""

        return self.result.saved_tokens

    @property
    def reduction_pct(self) -> float:
        """Percentage of context tokens removed by pruning."""

        return self.result.reduction_pct

    @property
    def max_chars(self) -> int | None:
        """The explicit lossy truncation limit, or ``None`` when lossless."""

        return self.result.max_chars

    @property
    def truncated_steps(self) -> tuple[int, ...]:
        """Step indices whose tool payloads were shortened."""

        return self.result.truncated_steps

    @property
    def pruning_warnings(self) -> tuple[str, ...]:
        """Warnings emitted by the deterministic pruning step."""

        return self.result.pruning_warnings

    @property
    def reference_issues(self) -> tuple[ReferenceIssue, ...]:
        """Dangling, self, or forward references found in the trace."""

        return self.graph.reference_issues

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready representation of the attribution."""

        cost = estimate_cost_usd(
            self.model,
            self.result.input_tokens,
            self.result.output_tokens,
        )
        payload: dict[str, Any] = {
            "trace_id": self.trajectory.id,
            "dataset": self.trajectory.dataset,
            "config": self.config.value,
            "model": self.model,
            "verdict": self.verdict.model_dump(mode="json"),
            "graph": self.graph.to_dict(),
            "tokens": {
                "original": self.original_tokens,
                "pruned": self.pruned_tokens,
                "saved": self.saved_tokens,
                "reduction_pct": round(self.reduction_pct, 1),
            },
            "systems_cost": {
                "llm_calls": self.result.llm_calls,
                "input_tokens": self.result.input_tokens,
                "output_tokens": self.result.output_tokens,
                "parse_failures": self.result.parse_failures,
                "cost_usd": cost.usd,
                "cost_basis": cost.basis,
                "latency_ms": self.result.latency_ms,
            },
            "pruning": {
                "max_chars": self.max_chars,
                "truncated_steps": list(self.truncated_steps),
                "warnings": list(self.pruning_warnings),
            },
            "reference_issues": [
                issue.to_dict() for issue in self.reference_issues
            ],
        }
        if self.run_log is not None:
            payload["run_log"] = self.run_log.model_dump(mode="json")
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize :meth:`to_dict` to JSON."""

        return json.dumps(self.to_dict(), indent=indent)


@dataclass(frozen=True)
class Evaluation:
    """A batch evaluation plus its aggregated summaries."""

    dataset: str
    config: ConfigName
    model: str
    out: Path | None
    outcome: EvalOutcome
    run_logs: tuple[RunLog, ...]
    overall: tuple[GroupSummary, ...]
    by_token_bucket: tuple[GroupSummary, ...]
    max_chars: int | None = None
    reference_issues: tuple[tuple[str, tuple[ReferenceIssue, ...]], ...] = ()

    @property
    def summary(self) -> GroupSummary | None:
        """The overall summary, or ``None`` for an empty run."""

        return self.overall[0] if self.overall else None

    def markdown(self) -> str:
        """Render the same Markdown report as ``casetrace report``."""

        return build_report_markdown(self.run_logs)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready representation of the evaluation."""

        return {
            "dataset": self.dataset,
            "config": self.config.value,
            "model": self.model,
            "out": str(self.out) if self.out is not None else None,
            "processed": self.outcome.processed,
            "skipped": self.outcome.skipped,
            "written": self.outcome.written,
            "failed": self.outcome.failed,
            "failures": [failure.to_dict() for failure in self.outcome.failures],
            "failures_path": (
                str(self.outcome.failures_path)
                if self.outcome.failures_path is not None
                else None
            ),
            "overall": [item.model_dump(mode="json") for item in self.overall],
            "by_token_bucket": [
                item.model_dump(mode="json") for item in self.by_token_bucket
            ],
            "pruning": {"max_chars": self.max_chars},
            "reference_issues": [
                {
                    "trace_id": trace_id,
                    "issues": [issue.to_dict() for issue in issues],
                }
                for trace_id, issues in self.reference_issues
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize :meth:`to_dict` to JSON."""

        return json.dumps(self.to_dict(), indent=indent)


def attribute(
    source: TraceSource,
    *,
    config: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    provider: Provider | str | None = "stub",
    model: str | None = None,
    out: str | Path | None = None,
    max_chars: int | None = None,
    strict_references: bool = False,
) -> Attribution:
    """Attribute one trace to an agent, step, and error mode.

    Args:
        source: A :class:`Trajectory`, a decoded JSON object, or a path to a
            JSON/JSONL file containing exactly one trace.
        config: ``structure_first`` (default), ``all_at_once``,
            ``binary_search``, or ``step_by_step``.
        provider: ``stub`` (default, offline), a provider name, a
            :class:`Provider` instance, or ``None`` for the stub.
        model: Optional model label for run logs. Defaults to the provider's
            model, or ``stub`` for the offline judge.
        out: Optional JSONL path. When given, one protocol-shaped run log is
            appended and exposed as :attr:`Attribution.run_log`.
        max_chars: Optional lossy truncation limit for ``structure_first``.
            ``None`` (the default) keeps the full trace context. ``0`` also
            disables truncation.
        strict_references: Raise :class:`ReferenceValidationError` if the
            trace contains dangling, self, or forward references.

    Returns:
        An :class:`Attribution` with the verdict, graph, token accounting,
        and optional run log.

    Raises:
        AdapterError: The source cannot be read or validated, or contains more
            than one trace.
        ProviderError: The provider is unknown or misconfigured.
        ReferenceValidationError: Strict reference validation failed.
        ValueError: The config is unsupported or ``max_chars`` is invalid.
    """

    trajectory = _coerce_trajectory(source)
    issues = validate_references(trajectory)
    if strict_references and issues:
        raise ReferenceValidationError(issues)
    config_value = _resolve_config(config)
    resolved, model_label = _resolve_provider(provider, model)
    judge = make_judge(config_value, resolved, max_chars=max_chars)
    result = judge.attribute(trajectory)

    run_log: RunLog | None = None
    if out is not None:
        run_log = build_run_log(
            trajectory,
            config_value,
            result,
            model=model_label,
            run_id=run_id_for(trajectory, config_value, max_chars=max_chars),
        )
        append_run_log(out, run_log)

    return Attribution(
        trajectory=trajectory,
        config=config_value,
        model=model_label,
        result=result,
        run_log=run_log,
    )


def evaluate(
    source: DatasetSource,
    *,
    data: str | Path | None = None,
    split: str | Path | None = None,
    config: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    provider: Provider | str | None = "stub",
    model: str | None = None,
    out: str | Path | None = None,
    limit: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
    max_chars: int | None = None,
    strict_references: bool = False,
    continue_on_error: bool = False,
) -> Evaluation:
    """Batch-evaluate a dataset and return aggregated summaries.

    Args:
        source: ``"controlled_mixed"``, a named benchmark such as
            ``"whowhen_v1_algo"``, ``"whowhen_v1_handcrafted"``, or
            ``"whowhen_pro_text"``, a JSON/JSONL path, one
            :class:`Trajectory`, or a sequence of trajectories.
        data: Local JSON/JSONL file or directory for a named benchmark.
            Required for Who&When datasets; benchmark data is not bundled.
        split: Optional split-manifest path. Trace IDs in the manifest are
            loaded in manifest order and must all exist in the dataset.
        config: ``structure_first`` (default), ``all_at_once``,
            ``binary_search``, or ``step_by_step``.
        provider: ``stub`` (default, offline), a provider name, a
            :class:`Provider` instance, or ``None`` for the stub.
        model: Optional model label for run logs. Defaults to the provider's
            model, or ``stub`` for the offline judge.
        out: Optional JSONL path. When given, logs are appended and the run is
            resumable. When omitted, evaluation stays in memory.
        limit: Evaluate only the first ``N`` traces after split filtering.
        resume: Skip ``(run_id, model)`` pairs already present in ``out``.
        overwrite: Truncate ``out`` before running. Takes precedence over
            ``resume``. Only meaningful when ``out`` is given.
        progress: Optional callback called as
            ``(position, total, trajectory, result_or_none)``.
        max_chars: Optional lossy truncation limit for ``structure_first``.
            ``None`` (the default) keeps full context for every run.
        strict_references: Validate every selected trace before any run and
            raise :class:`ReferenceValidationError` on invalid references.
        continue_on_error: Skip a trace whose provider retries are exhausted,
            record it in ``<out>.failures.jsonl``, and keep evaluating. The
            trace is not written to the main run log, so a resumed run retries
            it. Configuration errors still raise immediately.

    Returns:
        An :class:`Evaluation` with run logs and overall/per-bucket summaries.

    Raises:
        AdapterError: The dataset path cannot be read or validated.
        ProviderError: The provider is unknown or misconfigured.
        ReferenceValidationError: Strict reference validation failed.
        ValueError: The dataset name, data, split, config, limit, or
            ``max_chars`` is invalid.
    """

    dataset_name, trajectories = _resolve_dataset(source, data=data, split=split)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        trajectories = trajectories[:limit]
    if not trajectories:
        raise ValueError("the selected dataset is empty")

    reference_issues = tuple(
        (trajectory.id, issues)
        for trajectory in trajectories
        if (issues := validate_references(trajectory))
    )
    if strict_references and reference_issues:
        all_issues = tuple(
            issue for _, issues in reference_issues for issue in issues
        )
        raise ReferenceValidationError(all_issues)

    config_value = _resolve_config(config)
    resolved, model_label = _resolve_provider(provider, model)

    outcome = run_evaluation(
        trajectories,
        config=config_value,
        provider=resolved,
        model=model_label,
        out=out,
        resume=resume,
        overwrite=overwrite,
        progress=progress,
        max_chars=max_chars,
        continue_on_error=continue_on_error,
    )

    if out is not None:
        run_ids = {
            run_id_for(trajectory, config_value, max_chars=max_chars)
            for trajectory in trajectories
        }
        run_logs = tuple(
            run_log
            for run_log in load_run_logs(out)
            if run_log.run_id in run_ids and run_log.model == model_label
        )
    else:
        run_logs = outcome.run_logs

    return Evaluation(
        dataset=dataset_name,
        config=config_value,
        model=model_label,
        out=Path(out) if out is not None else None,
        outcome=outcome,
        run_logs=run_logs,
        overall=tuple(summarize(run_logs, by_bucket=False)),
        by_token_bucket=tuple(summarize(run_logs, by_bucket=True)),
        max_chars=max_chars,
        reference_issues=reference_issues,
    )


def build_report(
    inputs: ReportSource,
    *,
    out: str | Path | None = None,
) -> str:
    """Build the Markdown results report from committed run logs.

    Args:
        inputs: A run-log JSONL file, a directory searched recursively for
            ``*.jsonl``, or a sequence of files/directories.
        out: Optional path to also write the Markdown report.

    Returns:
        The Markdown report.

    Raises:
        ValueError: No readable run logs were found.
        OSError: A path cannot be read or written.
    """

    run_logs = load_run_logs(inputs)
    if not run_logs:
        raise ValueError("no run logs found")

    markdown = build_report_markdown(run_logs)
    if out is not None:
        destination = Path(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
    return markdown


def _coerce_trajectory(source: TraceSource) -> Trajectory:
    if isinstance(source, Trajectory):
        return source
    if isinstance(source, Mapping):
        return parse_trajectory(dict(source))
    if isinstance(source, (str, Path)):
        return load_trajectory(source)
    raise TypeError(
        "unsupported trace source "
        f"{type(source).__name__}; expected Trajectory, mapping, or path"
    )


def _resolve_dataset(
    source: DatasetSource,
    *,
    data: str | Path | None = None,
    split: str | Path | None = None,
) -> tuple[str, list[Trajectory]]:
    if isinstance(source, Trajectory):
        if data is not None:
            raise TypeError("data= is only valid with a named benchmark dataset")
        loaded = [source]
        dataset_name = source.dataset
    elif isinstance(source, str):
        key = source.strip().lower()
        loader = _NAMED_DATASETS.get(key)
        if loader is not None:
            if data is not None:
                raise ValueError(
                    f"dataset {source!r} is bundled; do not pass data="
                )
            loaded = loader()
            dataset_name = key
        elif key in BENCHMARK_DATASETS:
            loaded = load_named_dataset(key, data)
            dataset_name = _dataset_label(loaded, key)
        elif key == "generic_jsonl":
            raise ValueError(
                "'generic_jsonl' is a CLI label; pass a JSONL path or a list "
                "of Trajectory objects instead"
            )
        elif key == "whowhen_pro_heldout":
            raise ValueError(
                "whowhen_pro_heldout is a frozen split, not a dataset; use "
                "'whowhen_pro_text' with split=..."
            )
        else:
            if data is not None:
                raise ValueError(
                    "data= is only valid with a named benchmark dataset; "
                    "pass the path as the dataset source instead"
                )
            loaded = load_trajectories(source)
            dataset_name = _dataset_label(loaded, Path(source).stem)
    elif isinstance(source, Path):
        if data is not None:
            raise ValueError(
                "data= is only valid with a named benchmark dataset"
            )
        loaded = load_trajectories(source)
        dataset_name = _dataset_label(loaded, source.stem)
    elif isinstance(source, Sequence) and not isinstance(source, str):
        if data is not None:
            raise ValueError(
                "data= is only valid with a named benchmark dataset"
            )
        loaded = list(source)
        if not all(isinstance(item, Trajectory) for item in loaded):
            raise TypeError("dataset sequence must contain only Trajectory objects")
        dataset_name = _dataset_label(loaded, "dataset")
    else:
        raise TypeError(f"unsupported dataset source {type(source).__name__}")

    if split is not None:
        ids = load_split_ids(split)
        loaded = filter_by_ids(loaded, ids)

    return dataset_name, loaded


def _dataset_label(trajectories: Sequence[Trajectory], fallback: str) -> str:
    names = {trajectory.dataset for trajectory in trajectories}
    if not names:
        return fallback
    if len(names) == 1:
        return next(iter(names))
    return "mixed"


def _resolve_config(config: ConfigName | str) -> ConfigName:
    key = config.value if isinstance(config, ConfigName) else config.strip().lower()
    resolved = _SUPPORTED_CONFIGS.get(key)
    if resolved is None:
        supported = ", ".join(sorted(_SUPPORTED_CONFIGS))
        raise ValueError(
            f"unsupported mode/config {config!r}; this release supports {supported}"
        )
    return resolved


def _resolve_provider(
    provider: Provider | str | None, model: str | None
) -> tuple[Provider | None, str]:
    if provider is None:
        return None, model or "stub"

    if isinstance(provider, str):
        key = provider.strip().lower()
        if key in {"stub", "none", "offline"}:
            return None, model or "stub"
        resolved = create_provider(key, model)
        if resolved is None:
            return None, model or key
        return resolved, model or resolved.model

    return provider, model or provider.model


__all__ = [
    "Attribution",
    "Evaluation",
    "attribute",
    "build_report",
    "evaluate",
]
