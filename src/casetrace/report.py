"""Aggregate protocol run logs into deterministic Markdown/JSON summaries."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from .metrics import macro_f1
from .schemas import RunLog

_CONFIG_ORDER = {
    "all_at_once": 0,
    "binary_search": 1,
    "step_by_step": 2,
    "structure_first": 3,
    "structure_first_abstain": 4,
}
_BUCKET_ORDER = {
    "all": 0,
    "short_lt_3k": 1,
    "medium_3k_12k": 2,
    "long_gte_12k": 3,
}


class GroupSummary(BaseModel):
    """Aggregated metrics for one dataset/config/model/(bucket) group."""

    model_config = ConfigDict(extra="ignore")

    dataset: str
    config: str
    model: str
    token_bucket: str = "all"
    pruning_mode: str = "unknown"
    pruning_max_chars: int | None = None
    runs: int = 0
    fault_runs: int = 0
    clean_runs: int = 0
    unlabeled_runs: int = 0
    agent_accuracy: float | None = None
    exact_step_accuracy: float | None = None
    within_1_step_accuracy: float | None = None
    error_mode_macro_f1: float | None = None
    joint_accuracy: float | None = None
    false_alarm_rate: float | None = None
    abstention_rate: float = 0.0
    mean_trace_tokens: float = 0.0
    mean_judge_input_tokens: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_llm_calls: int = 0
    parse_failures: int = 0
    total_cost_usd: float = 0.0
    cost_basis: str = "unknown"


def load_run_logs(inputs: str | Path | Sequence[str | Path]) -> list[RunLog]:
    """Load run logs from a file or from every ``*.jsonl`` under a directory.

    Duplicate ``(dataset, run_id, model)`` records keep the last occurrence and
    the result is sorted for stable reports.
    """

    paths: list[Path] = []
    if isinstance(inputs, (str, Path)):
        candidates = [Path(inputs)]
    else:
        candidates = [Path(item) for item in inputs]

    for candidate in candidates:
        if candidate.is_dir():
            paths.extend(sorted(candidate.rglob("*.jsonl")))
        else:
            paths.append(candidate)

    records: dict[tuple[str, str, str], RunLog] = {}
    for path in paths:
        if not path.exists():
            raise ValueError(f"run log not found: {path}")
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                record = RunLog.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"invalid run log at {path}:{line_number}: {exc}"
                ) from exc
            records[(record.dataset, record.run_id, record.model)] = record

    return sorted(
        records.values(),
        key=lambda record: (
            record.dataset,
            _CONFIG_ORDER.get(record.config.value, 99),
            record.model,
            record.run_id,
        ),
    )


def summarize(
    run_logs: Iterable[RunLog], *, by_bucket: bool = False
) -> list[GroupSummary]:
    """Aggregate run logs overall or split by token bucket and pruning policy."""

    groups: dict[tuple[str, str, str, str, str], list[RunLog]] = defaultdict(list)
    for run_log in run_logs:
        bucket = run_log.token_bucket if by_bucket else "all"
        pruning_key = _pruning_key(run_log)
        key = (
            run_log.dataset,
            run_log.config.value,
            run_log.model,
            bucket,
            pruning_key,
        )
        groups[key].append(run_log)

    summaries = [
        _summarize_group(dataset, config, model, bucket, logs)
        for (dataset, config, model, bucket, _), logs in groups.items()
    ]
    summaries.sort(
        key=lambda item: (
            item.dataset,
            _CONFIG_ORDER.get(item.config, 99),
            item.model,
            _BUCKET_ORDER.get(item.token_bucket, 99),
            item.pruning_mode,
            item.pruning_max_chars if item.pruning_max_chars is not None else -1,
        )
    )
    return summaries


def build_report_markdown(run_logs: Iterable[RunLog]) -> str:
    """Render the full results report from run logs."""

    records = list(run_logs)
    overall = summarize(records, by_bucket=False)
    buckets = summarize(records, by_bucket=True)

    lines = ["# CaseTrace results", ""]
    if not overall:
        lines.append("No run logs found.")
        return "\n".join(lines) + "\n"

    if any(summary.model == "stub" for summary in overall):
        lines.extend(
            [
                "> **Demo rows:** `model=stub` is the offline demo judge, not a model.",
                "> Do not read these rows as benchmark results.",
                "",
            ]
        )

    lines.extend(["## Accuracy", ""])
    lines.append(
        _table(
            [
                "dataset",
                "config",
                "model",
                "pruning",
                "runs",
                "fault",
                "clean",
                "unlabeled",
                "agent",
                "exact",
                "within-1",
                "mode F1",
                "joint",
                "false alarm",
                "abstain",
            ],
            [
                [
                    summary.dataset,
                    summary.config,
                    summary.model,
                    _pruning_label(summary),
                    str(summary.runs),
                    str(summary.fault_runs),
                    str(summary.clean_runs),
                    str(summary.unlabeled_runs),
                    _pct(summary.agent_accuracy),
                    _pct(summary.exact_step_accuracy),
                    _pct(summary.within_1_step_accuracy),
                    _pct(summary.error_mode_macro_f1),
                    _pct(summary.joint_accuracy),
                    _pct(summary.false_alarm_rate),
                    _pct(summary.abstention_rate),
                ]
                for summary in overall
            ],
        )
    )

    lines.extend(["", "## Cost and latency", ""])
    lines.append(
        _table(
            [
                "dataset",
                "config",
                "model",
                "pruning",
                "runs",
                "trace tok",
                "judge tok",
                "p50 ms",
                "p95 ms",
                "llm calls",
                "parse fail",
                "cost USD",
            ],
            [
                [
                    summary.dataset,
                    summary.config,
                    summary.model,
                    _pruning_label(summary),
                    str(summary.runs),
                    f"{summary.mean_trace_tokens:.0f}",
                    f"{summary.mean_judge_input_tokens:.0f}",
                    f"{summary.p50_latency_ms:.0f}",
                    f"{summary.p95_latency_ms:.0f}",
                    str(summary.total_llm_calls),
                    str(summary.parse_failures),
                    _cost_cell(summary),
                ]
                for summary in overall
            ],
        )
    )

    if any(
        summary.cost_basis in {"unknown", "mixed"} for summary in overall
    ):
        lines.extend(
            [
                "",
                "> **Cost basis:** `n/a` means the model has no configured price; "
                "the token counts are still exact. Set `CASETRACE_PRICING_FILE` "
                "to supply contract prices.",
            ]
        )

    reduction_rows = _token_reduction_rows(overall)
    if reduction_rows:
        lines.extend(["", "## Structure-first token reduction", ""])
        lines.append(
            _table(
                [
                    "dataset",
                    "model",
                    "structure pruning",
                    "all-at-once tok",
                    "structure-first tok",
                    "delta",
                    "reduction",
                ],
                reduction_rows,
            )
        )

    if buckets:
        lines.extend(["", "## By token bucket", ""])
        lines.append(
            _table(
                [
                    "dataset",
                    "config",
                    "model",
                    "pruning",
                    "bucket",
                    "runs",
                    "exact",
                    "false alarm",
                    "judge tok",
                ],
                [
                    [
                        summary.dataset,
                        summary.config,
                        summary.model,
                        _pruning_label(summary),
                        summary.token_bucket,
                        str(summary.runs),
                        _pct(summary.exact_step_accuracy),
                        _pct(summary.false_alarm_rate),
                        f"{summary.mean_judge_input_tokens:.0f}",
                    ]
                    for summary in buckets
                ],
            )
        )

    return "\n".join(lines) + "\n"


def _pruning_key(run_log: RunLog) -> str:
    max_chars = run_log.pruning.max_chars
    return f"{run_log.pruning.mode.value}:{max_chars if max_chars is not None else '-'}"


def _pruning_label(summary: GroupSummary) -> str:
    if summary.pruning_max_chars is None:
        return summary.pruning_mode
    return f"{summary.pruning_mode}@{summary.pruning_max_chars}"


def _summarize_group(
    dataset: str,
    config: str,
    model: str,
    bucket: str,
    logs: Sequence[RunLog],
) -> GroupSummary:
    labeled = [log for log in logs if _is_labeled(log)]
    faults = [log for log in labeled if not log.ground_truth.is_clean]
    cleans = [log for log in labeled if log.ground_truth.is_clean]
    latencies = [float(log.systems_cost.latency_ms) for log in logs]
    mode_pairs = [
        (log.prediction.error_mode, log.ground_truth.error_mode)
        for log in faults
        if log.ground_truth.error_mode is not None
    ]
    joint_flags = [
        log.metrics.joint_all_match
        for log in labeled
        if log.metrics.joint_all_match is not None
    ]
    first = logs[0]
    cost_bases = sorted({log.systems_cost.cost_basis for log in logs})
    cost_basis = (
        cost_bases[0] if len(cost_bases) == 1 else "mixed" if cost_bases else "unknown"
    )

    return GroupSummary(
        dataset=dataset,
        config=config,
        model=model,
        token_bucket=bucket,
        pruning_mode=first.pruning.mode.value,
        pruning_max_chars=first.pruning.max_chars,
        runs=len(logs),
        fault_runs=len(faults),
        clean_runs=len(cleans),
        unlabeled_runs=len(logs) - len(labeled),
        agent_accuracy=_mean(
            [
                1.0 if log.metrics.agent_match else 0.0
                for log in faults
                if log.ground_truth.agent is not None
            ]
        ),
        exact_step_accuracy=_mean(
            [1.0 if log.metrics.exact_step_match else 0.0 for log in faults]
        ),
        within_1_step_accuracy=_mean(
            [1.0 if log.metrics.within_1_step_match else 0.0 for log in faults]
        ),
        error_mode_macro_f1=macro_f1(mode_pairs) if mode_pairs else None,
        joint_accuracy=_mean([1.0 if flag else 0.0 for flag in joint_flags]),
        false_alarm_rate=_mean(
            [1.0 if log.metrics.false_alarm else 0.0 for log in cleans]
        ),
        abstention_rate=_mean(
            [1.0 if log.metrics.abstained else 0.0 for log in logs]
        )
        or 0.0,
        mean_trace_tokens=_mean([float(log.trace_tokens) for log in logs]) or 0.0,
        mean_judge_input_tokens=_mean(
            [float(log.systems_cost.judge_input_tokens) for log in logs]
        )
        or 0.0,
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_llm_calls=sum(log.systems_cost.llm_calls for log in logs),
        parse_failures=sum(log.systems_cost.parse_failures for log in logs),
        total_cost_usd=sum(log.systems_cost.cost_usd for log in logs),
        cost_basis=cost_basis,
    )


def _is_labeled(run_log: RunLog) -> bool:
    """A log is scored when it has a clean marker or a usable fault label.

    Who&When Pro single-agent traces have ``agent: null`` but still carry a
    decisive step and error mode, so a null agent alone is not unlabeled.
    """

    ground_truth = run_log.ground_truth
    return (
        ground_truth.is_clean
        or ground_truth.agent is not None
        or ground_truth.step is not None
        or ground_truth.error_mode is not None
    )


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    return ordered[lower] * (upper - rank) + ordered[upper] * (rank - lower)


def _token_reduction_rows(
    summaries: Sequence[GroupSummary],
) -> list[list[str]]:
    baseline_lookup = {
        (summary.dataset, summary.model): summary
        for summary in summaries
        if summary.token_bucket == "all"
        and summary.config == "all_at_once"
        and summary.pruning_mode == "lossless"
    }
    structured = [
        summary
        for summary in summaries
        if summary.token_bucket == "all" and summary.config == "structure_first"
    ]
    rows: list[list[str]] = []
    for summary in structured:
        baseline = baseline_lookup.get((summary.dataset, summary.model))
        if baseline is None:
            continue
        if (
            baseline.mean_judge_input_tokens <= 0
            or summary.mean_judge_input_tokens <= 0
        ):
            continue
        delta = (
            baseline.mean_judge_input_tokens - summary.mean_judge_input_tokens
        )
        reduction = 100.0 * delta / baseline.mean_judge_input_tokens
        rows.append(
            [
                summary.dataset,
                summary.model,
                _pruning_label(summary),
                f"{baseline.mean_judge_input_tokens:.0f}",
                f"{summary.mean_judge_input_tokens:.0f}",
                f"{delta:+.0f}",
                f"{reduction:+.1f}%",
            ]
        )
    return rows


def _cost_cell(summary: GroupSummary) -> str:
    if summary.cost_basis == "unknown":
        return "n/a"
    if summary.cost_basis == "mixed":
        return f"${summary.total_cost_usd:.4f}*"
    if summary.cost_basis == "not_applicable":
        return "—"
    return f"${summary.total_cost_usd:.4f}"


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * value:.1f}%"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(" --- " for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


__all__ = [
    "GroupSummary",
    "build_report_markdown",
    "load_run_logs",
    "summarize",
]
