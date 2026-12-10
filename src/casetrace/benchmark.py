"""Paired benchmark statistics and confidence intervals.

The module is intentionally independent of the CLI. ``scripts/benchmark_stats.py``
is a thin wrapper that adds run manifests, prompt hashes, and file checksums.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .schemas import ConfigName, RunLog

MetricKind = Literal["rate", "usd", "tokens", "ms", "calls"]


@dataclass(frozen=True)
class RunPair:
    """The same trace evaluated by the baseline and treatment configs."""

    trace_id: str
    baseline: RunLog
    treatment: RunLog


@dataclass(frozen=True)
class Comparison:
    """All paired traces for one dataset/model/pruning combination."""

    dataset: str
    model: str
    baseline_config: str
    treatment_config: str
    pruning: str
    pairs: tuple[RunPair, ...]


@dataclass(frozen=True)
class SystemTotals:
    """Aggregate system accounting for one side of a comparison."""

    llm_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: int
    parse_failures: int
    cost_usd: float
    cost_bases: tuple[str, ...]


@dataclass(frozen=True)
class MetricStats:
    """Point estimates and 95% bootstrap intervals for one metric."""

    metric: str
    kind: MetricKind
    baseline: float | None
    baseline_low: float | None
    baseline_high: float | None
    treatment: float | None
    treatment_low: float | None
    treatment_high: float | None
    delta: float | None
    delta_low: float | None
    delta_high: float | None
    n: int


@dataclass(frozen=True)
class ComparisonStats:
    """Bootstrap statistics and totals for one paired comparison."""

    dataset: str
    model: str
    baseline_config: str
    treatment_config: str
    pruning: str
    pairs: int
    metrics: tuple[MetricStats, ...]
    baseline_totals: SystemTotals
    treatment_totals: SystemTotals


@dataclass(frozen=True)
class MetricSpec:
    """One metric plus the per-run value it extracts."""

    name: str
    kind: MetricKind
    value: Callable[[RunLog], float | None]


def _is_labeled(log: RunLog) -> bool:
    ground_truth = log.ground_truth
    return (
        ground_truth.is_clean
        or ground_truth.agent is not None
        or ground_truth.step is not None
        or ground_truth.error_mode is not None
    )


def _agent_value(log: RunLog) -> float | None:
    if not _is_labeled(log) or log.ground_truth.is_clean:
        return None
    if log.ground_truth.agent is None:
        return None
    return 1.0 if log.metrics.agent_match else 0.0


def _exact_step_value(log: RunLog) -> float | None:
    if not _is_labeled(log) or log.ground_truth.is_clean:
        return None
    return 1.0 if log.metrics.exact_step_match else 0.0


def _within_one_value(log: RunLog) -> float | None:
    if not _is_labeled(log) or log.ground_truth.is_clean:
        return None
    return 1.0 if log.metrics.within_1_step_match else 0.0


def _joint_value(log: RunLog) -> float | None:
    if not _is_labeled(log) or log.metrics.joint_all_match is None:
        return None
    return 1.0 if log.metrics.joint_all_match else 0.0


def _abstention_value(log: RunLog) -> float | None:
    if not _is_labeled(log):
        return None
    return 1.0 if log.metrics.abstained else 0.0


def _false_alarm_value(log: RunLog) -> float | None:
    if not _is_labeled(log) or not log.ground_truth.is_clean:
        return None
    return 1.0 if log.metrics.false_alarm else 0.0


def _parse_failure_value(log: RunLog) -> float | None:
    return 1.0 if log.systems_cost.parse_failures > 0 else 0.0


def _input_tokens_value(log: RunLog) -> float | None:
    return float(log.systems_cost.judge_input_tokens)


def _latency_value(log: RunLog) -> float | None:
    return float(log.systems_cost.latency_ms)


def _llm_calls_value(log: RunLog) -> float | None:
    return float(log.systems_cost.llm_calls)


def _cost_value(log: RunLog) -> float | None:
    if log.systems_cost.cost_basis in {"unknown", "not_applicable"}:
        return None
    return log.systems_cost.cost_usd


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("agent_accuracy", "rate", _agent_value),
    MetricSpec("exact_step_accuracy", "rate", _exact_step_value),
    MetricSpec("within_1_step_accuracy", "rate", _within_one_value),
    MetricSpec("joint_accuracy", "rate", _joint_value),
    MetricSpec("abstention_rate", "rate", _abstention_value),
    MetricSpec("false_alarm_rate", "rate", _false_alarm_value),
    MetricSpec("parse_failure_run_rate", "rate", _parse_failure_value),
    MetricSpec("mean_judge_input_tokens", "tokens", _input_tokens_value),
    MetricSpec("mean_latency_ms", "ms", _latency_value),
    MetricSpec("mean_llm_calls", "calls", _llm_calls_value),
    MetricSpec("mean_cost_usd", "usd", _cost_value),
)


def _config_name(value: ConfigName | str) -> ConfigName:
    if isinstance(value, ConfigName):
        return value
    try:
        return ConfigName(value.strip().lower())
    except ValueError as exc:
        raise ValueError(f"unknown config {value!r}") from exc


def _trace_id(log: RunLog) -> str:
    if log.trace_id:
        return log.trace_id
    suffix = f":{log.config.value}"
    index = log.run_id.rfind(suffix)
    return log.run_id[:index] if index >= 0 else log.run_id


def _pair_key(log: RunLog) -> tuple[str, str, str, str, int | None]:
    return (
        log.dataset,
        log.model,
        _trace_id(log),
        log.pruning.mode.value,
        log.pruning.max_chars,
    )


def pair_runs(
    run_logs: Iterable[RunLog],
    *,
    baseline: ConfigName | str = ConfigName.ALL_AT_ONCE,
    treatment: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    require_pairs: bool = True,
) -> tuple[Comparison, ...]:
    """Pair baseline and treatment logs for the same trace.

    Pairing includes dataset, model, trace ID, and pruning policy. A missing
    counterpart is an error by default because silently dropping traces would
    bias the comparison.
    """

    baseline_config = _config_name(baseline)
    treatment_config = _config_name(treatment)
    if baseline_config == treatment_config:
        raise ValueError("baseline and treatment configs must differ")

    baseline_logs: dict[tuple[str, str, str, str, int | None], RunLog] = {}
    treatment_logs: dict[tuple[str, str, str, str, int | None], RunLog] = {}
    for log in run_logs:
        if log.config == baseline_config:
            baseline_logs[_pair_key(log)] = log
        elif log.config == treatment_config:
            treatment_logs[_pair_key(log)] = log

    all_keys = sorted(
        set(baseline_logs) | set(treatment_logs),
        key=lambda key: (
            key[0],
            key[1],
            key[2],
            key[3],
            -1 if key[4] is None else key[4],
        ),
    )
    missing = [
        key
        for key in all_keys
        if key not in baseline_logs or key not in treatment_logs
    ]
    if require_pairs and missing:
        preview = ", ".join(
            f"{key[0]}/{key[1]}/{key[2]}" for key in missing[:3]
        )
        raise ValueError(
            f"{len(missing)} trace(s) missing a baseline/treatment pair: {preview}"
        )

    grouped: dict[
        tuple[str, str, str, str, str],
        list[RunPair],
    ] = defaultdict(list)
    for key in all_keys:
        if key not in baseline_logs or key not in treatment_logs:
            continue
        baseline_log = baseline_logs[key]
        treatment_log = treatment_logs[key]
        dataset, model, trace_id, mode, max_chars = key
        pruning = mode if max_chars is None else f"{mode}@{max_chars}"
        grouped[
            (
                dataset,
                model,
                baseline_config.value,
                treatment_config.value,
                pruning,
            )
        ].append(
            RunPair(
                trace_id=trace_id,
                baseline=baseline_log,
                treatment=treatment_log,
            )
        )

    comparisons = [
        Comparison(
            dataset=dataset,
            model=model,
            baseline_config=baseline_config.value,
            treatment_config=treatment_config.value,
            pruning=pruning,
            pairs=tuple(
                sorted(pairs, key=lambda pair: pair.trace_id)
            ),
        )
        for (dataset, model, _, _, pruning), pairs in grouped.items()
    ]
    comparisons.sort(
        key=lambda item: (item.dataset, item.model, item.pruning)
    )
    return tuple(comparisons)


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _bootstrap_metric(
    pairs: Sequence[RunPair],
    spec: MetricSpec,
    *,
    iterations: int,
    seed: int,
) -> MetricStats:
    valid = [
        pair
        for pair in pairs
        if spec.value(pair.baseline) is not None
        and spec.value(pair.treatment) is not None
    ]
    if not valid:
        return MetricStats(
            metric=spec.name,
            kind=spec.kind,
            baseline=None,
            baseline_low=None,
            baseline_high=None,
            treatment=None,
            treatment_low=None,
            treatment_high=None,
            delta=None,
            delta_low=None,
            delta_high=None,
            n=0,
        )

    baseline_values = [spec.value(pair.baseline) or 0.0 for pair in valid]
    treatment_values = [spec.value(pair.treatment) or 0.0 for pair in valid]
    baseline_point = _mean(baseline_values)
    treatment_point = _mean(treatment_values)
    delta_point = (
        None
        if baseline_point is None or treatment_point is None
        else treatment_point - baseline_point
    )

    rng = random.Random(seed)
    baseline_samples: list[float] = []
    treatment_samples: list[float] = []
    delta_samples: list[float] = []
    size = len(valid)
    for _ in range(max(1, iterations)):
        indices = [rng.randrange(size) for _ in range(size)]
        baseline_mean = (
            sum(baseline_values[index] for index in indices) / size
        )
        treatment_mean = (
            sum(treatment_values[index] for index in indices) / size
        )
        baseline_samples.append(baseline_mean)
        treatment_samples.append(treatment_mean)
        delta_samples.append(treatment_mean - baseline_mean)

    baseline_samples.sort()
    treatment_samples.sort()
    delta_samples.sort()
    return MetricStats(
        metric=spec.name,
        kind=spec.kind,
        baseline=baseline_point,
        baseline_low=_percentile(baseline_samples, 0.025),
        baseline_high=_percentile(baseline_samples, 0.975),
        treatment=treatment_point,
        treatment_low=_percentile(treatment_samples, 0.025),
        treatment_high=_percentile(treatment_samples, 0.975),
        delta=delta_point,
        delta_low=_percentile(delta_samples, 0.025),
        delta_high=_percentile(delta_samples, 0.975),
        n=size,
    )


def _totals(logs: Sequence[RunLog]) -> SystemTotals:
    return SystemTotals(
        llm_calls=sum(log.systems_cost.llm_calls for log in logs),
        input_tokens=sum(log.systems_cost.judge_input_tokens for log in logs),
        output_tokens=sum(log.systems_cost.judge_output_tokens for log in logs),
        latency_ms=sum(log.systems_cost.latency_ms for log in logs),
        parse_failures=sum(log.systems_cost.parse_failures for log in logs),
        cost_usd=sum(log.systems_cost.cost_usd for log in logs),
        cost_bases=tuple(
            sorted({log.systems_cost.cost_basis for log in logs})
        ),
    )


def compare(
    run_logs: Iterable[RunLog],
    *,
    baseline: ConfigName | str = ConfigName.ALL_AT_ONCE,
    treatment: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    iterations: int = 10_000,
    seed: int = 42,
    require_pairs: bool = True,
) -> tuple[ComparisonStats, ...]:
    """Compute paired bootstrap statistics for every dataset/model group."""

    if iterations <= 0:
        raise ValueError("iterations must be positive")
    comparisons = pair_runs(
        run_logs,
        baseline=baseline,
        treatment=treatment,
        require_pairs=require_pairs,
    )
    return tuple(
        ComparisonStats(
            dataset=comparison.dataset,
            model=comparison.model,
            baseline_config=comparison.baseline_config,
            treatment_config=comparison.treatment_config,
            pruning=comparison.pruning,
            pairs=len(comparison.pairs),
            metrics=tuple(
                _bootstrap_metric(
                    comparison.pairs,
                    spec,
                    iterations=iterations,
                    seed=seed,
                )
                for spec in METRICS
            ),
            baseline_totals=_totals(
                [pair.baseline for pair in comparison.pairs]
            ),
            treatment_totals=_totals(
                [pair.treatment for pair in comparison.pairs]
            ),
        )
        for comparison in comparisons
    )


def _format_value(value: float | None, kind: MetricKind) -> str:
    if value is None:
        return "n/a"
    if kind == "rate":
        return f"{100.0 * value:.1f}%"
    if kind == "usd":
        return f"${value:.4f}"
    if kind == "tokens":
        return f"{value:.0f}"
    if kind == "ms":
        return f"{value:.0f}"
    return f"{value:.2f}"


def _format_delta(value: float | None, kind: MetricKind) -> str:
    if value is None:
        return "n/a"
    if kind == "rate":
        return f"{100.0 * value:+.1f} pp"
    if kind == "usd":
        return f"{value:+.4f}"
    if kind in {"tokens", "ms"}:
        return f"{value:+.0f}"
    return f"{value:+.2f}"


def _cost_total(totals: SystemTotals) -> str:
    bases = set(totals.cost_bases)
    if "unknown" in bases:
        return "n/a"
    if "not_applicable" in bases:
        return "—"
    if len(bases) > 1:
        return f"${totals.cost_usd:.4f}*"
    return f"${totals.cost_usd:.4f}"


def render_stats_markdown(stats: Sequence[ComparisonStats]) -> str:
    """Render paired bootstrap statistics as Markdown."""

    lines = [
        "# CaseTrace paired benchmark statistics",
        "",
        "Rates are per-trace means. Confidence intervals are 95% percentile",
        "bootstrap intervals over paired traces. `n` is the number of traces with",
        "a defined value for that metric (clean controls have no exact-step label).",
        "",
        "A delta is `treatment - baseline`; positive is better for accuracy and",
        "negative is better for false-alarm rate, cost, tokens, latency, calls,",
        "and parse failures.",
        "",
    ]
    if not stats:
        lines.append("No paired comparisons found.")
        return "\n".join(lines) + "\n"

    for comparison in stats:
        lines.extend(
            [
                f"## {comparison.dataset}",
                "",
                f"- Model: `{comparison.model}`",
                f"- Baseline: `{comparison.baseline_config}`",
                f"- Treatment: `{comparison.treatment_config}`",
                f"- Pruning: `{comparison.pruning}`",
                f"- Paired traces: {comparison.pairs}",
                "",
                "| metric | n | baseline | 95% CI | treatment | 95% CI | delta | 95% CI |",
                "| --- | ---: | ---: | --- | ---: | --- | ---: | --- |",
            ]
        )
        for metric in comparison.metrics:
            lines.append(
                "| "
                + " | ".join(
                    [
                        metric.metric,
                        str(metric.n),
                        _format_value(metric.baseline, metric.kind),
                        _format_interval(
                            metric.baseline_low,
                            metric.baseline_high,
                            metric.kind,
                        ),
                        _format_value(metric.treatment, metric.kind),
                        _format_interval(
                            metric.treatment_low,
                            metric.treatment_high,
                            metric.kind,
                        ),
                        _format_delta(metric.delta, metric.kind),
                        _format_interval(
                            metric.delta_low,
                            metric.delta_high,
                            metric.kind,
                            delta=True,
                        ),
                    ]
                )
                + " |"
            )

        lines.extend(
            [
                "",
                "| config | runs | llm calls | input tok | output tok | "
                "latency s | parse fail | cost |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| "
                + " | ".join(
                    [
                        comparison.baseline_config,
                        str(comparison.pairs),
                        str(comparison.baseline_totals.llm_calls),
                        str(comparison.baseline_totals.input_tokens),
                        str(comparison.baseline_totals.output_tokens),
                        f"{comparison.baseline_totals.latency_ms / 1000.0:.1f}",
                        str(comparison.baseline_totals.parse_failures),
                        _cost_total(comparison.baseline_totals),
                    ]
                )
                + " |",
                "| "
                + " | ".join(
                    [
                        comparison.treatment_config,
                        str(comparison.pairs),
                        str(comparison.treatment_totals.llm_calls),
                        str(comparison.treatment_totals.input_tokens),
                        str(comparison.treatment_totals.output_tokens),
                        f"{comparison.treatment_totals.latency_ms / 1000.0:.1f}",
                        str(comparison.treatment_totals.parse_failures),
                        _cost_total(comparison.treatment_totals),
                    ]
                )
                + " |",
                "",
            ]
        )

    lines.extend(
        [
            "`*` marks a mixed cost basis. `n/a` means no configured price; token and",
            "call counts remain exact. Set `CASETRACE_PRICING_FILE` to supply contract",
            "prices.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _format_interval(
    low: float | None,
    high: float | None,
    kind: MetricKind,
    *,
    delta: bool = False,
) -> str:
    if low is None or high is None:
        return "n/a"
    formatter = _format_delta if delta else _format_value
    return f"{formatter(low, kind)} to {formatter(high, kind)}"


__all__ = [
    "METRICS",
    "Comparison",
    "ComparisonStats",
    "MetricSpec",
    "MetricStats",
    "RunPair",
    "SystemTotals",
    "compare",
    "pair_runs",
    "render_stats_markdown",
]
