from __future__ import annotations

import pytest

from casetrace.benchmark import compare, pair_runs, render_stats_markdown
from casetrace.schemas import (
    ConfigName,
    GroundTruth,
    Metrics,
    RunLog,
    SystemsCost,
    Verdict,
    VerdictType,
)


def _fault_log(
    trace_id: str,
    config: ConfigName,
    *,
    exact: bool = True,
    agent: bool = True,
    parse_failures: int = 0,
    input_tokens: int = 100,
    cost_basis: str = "free_tier",
    cost_usd: float = 0.0,
) -> RunLog:
    joint = exact and agent
    return RunLog(
        run_id=f"{trace_id}:{config.value}",
        trace_id=trace_id,
        dataset="demo",
        config=config,
        model="judge",
        ground_truth=GroundTruth(
            agent="planner",
            step=1,
            error_mode="bad_plan",
        ),
        prediction=Verdict(
            verdict=VerdictType.FAULT,
            agent="planner" if agent else "executor",
            step=1 if exact else 5,
            error_mode="bad_plan",
            confidence=0.8,
        ),
        metrics=Metrics(
            agent_match=agent,
            exact_step_match=exact,
            within_1_step_match=exact,
            error_mode_match=True,
            joint_all_match=joint,
            false_alarm=False,
            abstained=False,
        ),
        systems_cost=SystemsCost(
            llm_calls=1,
            judge_input_tokens=input_tokens,
            judge_output_tokens=10,
            cost_usd=cost_usd,
            cost_basis=cost_basis,
            parse_failures=parse_failures,
            latency_ms=100,
        ),
    )


def _clean_log(
    trace_id: str,
    config: ConfigName,
    *,
    false_alarm: bool,
) -> RunLog:
    return RunLog(
        run_id=f"{trace_id}:{config.value}",
        trace_id=trace_id,
        dataset="demo_clean",
        config=config,
        model="judge",
        ground_truth=GroundTruth(is_clean=True),
        prediction=Verdict(
            verdict=VerdictType.FAULT
            if false_alarm
            else VerdictType.NO_FAULT,
            confidence=0.8,
        ),
        metrics=Metrics(
            joint_all_match=not false_alarm,
            false_alarm=false_alarm,
            abstained=False,
        ),
        systems_cost=SystemsCost(
            llm_calls=1,
            judge_input_tokens=100,
            judge_output_tokens=10,
            latency_ms=100,
        ),
    )


def test_pair_runs_and_paired_bootstrap() -> None:
    logs = [
        _fault_log("t1", ConfigName.ALL_AT_ONCE, exact=True),
        _fault_log("t1", ConfigName.STRUCTURE_FIRST, exact=False),
        _fault_log("t2", ConfigName.ALL_AT_ONCE, exact=True),
        _fault_log("t2", ConfigName.STRUCTURE_FIRST, exact=True),
    ]

    stats = compare(logs, iterations=50, seed=1)

    assert len(stats) == 1
    comparison = stats[0]
    assert comparison.dataset == "demo"
    assert comparison.pairs == 2
    metrics = {metric.metric: metric for metric in comparison.metrics}
    exact = metrics["exact_step_accuracy"]
    assert exact.baseline == 1.0
    assert exact.treatment == 0.5
    assert exact.delta == -0.5
    assert exact.n == 2
    assert exact.delta_low is not None
    assert exact.delta_high is not None


def test_pair_runs_rejects_missing_counterpart() -> None:
    logs = [_fault_log("t1", ConfigName.ALL_AT_ONCE)]

    with pytest.raises(ValueError, match="missing a baseline/treatment pair"):
        pair_runs(logs)


def test_pair_runs_can_ignore_unpaired_traces() -> None:
    logs = [
        _fault_log("baseline-only", ConfigName.ALL_AT_ONCE),
        _fault_log("treatment-only", ConfigName.STRUCTURE_FIRST),
    ]

    comparisons = pair_runs(logs, require_pairs=False)

    assert comparisons == ()


def test_clean_false_alarm_metric_uses_clean_runs_only() -> None:
    logs = [
        _clean_log("c1", ConfigName.ALL_AT_ONCE, false_alarm=False),
        _clean_log("c1", ConfigName.STRUCTURE_FIRST, false_alarm=True),
    ]

    stats = compare(logs, iterations=20, seed=2)
    metrics = {metric.metric: metric for metric in stats[0].metrics}
    false_alarm = metrics["false_alarm_rate"]

    assert false_alarm.baseline == 0.0
    assert false_alarm.treatment == 1.0
    assert false_alarm.delta == 1.0
    assert false_alarm.n == 1


def test_parse_failure_rate_is_per_run() -> None:
    logs = [
        _fault_log("t1", ConfigName.ALL_AT_ONCE, parse_failures=0),
        _fault_log("t1", ConfigName.STRUCTURE_FIRST, parse_failures=2),
        _fault_log("t2", ConfigName.ALL_AT_ONCE, parse_failures=0),
        _fault_log("t2", ConfigName.STRUCTURE_FIRST, parse_failures=0),
    ]

    stats = compare(logs, iterations=20, seed=3)
    metrics = {metric.metric: metric for metric in stats[0].metrics}
    parse_rate = metrics["parse_failure_run_rate"]

    assert parse_rate.baseline == 0.0
    assert parse_rate.treatment == 0.5
    assert parse_rate.delta == 0.5


def test_trace_id_falls_back_to_run_id() -> None:
    baseline = _fault_log("legacy", ConfigName.ALL_AT_ONCE).model_copy(
        update={"trace_id": ""}
    )
    treatment = _fault_log("legacy", ConfigName.STRUCTURE_FIRST).model_copy(
        update={"trace_id": ""}
    )

    comparisons = pair_runs([baseline, treatment])

    assert len(comparisons) == 1
    assert comparisons[0].pairs[0].trace_id == "legacy"


def test_render_stats_markdown_contains_comparison() -> None:
    logs = [
        _fault_log("t1", ConfigName.ALL_AT_ONCE),
        _fault_log("t1", ConfigName.STRUCTURE_FIRST),
    ]

    markdown = render_stats_markdown(compare(logs, iterations=20, seed=4))

    assert "# CaseTrace paired benchmark statistics" in markdown
    assert "## demo" in markdown
    assert "exact_step_accuracy" in markdown
    assert "95% CI" in markdown


def test_compare_rejects_same_config() -> None:
    logs = [_fault_log("t1", ConfigName.ALL_AT_ONCE)]

    with pytest.raises(ValueError, match="must differ"):
        compare(
            logs,
            baseline="all_at_once",
            treatment="all_at_once",
        )
