"""Frozen 1.0 API contract.

These tests are intentionally exact. Adding or removing a public name or a
result field is a deliberate API change and must update this file.
"""

from __future__ import annotations

import inspect
from dataclasses import fields

import casetrace
from casetrace import (
    Attribution,
    Evaluation,
    GroundTruth,
    GroupSummary,
    Metrics,
    PruningInfo,
    RunLog,
    Step,
    SystemsCost,
    Trajectory,
    Verdict,
    attribute,
    build_report,
    evaluate,
)
from casetrace.eval import EvalFailure, EvalOutcome

FROZEN_EXPORTS = {
    "AdapterError",
    "AllAtOnceJudge",
    "Attribution",
    "AttributionError",
    "AttributionResult",
    "BENCHMARK_DATASETS",
    "BinarySearchJudge",
    "Completion",
    "ConfigName",
    "DEFAULT_MODELS",
    "DependencyGraph",
    "Evaluation",
    "GraphEdge",
    "GroundTruth",
    "GroupSummary",
    "Metrics",
    "Provider",
    "ProviderError",
    "PruneResult",
    "PruningInfo",
    "PruningMode",
    "ReferenceIssue",
    "ReferenceValidationError",
    "RetryExhaustedError",
    "RunLog",
    "SplitManifest",
    "Step",
    "StepByStepJudge",
    "StepKind",
    "StepStatus",
    "StructureFirstAttributor",
    "SystemsCost",
    "TraceAdapter",
    "TraceBuilder",
    "Trajectory",
    "Verdict",
    "VerdictType",
    "__version__",
    "attribute",
    "build_graph",
    "build_report",
    "count_tokens",
    "create_provider",
    "evaluate",
    "filter_by_ids",
    "load_controlled_suite",
    "load_named_dataset",
    "load_openai_messages",
    "load_run_logs",
    "load_split_ids",
    "load_trajectories",
    "load_trajectory",
    "load_whowhen_pro",
    "load_whowhen_v1",
    "macro_f1",
    "parse_openai_messages",
    "parse_trajectory",
    "parse_verdict",
    "parse_whowhen_pro",
    "parse_whowhen_v1",
    "prune_trajectory",
    "render_context",
    "score_verdict",
    "select_heldout",
    "step_tokens",
    "summarize",
    "token_bucket",
    "validate_references",
    "write_split_manifest",
}


def test_top_level_exports_are_frozen() -> None:
    assert set(casetrace.__all__) == FROZEN_EXPORTS
    for name in FROZEN_EXPORTS:
        assert hasattr(casetrace, name), name


def test_primary_function_signatures_are_frozen() -> None:
    assert tuple(inspect.signature(attribute).parameters) == (
        "source",
        "config",
        "provider",
        "model",
        "out",
        "max_chars",
        "strict_references",
    )
    assert tuple(inspect.signature(evaluate).parameters) == (
        "source",
        "data",
        "split",
        "config",
        "provider",
        "model",
        "out",
        "limit",
        "resume",
        "overwrite",
        "progress",
        "max_chars",
        "strict_references",
        "continue_on_error",
    )
    assert tuple(inspect.signature(build_report).parameters) == ("inputs", "out")


def test_result_dataclasses_are_frozen() -> None:
    assert tuple(field.name for field in fields(Attribution)) == (
        "trajectory",
        "config",
        "model",
        "result",
        "run_log",
    )
    assert tuple(field.name for field in fields(Evaluation)) == (
        "dataset",
        "config",
        "model",
        "out",
        "outcome",
        "run_logs",
        "overall",
        "by_token_bucket",
        "max_chars",
        "reference_issues",
    )
    assert tuple(field.name for field in fields(EvalOutcome)) == (
        "processed",
        "skipped",
        "written",
        "failed",
        "run_logs",
        "failures",
        "failures_path",
    )
    assert tuple(field.name for field in fields(EvalFailure)) == (
        "trace_id",
        "run_id",
        "dataset",
        "config",
        "model",
        "error",
    )


def test_schema_fields_are_frozen() -> None:
    assert tuple(Step.model_fields) == (
        "index",
        "agent",
        "kind",
        "content",
        "tool_name",
        "tool_input",
        "tool_output",
        "references",
        "status",
        "error_type",
        "metadata",
    )
    assert tuple(Trajectory.model_fields) == (
        "id",
        "dataset",
        "steps",
        "final_output",
        "metadata",
    )
    assert tuple(GroundTruth.model_fields) == (
        "is_clean",
        "agent",
        "step",
        "error_mode",
    )
    assert tuple(Verdict.model_fields) == (
        "verdict",
        "agent",
        "step",
        "error_mode",
        "evidence",
        "confidence",
    )
    assert tuple(Metrics.model_fields) == (
        "agent_match",
        "exact_step_match",
        "within_1_step_match",
        "error_mode_match",
        "joint_all_match",
        "false_alarm",
        "abstained",
    )
    assert tuple(SystemsCost.model_fields) == (
        "llm_calls",
        "judge_input_tokens",
        "judge_output_tokens",
        "cost_usd",
        "cost_basis",
        "parse_failures",
        "latency_ms",
    )
    assert tuple(PruningInfo.model_fields) == (
        "mode",
        "max_chars",
        "truncated_steps",
    )
    assert tuple(RunLog.model_fields) == (
        "run_id",
        "trace_id",
        "dataset",
        "config",
        "model",
        "trace_steps",
        "trace_tokens",
        "token_bucket",
        "pruning",
        "ground_truth",
        "prediction",
        "metrics",
        "systems_cost",
    )
    assert tuple(GroupSummary.model_fields) == (
        "dataset",
        "config",
        "model",
        "token_bucket",
        "pruning_mode",
        "pruning_max_chars",
        "runs",
        "fault_runs",
        "clean_runs",
        "unlabeled_runs",
        "agent_accuracy",
        "exact_step_accuracy",
        "within_1_step_accuracy",
        "error_mode_macro_f1",
        "joint_accuracy",
        "false_alarm_rate",
        "abstention_rate",
        "mean_trace_tokens",
        "mean_judge_input_tokens",
        "p50_latency_ms",
        "p95_latency_ms",
        "total_llm_calls",
        "parse_failures",
        "total_cost_usd",
        "cost_basis",
    )
