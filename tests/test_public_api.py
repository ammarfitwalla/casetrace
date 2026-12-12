import json
from pathlib import Path

import pytest

import casetrace
from casetrace import (
    AdapterError,
    Attribution,
    Completion,
    ConfigName,
    Evaluation,
    ProviderError,
    ReferenceValidationError,
    Trajectory,
    VerdictType,
    attribute,
    build_report,
    evaluate,
    load_controlled_suite,
    load_trajectory,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FAULT = EXAMPLES / "sample_fault_trace.jsonl"


def test_curated_namespace_is_exported() -> None:
    expected = {
        "AdapterError",
        "Attribution",
        "AttributionError",
        "ConfigName",
        "Evaluation",
        "ProviderError",
        "ReferenceIssue",
        "ReferenceValidationError",
        "RetryExhaustedError",
        "Trajectory",
        "Verdict",
        "VerdictType",
        "AllAtOnceJudge",
        "BinarySearchJudge",
        "StepByStepJudge",
        "attribute",
        "build_report",
        "evaluate",
        "load_controlled_suite",
        "load_named_dataset",
        "load_split_ids",
        "load_trajectory",
        "load_whowhen_pro",
        "load_whowhen_v1",
        "parse_trajectory",
        "parse_whowhen_pro",
        "parse_whowhen_v1",
        "select_heldout",
    }
    assert expected <= set(casetrace.__all__)
    for name in expected:
        assert hasattr(casetrace, name)
    assert casetrace.__version__ == "1.0.0"


def test_attribute_from_path_is_in_memory() -> None:
    attribution = attribute(FAULT)

    assert isinstance(attribution, Attribution)
    assert attribution.config is ConfigName.STRUCTURE_FIRST
    assert attribution.model == "stub"
    assert attribution.verdict.verdict is VerdictType.FAULT
    assert attribution.verdict.agent == "tool_executor"
    assert attribution.run_log is None
    assert attribution.original_tokens >= attribution.pruned_tokens
    assert attribution.max_chars is None
    assert attribution.truncated_steps == ()
    assert attribution.saved_tokens == 0
    assert attribution.reference_issues == ()

    payload = attribution.to_dict()
    assert payload["trace_id"] == attribution.trajectory.id
    assert payload["config"] == "structure_first"
    assert payload["model"] == "stub"
    assert payload["verdict"]["verdict"] == "FAULT"
    assert payload["graph"]["edges"]
    assert payload["pruning"]["max_chars"] is None
    assert payload["reference_issues"] == []
    assert payload["systems_cost"]["parse_failures"] == 0
    assert payload["systems_cost"]["cost_basis"] == "not_applicable"
    assert payload["systems_cost"]["cost_usd"] == 0.0
    assert "run_log" not in payload
    assert json.loads(attribution.to_json()) == payload


def test_attribute_opt_in_pruning_is_recorded(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"
    attribution = attribute(FAULT, max_chars=400, out=out)

    assert attribution.max_chars == 400
    assert attribution.truncated_steps == (4,)
    assert attribution.saved_tokens > 0
    assert attribution.run_log is not None
    assert attribution.run_log.pruning.mode.value == "truncated"
    assert attribution.run_log.pruning.max_chars == 400
    assert ":max_chars=400" in attribution.run_log.run_id

    record = json.loads(out.read_text(encoding="utf-8").strip())
    assert record["pruning"]["mode"] == "truncated"
    assert record["pruning"]["max_chars"] == 400
    assert record["run_id"].endswith(":max_chars=400")


def test_attribute_rejects_max_chars_outside_structure_first() -> None:
    with pytest.raises(ValueError, match="only supported with the structure_first"):
        attribute(FAULT, config="all_at_once", max_chars=400)


def test_attribute_rejects_multi_trace_path(tmp_path: Path) -> None:
    path = tmp_path / "multi.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {"id": "one", "steps": [{"index": 0, "agent": "a"}]}
                ),
                json.dumps(
                    {"id": "two", "steps": [{"index": 0, "agent": "b"}]}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(AdapterError, match="found 2 traces"):
        attribute(path)


def test_attribute_reference_diagnostics_and_strict_mode() -> None:
    payload = {
        "id": "bad-refs",
        "steps": [
            {"index": 0, "agent": "a", "content": "ok"},
            {"index": 1, "agent": "a", "references": [99]},
        ],
    }

    attribution = attribute(payload)
    assert [issue.code for issue in attribution.reference_issues] == ["dangling"]
    assert attribution.to_dict()["reference_issues"][0]["reference"] == 99

    with pytest.raises(ReferenceValidationError, match="missing step 99"):
        attribute(payload, strict_references=True)


def test_attribute_accepts_trajectory_and_mapping() -> None:
    trajectory = load_trajectory(FAULT)

    from_object = attribute(trajectory)
    from_mapping = attribute(trajectory.model_dump(mode="json"))

    assert from_object.verdict == from_mapping.verdict
    assert from_object.verdict.verdict is VerdictType.FAULT


def test_attribute_accepts_a_custom_provider() -> None:
    class StaticProvider:
        name = "static"
        model = "static-v1"

        def complete(self, *, system: str, user: str) -> Completion:
            return Completion(
                text=(
                    '{"verdict":"NO_FAULT","agent":null,"step":null,'
                    '"error_mode":null,"evidence":"static","confidence":0.9}'
                ),
                input_tokens=10,
                output_tokens=5,
            )

    attribution = attribute(load_trajectory(FAULT), provider=StaticProvider())

    assert attribution.model == "static-v1"
    assert attribution.verdict.verdict is VerdictType.NO_FAULT
    assert attribution.result.llm_calls == 1
    assert attribution.result.input_tokens == 10
    assert attribution.result.output_tokens == 5


def test_attribute_supports_all_at_once() -> None:
    attribution = attribute(FAULT, config=ConfigName.ALL_AT_ONCE)

    assert attribution.config is ConfigName.ALL_AT_ONCE
    assert attribution.verdict.verdict is VerdictType.FAULT
    assert attribution.saved_tokens == 0


def test_attribute_writes_one_run_log(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"
    attribution = attribute(FAULT, out=out)

    assert attribution.run_log is not None
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1

    record = json.loads(lines[0])
    assert record["run_id"] == attribution.run_log.run_id
    assert record["prediction"]["verdict"] == "FAULT"
    assert record["pruning"]["mode"] == "lossless"
    assert record["pruning"]["max_chars"] is None
    assert attribution.to_dict()["run_log"]["run_id"] == record["run_id"]


def test_evaluate_in_memory_returns_logs_and_summaries() -> None:
    suite = load_controlled_suite()
    evaluation = evaluate(suite)

    assert isinstance(evaluation, Evaluation)
    assert evaluation.out is None
    assert evaluation.outcome.processed == len(suite)
    assert evaluation.outcome.written == len(suite)
    assert evaluation.outcome.skipped == 0
    assert len(evaluation.run_logs) == len(suite)

    summary = evaluation.summary
    assert summary is not None
    assert summary.runs == 40
    assert summary.fault_runs == 30
    assert summary.clean_runs == 10
    assert summary.exact_step_accuracy == 1.0
    assert summary.false_alarm_rate == 0.0

    payload = evaluation.to_dict()
    assert payload["dataset"] == "controlled_mixed"
    assert payload["out"] is None
    assert payload["processed"] == 40
    assert payload["written"] == 40
    assert payload["overall"][0]["runs"] == 40
    assert json.loads(evaluation.to_json()) == payload
    assert "## Accuracy" in evaluation.markdown()


def test_evaluate_resumes_and_builds_report(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"

    first = evaluate("controlled_mixed", out=out, limit=5)
    assert first.out == out
    assert first.outcome.processed == 5
    assert first.outcome.written == 5
    assert first.outcome.skipped == 0

    second = evaluate("controlled_mixed", out=out)
    assert second.outcome.processed == 40
    assert second.outcome.written == 35
    assert second.outcome.skipped == 5
    assert len(second.run_logs) == 40
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 40

    markdown = build_report(out)
    assert "Demo rows" in markdown
    assert "## Accuracy" in markdown

    destination = tmp_path / "report.md"
    assert build_report(out, out=destination) == markdown
    assert destination.read_text(encoding="utf-8") == markdown


def test_evaluate_accepts_a_single_trajectory() -> None:
    evaluation = evaluate(load_trajectory(FAULT))

    assert evaluation.dataset == "generic_jsonl"
    assert evaluation.summary is not None
    assert evaluation.summary.runs == 1
    assert len(evaluation.run_logs) == 1


def test_evaluate_exposes_pruning_and_reference_metadata() -> None:
    trajectory = {
        "id": "bad-refs",
        "steps": [
            {"index": 0, "agent": "a", "content": "ok"},
            {
                "index": 1,
                "agent": "a",
                "kind": "tool_result",
                "tool_output": ("x" * 1000) + " fact " + ("y" * 1000),
                "references": [1],
            },
        ],
    }

    evaluation = evaluate([Trajectory.model_validate(trajectory)])

    assert evaluation.max_chars is None
    assert evaluation.reference_issues
    assert evaluation.reference_issues[0][0] == "bad-refs"
    assert evaluation.to_dict()["reference_issues"][0]["issues"][0]["code"] == "self"
    assert evaluation.run_logs[0].pruning.mode.value == "lossless"


def test_evaluate_strict_references_fails_before_writing(tmp_path: Path) -> None:
    trajectory = Trajectory.model_validate(
        {
            "id": "bad-refs",
            "steps": [
                {"index": 0, "agent": "a", "content": "ok"},
                {"index": 1, "agent": "a", "references": [99]},
            ],
        }
    )
    out = tmp_path / "runs.jsonl"

    with pytest.raises(ReferenceValidationError, match="missing step 99"):
        evaluate([trajectory], out=out, strict_references=True)

    assert not out.exists()


def test_invalid_config_and_limit_raise_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported mode"):
        attribute(FAULT, config="bogus")

    with pytest.raises(ValueError, match="limit"):
        evaluate(load_controlled_suite(), limit=0)


def test_missing_source_and_unknown_provider_raise_typed_errors(
    tmp_path: Path,
) -> None:
    with pytest.raises(AdapterError):
        attribute(tmp_path / "missing.jsonl")

    with pytest.raises(ProviderError, match="unknown provider"):
        attribute(FAULT, provider="nope")


def test_build_report_rejects_empty_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no run logs found"):
        build_report(tmp_path)


def test_stub_does_not_echo_hidden_ground_truth() -> None:
    attribution = attribute(
        {
            "id": "no-explicit-error",
            "metadata": {
                "ground_truth": {
                    "is_clean": False,
                    "agent": "planner",
                    "step": 0,
                    "error_mode": "bad_plan",
                }
            },
            "steps": [{"index": 0, "agent": "planner", "content": "looks fine"}],
        }
    )

    assert attribution.verdict.verdict is VerdictType.ABSTAIN


def test_evaluate_named_benchmark_with_split(tmp_path: Path) -> None:
    rows = [
        {
            "is_correct": False,
            "question": f"Question {index}",
            "question_ID": f"v1-{index}",
            "ground_truth": "answer",
            "history": [
                {"content": "Plan", "name": "Planner", "role": "assistant"},
                {"content": "Bad step", "name": "Executor", "role": "user"},
            ],
            "mistake_agent": "Executor",
            "mistake_step": "1",
            "mistake_reason": "bad step",
        }
        for index in range(2)
    ]
    data = tmp_path / "whowhen.jsonl"
    data.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"ids": ["v1-1"]}), encoding="utf-8")

    evaluation = evaluate(
        "whowhen_v1_algo",
        data=data,
        split=split,
        provider="stub",
    )

    assert evaluation.dataset == "whowhen_v1_algo"
    assert evaluation.outcome.processed == 1
    assert len(evaluation.run_logs) == 1
    assert evaluation.run_logs[0].run_id == "v1-1:structure_first"
    assert evaluation.run_logs[0].ground_truth.agent == "Executor"

    alias = evaluate(
        "whowhen_v1_algorithm_generated",
        data=data,
        limit=1,
        provider="stub",
    )
    assert alias.dataset == "whowhen_v1_algo"


def test_evaluate_requires_data_for_benchmark_and_has_heldout_hint() -> None:
    with pytest.raises(ValueError, match="requires a local data path"):
        evaluate("whowhen_v1_algo")

    with pytest.raises(ValueError, match="split, not a dataset"):
        evaluate("whowhen_pro_heldout")
