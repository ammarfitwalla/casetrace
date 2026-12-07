import json
from pathlib import Path

import pytest

from casetrace.adapters import (
    AdapterError,
    load_named_dataset,
    load_whowhen_pro,
    load_whowhen_v1,
    parse_whowhen_pro,
    parse_whowhen_v1,
)
from casetrace.attributor import AttributionResult
from casetrace.graph import build_graph
from casetrace.report import summarize
from casetrace.runlog import build_run_log
from casetrace.schemas import (
    ConfigName,
    StepKind,
    StepStatus,
    Trajectory,
    Verdict,
    VerdictType,
)
from casetrace.splits import (
    filter_by_ids,
    load_split_ids,
    select_heldout,
    write_split_manifest,
)


def _v1_row(trace_id: str = "v1-1") -> dict[str, object]:
    return {
        "is_correct": False,
        "question": "What is the total?",
        "question_ID": trace_id,
        "ground_truth": "42",
        "history": [
            {"content": "Plan the task", "name": "Planner", "role": "assistant"},
            {"content": "Called the API with a stale price", "name": "Executor", "role": "user"},
            {"content": "Reported 40", "name": "Verifier", "role": "assistant"},
        ],
        "mistake_agent": "Executor",
        "mistake_step": "1",
        "mistake_reason": "Used a stale cached price.",
    }


def _pro_row(
    *,
    trace_id: str = "pro-smol-1",
    trajectory: list[dict[str, object]] | None = None,
    ground_truth: dict[str, object] | None = None,
) -> dict[str, str]:
    if trajectory is None:
        trajectory = [
            {"kind": "user", "content": "Task"},
            {
                "kind": "action",
                "step_number": 1,
                "reasoning": "First action",
                "code": "print(1)",
                "observation": "1",
                "error": "runtime warning",
                "is_final_answer": False,
            },
            {
                "kind": "action",
                "step_number": 2,
                "reasoning": "Second action",
                "code": "print(2)",
                "observation": "2",
                "error": None,
                "is_final_answer": False,
            },
        ]
    if ground_truth is None:
        ground_truth = {"agent": None, "step": 2, "mode": "R.4"}
    return {
        "id": trace_id,
        "framework": "smolagents",
        "benchmark": "dacode",
        "task": json.dumps({"query": "Task", "answer": "A"}),
        "trajectory": json.dumps(trajectory),
        "ground_truth": json.dumps(ground_truth),
        "extras": "{}",
    }


def test_parse_whowhen_v1_maps_history_and_ground_truth() -> None:
    trajectory = parse_whowhen_v1(_v1_row())

    assert trajectory.id == "v1-1"
    assert trajectory.dataset == "whowhen_v1_algo"
    assert [step.index for step in trajectory.steps] == [0, 1, 2]
    assert [step.agent for step in trajectory.steps] == [
        "Planner",
        "Executor",
        "Verifier",
    ]
    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.agent == "Executor"
    assert ground_truth.step == 1
    assert ground_truth.error_mode is None
    assert trajectory.metadata["source"] == "whowhen_v1"
    assert trajectory.metadata["reference_answer"] == "42"
    assert trajectory.metadata["mistake_reason"] == "Used a stale cached price."
    assert all(step.status is StepStatus.OK for step in trajectory.steps)


def test_parse_whowhen_v1_marks_successful_rows_clean() -> None:
    row = _v1_row()
    row["is_correct"] = True
    trajectory = parse_whowhen_v1(row)

    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.is_clean is True
    assert ground_truth.agent is None
    assert ground_truth.step is None


def test_parse_whowhen_v1_parses_string_booleans() -> None:
    row = _v1_row()
    row["is_correct"] = "false"
    trajectory = parse_whowhen_v1(row)

    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.is_clean is False
    assert ground_truth.agent == "Executor"


def test_load_whowhen_v1_from_directory(tmp_path: Path) -> None:
    for index in range(2):
        (tmp_path / f"{index}.json").write_text(
            json.dumps(_v1_row(f"v1-{index}")),
            encoding="utf-8",
        )

    trajectories = load_whowhen_v1(tmp_path, variant="hand_crafted")

    assert [trajectory.id for trajectory in trajectories] == ["v1-0", "v1-1"]
    assert {trajectory.dataset for trajectory in trajectories} == {
        "whowhen_v1_handcrafted"
    }


def test_load_named_dataset_requires_data_for_benchmarks() -> None:
    with pytest.raises(ValueError, match="requires a local data path"):
        load_named_dataset("whowhen_v1_algo", None)


def test_parse_whowhen_pro_uses_step_number_and_keeps_labels_out_of_status() -> None:
    trajectory = parse_whowhen_pro(_pro_row())

    assert trajectory.id == "pro-smol-1"
    assert trajectory.dataset == "whowhen_pro_text"
    assert [step.index for step in trajectory.steps] == [0, 1, 2]
    assert trajectory.steps[2].kind is StepKind.TOOL_CALL
    assert trajectory.steps[2].tool_output == "2"
    assert "Second action" in trajectory.steps[2].content
    assert "print(2)" in trajectory.steps[2].content
    assert all(step.status is StepStatus.OK for step in trajectory.steps)
    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.agent is None
    assert ground_truth.step == 2
    assert ground_truth.error_mode == "R.4"
    assert trajectory.metadata["framework"] == "smolagents"


def test_pro_single_agent_trace_is_labeled_in_summary() -> None:
    trajectory = parse_whowhen_pro(_pro_row())
    result = AttributionResult(
        verdict=Verdict(
            verdict=VerdictType.FAULT,
            step=2,
            error_mode="R.4",
        ),
        graph=build_graph(trajectory),
        context="",
        original_tokens=0,
        pruned_tokens=0,
    )
    run_log = build_run_log(
        trajectory,
        ConfigName.STRUCTURE_FIRST,
        result,
        model="test",
    )

    summary = summarize([run_log])[0]

    assert summary.unlabeled_runs == 0
    assert summary.agent_accuracy is None
    assert summary.exact_step_accuracy == 1.0
    assert summary.joint_accuracy == 1.0


def test_parse_whowhen_pro_resolves_round_position_steps() -> None:
    trajectory = parse_whowhen_pro(
        {
            **_pro_row(trace_id="pro-magentic"),
            "framework": "magentic-one",
            "trajectory": json.dumps(
                [
                    {"kind": "user", "content": "Task"},
                    {
                        "kind": "agent",
                        "agent": "orchestrator",
                        "round": 0,
                        "position": 0,
                        "output": "Start",
                    },
                    {
                        "kind": "agent",
                        "agent": "orchestrator",
                        "round": 5,
                        "position": 0,
                        "output": "Bad plan",
                    },
                ]
            ),
            "ground_truth": json.dumps(
                {"agent": "orchestrator", "step": "5.0", "mode": "V.2"}
            ),
        }
    )

    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.step == 2
    assert ground_truth.agent == "orchestrator"
    assert trajectory.steps[2].agent == "orchestrator"


def test_parse_whowhen_pro_resolves_explicit_round_position_fields() -> None:
    trajectory = parse_whowhen_pro(
        {
            **_pro_row(trace_id="pro-math"),
            "framework": "mathchat",
            "trajectory": json.dumps(
                [
                    {"kind": "user", "content": "Question"},
                    {
                        "kind": "undefined",
                        "agent_id": "assistant",
                        "role": "assistant",
                        "round": 0,
                        "position": 1,
                        "output": "Answer",
                    },
                ]
            ),
            "ground_truth": json.dumps(
                {
                    "agent": "assistant",
                    "round": 0,
                    "position": 1,
                    "mode": "R.3",
                }
            ),
        }
    )

    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert ground_truth.step == 1
    assert trajectory.steps[1].agent == "assistant"


def test_load_whowhen_pro_prefers_text_split(tmp_path: Path) -> None:
    (tmp_path / "text.jsonl").write_text(
        json.dumps(_pro_row(trace_id="text-only")) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "image.jsonl").write_text(
        json.dumps({"id": "image-row", "trajectory": "[]"}) + "\n",
        encoding="utf-8",
    )

    trajectories = load_whowhen_pro(tmp_path)

    assert [trajectory.id for trajectory in trajectories] == ["text-only"]


def test_invalid_benchmark_rows_raise_adapter_error() -> None:
    with pytest.raises(AdapterError):
        parse_whowhen_v1({"history": []})
    with pytest.raises(AdapterError):
        parse_whowhen_pro({"trajectory": "[]"})


def test_loader_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.jsonl"
    path.write_text(
        "\ufeff" + json.dumps(_v1_row()) + "\n",
        encoding="utf-8",
    )

    trajectories = load_whowhen_v1(path)

    assert [trajectory.id for trajectory in trajectories] == ["v1-1"]


def test_filter_by_ids_rejects_missing_ids() -> None:
    with pytest.raises(ValueError, match="missing trace IDs"):
        filter_by_ids([_trajectory("one", "x")], ["one", "two"])


def _trajectory(trace_id: str, content: str) -> Trajectory:
    return Trajectory.model_validate(
        {
            "id": trace_id,
            "dataset": "fixture",
            "steps": [{"index": 0, "agent": "a", "content": content}],
        }
    )


def test_split_manifest_round_trip_and_filtering(tmp_path: Path) -> None:
    trajectories = [
        _trajectory("one", "x"),
        _trajectory("two", "x"),
        _trajectory("three", "x"),
    ]
    manifest_path = tmp_path / "split.json"
    written = write_split_manifest(
        manifest_path,
        select_heldout(
            trajectories,
            short=2,
            long=0,
            seed=7,
            short_max_tokens=100,
            long_min_tokens=1000,
            dataset="fixture",
        ),
    )

    ids = load_split_ids(written)
    assert len(ids) == 2
    assert load_split_ids(written) == ids
    assert [item.id for item in filter_by_ids(trajectories, ids)] == ids


def test_select_heldout_is_deterministic_and_bucketed() -> None:
    short = [_trajectory(f"short-{index}", "x") for index in range(5)]
    long = [_trajectory(f"long-{index}", "y" * 800) for index in range(5)]
    first = select_heldout(
        [*short, *long],
        short=2,
        long=2,
        seed=42,
        short_max_tokens=100,
        long_min_tokens=150,
    )
    second = select_heldout(
        [*short, *long],
        short=2,
        long=2,
        seed=42,
        short_max_tokens=100,
        long_min_tokens=150,
    )

    assert first == second
    assert first.buckets == {"short": 2, "long": 2}
    assert sum(trace_id.startswith("short-") for trace_id in first.ids) == 2
    assert sum(trace_id.startswith("long-") for trace_id in first.ids) == 2


def test_select_heldout_rejects_insufficient_pools() -> None:
    with pytest.raises(ValueError, match="short traces"):
        select_heldout(
            [_trajectory("short", "x")],
            short=2,
            long=0,
            short_max_tokens=100,
            long_min_tokens=1000,
        )
    with pytest.raises(ValueError, match="long traces"):
        select_heldout(
            [_trajectory("long", "y" * 800)],
            short=0,
            long=2,
            short_max_tokens=100,
            long_min_tokens=150,
        )
