import json
from pathlib import Path

from typer.testing import CliRunner

from casetrace.cli import app
from casetrace.report import summarize
from casetrace.schemas import ConfigName, RunLog, Verdict, VerdictType

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FAULT = EXAMPLES / "sample_fault_trace.jsonl"


def _run_eval(out: Path, *extra: str) -> dict[str, object]:
    result = runner.invoke(
        app,
        [
            "eval",
            "--dataset",
            "controlled_mixed",
            "--provider",
            "stub",
            "--out",
            str(out),
            *extra,
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_eval_writes_and_resumes(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"

    first = _run_eval(out)
    assert first["processed"] == 40
    assert first["written"] == 40
    assert first["skipped"] == 0
    summary = first["summary"]
    assert isinstance(summary, dict)
    assert summary["runs"] == 40
    assert summary["fault_runs"] == 30
    assert summary["clean_runs"] == 10
    assert summary["exact_step_accuracy"] == 1.0
    assert summary["false_alarm_rate"] == 0.0
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 40

    second = _run_eval(out)
    assert second["written"] == 0
    assert second["skipped"] == 40
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 40


def test_eval_limit_and_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"

    first = _run_eval(out, "--limit", "5")
    assert first["written"] == 5

    second = _run_eval(out, "--limit", "3", "--overwrite")
    assert second["written"] == 3
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_eval_generic_jsonl(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"
    result = runner.invoke(
        app,
        [
            "eval",
            "--dataset",
            "generic_jsonl",
            "--traces",
            str(FAULT),
            "--out",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["dataset"] == "generic_jsonl"
    assert payload["processed"] == 1
    assert payload["written"] == 1
    assert payload["summary"]["exact_step_accuracy"] == 1.0


def test_eval_generic_jsonl_requires_traces(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "--dataset",
            "generic_jsonl",
            "--out",
            str(tmp_path / "runs.jsonl"),
        ],
    )
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "--traces" in combined


def test_eval_unknown_dataset_errors(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "--dataset",
            "not_a_dataset",
            "--out",
            str(tmp_path / "runs.jsonl"),
        ],
    )
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "not supported" in combined


def test_eval_whowhen_v1_with_split(tmp_path: Path) -> None:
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
    out = tmp_path / "runs.jsonl"

    result = runner.invoke(
        app,
        [
            "eval",
            "--dataset",
            "whowhen_v1_algo",
            "--traces",
            str(data),
            "--split",
            str(split),
            "--out",
            str(out),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["dataset"] == "whowhen_v1_algo"
    assert payload["processed"] == 1
    assert payload["written"] == 1
    assert payload["summary"]["runs"] == 1


def test_report_json_and_markdown(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"
    _run_eval(out, "--limit", "4")

    result = runner.invoke(app, ["report", "--input", str(out), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert len(payload["overall"]) == 1
    summary = payload["overall"][0]
    assert summary["runs"] == 4
    assert summary["fault_runs"] == 0
    assert summary["false_alarm_rate"] == 0.0

    markdown = runner.invoke(app, ["report", "--input", str(out)])
    assert markdown.exit_code == 0, markdown.output
    assert "Demo rows" in markdown.output
    assert "## Accuracy" in markdown.output
    assert "## Cost and latency" in markdown.output

    destination = tmp_path / "summary.md"
    written = runner.invoke(
        app, ["report", "--input", str(out), "--out", str(destination)]
    )
    assert written.exit_code == 0, written.output
    assert destination.read_text(encoding="utf-8").startswith("# CaseTrace results")


def test_report_empty_directory_errors(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", "--input", str(tmp_path)])
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "no run logs" in combined.lower()


def test_report_excludes_unlabeled_runs_from_accuracy() -> None:
    run_log = RunLog(
        run_id="unlabeled:structure_first",
        config=ConfigName.STRUCTURE_FIRST,
        model="stub",
        prediction=Verdict(
            verdict=VerdictType.FAULT,
            agent="planner",
            step=0,
            error_mode="bad_plan_routing",
        ),
    )
    summary = summarize([run_log])[0]
    assert summary.runs == 1
    assert summary.fault_runs == 0
    assert summary.clean_runs == 0
    assert summary.unlabeled_runs == 1
    assert summary.agent_accuracy is None
    assert summary.joint_accuracy is None
