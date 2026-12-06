import json
from pathlib import Path

from typer.testing import CliRunner

from casetrace.cli import app

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FAULT = EXAMPLES / "sample_fault_trace.jsonl"
CLEAN = EXAMPLES / "sample_clean_trace.jsonl"


def test_graph_command_prints_table() -> None:
    result = runner.invoke(app, ["graph", str(FAULT)])
    assert result.exit_code == 0
    assert "planner" in result.output
    assert "tokens:" in result.output


def test_graph_json_has_edges() -> None:
    result = runner.invoke(app, ["graph", str(FAULT), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["graph"]["edges"]
    assert payload["tokens"]["original"] >= payload["tokens"]["pruned"]
    assert payload["truncated_steps"]


def test_analyze_fault_stub() -> None:
    result = runner.invoke(app, ["analyze", str(FAULT)])
    assert result.exit_code == 0
    assert "FAULT" in result.output
    assert "tool_executor" in result.output


def test_analyze_clean_stub() -> None:
    result = runner.invoke(app, ["analyze", str(CLEAN)])
    assert result.exit_code == 0
    assert "NO FAULT" in result.output


def test_analyze_writes_protocol_jsonl(tmp_path: Path) -> None:
    out = tmp_path / "runs.jsonl"
    result = runner.invoke(app, ["analyze", str(FAULT), "--out", str(out)])
    assert result.exit_code == 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["config"] == "structure_first"
    assert record["prediction"]["verdict"] == "FAULT"
    assert record["metrics"]["exact_step_match"] is True
    assert record["metrics"]["agent_match"] is True


def test_analyze_json_mode() -> None:
    result = runner.invoke(app, ["analyze", str(FAULT), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["verdict"]["verdict"] == "FAULT"
    assert payload["verdict"]["agent"] == "tool_executor"


def test_demo_fault() -> None:
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0
    assert "FAULT" in result.output


def test_demo_clean() -> None:
    result = runner.invoke(app, ["demo", "--trace", "clean"])
    assert result.exit_code == 0
    assert "NO FAULT" in result.output


def test_demo_json_has_graph_and_verdict() -> None:
    result = runner.invoke(app, ["demo", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["verdict"]["verdict"] == "FAULT"
    assert payload["graph"]["edges"]


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "casetrace 0.1.0" in result.output


def test_unknown_provider_errors() -> None:
    result = runner.invoke(app, ["analyze", str(FAULT), "--provider", "nope"])
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "unknown provider" in combined.lower()


def test_unknown_mode_errors() -> None:
    result = runner.invoke(app, ["analyze", str(FAULT), "--mode", "bogus"])
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "unsupported mode" in combined.lower()
