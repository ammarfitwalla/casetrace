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
    result = runner.invoke(app, ["graph", str(FAULT), "--json", "--max-chars", "400"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["graph"]["edges"]
    assert payload["tokens"]["original"] >= payload["tokens"]["pruned"]
    assert payload["truncated_steps"]
    assert payload["pruning"]["max_chars"] == 400


def test_graph_json_is_lossless_by_default() -> None:
    result = runner.invoke(app, ["graph", str(FAULT), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["truncated_steps"] == []
    assert payload["tokens"]["original"] == payload["tokens"]["pruned"]
    assert payload["pruning"]["max_chars"] is None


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
    assert payload["pruning"]["max_chars"] is None
    assert payload["pruning"]["truncated_steps"] == []


def test_analyze_max_chars_is_opt_in() -> None:
    result = runner.invoke(
        app, ["analyze", str(FAULT), "--json", "--max-chars", "400"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["pruning"]["max_chars"] == 400
    assert payload["pruning"]["truncated_steps"]


def test_analyze_rejects_max_chars_for_other_configs() -> None:
    result = runner.invoke(
        app,
        [
            "analyze",
            str(FAULT),
            "--mode",
            "all_at_once",
            "--max-chars",
            "400",
        ],
    )
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "only supported with the structure_first" in combined


def _write_multi_trace(path: Path) -> None:
    records = [
        {"id": "first", "steps": [{"index": 0, "agent": "a", "content": "one"}]},
        {"id": "second", "steps": [{"index": 0, "agent": "b", "content": "two"}]},
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_analyze_refuses_multi_trace_without_selector(tmp_path: Path) -> None:
    path = tmp_path / "multi.jsonl"
    _write_multi_trace(path)

    result = runner.invoke(app, ["analyze", str(path), "--json"])
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "found 2 traces" in combined

    selected = runner.invoke(
        app, ["analyze", str(path), "--trace-id", "second", "--json"]
    )
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.output)["trace_id"] == "second"

    indexed = runner.invoke(
        app, ["analyze", str(path), "--trace-index", "0", "--json"]
    )
    assert indexed.exit_code == 0, indexed.output
    assert json.loads(indexed.output)["trace_id"] == "first"


def test_graph_refuses_multi_trace_without_selector(tmp_path: Path) -> None:
    path = tmp_path / "multi.jsonl"
    _write_multi_trace(path)

    result = runner.invoke(app, ["graph", str(path), "--json"])
    assert result.exit_code == 2
    combined = result.output + getattr(result, "stderr", "")
    assert "found 2 traces" in combined

    selected = runner.invoke(
        app, ["graph", str(path), "--trace-index", "1", "--json"]
    )
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.output)["trace_id"] == "second"


def test_invalid_references_warn_by_default_and_fail_in_strict_mode(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "bad",
                "steps": [
                    {"index": 0, "agent": "a", "content": "ok"},
                    {"index": 1, "agent": "a", "references": [99]},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    warned = runner.invoke(app, ["analyze", str(path), "--json"])
    assert warned.exit_code == 0, warned.output
    payload = json.loads(warned.output)
    assert payload["reference_issues"][0]["code"] == "dangling"

    strict = runner.invoke(
        app, ["analyze", str(path), "--json", "--strict-references"]
    )
    assert strict.exit_code == 2
    combined = strict.output + getattr(strict, "stderr", "")
    assert "invalid trace references" in combined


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
    assert "casetrace 0.4.0" in result.output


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
