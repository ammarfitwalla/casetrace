import json
from pathlib import Path

import pytest

from casetrace.adapters import AdapterError, load_trajectories, load_trajectory


def _payload(trace_id: str) -> dict[str, object]:
    return {"id": trace_id, "steps": [{"index": 0, "agent": "a"}]}


def test_load_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "traces.jsonl"
    path.write_text(
        "\n".join([json.dumps(_payload("one")), json.dumps(_payload("two"))]) + "\n",
        encoding="utf-8",
    )
    trajectories = load_trajectories(path)
    assert [trajectory.id for trajectory in trajectories] == ["one", "two"]
    assert load_trajectory(path, index=0).id == "one"
    assert load_trajectory(path, trace_id="two").id == "two"

    with pytest.raises(AdapterError, match="found 2 traces"):
        load_trajectory(path)
    with pytest.raises(AdapterError, match="out of range"):
        load_trajectory(path, index=2)
    with pytest.raises(AdapterError, match="not found"):
        load_trajectory(path, trace_id="missing")
    with pytest.raises(AdapterError, match="not both"):
        load_trajectory(path, index=0, trace_id="one")


def test_load_single_pretty_object(tmp_path: Path) -> None:
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(_payload("single"), indent=2), encoding="utf-8")
    assert load_trajectory(path).id == "single"


def test_load_json_array(tmp_path: Path) -> None:
    path = tmp_path / "traces.json"
    path.write_text(
        json.dumps([_payload("a"), _payload("b")]), encoding="utf-8"
    )
    assert [trajectory.id for trajectory in load_trajectories(path)] == ["a", "b"]
    with pytest.raises(AdapterError, match="found 2 traces"):
        load_trajectory(path)


def test_empty_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(AdapterError):
        load_trajectories(path)


def test_invalid_trajectory_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    duplicate = {"id": "bad", "steps": [{"index": 0, "agent": "a"}, {"index": 0, "agent": "b"}]}
    path.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(AdapterError):
        load_trajectories(path)
