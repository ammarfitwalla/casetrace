import pytest
from pydantic import ValidationError

from casetrace.schemas import GroundTruth, Trajectory, Verdict, VerdictType


def test_trajectory_rejects_duplicate_indices() -> None:
    with pytest.raises(ValidationError):
        Trajectory.model_validate(
            {
                "id": "dup",
                "steps": [
                    {"index": 0, "agent": "a"},
                    {"index": 0, "agent": "b"},
                ],
            }
        )


def test_verdict_normalizes_judge_style_values() -> None:
    verdict = Verdict.model_validate(
        {"verdict": "no fault", "confidence": 82, "step": "4"}
    )
    assert verdict.verdict is VerdictType.NO_FAULT
    assert verdict.step == 4
    assert verdict.confidence == pytest.approx(0.82)


def test_verdict_clamps_confidence() -> None:
    high = Verdict.model_validate({"verdict": "FAULT", "confidence": 150})
    low = Verdict.model_validate({"verdict": "FAULT", "confidence": -3})
    assert high.confidence == 1.0
    assert low.confidence == 0.0


def test_trajectory_ground_truth_roundtrip() -> None:
    trajectory = Trajectory.model_validate(
        {
            "id": "gt",
            "metadata": {"ground_truth": {"is_clean": True}},
            "steps": [],
        }
    )
    ground_truth = trajectory.ground_truth()
    assert ground_truth is not None
    assert isinstance(ground_truth, GroundTruth)
    assert ground_truth.is_clean is True


def test_sorted_steps_and_step_at() -> None:
    trajectory = Trajectory.model_validate(
        {
            "id": "order",
            "steps": [
                {"index": 2, "agent": "c"},
                {"index": 0, "agent": "a"},
                {"index": 1, "agent": "b"},
            ],
        }
    )
    assert [step.index for step in trajectory.sorted_steps()] == [0, 1, 2]
    assert trajectory.step_at(1) is not None
    assert trajectory.step_at(9) is None
