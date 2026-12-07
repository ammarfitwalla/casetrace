import pytest

from casetrace.metrics import macro_f1, score_verdict, token_bucket
from casetrace.schemas import GroundTruth, Verdict, VerdictType


def test_exact_match_scores_all_flags() -> None:
    ground_truth = GroundTruth(agent="tool_executor", step=3, error_mode="bad_argument")
    prediction = Verdict(
        verdict=VerdictType.FAULT,
        agent="tool_executor",
        step=3,
        error_mode="bad_argument",
        confidence=0.9,
    )
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.agent_match is True
    assert metrics.exact_step_match is True
    assert metrics.within_1_step_match is True
    assert metrics.error_mode_match is True
    assert metrics.joint_all_match is True
    assert metrics.false_alarm is False


def test_within_one_step_but_not_exact() -> None:
    ground_truth = GroundTruth(agent="planner", step=5)
    prediction = Verdict(verdict=VerdictType.FAULT, agent="planner", step=6)
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.exact_step_match is False
    assert metrics.within_1_step_match is True


def test_false_alarm_on_clean_run() -> None:
    ground_truth = GroundTruth(is_clean=True)
    prediction = Verdict(verdict=VerdictType.FAULT, agent="a", step=1)
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.false_alarm is True
    assert metrics.joint_all_match is False


def test_no_fault_is_correct_on_clean_run() -> None:
    ground_truth = GroundTruth(is_clean=True)
    prediction = Verdict(verdict=VerdictType.NO_FAULT)
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.joint_all_match is True
    assert metrics.false_alarm is False


def test_abstention_is_recorded() -> None:
    ground_truth = GroundTruth(agent="a", step=1)
    prediction = Verdict(verdict=VerdictType.ABSTAIN)
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.abstained is True
    assert metrics.joint_all_match is False


def test_missing_agent_does_not_block_joint_step_match() -> None:
    ground_truth = GroundTruth(agent=None, step=6, error_mode="A.4")
    prediction = Verdict(
        verdict=VerdictType.FAULT,
        agent="single_agent",
        step=6,
        error_mode="A.4",
    )
    metrics = score_verdict(prediction, ground_truth)
    assert metrics.agent_match is False
    assert metrics.exact_step_match is True
    assert metrics.error_mode_match is True
    assert metrics.joint_all_match is True


def test_macro_f1_perfect_and_partial() -> None:
    assert macro_f1([("bad", "bad"), ("bad", "bad")]) == pytest.approx(1.0)
    assert macro_f1([]) == 0.0
    partial = macro_f1([("bad", "bad"), ("other", "bad")])
    assert 0.0 < partial < 1.0


def test_token_bucket_boundaries() -> None:
    assert token_bucket(0) == "short_lt_3k"
    assert token_bucket(2999) == "short_lt_3k"
    assert token_bucket(3000) == "medium_3k_12k"
    assert token_bucket(11999) == "medium_3k_12k"
    assert token_bucket(12000) == "long_gte_12k"
