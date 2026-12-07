"""Per-trace correctness metrics and cost bucketing."""

from __future__ import annotations

from collections.abc import Iterable

from .schemas import GroundTruth, Metrics, Verdict, VerdictType


def score_verdict(prediction: Verdict, ground_truth: GroundTruth) -> Metrics:
    """Compare one prediction against recorded ground truth.

    Clean control traces are scored on false alarms and the joint ``NO_FAULT``
    verdict; agent/step flags stay ``False`` because there is no culprit.
    """

    abstained = prediction.verdict is VerdictType.ABSTAIN

    if ground_truth.is_clean:
        no_fault = prediction.verdict is VerdictType.NO_FAULT
        return Metrics(
            joint_all_match=no_fault,
            false_alarm=prediction.verdict is VerdictType.FAULT,
            abstained=abstained,
            error_mode_match=None,
        )

    agent_applicable = ground_truth.agent is not None
    agent_match = (
        agent_applicable
        and prediction.agent is not None
        and prediction.agent == ground_truth.agent
    )
    exact_step_match = (
        prediction.step is not None
        and ground_truth.step is not None
        and prediction.step == ground_truth.step
    )
    within_one_step = (
        prediction.step is not None
        and ground_truth.step is not None
        and abs(prediction.step - ground_truth.step) <= 1
    )
    error_mode_match: bool | None = None
    if ground_truth.error_mode is not None:
        error_mode_match = prediction.error_mode == ground_truth.error_mode

    joint_all = (
        prediction.verdict is VerdictType.FAULT
        and exact_step_match
        and (not agent_applicable or agent_match)
        and error_mode_match is not False
    )

    return Metrics(
        agent_match=agent_match,
        exact_step_match=exact_step_match,
        within_1_step_match=within_one_step,
        error_mode_match=error_mode_match,
        joint_all_match=joint_all,
        false_alarm=False,
        abstained=abstained,
    )


def macro_f1(pairs: Iterable[tuple[str | None, str | None]]) -> float:
    """Macro-averaged F1 over predicted/ground-truth error-mode pairs."""

    materialized = list(pairs)
    labels = sorted({truth for _, truth in materialized if truth is not None})
    if not labels:
        return 0.0

    scores: list[float] = []
    for label in labels:
        true_positive = sum(
            1 for predicted, truth in materialized if truth == label and predicted == label
        )
        false_positive = sum(
            1 for predicted, truth in materialized if predicted == label and truth != label
        )
        false_negative = sum(
            1 for predicted, truth in materialized if truth == label and predicted != label
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        scores.append(
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return sum(scores) / len(scores)


def token_bucket(tokens: int) -> str:
    """Map a token count onto the protocol's short/medium/long buckets."""

    if tokens < 3000:
        return "short_lt_3k"
    if tokens < 12000:
        return "medium_3k_12k"
    return "long_gte_12k"


__all__ = ["macro_f1", "score_verdict", "token_bucket"]
