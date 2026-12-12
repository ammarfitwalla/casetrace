"""Build and append protocol-shaped JSONL run logs."""

from __future__ import annotations

from pathlib import Path

from .attributor import AttributionResult
from .metrics import score_verdict, token_bucket
from .pricing import estimate_cost_usd
from .schemas import (
    ConfigName,
    GroundTruth,
    Metrics,
    PruningInfo,
    PruningMode,
    RunLog,
    SystemsCost,
    Trajectory,
    VerdictType,
)


def build_run_log(
    trajectory: Trajectory,
    config: ConfigName,
    result: AttributionResult,
    *,
    model: str,
    run_id: str | None = None,
) -> RunLog:
    """Assemble one :class:`RunLog` from a trajectory and its result."""

    ground_truth = trajectory.ground_truth()
    if ground_truth is None:
        metrics = Metrics(abstained=result.verdict.verdict is VerdictType.ABSTAIN)
    else:
        metrics = score_verdict(result.verdict, ground_truth)

    trace_tokens = result.original_tokens
    lossy = result.max_chars is not None and result.max_chars > 0
    pruning = PruningInfo(
        mode=PruningMode.TRUNCATED if lossy else PruningMode.LOSSLESS,
        max_chars=result.max_chars if lossy else None,
        truncated_steps=len(result.truncated_steps),
    )
    cost = estimate_cost_usd(model, result.input_tokens, result.output_tokens)
    return RunLog(
        run_id=run_id or f"{trajectory.id}:{config.value}",
        trace_id=trajectory.id,
        dataset=trajectory.dataset,
        config=config,
        model=model,
        trace_steps=len(trajectory.steps),
        trace_tokens=trace_tokens,
        token_bucket=token_bucket(trace_tokens),
        pruning=pruning,
        ground_truth=ground_truth or GroundTruth(),
        prediction=result.verdict,
        metrics=metrics,
        systems_cost=SystemsCost(
            llm_calls=result.llm_calls,
            judge_input_tokens=result.input_tokens,
            judge_output_tokens=result.output_tokens,
            cost_usd=cost.usd,
            cost_basis=cost.basis,
            parse_failures=result.parse_failures,
            latency_ms=result.latency_ms,
        ),
    )


def append_run_log(path: str | Path, run_log: RunLog) -> Path:
    """Append ``run_log`` as one JSON line, creating parent directories."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(run_log.model_dump_json() + "\n")
    return destination


__all__ = ["append_run_log", "build_run_log"]
