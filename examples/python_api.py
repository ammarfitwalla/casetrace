"""Attribute a trace built in code with the offline stub judge.

Run from the repository root:

    python examples/python_api.py
"""

from pathlib import Path

from casetrace import Step, StepKind, StepStatus, Trajectory, attribute


def build_trace() -> Trajectory:
    """Build a small faulted trace without touching disk."""

    return Trajectory(
        id="python-api-example",
        dataset="example",
        steps=[
            Step(
                index=0,
                agent="planner",
                kind=StepKind.PLAN,
                content="Fetch the price, compute the total, then verify the arithmetic.",
            ),
            Step(
                index=1,
                agent="tool_executor",
                kind=StepKind.TOOL_CALL,
                tool_name="http_get",
                tool_input={"url": "https://api.example.com/price"},
                content="Fetch the current price.",
            ),
            Step(
                index=2,
                agent="tool_executor",
                kind=StepKind.TOOL_RESULT,
                tool_name="http_get",
                tool_output=(
                    '{"unit_price": 120, "currency": "USD", '
                    '"debug": "' + ("verbose diagnostic output " * 40) + '"}'
                ),
                content="Price API returned 120 USD.",
                references=[1],
            ),
            Step(
                index=3,
                agent="tool_executor",
                kind=StepKind.TOOL_CALL,
                tool_name="http_get",
                tool_input={"url": "https://api.example.com/exchange-rates"},
                content="Fetch exchange rates that the plan never uses.",
            ),
            Step(
                index=4,
                agent="tool_executor",
                kind=StepKind.TOOL_RESULT,
                tool_name="http_get",
                tool_output=(
                    '{"rates": "' + ("verbose unreferenced exchange-rate data " * 40) + '"}'
                ),
                content="Exchange-rate API returned a long diagnostic payload.",
                references=[3],
            ),
            Step(
                index=5,
                agent="verifier",
                kind=StepKind.VERIFY,
                content="Checked the total.",
                references=[2],
                status=StepStatus.ERROR,
                error_type="arithmetic_error",
            ),
        ],
        metadata={
            "ground_truth": {
                "is_clean": False,
                "agent": "verifier",
                "step": 5,
                "error_mode": "arithmetic_error",
            }
        },
    )


def main() -> None:
    out = Path("results/python_api.jsonl")
    attribution = attribute(build_trace(), out=out)
    verdict = attribution.verdict

    print(f"verdict: {verdict.verdict.value}")
    print(f"agent: {verdict.agent}")
    print(f"step: {verdict.step}")
    print(f"error mode: {verdict.error_mode}")
    print(
        "tokens: "
        f"{attribution.pruned_tokens} pruned / {attribution.original_tokens} original "
        f"({attribution.reduction_pct:.1f}% saved)"
    )
    print(f"wrote run log: {out}")

    if attribution.run_log is not None:
        print(f"run id: {attribution.run_log.run_id}")


if __name__ == "__main__":
    main()
