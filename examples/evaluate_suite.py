"""Evaluate the bundled controlled suite and build a Markdown report.

Run from the repository root:

    python examples/evaluate_suite.py

The second run resumes from the first: already logged runs are skipped.
"""

from pathlib import Path

from casetrace import build_report, evaluate


def main() -> None:
    out = Path("results/controlled.jsonl")
    report = Path("results/controlled.md")

    evaluation = evaluate("controlled_mixed", out=out)
    summary = evaluation.summary
    if summary is None:
        raise SystemExit("no run logs were produced")

    print(
        f"evaluated {evaluation.outcome.processed} traces: "
        f"wrote {evaluation.outcome.written}, "
        f"skipped {evaluation.outcome.skipped}, "
        f"failed {evaluation.outcome.failed}"
    )
    print(
        f"runs {summary.runs} (fault {summary.fault_runs}, "
        f"clean {summary.clean_runs})"
    )
    print(f"exact-step accuracy: {summary.exact_step_accuracy}")
    print(f"false-alarm rate: {summary.false_alarm_rate}")

    build_report(out, out=report)
    print(f"wrote report: {report}")


if __name__ == "__main__":
    main()
