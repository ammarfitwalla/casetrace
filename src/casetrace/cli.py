"""Command-line interface for CaseTrace."""

from __future__ import annotations

import importlib.resources
import json
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .adapters import BENCHMARK_DATASETS, AdapterError, load_trajectory
from .api import (
    Attribution,
    build_report,
)
from .api import (
    attribute as attribute_trace,
)
from .api import (
    evaluate as evaluate_traces,
)
from .attributor import AttributionError, AttributionResult
from .graph import (
    DependencyGraph,
    PruneResult,
    ReferenceIssue,
    ReferenceValidationError,
    build_graph,
    prune_trajectory,
    step_tokens,
    validate_references,
)
from .pricing import estimate_cost_usd
from .providers.base import ProviderError
from .report import GroupSummary, load_run_logs, summarize
from .schemas import ConfigName, RunLog, Step, Trajectory, VerdictType

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Deterministic root-cause attribution for multi-agent AI failures.",
)
console = Console()
err_console = Console(stderr=True)

_SAMPLE_TRACES: dict[str, str] = {
    "fault": "sample_fault_trace.jsonl",
    "clean": "sample_clean_trace.jsonl",
}


@app.command()
def graph(
    trace: Annotated[Path, typer.Argument(help="Path to a trajectory JSON or JSONL file")],
    trace_index: Annotated[
        int | None,
        typer.Option(
            "--trace-index",
            help="Select a 0-based trace position when the file contains several",
        ),
    ] = None,
    trace_id: Annotated[
        str | None,
        typer.Option(
            "--trace-id",
            help="Select a trace by its 'id' when the file contains several",
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON instead of tables")
    ] = False,
    max_chars: Annotated[
        int | None,
        typer.Option(
            "--max-chars",
            help=(
                "Opt in to lossy truncation of unreferenced tool payloads. "
                "Omit for lossless full context."
            ),
        ),
    ] = None,
    strict_references: Annotated[
        bool,
        typer.Option(
            "--strict-references",
            help="Fail instead of warning on dangling, self, or forward references",
        ),
    ] = False,
) -> None:
    """Print the handoff/tool-dependency graph and pruning savings (no LLM call)."""

    trajectory = _load_trajectory(trace, index=trace_index, trace_id=trace_id)
    reference_issues = validate_references(trajectory)
    if strict_references and reference_issues:
        _fail(str(ReferenceValidationError(reference_issues)))
    if not as_json:
        _print_reference_warnings(reference_issues)

    dependency_graph = build_graph(trajectory)
    try:
        pruned = prune_trajectory(trajectory, max_chars=max_chars)
    except ValueError as exc:
        _fail(str(exc))
    if not as_json:
        _print_pruning_warnings(pruned.warnings)

    if as_json:
        payload = {
            "trace_id": trajectory.id,
            "steps": [
                {
                    "index": step.index,
                    "agent": step.agent,
                    "kind": step.kind.value,
                    "status": step.status.value,
                }
                for step in trajectory.sorted_steps()
            ],
            "graph": dependency_graph.to_dict(),
            "tokens": {
                "original": pruned.original_tokens,
                "pruned": pruned.pruned_tokens,
                "saved": pruned.saved_tokens,
                "reduction_pct": round(pruned.reduction_pct, 1),
            },
            "pruning": {
                "max_chars": pruned.max_chars,
                "warnings": list(pruned.warnings),
            },
            "truncated_steps": list(pruned.truncated_steps),
            "reference_issues": [
                issue.to_dict() for issue in reference_issues
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    _render_graph(trajectory, dependency_graph, pruned)


@app.command()
def analyze(
    trace: Annotated[Path, typer.Argument(help="Path to a trajectory JSON or JSONL file")],
    trace_index: Annotated[
        int | None,
        typer.Option(
            "--trace-index",
            help="Select a 0-based trace position when the file contains several",
        ),
    ] = None,
    trace_id: Annotated[
        str | None,
        typer.Option(
            "--trace-id",
            help="Select a trace by its 'id' when the file contains several",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help=(
                "Attribution mode: structure_first, all_at_once, "
                "binary_search, or step_by_step"
            ),
        ),
    ] = "structure_first",
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help="stub | gemini | openai | nvidia | anthropic | ollama",
        ),
    ] = "stub",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model ID for a real provider (optional)"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Append a protocol-shaped JSONL run log to this file"),
    ] = None,
    max_chars: Annotated[
        int | None,
        typer.Option(
            "--max-chars",
            help=(
                "Opt in to lossy truncation of unreferenced tool payloads "
                "(structure_first only). Omit for lossless full context."
            ),
        ),
    ] = None,
    strict_references: Annotated[
        bool,
        typer.Option(
            "--strict-references",
            help="Fail instead of warning on dangling, self, or forward references",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON instead of a panel")
    ] = False,
) -> None:
    """Attribute one trace to an agent, step, and error mode."""

    trajectory = _load_trajectory(trace, index=trace_index, trace_id=trace_id)
    if strict_references:
        issues = validate_references(trajectory)
        if issues:
            _fail(str(ReferenceValidationError(issues)))
    attribution = _attribute_trace(
        trajectory,
        config=mode,
        provider=provider,
        model=model,
        out=out,
        max_chars=max_chars,
        strict_references=strict_references,
    )
    if not as_json:
        _print_reference_warnings(attribution.reference_issues)
        _print_pruning_warnings(attribution.pruning_warnings)
    _emit_attribution(
        attribution,
        out=out,
        as_json=as_json,
        include_graph=False,
    )


@app.command("eval")
def eval_command(
    dataset: Annotated[
        str,
        typer.Option(
            "--dataset",
            help=(
                "Dataset name: controlled_mixed, generic_jsonl, "
                "whowhen_v1_algo, whowhen_v1_handcrafted, or whowhen_pro_text"
            ),
        ),
    ] = "controlled_mixed",
    traces: Annotated[
        Path | None,
        typer.Option(
            "--traces",
            help=(
                "Local JSON/JSONL file or directory for generic_jsonl and "
                "Who&When datasets"
            ),
        ),
    ] = None,
    split: Annotated[
        Path | None,
        typer.Option(
            "--split",
            help="Optional split-manifest JSON; filters trace IDs in manifest order",
        ),
    ] = None,
    config: Annotated[
        str,
        typer.Option(
            "--config",
            help=(
                "structure_first, all_at_once, binary_search, or step_by_step"
            ),
        ),
    ] = "structure_first",
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help="stub | gemini | openai | nvidia | anthropic | ollama",
        ),
    ] = "stub",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model ID for a real provider (optional)"),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Append resumable JSONL run logs here"),
    ] = Path("results/runs.jsonl"),
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Evaluate only the first N traces"),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Skip runs already present in --out",
        ),
    ] = True,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Truncate --out before running"),
    ] = False,
    max_chars: Annotated[
        int | None,
        typer.Option(
            "--max-chars",
            help=(
                "Opt in to lossy truncation of unreferenced tool payloads "
                "(structure_first only). Omit for lossless full context."
            ),
        ),
    ] = None,
    strict_references: Annotated[
        bool,
        typer.Option(
            "--strict-references",
            help="Fail before writing any logs on invalid references",
        ),
    ] = False,
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error",
            help=(
                "Skip traces that exhaust provider retries; record them in "
                "<out>.failures.jsonl and keep going"
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit a machine-readable summary"),
    ] = False,
) -> None:
    """Run a batch evaluation and append protocol-shaped run logs."""

    key = dataset.strip().lower()
    source: str | Path
    data: Path | None = None
    if key == "controlled_mixed":
        source = "controlled_mixed"
        dataset_label = "controlled_mixed"
    elif key in {"generic_jsonl", "jsonl"}:
        if traces is None:
            _fail("--traces PATH is required when --dataset generic_jsonl")
        source = traces
        dataset_label = "generic_jsonl"
    elif key in BENCHMARK_DATASETS:
        if traces is None:
            _fail(f"--traces PATH is required when --dataset {key}")
        source = key
        data = traces
        dataset_label = key
    else:
        _fail(
            f"dataset {dataset!r} is not supported; use controlled_mixed, "
            "generic_jsonl, whowhen_v1_algo, whowhen_v1_handcrafted, or "
            "whowhen_pro_text"
        )

    try:
        evaluation = evaluate_traces(
            source,
            data=data,
            split=split,
            config=config,
            provider=provider,
            model=model,
            out=out,
            limit=limit,
            resume=resume,
            overwrite=overwrite,
            progress=None if as_json else _print_eval_progress,
            max_chars=max_chars,
            strict_references=strict_references,
            continue_on_error=continue_on_error,
        )
    except (AttributionError, ProviderError, ValueError) as exc:
        _fail(str(exc))

    if not as_json:
        _print_reference_warnings_flat(
            [
                issue
                for _, issues in evaluation.reference_issues
                for issue in issues
            ]
        )

    overall = evaluation.summary
    display_dataset = (
        evaluation.dataset if key in BENCHMARK_DATASETS else dataset_label
    )
    if as_json:
        payload = {
            "dataset": display_dataset,
            "config": evaluation.config.value,
            "model": evaluation.model,
            "processed": evaluation.outcome.processed,
            "skipped": evaluation.outcome.skipped,
            "written": evaluation.outcome.written,
            "failed": evaluation.outcome.failed,
            "failures": [
                failure.to_dict() for failure in evaluation.outcome.failures
            ],
            "failures_path": (
                str(evaluation.outcome.failures_path)
                if evaluation.outcome.failures_path is not None
                else None
            ),
            "out": str(out),
            "pruning": {"max_chars": evaluation.max_chars},
            "reference_issues": [
                {
                    "trace_id": trace_id,
                    "issues": [issue.to_dict() for issue in issues],
                }
                for trace_id, issues in evaluation.reference_issues
            ],
            "summary": overall.model_dump(mode="json") if overall else None,
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    console.print(
        f"evaluated {evaluation.outcome.processed} traces for "
        f"{display_dataset}: wrote {evaluation.outcome.written}, "
        f"skipped {evaluation.outcome.skipped}, "
        f"failed {evaluation.outcome.failed} -> {out}"
    )
    if evaluation.outcome.failed:
        err_console.print(
            f"[yellow]warning:[/] {evaluation.outcome.failed} trace(s) exhausted "
            f"provider retries; see {evaluation.outcome.failures_path}"
        )
    if overall is not None:
        _print_eval_summary(overall)


@app.command("report")
def report_command(
    input: Annotated[
        Path,
        typer.Option("--input", help="Run-log JSONL file or directory"),
    ] = Path("results"),
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Write Markdown here instead of stdout"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable summaries"),
    ] = False,
) -> None:
    """Build Markdown or JSON summary tables from committed run logs."""

    if as_json:
        run_logs = _load_run_logs(input)
        if not run_logs:
            _fail(f"no run logs found under {input}")
        payload = {
            "overall": [
                summary.model_dump(mode="json")
                for summary in summarize(run_logs, by_bucket=False)
            ],
            "by_token_bucket": [
                summary.model_dump(mode="json")
                for summary in summarize(run_logs, by_bucket=True)
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    try:
        markdown = build_report(input, out=out)
    except (OSError, ValueError) as exc:
        _fail(str(exc))

    if out is not None:
        console.print(f"wrote report to {out}")
        return
    typer.echo(markdown, nl=False)


@app.command()
def demo(
    trace: Annotated[
        str,
        typer.Option("--trace", help="Bundled sample to run: fault or clean"),
    ] = "fault",
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON")
    ] = False,
) -> None:
    """Run the offline stub on a bundled sample trace (no API key, no network)."""

    filename = _SAMPLE_TRACES.get(trace.strip().lower())
    if filename is None:
        _fail(f"unknown sample {trace!r}; choose one of: fault, clean")

    resource = importlib.resources.files("casetrace").joinpath("data", filename)
    with importlib.resources.as_file(resource) as path:
        trajectory = _load_trajectory(path)

    if as_json:
        attribution = _attribute_trace(
            trajectory,
            config=ConfigName.STRUCTURE_FIRST,
            provider="stub",
        )
        _emit_attribution(attribution, out=None, as_json=True, include_graph=True)
        return

    console.print(f"[bold]CaseTrace demo[/] - offline stub on {filename}")
    _render_graph(trajectory, build_graph(trajectory), prune_trajectory(trajectory))
    attribution = _attribute_trace(
        trajectory,
        config=ConfigName.STRUCTURE_FIRST,
        provider="stub",
    )
    _emit_attribution(attribution, out=None, as_json=False, include_graph=False)


@app.command()
def version() -> None:
    """Print the installed CaseTrace version."""

    typer.echo(f"casetrace {__version__}")


def _attribute_trace(
    trace: Trajectory | Path,
    *,
    config: ConfigName | str,
    provider: str,
    model: str | None = None,
    out: Path | None = None,
    max_chars: int | None = None,
    strict_references: bool = False,
) -> Attribution:
    try:
        return attribute_trace(
            trace,
            config=config,
            provider=provider,
            model=model,
            out=out,
            max_chars=max_chars,
            strict_references=strict_references,
        )
    except (AttributionError, ProviderError, ValueError) as exc:
        _fail(str(exc))


def _emit_attribution(
    attribution: Attribution,
    *,
    out: Path | None,
    as_json: bool,
    include_graph: bool,
) -> None:
    if out is not None and not as_json:
        console.print(f"wrote run log to {out}")

    if as_json:
        cost = estimate_cost_usd(
            attribution.model,
            attribution.result.input_tokens,
            attribution.result.output_tokens,
        )
        payload: dict[str, object] = {
            "trace_id": attribution.trajectory.id,
            "config": attribution.config.value,
            "model": attribution.model,
            "verdict": attribution.verdict.model_dump(mode="json"),
            "tokens": _token_payload(attribution.result),
            "systems_cost": {
                "llm_calls": attribution.result.llm_calls,
                "input_tokens": attribution.result.input_tokens,
                "output_tokens": attribution.result.output_tokens,
                "parse_failures": attribution.result.parse_failures,
                "cost_usd": cost.usd,
                "cost_basis": cost.basis,
                "latency_ms": attribution.result.latency_ms,
            },
            "pruning": {
                "max_chars": attribution.max_chars,
                "truncated_steps": list(attribution.truncated_steps),
                "warnings": list(attribution.pruning_warnings),
            },
            "reference_issues": [
                issue.to_dict() for issue in attribution.reference_issues
            ],
        }
        if include_graph:
            payload["graph"] = attribution.graph.to_dict()
        typer.echo(json.dumps(payload, indent=2))
        return

    _print_result(attribution.result)


def _render_graph(
    trajectory: Trajectory,
    dependency_graph: DependencyGraph,
    pruned: PruneResult,
) -> None:
    console.print(
        f"[bold]CaseTrace graph[/] - {trajectory.id} "
        f"({len(trajectory.steps)} steps, {len(dependency_graph.edges)} edges)"
    )
    steps_table = Table(show_header=True, header_style="bold")
    steps_table.add_column("step", justify="right")
    steps_table.add_column("agent")
    steps_table.add_column("kind")
    steps_table.add_column("refs")
    steps_table.add_column("status")
    steps_table.add_column("tokens", justify="right")
    for step in trajectory.sorted_steps():
        refs = ",".join(str(reference) for reference in step.references) or "-"
        status = "ERROR" if step.status.value == "error" else "ok"
        steps_table.add_row(
            str(step.index),
            step.agent,
            _kind_label(step),
            refs,
            status,
            str(step_tokens(step)),
        )
    console.print(steps_table)

    if dependency_graph.edges:
        edges_table = Table(title="edges", show_header=True, header_style="bold")
        edges_table.add_column("from", justify="right")
        edges_table.add_column("to", justify="right")
        edges_table.add_column("kind")
        edges_table.add_column("label")
        for edge in dependency_graph.edges:
            edges_table.add_row(
                str(edge.source), str(edge.target), edge.kind, edge.label or "-"
            )
        console.print(edges_table)

    console.print(
        f"tokens: {pruned.pruned_tokens} pruned / {pruned.original_tokens} original "
        f"(saved {pruned.saved_tokens}, {pruned.reduction_pct:.1f}%)"
    )
    if pruned.truncated_steps:
        console.print(f"truncated unreferenced tool steps: {list(pruned.truncated_steps)}")


def _token_payload(result: AttributionResult) -> dict[str, int | float]:
    return {
        "original": result.original_tokens,
        "pruned": result.pruned_tokens,
        "saved": result.saved_tokens,
        "reduction_pct": round(result.reduction_pct, 1),
    }


def _load_trajectory(
    path: Path,
    *,
    index: int | None = None,
    trace_id: str | None = None,
) -> Trajectory:
    try:
        return load_trajectory(path, index=index, trace_id=trace_id)
    except (AdapterError, OSError) as exc:
        _fail(str(exc))


def _load_run_logs(path: Path) -> list[RunLog]:
    try:
        return load_run_logs(path)
    except (OSError, ValueError) as exc:
        _fail(str(exc))


def _print_reference_warnings_flat(issues: list[ReferenceIssue]) -> None:
    if not issues:
        return
    err_console.print(
        f"[yellow]warning:[/] {len(issues)} invalid reference(s) detected"
    )
    for issue in issues[:3]:
        err_console.print(f"  - {issue}")
    if len(issues) > 3:
        err_console.print(f"  - ... and {len(issues) - 3} more")


def _print_reference_warnings(issues: tuple[ReferenceIssue, ...]) -> None:
    _print_reference_warnings_flat(list(issues))


def _print_pruning_warnings(warnings: tuple[str, ...]) -> None:
    for warning in warnings:
        err_console.print(f"[yellow]warning:[/] {warning}")


def _print_eval_progress(
    position: int,
    total: int,
    trajectory: Trajectory,
    result: AttributionResult | None,
) -> None:
    prefix = f"[{position}/{total}] {trajectory.id}"
    if result is None:
        console.print(f"{prefix}: skip (already logged)")
        return
    verdict = result.verdict
    if verdict.verdict is VerdictType.FAULT:
        detail = f"FAULT {verdict.agent or '?'} @ step {verdict.step}"
    else:
        detail = verdict.verdict.value
    console.print(f"{prefix}: {detail}")


def _print_eval_summary(summary: GroupSummary) -> None:
    console.print(
        f"runs {summary.runs} (fault {summary.fault_runs}, "
        f"clean {summary.clean_runs}) | "
        f"agent {_fmt_pct(summary.agent_accuracy)} | "
        f"exact {_fmt_pct(summary.exact_step_accuracy)} | "
        f"within-1 {_fmt_pct(summary.within_1_step_accuracy)} | "
        f"mode F1 {_fmt_pct(summary.error_mode_macro_f1)} | "
        f"joint {_fmt_pct(summary.joint_accuracy)} | "
        f"false alarm {_fmt_pct(summary.false_alarm_rate)} | "
        f"abstain {_fmt_pct(summary.abstention_rate)} | "
        f"parse fail {summary.parse_failures} | "
        f"cost {_fmt_cost(summary)}"
    )
    if summary.model == "stub":
        console.print(
            "[yellow]note:[/] model=stub is the offline demo judge, "
            "not a real model."
        )


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _fmt_cost(summary: GroupSummary) -> str:
    if summary.cost_basis == "unknown":
        return "n/a"
    if summary.cost_basis == "mixed":
        return f"${summary.total_cost_usd:.4f}*"
    if summary.cost_basis == "not_applicable":
        return "-"
    return f"${summary.total_cost_usd:.4f}"


def _kind_label(step: Step) -> str:
    if step.tool_name:
        return f"{step.kind.value}:{step.tool_name}"
    return step.kind.value


def _print_result(result: AttributionResult) -> None:
    verdict = result.verdict
    if verdict.verdict is VerdictType.FAULT:
        title = f"FAULT: {verdict.agent or 'unknown agent'}"
        if verdict.step is not None:
            title += f" at step {verdict.step}"
        border = "red"
    elif verdict.verdict is VerdictType.NO_FAULT:
        title = "NO FAULT"
        border = "green"
    else:
        title = "ABSTAIN"
        border = "yellow"

    details = Table.grid(padding=(0, 2))
    details.add_column(style="bold cyan", justify="right")
    details.add_column()
    details.add_row("agent", verdict.agent or "-")
    details.add_row("step", str(verdict.step) if verdict.step is not None else "-")
    details.add_row("error mode", verdict.error_mode or "-")
    details.add_row("confidence", f"{verdict.confidence:.2f}")
    details.add_row("evidence", verdict.evidence or "-")
    console.print(Panel(details, title=title, border_style=border))
    console.print(
        f"context tokens: {result.pruned_tokens} "
        f"(saved {result.saved_tokens}, {result.reduction_pct:.1f}%) | "
        f"llm calls: {result.llm_calls} | "
        f"parse failures: {result.parse_failures} | {result.latency_ms} ms"
    )


def _fail(message: str) -> NoReturn:
    err_console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(code=2)


if __name__ == "__main__":  # pragma: no cover
    app()
