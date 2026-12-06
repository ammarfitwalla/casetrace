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
from .adapters import AdapterError, load_trajectory
from .attributor import AttributionError, AttributionResult, StructureFirstAttributor
from .baselines import AllAtOnceJudge
from .graph import (
    DependencyGraph,
    PruneResult,
    build_graph,
    prune_trajectory,
    step_tokens,
)
from .providers import create_provider
from .providers.base import Provider, ProviderError
from .runlog import append_run_log, build_run_log
from .schemas import ConfigName, Step, Trajectory, VerdictType

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Deterministic root-cause attribution for multi-agent AI failures.",
)
console = Console()
err_console = Console(stderr=True)

_SUPPORTED_MODES: dict[str, ConfigName] = {
    "structure_first": ConfigName.STRUCTURE_FIRST,
    "all_at_once": ConfigName.ALL_AT_ONCE,
}

_SAMPLE_TRACES: dict[str, str] = {
    "fault": "sample_fault_trace.jsonl",
    "clean": "sample_clean_trace.jsonl",
}


@app.command()
def graph(
    trace: Annotated[Path, typer.Argument(help="Path to a trajectory JSON or JSONL file")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON instead of tables")
    ] = False,
    max_chars: Annotated[
        int,
        typer.Option(
            "--max-chars",
            help="Truncate unreferenced tool payloads beyond this many characters",
        ),
    ] = 400,
) -> None:
    """Print the handoff/tool-dependency graph and pruning savings (no LLM call)."""

    trajectory = _load_trajectory(trace)
    dependency_graph = build_graph(trajectory)
    pruned = prune_trajectory(trajectory, max_chars=max_chars)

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
            "truncated_steps": list(pruned.truncated_steps),
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    _render_graph(trajectory, dependency_graph, pruned)


@app.command()
def analyze(
    trace: Annotated[Path, typer.Argument(help="Path to a trajectory JSON or JSONL file")],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Attribution mode: structure_first or all_at_once"),
    ] = "structure_first",
    provider: Annotated[
        str,
        typer.Option("--provider", help="stub | gemini | openai | anthropic"),
    ] = "stub",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model ID for a real provider (optional)"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Append a protocol-shaped JSONL run log to this file"),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON instead of a panel")
    ] = False,
) -> None:
    """Attribute one trace to an agent, step, and error mode."""

    trajectory = _load_trajectory(trace)
    config = _resolve_config(mode)
    _run_analysis(
        trajectory,
        config=config,
        provider_name=provider,
        model=model,
        out=out,
        as_json=as_json,
    )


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
        _run_analysis(
            trajectory,
            config=ConfigName.STRUCTURE_FIRST,
            provider_name="stub",
            model=None,
            out=None,
            as_json=True,
            include_graph=True,
        )
        return

    console.print(f"[bold]CaseTrace demo[/] - offline stub on {filename}")
    _render_graph(trajectory, build_graph(trajectory), prune_trajectory(trajectory))
    _run_analysis(
        trajectory,
        config=ConfigName.STRUCTURE_FIRST,
        provider_name="stub",
        model=None,
        out=None,
        as_json=False,
    )


@app.command()
def version() -> None:
    """Print the installed CaseTrace version."""

    typer.echo(f"casetrace {__version__}")


def _run_analysis(
    trajectory: Trajectory,
    *,
    config: ConfigName,
    provider_name: str,
    model: str | None,
    out: Path | None,
    as_json: bool,
    include_graph: bool = False,
) -> None:
    resolved = _resolve_provider(provider_name, model)
    model_label = model or (provider_name if resolved is None else resolved.model)

    judge: StructureFirstAttributor | AllAtOnceJudge
    if config is ConfigName.STRUCTURE_FIRST:
        judge = StructureFirstAttributor(resolved)
    else:
        judge = AllAtOnceJudge(resolved)

    try:
        result = judge.attribute(trajectory)
    except (ProviderError, AttributionError) as exc:
        _fail(str(exc))

    if out is not None:
        run_log = build_run_log(trajectory, config, result, model=model_label)
        destination = append_run_log(out, run_log)
        if not as_json:
            console.print(f"wrote run log to {destination}")

    if as_json:
        payload: dict[str, object] = {
            "trace_id": trajectory.id,
            "config": config.value,
            "model": model_label,
            "verdict": result.verdict.model_dump(mode="json"),
            "tokens": _token_payload(result),
            "systems_cost": {
                "llm_calls": result.llm_calls,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_ms": result.latency_ms,
            },
        }
        if include_graph:
            payload["graph"] = result.graph.to_dict()
        typer.echo(json.dumps(payload, indent=2))
        return

    _print_result(result)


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


def _load_trajectory(path: Path) -> Trajectory:
    try:
        return load_trajectory(path)
    except (AdapterError, OSError) as exc:
        _fail(str(exc))


def _resolve_config(mode: str) -> ConfigName:
    key = mode.strip().lower()
    if key not in _SUPPORTED_MODES:
        _fail(
            f"unsupported mode {mode!r}; this release supports "
            f"{', '.join(sorted(_SUPPORTED_MODES))}"
        )
    return _SUPPORTED_MODES[key]


def _resolve_provider(name: str, model: str | None) -> Provider | None:
    try:
        return create_provider(name, model)
    except ProviderError as exc:
        _fail(str(exc))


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
        f"llm calls: {result.llm_calls} | {result.latency_ms} ms"
    )


def _fail(message: str) -> NoReturn:
    err_console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(code=2)


if __name__ == "__main__":  # pragma: no cover
    app()
