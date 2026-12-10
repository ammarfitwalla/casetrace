#!/usr/bin/env python
"""Compute paired bootstrap statistics and a reproducibility manifest.

Example:

    uv run python scripts/benchmark_stats.py results/runs.jsonl \
        --baseline all_at_once --treatment structure_first \
        --out-json results/benchmark_stats.json \
        --out-md results/benchmark_stats.md \
        --manifest results/benchmark_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from casetrace import __version__
from casetrace.attributor import (
    ALL_AT_ONCE_SYSTEM_PROMPT,
    STRUCTURE_SYSTEM_PROMPT,
    STRUCTURE_SYSTEM_PROMPT_TRUNCATED,
)
from casetrace.baselines import (
    BINARY_SEARCH_SYSTEM_PROMPT,
    STEP_BY_STEP_SYSTEM_PROMPT,
)
from casetrace.benchmark import compare, render_stats_markdown
from casetrace.report import load_run_logs


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _input_files(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files.extend(sorted(item.rglob("*.jsonl")))
        else:
            files.append(item)
    return files


def _git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    commit = completed.stdout.strip()
    return commit or None


def _manifest(
    *,
    args: argparse.Namespace,
    run_logs: list[Any],
    stats: list[Any],
) -> dict[str, Any]:
    files = _input_files(args.inputs)
    file_entries: list[dict[str, Any]] = []
    for path in files:
        payload = path.read_bytes()
        file_entries.append(
            {
                "path": str(path),
                "bytes": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "casetrace_version": __version__,
        "git_commit": _git_commit(),
        "command": sys.argv,
        "inputs": file_entries,
        "run_logs": len(run_logs),
        "comparison": {
            "baseline": args.baseline,
            "treatment": args.treatment,
            "bootstrap_iterations": args.bootstrap,
            "seed": args.seed,
            "require_pairs": not args.allow_unpaired,
        },
        "datasets": sorted({log.dataset for log in run_logs}),
        "dataset_revision": args.dataset_revision,
        "models": sorted({log.model for log in run_logs}),
        "pairs": sum(item.pairs for item in stats),
        "prompt_sha256": {
            "all_at_once": _sha256_text(ALL_AT_ONCE_SYSTEM_PROMPT),
            "structure_first": _sha256_text(STRUCTURE_SYSTEM_PROMPT),
            "structure_first_truncated": _sha256_text(
                STRUCTURE_SYSTEM_PROMPT_TRUNCATED
            ),
            "binary_search": _sha256_text(BINARY_SEARCH_SYSTEM_PROMPT),
            "step_by_step": _sha256_text(STEP_BY_STEP_SYSTEM_PROMPT),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute paired bootstrap statistics from CaseTrace JSONL run logs."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Run-log JSONL file(s) or directories.",
    )
    parser.add_argument(
        "--baseline",
        default="all_at_once",
        help="Baseline config name (default: all_at_once).",
    )
    parser.add_argument(
        "--treatment",
        default="structure_first",
        help="Treatment config name (default: structure_first).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        help="Bootstrap iterations (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Bootstrap random seed (default: 42).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        help="Optional path for machine-readable statistics.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        help="Optional path for Markdown statistics. Defaults to stdout.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional path for the reproducibility manifest.",
    )
    parser.add_argument(
        "--dataset-revision",
        default=None,
        help=(
            "Optional Hugging Face commit SHA or other dataset revision label "
            "to record in the manifest."
        ),
    )
    parser.add_argument(
        "--allow-unpaired",
        action="store_true",
        help="Report only paired traces instead of failing on missing pairs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run_logs = load_run_logs(args.inputs)
        stats = compare(
            run_logs,
            baseline=args.baseline,
            treatment=args.treatment,
            iterations=args.bootstrap,
            seed=args.seed,
            require_pairs=not args.allow_unpaired,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not stats:
        print("error: no paired comparisons found", file=sys.stderr)
        return 2

    markdown = render_stats_markdown(stats)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")
        print(f"wrote {args.out_md}")
    else:
        print(markdown, end="")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                [asdict(item) for item in stats],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.out_json}")

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(
                _manifest(args=args, run_logs=run_logs, stats=list(stats)),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.manifest}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
