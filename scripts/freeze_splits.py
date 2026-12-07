"""Freeze a deterministic short/long held-out benchmark slice.

Example:

    python scripts/freeze_splits.py \\
        --dataset whowhen_pro_text \\
        --input data/whowhen-pro/data/text.jsonl \\
        --out splits/whowhen_pro_heldout.json \\
        --seed 42 --short 20 --long 20
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from casetrace.adapters import (
    WHOWHEN_PRO_DATASETS,
    WHOWHEN_V1_DATASETS,
    AdapterError,
    load_trajectories,
    load_whowhen_pro,
    load_whowhen_v1,
)
from casetrace.splits import (
    LONG_MIN_TOKENS,
    SHORT_MAX_TOKENS,
    select_heldout,
    write_split_manifest,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze a deterministic benchmark held-out slice.",
    )
    parser.add_argument(
        "--dataset",
        default="whowhen_pro_text",
        help="Dataset label: whowhen_pro_text, whowhen_v1_algo, "
        "whowhen_v1_handcrafted, or generic_jsonl",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Local JSON/JSONL file or benchmark directory",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination split-manifest JSON",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face dataset commit SHA to record in the manifest",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short", type=int, default=20)
    parser.add_argument("--long", type=int, default=20)
    parser.add_argument(
        "--short-max-tokens",
        type=int,
        default=SHORT_MAX_TOKENS,
    )
    parser.add_argument(
        "--long-min-tokens",
        type=int,
        default=LONG_MIN_TOKENS,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    key = args.dataset.strip().lower()
    try:
        if key in WHOWHEN_PRO_DATASETS:
            trajectories = load_whowhen_pro(args.input)
        elif key in WHOWHEN_V1_DATASETS:
            trajectories = load_whowhen_v1(
                args.input,
                variant=WHOWHEN_V1_DATASETS[key],
            )
        elif key == "generic_jsonl":
            trajectories = load_trajectories(args.input)
        else:
            print(f"error: unknown dataset {args.dataset!r}", file=sys.stderr)
            return 2
    except (AdapterError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    is_benchmark = key in WHOWHEN_PRO_DATASETS or key in WHOWHEN_V1_DATASETS
    dataset_name = trajectories[0].dataset if is_benchmark and trajectories else key
    try:
        manifest = select_heldout(
            trajectories,
            short=args.short,
            long=args.long,
            seed=args.seed,
            short_max_tokens=args.short_max_tokens,
            long_min_tokens=args.long_min_tokens,
            dataset=dataset_name,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    manifest = replace(
        manifest,
        source=str(args.input),
        revision=args.revision,
    )
    destination = write_split_manifest(args.out, manifest)
    print(
        f"wrote {len(manifest.ids)} trace IDs "
        f"({manifest.buckets['short']} short, {manifest.buckets['long']} long) "
        f"to {destination}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
