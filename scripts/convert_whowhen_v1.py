"""Convert Who&When v1 parquet files into CaseTrace-compatible JSONL.

The output is normalized to the field names expected by
``casetrace.adapters.parse_whowhen_v1`` / ``load_whowhen_v1``:

- question_ID, question, history, is_correct, mistake_agent, mistake_step,
  mistake_reason, ground_truth

Usage:
    python scripts/convert_whowhen_v1.py \
        --input who_and_when_parquet/Algorithm-Generated.parquet \
        --variant algorithm_generated \
        --out data/whowhen_v1_algo.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _native(value: Any) -> Any:
    """Convert pandas/numpy values to JSON-native Python values."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    # numpy arrays
    if hasattr(value, "tolist"):
        return _native(value.tolist())
    # numpy scalars
    if hasattr(value, "item"):
        try:
            return _native(value.item())
        except (TypeError, ValueError):
            pass
    # pandas missing values (NaN, NaT, pd.NA)
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _normalize_history(history: Any) -> list[dict[str, Any]]:
    native = _native(history)
    if not isinstance(native, list):
        raise ValueError(f"history must be a list, got {type(native).__name__}")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(native):
        if not isinstance(item, dict):
            raise ValueError(f"history[{i}] must be an object")
        msg: dict[str, Any] = {
            "content": _native(item.get("content", "")) or "",
        }
        name = _native(item.get("name"))
        if name is not None:
            msg["name"] = name
        role = _native(item.get("role"))
        if role is not None:
            msg["role"] = role
        # preserve any extra fields
        for k, v in item.items():
            if k not in msg:
                msg[k] = _native(v)
        out.append(msg)
    return out


def normalize_row(row: dict[str, Any], *, variant: str) -> dict[str, Any]:
    row = {k: _native(v) for k, v in row.items()}

    is_correct = row.get("is_correct")
    if is_correct is None:
        # Hand-Crafted uses is_corrected
        is_correct = row.get("is_corrected")
    is_correct = bool(is_correct) if is_correct is not None else False

    ground_truth = row.get("ground_truth")
    if ground_truth is None:
        ground_truth = row.get("groundtruth")

    mistake_reason = row.get("mistake_reason")
    if mistake_reason is None:
        mistake_reason = row.get("mistake_type")

    record: dict[str, Any] = {
        "question_ID": row.get("question_ID") or row.get("id"),
        "question": row.get("question"),
        "ground_truth": ground_truth,
        "history": _normalize_history(row.get("history")),
        "is_correct": is_correct,
        "mistake_agent": row.get("mistake_agent"),
        "mistake_step": row.get("mistake_step"),
        "mistake_reason": mistake_reason,
        # preserve useful provenance
        "mistake_type": row.get("mistake_type"),
        "variant": variant,
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input parquet/JSON/JSONL path")
    parser.add_argument(
        "--variant",
        required=True,
        choices=["algorithm_generated", "hand_crafted"],
        help="Who&When v1 variant",
    )
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit")
    args = parser.parse_args()

    inp = Path(args.input)
    if inp.suffix.lower() == ".parquet":
        df = pd.read_parquet(inp)
        rows = df.to_dict("records")
    elif inp.suffix.lower() in {".json", ".jsonl"}:
        text = inp.read_text(encoding="utf-8")
        if inp.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            obj = json.loads(text)
            rows = obj if isinstance(obj, list) else [obj]
    else:
        raise SystemExit(f"Unsupported input format: {inp.suffix}")

    if args.limit is not None:
        rows = rows[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            record = normalize_row(row, variant=args.variant)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} records to {out}")


if __name__ == "__main__":
    main()
