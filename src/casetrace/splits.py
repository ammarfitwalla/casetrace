"""Deterministic split manifests for benchmark evaluation.

A split manifest is a JSON object with an ordered ``ids`` list. It can be
created by ``scripts/freeze_splits.py`` and passed to ``casetrace eval
--split`` or ``evaluate(..., split=...)``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .graph import estimate_tokens, render_context
from .schemas import Trajectory

SHORT_MAX_TOKENS = 3000
LONG_MIN_TOKENS = 12000


@dataclass(frozen=True)
class SplitManifest:
    """A frozen, ordered set of trace IDs plus its selection metadata."""

    dataset: str
    seed: int
    ids: tuple[str, ...]
    buckets: dict[str, int]
    source: str | None = None
    revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready manifest."""

        return {
            "dataset": self.dataset,
            "seed": self.seed,
            "source": self.source,
            "revision": self.revision,
            "buckets": self.buckets,
            "ids": list(self.ids),
        }


def load_split_ids(path: str | Path) -> list[str]:
    """Read an ordered ID list from a split manifest.

    Accepts a JSON array or an object containing ``ids``, ``trace_ids``, or
    ``run_ids``. Duplicate IDs are removed while preserving order.
    """

    source = Path(path)
    try:
        decoded = json.loads(source.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"cannot read split manifest {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid split manifest {source}: {exc}") from exc

    raw_ids: Any
    if isinstance(decoded, list):
        raw_ids = decoded
    elif isinstance(decoded, dict):
        raw_ids = (
            decoded.get("ids")
            or decoded.get("trace_ids")
            or decoded.get("run_ids")
        )
    else:
        raw_ids = None

    if not isinstance(raw_ids, list):
        raise ValueError(
            f"split manifest {source} must contain an 'ids' list"
        )

    ids: list[str] = []
    seen: set[str] = set()
    for value in raw_ids:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"split manifest {source} contains a non-string ID")
        trace_id = value.strip()
        if trace_id not in seen:
            seen.add(trace_id)
            ids.append(trace_id)
    if not ids:
        raise ValueError(f"split manifest {source} is empty")
    return ids


def filter_by_ids(
    trajectories: Sequence[Trajectory],
    ids: Sequence[str],
) -> list[Trajectory]:
    """Return trajectories in manifest order, raising on missing IDs."""

    by_id = {trajectory.id: trajectory for trajectory in trajectories}
    missing = [trace_id for trace_id in ids if trace_id not in by_id]
    if missing:
        preview = ", ".join(repr(value) for value in missing[:5])
        suffix = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
        raise ValueError(
            f"split manifest references {len(missing)} missing trace IDs: "
            f"{preview}{suffix}"
        )
    return [by_id[trace_id] for trace_id in ids]


def select_heldout(
    trajectories: Sequence[Trajectory],
    *,
    short: int = 20,
    long: int = 20,
    seed: int = 42,
    short_max_tokens: int = SHORT_MAX_TOKENS,
    long_min_tokens: int = LONG_MIN_TOKENS,
    dataset: str = "whowhen_pro_text",
) -> SplitManifest:
    """Select a reproducible short/long held-out slice by token count.

    Selection always uses the documented ~4 characters/token estimate so the
    same manifest is produced with or without the optional ``tiktoken`` extra.
    """

    if short < 0 or long < 0:
        raise ValueError("short and long counts must be non-negative")
    if short + long == 0:
        raise ValueError("at least one trace must be selected")
    if short_max_tokens >= long_min_tokens:
        raise ValueError("short_max_tokens must be below long_min_tokens")

    short_pool: list[Trajectory] = []
    long_pool: list[Trajectory] = []
    for trajectory in trajectories:
        tokens = estimate_tokens(render_context(trajectory, max_chars=None))
        if tokens < short_max_tokens:
            short_pool.append(trajectory)
        elif tokens >= long_min_tokens:
            long_pool.append(trajectory)

    if len(short_pool) < short:
        raise ValueError(
            f"need {short} short traces under {short_max_tokens} tokens, "
            f"found {len(short_pool)}"
        )
    if len(long_pool) < long:
        raise ValueError(
            f"need {long} long traces at or above {long_min_tokens} tokens, "
            f"found {len(long_pool)}"
        )

    rng = random.Random(seed)
    selected = [
        *rng.sample(short_pool, short),
        *rng.sample(long_pool, long),
    ]
    order = {trajectory.id: position for position, trajectory in enumerate(trajectories)}
    selected.sort(key=lambda trajectory: order[trajectory.id])

    return SplitManifest(
        dataset=dataset,
        seed=seed,
        ids=tuple(trajectory.id for trajectory in selected),
        buckets={"short": short, "long": long},
    )


def write_split_manifest(path: str | Path, manifest: SplitManifest) -> Path:
    """Write a split manifest as stable, indented JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


__all__ = [
    "LONG_MIN_TOKENS",
    "SHORT_MAX_TOKENS",
    "SplitManifest",
    "filter_by_ids",
    "load_split_ids",
    "select_heldout",
    "write_split_manifest",
]
