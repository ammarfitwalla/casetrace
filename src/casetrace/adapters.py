"""Load user traces into the normalized :class:`~casetrace.schemas.Trajectory`.

The generic adapter accepts either a single JSON object, a JSON array of
objects, or JSONL with one object per line. Benchmark-specific adapters
(Who&When v1 and Who&When Pro) are planned for a later release.
"""

from __future__ import annotations

import importlib.resources
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .schemas import Trajectory

CONTROLLED_DATASET = "controlled_mixed"
CONTROLLED_SUITE_FILE = "controlled_mixed.jsonl"


class AdapterError(ValueError):
    """Raised when a trace file cannot be read or normalized."""


def parse_trajectory(payload: dict[str, Any]) -> Trajectory:
    """Validate one decoded JSON object as a :class:`Trajectory`."""

    try:
        return Trajectory.model_validate(payload)
    except ValidationError as exc:
        raise AdapterError(f"invalid trajectory: {exc}") from exc


def load_trajectories(path: str | Path) -> list[Trajectory]:
    """Load every trajectory contained in ``path``."""

    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdapterError(f"cannot read {source}: {exc}") from exc

    stripped = text.strip()
    if not stripped:
        raise AdapterError(f"{source} is empty")

    if stripped[0] in "{[":
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            return [parse_trajectory(decoded)]
        if isinstance(decoded, list):
            return [_require_object(item) for item in decoded]

    trajectories: list[Trajectory] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdapterError(
                f"invalid JSON on line {line_number} of {source}: {exc}"
            ) from exc
        trajectories.append(_require_object(decoded))

    if not trajectories:
        raise AdapterError(f"no trajectories found in {source}")
    return trajectories


def load_trajectory(path: str | Path) -> Trajectory:
    """Load the first trajectory in ``path``.

    The CLI operates on one trace at a time; use :func:`load_trajectories`
    for batch work.
    """

    return load_trajectories(path)[0]


def load_controlled_suite() -> list[Trajectory]:
    """Load the bundled 40-trace controlled fault/clean suite."""

    resource = importlib.resources.files("casetrace").joinpath(
        "data", CONTROLLED_SUITE_FILE
    )
    with importlib.resources.as_file(resource) as path:
        return load_trajectories(path)


def _require_object(value: Any) -> Trajectory:
    if not isinstance(value, dict):
        raise AdapterError(f"expected a JSON object, got {type(value).__name__}")
    return parse_trajectory(value)


__all__ = [
    "CONTROLLED_DATASET",
    "CONTROLLED_SUITE_FILE",
    "AdapterError",
    "load_controlled_suite",
    "load_trajectories",
    "load_trajectory",
    "parse_trajectory",
]
