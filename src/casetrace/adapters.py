"""Load user traces and public benchmark traces into normalized trajectories.

The generic adapter accepts either a single JSON object, a JSON array of
objects, or JSONL with one object per line. Benchmark adapters normalize the
local JSON/JSONL exports of Who&When v1 and Who&When Pro; benchmark data is
never bundled with the package.
"""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from .schemas import GroundTruth, Step, StepKind, StepStatus, Trajectory

CONTROLLED_DATASET = "controlled_mixed"
CONTROLLED_SUITE_FILE = "controlled_mixed.jsonl"

WHOWHEN_V1_DATASETS: dict[str, str] = {
    "whowhen_v1_algo": "algorithm_generated",
    "whowhen_v1_algorithm_generated": "algorithm_generated",
    "whowhen_v1_handcrafted": "hand_crafted",
    "whowhen_v1_hand_crafted": "hand_crafted",
}
WHOWHEN_PRO_DATASETS = frozenset({"whowhen_pro", "whowhen_pro_text"})
BENCHMARK_DATASETS = frozenset(WHOWHEN_V1_DATASETS) | WHOWHEN_PRO_DATASETS

_V1_DATASET_LABELS = {
    "algorithm_generated": "whowhen_v1_algo",
    "hand_crafted": "whowhen_v1_handcrafted",
}


class AdapterError(ValueError):
    """Raised when a trace file cannot be read or normalized."""


class TraceAdapter(Protocol):
    """A callable that normalizes a user format into a validated trajectory.

    Adapters are plain functions or callables. There is no registration step:
    call the adapter, then pass the returned :class:`Trajectory` to
    :func:`casetrace.attribute` or :func:`casetrace.evaluate`.
    """

    def __call__(self, source: Any) -> Trajectory:
        """Return one validated trajectory."""

        ...


def parse_trajectory(payload: dict[str, Any]) -> Trajectory:
    """Validate one decoded JSON object as a :class:`Trajectory`.

    A chat object with a ``messages`` list and no ``steps`` is normalized with
    :func:`parse_openai_messages` first.
    """

    if "steps" not in payload and isinstance(payload.get("messages"), list):
        metadata = payload.get("metadata")
        return parse_openai_messages(
            payload["messages"],
            id=(
                _optional_text(payload.get("id"))
                or _optional_text(payload.get("trace_id"))
                or "openai_chat"
            ),
            dataset=_optional_text(payload.get("dataset")) or "openai_chat",
            final_output=_optional_text(payload.get("final_output")),
            metadata=metadata if isinstance(metadata, Mapping) else None,
        )

    try:
        return Trajectory.model_validate(payload)
    except ValidationError as exc:
        raise AdapterError(
            f"invalid trajectory: {_format_validation_error(exc)}"
        ) from exc


def load_trajectories(path: str | Path) -> list[Trajectory]:
    """Load every trajectory contained in ``path``."""

    source = Path(path)
    trajectories: list[Trajectory] = []
    for position, record in enumerate(_read_json_records(source)):
        try:
            trajectories.append(parse_trajectory(record))
        except AdapterError as exc:
            raise AdapterError(f"trace[{position}] in {source}: {exc}") from exc
    return trajectories


def load_trajectory(
    path: str | Path,
    *,
    index: int | None = None,
    trace_id: str | None = None,
) -> Trajectory:
    """Load exactly one trajectory from ``path``.

    A file containing multiple records is rejected unless ``index`` (0-based)
    or ``trace_id`` selects one. Use :func:`load_trajectories` for batch work.
    """

    if index is not None and trace_id is not None:
        raise AdapterError("pass either index or trace_id, not both")

    trajectories = load_trajectories(path)
    source = Path(path)
    if index is not None:
        if index < 0 or index >= len(trajectories):
            raise AdapterError(
                f"trace index {index} is out of range for {source} "
                f"({len(trajectories)} traces)"
            )
        return trajectories[index]
    if trace_id is not None:
        matches = [
            trajectory for trajectory in trajectories if trajectory.id == trace_id
        ]
        if not matches:
            raise AdapterError(f"trace id {trace_id!r} not found in {source}")
        if len(matches) > 1:
            raise AdapterError(
                f"trace id {trace_id!r} is not unique in {source}"
            )
        return matches[0]
    if len(trajectories) != 1:
        raise AdapterError(
            f"found {len(trajectories)} traces in {source}; load_trajectory "
            "accepts one. Use load_trajectories for batch work, or pass index= "
            "or trace_id= to select one."
        )
    return trajectories[0]


def load_controlled_suite() -> list[Trajectory]:
    """Load the bundled 40-trace controlled fault/clean suite."""

    resource = importlib.resources.files("casetrace").joinpath(
        "data", CONTROLLED_SUITE_FILE
    )
    with importlib.resources.as_file(resource) as path:
        return load_trajectories(path)


def parse_openai_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    id: str = "openai_chat",
    dataset: str = "openai_chat",
    final_output: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Trajectory:
    """Normalize OpenAI-style chat messages into a :class:`Trajectory`.

    Supports ``system``, ``user``, ``assistant``, ``tool``, and legacy
    ``function`` messages. Assistant tool calls become ``tool_call`` steps;
    tool results become ``tool_result`` steps and reference the assistant step
    that requested them. The original tool-call objects remain in step
    metadata.
    """

    if not messages:
        raise AdapterError("OpenAI chat trace has no messages")

    steps: list[Step] = []
    tool_names: dict[str, str] = {}
    last_assistant: int | None = None

    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise AdapterError(f"messages[{index}] is not an object")
        role = _optional_text(message.get("role"))
        if role is None:
            raise AdapterError(f"messages[{index}].role is required")
        role = role.lower()
        name = _optional_text(message.get("name"))
        content = _openai_content(message.get("content"))
        step_metadata: dict[str, Any] = {"role": role}
        if name is not None:
            step_metadata["name"] = name

        kind = StepKind.OTHER
        tool_name: str | None = None
        tool_input: dict[str, Any] | None = None
        tool_output: str | None = None
        references: list[int] = []

        if role == "assistant":
            tool_calls = message.get("tool_calls")
            function_call = message.get("function_call")
            if isinstance(tool_calls, list) and tool_calls:
                kind = StepKind.TOOL_CALL
                step_metadata["tool_calls"] = tool_calls
                tool_name, tool_input = _openai_first_tool(tool_calls)
                for call in tool_calls:
                    if not isinstance(call, Mapping):
                        continue
                    call_id = _optional_text(call.get("id"))
                    function = call.get("function")
                    if call_id and isinstance(function, Mapping):
                        call_name = _optional_text(function.get("name"))
                        if call_name:
                            tool_names[call_id] = call_name
                if not content:
                    content = json.dumps(tool_calls, sort_keys=True)
            elif isinstance(function_call, Mapping):
                kind = StepKind.TOOL_CALL
                step_metadata["function_call"] = function_call
                tool_name = _optional_text(function_call.get("name"))
                tool_input = _openai_arguments(function_call.get("arguments"))
                if not content:
                    content = json.dumps(function_call, sort_keys=True)
            else:
                kind = StepKind.DECISION
            last_assistant = index
        elif role in {"tool", "function"}:
            kind = StepKind.TOOL_RESULT
            call_id = _optional_text(message.get("tool_call_id"))
            if call_id is not None:
                step_metadata["tool_call_id"] = call_id
            tool_name = name or tool_names.get(call_id or "")
            tool_output = content
            if last_assistant is not None:
                references = [last_assistant]
        elif role == "user":
            kind = StepKind.RELAY
        elif role == "system":
            kind = StepKind.OTHER

        agent = name or (
            "tool" if role in {"tool", "function"} else role
        )
        step_status = (
            StepStatus.ERROR
            if (_optional_text(message.get("status")) or "").lower() == "error"
            else StepStatus.OK
        )
        steps.append(
            Step(
                index=index,
                agent=agent,
                kind=kind,
                content=content,
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=tool_output,
                references=references,
                status=step_status,
                error_type=_optional_text(message.get("error_type")),
                metadata=step_metadata,
            )
        )

    if final_output is None:
        for step in reversed(steps):
            if step.kind is StepKind.DECISION and step.content:
                final_output = step.content
                break

    base_metadata = dict(metadata or {})
    base_metadata.setdefault("source", "openai_chat")
    return Trajectory(
        id=id,
        dataset=dataset,
        steps=steps,
        final_output=final_output,
        metadata=base_metadata,
    )


def load_openai_messages(
    source: str | Path,
    *,
    id: str | None = None,
    dataset: str = "openai_chat",
    final_output: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Trajectory:
    """Load one OpenAI-style chat trace from a JSON object or message array."""

    path = Path(source)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise AdapterError(f"cannot read {path}: {exc}") from exc
    if not text.strip():
        raise AdapterError(f"{path} is empty")
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AdapterError(f"invalid JSON in {path}: {exc}") from exc

    base_metadata = dict(metadata or {})
    if isinstance(decoded, Mapping):
        messages = decoded.get("messages")
        if messages is None and "role" in decoded:
            messages = [decoded]
        if not isinstance(messages, list):
            raise AdapterError(
                f"{path} must contain a 'messages' list or one chat message object"
            )
        trace_id = (
            id
            or _optional_text(decoded.get("id"))
            or _optional_text(decoded.get("trace_id"))
            or path.stem
        )
        trace_dataset = dataset
        if dataset == "openai_chat":
            trace_dataset = _optional_text(decoded.get("dataset")) or dataset
        if final_output is None:
            final_output = _optional_text(decoded.get("final_output"))
        extra = decoded.get("metadata")
        if isinstance(extra, Mapping):
            base_metadata = {**extra, **base_metadata}
        return parse_openai_messages(
            messages,
            id=trace_id,
            dataset=trace_dataset,
            final_output=final_output,
            metadata=base_metadata,
        )

    if isinstance(decoded, list):
        return parse_openai_messages(
            decoded,
            id=id or path.stem,
            dataset=dataset,
            final_output=final_output,
            metadata=base_metadata,
        )

    raise AdapterError(
        f"{path} must contain a JSON object or an array of chat messages"
    )


def load_named_dataset(
    name: str,
    data: str | Path | None,
) -> list[Trajectory]:
    """Load a bundled or local benchmark dataset by its CLI name.

    ``controlled_mixed`` is bundled. Who&When datasets require ``data`` to
    point at a local JSON/JSONL export or a directory of per-trace JSON files.
    """

    key = name.strip().lower()
    if key == CONTROLLED_DATASET:
        if data is not None:
            raise ValueError("controlled_mixed is bundled; do not pass data")
        return load_controlled_suite()

    variant = WHOWHEN_V1_DATASETS.get(key)
    if variant is not None:
        if data is None:
            raise ValueError(f"dataset {name!r} requires a local data path")
        return load_whowhen_v1(data, variant=variant)

    if key in WHOWHEN_PRO_DATASETS:
        if data is None:
            raise ValueError(f"dataset {name!r} requires a local data path")
        return load_whowhen_pro(data)

    raise ValueError(f"unknown named dataset {name!r}")


def load_whowhen_v1(
    source: str | Path,
    *,
    variant: str = "algorithm_generated",
    dataset: str | None = None,
) -> list[Trajectory]:
    """Normalize Who&When v1 rows from a JSON/JSONL file or directory.

    The Hugging Face release stores each trace either as a per-trace JSON file
    or as a row with ``history``, ``mistake_agent``, ``mistake_step``,
    ``mistake_reason``, and ``question_ID`` fields. ``variant`` is
    ``algorithm_generated`` or ``hand_crafted``.
    """

    normalized_variant = variant.strip().lower().replace("-", "_")
    if normalized_variant in {"algo", "algorithm"}:
        normalized_variant = "algorithm_generated"
    if normalized_variant in {"handcrafted", "hand_crafted"}:
        normalized_variant = "hand_crafted"
    if normalized_variant not in _V1_DATASET_LABELS:
        raise ValueError(
            "variant must be 'algorithm_generated' or 'hand_crafted', "
            f"got {variant!r}"
        )

    label = dataset or _V1_DATASET_LABELS[normalized_variant]
    records = _load_benchmark_records(source, prefer_text=False)
    return [
        parse_whowhen_v1(
            record,
            dataset=label,
            variant=normalized_variant,
            fallback_id=f"{label}_{position:04d}",
        )
        for position, record in enumerate(records, start=1)
    ]


def load_whowhen_pro(
    source: str | Path,
    *,
    dataset: str = "whowhen_pro_text",
) -> list[Trajectory]:
    """Normalize Who&When Pro text-split rows from JSON/JSONL.

    When ``source`` is a dataset directory, ``text.jsonl`` or
    ``data/text.jsonl`` is selected preferentially so image/video splits are
    not loaded accidentally.
    """

    records = _load_benchmark_records(source, prefer_text=True)
    return [
        parse_whowhen_pro(
            record,
            dataset=dataset,
            fallback_id=f"whowhen_pro_{position:04d}",
        )
        for position, record in enumerate(records, start=1)
    ]


def parse_whowhen_v1(
    payload: Mapping[str, Any],
    *,
    dataset: str = "whowhen_v1_algo",
    variant: str = "algorithm_generated",
    fallback_id: str = "whowhen_v1_trace",
) -> Trajectory:
    """Convert one Who&When v1 row into a :class:`Trajectory`."""

    history = payload.get("history")
    if not isinstance(history, list) or not history:
        raise AdapterError("Who&When v1 row has no non-empty 'history' list")

    steps: list[Step] = []
    for index, message in enumerate(history):
        if not isinstance(message, Mapping):
            raise AdapterError(f"Who&When v1 history entry {index} is not an object")
        role = _optional_text(message.get("role"))
        agent = (
            _optional_text(message.get("name"))
            or role
            or f"agent_{index}"
        )
        kind = StepKind.DECISION if role == "assistant" else StepKind.RELAY
        metadata: dict[str, Any] = {}
        if role is not None:
            metadata["role"] = role
        steps.append(
            Step(
                index=index,
                agent=agent,
                kind=kind,
                content=_optional_text(message.get("content")) or "",
                metadata=metadata,
            )
        )

    is_clean = _as_bool(payload.get("is_correct", False))
    mistake_step = _as_int(payload.get("mistake_step"))
    ground_truth = GroundTruth(
        is_clean=is_clean,
        agent=None if is_clean else _optional_text(payload.get("mistake_agent")),
        step=None if is_clean else mistake_step,
        error_mode=None,
    )

    trace_id = (
        _optional_text(payload.get("question_ID"))
        or _optional_text(payload.get("id"))
        or fallback_id
    )
    metadata = {
        "ground_truth": ground_truth.model_dump(mode="json"),
        "source": "whowhen_v1",
        "variant": variant,
        "question": payload.get("question"),
        "reference_answer": payload.get("ground_truth"),
        "mistake_reason": payload.get("mistake_reason"),
        "original_id": trace_id,
    }
    return Trajectory(
        id=trace_id,
        dataset=dataset,
        steps=steps,
        metadata=metadata,
    )


def parse_whowhen_pro(
    payload: Mapping[str, Any],
    *,
    dataset: str = "whowhen_pro_text",
    fallback_id: str = "whowhen_pro_trace",
) -> Trajectory:
    """Convert one Who&When Pro row into a :class:`Trajectory`.

    Pro stores ``task``, ``trajectory``, ``ground_truth``, and ``extras`` as
    JSON strings. A flat step index is assigned from ``step_number`` when it is
    present and from the row position otherwise; ground-truth steps expressed
    as ``round.position`` are resolved against the same trajectory items.
    """

    raw_trajectory = _decode_json_field(payload.get("trajectory"))
    if not isinstance(raw_trajectory, list) or not raw_trajectory:
        raise AdapterError("Who&When Pro row has no non-empty 'trajectory' list")

    steps: list[Step] = []
    indices: list[int] = []
    used: set[int] = set()
    for position, item in enumerate(raw_trajectory):
        if not isinstance(item, Mapping):
            raise AdapterError(
                f"Who&When Pro trajectory entry {position} is not an object"
            )
        index = _pro_step_index(item, position, used)
        used.add(index)
        indices.append(index)
        steps.append(_pro_step(item, index=index, dataset=dataset))

    raw_ground_truth = _decode_json_field(payload.get("ground_truth"))
    ground_truth_payload = (
        raw_ground_truth if isinstance(raw_ground_truth, Mapping) else {}
    )
    ground_truth = GroundTruth(
        is_clean=_as_bool(ground_truth_payload.get("is_clean", False)),
        agent=_optional_text(ground_truth_payload.get("agent")),
        step=_resolve_pro_step(
            ground_truth_payload,
            raw_trajectory,
            indices,
        ),
        error_mode=_optional_text(ground_truth_payload.get("mode")),
    )

    task = _decode_json_field(payload.get("task"))
    extras = _decode_json_field(payload.get("extras"))
    trace_id = (
        _optional_text(payload.get("id"))
        or fallback_id
    )
    metadata = {
        "ground_truth": ground_truth.model_dump(mode="json"),
        "source": "whowhen_pro",
        "framework": payload.get("framework"),
        "benchmark": payload.get("benchmark"),
        "task": task,
        "extras": extras,
        "original_id": trace_id,
    }
    return Trajectory(
        id=trace_id,
        dataset=dataset,
        steps=steps,
        metadata=metadata,
    )


def _read_json_records(source: Path) -> list[dict[str, Any]]:
    try:
        text = source.read_text(encoding="utf-8-sig")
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
            return [decoded]
        if isinstance(decoded, list):
            return [_require_mapping(item, source) for item in decoded]

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdapterError(
                f"invalid JSON on line {line_number} of {source}: {exc}"
            ) from exc
        records.append(_require_mapping(decoded, source, line_number))
    return records


def _load_benchmark_records(
    source: str | Path,
    *,
    prefer_text: bool,
) -> list[dict[str, Any]]:
    path = Path(source)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = _benchmark_files(path, prefer_text=prefer_text)
    else:
        raise AdapterError(f"benchmark path not found: {path}")

    records: list[dict[str, Any]] = []
    for file_path in files:
        records.extend(_read_json_records(file_path))
    if not records:
        raise AdapterError(f"no benchmark rows found in {path}")
    return records


def _benchmark_files(directory: Path, *, prefer_text: bool) -> list[Path]:
    if prefer_text:
        for candidate in (
            directory / "text.jsonl",
            directory / "data" / "text.jsonl",
        ):
            if candidate.is_file():
                return [candidate]

    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
    )
    if prefer_text:
        jsonl_files = [path for path in files if path.suffix.lower() == ".jsonl"]
        if jsonl_files:
            files = jsonl_files
    if not files:
        raise AdapterError(f"no JSON or JSONL benchmark files found in {directory}")
    return files


def _require_mapping(
    value: Any,
    source: Path,
    line_number: int | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        where = f" on line {line_number}" if line_number is not None else ""
        raise AdapterError(
            f"expected a JSON object{where} in {source}, "
            f"got {type(value).__name__}"
        )
    return value


def _pro_step_index(
    item: Mapping[str, Any],
    position: int,
    used: set[int],
) -> int:
    step_number = _as_int(item.get("step_number"))
    if step_number is not None and step_number >= 0 and step_number not in used:
        return step_number
    if position not in used:
        return position
    return max(used, default=-1) + 1


def _pro_step(item: Mapping[str, Any], *, index: int, dataset: str) -> Step:
    kind = _pro_kind(item)
    raw_kind = str(item.get("kind") or "").strip().lower()
    agent = (
        _optional_text(item.get("agent"))
        or _optional_text(item.get("agent_id"))
        or _optional_text(item.get("role"))
        or ("user" if raw_kind == "user" else dataset)
    )
    observation = item.get("observation")
    tool_output: str | None
    if isinstance(observation, str):
        tool_output = observation
    elif observation not in (None, [], {}):
        tool_output = json.dumps(observation, sort_keys=True)
    else:
        tool_output = None

    metadata: dict[str, Any] = {"raw_kind": item.get("kind")}
    for key in (
        "round",
        "position",
        "step_number",
        "is_injected",
        "is_replayed",
        "is_final_answer",
    ):
        if key in item:
            metadata[key] = item[key]

    return Step(
        index=index,
        agent=agent,
        kind=kind,
        content=_pro_content(item),
        tool_output=tool_output,
        metadata=metadata,
    )


def _pro_kind(item: Mapping[str, Any]) -> StepKind:
    raw_kind = str(item.get("kind") or "other").strip().lower()
    if raw_kind == "planning":
        return StepKind.PLAN
    if raw_kind == "final_answer":
        return StepKind.SYNTHESIS
    if raw_kind == "action":
        if item.get("code") or item.get("action"):
            return StepKind.TOOL_CALL
        return StepKind.DECISION
    if raw_kind in {"agent", "assistant"}:
        return StepKind.DECISION
    if raw_kind in {"user", "system"}:
        return StepKind.OTHER
    return StepKind.OTHER


def _pro_content(item: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("content", "reasoning", "plan", "code", "action", "output", "error"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
        elif isinstance(value, list) and value:
            parts.append(json.dumps(value, sort_keys=True))
    tool_actions = item.get("tool_actions")
    if tool_actions not in (None, [], {}):
        parts.append(f"tool_actions: {json.dumps(tool_actions, sort_keys=True)}")
    return "\n".join(parts)


def _resolve_pro_step(
    ground_truth: Mapping[str, Any],
    raw_trajectory: list[Any],
    indices: list[int],
) -> int | None:
    agent = _optional_text(ground_truth.get("agent"))
    round_number = _as_int(ground_truth.get("round"))
    position = _as_int(ground_truth.get("position"))
    if round_number is not None and position is not None:
        found = _find_round_position(
            raw_trajectory, indices, round_number, position, agent
        )
        if found is not None:
            return found

    raw_step = ground_truth.get("step")
    if isinstance(raw_step, str) and "." in raw_step:
        left, _, right = raw_step.partition(".")
        parsed_round = _as_int(left)
        parsed_position = _as_int(right)
        if parsed_round is not None and parsed_position is not None:
            found = _find_round_position(
                raw_trajectory,
                indices,
                parsed_round,
                parsed_position,
                agent,
            )
            if found is not None:
                return found

    return _as_int(raw_step)


def _find_round_position(
    raw_trajectory: list[Any],
    indices: list[int],
    round_number: int,
    position: int,
    agent: str | None,
) -> int | None:
    fallback: int | None = None
    for item, index in zip(raw_trajectory, indices, strict=True):
        if not isinstance(item, Mapping):
            continue
        if (
            _as_int(item.get("round")) != round_number
            or _as_int(item.get("position")) != position
        ):
            continue
        item_agent = (
            _optional_text(item.get("agent"))
            or _optional_text(item.get("agent_id"))
            or _optional_text(item.get("role"))
        )
        if agent is None or item_agent == agent:
            return index
        if fallback is None:
            fallback = index
    return fallback


def _decode_json_field(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in {"{", "["}:
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or str(exc)


def _openai_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    parts.append(json.dumps(part, sort_keys=True))
            else:
                parts.append(str(part))
        return "\n".join(part for part in parts if part)
    if isinstance(value, Mapping):
        text = value.get("text")
        if isinstance(text, str):
            return text
        return json.dumps(value, sort_keys=True)
    return str(value)


def _openai_arguments(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return {"arguments": stripped}
        if isinstance(decoded, Mapping):
            return dict(decoded)
        return {"arguments": decoded}
    return None


def _openai_first_tool(
    tool_calls: Sequence[Any],
) -> tuple[str | None, dict[str, Any] | None]:
    first = tool_calls[0]
    if not isinstance(first, Mapping):
        return None, None
    function = first.get("function")
    if not isinstance(function, Mapping):
        return None, None
    return (
        _optional_text(function.get("name")),
        _openai_arguments(function.get("arguments")),
    )


def _optional_text(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return int(stripped)
        except ValueError:
            try:
                number = float(stripped)
            except ValueError:
                return None
            return int(number) if number.is_integer() else None
    return None


__all__ = [
    "AdapterError",
    "BENCHMARK_DATASETS",
    "CONTROLLED_DATASET",
    "TraceAdapter",
    "WHOWHEN_PRO_DATASETS",
    "WHOWHEN_V1_DATASETS",
    "load_controlled_suite",
    "load_named_dataset",
    "load_openai_messages",
    "load_trajectories",
    "load_trajectory",
    "load_whowhen_pro",
    "load_whowhen_v1",
    "parse_openai_messages",
    "parse_trajectory",
    "parse_whowhen_pro",
    "parse_whowhen_v1",
]
