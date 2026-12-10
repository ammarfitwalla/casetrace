"""Pydantic models for trajectories, verdicts, and the JSONL run log.

The ``RunLog`` shape mirrors ``casetrace_attribution_protocol.md`` section 5 so
that every evaluation writes one deterministic JSON line.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StepKind(StrEnum):
    """What kind of work a step represents."""

    PLAN = "plan"
    DECISION = "decision"
    RELAY = "relay"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    VERIFY = "verify"
    SYNTHESIS = "synthesis"
    OTHER = "other"


class StepStatus(StrEnum):
    """Whether a step completed successfully or was flagged as an error."""

    OK = "ok"
    ERROR = "error"


class VerdictType(StrEnum):
    """The three possible outcomes of an attribution run."""

    FAULT = "FAULT"
    NO_FAULT = "NO_FAULT"
    ABSTAIN = "ABSTAIN"


class ConfigName(StrEnum):
    """Attribution configurations defined by the frozen protocol."""

    ALL_AT_ONCE = "all_at_once"
    BINARY_SEARCH = "binary_search"
    STEP_BY_STEP = "step_by_step"
    STRUCTURE_FIRST = "structure_first"
    STRUCTURE_FIRST_ABSTAIN = "structure_first_abstain"


class PruningMode(StrEnum):
    """Whether lossy context truncation was part of a run."""

    LOSSLESS = "lossless"
    TRUNCATED = "truncated"
    UNKNOWN = "unknown"


class PruningInfo(BaseModel):
    """The pruning policy recorded on a run log.

    ``UNKNOWN`` is the default for older logs that predate this field; it must
    not be interpreted as lossless.
    """

    model_config = ConfigDict(extra="ignore")

    mode: PruningMode = PruningMode.UNKNOWN
    max_chars: int | None = None
    truncated_steps: int = 0


class Step(BaseModel):
    """One recorded step in a multi-agent trajectory.

    ``references`` holds the indices of earlier steps whose output this step
    consumes, which is what lets the graph builder recover causal edges even
    when the raw log is flat.
    """

    model_config = ConfigDict(extra="ignore")

    index: int = Field(ge=0)
    agent: str = Field(min_length=1)
    kind: StepKind = StepKind.OTHER
    content: str = ""
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: str | None = None
    references: list[int] = Field(default_factory=list)
    status: StepStatus = StepStatus.OK
    error_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GroundTruth(BaseModel):
    """The recorded answer for a trajectory, including clean-run control traces."""

    model_config = ConfigDict(extra="ignore")

    is_clean: bool = False
    agent: str | None = None
    step: int | None = None
    error_mode: str | None = None


class Verdict(BaseModel):
    """A single attribution prediction.

    Validators are deliberately forgiving because they also parse raw LLM
    output: case, ``no-fault`` spellings, string step indices, and confidence
    expressed as a percentage are all normalized before validation.
    """

    model_config = ConfigDict(extra="ignore")

    verdict: VerdictType
    agent: str | None = None
    step: int | None = None
    error_mode: str | None = None
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalize_verdict(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper().replace("-", "_").replace(" ", "_")
        return value

    @field_validator("step", mode="before")
    @classmethod
    def _normalize_step(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            try:
                return int(float(value.strip()))
            except ValueError:
                return None
        return None

    @field_validator("agent", "error_mode", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: Any) -> Any:
        if value is None:
            return 0.0
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        if 1.0 < number <= 100.0:
            number = number / 100.0
        return min(max(number, 0.0), 1.0)


class Trajectory(BaseModel):
    """A normalized multi-agent execution trace."""

    model_config = ConfigDict(extra="ignore")

    id: str = "trace"
    dataset: str = "generic_jsonl"
    steps: list[Step] = Field(default_factory=list)
    final_output: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_unique_indices(self) -> Trajectory:
        indices = [step.index for step in self.steps]
        if len(set(indices)) != len(indices):
            raise ValueError("step indices must be unique")
        return self

    def sorted_steps(self) -> list[Step]:
        """Return steps ordered by their recorded index."""

        return sorted(self.steps, key=lambda step: step.index)

    def step_at(self, index: int) -> Step | None:
        """Return the step with ``index``, or ``None`` when absent."""

        for step in self.steps:
            if step.index == index:
                return step
        return None

    def ground_truth(self) -> GroundTruth | None:
        """Return the recorded ground truth from ``metadata``, if present."""

        raw = self.metadata.get("ground_truth")
        if raw is None:
            return None
        return GroundTruth.model_validate(raw)


class Metrics(BaseModel):
    """Per-trace correctness flags from protocol section 5."""

    model_config = ConfigDict(extra="ignore")

    agent_match: bool = False
    exact_step_match: bool = False
    within_1_step_match: bool = False
    error_mode_match: bool | None = None
    joint_all_match: bool | None = None
    false_alarm: bool = False
    abstained: bool = False


class SystemsCost(BaseModel):
    """Token, call, latency, and dollar cost for one attribution run."""

    model_config = ConfigDict(extra="ignore")

    llm_calls: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    cost_usd: float = 0.0
    cost_basis: str = "unknown"
    parse_failures: int = 0
    latency_ms: int = 0


class RunLog(BaseModel):
    """One line of the committed JSONL results log."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    trace_id: str = ""
    dataset: str = "generic_jsonl"
    config: ConfigName
    model: str
    trace_steps: int = 0
    trace_tokens: int = 0
    token_bucket: str = "short_lt_3k"
    pruning: PruningInfo = Field(default_factory=PruningInfo)
    ground_truth: GroundTruth = Field(default_factory=GroundTruth)
    prediction: Verdict
    metrics: Metrics = Field(default_factory=Metrics)
    systems_cost: SystemsCost = Field(default_factory=SystemsCost)


__all__ = [
    "ConfigName",
    "GroundTruth",
    "Metrics",
    "PruningInfo",
    "PruningMode",
    "RunLog",
    "Step",
    "StepKind",
    "StepStatus",
    "SystemsCost",
    "Trajectory",
    "Verdict",
    "VerdictType",
]
