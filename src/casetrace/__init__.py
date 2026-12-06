"""CaseTrace: deterministic root-cause attribution for multi-agent AI failures."""

from __future__ import annotations

from .adapters import (
    AdapterError,
    load_controlled_suite,
    load_trajectories,
    load_trajectory,
    parse_trajectory,
)
from .api import (
    Attribution,
    Evaluation,
    attribute,
    build_report,
    evaluate,
)
from .attributor import (
    AttributionError,
    AttributionResult,
    StructureFirstAttributor,
    parse_verdict,
)
from .graph import (
    DependencyGraph,
    GraphEdge,
    PruneResult,
    build_graph,
    count_tokens,
    prune_trajectory,
    render_context,
    step_tokens,
)
from .metrics import macro_f1, score_verdict, token_bucket
from .providers import (
    DEFAULT_MODELS,
    Completion,
    Provider,
    ProviderError,
    create_provider,
)
from .report import GroupSummary, load_run_logs, summarize
from .schemas import (
    ConfigName,
    GroundTruth,
    Metrics,
    RunLog,
    Step,
    StepKind,
    StepStatus,
    SystemsCost,
    Trajectory,
    Verdict,
    VerdictType,
)

__version__ = "0.3.0"

__all__ = [
    "AdapterError",
    "Attribution",
    "AttributionError",
    "AttributionResult",
    "Completion",
    "ConfigName",
    "DEFAULT_MODELS",
    "DependencyGraph",
    "Evaluation",
    "GraphEdge",
    "GroundTruth",
    "GroupSummary",
    "Metrics",
    "PruneResult",
    "Provider",
    "ProviderError",
    "RunLog",
    "Step",
    "StepKind",
    "StepStatus",
    "StructureFirstAttributor",
    "SystemsCost",
    "Trajectory",
    "Verdict",
    "VerdictType",
    "__version__",
    "attribute",
    "build_graph",
    "build_report",
    "count_tokens",
    "create_provider",
    "evaluate",
    "load_controlled_suite",
    "load_run_logs",
    "load_trajectories",
    "load_trajectory",
    "macro_f1",
    "parse_trajectory",
    "parse_verdict",
    "prune_trajectory",
    "render_context",
    "score_verdict",
    "step_tokens",
    "summarize",
    "token_bucket",
]
