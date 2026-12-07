"""CaseTrace: deterministic root-cause attribution for multi-agent AI failures."""

from __future__ import annotations

from .adapters import (
    BENCHMARK_DATASETS,
    AdapterError,
    load_controlled_suite,
    load_named_dataset,
    load_trajectories,
    load_trajectory,
    load_whowhen_pro,
    load_whowhen_v1,
    parse_trajectory,
    parse_whowhen_pro,
    parse_whowhen_v1,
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
from .baselines import (
    AllAtOnceJudge,
    BinarySearchJudge,
    StepByStepJudge,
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
from .splits import (
    SplitManifest,
    filter_by_ids,
    load_split_ids,
    select_heldout,
    write_split_manifest,
)

__version__ = "0.4.0"

__all__ = [
    "AdapterError",
    "AllAtOnceJudge",
    "Attribution",
    "AttributionError",
    "AttributionResult",
    "BENCHMARK_DATASETS",
    "BinarySearchJudge",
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
    "SplitManifest",
    "Step",
    "StepByStepJudge",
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
    "filter_by_ids",
    "load_controlled_suite",
    "load_named_dataset",
    "load_run_logs",
    "load_split_ids",
    "load_trajectories",
    "load_trajectory",
    "load_whowhen_pro",
    "load_whowhen_v1",
    "macro_f1",
    "parse_trajectory",
    "parse_verdict",
    "parse_whowhen_pro",
    "parse_whowhen_v1",
    "prune_trajectory",
    "render_context",
    "score_verdict",
    "select_heldout",
    "step_tokens",
    "summarize",
    "token_bucket",
    "write_split_manifest",
]
