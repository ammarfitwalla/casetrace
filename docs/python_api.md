# Python API

CaseTrace exposes a small, stable Python surface for using attribution inside
your own code. The CLI is a thin wrapper around this API, so both paths produce
the same verdicts, run logs, and reports.

```python
from casetrace import attribute, build_report, evaluate
```

The names exported from the top-level `casetrace` package are the documented
surface. Submodules such as `casetrace.graph`, `casetrace.report`, and
`casetrace.providers` remain available for advanced use, but they may evolve
faster. The 1.0 freeze, deprecation policy, error taxonomy, and run-log
compatibility rules are in [`docs/api_stability.md`](api_stability.md).

## Requirements

- Python 3.11+
- `pip install casetrace`
- The offline `stub` judge is the default and needs no credentials or network
  access.

## Sources accepted by the API

`attribute` accepts:

- a validated `Trajectory` object,
- a decoded JSON object (`Mapping[str, Any]`),
- a path (`str` or `Path`) to a JSON object, JSON array, or JSONL file.

`evaluate` accepts:

- a `Trajectory`,
- a sequence of `Trajectory` objects,
- a JSON/JSONL path containing exactly one trace,
- the bundled dataset `"controlled_mixed"`,
- a named benchmark: `"whowhen_v1_algo"`, `"whowhen_v1_handcrafted"`, or
  `"whowhen_pro_text"`, with a local `data=` path.

The CLI-only label `"generic_jsonl"` is not a named dataset in the API; pass
the actual JSON/JSONL path as the source instead. Benchmark data is not bundled;
point `data=` at a local JSON/JSONL export or a directory of per-trace JSON
files.

### OpenAI-style chat transcripts

If your agent already logs chat messages, normalize them with
`parse_openai_messages` or `load_openai_messages`:

```python
from casetrace import attribute, parse_openai_messages

trace = parse_openai_messages(
    [
        {"role": "system", "content": "You fetch prices and verify totals."},
        {"role": "user", "content": "What is the total for 3 units?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "http_get",
                        "arguments": '{"url": "https://api.example.com/price"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "http_get",
            "content": '{"unit_price": 120}',
        },
        {"role": "assistant", "content": "The total is 300."},
        # Optional fields your logger can add; the OpenAI API does not send them.
        # "status": "error",
        # "error_type": "arithmetic_error",
    ],
    id="support-agent-001",
    dataset="my_agent",
)

result = attribute(trace)
```

`attribute("chat.json")` also auto-detects a JSON object with a `messages` list
and no `steps`. `load_openai_messages` accepts a wrapper object (`messages`,
optional `id`/`dataset`/`final_output`) or a raw JSON array of messages.
Assistant tool calls become `tool_call` steps, tool results become
`tool_result` steps with a reference to the requesting assistant, and the
original tool-call object stays in step metadata. Optional `status` and
`error_type` fields on a message are copied to the step, which lets the offline
`stub` judge demonstrate a fault; real logs usually omit them. See
[`examples/openai_chat.py`](../examples/openai_chat.py).

An adapter is any callable that returns a validated `Trajectory`; the
`TraceAdapter` protocol documents that shape. There is no registration step:
normalize with your function, then call `attribute` or `evaluate`. Custom
adapters never need to patch CaseTrace.

## `attribute`

```python
def attribute(
    source: Trajectory | Mapping[str, Any] | str | Path,
    *,
    config: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    provider: Provider | str | None = "stub",
    model: str | None = None,
    out: str | Path | None = None,
    max_chars: int | None = None,
    strict_references: bool = False,
) -> Attribution: ...
```

Attribute one trace to an agent, step, and error mode.

```python
from casetrace import attribute

attribution = attribute("examples/sample_fault_trace.jsonl")

print(attribution.verdict.verdict)   # FAULT
print(attribution.verdict.agent)     # tool_executor
print(attribution.verdict.step)      # 5
print(attribution.verdict.error_mode)
print(attribution.verdict.evidence)
```

Key behavior:

- `config="structure_first"` uses the causal graph and is lossless by default.
  Pass `max_chars=400` to explicitly opt into lossy truncation of large,
  unreferenced tool outputs; this option is only valid for `structure_first`.
  `config="all_at_once"` sends the full context. `config="binary_search"`
  localizes a fault with half-window queries; `config="step_by_step"` asks the
  judge once per step. See [`docs/benchmarks.md`](benchmarks.md) for the
  baseline definitions.
- `provider="stub"` is deterministic and offline. Real providers (`"gemini"`,
  `"openai"`, `"nvidia"`, `"anthropic"`, `"ollama"`) are experimental.
  `"ollama"` uses the local OpenAI-compatible endpoint at
  `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`).
- Passing `out="path/to/runs.jsonl"` appends one protocol-shaped run log and
  exposes it as `attribution.run_log`. Without `out`, nothing is written.
- `model=` only changes the model label recorded in the run log. For a real
  provider it defaults to the provider's default model.
- Dangling, self, and forward references are always reported on
  `attribution.reference_issues` and never create graph edges. Set
  `strict_references=True` to raise `ReferenceValidationError` instead.

### The `Attribution` result

| Member | Meaning |
| --- | --- |
| `.trajectory` | The validated `Trajectory` that was attributed. |
| `.config` | The resolved `ConfigName`. |
| `.model` | The label used in run logs (`"stub"` for the offline judge). |
| `.verdict` | The validated `Verdict` (`verdict`, `agent`, `step`, `error_mode`, `evidence`, `confidence`). |
| `.graph` | The deterministic handoff/tool dependency graph. |
| `.result` | The underlying `AttributionResult`, including the rendered context. |
| `.run_log` | The `RunLog` written by `out=`, or `None`. |
| `.original_tokens` | Tokens in the unpruned context. |
| `.pruned_tokens` | Tokens after pruning. |
| `.saved_tokens` | Tokens removed. |
| `.reduction_pct` | Percentage removed. |
| `.to_dict()` | JSON-ready dict (includes the graph and optional run log). |
| `.to_json()` | `json.dumps` of `.to_dict()`. |

Run-log persistence:

```python
attribution = attribute(
    "examples/sample_fault_trace.jsonl",
    out="results/runs.jsonl",
)
assert attribution.run_log is not None
```

## `evaluate`

```python
def evaluate(
    source: str | Path | Trajectory | Sequence[Trajectory],
    *,
    data: str | Path | None = None,
    split: str | Path | None = None,
    config: ConfigName | str = ConfigName.STRUCTURE_FIRST,
    provider: Provider | str | None = "stub",
    model: str | None = None,
    out: str | Path | None = None,
    limit: int | None = None,
    resume: bool = True,
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
    max_chars: int | None = None,
    strict_references: bool = False,
    continue_on_error: bool = False,
) -> Evaluation: ...
```

Batch-evaluate a dataset and aggregate the run logs.

In-memory evaluation (no files written):

```python
from casetrace import evaluate, load_controlled_suite

suite = load_controlled_suite()
evaluation = evaluate(suite)

summary = evaluation.summary
assert summary is not None
print(summary.runs, summary.fault_runs, summary.clean_runs)
print(summary.exact_step_accuracy)
```

Persisted, resumable evaluation:

```python
evaluation = evaluate(
    "controlled_mixed",
    out="results/controlled.jsonl",
    limit=5,
)

# Run the rest later. The first five are skipped because resume=True.
evaluation = evaluate(
    "controlled_mixed",
    out="results/controlled.jsonl",
)
print(evaluation.outcome.processed)  # 40
print(evaluation.outcome.written)    # 35 on the second call
print(evaluation.outcome.skipped)    # 5
```

Named benchmarks and frozen splits:

```python
from casetrace import (
    evaluate,
    load_whowhen_pro,
    select_heldout,
    write_split_manifest,
)

trajectories = load_whowhen_pro("data/whowhen-pro/data/text.jsonl")
manifest = select_heldout(trajectories, short=20, long=20, seed=42)
write_split_manifest("splits/whowhen_pro_heldout.json", manifest)

evaluation = evaluate(
    "whowhen_pro_text",
    data="data/whowhen-pro/data/text.jsonl",
    split="splits/whowhen_pro_heldout.json",
    out="results/pro.jsonl",
)
```

`data=` is required for Who&When datasets. `split=` accepts a JSON array of IDs
or an object with an `ids`, `trace_ids`, or `run_ids` list; every ID must exist
in the loaded dataset. `scripts/freeze_splits.py` (source clone) and
`write_split_manifest(...)` write this manifest deterministically. See
[`docs/benchmarks.md`](benchmarks.md).

Key behavior:

- With `out=None`, evaluation is in memory and `evaluation.run_logs` contains
  every generated log.
- With `out=...`, logs are appended. `resume=True` skips any
  `(run_id, model)` pair already present in the file. `overwrite=True`
  truncates the file first and takes precedence over `resume`.
- `data=` is required for named Who&When datasets. `split=` filters to an
  ordered ID manifest (see `load_split_ids` / `scripts/freeze_splits.py`).
- `limit=N` selects only the first `N` trajectories after split filtering. It
  must be positive.
- `max_chars=N` opts into lossy truncation and is only accepted with
  `structure_first`. Omit it for lossless runs.
- `strict_references=True` validates every selected trace before any judge call
  and raises `ReferenceValidationError` on dangling, self, or forward references.
- `continue_on_error=True` skips a trace whose provider retries are exhausted,
  writes it to `<out>.failures.jsonl`, and keeps evaluating. The main run log
  stays clean, so a later resumed run retries the trace. Configuration errors
  still raise immediately.
- `progress` is called as
  `(position, total, trajectory, result_or_none)`. `result` is `None` for a
  skipped run.
- `outcome.processed` counts every selected trace, including skipped ones;
  `outcome.written` counts logs produced or appended by this call;
  `outcome.failed` counts retry-exhausted traces skipped with
  `continue_on_error=True`.

### The `Evaluation` result

| Member | Meaning |
| --- | --- |
| `.dataset` | A label for the selected dataset (`"controlled_mixed"`, the first trace's dataset, or `"mixed"`). |
| `.config` | The resolved `ConfigName`. |
| `.model` | The model label used in run logs. |
| `.out` | The output path, or `None`. |
| `.outcome` | `processed`, `skipped`, `written`, `failed`, failures, and the logs generated by this call. |
| `.run_logs` | All logs for the selected run IDs and model, including resumed logs. |
| `.summary` | The first overall `GroupSummary`, or `None`. |
| `.overall` | All overall summaries (usually one). |
| `.by_token_bucket` | Summaries split by the protocol token buckets. |
| `.markdown()` | The same Markdown report as `casetrace report`. |
| `.to_dict()` / `.to_json()` | JSON-ready summaries and counters. |

`GroupSummary` includes accuracy, false-alarm, abstention, latency, token, parse
failure, and cost fields, including a `cost_basis`. `cost_basis=unknown` means
no list price is configured; the summary does not pretend the run was free. See
`casetrace.report.GroupSummary`.

Run logs also include `trace_id`, `systems_cost.parse_failures`, and
`systems_cost.cost_basis`. The P0 source checkout adds
`scripts/benchmark_stats.py` for paired bootstrap intervals and a reproducibility
manifest with prompt hashes.

## `build_report`

```python
def build_report(
    inputs: str | Path | Sequence[str | Path],
    *,
    out: str | Path | None = None,
) -> str: ...
```

Load committed run logs and render the Markdown results report. `inputs` may be
one JSONL file, a directory searched recursively for `*.jsonl`, or a sequence
of files/directories.

```python
from casetrace import build_report

markdown = build_report("results/controlled.jsonl")
print(markdown)

build_report("results", out="results/report.md")
```

The function raises `ValueError` when no run logs are found.

## Building a trace in code

### `TraceBuilder`

`TraceBuilder` assigns step indices in insertion order and validates the same
schema as everything else. Each `add` returns the builder, so calls can be
chained:

```python
from casetrace import TraceBuilder, attribute

trace = (
    TraceBuilder(id="example-001", dataset="my_agent")
    .add("planner", kind="plan", content="Fetch the price, then verify it.")
    .add(
        "tool_executor",
        kind="tool_call",
        tool_name="http_get",
        tool_input={"url": "https://api.example.com/price"},
    )
    .add(
        "tool_executor",
        kind="tool_result",
        tool_name="http_get",
        tool_output='{"unit_price": 120}',
        references=[1],
    )
    .add(
        "verifier",
        kind="verify",
        content="Verified the total.",
        references=[2],
        status="error",
        error_type="arithmetic_error",
    )
    .build()
)

result = attribute(trace)
```

Pass `metadata=` to the builder when you want to attach scoring ground truth.
The real judge never receives `metadata.ground_truth`.

### Schema classes

The public schema classes are also re-exported:

```python
from casetrace import Step, StepKind, StepStatus, Trajectory

trace = Trajectory(
    id="example-001",
    dataset="my_agent",
    steps=[
        Step(
            index=0,
            agent="planner",
            kind=StepKind.PLAN,
            content="Fetch the price, compute the total, then verify it.",
        ),
        Step(
            index=1,
            agent="tool_executor",
            kind=StepKind.TOOL_CALL,
            tool_name="http_get",
            tool_input={"url": "https://api.example.com/price"},
        ),
        Step(
            index=2,
            agent="tool_executor",
            kind=StepKind.TOOL_RESULT,
            tool_name="http_get",
            tool_output='{"unit_price": 120}',
            references=[1],
        ),
        Step(
            index=3,
            agent="verifier",
            kind=StepKind.VERIFY,
            content="Verified the total.",
            references=[2],
            status=StepStatus.ERROR,
            error_type="arithmetic_error",
        ),
    ],
    metadata={
        "ground_truth": {
            "is_clean": False,
            "agent": "verifier",
            "step": 3,
            "error_mode": "arithmetic_error",
        }
    },
)
```

`metadata.ground_truth` is used only for scoring run logs. A real judge never
receives it, and the offline `stub` does not read it.

## Custom providers

A provider is any object with `name`, `model`, and a `complete` method. The
`Provider` protocol is structural, so you do not need to subclass anything.

```python
from casetrace import Completion, attribute

class StaticProvider:
    name = "static"
    model = "static-v1"

    def complete(self, *, system: str, user: str) -> Completion:
        return Completion(
            text=(
                '{"verdict":"NO_FAULT","agent":null,"step":null,'
                '"error_mode":null,"evidence":"static response","confidence":0.9}'
            ),
            input_tokens=len(user) // 4,
            output_tokens=20,
        )

result = attribute("examples/sample_clean_trace.jsonl", provider=StaticProvider())
```

`Completion` carries `text` plus optional `input_tokens` and `output_tokens`.
The judge extracts the first JSON object from `text` and validates it. Built-in
providers retry rate limits and transient failures with bounded backoff, and
CaseTrace makes up to `CASETRACE_PARSE_RETRIES` corrective requests when a
response is not valid JSON. If retries are exhausted, the default fallback is
`ABSTAIN`; the failure is counted in `parse_failures`.

## Errors

| Exception | Raised when |
| --- | --- |
| `AdapterError` (a `ValueError`) | A trace or dataset file cannot be read or validated. |
| `ReferenceValidationError` (a `ValueError`) | `strict_references=True` and a trace has a dangling, self, or forward reference. |
| `ProviderError` (a `RuntimeError`) | A provider is unknown, a key is missing, an optional SDK is not installed, or a non-retryable request fails. |
| `RetryExhaustedError` (a `ProviderError`) | A retryable provider response outlasted the configured attempts. Batch runs can skip it with `continue_on_error=True`. |
| `AttributionError` (a `RuntimeError`) | A judge response still cannot be parsed after corrective retries when fallback is disabled. |
| `ValueError` | A config name is unsupported, the dataset is empty, `limit` is not positive, or a report has no logs. |
| `TypeError` | A source is not a supported Python type, or a dataset sequence contains a non-`Trajectory`. |

The default parse-exhaustion path does not raise: it returns `ABSTAIN`, counts
`parse_failures`, and lets the report show the abstention. An unavailable price
does not raise either; `cost_basis` is `unknown` and reports show `n/a`.

The CLI catches these and exits with code 2. Library callers should catch them
directly. See [`docs/api_stability.md`](api_stability.md) for the stable error
taxonomy.

## Determinism and limits

- The API is synchronous in 1.0. Async clients and concurrency controls are a
  `1.x` follow-up.
- The graph, pruning, and `stub` judge are deterministic.
- Token counts are estimates (~4 characters/token) unless the optional
  `casetrace[tokens]` extra is installed.
- `stub` is a demo/test judge, not a real evaluation baseline. It does not read
  hidden ground-truth metadata. Reports label `model=stub` rows as demo-only.
- The bundled controlled suite is synthetic and zero-ambiguity. It exercises the
  pipeline and does not stand in for a public benchmark.
- Who&When v1/Pro adapters and split tooling are available in v0.5.0. The full
  P0 Who&When v1 aggregate results are published in
  [benchmarks.md](benchmarks.md); they are a free-judge replication, not a paper
  reproduction.
- Benchmark adapters normalize local JSON/JSONL exports; they do not bundle data
  and do not reproduce each framework's official evaluator. See
  [benchmarks.md](benchmarks.md).

## CLI parity

The CLI commands map directly onto this API:

| CLI | API |
| --- | --- |
| `casetrace analyze TRACE` | `attribute(TRACE)` |
| `casetrace eval` | `evaluate(...)` |
| `casetrace report` | `build_report(...)` |

The CLI keeps its own defaults (for example, `casetrace eval` writes to
`results/runs.jsonl`). The API writes nothing unless you pass `out=`.
