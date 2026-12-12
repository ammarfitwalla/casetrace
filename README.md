# CaseTrace

[![CI](https://github.com/ammarfitwalla/casetrace/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ammarfitwalla/casetrace/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/casetrace.svg)](https://pypi.org/project/casetrace/)
[![Python](https://img.shields.io/pypi/pyversions/casetrace.svg)](https://pypi.org/project/casetrace/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/ammarfitwalla/casetrace/blob/main/LICENSE)

**A flight recorder for multi-agent AI systems.** CaseTrace reads an execution
trace, builds a deterministic handoff/tool graph, and asks a structured judge:
*which agent, at which step, and what kind of error caused this run to fail?*
It can also return **NO_FAULT** for healthy runs or **ABSTAIN** when evidence is
insufficient. Context handling is lossless by default; truncation is explicit.

> **Status: v0.5.0 is published on PyPI.** This release adds the full P0
> free-NVIDIA Who&When v1 comparison, per-trace failure sidecars, the frozen
> developer API, OpenAI-style chat ingestion, and hardened real providers. The
> P0 results are a free-judge replication, not a paper reproduction; see the
> [benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md)
> for aggregate results, confidence intervals, and limitations.

**Docs:** [project overview](https://github.com/ammarfitwalla/casetrace/blob/main/project_overview.md)
· [Python API](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md)
· [debug a failing agent](https://github.com/ammarfitwalla/casetrace/blob/main/docs/walkthrough.md)
· [CI recipe](https://github.com/ammarfitwalla/casetrace/blob/main/docs/ci.md)
· [benchmarks](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md)
· [1.0 release notes](https://github.com/ammarfitwalla/casetrace/blob/main/docs/release_notes_1.0.md)
· [post-1.0 backlog](https://github.com/ammarfitwalla/casetrace/blob/main/docs/post_1.0_backlog.md)
· [changelog](https://github.com/ammarfitwalla/casetrace/blob/main/CHANGELOG.md)
· [attribution protocol](https://github.com/ammarfitwalla/casetrace/blob/main/casetrace_attribution_protocol.md)

## Install

Python 3.11+ is required.

```bash
python -m pip install casetrace

# Optional provider extras
python -m pip install "casetrace[gemini]"
python -m pip install "casetrace[openai]"
python -m pip install "casetrace[nvidia]"
python -m pip install "casetrace[anthropic]"
python -m pip install "casetrace[ollama]"

# Optional exact token counting
python -m pip install "casetrace[tokens]"

# uv users
uv tool install casetrace
```

## Quickstart: embed CaseTrace

Install the package, build a trace in code, and attribute it:

```python
from casetrace import TraceBuilder, attribute

trace = (
    TraceBuilder(id="run-123", dataset="my_agent")
    .add("planner", kind="plan", content="Fetch the price, then verify the total.")
    .add("executor", kind="tool_call", tool_name="http_get", tool_input={"url": "..."})
    .add(
        "executor",
        kind="tool_result",
        tool_name="http_get",
        tool_output='{"unit_price": 120}',
        references=[1],
    )
    .add(
        "verifier",
        kind="verify",
        content="Checked the total.",
        references=[2],
        status="error",
        error_type="arithmetic_error",
    )
    .build()
)

result = attribute(trace)  # offline stub, no key or network
verdict = result.verdict
print(verdict.verdict, verdict.agent, verdict.step, verdict.error_mode)
```

`attribute` returns an `Attribution` with the verdict, token accounting, and an
optional run log. Pass `out="results/runs.jsonl"` to persist it. Use
`evaluate(...)` for a suite and `build_report(...)` for Markdown. The full
surface is in the [Python API documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md).

To call a real provider, install its extra and pass a provider and model:

```python
# python -m pip install "casetrace[nvidia]"
result = attribute(
    trace,
    provider="nvidia",
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
)
```

Set `NVIDIA_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or
`ANTHROPIC_API_KEY` in the environment. See the
[Python API documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md)
for adapters, custom providers, errors, and cost fields.

## Command line

The same engine is available as a CLI. The offline demo is deterministic and
needs no API key or network:

```bash
casetrace demo                 # faulted sample
casetrace demo --trace clean   # healthy sample
```

Analyze your own trace:

```bash
casetrace graph path/to/trace.jsonl
casetrace analyze path/to/trace.jsonl --mode structure_first --provider stub
```

Use a real provider:

```bash
export GOOGLE_API_KEY="..."
casetrace analyze path/to/trace.jsonl --provider gemini --model gemini-2.5-flash

# Or export NVIDIA_API_KEY="..." and use --provider nvidia
```

Use a local Ollama model with no hosted API:

```bash
ollama serve
ollama pull qwen2.5:7b-instruct
casetrace analyze path/to/trace.jsonl \
  --provider ollama --model qwen2.5:7b-instruct
```

`OLLAMA_BASE_URL` defaults to `http://localhost:11434/v1`. Local models are
useful for development and smoke testing; they are not the P0 benchmark judge.

Persist a protocol-shaped JSONL run log and build a report:

```bash
casetrace analyze path/to/trace.jsonl --out results/runs.jsonl
casetrace report --input results/runs.jsonl --out results/runs.md
```

Context is **lossless by default**. For the explicit lossy experiment, use
`--max-chars` with `structure_first`; it can hide evidence and is recorded in the
run log. Invalid reference IDs are diagnostics; `--strict-references` rejects
them before judging. Multi-trace files require `--trace-index` or `--trace-id`
for single-trace commands.

Batch-evaluate the bundled controlled suite:

```bash
casetrace eval --dataset controlled_mixed --provider stub --out results/controlled.jsonl
casetrace report --input results/controlled.jsonl
```

`stub` rows are demo-only, never benchmark results.

## Python API

The CLI is a thin wrapper around the supported API. Import from the top-level
package:

```python
from casetrace import attribute, build_report, evaluate
```

Attribute one trace:

```python
from casetrace import attribute

attribution = attribute("path/to/trace.jsonl")  # offline stub, no network
print(attribution.verdict.verdict)              # FAULT / NO_FAULT / ABSTAIN
print(attribution.verdict.agent, attribution.verdict.step)
print(attribution.to_json())
```

Build a trace in code without hand-assigning step indices:

```python
from casetrace import TraceBuilder, attribute

trace = (
    TraceBuilder(id="run-123", dataset="my_agent")
    .add("planner", kind="plan", content="Fetch the price, then verify it.")
    .add("executor", kind="tool_call", tool_name="http_get", tool_input={"url": "..."})
    .add(
        "executor",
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

print(attribute(trace).verdict.verdict)
```

Already log OpenAI-style chat messages? Normalize them directly:

```python
from casetrace import attribute, parse_openai_messages

trace = parse_openai_messages(messages, id="run-123", dataset="my_agent")
print(attribute(trace).verdict.verdict)
```

`attribute("chat.json")` also auto-detects a JSON object with a `messages` list.
Custom formats only need a callable that returns a validated `Trajectory`; see
the `TraceAdapter` protocol in the
[Python API documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md).

Persist a run log, evaluate a suite, then report:

```python
from casetrace import attribute, build_report, evaluate

attribute("path/to/trace.jsonl", out="results/runs.jsonl")
evaluation = evaluate("controlled_mixed", out="results/controlled.jsonl")
print(evaluation.outcome.written, evaluation.outcome.skipped)

markdown = build_report("results/controlled.jsonl", out="results/controlled.md")
```

Explicit lossy truncation and strict reference checks are available in Python:

```python
from casetrace import ReferenceValidationError, attribute

attribution = attribute("path/to/trace.jsonl", max_chars=400)
print(attribution.truncated_steps, attribution.pruning_warnings)

try:
    attribute("path/to/trace.jsonl", strict_references=True)
except ReferenceValidationError as exc:
    print(exc.issues)
```

`attribute` accepts a `Trajectory`, decoded JSON, or a JSON/JSONL path.
`evaluate` accepts `"controlled_mixed"`, a path, a sequence of trajectories, or
a named benchmark with local `data=` and optional `split=`. The full signatures,
result properties, error handling, and custom providers are in the
[Python API documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md).
The 1.0 freeze, deprecation policy, and error taxonomy are in
[API stability](https://github.com/ammarfitwalla/casetrace/blob/main/docs/api_stability.md).
Runnable examples are in
[python_api.py](https://github.com/ammarfitwalla/casetrace/blob/main/examples/python_api.py)
and
[evaluate_suite.py](https://github.com/ammarfitwalla/casetrace/blob/main/examples/evaluate_suite.py).

## Benchmarks

Benchmark data is **not bundled**. Download it locally and point `--traces` at a
JSON/JSONL file or directory:

```bash
casetrace eval --dataset whowhen_v1_algo \
  --traces "data/whowhen-v1/Who&When/Algorithm-Generated" \
  --config structure_first --provider gemini --out results/v1.jsonl
```

Supported configs: `structure_first`, `all_at_once`, `binary_search`,
`step_by_step`. Supported datasets: `controlled_mixed`, `generic_jsonl`,
`whowhen_v1_algo`, `whowhen_v1_handcrafted`, `whowhen_pro_text`.

For dataset downloads, label mapping, split freezing, the P0 free-NVIDIA runbook,
paired bootstrap statistics, and the full aggregate results, see the
[benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md).
The P0 source checkout also includes `scripts/benchmark_stats.py` for paired
confidence intervals and a prompt/checksum manifest.

The P0 comparison is deliberately reported as a negative/inconclusive result:
`structure_first` has a small point-estimate advantage in agent accuracy on both
Who&When v1 splits, but the 95% paired-bootstrap intervals cross zero, and
exact-step/joint accuracy is essentially flat. The controlled suite slightly
favors `all_at_once` within noise, with a 0% false-alarm rate for both configs.
Do not report `stub` runs as benchmark results.

## How it works

```text
trace → normalize → deterministic handoff/tool graph → optional lossy truncation
                                      │
                                      └── structured judge → strict verdict
                                           (agent, step, error mode, evidence)
```

The graph and pruning math never call a model, so `casetrace graph` is
reproducible and free.

### Trace format

The generic adapter accepts one JSON object, an array of objects, or JSONL with
one object per line:

```json
{
  "id": "trace-001",
  "steps": [
    {"index": 0, "agent": "planner", "kind": "plan", "content": "Fetch prices, then total."},
    {"index": 1, "agent": "tool_executor", "kind": "tool_call", "tool_name": "http_get"},
    {"index": 2, "agent": "tool_executor", "kind": "tool_result", "tool_name": "http_get", "tool_output": "{...}", "references": [1]},
    {"index": 3, "agent": "verifier", "kind": "verify", "content": "Checked the total.", "references": [2], "status": "error", "error_type": "invalid_tool_argument"}
  ],
  "final_output": "Total: 100 USD"
}
```

`references` is optional but lets the graph recover causal edges from flat logs.
Valid references point to a different, existing step with a lower index;
dangling, self, and forward references are diagnostics and never protect payload
from explicit pruning. `metadata.ground_truth` is used only for scoring and is
never sent to a judge.

## CLI reference

| Command | Purpose |
| --- | --- |
| `casetrace graph TRACE [--trace-index N\|--trace-id ID] [--json] [--max-chars N] [--strict-references]` | Print the graph and token accounting. No LLM call. |
| `casetrace analyze TRACE [--mode CONFIG] [--provider PROVIDER] [--model ID] [--max-chars N] [--strict-references] [--out FILE] [--json]` | Attribute one trace. |
| `casetrace eval [--dataset NAME] [--traces FILE\|DIR] [--split FILE] [--config CONFIG] [--provider PROVIDER] [--out FILE] [--resume\|--no-resume] [--overwrite]` | Batch-evaluate a dataset with resumable run logs. |
| `casetrace report [--input FILE\|DIR] [--out FILE] [--json]` | Aggregate run logs into Markdown or JSON. |
| `casetrace demo [--trace fault\|clean] [--json]` | Run the bundled offline samples. |
| `casetrace version` | Print the installed version. |

Providers: `stub` (default), `gemini`, `openai`, `nvidia`, `anthropic`,
`ollama`. Real provider calls use bounded exponential backoff with `Retry-After` support,
configurable timeouts, corrective JSON parse retries, empty-response checks, and
secret redaction in error messages.

## Run logs and reports

`--out` appends one JSON object per run with `run_id`, `trace_id`, `dataset`,
`config`, `model`, trace metadata, pruning info, ground truth, prediction,
metrics, and cost. Cost records include `cost_usd`, a `cost_basis`, and the number
of `parse_failures`; models without a configured price show `n/a` instead of a
fabricated `$0.00`. Reports group by pruning policy and never mix `lossless`,
`truncated`, and legacy `unknown` logs. `eval` resumes by default; use
`--overwrite` to replace an existing log.

The bundled `controlled_mixed` suite has 40 synthetic traces (10 clean, 10
planner faults, 10 tool faults, 10 verifier faults). It exercises the pipeline;
it is not a public benchmark.

## Troubleshooting

- **Missing key:** real providers read `NVIDIA_API_KEY`, `GOOGLE_API_KEY`,
  `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` from the environment. The error names
  the missing variable; the key is never written to a run log.
- **Rate limits or empty responses:** providers retry with bounded exponential
  backoff and honor `Retry-After`. Tune the budget with
  `CASETRACE_MAX_RETRIES`, `CASETRACE_RETRY_BASE_DELAY`,
  `CASETRACE_RETRY_MAX_DELAY`, and `CASETRACE_RETRY_JITTER`. Raise the request
  timeout with `CASETRACE_HTTP_TIMEOUT` (or the provider-specific timeout
  variable).
- **A single trace keeps failing:** `eval --continue-on-error` writes it to
  `<out>.failures.jsonl` and keeps the main run log clean. Re-run the same
  command to retry only the missing traces; `--overwrite` starts fresh.
- **Parse failures:** `parse_failures` counts judge responses that needed a
  corrective retry. The run log keeps the final prediction and the failure
  count; a trace that exhausts retries is reported as failed rather than
  silently scored.
- **Cost looks like `n/a`:** the model has no built-in price. Add a local
  snapshot with `CASETRACE_PRICING_FILE`; unknown prices are never reported as
  `$0.00`.
- **Unexpected `ABSTAIN`:** abstention is conservative and its threshold is not
  calibrated. Inspect the verdict evidence and retry with a stronger judge
  before treating it as a healthy run.

## Limitations

- `stub` is a deterministic demo/test judge, not a real evaluator. Reports label
  `model=stub` rows demo-only.
- The controlled suite is synthetic with zero-ambiguity ground truth; stub scores
  on it are not evidence of attribution quality.
- Token counts are estimates (~4 characters/token) unless the `[tokens]` extra
  is installed.
- The P0 Who&When comparison is a free-NVIDIA-judge replication, not a
  controlled paper rerun. It uses CaseTrace's prompts and exact agent/step
  matching, so do not compare its numbers directly with the paper's table.
  Aggregate results are published; raw rows and trace-derived evidence stay
  local.
- The free NVIDIA NIM judge may be rate-limited or retired at any time; P0 is run
  with $0 paid API spend and reports `cost_basis=free_tier`.
- Who&When v1 declares no dataset license, so publish aggregate statistics only;
  keep raw rows and trace-derived evidence local.
- Who&When Pro parser coverage is best-effort and its error-mode F1 is
  uncalibrated against official framework evaluators.
- Real providers are experimental and are not exercised in CI, though retries,
  timeouts, parse-failure accounting, and error redaction have offline tests.
- Models without a built-in price entry show `cost_basis=unknown` and `n/a`;
  supply contract prices with `CASETRACE_PRICING_FILE`.
- `ABSTAIN` is supported but its confidence threshold is not calibrated.
- Framework-specific adapters (OpenTelemetry, LangGraph) are planned; the
  generic adapter is best-effort.

## Prior art

CaseTrace is an applied engineering and evaluation toolkit, not a novel method.
It builds on and credits *Who&When*, *Who&When Pro*, *FALAT*, *FAMAS*,
*TraceElephant*, *Aegis*, *AgenTracer*, *AgentDebugX*, and conformal agent error
attribution work.

## Development

```bash
uv sync --locked
uv run ruff check .
uv run mypy src
uv run pytest
uv run casetrace demo
uv run python examples/python_api.py
```

CI runs lint, strict type checking, a dependency audit, tests, and an offline
smoke test on Python 3.11 and 3.13. Releases use PyPI Trusted Publishing with
PEP 740 attestations; no token is stored in the repository.

## License

Apache-2.0. See [LICENSE](https://github.com/ammarfitwalla/casetrace/blob/main/LICENSE).
