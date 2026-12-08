# CaseTrace

[![CI](https://github.com/ammarfitwalla/casetrace/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ammarfitwalla/casetrace/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/casetrace.svg)](https://pypi.org/project/casetrace/)
[![Python](https://img.shields.io/pypi/pyversions/casetrace.svg)](https://pypi.org/project/casetrace/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/ammarfitwalla/casetrace/blob/main/LICENSE)

**A flight recorder for multi-agent AI systems.** CaseTrace reads a multi-agent
execution trace, builds a deterministic map of agent handoffs and tool
dependencies, and asks a structured judge:
*which agent, at which step, and what kind of error caused this run to fail?*
It can also answer **NO_FAULT** on healthy runs and **ABSTAIN** when the
evidence is insufficient. Context truncation is optional and lossy; the default
is lossless.

> **Status: v0.4.0.** This release adds local Who&When v1 and Who&When Pro
> adapters, the `binary_search` and `step_by_step` baselines, and deterministic
> split-manifest tooling. It builds on the v0.3.0 documented Python API
> (`attribute`, `evaluate`, `build_report`) and the v0.2.0 controlled suite,
> resumable evaluation, and Markdown/JSON reporting. Benchmark reproduction is
> now possible, but **no published benchmark numbers are claimed yet** — see
> the Scope section below and the
> [benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md).
> The project framing is engineering and evaluation quality, not research
> novelty.

For the plain-language overview see the
[project overview](https://github.com/ammarfitwalla/casetrace/blob/main/project_overview.md).
For the frozen evaluation contract see the
[attribution protocol](https://github.com/ammarfitwalla/casetrace/blob/main/casetrace_attribution_protocol.md).

## Install

Python 3.11+ is required. Install from PyPI:

```bash
python -m pip install casetrace
```

With an optional model provider:

```bash
python -m pip install "casetrace[gemini]"
python -m pip install "casetrace[openai]"
python -m pip install "casetrace[nvidia]"
python -m pip install "casetrace[anthropic]"
```

Using [uv](https://docs.astral.sh/uv/):

```bash
uv tool install casetrace
uv tool install "casetrace[gemini]"
```

Exact token counting (instead of the built-in estimate) is optional:

```bash
python -m pip install "casetrace[tokens]"
```

## Quickstart

The offline demo uses the deterministic `stub` judge, so it needs no API key
and no network:

```bash
casetrace demo                 # faulted sample: prints the graph + verdict
casetrace demo --trace clean   # healthy sample: prints NO_FAULT
```

Run it on your own trace:

```bash
casetrace graph path/to/trace.jsonl
casetrace analyze path/to/trace.jsonl --mode structure_first --provider stub
```

Against a real model:

```bash
export GOOGLE_API_KEY="..."
casetrace analyze path/to/trace.jsonl --provider gemini --model gemini-2.5-flash
```

Append a protocol-shaped JSONL log for later reporting:

```bash
casetrace analyze path/to/trace.jsonl --out results/runs.jsonl
```

Context is **lossless by default**. To explicitly opt into the lossy
experiment that shortens large, unreferenced tool outputs, pass
`--max-chars` (available only with `structure_first`):

```bash
casetrace analyze path/to/trace.jsonl --max-chars 400 --out results/pruned.jsonl
casetrace graph path/to/trace.jsonl --max-chars 400 --json
```

Pruning keeps every step index, agent, status, and causal edge, but it can
remove evidence. Flat logs with no usable `references` are especially risky;
CaseTrace warns on stderr and records the policy in every run log. Use
`--strict-references` to reject dangling, self, or forward references before a
run. When a file contains several traces, select one with `--trace-index` or
`--trace-id`; `analyze` and `graph` refuse to silently pick the first.

Batch-evaluate the bundled controlled suite and build a report:

```bash
casetrace eval --dataset controlled_mixed --provider stub --out results/controlled.jsonl
casetrace report --input results/controlled.jsonl
```

The `stub` rows are demo-only (see the Limitations section below). Real-provider
evaluation uses the same JSON prompt/parse path and resumes automatically if a
run is interrupted:

```bash
casetrace eval --dataset controlled_mixed --provider gemini \
  --model gemini-2.5-flash --out results/gemini.jsonl
casetrace report --input results/gemini.jsonl --out results/gemini.md
```

### Public benchmark inputs

Benchmark data is **not bundled**. Download it locally and point `--traces` at
a JSON/JSONL file or a directory of per-trace JSON files:

```bash
# Who&When v1, Algorithm-Generated or Hand-Crafted
casetrace eval --dataset whowhen_v1_algo \
  --traces "data/whowhen-v1/Who&When/Algorithm-Generated" \
  --config structure_first --provider gemini --out results/v1.jsonl

# Who&When Pro text split, optionally filtered by a frozen split manifest
uv run python scripts/freeze_splits.py \
  --dataset whowhen_pro_text \
  --input data/whowhen-pro/data/text.jsonl \
  --out splits/whowhen_pro_heldout.json
casetrace eval --dataset whowhen_pro_text \
  --traces data/whowhen-pro/data/text.jsonl \
  --split splits/whowhen_pro_heldout.json \
  --config all_at_once --provider gemini --out results/pro.jsonl
```

The split-freezing script runs from a source clone. Installed users can call
`select_heldout(...)` and `write_split_manifest(...)` from the Python API, or
pass any JSON ID list as `--split`.

The four supported configs are `structure_first`, `all_at_once`,
`binary_search`, and `step_by_step`. See the
[benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md)
for dataset downloads, label mapping, and the full reproduction sequence.
Do not report `--provider stub` rows as benchmark results.

## Python API

The CLI is a thin wrapper around a supported Python API. Import the documented
names from the top-level package:

```python
from casetrace import attribute, build_report, evaluate
```

Attribute one trace and keep the result in memory:

```python
from casetrace import attribute

attribution = attribute("path/to/trace.jsonl")  # offline stub, no network
print(attribution.verdict.verdict)              # FAULT / NO_FAULT / ABSTAIN
print(attribution.verdict.agent, attribution.verdict.step)
print(attribution.pruned_tokens, attribution.original_tokens)
print(attribution.to_json())                    # JSON-ready result
```

Pass `out=` to append the same protocol-shaped run log the CLI writes:

```python
attribution = attribute(
    "path/to/trace.jsonl",
    config="structure_first",
    out="results/runs.jsonl",
)
assert attribution.run_log is not None
assert attribution.run_log.pruning.mode.value == "lossless"
```

Lossy truncation is opt-in and `structure_first`-only. Reference diagnostics are
always available; strict mode raises before judging or writing:

```python
from casetrace import ReferenceValidationError

attribution = attribute("path/to/trace.jsonl", max_chars=400)
print(attribution.truncated_steps, attribution.pruning_warnings)

try:
    attribute("path/to/trace.jsonl", strict_references=True)
except ReferenceValidationError as exc:
    print(exc.issues)
```

Batch-evaluate a dataset. Without `out=`, nothing is written:

```python
from casetrace import evaluate

evaluation = evaluate("controlled_mixed")
summary = evaluation.summary
assert summary is not None
print(summary.runs, summary.exact_step_accuracy)
print(evaluation.markdown())
```

Persist and resume a run, then build a report:

```python
from casetrace import build_report, evaluate

evaluation = evaluate("controlled_mixed", out="results/controlled.jsonl")
print(evaluation.outcome.written, evaluation.outcome.skipped)

markdown = build_report("results/controlled.jsonl", out="results/controlled.md")
```

`attribute` accepts a `Trajectory`, a decoded JSON object, or a JSON/JSONL path.
`evaluate` also accepts `"controlled_mixed"`, a path, a sequence of `Trajectory`
objects, or a named benchmark with local `data=` and an optional `split=`
manifest. See the
[Python API documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/python_api.md)
for full signatures, result properties, error handling, and custom providers.
Runnable examples live in
[python_api.py](https://github.com/ammarfitwalla/casetrace/blob/main/examples/python_api.py)
and
[evaluate_suite.py](https://github.com/ammarfitwalla/casetrace/blob/main/examples/evaluate_suite.py).

## How it works

```
trace JSONL ──▶ normalize ──▶ build handoff/tool graph ──▶ optional lossy truncation
                                                              │
                                                              ▼
                                                     structured judge ──▶ verdict
                                                                           (agent, step,
                                                                            error_mode,
                                                                            evidence,
                                                                            confidence)
```

1. **Normalize** the trace into a `Trajectory` with indexed `Step`s.
2. **Build a deterministic graph**: consecutive-agent handoffs, tool-call →
   tool-result edges, and explicit `references` between steps.
3. **Optionally truncate** large tool outputs that no later step references.
   This is off by default; when enabled it preserves every step index, agent,
   status, and causal edge but may hide evidence.
4. **Judge** the context and validate the response into a strict `Verdict`.

The graph and any pruning math never call a model, so `casetrace graph` is fully
reproducible and free.

## Trace format

The generic adapter accepts a single JSON object, a JSON array of objects, or
JSONL with one object per line:

```json
{
  "id": "trace-001",
  "dataset": "generic_jsonl",
  "steps": [
    {"index": 0, "agent": "planner", "kind": "plan", "content": "Fetch prices, then total."},
    {"index": 1, "agent": "tool_executor", "kind": "tool_call", "tool_name": "http_get"},
    {"index": 2, "agent": "tool_executor", "kind": "tool_result", "tool_name": "http_get", "tool_output": "{...}", "references": [1]},
    {"index": 3, "agent": "verifier", "kind": "verify", "content": "Checked the total.", "references": [2], "status": "error", "error_type": "invalid_tool_argument"}
  ],
  "final_output": "Total: 100 USD",
  "metadata": {"ground_truth": {"is_clean": false, "agent": "verifier", "step": 3, "error_mode": "invalid_tool_argument"}}
}
```

`references` is optional but is what lets the graph recover causal edges from a
flat log. A valid reference must point at a different, existing step with a
lower index; dangling, self, and forward references are reported as diagnostics
and never protect a payload from explicit pruning. `metadata.ground_truth` is
used only for metric scoring. It is never sent to a judge, and the offline
`stub` no longer reads it, so benchmark and trace data cannot leak a hidden
label into a stub run.

A path accepted by `attribute(path)` or the single-trace CLI commands must
contain exactly one trace. Use `--trace-index` / `--trace-id` in `graph` or
`analyze`, or `load_trajectories()` in Python, for multi-trace files.

## CLI reference

| Command | What it does |
| --- | --- |
| `casetrace graph TRACE [--trace-index N\|--trace-id ID] [--json] [--max-chars N] [--strict-references]` | Print the handoff/tool graph and token accounting. Lossless unless `--max-chars` is given. No LLM call. |
| `casetrace analyze TRACE [--trace-index N\|--trace-id ID] [--mode structure_first\|all_at_once\|binary_search\|step_by_step] [--provider stub\|gemini\|openai\|nvidia\|anthropic] [--model ID] [--max-chars N] [--strict-references] [--out FILE] [--json]` | Attribute one trace and optionally append a JSONL run log. |
| `casetrace eval [--dataset controlled_mixed\|generic_jsonl\|whowhen_v1_algo\|whowhen_v1_handcrafted\|whowhen_pro_text] [--traces FILE\|DIR] [--split FILE] [--config structure_first\|all_at_once\|binary_search\|step_by_step] [--provider stub\|gemini\|openai\|nvidia\|anthropic] [--model ID] [--max-chars N] [--strict-references] [--out FILE] [--limit N] [--resume\|--no-resume] [--overwrite] [--json]` | Batch-evaluate a dataset and append resumable run logs. |
| `casetrace report [--input FILE\|DIR] [--out FILE] [--json]` | Aggregate run logs into Markdown tables or JSON summaries. |
| `casetrace demo [--trace fault\|clean] [--json]` | Run the bundled offline samples with the stub judge. |
| `casetrace version` | Print the installed version. |

`--provider stub` is the default and is deterministic. Real providers are
**experimental** in v0.4.0 and are not exercised by CI.

## Controlled suite

`casetrace eval --dataset controlled_mixed` uses a committed 40-trace suite
generated deterministically by `python -m casetrace.controlled_suite`:

- 10 clean runs,
- 10 planner faults (bad routing at step 0),
- 10 tool-executor faults (stale tool output at step 3),
- 10 verifier faults (broken verification at step 4).

The suite is synthetic, zero-ambiguity, and designed to exercise the graph,
pruning, logging, and reporting pipeline — not to stand in for a public
benchmark. It ships inside the wheel at `casetrace/data/controlled_mixed.jsonl`.

## Run log

`--out` appends one JSON line per run, matching section 5 of the frozen
protocol (`run_id`, `dataset`, `config`, `model`, `trace_*`, `pruning`,
`ground_truth`, `prediction`, `metrics`, `systems_cost`). Metrics include agent
match, exact and within-1 step match, error-mode match, joint match, false
alarm, and abstention. `pruning.mode` is `lossless`, `truncated`, or `unknown`
for older logs; reports group separately by policy and never mix them.

## Scope of v0.4.0

Included:

- Deterministic handoff/tool-dependency graph and lossless-by-default context handling, with opt-in lossy truncation.
- Generic JSONL/JSON adapter.
- Local Who&When v1 (`algorithm_generated`, `hand_crafted`) and Who&When Pro
  text-split adapters; benchmark data is never bundled.
- `structure_first` judge and `all_at_once`, `binary_search`, and
  `step_by_step` baselines.
- Offline `stub` judge, optional Gemini/OpenAI/NVIDIA/Anthropic providers.
- Metrics and protocol-shaped run logs.
- Deterministic 40-trace controlled fault/clean suite.
- Resumable batch evaluation (`eval`) and Markdown/JSON reporting (`report`).
- Deterministic split-manifest creation (`select_heldout` /
  `write_split_manifest`, plus `scripts/freeze_splits.py` in a source clone) and
  `--split` filtering.
- Documented Python API: `attribute`, `evaluate`, `build_report`, benchmark
  loaders, and the stable schema/result types.
- `graph`, `analyze`, `eval`, `report`, `demo`, `version` CLI commands.

Deferred to later releases:

- Published benchmark numbers.
- Calibrated abstention and split-conformal ablation.
- Live trace recording and framework-specific adapters (OpenTelemetry,
  LangGraph).

## Limitations

- **The `stub` judge is not a real judge.** It reads an explicit error flag,
  then a clean-run marker, and otherwise abstains. It exists for offline demos
  and tests, never as an evaluation baseline. Reports label `model=stub` rows as
  demo-only.
- **The controlled suite is synthetic.** It has zero-ambiguity ground truth and
  is meant to exercise the pipeline. High stub scores on it are not evidence of
  attribution quality.
- **Token counts are estimates** (~4 characters/token) unless the optional
  `[tokens]` extra is installed. README and CLI output label them as token
  counts, not exact tokenizer totals, unless `tiktoken` is active.
- **No benchmark numbers in v0.4.0.** The Who&When adapters and split tooling
  make reproduction possible, but no public results are claimed yet.
- **Benchmark parser coverage is best-effort.** Who&When Pro has heterogeneous
  framework trajectories (`step_number`, `round`/`position`, and `null` agents);
  the adapters normalize those shapes, but they do not reproduce each
  framework's official evaluator. Pro error-mode F1 also uses Pro taxonomy codes
  that the generic judge prompt does not enumerate, so treat it as uncalibrated.
  See the
  [benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md).
- **Real providers are experimental.** They share one JSON-parsing path and are
  not run in CI because that would require live keys and network access.
- **No calibrated abstention yet.** `ABSTAIN` is a valid verdict but its
  confidence threshold is not calibrated on a dev split in this release.
- Best-effort generic adapter only; framework-specific adapters (OpenTelemetry,
  LangGraph) are planned.

## Prior art

CaseTrace is an applied engineering and evaluation toolkit, not a novel method.
It builds on and must credit: *Who&When*, *Who&When Pro*, *FALAT*, *FAMAS*,
*TraceElephant*, *Aegis*, *AgenTracer*, *AgentDebugX*, and conformal agent error
attribution work.

## Development

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest
uv run casetrace demo
uv run casetrace graph examples/sample_fault_trace.jsonl
uv run python examples/python_api.py
uv run python examples/evaluate_suite.py
uv run casetrace eval --dataset controlled_mixed --provider stub --out results/demo.jsonl
uv run casetrace report --input results/demo.jsonl
```

Benchmark datasets are external; see the
[benchmark documentation](https://github.com/ammarfitwalla/casetrace/blob/main/docs/benchmarks.md)
for downloads, local adapters, split freezing, and the four-config sequence.

CI runs lint, strict type checking, a dependency audit, tests, and an offline
smoke test on Python 3.11 and 3.13. Releases are published to PyPI from a
protected environment using PyPI Trusted Publishing with PEP 740 attestations;
no token is stored in the repository.

## License

Apache-2.0. See [LICENSE](https://github.com/ammarfitwalla/casetrace/blob/main/LICENSE).
