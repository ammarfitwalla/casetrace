# Benchmark reproduction

CaseTrace includes the local adapters and baseline configs needed to run
Who&When v1 and Who&When Pro comparisons. It does **not** ship benchmark data
and does **not** claim published benchmark numbers.

> **Status:** The comparison below is a 10-trace illustrative sample. The P0
> full Who&When v1 runbook is included, but full-split numbers are not claimed
> until the free NVIDIA NIM run is executed and reviewed. Do not present the
> sample as a paper reproduction.

Use real providers for actual results. The offline `stub` judge is deterministic
and useful for pipeline smoke tests only; reports label `model=stub` rows as
demo-only.

## Download datasets locally

Download the datasets with the Hugging Face CLI (or export them to JSON/JSONL):

```bash
# Who&When v1
huggingface-cli download Kevin355/Who_and_When --repo-type dataset --local-dir data/whowhen-v1

# Who&When Pro text split only (the full repo includes large image/video data)
huggingface-cli download Leoxx/whowhen_pro data/text.jsonl \
  --repo-type dataset --local-dir data/whowhen-pro
```

The loaders read local files only. They never download data at runtime.

## Supported inputs

| Dataset name | What to pass as `--traces` / `data=` | Notes |
| --- | --- | --- |
| `whowhen_v1_algo` | `data/whowhen-v1/Who&When/Algorithm-Generated` or a JSON/JSONL export | Algorithm-Generated v1 rows (`history`, `mistake_agent`, `mistake_step`, `question_ID`). |
| `whowhen_v1_handcrafted` | `data/whowhen-v1/Who&When/Hand-Crafted` or a JSON/JSONL export | Hand-Crafted v1 rows. |
| `whowhen_pro_text` | `data/whowhen-pro/data/text.jsonl` (or a dataset dir containing it) | Who&When Pro text split. When a directory is passed, `text.jsonl`/`data/text.jsonl` is preferred. |

The generic adapter (`--dataset generic_jsonl` / a plain path) remains available
for normalized CaseTrace traces.

## Convert parquet exports

If you exported Who&When v1 to parquet (for example with
`datasets.load_dataset("Kevin355/Who_and_When")`), normalize it to the JSONL
shape the v1 adapter expects:

```bash
python scripts/convert_whowhen_v1.py \
  --input who_and_when_parquet/Algorithm-Generated.parquet \
  --variant algorithm_generated \
  --out data/whowhen_v1_algo.jsonl

python scripts/convert_whowhen_v1.py \
  --input who_and_when_parquet/Hand-Crafted.parquet \
  --variant hand_crafted \
  --out data/whowhen_v1_handcrafted.jsonl
```

The converter coerces numpy/pandas values to JSON, keeps the answer in
`ground_truth` for scoring only, and maps the Hand-Crafted `is_corrected` field
to `is_correct`. Add `--limit N` for a small sample. The output is not bundled
with CaseTrace.

## Label mapping

### Who&When v1

- Each `history` message becomes one CaseTrace step. Step indices are the
  0-based history positions.
- `mistake_agent` maps to `ground_truth.agent`.
- `mistake_step` maps to `ground_truth.step`.
- `mistake_reason` is preserved in trace metadata; `ground_truth.error_mode` is
  left unset because v1 reasons are natural-language explanations, not a stable
  taxonomy.
- `is_correct=true` rows are normalized as clean (`NO_FAULT`) traces.

### Who&When Pro

- `task`, `trajectory`, `ground_truth`, and `extras` are decoded from JSON
  strings when needed.
- Each trajectory item becomes one CaseTrace step. `step_number` is used as the
  step index when present; otherwise the row position is used.
- Ground truth `step` is resolved directly when it matches a `step_number`.
  For frameworks that encode location as `round.position` (for example
  Magentic-One or MathChat), the adapter resolves the matching trajectory item
  and uses its normalized step index.
- `ground_truth.agent` may be `null` for single-agent traces; agent accuracy is
  reported only where a ground-truth agent exists.
- `ground_truth.mode` maps to `error_mode`.

### Leakage guard

Benchmark labels are stored only in `metadata.ground_truth` for scoring. The
adapters do not mark labeled fault steps as `status=error`, and the offline
`stub` does not read hidden ground-truth metadata.

## Freeze a split manifest

Use a deterministic manifest when you want a stable held-out slice. The script
below runs from a source clone:

```bash
uv run python scripts/freeze_splits.py \
  --dataset whowhen_pro_text \
  --input data/whowhen-pro/data/text.jsonl \
  --out splits/whowhen_pro_heldout.json \
  --revision <hf-commit-sha> \
  --seed 42 --short 20 --long 20
```

The default selection rule matches the protocol buckets: 20 traces under 3k
estimated tokens and 20 traces at or above 12k estimated tokens. Selection uses
the documented ~4 characters/token estimate, so it does not change when the
optional `tiktoken` extra is installed.

Manifest format:

```json
{
  "dataset": "whowhen_pro_text",
  "seed": 42,
  "source": "data/whowhen-pro/data/text.jsonl",
  "revision": "<hf-commit-sha>",
  "buckets": {"short": 20, "long": 20},
  "ids": ["trace-id-1", "trace-id-2"]
}
```

`casetrace eval --split` and `evaluate(..., split=...)` accept either this
object or a plain JSON array of IDs. IDs are evaluated in manifest order and
missing IDs are an error.

## Run evaluations

Run each config with the same dataset/split and model label:

```bash
casetrace eval --dataset whowhen_pro_text \
  --traces data/whowhen-pro/data/text.jsonl \
  --split splits/whowhen_pro_heldout.json \
  --config all_at_once --provider gemini --model gemini-2.5-flash \
  --out results/pro_all_at_once.jsonl

casetrace eval --dataset whowhen_pro_text \
  --traces data/whowhen-pro/data/text.jsonl \
  --split splits/whowhen_pro_heldout.json \
  --config binary_search --provider gemini --model gemini-2.5-flash \
  --out results/pro_binary_search.jsonl

casetrace eval --dataset whowhen_pro_text \
  --traces data/whowhen-pro/data/text.jsonl \
  --split splits/whowhen_pro_heldout.json \
  --config step_by_step --provider gemini --model gemini-2.5-flash \
  --out results/pro_step_by_step.jsonl

casetrace eval --dataset whowhen_pro_text \
  --traces data/whowhen-pro/data/text.jsonl \
  --split splits/whowhen_pro_heldout.json \
  --config structure_first --provider gemini --model gemini-2.5-flash \
  --out results/pro_structure_first.jsonl
```

For the P0 Who&When v1 benchmark, use one free NVIDIA NIM judge for both
configs, run the complete splits without `--limit`, and keep lossless pruning
(the default). Local Ollama is supported for development and pipeline smoke
tests, but it is not a substitute for the frozen P0 judge. Record one output
file per split/config so a run is easy to resume and audit:

```bash
export NVIDIA_API_KEY=...  # free NIM key; see provider setup below
JUDGE=nvidia/nemotron-3.5-super-vl-120b-a12b

casetrace eval --dataset whowhen_v1_algo \
  --traces "data/whowhen-v1/Who&When/Algorithm-Generated" \
  --config all_at_once --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/algo_all_at_once.jsonl

casetrace eval --dataset whowhen_v1_algo \
  --traces "data/whowhen-v1/Who&When/Algorithm-Generated" \
  --config structure_first --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/algo_structure_first.jsonl

casetrace eval --dataset whowhen_v1_handcrafted \
  --traces "data/whowhen-v1/Who&When/Hand-Crafted" \
  --config all_at_once --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/hand_all_at_once.jsonl

casetrace eval --dataset whowhen_v1_handcrafted \
  --traces "data/whowhen-v1/Who&When/Hand-Crafted" \
  --config structure_first --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/hand_structure_first.jsonl

casetrace eval --dataset controlled_mixed \
  --config all_at_once --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/controlled_all_at_once.jsonl

casetrace eval --dataset controlled_mixed \
  --config structure_first --provider nvidia --model "$JUDGE" --continue-on-error \
  --out results/p0/controlled_structure_first.jsonl
```

Smoke-test the provider path with `--limit 3` first, then remove the limit for
the full run. Runs are resumable: rerunning the same command skips rows already
present in the output JSONL. Do not add `--max-chars` for the P0 comparison;
lossless pruning is the benchmark policy. A non-zero `parse_failures` count means
the judge required corrective JSON retries or abstained after exhausting them.

For long real-provider runs, add `--continue-on-error`. A trace that exhausts
the provider retry budget is appended to `<out>.failures.jsonl`, the main run
log stays clean, and the batch keeps going. Because the failed trace is not in
the main log, rerunning the same command retries it. Retry remaining failures
before computing paired statistics; missing baseline/treatment pairs still
fail the stats script unless `--allow-unpaired` is explicit. For the P0 NVIDIA
run, `CASETRACE_MAX_RETRIES=10` and `CASETRACE_RETRY_MAX_DELAY=120` are
reasonable starting points.

Provider reliability is configurable without code changes:

- `CASETRACE_MAX_RETRIES` (default `4`) controls total provider attempts.
- `CASETRACE_RETRY_BASE_DELAY`, `CASETRACE_RETRY_MAX_DELAY`, and
  `CASETRACE_RETRY_JITTER` control exponential backoff.
- `CASETRACE_PARSE_RETRIES` (default `2`) controls corrective retries when a
  judge response is not valid JSON.
- `NVIDIA_TIMEOUT` or `CASETRACE_HTTP_TIMEOUT` controls the request timeout.
- `CASETRACE_PRICING_FILE` supplies contract prices when the built-in
  date-stamped list-price table does not cover a model.

## Report

```bash
casetrace report --input results --out results/report.md
```

The report groups by dataset/config/model and also includes token-bucket rows.
Real-provider runs are labeled experimental; `model=stub` runs are labeled
demo-only. Cost cells show `n/a` when a model has no configured price, so an
unknown basis is never displayed as a measured `$0.00`. Parse failures are
reported per group.

## Paired statistics and confidence intervals

`casetrace report` is descriptive. For the P0 comparison, compute paired
bootstrap intervals with the same trace IDs on both sides:

```bash
uv run python scripts/benchmark_stats.py results/p0/*.jsonl \
  --baseline all_at_once \
  --treatment structure_first \
  --bootstrap 10000 \
  --out-json results/p0/stats.json \
  --out-md results/p0/stats.md \
  --manifest results/p0/manifest.json \
  --dataset-revision <hf-commit-sha>
```

The script fails if a trace has only one side of a pair unless
`--allow-unpaired` is explicit. It reports per-trace means, 95% percentile
bootstrap intervals, token/latency/call totals, parse failures, and cost basis.
The manifest records input checksums, the Git commit, the dataset revision label
passed with `--dataset-revision`, bootstrap settings, and SHA-256 hashes of every
system prompt. Keep
the frozen prompt hashes with the results; do not tune prompts on the evaluation
split after seeing the full-run numbers.

Do not pool Algorithm-Generated, Hand-Crafted, and controlled runs into one
headline number. Run the script once per dataset and label each table:

```bash
uv run python scripts/benchmark_stats.py \
  results/p0/algo_all_at_once.jsonl results/p0/algo_structure_first.jsonl \
  --out-json results/p0/stats_algo.json --out-md results/p0/stats_algo.md \
  --manifest results/p0/manifest_algo.json \
  --dataset-revision 59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c

uv run python scripts/benchmark_stats.py \
  results/p0/hand_all_at_once.jsonl results/p0/hand_structure_first.jsonl \
  --out-json results/p0/stats_hand.json --out-md results/p0/stats_hand.md \
  --manifest results/p0/manifest_hand.json \
  --dataset-revision 59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c

uv run python scripts/benchmark_stats.py \
  results/p0/controlled_all_at_once.jsonl \
  results/p0/controlled_structure_first.jsonl \
  --out-json results/p0/stats_controlled.json \
  --out-md results/p0/stats_controlled.md \
  --manifest results/p0/manifest_controlled.json
```

The controlled suite is synthetic, so its false-alarm rate is a pipeline check,
not a naturalistic estimate.

## Sample comparison with the Who&When paper

The table below is an **illustrative local run**, not a reproduction of the
paper. It was recorded on 2026-12-08 with a 10-trace sample from each Who&When
v1 split, lossless pruning, no reference answer shown to the judge, and one
NVIDIA NIM judge call per trace (`nvidia/nemotron-3.5-super-vl-120b-a12b`,
temperature 0.1). The originally requested `nvidia/nemotron-3-super-120b-a12b`
was retired by NIM during this work.

Side-by-side (CaseTrace sample vs the paper's GPT-4o table, without ground truth):

| Split | Metric | CaseTrace `all_at_once` | CaseTrace `structure_first` | Who&When All-at-Once | Who&When Step-by-Step | Who&When Binary Search |
| --- | --- | --- | --- | --- | --- | --- |
| Algorithm-Generated | Agent | 50.0% | 60.0% | 51.12% | 26.02% | 30.11% |
| Algorithm-Generated | Exact step | 50.0% | 40.0% | 13.53% | 15.31% | 16.59% |
| Hand-Crafted | Agent | 40.0% | 80.0% | 53.44% | 32.75% | 36.21% |
| Hand-Crafted | Exact step | 10.0% | 30.0% | 3.51% | 8.77% | 6.90% |

Delta from the closest protocol (`all_at_once` vs All-at-Once), plus a generous
comparison of `structure_first` against the best published method per metric:

| Split | Metric | CaseTrace `all_at_once` | Paper All-at-Once | Δ | CaseTrace `structure_first` | Best paper | Paper | Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Algorithm-Generated | Agent | 50.0% | 51.12% | -1.12 | 60.0% | All-at-Once | 51.12% | +8.88 |
| Algorithm-Generated | Exact step | 50.0% | 13.53% | +36.47 | 40.0% | Binary Search | 16.59% | +23.41 |
| Hand-Crafted | Agent | 40.0% | 53.44% | -13.44 | 80.0% | All-at-Once | 53.44% | +26.56 |
| Hand-Crafted | Exact step | 10.0% | 3.51% | +6.49 | 30.0% | Step-by-Step | 8.77% | +21.23 |

CaseTrace-only diagnostics for the same runs:

| Split | Config | Within-1 | Joint | Abstain | Judge tok | p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Algorithm-Generated | `all_at_once` | 60.0% | 50.0% | 10.0% | 3552 | 33028 |
| Algorithm-Generated | `structure_first` | 40.0% | 40.0% | 0.0% | 3587 | 35255 |
| Hand-Crafted | `all_at_once` | 20.0% | 10.0% | 20.0% | 22710 | 41042 |
| Hand-Crafted | `structure_first` | 30.0% | 30.0% | 10.0% | 22745 | 56170 |

Caveats:

- The judge model differs from the paper's GPT-4o, and CaseTrace uses its own
  judge prompt and JSON verdict contract rather than the Who&When prompts, so
  this is a pipeline comparison, not a controlled model comparison.
- The sample is the first 10 rows of each split, not a random sample; ten traces
  per split produce wide confidence intervals (roughly ±30 percentage points at
  95% for proportions near 50%).
- The paper's agent metric uses substring matching; CaseTrace uses exact agent
  equality. The two coincide on this sample but can differ elsewhere.
- CaseTrace `all_at_once` is closest to Who&When All-at-Once. `structure_first`
  has no direct paper analogue; compare it with the best paper column per
  metric rather than a single row.
- On these traces, lossless `structure_first` did not reduce judge tokens; the
  context was about 1.0% larger on Algorithm-Generated and 0.2% larger on
  Hand-Crafted relative to `all_at_once`. Any token reduction requires explicit
  `--max-chars` lossy truncation.

## Python API

```python
from casetrace import evaluate

evaluation = evaluate(
    "whowhen_v1_algo",
    data="data/whowhen-v1/Who&When/Algorithm-Generated",
    config="structure_first",
    provider="gemini",
    model="gemini-2.5-flash",
    out="results/v1_algo.jsonl",
)
print(evaluation.summary)
```

## Release gate for real providers

Normal CI is offline. Before a release that changes a provider, run one manual
live smoke with a real key and inspect the JSONL accounting. This is a release
gate, not a CI job, so paid or rate-limited APIs never block normal pull
requests:

```bash
export NVIDIA_API_KEY=...  # use the free NIM key for the P0 judge
JUDGE=nvidia/nemotron-3.5-super-vl-120b-a12b
CASETRACE_MAX_RETRIES=10 CASETRACE_RETRY_MAX_DELAY=120 \
  uv run casetrace eval --dataset controlled_mixed \
  --provider nvidia --model "$JUDGE" --limit 3 \
  --out results/smoke_nvidia.jsonl --overwrite --continue-on-error
uv run casetrace report --input results/smoke_nvidia.jsonl
```

Check that the three rows have non-null `systems_cost.judge_input_tokens` and
`judge_output_tokens`, a truthful `cost_basis` (`free_tier` for the free NIM
endpoint, `unknown` for an unpriced model), and a visible `parse_failures`
count. A provider change is not release-ready if it silently reports `$0` for an
unpriced model or hides empty responses as successful calls. The publish
workflow reruns the offline gate (`ruff`, `mypy`, `pytest`, `casetrace demo`);
the live smoke stays manual.

## Limitations

- No full-split benchmark numbers are claimed in this branch yet. The sample
  comparison above is a 10-trace local run and is not a reproduction of the
  Who&When paper. The P0 runbook produces a free-judge replication only; paper
  numbers remain external reference points.
- The P0 benchmark has $0 paid API spend. It uses a free NVIDIA NIM endpoint, so
  availability, rate limits, and model retirement are outside CaseTrace's
  control. Record `cost_basis=free_tier` rather than presenting the run as a
  paid-provider cost comparison.
- The P0 primary comparison is `all_at_once` vs `structure_first`.
  `binary_search` is deferred out of P0 even though its parser and accounting
  are hardened.
- Who&When v1 declares no dataset license. Publish aggregate statistics only;
  keep raw Who&When rows and trace-derived evidence local.
- Who&When Pro image/video splits are not the default target; the adapter is
  text/JSON oriented and selects `text.jsonl` when given a dataset directory.
- The adapters normalize fields for CaseTrace evaluation; they do not reproduce
  every original framework-specific evaluator or prompt.
- Who&When Pro error-mode ground truth uses the Pro taxonomy codes (for example
  `A.4` or `R.2`). The generic judge prompt does not enumerate that taxonomy, so
  treat Pro error-mode F1 as uncalibrated.
- Real provider runs require network access and API keys. The NVIDIA NIM
  provider reads `NVIDIA_API_KEY` and uses the optional `openai` SDK
  (`pip install "casetrace[nvidia]"`). Bounded retries, `Retry-After` handling,
  timeouts, and secret redaction are implemented, but real providers are not
  exercised in CI.
- `parse_failures` counts corrective JSON retries, not just terminal abstains.
  Show it alongside accuracy so a model that needs many retries is not hidden by
  the final verdict.
- Models without a built-in price entry use `cost_basis=unknown` and display as
  `n/a`; they are never silently reported as free. Use
  `CASETRACE_PRICING_FILE` to add contract prices.
- `binary_search` and `step_by_step` can make many judge calls; record tokens,
  latency, parse failures, and cost from the run logs before scaling up.
- `ABSTAIN` is not calibrated in this release. Both Who&When v1 splits are
  entirely faulty, so the naturalistic false-alarm rate is not available from
  v1; use `controlled_mixed` for the clean-control false-alarm check.