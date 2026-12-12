# Benchmark reproduction

CaseTrace includes the local adapters and baseline configs needed to run
Who&When v1 and Who&When Pro comparisons. It does **not** ship benchmark data
and does **not** claim published benchmark numbers.

> **Status:** The P0 full-split comparison is published below. It uses one free
> NVIDIA NIM judge and is a replication, not a reproduction of the Who&When
> paper. The earlier 10-trace sample is superseded. Do not present these results
> as official benchmark numbers or as a paper rerun.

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

## P0 full-split results (free NVIDIA NIM)

These are the complete P0 runs on the full Who&When v1 splits plus the
controlled mixed suite. They are a free-judge replication, not a reproduction
of the Who&When paper.

Setup:

- Judge: `nvidia/nemotron-3.5-super-vl-120b-a12b`, one model for both configs.
- Baseline: `all_at_once`; treatment: `structure_first`.
- Pruning: lossless (no `--max-chars`).
- Dataset revision: `59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c`.
- Benchmark commit: `3567b3a3fc3c95886cba94c03b403fd47c6d175c`.
- Bootstrap: 10,000 paired percentile resamples, seed 42.
- No ground truth or reference answer is shown to the judge.
- Prompts are frozen. The manifest records their SHA-256 hashes; see
  [Reproducibility](#reproducibility) below.

### Algorithm-Generated (n=126 paired traces)

| Metric | `all_at_once` | `structure_first` | Δ (95% CI) |
| --- | ---: | ---: | --- |
| Agent accuracy | 37.3% | 42.9% | +5.6 pp (-1.6 to +12.7) |
| Exact-step accuracy | 26.2% | 31.0% | +4.8 pp (-1.6 to +11.9) |
| Within-1-step accuracy | 33.3% | 38.1% | +4.8 pp (-2.4 to +11.9) |
| Joint accuracy | 26.2% | 31.0% | +4.8 pp (-1.6 to +11.9) |
| Abstention rate | 13.5% | 4.0% | -9.5 pp (-15.9 to -4.0) |
| Parse-failure run rate | 6.3% | 3.2% | -3.2 pp (-8.7 to +2.4) |
| Mean judge input tokens | 3,942 | 3,967 | +25 (-228 to +350) |
| Mean latency | 58.3 s | 45.4 s | -12.9 s (-28.8 to +6.3) |
| Mean LLM calls | 1.06 | 1.03 | -0.03 (-0.09 to +0.02) |
| Cost basis | free tier | free tier | $0.00 paid |

Total judge calls and parse failures: `all_at_once` 134 calls / 8 parse
failures; `structure_first` 130 calls / 4 parse failures.

### Hand-Crafted (n=58 paired traces)

| Metric | `all_at_once` | `structure_first` | Δ (95% CI) |
| --- | ---: | ---: | --- |
| Agent accuracy | 48.3% | 53.4% | +5.2 pp (-6.9 to +17.2) |
| Exact-step accuracy | 29.3% | 31.0% | +1.7 pp (-5.2 to +8.6) |
| Within-1-step accuracy | 32.8% | 32.8% | +0.0 pp (-8.6 to +8.6) |
| Joint accuracy | 24.1% | 24.1% | +0.0 pp (-10.3 to +10.3) |
| Abstention rate | 1.7% | 0.0% | -1.7 pp (-5.2 to +0.0) |
| Parse-failure run rate | 12.1% | 3.4% | -8.6 pp (-17.2 to +0.0) |
| Mean judge input tokens | 22,748 | 20,738 | -2,010 (-4,239 to -356) |
| Mean latency | 75.51 s | 76.82 s | +1.30 s (-40.25 to +42.72) |
| Mean LLM calls | 1.12 | 1.03 | -0.09 (-0.17 to +0.00) |
| Cost basis | free tier | free tier | $0.00 paid |

Total judge calls and parse failures: `all_at_once` 65
calls / 7 parse failures; `structure_first`
60 calls / 2 parse failures.

### Controlled mixed suite (n=40 paired traces)

| Metric | `all_at_once` | `structure_first` | Δ (95% CI) |
| --- | ---: | ---: | --- |
| Agent accuracy (fault traces) | 96.7% | 93.3% | -3.3 pp (-13.3 to +6.7) |
| Exact-step accuracy (fault traces) | 96.7% | 93.3% | -3.3 pp (-13.3 to +6.7) |
| Joint accuracy (all traces) | 97.5% | 95.0% | -2.5 pp (-10.0 to +5.0) |
| False-alarm rate (clean traces) | 0.0% | 0.0% | +0.0 pp (0.0 to 0.0) |
| Parse-failure run rate | 5.0% | 0.0% | -5.0 pp (-12.5 to +0.0) |
| Mean judge input tokens | 411 | 426 | +15 (-15 to +35) |
| Mean latency | 6.69 s | 6.17 s | -0.53 s (-2.66 to +1.68) |
| Mean LLM calls | 1.05 | 1.00 | -0.05 (-0.12 to +0.00) |
| Cost basis | free tier | free tier | $0.00 paid |

Total judge calls and parse failures: `all_at_once` 42 calls / 2 parse
failures; `structure_first` 40 calls / 0 parse failures.

### What the results show

- The primary accuracy comparison is **inconclusive**. `structure_first` has a
  higher point estimate for agent accuracy on both Who&When v1 splits, but every
  accuracy delta has a 95% interval that crosses zero.
- Exact-step and joint accuracy are essentially flat. On Hand-Crafted, the
  point estimates are within a few percentage points and the intervals are wide.
- On the controlled suite, `all_at_once` is slightly ahead on point estimates,
  but the differences are within noise. Both configs have a 0% false-alarm rate
  on the ten clean controls.
- `structure_first` does change behavior: it significantly reduces abstention on
  Algorithm-Generated (13.5% to 4.0%). Point estimates for parse-failure run
  rates are lower on both Who&When splits, and total parse failures fall from 8
  to 4 (Algorithm-Generated) and 7 to 2 (Hand-Crafted), though the run-rate
  intervals cross or touch zero. It also reduces mean judge input tokens on
  Hand-Crafted by about 2.0k per trace, while Algorithm-Generated token changes
  are not distinguishable from noise.
- Latency is lower on Algorithm-Generated on average and essentially flat on
  Hand-Crafted, with both intervals crossing zero. Mean LLM calls are slightly
  lower for `structure_first` because it makes fewer corrective retries.
- No result supports a claim that `structure_first` is uniformly better than
  `all_at_once`, or that CaseTrace reproduces the paper. The honest P0 finding is
  a small, non-significant agent-accuracy gain with a flatter exact-step result,
  a large reduction in abstention, and fewer parse retries.

### Limitations

- This is a **free-judge replication**, not the paper's GPT-4o protocol.
  CaseTrace uses its own judge prompt, JSON verdict contract, and exact agent /
  step matching. Do not compare these numbers directly with the paper's table.
- Who&When v1 has no clean rows in either split, so its naturalistic false-alarm
  rate is not available. The controlled mixed suite is synthetic and is a
  pipeline check only.
- The Hand-Crafted split is small; its confidence intervals are wide. A single
  trace can move a percentage by about 1.7 points.
- One Hand-Crafted `structure_first` trace repeatedly returned empty content
  under the default 8,192 output-token cap. A separate retry with a 16,384-token
  budget succeeded and produced 14,904 output tokens. This is a
  provider-recovery deviation for one trace, not a prompt change; all other P0
  traces used the default cap. The final Hand-Crafted pair count is 58.
- `parse_failures` counts corrective JSON retries. A run with many retries can
  still produce a final verdict; parse-failure rates are reported alongside
  accuracy so retry-heavy runs are visible.
- Raw Who&When rows and trace-derived evidence stay local. Only aggregate
  statistics, prompt hashes, and run-log checksums are published.

### Reproducibility

The P0 run used:

- Git commit `3567b3a3fc3c95886cba94c03b403fd47c6d175c`.
- Dataset revision `59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c`.
- Judge `nvidia/nemotron-3.5-super-vl-120b-a12b`.
- Lossless pruning, no reference answer shown to the judge.
- 10,000 paired bootstrap resamples, seed 42.

Prompt SHA-256:

| Prompt | SHA-256 |
| --- | --- |
| `all_at_once` | `06de3c1685219d29df1d7c32022b83499daa1650cac11e5a65adbdcdd6281e5c` |
| `structure_first` | `2d78352c42fb7bb41ea7497eb5ab71a75b1fcc8a0fd50a5231d6e59f0d2c65ce` |
| `structure_first_truncated` | `048cccde62a0ed35e53cc7f32fb52ac260deb2d22cbd5cd9a8555229053e48b0` |
| `binary_search` | `3111a80e633ad3a2bad132e85a691cb2642b5538c618c26b242ebad9bb8231df` |
| `step_by_step` | `d8546f4797311a4beea6fb087e688d047b221c909cf48e4fc05f401cd5e57659` |

Run-log SHA-256:

| Run log | SHA-256 |
| --- | --- |
| `algo_all_at_once.jsonl` | `6984d5519ad72b355d75f3f90821c1e98fab198e161cdfa8b6da98bc89b070f2` |
| `algo_structure_first.jsonl` | `52d1039302f21ba215abca84437b74ac7d3c6d9dfdae41420b9464d38df73076` |
| `hand_all_at_once.jsonl` | `7569fb15281da48e661e14fd48c5c9a7301d0e2f98bbf5856bef22ff599704f2` |
| `hand_structure_first.jsonl` | `bf2b436a637072f2188bca031ace26905f063d2885d7b76c9bf23abc08cf196a` |
| `controlled_all_at_once.jsonl` | `d7cf4b5d7756928d59458234ac7709f0493ec2254c4169f359e7966d93e5f30a` |
| `controlled_structure_first.jsonl` | `48a032f4ecdf8e9017e6bfa7b95cf8173e30a6dd67bb55da76469b125729661f` |

The raw logs are not redistributed. The checksums are for local verification if
you reproduce the runs with the frozen prompts and the same dataset revision.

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

- The P0 comparison above is a free-judge replication, not a reproduction of
  the Who&When paper. It uses CaseTrace's prompts and exact agent/step
  matching; paper numbers remain external reference points.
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