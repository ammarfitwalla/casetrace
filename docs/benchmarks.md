# Benchmark reproduction (v0.4.0)

CaseTrace v0.4.0 includes the local adapters and baseline configs needed to run
Who&When v1 and Who&When Pro comparisons. It does **not** ship benchmark data
and does **not** claim published benchmark numbers.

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

For Who&When v1:

```bash
casetrace eval --dataset whowhen_v1_algo \
  --traces "data/whowhen-v1/Who&When/Algorithm-Generated" \
  --config structure_first --provider gemini --model gemini-2.5-flash \
  --out results/v1_algo_structure_first.jsonl
```

## Report

```bash
casetrace report --input results --out results/report.md
```

The report groups by dataset/config/model and also includes token-bucket rows.
Real-provider runs are labeled experimental; `model=stub` runs are labeled
demo-only.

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

## Limitations

- No benchmark numbers are published in v0.4.0.
- Who&When Pro image/video splits are not the default target; the adapter is
  text/JSON oriented and selects `text.jsonl` when given a dataset directory.
- The adapters normalize fields for CaseTrace evaluation; they do not reproduce
  every original framework-specific evaluator or prompt.
- Who&When Pro error-mode ground truth uses the Pro taxonomy codes (for example
  `A.4` or `R.2`). The generic judge prompt does not enumerate that taxonomy, so
  treat Pro error-mode F1 as uncalibrated.
- Real provider runs require network access, API keys, and may incur cost.
- `binary_search` and `step_by_step` can make many judge calls; record cost
  from the run logs before scaling up.
- `ABSTAIN` is not calibrated in this release.