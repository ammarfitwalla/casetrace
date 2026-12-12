# CI recipe

CaseTrace is designed to add a deterministic, offline attribution smoke test to
your CI. Do not call a real model provider in normal CI; keep those runs manual
or gated behind a secret and a label.

## Minimal GitHub Actions job

```yaml
name: casetrace

on:
  pull_request:
  push:
    branches: [main]

jobs:
  attribution-smoke:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install CaseTrace
        run: python -m pip install casetrace
      - name: Offline demo
        run: casetrace demo --json
      - name: Evaluate the bundled controlled suite
        run: |
          casetrace eval --dataset controlled_mixed \
            --provider stub --out "$RUNNER_TEMP/runs.jsonl" --json
          casetrace report --input "$RUNNER_TEMP/runs.jsonl" --json
```

This job needs no API key, no network access beyond installing the package, and
no dataset download. `stub` rows are labeled demo-only in reports; they check
wiring and regressions, not model quality.

## Gate a real provider run

Real-provider runs are slower, cost money, and can be rate-limited. Put them in a
separate manually triggered workflow, store the key as a repository secret, and
never echo it:

```yaml
name: casetrace-live-smoke

on:
  workflow_dispatch:

jobs:
  live-smoke:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install "casetrace[nvidia]"
      - name: One live attribution
        env:
          NVIDIA_API_KEY: ${{ secrets.NVIDIA_API_KEY }}
        run: |
          casetrace eval --dataset controlled_mixed \
            --provider nvidia \
            --model nvidia/nemotron-3.5-super-vl-120b-a12b \
            --limit 1 --out "$RUNNER_TEMP/live.jsonl" \
            --overwrite --continue-on-error --json
          casetrace report --input "$RUNNER_TEMP/live.jsonl" --json
```

Pin `actions/checkout` and `actions/setup-python` to commit SHAs if your policy
requires immutable actions. Set `CASETRACE_MAX_RETRIES`,
`CASETRACE_RETRY_MAX_DELAY`, and `CASETRACE_HTTP_TIMEOUT` when a provider is slow
or rate-limited.

## Batch runs on your own traces

Use a checked-in split file or a directory of trace files, write the run log
outside the source tree, and upload it as a CI artifact:

```bash
casetrace eval --dataset generic_jsonl \
  --traces path/to/traces \
  --config structure_first \
  --provider stub \
  --out "$RUNNER_TEMP/runs.jsonl" \
  --continue-on-error --json
casetrace report --input "$RUNNER_TEMP/runs.jsonl" \
  --out "$RUNNER_TEMP/report.md"
```

`--continue-on-error` keeps a bad trace from aborting the batch and writes it to
`$RUNNER_TEMP/runs.failures.jsonl`. Rerun the same command to retry only the
missing traces.
