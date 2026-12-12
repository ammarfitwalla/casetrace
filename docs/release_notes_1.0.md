# CaseTrace 1.0

> **Draft for the `v1.0.0` release.** Finalize the benchmark links and version
> at tagging. Do not present this note as released before the tag exists.

CaseTrace is a flight recorder for multi-agent AI systems. It reads an execution
trace, builds a deterministic handoff/tool graph, and asks a structured judge
which agent, at which step, and what kind of error caused the run to fail. It can
also return `NO_FAULT` for healthy runs or `ABSTAIN` when the evidence is
insufficient.

1.0 is the first release with a frozen, documented developer surface. It is
sync-first: embed it in a Python application or use the CLI; there is no hosted
service.

## What 1.0 includes

- A stable top-level Python API: `attribute`, `evaluate`, `build_report`,
  `TraceBuilder`, the schema classes, and the documented adapters. The CLI is a
  thin wrapper and produces the same verdicts and run logs.
- The default `structure_first` attribution path, with the graph built before the
  judge is called. `all_at_once` remains available for comparison.
- Lossless context by default. `--max-chars` is an explicit lossy experiment and
  is recorded in the run log.
- Native `Trajectory`, generic mapping, JSON/JSONL, and OpenAI-style chat-message
  ingestion. Custom formats only need a callable that returns a `Trajectory`.
- Real-provider support for `openai`, `nvidia`, `gemini`, and `anthropic`, plus a
  dormant local `ollama` provider for development and smoke tests.
- Bounded retries with `Retry-After`, configurable timeouts, empty-response
  detection, parse-failure accounting, secret redaction in provider errors, and
  per-trace failure sidecars.
- Truthful cost reporting: list-price snapshot, `free_tier`, `not_applicable`,
  or `unknown`/`n/a`; an unpriced model is never reported as measured `$0.00`.
- CLI/Python parity for verdicts, run logs, reports, and exit codes.
- Python 3.11-3.13 support, Ubuntu and Windows CI, a wheel-content check, and a
  secret-pattern scan.

## Benchmark status

The P0 comparison is a free-NVIDIA-judge replication on Who&When v1, not a
paper reproduction. Aggregate results, paired bootstrap intervals, token and
latency accounting, prompt hashes, and the limitations section are in
[`docs/benchmarks.md`](benchmarks.md). Raw Who&When rows and trace-derived
evidence are not redistributed.

The primary P0 finding is inconclusive: `structure_first` has a small
point-estimate agent-accuracy advantage on both Who&When v1 splits, but the 95%
paired-bootstrap intervals cross zero. Exact-step and joint accuracy are
essentially flat, and the controlled mixed suite slightly favors `all_at_once`
within noise with a 0% false-alarm rate for both configs. Read the results as a
pipeline comparison with a specific free judge, not as a claim that CaseTrace is
universally better than another method. Do not tune prompts on the evaluation
split after seeing scores.

## What 1.0 guarantees

- The documented top-level API follows semantic versioning within `1.x`, with a
  deprecation window and a published error taxonomy.
- The offline `stub` provider makes no network calls and is safe for tests.
- Graph construction is deterministic for a given trace. Real judges may still
  be non-deterministic.
- Run logs and reports keep pruning policies separate and preserve parse-failure
  and cost-basis fields.
- A failed real-provider trace does not silently become a scored row when
  `--continue-on-error` is used.

## What 1.0 does not guarantee

- Correct attribution on every trace. Quality depends on the trace, the judge,
  and the prompt; the benchmark limitations apply.
- That `structure_first` beats `all_at_once` on every dataset. The released
  numbers are the numbers to cite.
- A calibrated `ABSTAIN` threshold. Treat abstention as a request for more
  evidence or human review.
- Automatic removal of secrets embedded in trace content. Redaction applies to
  provider errors and retry logs; scrub traces before sending them to a vendor.
- Hosted mode, authentication, a dashboard, a database, or multi-tenant
  isolation.
- OpenTelemetry, LangGraph, CrewAI, AutoGen, or OpenAI Agents SDK adapters.
  OpenTelemetry is tracked separately; the rest are post-1.0 backlog items.
- Async clients, concurrency controls, multi-judge ensembles, automatic prompt
  tuning, or paid-provider benchmark matrices.
- Hugging Face result publication or redistribution of the raw benchmark data.
- `binary_search` as a primary path or a benchmark claim.

## Upgrade notes from 0.x

- The top-level exports are frozen. If you imported from submodules, check
  [`docs/api_stability.md`](api_stability.md) before upgrading.
- Unpriced models now show `cost_basis=unknown` and `n/a` instead of a fabricated
  `$0.00`.
- `eval` resumes by default. Use `--overwrite` to replace a log.
- A trace that exhausts provider retries is written to `<out>.failures.jsonl`
  when `--continue-on-error` is set; rerun the same command to retry it.
- Reports never mix `lossless`, `truncated`, and legacy `unknown` pruning logs.

## Links

- [Python API](python_api.md)
- [API stability and error taxonomy](api_stability.md)
- [Benchmark reproduction and results](benchmarks.md)
- [Debug a failing agent](walkthrough.md)
- [CI recipe](ci.md)
- [Changelog](../CHANGELOG.md)
- [Post-1.0 backlog](post_1.0_backlog.md)
