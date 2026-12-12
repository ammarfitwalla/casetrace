# CaseTrace 1.0 Plan: Developer Drop-In Release

Status: active, hard scope freeze
Created: 2026-12-11
Goal: a developer can install CaseTrace, pass a trace from their own agent
system, and get a usable verdict without running a benchmark harness or
downloading a dataset.

## 1. What 1.0 means

CaseTrace 1.0 is a **stable Python library and CLI for single-trace and
batch attribution**, not a hosted product or a benchmark-only research tool.

The minimum developer experience is:

```python
from casetrace import attribute

result = attribute(my_trace)  # Trajectory, dict, or JSON/JSONL path
print(result.verdict.verdict)  # FAULT / NO_FAULT / ABSTAIN
print(result.verdict.agent, result.verdict.step)
print(result.to_dict())
```

and:

```bash
casetrace analyze path/to/trace.jsonl --provider nvidia
```

The benchmark exists to make performance claims credible, not to be required
for normal use.

## 2. Hard scope fence

### Must ship in 1.0

- P0 full Who&When v1 benchmark and aggregate results.
- Stable top-level Python API and documented deprecation policy.
- Real-provider support for `openai`, `nvidia`, `gemini`, and `anthropic`
  with clear errors, timeouts, retries, and token/cost reporting.
- Native `Trajectory`, generic mapping, and JSON/JSONL ingestion.
- One common external trace format adapter (OpenAI-style chat messages).
- CLI and Python API produce the same verdicts and run logs.
- Security review, dependency audit, secret scanning, and rotated keys.
- Wheel install test on Python 3.11, 3.12, and 3.13.
- Ubuntu and Windows CI coverage.
- `v1.0.0` published through the existing Trusted Publishing workflow.

### Should ship if it does not delay the hard stop

- OpenTelemetry GenAI span adapter.
- Optional live-provider smoke workflow gated by repository secrets.
- Batch/concurrency improvements for large trace sets.
- A small `examples/drop_in.py` that shows embedding in an application.

### Explicitly not in 1.0

- Hosted service, web UI, dashboard, or database.
- `binary_search` as a default or primary path (keep it implemented and
  documented, but do not expand benchmark scope around it).
- Hugging Face result upload or redistribution of raw Who&When rows.
- Paid-provider benchmark comparisons; P0 stays on free NVIDIA NIM.
- Framework-specific adapters beyond the agreed adapter scope (for example
  LangGraph, CrewAI, AutoGen, and OpenAI Agents SDK get follow-up tickets).
- Multi-judge ensembles, automatic prompt tuning, or prompt changes after
  seeing evaluation results.
- New benchmark datasets or a paper-reproduction claim.

## 3. Exit criteria (the hard stop)

1.0 is done only when all of these are true:

- [ ] A clean `pip install casetrace[nvidia]` works in a fresh venv and the
      minimal `attribute(...)` example succeeds with the offline stub.
- [ ] A gated real-provider smoke run succeeds with the free NVIDIA NIM judge.
- [ ] All 1.0 Must items above are complete.
- [ ] `ruff`, `mypy`, `pytest`, examples, wheel install, and offline
      eval/report smoke tests pass in CI on Ubuntu and Windows.
- [ ] The P0 benchmark has six complete paired logs, aggregate statistics,
      prompt hashes, checksums, and a reviewed limitations section.
- [ ] No exposed API key remains valid; the NVIDIA and Gemini keys used during
      development are rotated.
- [ ] `README.md`, `docs/python_api.md`, and `docs/benchmarks.md` match the
      released behavior and do not claim unmeasured results.
- [ ] The `v1.0.0` tag is published and the wheel on PyPI passes the install
      smoke test.
- [ ] A post-release backlog exists for every deferred `Should`/`Won't` item.

After `v1.0.0`, only bug fixes, security fixes, and documentation corrections
go into `1.0.x`. New features wait for `1.1`.

## 4. Workstreams

Estimates are focused engineering time, not calendar time, and exclude the
unattended benchmark runtime.

### M0: Finish P0 and ship `v0.5.0`

- [x] Complete `algo_all_at_once`, `algo_structure_first`,
      `hand_all_at_once`, `hand_structure_first`,
      `controlled_all_at_once`, and `controlled_structure_first`.
- [x] Verify all six logs are complete and paired; investigate missing rows
      and parse failures.
- [x] Run `scripts/benchmark_stats.py` with 10,000 bootstrap iterations,
      JSON/Markdown outputs, manifest, prompt hashes, and dataset revision.
- [x] Publish aggregate-only results with confidence intervals, token/latency/
      call/cost data, negative findings, and free-judge limitations.
- [x] Bump to `0.5.0`, run the release gate, merge, tag, and publish.

Gate: six complete logs, reproducible stats command, no benchmark overclaim,
`v0.5.0` on PyPI.

Estimate: 0.5-1 day after the run finishes.

### M1: Freeze the developer API

- [x] Freeze the documented top-level exports and write the deprecation policy.
- [x] Make `Attribution`, `Evaluation`, `Verdict`, and `RunLog` behavior
      explicit; additive-only changes to the run-log schema in `1.x`.
- [x] Define the error taxonomy: invalid trace, reference validation, provider
      configuration, provider response, parse exhaustion, and cost unknown.
- [x] Add type-checked convenience helpers for constructing traces in code.
- [x] Decide and document that 1.0 is sync-first; async support is a `1.x`
      follow-up unless it is explicitly pulled into the Must list.
- [x] Add API contract tests that fail if public names or result fields change.

Gate: a developer can embed `attribute()` and `evaluate()` without importing
private modules or reading the benchmark docs.

Estimate: 1-2 days.

### M2: Make trace ingestion genuinely drop-in

- [x] Keep `Trajectory`, mapping, JSON, and JSONL support.
- [x] Add and document an OpenAI-style chat-message adapter.
- [x] Define the adapter contract so users can add their own format without
      patching CaseTrace.
- [x] Add a copy-paste example that starts from a user trace, not a benchmark
      row.
- [x] Add validation errors that point at the offending field and step.
- [ ] Add an OpenTelemetry GenAI span adapter. Deferred to `1.x`; tracked in
      issue #2. The other two non-benchmark ingestion paths (native schema and
      OpenAI-style chat) are tested for 1.0.

Gate: at least two non-benchmark ingestion paths work and are tested.

Estimate: 2-3 days, with the OTel adapter as the main cut candidate.

### M3: Harden real providers

- [x] Keep the existing retry/timeout/empty-response/redaction behavior.
- [x] Verify token and cost accounting for every provider; unknown prices stay
      `unknown`, never fabricated as `$0`.
- [x] Add fake-SDK tests for rate limits, timeouts, empty responses, malformed
      JSON, and missing keys.
- [x] Add a gated live smoke workflow or documented release gate for one real
      provider; do not make normal CI depend on paid or rate-limited APIs.
- [x] Document provider-specific environment variables and failure behavior.
- [x] Keep provider errors actionable and free of secrets.

Gate: a misconfigured provider fails clearly, a transient failure retries, and
a successful call records usage and cost basis.

Estimate: 1-2 days.

### M4: Security, packaging, and release engineering

- [x] Rotate the exposed NVIDIA and Gemini keys before release (user-confirmed before tagging).
- [x] Add secret scanning to CI and verify redaction in logs/errors.
- [x] Keep dependency audit, pinned Actions, and Trusted Publishing.
- [x] Add a changelog and a release checklist.
- [x] Add Python 3.12 to the CI matrix and add Windows wheel/CLI smoke tests.
- [x] Verify version consistency between the tag, package, and docs.
- [x] Confirm the wheel contains only intended files and no local results.

Gate: a fresh install on Windows and Ubuntu runs `casetrace demo` and the
offline eval/report path without a source checkout.

Estimate: 1 day.

### M5: Documentation and final validation

- [x] Rewrite the quickstart around embedding CaseTrace in an application.
- [x] Document the stable API, adapters, providers, errors, and cost fields.
- [x] Add a CI recipe and a "debug a failing agent" walkthrough.
- [x] Publish benchmark results with honest limitations and negative findings.
- [x] Add a troubleshooting section for keys, rate limits, and parse failures.
- [x] Run the complete release gate from a clean environment.
- [x] Write release notes that state what 1.0 does and does not guarantee.

Gate: a new developer can go from install to a verdict in under ten minutes
using only the README and examples.

Estimate: 1 day.

### M6: Freeze and release `v1.0.0`

- [ ] Code freeze; only Must fixes are allowed.
- [ ] Run all checks, examples, wheel install, and the benchmark documentation
      review one final time.
- [ ] Merge the release branch, tag `v1.0.0`, and publish via Trusted Publishing.
- [ ] Install from PyPI in a fresh venv and run the smoke test.
- [ ] Close the milestone and move every deferred item to the post-1.0 backlog.

Gate: all exit criteria are checked, with no unchecked Must items.

Estimate: 0.5-1 day.

## 5. Test matrix

| Area | Gate |
| --- | --- |
| Unit tests | Existing suite plus new API/adapter/provider tests |
| Static checks | `ruff` and `mypy` clean |
| Security | Dependency audit and secret scan clean |
| Python versions | 3.11, 3.12, 3.13 |
| Operating systems | Ubuntu and Windows |
| Packaging | Wheel install and CLI smoke in a fresh venv |
| Offline behavior | `demo`, `eval`, and `report` work without network |
| Real provider | Gated NVIDIA smoke run; no normal CI dependency |
| Benchmark | Six complete paired logs; stats command reproducible |
| Docs | README/API/benchmark examples match the released behavior |

## 6. Schedule

Baseline estimate: **8-11 focused engineering days**, plus benchmark runtime.

- Full-time: about **2-3 calendar weeks**.
- Part-time/evenings: about **5-7 calendar weeks**.
- The benchmark adds roughly **6-10 hours of unattended wall-clock time**.
- Add 20-30% contingency for provider outages, review cycles, and key rotation.

Suggested sequence:

1. Week 1: finish M0, freeze M1, start M2.
2. Week 2: finish M2/M3, complete M4.
3. Week 3: M5, M6, release, post-release audit.

## 7. Stop rules

- A new feature request goes to the post-1.0 backlog; it does not enter this
  plan.
- If time slips, cut `Should` items first. Never cut a `Must` gate.
- If the free NVIDIA provider becomes unavailable, do not fabricate results.
  Publish the failure/limitation and re-scope the benchmark gate explicitly.
- Do not tune prompts on the evaluation split after seeing benchmark results.
- Do not ship a `1.0` tag with a failing Must criterion, an unrotated exposed
  key, or a benchmark claim that the logs do not support.

## 8. Post-1.0 backlog

These are intentionally out of scope and should get tickets rather than
expanding this plan:

- Framework-specific adapters (LangGraph, CrewAI, AutoGen, OpenAI Agents SDK).
- Async client and concurrency controls.
- OpenTelemetry collector integration beyond a file adapter.
- Hugging Face results publication and licensing review.
- Paid-provider benchmark matrix.
- `binary_search` benchmark expansion.
- Hosted service, dashboard, or team collaboration features.
