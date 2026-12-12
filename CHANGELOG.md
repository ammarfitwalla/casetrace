# Changelog

All notable changes to CaseTrace are documented here.

The project follows Semantic Versioning for the documented top-level Python API.
Until `v1.0.0`, minor releases may still include breaking API changes.

## v1.0.0 - 2026-12-12

### Added
- 1.0 developer drop-in release: frozen top-level Python API, API stability/deprecation contract, and explicit error taxonomy.
- Full P0 free-NVIDIA Who&When v1 aggregate results published with paired bootstrap confidence intervals, prompt hashes, run-log checksums, and limitations.

### Changed
- Promoted the 0.5.0 developer surface and benchmark evidence to the 1.0 release line.
- The P0 comparison remains negative/inconclusive: `structure_first` shows a small, non-significant agent-accuracy point-estimate advantage on Who&When v1, while exact-step/joint accuracy is flat and controlled false alarms are 0% for both configs.

### Security
- Exposed NVIDIA and Gemini development keys were rotated before the 1.0 release (user-confirmed).

## v0.5.0 - 2026-12-12

### Added
- Full P0 free-NVIDIA Who&When v1 comparison on the complete Algorithm-Generated and Hand-Crafted splits, plus the controlled mixed suite.
- Paired bootstrap statistics (10,000 resamples), prompt hashes, run-log checksums, and per-dataset aggregate results in `docs/benchmarks.md`.
- `--continue-on-error` for `casetrace eval` and `evaluate(...)`, with per-trace failure sidecars (`<out>.failures.jsonl`) so transient provider failures do not abort a run.
- `RetryExhaustedError` for retryable provider failures that outlast the configured attempts.
- `TraceBuilder` for index-free in-code trace construction.
- OpenAI-style chat adapters: `parse_openai_messages(...)`, `load_openai_messages(...)`, and automatic `messages`-wrapper detection in `parse_trajectory(...)` / `attribute(...)`.
- `TraceAdapter` protocol documenting the custom-adapter contract.
- API stability/deprecation contract (`docs/api_stability.md`) and exact contract tests.
- Offline secret-pattern scan and wheel-content check scripts for CI/release gates.
- Manual real-provider release-gate documentation.

### Changed
- The P0 comparison is reported as a negative/inconclusive result: `structure_first` has a small, non-significant agent-accuracy advantage on both Who&When v1 splits, while exact-step/joint accuracy is flat and the controlled suite slightly favors `all_at_once` within noise.
- CI now runs on Ubuntu and Windows across Python 3.11, 3.12, and 3.13.
- Validation errors include field and record locations.
- Provider/security docs reflect redaction and release-gate behavior.

### Security
- Exposed development NVIDIA/Gemini credentials must be rotated before release.

## v0.4.0 - 2026-12-06

### Added
- Benchmark adapters for Who&When v1 and Who&When Pro.
- `all_at_once`, `binary_search`, and `step_by_step` baseline judges.
- Paired bootstrap benchmark statistics and benchmark runbook.
- NVIDIA NIM provider and hardened provider retry/redaction behavior.

## v0.3.0

### Added
- Documented top-level Python API (`attribute`, `evaluate`, `build_report`).

## v0.2.0

### Added
- Controlled mixed fault/clean suite.
- Eval/report pipeline and JSONL run logs.

## v0.1.0

### Added
- Initial CaseTrace MVP: deterministic structure-first attribution and CLI.
