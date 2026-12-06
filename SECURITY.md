# Security Policy

CaseTrace analyzes execution traces that may contain sensitive data. Please
treat trace files as untrusted input.

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub's **Security** tab for `ammarfitwalla/casetrace` (Security
advisories) or by contacting the maintainer directly.

Include:

- the affected version,
- a minimal reproduction,
- the impact (for example, data exfiltration through a provider call or a
  parser crash),
- and any suggested fix.

## Scope and expectations

- Model providers are optional extras. When enabled, the pruned trace context
  is sent to the configured provider; do not run real providers on data you do
  not intend to share with that vendor.
- The `stub` provider is fully offline and makes no network calls.
- Trace parsing is best-effort and validates input with Pydantic; malformed
  input should raise a clear error rather than crash the process.
- Secret redaction is **not** implemented in v0.3.0. Scrub secrets from traces
  before analysis. The Python API sends the same pruned or full context as the
  CLI when a real provider is selected.

## Supported versions

Only the latest released minor version receives security fixes.
