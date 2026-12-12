# API stability and versioning

CaseTrace follows semantic versioning for the documented Python surface.

- `1.0.x` releases contain bug, security, and documentation fixes.
- `1.x` minor releases may add names, optional fields, and adapters.
- Removing or renaming a documented name requires a major release.

The exact frozen export set is `casetrace.__all__`; `tests/test_api_contract.py`
fails if it changes. Submodules such as `casetrace.graph`,
`casetrace.providers`, and `casetrace.report` are available for advanced use,
but the top-level names documented in [`python_api.md`](python_api.md) are the
stable contract.

## Deprecation policy

A documented name or behavior is deprecated before removal:

1. The release notes mark it as deprecated and name the replacement.
2. The deprecated path emits a `DeprecationWarning` where practical and keeps
   working for at least one minor release.
3. Removal happens only in the next major release.

Additive fields are not deprecations. A new optional field with a default is a
normal `1.x` change.

## Run-log compatibility

Run logs are JSONL objects validated by `RunLog`. In `1.x`:

- fields are added, never removed or renamed;
- new fields have defaults so older logs still load;
- unknown fields are ignored by `RunLog`, reports, and statistics;
- the meaning of existing fields does not change.

Consumers should ignore unknown fields instead of rejecting the record. A
future schema-version marker, if added, will follow the same additive rule.

## Error taxonomy

| Exception | Base | Raised when |
| --- | --- | --- |
| `AdapterError` | `ValueError` | A trace or dataset file cannot be read, decoded, or validated. |
| `ReferenceValidationError` | `ValueError` | `strict_references=True` and a selected trace has a dangling, self, or forward reference. |
| `ProviderError` | `RuntimeError` | A provider is unknown, a key or optional SDK is missing, or a non-retryable provider request fails. |
| `RetryExhaustedError` | `ProviderError` | A retryable provider response (timeout, rate limit, empty content, and similar) outlasted the configured attempts. |
| `AttributionError` | `RuntimeError` | A judge response still cannot be parsed after corrective retries when fallback is disabled. |
| `ValueError` | `ValueError` | A config name is unsupported, the dataset is empty or misconfigured, `limit` is not positive, or a report has no logs. |
| `TypeError` | `TypeError` | A source is not a supported Python type, or a dataset sequence contains a non-`Trajectory`. |

Parse exhaustion is not an exception in the default path. The judge returns
`ABSTAIN`, the run log records `parse_failures`, and the report counts it. Batch
runs can pass `continue_on_error=True` to skip a trace whose provider retries
are exhausted; the failure is written to `<out>.failures.jsonl` and the trace is
retried on the next resumed run.

An unavailable price is not an exception. `systems_cost.cost_basis` is
`"unknown"`, and reports render `n/a` instead of a fabricated `$0.00`.

## Sync-first

1.0 is synchronous. `attribute`, `evaluate`, and provider `complete` calls block.
Async clients and concurrency controls are a `1.x` follow-up and are not part of
the 1.0 contract. Callers that need concurrency can run separate processes or
threads around the synchronous API, subject to provider rate limits.

## Building traces in code

The schema classes are stable, and `TraceBuilder` removes manual index
bookkeeping:

```python
from casetrace import TraceBuilder, attribute

trace = (
    TraceBuilder(id="run-123", dataset="my_agent")
    .add("planner", kind="plan", content="Fetch the price, then verify it.")
    .add(
        "tool_executor",
        kind="tool_call",
        tool_name="http_get",
        tool_input={"url": "https://api.example.com/price"},
    )
    .add(
        "tool_executor",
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

result = attribute(trace)
```

`TraceBuilder.add` assigns indices in insertion order. Pass `metadata=` to the
builder or to `build` inputs when you want to attach scoring ground truth; the
real judge never receives `metadata.ground_truth`.

Custom formats do not need a patch or registration. An adapter is any callable
that returns a validated `Trajectory`; the `TraceAdapter` protocol documents
that shape. Normalize your log, then pass the result to `attribute` or
`evaluate`. The bundled OpenAI-style adapter is
`parse_openai_messages` / `load_openai_messages`.
