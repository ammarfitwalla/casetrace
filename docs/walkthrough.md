# Debug a failing agent

This walkthrough uses the bundled faulted sample, so it runs offline. The same
commands work on a real trace; replace the path and add a provider.

## 1. See the execution graph

```bash
casetrace graph src/casetrace/data/sample_fault_trace.jsonl
```

The graph surfaces handoffs, tool calls, references, status, and token weight:

```text
CaseTrace graph - sample-fault-001 (8 steps, 10 edges)
+----------------------------------------------------------------------+
| step | agent         | kind                 | refs | status | tokens |
|------+---------------+----------------------+------+--------+--------|
|    0 | planner       | plan                 | -    | ok     |     31 |
|    1 | tool_executor | tool_call:http_get   | -    | ok     |     16 |
|    2 | tool_executor | tool_result:http_get | 1    | ok     |     25 |
|    3 | tool_executor | tool_call:http_get   | -    | ok     |     29 |
|    4 | tool_executor | tool_result:http_get | 3    | ok     |    260 |
|    5 | tool_executor | decision             | 2    | ERROR  |     27 |
|    6 | verifier      | verify               | 5    | ok     |     35 |
|    7 | synthesizer   | synthesis            | 6    | ok     |      9 |
+----------------------------------------------------------------------+
```

Step 5 is already marked `ERROR`. The useful question is not "which step failed?"
but "which step *caused* the failure?" The verifier at step 6 is downstream and
healthy; the error originates in the tool executor's decision at step 5.

## 2. Attribute the root cause

```bash
casetrace analyze src/casetrace/data/sample_fault_trace.jsonl \
  --mode structure_first --provider stub --json
```

The verdict:

```json
{
  "verdict": "FAULT",
  "agent": "tool_executor",
  "step": 5,
  "error_mode": "invalid_tool_argument",
  "evidence": "stub: first error-flagged step is 5 (tool_executor)",
  "confidence": 0.5
}
```

`structure_first` builds the graph first, then asks the judge to choose an agent
and step from that structure. It is the default because it is deterministic and
auditable. `all_at_once` sends the whole trace without the graph; use it for
comparison, not as the default.

## 3. Read the verdict correctly

- `FAULT` means the run failed and CaseTrace selected a causal step.
- `NO_FAULT` means the run is healthy; do not invent a culprit.
- `ABSTAIN` means the evidence is insufficient. Treat it as a request for a
  better model, a larger context, or a human review, not as a clean run.
- `error_mode` describes the failure class (`invalid_tool_argument`,
  `arithmetic_error`, and so on). It is a label, not proof; inspect the step.
- `evidence` is the judge's short justification. For a real provider it should
  cite the step or reference it used.

The `tokens` block reports original and pruned token counts. Context is lossless
by default, so `saved` is `0` unless you explicitly pass `--max-chars`.

## 4. Check the step and its references

```bash
casetrace graph src/casetrace/data/sample_fault_trace.jsonl --json
```

Look at the selected step's `references` and the upstream tool result. In this
sample, step 5 references step 2, and the bad decision is in the executor, not in
the verifier. If a reference is missing or points at the wrong row, fix the trace
producer before blaming the model. `--strict-references` turns reference issues
into an error instead of a diagnostic.

## 5. Fix and re-check

After changing the agent, rerun the same command. For a healthy run the verdict
should be `NO_FAULT`:

```bash
casetrace demo --trace clean --json
```

For a real workflow, keep the run log and compare before/after:

```bash
casetrace analyze trace.jsonl --out results/before.jsonl
# deploy the fix
casetrace analyze trace.jsonl --out results/before.jsonl
casetrace report --input results/before.jsonl
```

`eval` resumes by default, so interrupted batches continue where they stopped.
Use `--overwrite` only when you intend to replace the log.

## 6. Move from demo to a real judge

The `stub` provider is deterministic and offline; it is for wiring and tests, not
for attribution quality. For a real diagnosis, install a provider extra and pass
a model:

```bash
python -m pip install "casetrace[nvidia]"
export NVIDIA_API_KEY="..."
casetrace analyze trace.jsonl \
  --provider nvidia --model nvidia/nemotron-3.5-super-vl-120b-a12b
```

Real providers can be rate-limited. `eval --continue-on-error` records failed
traces in `<out>.failures.jsonl`; rerun the same command to retry only those
traces. See the [troubleshooting section](../README.md#troubleshooting) for the
retry controls.

## What this does not prove

A single verdict is a debugging aid, not a benchmark result. Do not tune prompts
on an evaluation split after seeing its scores. For aggregate quality, use the
[benchmark runbook](benchmarks.md) and report paired results with limitations and
negative findings.
