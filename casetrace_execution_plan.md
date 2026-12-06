# CaseTrace — Open-Source Execution Plan

This checklist executes `PROTOCOL.md` from Day-0 protocol freeze through benchmarking, ablations, and a public open-source release (`pip install casetrace`).

## Repository Layout

```text
casetrace/
├── LICENSE                         # Apache-2.0
├── README.md                       # Quickstart, CLI usage, measured tables, failure modes
├── PROTOCOL.md                     # Frozen Day-0 contract (do not edit after Phase 0)
├── EXECUTION_PLAN.md               # This execution checklist
├── pyproject.toml                  # Package metadata + `casetrace` CLI entry point
├── .github/
│   └── workflows/
│       └── ci.yml                  # Pytest unit tests, ruff lint, schema validation
├── src/
│   └── casetrace/
│       ├── __init__.py
│       ├── cli.py                  # `casetrace analyze`, `casetrace eval`, `casetrace report`
│       ├── schemas.py              # Pydantic models for trajectories, verdicts, and JSONL logs
│       ├── adapters/               # Loaders for Who&When v1, Who&When Pro, JSONL, LangGraph/OTel
│       ├── baselines.py            # all_at_once, binary_search, and step_by_step judges
│       ├── graph.py                # Deterministic handoff + tool-dependency graph builder & pruner
│       ├── attributor.py           # Structure-first structured judge + abstention/conformal layer
│       ├── controlled_suite.py     # Lightweight multi-agent fault injector + clean run generator
│       └── metrics.py              # Agent, exact/within-1 step, Macro-F1, false-alarm, cost/latency
├── examples/
│   ├── sample_fault_trace.jsonl    # Ready-to-run demo trace for new users
│   └── sample_clean_trace.jsonl    # Ready-to-run healthy trace demonstrating NO_FAULT
├── scripts/
│   ├── freeze_splits.py            # Deterministic sampler (seed=42) + HF revision capture
│   └── build_tables.py             # Generates Markdown results tables directly from JSONL logs
├── tests/
│   ├── test_graph.py               # Deterministic dependency extraction & pruning tests
│   ├── test_adapters.py            # Trace parser tests across benchmark and user formats
│   └── test_metrics.py             # Metric calculation & false-alarm edge-case tests
└── results/
    ├── baselines_v1.jsonl
    ├── baselines_pro.jsonl
    ├── ablations_all.jsonl
    └── summary_tables.md
```

## Public CLI Ergonomics (Open-Source UX)

Keep the user-facing interface small so any engineer can run **CaseTrace** on their own trace file in under a minute:

```bash
# Inspect a single failed or healthy multi-agent trace
casetrace analyze examples/sample_fault_trace.jsonl --mode structure_first --model gemini/gemini-2.5-flash

# Print the pruned handoff & tool-dependency graph without making an LLM call
casetrace graph examples/sample_fault_trace.jsonl

# Reproduce benchmark evaluations (resumable JSONL output)
casetrace eval --dataset whowhen_pro --splits PROTOCOL.md --config structure_first --out results/ablations_all.jsonl

# Regenerate all Markdown summary tables from logged JSONL runs
casetrace report --input results/ --out results/summary_tables.md
```

---

## Phase-by-Phase Checklist

### Phase 0 — Freeze Protocol & Repo Scaffold
* **Goal:** Lock all metrics, benchmark revisions, trace IDs, and pass/fail gates before running any judge calls.
* **Tasks:**
  * [ ] Initialize `casetrace` repo with Apache-2.0 `LICENSE`, `pyproject.toml`, and GitHub Actions CI (`ruff` + `pytest`).
  * [ ] Review and finalize numeric thresholds in `PROTOCOL.md` (G1–G4) and lock `judge_backbone`.
  * [ ] Download `Kevin355/Who_and_When` and the text multi-agent subset of `Leoxx/whowhen_pro`, recording both Hugging Face commit SHAs.
  * [ ] Run `scripts/freeze_splits.py --seed 42` to lock the v1 `step_by_step` slice and the 40 stratified **Who&When Pro** held-out IDs (20 under 3K tokens, 20 at 12K+ tokens).
  * [ ] Paste the commit SHAs and frozen IDs into `PROTOCOL.md` and commit with `chore: freeze Day-0 CaseTrace protocol`.
* **Done when:** Freeze commit hash exists in git before the first evaluation call runs.

### Phase 1 — Reproduce Baselines (G1)
* **Goal:** Establish measured baseline numbers, token counts, and API costs on both public benchmarks.
* **Tasks:**
  * [ ] Build trace adapters normalizing `Kevin355/Who_and_When`, `Leoxx/whowhen_pro`, and generic JSONL traces into one internal `Trajectory` Pydantic model.
  * [ ] Implement resumable `all_at_once`, `binary_search`, and `step_by_step` judges (routing models through LiteLLM or clean provider wrappers) with strict JSONL cost and latency logging.
  * [ ] Run `all_at_once` and `binary_search` on **Who&When** v1 (`Algorithm-Generated` and `Hand-Crafted`), plus `step_by_step` on the frozen short slice.
  * [ ] Run `all_at_once` and `binary_search` on the 40 frozen **Who&When Pro** traces (short vs. long buckets).
  * [ ] Verify reproduced scores against published margins and note observed v1 label-noise cases.
* **Done when:** G1 verified, `results/baselines_v1.jsonl` and `results/baselines_pro.jsonl` committed, and held-out Pro traces untouched until Phase 4.

### Phase 2 — Structure-First Attribution Engine
* **Goal:** Build the deterministic dependency extractor, context pruner, and structured judge—plus the offline `casetrace graph` command.
* **Tasks:**
  * [ ] Implement `graph.py` to extract from any normalized `Trajectory`:
    * Agent-to-agent handoffs,
    * Active decision steps (tool calls, code execution, retrieval) vs. passive relay steps, and
    * Tool-output and artifact references connecting downstream steps to upstream producers.
  * [ ] Implement token-budgeted context pruning that compresses verbose unreferenced tool payloads while preserving exact step indices, causal edges, and final output divergence.
  * [ ] Implement `attributor.py` emitting strict Pydantic output: `(verdict, agent, step, error_mode, evidence, confidence)`.
  * [ ] Write unit tests verifying deterministic graph output, token reduction, and schema-valid judge parsing.
* **Done when:** `casetrace analyze` and `casetrace graph` run cleanly on dev traces and sample examples with logged token savings.

### Phase 3 — Controlled Fault-Injected & Clean Suite (G3 Prep)
* **Goal:** Build a zero-ambiguity ground-truth dataset that includes healthy trajectories so false alarms and abstention are actually tested.
* **Tasks:**
  * [ ] Implement a lightweight 3-agent local workflow (Planner, Tool Executor, Verifier) over deterministic tasks.
  * [ ] Record 10 verified clean trajectories where every step succeeds (`NO_FAULT` control set).
  * [ ] Generate 30 faulted trajectories (10 per agent role) by replaying clean prefixes to step $t$ and injecting one deterministic fault (bad plan/routing, invalid tool arg/query, broken verification/synthesis).
  * [ ] Export all 40 trajectories in CaseTrace's standard JSONL schema so external users can inspect and run them out of the box.
* **Done when:** 40 deterministic trajectories (30 uniformly distributed faults + 10 clean runs) are committed and validated by schema tests.

### Phase 4 — Evaluate & Ablate (G2, G3, G4)
* **Goal:** Run head-to-head ablations across accuracy, false-alarm rate, token cost, and latency—keeping every negative result.
* **Tasks:**
  * [ ] Evaluate `all_at_once`, `binary_search`, `structure_first`, and `structure_first_abstain` on:
    * **Who&When Pro** frozen 40-trace held-out slice (split by short under 3K vs. long 12K+ tokens),
    * **Who&When** v1 (`Algorithm-Generated` vs. `Hand-Crafted`), and
    * Controlled 40-trace mixed suite (faulted + 25% clean).
  * [ ] Calibrate the abstention confidence threshold strictly on the dev split—never on the held-out slice.
  * [ ] Run optional split-conformal prediction ablation on judge confidence scores (empirical coverage vs. average prediction-set size).
  * [ ] Run `casetrace report` to generate final accuracy, false-alarm, p50/p95 latency, token reduction, and dollar-cost tables.
  * [ ] Audit and categorize the top failure modes where `structure_first` misses exact step localization.
* **Done when:** G2, G3, and G4 are scored and committed in `results/ablations_all.jsonl` and `results/summary_tables.md`.

### Phase 5 — Open-Source Release & Write-Up
* **Goal:** Ship a clean, installable open-source tool on GitHub and PyPI that engineers and hiring managers can run in under two minutes.
* **Tasks:**
  * [ ] Add generic trace adapters for common real-world formats (OpenTelemetry / LangGraph / raw JSONL conversation logs) so users aren't restricted to benchmark formats.
  * [ ] Verify `pip install -e .` and `casetrace analyze examples/sample_fault_trace.jsonl` work cleanly from a fresh virtual environment.
  * [ ] Write `README.md` with:
    * 30-second quickstart + CLI output example,
    * Architecture of the deterministic handoff/dependency pruner + structured judge,
    * Side-by-side results tables (short vs. long traces, v1 vs. Pro, clean false-alarm rate, tokens & cost per trace),
    * Dedicated **Negative Results & Failure Modes** section (G4), and
    * Prior-art references (*Who&When*, *Who&When Pro*, *FALAT*, *AgentDebugX*, conformal attribution).
  * [ ] Publish `v0.1.0` tag on GitHub and push `casetrace` to PyPI (verified available on PyPI).
  * [ ] Draft resume bullets strictly from final measured tables.
* **Done when:** Fresh install from PyPI or GitHub passes tests, runs the included examples, and reproduces every table in `README.md` from committed JSONL logs.

---

## Resume Bullet Template (Fill Only After Phase 4)

> *Built and open-sourced **CaseTrace** (`pip install casetrace`), a multi-agent root-cause attribution CLI and Python library benchmarked on `Who&When` and `Who&When Pro`; dependency-graph context pruning improved exact step localization by **[+X]** percentage points on long traces (12K+ tokens) while cutting judge input tokens by **[T]%**.*
>
> *Engineered calibrated abstention and a controlled fault-injection + clean-run evaluation suite (**[M]** traces), achieving **[A]%** agent-level accuracy, **[S]%** exact step accuracy, and a **[F]%** false-alarm rate on healthy runs with full p50/p95 latency and cost telemetry.*