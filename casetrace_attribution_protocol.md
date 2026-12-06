# CaseTrace — Multi-Agent Failure Attribution Protocol (Day-0 Freeze)

* **Status:** Draft — commit hash to git before running Phase 1 or inspecting evaluation scores.
* **Project:** **CaseTrace** (`casetrace`), an open-source Python CLI and library for multi-agent root-cause attribution (identifying **which agent**, **which step**, and **what error mode** initiated a failure).
* **Framing:** Evaluation-quality systems engineering and open-source developer tool—**not** a research novelty claim.

---

## 1. Core Hypothesis

Standard LLM prompting baselines on multi-agent execution logs trade off accuracy, latency, and token cost sharply as trajectories grow:
* `all-at-once` judging performs well on short traces, but step-level localization degrades on long traces as context fills with propagated errors and unreferenced tool outputs.
* `step-by-step` judging scales poorly in API cost and latency on long runs (such as Magentic-One trajectories averaging 50+ steps).
* `binary-search` reduces call count on long logs, but can mislocalize when an early mistake only triggers a visible failure much later downstream.

Extracting a deterministic **agent handoff and tool-call dependency graph** first—pruning unreferenced noise while preserving causal edges before calling a structured LLM judge—should improve exact step localization (or match flat judging at substantially lower token cost on long traces) and support calibrated abstention when confidence is low or no fault occurred.

---

## 2. Frozen Day-0 Gates

Adjust numeric thresholds **only** before the initial freeze commit. Once frozen, evaluate without moving goalposts.

| Gate | Target Suite | Pass Criteria | Anti-Gaming Rule |
|---|---|---|---|
| **G1: Baseline Reproduction** | **Who&When** (`Kevin355/Who_and_When`) + frozen **Who&When Pro** (`Leoxx/whowhen_pro`) text multi-agent slice | Reproduced `all-at-once`, `binary-search`, and `step-by-step` (on short traces) land close to published accuracy ranges on Agent and Step localization | Freeze dataset commit SHAs, trace IDs, and prompts on Day 0; document v1 label uncertainty without dropping noisy traces |
| **G2: Structure vs. Baselines** | **Who&When Pro** held-out text multi-agent slice (primary) + **Who&When** v1 (secondary) | Structure-first attribution beats the strongest simple baseline on **exact step accuracy**, OR matches accuracy within 2 percentage points while cutting **judge input tokens by at least 30%** on long traces (12K+ tokens) | Never tune prompts on the frozen held-out slice; report v1 and Pro side by side |
| **G3: Controlled Ground Truth & False Alarms** | Self-contained controlled suite (known single-step injected faults + 25% untouched clean trajectories) | Agent accuracy at least 75%, exact step accuracy at least 60% (within-1 step at least 75%), and **clean-run false-alarm rate under 15%** | Uniform fault distribution across agent roles so a constant-agent guess fails |
| **G4: Honest Reporting** | All phases and ablations | Every negative result, failure mode, p50/p95 latency, token count, and dollar cost per trace is logged and published | Zero dropped runs, zero cherry-picked subsets |

---

## 3. Benchmark Datasets & Day-0 Freeze

### A. Who&When v1 (`Kevin355/Who_and_When`, ICML 2025)
* **Composition:** 184 annotated multi-agent failure logs across 127 systems (`Algorithm-Generated` / CaptainAgent: 126 shorter traces; `Hand-Crafted` / Magentic-One: 58 longer traces).
* **Known Caveat:** Manual annotations in v1 carry documented label uncertainty on ambiguous error chains. Use v1 for baseline reproduction and literature comparison, never as the sole tuning target.
* **Cost Cap Policy:** Run `all-at-once` and `binary-search` across both subsets; run `step-by-step` on the shorter CaptainAgent subset (or a frozen stratified slice) to cap sequential API spend.

### B. Who&When Pro (`Leoxx/whowhen_pro`, 2026)
* **Composition:** 12,326 failure trajectories across 26 source benchmarks, 15 agent frameworks, 18 error modes, and 3 modalities (text, image, video), built via warm-start single-failure injection for cleaner ground-truth labels.
* **Evaluation Axes:** `Agent` (multi-agent only), `Step`, `Error Mode` (Macro-F1), and `All` (joint exact match).
* **Reproducibility Note:** Because `Leoxx/whowhen_pro` is actively updated on Hugging Face, record the exact Hugging Face commit SHA at download time in the freeze block below.
* **Frozen Stratified Slice:** 40 text multi-agent traces strictly held out for final evaluation:
  * **Short bucket (under 3K tokens):** 20 traces
  * **Long bucket (12K+ tokens):** 20 traces

### C. Controlled Mixed Suite (Clean + Fault-Injected)
Both **Who&When** and **Who&When Pro** contain 100% failed runs (0% clean trajectories), so neither can measure false-alarm rates on healthy runs. Build a deterministic 40-trace local multi-agent suite:
* **30 faulted traces:** Clean runs replayed up to step $t$ with one known injected failure distributed uniformly across roles (planner/router, tool executor, verifier/synthesizer).
* **10 clean control traces (25%):** Untouched successful runs where the ground-truth verdict is `NO_FAULT`.

```yaml
# Populate commit SHAs and trace IDs, then commit before Phase 1
seed: 42
judge_backbone: ""             # Lock primary judge model ID here
whowhen_v1:
  dataset: Kevin355/Who_and_When
  hf_revision: ""              # Pin exact Hugging Face commit SHA
  step_by_step_slice_ids: []   # Frozen slice for sequential baseline
whowhen_pro:
  dataset: Leoxx/whowhen_pro
  hf_revision: ""              # Pin exact Hugging Face commit SHA
  subset: text_multi_agent
  dev_slice_ids: []            # Small dev split (e.g., 15 traces)
  heldout_short_ids: []        # 20 frozen IDs (under 3K tokens)
  heldout_long_ids: []         # 20 frozen IDs (12K+ tokens)
```

---

## 4. Ablation Configurations

Evaluate all configurations with the same judge model backbone and identical output schema:

1. **`all_at_once`:** Full raw trajectory passed to the judge in a single call.
2. **`binary_search`:** Divide-and-conquer search over trajectory halves to localize the decisive failure step.
3. **`step_by_step`:** Sequential step inspection (run on the short subset / frozen slice for cost control).
4. **`structure_first`:** Deterministic extraction of agent handoffs, active decision steps, and tool-output dependencies, pruning unreferenced noise before calling the structured judge.
5. **`structure_first_abstain`:** Adds explicit `NO_FAULT` / `ABSTAIN` verdicts and calibrated confidence thresholds (plus an optional split-conformal wrapper ablation reporting empirical coverage vs. average prediction-set size).

---

## 5. Required JSONL Logging Schema

Every evaluated trajectory appends one JSON line so all summary tables are generated deterministically from committed logs.

```json
{
  "run_id": "string",
  "dataset": "whowhen_v1_algo | whowhen_v1_handcrafted | whowhen_pro_heldout | controlled_mixed",
  "config": "all_at_once | binary_search | step_by_step | structure_first | structure_first_abstain",
  "model": "string",
  "trace_steps": 0,
  "trace_tokens": 0,
  "token_bucket": "short_lt_3k | medium_3k_12k | long_gte_12k",
  "ground_truth": {
    "is_clean": false,
    "agent": "string | null",
    "step": 0,
    "error_mode": "string | null"
  },
  "prediction": {
    "verdict": "FAULT | NO_FAULT | ABSTAIN",
    "agent": "string | null",
    "step": 0,
    "error_mode": "string | null",
    "confidence": 0.0,
    "evidence": "string"
  },
  "metrics": {
    "agent_match": false,
    "exact_step_match": false,
    "within_1_step_match": false,
    "error_mode_match": null,
    "joint_all_match": null,
    "false_alarm": false,
    "abstained": false
  },
  "systems_cost": {
    "llm_calls": 0,
    "judge_input_tokens": 0,
    "judge_output_tokens": 0,
    "cost_usd": 0.0,
    "latency_ms": 0
  }
}
```

---

## 6. Reporting Integrity & Prior-Art Guardrails

* **Negative results stay in:** If structure-first pruning hurts short traces, fails to beat `all_at_once` on a subset, or abstention lowers recall significantly, document the exact numbers and failure cases in `README.md`.
* **No novelty claims:** Frame **CaseTrace** as an open-source applied engineering and evaluation toolkit—never "first" or "novel." Credit relevant prior work directly (*Who&When*, *Who&When Pro*, *FALAT*, *FAMAS*, *TraceElephant*, *Aegis*, *AgenTracer*, *AgentDebugX*, and conformal agent error attribution).
* **Measurement-only resume rule:** Write resume bullets strictly after Phase 4 finishes, using only figures backed by committed JSONL logs.