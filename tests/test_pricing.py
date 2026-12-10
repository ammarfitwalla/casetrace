from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from casetrace.attributor import AttributionResult
from casetrace.graph import build_graph
from casetrace.pricing import estimate_cost_usd, price_for
from casetrace.runlog import build_run_log
from casetrace.schemas import (
    ConfigName,
    Step,
    Trajectory,
    Verdict,
    VerdictType,
)


def _trajectory() -> Trajectory:
    return Trajectory(
        id="priced-trace",
        dataset="demo",
        steps=[Step(index=0, agent="planner"), Step(index=1, agent="executor")],
        metadata={
            "ground_truth": {
                "agent": "planner",
                "step": 0,
                "error_mode": "bad_plan",
            }
        },
    )


def _result(trajectory: Trajectory) -> AttributionResult:
    return AttributionResult(
        verdict=Verdict(
            verdict=VerdictType.FAULT,
            agent="planner",
            step=0,
            error_mode="bad_plan",
            confidence=0.9,
        ),
        graph=build_graph(trajectory),
        context="",
        original_tokens=0,
        pruned_tokens=0,
        llm_calls=1,
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )


def test_price_lookup_uses_longest_model_prefix() -> None:
    price = price_for("gpt-4o-mini-2026-01-01")

    assert price is not None
    assert price.input_per_mtok == 0.15
    assert price.output_per_mtok == 0.60


def test_estimate_cost_for_gpt_4o() -> None:
    cost = estimate_cost_usd("gpt-4o", 1_000_000, 1_000_000)

    assert cost.usd == pytest.approx(12.50)
    assert cost.basis == "list_price"


def test_nvidia_model_is_free_tier() -> None:
    cost = estimate_cost_usd(
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        1_000_000,
        1_000_000,
    )

    assert cost.usd == 0.0
    assert cost.basis == "free_tier"


def test_unknown_model_is_explicitly_unknown() -> None:
    cost = estimate_cost_usd("not-a-known-model", 1_000_000, 1_000_000)

    assert cost.usd == 0.0
    assert cost.basis == "unknown"


def test_stub_is_not_applicable() -> None:
    cost = estimate_cost_usd("stub", 1_000_000, 1_000_000)

    assert cost.usd == 0.0
    assert cost.basis == "not_applicable"


def test_pricing_file_overrides_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "custom-model": {
                    "input_per_mtok": 1.0,
                    "output_per_mtok": 2.0,
                    "basis": "configured",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CASETRACE_PRICING_FILE", str(path))

    cost = estimate_cost_usd("custom-model", 1_000_000, 2_000_000)

    assert cost.usd == pytest.approx(5.0)
    assert cost.basis == "configured"


def test_run_log_records_trace_id_cost_and_parse_failures() -> None:
    trajectory = _trajectory()
    result = replace(_result(trajectory), parse_failures=2)

    run_log = build_run_log(
        trajectory,
        ConfigName.ALL_AT_ONCE,
        result,
        model="gpt-4o",
    )

    assert run_log.trace_id == "priced-trace"
    assert run_log.systems_cost.cost_usd == pytest.approx(12.50)
    assert run_log.systems_cost.cost_basis == "list_price"
    assert run_log.systems_cost.parse_failures == 2
