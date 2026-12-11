from casetrace import StepKind, StepStatus, TraceBuilder, attribute


def test_trace_builder_assigns_indices_and_builds_valid_trace() -> None:
    trace = (
        TraceBuilder(id="builder-1", dataset="my_agent")
        .add("planner", kind=StepKind.PLAN, content="Plan the work.")
        .add(
            "executor",
            kind="tool_call",
            tool_name="lookup",
            tool_input={"item": "widget"},
        )
        .add(
            "executor",
            kind="tool_result",
            tool_name="lookup",
            tool_output='{"price": 10}',
            references=[1],
        )
        .add(
            "verifier",
            kind="verify",
            content="Reported the wrong total.",
            references=[0, 2],
            status="error",
            error_type="arithmetic_error",
        )
        .build(final_output="The total is 12.")
    )

    assert trace.id == "builder-1"
    assert trace.dataset == "my_agent"
    assert [step.index for step in trace.steps] == [0, 1, 2, 3]
    assert trace.steps[1].kind is StepKind.TOOL_CALL
    assert trace.steps[1].tool_input == {"item": "widget"}
    assert trace.steps[2].references == [1]
    assert trace.steps[3].status is StepStatus.ERROR
    assert trace.steps[3].error_type == "arithmetic_error"
    assert trace.final_output == "The total is 12."


def test_trace_builder_output_runs_through_public_api() -> None:
    trace = (
        TraceBuilder(id="builder-2", dataset="my_agent")
        .add("planner", kind="plan", content="Plan.")
        .add(
            "verifier",
            kind="verify",
            content="Verified a wrong total.",
            status="error",
            error_type="arithmetic_error",
        )
        .build()
    )

    result = attribute(trace)

    assert result.verdict.verdict.value == "FAULT"
    assert result.verdict.agent == "verifier"
    assert result.verdict.step == 1
