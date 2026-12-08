from casetrace.graph import (
    build_graph,
    count_tokens,
    estimate_tokens,
    prune_trajectory,
    render_context,
    validate_references,
)
from casetrace.schemas import Trajectory


def _trace() -> Trajectory:
    return Trajectory.model_validate(
        {
            "id": "graph",
            "steps": [
                {"index": 0, "agent": "planner", "kind": "plan", "content": "plan"},
                {
                    "index": 1,
                    "agent": "tool_executor",
                    "kind": "tool_call",
                    "tool_name": "fetch",
                    "content": "call",
                },
                {
                    "index": 2,
                    "agent": "tool_executor",
                    "kind": "tool_result",
                    "tool_name": "fetch",
                    "tool_output": "x" * 2000,
                    "references": [1],
                },
                {
                    "index": 3,
                    "agent": "tool_executor",
                    "kind": "tool_call",
                    "tool_name": "extra",
                    "content": "call",
                },
                {
                    "index": 4,
                    "agent": "tool_executor",
                    "kind": "tool_result",
                    "tool_name": "extra",
                    "tool_output": "y" * 2000,
                    "references": [3],
                },
                {
                    "index": 5,
                    "agent": "verifier",
                    "kind": "verify",
                    "content": "check",
                    "references": [2],
                },
            ],
        }
    )


def test_build_graph_edges() -> None:
    graph = build_graph(_trace())
    assert graph.nodes == (0, 1, 2, 3, 4, 5)
    kinds = {(edge.source, edge.target, edge.kind) for edge in graph.edges}
    assert (0, 1, "handoff") in kinds
    assert (4, 5, "handoff") in kinds
    assert (1, 2, "tool_result") in kinds
    assert (3, 4, "tool_result") in kinds
    assert (2, 5, "reference") in kinds


def test_parents_and_children() -> None:
    graph = build_graph(_trace())
    assert any(edge.source == 2 for edge in graph.parents(5))
    assert any(edge.target == 2 for edge in graph.children(1))


def test_pruning_truncates_only_unreferenced_tool_output() -> None:
    result = prune_trajectory(_trace(), max_chars=200)
    assert result.truncated_steps == (4,)
    assert result.pruned_tokens < result.original_tokens
    assert result.saved_tokens > 0
    assert [step.index for step in result.trajectory.steps] == [0, 1, 2, 3, 4, 5]
    kept = result.trajectory.step_at(2)
    assert kept is not None
    assert kept.tool_output is not None
    assert len(kept.tool_output) == 2000


def test_pruning_never_inflates_small_payloads() -> None:
    trace = Trajectory.model_validate(
        {
            "id": "small",
            "steps": [
                {
                    "index": 0,
                    "agent": "a",
                    "kind": "tool_result",
                    "tool_name": "t",
                    "tool_output": "z" * 405,
                }
            ],
        }
    )
    result = prune_trajectory(trace, max_chars=400)
    assert result.truncated_steps == ()
    assert result.pruned_tokens == result.original_tokens


def test_render_context_keeps_indices_and_agents() -> None:
    text = render_context(_trace())
    assert "[5] verifier" in text
    assert "refs=[2]" in text


def test_token_helpers() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert count_tokens("hello world") > 0


def test_pruning_is_lossless_by_default() -> None:
    trace = Trajectory.model_validate(
        {
            "id": "flat",
            "steps": [
                {
                    "index": 0,
                    "agent": "executor",
                    "kind": "tool_result",
                    "tool_output": ("x" * 1000) + " decisive " + ("y" * 1000),
                }
            ],
        }
    )

    result = prune_trajectory(trace)

    assert result.max_chars is None
    assert result.truncated_steps == ()
    assert result.warnings == ()
    assert result.trajectory.steps[0].tool_output == trace.steps[0].tool_output
    assert result.original_tokens == result.pruned_tokens


def test_explicit_pruning_warns_on_flat_trace() -> None:
    trace = Trajectory.model_validate(
        {
            "id": "flat",
            "steps": [
                {
                    "index": 0,
                    "agent": "executor",
                    "kind": "tool_result",
                    "tool_output": ("x" * 1000) + " decisive " + ("y" * 1000),
                }
            ],
        }
    )

    result = prune_trajectory(trace, max_chars=400)

    assert result.truncated_steps == (0,)
    assert result.warnings
    assert "no valid references" in result.warnings[0]
    assert "decisive" not in (result.trajectory.steps[0].tool_output or "")


def test_invalid_references_are_diagnosed_and_excluded_from_graph() -> None:
    trace = Trajectory.model_validate(
        {
            "id": "bad-refs",
            "steps": [
                {"index": 0, "agent": "a", "content": "start"},
                {
                    "index": 1,
                    "agent": "a",
                    "kind": "tool_result",
                    "tool_output": "y" * 2000,
                    "references": [1],
                },
                {"index": 2, "agent": "a", "references": [99]},
                {"index": 3, "agent": "a", "references": [4]},
                {"index": 4, "agent": "a", "content": "later"},
            ],
        }
    )

    issues = validate_references(trace)
    assert [issue.code for issue in issues] == ["self", "dangling", "forward"]

    graph = build_graph(trace)
    assert graph.reference_issues == issues
    assert not [edge for edge in graph.edges if edge.kind == "reference"]

    result = prune_trajectory(trace, max_chars=100)
    assert result.truncated_steps == (1,)
    assert result.warnings
