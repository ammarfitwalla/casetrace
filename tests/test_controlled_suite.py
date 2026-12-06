from casetrace.adapters import load_controlled_suite
from casetrace.controlled_suite import TASKS, build_controlled_suite
from casetrace.schemas import StepStatus


def test_suite_has_expected_shape() -> None:
    suite = build_controlled_suite()
    assert len(suite) == 40
    assert len({trajectory.id for trajectory in suite}) == 40

    splits = [trajectory.metadata["split"] for trajectory in suite]
    assert splits.count("clean") == 10
    assert splits.count("planner") == 10
    assert splits.count("tool_executor") == 10
    assert splits.count("verifier") == 10


def test_every_trajectory_has_consistent_ground_truth() -> None:
    for trajectory in build_controlled_suite():
        ground_truth = trajectory.ground_truth()
        assert ground_truth is not None
        if ground_truth.is_clean:
            assert trajectory.id.startswith("controlled-clean-")
            continue

        assert ground_truth.agent in {"planner", "tool_executor", "verifier"}
        assert ground_truth.step is not None
        assert ground_truth.error_mode
        decisive = trajectory.step_at(ground_truth.step)
        assert decisive is not None
        assert decisive.status is StepStatus.ERROR
        assert decisive.error_type == ground_truth.error_mode


def test_references_point_at_existing_steps() -> None:
    for trajectory in build_controlled_suite():
        indices = {step.index for step in trajectory.steps}
        for step in trajectory.steps:
            assert set(step.references) <= indices


def test_generator_is_deterministic() -> None:
    assert build_controlled_suite() == build_controlled_suite()


def test_committed_suite_matches_generator() -> None:
    committed = load_controlled_suite()
    generated = build_controlled_suite()
    assert [trajectory.model_dump(mode="json") for trajectory in committed] == [
        trajectory.model_dump(mode="json") for trajectory in generated
    ]


def test_planner_fault_uses_a_different_item() -> None:
    planner_faults = [
        trajectory
        for trajectory in build_controlled_suite()
        if trajectory.metadata["split"] == "planner"
    ]
    assert len(planner_faults) == len(TASKS)
    for trajectory in planner_faults:
        task = trajectory.metadata["task"]
        assert task["planned_item"] != task["item"]
