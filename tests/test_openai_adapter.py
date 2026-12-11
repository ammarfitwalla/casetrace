import json
from pathlib import Path

import pytest

from casetrace import (
    AdapterError,
    StepKind,
    StepStatus,
    attribute,
    load_openai_messages,
    load_trajectories,
    parse_openai_messages,
    parse_trajectory,
)

MESSAGES = [
    {"role": "system", "content": "You are a helpful agent."},
    {"role": "user", "content": "What is the price?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "http_get",
                    "arguments": '{"url": "https://example.com"}',
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "http_get",
        "content": '{"unit_price": 120}',
    },
    {"role": "assistant", "content": "The unit price is 120."},
]


def test_parse_openai_messages_maps_roles_and_tool_calls() -> None:
    trace = parse_openai_messages(MESSAGES, id="chat-1", dataset="my_agent")

    assert trace.id == "chat-1"
    assert trace.dataset == "my_agent"
    assert [step.kind for step in trace.steps] == [
        StepKind.OTHER,
        StepKind.RELAY,
        StepKind.TOOL_CALL,
        StepKind.TOOL_RESULT,
        StepKind.DECISION,
    ]
    assert trace.steps[2].tool_name == "http_get"
    assert trace.steps[2].tool_input == {"url": "https://example.com"}
    assert trace.steps[2].metadata["tool_calls"][0]["id"] == "call_1"
    assert trace.steps[3].tool_name == "http_get"
    assert trace.steps[3].tool_output == '{"unit_price": 120}'
    assert trace.steps[3].references == [2]
    assert trace.final_output == "The unit price is 120."
    assert trace.metadata["source"] == "openai_chat"


def test_parse_openai_messages_joins_content_parts() -> None:
    trace = parse_openai_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "https://x.test"}},
                ],
            }
        ]
    )

    assert "hello" in trace.steps[0].content
    assert "image_url" in trace.steps[0].content


def test_parse_openai_messages_copies_optional_error_fields() -> None:
    trace = parse_openai_messages(
        [
            {
                "role": "assistant",
                "content": "The total is 300.",
                "status": "error",
                "error_type": "arithmetic_error",
            }
        ]
    )

    assert trace.steps[0].status is StepStatus.ERROR
    assert trace.steps[0].error_type == "arithmetic_error"


def test_load_openai_messages_reads_wrapper_and_raw_array(tmp_path: Path) -> None:
    wrapper = tmp_path / "chat.json"
    wrapper.write_text(
        json.dumps({"id": "chat-2", "dataset": "my_agent", "messages": MESSAGES}),
        encoding="utf-8",
    )
    trace = load_openai_messages(wrapper)

    assert trace.id == "chat-2"
    assert trace.dataset == "my_agent"

    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(MESSAGES), encoding="utf-8")
    raw_trace = load_openai_messages(raw)

    assert raw_trace.id == "raw"
    assert len(raw_trace.steps) == len(MESSAGES)


def test_attribute_autodetects_chat_messages(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps({"id": "chat-3", "messages": MESSAGES}),
        encoding="utf-8",
    )

    attribution = attribute(path)

    assert attribution.trajectory.id == "chat-3"
    assert len(attribution.trajectory.steps) == len(MESSAGES)


def test_parse_trajectory_reports_field_location() -> None:
    with pytest.raises(AdapterError, match=r"steps\.0\.agent"):
        parse_trajectory({"steps": [{"index": 0, "agent": ""}]})


def test_load_trajectories_reports_record_index(tmp_path: Path) -> None:
    path = tmp_path / "traces.json"
    path.write_text(
        json.dumps(
            [
                {"id": "ok", "steps": [{"index": 0, "agent": "planner"}]},
                {"id": "bad", "steps": [{"index": 0, "agent": ""}]},
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(AdapterError, match=r"trace\[1\].*steps\.0\.agent"):
        load_trajectories(path)
