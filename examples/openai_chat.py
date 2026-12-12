"""Attribute an OpenAI-style chat transcript with the offline stub judge.

Run from the repository root:

    python examples/openai_chat.py

Replace the ``MESSAGES`` list with your own chat log, or use
``load_openai_messages("chat.json")`` for a wrapper object with a ``messages``
list or a raw JSON array of messages.
"""

from casetrace import attribute, parse_openai_messages

MESSAGES = [
    {"role": "system", "content": "You fetch prices and verify totals."},
    {"role": "user", "content": "What is the total for 3 units?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "http_get",
                    "arguments": '{"url": "https://api.example.com/price"}',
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
    {
        "role": "assistant",
        "content": "The total is 300.",
        "status": "error",
        "error_type": "arithmetic_error",
    },
]


def main() -> None:
    trace = parse_openai_messages(
        MESSAGES,
        id="support-agent-001",
        dataset="my_agent",
    )
    attribution = attribute(trace)

    print(f"trace: {trace.id} ({len(trace.steps)} steps)")
    print(f"verdict: {attribution.verdict.verdict}")
    print(f"agent: {attribution.verdict.agent}")
    print(f"step: {attribution.verdict.step}")
    print(f"evidence: {attribution.verdict.evidence}")


if __name__ == "__main__":
    main()
