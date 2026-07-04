from __future__ import annotations

from pathlib import Path

from headroom.pipeline import PipelineEvent, PipelineStage
from headroom.visual_context import VisualContextExtension


def test_responses_function_call_output_becomes_raw_backed_input_image(tmp_path) -> None:
    original = "alpha beta gamma\n" * 80
    payload = {
        "model": "gpt-5.5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": original,
            }
        ],
    }
    event = PipelineEvent(
        stage=PipelineStage.INPUT_COMPRESSED,
        operation="proxy.request",
        provider="openai",
        model="gpt-5.5",
        payload=payload,
        metadata={"api_style": "responses"},
    )

    updated = VisualContextExtension(
        enabled=True,
        min_chars=100,
        workspace_dir=tmp_path,
        max_pages_per_unit=2,
    ).on_pipeline_event(event)

    assert updated is event
    assert event.payload is not None
    items = event.payload["input"]
    assert len(items) == 2
    assert items[0]["output"].startswith("[visual_context artifact=")
    assert "raw_path=" in items[0]["output"]
    assert "sha256=" in items[0]["output"]
    assert original not in items[0]["output"]

    image_message = items[1]
    assert image_message["type"] == "message"
    assert image_message["role"] == "user"
    assert image_message["content"][0]["type"] == "input_text"
    assert image_message["content"][1]["type"] == "input_image"
    assert image_message["content"][1]["image_url"].startswith("data:image/png;base64,")

    raw_path = Path(items[0]["output"].split("raw_path=", 1)[1].split(" ", 1)[0])
    assert raw_path.is_relative_to(tmp_path)
    assert original == raw_path.read_text()


def test_visual_context_rewrites_chat_messages_after_compression(tmp_path) -> None:
    long_tool_output = "search result line\n" * 90
    event = PipelineEvent(
        stage=PipelineStage.INPUT_COMPRESSED,
        operation="proxy.request",
        provider="openai",
        model="gpt-5.5",
        messages=[
            {"role": "system", "content": "keep exact system text"},
            {"role": "tool", "tool_call_id": "call_1", "content": long_tool_output},
            {"role": "user", "content": "short follow-up"},
        ],
    )

    VisualContextExtension(
        enabled=True,
        min_chars=100,
        workspace_dir=tmp_path,
    ).on_pipeline_event(event)

    assert event.messages is not None
    assert event.messages[0]["content"] == "keep exact system text"
    assert event.messages[1]["role"] == "tool"
    assert event.messages[1]["content"].startswith("[visual_context artifact=")
    assert event.messages[2] == {"role": "user", "content": "short follow-up"}
    assert event.messages[3]["role"] == "user"
    assert event.messages[3]["content"][0]["type"] == "text"
    assert event.messages[3]["content"][1]["type"] == "image_url"

def test_visual_context_ignores_short_or_non_responses_payloads(tmp_path) -> None:
    ext = VisualContextExtension(enabled=True, min_chars=100, workspace_dir=tmp_path)
    short_payload = {
        "input": [{"type": "function_call_output", "call_id": "call_1", "output": "short"}]
    }
    event = PipelineEvent(
        stage=PipelineStage.INPUT_COMPRESSED,
        operation="proxy.request",
        provider="openai",
        model="gpt-5.5",
        payload=short_payload,
        metadata={"api_style": "responses"},
    )

    ext.on_pipeline_event(event)
    assert short_payload["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "short"}
    ]

    event.stage = PipelineStage.PRE_SEND
    event.payload = {
        "input": [
            {"type": "function_call_output", "call_id": "call_2", "output": "long " * 100}
        ]
    }
    ext.on_pipeline_event(event)
    assert len(event.payload["input"]) == 1
