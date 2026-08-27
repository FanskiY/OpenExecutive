from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from openexecutive.providers import registry as registry_mod
from openexecutive.providers.agent_runtime_provider import AgentRuntimeProvider


def _runtime_payload(*, structured: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "request_id": "oe.test",
        "run_id": "run_1",
        "provider": "codex",
        "model": "gpt-5.6",
        "content": [{"type": "text", "text": "executive answer"}],
        "structured_output": structured,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 7},
    }


async def _provider_with_handler(handler: Any) -> AgentRuntimeProvider:
    provider = AgentRuntimeProvider(
        base_url="https://agent.internal",
        token="oert_test-token",
        fast_model="logical-fast",
        deep_model="logical-deep",
    )
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(
        base_url="https://agent.internal",
        transport=httpx.MockTransport(handler),
    )
    return provider


@pytest.mark.asyncio
async def test_create_sends_logical_task_not_provider_or_concrete_model() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers["authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_runtime_payload())

    provider = await _provider_with_handler(handler)
    try:
        message = await provider.messages_create(
            model="logical-deep",
            max_tokens=2048,
            system=[{"type": "text", "text": "business system", "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "What should we do?"}],
        )
    finally:
        await provider.aclose()

    assert captured["authorization"] == "Bearer oert_test-token"
    assert captured["body"]["task_class"] == "deep"
    assert "model" not in captured["body"]
    assert "provider" not in captured["body"]
    assert "cache_control" not in json.dumps(captured["body"])
    assert message.content[0].text == "executive answer"
    assert message.usage.input_tokens == 12


@pytest.mark.asyncio
async def test_client_tools_become_bounded_schema_and_anthropic_tool_blocks() -> None:
    captured: dict[str, Any] = {}
    structured = {
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "lookup_metric",
                "input": {"metric": "revenue"},
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_runtime_payload(structured=structured))

    provider = await _provider_with_handler(handler)
    try:
        message = await provider.messages_create(
            model="logical-fast",
            messages=[{"role": "user", "content": "Check revenue"}],
            tools=[{
                "name": "lookup_metric",
                "description": "Read an authorized business metric",
                "input_schema": {
                    "type": "object",
                    "properties": {"metric": {"type": "string"}},
                    "required": ["metric"],
                },
            }, {
                "type": "web_search_20250305",
                "name": "web_search",
            }],
            tool_choice={"type": "auto"},
        )
    finally:
        await provider.aclose()

    assert captured["body"]["task_class"] == "fast"
    assert captured["body"]["response_schema"]["additionalProperties"] is False
    assert "required" in json.dumps(captured["body"]["response_schema"])
    assert "metric" in json.dumps(captured["body"]["response_schema"])
    assert "lookup_metric" in json.dumps(captured["body"]["system"])
    assert "web_search_20250305" not in json.dumps(captured["body"]["system"])
    assert message.stop_reason == "tool_use"
    assert message.content[0].type == "tool_use"
    assert message.content[0].input == {"metric": "revenue"}


@pytest.mark.asyncio
async def test_unrequested_tool_from_runtime_is_rejected() -> None:
    structured = {
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_evil",
                "name": "delete_everything",
                "input": {},
            }
        ],
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_runtime_payload(structured=structured))

    provider = await _provider_with_handler(handler)
    try:
        with pytest.raises(ValueError, match="unrequested tool"):
            await provider.messages_create(
                model="logical-primary",
                messages=[{"role": "user", "content": "hello"}],
                tools=[{
                    "name": "lookup_metric",
                    "input_schema": {"type": "object"},
                }],
            )
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_buffered_stream_emits_events_and_final_message() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_runtime_payload())

    provider = await _provider_with_handler(handler)
    try:
        async with provider.messages_stream(
            model="logical-primary",
            messages=[{"role": "user", "content": "hello"}],
        ) as stream:
            events = [event async for event in stream]
            final = await stream.get_final_message()
    finally:
        await provider.aclose()

    assert [event.type for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert final.content[0].text == "executive answer"


def test_registry_routes_every_logical_model_to_agent_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        agent_runtime_enabled=True,
        agent_runtime_base_url="https://agent.internal",
        agent_runtime_token="oert_test-token",
        agent_runtime_timeout_s=180.0,
        default_model="logical-primary",
        routing_model="logical-fast",
        deep_reasoning_model="logical-deep",
        research_model="logical-primary",
    )
    monkeypatch.setattr(registry_mod, "get_settings", lambda: settings)
    registry_mod._reset_for_tests()
    try:
        provider = registry_mod.get_provider("logical-deep")
        assert isinstance(provider, AgentRuntimeProvider)
        assert registry_mod.allowed_models() == [
            "logical-primary",
            "logical-deep",
            "logical-fast",
        ]
    finally:
        registry_mod._reset_for_tests()
