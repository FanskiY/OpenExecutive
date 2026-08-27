"""Agent-backed LLM provider.

OpenExecutive sends Anthropic-shaped messages to Agent using a workspace-
scoped runtime token. It never selects a concrete provider/model and never
receives OAuth credentials. Agent resolves the workspace profile and launches
the selected Claude CLI or Codex CLI in its isolated runtime.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx

from openexecutive.providers.feature_gate import FeatureSpec, apply_feature_gates

_AGENT_RUNTIME_FEATURES = FeatureSpec(
    supports_cache_control=False,
    supports_thinking=False,
    supports_web_search=False,
    supports_tool_use=True,
)


class AgentRuntimeProvider:
    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        timeout_s: float = 180.0,
        fast_model: str = "",
        deep_model: str = "",
    ) -> None:
        self._token = token
        self._fast_model = fast_model
        self._deep_model = deep_model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
        )

    def _task_class(self, logical_model: str) -> str:
        if logical_model and logical_model == self._deep_model:
            return "deep"
        if logical_model and logical_model == self._fast_model:
            return "fast"
        return "primary"

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            return {
                str(key): AgentRuntimeProvider._jsonable(item)
                for key, item in value.items()
                if key != "cache_control"
            }
        if isinstance(value, list):
            return [AgentRuntimeProvider._jsonable(item) for item in value]
        return value

    @staticmethod
    def _normalize_system(system: Any) -> list[dict[str, str]]:
        if system is None:
            return []
        if isinstance(system, str):
            return [{"type": "text", "text": system}]
        blocks: list[dict[str, str]] = []
        for raw in system:
            block = AgentRuntimeProvider._jsonable(raw)
            if not isinstance(block, dict) or block.get("type") != "text":
                raise ValueError("Agent Runtime supports text system blocks only")
            blocks.append({"type": "text", "text": str(block.get("text", ""))})
        return blocks

    @staticmethod
    def _tool_contract(
        tools: list[Any],
        tool_choice: Any,
    ) -> tuple[dict[str, Any], str]:
        normalized = [AgentRuntimeProvider._jsonable(tool) for tool in tools]
        for tool in normalized:
            if not isinstance(tool, dict) or not tool.get("name"):
                raise ValueError("Agent Runtime requires client tool names")
            if str(tool.get("type", "")).startswith("web_search"):
                raise ValueError("Agent Runtime does not expose provider server tools")
        tool_branches = []
        for tool in normalized:
            input_schema = tool.get("input_schema")
            if not isinstance(input_schema, dict):
                input_schema = {"type": "object"}
            tool_branches.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "id", "name", "input"],
                    "properties": {
                        "type": {"const": "tool_use"},
                        "id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 128,
                        },
                        "name": {"const": str(tool["name"])},
                        "input": input_schema,
                    },
                }
            )
        schema: dict[str, Any] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["stop_reason", "content"],
            "properties": {
                "stop_reason": {"type": "string", "enum": ["end_turn", "tool_use"]},
                "content": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 16,
                    "items": {
                        "oneOf": [
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["type", "text"],
                                "properties": {
                                    "type": {"const": "text"},
                                    "text": {"type": "string", "maxLength": 65536},
                                },
                            },
                            *tool_branches,
                        ]
                    },
                },
            },
        }
        instruction = (
            "Client-tool protocol: return only the JSON object required by the "
            "response schema. Use stop_reason=tool_use and a tool_use block when "
            "a client tool must run; otherwise use stop_reason=end_turn and text. "
            "Available client tools and their input schemas: "
            + json.dumps(
                {"tools": normalized, "tool_choice": AgentRuntimeProvider._jsonable(tool_choice)},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return schema, instruction

    @staticmethod
    def _message_from_response(
        payload: dict[str, Any],
        logical_model: str,
        allowed_tool_names: set[str] | None = None,
    ) -> Any:
        structured = payload.get("structured_output")
        raw_blocks: list[dict[str, Any]]
        stop_reason = str(payload.get("stop_reason") or "end_turn")
        if isinstance(structured, dict):
            content = structured.get("content")
            if not isinstance(content, list) or not content:
                raise ValueError("Agent Runtime returned invalid structured content")
            raw_blocks = content
            stop_reason = str(structured.get("stop_reason") or stop_reason)
        else:
            content = payload.get("content")
            if not isinstance(content, list) or not content:
                raise ValueError("Agent Runtime returned no content")
            raw_blocks = content

        blocks: list[Any] = []
        has_tool = False
        for raw in raw_blocks:
            if not isinstance(raw, dict):
                raise ValueError("Agent Runtime returned an invalid content block")
            if raw.get("type") == "text":
                blocks.append(SimpleNamespace(type="text", text=str(raw.get("text", ""))))
                continue
            if raw.get("type") == "tool_use":
                name = str(raw.get("name", ""))
                tool_id = str(raw.get("id", ""))
                tool_input = raw.get("input")
                if not name or not tool_id or not isinstance(tool_input, dict):
                    raise ValueError("Agent Runtime returned an invalid tool_use block")
                if not allowed_tool_names or name not in allowed_tool_names:
                    raise ValueError("Agent Runtime returned an unrequested tool")
                has_tool = True
                blocks.append(
                    SimpleNamespace(
                        type="tool_use",
                        id=tool_id,
                        name=name,
                        input=tool_input,
                    )
                )
                continue
            raise ValueError("Agent Runtime returned an unsupported content block")

        usage = payload.get("usage") or {}
        return SimpleNamespace(
            id=str(payload.get("run_id") or "agent-runtime"),
            type="message",
            role="assistant",
            model=logical_model,
            content=blocks,
            stop_reason="tool_use" if has_tool else stop_reason,
            stop_sequence=None,
            usage=SimpleNamespace(
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            ),
        )

    def messages_create(self, **kwargs: Any) -> Any:
        return self._messages_create(dict(kwargs))

    async def _messages_create(self, kwargs: dict[str, Any]) -> Any:
        kwargs = apply_feature_gates(_AGENT_RUNTIME_FEATURES, kwargs)
        request_timeout = kwargs.pop("timeout", None)
        logical_model = str(kwargs.pop("model", ""))
        system = self._normalize_system(kwargs.pop("system", None))
        messages = self._jsonable(kwargs.pop("messages", []))
        tools = [
            self._jsonable(tool)
            for tool in list(kwargs.pop("tools", []) or [])
        ]
        allowed_tool_names = {
            str(tool.get("name"))
            for tool in tools
            if isinstance(tool, dict) and tool.get("name")
        }
        tool_choice = kwargs.pop("tool_choice", None)
        response_schema = None
        if tools:
            response_schema, instruction = self._tool_contract(tools, tool_choice)
            system.append({"type": "text", "text": instruction})

        body: dict[str, Any] = {
            "request_id": "oe." + uuid.uuid4().hex,
            "task_class": self._task_class(logical_model),
            "system": system,
            "messages": messages,
        }
        if response_schema is not None:
            body["response_schema"] = response_schema

        response = await self._client.post(
            "/api/internal/executive-runtime/v1/completions",
            json=body,
            headers={"Authorization": "Bearer " + self._token},
            timeout=request_timeout if request_timeout is not None else httpx.USE_CLIENT_DEFAULT,
        )
        response.raise_for_status()
        return self._message_from_response(
            response.json(),
            logical_model,
            allowed_tool_names,
        )

    def messages_stream(self, **kwargs: Any) -> _BufferedAgentRuntimeStream:
        return _BufferedAgentRuntimeStream(self, dict(kwargs))

    async def aclose(self) -> None:
        await self._client.aclose()


class _BufferedAgentRuntimeStream:
    """Anthropic-compatible buffered stream for the v1 synchronous Agent API."""

    def __init__(self, provider: AgentRuntimeProvider, kwargs: dict[str, Any]) -> None:
        self._provider = provider
        self._kwargs = kwargs
        self._final: Any | None = None

    async def __aenter__(self) -> _BufferedAgentRuntimeStream:
        self._final = await self._provider._messages_create(dict(self._kwargs))
        return self

    async def __aexit__(self, *_exc_info: Any) -> None:
        return None

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._events()

    async def _events(self) -> AsyncIterator[Any]:
        if self._final is None:
            return
        yield SimpleNamespace(type="message_start", message=self._final)
        for index, block in enumerate(self._final.content):
            yield SimpleNamespace(
                type="content_block_start",
                index=index,
                content_block=block,
            )
            if block.type == "text" and block.text:
                yield SimpleNamespace(
                    type="content_block_delta",
                    index=index,
                    delta=SimpleNamespace(type="text_delta", text=block.text),
                )
            elif block.type == "tool_use":
                yield SimpleNamespace(
                    type="content_block_delta",
                    index=index,
                    delta=SimpleNamespace(
                        type="input_json_delta",
                        partial_json=json.dumps(block.input, ensure_ascii=False),
                    ),
                )
            yield SimpleNamespace(type="content_block_stop", index=index)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(
                stop_reason=self._final.stop_reason,
                stop_sequence=None,
            ),
            usage=SimpleNamespace(output_tokens=self._final.usage.output_tokens),
        )
        yield SimpleNamespace(type="message_stop")

    async def get_final_message(self) -> Any:
        if self._final is None:
            raise RuntimeError("Agent Runtime stream has not been entered")
        return self._final
