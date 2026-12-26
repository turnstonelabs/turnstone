"""Prompt size estimates exclude unloaded ``defer_loading`` tools (issue #1684)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from tests._session_helpers import make_session
from turnstone.core.providers import ModelCapabilities
from turnstone.core.providers._anthropic import (
    _TOOL_SEARCH_TOOL_TYPE,
    AnthropicProvider,
)
from turnstone.core.providers._openai_responses import OpenAIResponsesProvider
from turnstone.core.providers._protocol import (
    ProviderRequestMetrics,
    serialized_tool_chars,
)
from turnstone.core.tool_search import ToolSearchManager
from turnstone.core.trajectory import ProviderNative, Turn


def _tool_def(name: str, *, description: str = "A tool") -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Input value"},
                },
            },
        },
    }


def _anthropic_search_msg(
    loaded_names: list[str], *, call_id: str = "srvtoolu_1"
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "_producer": "anthropic",
        "_provider_content": [
            {
                "type": "server_tool_use",
                "id": call_id,
                "name": "tool_search_tool_bm25",
                "input": {"query": "mcp"},
            },
            {
                "type": "tool_search_tool_result",
                "tool_use_id": call_id,
                "content": {
                    "type": "tool_search_tool_search_result",
                    "tool_references": [
                        {"type": "tool_reference", "tool_name": name} for name in loaded_names
                    ],
                },
            },
        ],
    }


def _openai_search_blocks(loaded_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "tool_search_call",
            "id": "tsc_1",
            "call_id": None,
            "execution": "server",
            "status": "completed",
            "arguments": {"paths": ["mcp"]},
        },
        {
            "type": "tool_search_output",
            "id": "tso_1",
            "call_id": None,
            "execution": "server",
            "status": "completed",
            "tools": loaded_tools,
        },
    ]


class TestAnthropicDeferredToolMetrics:
    def test_unloaded_deferred_tools_excluded_from_serialized_tool_chars(self) -> None:
        provider = AnthropicProvider()
        client = MagicMock()
        client.messages.stream.return_value.__enter__.return_value = iter([])
        metrics: list[ProviderRequestMetrics] = []
        caps = ModelCapabilities(supports_tool_search=True)

        always_on = _tool_def("read_file", description="Read a file")
        mcp_a = _tool_def("mcp__srv__alpha", description="A" * 1200)
        mcp_b = _tool_def("mcp__srv__beta", description="B" * 1200)

        list(
            provider.create_streaming(
                client=client,
                model="claude-sonnet-4-5",
                messages=[{"role": "user", "content": "hi"}],
                tools=[always_on, mcp_a, mcp_b],
                deferred_names=frozenset({"mcp__srv__alpha", "mcp__srv__beta"}),
                capabilities=caps,
                request_metrics_ref=metrics,
            )
        )

        sent_tools = client.messages.stream.call_args.kwargs["tools"]
        expected = [t for t in sent_tools if t.get("name") in {"read_file", _TOOL_SEARCH_TOOL_TYPE}]
        assert len(metrics) == 1
        assert metrics[0].serialized_tool_chars == serialized_tool_chars(expected)
        assert metrics[0].serialized_tool_chars < serialized_tool_chars(sent_tools)

    def test_loaded_deferred_tool_included_in_serialized_tool_chars(self) -> None:
        provider = AnthropicProvider()
        client = MagicMock()
        client.messages.stream.return_value.__enter__.return_value = iter([])
        metrics: list[ProviderRequestMetrics] = []
        caps = ModelCapabilities(supports_tool_search=True)

        always_on = _tool_def("read_file", description="Read a file")
        mcp_a = _tool_def("mcp__srv__alpha", description="A" * 1200)
        mcp_b = _tool_def("mcp__srv__beta", description="B" * 1200)

        list(
            provider.create_streaming(
                client=client,
                model="claude-sonnet-4-5",
                messages=[
                    {"role": "user", "content": "find alpha"},
                    _anthropic_search_msg(["mcp__srv__alpha"]),
                    {"role": "user", "content": "now use it"},
                ],
                tools=[always_on, mcp_a, mcp_b],
                deferred_names=frozenset({"mcp__srv__alpha", "mcp__srv__beta"}),
                capabilities=caps,
                request_metrics_ref=metrics,
            )
        )

        sent_tools = client.messages.stream.call_args.kwargs["tools"]
        expected = [
            t
            for t in sent_tools
            if t.get("name") in {"read_file", "mcp__srv__alpha", _TOOL_SEARCH_TOOL_TYPE}
        ]
        assert len(metrics) == 1
        assert metrics[0].serialized_tool_chars == serialized_tool_chars(expected)
        assert metrics[0].serialized_tool_chars < serialized_tool_chars(sent_tools)


class TestOpenAIResponsesDeferredToolMetrics:
    def test_unloaded_deferred_tools_excluded_from_serialized_tool_chars(self) -> None:
        provider = OpenAIResponsesProvider()
        client = MagicMock()
        client.responses.create.return_value = iter([])
        metrics: list[ProviderRequestMetrics] = []
        caps = ModelCapabilities(supports_tool_search=True)

        always_on = _tool_def("read_file", description="Read a file")
        mcp_a = _tool_def("mcp__srv__alpha", description="A" * 1200)
        mcp_b = _tool_def("mcp__srv__beta", description="B" * 1200)

        list(
            provider.create_streaming(
                client=client,
                model="gpt-6-astra",
                messages=[{"role": "user", "content": "hi"}],
                tools=[always_on, mcp_a, mcp_b],
                deferred_names=frozenset({"mcp__srv__alpha", "mcp__srv__beta"}),
                capabilities=caps,
                request_metrics_ref=metrics,
            )
        )

        sent_tools = client.responses.create.call_args.kwargs["tools"]
        expected = [
            t for t in sent_tools if t.get("name") == "read_file" or t.get("type") == "tool_search"
        ]
        assert len(metrics) == 1
        assert metrics[0].serialized_tool_chars == serialized_tool_chars(expected)
        assert metrics[0].serialized_tool_chars < serialized_tool_chars(sent_tools)

    def test_loaded_deferred_function_and_namespace_member_included(self) -> None:
        provider = OpenAIResponsesProvider()
        client = MagicMock()
        client.responses.create.return_value = iter([])
        metrics: list[ProviderRequestMetrics] = []
        caps = ModelCapabilities(supports_tool_search=True)

        always_on = _tool_def("read_file", description="Read a file")
        mcp_a = _tool_def("mcp__srv__alpha", description="A" * 1200)
        mcp_b = _tool_def("mcp__srv__beta", description="B" * 1200)
        mcp_c = _tool_def("mcp__srv__gamma", description="C" * 1200)

        search_msg = {
            "role": "assistant",
            "content": "",
            "_producer": "openai",
            "_provider_content": _openai_search_blocks(
                [
                    {"type": "function", "name": "mcp__srv__alpha"},
                    {
                        "type": "namespace",
                        "name": "srv",
                        "tools": [{"type": "function", "name": "mcp__srv__beta"}],
                    },
                ]
            ),
        }

        list(
            provider.create_streaming(
                client=client,
                model="gpt-6-astra",
                messages=[
                    {"role": "user", "content": "find tools"},
                    search_msg,
                    {"role": "user", "content": "run them"},
                ],
                tools=[always_on, mcp_a, mcp_b, mcp_c],
                deferred_names=frozenset({"mcp__srv__alpha", "mcp__srv__beta", "mcp__srv__gamma"}),
                capabilities=caps,
                request_metrics_ref=metrics,
            )
        )

        sent_tools = client.responses.create.call_args.kwargs["tools"]
        expected = [
            t
            for t in sent_tools
            if t.get("name") in {"read_file", "mcp__srv__alpha", "mcp__srv__beta"}
            or t.get("type") == "tool_search"
        ]
        assert len(metrics) == 1
        assert metrics[0].serialized_tool_chars == serialized_tool_chars(expected)
        assert metrics[0].serialized_tool_chars < serialized_tool_chars(sent_tools)


class TestSessionDeferredToolSizing:
    def _session_with_deferred_tools(
        self,
        *,
        producer: str = "anthropic",
        deferred_count: int = 3,
    ) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]], ModelCapabilities]:
        session = make_session()
        always_on = [_tool_def("read_file", description="Read a file")]
        deferred = [
            _tool_def(f"mcp__srv__tool_{i}", description="X" * 1500) for i in range(deferred_count)
        ]
        all_tools = always_on + deferred
        session._tools = all_tools
        session._tool_search = ToolSearchManager(all_tools, {"read_file"})
        session._active_replay_producer = producer
        caps = ModelCapabilities(supports_tool_search=True)
        return session, always_on, deferred, caps

    def test_pre_reply_estimate_excludes_unloaded_deferred_tools(self) -> None:
        session, always_on, _deferred, caps = self._session_with_deferred_tools(deferred_count=36)

        assert session._tool_def_chars(caps) == serialized_tool_chars(always_on)
        assert session._tool_def_tokens(caps) == int(
            serialized_tool_chars(always_on) / session._chars_per_token
        )

    def test_loaded_anthropic_tool_counted_while_others_stay_excluded(self) -> None:
        session, always_on, deferred, caps = self._session_with_deferred_tools(
            producer="anthropic", deferred_count=3
        )
        session.messages.append(
            Turn.assistant(
                "",
                native=ProviderNative(
                    producer="anthropic",
                    blocks=tuple(_anthropic_search_msg(["mcp__srv__tool_1"])["_provider_content"]),
                ),
            )
        )

        assert session._tool_def_chars(caps) == serialized_tool_chars(always_on + [deferred[1]])

    def test_loaded_openai_responses_tool_counted_for_openai_family(self) -> None:
        session, always_on, deferred, caps = self._session_with_deferred_tools(
            producer="openai", deferred_count=3
        )
        session.messages.append(
            Turn.assistant(
                "",
                native=ProviderNative(
                    producer="openai",
                    blocks=tuple(
                        _openai_search_blocks([{"type": "function", "name": "mcp__srv__tool_2"}])
                    ),
                ),
            )
        )

        assert session._tool_def_chars(caps) == serialized_tool_chars(always_on + [deferred[2]])

    def test_loaded_tool_from_other_replay_family_not_counted(self) -> None:
        session, always_on, _deferred, caps = self._session_with_deferred_tools(
            producer="openai", deferred_count=3
        )
        session.messages.append(
            Turn.assistant(
                "",
                native=ProviderNative(
                    producer="anthropic",
                    blocks=tuple(_anthropic_search_msg(["mcp__srv__tool_0"])["_provider_content"]),
                ),
            )
        )

        assert session._tool_def_chars(caps) == serialized_tool_chars(always_on)

    def test_first_reply_calibration_stays_accurate_with_deferred_mcp_tools(self) -> None:
        session, always_on, deferred, caps = self._session_with_deferred_tools(
            producer="anthropic", deferred_count=36
        )
        provider = AnthropicProvider()
        client = MagicMock()
        client.messages.stream.return_value.__enter__.return_value = iter([])
        metrics: list[ProviderRequestMetrics] = []

        user_text = "hello " * 4000
        msgs = [{"role": "user", "content": user_text}]
        list(
            provider.create_streaming(
                client=client,
                model="claude-sonnet-4-5",
                messages=msgs,
                tools=always_on + deferred,
                deferred_names=frozenset(t["function"]["name"] for t in deferred),
                capabilities=caps,
                request_metrics_ref=metrics,
            )
        )

        # Simulate API prompt_tokens at 4.0 chars/token for ONLY prompt text + non-deferred tools.
        prompt_text_chars = session._msg_text_chars(msgs[0], replay_producer="anthropic")[0]
        true_prompt_tokens = int((prompt_text_chars + metrics[0].serialized_tool_chars) / 4.0)
        session._last_usage = {
            "prompt_tokens": true_prompt_tokens,
            "completion_tokens": 50,
            "total_tokens": true_prompt_tokens + 50,
        }

        session._update_token_table(
            msgs=msgs,
            tool_def_chars=metrics[0].serialized_tool_chars,
            native_tokens=0,
        )

        assert 3.9 <= session._chars_per_token <= 4.1
