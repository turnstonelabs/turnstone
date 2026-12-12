"""Tests for the Mistral La Plateforme provider.

Covers the boundaries the new code adds:

* Capability-table prefix-match on ``MISTRAL_CAPABILITIES`` (aliases like
  ``mistral-large-latest`` resolve to the documented ``mistral-large`` row;
  unknown ids get the conservative ``_MISTRAL_DEFAULT`` by identity).
* Wire kwargs through ``create_streaming`` with a mocked SDK client:
  ``max_tokens`` (not ``max_completion_tokens``) as the token param, the
  flat ``reasoning_effort`` param for declared effort values, its omission
  for undeclared ones, and the temperature/effort interaction on rows that
  declare ``"none"``.
* Stream normalization: Mistral reasoning models send ``delta.content`` as a
  LIST of typed chunks during the thinking phase (``thinking`` + ``text``);
  ``MistralProvider._iter_stream`` must split it into ``reasoning_delta`` and
  ``content_delta`` while passing plain-string chunks, tool calls, finish
  reasons and usage through untouched.
* End-to-end wiring via ``create_provider("mistral")`` /
  ``create_client("mistral", ...)`` (default base URL, ``MISTRAL_API_KEY``
  resolution) / ``list_known_models("mistral")`` /
  ``lookup_model_capabilities("mistral", ...)``.
* ``model_registry`` integration: ``_detect_openai_compat`` maps
  ``api.mistral.ai`` to ``server_type="mistral"``, ``_select_best_model``
  prefers the flagship line, ``_extract_context_window`` reads the static
  table.

All tests drive through the real provider; only the OpenAI SDK boundary is
mocked, and the mock records call kwargs so the body shape can be inspected
(per the project's ``feedback_mock_transport_body_inspection`` rule).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from turnstone.core.model_registry import (
    _detect_openai_compat,
    _extract_context_window,
    _select_best_model,
)
from turnstone.core.providers import (
    create_client,
    create_provider,
    list_known_models,
    lookup_model_capabilities,
)
from turnstone.core.providers._mistral import (
    _MISTRAL_DEFAULT,
    MISTRAL_CAPABILITIES,
    MISTRAL_DEFAULT_BASE_URL,
    MistralProvider,
    _split_content_chunks,
    lookup_mistral_capabilities,
    mistral_api_key_from_env,
)


@pytest.fixture
def provider() -> MistralProvider:
    return MistralProvider()


def _chunk(
    content: Any = None,
    *,
    finish_reason: str | None = None,
    usage: Any = None,
    tool_calls: list[Any] | None = None,
) -> SimpleNamespace:
    """A fake OpenAI Chat Completions stream chunk (SimpleNamespace shape).

    ``content`` may be a plain string or Mistral's chunk list; ``tool_calls``
    entries are ``SimpleNamespace(index=, id=, function=SimpleNamespace(name=, arguments=))``.
    """
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _tool_call_delta(
    index: int = 0, tc_id: str = "call_1", name: str = "bash", arguments: str = "{}"
) -> SimpleNamespace:
    return SimpleNamespace(
        index=index, id=tc_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


def _usage(prompt: int = 10, completion: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


# ---------------------------------------------------------------------------
# Capability table
# ---------------------------------------------------------------------------


class TestCapabilityTable:
    def test_exact_match_mistral_large(self) -> None:
        caps = lookup_mistral_capabilities("mistral-large")
        assert caps is MISTRAL_CAPABILITIES["mistral-large"]
        assert caps.context_window == 1_000_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_vision is True
        assert caps.token_param == "max_tokens"
        assert caps.server_parses_reasoning is True

    def test_latest_and_dated_aliases_resolve_via_longest_prefix(self) -> None:
        row = MISTRAL_CAPABILITIES["mistral-large"]
        assert lookup_mistral_capabilities("mistral-large-latest") is row
        assert lookup_mistral_capabilities("mistral-large-4-0") is row
        assert lookup_mistral_capabilities("mistral-large-4") is row

    def test_large_4_effort_ladder_is_low_medium_high(self) -> None:
        # docs.mistral.ai reasoning: Mistral Large 4 accepts ONLY
        # low/medium/high (default high); none/minimal/xhigh/max are NOT
        # aliases for its levels.
        caps = lookup_mistral_capabilities("mistral-large-latest")
        assert caps.reasoning_effort_values == ("low", "medium", "high")
        assert caps.default_reasoning_effort == "high"

    def test_small_4_accepts_the_full_effort_enum(self) -> None:
        caps = lookup_mistral_capabilities("mistral-small-2603")
        assert caps is MISTRAL_CAPABILITIES["mistral-small"]
        assert caps.context_window == 256_000
        assert caps.supports_vision is True
        assert caps.reasoning_effort_values == (
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    def test_family_prefixes(self) -> None:
        assert (
            lookup_mistral_capabilities("mistral-medium-3-5")
            is MISTRAL_CAPABILITIES["mistral-medium"]
        )
        assert (
            lookup_mistral_capabilities("magistral-medium-latest")
            is MISTRAL_CAPABILITIES["magistral-medium"]
        )
        assert (
            lookup_mistral_capabilities("magistral-small-latest")
            is MISTRAL_CAPABILITIES["magistral-small"]
        )
        assert (
            lookup_mistral_capabilities("ministral-3-14b-2512")
            is MISTRAL_CAPABILITIES["ministral-3"]
        )
        assert lookup_mistral_capabilities("codestral-latest") is MISTRAL_CAPABILITIES["codestral"]

    def test_voxtral_small_carries_audio_input(self) -> None:
        caps = lookup_mistral_capabilities("voxtral-small-latest")
        assert caps is MISTRAL_CAPABILITIES["voxtral-small"]
        assert caps.context_window == 32_000
        assert caps.supports_audio_input is True

    def test_magistral_does_not_collide_with_mistral_prefix(self) -> None:
        # "magistral-medium-latest" must NOT match a "mistral"-family row.
        caps = lookup_mistral_capabilities("magistral-medium-latest")
        assert caps is not _MISTRAL_DEFAULT
        assert caps.context_window == 256_000

    def test_unknown_model_returns_default_identity(self) -> None:
        # Identity check matters: lookup_model_capabilities relies on
        # `caps is default` to return None for unknown rows.
        assert lookup_mistral_capabilities("mistral-future-99") is _MISTRAL_DEFAULT
        assert lookup_mistral_capabilities("") is _MISTRAL_DEFAULT
        assert _MISTRAL_DEFAULT.token_param == "max_tokens"
        assert _MISTRAL_DEFAULT.server_parses_reasoning is True

    def test_every_row_uses_max_tokens_and_segregated_reasoning(self) -> None:
        for name, caps in MISTRAL_CAPABILITIES.items():
            assert caps.token_param == "max_tokens", name
            assert caps.server_parses_reasoning is True, name


# ---------------------------------------------------------------------------
# create_streaming kwargs (mocked SDK client)
# ---------------------------------------------------------------------------


class TestCreateStreamingKwargs:
    def _create(self, provider: MistralProvider, model: str, **overrides: Any) -> dict[str, Any]:
        client = MagicMock()
        client.chat.completions.create.return_value = iter([])
        kwargs: dict[str, Any] = dict(
            client=client,
            model=model,
            messages=[{"role": "user", "content": "hi"}],
        )
        kwargs.update(overrides)
        list(provider.create_streaming(**kwargs))
        return client.chat.completions.create.call_args.kwargs

    def test_token_param_is_max_tokens(self, provider: MistralProvider) -> None:
        kwargs = self._create(provider, "mistral-large-latest", max_tokens=4096)
        assert kwargs["max_tokens"] == 4096
        assert "max_completion_tokens" not in kwargs
        assert kwargs["stream"] is True
        assert kwargs["stream_options"] == {"include_usage": True}

    def test_reasoning_effort_forwarded_when_declared(self, provider: MistralProvider) -> None:
        kwargs = self._create(provider, "mistral-large-latest", reasoning_effort="medium")
        assert kwargs["reasoning_effort"] == "medium"

    def test_reasoning_effort_omitted_without_knob(self, provider: MistralProvider) -> None:
        kwargs = self._create(provider, "mistral-large-latest")
        assert "reasoning_effort" not in kwargs

    def test_none_knob_omitted_on_large_4(self, provider: MistralProvider) -> None:
        # "none" is not in Large 4's declared ladder, so the param is
        # omitted and the server default (high) rules.
        kwargs = self._create(provider, "mistral-large-4-0", reasoning_effort="none")
        assert "reasoning_effort" not in kwargs

    def test_off_list_knob_snaps_to_ceiling_on_large_4(self, provider: MistralProvider) -> None:
        # "max" is above every declared Large 4 level -> snaps to "high".
        kwargs = self._create(provider, "mistral-large-latest", reasoning_effort="max")
        assert kwargs["reasoning_effort"] == "high"

    def test_none_knob_forwarded_on_small_4(self, provider: MistralProvider) -> None:
        kwargs = self._create(provider, "mistral-small-2603", reasoning_effort="none")
        assert kwargs["reasoning_effort"] == "none"

    def test_temperature_skipped_when_none_declared_and_effort_on(
        self, provider: MistralProvider
    ) -> None:
        # House rule shared with the other commercial reasoning rows: a
        # model declaring "none" only gets temperature when reasoning is
        # explicitly off.
        kwargs = self._create(
            provider, "mistral-small-2603", temperature=0.3, reasoning_effort="high"
        )
        assert "temperature" not in kwargs
        kwargs = self._create(
            provider, "mistral-small-2603", temperature=0.3, reasoning_effort="none"
        )
        assert kwargs["temperature"] == 0.3

    def test_temperature_sent_on_large_4(self, provider: MistralProvider) -> None:
        # Large 4 declares no "none" level, so temperature rides normally.
        kwargs = self._create(
            provider, "mistral-large-latest", temperature=0.3, reasoning_effort="low"
        )
        assert kwargs["temperature"] == 0.3

    def test_tools_pass_through(self, provider: MistralProvider) -> None:
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
        kwargs = self._create(provider, "mistral-large-latest", tools=tools)
        assert kwargs["tools"] == tools


# ---------------------------------------------------------------------------
# Stream normalization — thinking chunks
# ---------------------------------------------------------------------------


class TestSplitContentChunks:
    def test_text_only(self) -> None:
        assert _split_content_chunks([{"type": "text", "text": "hello"}]) == ("hello", "")

    def test_thinking_only(self) -> None:
        content = [{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]}]
        assert _split_content_chunks(content) == ("", "hmm")

    def test_transition_chunk_carries_both(self) -> None:
        content = [
            {"type": "thinking", "thinking": [{"type": "text", "text": "done thinking"}]},
            {"type": "text", "text": "the answer"},
        ]
        assert _split_content_chunks(content) == ("the answer", "done thinking")

    def test_non_text_chunks_are_dropped(self) -> None:
        content = [
            {"type": "reference", "reference_ids": [1]},
            {"type": "text", "text": "ok"},
        ]
        assert _split_content_chunks(content) == ("ok", "")

    def test_non_dict_and_string_items_tolerated(self) -> None:
        content: list[Any] = [
            "stray",
            {"type": "thinking", "thinking": ["raw", {"type": "text", "text": "x"}]},
        ]
        assert _split_content_chunks(content) == ("", "rawx")


class TestIterStreamNormalization:
    def test_thinking_chunk_splits_into_reasoning_and_content(
        self, provider: MistralProvider
    ) -> None:
        chunk = _chunk(
            [
                {"type": "thinking", "thinking": [{"type": "text", "text": "let me think"}]},
                {"type": "text", "text": "42"},
            ]
        )
        chunks = list(provider._iter_stream(iter([chunk])))
        assert len(chunks) == 1
        sc = chunks[0]
        assert sc.reasoning_delta == "let me think"
        assert sc.content_delta == "42"

    def test_plain_string_content_passes_through(self, provider: MistralProvider) -> None:
        chunk = _chunk("answer")
        chunks = list(provider._iter_stream(iter([chunk])))
        assert [c.content_delta for c in chunks] == ["answer"]
        assert all(c.reasoning_delta == "" for c in chunks)

    def test_thinking_then_answer_stream(self, provider: MistralProvider) -> None:
        stream = iter(
            [
                _chunk([{"type": "thinking", "thinking": [{"type": "text", "text": "hmm "}]}]),
                _chunk([{"type": "thinking", "thinking": [{"type": "text", "text": "..."}]}]),
                _chunk("The answer."),
                _chunk(None, finish_reason="stop", usage=_usage()),
            ]
        )
        chunks = list(provider._iter_stream(stream))
        reasoning = "".join(c.reasoning_delta for c in chunks)
        content = "".join(c.content_delta for c in chunks)
        assert reasoning == "hmm ..."
        assert content == "The answer."
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.completion_tokens == 5

    def test_tool_calls_survive_a_wrapped_chunk(self, provider: MistralProvider) -> None:
        chunk = _chunk(
            [{"type": "text", "text": "calling"}],
            tool_calls=[_tool_call_delta(name="bash", arguments='{"cmd": "ls"}')],
        )
        chunks = list(provider._iter_stream(iter([chunk])))
        assert chunks[0].content_delta == "calling"
        assert len(chunks[0].tool_call_deltas) == 1
        assert chunks[0].tool_call_deltas[0].name == "bash"

    def test_empty_choices_chunk_passes_through(self, provider: MistralProvider) -> None:
        chunk = SimpleNamespace(choices=[], usage=_usage())
        chunks = list(provider._iter_stream(iter([chunk])))
        assert len(chunks) == 1
        assert chunks[0].usage is not None

    def test_real_sdk_constructed_chunk_with_list_content(self, provider: MistralProvider) -> None:
        """The OpenAI SDK parses SSE bodies with UNCHECKED construction, so a
        Mistral thinking-phase delta arrives as a list of plain dicts on
        ``delta.content`` — drive one real ``ChatCompletionChunk`` through."""
        from openai._models import construct_type
        from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

        raw = {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mistral-large-4-0",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": "reasoning..."}],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
        chunk = construct_type(value=raw, type_=ChatCompletionChunk)
        assert isinstance(chunk.choices[0].delta.content, list)  # precondition
        chunks = list(provider._iter_stream(iter([chunk])))
        assert chunks[0].reasoning_delta == "reasoning..."
        assert chunks[0].content_delta == ""


# ---------------------------------------------------------------------------
# Registration / wiring
# ---------------------------------------------------------------------------


class TestProviderRegistration:
    def test_create_provider_returns_mistral_singleton(self) -> None:
        prov_1 = create_provider("mistral")
        prov_2 = create_provider("mistral")
        assert prov_1 is prov_2
        assert prov_1.provider_name == "mistral"
        assert isinstance(prov_1, MistralProvider)

    def test_incomplete_stream_error_is_retryable(self) -> None:
        assert "IncompleteStreamError" in create_provider("mistral").retryable_error_names

    def test_create_client_defaults_to_mistral_base_url(self) -> None:
        client = create_client("mistral", base_url="", api_key="mistral-test-key")
        assert MISTRAL_DEFAULT_BASE_URL.rstrip("/") in str(client.base_url)

    def test_create_client_reads_mistral_api_key_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The OpenAI SDK client reads only OPENAI_API_KEY; MISTRAL_API_KEY is
        # resolved by the factory and passed explicitly.
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("MISTRAL_API_KEY", "sk-mistral-env")
        client = create_client("mistral", base_url="", api_key="")
        assert str(client.api_key) == "sk-mistral-env"

    def test_create_client_explicit_key_beats_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MISTRAL_API_KEY", "sk-mistral-env")
        client = create_client("mistral", base_url="", api_key="sk-explicit")
        assert str(client.api_key) == "sk-explicit"

    def test_mistral_api_key_from_env_cleans_and_refuses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        assert mistral_api_key_from_env() is None
        monkeypatch.setenv("MISTRAL_API_KEY", "sk-ok")
        assert mistral_api_key_from_env() == "sk-ok"
        monkeypatch.setenv("MISTRAL_API_KEY", "sk" + chr(10))
        assert mistral_api_key_from_env() == "sk"
        monkeypatch.setenv("MISTRAL_API_KEY", "bad" + chr(1))
        with pytest.raises(ValueError, match="MISTRAL_API_KEY"):
            mistral_api_key_from_env()

    def test_list_known_models_returns_documented_set(self) -> None:
        known = list_known_models("mistral")
        assert "mistral-large" in known
        assert "mistral-small" in known
        assert "magistral-medium" in known
        assert "ministral-3" in known
        assert "voxtral-small" in known
        assert "codestral" in known

    def test_lookup_model_capabilities_resolves_known(self) -> None:
        caps = lookup_model_capabilities("mistral", "mistral-large-latest")
        assert caps is not None
        assert caps["context_window"] == 1_000_000
        assert caps["token_param"] == "max_tokens"

    def test_lookup_model_capabilities_returns_none_for_unknown(self) -> None:
        assert lookup_model_capabilities("mistral", "mistral-future-99") is None


# ---------------------------------------------------------------------------
# model_registry integration
# ---------------------------------------------------------------------------


class TestHostnameDetection:
    def _detect(self, base_url: str) -> str | None:
        result: dict[str, object] = {"context_window": None, "server_type": None}
        _detect_openai_compat(
            result, model_obj=None, model_id="mistral-large-latest", base_url=base_url
        )
        return result["server_type"]  # type: ignore[return-value]

    def test_api_mistral_ai_resolves_to_mistral(self) -> None:
        assert self._detect("https://api.mistral.ai/v1") == "mistral"

    def test_subdomain_mistral_ai_resolves_to_mistral(self) -> None:
        assert self._detect("https://eu.api.mistral.ai/v1") == "mistral"

    def test_lookalike_host_not_matched(self) -> None:
        assert self._detect("https://evil-mistral.ai/v1") != "mistral"
        assert self._detect("https://mistral.ai.attacker.com/v1") != "mistral"

    def test_unrelated_hostname_falls_through(self) -> None:
        assert self._detect("https://example.test/v1") == "openai-compatible"


class TestSelectBestModel:
    def test_prefers_large_over_small_and_magistral(self) -> None:
        ids = ["mistral-small-latest", "magistral-medium-latest", "mistral-large-latest"]
        assert _select_best_model(ids, "mistral") == "mistral-large-latest"

    def test_prefers_higher_dotted_version(self) -> None:
        ids = ["mistral-large-2512", "mistral-large-4-0"]
        assert _select_best_model(ids, "mistral") == "mistral-large-4-0"

    def test_medium_beats_small(self) -> None:
        ids = ["mistral-small-2603", "mistral-medium-3-5"]
        assert _select_best_model(ids, "mistral") == "mistral-medium-3-5"

    def test_falls_back_to_first_when_no_family_match(self) -> None:
        assert _select_best_model(["voxtral-small-latest", "codestral-latest"], "mistral") == (
            "voxtral-small-latest"
        )


class TestExtractContextWindow:
    def test_reads_static_table(self) -> None:
        model_obj = SimpleNamespace(id="mistral-large-latest")
        assert _extract_context_window(model_obj, "mistral") == 1_000_000

    def test_unknown_id_gets_default_window(self) -> None:
        model_obj = SimpleNamespace(id="mistral-future-99")
        assert _extract_context_window(model_obj, "mistral") == 128_000


# ---------------------------------------------------------------------------
# Effort ladder projection (chat lane)
# ---------------------------------------------------------------------------


class TestEffortLadder:
    def test_large_4_ladder_projects_through_flat_param(self) -> None:
        from turnstone.core.providers.effort_ladder import effort_ladder

        caps = lookup_mistral_capabilities("mistral-large-latest")
        ladder = {row["value"]: row["effective"] for row in effort_ladder("mistral", caps)}
        assert ladder["low"] == "low"
        assert ladder["medium"] == "medium"
        assert ladder["high"] == "high"
        # "max" snaps to the declared ceiling "high".
        assert ladder["max"] == "high"
        # "none" is not a Large 4 level: the param is omitted -> "default".
        assert ladder["none"] == "default"

    def test_small_4_none_is_a_real_rung(self) -> None:
        from turnstone.core.providers.effort_ladder import effort_ladder

        caps = lookup_mistral_capabilities("mistral-small-2603")
        ladder = {row["value"]: row["effective"] for row in effort_ladder("mistral", caps)}
        assert ladder["none"] == "none"
        assert ladder["xhigh"] == "xhigh"
