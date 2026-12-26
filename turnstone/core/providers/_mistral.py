"""Mistral provider — La Plateforme Chat Completions (``/v1/chat/completions``).

Mistral's Chat Completions API at ``https://api.mistral.ai/v1/chat/completions``
is OpenAI-compatible (see https://docs.mistral.ai/inference/conversations/chat-completion):
same ``messages`` / ``tools`` / ``tool_choice`` / SSE stream shapes, so this
adapter subclasses :class:`OpenAIChatCompletionsProvider` and the stock OpenAI
SDK client.  The differences that matter on the wire:

* **Token param.**  Mistral takes ``max_tokens``, not OpenAI's
  ``max_completion_tokens`` — every capability row sets
  ``token_param="max_tokens"`` (same posture as the Google adapter).
* **Reasoning effort.**  Reasoning models take a flat ``reasoning_effort``
  parameter — the exact name the chat lane's
  :func:`~turnstone.core.providers._openai_common.apply_temperature_and_effort`
  already sends, so declared rows just list their supported values.  The API-wide
  enum is ``none/minimal/low/medium/high/xhigh/max`` but each model accepts a
  subset: Mistral Large 4 only ``low/medium/high`` (default ``high``), Mistral
  Small 4 and Medium 3.5 the full enum including ``none``
  (docs.mistral.ai/inference/conversations/reasoning).
* **Thinking chunks.**  With reasoning on, ``delta.content`` during the thinking
  phase is a LIST of typed chunks — ``{"type": "thinking", "thinking": [{"type":
  "text", "text": ...}]}`` — switching to a plain string once the answer starts
  (``reasoning_effort="none"`` returns a plain string throughout).  The OpenAI
  SDK parses SSE bodies with unchecked construction, so the list arrives
  verbatim as plain dicts and the base iterator (which expects a string) would
  mis-handle it; :meth:`MistralProvider._iter_stream` normalizes each chunk
  first, routing thinking text to ``reasoning_delta`` and text to
  ``content_delta``.

Credentials come from ``MISTRAL_API_KEY`` (the SDK client is an OpenAI client,
which only reads ``OPENAI_API_KEY``, so the factory resolves
``MISTRAL_API_KEY`` itself — see :func:`mistral_api_key_from_env`).

A static :data:`MISTRAL_CAPABILITIES` table covers the GA chat model families
listed at docs.mistral.ai/models; ``-latest`` and dated aliases resolve through
the existing longest-prefix lookup.  Unknown ids fall to a conservative
:data:`_MISTRAL_DEFAULT`.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

from turnstone.core.http_headers import checked_header_value
from turnstone.core.providers._openai_chat import OpenAIChatCompletionsProvider
from turnstone.core.providers._protocol import (
    ModelCapabilities,
    StreamChunk,
    ToolCallDelta,
    _lookup_capabilities,
)

# Default endpoint used when no base_url is configured.
MISTRAL_DEFAULT_BASE_URL = "https://api.mistral.ai/v1"

# The credential variable Mistral documents.  The client is built on the
# OpenAI SDK, which reads only OPENAI_API_KEY, so this one is resolved by the
# factory and passed explicitly (see mistral_api_key_from_env).
MISTRAL_API_KEY_VARIABLE = "MISTRAL_API_KEY"


def mistral_api_key_from_env() -> str | None:
    """``MISTRAL_API_KEY`` as a header-safe string, or ``None`` when unset.

    A value that already fits a header is returned verbatim; one that does not
    (e.g. read from a file keeping its line break) follows the rule every key
    follows (:func:`~turnstone.core.http_headers.checked_header_value`) and raises
    :class:`~turnstone.core.http_headers.HeaderValueError` (a ``ValueError``)
    naming the variable.
    """
    value = os.environ.get(MISTRAL_API_KEY_VARIABLE, "")
    if not value:
        return None
    return checked_header_value(value, MISTRAL_API_KEY_VARIABLE)


# ---------------------------------------------------------------------------
# Capability table — GA chat models from docs.mistral.ai/models (Dec 2026).
#
# Every row sets token_param="max_tokens" (Mistral's output-length param) and
# server_parses_reasoning=True: the commercial endpoint segregates reasoning
# into its own "thinking" content chunks, so content never carries inline think
# tags and the inline tag scan stays off — the same rule applied to every known
# commercial lane (see test_commercial_lanes_declare_server_parses_reasoning).
# ---------------------------------------------------------------------------

# reasoning_effort values Mistral Large 4 accepts (docs: low/medium/high
# only; none/minimal/xhigh/max are NOT aliases — omitting the param means
# "high").  The ladder below only applies to Large 4, not to every model.
_MISTRAL_LARGE_EFFORTS: tuple[str, ...] = ("low", "medium", "high")

# The API-wide enum mistral-small-2603 and mistral-medium-3-5 accept,
# including "none" (thinking chunk omitted from the response).
_MISTRAL_FULL_EFFORTS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

MISTRAL_CAPABILITIES: dict[str, ModelCapabilities] = {
    # Mistral Large 4 (mistral-large-4 / mistral-large-4-0 / mistral-large-latest):
    # multimodal MoE, 1M context, vision encoder, function calling.
    "mistral-large": ModelCapabilities(
        context_window=1_000_000,
        max_output_tokens=128_000,
        supports_vision=True,
        token_param="max_tokens",
        reasoning_effort_values=_MISTRAL_LARGE_EFFORTS,
        default_reasoning_effort="high",
        server_parses_reasoning=True,
    ),
    # Mistral Small 4 (mistral-small-2603 / mistral-small-latest): hybrid
    # instruct/reasoning/coding, 256k context, image input, full effort enum.
    "mistral-small": ModelCapabilities(
        context_window=256_000,
        supports_vision=True,
        token_param="max_tokens",
        reasoning_effort_values=_MISTRAL_FULL_EFFORTS,
        server_parses_reasoning=True,
    ),
    # Mistral Medium 3.5 (mistral-medium-3-5 / mistral-medium-latest):
    # 256k context, adjustable reasoning (deprecated Oct 2026, still served).
    "mistral-medium": ModelCapabilities(
        context_window=256_000,
        token_param="max_tokens",
        reasoning_effort_values=_MISTRAL_FULL_EFFORTS,
        server_parses_reasoning=True,
    ),
    # Magistral Medium (magistral-medium / magistral-medium-latest): native
    # reasoning model, 256k context.  Always reasons — no reasoning_effort
    # lever documented, so none is declared.
    "magistral-medium": ModelCapabilities(
        context_window=256_000,
        token_param="max_tokens",
        server_parses_reasoning=True,
    ),
    # Magistral Small (magistral-small / magistral-small-latest): 40k context.
    "magistral-small": ModelCapabilities(
        context_window=40_960,
        token_param="max_tokens",
        server_parses_reasoning=True,
    ),
    # Ministral 3 family (ministral-3 / ministral-3-3b / -8b / -14b): compact
    # text+vision models, 256k context.
    "ministral-3": ModelCapabilities(
        context_window=256_000,
        supports_vision=True,
        token_param="max_tokens",
        server_parses_reasoning=True,
    ),
    # Voxtral Small (voxtral-small / voxtral-small-latest): audio-input model,
    # 32k context (up to ~30 min of audio).
    "voxtral-small": ModelCapabilities(
        context_window=32_000,
        supports_audio_input=True,
        token_param="max_tokens",
        server_parses_reasoning=True,
    ),
    # Codestral (codestral-2508 / codestral-latest): coding model, 256k
    # context (deprecated Nov 2026, retiring Dec 2026).
    "codestral": ModelCapabilities(
        context_window=256_000,
        token_param="max_tokens",
        server_parses_reasoning=True,
    ),
}

# Conservative default for unknown / family-alias model ids.  Capabilities
# the caller cannot verify without a live call (vision, audio input, effort
# control) stay off; if the API rejects a request, the error surfaces to the
# caller directly.
_MISTRAL_DEFAULT = ModelCapabilities(
    context_window=128_000,
    token_param="max_tokens",
    server_parses_reasoning=True,
)


def lookup_mistral_capabilities(model: str) -> ModelCapabilities:
    """Find capabilities for *model* by longest prefix match."""
    return _lookup_capabilities(model, MISTRAL_CAPABILITIES, _MISTRAL_DEFAULT)


# ---------------------------------------------------------------------------
# Streaming normalization — Mistral "thinking" chunks
# ---------------------------------------------------------------------------


def _split_content_chunks(content: list[Any]) -> tuple[str, str]:
    """Split a chunk-list ``delta.content`` into ``(text, thinking)``.

    During the thinking phase Mistral streams ``content`` as a list of typed
    chunks: ``{"type": "thinking", "thinking": [{"type": "text", "text": ...}]}``
    for the reasoning trace and ``{"type": "text", "text": ...}`` for the
    answer (a single delta can carry both at the transition).  Once thinking
    ends, ``content`` is a plain string.  Non-text chunks (images, references)
    carry no text lane and are dropped here.
    """
    texts: list[str] = []
    thinking: list[str] = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
        if kind == "text":
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                texts.append(text)
        elif kind == "thinking":
            inner = (
                part.get("thinking") if isinstance(part, dict) else getattr(part, "thinking", None)
            )
            for item in inner or []:
                text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if isinstance(text, str):
                    thinking.append(text)
                elif isinstance(item, str):
                    thinking.append(item)
    return "".join(texts), "".join(thinking)


class _DeltaView:
    """Proxy over a raw SDK delta whose list content was split.

    ``content`` returns the text part as a plain string; the thinking part
    rides ``reasoning_content`` so the base iterator's ``_reasoning_text``
    picks it up as ``reasoning_delta`` (its ``reasoning`` attribute is kept
    ``None`` so the normalized text is not shadowed).  Every other
    attribute delegates to the raw delta.
    """

    def __init__(self, delta: Any, content: str, thinking: str) -> None:
        self._delta = delta
        self._content = content
        self._thinking = thinking

    @property
    def content(self) -> str:
        return self._content

    @property
    def reasoning(self) -> None:
        return None

    @property
    def reasoning_content(self) -> str:
        return self._thinking

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delta, name)


class _ChoiceView:
    """Proxy over a raw choice whose delta is a :class:`_DeltaView`."""

    def __init__(self, choice: Any, delta: _DeltaView) -> None:
        self._choice = choice
        self._delta = delta

    @property
    def delta(self) -> _DeltaView:
        return self._delta

    def __getattr__(self, name: str) -> Any:
        return getattr(self._choice, name)


class _ChunkView:
    """Proxy over a raw stream chunk with a normalized first choice."""

    def __init__(self, chunk: Any, content: str, thinking: str) -> None:
        self._chunk = chunk
        choice = chunk.choices[0]
        self._choice_view = _ChoiceView(choice, _DeltaView(choice.delta, content, thinking))

    @property
    def choices(self) -> list[_ChoiceView]:
        return [self._choice_view]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chunk, name)


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class MistralProvider(OpenAIChatCompletionsProvider):
    """Provider for Mistral La Plateforme models via Chat Completions.

    Subclasses :class:`OpenAIChatCompletionsProvider`; adds the capability
    table and normalizes Mistral's list-shaped ``delta.content`` (thinking
    chunks) before the base iterator sees it.  See the module docstring.
    """

    @property
    def provider_name(self) -> str:
        return "mistral"

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return lookup_mistral_capabilities(model)

    def _iter_stream(
        self,
        stream: Any,
        *,
        finish_reason_optional: bool = False,
        prompt_tokens_cumulative: bool = False,
        on_tool_call_delta: Callable[[ToolCallDelta, Any], None] | None = None,
    ) -> Iterator[StreamChunk]:
        """Normalize list-shaped ``delta.content`` then delegate to the base.

        Chunks whose ``delta.content`` is a plain string (the answer phase,
        non-reasoning models, tool-call-only chunks) pass through untouched;
        only thinking-phase chunks are wrapped in a :class:`_ChunkView`.
        """

        def _normalized() -> Iterator[Any]:
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    yield chunk
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if not isinstance(content, list):
                    yield chunk
                    continue
                text, thinking = _split_content_chunks(content)
                yield _ChunkView(chunk, text, thinking)

        yield from super()._iter_stream(
            _normalized(),
            finish_reason_optional=finish_reason_optional,
            prompt_tokens_cumulative=prompt_tokens_cumulative,
            on_tool_call_delta=on_tool_call_delta,
        )
