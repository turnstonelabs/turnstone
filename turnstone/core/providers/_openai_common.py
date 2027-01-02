"""Shared helpers for OpenAI-family providers (Chat Completions & Responses).

Capability table, temperature/reasoning gating, cache retention, citation
formatting, and message sanitisation live here so both
``OpenAIChatCompletionsProvider`` and ``OpenAIResponsesProvider`` stay DRY.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import structlog

from turnstone.core.attachments import safe_attachment_label
from turnstone.core.lowering import CANCELLED_TOOL_RESULT
from turnstone.core.providers._protocol import (
    IncompleteStreamError,
    ModelCapabilities,
    ProviderResponseError,
    UsageInfo,
    _lookup_capabilities,
    _match_capability_row,
    flat_effort_suppressed,
    resolve_reasoning_effort,
)

log = structlog.get_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from turnstone.core.providers._protocol import StreamChunk


def iter_with_cleanup(chunks: Iterator[StreamChunk], stream: Any) -> Iterator[StreamChunk]:
    """Close the SDK stream when normalized iteration ends or is interrupted."""
    try:
        yield from chunks
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            # Cleanup must preserve the original stream or callback failure.
            with suppress(Exception):
                close()


def format_refusal(text: str) -> str:
    """Keep refusals visible across OpenAI-family streaming and terminal payloads."""
    return f"[Refused: {text}]"


_UPSTREAM_ERROR_BODY_MAX_BYTES = 4096
_INVALID_UPSTREAM_ERROR_BODY = "<JSON response did not contain a valid error object>"
_UPSTREAM_RATE_LIMIT_CODES = frozenset(
    {"rate_limit_exceeded", "rate_limit_error", "too_many_requests"}
)
_UPSTREAM_TRANSIENT_CODES = frozenset(
    {"server_error", "internal_server_error", "overloaded_error", "service_unavailable"}
)


class UpstreamResponseError(ProviderResponseError):
    """An OpenAI-compatible endpoint returned JSON instead of an SSE stream."""

    def __init__(
        self,
        *,
        status_code: int,
        content_type: str,
        body: str,
        code: str = "",
        error_type: str = "",
        upstream_status_code: int | None = None,
    ) -> None:
        self.status_code = status_code
        self.content_type = content_type
        self.body = body
        self.code = code
        self.error_type = error_type
        self.upstream_status_code = upstream_status_code
        super().__init__(
            f"backend returned HTTP {status_code} {content_type} instead of an event stream: {body}"
        )


class UpstreamRateLimitError(UpstreamResponseError):
    """A JSON-under-200 response reported a retryable rate limit."""


class UpstreamTransientError(UpstreamResponseError):
    """A JSON-under-200 response reported a retryable server failure."""


def _read_response_prefix(response: Any) -> tuple[bytes, bool]:
    """Read at most one byte beyond the diagnostic cap."""
    captured = bytearray()
    for chunk in response.iter_bytes(chunk_size=_UPSTREAM_ERROR_BODY_MAX_BYTES + 1):
        remaining = _UPSTREAM_ERROR_BODY_MAX_BYTES + 1 - len(captured)
        if remaining <= 0:
            break
        captured.extend(chunk[:remaining])
        if len(captured) > _UPSTREAM_ERROR_BODY_MAX_BYTES:
            return bytes(captured[:_UPSTREAM_ERROR_BODY_MAX_BYTES]), True
    return bytes(captured), False


def _non_blank_string(value: Any) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _embedded_status_code(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    return None


def _extract_upstream_error(
    raw_body: bytes, *, truncated: bool
) -> tuple[str, str, str, int | None]:
    """Return a safe error-only body plus classification fields.

    Successful, ambiguous, truncated, and unparsable JSON fails closed: only a
    non-empty ``error`` string or an error object with a standard identifying
    field may enter diagnostics.  Sibling completion output is never copied.
    """
    if truncated:
        return _INVALID_UPSTREAM_ERROR_BODY, "", "", None
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, TypeError, ValueError, RecursionError):
        return _INVALID_UPSTREAM_ERROR_BODY, "", "", None
    if not isinstance(payload, dict):
        return _INVALID_UPSTREAM_ERROR_BODY, "", "", None

    error = payload.get("error")
    top_code = _non_blank_string(payload.get("code"))
    top_type = _non_blank_string(payload.get("type"))
    top_status = _embedded_status_code(payload.get("status_code"))
    if isinstance(error, str):
        message = error.strip()
        if not message:
            return _INVALID_UPSTREAM_ERROR_BODY, "", "", None
        safe_payload: dict[str, Any] = {"error": message}
        if top_code:
            safe_payload["code"] = top_code
        if top_type and top_type != "error":
            safe_payload["type"] = top_type
        if top_status is not None:
            safe_payload["status_code"] = top_status
        return (
            json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":")),
            top_code,
            top_type,
            top_status,
        )
    if not isinstance(error, dict):
        return _INVALID_UPSTREAM_ERROR_BODY, "", "", None

    message = _non_blank_string(error.get("message"))
    nested_code = _non_blank_string(error.get("code"))
    nested_type = _non_blank_string(error.get("type"))
    nested_status = _embedded_status_code(error.get("status_code"))
    if not (message or nested_code or nested_type or nested_status is not None):
        return _INVALID_UPSTREAM_ERROR_BODY, "", "", None
    code = nested_code or top_code
    error_type = nested_type or top_type
    upstream_status = nested_status or top_status

    safe_error: dict[str, Any] = {}
    if message:
        safe_error["message"] = message
    if error_type:
        safe_error["type"] = error_type
    if code:
        safe_error["code"] = code
    param = error.get("param")
    if isinstance(param, str):
        safe_error["param"] = param
    if upstream_status is not None:
        safe_error["status_code"] = upstream_status
    return (
        json.dumps({"error": safe_error}, ensure_ascii=False, separators=(",", ":")),
        code,
        error_type,
        upstream_status,
    )


def _upstream_error_class(
    code: str, error_type: str, upstream_status: int | None
) -> type[UpstreamResponseError]:
    identifiers = {value.casefold() for value in (code, error_type) if value}
    if upstream_status == 429 or identifiers & _UPSTREAM_RATE_LIMIT_CODES:
        return UpstreamRateLimitError
    if (
        upstream_status is not None and 500 <= upstream_status <= 599
    ) or identifiers & _UPSTREAM_TRANSIENT_CODES:
        return UpstreamTransientError
    return UpstreamResponseError


def reject_non_stream_response(stream: Any, *, cancel_ref: Any = None) -> None:
    """Surface a JSON response before Turnstone arms an SDK stream.

    The SDK raises real HTTP 4xx/5xx responses before returning ``stream``.  A
    compatibility endpoint can instead acknowledge the request with HTTP 200
    while returning ``application/json``; without this guard the SDK exposes an
    empty iterator and Turnstone later reports a misleading stream failure.
    """
    response = getattr(stream, "response", None)
    headers = getattr(response, "headers", None)
    if response is None or headers is None:
        return
    raw_content_type = headers.get("content-type", "")
    if not isinstance(raw_content_type, str):
        return
    content_type = raw_content_type.partition(";")[0].strip().lower()
    if content_type != "application/json" and not content_type.endswith("+json"):
        return

    register = getattr(cancel_ref, "register_cancel_handle", None)
    unregister = getattr(cancel_ref, "unregister_cancel_handle", None)
    cancellation_registered = False
    try:
        if callable(register) and callable(unregister):
            register(stream)
            cancellation_registered = True
        raw_body, truncated = _read_response_prefix(response)
    except Exception as exc:
        raise IncompleteStreamError(
            "backend returned JSON instead of an event stream, but reading the "
            f"response body failed ({type(exc).__name__})"
        ) from exc
    finally:
        try:
            stream.close()
        except Exception:
            log.debug("openai.stream.invalid_response_close_failed", exc_info=True)
        if cancellation_registered and callable(unregister):
            try:
                unregister(stream)
            except Exception:
                log.debug("openai.stream.cancel_handle_unregister_failed", exc_info=True)

    body, code, error_type, upstream_status = _extract_upstream_error(raw_body, truncated=truncated)
    status_code = getattr(response, "status_code", 0)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        status_code = 0
    error_class = _upstream_error_class(code, error_type, upstream_status)
    raise error_class(
        status_code=status_code,
        content_type=content_type,
        body=body,
        code=code,
        error_type=error_type,
        upstream_status_code=upstream_status,
    )


# ---------------------------------------------------------------------------
# Model capability table
# ---------------------------------------------------------------------------

# Table floor: gpt-5.4 (2026-07 pruning) — the o-series and the GPT-5 rows
# before it were dropped.  OpenAI has retired most of those ids, and a
# request for a retired one fails there whatever this table says.  As of
# 2027-01, gpt-5.1, gpt-5.2, gpt-5.2-pro and gpt-5.3-codex are still
# served, without a row.
#
# An unlisted id runs on the row whose name it extends with a dash, or else
# on OPENAI_DEFAULT (generic caps: temperature sent, no declared effort
# vocabulary); an operator pinning one declares the contract on the model
# definition's capabilities JSON or moves to a current model.  The registry
# logs such an id unless it is a dated snapshot (``borrowed_openai_row``),
# so a model that shares another's values needs an entry too.
OPENAI_CAPABILITIES: dict[str, ModelCapabilities] = {
    # GPT-5.4 — 1M context window, native tool search
    "gpt-5.4": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh"),
        default_reasoning_effort="none",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
    ),
    # GPT-5.4 pro — always-reasoning, 1M context, native tool search
    "gpt-5.4-pro": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("medium", "high", "xhigh"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
    ),
    # GPT-5.5 — 1M context, native tool search, stronger agentic/tool use.
    # Unlike 5.1-5.4 (default none), 5.5 defaults to MEDIUM reasoning per
    # developers.openai.com/api/docs/guides/latest-model (2026-07 check).
    "gpt-5.5": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
    ),
    # GPT-5.5 pro — always-reasoning, 1M context, native tool search
    "gpt-5.5-pro": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("medium", "high", "xhigh"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
    ),
    # GPT-5.6 (Sol / Terra / Luna) — released 2026-07-09.  The bare
    # "gpt-5.6" alias routes to Sol, so its row and Sol's are the same.  Every
    # tier supports the family reasoning ladder through "max", output
    # verbosity, and reasoning.mode="pro"; there is no separate gpt-5.6-pro
    # model.  Default effort is "medium" and temperature is accepted only when
    # effort="none".
    "gpt-5.6": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-5.6 Sol — the model behind the bare alias.
    "gpt-5.6-sol": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-5.6 Terra — balanced intelligence/cost tier.
    "gpt-5.6-terra": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-5.6 Luna — cost-sensitive, high-volume tier.
    "gpt-5.6-luna": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6 Astra — Responses is required for tool calling. Reasoning cannot
    # be disabled, and sampling parameters are rejected at every effort level.
    # An unspecified effort stays server-selected.
    "gpt-6-astra": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("low", "medium", "high", "xhigh", "max"),
        supports_reasoning_config_updates=True,
        supports_web_search=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_mid_conversation_system=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6 Sol — the GPT-6 tier for demanding reasoning.  Unlike Astra it
    # accepts effort "none" (default "medium"), and like GPT-5.6 it takes
    # sampling parameters only when reasoning is explicitly off.  Chat
    # Completions allows function calling only at "none"; this lane always
    # uses Responses.  Native mid-conversation system messages are not
    # documented for this tier, so operator turns keep the fold path.
    "gpt-6-sol": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6 Luna — the high-volume GPT-6 tier; same wire contract as Sol.
    "gpt-6-luna": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6.1 Sol — the newer Sol model.  Its dotted id prefix-matches no
    # gpt-6 row, so it needs its own.  Like Astra it cannot disable reasoning
    # (no "none" level) and rejects sampling parameters at every effort level;
    # unlike Astra its documented default effort is "medium".  Native
    # mid-conversation system messages are not documented for this model, so
    # operator turns keep the fold path.
    "gpt-6.1-sol": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6.1 Terra — the gpt-6-sol surface (above): effort "none" included,
    # and sampling parameters only there.  One thing differs: the model obeys
    # system messages within the conversation (checked live, the docs don't
    # say), so operator turns go out as such.
    "gpt-6.1-terra": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        reasoning_effort_values=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_mid_conversation_system=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6.2 Astra — the gpt-6-astra surface (above), and the row names the
    # default effort, "medium" (checked live, the docs don't say).  Two
    # documented changes begin with GPT-6.2:
    #   * top-level ``instructions`` come after ``input`` and are never cached
    #     -- this lane sends none, for any model (``_build_kwargs``).
    #   * replayed reasoning is dropped, without an error, once something
    #     before it has changed.  On the fold path every load of a conversation
    #     is such a change, because the operator fence's token is new each time,
    #     so these rows need system messages within the conversation.  A
    #     shared workstream loses the reasoning at a load all the same, because
    #     the token of its sender labels is new then too.
    "gpt-6.2-astra": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_web_search=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_mid_conversation_system=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6.2 Sol — the gpt-6.1-sol surface (above) plus system messages within
    # the conversation (checked live, like the default effort).  Both changes
    # that begin with GPT-6.2 (above) apply.
    "gpt-6.2-sol": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_mid_conversation_system=True,
        supports_verbosity=True,
        supports_pro_mode=True,
    ),
    # GPT-6.3 Astra — the gpt-6-astra surface (above) without pro mode, which
    # is a 400 on this model, and with the documented default effort "medium".
    # Both changes that begin with GPT-6.2 (above) apply.
    "gpt-6.3-astra": ModelCapabilities(
        context_window=1050000,
        max_output_tokens=128000,
        supports_temperature=False,
        reasoning_effort_values=("low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        supports_reasoning_config_updates=True,
        supports_web_search=True,
        supports_tool_search=True,
        supports_vision=True,
        supports_pdf=True,
        supports_reasoning_replay=True,
        supports_mid_conversation_system=True,
        supports_verbosity=True,
    ),
    # Search models — always search on every request, no reasoning_effort
    "gpt-5-search-api": ModelCapabilities(
        context_window=400000,
        max_output_tokens=128000,
        supports_temperature=False,
        supports_web_search=True,
        reasoning_effort_values=(),
        supports_vision=True,
        supports_pdf=True,
    ),
    # Audio models — not chat/session models; used only as STT/TTS roles via
    # the /v1/audio/transcriptions and /v1/audio/speech endpoints.
    "whisper-1": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_transcription=True,
    ),
    "gpt-4o-transcribe": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_transcription=True,
    ),
    "gpt-4o-transcribe-diarize": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_transcription=True,
    ),
    "gpt-4o-mini-transcribe": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_transcription=True,
    ),
    "tts-1": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_speech_synthesis=True,
    ),
    "tts-1-hd": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_speech_synthesis=True,
    ),
    "gpt-4o-mini-tts": ModelCapabilities(
        supports_temperature=False,
        supports_tools=False,
        supports_speech_synthesis=True,
    ),
}

# The commercial endpoint segregates reasoning natively (Responses
# reasoning items / ``reasoning_content``) — content never carries inline
# think tags, so the inline tag scan is off for every entry, known or
# defaulted, as ONE rule applied to the whole table (a per-entry flag
# would be forgotten on the next model row).  The compat default below is
# deliberately NOT covered: local checkpoints are exactly the
# passthrough dialect the scan exists for.
OPENAI_CAPABILITIES = {
    name: replace(caps, server_parses_reasoning=True) for name, caps in OPENAI_CAPABILITIES.items()
}

# Default for unknown models on the commercial lane.
OPENAI_DEFAULT = ModelCapabilities(server_parses_reasoning=True)

# The ``openai-compatible`` lane (either API surface) never consults the
# commercial table above: a local server serves whatever the operator
# named it (vLLM ``--served-model-name`` is a free string), so a prefix
# collision with a cloud model id ("gpt-5.5-my-finetune", "o3-distill")
# would inherit that model's sampling and effort contract, none of which
# holds for the box actually serving the name.  Every local model gets
# the plain dataclass defaults plus ``effort_passthrough`` — the session
# effort knob is forwarded verbatim on the flat ``reasoning_effort``
# param (the documented compat field; tolerant servers ignore it, vLLM
# maps it into the template where supported) unless the operator
# declares ``reasoning_effort_values`` (then the ordinal snap applies)
# or an ``effort_param`` (then the template channel claims the value
# and the flat param is suppressed).  Everything else is declared on
# the model definition (capabilities JSON + server_compat), mirroring
# ``_ANTHROPIC_COMPAT_DEFAULT`` and ``lookup_model_capabilities``'s
# "no static table for local models" contract.
OPENAI_COMPAT_DEFAULT = ModelCapabilities(effort_passthrough=True)


def lookup_openai_capabilities(model: str) -> ModelCapabilities:
    """Find capabilities for *model* by longest prefix match."""
    return _lookup_capabilities(model, OPENAI_CAPABILITIES, OPENAI_DEFAULT)


_SNAPSHOT_DATE = re.compile(r"-\d{4}-\d{2}-\d{2}")


def borrowed_openai_row(model: str) -> str | None:
    """The row *model* borrows, "default" if no row matches, ``None`` if it has its own.

    The dated snapshot of a listed model (``gpt-5.5-2026-04-23``) is that
    model.  Any other ending (``gpt-5.4-99b``) names a different one, which the
    row may not fit.  So a model that shares another's values, as
    ``gpt-5.6-sol`` does, is listed too.  A deployment's own ending isn't
    expected here: a definition with another address than OpenAI's leaves the
    ``openai`` provider (``model_registry._resolve_openai_provider``).
    """
    row = _match_capability_row(model, OPENAI_CAPABILITIES)
    if not row:
        return "default"
    return None if model == row or _SNAPSHOT_DATE.fullmatch(model, len(row)) else row


# ---------------------------------------------------------------------------
# Temperature and reasoning effort gating
# ---------------------------------------------------------------------------


def apply_temperature(
    kwargs: dict[str, Any],
    caps: ModelCapabilities,
    temperature: float | None,
    reasoning_effort: str | None,
) -> None:
    """Conditionally add temperature to *kwargs*.

    - ``None`` temperature is never written: the request omits the field
      so the SERVER default applies.  House rule: code never pins a
      temperature — a Python-level constant here would silently re-pin
      every lane that deliberately left it unresolved.
    - Models with ``supports_temperature=False`` (GPT-5 base, O-series)
      never receive temperature.
    - Models that list ``"none"`` in their effort values (GPT-5.1/5.2)
      only receive temperature when reasoning is EXPLICITLY off.  An
      unset effort (``None``/empty) leaves the server default in charge,
      which may have reasoning active (gpt-5.5/5.6 default medium) — so
      unset skips temperature too.
    """
    if temperature is None:
        return
    if not caps.supports_temperature:
        return
    if "none" in caps.reasoning_effort_values and reasoning_effort != "none":
        return  # Skip temperature unless reasoning is explicitly off
    kwargs["temperature"] = temperature


def apply_temperature_and_effort(
    kwargs: dict[str, Any],
    caps: ModelCapabilities,
    temperature: float | None,
    reasoning_effort: str | None,
) -> None:
    """Conditionally add temperature and reasoning_effort to *kwargs*.

    Chat Completions API version — reasoning effort is a flat parameter,
    suppressed when a declared ``caps.effort_param`` claims the
    chat-template channel instead (see ``flat_effort_suppressed`` for the
    rationale; the effort-ladder projection shares the same predicate).
    """
    apply_temperature(kwargs, caps, temperature, reasoning_effort)
    if flat_effort_suppressed(caps):
        return
    effort = resolve_reasoning_effort(caps, reasoning_effort)
    if effort:
        kwargs["reasoning_effort"] = effort


# ---------------------------------------------------------------------------
# Speed and cache lifetime (OpenAI's own API)
# ---------------------------------------------------------------------------

# The values of the operator-declared ``service_tier`` / ``prompt_cache_ttl``
# capability fields.  Which model takes which is OpenAI's to say: a value from
# here goes out for every model, and a refusal reaches the operator.
SERVICE_TIERS: frozenset[str] = frozenset({"default", "fast", "ultrafast"})
PROMPT_CACHE_TTLS: frozenset[str] = frozenset({"30m", "12h"})


def _declared_value(name: str, value: str, known: frozenset[str]) -> str:
    """The operator's *value* for the capability field *name*, or ``""``.

    A value outside *known* is dropped with a warning (an operator typo must
    not 400 every request).
    """
    if value == "" or (isinstance(value, str) and value in known):
        return value
    log.warning(f"openai.responses: ignoring unknown {name}", value=value, expected=sorted(known))
    return ""


def apply_service_tier(kwargs: dict[str, Any], caps: ModelCapabilities) -> None:
    """Send the operator's speed; without one, the OpenAI project's setting applies."""
    tier = _declared_value("service_tier", caps.service_tier, SERVICE_TIERS)
    if tier:
        kwargs["service_tier"] = tier


def apply_cache_retention(kwargs: dict[str, Any], model: str, caps: ModelCapabilities) -> None:
    """Configure the prompt-cache lifetime: the operator's, else the one for the model.

    GPT-5.6 and the GPT-6 family, point releases such as ``gpt-6.1-sol``
    included, replace the deprecated ``prompt_cache_retention`` field with
    ``prompt_cache_options.ttl``, and get its default, 30 minutes.  Earlier
    GPT-5 models retain the 24-hour policy.  The operator's lifetime only goes
    with the newer field, so for an earlier model it replaces that policy, and
    OpenAI refuses the request.
    """
    ttl = _declared_value("prompt_cache_ttl", caps.prompt_cache_ttl, PROMPT_CACHE_TTLS)
    if not ttl and model.startswith(("gpt-5.6", "gpt-6")):
        ttl = "30m"
    if ttl:
        kwargs["prompt_cache_options"] = {"ttl": ttl}
    elif model.startswith("gpt-5"):
        kwargs["prompt_cache_retention"] = "24h"


# ---------------------------------------------------------------------------
# Output verbosity + reasoning mode (Responses API)
# ---------------------------------------------------------------------------

# Known-good enum values for the operator-declared ``verbosity`` /
# ``reasoning_mode`` capability fields.  These arrive from the
# model-definition capabilities JSON via
# ``ChatSession._resolve_capabilities`` — a field-name-filtered
# ``dataclasses.replace`` that does NOT validate values — so an operator
# typo would otherwise ride straight to the wire and 400 every request.
# The emission sites drop unknown values with a warning instead, mirroring
# how ``model_registry`` clamps out-of-range temperature / max_tokens.
VERBOSITY_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
REASONING_MODES: frozenset[str] = frozenset({"standard", "pro"})


def apply_verbosity(kwargs: dict[str, Any], caps: ModelCapabilities) -> None:
    """Set Responses-API output verbosity when the operator declared one.

    ``verbosity`` (``"low"``/``"medium"``/``"high"``) is the GPT-5 family's
    output-length lever, distinct from reasoning effort (you can ask for a
    terse answer at high reasoning).  It is Responses-API-specific and nests
    under ``text.verbosity`` — a top-level ``verbosity`` field 400s there —
    so Turnstone emits it on this lane only.  ``supports_verbosity`` is the
    static capability; ``caps.verbosity`` is the operator-declared value
    (model-definition capabilities JSON), ``""`` = omit.  An unset value, or
    one on a model that doesn't support it, is silently omitted (matching
    ``apply_temperature``); a value outside ``VERBOSITY_LEVELS`` is dropped
    with a warning (an operator typo must not 400 every request).
    """
    if not caps.supports_verbosity or caps.verbosity == "":
        return
    if not isinstance(caps.verbosity, str):
        log.warning(
            "openai.responses: ignoring non-string verbosity",
            value=caps.verbosity,
            expected=sorted(VERBOSITY_LEVELS),
        )
        return
    if caps.verbosity not in VERBOSITY_LEVELS:
        log.warning(
            "openai.responses: ignoring unknown verbosity",
            value=caps.verbosity,
            expected=sorted(VERBOSITY_LEVELS),
        )
        return
    kwargs.setdefault("text", {})["verbosity"] = caps.verbosity


# ---------------------------------------------------------------------------
# Tool search (native deferred loading)
# ---------------------------------------------------------------------------


def resolve_server_side_tools(caps: ModelCapabilities) -> list[str]:
    """Return the effective server-side tool list for *caps*.

    Merges the explicit ``server_side_tools`` tuple with the legacy
    ``supports_web_search`` boolean so existing capability rows that
    only set the flag continue to inject ``{"type": "web_search"}``
    on the Responses surface without an explicit tuple entry.

    Returns a fresh list; callers are free to mutate it.
    """
    effective: list[str] = list(caps.server_side_tools)
    if caps.supports_web_search and "web_search" not in effective:
        effective.append("web_search")
    return effective


def apply_tool_search(
    caps: ModelCapabilities,
    tools: list[dict[str, Any]] | None,
    deferred_names: frozenset[str] | None = None,
) -> list[dict[str, Any]] | None:
    """Mark client tools with ``defer_loading: true`` when search is enabled.

    This adds only loading metadata. The Responses adapter adds the hosted
    search tool separately during conversion to its native tool shape.
    """
    if not caps.supports_tool_search or not deferred_names or not tools:
        return tools
    result = []
    for tool in tools:
        name = tool.get("function", {}).get("name", "")
        if name in deferred_names:
            result.append({**tool, "defer_loading": True})
        else:
            result.append(tool)
    return result


# ---------------------------------------------------------------------------
# Citation formatting
# ---------------------------------------------------------------------------


def format_citations(content: str, annotations: list[Any]) -> str:
    """Append url_citation sources as footnotes at the end of the content."""
    seen_urls: set[str] = set()
    sources: list[str] = []
    for ann in annotations:
        ann_type = getattr(ann, "type", None)
        if ann_type == "url_citation":
            title: str = ""
            url: str = ""
            citation = getattr(ann, "url_citation", None)
            if citation is not None:
                # Chat Completions API: nested url_citation object
                title = getattr(citation, "title", "") or ""
                url = getattr(citation, "url", "") or ""
            elif hasattr(ann, "url") and isinstance(getattr(ann, "url", None), str):
                # Responses API: attributes directly on the annotation
                title = getattr(ann, "title", "") or ""
                url = getattr(ann, "url", "") or ""
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append(f"[{title}]({url})" if title else url)
    if sources:
        content += "\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)
    return content


# ---------------------------------------------------------------------------
# Message sanitisation (Chat Completions specific but shared for compat)
# ---------------------------------------------------------------------------


def _escape_attr(value: str) -> str:
    """Minimal XML-attribute escape — prevents quote-break injection."""
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def format_document_wrapper(name: str, mime: str, data: str) -> str:
    """Produce the ``<document>...</document>`` wrapper used by non-Anthropic
    providers that lack a native document block.

    Attribute values are escaped.  A literal ``</document>`` appearing in
    ``data`` is neutralized so the model can't be tricked into ending the
    document region early via attacker-controlled payloads.
    """
    safe_name = _escape_attr(name or "")
    safe_mime = _escape_attr(mime or "text/plain")
    safe_data = (data or "").replace("</document>", "<\\/document>")
    return f'<document name="{safe_name}" media_type="{safe_mime}">\n{safe_data}\n</document>'


def inline_document_parts(parts: list[Any], *, skip_pdf_inline: bool = False) -> list[Any]:
    """Rewrite internal ``document`` content parts as text parts.

    OpenAI Chat Completions and the Google OpenAI-compat endpoint do not
    accept a native ``document`` block type, so we wrap the text payload
    in an escaped delimiter and emit it as a plain text part.  Other
    part types pass through unchanged.

    ``skip_pdf_inline`` leaves ``application/pdf`` document parts untouched so a
    downstream translator that *does* have a native PDF block (the Responses
    lane's :func:`~turnstone.core.providers._openai_responses.convert_content_parts`
    ``input_file``) can emit it.  Without it the PDF would be replaced by an
    unsupported-placeholder here, before the native translator ever runs —
    silently killing the native path.
    """
    out: list[Any] = []
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "document":
            d = part.get("document", {})
            if d.get("media_type") == "application/pdf":
                if skip_pdf_inline:
                    # A downstream lane emits the native PDF block; pass through.
                    out.append(part)
                    continue
                # This lane (OpenAI Chat / Google compat / local servers) has no
                # native PDF block and ``data`` is base64 — text-wrapping it would
                # emit garbage.  Surface a placeholder; the capability-gated
                # fallback (rasterize / text-extract) replaces it upstream.
                out.append(
                    {
                        "type": "text",
                        "text": (
                            "[PDF attachment "
                            f"'{safe_attachment_label(d.get('name'), default='document.pdf')}' "
                            "— not supported by this model]"
                        ),
                    }
                )
            else:
                out.append(
                    {
                        "type": "text",
                        "text": format_document_wrapper(
                            d.get("name", ""),
                            d.get("media_type", "text/plain"),
                            d.get("data", ""),
                        ),
                    }
                )
        else:
            out.append(part)
    return out


def _inline_documents_in_message(
    msg: dict[str, Any], *, skip_pdf_inline: bool = False
) -> dict[str, Any]:
    """Return ``msg`` with any list-type content's ``document`` parts inlined."""
    content = msg.get("content")
    if isinstance(content, list):
        return {
            **msg,
            "content": inline_document_parts(content, skip_pdf_inline=skip_pdf_inline),
        }
    return msg


def sanitize_messages(
    messages: list[dict[str, Any]],
    *,
    skip_pdf_inline: bool = False,
) -> list[dict[str, Any]]:
    """Sanitize messages for OpenAI-compatible APIs.

    Mostly format translation (the ``C`` layer): orphaned *real-id* tool_calls
    are synthesized upstream by
    :func:`turnstone.core.lowering.repair_wire_messages`, so by here every
    real-id tool_call already has a result.  This pass:

    1. Drops internal sibling keys (``_*``) and the neutral ``is_error`` flag
       (no equivalent on the OpenAI-compatible tool message).
    2. Ensures assistant messages always have ``content`` or ``tool_calls``
       (APIs reject messages with neither).
    3. Fills empty tool_call IDs with synthetic ``call_{uuid}`` values,
       positionally remaps the matching empty-ID results, and synthesizes
       cancellation results for back-filled calls left unanswered (local
       servers sometimes omit IDs entirely — these calls are id-less when the
       upstream repair runs, so this lane owns their orphan synthesis).
    4. Drops tool messages whose ``tool_call_id`` has no matching tool_call in
       the preceding assistant message (stale / orphaned results).

    Returns a new list; the original messages are not mutated.
    """

    # Drop internal sibling keys (``_provider_content``,
    # ``_attachments_meta``, etc.) that the OpenAI / Google-compat APIs
    # don't understand before they reach the wire.  ``is_error`` is the
    # neutral tool-result error flag — Anthropic renders it natively, but the
    # OpenAI-compatible tool message has no such field, so it is dropped here
    # (this is the ``C``-layer translation of the flag) rather than riding to
    # the wire as an unknown key.
    def _clean(m: dict[str, Any]) -> dict[str, Any]:
        cleaned = {k: v for k, v in m.items() if not (isinstance(k, str) and k.startswith("_"))}
        if cleaned.get("role") == "tool":
            cleaned.pop("is_error", None)
        return cleaned

    messages = [_clean(m) for m in messages]
    # Inline any internal ``document`` content parts — OpenAI Chat
    # Completions does not accept a native document block type.  ``skip_pdf_inline``
    # (set by the Responses lane) keeps ``application/pdf`` parts intact so its
    # native ``input_file`` translator downstream can emit them.
    messages = [_inline_documents_in_message(m, skip_pdf_inline=skip_pdf_inline) for m in messages]
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role", "")

        # (1) Fix empty-content assistant messages
        if role == "assistant" and msg.get("content") is None and not msg.get("tool_calls"):
            msg = {**msg, "content": ""}
            out.append(msg)
            i += 1
            continue

        # (3) Assistant with tool_calls: fix empty IDs, copy through results
        if role == "assistant" and msg.get("tool_calls"):
            tool_calls = msg["tool_calls"]

            # Back-fill empty IDs and build positional remap for tool results.
            # Local servers (vLLM, llama.cpp) sometimes omit IDs entirely;
            # positional pairing is the best heuristic in that case.
            needs_id_fix = any(not tc.get("id") for tc in tool_calls)
            id_remap: dict[int, str] = {}  # positional index → new ID
            if needs_id_fix:
                new_tcs = []
                empty_idx = 0
                for tc in tool_calls:
                    if not tc.get("id"):
                        new_id = f"call_{uuid.uuid4().hex}"
                        id_remap[empty_idx] = new_id
                        empty_idx += 1
                        new_tcs.append({**tc, "id": new_id})
                    else:
                        new_tcs.append(tc)
                msg = {**msg, "tool_calls": new_tcs}
                tool_calls = msg["tool_calls"]

            # Collect IDs from this assistant message
            tc_ids = [tc["id"] for tc in tool_calls if tc.get("id")]
            tc_id_set = set(tc_ids)

            out.append(msg)
            i += 1

            # Copy through existing tool messages, applying ID remap and
            # filtering out stale results that don't match any tool_call.
            # Orphans with a real id are synthesized upstream by
            # ``lowering.repair_wire_messages``; the back-filled empty-id calls
            # below are invisible to it (it can't pair an id-less call), so this
            # pass owns their orphan synthesis.
            answered_backfilled: set[str] = set()
            empty_result_idx = 0
            while i < len(messages) and messages[i].get("role") == "tool":
                tool_msg = messages[i]
                result_tc_id = tool_msg.get("tool_call_id", "")
                if not result_tc_id and empty_result_idx in id_remap:
                    # Positional remap: empty result → matching new ID
                    new_id = id_remap[empty_result_idx]
                    tool_msg = {**tool_msg, "tool_call_id": new_id}
                    answered_backfilled.add(new_id)
                    empty_result_idx += 1
                    out.append(tool_msg)
                elif not result_tc_id:
                    # Empty ID with no remap available — drop it
                    log.debug("sanitize_messages: dropping tool result with empty ID")
                    empty_result_idx += 1
                elif result_tc_id in tc_id_set:
                    out.append(tool_msg)
                else:
                    log.debug(
                        "sanitize_messages: dropping stale tool result: %s",
                        result_tc_id,
                    )
                i += 1

            # Synthesize cancellation results for back-filled (empty-id)
            # tool_calls left unanswered — the upstream repair could not see
            # them before sanitize assigned their ids.  Real-id orphans are
            # already handled upstream, so this is scoped to ``id_remap`` only.
            for uid in id_remap.values():
                if uid not in answered_backfilled:
                    out.append(
                        {"role": "tool", "tool_call_id": uid, "content": CANCELLED_TOOL_RESULT}
                    )
            continue

        # (3d) Drop orphaned tool results
        if role == "tool":
            tc_id = msg.get("tool_call_id", "")
            # Find the preceding assistant message's tool_call IDs
            prev_tc_ids: set[str] = set()
            for k in range(len(out) - 1, -1, -1):
                if out[k].get("role") == "assistant" and out[k].get("tool_calls"):
                    prev_tc_ids = {tc.get("id", "") for tc in out[k]["tool_calls"] if tc.get("id")}
                    break
            if prev_tc_ids and tc_id and tc_id not in prev_tc_ids:
                log.debug(
                    "sanitize_messages: dropping orphaned tool result (no matching tool_call): %s",
                    tc_id,
                )
                i += 1
                continue

        out.append(msg)
        i += 1
    return out


# ---------------------------------------------------------------------------
# Usage extraction
# ---------------------------------------------------------------------------


def extract_usage(usage_obj: Any) -> UsageInfo | None:
    """Normalize usage from either Chat Completions or Responses API.

    Chat Completions uses ``prompt_tokens`` / ``completion_tokens``.
    Responses API uses ``input_tokens`` / ``output_tokens``.
    We check for each in order, preferring the real SDK attribute names.
    """
    if usage_obj is None:
        return None

    # Token counts — prefer Chat Completions names, fall back to Responses API
    pt = getattr(usage_obj, "prompt_tokens", None)
    if not isinstance(pt, int):
        pt = getattr(usage_obj, "input_tokens", None)
    ct = getattr(usage_obj, "completion_tokens", None)
    if not isinstance(ct, int):
        ct = getattr(usage_obj, "output_tokens", None)
    tt = getattr(usage_obj, "total_tokens", None)
    if not isinstance(pt, int) or not isinstance(ct, int):
        return None

    # Cache tokens — Chat Completions: prompt_tokens_details.cached_tokens,
    # Responses API: input_tokens_details.cached_tokens
    ptd = getattr(usage_obj, "prompt_tokens_details", None)
    if ptd is None:
        ptd = getattr(usage_obj, "input_tokens_details", None)
    cached = getattr(ptd, "cached_tokens", 0) if ptd is not None else 0
    cache_written = getattr(ptd, "cache_write_tokens", 0) if ptd is not None else 0

    return UsageInfo(
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=tt if isinstance(tt, int) else (pt + ct),
        cache_creation_tokens=cache_written if isinstance(cache_written, int) else 0,
        cache_read_tokens=cached if isinstance(cached, int) else 0,
    )


# ---------------------------------------------------------------------------
# Retryable error names (shared across both OpenAI providers)
# ---------------------------------------------------------------------------

RETRYABLE_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "APIError",
        "APIConnectionError",
        "RateLimitError",
        "UpstreamRateLimitError",
        "UpstreamTransientError",
        "Timeout",
        "APITimeoutError",
        # Transport-level: the drained stream ended with no finish signal
        # (generation died mid-response) — re-run like a wire error.
        "IncompleteStreamError",
    }
)
