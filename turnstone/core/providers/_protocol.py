"""LLM provider protocol — the contract every backend adapter must implement.

Defines normalized data types for streaming chunks, completion results, and
token usage so that ``ChatSession`` can work with any LLM backend without
knowing provider-specific details.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from turnstone.core.deadline import DeadlineCancelledError
from turnstone.core.streaming_text import (
    partial_tag_tail,
    split_inline_reasoning,
    strip_blank_edge_lines,
)
from turnstone.core.truncation import truncate_text

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@dataclass
class ToolCallDelta:
    """Incremental tool call update within a streaming chunk."""

    index: int
    id: str = ""
    name: str = ""
    arguments_delta: str = ""


@dataclass
class UsageInfo:
    """Normalized token usage.

    The provider's counters ride ``prompt_tokens`` / ``completion_tokens`` /
    ``total_tokens`` and the cache fields as reported.  Three more fields say
    what those counters mean for the CONTEXT, resolved in one place for every
    lane and consumer (:func:`turnstone.core.compaction.resolve_context_usage`):
    hosted tools can add transient input or sample several times inside one
    response, so billing totals need not describe the replayed request.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Prompt caching metrics (provider-specific; 0 when not available)
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    # Tokens this request itself carried, when the provider reported a
    # single-pass figure for it (the Anthropic opening ``message_start``).
    # 0 means unknown, or simply the same as ``prompt_tokens``.
    served_prompt_tokens: int = 0
    # Tokens the provider appended to the context inside this response that
    # the NEXT request will carry (server-side search results replayed as
    # native blocks).  0 when nothing was appended or nothing is replayed.
    appended_prompt_tokens: int = 0
    # ``prompt_tokens`` includes transient server-tool input or sums repeated
    # sampling passes, so it must not anchor the replay context estimate.
    prompt_tokens_cumulative: bool = False


@dataclass(frozen=True, slots=True)
class ProviderRequestMetrics:
    """Non-sensitive facts from one prepared provider request.

    Adapters record these only after their provider-native tool conversion is
    complete.  Payloads, headers, and credentials never leave the adapter.
    """

    serialized_tool_chars: int = 0
    native_tools_enabled: bool | None = None


def request_uses_native_tools(
    kwargs: dict[str, Any], *, client_tool_types: tuple[str | None, ...] = ("function",)
) -> bool:
    """Conservatively detect server tools in the final request, including overrides.

    An empty web-search configuration enables search. Unknown tool shapes also
    prevent a caller from assuming that repeating the request has no effects.
    ``client_tool_types`` lists the adapter's client-executed tool types; ``None``
    includes dictionaries without a ``type`` key. Deferred loading alone does
    not execute a tool; hosted discovery has its own server-tool declaration.
    """
    body = {**kwargs, **(kwargs.get("extra_body") or {})}
    if body.get("web_search_options") is not None or body.get("mcp_servers") not in (None, []):
        return True
    tools = body.get("tools")
    if tools is None:
        return False
    return not isinstance(tools, list) or any(
        not isinstance(tool, dict) or tool.get("type") not in client_tool_types for tool in tools
    )


def serialized_tool_chars(tools: Any) -> int:
    """Deterministic semantic character count for provider-native tools."""
    if not isinstance(tools, list):
        return 0
    return sum(len(json.dumps(tool, ensure_ascii=False, separators=(",", ":"))) for tool in tools)


def refuse_aborted_request(cancel_ref: Any) -> None:
    """Re-check cancellation after provider-side request preparation."""
    if getattr(cancel_ref, "aborted", False):
        raise DeadlineCancelledError("cancel_ref aborted before dispatch")


# Request headers that carry the backend credential.  Each lane sends the
# client's key in one — ``x-api-key`` on the Anthropic lanes (the SDK emits a
# bearer that ``create_client``'s hook moves there), ``Authorization: Bearer``
# on the OpenAI-style ones — and a minted delegated credential rides
# ``client.with_options(api_key=...)``.  Both SDKs merge ``extra_headers``
# over their own headers case-insensitively, so a caller ``Authorization``
# would silently replace the credential (even over ``with_options``) and a
# caller ``x-api-key`` would add a second one: the adapters refuse these names
# at request assembly instead.
CREDENTIAL_HEADER_NAMES: frozenset[str] = frozenset({"x-api-key", "authorization"})


def refuse_credential_headers(extra_headers: dict[str, str] | None) -> None:
    """Raise ``ValueError`` when *extra_headers* names a credential header.

    Every adapter calls this before its SDK call, so the credential path
    stays ``with_options(api_key=...)`` alone.  ``ValueError`` is not a
    retryable error name, so the request fails once, before any wire traffic.
    """
    for name in extra_headers or ():
        if name.lower() in CREDENTIAL_HEADER_NAMES:
            raise ValueError(
                f"extra_headers must not carry the backend credential ({name!r}); "
                "a delegated credential rides client.with_options(api_key=...)"
            )


@dataclass
class StreamChunk:
    """Normalized streaming chunk, provider-agnostic."""

    content_delta: str = ""
    reasoning_delta: str = ""
    tool_call_deltas: list[ToolCallDelta] = field(default_factory=list)
    usage: UsageInfo | None = None
    finish_reason: str | None = None
    is_first: bool = False
    info_delta: str = ""
    provider_blocks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CompletionResult:
    """Normalized non-streaming completion result."""

    content: str
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str = "stop"
    usage: UsageInfo | None = None
    provider_blocks: list[dict[str, Any]] = field(default_factory=list)
    # Non-canonical reasoning text surfaced by Chat-Completions-lane servers
    # (vLLM ``--reasoning-parser``, llama.cpp ``reasoning_format``) — the
    # non-streaming twin of ``StreamChunk.reasoning_delta``.  Lanes whose
    # reasoning rides ``provider_blocks`` natively (Anthropic ``thinking``,
    # OpenAI Responses ``reasoning`` items) leave it empty.
    reasoning: str = ""


class ProviderResponseError(RuntimeError):
    """A response failed after SDK creation retries had finished.

    Adapters may raise this before returning an iterator, for example when an
    HTTP-200 response carries a JSON error body. That is a rejected request:
    no generation ran, so it carries no replay hazard. Nonstreaming product
    callers spend their shared recovery allowance on a transient one (a class
    in the provider's ``retryable_error_names``; an unclassified body is
    terminal on its first attempt), and the streaming owner handles it with
    its ordinary creation ladder.
    """


class ContextWindowExceededError(ProviderResponseError):
    """The model stopped because the request filled its context window.

    Raised by an adapter when a SUCCESSFUL response ends with a stop reason
    that means the context window, not the output budget, ran out
    (Anthropic's ``model_context_window_exceeded``). Typed and worded as the same
    overflow a 400 rejection produces. Product recovery compacts and requests
    another answer at any tool posture, since shrinking the next request is
    not a replay; a cut-off response is never accepted as a clean turn.
    Deliberately NOT in any provider's retryable set: re-issuing the same
    prompt cannot help.
    """


class IncompleteStreamError(ProviderResponseError):
    """The stream ended without any terminal/finish signal.

    Every adapter emits a finish reason on a healthy stream (Chat
    Completions' final choice chunk, Anthropic's ``message_delta`` stop
    reason, Responses' terminal event); a stream that exhausts without
    one is a generation that died mid-response behind a proxy/ASGI layer
    that closed the body cleanly.  Typed and listed in every provider's
    ``retryable_error_names`` so callers re-run it like the wire errors
    it stands in for — restoring the retired non-streaming transport's
    complete-or-error contract for single-shot lanes (the interactive
    loop keeps showing partial output live; this gate is drain-only).
    """


def merge_usage(acc: UsageInfo | None, new: UsageInfo) -> UsageInfo:
    """Merge one stream-chunk usage report into an accumulator, per-field max.

    Anthropic splits a request's usage across events (``message_start``
    carries prompt tokens with completion 0; ``message_delta`` carries
    completion tokens and may omit prompt tokens), so neither first-wins
    nor last-wins sees both — the max-merge does.  ``total_tokens`` is
    recomputed from the merged parts.  Returns a fresh ``UsageInfo`` and
    never mutates ``new`` (the provider's object).

    Serves :func:`drain_stream` (the one assembler) and the interactive
    ``on_chunk`` consumer, which re-projects the merged accumulator into
    the session's ``_last_usage`` dict (read mid-stream) on every usage
    chunk — so the display lane cannot drift from the assembly.
    """
    if acc is None:
        return replace(new)
    prompt = max(acc.prompt_tokens, new.prompt_tokens)
    completion = max(acc.completion_tokens, new.completion_tokens)
    return UsageInfo(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cache_creation_tokens=max(acc.cache_creation_tokens, new.cache_creation_tokens),
        cache_read_tokens=max(acc.cache_read_tokens, new.cache_read_tokens),
        served_prompt_tokens=max(acc.served_prompt_tokens, new.served_prompt_tokens),
        appended_prompt_tokens=max(acc.appended_prompt_tokens, new.appended_prompt_tokens),
        # A flag, not a count: once any chunk says the counters are cumulative
        # they stay cumulative for the whole message.
        prompt_tokens_cumulative=acc.prompt_tokens_cumulative or new.prompt_tokens_cumulative,
    )


def finish_shim_due(
    *, finish_reason_optional: bool, finish_seen: bool, delivered_output: bool
) -> bool:
    """THE gate for the lax-server finish shim, shared by every adapter.

    A stream that ended cleanly without any terminal signal is shimmed to
    ``"stop"`` only when ALL of: the operator declared
    ``finish_reason_optional`` on the model (this server never sends
    terminal signals), no finish was seen (the shim never overrides a
    real signal), and output was DELIVERED — content, reasoning, or tool
    calls; ``info_delta``/usage do not count (status pings are not a
    generation).  Dead/empty streams keep failing the drain's
    complete-or-error gate even when the flag is armed.  One predicate so
    the same capability flag cannot acquire different completion
    semantics per provider family.
    """
    return finish_reason_optional and not finish_seen and delivered_output


def accumulate_tool_call_delta(
    acc: dict[int, dict[str, Any]], tcd: ToolCallDelta
) -> dict[str, Any]:
    """Fold one ``ToolCallDelta`` into a per-index tool-call accumulator.

    THE tool-call merge rule, in one place: ``id``/``name`` are whole
    values (last truthy wins — servers may re-send them on every
    fragment), ``arguments_delta`` concatenates.  Returns the (possibly
    fresh) accumulator entry so callers can hang provider extras off it.

    Serves :func:`drain_stream` — the one assembler since #832 folded the
    interactive loop into it — and ``GoogleProvider``'s raw-fidelity
    capture: every accumulator in the tree, so no two lanes can assemble
    different calls from the same wire stream.
    """
    tc = acc.setdefault(
        tcd.index,
        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
    )
    if tcd.id:
        tc["id"] = tcd.id
    if tcd.name:
        tc["function"]["name"] = tcd.name
    if tcd.arguments_delta:
        tc["function"]["arguments"] += tcd.arguments_delta
    return tc


def _logger() -> Any:
    """Module logger behind ONE deferred import — structlog stays off the
    type-module import path (this module is imported for its dataclasses
    by code that must not pay the logging stack's import cost)."""
    import structlog  # noqa: PLC0415 — deferred off the type-module import path

    return structlog.get_logger(__name__)


# Block types that carry model reasoning natively.  Anthropic emits
# ``thinking``/``redacted_thinking`` blocks, OpenAI Responses emits
# ``reasoning`` items, and ``reasoning_text`` is the harness's own
# synthetic block (``model_turn.synth_reasoning_block``).  Defined here —
# beside the drain that needs it for the double-reasoning observability
# check — and imported by ``model_turn`` (which layers above this module).
REASONING_BEARING_BLOCK_TYPES: frozenset[str] = frozenset(
    {"thinking", "redacted_thinking", "reasoning", "reasoning_text"}
)


def has_reasoning_bearing_block(blocks: list[dict[str, Any]]) -> bool:
    """True when any block carries model reasoning natively.

    THE membership predicate for :data:`REASONING_BEARING_BLOCK_TYPES` —
    shared by the drain's double-reasoning check and
    ``model_turn.synth_reasoning_block``'s bail, so the two can never
    disagree about what counts as native reasoning.
    """
    return any(
        isinstance(b, dict) and b.get("type") in REASONING_BEARING_BLOCK_TYPES for b in blocks
    )


def log_dropped_reasoning(provider_name: str, reply: Any) -> None:
    """Log the replayed reasoning that the API left out of a request, by reason.

    Claude and OpenAI list it in the same field, ``input_transformations``: Claude on the opening
    message, OpenAI on the response of the terminal event.  The request goes on without that
    reasoning, so this line is its only trace.  A reason with ``prefix`` in it means that something
    before the block changed; ``model`` and ``organization`` follow a switch of model or account.

    Two kinds of entry are no loss.  Claude's ``thinking_mismatch_allowed`` names a block that
    reached the model all the same.  OpenAI's models before GPT-5.6 use the reasoning of the
    current turn only, so each normal reply lists all older items as ``turn_boundary``.

    One line for every reply that ran without the blocks, as long as history holds them.  Nothing
    here tells which workstream a request belongs to, so a once-only line would miss the same loss
    in a second fork.
    """
    entries = getattr(reply, "input_transformations", None)
    if not isinstance(entries, list):
        return
    reasons: Counter[str] = Counter()
    for entry in entries:
        # A dict where the SDK has no type for the entry, otherwise an object.
        kind, action, reason = (
            entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)
            for name in ("type", "action", "reason")
        )
        if kind == "thinking_dropped" or (action == "removed" and reason != "turn_boundary"):
            reasons[str(reason)] += 1
    if reasons:
        # A gateway may have written these strings: %r escapes them, and the precision bounds
        # them.  ``_logger()`` can't do that: Turnstone's structlog setup leaves %r as it is.
        logging.getLogger(__name__).info(
            "%s.reasoning_dropped: the API left out replayed reasoning "
            "(model=%.80r, reasons=%.200r)",
            provider_name,
            getattr(reply, "model", None),
            dict(reasons),
        )


def _wire_death_errors() -> tuple[type[Exception], ...]:
    """The exceptions a mid-body wire death surfaces as.

    A bare ``httpx2.TransportError``, or the ``APIConnectionError`` an SDK chains from one
    (``APITimeoutError`` is a subclass in both SDKs).  An SDK's exception can only arrive once that
    SDK is imported, so reading the loaded modules covers every one that can reach the guard without
    importing either SDK: a process that never uses one never pays to load it.  A module another
    thread is still importing has not bound the class yet and is skipped; none of its exceptions can
    exist before that import completes.  This runs as the guard's ``except`` expression, for every
    exception that crosses it, a Stop included, so it must never raise.
    """
    import httpx2  # noqa: PLC0415

    loaded = (sys.modules.get("openai"), sys.modules.get("anthropic"))
    found = (getattr(sdk, "APIConnectionError", None) for sdk in loaded)
    return (httpx2.TransportError,) + tuple(cls for cls in found if cls is not None)


def transport_guarded(chunks: Iterator[StreamChunk]) -> Iterator[StreamChunk]:
    """Normalize mid-body transport deaths on a ``create_streaming`` iterator.

    A mid-body wire death (connection drop, TLS record failure, read timeout) surfaces as a bare
    ``httpx2`` transport error or as an SDK ``APIConnectionError`` / ``APITimeoutError`` chained
    from one: OpenAI v3 wraps it that way, and so does Anthropic from 2.17.  Both SDK clients
    Turnstone builds run on ``httpx2``.  This wrapper is the one conversion rule for every shape:
    :func:`drain_stream` applies it to every ``model_turn`` call, the interactive loop's included,
    and a consumer that iterates a stream itself can reuse it.

    - A ``TransportError`` BEFORE any finish reason re-raises (chained)
      as the retryable :class:`IncompleteStreamError`.
    - A ``TransportError`` AFTER a finish reason passed through ends the
      stream cleanly: the generation already completed, and the blip
      only cost trailing metadata (a usage-only chunk or the citation
      footer) — logged as ``stream.post_finish_blip``.
    - Everything else — chunks, exhaustion, non-transport exceptions —
      passes through untouched.
    """
    # Keep the transport library off the dataclass-only import path.
    import httpx2  # noqa: PLC0415

    finish_seen = False
    usage_seen = False
    iterator = iter(chunks)
    while True:
        try:
            sc = next(iterator)
        except StopIteration:
            return
        except _wire_death_errors() as exc:
            transport_exc = exc
            if not isinstance(exc, httpx2.TransportError):
                # An SDK connection error. Only a proven transport cause gets post-finish tolerance;
                # other SDK failures pass through.
                if not isinstance(exc.__cause__, httpx2.TransportError):
                    raise
                transport_exc = exc.__cause__
            if finish_seen:
                # usage_captured distinguishes "completed result kept but
                # its spend went missing from usage accounting" (the chat
                # lane's usage chunk trails the finish) from a harmless
                # citation-footer loss — the one log signal that lets a
                # missing-spend incident be attributed afterward.
                _logger().warning(
                    "stream.post_finish_blip",
                    error_type=type(transport_exc).__name__,
                    usage_captured=usage_seen,
                )
                return
            # Keep the transport cause direct: retry logs and UI notices use
            # its class name, and the message retains its diagnostic detail.
            raise IncompleteStreamError(
                f"stream transport failed mid-response ({type(transport_exc).__name__}: "
                f"{transport_exc})"
            ) from transport_exc
        if sc.finish_reason:
            finish_seen = True
        if sc.usage is not None:
            usage_seen = True
        yield sc


# The trailing-citations fold rule in one place: post-finish info
# (web-search source footers) folds onto a non-blank answer only, joined
# by this separator, after the caller's cleaner for text from outside has
# run over it.  The interactive display consumer and the drain share all
# three pieces, so a footer cannot render two ways.
TRAILING_INFO_SEPARATOR = "\n\n"


def folds_trailing_info(content: str) -> bool:
    """Whether a trailing info footer folds onto *content* (non-blank)."""
    return bool(content.strip())


def drain_stream(
    chunks: Iterator[StreamChunk],
    *,
    scan_inline_reasoning: bool = True,
    clean_trailing_info: Callable[[str], str] | None = None,
) -> CompletionResult:
    """Drain a ``create_streaming`` iterator into a ``CompletionResult``.

    *scan_inline_reasoning* ``False`` (``capabilities.server_parses_reasoning``
    — the backend puts reasoning in its own channel) skips the inline
    split: there is none to find, and the scan could only misroute prose
    that quotes a tag.

    *clean_trailing_info* cleans each citations footer before it folds in
    (the ``info_delta`` bullet below): its page titles and URLs are text from
    outside, and the folded footer replays as part of the assistant turn.

    The ONE non-streaming transport: single-shot callers (``model_turn``)
    sample through the provider's streaming entry and accumulate here, so
    the streaming and non-streaming lanes cannot drift apart per adapter.
    Accumulation mirrors the main loop's chunk consumer (``ChatSession``),
    plus the complete-or-error gate the interactive loop doesn't need:

    - A stream that exhausts with NO finish reason raises
      :class:`IncompleteStreamError` (retryable) — every adapter emits one
      on a healthy stream (a server that genuinely never sends a terminal
      signal needs ``finish_reason_optional`` declared in its model
      capabilities; the adapter then shims ``"stop"`` once output
      arrived), so its absence means the generation died mid-response.  Partial text must
      never be handed to a caller that stores it as a complete result (a
      compaction summary, a title).  A transport blip AFTER the finish
      reason keeps the completed result and forfeits only trailing
      metadata — on the chat lane the usage chunk trails the finish
      reason, so that result may report usage=None and the call's spend
      goes missing from usage accounting.
    - Content accumulates in RUNS bounded by interleaving signals
      (reasoning_delta, tool-call deltas), each run split independently by
      :func:`split_inline_reasoning` — the one-shot form of the interactive
      lane's tag splitter, with the run boundaries mirroring that
      consumer's flush-and-reset at the same signals — so ``content`` is
      inline-think-tag-free by construction for EVERY drained consumer, and
      non-blank extracted text is APPENDED to ``reasoning`` after any
      server-parsed ``reasoning_delta`` (segregated, never discarded).
      The split runs BEFORE the citations footer folds back: the footer is
      web-controlled text and is never scanned for tags.
    - ``usage`` merges via :func:`merge_usage` — Anthropic splits prompt
      and completion tokens across separate events.
    - Tool calls accumulate by ``ToolCallDelta.index`` via
      :func:`accumulate_tool_call_delta`.  Adapters own index sanity —
      the chat iterator remaps index-degenerate wire deltas onto
      distinct slots before they reach any accumulator (this one or the
      chat loop's).
    - ``provider_blocks`` replaces on each non-empty emission — every
      adapter attaches its full block list exactly once, on or after the
      terminal chunk.
    - ``info_delta`` before the finish reason is transient status (server-
      side search pings) that the non-streaming lane never surfaced —
      dropped.  ``info_delta`` after the finish reason is the citations
      footer (``format_citations("", annotations).strip()``), folded back
      as ``content + "\\n\\n" + info`` ONLY when the post-split content is
      non-blank — sourcing for an answer that does not exist is dropped,
      never handed to downstream emptiness checks as a footer-only
      "answer".  (This deliberately replaced the retired non-streaming
      lane's unconditional byte-match append.)

    Raises whatever the underlying stream raises — retry/deadline/fallback policy stays with the
    caller, exactly as with the old non-streaming transport — EXCEPT httpx2 transport failures, bare
    or wrapped in an SDK connection error, normalized by :func:`transport_guarded` (the one
    conversion rule): a mid-body death before the finish reason is re-raised (chained) as
    :class:`IncompleteStreamError`, restoring the wire-blip retryability the non-streaming transport
    had, and a post-finish blip ends the stream cleanly so the completed result is kept.
    """
    content_segments: list[str] = []
    segment_parts: list[str] = []
    reasoning_parts: list[str] = []
    trailing_info_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    usage: UsageInfo | None = None
    finish_reason: str | None = None
    provider_blocks: list[dict[str, Any]] = []
    tag_carry = ""

    def _close_segment(*, carry_tail: bool = False) -> None:
        # *carry_tail* (the reasoning_delta boundary): hold back a
        # possible partial tag for the NEXT run — a reasoning delta
        # cannot terminate a tag, so a tag the server split across it
        # must reassemble ('…<thi' + delta + 'nk>…'), or the halves
        # would pass through as visible content.  Tool boundaries close
        # WITHOUT carry: no tag spans a tool call (the interactive
        # consumer's flush-at-tool-boundary rule).
        nonlocal tag_carry
        seg = tag_carry + "".join(segment_parts)
        segment_parts.clear()
        tag_carry = partial_tag_tail(seg) if carry_tail else ""
        if tag_carry:
            seg = seg[: -len(tag_carry)]
        if seg:
            content_segments.append(seg)

    for sc in transport_guarded(chunks):
        # Content accumulates in RUNS bounded by interleaving signals
        # (reasoning_delta, tool-call deltas), and each run is split
        # independently below — mirroring the interactive consumer's
        # boundary resets (pending flushed and in_think cleared when tool
        # calls begin; in_think cleared when content resumes after
        # provider-parsed reasoning).  Without the boundaries, an
        # unterminated ``<think>`` opened before a tool call would swallow
        # the post-tool-call answer the interactive lane renders as
        # content.  Within a chunk the interactive ordering holds:
        # reasoning (Path 1), then content (Path 2), then tool calls —
        # a combined content+tools chunk feeds its content BEFORE the
        # tool-call close, so that content belongs to the pre-boundary
        # run exactly as the interactive consumer emits it.
        if sc.reasoning_delta:
            reasoning_parts.append(sc.reasoning_delta)
            _close_segment(carry_tail=True)
        if sc.content_delta:
            segment_parts.append(sc.content_delta)
        if sc.tool_call_deltas:
            _close_segment()
        for tcd in sc.tool_call_deltas:
            accumulate_tool_call_delta(tool_calls_acc, tcd)
        if sc.usage is not None:
            usage = merge_usage(usage, sc.usage)
        if sc.finish_reason:
            finish_reason = sc.finish_reason
        if sc.provider_blocks:
            provider_blocks = sc.provider_blocks
        # Pre-finish info is transient status — intentionally dropped;
        # only the trailing (post-finish) citations footer folds back.
        if sc.info_delta and finish_reason is not None:
            trailing_info_parts.append(sc.info_delta)
    _close_segment()

    if finish_reason is None:
        raise IncompleteStreamError(
            "stream ended without a finish reason — generation died mid-response "
            "(a server that never sends finish reasons needs finish_reason_optional "
            "declared in its model capabilities)"
        )

    # THE one trim: runs split raw, then a single edge trim over the
    # joined whole when any run consumed a tag.  Per-run trimming cannot
    # distinguish tag residue from a genuine paragraph separator the
    # model emitted just before an interleaving signal — trimming each
    # run's edges fused sentences across the separator-less join.
    split_segments = [
        split_inline_reasoning(seg, scan_tags=scan_inline_reasoning) for seg in content_segments
    ]
    content = "".join(c for c, _ in split_segments)
    extracted = "".join(r for _, r in split_segments)
    # The splitter can only REMOVE characters, so a shrunken total is the
    # consumed-a-tag signal.
    if len(content) != sum(map(len, content_segments)):
        content = strip_blank_edge_lines(content)
    reasoning = "".join(reasoning_parts)
    if extracted.strip():
        if reasoning:
            # Server-parsed and inline-extracted are distinct passes — keep
            # a boundary so they never read as one run-together sentence.
            reasoning += "\n\n"
        reasoning += extracted
        if has_reasoning_bearing_block(provider_blocks):
            # True double-reasoning shape (inline tags AND a native
            # reasoning block): the extracted text has no native lane to
            # land in downstream.  Observable here — where extraction is
            # distinguishable from the routine reasoning_delta mirror —
            # and chars-only: reasoning text is barred from log payloads.
            _logger().debug("drain.inline_reasoning_alongside_native", chars=len(extracted))
    # A turn with no visible answer — content empty OR whitespace-only —
    # must not gain a citations footer: sourcing for an answer that does
    # not exist, folded on, would hand every downstream emptiness check a
    # truthy footer-only "answer".  Blankness, not truthiness; checked
    # only when a footer exists (footers ride web-search turns only, and
    # the strip scan shouldn't tax every drained completion).
    if trailing_info_parts and folds_trailing_info(content):
        for info in trailing_info_parts:
            if clean_trailing_info is not None:
                info = clean_trailing_info(info)
            content += TRAILING_INFO_SEPARATOR + info

    tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
    return CompletionResult(
        content=content,
        tool_calls=tool_calls or None,
        finish_reason=finish_reason,
        usage=usage,
        provider_blocks=provider_blocks,
        reasoning=reasoning,
    )


@dataclass(frozen=True)
class ModelCapabilities:
    """Describes what a specific model supports — used by providers to
    adjust API parameters (temperature, token param name, thinking mode, etc.).
    """

    context_window: int = 200000
    max_output_tokens: int = 64000
    supports_temperature: bool = True
    supports_tools: bool = True
    token_param: str = "max_completion_tokens"
    thinking_mode: str = "none"  # "none" | "manual" | "adaptive"
    # For local-server lanes (openai-compatible, anthropic-compatible):
    # the chat_template_kwargs key that toggles thinking (e.g.
    # "enable_thinking" for Gemma/Qwen, "thinking" for Granite/DeepSeek).
    # Ignored when thinking_mode is "none" or by providers that handle
    # thinking natively (real Anthropic).
    thinking_param: str = "enable_thinking"
    # The backend segregates model reasoning into its OWN channel
    # (``reasoning_content`` deltas, native reasoning blocks) instead of
    # leaving it in the content stream — a vLLM launched with a reasoning
    # parser, a commercial provider.  True turns the inline tag scan OFF
    # everywhere (drain seam and interactive consumer alike): content is
    # trusted verbatim, so prose that merely QUOTES a tag can no longer be
    # misrouted, and the lanes that need no reasoning stop suppressing it
    # (segregated reasoning costs the caller nothing).  Default False is
    # the passthrough-server fallback this whole dialect exists for.
    server_parses_reasoning: bool = False
    # For local-server lanes (openai-compatible, anthropic-compatible):
    # the chat_template_kwargs key that carries a graded reasoning-effort
    # value, for templates that have one (e.g. "reasoning_effort" for
    # gpt-oss-style templates).  Empty = the template has no effort lever,
    # send nothing.  The session knob value is validated against
    # ``reasoning_effort_values`` when that is non-empty (off-list values
    # round UP onto the declared list, capped at its ceiling — see
    # ``snap_reasoning_effort``); with no declared values the knob is
    # forwarded as-is and the template is the authority on validity.
    # See ``reasoning_template_kwargs``.
    effort_param: str = ""
    supports_effort: bool = False
    effort_levels: tuple[str, ...] = ()
    reasoning_effort_values: tuple[str, ...] = ()
    # The model definition's own default effort — the in-code rung of the
    # assignment scheme (alias > stored config > this > omit).  Empty =
    # the definition declares no default: the effort param is omitted and
    # the serving side's own default rules.  Commercial rows declare
    # their documented defaults explicitly; local lanes stay silent so an
    # unconfigured box keeps its template/server behavior.
    default_reasoning_effort: str = ""
    # Local-lane contract: with NO declared ``reasoning_effort_values``
    # the session knob is forwarded VERBATIM instead of omitted — the
    # user's effort setting always reaches the wire, and the serving
    # box is the authority on what it means.  Commercial rows leave
    # this False: there, an empty values list means the model has no
    # effort control at all (legacy o1-mini-era models) and the param must be omitted.
    effort_passthrough: bool = False
    supports_web_search: bool = False
    supports_tool_search: bool = False
    supports_vision: bool = False
    # Chat-input modalities carried as user-turn attachments — distinct from the
    # STT/TTS *roles* below.  ``supports_pdf``: native PDF document ingest;
    # ``supports_audio_input``: native audio ingest (OpenAI ``input_audio`` /
    # vLLM omni).  When False the wire-build path falls back client-side (PDF →
    # rasterize/extract, audio → STT transcription) — see core/attachments.py.
    # ``supports_audio_input`` is orthogonal to ``supports_transcription``: an
    # omni model has the former and lacks the latter (it has no /audio endpoint).
    supports_pdf: bool = False
    supports_audio_input: bool = False
    # Audio I/O roles (STT / TTS) — not chat behavior; consumed by the audio
    # endpoints and the Models -> Roles capability gate (turnstone/core/audio.py).
    supports_transcription: bool = False
    supports_speech_synthesis: bool = False
    # Server-side tool types to auto-inject into Responses-API ``tools[]``
    # for this model (e.g. ``("web_search",)`` for OpenAI search models,
    # ``("web_search", "x_search")`` for Grok variants).  The
    # OpenAI-facing flag ``supports_web_search`` is implicitly merged in
    # by ``resolve_server_side_tools`` so legacy capability rows
    # continue to work without an explicit entry here.
    server_side_tools: tuple[str, ...] = ()
    thinking_display: str = ""  # "summarized" for models that omit thinking by default
    # Phase 3 reasoning-persistence: gate the per-model
    # ``replay_reasoning_to_model`` flag.  When False, the wire-build
    # path skips replay regardless of the operator flag (defends
    # against operators flipping the flag on a model whose API has
    # no reasoning-replay shape — e.g. OpenAI Chat Completions, where
    # reasoning is purely server-side and never round-trips).  Set
    # True for: Anthropic models with ``thinking_mode != "none"``,
    # OpenAI Responses o-series + GPT-5+ (``include=
    # ["reasoning.encrypted_content"]`` round-trip).  Path-3 capture
    # (Chat Completions / vLLM / llama.cpp / Gemini-compat) is
    # persist-only and doesn't gate on this flag.
    supports_reasoning_replay: bool = False
    # Mid-conversation system messages: append ``{"role": "system"}`` to the
    # ``messages`` array (rather than editing the top-level ``system`` field) to
    # add operator-level instructions partway through a session without
    # invalidating the cached prefix. When False, lowering folds operator turns
    # into nonce-fenced reminders on the preceding input turn. Native Anthropic
    # rows use inline Messages system blocks; native OpenAI Responses rows use
    # system/developer input messages. Provider converters hoist only leading
    # instructions on native lanes. No beta header is required.
    supports_mid_conversation_system: bool = False
    # Phase 3 reranker calibration — populated by calibrate-on-detect; read by
    # ChatSession._bm25_rerank_threshold. A non-empty rerank_scale is the
    # "has been calibrated" marker.
    rerank_threshold: float = 0.0
    rerank_scale: str = ""
    rerank_separated: bool = False
    # Responses-API output-length control (GPT-5 family): "low"/"medium"/
    # "high", separate from reasoning effort.  Appended rather than inserted
    # above to preserve the public dataclass constructor's positional order.
    # ``supports_verbosity`` is the static capability; ``verbosity`` is the
    # operator-declared value (model-definition capabilities JSON, merged via
    # ``ChatSession._resolve_capabilities``), "" = omit.  Nests under
    # ``text.verbosity`` on the Responses wire.
    supports_verbosity: bool = False
    verbosity: str = ""
    # Responses-API ``reasoning.mode`` for GPT-5.6.  ``supports_pro_mode`` is
    # the static capability; ``reasoning_mode`` is the operator-declared value,
    # "" = omit (standard reasoning).  There is no gpt-5.6-pro model.
    supports_pro_mode: bool = False
    reasoning_mode: str = ""
    # Lax-server tolerance (operator-declared, model-definition
    # capabilities JSON): this server never sends a terminal signal, so a
    # stream that ends CLEANLY after delivering output (content, reasoning,
    # or tool calls) is a completed generation — the adapter shims a
    # ``"stop"`` finish and :func:`drain_stream`'s complete-or-error gate
    # passes.  Leave False (the default) for every server that reliably
    # terminates its streams: there, a clean signal-less end IS a
    # died-mid-generation stream (worker crashed behind a clean-closing
    # proxy/ASGI layer) and blessing it would store partial text as a
    # complete result.  SSE has no body framing, so the two cases are one
    # wire shape — this flag is the operator asserting which server class
    # they run.  Honored on every drained lane: Chat Completions (no
    # ``finish_reason`` ever arrived), Anthropic (no ``message_delta``
    # stop_reason AND no ``message_stop``), Responses (no terminal
    # ``response.completed``/``response.incomplete`` event).
    finish_reason_optional: bool = False
    # Preserved thinking, set on every Claude row whose model binds thinking blocks to the
    # conversation: a thinking block's signature records the conversation prefix that produced it
    # (top-level ``system``, the ``tools`` set, every earlier message), and a replayed block whose
    # prefix has since changed fails the API's prefix check.  With the control unset, the outcome
    # depends on the model: some refuse the whole request with a 400 on every account, and a retry
    # of the same body fails the same way; others may refuse it or may let the block through.  This
    # harness has not been audited append-only (client-side compaction alone rewrites earlier
    # turns), so a row with this flag sends the ``thinking-binding-controls-2026-08-01`` beta and
    # ``thinking.block_binding.prefix_mismatch_behavior="drop_block"``: the API drops the blocks
    # that fail, unbilled, the request proceeds, and the model works without that reasoning.
    # Blocks produced after the change stay valid.  The API reports what it dropped, and
    # ``log_dropped_reasoning`` logs it.  The SDK types the control only in its beta namespace and
    # this lane calls the non-beta Messages resource, so the control rides the plain ``thinking``
    # dict; ``test_real_sdk_puts_control_on_the_wire`` pins that wire shape through the real SDK.
    # Never set on a compat lane.
    thinking_prefix_bound: bool = False
    # Responses input configuration updates preserve the request-level effort and
    # cached prefix when effort changes. Standard single-agent requests only;
    # pro mode and requests with sampling parameters retain request-level reasoning.
    supports_reasoning_config_updates: bool = False
    # Speed and prompt-cache lifetime, set by the operator on the model definition and sent to
    # OpenAI's own API only.  ``service_tier`` is "default", "fast" or "ultrafast", "" = omit, so
    # the setting of the OpenAI project applies.  ``prompt_cache_ttl`` is "30m" or "12h", "" =
    # what ``apply_cache_retention`` picks for the model.  Neither has a ``supports_*`` flag: a
    # model that lacks the value refuses the request, and the operator sees that.
    service_tier: str = ""
    prompt_cache_ttl: str = ""


# The session effort knob is ORDINAL — snapping must respect this order.
# "none" is the disable position and is never a snap target (snapping a
# high knob onto "none" would invert the request into "don't think").
KNOB_EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_KNOB_RANK: dict[str, int] = {value: rank for rank, value in enumerate(KNOB_EFFORT_ORDER)}


def snap_reasoning_effort(reasoning_effort: str, declared: tuple[str, ...]) -> str | None:
    """Round an off-list knob value up onto the declared effort levels.

    Returns the smallest declared level ranking >= the knob; when the
    knob is above every declared level, the highest declared level (the
    ceiling — asking for more effort than exists must not fall to a
    lower tier).  Declared values outside the knob vocabulary cannot be
    ranked and are reachable only by exact match in the caller; "none"
    is never a snap target.  Returns ``None`` when the knob itself is
    unrankable or nothing declared is rankable.
    """
    rank = _KNOB_RANK.get(reasoning_effort)
    if rank is None or reasoning_effort == "none":
        return None
    rankable = [(r, v) for v in declared if (r := _KNOB_RANK.get(v)) is not None and v != "none"]
    if not rankable:
        return None
    at_or_above = [(r, v) for r, v in rankable if r >= rank]
    return min(at_or_above)[1] if at_or_above else max(rankable)[1]


def resolve_reasoning_effort(caps: ModelCapabilities, reasoning_effort: str | None) -> str | None:
    """Return the validated reasoning effort value, or ``None`` to omit.

    ``None``/empty input means no rung of the assignment scheme resolved
    a value: the param is omitted and the serving side's default rules.

    Declared values match verbatim; off-list knob values round UP onto
    the declared list, capped at its ceiling (``snap_reasoning_effort``).
    ``default_reasoning_effort`` is the last resort for values the
    ordinal snap cannot rank (custom strings on either side).

    The knob's ``"none"`` position means "no reasoning": it is forwarded
    verbatim ONLY when the model declares an explicit ``"none"`` level
    (gpt-5.1+, grok-4.3) — omitting the param there would leave the
    server default (possibly reasoning ON, e.g. gpt-5.5's ``medium``) in
    charge of a knob that promises off.  Models without a declared
    ``"none"`` get the param omitted, and ``"none"`` is never a snap
    target for other knob positions.

    With no declared values, ``caps.effort_passthrough`` (local lanes)
    forwards the knob verbatim — the user's effort setting always
    reaches the wire and the serving box decides what it means; without
    the flag an empty list means "no effort control" and the param is
    omitted (commercial rows).
    """
    if not reasoning_effort:
        return None
    if not caps.reasoning_effort_values:
        if caps.effort_passthrough and reasoning_effort != "none":
            return reasoning_effort
        return None
    if reasoning_effort == "none":
        return "none" if "none" in caps.reasoning_effort_values else None
    if reasoning_effort in caps.reasoning_effort_values:
        return reasoning_effort
    snapped = snap_reasoning_effort(reasoning_effort, caps.reasoning_effort_values)
    if snapped:
        return snapped
    if caps.default_reasoning_effort and caps.default_reasoning_effort != "none":
        return caps.default_reasoning_effort
    return None


def flat_effort_suppressed(caps: ModelCapabilities) -> bool:
    """True when the flat ``reasoning_effort`` param must NOT be sent.

    A set ``caps.effort_param`` declares the chat-template channel
    (``chat_template_kwargs`` via ``merge_reasoning_template_kwargs``) as
    the one this server consumes for graded effort, so the flat param is
    suppressed: sending both would 400 on servers that reject unknown
    top-level fields and can disagree with an operator ``server_compat``
    pin on tolerant ones.  Single source of the rule — the request path
    (``apply_temperature_and_effort``) and the effort-ladder projection
    must apply the same predicate or the UI annotates behavior the wire
    doesn't have.
    """
    return bool(caps.effort_param)


# Default chat-template key for the graded effort value on lanes whose
# ONLY effort channel is ``chat_template_kwargs`` (anthropic-compatible —
# vLLM's /v1/messages schema has no flat ``reasoning_effort`` param).
# Injected when the operator engaged template reasoning control
# (thinking_mode manual/adaptive) without naming an effort key: the
# user's effort setting must reach the wire regardless, a template that
# doesn't reference the kwarg ignores it, and ``caps.effort_param``
# overrides the name for templates that grade under something else
# (e.g. "reasoning").
EFFORT_TEMPLATE_FALLBACK_PARAM = "reasoning_effort"


def reasoning_template_kwargs(
    caps: ModelCapabilities,
    reasoning_effort: str | None,
    *,
    fallback_effort_param: str = "",
) -> dict[str, Any]:
    """``chat_template_kwargs`` entries carrying reasoning control.

    On local model servers the reasoning levers live in the chat template:
    a boolean toggle (``caps.thinking_param``) and a graded effort key
    (``caps.effort_param``, else *fallback_effort_param* on lanes with no
    flat effort channel).  The effort knob drives both, mirroring the
    native Anthropic contracts: ``"manual"`` maps a concrete level to an
    explicit ``true`` and the explicit ``"none"`` knob to an explicit
    ``false`` (``_reasoning_params`` parity — the knob is the switch),
    while an UNSET knob (``None``/empty: no rung of the assignment scheme
    resolved a value) injects nothing — the template's own default rules.
    ``"adaptive"`` always sends ``true`` (the model self-regulates; the
    native adaptive branch never lets the knob force-disable thinking).
    The effort value is validated via ``resolve_reasoning_effort`` when
    the model declares ``reasoning_effort_values`` (off-list knob values
    round up onto the declared list, capped at its ceiling); with no
    declared values the knob is forwarded as-is and the template is the
    authority on validity.
    """
    updates: dict[str, Any] = {}
    explicit_off = reasoning_effort == "none"
    effort_on = bool(reasoning_effort) and not explicit_off
    if caps.thinking_mode == "manual":
        if effort_on or explicit_off:
            updates[caps.thinking_param] = effort_on
    elif caps.thinking_mode == "adaptive":
        updates[caps.thinking_param] = True
    # A declared effort_param is an operator opt-in at any thinking_mode
    # (gpt-oss-style boxes grade without a toggle).  The FALLBACK key
    # rides only when template reasoning control is engaged — a
    # thinking_mode="none" box keeps its inject-nothing contract.
    effort_param = caps.effort_param or (
        fallback_effort_param if caps.thinking_mode in ("manual", "adaptive") else ""
    )
    if effort_param and effort_on:
        effort = (
            resolve_reasoning_effort(caps, reasoning_effort)
            if caps.reasoning_effort_values
            else reasoning_effort
        )
        if effort:
            updates[effort_param] = effort
    return updates


def thinking_off_template_kwargs(thinking_mode: str, thinking_param: str) -> dict[str, Any]:
    """``chat_template_kwargs`` that turn the template's thinking toggle OFF.

    THE spelling of "this lane needs no reasoning", shared by every lane
    that asks the model for a bounded artifact rather than a considered
    answer: omni transcription (:func:`audio._omni_chat_extra_body`) and
    the drained utility completions (title, compaction, web-fetch
    extraction).  Those lanes pay for reasoning twice — latency, and a
    chain-of-thought that lands in the artifact whenever the server does
    not segregate it (#940: the leaked reasoning then rides every
    following turn as tool-result context).

    Only the DECLARED toggle is sent — the alias's own
    ``thinking_param``, and only at a ``thinking_mode`` that has a toggle
    at all.  A model that declares none keeps its template default: this
    is not a licence to guess a key.  Note ``adaptive`` deliberately
    always sends ``true`` through :func:`reasoning_template_kwargs` (the
    knob may not force-disable a self-regulating model), so a lane that
    genuinely needs silence must pin the key itself — that pin wins,
    since the merge only ``setdefault``s.
    """
    if thinking_param and thinking_mode in ("manual", "adaptive"):
        return {thinking_param: False}
    return {}


def merge_reasoning_template_kwargs(
    caps: ModelCapabilities,
    reasoning_effort: str | None,
    extra_params: dict[str, Any] | None,
    *,
    fallback_effort_param: str = "",
) -> dict[str, Any] | None:
    """Merge ``reasoning_template_kwargs`` into a copy of the extra params.

    Returns a new top-level dict whenever *extra_params* is non-empty or
    an injection applies (``None`` stays ``None`` when there is nothing
    to inject) — callers may attach the result to a request without
    aliasing the session's dict.  Existing keys win — an operator
    ``server_compat`` pin beats the knob mapping.  The caller's dict
    (and its ``chat_template_kwargs`` sub-dict) is never mutated.
    """
    updates = reasoning_template_kwargs(
        caps, reasoning_effort, fallback_effort_param=fallback_effort_param
    )
    if not updates:
        return dict(extra_params) if extra_params else extra_params
    merged = dict(extra_params) if extra_params else {}
    raw_ctk = merged.get("chat_template_kwargs")
    ctk = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
    for key, value in updates.items():
        ctk.setdefault(key, value)
    merged["chat_template_kwargs"] = ctk
    return merged


# Operator-friendly UI cap on reasoning text returned from
# ``LLMProvider.extract_reasoning_text``.  Single source of truth so a
# tuning change propagates to every provider's display path uniformly.
# Larger reasoning bodies are still stored verbatim in
# ``provider_data``; only the rehydrated UI display payload is
# truncated.
#
# Named ``_CHARS`` (not ``_BYTES``) because the cap is enforced via
# Python ``str`` slicing, which counts code points.  Reasoning text
# that happens to contain 4-byte UTF-8 glyphs (CJK, emoji) will
# serialise to a larger UTF-8 payload than the constant suggests —
# fine for the UI display path (browsers handle the encoded length),
# but worth knowing if this is ever wired to a byte-quota system.
MAX_REASONING_DISPLAY_CHARS = 64 * 1024


def _join_reasoning_with_cap(parts: list[str]) -> str:
    """Join collected reasoning text parts with newline; truncate at the
    operator-friendly UI cap.

    Shared tail of every provider's ``extract_reasoning_text`` —
    Anthropic walks ``thinking`` blocks, OpenAI Responses walks
    ``reasoning`` items' ``summary`` + ``content``, OpenAI Chat walks
    synthetic ``reasoning_text`` blocks.  All three converge on the
    same emit pattern: collect strings, drop empties, join with
    newline, cap at :data:`MAX_REASONING_DISPLAY_CHARS`.
    """
    if not parts:
        return ""
    joined = "\n".join(parts)

    def _reasoning_marker(omitted: int, _original: int, _limit: int) -> str:
        return f"\n… [{omitted:,} reasoning chars omitted from display]"

    return truncate_text(
        joined,
        MAX_REASONING_DISPLAY_CHARS,
        mode="head",
        marker_factory=_reasoning_marker,
    ).text


def _match_capability_row(model: str, table: dict[str, ModelCapabilities]) -> str:
    """The longest key in *table* that *model* is or extends with ``-``, or ``""``."""
    best_match = ""
    for prefix in table:
        if (model == prefix or model.startswith(prefix + "-")) and len(prefix) > len(best_match):
            best_match = prefix
    return best_match


def _lookup_capabilities(
    model: str,
    table: dict[str, ModelCapabilities],
    default: ModelCapabilities,
) -> ModelCapabilities:
    """Find capabilities by longest prefix match."""
    row = _match_capability_row(model, table)
    return table[row] if row else default


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol that every LLM backend adapter must implement.

    Translates between turnstone's internal OpenAI-like message format
    and the provider's native API.
    """

    @property
    def provider_name(self) -> str:
        """Return provider identifier (``"openai"``, ``"anthropic"``, etc.)."""
        ...

    def get_capabilities(self, model: str) -> ModelCapabilities:
        """Return capabilities for the given model ID."""
        ...

    def create_streaming(
        self,
        *,
        client: Any,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        extra_params: dict[str, Any] | None = None,
        deferred_names: frozenset[str] | None = None,
        cancel_ref: list[Any] | None = None,
        capabilities: ModelCapabilities | None = None,
        replay_reasoning_to_model: bool = True,
        extra_headers: dict[str, str] | None = None,
        resolve_attachments: Callable[[list[str]], dict[str, Any]] | None = None,
        request_metrics_ref: list[ProviderRequestMetrics] | None = None,
    ) -> Iterator[StreamChunk]:
        """Create a streaming request, yielding normalized StreamChunks.

        If *capabilities* is provided the provider uses it instead of
        calling ``get_capabilities(model)`` internally.  This lets the
        session pass config-merged capabilities so that overrides from
        the model registry (e.g. ``thinking_mode``, ``token_param``)
        are respected.

        If *cancel_ref* is provided the provider appends the underlying
        SDK stream object (which has a ``.close()`` method) EAGERLY:
        inside this call's body, at HTTP-response time, before the
        iterator is returned — not merely before the first chunk (a
        lazily-issued generator adapter would violate this).  The
        caller's creation-vs-midstream classifier and health recording
        key on that instant (#832); ``test_sdk_stream_boundary`` pins it
        per adapter.  The caller can then close the stream from another
        thread to abort a blocked HTTP read immediately.

        A provider that must read and reject a response body BEFORE that
        accepted-stream instant may temporarily call the cancel ref's duck-typed
        ``register_cancel_handle`` / ``unregister_cancel_handle`` pair.  This
        exposes the closeable response to Stop/deadline without appending it and
        falsely arming a creation failure.

        This is the ONLY transport — single-shot callers drain it through
        :func:`drain_stream` instead of a separate non-streaming entry
        (retired on #831), so per-adapter request shaping cannot drift
        between the two consumption styles.

        ``temperature=None`` (the default) means the field is OMITTED from
        the wire request and the server's own default applies — it must
        never be replaced by a Python-level constant (house rule: code
        never pins a temperature; ``model_turn`` resolves the operator's
        ladder and passes ``None`` when nothing is configured).

        ``replay_reasoning_to_model`` defaults to ``True`` here (and on
        every concrete provider's ``create_streaming``) for back-compat
        with direct callers that haven't been updated to thread the
        resolver — eval scripts, ad-hoc tests, third-party harnesses.
        This is INTENTIONALLY the opposite of the operator-side default
        (``ModelConfig.replay_reasoning_to_model = False``,
        ``model_definitions`` server_default ``0``); the resolver in
        ``ChatSession`` reads the operator value and passes it
        explicitly, so production call sites never rely on the
        kwarg-omitted path.  Provider-internal helpers (e.g.
        ``OpenAIResponsesProvider._convert_messages``) default ``False``
        because they're called BY the public entry points — once the
        resolver-driven value lands, it's already explicit.
        """
        ...

    def convert_tools(
        self,
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert internal tool schemas (OpenAI format) to provider format."""
        ...

    @property
    def retryable_error_names(self) -> frozenset[str]:
        """Exception class names that should trigger retry."""
        ...

    def extract_reasoning_text(
        self,
        provider_blocks: list[dict[str, Any]] | None,
    ) -> str:
        """Return concatenated reasoning text from stored ``provider_blocks``.

        Each provider walks the block types it owns:

        * ``AnthropicProvider`` — ``thinking`` blocks (concatenated
          ``thinking`` text).
        * ``OpenAIResponsesProvider`` — ``reasoning`` items
          (concatenated ``summary`` + ``content`` text).
        * ``OpenAIChatCompletionsProvider`` — synthetic
          ``reasoning_text`` blocks stamped by
          ``model_turn.synth_reasoning_block`` for vLLM /
          llama.cpp / Gemini-OpenAI-compat reasoning capture.
        * ``GoogleProvider`` — inherits the OpenAI Chat extractor
          (Gemini's ``/v1beta/openai/`` reasoning surfaces as
          synthetic ``reasoning_text`` blocks too).

        All providers return the joined text capped at
        :data:`MAX_REASONING_DISPLAY_CHARS` for UI rendering; full
        bytes remain in ``provider_data`` for replay.  Returns ``""``
        when the input list contains no recognised reasoning-bearing
        blocks for the implementing provider.
        """
        ...
