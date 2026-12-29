"""Lowering — neutral trajectory → still-neutral-but-wire-valid.

Sits between the session (which owns the canonical, provider-neutral
trajectory) and the per-provider translators (which own format only — the
``C`` layer).  Lowering keeps the messages provider-neutral but makes them
*valid* for an LLM round-trip, so every translator can assume a well-formed
input and stay a pure format mapping.

This module owns the provider-neutral lowering passes:

* **time** (representation) — the times stored with the turns become a line under
  each tool result and an operator turn after a break.  See :func:`add_times`.
* **fold** (representation) — operator-context ``system`` turns are folded into
  the preceding turn as nonce-fenced ``[start system-reminder]`` blocks for models
  without native mid-conversation system support (native models keep them
  inline).  See :func:`fold_system_turns`.
* **legalize** (validity) — normalizing any tool-call ``arguments`` that isn't a
  JSON-object string (an unterminated string from a non-``length`` truncation, an
  empty ``""``, a bare scalar) to ``"{}"`` so a strict renderer (e.g. vLLM's
  ``deepseek_v4``, which ``json.loads`` the arguments at request-render time)
  can't reject the whole request.  Mutates the transient wire copy only — the
  canonical trajectory keeps the raw output.  See
  :func:`sanitize_tool_call_arguments`.  The id sibling,
  :func:`restore_provider_tool_ids`, maps session-minted sub-agent tool ids
  (``{parent}::r{run}s{step}::{provider_id}``) back to the provider's OWN ids
  on the wire copy, so the provider-native block lane — whose ``tool_use``
  blocks carry the provider id verbatim, under a reasoning signature that must
  never be touched — stays id-consistent with the top-level mirror and the
  tool results.  It runs at the AGENT wire seam (``ChatSession._run_agent``'s
  ``_api_call``) only — main-loop ids are provider-issued, uuid-filled or, where
  a server repeats them, renumbered for good
  (:func:`~turnstone.core.model_turn.renumber_repeated_calls`), and always
  consistent with their native lane.
* **repair** (validity) — synthesizing cancellation results for orphaned client
  tool calls.  See :func:`repair_wire_messages`.

The nonce the fold borrows stays **session-minted and session-owned**
(``ChatSession._envelope_nonce``): it binds three consumers — the fold here, the
cached-prefix trust declaration in the system prompt, and the output-guard
forgery check — which must agree on the exact marker, so lowering takes it as a
parameter and never mints its own.

Orphan repair has **one detector** (:func:`_find_orphaned_tool_calls`) feeding
**three policies**, only one of which lives here:

* strip-and-discard **@ load** — drop a trailing incomplete tool-call turn on
  resume (``storage/_utils.py``); recovery, not wire prep.
* synth-and-persist **@ runtime cancel** — write ``is_error`` rows when a
  cancel interrupts tool execution (``ChatSession._synthesize_cancelled_results``).
* **synth-transient @ send** — :func:`repair_wire_messages`, here.  Belt-and-
  suspenders before the wire: any orphan that reaches a ``send`` (a cancel
  that skipped persistence, a resume that left a mid-conversation orphan) gets
  a transient cancellation result so the provider never sees an unanswered
  tool call.  Never persisted.

The detector reads ``tool_calls`` **only**.  That is sound because the
native/``tool_calls`` mirror is enforced at the save boundary
(``storage/_utils.normalize_native_for_save``): whenever an assistant turn
carries a client ``tool_use`` in its provider-native lane, the same call is
mirrored in top-level ``tool_calls``.  Reading ``tool_calls`` therefore catches
verbatim-replay orphans too, so the translators carry no orphan synthesis of
their own.
"""

from __future__ import annotations

import json
import re
from typing import Any

from turnstone.core import fence
from turnstone.core.log import get_logger
from turnstone.core.output_guard import redact_credentials
from turnstone.core.trajectory import EffectStatus, Turn, TurnTime, dicts_from_turns
from turnstone.core.turn_clock import after_break, result_line, time_note

log = get_logger(__name__)

# The "you cannot tell whether it ran" clause, shared by every cancel
# disposition surface (this wire-repair fallback AND the session-layer
# synthesis in ChatSession) so they can't drift apart.  Public so session.py
# can import it rather than re-type the sentence — the new tests assert only
# the ``UNKNOWN`` token, so silent wording drift would otherwise be invisible.
UNOBSERVED_OUTCOME_CLAUSE = (
    "Outcome UNKNOWN — this call may have begun executing before the generation "
    "was stopped; do not assume it did not run, and reconcile before re-issuing it."
)

# The timeout twin of UNOBSERVED_OUTCOME_CLAUSE.  A tool stopped at its deadline
# was killed (bash is SIGKILL'd) or abandoned (an MCP action the server may still
# be running) mid-flight, so its side effects are as unobserved as a cancelled
# call's — the same "unknown, never none" discipline, a different cause.  Only
# side-effecting tools use it: read-only timeouts (search, MCP resource/prompt
# reads) stay a plain "timed out", because an idempotent read has nothing to
# reconcile and "reconcile before re-issuing" would be misleading there.  Shared
# (so bash and MCP can't drift) and asserted by the UNKNOWN token in tests.
TIMEOUT_OUTCOME_CLAUSE = (
    "Outcome UNKNOWN — the call was stopped at its deadline; it may have run "
    "partially or had side effects, so do not assume it did not run, and "
    "reconcile before re-issuing it."
)

# The shutdown twin: an MCP tool call that the MCP client's shutdown stopped mid-flight
# may already have reached its server, so it reads UNKNOWN for the same reason.
SHUTDOWN_OUTCOME_CLAUSE = (
    "Outcome UNKNOWN — the call was stopped when the MCP client shut down; it may "
    "have run partially or had side effects, so do not assume it did not run, and "
    "reconcile before re-issuing it."
)

# The synthetic result body for a tool call that never produced output (the
# last-resort wire-repair for an orphan the session layer didn't synthesize —
# e.g. a force-abandoned worker).  The neutral turn carries ``is_error=True``;
# each translator renders that per its format (Anthropic ``tool_result.is_error``;
# the OpenAI-compatible lanes have no such field and drop it).  The body reads
# outcome-UNKNOWN, matching the cooperative-cancel disposition: an unobserved
# call must not read as "did not run" (unknown, never none).
CANCELLED_TOOL_RESULT = f"Tool execution was cancelled. {UNOBSERVED_OUTCOME_CLAUSE}"


def _find_orphaned_tool_calls(
    messages: list[dict[str, Any]],
) -> list[tuple[int, list[str]]]:
    """Locate assistant tool calls with no matching tool result.

    Returns ``(insert_at, orphan_ids)`` pairs — ``insert_at`` is the slot just
    after the last real tool result in the call's block (so synthesized results
    stay contiguous with any real ones, which Anthropic requires), and
    ``orphan_ids`` are the unanswered ``tool_calls`` ids in declaration order.

    Reads ``tool_calls`` only (see the module docstring).  Operator-context
    ``system`` / ``developer`` turns interleaved in a tool block are looked
    *through* — on the native path they ride between an assistant turn and its
    results, and must not be mistaken for the end of the result run.
    """
    found: list[tuple[int, list[str]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = [tc.get("id", "") for tc in msg["tool_calls"] if tc.get("id")]
            j = i + 1
            result_ids: set[str] = set()
            insert_at = i + 1
            while j < n and messages[j].get("role") in ("tool", "system", "developer"):
                if messages[j].get("role") == "tool":
                    tc_id = messages[j].get("tool_call_id", "")
                    if tc_id:
                        result_ids.add(tc_id)
                    insert_at = j + 1
                j += 1
            orphaned = [uid for uid in expected_ids if uid not in result_ids]
            if orphaned:
                found.append((insert_at, orphaned))
            # Advance past the whole block (existing results + the slot we'd
            # splice into); a bare assistant with no following block advances one.
            i = j if j > i + 1 else i + 1
        else:
            i += 1
    return found


def repair_wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *messages* with cancellation results for any orphaned tool calls.

    The synth-transient-@-send repair policy (see the module docstring).
    Identity-preserving: when nothing is orphaned the input is returned
    unchanged, so the common path is allocation-free.  Never mutates *messages*.

    Operates on the wire-dict projection directly (the ``tool_calls`` /
    ``tool_call_id`` shape the detector keys on); the synthesized cancellations
    are built as canonical ``Turn``s and projected to the same dict shape before
    splicing, so the result is a uniform ``list[dict]`` ready for the translator.
    """
    orphans = _find_orphaned_tool_calls(messages)
    if not orphans:
        return messages
    out = list(messages)
    # The detector yields insert positions in ascending order; splice from the
    # highest down so each splice can't shift an as-yet-unused lower position.
    for insert_at, ids in sorted(orphans, key=lambda pair: pair[0], reverse=True):
        synthetic = dicts_from_turns(
            [
                Turn.tool(
                    uid, CANCELLED_TOOL_RESULT, is_error=True, effect_status=EffectStatus.UNKNOWN
                )
                for uid in ids
            ]
        )
        out[insert_at:insert_at] = synthetic
    return out


# --------------------------------------------------------------------------- #
# Legalize — a tool call's ``arguments`` must be a JSON-object string on the wire.
# --------------------------------------------------------------------------- #
def wire_valid_arguments(arguments: Any) -> bool:
    """True when *arguments* is a string that decodes to a JSON object.

    A tool call carries ``arguments`` as an opaque JSON string, and a strict
    renderer re-parses it at request-render time (vLLM's ``deepseek_v4``
    ``_postprocess_messages`` does ``json.loads`` on it), so anything that isn't a
    string decoding to a JSON *object* — an unterminated string from a
    non-``length`` truncation, an empty ``""``, a bare scalar/array, a raw ``dict``
    that never got serialized — makes the provider reject the whole request.
    Shared by the wire legalizer here and the session-layer accumulator's integrity
    check so the two can't drift on what "valid" means.
    """
    if not isinstance(arguments, str):
        return False
    try:
        # ValueError covers both malformed JSON and integers beyond the conversion limit.
        # RecursionError covers excessive nesting; neither may escape this total predicate.
        return isinstance(json.loads(arguments), dict)
    except (ValueError, RecursionError):
        return False


# All C0 control chars (tab/newline/CR included) plus DEL, collapsed to a space so
# a preview stays a single log line — stricter than ``audit._scrub_string``, which
# keeps tab/newline because audit detail is JSON-dumped and rendered multi-line.
# Built via chr()/range() rather than literal ``\xNN`` escapes to keep control
# bytes out of this source file.
_ARGS_PREVIEW_CONTROL_RE = re.compile(
    "[" + re.escape("".join(chr(c) for c in range(0x20)) + chr(0x7F)) + "]"
)


def tool_args_preview(arguments: Any) -> str:
    """A short, credential-scrubbed, single-line preview of a tool call's raw
    ``arguments`` (any type), safe to emit into logs.

    Tool arguments are model/user-controlled and can carry secrets (a token in a
    bash command, a password in a connection string) or raw control characters
    (CR/LF → multi-line / log-injection artifacts).  Mirroring
    ``audit._scrub_string``: :func:`redact_credentials` runs over the *full* value
    first — so a secret straddling the 120-char cut isn't half-shown past the
    pattern's reach — then every control char collapses to a space, then the result
    is capped.  Shared by the wire legalizer and the session-layer
    ``stream.tool_args_malformed`` warning so both log sites are equally safe.
    """
    text = arguments if isinstance(arguments, str) else repr(arguments)
    return _ARGS_PREVIEW_CONTROL_RE.sub(" ", redact_credentials(text))[:120]


def legalized_arguments(arguments: Any) -> str | None:
    """A wire-valid replacement for *arguments*, or ``None`` if already valid.

    A raw ``dict`` (an internal shape that reached the wire seat) is serialized;
    anything else that fails :func:`wire_valid_arguments` collapses to ``"{}"``.
    The value is cosmetic on replay — a malformed call was already answered with a
    "retry with valid JSON" result, and the model consumes that result, not its own
    prior arguments — so an empty object drops nothing a strict renderer would keep.
    """
    if wire_valid_arguments(arguments):
        return None
    if isinstance(arguments, dict):
        try:
            return json.dumps(arguments)
        except (TypeError, ValueError, RecursionError):
            return "{}"
    return "{}"


def legalize_tool_call_entry(tc: dict[str, Any]) -> dict[str, Any] | None:
    """A legalized copy of one wire tool-call entry, or ``None`` when its
    ``arguments`` are already wire-valid — or its ``function`` is not a dict
    (someone else's malformation to surface, not silently rename).

    Emits the standard ``wire.tool_args_legalized`` breadcrumb when it fixes
    an entry.  The ONE per-entry legalizer: shared by
    :func:`sanitize_tool_call_arguments` and the Google fidelity swap
    (``providers/_google.py``), which re-applies the same floor to the raw
    provider dicts it swaps over the sanitized mirror — so the two seats
    cannot drift on what "wire-valid" means or on the diagnosis trail.
    """
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return None
    replacement = legalized_arguments(fn.get("arguments"))
    if replacement is None:
        return None  # already wire-valid — leave byte-for-byte untouched
    log.debug(
        "wire.tool_args_legalized",
        tool=fn.get("name", "?"),
        call_id=tc.get("id", ""),
        raw_preview=tool_args_preview(fn.get("arguments")),
    )
    return {**tc, "function": {**fn, "arguments": replacement}}


def sanitize_tool_call_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *messages* with every assistant tool call's ``arguments`` made
    wire-valid — the legalize pass (see the module docstring).

    The stream accumulator commits ``arguments`` verbatim, and the only guard that
    drops a malformed tool call is ``finish_reason == "length"``
    (``ChatSession._finalize_stream_result``); a model that emits invalid JSON with a
    ``stop`` / ``tool_calls`` finish reason slips through, and one such turn then
    poison-pills every later request that replays it on a strict renderer.  This
    legalizes each offending ``arguments`` to a JSON-object string.

    Faithful and cheap, exactly like :func:`repair_wire_messages`: the canonical
    ``Turn`` trajectory keeps the raw model output (this mutates only the transient
    wire copy), and the pass is copy-on-write + identity-preserving — a
    conversation with no malformed call is returned unchanged (same object).
    """
    out: list[dict[str, Any]] | None = None  # copy-on-write: None until first fix
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        repaired: list[dict[str, Any]] | None = None
        for ci, tc in enumerate(msg["tool_calls"]):
            fixed = legalize_tool_call_entry(tc)
            if fixed is None:
                continue
            if repaired is None:
                repaired = list(msg["tool_calls"])
            repaired[ci] = fixed
        if repaired is not None:
            if out is None:
                out = list(messages)
            out[idx] = {**msg, "tool_calls": repaired}
    return messages if out is None else out


def restore_provider_tool_ids(
    messages: list[dict[str, Any]], id_map: dict[str, str]
) -> list[dict[str, Any]]:
    """Return *messages* with session-minted sub-agent tool ids mapped back to
    the provider's own ids — the id half of the legalize pass, applied at the
    AGENT wire seam.

    *id_map* is the per-``_run_agent`` ``{minted_id: provider_original_id}``
    record built at the mint site.  Rewriting assistant ``tool_calls[*].id``
    and tool ``tool_call_id`` back to the provider originals makes every wire
    representation agree: the provider-native ``tool_use`` block (which holds
    the provider id verbatim and must never be rewritten — its bytes sit under
    the turn's reasoning signature), the top-level ``tool_calls`` mirror, and
    the ``tool_result``.  A translator that replays the native lane and one
    that rebuilds from ``tool_calls`` therefore emit the same ids, so the
    pairing holds on both paths.  The minted id stays the internal key
    (registry / DOM / recall / cancel ledger) untouched — only the transient
    wire copy is mapped.

    Replaying the provider's own ids to the producing provider is the proven
    prior behaviour, including the duplicate-ish ids a local server that
    reissues per-response ids ("call_0") produces — an agent run is pinned to
    one provider, so the ids always return to the backend that issued them.
    Ids not in the map (uuid back-fills, an unparented run that never minted)
    pass through untouched; recovery is by MAP ONLY, never by string-splitting
    the mint suffix (provider ids can contain surprising characters,
    including the mint's own delimiter).

    Copy-on-write + identity-preserving, exactly like
    :func:`sanitize_tool_call_arguments`: an empty map or a conversation with
    no minted id returns the same object.
    """
    if not id_map:
        return messages
    out: list[dict[str, Any]] | None = None  # copy-on-write: None until first fix
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            repaired: list[dict[str, Any]] | None = None
            for ci, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id")
                original = id_map.get(tc_id) if isinstance(tc_id, str) else None
                if original is None or original == tc_id:
                    continue
                if repaired is None:
                    repaired = list(msg["tool_calls"])
                repaired[ci] = {**tc, "id": original}
            if repaired is not None:
                if out is None:
                    out = list(messages)
                out[idx] = {**msg, "tool_calls": repaired}
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            original = id_map.get(tc_id) if isinstance(tc_id, str) else None
            if original is not None and original != tc_id:
                if out is None:
                    out = list(messages)
                out[idx] = {**msg, "tool_call_id": original}
    return messages if out is None else out


# --------------------------------------------------------------------------- #
# Time — what the stored times tell the model; runs BEFORE the fold.
# --------------------------------------------------------------------------- #
def add_times(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tell the model the time, from the times stored with the turns.

    A tool result closes with its line, after everything the tool wrote.  The first user turn, and
    any that comes after a break, is followed by an operator turn with the time.  A wake counts: it
    is a user turn without text.  The note that the loop goes on from after a compaction
    (``compaction_resume``) is stored with a time too, and is sent as a wake is, behind a user turn
    without text.
    :mod:`turnstone.core.turn_clock` has the wording and the reasons.

    What a turn renders depends only on the turns before it, so nothing already sent changes as the
    conversation grows.  A turn stored without a time renders as it is.

    A rendered turn gives up its stored time, so a second pass changes nothing.  Never mutates its
    input.
    """
    out: list[dict[str, Any]] = []
    last_given = ""
    for msg in messages:
        role = msg.get("role")
        timed = role in ("user", "tool", "system")
        turn_time = TurnTime.from_meta(msg.get("_time")) if timed else None
        if turn_time is None:
            out.append(msg)
            continue
        untimed = {key: value for key, value in msg.items() if key != "_time"}
        if role == "tool":
            out.append(_append_text_block(untimed, result_line(turn_time)))
        else:
            if msg.get("_source") == "compaction_resume" and role == "system":
                out.append({"role": "user", "content": ""})
            out.append(untimed)
            if not after_break(turn_time.at, last_given):
                continue
            out.append({"role": "system", "_source": "time", "content": time_note(turn_time.at)})
        last_given = turn_time.at
    return out


# --------------------------------------------------------------------------- #
# Fold — operator-context representation (A); runs BEFORE repair on the wire.
# --------------------------------------------------------------------------- #
def fold_system_turns(
    messages: list[dict[str, Any]],
    *,
    supports_mid_conversation_system: bool,
    nonce: str,
) -> list[dict[str, Any]]:
    """Fold first-class operator-context system turns into the preceding turn.

    First-class ``{"role": "system", "_source": ...}`` turns carry operator
    context (advisories / nudges / interjections — see
    ``tool_advisory.make_system_turn``).  Models WITHOUT native mid-conversation
    system support can't take a ``system`` message mid-array, so each such turn
    is wrapped in a nonce-delimited ``[start system-reminder_{nonce}]`` fence
    (:func:`turnstone.core.fence.wrap`) — the system prompt declares the exact
    *nonce* as the sole trusted marker via
    ``build_operator_instruction_declaration`` — and appended to the preceding
    wire turn's content, then dropped from the list.

    Forgery defence is two-layer: ``fence.wrap`` neutralises the operator body's
    closing marker (break-out), and every text host that came from outside (any
    message but a system message and the model's own turns) is neutralised
    before any real fence is appended (forge-in): its markers are defanged and
    the session's token itself is removed, so of the text from outside, only a
    fence appended here carries the token.  This includes terminal hosts with no
    following operator turn and native lanes that inherit a non-native primary's
    trust declaration during fallback.  The host pass runs before folding so it
    can never defang a real fence appended here.  An attachment, which joins the
    request later, is cleaned where it joins; text inside an image, a natively
    read PDF or a hosted search's results and citations (which replay in the
    assistant turn's native blocks) is beyond the reach of any text pass.  The
    model's own turns replay as it wrote them; text from outside that the
    framework writes into an assistant turn (what a compaction summary quotes, a
    hosted search's citations footer) or a system turn (a queued message) is
    cleaned where it is composed, and the summarizer reads cleaned history.  So
    the token reaches the model's history from outside only inside a search
    result or a citation, which sit in the model's own turns, where the
    declaration says a block is never the operator's; anywhere else, a block
    with it is one the model wrote itself.

    Native models (*supports_mid_conversation_system*) keep the turns inline —
    the provider converter emits them as real ``system`` messages.  Base-prompt
    system messages (no ``_source``) pass through.  Consecutive operator turns
    fold onto the shared predecessor in order, so the wire never carries two
    adjacent ``system`` messages.  An operator turn with no predecessor (should
    not occur — they follow the turn they relate to) is kept standalone so
    nothing is silently dropped.  One whose predecessor is a base-prompt system
    message (an operator turn first in the trajectory, such as a ``/skill`` hint
    on an empty session) folds into that trusted message as it stands: the
    declaration it carries names the token.  An operator turn whose predecessor
    is an *assistant* turn is a contract violation (operator context must ride a
    user/tool input turn, not the model's own output): it is logged, not raised
    — it degrades to a fold, since the nonce still gates trust regardless of
    host turn.

    Returns a transient copy as wire dicts; the input is untouched.  The fold's
    content-merge / host-escape logic keys directly on the wire content shape.
    """
    safe_messages: list[dict[str, Any]] | None = None
    for idx, msg in enumerate(messages):
        safe = (
            neutralize_message_fence_markers(msg, fence.SYSTEM_REMINDER_TAG, token=nonce)
            if msg.get("role") not in ("system", "assistant")
            else msg
        )
        if safe is not msg:
            if safe_messages is None:
                safe_messages = list(messages)
            safe_messages[idx] = safe
    prepared = messages if safe_messages is None else safe_messages
    if supports_mid_conversation_system:
        return prepared
    out: list[dict[str, Any]] = []
    for msg in prepared:
        if msg.get("role") == "system" and msg.get("_source"):
            raw = msg.get("content")
            text = raw if isinstance(raw, str) else str(raw or "")
            wrapped = fence.wrap(text, nonce, fence.SYSTEM_REMINDER_TAG)
            if out:
                if out[-1].get("role") == "assistant":
                    # Operator context must follow a user/tool *input* turn, never
                    # an assistant *output* turn: producers maintain this (the
                    # user/tool drain seams + the synthetic wake turn give every
                    # nudge a non-assistant predecessor).  Folding onto the model's
                    # own turn would splice operator markup into its prior output.
                    # Unreachable today; warn loudly so a future producer that
                    # breaks the invariant surfaces instead of silently corrupting
                    # authorship.  Degrade (still fold) rather than crash the turn —
                    # the harm is OOD voice, not a trust breach (the nonce still
                    # gates operator trust regardless of host turn).
                    log.warning(
                        "operator-context system turn (_source=%s) is folding onto "
                        "an assistant turn; operator context should follow a "
                        "user/tool turn",
                        msg.get("_source"),
                    )
                out[-1] = _append_text_block(out[-1], wrapped)
            else:
                out.append(msg)
            continue
        out.append(msg)
    return out


def neutralize_message_fence_markers(
    msg: dict[str, Any],
    tag: str,
    *,
    token: str,
) -> dict[str, Any]:
    """Return a copy of *msg* with *tag* fence markers defanged in plaintext.

    This is the shared copy-on-write trust-boundary pass for operator and sender
    fences, over canonical string/multipart text.  Callers pass only text that
    came from outside, which carries no provider-native lane: system messages
    are trusted, and assistant turns replay as returned, native blocks included,
    which can hold a hosted search's results and citations that no text pass
    reaches.  Never mutates *msg*.

    *token*, the fence's session token, is also removed wherever it appears
    (:func:`turnstone.core.fence.remove_token`): the declarations trust a block
    by its token alone, and a leaked copy can come back inside a marker spelled
    with invisible or lookalike characters that the defang does not match.
    """

    def _safe(text: str) -> str:
        return fence.remove_token(fence.neutralize(text, tag, opening=True), token)

    updates: dict[str, Any] = {}
    content = msg.get("content")
    if isinstance(content, str):
        safe = _safe(content)
        if safe != content:
            updates["content"] = safe
    elif isinstance(content, list):
        safe_parts: list[Any] | None = None
        for idx, part in enumerate(content):
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                text = part["text"]
                safe = _safe(text)
                if safe != text:
                    if safe_parts is None:
                        safe_parts = list(content)
                    safe_parts[idx] = {**part, "text": safe}
        if safe_parts is not None:
            updates["content"] = safe_parts
    return msg if not updates else {**msg, **updates}


def _append_text_block(msg: dict[str, Any], block: str) -> dict[str, Any]:
    """Return a copy of *msg* with *block* appended to its content as text.

    String content gets a tail block; list content appends to its last part when
    that is text, else as a new last part.  Never into an earlier text part: an
    attached file follows the part that names it, and *block* would come between
    them.  Never mutates *msg* — the fold holds the read-only contract on the
    entries it threads through.
    """
    copy = dict(msg)
    content = copy.get("content")
    if isinstance(content, str):
        copy["content"] = f"{content}\n\n{block}" if content else block
    elif isinstance(content, list):
        last = content[-1] if content else None
        if isinstance(last, dict) and last.get("type") == "text":
            copy["content"] = [*content[:-1], {**last, "text": f"{last['text']}\n\n{block}"}]
        else:
            copy["content"] = [*content, {"type": "text", "text": block}]
    else:
        copy["content"] = block
    return copy


def _is_empty_wire_content(content: Any) -> bool:
    """True when *content* carries nothing the wire can send.

    ``None`` / blank string / empty list count as empty; a list with any parts
    (text, image, document) does not.
    """
    if content is None:
        return True
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, list):
        return len(content) == 0
    return False


def drop_empty_user_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop user turns with empty content.

    Runs AFTER the fold so a fold-path wake turn (which a nudge folds into and
    thereby fills) is kept, while a still-empty synthetic user turn — invalid on
    every provider wire — is removed.  Identity-preserving: returns *messages*
    unchanged when no user turn is empty, so the common path is allocation-free.

    The empty check keys on the wire content shape directly.
    """

    def _drop(m: dict[str, Any]) -> bool:
        return m.get("role") == "user" and _is_empty_wire_content(m.get("content"))

    drop_idx = {i for i, m in enumerate(messages) if _drop(m)}
    if not drop_idx:
        return messages
    return [m for i, m in enumerate(messages) if i not in drop_idx]
