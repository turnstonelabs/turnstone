"""Canonical trajectory model — the provider-NEUTRAL typed ``Turn``.

This is the in-memory representation of a conversation turn that the wire-shape
refactor narrows onto: storage deserializes rows into ``Turn``s, the lowering layer
prepares them for a provider family, and the per-provider translators format them.
It is a *typing* of the message shape that already exists (OpenAI-like dicts plus the
``_``-prefixed side-channel keys), not a provider-specific shape — provider-typed
canonical would break cross-provider resume.

Field set and rationale: ``docs/design/canonical-trajectory-ideal-target.md`` §2.

NOTE: non-text content rides as ``AttachmentRef`` — a reference to a content-addressed
blob in ``workstream_attachments``.  ``Turn``s never carry bytes, and the dict bridge
carries only the ``{type: kind, attachment_id}`` placeholder.  Each output boundary (the
model-dispatch path, the ``/history`` display, export) materializes the placeholder to an
inline part by point-lookup against the blob store, via :func:`resolve_attachment_parts`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


class Role(StrEnum):
    """The four canonical roles.  ``developer`` collapses into ``SYSTEM`` at ingest
    (every consumer already treats them identically); operator-context turns are
    ``SYSTEM`` turns with a non-``None`` :attr:`Turn.source`."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


class EffectStatus(StrEnum):
    """The typed disposition of a tool call's *effect* — the machine-readable
    twin of the prose the result body already carries.

    Rides ``TurnMeta.extra["effect_status"]`` (wire-invisible, like the other
    side-channel meta): the *model* reads the body, while *deterministic*
    consumers — a re-issue guard, owner-side compensation — read this. The
    ``unknown`` vs ``none`` split is the load-bearing one (HYPOTHESIS.md
    effect-record appendix: *unknown, never none*): an unobserved outcome must
    not read as "did not happen." ``None`` (the field unset) means an ordinary
    result that no producer classified — not a fourth status.
    """

    COMMITTED = "committed"  # ran to completion; effects, if any, landed
    NONE = "none"  # definitively did nothing (denied / never started)
    UNKNOWN = "unknown"  # stopped mid-flight; may or may not have acted
    PARTIAL = "partial"  # ran part-way
    ROLLED_BACK = "rolled_back"  # ran, then reverted


class EarlyFinish(StrEnum):
    """What ended a turn before it was done; a turn that ended by itself has none.

    Rides ``TurnMeta.extra["finish"]`` and the row's private metadata.  :mod:`child_report
    <turnstone.core.child_report>` reads it, so that a parent never takes such a reply of its
    child for an answer.  Never sent to the model or shown in a public projection.
    """

    LENGTH = "length"  # the reply was cut at the model's output limit
    FILTERED = "content_filter"  # a content filter stopped the reply
    BROKEN_OFF = "broken_off"  # the provider ended the reply early for a reason of its own
    STOPPED = "cancelled"  # a Stop broke off the reply, or the call this tool result answers
    PAUSED = "paused"  # the model had been asked to wrap up for a compaction, and stopped here


@dataclass(slots=True)
class TextBlock:
    """Portable text content."""

    text: str


@dataclass(slots=True)
class AttachmentRef:
    """A reference to attachment bytes held in the content-addressed blob store.

    Non-text content is carried *by reference* (never inline bytes): the model-dispatch
    path resolves ``attachment_id`` to bytes and expands it to the provider-neutral
    inline wire part before provider admission.  ``kind`` is the placeholder type —
    ``"image"``, ``"document"`` (text docs), ``"pdf"``, or ``"audio"``.  The
    dict-bridge keys off ``attachment_id`` and is kind-agnostic, so new kinds
    need no change here.
    """

    attachment_id: str
    kind: str


ContentBlock = TextBlock | AttachmentRef


PROVENANCE_META_KEY = "provenance"
# The provider-native lane's replay cost, in tokens: what the producing provider
# appended inside one response (server-side search results) that the next request
# carries back verbatim with the blocks.  The chars-per-token measure cannot see
# those blocks, so the turn records the provider's own count
# (``UsageInfo.appended_prompt_tokens``) and the estimators charge it like the
# fixed image charge.  Lane-aware at the reader: only the producing provider
# replays the lane, so only a request to that provider carries the cost.
NATIVE_TOKENS_META_KEY = "native_tokens"
# No response appends more than a context window holds, and the largest window today is
# about two million tokens.  A count above this is a broken or hostile usage report, and the
# one decoder below refuses it, so it can neither be persisted with the turn nor reach the
# estimators' arithmetic.
NATIVE_TOKENS_CAP = 1 << 21


def native_tokens_from(raw: object) -> int:
    """Read a stored, reported or projected native-lane token count leniently.

    A positive ``int`` no larger than :data:`NATIVE_TOKENS_CAP` is the count; anything else
    (absent, corrupt, a bool, zero, an implausible magnitude) is 0, mirroring the other meta
    decoders' degrade-not-crash posture.  Every writer and reader of the count goes through
    this one function.
    """
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 < raw <= NATIVE_TOKENS_CAP:
        return raw
    return 0


FINISH_META_KEY = "finish"
# What a Stop leaves at the end of the reply it broke off, or alone when no word had come yet.  The
# model reads it in its own history.
STOPPED_REPLY_NOTE = "[generation cancelled before completion]"


# Some providers' own words for an early end, beside ``length`` and ``content_filter``.  A word that
# isn't listed leaves no mark, because a server can have its own word for a normal end as well.
_EARLY_FINISH_REASONS = {
    "model_context_window_exceeded": EarlyFinish.LENGTH,
    "sensitive": EarlyFinish.FILTERED,
    "abort": EarlyFinish.BROKEN_OFF,
    "aborted": EarlyFinish.BROKEN_OFF,
    "insufficient_system_resource": EarlyFinish.BROKEN_OFF,
    "network_error": EarlyFinish.BROKEN_OFF,
    "pause_turn": EarlyFinish.BROKEN_OFF,
    "repetition": EarlyFinish.BROKEN_OFF,
}


def early_finish_from(raw: object) -> EarlyFinish | None:
    """Read a stored mark, or a provider's finish reason: ``None`` for any but an early one."""
    if not isinstance(raw, str):
        return None
    try:
        return _EARLY_FINISH_REASONS.get(raw) or EarlyFinish(raw)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class TurnProvenance:
    """Immutable identity of the model attempt that produced a turn.

    The four fields are request facts, captured from one resolved serving lane
    and the caller's already-pinned principal.  They deliberately exclude the
    endpoint URL and credential: both can contain secrets, while neither is
    needed to distinguish a registry binding for audit or accounting.

    The serialized form rides ``TurnMeta.extra[PROVENANCE_META_KEY]``.  Empty
    strings and generation zero are explicit "not registry/auth scoped"
    values for direct CLI, eval, and test lanes; they are not omitted so every
    accepted model turn has one stable four-axis shape.
    """

    model_alias: str = ""
    backend_model_id: str = ""
    registry_generation: int = 0
    acting_principal_id: str = ""

    def to_meta(self) -> dict[str, str | int]:
        """Return the JSON-safe well-known metadata object."""
        return {
            "model_alias": self.model_alias,
            "backend_model_id": self.backend_model_id,
            "registry_generation": self.registry_generation,
            "acting_principal_id": self.acting_principal_id,
        }

    @classmethod
    def from_meta(cls, raw: Any) -> TurnProvenance | None:
        """Decode a stored provenance object, rejecting torn/corrupt shapes.

        A partially trustworthy identity is worse than no identity: consumers
        could join it to the wrong registry generation or principal.  Require
        every axis with its exact scalar type and tolerate future sibling keys
        by projecting only the four fields owned here.
        """
        if not isinstance(raw, dict):
            return None
        model_alias = raw.get("model_alias")
        backend_model_id = raw.get("backend_model_id")
        registry_generation = raw.get("registry_generation")
        acting_principal_id = raw.get("acting_principal_id")
        if (
            not isinstance(model_alias, str)
            or not isinstance(backend_model_id, str)
            or not isinstance(registry_generation, int)
            or isinstance(registry_generation, bool)
            or registry_generation < 0
            or not isinstance(acting_principal_id, str)
        ):
            return None
        return cls(
            model_alias=model_alias,
            backend_model_id=backend_model_id,
            registry_generation=registry_generation,
            acting_principal_id=acting_principal_id,
        )


TURN_TIME_META_KEY = "time"
# Longer than any call can run, so a corrupt stored value is dropped instead of rendered.
_RAN_MS_CAP = 10**12
# The one shape a stored time may have.  It is rendered into requests, so a value that does not
# match, whatever put it there, is dropped rather than sent.  A hand-written TZ can have seconds in
# its offset.
_ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?[+-]\d{2}:\d{2}(?::\d{2})?")


def iso_time_or_empty(raw: object) -> str:
    """*raw* when it is a real ISO 8601 time with a numeric offset, else ``""``."""
    if not isinstance(raw, str) or not _ISO_TIME.fullmatch(raw):
        return ""
    try:
        datetime.fromisoformat(raw)
    except ValueError:  # the right shape, but no such day or hour
        return ""
    return raw


@dataclass(frozen=True, slots=True)
class TurnTime:
    """When a turn entered the conversation, read once and stored with it.

    ``at`` is the wall-clock time with its offset, kept as text: a request renders the stored
    text, so it sends the same bytes on any node and in any time zone.  ``ran_ms`` is how long a
    tool call executed, without the wait for its own approval or for a worker (a task agent's
    includes the approvals its steps waited for); ``None`` when nothing measured it.
    Rides ``TurnMeta.extra[TURN_TIME_META_KEY]``; :mod:`turnstone.core.turn_clock` reads the
    clock and says what a request shows.
    """

    at: str
    ran_ms: int | None = None

    def to_meta(self) -> dict[str, str | int]:
        """Return the JSON-safe metadata object."""
        meta: dict[str, str | int] = {"at": self.at}
        if self.ran_ms is not None:
            meta["ran_ms"] = self.ran_ms
        return meta

    @classmethod
    def from_meta(cls, raw: Any) -> TurnTime | None:
        """Decode a stored time; ``None`` for anything this class did not write.

        A run time that does not decode is dropped alone: the time itself still holds.
        """
        if not isinstance(raw, dict):
            return None
        at = iso_time_or_empty(raw.get("at"))
        if not at:
            return None
        ran_ms = raw.get("ran_ms")
        if isinstance(ran_ms, int) and not isinstance(ran_ms, bool) and 0 <= ran_ms <= _RAN_MS_CAP:
            return cls(at=at, ran_ms=ran_ms)
        return cls(at=at)


@dataclass(slots=True)
class ToolCall:
    """A client (locally-executed) tool call.  Server-side tool calls live in
    :class:`ProviderNative`, not here.  ``arguments`` stays the raw JSON string the
    model emitted, so it round-trips byte-exact (no re-serialization drift)."""

    id: str
    name: str
    arguments: str


@dataclass(slots=True)
class ProviderNative:
    """The one opaque provider-native lane (reasoning, server-tool results, …).

    Replayed verbatim to the producing provider and dropped (rebuilt from the neutral
    fields) for any other.  Signed, encrypted, and structured blocks are opaque on the
    wire path.  Only assistant turns carry it, and trust-boundary lowering never edits
    it: it replays as the provider returned it, a hosted search's results and citations
    (text from outside, beyond any text pass) included.  The UI display projection also
    reads selected blocks.
    """

    producer: str
    blocks: tuple[Any, ...] = ()


@dataclass(slots=True)
class TurnMeta:
    """Sidecar metadata: the object itself never reaches the wire.

    Lowering tells the model two of its values: a shared workstream's ``"sender"`` and the turn's
    ``"time"`` (:data:`TURN_TIME_META_KEY`).  A compaction quotes two more in its summary, the words
    of a ``user_interjection`` and the turns in ``"said"``.  Nothing else here is model-visible.

    ``event_id`` is the per-ws SSE ``Last-Event-ID`` resume cursor;
    ``commit_key`` is the storage idempotency identity used only to reconcile a
    live-to-durable history handoff. ``extra`` holds open metadata under
    well-known keys — ``"source_meta"`` (an operator-context
    ``system`` turn's structured per-kind fields, e.g. ``watch_triggered``'s
    ``watch_name`` / ``command`` / poll counters; persisted in the
    ``conversations.meta`` column, surfaced to the FE for per-kind rendering) and
    ``"attachments_meta"`` (display metadata for by-reference attachments) and
    ``"provenance"`` (the immutable model alias / backend id / registry
    generation / acting-principal tuple captured by the successful attempt) and
    ``"finish"`` (what ended the turn early, see :class:`EarlyFinish`) and, on
    ASSISTANT turns, ``"native_tokens"`` (the provider-native lane's replay cost, see
    :data:`NATIVE_TOKENS_META_KEY`) and, on TOOL turns, ``"agent_ws_id"`` (the sub-agent
    that the call ran).
    Two keys live in memory only, for the compactions of one run: ``"said"`` (what the user said, as
    turns: all that a summary quotes, a sub-agent's task in front, or on an ASSISTANT turn that they
    refused its calls) and ``"comment"`` (a USER turn typed with an approval, which adds to the
    message before it).
    Storage-backed canonical loads also carry ``"storage_attachment_ids"`` (the
    raw ordered row ref-list used only to make fork retention fail-closed) and,
    on TOOL turns, ``"acting_principal"`` (the principal whose turn executed
    the effect, for revocation and audit).  Both are persistence-only side
    channels: dict/wire projection deliberately ignores them, so no public
    payload can carry the audit identity."""

    event_id: int | None = None
    commit_key: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Turn:
    """A single conversation turn — flat and role-discriminated.

    Role-specific fields are optional: ``tool_calls``/``native`` ride ``ASSISTANT``,
    ``tool_call_id``/``is_error`` ride ``TOOL``, ``source`` marks an operator-context
    ``SYSTEM`` turn.  Flat rather than a per-role union because every validity/lowering
    pass is a ``role`` switch-statement state machine; a union would force isomorphic
    ``isinstance`` ladders and fight the one-row-one-``Turn`` storage bridge.
    """

    role: Role
    content: tuple[ContentBlock, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False
    source: str | None = None
    native: ProviderNative | None = None
    meta: TurnMeta = field(default_factory=TurnMeta)

    @property
    def text(self) -> str:
        """The turn's text content — the FTS projection and the str fast-path.

        Joins the text of every non-empty :class:`TextBlock` with a
        newline — adjacent blocks are distinct spans (an assistant's text
        around a tool use, a user's text beside an attachment), and a
        bare concatenation fused the last word of one to the first word
        of the next in every downstream read (FTS tokens, notification
        bodies, ``final_assistant_text``).  Non-text blocks (attachments)
        contribute nothing (you cannot full-text-search an image)."""
        return "\n".join(t for t in (b.text for b in self.content if isinstance(b, TextBlock)) if t)

    @property
    def effect_status(self) -> EffectStatus | None:
        """The typed effect disposition recorded on a TOOL turn, or ``None`` if
        unset (an ordinary, unclassified result). Read by deterministic
        consumers; never sent to the model. Lenient on a corrupt stored value
        (returns ``None`` rather than raising), mirroring the meta decoders."""
        raw = self.meta.extra.get("effect_status")
        if not raw:
            return None
        try:
            return EffectStatus(raw)
        except (ValueError, TypeError):
            # ValueError: not a known status string. TypeError: a corrupt
            # non-string value (e.g. a dict survived into the meta). Mirror the
            # meta decoders and degrade to None rather than crash a consumer.
            return None

    @property
    def agent_ws_id(self) -> str:
        """The sub-agent that this TOOL turn's call ran, or ``""``.

        A page finds the sub-agent and its steps by this id, never by the call's: some servers
        number the calls of every reply from ``call_0``.  The model doesn't see it."""
        raw = self.meta.extra.get("agent_ws_id")
        return raw if isinstance(raw, str) else ""

    @property
    def early_finish(self) -> EarlyFinish | None:
        """What ended this turn before it was done, or ``None`` for one that ended by itself."""
        return early_finish_from(self.meta.extra.get(FINISH_META_KEY))

    @property
    def time(self) -> TurnTime | None:
        """When this turn entered the conversation, or ``None`` for one stored without a time."""
        return TurnTime.from_meta(self.meta.extra.get(TURN_TIME_META_KEY))

    @property
    def native_tokens(self) -> int:
        """Tokens the provider-native lane costs when replayed to its producer, or 0.

        Recorded by the producing call from the provider's own count of what it appended
        inside the response (``UsageInfo.appended_prompt_tokens``).  A turn without a native
        lane replays nothing, whatever its metadata says (a length-truncated turn keeps its
        metadata after its lane is dropped).  Lenient on a corrupt stored value, like the other
        meta readers."""
        if self.native is None:
            return 0
        return native_tokens_from(self.meta.extra.get(NATIVE_TOKENS_META_KEY))

    # -- construction helpers (blunt the wrapping cost of uniform block content) --
    @classmethod
    def user(cls, text: str, *, turn_time: TurnTime | None = None) -> Turn:
        meta = TurnMeta()
        if turn_time is not None:
            meta.extra[TURN_TIME_META_KEY] = turn_time.to_meta()
        return cls(Role.USER, (TextBlock(text),), meta=meta)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        *,
        tool_calls: tuple[ToolCall, ...] = (),
        native: ProviderNative | None = None,
    ) -> Turn:
        return cls(
            Role.ASSISTANT,
            (TextBlock(text),) if text else (),
            tool_calls=tool_calls,
            native=native,
        )

    @classmethod
    def tool(
        cls,
        tool_call_id: str,
        text: str,
        *,
        is_error: bool = False,
        effect_status: EffectStatus | None = None,
        turn_time: TurnTime | None = None,
    ) -> Turn:
        meta = TurnMeta()
        if effect_status is not None:
            meta.extra["effect_status"] = effect_status.value
        if turn_time is not None:
            meta.extra[TURN_TIME_META_KEY] = turn_time.to_meta()
        return cls(
            Role.TOOL,
            (TextBlock(text),) if text else (),
            tool_call_id=tool_call_id,
            is_error=is_error,
            meta=meta,
        )

    @classmethod
    def system(cls, text: str, *, source: str | None = None) -> Turn:
        return cls(Role.SYSTEM, (TextBlock(text),), source=source)


# --------------------------------------------------------------------------- #
# dict ↔ Turn adapters (the strangler bridge).
#
# The wire/storage path is OpenAI-like dicts plus ``_``-prefixed side channels.
# These adapters are a lossless, byte-identical bridge so the migration to
# ``Turn`` can proceed one boundary at a time: a layer that produces dicts can be
# read as ``Turn``s, and a layer that holds ``Turn``s can hand dicts to a
# not-yet-migrated consumer.  ``turn_to_dict(turn_from_dict(d)) == d`` for every
# shape ``reconstruct_messages`` / the wire path produces (see test_trajectory).
# --------------------------------------------------------------------------- #
def _content_from_raw(raw: Any) -> tuple[ContentBlock, ...]:
    """Map a dict ``content`` value to typed content blocks."""
    if not raw:  # None / "" / [] → empty (reconstruct emits "" for empty turns)
        return ()
    if isinstance(raw, str):
        return (TextBlock(raw),)
    if isinstance(raw, list):
        blocks: list[ContentBlock] = []
        for part in raw:
            if isinstance(part, dict) and part.get("type") == "text":
                blocks.append(TextBlock(part.get("text", "")))
            elif isinstance(part, dict) and part.get("attachment_id"):
                # The by-reference placeholder ``{type: kind, attachment_id}`` —
                # the canonical form for non-text content (bytes resolve at the
                # translator).  A *resolved* inline part never reaches here:
                # resolution is terminal (the wire payload / display output), so
                # such a part is dropped rather than carried as bytes.
                blocks.append(
                    AttachmentRef(attachment_id=part["attachment_id"], kind=part.get("type", ""))
                )
        return tuple(blocks)
    return ()  # unexpected scalar — drop


def _content_to_raw(content: tuple[ContentBlock, ...]) -> str | list[dict[str, Any]]:
    """Inverse of :func:`_content_from_raw`.

    A single text block collapses to a plain string (the 95% case, and what an
    empty turn round-trips to); multiple blocks — or any non-text block — take
    the multipart list form.  The multiple-block rule preserves an all-*text*
    multipart list (the unreadable-attachment placeholder path emits one) instead
    of collapsing it to a joined string.
    """
    if not content:
        return ""
    if len(content) == 1 and isinstance(content[0], TextBlock):
        return content[0].text
    parts: list[dict[str, Any]] = []
    for b in content:
        if isinstance(b, TextBlock):
            parts.append({"type": "text", "text": b.text})
        elif isinstance(b, AttachmentRef):
            # By-reference placeholder; the translator (or reconstruct) resolves
            # it to an inline part via :func:`resolve_attachment_parts`.
            parts.append({"type": b.kind, "attachment_id": b.attachment_id})
    return parts


def sanitize_client_send_ids(value: object) -> list[str]:
    """Normalize an untrusted ``client_send_ids`` payload to its stable form.

    The single filter for the correlation-id list every boundary reads
    (turn reconstruction, /history projection, canonical storage reload) —
    a hardening change lands here once, so the same stored row can never
    project different correlation sets per path.
    """
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def turn_from_dict(msg: dict[str, Any]) -> Turn:
    """Read an OpenAI-like message dict (with ``_``-side channels) as a ``Turn``."""
    role_str = msg.get("role", "")
    # ``developer`` collapses into SYSTEM (zero writers; providers treat them
    # identically, so the wire is unaffected by the normalization).
    role = Role.SYSTEM if role_str in ("system", "developer") else Role(role_str)

    tool_calls = tuple(
        ToolCall(
            id=tc.get("id", ""),
            name=tc.get("function", {}).get("name", ""),
            arguments=tc.get("function", {}).get("arguments", ""),
        )
        for tc in (msg.get("tool_calls") or [])
    )

    native: ProviderNative | None = None
    pc = msg.get("_provider_content")
    if pc is not None:
        native = ProviderNative(producer=msg.get("_producer", ""), blocks=tuple(pc))

    raw_commit_key = msg.get("_commit_key")
    meta = TurnMeta(
        event_id=msg.get("_event_id"),
        commit_key=raw_commit_key if isinstance(raw_commit_key, str) and raw_commit_key else None,
    )
    am = msg.get("_attachments_meta")
    if am is not None:
        meta.extra["attachments_meta"] = am
    # Operator-context per-kind structured fields (``watch_triggered`` etc.).
    # Carried as ONE dict so it maps to one ``conversations.meta`` column / one
    # FE ``meta`` field, rather than scattered ``_``-prefixed siblings.
    sm = msg.get("_source_meta")
    if sm:
        meta.extra["source_meta"] = sm
    # Typed tool-effect disposition (wire-invisible side channel, like the above).
    es = msg.get("_effect_status")
    if es:
        meta.extra["effect_status"] = es
    # Preview-pane descriptor (``open_preview`` tool results) — frontend-facing
    # only; never folded into wire content.
    pv = msg.get("_preview")
    if pv:
        meta.extra["preview"] = pv
    # The sub-agent that ran for the call, for the frontend as well.
    agent = msg.get("_agent_ws_id")
    if agent:
        meta.extra["agent_ws_id"] = agent
    # Per-message sender identity for shared workstreams (who actually sent this
    # user turn). Wire-invisible side channel — folded into the model-visible
    # content at :meth:`ChatSession._prepare_wire_messages` only when the
    # workstream is multi-user; the ``_``-prefixed key itself never reaches the
    # provider (stripped by ``sanitize_messages``).
    sndr = msg.get("_sender")
    if sndr:
        meta.extra["sender"] = sndr
    turn_time = TurnTime.from_meta(msg.get("_time"))
    if turn_time is not None:
        meta.extra[TURN_TIME_META_KEY] = turn_time.to_meta()
    stable_client_send_ids = sanitize_client_send_ids(msg.get("_client_send_ids"))
    if stable_client_send_ids:
        meta.extra["client_send_ids"] = stable_client_send_ids
    provenance = TurnProvenance.from_meta(msg.get("_provenance"))
    if provenance is not None:
        meta.extra[PROVENANCE_META_KEY] = provenance.to_meta()
    native_tokens = native_tokens_from(msg.get("_native_tokens"))
    if native_tokens:
        meta.extra[NATIVE_TOKENS_META_KEY] = native_tokens
    early_finish = early_finish_from(msg.get("_finish"))
    if early_finish is not None:
        meta.extra[FINISH_META_KEY] = early_finish.value

    return Turn(
        role=role,
        content=_content_from_raw(msg.get("content")),
        tool_calls=tool_calls,
        tool_call_id=msg.get("tool_call_id"),
        is_error=bool(msg.get("is_error", False)),
        source=msg.get("_source"),
        native=native,
        meta=meta,
    )


def assistant_meta_envelope(turn: Turn) -> dict[str, Any]:
    """The well-known keys an ASSISTANT turn persists in its row's ``meta`` column.

    The producing call's provenance, the native lane's replay cost and what ended the reply
    early travel together: the builder the live save paths and the atomic fork clone use,
    mirrored on the read side by the storage decoder, so a key added here reaches every copy
    of a turn's row.  A compaction summary marker is no reply; it persists its provenance by
    hand and does not pass through here.
    """
    envelope: dict[str, Any] = {}
    provenance = TurnProvenance.from_meta(turn.meta.extra.get(PROVENANCE_META_KEY))
    if provenance is not None:
        envelope[PROVENANCE_META_KEY] = provenance.to_meta()
    if turn.native_tokens:
        envelope[NATIVE_TOKENS_META_KEY] = turn.native_tokens
    if turn.early_finish is not None:
        envelope[FINISH_META_KEY] = turn.early_finish.value
    return envelope


def turn_to_dict(turn: Turn) -> dict[str, Any]:
    """Render a ``Turn`` back to the OpenAI-like dict shape (inverse of above)."""
    msg: dict[str, Any] = {"role": turn.role.value, "content": _content_to_raw(turn.content)}
    if turn.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in turn.tool_calls
        ]
    if turn.tool_call_id is not None:
        msg["tool_call_id"] = turn.tool_call_id
    if turn.is_error:
        msg["is_error"] = True
    if turn.source is not None:
        msg["_source"] = turn.source
    if turn.native is not None:
        msg["_provider_content"] = list(turn.native.blocks)
        if turn.native.producer:
            msg["_producer"] = turn.native.producer
    if turn.meta.event_id is not None:
        msg["_event_id"] = turn.meta.event_id
    if turn.meta.commit_key is not None:
        msg["_commit_key"] = turn.meta.commit_key
    am = turn.meta.extra.get("attachments_meta")
    if am is not None:
        msg["_attachments_meta"] = am
    sm = turn.meta.extra.get("source_meta")
    if sm:
        msg["_source_meta"] = sm
    es = turn.meta.extra.get("effect_status")
    if es:
        msg["_effect_status"] = es
    pv = turn.meta.extra.get("preview")
    if pv:
        msg["_preview"] = pv
    if turn.agent_ws_id:
        msg["_agent_ws_id"] = turn.agent_ws_id
    sndr = turn.meta.extra.get("sender")
    if sndr:
        msg["_sender"] = sndr
    turn_time = turn.meta.extra.get(TURN_TIME_META_KEY)
    if turn_time:
        msg["_time"] = turn_time
    client_send_ids = turn.meta.extra.get("client_send_ids")
    if isinstance(client_send_ids, list) and client_send_ids:
        msg["_client_send_ids"] = list(client_send_ids)
    provenance = TurnProvenance.from_meta(turn.meta.extra.get(PROVENANCE_META_KEY))
    if provenance is not None:
        msg["_provenance"] = provenance.to_meta()
    if turn.native_tokens:
        msg["_native_tokens"] = turn.native_tokens
    if turn.early_finish is not None:
        msg["_finish"] = turn.early_finish.value
    return msg


def turns_from_dicts(msgs: list[dict[str, Any]]) -> list[Turn]:
    return [turn_from_dict(m) for m in msgs]


def dicts_from_turns(turns: list[Turn]) -> list[dict[str, Any]]:
    return [turn_to_dict(t) for t in turns]


def last_assistant_text(turns: Sequence[Turn]) -> str | None:
    """Text of the most recent assistant turn with non-blank text.

    The SALVAGE walk (partial-work recovery): assistant turns that said
    nothing quotable — tool-call-only, all-reasoning, or whitespace-only
    — are skipped, so the caller recovers the last SUBSTANTIVE assistant
    text, or ``None`` when the trajectory has none.  Skipping means an
    empty final turn falls back to an EARLIER turn's text, which is
    exactly what salvage wants and exactly what a final-answer read must
    NOT do — callers reporting "the final say" (an analyst diagnosis, an
    eval's final_content) should read the last assistant turn directly
    instead of using this walk, and what a child workstream answered is
    in its report (:mod:`turnstone.core.child_report`).
    """
    for t in reversed(turns):
        if t.role is Role.ASSISTANT and t.text.strip():
            return t.text
    return None


def final_assistant_text(turns: Sequence[Turn]) -> str:
    """The LAST assistant turn's text, stripped — ``""`` when the
    trajectory has no assistant turn or its final say was empty
    (tool-call-only, all-reasoning, or whitespace).

    The FINAL-SAY read (optimizer analyst diagnosis, eval final_content):
    NO walk-back — an empty final say reports empty, never replaced by an
    earlier turn's mid-loop narration presented as the conclusion.
    Salvage wants the opposite walk: :func:`last_assistant_text`.
    """
    return next((t.text for t in reversed(turns) if t.role is Role.ASSISTANT), "").strip()


def resolve_attachment_parts(
    messages: list[dict[str, Any]], parts_by_id: dict[str, Any]
) -> list[dict[str, Any]]:
    """Replace by-reference attachment placeholders with resolved inline parts.

    The by-reference content lane reaches the wire (and ``/history`` display) as
    ``{type: kind, attachment_id}`` placeholders in a message's list content;
    *parts_by_id* maps an id to its inline content part — or a *list* of parts
    (one placeholder may expand to several, e.g. a PDF rasterized to one image
    per page for a vision model) — built from the content-addressed blob. This
    shared substitution runs at each output boundary (model dispatch or display):
    a placeholder whose blob is missing (pruned) is dropped, so a consumer never
    sees an unresolved reference. Identity-preserving when no message carries a
    placeholder; never mutates the input.
    """

    def _refs(content: Any) -> bool:
        return isinstance(content, list) and any(
            isinstance(p, dict) and p.get("attachment_id") for p in content
        )

    if not any(_refs(m.get("content")) for m in messages):
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list) or not _refs(content):
            out.append(m)
            continue
        new_parts: list[Any] = []
        for p in content:
            if isinstance(p, dict) and p.get("attachment_id"):
                resolved = parts_by_id.get(str(p["attachment_id"]))
                if isinstance(resolved, list):
                    # One placeholder → several parts (e.g. a PDF rasterized to
                    # one image per page for a vision model).
                    new_parts.extend(resolved)
                elif resolved is not None:
                    new_parts.append(resolved)
                # else: pruned blob — drop the placeholder.
            else:
                new_parts.append(p)
        out.append({**m, "content": new_parts})
    return out


def materialize_attachments(
    messages: list[dict[str, Any]],
    resolve: Callable[[list[str]], dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Expand by-reference attachment placeholders to inline parts at the wire.

    The shared wire-boundary entry point for the by-reference content lane:
    collect the placeholder ids across *messages*, ask *resolve* (a storage
    point-lookup the session hands down) for their inline content parts, and substitute via
    :func:`resolve_attachment_parts`.  A ``None`` resolver (no storage — e.g. a
    unit test or an in-memory sub-agent whose media is already inline) or a
    placeholder-free trajectory is a no-op, so the common path is allocation-free.
    """
    if resolve is None:
        return messages
    ids = sorted(
        {
            str(p["attachment_id"])
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("attachment_id")
        }
    )
    if not ids:
        return messages
    return resolve_attachment_parts(messages, resolve(ids))
