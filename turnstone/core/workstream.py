"""Workstream types — the kind enum, state enum, and per-workstream dataclass.

A workstream is an independent conversation with its own ChatSession and UI
adapter. Lifecycle (create/open/close/set_state/eviction/SSE fan-out) lives
on :class:`turnstone.core.session_manager.SessionManager`; this module only
defines the data types both interactive and coordinator kinds share.
"""

from __future__ import annotations

import enum
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

if TYPE_CHECKING:
    from collections.abc import Callable

    from turnstone.core.session import ChatSession, SessionUI
    from turnstone.core.workstream_lease import WorkstreamLease

# What KIND of work a worker slot holds.  A Literal (not a free-form str)
# so a typo'd comparison or a new dispatch caller passing "commands" is a
# type error instead of a silently never-firing command-window guard —
# the /send defer keys on exactly these values.
WorkerKind = Literal["", "turn", "command"]

# Sanitized operator-facing projection of the accepted-conversation journal.
# Detailed retry bookkeeping stays private to ChatSession; public API rows carry
# only this four-state value so older nodes and unloaded rows can safely default
# to ``healthy`` without exposing commit keys or internal errors.
ConversationPersistenceState = Literal["healthy", "pending", "retrying", "conflict"]
_CONVERSATION_PERSISTENCE_STATES: frozenset[str] = frozenset(get_args(ConversationPersistenceState))


def normalize_conversation_persistence_state(value: Any) -> ConversationPersistenceState:
    """Coerce a peer/session status value to the backward-compatible default."""
    if isinstance(value, str) and value in _CONVERSATION_PERSISTENCE_STATES:
        return cast("ConversationPersistenceState", value)
    return "healthy"


def concrete_method(obj: Any, name: str) -> Callable[..., Any] | None:
    """Return ``obj``'s real ``name`` method, or ``None`` when it has none.

    Sessions and UIs are consumed through optional hooks that compatibility
    shims, older implementations, and test doubles may not carry, so every
    caller of such a hook first has to ask whether this object really
    implements it.  A plain ``getattr`` cannot answer that: ``MagicMock``
    auto-vivifies any missing attribute as a callable child, which would make
    every optional hook look present under unit tests.

    A hook counts as concrete when the object's *type* defines it OR the name
    is bound in the instance ``__dict__``.  The instance term keeps
    deliberately installed per-instance hooks working — including an attribute
    a test assigned on purpose — while auto-vivified mock children, which live
    in ``_mock_children`` and never reach ``__dict__``, stay invisible.  An
    attribute that resolves to a non-callable reads as "no hook".
    """
    instance_fields = getattr(obj, "__dict__", None)
    if not (
        callable(getattr(type(obj), name, None))
        or (isinstance(instance_fields, dict) and name in instance_fields)
    ):
        return None
    method = getattr(obj, name, None)
    return method if callable(method) else None


# ---------------------------------------------------------------------------
# Kind enum — single source of truth for the workstream dispatch classifier
# ---------------------------------------------------------------------------


class WorkstreamHistoryUnavailableError(RuntimeError):
    """A workstream's stored history or settings could not be read while opening or creating it.

    Raised instead of loading an empty history, which would let the workstream be served, and
    written to, as if it had no turns, or taking unread settings for none saved, which would save
    defaults over them.
    """

    def __init__(self, ws_id: str) -> None:
        self.ws_id = ws_id
        super().__init__(
            f"the stored history or settings of workstream {ws_id!r} could not be read; "
            "retry shortly"
        )


class WorkstreamKind(enum.StrEnum):
    """Classifier for which manager hosts a workstream.

    StrEnum so members are drop-in ``str`` replacements for the DB column,
    JSON payloads, and existing ``==`` comparisons against raw strings.
    Narrow internal annotations to this type; wide boundaries (HTTP body,
    DB row) stay ``str`` and parse via ``WorkstreamKind(raw)`` / ``from_raw``
    at the edge.
    """

    INTERACTIVE = "interactive"  # hosted by the node's interactive SessionManager
    COORDINATOR = "coordinator"  # hosted by the console's coordinator SessionManager

    @classmethod
    def from_raw(
        cls,
        value: WorkstreamKind | str | None,
        *,
        default: WorkstreamKind | None = None,
    ) -> WorkstreamKind:
        """Parse an externally-supplied kind value with a fallback for missing data.

        Handles the three shapes that arrive from storage rows and wire
        payloads — already-an-enum, non-empty string, None/empty — so the
        ``WorkstreamKind(x or WorkstreamKind.INTERACTIVE.value)`` dance
        (``or`` short-circuits on a truthy enum member and skips the
        default, forcing every caller to reach for ``.value``) collapses
        into a single predictable call.

        ``default`` defaults to ``INTERACTIVE`` when omitted. Raises
        ``ValueError`` for a non-empty string that doesn't match any
        known kind — callers that want to coerce unknowns to the default
        should catch and fall back explicitly.
        """
        effective_default = default if default is not None else cls.INTERACTIVE
        if value is None or value == "":
            return effective_default
        return cls(value)


# ---------------------------------------------------------------------------
# State enum
# ---------------------------------------------------------------------------


class WorkstreamState(enum.Enum):
    IDLE = "idle"  # waiting for user input
    THINKING = "thinking"  # LLM is streaming
    RUNNING = "running"  # tools executing
    ATTENTION = "attention"  # blocked on approval / plan review
    # Blocked on the intent judge: a Smart Approvals wait, which may still
    # approve the tool batch with no person.  Becomes ATTENTION if a person
    # is needed, RUNNING if the judge approves.
    EVALUATION = "evaluation"
    ERROR = "error"  # last operation failed


# States the orphan reaper (``SessionManager.close_idle`` pass 2 +
# ``StorageBackend.bulk_close_stale_orphans``) is allowed to flip to
# ``closed`` for rows past the staleness cutoff.  Excludes ``ERROR``
# deliberately — error rows are user-investigatable and shouldn't be
# auto-reaped — and excludes ``CLOSED`` (terminal).  Centralized here
# so the storage backends and FakeStorage all agree; if a new transient
# state is added to ``WorkstreamState``, deciding whether it joins
# this set is part of the change rather than an after-the-fact
# audit across three files.
BULK_CLOSE_STATE_VALUES: frozenset[str] = frozenset(
    {
        WorkstreamState.IDLE.value,
        WorkstreamState.THINKING.value,
        WorkstreamState.RUNNING.value,
        WorkstreamState.ATTENTION.value,
        WorkstreamState.EVALUATION.value,
    }
)

# Paging of the saved-session list (``StorageBackend.list_saved_workstreams``
# and ``GET /v1/api/workstreams/saved``). Kept here so the storage query, the
# route's validation and the API schema share one definition: the page size
# when the caller names none, the largest page (a larger ``limit`` is clamped),
# and the longest search text (a longer ``q`` is refused).
SAVED_PAGE_DEFAULT_LIMIT = 50
SAVED_PAGE_MAX_LIMIT = 200
SAVED_SEARCH_MAX_CHARS = 256

# Sort keys of the saved-session list: the columns of the saved table.
SAVED_WORKSTREAM_SORT_KEYS: frozenset[str] = frozenset(
    {
        "updated",
        "name",
        "kind",
        "persona",
        "project",
        "model",
        "message_count",
        "child_count",
        "context_ratio",
        "ws_id",
    }
)


# ---------------------------------------------------------------------------
# Deferred sends
# ---------------------------------------------------------------------------

# Per-workstream backpressure bound shared by BOTH message-acceptance
# surfaces: the deferred-send list below refuses appends at this size
# (the 11th answers the retryable ``queue_full``), and
# ``ChatSession._QUEUE_MAX`` aliases it for the mid-turn interjection
# queue — one constant, so busy-window and command-window sends can
# never silently diverge on saturation behavior.  Each accepted deferred
# entry pins its full message text plus materialized attachment bytes
# for the length of a command window and then costs one unattended
# turn, so acceptance must be bounded.
PENDING_SENDS_MAX = 10

# The interjection queue's per-message character cap, shared by its TWO
# consumers so they cannot drift: ``ChatSession.queue_message`` truncates
# the cleaned text at this bound, and the /send defer-fidelity check
# refuses the interjection fold-in for any deferred entry whose text
# could hit it (routing the entry to a full-fidelity fresh spawn
# instead).  A drift between those sites is exactly the silent-truncation
# bug the defer contract exists to prevent.
INTERJECTION_CAP_CHARS = 2000
# What the queue puts at the end of a message that it cut to the cap.
INTERJECTION_CUT_MARK = "…"


def may_hold_cut_interjection(text: str) -> bool:
    """Whether a message of the user's may hold one that the queue cut to its cap.

    The queue keeps no record of a cut, and a cut message reaches the conversation in several
    shapes: alone, joined with other queued ones, or behind the words of a new turn.  So this
    doesn't look where the mark stands.  It says yes for every text that is long enough to hold
    a cut message and has the mark anywhere, also when the user typed the mark.
    """
    return len(text) >= INTERJECTION_CAP_CHARS and INTERJECTION_CUT_MARK in text


@dataclass
class _PendingSend:
    """One send deferred while the /send order barrier holds.

    A /send that lands while a slash-command worker holds the slot
    (``ws.worker_kind == "command"`` — a manual /compact can hold it for
    minutes) or while earlier deferred entries are still pending is
    answered ``{"status": "queued", "deferred": true, "msg_id": ...}``
    immediately and registered here;
    :func:`turnstone.core.session_routes._drain_pending_sends` dispatches
    it full-fidelity when the slot frees.  This replaces the parked-POST
    design, which encoded "client disconnected" as "message retracted" —
    true only for the web composers' ✕-abort; every bounded caller (the
    coordinator client and the console proxy at timeout=30, SDKs, curl)
    times out instead, and its message was deliberately dropped for the
    whole window.

    ``attempt`` is the prebuilt one-session-capture dispatch closure
    (:func:`turnstone.core.session_routes._make_dispatch_attempt` with
    ``defer_fidelity=True``), so the drain stays endpoint-agnostic —
    everything kind-specific (attachments, spawn metrics, UI hooks) was
    captured at defer time.  ``retracted`` is flipped under ``ws._lock``
    by the DELETE dequeue fall-through; the drain never dispatches a
    retracted entry.

    Durability contract (documented in the API reference): node-local
    and in-memory, the interjection queue's lifetime — entries die with
    the workstream or the process, so "queued" is at-most-once intake,
    not durable acceptance.

    Invariant both the route's order barrier and the drain depend on
    (and the second term of :meth:`Workstream.send_barrier_active`
    exists to honor): **drain not alive ⇒ nothing claimed.**  The drain
    pops an entry only while it lives and re-inserts it at head on ANY
    non-dispatch outcome (rejection or crash), so a dead/absent drain
    means every accepted entry is on the list — the barrier term pair
    (list non-empty OR drain alive) therefore covers the claimed-entry
    window with no third state.

    (No ``priority`` field: dispatch is strictly FIFO — arrival order is
    the contract — and the queued response/event use the route's parsed
    local.  A deferred entry's ``!!!`` prefix still reaches the model:
    the full text dispatches as an ordinary send.)
    """

    msg_id: str
    attempt: Callable[[ChatSession], tuple[bool, dict[str, Any]]]
    retracted: bool = False


# ---------------------------------------------------------------------------
# Workstream dataclass
# ---------------------------------------------------------------------------


@dataclass
class Workstream:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = ""
    state: WorkstreamState = WorkstreamState.IDLE
    session: ChatSession | None = None
    ui: SessionUI | None = None
    worker_thread: threading.Thread | None = None
    error_message: str = ""
    last_active: float = field(default_factory=time.monotonic, repr=False)
    notify_targets: str = "[]"
    # Owning user_id. Populated by the SessionManager so attribution
    # survives across restarts / lazy rehydration.
    user_id: str = ""
    # Classifier reused by both interactive and coordinator managers —
    # no parallel type hierarchy.
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE
    # Non-None for children spawned by a coordinator and for sub-agents.
    parent_ws_id: str | None = None
    # The id of the call that started this sub-agent, in the parent's
    # conversation; None for every other workstream. Only
    # ``SessionManager.create`` sets it.
    parent_call_id: str | None = None
    # The project this workstream is attached to (None = none).  Children
    # inherit the parent's project_id at spawn.
    project_id: str | None = None
    # Slug of the persona the workstream was created with ("" = pre-persona).
    # Display carrier only — the session applies the stamped snapshot from
    # workstream_config, never this field.
    persona: str = ""
    # Durable incarnation fence for every manager-created row. SessionManager
    # persists it atomically with registration and hands it to ChatSession for
    # transactional clone expectations. It survives publication so rollback
    # and hard-delete can reject a same-id replacement exactly.
    _fork_reservation_token: str = field(default="", repr=False)
    # The owner-lease handle for this workstream's row (#988), guarded by ``_lock`` and attached by
    # ``SessionManager`` at create or open. The manager's state and lifecycle writes present its
    # fence whatever the handle's state (a lost handle makes them refused, never unfenced). ``None``
    # only before the lease is attached. The handle stays after its release, so a late write
    # presents the released fence and is refused.
    _lease: WorkstreamLease | None = field(default=None, repr=False)
    # Prepared, bounded lifecycle-publication data for a deferred interactive
    # create. The HTTP setup hook fills these fields before
    # ``SessionManager.commit_create``; ``InteractiveAdapter.emit_created``
    # consumes them while the manager still owns the exact pending
    # reservation. Storage reads and request callbacks stay outside that
    # commit, so created -> terminal ordering is atomic without holding the
    # manager lock across unbounded work.
    _create_event_name: str = field(default="", repr=False)
    _create_clear_ui: bool = field(default=False, repr=False)
    _create_emit_rename: bool = field(default=False, repr=False)
    _create_watch_runner: Any | None = field(default=None, repr=False)
    _create_watch_wake_fn: Callable[[], object] | None = field(default=None, repr=False)
    _create_publication_active: bool = field(default=False, repr=False)
    # True while a terminal path has admitted this exact object but has not
    # yet removed it from the manager registry. Capacity eviction must skip it
    # so it cannot bypass the object's lifecycle lock during durable delete or
    # state-tail drain.
    _lifecycle_terminal_active: bool = field(default=False, repr=False)
    # Tombstone: set by ``SessionManager.close`` under ``_lock`` so a
    # racing ``set_state`` can detect the close before it overwrites
    # the persisted ``state='closed'`` row. Guarded by ``_lock``.
    _closed: bool = field(default=False, repr=False)
    # True while a worker thread is actively running ``ChatSession.send``.
    # Toggled under ``_lock`` by ``turnstone.core.session_worker.send``
    # (and the few sites that spawn workers directly — see
    # ``server.py``'s init-message + retry-after-rewind paths) so
    # concurrent dispatches can safely decide queue-vs-spawn without
    # racing ``Thread.is_alive()``. Used by both interactive and
    # coordinator paths since Stage 2 P1.
    _worker_running: bool = field(default=False, repr=False)
    # What KIND of work the current worker slot holds: "turn" (a send /
    # retry / wake — the default) or "command" (a slash-command worker,
    # including the minutes-long manual /compact).  Written under
    # ``_lock`` by ``session_worker.send`` in the same acquisition that
    # sets ``worker_thread``/``_worker_running`` and the active principal,
    # so readers gating on the running flag see one coherent slot claim. A
    # stale value after the
    # worker exits is harmless — every reader conjoins
    # ``_worker_running``.  The /send route defers (never queues) while
    # this reads "command": the mid-turn interjection queue is
    # turn-shaped (length cap, cross-user guard) and must be
    # unreachable during command windows — deferred entries live on
    # ``_pending_sends`` below.
    worker_kind: WorkerKind = field(default="", repr=False)
    # Authenticated principal that owns the active turn worker. Claimed in
    # the same ``_lock`` transition as ``_worker_running``/``worker_thread``
    # so queue admission never consults the previous turn's sticky session
    # actor while a newly spawned worker is still binding its user context.
    # Empty for internal/unauthenticated workers; readers must still conjoin
    # ``_worker_running``.
    _worker_principal_id: str = field(default="", repr=False)
    # Whether operator force-cancel may abandon this exact worker slot and
    # admit a concurrent successor. Ordinary sends/compactions are cooperative
    # and abandonable; lifecycle mutations that destructively rewrite shared
    # history claim ``False`` so force remains a cancellation request but may
    # not reopen the slot until the mutation exits. Written and owner-cleared
    # atomically with the rest of the worker claim under ``_lock``.
    _worker_force_abandonable: bool = field(default=True, repr=False)
    # Told once when the current worker slot is given up, however that
    # happens. Claimed and cleared with the rest of the worker claim, and
    # called under ``_lock``, so it may only wake somebody.
    _worker_on_release: Callable[[], None] | None = field(default=None, repr=False)
    # Sends deferred while the order barrier holds (full-fidelity
    # pending entries — see :class:`_PendingSend` above), dispatched in
    # arrival order by the per-workstream drain thread when the slot
    # frees.  Appends, retract-marks and claims all happen under
    # ``_lock``.  Node-local and in-memory: entries die with the
    # workstream or the process (the interjection queue's lifetime) —
    # the /send contract documents the at-most-once consequence.
    _pending_sends: list[_PendingSend] = field(default_factory=list, repr=False)
    # Single-flight guard for the drain (a daemon ``threading.Thread``
    # while one is live).  Written under ``_lock``; the drain clears it
    # before exiting so a later deferred send starts a fresh one.
    _pending_drain: threading.Thread | None = field(default=None, repr=False)
    # True once ``SessionManager.commit_create`` (or the non-deferred
    # path through ``SessionManager.create``) has fired the lifecycle
    # ``emit_created`` event for this workstream. Used by
    # :meth:`SessionManager.discard` (warns when set — abandoning an
    # already-advertised ws leaves a stale ``ws_created`` on the wire
    # with no matching ``ws_closed``) and by
    # :meth:`SessionManager.commit_create` itself (no-ops when set,
    # to make the idempotent-second-call and the
    # commit-after-discard caller-bug paths safe). The non-deferred
    # ``create`` sets this immediately before calling
    # ``emit_created``; ``commit_create`` sets it under the manager
    # lock alongside the tracked-ws check so a racing ``discard`` can
    # never see it without also seeing the slot already popped.
    _emit_created_fired: bool = field(default=False, repr=False)
    # Monotonic admission token for state transitions.  Deferred durability
    # closures capture the revision they admitted and refuse observer
    # publication once close or a newer transition has superseded it.
    _state_revision: int = field(default=0, repr=False)
    # Manager-assigned lifetime token.  A workstream id can be closed and
    # reopened while an old deferred state tail is still unwinding; the token
    # keeps that predecessor from writing through a persistence fence that now
    # belongs to the replacement object.
    _state_incarnation: int = field(default=0, repr=False)
    # Persistence/publication tails for one logical id share this lock across
    # live incarnations.  It is deliberately distinct from ``_lock``: storage
    # and observer callbacks may block, while lifecycle and worker admission
    # must remain responsive.
    _state_tail_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Serializes this exact object's lifecycle birth with close/delete. Unlike
    # the manager registry lock, it may span bounded event fan-out and terminal
    # cleanup/storage without blocking unrelated workstreams or re-entrant
    # manager lookups from adapters.
    _lifecycle_lock: Any = field(default_factory=threading.RLock, repr=False)
    # Thread currently running the bounded lifecycle-birth emitter. A terminal
    # callback re-entering from that emitter must fail closed instead of trying
    # to acquire the same lifecycle lock; terminal calls from other threads
    # wait for birth to finish and therefore preserve created -> closed order.
    _create_publication_thread: int | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"ws-{self.id[:4]}"

    @property
    def is_sub_agent(self) -> bool:
        """Whether a call in another conversation started this one, to do a part of its work."""
        return self.parent_call_id is not None

    def note_client(self) -> None:
        """A client attached to or started work in this workstream (#988).

        Ends, for good, any blanket approval a watch restore granted its UI
        while it held the workstream for the watch alone.
        """
        note = concrete_method(self.ui, "note_client") if self.ui is not None else None
        if note is not None:
            note()

    def send_barrier_active(self) -> bool:
        """True while the /send order barrier holds — the ONE definition.

        The barrier is a two-term pair, and every dispatch surface that
        must not overtake acknowledged sends consults it here (the /send
        route's defer probe, ``CoordinatorAdapter.send``'s refusal, the
        queued-nudge wake gate) instead of hand-copying the terms:

        * ``_pending_sends`` non-empty — acknowledged entries are waiting
          (retract-marked husks count until the drain's loop-top purge:
          they still occupy their arrival slot).
        * the drain is alive — an entry may be CLAIMED (popped, dispatch
          in flight); the :class:`_PendingSend` invariant ("drain not
          alive ⇒ nothing claimed") is what makes these two terms
          exhaustive, with no third state.  The pair also covers the
          drain-spawn window because ``_defer_send`` appends the entry
          and starts the thread under one ``_lock`` acquisition — the
          list term is always set before a not-yet-started drain could
          be observed.

        Lockless callers (the wake gate, the coordinator adapter) get
        benign staleness in both directions: a stale True skips once
        more and the next barrier-clearing path re-runs the gate (every
        deferred turn's exit backstop, plus the drain's own clean exit);
        a stale False means the concurrent defer holds no order contract
        against the caller anyway.  Callers that need the answer atomic
        with a mutation (the route's probe-then-append) hold ``_lock``
        around the call.
        """
        drain = self._pending_drain
        return bool(self._pending_sends) or (drain is not None and drain.is_alive())


def session_persistence_state(session: Any) -> ConversationPersistenceState:
    """Return the sanitized conversation-persistence state for a session.

    ``ChatSession.conversation_persistence_status`` is intentionally richer
    than the public API.  This projection accepts only its documented enum and
    fails closed to ``healthy`` for missing sessions, older session
    implementations, test doubles, exceptions, and malformed responses.
    """
    if session is None:
        return "healthy"
    status = concrete_method(session, "conversation_persistence_status")
    if status is None:
        return "healthy"
    try:
        result = status()
    except Exception:
        return "healthy"
    if not isinstance(result, dict):
        return "healthy"
    return normalize_conversation_persistence_state(result.get("state"))


def workstream_persistence_state(ws: Any) -> ConversationPersistenceState:
    """Sanitized conversation-persistence state for a live registry row.

    Registry-resolved callers only (list endpoints walking the manager's
    rows).  A UI reporting on its *own* session must derive through the
    session bound at construction (``SessionUIBase._current_persistence_state``)
    instead: a registry lookup by id fails open to ``healthy`` — or to a
    replacement workstream after id reuse — exactly while failed-delete
    tombstone retention or retirement has the row out of the map.
    """
    return session_persistence_state(getattr(ws, "session", None))
