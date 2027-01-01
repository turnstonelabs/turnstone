"""Shared HTTP route registrar for workstream-shaped sessions.

Both node and console processes mount the workstream HTTP tree at
``/v1/api/workstreams/`` via this registrar against their own
:class:`~turnstone.core.session_manager.SessionManager` (interactive
on the node, coordinator on the console). One URL shape, two
processes, kind-specific policy in :class:`SessionEndpointConfig`
captured by closure when the handler factory is called at app
construction.

Three registrar functions:

- :func:`register_session_routes` — verbs both kinds expose
  (``new``, ``close``, ``open``, ``delete``, ``send``, ``approve``,
  ``cancel``, ``events``, ``history``, ``detail``, ...).
  All handlers in :class:`SharedSessionVerbHandlers` are optional;
  ``None`` skips the route, so one bundle describes either kind.
- :func:`register_coord_verbs` — coord-only verbs (``trust``,
  ``restrict``, ``close_all_children``, ``children``, ``tasks``,
  ``metrics``) that read or mutate state that doesn't exist on
  interactive workstreams.

Some verbs in :class:`SharedSessionVerbHandlers` ship as factory-
returned closures (e.g. :func:`make_approve_handler`,
:func:`make_close_handler`) that bake their
:class:`SessionEndpointConfig` (and any verb-specific args like
``audit_emit``) in at app-construction time. Both node and console
call the factory during startup and pass the result as
``handlers.approve`` / ``handlers.close``.
"""

from __future__ import annotations

import asyncio
import functools
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, cast

from starlette.responses import JSONResponse
from starlette.routing import Route

from turnstone.core.log import get_logger
from turnstone.core.model_registry import UnknownModelAliasError
from turnstone.core.node_affinity import NodeAffinityError
from turnstone.core.session_manager import (
    CloseOutcome,
    SessionCapacityError,
    SubAgentFinishedError,
    WorkstreamAlreadyExistsError,
)
from turnstone.core.session_replay import session_replay_preamble
from turnstone.core.session_ui_base import CrossPrincipalApprovalError
from turnstone.core.storage import (
    WorkstreamLeaseHeldError,
    WorkstreamLeaseLostError,
)
from turnstone.core.web_helpers import lease_refusal_response
from turnstone.core.workstream import (
    INTERJECTION_CAP_CHARS,
    PENDING_SENDS_MAX,
    SAVED_PAGE_DEFAULT_LIMIT,
    SAVED_PAGE_MAX_LIMIT,
    SAVED_SEARCH_MAX_CHARS,
    SAVED_WORKSTREAM_SORT_KEYS,
    WorkstreamHistoryUnavailableError,
    _PendingSend,
    concrete_method,
    workstream_persistence_state,
)

if TYPE_CHECKING:
    import threading

    from starlette.background import BackgroundTask
    from starlette.requests import Request
    from starlette.responses import Response
    from starlette.routing import BaseRoute

    from turnstone.core.attachments import UploadRejection
    from turnstone.core.auth import WorkstreamProjectVisibility
    from turnstone.core.session import ChatSession
    from turnstone.core.session_manager import SessionManager
    from turnstone.core.session_ui_base import SessionUIBase
    from turnstone.core.storage import StorageBackend
    from turnstone.core.workstream import Workstream, WorkstreamKind

log = get_logger(__name__)


# Cap echoed factory-misconfig messages.  ``ValueError`` from the
# session factory carries an operator-actionable remediation hint
# (``"Unknown model alias: <alias>"`` etc.) that the lifted handlers
# surface as a 503 — but the alias portion is user-controlled on the
# create path (body ``model`` / ``judge_model`` fields) so a raw echo
# reflects arbitrary input back into anything that renders the JSON
# error verbatim.  Length cap + control-char strip keep the message
# actionable for legit alias typos while neutralising hostile payloads.
_FACTORY_MISCONFIG_MAX_LEN = 200
_CLIENT_SEND_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


def _safe_factory_misconfig_message(exc: BaseException) -> str:
    """Sanitise a factory-misconfig ``ValueError`` for echo in a 503 body.

    Strips ASCII control characters (``\\x00``-``\\x1f`` + ``\\x7f``)
    and truncates to :data:`_FACTORY_MISCONFIG_MAX_LEN`.  Empty after
    sanitisation falls back to a fixed generic message so a control-
    char-only payload doesn't surface as ``"error": ""``.
    """
    text = str(exc)
    cleaned = "".join(ch for ch in text if ch.isprintable())
    if not cleaned:
        return "session factory misconfigured"
    if len(cleaned) > _FACTORY_MISCONFIG_MAX_LEN:
        # Reserve one codepoint for the ellipsis so the returned string
        # is hard-capped at _FACTORY_MISCONFIG_MAX_LEN total, not
        # MAX_LEN+1.
        cleaned = cleaned[: _FACTORY_MISCONFIG_MAX_LEN - 1] + "…"
    return cleaned


#: The ``code`` a create or open refusal carries when its model isn't loaded.
MODEL_NOT_LOADED_CODE = "model_not_loaded"

# An alias is echoed back only in the shape a stored definition's alias takes,
# so text a client sent as ``model`` never reaches a body unchecked.
_ECHOABLE_ALIAS_RE = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")


def echoable_alias(value: object) -> str:
    """*value* when it has a definition alias's shape, else ``""``: the one
    check before an alias is echoed into a response body."""
    return value if isinstance(value, str) and _ECHOABLE_ALIAS_RE.match(value) else ""


@dataclass(frozen=True)
class ModelWording:
    """How a kind words a create or open whose model isn't loaded (#1359): what
    the model is called when the request names none, where it isn't loaded, and
    what a person can do about it."""

    noun: str
    host: str
    remedy: str


#: The interactive kind's wording, on a node.
NODE_MODEL_WORDING = ModelWording(
    noun="The default model",
    host="this node",
    remedy="Ask an admin to check its definition.",
)


def model_not_loaded_response(
    exc: UnknownModelAliasError,
    *,
    requested: bool,
    wording: ModelWording,
    reopen: bool = False,
) -> JSONResponse:
    """The 503 for a create or open whose model isn't loaded.

    Nothing substitutes another model (#1359), so the body says which one is
    missing, why and what to do. The why is the registry's category
    (``exc.reason``), never the loader's own reason, which can name secret
    reference paths; admins see that in the Sync result, doctor and the node
    log. ``code`` lets a console or channel adapter word it its own way;
    ``alias`` is echoed only in a definition alias's shape. *requested* is
    whether the request named the model itself, else the model is
    *wording*'s noun; *reopen* marks an open whose saved model and default
    both missed. *wording* is the kind's (:attr:`SessionEndpointConfig.model_wording`).
    """
    noun, host, remedy = wording.noun, wording.host, wording.remedy
    alias = echoable_alias(exc.alias)
    quoted = f" '{alias}'" if alias else ""
    why = f": {exc.reason}" if exc.reason else ""
    # A coordinator reads this through its spawn tool, so it says why,
    # suggests trying again only when the failure may clear by itself, and
    # never points at another model.
    if not exc.alias:
        error = f"No default model is set on {host}. Ask an admin to set one."
    elif reopen:
        fix = "Try again shortly." if exc.retryable else "Ask an admin to check them."
        error = (
            f"Neither this workstream's model nor {noun[:1].lower()}{noun[1:]}{quoted} "
            f"is loaded on {host}{why}. {fix}"
        )
    else:
        fix = "Try again shortly." if exc.retryable else remedy
        error = f"{'The model' if requested else noun}{quoted} isn't loaded on {host}{why}. {fix}"
    return JSONResponse(
        {"error": error, "code": MODEL_NOT_LOADED_CODE, "alias": alias},
        status_code=503,
    )


Handler = Callable[["Request"], Awaitable["Response"]]
PermissionGate = Callable[["Request"], "JSONResponse | None"]
ManagerLookup = Callable[["Request"], tuple["SessionManager | None", "JSONResponse | None"]]
TenantCheck = Callable[
    ["Request", str, "SessionManager"],
    "JSONResponse | None",
]
# (request, ws_id, mgr) -> (owner_user_id, error_response). Owner is
# the user_id attachments are filed under; error is a 404 when the ws
# doesn't exist anywhere (memory or storage).
AttachmentOwnerResolver = Callable[
    ["Request", str, "SessionManager"],
    tuple[str, "JSONResponse | None"],
]
# (ui) — kind's spawn-time bookkeeping. Interactive bumps
# ``_metrics.record_message_sent`` + per-UI message counters; coord
# wires its per-UI-counter analog.  Deliberately request-free: the
# pending-send drain dispatches deferred entries with no live request,
# and no impl ever needed one.
SpawnMetricsHook = Callable[[Any], None]


class CancelForensics(Protocol):
    """Pure-read snapshot the lifted ``cancel`` body surfaces as ``dropped``.

    Returns a dict with whatever in-flight session / UI state the
    kind wants to expose to the caller (pending-approval tool names,
    queued-message count + preview, etc.). Kinds that don't need a
    forensic snapshot wire ``None`` on the cfg and the lifted body
    returns an empty ``dropped`` dict in the response.

    Protocol-typed (rather than ``Callable``) because the keyword-only
    ``was_running`` argument the lifted body passes can't be expressed
    by a plain ``Callable`` type alias.
    """

    def __call__(self, session: Any, ui: Any, *, was_running: bool) -> dict[str, Any]:
        """Return the ``dropped`` snapshot for the cancel response."""


# (alias_or_id) -> canonical_id_or_None. Interactive's lifted
# ``open`` body (:func:`make_open_handler`) pre-resolves user-friendly
# aliases to the canonical hex ws_id via
# :func:`turnstone.core.memory.resolve_workstream` so callers can
# pass either shape. Coord wires ``None`` (coord workstreams are
# addressed by hex id only).
AliasResolver = Callable[[str], str | None]
# (request, ws) -> None. Optional kind-specific post-load callback
# the lifted ``open`` body fires after the workstream is loaded into
# the manager. Interactive uses it to push a ``clear_ui`` + history
# replay onto the UI listener queue and to enqueue a handler-side
# ``ws_created`` event onto the global SSE queue (the global-queue
# emission stays out of band on interactive — see
# :class:`SessionKindAdapter` docstring for the asymmetry rationale).
# Coord wires ``None`` and relies on the cluster collector fan-out
# triggered by ``CoordinatorAdapter.emit_rehydrated``.
OpenPostLoad = Callable[["Request", "Workstream"], None]
# (request, ws) -> None. Optional audit emitter for the ``open``
# event. Same shape as ``CloseAuditEmitter``'s leading args. Coord
# wires ``None`` (coord doesn't audit open today).
OpenAuditEmitter = Callable[["Request", "Workstream"], None]


class EventsReplay(Protocol):
    """Pure-read generator of the per-kind initial SSE replay payload.

    The lifted ``events`` body calls this once per SSE connection
    *after* the per-UI listener queue is registered, but *before* the
    live event loop starts. Each yielded dict gets JSON-serialised
    and sent as a single ``data:`` line to the client.

    The shared handler pre-resolves viewer-specific project metadata onto the
    request before calling this stable three-argument callback. Production
    callbacks emit ``connected`` plus optional ``status``, then pending controls
    and cached verdicts. Conversation history stays on the separate REST
    endpoint. Kinds without replay wire ``None``.
    """

    def __call__(self, ws: Workstream, ui: Any, request: Request) -> Iterable[dict[str, Any]]:
        """Return the iterable of initial replay events."""


# (request) -> Executor for the SSE live-loop's blocking `queue.get`
# wait. Interactive returns the dedicated ``sse_executor``
# (200-thread pool created at lifespan setup) so the SSE poll path
# stays isolated from every other ``asyncio.to_thread`` caller in
# the process (storage, router, audit). Coord returns ``None`` and
# the lifted body falls through to ``asyncio.to_thread`` (default
# executor, capped at ``min(32, os.cpu_count() + 4)`` workers) —
# coord's per-process SSE concurrency stays well under that ceiling
# and adding a dedicated pool would over-engineer for the LOC win.
SseExecutorLookup = Callable[["Request"], Any]


# (request, body, uid, uploaded_files) -> JSONResponse | None.
# Optional kind-specific gate the lifted ``create`` body fires after
# body parsing + uid resolution but before skill resolution and
# ``mgr.create``. Returns ``None`` to continue, or a 4xx response
# to short-circuit. Interactive wires gates for ws_id format,
# kind=INTERACTIVE, parent_ws_id ownership, attachments+resume_ws
# combo. Coord wires a 401-on-empty-uid (admin tokens always carry a
# uid in practice; the gate is defensive). Mostly read-only — the
# parent_ws_id ownership gate does a single storage lookup but
# doesn't mutate anything.
CreateRequestValidator = Callable[
    ["Request", dict[str, Any], str, list[tuple[str, str, bytes]]],
    "Awaitable[JSONResponse | None]",
]
# (request, body, uid, skill_data, skill_id, applied_skill_version) -> kwargs.
# Builds the kwargs dict for ``mgr.create``. Both kinds call
# ``mgr.create`` with the same callable shape, but the kwargs they
# pass differ (interactive threads model + judge_model + client_type +
# parent_ws_id + ws_id; coord threads only the smaller subset).
# Captured in a per-kind callable rather than a flag-soup so the
# kwargs dict construction stays readable at the wire-up site.
CreateKwargsBuilder = Callable[
    ["Request", dict[str, Any], str, dict[str, Any] | None, str, int],
    dict[str, Any],
]
# (request, ws, body, uid) -> extra response fields. Optional
# kind-specific transaction gate fired after the attachments are staged but
# before ``mgr.commit_create`` / audit / lifecycle publication. Interactive
# uses it for the atomic storage fork; coord has no pre-commit work today.
# Expected failures raise :class:`CreatePreCommitError`, causing the generic
# handler to discard the unadvertised destination and return the exception's
# sanitized response.
CreatePreCommit = Callable[
    ["Request", "Workstream", dict[str, Any], str],
    "Awaitable[dict[str, Any]]",
]


class CreatePreCommitError(RuntimeError):
    """Expected pre-commit refusal that requires destination rollback."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.public_message = message
        self.status_code = status_code


# Same shape as ``CreatePostInstall``, but runs after the transaction gate and
# before lifecycle publication. It performs fallible storage/local setup and
# prepares only bounded data for ``SessionEventEmitter.emit_created``; no live
# event, watch registration, or worker dispatch may escape from this phase.
CreatePrepareInstall = Callable[
    [
        "Request",
        "Workstream",
        dict[str, Any],
        str,
        dict[str, Any] | None,
        int,
        list[str],
    ],
    "Awaitable[dict[str, Any]]",
]


# (request, ws, body, uid, skill_data, applied_skill_version, attachment_ids) ->
# extra response fields. Kind-specific tail end the lifted ``create``
# body fires after the workstream is built, attachments are saved,
# and audit is emitted. Returns extra fields to merge into the
# response (e.g. interactive returns ``{resumed, message_count}``;
# coord returns ``{}``). May spawn worker threads / register watch
# runners / persist skill session config / dispatch initial messages
# / pin routing. This runs after commit and therefore must not contain
# work whose failure should roll the create back; that belongs in
# :data:`CreatePreCommit`.
CreatePostInstall = Callable[
    [
        "Request",
        "Workstream",
        dict[str, Any],
        str,
        dict[str, Any] | None,
        int,
        list[str],
    ],
    "Awaitable[dict[str, Any]]",
]


# (request, ws, body, uid) -> None. Audit emitter for the create
# event. Interactive emits ``workstream.created`` with
# ``{kind, parent_ws_id}`` detail; coord emits ``coordinator.create``
# with ``{coord_ws_id, src, name}`` detail. Wrapped in try/except by
# the factory — audit-write failures shouldn't surface as HTTP 500
# (mirrors the close / cancel / open lift contracts).
CreateAuditEmitter = Callable[
    ["Request", "Workstream", dict[str, Any], str],
    None,
]


# (ws_ids) -> {ws_id: title-or-None} bulk lookup. Interactive wires
# :func:`turnstone.core.memory.get_workstream_display_names` so the
# active-list endpoint resolves every alias in one storage round-trip
# instead of the pre-lift N+1 (one SELECT per row). Coord wires
# ``None`` (coord doesn't have an alias surface today) and the lifted
# body uses ``ws.name`` directly. Returns a dict keyed on every
# requested ws_id; missing rows map to ``None``, and the caller
# falls back to ``ws.name`` per-row.
ListResolveTitles = Callable[[list[str]], dict[str, str | None]]


@dataclass(frozen=True)
class AttachmentUploadHelpers:
    """Process-local hooks the lifted attachment factories call into.

    The classification helpers are pure but defined in the kind's owning
    module, so they don't belong on the (frozen)
    :class:`SessionEndpointConfig` directly.  Bundling them on a separate
    dataclass keeps the cfg declarative and lets callers share one helper
    instance across kinds if the policies converge later.  (The old
    ``upload_lock`` hook is gone — uploads now stage into the thread-safe,
    content-addressed per-node buffer, so there's no DB count-check to
    serialize.)
    """

    classify_upload: Callable[
        [str, str, bytes],
        tuple[str | None, str | None, UploadRejection | None],
    ]
    # The surface's uploads flatten their images one at a time, the rest waiting on the event
    # loop (see attachments.gated_upload_content).  An asyncio lock serves the one loop that first
    # waits on it, as a server process has: a test that sends requests through it concurrently
    # must run them on one loop, through an entered TestClient.
    flatten_gate: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class SessionEndpointConfig:
    """Per-kind policy the lifted handler bodies consult at request time.

    Instantiated once per process during app construction and passed
    to the verb factory (e.g. :func:`make_approve_handler`,
    :func:`make_close_handler`, :func:`make_send_handler`), which
    captures it via closure. The request-time handler reads ``cfg``
    from the closure rather than ``app.state`` so the dependency is
    visible at the wire-up site.

    - ``permission_gate``: kind's pre-handler permission check
      (e.g. ``admin.coordinator`` for coord, ``None`` for interactive
      which has no per-handler scope check beyond auth middleware).
      Returns the rejection response when the gate fails, ``None``
      when the request passes.
    - ``manager_lookup``: returns ``(SessionManager, None)`` when the
      kind's manager is loaded, or ``(None, JSONResponse)`` with a
      503 when the subsystem isn't available (coord on a console
      without configured models). For interactive the lookup just
      returns ``(app.state.workstreams, None)``.
    - ``tenant_check``: per-``ws_id`` existence + access gate.
      Interactive wires :func:`_require_ws_access` (which 404s when
      the workstream doesn't exist and answers 503 when its row can't
      be read; row-level ownership is NOT enforced — turnstone is a
      trusted-team tool, ``admin.workstreams`` scope is the
      cluster-wide gate). Coord wires ``_coordinator_tenant_check``,
      which enforces project tenancy behind the ``admin.coordinator``
      ``permission_gate`` and 404-masks every refusal, a failed read
      included. Always invoked via ``await asyncio.to_thread(...)`` at
      handler sites: both resolvers short-circuit on ``mgr.get(ws_id)``
      for warm cache but fall through to a synchronous storage read on
      a manager-cache miss, so offloading keeps the event loop free
      during cold-cache lookups.
    - ``not_found_label``: the message body for the 404 returned when
      the manager has no such ws_id ("Workstream not found" for
      interactive; "coordinator not found" for coord).
    - ``audit_action_prefix``: the dot-namespaced prefix the kind
      uses for its audit actions ("workstream" → ``workstream.cancel``;
      "coordinator" → ``coordinator.cancel``).

    Capability flags (added with the P1.5 ``send`` body lift):

    - ``supports_attachments``: when ``True``, the lifted ``send``
      handler resolves attachment_ids from the per-node upload buffer
      and threads them through ``ChatSession.send`` /
      ``ChatSession.queue_message``. Both kinds wire ``True`` post-P1.5
      (the storage layer was always kind-agnostic; the gate stays
      around so a kind that hasn't lit up its UI surface yet can
      defer the verb body changes).
    - ``attachment_owner_resolver``: resolves the ``user_id`` to scope
      attachments under for a given request + ws_id. Required when
      ``supports_attachments`` is ``True``. Invoked off the event loop
      like ``tenant_check``: the interactive resolver reads the
      workstream's row from storage.
    - ``spawn_metrics``: optional bookkeeping hook fired once per
      ``send`` that spawns a fresh worker (queue-reuse path skips it).
      Interactive wires its WebUI per-conversation counters; coord
      wires its per-UI-counter analog.
    - ``emit_message_queued``: when ``True`` and the dispatcher takes
      the live-worker enqueue path, the lifted body emits a
      ``message_queued`` event onto the workstream's listener queue
      via ``ui._enqueue``. Both kinds wire ``True`` since both UIs
      have a listener queue.
    """

    permission_gate: PermissionGate | None
    manager_lookup: ManagerLookup
    tenant_check: TenantCheck | None
    not_found_label: str
    audit_action_prefix: str
    supports_attachments: bool = False
    attachment_owner_resolver: AttachmentOwnerResolver | None = None
    attachment_helpers: AttachmentUploadHelpers | None = None
    spawn_metrics: SpawnMetricsHook | None = None
    emit_message_queued: bool = True
    # (session, ui, *, was_running) -> dict. When set, the lifted
    # ``cancel`` body calls this and surfaces the result as the
    # ``dropped`` key on the response. Interactive wires
    # ``_capture_cancel_forensics`` so the model-invoked
    # ``cancel_workstream`` tool can tell operators what got killed
    # (pending-approval tool names, queued-message count + preview).
    # Coord wires ``None`` — no forensic surface today; the lifted
    # body still returns ``dropped: {}`` for response-shape parity.
    cancel_forensics: CancelForensics | None = None
    # (alias_or_id) -> canonical_id_or_None. When set, the lifted
    # ``open`` body resolves the path-param ws_id through this
    # callable before any storage lookup. Interactive wires
    # :func:`turnstone.server._resolve_open_target` so user-friendly
    # aliases ("my-debug-ws") map to canonical hex ids. Coord wires
    # ``None`` — coord uses hex ids only.
    open_resolve_alias: AliasResolver | None = None
    # (request, ws) -> None. Kind-specific post-load callback, fired once by whichever request
    # loaded the workstream: the lifted ``open`` body, the ``detail`` body's cold open, and the
    # ``events`` body's resume (``events_resume_live``). Interactive uses it to send the UI-replay
    # events (``clear_ui`` + history) and to enqueue a handler-side ``ws_created`` onto the global
    # SSE queue (out-of-band path — see :class:`SessionKindAdapter` docstring for why
    # interactive's creation events stay outside the manager's emit_*). Coord wires ``None`` and
    # lets the cluster collector handle the transition via ``CoordinatorAdapter.emit_rehydrated``.
    open_post_load: OpenPostLoad | None = None
    # When ``True``, an ``events`` request that finds the workstream not loaded resumes it first,
    # when the caller may (:func:`_may_resume_live`): the manager is uncapped (checked per
    # request, since an eviction writes nothing durable and a resume would undo it), and the
    # caller passes the gates a cold open through ``detail`` asks for (the permission gate and
    # tenant check above, plus write scope). The open refuses a ``closed`` row, and one this
    # process unloaded on purpose without recording it (see
    # :meth:`SessionManager.open_with_outcome`). A stream that dials back after its process
    # restarted gets its session back without anyone reopening it; a caller who may not resume
    # keeps the plain 404. Only a kind may set it whose every deliberate unload writes ``closed``
    # (so a row left live means its process stopped, not that someone unloaded it) and whose
    # stream clients bound their retries (each refused resume is one more retry). The console's
    # coordinator mount sets it; the interactive kind does not, since its capacity eviction
    # writes nothing durable and an open tab would undo the eviction.
    events_resume_live: bool = False
    # (ws, ui, request) -> Iterable[dict]. Kind-specific initial SSE replay
    # payload the lifted ``events`` body yields before the live event loop.
    # The shared handler pins viewer-specific project metadata on ``request``;
    # production callbacks combine it with connected/status and pending
    # controls. Conversation history stays on the separate REST bootstrap.
    events_replay: EventsReplay | None = None
    # (request) -> Executor for the SSE live-loop's blocking
    # ``queue.get`` wait. Interactive returns the dedicated
    # ``request.app.state.sse_executor`` (200-thread pool) so SSE
    # polling stays isolated from every other ``asyncio.to_thread``
    # caller in the process; coord wires ``None`` and the lifted
    # body falls through to the default executor. See
    # :data:`SseExecutorLookup` docstring above.
    sse_executor_lookup: SseExecutorLookup | None = None
    # When ``True``, the lifted ``create`` body parses
    # ``multipart/form-data`` (with one ``meta`` JSON field + zero or
    # more ``file`` parts) in addition to plain ``application/json``.
    # Both kinds wire ``True`` post-create-lift — coord gains
    # create-time attachments here (§ Post-P3 reckoning item #1).
    # The actual attachment validation+save+rollback always uses the
    # storage layer (kind-agnostic since P1.5); this flag only
    # toggles whether the multipart parse is attempted at all.
    create_supports_attachments: bool = False
    # When ``True``, the lifted ``create`` body honours a ``user_id``
    # field in the request body if the caller's auth token comes from
    # a trusted service (currently just ``"console"``). Interactive
    # wires ``True`` so console-proxied creates can carry the real
    # end user's identity through to the workstream owner. Coord
    # wires ``False`` — coord create runs only on the console process
    # and the operator's auth result is the source of truth.
    create_supports_user_id_override: bool = False
    # When ``True``, a create carrying ``resume_ws`` forks that workstream:
    # the lifted body reads the source's config for its persona stamp and,
    # when loaded, its model, and skips skill resolution. Only a mount whose
    # validator checks the source's visibility and whose pre-commit forks it
    # may set this; interactive wires ``True``. Coord has no fork and wires
    # ``False``, so its creates ignore ``resume_ws`` (#1359).
    create_supports_resume: bool = False
    # When ``True`` the shared create handler applies the ``server.require_project``
    # gate (refuse a projectless create). Declarative per-mount capability —
    # both current kinds wire ``True`` (interactive on the node mount,
    # coordinator on the console mount); a future kind opts out by leaving the
    # default. Sessions a coordinator spawns stay exempt inside
    # ``require_project_denies_create`` (token_source), not via this flag. A
    # cfg flag rather than a hardcoded kind literal, matching the
    # ``create_supports_*`` idiom.
    create_gate_require_project: bool = False
    # (request, body, uid, uploaded_files) -> JSONResponse | None.
    # Per-kind pre-create gate (ws_id format, parent ownership, kind
    # validation, etc. on interactive; 401-on-empty-uid on coord).
    # ``None`` skips the gate entirely.
    create_validate_request: CreateRequestValidator | None = None
    # (request, body, uid, skill_data, skill_id, applied_skill_version)
    # -> kwargs for ``mgr.create``. Required when the kind mounts a
    # ``create`` handler — the lifted body has no opinion on the
    # kind-specific kwarg shape and threads whatever this returns
    # straight through to ``await asyncio.to_thread(mgr.create, **kwargs)``.
    create_build_kwargs: CreateKwargsBuilder | None = None
    # (request, ws, body, uid) -> extra response fields. Runs after
    # attachment validation and before the deferred create is committed,
    # audited, or published. Interactive wires its atomic fork hook here;
    # ``None`` skips the gate.
    create_pre_commit: CreatePreCommit | None = None
    # Fallible kind-specific setup after the atomic pre-commit gate but before
    # ``commit_create`` publishes lifecycle birth. Interactive applies alias,
    # skill, routing and prepared bounded event/watch data here. Coord has no
    # such setup today.
    create_prepare_install: CreatePrepareInstall | None = None
    # (request, ws, body, uid, skill_data, applied_skill_version,
    # attachment_ids) -> extra response fields. Kind-specific tail
    # end fired after commit + audit. Interactive performs UI/watch/routing
    # bookkeeping and spawns the initial-message worker thread; coord
    # dispatches via ``coord_adapter.send`` when an initial_message is
    # provided.
    # ``None`` skips the post-install entirely (response is just
    # ``{ws_id, name, ...}`` with empty parity fields).
    create_post_install: CreatePostInstall | None = None
    # (ws_ids) -> {ws_id: title-or-None} — bulk title lookup for the
    # active-list endpoint. Interactive wires
    # ``get_workstream_display_names`` so every row's alias resolves
    # in one storage round-trip; coord wires ``None`` (no alias
    # surface today). See :data:`ListResolveTitles`.
    list_resolve_titles: ListResolveTitles | None = None
    # Kind classifier for the lifted factories that read storage rows:
    # ``saved`` passes it to ``list_saved_workstreams(kinds=...)``, and
    # ``history``, ``export`` and ``detail`` check a stored row's kind
    # against it. Required when a kind mounts any of them. Distinct from
    # ``audit_action_prefix`` (audit-action namespacing) so adding a third
    # kind doesn't have to overload the audit prefix as a filter. ``None``
    # is allowed only for kinds that mount none of them.
    list_kind: WorkstreamKind | None = None
    # Wording for a create or open whose model isn't loaded
    # (:func:`model_not_loaded_response`). The coordinator kind runs on the
    # console and takes ``coordinator.model_alias``, so it wires its own.
    model_wording: ModelWording = NODE_MODEL_WORDING


@dataclass(frozen=True)
class AttachmentHandlers:
    """The four-handler quartet for the per-workstream attachment surface.

    Grouped so the type system enforces that you can't mount
    upload-without-delete or list-without-content (a half-mounted
    surface leaves broken frontend flows). Set
    :attr:`SharedSessionVerbHandlers.attachments` to ``None`` for
    kinds that don't expose attachments yet.
    """

    upload: Handler  # POST   {prefix}/{ws_id}/attachments
    list: Handler  # GET    {prefix}/{ws_id}/attachments
    get_content: Handler  # GET    {prefix}/{ws_id}/attachments/{attachment_id}/content
    thumbnail: Handler  # GET    {prefix}/{ws_id}/attachments/{attachment_id}/thumbnail
    preview: Handler  # GET    {prefix}/{ws_id}/attachments/{attachment_id}/preview
    delete: Handler  # DELETE {prefix}/{ws_id}/attachments/{attachment_id}


@dataclass(frozen=True)
class FilesystemHandlers:
    """Node-workspace routes, mounted only by interactive nodes."""

    list: Handler
    preview: Handler
    content: Handler
    resolve: Handler
    upload: Handler


@dataclass(frozen=True)
class SharedSessionVerbHandlers:
    """Bundle of HTTP handler callables for verbs both kinds expose.

    All handlers are optional; ``None`` skips that route. One bundle
    describes either kind — coord omits ``delete``; interactive
    populates every interaction verb post-Stage-2.
    """

    # Listing
    list_workstreams: Handler | None = None  # GET  {prefix}
    list_saved: Handler | None = None  # GET  {prefix}/saved

    # Create
    create: Handler | None = None  # POST {prefix}/new

    # Per-``{ws_id}`` lifecycle
    detail: Handler | None = None  # GET  {prefix}/{ws_id}
    delete: Handler | None = None  # POST {prefix}/{ws_id}/delete
    open: Handler | None = None  # POST {prefix}/{ws_id}/open
    close: Handler | None = None  # POST {prefix}/{ws_id}/close
    refresh_title: Handler | None = None  # POST {prefix}/{ws_id}/refresh-title
    set_title: Handler | None = None  # POST {prefix}/{ws_id}/title

    # Per-``{ws_id}`` interaction
    send: Handler | None = None  # POST {prefix}/{ws_id}/send
    dequeue: Handler | None = None  # DELETE {prefix}/{ws_id}/send
    approve: Handler | None = None  # POST {prefix}/{ws_id}/approve
    plan: Handler | None = None  # POST {prefix}/{ws_id}/plan
    cancel: Handler | None = None  # POST {prefix}/{ws_id}/cancel
    rewind: Handler | None = None  # POST {prefix}/{ws_id}/rewind
    retry: Handler | None = None  # POST {prefix}/{ws_id}/retry
    command: Handler | None = None  # POST {prefix}/{ws_id}/command
    events: Handler | None = None  # GET  {prefix}/{ws_id}/events (SSE)
    history: Handler | None = None  # GET  {prefix}/{ws_id}/history
    export: Handler | None = None  # GET  {prefix}/{ws_id}/export

    # Attachments — the four handlers come together or not at all.
    attachments: AttachmentHandlers | None = None
    filesystem: FilesystemHandlers | None = None


@dataclass(frozen=True)
class CoordOnlyVerbHandlers:
    """Bundle of coord-only HTTP handler callables.

    These verbs read or mutate state that doesn't exist on interactive
    workstreams — children registry, parent quota, trust / restrict
    policy, cascade controls — so they live on a Protocol distinct
    from :class:`SharedSessionVerbHandlers`. Mounted at the same
    ``/api/workstreams/{ws_id}/`` prefix so the URL surface stays
    unified, but registered through a separate call so the kind
    separation is explicit at the wiring site.
    """

    children: Handler  # GET  {prefix}/{ws_id}/children
    tasks: Handler  # GET  {prefix}/{ws_id}/tasks
    metrics: Handler  # GET  {prefix}/{ws_id}/metrics
    trust: Handler  # POST {prefix}/{ws_id}/trust
    restrict: Handler  # POST {prefix}/{ws_id}/restrict
    close_all_children: Handler  # POST {prefix}/{ws_id}/close_all_children


def register_session_routes(
    routes: list[BaseRoute],
    *,
    prefix: str,
    handlers: SharedSessionVerbHandlers,
) -> None:
    """Append the shared workstream HTTP route table to ``routes`` at ``prefix``.

    Mounts every verb whose handler is non-``None``. Routes register
    in an order that respects Starlette's first-match semantics:
    literal subpaths (``saved``, ``new``) before the per-``{ws_id}``
    patterns; per-``{ws_id}/{verb}`` patterns before the bare
    ``{ws_id}`` detail GET.

    ``prefix`` is the URL prefix relative to the mount, e.g.
    ``"/api/workstreams"``.
    """
    p = prefix.rstrip("/")

    # --- Listing endpoints ----------------------------------------------
    if handlers.list_workstreams is not None:
        routes.append(Route(p, handlers.list_workstreams))
    # Literal ``saved`` must register BEFORE the bare ``{ws_id}``
    # detail GET below so Starlette doesn't match "saved" as a ws_id.
    if handlers.list_saved is not None:
        routes.append(Route(f"{p}/saved", handlers.list_saved))

    # --- Lifecycle: create -----------------------------------------------
    if handlers.create is not None:
        routes.append(Route(f"{p}/new", handlers.create, methods=["POST"]))

    # --- Per-``{ws_id}`` verbs (specific verbs first) -------------------
    if handlers.delete is not None:
        routes.append(Route(f"{p}/{{ws_id}}/delete", handlers.delete, methods=["POST"]))
    if handlers.open is not None:
        routes.append(Route(f"{p}/{{ws_id}}/open", handlers.open, methods=["POST"]))
    if handlers.close is not None:
        routes.append(Route(f"{p}/{{ws_id}}/close", handlers.close, methods=["POST"]))
    if handlers.refresh_title is not None:
        routes.append(
            Route(
                f"{p}/{{ws_id}}/refresh-title",
                handlers.refresh_title,
                methods=["POST"],
            )
        )
    if handlers.set_title is not None:
        routes.append(Route(f"{p}/{{ws_id}}/title", handlers.set_title, methods=["POST"]))
    if handlers.send is not None:
        routes.append(Route(f"{p}/{{ws_id}}/send", handlers.send, methods=["POST"]))
    if handlers.dequeue is not None:
        routes.append(Route(f"{p}/{{ws_id}}/send", handlers.dequeue, methods=["DELETE"]))
    if handlers.approve is not None:
        routes.append(Route(f"{p}/{{ws_id}}/approve", handlers.approve, methods=["POST"]))
    if handlers.plan is not None:
        routes.append(Route(f"{p}/{{ws_id}}/plan", handlers.plan, methods=["POST"]))
    if handlers.cancel is not None:
        routes.append(Route(f"{p}/{{ws_id}}/cancel", handlers.cancel, methods=["POST"]))
    if handlers.rewind is not None:
        routes.append(Route(f"{p}/{{ws_id}}/rewind", handlers.rewind, methods=["POST"]))
    if handlers.retry is not None:
        routes.append(Route(f"{p}/{{ws_id}}/retry", handlers.retry, methods=["POST"]))
    if handlers.command is not None:
        routes.append(Route(f"{p}/{{ws_id}}/command", handlers.command, methods=["POST"]))
    if handlers.events is not None:
        routes.append(Route(f"{p}/{{ws_id}}/events", handlers.events, methods=["GET"]))
    if handlers.history is not None:
        routes.append(Route(f"{p}/{{ws_id}}/history", handlers.history, methods=["GET"]))
    if handlers.export is not None:
        routes.append(Route(f"{p}/{{ws_id}}/export", handlers.export, methods=["GET"]))

    # --- Attachments (the quartet comes together or not at all) ---------
    if handlers.attachments is not None:
        a = handlers.attachments
        routes.append(Route(f"{p}/{{ws_id}}/attachments", a.upload, methods=["POST"]))
        routes.append(Route(f"{p}/{{ws_id}}/attachments", a.list, methods=["GET"]))
        routes.append(
            Route(
                f"{p}/{{ws_id}}/attachments/{{attachment_id}}/content",
                a.get_content,
                methods=["GET"],
            )
        )
        routes.append(
            Route(
                f"{p}/{{ws_id}}/attachments/{{attachment_id}}/thumbnail",
                a.thumbnail,
                methods=["GET"],
            )
        )
        routes.append(
            Route(
                f"{p}/{{ws_id}}/attachments/{{attachment_id}}/preview",
                a.preview,
                methods=["GET"],
            )
        )
        routes.append(
            Route(
                f"{p}/{{ws_id}}/attachments/{{attachment_id}}",
                a.delete,
                methods=["DELETE"],
            )
        )

    if handlers.filesystem is not None:
        fs = handlers.filesystem
        routes.append(Route(f"{p}/{{ws_id}}/files", fs.list, methods=["GET"]))
        routes.append(Route(f"{p}/{{ws_id}}/files/preview", fs.preview, methods=["GET"]))
        routes.append(Route(f"{p}/{{ws_id}}/files/content", fs.content, methods=["GET"]))
        routes.append(Route(f"{p}/{{ws_id}}/files/resolve", fs.resolve, methods=["GET"]))
        routes.append(Route(f"{p}/{{ws_id}}/files/upload", fs.upload, methods=["POST"]))

    # --- Bare ``{ws_id}`` detail (GET) registers LAST so the verb-
    #     suffixed patterns above win for ``{ws_id}/...`` paths.
    if handlers.detail is not None:
        routes.append(Route(f"{p}/{{ws_id}}", handlers.detail, methods=["GET"]))


def register_coord_verbs(
    routes: list[BaseRoute],
    *,
    prefix: str,
    handlers: CoordOnlyVerbHandlers,
) -> None:
    """Mount coord-only verbs at the unified ``{prefix}/{ws_id}/...`` shape.

    Call ordering vs :func:`register_session_routes` doesn't matter
    in practice — Starlette's default ``str`` path converter is
    single-segment, so ``{ws_id}/{verb}`` patterns can never collide
    with the bare ``{ws_id}`` detail GET registered by
    ``register_session_routes``.
    """
    p = prefix.rstrip("/")
    routes.append(Route(f"{p}/{{ws_id}}/children", handlers.children, methods=["GET"]))
    routes.append(Route(f"{p}/{{ws_id}}/tasks", handlers.tasks, methods=["GET"]))
    routes.append(Route(f"{p}/{{ws_id}}/metrics", handlers.metrics, methods=["GET"]))
    routes.append(Route(f"{p}/{{ws_id}}/trust", handlers.trust, methods=["POST"]))
    routes.append(Route(f"{p}/{{ws_id}}/restrict", handlers.restrict, methods=["POST"]))
    routes.append(
        Route(
            f"{p}/{{ws_id}}/close_all_children",
            handlers.close_all_children,
            methods=["POST"],
        )
    )


# ---------------------------------------------------------------------------
# Lifted handler bodies — Stage 2 Priority 0 body-convergence
#
# Each verb here was previously implemented twice (once in
# ``turnstone/server.py`` for interactive, once in
# ``turnstone/console/server.py`` for coord). The lifted body
# branches on the kind-specific :class:`SessionEndpointConfig` the
# factory captured at app-construction time.
#
# Verbs not lifted yet (intentional — bodies have substantive
# behavior divergence that needs SessionManager-side refactoring,
# not just kind branching): send (worker dispatch — Priority 1
# territory), cancel (interactive does inline forensics + force-
# cancel ws._lock manipulation), open (interactive resume vs coord
# rehydrate), events (different SSE replay shapes), create
# (interactive attachments vs coord initial_message), list / saved
# (different response keys: ``workstreams`` vs ``coordinators``).
# ---------------------------------------------------------------------------


def make_approve_handler(
    cfg: SessionEndpointConfig,
    *,
    accepted_permissions: tuple[str, ...] = (),
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/approve``.

    Resolves ONE pending approval cycle on the workstream's UI. Both
    kinds expose the same approve / feedback / always / call_id /
    cycle_id body shape and the same cycle-routed
    ``ui.resolve_approval(...)`` mechanic; differences are auth scope
    and manager lookup.  With parallel task agents a workstream can
    hold several cycles; a body without a selector resolves the oldest.

    ``accepted_permissions`` is OR-checked via :func:`require_any_permission`
    only when ``cfg.permission_gate`` is ``None`` — i.e. for the
    interactive kind, where it IS the primary gate (not a fallback to
    something else). Coord's ``permission_gate`` already takes
    precedence so admin-coordinator users don't also need
    ``tools.approve`` to act on their own coord workstreams. Pass
    ``admin.coordinator`` alongside ``tools.approve`` for endpoints
    reachable by coord sessions spawning interactive children.
    """
    from turnstone.core.auth import require_any_permission
    from turnstone.core.web_helpers import auth_user_id, read_json_or_400

    async def approve(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        elif accepted_permissions:
            err = require_any_permission(request, accepted_permissions)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # ``manager_lookup`` returns ``(None, JSONResponse)`` when the
        # subsystem is unavailable (returned above) or
        # ``(SessionManager, None)`` otherwise; ``cast`` makes the
        # type-checker-only narrowing explicit and survives ``python -O``.
        mgr = cast("SessionManager", mgr_opt)
        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body
        ws_id = request.path_params.get("ws_id", "")
        approved = body.get("approved")
        if not isinstance(approved, bool):
            return JSONResponse({"error": "approved must be a boolean"}, status_code=400)
        feedback = body.get("feedback")
        if feedback is not None and not isinstance(feedback, str):
            return JSONResponse({"error": "feedback must be a string or null"}, status_code=400)
        always = body.get("always", False)
        if not isinstance(always, bool):
            return JSONResponse({"error": "always must be a boolean"}, status_code=400)
        body_call_id_raw = body.get("call_id")
        if body_call_id_raw is not None and not isinstance(body_call_id_raw, str):
            return JSONResponse({"error": "call_id must be a string or null"}, status_code=400)
        body_cycle_id_raw = body.get("cycle_id")
        if body_cycle_id_raw is not None and not isinstance(body_cycle_id_raw, str):
            return JSONResponse({"error": "cycle_id must be a string or null"}, status_code=400)
        body_call_id = (body_call_id_raw or "").strip()
        body_cycle_id = (body_cycle_id_raw or "").strip()
        resolver_principal_id = auth_user_id(request)
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant
        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        ws.note_client()
        ui = ws.ui
        resolve_approval = getattr(ui, "resolve_approval", None)
        find_cycle = getattr(ui, "find_approval_cycle", None)
        if not callable(resolve_approval) or not callable(find_cycle):
            return JSONResponse(
                {"error": "session UI does not support principal-aware approval"},
                status_code=409,
            )
        # Cycle routing — with parallel task agents a workstream can
        # have SEVERAL approval cycles live at once, each its own
        # prompt.  A decision addresses exactly one:
        #   - ``cycle_id`` (new clients) selects it directly;
        #   - ``call_id`` (coord tree rows, channel adapters) selects
        #     the cycle containing that call — and doubles as the
        #     legacy stale-guard: a click on a row whose round was
        #     already replaced 409s instead of silently resolving an
        #     unrelated batch;
        #   - neither (CLI wrappers, old tabs) → the OLDEST live cycle,
        #     matching the order the prompts were issued.
        target_card: dict[str, Any] | None = None
        pinned_cycle_id: str | None = None
        target_card = find_cycle(cycle_id=body_cycle_id or None, call_id=body_call_id or None)
        if target_card is None and (body_cycle_id or body_call_id):
            # Selector given but nothing matched: the round was
            # resolved/replaced after this client rendered it.
            # Report the CURRENT oldest cycle (first entry of
            # ``serialize_pending_approval_details``) so the client
            # can re-render against what the server thinks is live.
            current = find_cycle()
            current_items = (current or {}).get("items") or []
            primary = next(
                (item.get("call_id", "") for item in current_items if item.get("call_id")),
                None,
            )
            return JSONResponse(
                {
                    "error": ("stale call_id" if body_call_id else "stale cycle_id"),
                    "current_call_id": primary,
                    "current_cycle_id": (current or {}).get("cycle_id"),
                },
                status_code=409,
            )
        # Pin the resolution to the exact cycle the lookup returned.
        # For selector-less bodies the lookup and the resolve would
        # otherwise EACH independently pick "the oldest" — a cycle
        # resolving in the gap (gate timeout, peer tab, smart
        # approval) could silently retarget the resolve at the next
        # cycle the operator never looked at.
        pinned_cycle_id = (target_card or {}).get("cycle_id") or None
        # Resolve against the pinned cycle. The UI owns principal validation,
        # per-principal Always grants, durable attribution, and the resolved
        # SSE event as one cycle transition.
        try:
            if pinned_cycle_id is not None:
                resolved_cycle = resolve_approval(
                    approved,
                    feedback,
                    always=always,
                    cycle_id=pinned_cycle_id,
                    resolver_principal_id=resolver_principal_id,
                )
            elif body_call_id or body_cycle_id:
                # Lookup matched a card that carries no cycle_id
                # (custom registrations outside ``approve_tools``):
                # honor the client's own selector.
                resolved_cycle = resolve_approval(
                    approved,
                    feedback,
                    always=always,
                    call_id=body_call_id or None,
                    cycle_id=body_cycle_id or None,
                    resolver_principal_id=resolver_principal_id,
                )
            else:
                # No selector AND nothing pending at lookup time:
                # resolve nothing rather than racing a cycle that
                # registered in the gap — the client can't have
                # been looking at it.
                resolved_cycle = None
        except CrossPrincipalApprovalError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"status": "ok", "cycle_id": resolved_cycle})

    return approve


CloseAuditEmitter = Callable[
    ["Request", str, "Workstream | None", str],
    None,
]


def make_close_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: CloseAuditEmitter | None = None,
    supports_close_reason: bool = False,
    close_unloaded_rows: bool = False,
    accepted_permissions: tuple[str, ...] = (),
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/close``.

    Closes the workstream's session (unloads from memory; storage row
    survives so the session can be re-opened later). Both kinds share
    the same auth → mgr → ws-lookup → ``mgr.close()`` → audit
    sequence; per-kind divergence is in the audit detail shape and
    whether a request body ``reason`` is read / capped / persisted on
    the workstream's config row.

    Args:
        cfg: per-kind policy bundle (auth, manager lookup, tenant
            check, error labels). Captured by closure so the request-
            time handler doesn't reach into ``app.state``.
        audit_emit: kind's audit emitter for the close event.
            Receives ``(request, ws_id, ws_before, reason)``; ``reason``
            is the empty string when ``supports_close_reason`` is
            ``False`` or no reason was provided, and ``ws_before`` is
            ``None`` when the close wrote ``closed`` for a row not loaded
            here (``close_unloaded_rows``). ``None`` skips the audit
            entirely (only valid when neither kind cares).
        supports_close_reason: when ``True``, the handler reads a
            ``reason`` field from the JSON body, caps it at 512 UTF-8
            bytes, redacts credentials, persists it via
            ``storage.save_workstream_config(ws_id, {"close_reason": ...})``,
            and threads it through to ``audit_emit``. The cap protects
            ``workstream_config`` from unbounded growth on a model-
            generated dump; the redact protects audit logs from
            captured-secret leakage under prompt injection.
        close_unloaded_rows: when ``True``, every close goes through
            :meth:`SessionManager.close_persisted_with_outcome`, which also
            writes ``closed`` for a row still live in storage that no slot
            here holds, without building a session; another process's
            lease answers 409 and a close that could not be recorded 503.
            Only a kind whose rows left live mean a stopped process, and
            whose closes are not re-routed to a holder on 404, may set it.

    Behavior change vs the pre-lift handlers:

    - The interactive handler previously let ``record_audit`` failures
      surface as HTTP 500 (no try/except). The lifted body wraps
      ``audit_emit`` in try/except and demotes failures to a
      ``warning`` log, returning 200 to the caller. Coord previously
      already swallowed; convergence is intentional — operators
      monitor the audit-fail log line in both kinds the same way.
    - The coord ``mgr.close()`` race-loss returned 500; standardized
      to 404 ("popped between ``.get()`` and ``.close()``" is a
      not-found semantic, not a server error).
    """

    async def close(request: Request) -> Response:
        import asyncio

        from turnstone.core.auth import require_any_permission

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        elif accepted_permissions:
            err = require_any_permission(request, accepted_permissions)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        reason = ""
        if supports_close_reason:
            from turnstone.core.output_guard import redact_credentials
            from turnstone.core.web_helpers import read_json_or_400

            body = await read_json_or_400(request)
            if isinstance(body, JSONResponse):
                return body
            raw_reason = body.get("reason", "")
            if isinstance(raw_reason, str):
                # Cap on UTF-8 bytes (not code points) so a CJK / emoji
                # payload can't sneak past at 3-4x the documented budget.
                # ``errors="ignore"`` drops any partial code point left
                # at the truncation boundary.
                capped = raw_reason.strip().encode("utf-8")[:512].decode("utf-8", errors="ignore")
                reason = redact_credentials(capped)

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws_before = mgr.get(ws_id)
        if close_unloaded_rows:
            # Every close, not only a miss: one that meets a slot an events resume is still
            # building waits on the per-id lane, then closes the slot, or writes ``closed`` for
            # the row when that build failed.
            try:
                close_outcome = await asyncio.to_thread(mgr.close_persisted_with_outcome, ws_id)
            except (WorkstreamLeaseHeldError, WorkstreamLeaseLostError) as exc:
                return lease_refusal_response(exc)
        elif ws_before is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        else:
            close_outcome = await asyncio.to_thread(mgr.close_with_outcome, ws_id)
        if close_outcome is CloseOutcome.STORAGE_UNAVAILABLE:
            return JSONResponse(
                {"error": "the close could not be recorded; try again shortly"},
                status_code=503,
            )
        if close_outcome is CloseOutcome.UNRESOLVED_PERSISTENCE:
            return JSONResponse(
                {"error": "workstream has unresolved persistence"},
                status_code=409,
            )
        if close_outcome is CloseOutcome.CLEANUP_PENDING:
            return JSONResponse(
                {"error": "workstream cleanup is still in progress; try again shortly"},
                status_code=503,
            )
        if close_outcome is not CloseOutcome.CLOSED:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        storage = getattr(request.app.state, "auth_storage", None)
        if supports_close_reason and reason and storage is not None:
            try:
                await asyncio.to_thread(
                    storage.save_workstream_config, ws_id, {"close_reason": reason}
                )
            except WorkstreamLeaseHeldError:
                # Close released this node's lease; another node reopened
                # the workstream first and owns its config now.
                log.debug("ws.close_reason.owned_elsewhere ws_id=%s", ws_id[:8])
            except Exception:
                log.warning(
                    "ws.close.reason_persist_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        if audit_emit is not None and storage is not None:
            try:
                audit_emit(request, ws_id, ws_before, reason)
            except Exception:
                # Audit-write failure is a compliance signal —
                # ``warning`` so it surfaces in ops logs. Behavior change
                # vs the original interactive handler (which would have
                # 500'd here); see the function docstring.
                log.warning(
                    "ws.close.audit_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        return JSONResponse({"status": "ok"})

    return close


def make_refresh_title_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/refresh-title``.

    Regenerates the workstream title via a background LLM call
    (:meth:`ChatSession.request_title_refresh`). Both kinds share the
    auth → mgr → ws-lookup → request sequence; the session must be live
    in memory (``mgr.get``, not ``open``) since the refresh runs on the
    loaded :class:`ChatSession`. The current display name is passed so
    the generator is steered toward a *different* title on a manual
    refresh.
    """

    async def refresh_title(request: Request) -> Response:
        import asyncio

        from turnstone.core.memory import get_workstream_display_name
        from turnstone.core.web_helpers import auth_user_id

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None or ws.session is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        current_title = await asyncio.to_thread(get_workstream_display_name, ws_id) or ""
        ws.session.request_title_refresh(
            current_title,
            principal_id=auth_user_id(request),
        )
        return JSONResponse({"status": "ok"})

    return refresh_title


def make_set_title_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/title``.

    Sets a user-chosen title manually. Stored as the workstream *alias*
    so it outranks the LLM auto-title in the display fallback chain
    (``alias > title > name``). Both kinds share the auth → validate →
    ``set_workstream_alias`` → ``on_rename`` sequence. Returns 409 when
    the name collides with another workstream's alias.

    Behavior matches the pre-lift interactive handler: the alias is set
    against storage regardless of whether the session is loaded (so a
    saved/closed workstream can still be renamed), and the live
    ``on_rename`` broadcast fires only when the session is in memory.
    """

    async def set_title(request: Request) -> Response:
        import asyncio

        from turnstone.core.memory import set_workstream_alias
        from turnstone.core.web_helpers import read_json_or_400

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        # Resolve the workstream BEFORE writing the alias. ``set_workstream_alias``
        # is a global, kind-unscoped UPDATE keyed on ``ws_id`` alone (it returns
        # True even on a 0-row match), so a kind that has no ``tenant_check``
        # storage gate (coord — the in-memory manager is its existence + kind
        # authority) must 404 here, or an operator could rename a workstream this
        # manager doesn't own (e.g. an interactive ws via the coord route) and a
        # bogus id would silently 200. Interactive keeps ``tenant_check`` as its
        # existence gate, so this stays skipped there and a non-loaded
        # saved/closed ws still renames.
        ws = mgr.get(ws_id)
        if cfg.tenant_check is None and ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body
        title = str(body.get("title", "")).strip()
        if not title:
            return JSONResponse({"error": "title is required"}, status_code=400)
        title = title[:80]

        # A workstream hosted here presents this manager's owner-lease fence;
        # otherwise the write is refused while another process owns it.
        try:
            renamed = await asyncio.to_thread(
                set_workstream_alias,
                ws_id,
                title,
                lease=mgr.lease_fence(ws_id),
            )
        except (WorkstreamLeaseHeldError, WorkstreamLeaseLostError) as exc:
            return lease_refusal_response(exc)
        if not renamed:
            return JSONResponse(
                {"error": "That name is already used by another workstream"},
                status_code=409,
            )

        if ws is not None and ws.session is not None and ws.session.ui is not None:
            ws.session.ui.on_rename(title)
        return JSONResponse({"status": "ok", "title": title})

    return set_title


CancelAuditEmitter = Callable[
    ["Request", str, "Workstream", bool],
    None,
]

# Optional async step run AFTER the workstream's own cancel sequence
# (session.cancel + approval resolution + force/SSE + audit), receiving
# ``(request, ws_id, ws)``.  Coordinator wires this to authorize + prepare the
# cancel fan-out to its spawned children (auto-propagation down the subtree);
# interactive wires ``None`` and the handler is unchanged.  It RETURNS a
# ``BackgroundTask`` (or ``None``) which the handler attaches to its response,
# so the actual per-child fan-out runs AFTER the 200 is sent — the owner's
# cancel is never blocked on child HTTP.  Errors are logged, never surfaced —
# a cascade failure must not fail the owner's own cancel.
PostCancelHook = Callable[["Request", str, "Workstream"], Awaitable["BackgroundTask | None"]]


def make_cancel_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: CancelAuditEmitter | None = None,
    post_cancel: PostCancelHook | None = None,
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/cancel``.

    Cancels in-flight generation on a workstream. Sets the cooperative
    cancel flag on the session, unblocks any pending approval, and
    (when the request body asks for it) force-abandons a stuck worker
    thread so the UI recovers immediately.

    Both kinds share the cancel sequence (``session.cancel`` →
    ``ui.resolve_all_approvals(False)``).
    Per-kind divergence captured via the cfg + ``audit_emit``:

    - ``cancel_forensics`` (cfg) — when set, the lifted body calls
      it with ``(session, ui, was_running=...)`` and surfaces the
      result as the response's ``dropped`` key. Interactive wires
      ``_capture_cancel_forensics`` so the model-invoked
      ``cancel_workstream`` tool can tell operators what got killed
      (pending-approval tool names, queued-message preview); coord
      wires ``None`` and the response's ``dropped`` is ``{}``.
    - ``audit_emit`` — receives ``(request, ws_id, ws, force)``.
      Coord wires its ``coordinator.cancel`` audit hook; interactive
      wires ``None`` (cancel isn't audited on interactive today —
      preserved for behavioural parity with the pre-lift handler).

    Args:
        cfg: per-kind policy bundle (auth, manager lookup, tenant
            check, error labels, ``cancel_forensics``).
        audit_emit: kind's audit emitter for the cancel event.
            ``None`` skips the audit entirely.

    Behavior changes vs the pre-lift handlers:

    - **Coord gains the ``force`` flag.** Pre-lift coord ignored
      ``force``; the lifted body honours it on both kinds (parity
      gain — coord workers can hang the same way interactive's can,
      and operators benefit from the same recovery path).
    - **Coord response shape now includes ``dropped: {}``.**
      Pre-lift coord returned bare ``{"status": "ok"}``; the unified
      shape always carries ``dropped`` so SDK consumers don't have
      to branch on kind. Coord's ``dropped`` is ``{}`` until coord
      grows its own forensic capture.
    - **Coord cancel returns 400 when ``ws.session is None``** (the
      placeholder/build-failed path). Pre-lift coord called
      ``coord_mgr.cancel`` which silently no-op'd on a placeholder;
      the lifted body 400s for parity with interactive's existing
      "No session" branch.
    - Pending approvals are denied via ``resolve_all_approvals`` —
      cancel addresses the workstream, so EVERY live cycle (parallel
      task agents can park several gates at once) wakes with its own
      denied result.  The sweep is a no-op when nothing is pending
      (no stale ``approval_resolved`` broadcast on idle cancels).
    """

    async def cancel(request: Request) -> Response:
        import asyncio

        from turnstone.core import session_worker
        from turnstone.core.web_helpers import auth_user_id, read_json_or_400

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        # Body is optional — only ``force`` is read. An empty body is
        # a valid cancel request (the original coord URL took no body
        # at all; preserve that ergonomic). Malformed JSON is treated
        # as no body rather than 400'd: cancel is a recovery verb and
        # should work even when the caller's JSON is junk.
        force = False
        try:
            body = await read_json_or_400(request)
        except Exception:
            body = None
        if isinstance(body, dict):
            force = body.get("force", False) is True

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        # A client stopping it: a watch restore's blanket approval ends here.
        ws.note_client()
        session = ws.session
        ui = ws.ui
        if session is None or ui is None:
            return JSONResponse({"error": "No session"}, status_code=400)

        # Pin the exact worker Stop addresses.  A cooperative cancel can make
        # that owner exit before the force branch below acquires ``ws._lock``;
        # a new send admitted after the cancel edge must not then be mistaken
        # for — and force-abandoned as — the predecessor.
        with ws._lock:
            was_running = bool(ws._worker_running)
            cancel_target = ws.worker_thread if was_running else None
        structural_debt_method = cast(
            "Callable[[], bool] | None",
            concrete_method(session, "has_tool_structural_debt"),
        )
        idle_structural_force = bool(
            force
            and not was_running
            and structural_debt_method is not None
            and structural_debt_method()
        )
        dropped: dict[str, Any] = {}
        if cfg.cancel_forensics is not None:
            try:
                dropped = cfg.cancel_forensics(session, ui, was_running=was_running)
            except Exception:
                # Forensics is observational — never let a snapshot
                # bug block the actual cancel. Log and proceed with
                # an empty dropped dict.
                log.debug("ws.cancel.forensics_failed ws=%s", ws_id[:8], exc_info=True)
                dropped = {}

        # Always set the cooperative cancel flag — cheap, no harm if
        # nothing's running.  Cancel addresses the WORKSTREAM, so it
        # denies EVERY live approval cycle: with parallel task agents
        # several gate threads can be parked at once and each must wake
        # with its own (denied) result.  ``resolve_all_approvals`` is a
        # no-op with no live cycles (returns 0, no SSE broadcast), so
        # idle cancels stay silent — the same property the old
        # pending-slot gate provided; the recovery semantics for a
        # stuck approval-pending state are preserved because a stuck
        # cycle IS a live cycle. Every production UI implements the
        # attributed sweep; an incompatible custom UI is logged without
        # weakening the workstream cancel itself.
        try:
            session.cancel(auth_user_id(request))
        except Exception:
            log.debug("ws.cancel.session_failed ws=%s", ws_id[:8], exc_info=True)
        try:
            cast("SessionUIBase", ui).resolve_all_approvals(
                False,
                "Cancelled by user",
                resolver_principal_id=auth_user_id(request),
            )
        except Exception:
            log.debug(
                "ws.cancel.resolve_all_approvals_failed ws=%s",
                ws_id[:8],
                exc_info=True,
            )

        # An ordinary idle cancel stays silent. The one idle force case with
        # real work to recover is an abnormal finalizer that left structural
        # debt after its worker slot exited; repair that poisoned prefix before
        # admitting another worker.
        if was_running or idle_structural_force:
            if force:
                # Force cancel: abandon the stuck worker thread (daemon,
                # will die on process exit or stream timeout) and emit
                # stream_end so the UI and session recover immediately.
                # The per-generation cancel flag stays set so the
                # abandoned thread still kills subprocesses at its next
                # checkpoint. Clear ``_worker_running`` alongside
                # ``worker_thread`` so a follow-up send doesn't see the
                # ``(_worker_running=True, worker_thread=None)``
                # half-state and route through ``enqueue()`` to the
                # abandoned worker's queue (which won't drain — the
                # cancel flag short-circuits the abandoned thread
                # before it reaches the queue-drain seam, leaving the
                # queued message orphaned until the next spawn).
                # ``session_worker.send`` documents this invariant: readers
                # gating on the running flag see one coherent worker/thread/
                # principal claim.
                #
                # A turn worker is no longer released on a documented
                # mid-tool consistency bet: ChatSession first supersedes its
                # generation and journals conservative UNKNOWN receipts for
                # every accepted unanswered tool call. QUICK command workers
                # still rely on their established command-specific mutation
                # discipline; destructive history workers advertise
                # ``_worker_force_abandonable=False`` and remain pinned.
                #
                # Abandon machinery FIRST — before the ownership clear
                # and the idle emission below.  The latch and the queue
                # demote are how subscribers on the IDLE fan-out (the
                # idle observer's operator-Stop gate, the wake watcher)
                # tell this operator-forced IDLE apart from a turn
                # reaching idle under its own power.  The worker's own
                # exception handler normally runs this, but the thread
                # force-cancel abandons is stuck by definition and may
                # not reach that handler for minutes — emitting IDLE
                # first let advisories fire and wakes spawn against an
                # operator who had just pressed Stop at its hardest.
                # The abandoned thread re-running the drain at its
                # eventual death is idempotent.
                force_abandoned = False

                def _publish_force_terminal() -> None:
                    if hasattr(ui, "_enqueue"):
                        try:
                            ui._enqueue({"type": "stream_end"})
                        except Exception:
                            log.debug(
                                "ws.cancel.stream_end_failed ws=%s",
                                ws_id[:8],
                                exc_info=True,
                            )
                    if hasattr(ui, "on_state_change"):
                        try:
                            ui.on_state_change("idle")
                        except Exception:
                            log.debug(
                                "ws.cancel.idle_state_failed ws=%s",
                                ws_id[:8],
                                exc_info=True,
                            )

                def _holds_abandonable_claim_locked() -> bool:
                    # Caller holds ws._lock.
                    return bool(
                        ws._worker_running
                        and ws.worker_thread is cancel_target
                        and ws._worker_force_abandonable
                    )

                def _release_worker_claim_locked() -> None:
                    # Caller holds ws._lock and has verified
                    # ``_holds_abandonable_claim_locked()``; the field set
                    # itself is owned by session_worker (slot lifecycle).
                    session_worker.release_slot_locked(ws)

                force_method = concrete_method(session, "force_abandon_generation")
                if force_method is not None:
                    force_abandon = cast(
                        "Callable[..., tuple[bool, Any]]",
                        force_method,
                    )

                    def _target_is_current() -> bool:
                        if cancel_target is None:
                            if structural_debt_method is None or not structural_debt_method():
                                return False
                            with ws._lock:
                                return bool(not ws._worker_running and ws.worker_thread is None)
                        with ws._lock:
                            return _holds_abandonable_claim_locked()

                    def _clear_target() -> bool:
                        if cancel_target is None:
                            with ws._lock:
                                return bool(not ws._worker_running and ws.worker_thread is None)
                        with ws._lock:
                            if not _holds_abandonable_claim_locked():
                                return False
                            _release_worker_claim_locked()
                            return True

                    force_abandoned, persistence_error = await asyncio.to_thread(
                        force_abandon,
                        target_is_current=_target_is_current,
                        clear_target=_clear_target,
                        publish_abandoned=_publish_force_terminal,
                    )
                    if persistence_error is not None:
                        status = session.conversation_persistence_status()
                        log.warning(
                            "ws.cancel.force_persistence_unresolved ws=%s state=%s",
                            ws_id[:8],
                            status.get("state", "unknown"),
                        )
                else:
                    # Compatibility for small external/test session doubles.
                    # Production ChatSession owns the stronger generation +
                    # structural journal transaction above.
                    with ws._lock:
                        if _holds_abandonable_claim_locked():
                            try:
                                session._drain_pending_advisories()
                            except Exception:
                                log.debug(
                                    "ws.cancel.abandon_latch_failed ws=%s",
                                    ws_id[:8],
                                    exc_info=True,
                                )
                            _release_worker_claim_locked()
                            force_abandoned = True
                    if force_abandoned:
                        _publish_force_terminal()
                if not force_abandoned and hasattr(ui, "_enqueue"):
                    try:
                        ui._enqueue({"type": "cancelled"})
                    except Exception:
                        log.debug(
                            "ws.cancel.cancelled_event_failed ws=%s",
                            ws_id[:8],
                            exc_info=True,
                        )
            elif hasattr(ui, "_enqueue"):
                try:
                    ui._enqueue({"type": "cancelled"})
                except Exception:
                    log.debug(
                        "ws.cancel.cancelled_event_failed ws=%s",
                        ws_id[:8],
                        exc_info=True,
                    )

        if audit_emit is not None:
            try:
                audit_emit(request, ws_id, ws, force)
            except Exception:
                # Mirrors make_close_handler — audit-write failures
                # shouldn't surface as HTTP 500. Log + continue.
                log.warning(
                    "ws.cancel.audit_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        # Propagate the cancel down the subtree (coordinator only).  Runs
        # after the owner's own cancel is fully recorded so a cascade error
        # can't strand the owner half-cancelled.  ``post_cancel`` authorizes
        # and prepares the fan-out, returning a BackgroundTask we attach to the
        # response: the per-child dispatch runs AFTER the 200 is sent, so the
        # owner's cancel never blocks on child HTTP (and we don't drain).
        cancel_background: BackgroundTask | None = None
        if post_cancel is not None:
            try:
                cancel_background = await post_cancel(request, ws_id, ws)
            except Exception:
                log.warning(
                    "ws.cancel.cascade_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        return JSONResponse({"status": "ok", "dropped": dropped}, background=cancel_background)

    return cancel


RewindAuditEmitter = Callable[
    ["Request", str, "Workstream", int],
    None,
]
RetryAuditEmitter = Callable[
    ["Request", str, "Workstream"],
    None,
]


@dataclass(frozen=True)
class _DestructiveCommand:
    """The worker-slot channel a destructive command's body writes into.

    ``outcome`` carries the body's result back to the handler:
    :func:`_dispatch_destructive_command` reads ``"busy"`` and ``"error"``;
    every other key belongs to the verb. ``done`` is set by the body, never by
    the dispatcher — retry signals it the moment the *cut* lands and then keeps
    running the replacement generation on the same slot, so the two events are
    not interchangeable.
    """

    outcome: dict[str, Any]
    done: threading.Event
    publish_clear_ui: Callable[[], None]


async def _dispatch_destructive_command(
    *,
    mgr: SessionManager,
    ws: Workstream,
    ws_id: str,
    ui: Any,
    session: ChatSession,
    verb: str,
    label: str,
    not_found_label: str,
    body: Callable[[_DestructiveCommand], None],
    principal_id: str = "",
) -> dict[str, Any] | JSONResponse:
    """Run one destructive history mutation inside a single worker-slot claim.

    Rewind and retry both cut committed history, so the idle check and the
    complete in-memory/storage mutation must be ONE claim: a check followed by
    an inline mutation lets a concurrent browser claim a turn in between, after
    which the cut can delete that turn's USER row while its worker later
    persists an orphan ASSISTANT response.

    ``body`` runs on the claimed slot and writes into the returned command's
    ``outcome``; it owns ``done`` (see :class:`_DestructiveCommand`). The
    ``clear_ui`` publisher handed to it is passed down into the session's
    atomic history revision so the frontend's REST ``/history`` refetch is
    triggered from inside the truncation — never from the handler afterwards.

    Returns the outcome dict once the body has signalled ``done``, or the
    ``JSONResponse`` the handler must return verbatim: ``{"status": "busy"}``
    when the slot was held, 503 on a spawn or mutation failure, and the
    409/404 split below on a dispatch refusal.
    """
    import asyncio
    import threading

    from turnstone.core import session_worker

    def _publish_clear_ui() -> None:
        enqueue = getattr(ui, "_enqueue", None)
        if not callable(enqueue):
            raise RuntimeError("Session UI cannot publish a structural reset")
        enqueue({"type": "clear_ui"})

    command = _DestructiveCommand(
        outcome={},
        done=threading.Event(),
        publish_clear_ui=_publish_clear_ui,
    )

    def _reject_busy() -> None:
        command.outcome["busy"] = True
        if hasattr(ui, "_enqueue"):
            ui._enqueue({"type": "busy_error", "message": f"Cannot {verb} while processing."})

    foreign_refused = False

    def _before_spawn() -> bool:
        # Same admission gate ordinary sends run: a retry installs the caller
        # as the slot principal and dispatches a replacement send, which
        # would otherwise die mid-turn on the advisory seam's ownership
        # assert once another participant's persistence-retained input is
        # reached (round-4 review). Rewind passes no principal and skips it.
        nonlocal foreign_refused
        if session_worker.foreign_queue_conflict(session, principal_id):
            foreign_refused = True
            return False
        return True

    try:
        dispatched = session_worker.send(
            ws,
            enqueue=_reject_busy,
            run=functools.partial(body, command),
            expected_session=session,
            before_spawn=_before_spawn,
            thread_name=f"{verb}-{ws.id[:8]}",
            worker_kind="command",
            principal_id=principal_id,
            force_abandonable=False,
        )
    except Exception:
        log.exception("ws.%s.worker_spawn_failed ws=%s", verb, ws_id[:8])
        return JSONResponse(
            {"error": f"{label} could not be started — retry shortly."},
            status_code=503,
        )
    if command.outcome.get("busy"):
        return JSONResponse({"status": "busy"})
    if not dispatched:
        if foreign_refused:
            return JSONResponse(
                {
                    "status": "cross_user_interjection",
                    "error": (
                        "Another participant's queued input is still waiting. "
                        f"They must send or retract it before a {verb} can start."
                    ),
                },
                status_code=409,
            )
        # ``session_worker.send`` refuses for more reasons than a closed
        # workstream: a Stop that raced the claim capture, a soft close
        # preparing, structural tool debt pending after a force-cancel, or
        # a session swap. Those leave the workstream alive — answer 409
        # (transient, retryable) and reserve 404 for a row that is
        # actually gone.
        if mgr.get(ws_id) is not None:
            return JSONResponse(
                {"error": "Workstream is temporarily busy — retry shortly."},
                status_code=409,
            )
        return JSONResponse({"error": not_found_label}, status_code=404)

    await asyncio.to_thread(command.done.wait)
    if "error" in command.outcome:
        log.warning(
            "ws.%s.failed ws=%s error=%r",
            verb,
            ws_id[:8],
            command.outcome["error"],
        )
        return JSONResponse(
            {"error": f"{label} could not be persisted — history was unchanged."},
            status_code=503,
        )
    return command.outcome


def make_rewind_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: RewindAuditEmitter | None = None,
    accepted_permissions: tuple[str, ...] = (),
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/rewind`` (body ``{"turns": N}``).

    Drops the last ``N`` conversation turns via :meth:`ChatSession.rewind`
    (kind-agnostic: mutates ``messages`` + ``_msg_tokens`` + storage, with
    attachment / FTS cleanup riding the app-level cascade inside
    ``delete_messages_after`` — which is exactly why both kinds reuse
    ``rewind()`` rather than bespoke SQL). Both kinds share the auth →
    mgr → ws-lookup → busy-gate → ``rewind`` → ``clear_ui`` → audit
    sequence.

    Unlike :func:`make_close_handler`, the body supplies a ``clear_ui``
    publisher to the atomic mutation — **always, including a rewind to zero
    messages**. The frontend keys its REST ``/history`` refetch (and any
    queued edit-and-resend) off this signal, not an inline history payload;
    publishing inside the truncation revision prevents a competing generic
    repair event from closing the listener before ``clear_ui`` arrives. The
    unconditional emit carries the PR #503 fix (an ``if history:`` guard once
    froze the composer on rewind-to-zero).

    Args:
        cfg: per-kind policy bundle (auth, manager lookup, tenant check,
            error labels). Captured by closure.
        audit_emit: kind's audit emitter; receives
            ``(request, ws_id, ws, turns)``. Wrapped in try/except — an
            audit-write failure logs a warning, never an HTTP 500.
            **Both kinds hardcode the ``conversation.rewind`` action**
            (NOT ``cfg.audit_action_prefix`` — there is deliberately no
            ``coordinator.rewind`` split).
        accepted_permissions: fallback scope check used only when
            ``cfg.permission_gate`` is ``None``. Interactive wires
            ``("conversation.modify",)``; coord leaves it empty and
            relies on its ``admin.coordinator`` ``permission_gate``.
    """

    async def rewind(request: Request) -> Response:
        import asyncio

        from turnstone.core.auth import require_any_permission
        from turnstone.core.web_helpers import read_json_or_400

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        elif accepted_permissions:
            err = require_any_permission(request, accepted_permissions)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body
        raw_turns = body.get("turns")
        # ``bool`` is an ``int`` subclass — reject it explicitly so
        # ``{"turns": true}`` can't sneak through as "rewind 1".
        if not isinstance(raw_turns, int) or isinstance(raw_turns, bool) or raw_turns < 1:
            return JSONResponse(
                {"error": "turns must be a positive integer"},
                status_code=400,
            )

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        session = ws.session
        ui = ws.ui
        if session is None or ui is None:
            return JSONResponse({"error": "No session"}, status_code=400)

        def _run_rewind(command: _DestructiveCommand) -> None:
            from turnstone.core.session import GenerationCancelled

            try:
                command.outcome["removed"] = session.rewind(
                    raw_turns,
                    publish_reset=command.publish_clear_ui,
                )
            except (GenerationCancelled, Exception) as exc:
                # One arm, not two with identical bodies (the codebase's
                # established tuple idiom): rewind() raises the BaseException
                # GenerationCancelled when the truncation's commit admission
                # is refused by a racing close/delete/poison — it must land
                # in the dispatcher's error arm like any other refusal, not
                # escape ``except Exception``.
                command.outcome["error"] = exc
            finally:
                command.done.set()

        outcome = await _dispatch_destructive_command(
            mgr=mgr,
            ws=ws,
            ws_id=ws_id,
            ui=ui,
            session=session,
            verb="rewind",
            label="Rewind",
            not_found_label=cfg.not_found_label,
            body=_run_rewind,
        )
        if isinstance(outcome, JSONResponse):
            return outcome
        removed = int(outcome.get("removed", 0))

        if audit_emit is not None:
            try:
                audit_emit(request, ws_id, ws, raw_turns)
            except Exception:
                log.warning(
                    "ws.rewind.audit_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        return JSONResponse({"status": "ok", "removed": removed})

    return rewind


def make_retry_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: RetryAuditEmitter | None = None,
    accepted_permissions: tuple[str, ...] = (),
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/retry`` (no body).

    Drops the last assistant response via :meth:`ChatSession.retry` and
    re-sends the last user message for a fresh generation. Shares the
    auth → mgr → ws-lookup → busy-gate → ``retry`` → ``clear_ui`` →
    audit → re-dispatch sequence across kinds.

    The destructive cut and replacement send run in one shared worker slot.
    The slot begins as ``command`` (ordinary sends defer instead of entering a
    half-truncated turn), then becomes ``turn`` immediately before the
    replacement generation. This closes the old check -> truncate -> second
    dispatch race.

    ``clear_ui`` is published by ``retry()``'s atomic history revision
    regardless of whether anything was dropped (idempotent REST refetch on
    the frontend), matching the pre-lift interactive handler.

    Args:
        cfg: per-kind policy bundle.
        audit_emit: kind's audit emitter; receives ``(request, ws_id,
            ws)``. **Both kinds hardcode the ``conversation.retry``
            action.** Wrapped in try/except.
        accepted_permissions: fallback scope check used only when
            ``cfg.permission_gate`` is ``None`` (interactive wires
            ``("conversation.modify",)``).
    """

    async def retry(request: Request) -> Response:
        import asyncio
        import threading

        from turnstone.core import session_worker
        from turnstone.core.auth import require_any_permission
        from turnstone.core.session import GenerationCancelled

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        elif accepted_permissions:
            err = require_any_permission(request, accepted_permissions)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        session = ws.session
        ui = ws.ui
        if session is None or ui is None:
            return JSONResponse({"error": "No session"}, status_code=400)

        # Retry owns one worker slot across BOTH the destructive cut and the
        # replacement generation.  A second dispatcher after an inline cut is
        # too late: a concurrent send can claim the idle slot in between and
        # either be deleted by retry or cause the requested replacement to be
        # rejected after history was already changed.
        from turnstone.core.web_helpers import auth_user_id

        acting_uid = auth_user_id(request)

        def _run_retry(command: _DestructiveCommand) -> None:
            try:
                retry_msg = session.retry(publish_reset=command.publish_clear_ui)
            except (GenerationCancelled, Exception) as exc:
                # One arm, not two with identical bodies: retry() raises the
                # BaseException GenerationCancelled when the cut's commit
                # admission is refused by a racing close/delete/poison — the
                # dispatcher's error arm owns both refusal shapes.
                command.outcome["error"] = exc
                command.done.set()
                return

            command.outcome["retry_msg"] = retry_msg
            if not retry_msg:
                command.done.set()
                return

            # The slot began as a command so ordinary sends defer rather than
            # entering the interjection queue while history is being cut.  It
            # becomes a turn slot atomically before the replacement send, with
            # the authenticated principal installed for queue ownership (the
            # field set is session_worker's — the slot-lifecycle owner).
            with ws._lock:
                if ws.worker_thread is not threading.current_thread():
                    command.outcome["error"] = RuntimeError(
                        "Retry worker lost its workstream claim"
                    )
                    command.done.set()
                    return
                session_worker.reclassify_slot_locked(
                    ws,
                    worker_kind="turn",
                    principal_id=acting_uid,
                    force_abandonable=True,
                )
            command.done.set()
            me = threading.current_thread()
            try:
                session.send(retry_msg, acting_user_id=acting_uid or None)
            except GenerationCancelled:
                # send() self-handles an in-turn cancel; this arm is the
                # pre-envelope raced-Stop residue. Converge the pane if this
                # thread still owns the slot.
                if ws.worker_thread is me:
                    _emit_send_ui(ws, ui, "on_stream_end")
                    _emit_send_ui(ws, ui, "on_state_change", "idle")
            except Exception as exc:
                # A raise BEFORE send()'s error-convergence envelope (a
                # force-cancel or soft close landing between the cut and the
                # re-send) emits nothing itself — the destructive cut already
                # succeeded and the HTTP response already said ok, so without
                # this net the pane shows truncated history and silence.
                # Deliberately NOT routed through ensure_error_recorded: on a
                # REUSED session a pre-try raise after a prior errored turn
                # finds the persisted-error flag stale-True and the recorder
                # would no-op (#865 owns the reuse-safe signal); the display
                # string is sanitized inline instead. state=error via this
                # path carries no fresh last_error row — also #865.
                log.exception("ws.retry.worker_failed ws=%s", ws_id[:8])
                if ws.worker_thread is me:
                    from turnstone.core.memory import sanitize_error_text

                    _emit_send_ui(ws, ui, "on_error", f"Error: {sanitize_error_text(str(exc))}")
                    _emit_send_ui(ws, ui, "on_stream_end")
                    _emit_send_ui(ws, ui, "on_state_change", "error")

        outcome = await _dispatch_destructive_command(
            mgr=mgr,
            ws=ws,
            ws_id=ws_id,
            ui=ui,
            session=session,
            verb="retry",
            label="Retry",
            not_found_label=cfg.not_found_label,
            body=_run_retry,
            principal_id=acting_uid,
        )
        if isinstance(outcome, JSONResponse):
            return outcome

        retry_msg = outcome.get("retry_msg")

        if audit_emit is not None:
            try:
                audit_emit(request, ws_id, ws)
            except Exception:
                log.warning(
                    "ws.retry.audit_failed ws=%s",
                    ws_id[:8] if ws_id else "",
                    exc_info=True,
                )

        retried = retry_msg is not None

        return JSONResponse({"status": "ok", "retried": retried})

    return retry


# Quick-command completion backstop.  MUST stay strictly below the
# console proxy's client timeout (console/server.py
# _PROXY_CLIENT_TIMEOUT_S = 30) or the degraded ``running`` answer can
# never traverse a proxied pane — the proxy aborts first, the pane's
# dispatch swallows the 5xx, and the caller sees nothing at all.  The
# inequality is pinned by a test importing both constants.
_COMMAND_RESPONSE_BACKSTOP_S = 25


async def run_slash_command(
    ws: Workstream,
    ui: Any,
    session: ChatSession,
    cmd: str,
    *,
    principal_id: str,
) -> JSONResponse:
    """Run one slash command on the workstream's worker slot and answer for it.

    The shared body behind both command routes: the node's body-keyed
    ``POST /v1/api/command`` and the path-keyed
    ``POST {prefix}/{ws_id}/command`` from :func:`make_command_handler`.
    Callers own authentication, the workstream lookup and any refusal of a
    command word. ``/compact`` runs :meth:`ChatSession.compact_now`; every
    other *cmd* reaches :meth:`ChatSession.handle_command` as given.
    """
    import contextlib
    import threading

    from turnstone.core import session_worker
    from turnstone.core.session import GenerationCancelled
    from turnstone.core.workstream import WorkstreamState

    try:
        cmd_word = cmd.strip().split(None, 1)[0].lower()
        cmd_ui = ui
        busy_hit = False

        def _reject_busy() -> None:
            # Worker already running (a turn or another command is in
            # flight).  Commands aren't queueable work — surface "busy"
            # instead.  Server-side mirror of the composer's client guard,
            # and a strict improvement for API callers: the old inline path
            # let /clear & co. mutate the session mid-turn.
            nonlocal busy_hit
            busy_hit = True

        def _dispatch_command(
            run: Callable[[], None], thread_name: str, busy_hint: str
        ) -> JSONResponse | None:
            """Dispatch a command worker; return the refusal response or None.

            One envelope for both command branches: the unknown-workstream
            404 and the busy refusal differ only in the retry hint.  The
            worker slot is claimed with ``worker_kind="command"`` — the
            /send route DEFERS (never queues) while that kind holds the
            slot, so the mid-turn interjection queue and its turn-shaped
            semantics (length cap, cross-user guard) are unreachable for
            the whole command window; messages sent mid-command are
            answered ``queued`` immediately and dispatched as ordinary
            full-fidelity sends by the pending-send drain when the window
            closes.
            """
            try:
                dispatched = session_worker.send(
                    ws,
                    enqueue=_reject_busy,
                    run=run,
                    expected_session=session,
                    thread_name=thread_name,
                    worker_kind="command",
                )
            except Exception:
                # Thread.start failed (exhaustion, MemoryError) — the
                # dispatcher rolled the slot claim back and re-raised.
                # Answer 503, NOT the endpoint's generic 200-ok arm: a
                # command worker that never spawned must be as loud as
                # the busy 409 below — a status-code-only SDK caller
                # would otherwise believe its /clear or /name applied
                # and silently run against un-changed state.
                log.exception("command.worker_spawn_failed ws=%s", ws.id[:8])
                return JSONResponse(
                    {
                        "status": "error",
                        "error": "Command worker could not be started — retry shortly.",
                    },
                    status_code=503,
                )
            if not dispatched:
                return JSONResponse({"error": "Unknown workstream"}, status_code=404)
            if busy_hit:
                # 409, not 200: the refusal is deliberate (mutual exclusion
                # replaced the old inline mid-turn interleave) but it must
                # be LOUD — a status-code-only SDK caller treats a 200 as
                # "command ran" and silently loses the rename/clear/config
                # change.  Same shape as /send's cross-user 409.
                return JSONResponse(
                    {
                        "status": "busy",
                        "error": (
                            "Session is busy — wait for the current turn to "
                            f"finish, then {busy_hint}."
                        ),
                    },
                    status_code=409,
                )
            return None

        if cmd_word == "/compact":
            # Manual compaction runs LLM summary calls — seconds to minutes.
            # It gets the send path's worker dispatch instead of an inline
            # call so (a) the event loop stays free to stream the compaction
            # progress events this very command produces (inline, they only
            # flushed in one burst after the blocking call returned — the
            # "no visible indicator" bug), and (b) a message sent
            # mid-compaction takes the existing queue path instead of racing
            # the history swap on a second worker.  compact_now() carries
            # send()'s generation discipline, so a force-abandoned compact
            # thread goes stale instead of swapping history under a
            # successor, and a cancel aimed at it is consumed on exit.
            # Fire-and-forget: the response returns as soon as the worker is
            # dispatched and NO completion bound applies — a large context
            # can legitimately compact for many minutes; progress streams
            # over SSE and Stop cancels it.  (The 25s wait below is for the
            # quick commands only.)

            def _run_compact() -> None:
                me = threading.current_thread()
                # Snapshot for the exit restore: with the slot free to
                # claim, only IDLE or ERROR are reachable here (the live
                # states imply a held slot and _dispatch_command refuses
                # busy).  ERROR is the user-investigatable badge (same
                # carve-out the orphan reaper honors) and /compact neither
                # retries nor resolves the failed turn — the old inline
                # /compact never touched ws.state — so the badge must
                # survive the window; everything else exits to idle.
                prev_state = ws.state
                try:
                    cmd_ui.on_state_change("thinking")
                    session.compact_now(principal_id=principal_id)
                except GenerationCancelled:
                    # User stopped it — including a Stop that landed in the
                    # completion tail, which compact_now re-raises after
                    # consuming.
                    pass
                finally:
                    # Abandoned-worker guard — mirrors the send/retry
                    # closures: a force-cancelled compact thread must not
                    # touch state a successor worker now owns.
                    if ws.worker_thread is me:
                        try:
                            # Backstop only: sends during the command window
                            # DEFER in the /send route (they cannot reach the
                            # interjection queue — see _dispatch_command), so
                            # anything found here predates the window (a
                            # message stranded by a dying send worker's
                            # closing race).  Record it in the transcript
                            # rather than leaving it invisible.
                            if session.flush_queued_messages():
                                log.warning("ws.compact.stranded_queue_flushed ws=%s", ws.id[:8])
                        except Exception:
                            log.exception("ws.compact.exit_seam_failed ws=%s", ws.id[:8])
                        cmd_ui.on_state_change(
                            "error" if prev_state is WorkstreamState.ERROR else "idle"
                        )

            refusal = _dispatch_command(
                _run_compact, f"compact-worker-{ws.id[:8]}", "run /compact again"
            )
            if refusal is not None:
                return refusal
            return JSONResponse({"status": "ok"})

        # Every other command ALSO runs on the workstream's worker slot —
        # the inline call this replaced was serialized by the event loop
        # itself (nothing else could interleave with it); to_thread alone
        # would let /clear & co. race a running /compact worker, a live
        # send, or another command.  The slot restores that mutual
        # exclusion with an explicit busy answer, and the endpoint awaits
        # completion off-loop so the response still reflects the outcome.
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def _run_cmd() -> None:
            me = threading.current_thread()
            try:
                should_exit = session.handle_command(
                    cmd,
                    principal_id=principal_id,
                )
                # Post-command follow-ups run HERE, on the worker, not
                # after the endpoint's done-wait: past the 25s backstop the
                # endpoint has already answered {"status": "running"}, and
                # follow-ups parked there were silently skipped — every pane
                # kept rendering a transcript the command had changed, and the
                # workstream list kept a stale name.
                # Abandoned-worker guard, mirroring every sibling closure:
                # a force-cancelled wedged command that unwedges minutes
                # later must not fire clear_ui into a successor turn's live
                # stream (every pane would wipe mid-answer) nor write a
                # post-swap name from a stale session read.
                if ws.worker_thread is me:
                    if should_exit:
                        cmd_ui.on_info("Session ended. You can close this tab.")
                    if cmd_word == "/clear":
                        # clear_ui signals the frontend to re-fetch history
                        # via REST.
                        cmd_ui._enqueue({"type": "clear_ui"})
                    if cmd_word == "/name":
                        # Sync the in-memory workstream name after any
                        # command that can change it, so /api/workstreams
                        # and future page loads see the right name.
                        from turnstone.core.memory import get_workstream_display_name

                        updated_name = get_workstream_display_name(session.ws_id)
                        if updated_name:
                            ws.name = updated_name
            except GenerationCancelled:
                # Defense-in-depth, the sibling of _run_initial's arm (no
                # generic command claims a generation today, so this is
                # effectively unreachable).  ``session_worker._runner``
                # catches only ``Exception`` — without this arm a stray
                # cancel would kill the worker thread via
                # ``threading.excepthook``; the finally below still
                # unblocks the endpoint either way.
                if ws.worker_thread is me:
                    cmd_ui.on_info("Command cancelled.")
            except Exception as e:
                # Same guard: a late "Command error:" from an abandoned
                # worker would land mid-successor-turn.
                if ws.worker_thread is me:
                    cmd_ui.on_error(f"Command error: {e}")
            finally:
                # Unblock the endpoint response.  Suppress the loop-closed
                # RuntimeError (process shutdown mid-command): nobody is
                # waiting anymore.  No queue drain here: sends during the
                # command window DEFER in the /send route (the interjection
                # queue is unreachable while worker_kind == "command"), so
                # the pending-send drain dispatches them as ordinary sends
                # when this worker exits — the stranded-message backstop
                # lives on the /compact seam, the only command window long
                # enough to matter.
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(done.set)

        refusal = _dispatch_command(_run_cmd, f"command-worker-{ws.id[:8]}", "retry the command")
        if refusal is not None:
            return refusal
        # Commands are quick (the long-runner, /compact, took the branch
        # above); the bound is a backstop so a wedged command can't hold
        # this request open forever — the worker keeps running, its output
        # reaches the pane via SSE, and the post-command follow-ups run on
        # the worker itself, so a late completion still refreshes the
        # panes.  Loop-native wait (call_soon_threadsafe from the worker's
        # finally): a thread parked in Event.wait via to_thread would hold
        # a shared default-executor slot for the whole wait per wedged
        # command.  The bound (_COMMAND_RESPONSE_BACKSTOP_S) sits strictly
        # under the console proxy's client timeout so the degraded
        # ``running`` answer can actually traverse a proxied pane — at 60s
        # the proxy aborted first, the pane's dispatch swallowed the 5xx,
        # and the user saw nothing at all (the same bounded-caller
        # reasoning that redesigned /send's command-window path).
        try:
            async with asyncio.timeout(_COMMAND_RESPONSE_BACKSTOP_S):
                await done.wait()
        except TimeoutError:
            return JSONResponse({"status": "running"})
    except Exception as e:
        ui.on_error(f"Command error: {e}")

    return JSONResponse({"status": "ok"})


def make_command_handler(
    cfg: SessionEndpointConfig,
    *,
    allowed_commands: frozenset[str],
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/command`` (body ``{"command": "/model x"}``).

    Runs one slash command through :func:`run_slash_command`, the body the
    node's ``POST /v1/api/command`` uses. Only the command words in
    *allowed_commands* run; any other answers 400 naming the ones that do,
    and never reaches :meth:`ChatSession.handle_command`.
    """
    available = ", ".join(sorted(allowed_commands))

    async def command(request: Request) -> Response:
        import asyncio

        from turnstone.core.web_helpers import auth_user_id, read_json_or_400

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)
        ws_id = request.path_params.get("ws_id", "")

        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body
        raw_cmd = body.get("command")
        cmd = raw_cmd.strip() if isinstance(raw_cmd, str) else ""
        if not cmd:
            return JSONResponse({"error": "Empty command"}, status_code=400)
        cmd_word = cmd.split(None, 1)[0].lower()
        if cmd_word not in allowed_commands:
            return JSONResponse(
                {"error": f"{cmd_word} is not available here. Available: {available}."},
                status_code=400,
            )

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        session = ws.session
        ui = ws.ui
        if session is None or ui is None:
            return JSONResponse({"error": "No session"}, status_code=400)

        return await run_slash_command(
            ws,
            ui,
            session,
            cmd,
            principal_id=auth_user_id(request).strip(),
        )

    return command


_OpenCaller = Literal["open", "detail", "events"]


class _OpenWording(NamedTuple):
    """One caller's log events around an open, and the verb its 500 body uses."""

    misconfig_log: str
    failed_log: str
    verb: str
    post_load_log: str


_OPEN_FAILURE_WORDING: dict[str, _OpenWording] = {
    "open": _OpenWording(
        "ws.open.factory_misconfig ws_id=%s exc=%r",
        "ws.open.rehydrate_failed correlation_id=%s ws_id=%s",
        "open",
        "ws.open.post_load_failed ws=%s",
    ),
    "detail": _OpenWording(
        "ws.detail.factory_misconfig ws_id=%s exc=%r",
        "ws.detail.rehydrate_failed correlation_id=%s ws_id=%s",
        "rehydrate",
        "ws.detail.post_load_failed ws=%s",
    ),
    "events": _OpenWording(
        "ws.events.factory_misconfig ws_id=%s exc=%r",
        "ws.events.resume_failed correlation_id=%s ws_id=%s",
        "resume",
        "ws.events.post_load_failed ws=%s",
    ),
}


async def _open_or_refusal(
    mgr: SessionManager,
    ws_id: str,
    cfg: SessionEndpointConfig,
    caller: _OpenCaller,
    *,
    refuse_closed: bool = False,
) -> tuple[Workstream | None, bool] | JSONResponse:
    """Open ``ws_id`` off the event loop, or return the response its failure maps to.

    Shared by the open, detail and events handlers (``caller`` picks their log events and
    wording).
    """
    misconfig_log, failed_log, verb, _post_load_log = _OPEN_FAILURE_WORDING[caller]
    try:
        # Off the event loop: opening builds a session, takes the owner lease
        # and can retire a stopped copy here.
        return await asyncio.to_thread(mgr.open_with_outcome, ws_id, refuse_closed=refuse_closed)
    except (NodeAffinityError, SubAgentFinishedError) as exc:
        return JSONResponse(exc.as_dict(), status_code=exc.status_code)
    except (WorkstreamLeaseHeldError, WorkstreamLeaseLostError) as exc:
        # Open on another node: the 409 names the holder. The console
        # browser re-resolves the route (the router prefers the holder)
        # and opens there; no proxy retries an open.
        return lease_refusal_response(exc)
    except SessionCapacityError as exc:
        # Every slot busy and none evictable: try later, as a create is told.
        return JSONResponse({"error": str(exc)}, status_code=429)
    except WorkstreamHistoryUnavailableError as exc:
        # A storage blip reading the history or settings: transient, never served empty.
        return JSONResponse({"error": str(exc)}, status_code=503)
    except UnknownModelAliasError as exc:
        # The saved model isn't loaded and neither is the default the reopen
        # falls back to: nothing else is substituted (#1359).
        log.warning(misconfig_log, ws_id[:8], exc)
        return model_not_loaded_response(
            exc,
            requested=False,
            reopen=True,
            wording=cfg.model_wording,
        )
    except ValueError as exc:
        # Other session factory misconfiguration (a model that isn't loaded
        # is the arm above), e.g. the console factory refusing a kind. Surface
        # the factory's remediation text as a 503 so the operator can fix it
        # without digging through stack traces. Same shape coord used
        # pre-lift; standardised across both kinds here.
        log.warning(misconfig_log, ws_id[:8], exc)
        return JSONResponse({"error": _safe_factory_misconfig_message(exc)}, status_code=503)
    except Exception:
        # Bare ``Exception`` is intentional: ``mgr.open`` can raise from
        # ``adapter.build_session`` (no documented exception spec — depends
        # on the kind's session factory) or from ``ChatSession.rehydrate``
        # propagating a partial-restore failure (corrupted workstream_config
        # row, model-registry mismatch on saved alias, etc.). Either way the
        # workstream isn't loadable; the operator needs the correlation-id'd
        # log entry to diagnose.
        #
        # Don't echo the exception text — it can leak internal paths / frame
        # names. Log with a correlation id and return that to the client so
        # support can match a report to the log line. Mirrors coord's
        # pre-lift ``coordinator_open`` 500 path. The per-kind noun
        # (``audit_action_prefix``: "workstream" / "coordinator") matches the
        # pre-lift ``coordinator_open`` / ``open_workstream`` wording.
        import secrets

        correlation_id = secrets.token_hex(4)
        log.warning(failed_log, correlation_id, ws_id[:8] if ws_id else "", exc_info=True)
        kind_noun = cfg.audit_action_prefix or "workstream"
        return JSONResponse(
            {
                "error": (
                    f"failed to {verb} {kind_noun} (internal error). "
                    f"correlation_id={correlation_id}"
                )
            },
            status_code=500,
        )


async def _run_open_post_load(
    cfg: SessionEndpointConfig,
    request: Request,
    ws: Workstream,
    caller: _OpenCaller,
) -> None:
    """Run the kind's post-load for a workstream this request loaded.

    Off the event loop: interactive's post-load does blocking storage I/O (a workstream
    display-name lookup). Post-load is observational, so a hook that raises is logged under the
    caller's own event and never blocks the response.
    """
    if cfg.open_post_load is None:
        return
    try:
        await asyncio.to_thread(cfg.open_post_load, request, ws)
    except Exception:
        log.debug(_OPEN_FAILURE_WORDING[caller].post_load_log, ws.id[:8], exc_info=True)


def _may_resume_live(request: Request, mgr: SessionManager, cfg: SessionEndpointConfig) -> bool:
    """Whether this ``events`` request may resume a workstream that is not loaded here.

    The mount opted in (``cfg.events_resume_live``), the manager is uncapped (an eviction writes
    nothing durable, so a resume would undo it), and the caller has write scope, as a cold open
    through ``detail`` asks.
    """
    auth = getattr(request.state, "auth_result", None)
    return (
        cfg.events_resume_live
        and mgr.max_active is None
        and auth is not None
        and auth.has_scope("write")
    )


async def _load_or_refusal(
    request: Request,
    mgr: SessionManager,
    ws_id: str,
    cfg: SessionEndpointConfig,
    caller: _OpenCaller,
    *,
    refuse_closed: bool,
) -> Workstream | JSONResponse:
    """The loaded workstream for ``ws_id``, opening it here if need be, or the refusal.

    ``None`` from the open (a missing, wrong-kind, provisional or tombstoned row, and with
    ``refuse_closed`` a ``closed`` one or one this process unloaded on purpose without recording
    it; see :meth:`SessionManager.open_with_outcome`) is the plain 404, and every other refusal
    is ``_open_or_refusal``'s non-2xx answer. A request that loads it IS an open, so the kind's
    post-load runs, once: a concurrent open that loaded it first already ran it. Skipping it
    would leave the now-live session without a watch dispatch registration (each watch fire
    would take the restore path to find it) and never tell dashboards the workstream came live
    (``ws_created``).
    """
    opened = await _open_or_refusal(mgr, ws_id, cfg, caller, refuse_closed=refuse_closed)
    if isinstance(opened, JSONResponse):
        return opened
    ws, loaded_now = opened
    if ws is None:
        return JSONResponse({"error": cfg.not_found_label}, status_code=404)
    if loaded_now:
        await _run_open_post_load(cfg, request, ws, caller)
    return ws


def make_open_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: OpenAuditEmitter | None = None,
) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/open``.

    Loads a persisted workstream into memory under its original
    ws_id (vs ``resume`` which forks into a fresh ws_id). Both kinds
    share the auth → mgr → already-loaded shortcut → ``mgr.open()``
    → 404-on-miss sequence; per-kind divergence captured by the
    cfg + ``audit_emit``:

    - ``cfg.open_resolve_alias`` — interactive wires
      :func:`turnstone.core.memory.resolve_workstream` so callers
      can pass user-friendly aliases ("my-debug-ws") in the path
      param. Coord wires ``None`` (hex ids only).
    - ``cfg.open_post_load`` — interactive uses it for UI-replay
      events (``clear_ui`` + history) plus a handler-side
      ``ws_created`` enqueue onto the global SSE queue. Coord wires
      ``None`` and relies on the cluster collector fan-out triggered
      by ``CoordinatorAdapter.emit_rehydrated``.
    - ``audit_emit`` — kind's audit hook for the ``open`` event.
      Interactive wires ``workstream.opened``; coord wires ``None``
      (coord doesn't audit open today).

    Pre-lift behaviour preserved on both kinds with one important
    fix: **interactive previously called ``mgr.create(ws_id=...)``
    + ``ws.session.resume(...)`` to rehydrate, bypassing
    ``mgr.open()`` entirely**. After this lift both kinds route
    through ``mgr.open()`` — which makes ``emit_rehydrated``
    reachable on interactive (it had been dead-by-routing pre-lift)
    and gives the manager a single rehydrate code path to maintain.
    See § Post-P3 reckoning item #3 in
    ``1.5.0-session-manager-stage-2.md`` for the design history.

    Args:
        cfg: per-kind policy bundle.
        audit_emit: kind's audit hook. ``None`` skips the audit.
    """

    async def open_ws(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        # Optional alias resolution. Interactive lets callers pass
        # user-friendly aliases; coord skips this entirely.
        if cfg.open_resolve_alias is not None:
            resolved = await asyncio.to_thread(cfg.open_resolve_alias, ws_id)
            if not resolved:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)
            ws_id = resolved

        # Tenancy gate BEFORE the already-loaded shortcut and before
        # ``mgr.open`` rehydrates — otherwise ``open`` is a private-project
        # existence/metadata oracle (it returns the auto-titled name) and an
        # unauthorized resurrection of a closed private workstream into the
        # pool. Interactive wires ownership, coord wires project tenancy.
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        # Already-loaded shortcut — both kinds return the same
        # ``{ws_id, name, already_loaded: true}`` shape. A slot whose session
        # is still being built belongs to an open in flight, and a copy whose
        # lease moved cannot write: the open below answers for both.
        existing = mgr.loaded(ws_id)
        if existing is not None:
            existing.note_client()
            return JSONResponse(
                {
                    "ws_id": existing.id,
                    "name": existing.name,
                    "already_loaded": True,
                }
            )

        opened = await _open_or_refusal(mgr, ws_id, cfg, "open")
        if isinstance(opened, JSONResponse):
            return opened
        ws, loaded_now = opened

        if ws is None:
            # ``mgr.open`` returns None for missing rows, kind
            # mismatch, and tombstoned rows — all surface as 404
            # for the caller (the kind-specific failure mode is
            # internal detail).
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        # A client is opening it: a watch restore's blanket approval ends here.
        ws.note_client()
        if not loaded_now:
            # A concurrent open loaded it first and ran the post-load work.
            return JSONResponse({"ws_id": ws.id, "name": ws.name, "already_loaded": True})

        # Kind-specific post-load action (interactive: UI replay +
        # handler-side ws_created enqueue; coord: None and the
        # cluster collector handles the fan-out via the adapter's
        # emit_rehydrated path).
        await _run_open_post_load(cfg, request, ws, "open")

        if audit_emit is not None:
            try:
                audit_emit(request, ws)
            except Exception:
                # Mirrors make_close_handler / make_cancel_handler
                # — audit-write failures shouldn't surface as HTTP
                # 500. Log + continue.
                log.warning(
                    "ws.open.audit_failed ws=%s",
                    ws.id[:8],
                    exc_info=True,
                )

        return JSONResponse({"ws_id": ws.id, "name": ws.name})

    return open_ws


def make_events_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}/{ws_id}/events`` — per-workstream SSE.

    Both kinds share the SSE plumbing: resolve viewer-specific project
    metadata off-loop, register the per-UI listener queue, run the configured
    initial replay (``cfg.events_replay``), then drain the queue forever until
    either the workstream closes (``ws_closed`` event) or the client
    disconnects. Cursor-only replay emits the shared connected/status preamble
    directly because it deliberately skips kind-specific pending controls.

    The kind-specific replay divergence is captured by
    ``cfg.events_replay``. The cursor preamble, live-loop body, listener
    registration, the ``ws_closed`` exit, the disconnect detection,
    and the SSE-connect/disconnect metric recording are uniform.

    A workstream that is not loaded answers 404, unless the caller may resume it
    (:func:`_may_resume_live`): such a caller always goes through the open
    (:func:`_load_or_refusal`), which resumes a row that is not ``closed`` and waits for any
    open, close or delete in flight.

    Pre-lift behaviour preserved on both kinds with two small
    convergence wins:

    - **Coord gains SSE connect/disconnect metrics.** Pre-lift coord
      did no metric recording on its events stream; the lifted body
      always calls ``metrics.record_sse_connect()`` / ``...disconnect()``,
      which gives the cluster dashboard the same per-stream
      observability interactive's had since 1.0.
    - **Both kinds now check ``request.is_disconnected()`` between
      polls AND the ``ws_closed`` event.** Pre-lift interactive
      relied solely on ``ws_closed`` to terminate (which never fires
      if the client just goes away without a proper close); pre-lift
      coord relied solely on ``is_disconnected``. The lifted body
      uses both — whichever fires first wins.

    Args:
        cfg: per-kind policy bundle. Beyond the standard permission_gate /
             manager_lookup / tenant_check prelude, ``events_replay`` and
             ``sse_executor_lookup`` shape the stream, and
             ``events_resume_live`` (with ``open_post_load``) decides a miss.
    """
    # Lazy-imported at factory call time so the metrics module isn't
    # dragged into ``session_routes.py``'s top-level import graph
    # (which is consumed by the ``client_type="chat"`` channel
    # gateway, where the metrics collector is irrelevant).
    from turnstone.core.metrics import metrics as _metrics

    async def events(request: Request) -> Response:
        import asyncio
        import json
        import queue

        from sse_starlette import EventSourceResponse

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        if _may_resume_live(request, mgr, cfg):
            # A caller who may resume always goes through the open: it returns a loaded slot at
            # once (no storage read) and otherwise waits on the per-id lane for any open, close or
            # delete in flight and takes that outcome, so a refused build is one refusal per tab,
            # never a 200 that ends like a reconnect. Readers stream the slot as is.
            loaded = await _load_or_refusal(request, mgr, ws_id, cfg, "events", refuse_closed=True)
            if isinstance(loaded, JSONResponse):
                return loaded
            ws = loaded
        else:
            found = mgr.get(ws_id)
            if found is None:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)
            ws = found
        ui = ws.ui
        # The listener-queue methods aren't on the ``SessionUI``
        # Protocol surface (they live on ``SessionUIBase``), so
        # extract via ``getattr`` after presence checks. Both kinds'
        # production UIs subclass ``SessionUIBase``; the placeholder /
        # build-failed UI path may have neither.
        register = getattr(ui, "_register_listener", None) if ui is not None else None
        unregister = getattr(ui, "_unregister_listener", None) if ui is not None else None
        if ui is None or register is None or unregister is None:
            # Placeholder / build-failed UI — there's no listener
            # queue to attach to. 409 (not 404) because the
            # workstream EXISTS in the manager but its UI is half-built.
            # Pre-lift coord returned 409 for this case; pre-lift
            # interactive 404'd. Lifted converges on 409 across
            # kinds — more accurate for the workstream-exists-but-
            # half-built shape.
            return JSONResponse({"error": "session has no UI"}, status_code=409)

        # ``Last-Event-ID`` resume: native EventSource auto-reconnect
        # sends the header; the manual-reconnect path (which uses
        # ``new EventSource(url)`` and can't set custom headers) sends
        # ``?last_event_id=N``.  Accept both.  A syntactically valid native
        # reconnect header has priority over every URL bootstrap hint.  In
        # particular, an EventSource may auto-reconnect the original initial
        # URL (which still contains ``history_token``); once it has a numeric
        # Last-Event-ID it is a normal ring reconnect and must not revalidate a
        # one-shot REST handoff token.  Range validity is checked atomically
        # against the UI's high-water mark below, so a numeric negative/future
        # header takes this native path but fails closed as truncated.  A
        # malformed native header does not get priority: it may have been
        # mangled by an intermediary, so fall back to the URL cursor and,
        # critically, retain the initial ``history_token`` validation.
        last_event_id_header = request.headers.get("Last-Event-ID")

        native_last_event_id: int | None = None
        try:
            native_last_event_id = int(last_event_id_header) if last_event_id_header else None
        except (TypeError, ValueError):
            native_last_event_id = None

        native_cursor_numeric = native_last_event_id is not None
        if native_cursor_numeric:
            last_event_id = native_last_event_id
        else:
            last_event_id_query = request.query_params.get("last_event_id")
            try:
                last_event_id = int(last_event_id_query) if last_event_id_query else None
            except (TypeError, ValueError):
                last_event_id = None

        # Three replay shapes:
        #   - ``last_event_id is None`` → ``"fresh"`` (today's behaviour):
        #     replay_cb + state_change + in_progress_snapshot + live.
        #   - ``last_event_id`` + buffer covers gap → ``"replay_ok"``:
        #     emit buffered events past the id, SKIP replay_cb /
        #     state_change / in_progress_snapshot (the buffered stream
        #     already contains them), then live drain.
        #   - ``last_event_id`` + buffer too short → ``"truncated"``:
        #     emit a ``replay_truncated`` envelope so the client knows
        #     it lost live ticks, then fall through to the fresh
        #     replay (history / state_change / in_progress_snapshot)
        #     as the recovery floor.
        # The placeholder-UI guard above (which 409s when
        # ``_register_listener`` is missing) already proves that
        # ``ui`` is a ``SessionUIBase`` subclass, so the cast is
        # tightening the type, not weakening it.
        ui_base = cast("SessionUIBase", ui)
        from turnstone.core.web_helpers import auth_user_id

        # Pin the authenticated viewer once per connection. Resolve optional
        # project presentation metadata off the event loop and before listener
        # registration, so database latency cannot stall unrelated async work
        # or let this listener's queue accumulate while it waits.
        replay_principal_id = auth_user_id(request).strip()
        replay_project_name = ""
        session = getattr(ws, "session", None)
        project_name_for_principal = getattr(session, "project_name_for_principal", None)
        if callable(project_name_for_principal):
            try:
                resolved_project_name = await asyncio.to_thread(
                    project_name_for_principal,
                    replay_principal_id,
                )
                if isinstance(resolved_project_name, str):
                    replay_project_name = resolved_project_name
            except Exception:
                # Project metadata is optional presentation context. Fail
                # closed to no badge without dropping the SSE bootstrap.
                log.debug(
                    "ws.events.project_name_failed ws=%s",
                    ws_id[:8],
                    exc_info=True,
                )
        request.state._session_replay_project_name = replay_project_name
        replay_status: str
        replay_events: list[dict[str, Any]] = []
        lost_count = 0
        earliest_available_id = 0
        in_progress_snap: dict[str, Any]
        snap_seq: int = 0
        history_token = (
            request.query_params.get("history_token") if not native_cursor_numeric else None
        )
        supports_user_turn_projection = request.query_params.get("user_turn") == "1"
        supports_tool_turn_projection = request.query_params.get("tool_turn") == "1"
        tokenless_fresh_bootstrap = not history_token and last_event_id is None
        handoff_mismatch = False
        if history_token:
            # The ChatSession owns the history-revision lock. Validation and
            # listener registration happen in one critical section, closing
            # the REST-response -> SSE-open window without coupling this
            # shared route to the journal implementation.
            session = getattr(ws, "session", None)
            register_handoff = getattr(session, "register_listener_for_history_handoff", None)
            registration = (
                register_handoff(history_token, last_event_id=last_event_id)
                if callable(register_handoff)
                else None
            )
            if registration is None:
                handoff_mismatch = True
                replay_status = "history_mismatch"
                client_queue = None
                in_progress_snap = {"content": "", "reasoning": "", "seq": 0}
            else:
                (
                    client_queue,
                    replay_events,
                    replay_status,
                    lost_count,
                    earliest_available_id,
                    snapshot,
                ) = registration
                if replay_status in {"fresh", "truncated"}:
                    in_progress_snap = snapshot
                    snap_seq = snapshot["seq"]
                else:
                    in_progress_snap = {"content": "", "reasoning": "", "seq": 0}
        elif last_event_id is None:
            replay_status = "fresh"
            client_queue, in_progress_snap = ui_base.register_listener_with_in_progress_snapshot()
            snap_seq = in_progress_snap["seq"]
        else:
            (
                client_queue,
                replay_events,
                replay_status,
                lost_count,
                earliest_available_id,
                snapshot,
            ) = ui_base.register_listener_with_replay(last_event_id)
            if replay_status == "truncated":
                # Truncated → emit ``replay_truncated`` envelope, then
                # the snapshot is the recovery floor.  ``snap_seq``
                # MUST come from the snapshot capture (not 0), because
                # writers can race between
                # ``register_listener_with_replay`` returning and our
                # first live-drain read: any token event landing in
                # the listener queue between registration and the
                # captured ``_event_id`` is ALSO covered by the
                # snapshot's content/reasoning text, and would
                # double-render without the ``_seq <= snap_seq`` dedup
                # filter on the live path.  The helper captured both
                # under the same nested-lock acquire, so this
                # ``snap_seq`` is exactly the high-water mark
                # corresponding to the snapshot text.
                in_progress_snap = snapshot
                snap_seq = snapshot["seq"]
            else:
                # ``replay_ok``: the buffered events ARE the partial
                # token stream (no separate snapshot needed); the
                # synthetic snapshot/state_change/history emission is
                # skipped by the events handler.  No live-dedup
                # filtering required because the buffered events
                # themselves are the cutoff — anything past the last
                # replayed event id is genuinely new live traffic
                # that lands in the listener queue after the buffer
                # snapshot was taken (atomic-against-writers under
                # the registration's nested locks).
                in_progress_snap = {"content": "", "reasoning": "", "seq": 0}

        # Per-kind executor for the blocking ``client_queue.get``
        # wait. Interactive returns its dedicated 200-thread
        # ``sse_executor`` so SSE polling stays isolated from every
        # other ``asyncio.to_thread`` caller in the process; coord
        # returns ``None`` and the lifted body falls back to the
        # default executor (capped at ``min(32, cpu+4)``). Pre-lift
        # interactive used the dedicated pool too — the lookup
        # restores that isolation under the lifted contract.
        live_executor = (
            cfg.sse_executor_lookup(request) if cfg.sse_executor_lookup is not None else None
        )
        # Capture the replay callback in a local so the inner
        # generator's closure doesn't have to re-read the cfg field.
        replay_cb = cfg.events_replay

        async def event_generator() -> Any:
            import random

            _metrics.record_sse_connect()
            loop = asyncio.get_running_loop()

            def _format_event(event: dict[str, Any]) -> dict[str, str]:
                """Project one buffered event for this listener.

                Shallow-copies the dict before any mutation because
                ``_enqueue`` puts ONE reference into every listener
                queue (no per-listener copy) and stores the SAME
                reference in the per-ws ring buffer.  Without a
                shallow copy here, listener A's pop of ``_event_id``
                would silently strip the field from listener B's view
                AND from the buffer's view, breaking the replay
                guarantee for a later-arriving subscriber.
                """
                ev_copy = dict(event)
                eid = ev_copy.pop("_event_id", None)
                # Strip ``_seq`` here too — it's internal plumbing for
                # the snapshot dedup; clients never need to see it on
                # the wire.  The fresh-path live drain filters on
                # ``_seq`` BEFORE calling this helper.
                ev_copy.pop("_seq", None)
                canonical_user_turn = ev_copy.get("type") == "user_turn"
                canonical_tool_turn = (
                    ev_copy.get("type") == "tool_result" and ev_copy.get("accepted") is True
                )
                downgraded_user_turn = canonical_user_turn and not supports_user_turn_projection
                downgraded_tool_turn = canonical_tool_turn and not supports_tool_turn_projection
                if downgraded_user_turn or downgraded_tool_turn:
                    # A pre-projection client cannot render this accepted row.
                    # Give it the strong-repair event it already understands,
                    # anchored at the cursor immediately BEFORE the row. If
                    # /history repair fails, its reconnect therefore replays
                    # this canonical event and receives the repair signal
                    # again instead of skipping the unrepresented row.
                    ev_copy = {
                        "type": "replay_truncated",
                        "ws_id": ws_id,
                        "reason": (
                            "user_turn_projection_unsupported"
                            if downgraded_user_turn
                            else "tool_turn_projection_unsupported"
                        ),
                    }
                elif (canonical_user_turn or canonical_tool_turn) and isinstance(eid, int):
                    # Typed consumers need the canonical row identity in the
                    # decoded payload as well as EventSource's transport-only
                    # ``lastEventId``. SDK parsers do not otherwise expose the
                    # SSE id field, and both browser reducers use this value
                    # for exact render deduplication.
                    ev_copy["_event_id"] = eid
                out: dict[str, str] = {"data": json.dumps(ev_copy)}
                if (downgraded_user_turn or downgraded_tool_turn) and isinstance(eid, int):
                    out["id"] = str(max(0, eid - 1))
                elif eid is not None:
                    out["id"] = str(eid)
                return out

            def _current_state_event() -> dict[str, Any] | None:
                """Build the idempotent current-state bootstrap frame."""
                try:
                    cur_state = getattr(ws.state, "value", None)
                    if not isinstance(cur_state, str) or not cur_state:
                        return None
                    state_evt: dict[str, Any] = {
                        "type": "state_change",
                        "state": cur_state,
                        "ws_id": ws_id,
                    }
                    sess = getattr(ws, "session", None)
                    acting = (
                        getattr(sess, "_acting_user_id", "") or getattr(sess, "_user_id", "")
                        if sess is not None
                        else ""
                    )
                    if acting:
                        state_evt["acting_user_id"] = acting
                    return state_evt
                except Exception:
                    log.debug(
                        "ws.events.state_change_replay_failed ws=%s",
                        ws_id[:8],
                        exc_info=True,
                    )
                    return None

            try:
                # Per-stream reconnect interval jitter.  Without this,
                # all panes on a workstream disconnect together and
                # reconnect in lockstep at the same backoff intervals
                # (EventSource's default ~3 s with no jitter, or
                # whatever ``retry:`` value the server last sent).
                # 2.5 – 4.5 s spread keeps the average reconnect rate
                # below today's ping cadence while staggering peaks.
                yield {"retry": random.randint(2500, 4500)}

                if handoff_mismatch:
                    # A committed conversation row crossed the REST history
                    # response -> listener-registration boundary. Numeric ring
                    # replay is not a substitute for that row (tool-only turns
                    # need not be reconstructable from the ring), so instruct
                    # the client to repeat /history and terminate this source.
                    yield {
                        "data": json.dumps(
                            {
                                "type": "history_resync",
                                "ws_id": ws_id,
                                "reason": "handoff_mismatch",
                            }
                        )
                    }
                    return

                # Every non-mismatch path registered a real listener above.
                # Assign a narrowed local for both the live drain and cleanup.
                stream_queue = client_queue
                if stream_queue is None:
                    return

                if replay_status == "replay_ok":
                    # Buffered events already cover everything since
                    # the client's ``Last-Event-ID`` — skip the
                    # synthetic replay (history / state_change /
                    # in_progress_snapshot) which would otherwise
                    # double-render content the buffer already
                    # contains.  Yield buffered events in order with
                    # their ``_event_id`` as SSE ``id:`` so a
                    # disconnect mid-replay resumes from the latest
                    # buffered id, not the original ``last_event_id``.
                    # Reconnect deltas still need the idempotent connection /
                    # status / current-state bootstrap. Do not invoke the full
                    # replay callback here: its pending-control cards can also
                    # exist in ``replay_events`` and appending both duplicates
                    # operator controls.  Called directly — both kinds wired
                    # byte-equivalent trivial wrappers, so the preamble
                    # contract lives in session_replay_preamble alone (it
                    # no-ops on a detached session internally).
                    try:
                        for ev in session_replay_preamble(
                            ws.session,
                            ui,
                            project_name=replay_project_name,
                        ):
                            yield {"data": json.dumps(ev)}
                    except Exception:
                        log.debug(
                            "ws.events.preamble_replay_failed ws=%s",
                            ws_id[:8],
                            exc_info=True,
                        )
                    state_evt = _current_state_event()
                    if state_evt is not None:
                        yield {"data": json.dumps(state_evt)}
                    for ev in replay_events:
                        yield _format_event(ev)
                else:
                    # ``fresh`` or ``truncated`` — both run the
                    # synthetic replay (kind-specific replay_cb +
                    # state_change + in_progress_snapshot).  On
                    # ``truncated`` we emit the explicit envelope
                    # first so the client knows the buffer couldn't
                    # cover the gap and treats the snapshot below as
                    # the recovery floor.
                    if replay_status == "fresh" and tokenless_fresh_bootstrap:
                        # Rolling-upgrade floor for a pre-handoff browser. An
                        # old tab loads REST history without a token; if a row
                        # lands before this registration, synthetic replay
                        # cannot prove that row was in its DOM. The deployed
                        # reducer understands clear_ui and refetches history
                        # in-place while this atomically-registered listener
                        # remains open. Do not use replay_truncated here: an
                        # old reducer closes and reconnects after that frame,
                        # but quiescent /history has no numeric cursor, so it
                        # would return tokenless and repeat this bootstrap
                        # forever. Current clients always present a handoff
                        # token on first connect.
                        yield {
                            "data": json.dumps(
                                {
                                    "type": "clear_ui",
                                    "ws_id": ws_id,
                                    "reason": "tokenless_history_bootstrap",
                                }
                            )
                        }

                    if replay_status == "truncated":
                        # Node-side visibility for every replay-window miss (evicted ring AND
                        # the empty-ring rehydrate case) — pairs with the client sync core's
                        # ``health.truncatedGaps`` counter (``sync.inspect()``) so a field
                        # report of missing turns can be matched to server evidence.
                        # ``lost_count`` is a lower bound on the evicted path, exact on the
                        # empty-ring path.
                        log.info(
                            "ws.events.replay_truncated ws=%s lost>=%d earliest=%d",
                            ws_id[:8],
                            lost_count,
                            earliest_available_id,
                        )
                        yield {
                            "data": json.dumps(
                                {
                                    "type": "replay_truncated",
                                    "ws_id": ws_id,
                                    "lost_count": lost_count,
                                    "earliest_available_id": earliest_available_id,
                                }
                            )
                        }

                    # Replay phase — stream the kind-specific initial payload
                    # one event at a time so the client sees
                    # the first byte immediately.  Pre-building into
                    # a list would block time-to-first-byte until the
                    # entire replay materialized AND let the listener
                    # queue accumulate (potentially over its 500-slot
                    # cap on a chatty mid-generation workstream)
                    # while replay was being built.  Synthetic
                    # events carry no ``_event_id`` — they intentionally
                    # don't advance the client's ``lastEventId``, so
                    # a mid-replay disconnect reconnects with the
                    # last BUFFERED id (or none on truly-fresh
                    # connect), which is what the server can replay.
                    if replay_cb is not None:
                        try:
                            for ev in replay_cb(ws, ui, request):
                                yield {"data": json.dumps(ev)}
                        except Exception:
                            # Replay is observational — never let a
                            # snapshot bug block the live stream.
                            log.debug(
                                "ws.events.replay_failed ws=%s",
                                ws_id[:8],
                                exc_info=True,
                            )
                    # Refresh-resume tail: emit the current
                    # workstream state and the in-progress snapshot.
                    # Both are best-effort — a ws.state read failure
                    # or empty buffers just yields nothing extra.
                    state_evt = _current_state_event()
                    if state_evt is not None:
                        yield {"data": json.dumps(state_evt)}
                    if in_progress_snap["content"] or in_progress_snap["reasoning"]:
                        yield {
                            "data": json.dumps(
                                {
                                    "type": "in_progress_snapshot",
                                    "content": in_progress_snap["content"],
                                    "reasoning": in_progress_snap["reasoning"],
                                    "ws_id": ws_id,
                                }
                            )
                        }
                    # Running task-agent context is transient UI state, not
                    # conversation history. Fresh/truncated subscribers receive
                    # the latest reading for each active parent through the same
                    # idempotent reducer as live ``agent_context`` events.
                    for agent_context in in_progress_snap.get("agent_contexts", []):
                        yield {
                            "data": json.dumps(
                                {
                                    **agent_context,
                                    "ws_id": ws_id,
                                }
                            )
                        }
                    # A task compaction is transient parent-card state, just
                    # like its context meter. Re-emit the latest lifecycle edge
                    # so a refresh during a long recursive summary recreates
                    # the nested progress card without inventing history.
                    for agent_compaction in in_progress_snap.get("agent_compactions", []):
                        yield {
                            "data": json.dumps(
                                {
                                    **agent_compaction,
                                    "ws_id": ws_id,
                                }
                            )
                        }
                    # The text above can be larger than the inflight cap, and a
                    # connection can stay open for hours; nothing below reads the
                    # snapshot, so release it.
                    in_progress_snap.clear()
                    # Surface the persisted ``last_error`` so a fresh
                    # connect to a workstream sitting in the error state
                    # shows WHY it failed (the ``error`` text bubble), not
                    # just the bare error state + retry affordance.
                    # ``on_error`` is never persisted as a message, so
                    # ``/history`` can't rebuild it — the ``last_error``
                    # config row (set by ``_record_fatal_error``, cleared
                    # on recovery) is the only durable source.  Gated on
                    # the error state so a healthy ws skips the storage
                    # read, and confined to this fresh/truncated path —
                    # the ``replay_ok`` branch's ring buffer already
                    # carries the original ``error`` event.
                    try:
                        if getattr(ws.state, "value", None) == "error":
                            from turnstone.core.memory import load_last_error

                            last_err = await asyncio.to_thread(load_last_error, ws_id)
                            if last_err:
                                # Carry the SSE ``id:`` (registration-time
                                # buffer position) so the client's
                                # ``lastEventId`` advances past this surface.
                                # Unlike the idempotent ``state_change`` /
                                # ``in_progress_snapshot`` above, the client
                                # APPENDS this ``error`` bubble (non-idempotent),
                                # and a terminal-errored idle ws emits no live
                                # event to set a cursor — so without an ``id:``
                                # a native EventSource reconnect would send no
                                # ``Last-Event-ID``, re-run this fresh path, and
                                # append a DUPLICATE bubble on every reconnect
                                # cycle.  With it, the reconnect resumes via
                                # ``replay_ok`` (nothing buffered past
                                # ``snap_seq`` on an idle ws) and skips this
                                # surface.
                                yield {
                                    "id": str(snap_seq),
                                    "data": json.dumps(
                                        {
                                            "type": "error",
                                            "message": last_err,
                                            "ws_id": ws_id,
                                        }
                                    ),
                                }
                    except Exception:
                        log.debug(
                            "ws.events.last_error_replay_failed ws=%s",
                            ws_id[:8],
                            exc_info=True,
                        )
                # Live phase — drain the per-UI listener queue
                # until either the workstream closes or the client
                # disconnects. 5s poll matches pre-lift interactive
                # (the ``is_disconnected`` probe between polls covers
                # cancel-detection latency the timeout would
                # otherwise gate; shortening to 1s 5x'd the wakeup
                # rate without any client-observable benefit).
                #
                # ``_seq`` filter: token events are tagged with the
                # per-ws event counter at enqueue time.  On the
                # ``fresh`` and ``truncated`` paths, events whose seq
                # is already covered by the snapshot we just yielded
                # get dropped to avoid double-rendering.  On the
                # ``replay_ok`` path ``snap_seq`` is 0 so no live
                # event is filtered — the replayed buffer slice has
                # already established the cutoff.
                while True:
                    if await request.is_disconnected():
                        return
                    if getattr(stream_queue, "poisoned", False):
                        # The queue overflowed: it latched ``poisoned``
                        # at the FIRST rejected put, freezing its
                        # contents as a contiguous prefix (see
                        # ``_ListenerQueue``).
                        if getattr(stream_queue, "closing", False):
                            # ws teardown raced the overflow: the queue is
                            # poisoned AND its ws is closing.  Unwind as a
                            # CLEAN close — no ``stream_overflow`` frame,
                            # which would otherwise pollute the client's
                            # drop-vs-wedge instrumentation and trip its
                            # reconnect limiter on a ws that is simply gone
                            # (the poisoned queue can't accept the in-band
                            # ``ws_closed`` sentinel, so ``closing`` is the
                            # only close signal it will ever see).  Recovery
                            # of the frozen tail is the ``/history`` reload,
                            # not a reconnect — the ws is gone.
                            return
                        # Genuine slow-consumer overflow (ws still live).
                        # Close now — the queued backlog is discarded,
                        # because the ring buffer replays everything past
                        # the client's ``Last-Event-ID`` on the native
                        # EventSource reconnect.  Delivering the backlog
                        # first would only stall recovery behind the very
                        # consumer that couldn't keep up.  The farewell
                        # frame is id-less so ``lastEventId`` stays below
                        # the gap; the client counts these closes for its
                        # reconnect rate-limiter and the drop-vs-render-
                        # wedge field instrumentation.
                        log.info(
                            "ws.events.overflow_close ws=%s",
                            ws_id[:8],
                        )
                        yield {"data": json.dumps({"type": "stream_overflow", "ws_id": ws_id})}
                        return
                    # NOT poisoned: a ``closing`` ws is handled by the
                    # in-band ``ws_closed`` sentinel below, AFTER the FIFO
                    # drain delivers every queued event.  Returning here on
                    # ``closing`` (as an earlier revision did) would drop a
                    # healthy-but-slightly-behind client's queued tail (the
                    # turn's final content batch + ``stream_end``) at
                    # teardown — a permanent truncation, since a close has
                    # no reconnect+replay to repaint it.
                    try:
                        event = await loop.run_in_executor(
                            live_executor,
                            functools.partial(stream_queue.get, timeout=5),
                        )
                    except queue.Empty:
                        continue  # ping keeps the connection alive
                    if event.get("type") == "ws_closed":
                        return
                    seq = event.get("_seq")
                    if seq is not None and seq <= snap_seq:
                        continue
                    yield _format_event(event)
            finally:
                _metrics.record_sse_disconnect()
                if client_queue is not None:
                    unregister(client_queue)

        return EventSourceResponse(event_generator(), ping=5)

    return events


def make_create_handler(
    cfg: SessionEndpointConfig,
    *,
    audit_emit: CreateAuditEmitter | None = None,
    accepted_permissions: tuple[str, ...] = (),
) -> Handler:
    """Lifted body for ``POST {prefix}/new`` — workstream creation.

    Both kinds share the create sequence (parse body → resolve uid
    → kind-specific validate → resolve skill → check attachments →
    ``mgr.create`` (with ``defer_emit_created=True``) → stage attachments
    → optional pre-commit gate → ``mgr.discard`` on failure /
    ``mgr.commit_create`` on success → audit → kind-specific post-install
    → respond). Per-kind divergence captured by the cfg + ``audit_emit``:

    - ``cfg.create_supports_attachments`` — when ``True``, the body
      may arrive as ``multipart/form-data`` with a ``meta`` JSON
      field + ``file`` parts; each file is classified before the create
      and staged after it, and an exception while staging rolls the
      workstream back. Both kinds take files this way, for parity.
    - ``cfg.create_supports_user_id_override`` — when ``True``, a
      ``user_id`` body field overrides the auth-derived uid if the
      auth token is from a trusted service. Interactive ``True`` so
      console-proxied creates carry the real end-user identity;
      coord ``False``.
    - ``cfg.create_validate_request`` — kind-specific pre-create
      gates (interactive: ws_id format, kind, parent_ws_id ownership,
      attachments+resume_ws combo; coord: 401-on-empty-uid).
    - ``cfg.create_build_kwargs`` — kind-specific kwargs for
      ``mgr.create``. Required when the kind mounts a create handler.
    - ``cfg.create_pre_commit`` — kind-specific atomic gate after attachment
      staging and before any audit/lifecycle publication (interactive's
      transactional fork; coord has none).
    - ``cfg.create_post_install`` — kind-specific tail end (e.g.
      interactive's UI bookkeeping + skill_config + initial-message worker
      thread; coord's initial_message via coord_adapter.send).
    - ``audit_emit`` — ``workstream.created`` on interactive,
      ``coordinator.create`` on coord.

    Ordering invariants (load-bearing — easy to break in a refactor):

    1. ``mgr.create(defer_emit_created=True)`` runs before any
       post-create work, so the slot + storage row + session exist
       before that work touches them.
    2. Attachments are classified BEFORE ``mgr.create``, so a refused file
       reserves no slot and produces zero lifecycle events. Staging the
       classified files after the create can fail only by an exception,
       which the rollback (``mgr.discard`` + ``delete_workstream``) covers.
    3. ``cfg.create_pre_commit`` runs after staging but BEFORE commit,
       audit, and publication. A refusal discards the destination while its
       deferred lifecycle is still invisible.
    4. ``mgr.commit_create(ws)`` runs BEFORE ``audit_emit`` and
       ``post_install`` so any state-change events ``post_install``
       triggers (e.g. a worker dispatched on ``initial_message``)
       reach the cluster collector for an already-known ws_id.
       Reordering this commit after the worker dispatch puts
       ``emit_state`` on the wire ahead of ``emit_created``.

    Behavior changes vs the pre-lift handlers (documented in
    CHANGELOG, mostly coord-up-to-interactive parity gains):

    - **Coord gains create-time attachments.** Pre-lift
      ``coordinator_create`` accepted JSON only and ignored uploads;
      the lifted body parses multipart bodies on coord and saves
      attachments through the kind-agnostic storage layer (§ Post-P3
      reckoning item #1). When the same request supplies an
      ``initial_message``, the uploads are resolved from the buffer onto
      the dispatched first turn via ``CoordinatorAdapter.send`` (which
      gained ``attachments`` + ``send_id`` kwargs in the same
      release).
    - **No phantom create→close pair on coord rollback.** The lifted
      body now passes ``defer_emit_created=True`` to ``mgr.create``
      and explicitly fires ``mgr.commit_create(ws)`` only after
      attachment validation passes. On failure ``mgr.discard(ws.id)``
      releases the slot WITHOUT firing ``emit_closed`` (because the
      create was never advertised). Pre-fix, coord's ``mgr.create``
      fired ``emit_created`` synchronously and a rollback then
      called ``mgr.close``, surfacing a quick create→close pair on
      the cluster events stream that consumers had to reconcile via
      the collector's diff path. Post-fix, a rejected upload
      produces zero events. Interactive's ``emit_created`` is a
      documented no-op stub so the deferral is observably a no-op
      there; the ``ws_created`` broadcast on the global SSE queue
      continues to fire from the kind's post_install callback.
    - **Coord gains the disabled-skill rejection.** Pre-lift
      ``coordinator_create`` silently allowed disabled skills to
      flow through to ``mgr.create``; the lifted body returns 400
      ("Skill not found or disabled") matching interactive's
      behaviour. Disabled skills are inert by definition; the gate
      makes that explicit.
    - **Both kinds converge on 200 OK.** Pre-lift interactive
      returned 200 (default); coord returned 201. SDK consumers
      that were branching on ``response.status == 201`` on coord
      should switch to ``response.ok``. 200 was picked over 201 for
      response-shape parity with the rest of the v1 surface (every
      other shared verb returns 200), at the cost of leaving REST-
      strictly-correct semantics on the table — a one-time release
      note rather than ongoing client churn.
    - **A full manager answers 429.** ``SessionCapacityError`` is the only
      capacity refusal, and 429 (rate-limit / try-later) is its shape; an
      uncapped manager never raises it. Any other ``RuntimeError`` takes the
      correlation_id'd 500 below.
    - **Both kinds converge on the factory-misconfig 503
      semantic.** Pre-lift interactive let ``ValueError`` (raised by
      the session factory on a misconfigured model alias) propagate
      as 500; coord already translated to 503. The lifted body uses
      503 with the factory's remediation text on both kinds —
      operators get the actionable message instead of a generic
      stack-traced 500.
    - **Both kinds get a correlation_id'd 500 on unexpected
      ``mgr.create`` failure.** Pre-lift interactive let unexpected
      exceptions propagate as 500 with a stack-traced response
      (potential information leak); coord already returned a
      correlation_id'd 500 with the message redacted. The lifted
      body adopts coord's safer pattern on both kinds.
    - **Audit-emit failures no longer 500.** Pre-lift interactive
      audit failures surfaced as HTTP 500 (no try/except); coord
      swallowed via try/except + log.debug. The lifted body wraps
      ``audit_emit`` in try/except + ``warning`` log, returning the
      successful 200 to the caller. Mirrors the close / cancel /
      open lift contracts.
    - **Always-include response shape.** The lifted body always
      returns ``{ws_id, name, resumed, message_count, attachment_ids}``,
      with the parity fields defaulting to ``False`` / ``0`` / ``[]``
      on kinds whose create hooks don't populate them. SDK
      consumers don't branch on kind.

    Args:
        cfg: per-kind policy bundle.
        audit_emit: kind's audit emitter for the create event.
            ``None`` skips the audit entirely.
    """
    # Lazy-imported at factory call time (mirrors the events lift) so
    # ``session_routes.py``'s top-level import graph stays tight.

    async def create(request: Request) -> Response:
        import asyncio
        import contextlib
        import secrets

        from turnstone.core.attachments import (
            CREATE_ATTACHMENTS_TOTAL_CAP,
            LARGEST_KIND_SIZE_CAP,
            any_upload_needs_flattening,
            classify_uploaded_files,
            stage_classified_files,
        )
        from turnstone.core.auth import require_any_permission
        from turnstone.core.web_helpers import (
            read_json_or_400,
            read_multipart_create_or_400,
        )

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        elif accepted_permissions:
            err = require_any_permission(request, accepted_permissions)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)

        # --- Body parsing -------------------------------------------------
        # Multipart only when the cfg lights up attachments AND the
        # caller actually sent a multipart body. Plain JSON stays the
        # default content type for both kinds.
        content_type = (request.headers.get("content-type") or "").lower()
        uploaded_files: list[tuple[str, str, bytes]] = []
        classified: list[tuple[str, str, str, bytes]] = []
        body: dict[str, Any]
        if cfg.create_supports_attachments and content_type.startswith("multipart/form-data"):
            # Multipart cap: up to 10 files, none over the largest kind cap and all of them
            # within the create total, plus slack for JSON meta + multipart framing. Each file's
            # own kind cap is enforced by :func:`classify_uploaded_files` before the create.
            parsed = await read_multipart_create_or_400(
                request,
                max_files=10,
                max_per_file_bytes=LARGEST_KIND_SIZE_CAP,
                max_total_bytes=CREATE_ATTACHMENTS_TOTAL_CAP,
            )
            if isinstance(parsed, JSONResponse):
                return parsed
            body, uploaded_files = parsed
        else:
            json_body = await read_json_or_400(request)
            if isinstance(json_body, JSONResponse):
                return json_body
            body = json_body

        # --- User id resolution ------------------------------------------
        # Auth middleware populates ``request.state.auth_result`` for
        # every authed request; we just read the user_id off it.
        auth = getattr(getattr(request, "state", None), "auth_result", None)
        uid: str = getattr(auth, "user_id", "") or ""
        if cfg.create_supports_user_id_override:
            # Trusted services (currently just ``console``) may forward
            # the real end-user's id in the body so console-proxied
            # creates carry the right owner. Token sources on end-user
            # tokens (including console-proxy tokens that carry the
            # real user's identity at the auth layer) are NOT trusted;
            # only service identities. Requiring the unassignable
            # ``service`` scope as well as ``src=console`` keeps a
            # forged/unscoped source label from opening the override.
            body_uid = body.get("user_id")
            if (
                isinstance(body_uid, str)
                and body_uid
                and auth is not None
                and getattr(auth, "token_source", "") in {"console"}
                and "service" in getattr(auth, "scopes", frozenset())
            ):
                uid = body_uid

        # --- Per-kind pre-create validation ------------------------------
        # Interactive validates ws_id format, kind, parent ownership,
        # attachments+resume_ws combo. Coord 401s on empty uid.
        if cfg.create_validate_request is not None:
            err_validate = await cfg.create_validate_request(request, body, uid, uploaded_files)
            if err_validate is not None:
                return err_validate

        # --- require_project gate ----------------------------------------
        # Gated by the declarative cfg.create_gate_require_project capability
        # (True on both the interactive and coordinator create mounts) rather
        # than a hardcoded kind literal, matching the create_supports_* idiom.
        # Sessions a coordinator SPAWNS remain exempt — that's the
        # token_source == "coordinator" branch inside
        # require_project_denies_create, not a mount property. On the
        # interactive mount, by this point the validator has applied any
        # parent-/resume-inherited project_id into body AND (for a fork)
        # discarded any explicit pick in favor of the source's project. A
        # missing or invisible source was already rejected with the generic
        # 404; this gate's uniform 400 covers accessible projectless/dangling
        # sources. (Coordinator has no fork/resume — its validator only checks
        # attachability of an explicit pick.)
        if cfg.create_gate_require_project:
            from turnstone.core.auth import (
                REQUIRE_PROJECT_CODE,
                REQUIRE_PROJECT_ERROR,
                require_project_denies_create,
            )

            _config_store = getattr(request.app.state, "config_store", None)
            if require_project_denies_create(_config_store, auth, body.get("project_id")):
                return JSONResponse(
                    {"error": REQUIRE_PROJECT_ERROR, "code": REQUIRE_PROJECT_CODE},
                    status_code=400,
                )

        # --- Skill resolution --------------------------------------------
        # Both kinds resolve a body ``skill`` field through
        # ``get_skill_by_name`` to the skill_data dict + the next
        # applied_skill_version. Interactive previously skipped this
        # entirely on resume_ws (the resumed session restores its own
        # skill from config); the resume gate is captured by the
        # interactive validator above (it returns 400 on the
        # attachments+resume combo, but standalone resume_ws + skill
        # is still allowed). To preserve that exact pre-lift skip on
        # interactive, the validator may stash a sentinel — but
        # simplest: re-read resume_ws_id here and skip skill lookup
        # when it is non-empty. Only a mount with
        # ``create_supports_resume`` reads it; any other ignores the
        # field (coord has no fork).
        # Strip whitespace on the skill name so a caller passing
        # ``"skill": "  "`` is treated identically to ``"skill": ""``
        # (skip skill resolution). Pre-lift coord explicitly stripped
        # via ``(body.get("skill") or "").strip() or None``; pre-lift
        # interactive didn't strip but never received whitespace-only
        # skill names from the web UI. Convergence on the safer
        # behaviour avoids a misleading 400 for an inert payload.
        body_skill_raw = body.get("skill") or ""
        body_skill = body_skill_raw.strip() if isinstance(body_skill_raw, str) else ""
        # A mount that doesn't fork never reads a fork source: its validator
        # checks no visibility, so the source's persona and model would
        # leak into the new workstream (#1359).
        resume_ws_id_raw = (body.get("resume_ws") or "") if cfg.create_supports_resume else ""
        skill_data: dict[str, Any] | None = None
        applied_skill_version = 0

        # --- mgr.create (with skill resolution) -------------------------
        # Skill lookup + version count + ``mgr.create`` all live inside
        # one try/except so any storage failure during skill resolution
        # gets the same correlation_id'd 500 as a ``mgr.create``
        # exception. Pre-lift interactive let storage exceptions
        # propagate to a stack-traced 500; the lifted body keeps the
        # 500 status but redacts the message (operator gets the
        # correlation id; logs carry the full ``exc_info``). The
        # ``SessionCapacityError`` and ``ValueError`` (factory
        # misconfig) branches stay specific to ``mgr.create``: the
        # skill-lookup path doesn't raise either of those.
        if cfg.create_build_kwargs is None:
            # The cfg required a build_kwargs callback for any kind
            # mounting a create handler. Surface the misconfig as 500
            # with a clear log line so the operator sees it instead of
            # a confusing AttributeError.
            log.error("ws.create.misconfigured_no_build_kwargs")
            return JSONResponse(
                {"error": "create handler misconfigured"},
                status_code=500,
            )

        async def _finish_before_unwind(awaitable: Awaitable[Any]) -> Any:
            """Shield admitted work, then preserve the caller's cancellation.

            ``asyncio.to_thread`` keeps running after the awaiting request is
            cancelled. Waiting for the admitted task prevents rollback from
            racing a late storage commit. Repeated cancellation is absorbed
            only until the task reaches a terminal state; the original
            exception is then re-raised by the surrounding ``except``.
            """
            task = asyncio.ensure_future(awaitable)
            try:
                return await asyncio.shield(task)
            except BaseException:
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                if task.done() and not task.cancelled():
                    with contextlib.suppress(BaseException):
                        task.exception()
                raise

        async def _settle_admitted(awaitable: Awaitable[Any]) -> Any:
            """Wait through caller cancellation and return the task outcome."""
            task = asyncio.ensure_future(awaitable)
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            return task.result()

        def _discard_and_delete(candidate: Workstream) -> None:
            """Rollback one exact hidden incarnation as a single operation."""
            from turnstone.core.attachment_buffer import get_attachment_buffer
            from turnstone.core.memory import (
                delete_workstream,
                delete_workstream_if_fork_reserved,
            )

            def _drop_staged_uploads() -> None:
                buffer = get_attachment_buffer()
                for staged in buffer.list_for(ws_id=candidate.id, user_id=uid):
                    buffer.discard(
                        staged.attachment_id,
                        ws_id=candidate.id,
                        user_id=uid,
                    )

            def _delete_reserved_row() -> None:
                if candidate._fork_reservation_token:
                    delete_workstream_if_fork_reserved(
                        candidate.id,
                        candidate._fork_reservation_token,
                    )
                else:
                    # Compatibility for a custom manager that predates
                    # deferred reservation tokens.
                    delete_workstream(candidate.id)

            removed = mgr.discard(
                candidate.id,
                expected=candidate,
                before_release=_drop_staged_uploads,
                after_release=_delete_reserved_row,
            )
            if not removed:
                return

        fork_model = ""
        try:
            if body_skill and not (isinstance(resume_ws_id_raw, str) and resume_ws_id_raw):
                from turnstone.core.storage._registry import get_storage as _get_storage

                # Call ``storage.get_prompt_template_by_name`` directly
                # rather than going through
                # ``turnstone.core.memory.get_skill_by_name`` — that
                # helper swallows all storage exceptions into ``None``,
                # which would mask a real outage as the 400 "Skill not
                # found or disabled" branch below. Calling storage
                # directly lets exceptions propagate to the lifted
                # body's correlation_id'd 500 path so operators chasing
                # a "Skill not found" report can distinguish real
                # misses from registry outages.
                _st = _get_storage()
                if _st is None:
                    return JSONResponse({"error": "storage unavailable"}, status_code=503)
                skill_data = await asyncio.to_thread(_st.get_prompt_template_by_name, body_skill)
                if not skill_data or not skill_data.get("enabled", False):
                    return JSONResponse(
                        {"error": f"Skill not found or disabled: {body_skill}"},
                        status_code=400,
                    )
                tid = skill_data.get("template_id")
                if tid:
                    # ``count_skill_versions`` is best-effort: if the
                    # version count call fails (transient storage
                    # blip), default to 1 rather than aborting the
                    # whole create. Persisted skill_version=1 is the
                    # right semantic for the first applied instance
                    # even if the count was unobtainable.
                    try:
                        applied_skill_version = (
                            await asyncio.to_thread(_st.count_skill_versions, str(tid)) + 1
                        )
                    except Exception:
                        log.debug(
                            "ws.create.skill_version_failed skill=%s",
                            body_skill,
                            exc_info=True,
                        )
                        applied_skill_version = 1
            skill_id_resolved = (
                str(skill_data["template_id"])
                if skill_data and skill_data.get("template_id")
                else ""
            )

            # --- Persona resolution (resolve ONCE, stamp forever) --------
            # Same gate shape as the skill lookup above: an explicit name
            # must exist, be enabled, and support this kind (400
            # otherwise); an empty name resolves to the kind's default
            # persona.  A pre-seed database (no default persona) creates
            # unstamped — legacy behavior, byte-identical to the
            # engineer/orchestrator defaults.  Resume skips resolution:
            # the resumed session restores its own stamp from config.
            body_persona_raw = body.get("persona") or ""
            # [:64] matches the console proxy's cap: real slugs fit, and an
            # oversized value must not reach the storage lookup or reflect
            # into the 400 error text.
            body_persona = (body_persona_raw.strip() if isinstance(body_persona_raw, str) else "")[
                :64
            ]
            persona_snapshot = None
            if isinstance(resume_ws_id_raw, str) and resume_ws_id_raw:
                # Fork-resume adopts the SOURCE workstream's stamp, resolved
                # pre-construction so all four levers (including the
                # construction-time MCP gate) apply to the fork.  The four
                # levers a fork runs under must be the ones its conversation
                # was authored under — never a fresh default.  A corrupt
                # stamp is a loud 400, mirroring the rehydrate contract; an
                # unstamped (legacy) source forks unstamped.
                from turnstone.core.personas import snapshot_from_config
                from turnstone.core.storage._registry import get_storage as _get_storage

                _st = _get_storage()
                # ``create_validate_request`` already canonicalized this value
                # after the source ACL check. Do not feed that canonical id
                # back through alias-first resolution: another row may legally
                # use the 32-char id as its alias and would lend this fork the
                # wrong construction-time persona.
                resume_target = resume_ws_id_raw
                if _st is not None:
                    try:
                        source_cfg = (
                            await asyncio.to_thread(_st.load_workstream_config, resume_target) or {}
                        )
                        persona_snapshot = snapshot_from_config(source_cfg)
                    except ValueError as exc:
                        return JSONResponse(
                            {"error": f"cannot fork {resume_ws_id_raw}: {exc}"},
                            status_code=400,
                        )
                    # The clone rebinds the fork to the source's model when that
                    # model is loaded, so build on it too: building on the
                    # default would fail the fork whenever the default isn't
                    # loaded here, though the conversation's own model is
                    # (#1359). A source model that isn't loaded keeps the
                    # request's model, else the default.
                    source_alias = source_cfg.get("model_alias") or ""
                    if isinstance(source_alias, str) and mgr.has_loaded_model(source_alias):
                        fork_model = source_alias
            else:
                from turnstone.core.personas import (
                    resolve_persona_for_kind,
                    snapshot_from_persona,
                )
                from turnstone.core.storage._registry import get_storage as _get_storage

                persona_row: dict[str, Any] | None = None
                if body_persona:
                    _st = _get_storage()
                    if _st is None:
                        return JSONResponse({"error": "storage unavailable"}, status_code=503)
                    persona_row, persona_err = await asyncio.to_thread(
                        resolve_persona_for_kind, _st, body_persona, mgr.kind.value
                    )
                    if persona_err:
                        return JSONResponse({"error": persona_err}, status_code=400)
                else:
                    # No explicit persona: stamp the kind's default. A clean
                    # ``None`` (no default configured — pre-seed DB) creates
                    # unstamped legacy, but a FAILED lookup must not: the
                    # operator may have promoted a restricted persona to
                    # default, and degrading to the stock envelope on a
                    # storage blip would silently widen it.
                    _st = _get_storage()
                    if _st is not None:
                        try:
                            persona_row = await asyncio.to_thread(
                                _st.get_default_persona, mgr.kind.value
                            )
                        except Exception:
                            log.warning("ws.create.default_persona_lookup_failed", exc_info=True)
                            return JSONResponse(
                                {"error": "persona resolution unavailable"},
                                status_code=503,
                            )
                if persona_row is not None:
                    persona_snapshot = snapshot_from_persona(persona_row)

            kwargs = cfg.create_build_kwargs(
                request, body, uid, skill_data, skill_id_resolved, applied_skill_version
            )
            if fork_model:
                kwargs["model"] = fork_model
            if persona_snapshot is not None:
                # ``persona`` is SessionManager.create's explicit param
                # (Workstream attr + workstreams row); the snapshot rides
                # **extra_session_kwargs into the session factory.
                kwargs["persona"] = persona_snapshot.name
                kwargs["persona_snapshot"] = persona_snapshot
            # Classify the files before ``mgr.create``, so a refused file creates nothing: no
            # slot, no row and no event. The classified list is staged after the create.
            if uploaded_files:
                classified, file_refusal = await asyncio.to_thread(
                    classify_uploaded_files, uploaded_files
                )
                if file_refusal is not None:
                    return file_refusal
            # Deferred emit — committed below, after the attachments are
            # staged. See handler docstring's Ordering invariants.
            create_task = asyncio.ensure_future(
                asyncio.to_thread(mgr.create, defer_emit_created=True, **kwargs)
            )
            try:
                ws = await asyncio.shield(create_task)
            except BaseException:
                # The request may disappear while register/build_session is in
                # a worker. Settle it, then roll back the exact returned
                # reservation before propagating cancellation. This bracket
                # begins before ``mgr.create`` rather than after it.
                while not create_task.done():
                    try:
                        await asyncio.shield(create_task)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                if (
                    create_task.done()
                    and not create_task.cancelled()
                    and create_task.exception() is None
                ):
                    created = create_task.result()
                    try:
                        await _settle_admitted(asyncio.to_thread(_discard_and_delete, created))
                    except BaseException:
                        log.warning(
                            "ws.create.cancelled_cleanup_failed ws=%s",
                            created.id[:8],
                            exc_info=True,
                        )
                raise
        except WorkstreamAlreadyExistsError:
            return JSONResponse({"error": "Workstream already exists"}, status_code=409)
        except NodeAffinityError as exc:
            return JSONResponse(exc.as_dict(), status_code=exc.status_code)
        except (WorkstreamLeaseHeldError, WorkstreamLeaseLostError) as exc:
            return lease_refusal_response(exc)
        except WorkstreamHistoryUnavailableError as exc:
            # The new session's settings read failed. Transient.
            return JSONResponse({"error": str(exc)}, status_code=503)
        except SessionCapacityError as exc:
            # Every slot busy and none evictable: try later, as an open is told.
            return JSONResponse({"error": str(exc)}, status_code=429)
        except UnknownModelAliasError as exc:
            # The model this create builds on isn't loaded here: a fork's
            # source model, else the one the request names, else the
            # default. Nothing else is substituted (#1359).
            log.warning("ws.create.model_not_loaded alias=%r", exc.alias)
            requested = bool(fork_model) or (
                isinstance(body.get("model"), str) and bool(body["model"].strip())
            )
            return model_not_loaded_response(
                exc,
                requested=requested,
                wording=cfg.model_wording,
            )
        except ValueError as exc:
            # Session factory raises ValueError on other misconfiguration (a
            # model that isn't loaded is the arm above), e.g. the console
            # factory refusing a kind. Surface the factory's remediation text
            # as 503 so operators get the actionable message instead of a
            # stack-traced 500. Sanitiser caps + scrubs the echoed text since
            # the alias is user-controlled on the create path (body ``model``
            # / ``judge_model``).
            log.warning("ws.create.factory_misconfig exc=%r", exc)
            return JSONResponse({"error": _safe_factory_misconfig_message(exc)}, status_code=503)
        except Exception:
            # Don't echo the exception text — it can leak internal
            # paths / frame names. Log with a correlation id and
            # return that to the client so support can match a report
            # to the log line.
            correlation_id = secrets.token_hex(4)
            log.warning(
                "ws.create.failed correlation_id=%s",
                correlation_id,
                exc_info=True,
            )
            kind_noun = cfg.audit_action_prefix or "workstream"
            return JSONResponse(
                {
                    "error": (
                        f"failed to create {kind_noun} (internal error). "
                        f"correlation_id={correlation_id}"
                    )
                },
                status_code=500,
            )

        # --- Attachment staging + rollback ------------------------------
        # Stage post-create so ``ws_id`` is bound. Rollback uses
        # ``mgr.discard`` (no ``emit_closed`` because the create was
        # deferred) + ``delete_workstream`` for the storage row. See
        # handler docstring's Ordering invariants for the rationale.
        async def _rollback_uncommitted_create() -> None:
            try:
                await _settle_admitted(asyncio.to_thread(_discard_and_delete, ws))
            except BaseException:
                # Rollback is best-effort at the HTTP boundary, but the exact
                # conditional delete prevents a cleanup failure from touching
                # a replacement incarnation.
                log.warning(
                    "ws.create.rollback_failed ws=%s",
                    ws.id[:8],
                    exc_info=True,
                )

        committed = False
        try:
            attachment_ids: list[str] = []
            if classified:
                # Staging flattens the images, so when one may need it, the staging takes the
                # surface's flatten gate and waits for it on the loop, as an upload does (see
                # gated_upload_content).
                helpers = cfg.attachment_helpers
                gated = helpers is not None and await asyncio.to_thread(
                    any_upload_needs_flattening, uploaded_files
                )
                async with helpers.flatten_gate if helpers and gated else contextlib.nullcontext():
                    attachment_ids = await _finish_before_unwind(
                        asyncio.to_thread(stage_classified_files, classified, ws.id, uid)
                    )

            # --- Kind-specific transaction gate -------------------------
            # Interactive performs its storage fork here: after every upload
            # is known-good, while emit_created/audit/global UI publication
            # are still deferred. A typed refusal therefore leaves no
            # advertised phantom.
            pre_commit_response: dict[str, Any] = {}
            if cfg.create_pre_commit is not None:
                pre_commit_response = await _finish_before_unwind(
                    cfg.create_pre_commit(request, ws, body, uid)
                )

            # --- Kind-specific pre-publication setup --------------------
            # Keep fallible storage/config preparation outside the manager
            # lifecycle lock. The hook may only prepare bounded publication
            # data; live events, watch registration and worker dispatch are
            # committed by the emitter/post-install phases below.
            prepare_response: dict[str, Any] = {}
            if cfg.create_prepare_install is not None:
                prepare_response = await _finish_before_unwind(
                    cfg.create_prepare_install(
                        request,
                        ws,
                        body,
                        uid,
                        skill_data,
                        applied_skill_version,
                        attachment_ids,
                    )
                )

            # --- Commit the deferred emit_created ------------------------
            # A concurrent close/delete may retire a caller-known id while
            # the fork transaction runs. Treat losing the exact reserved
            # Workstream object as a conflict; never audit or advertise it.
            if not mgr.commit_create(ws):
                raise CreatePreCommitError(
                    "Workstream creation was superseded",
                    status_code=409,
                )
            committed = True

            # --- Audit emit ----------------------------------------------
            if audit_emit is not None:
                try:
                    audit_emit(request, ws, body, uid)
                except Exception:
                    # Mirrors make_close_handler / make_cancel_handler /
                    # make_open_handler — audit-write failures shouldn't
                    # surface as HTTP 500. Log + continue.
                    log.warning(
                        "ws.create.audit_failed ws=%s",
                        ws.id[:8] if ws.id else "",
                        exc_info=True,
                    )

            # --- Per-kind post-install -----------------------------------
            extra_response = {**pre_commit_response, **prepare_response}
            if cfg.create_post_install is not None:
                post_install_response = cast(
                    "dict[str, Any]",
                    await _finish_before_unwind(
                        cfg.create_post_install(
                            request,
                            ws,
                            body,
                            uid,
                            skill_data,
                            applied_skill_version,
                            attachment_ids,
                        )
                    ),
                )
                extra_response.update(post_install_response)

            create_payload: dict[str, Any] = {
                "ws_id": ws.id,
                "name": ws.name,
                "resumed": bool(extra_response.get("resumed", False)),
                "message_count": int(extra_response.get("message_count", 0)),
                "attachment_ids": attachment_ids,
            }
            if extra_response.get("initial_message_status"):
                # Present only when the post-install hook could NOT deliver
                # the initial message (raced live worker, interjection queue
                # full) — the workstream exists, but a bare 200 would read as
                # "first message accepted". Mirrors /send's in-body
                # ``queue_full`` backpressure surface.
                create_payload["initial_message_status"] = str(
                    extra_response["initial_message_status"]
                )
            return JSONResponse(create_payload)
        except CreatePreCommitError as exc:
            return JSONResponse(
                {"error": exc.public_message},
                status_code=exc.status_code,
            )
        finally:
            if not committed:
                await _rollback_uncommitted_create()

    return create


def make_list_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}`` — list workstreams in memory.

    Both kinds share the listing sequence (auth → manager lookup →
    ``mgr.list_all()`` → row serialisation → respond). Per-kind
    divergence captured by:

    - ``cfg.permission_gate`` — coord's ``admin.coordinator`` check;
      interactive ``None`` (auth middleware covers it).
    - ``cfg.manager_lookup`` — already used by every other lifted
      verb.
    - ``cfg.list_resolve_titles`` — interactive's bulk user-alias
      lookup; coord ``None``. Single ``SELECT ... WHERE ws_id IN
      (...)`` resolves every active row's title in one storage
      round-trip (replaces the pre-lift per-row N+1).

    Always-include row shape: ``{ws_id, name, state, kind,
    parent_ws_id, user_id}``. SDK consumers don't branch on kind.

    Behaviour changes vs the pre-lift handlers (documented in
    CHANGELOG):

    - **Top-level response key converges on ``"workstreams"``.**
      Pre-lift coord returned ``{"coordinators": [...]}``; the lifted
      body returns ``{"workstreams": [...]}`` for response-shape
      parity with interactive. Coord SDK / frontend consumers
      branching on ``data.coordinators`` swap to ``data.workstreams``.
    - **Interactive row key renames ``"id"`` → ``"ws_id"``.** Pre-
      lift interactive used the bare ``id`` field while every other
      shared verb on this surface (cancel, open, events, create,
      saved-list) uses ``ws_id``. Convergence eliminates the
      internal inconsistency. Frontend consumers reading
      ``ws.id`` from the active-list response swap to ``ws.ws_id``.
    - **Always-include row fields.** ``user_id`` was coord-only;
      ``kind`` + ``parent_ws_id`` were interactive-only. Both
      kinds now populate all three. ``parent_ws_id`` defaults to
      ``None`` for coord (coordinators have no parent).
    - **Storage / manager-lock work moved off the event loop.**
      ``mgr.list_all()`` acquires the manager mutex; the title
      resolution may dip into storage for the alias lookup. Both
      now run via ``asyncio.to_thread`` (matching coord's pre-
      existing perf-2 pattern from the saved-coordinators review).

    Args:
        cfg: per-kind policy bundle.
    """

    async def list_workstreams_handler(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        # See ``make_approve_handler`` for the cast rationale.
        mgr = cast("SessionManager", mgr_opt)

        # Manager-lock + bulk title resolution off the event loop.
        # ``list_all`` snapshots under the manager lock; the bulk
        # alias lookup hits storage for every row in a single
        # ``SELECT ... WHERE ws_id IN (...)`` (replaces the pre-lift
        # per-row N+1). Running inline would stall every other async
        # handler for the duration of the listing.
        resolve_titles = cfg.list_resolve_titles

        def _build_rows() -> list[dict[str, Any]]:
            from turnstone.core.auth import WorkstreamProjectVisibility

            visibility = WorkstreamProjectVisibility.for_request(request)
            wss = mgr.list_all()
            titles: dict[str, str | None] = {}
            if resolve_titles is not None and wss:
                titles = resolve_titles([ws.id for ws in wss])
            rows: list[dict[str, Any]] = []
            for ws in wss:
                raw_pid = getattr(ws, "project_id", "")
                project_id = raw_pid if isinstance(raw_pid, str) else ""
                # Same guarded read as project_id — test doubles and older
                # node payloads may lack the attribute.
                raw_persona = getattr(ws, "persona", "")
                persona = raw_persona if isinstance(raw_persona, str) else ""
                # Private-project tenancy — drop rows the requester may
                # not see (same predicate as the saved list).
                if not visibility.ws_visible(project_id, ws_owner=ws.user_id or ""):
                    continue
                title = titles.get(ws.id) or ws.name
                rows.append(
                    {
                        "ws_id": ws.id,
                        "name": title,
                        "state": ws.state.value,
                        "kind": ws.kind,
                        "parent_ws_id": ws.parent_ws_id,
                        "user_id": ws.user_id,
                        "project_id": project_id or None,
                        "persona": persona or None,
                        "persistence_state": workstream_persistence_state(ws),
                    }
                )
            return rows

        rows = await asyncio.to_thread(_build_rows)
        return JSONResponse({"workstreams": rows})

    return list_workstreams_handler


class _SavedParamError(ValueError):
    """A saved-list query parameter is malformed."""


@dataclass(frozen=True)
class _SavedPageQuery:
    """The parsed query string of ``GET {prefix}/saved``."""

    limit: int
    offset: int
    search: str
    sort: str
    descending: bool
    parent: str | None


def _parse_saved_page_query(request: Request) -> _SavedPageQuery:
    """Read ``limit``, ``offset``, ``q``, ``sort``, ``order`` and ``parent``.

    A malformed value raises :class:`_SavedParamError` instead of falling back
    to its default, so a caller never mistakes one page for another. A
    ``limit`` above ``SAVED_PAGE_MAX_LIMIT`` is clamped to it, and ``limit=0``
    asks for the total alone. An empty ``parent`` names no workstream; it
    doesn't ask for the list.
    """
    params = request.query_params

    def _integer(name: str, default: int) -> int:
        raw = (params.get(name) or "").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            raise _SavedParamError(f"{name} must be an integer") from None

    limit = _integer("limit", SAVED_PAGE_DEFAULT_LIMIT)
    if limit < 0:
        raise _SavedParamError("limit must not be negative")
    limit = min(limit, SAVED_PAGE_MAX_LIMIT)
    offset = _integer("offset", 0)
    if offset < 0:
        raise _SavedParamError("offset must not be negative")
    search = (params.get("q") or "").strip()
    if len(search) > SAVED_SEARCH_MAX_CHARS:
        raise _SavedParamError(f"q must be at most {SAVED_SEARCH_MAX_CHARS} characters")
    # PostgreSQL text cannot hold one, and SQLite would end the pattern there.
    if chr(0) in search:
        raise _SavedParamError("q must not contain a NUL character")
    sort = (params.get("sort") or "updated").strip()
    if sort not in SAVED_WORKSTREAM_SORT_KEYS:
        raise _SavedParamError(
            "sort must be one of: " + ", ".join(sorted(SAVED_WORKSTREAM_SORT_KEYS))
        )
    order = (params.get("order") or "desc").strip().lower()
    if order not in ("asc", "desc"):
        raise _SavedParamError("order must be asc or desc")
    parent = params.get("parent")
    if parent is not None and chr(0) in parent:
        raise _SavedParamError("parent must not contain a NUL character")
    return _SavedPageQuery(
        limit=limit,
        offset=offset,
        search=search,
        sort=sort,
        descending=order == "desc",
        parent=parent,
    )


def _saved_row_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Serialise one ``list_saved_workstreams`` row to the saved-list shape.

    ``context_ratio`` comes from the same SQL expression the CTX sort uses
    (PostgreSQL returns it as a decimal), rounded for display.
    """
    ctx_tokens = row["context_tokens"] or 0
    context_ratio = round(float(row["context_ratio"] or 0), 3)
    return {
        "ws_id": row["ws_id"],
        "alias": row["alias"],
        "title": row["title"],
        "name": row["name"],
        "created": row["created"],
        "updated": row["updated"],
        "message_count": row["message_count"],
        "node_id": row["node_id"] or "",
        "state": row["state"],
        "kind": row["kind"],
        "model_alias": row["model_alias"] or None,
        "launch_skill": row["launch_skill"] or None,
        "child_count": row["child_count"] or 0,
        "context_tokens": ctx_tokens,
        "context_ratio": context_ratio,
        "project_id": row["project_id"] or None,
        "persona": row["persona"] or None,
        "parent_ws_id": row["parent_ws_id"] or None,
        "sub_agent": bool(row["sub_agent"]),
    }


def _saved_parent_listable(
    storage: StorageBackend,
    parent: str,
    kinds: list[WorkstreamKind],
    visibility: WorkstreamProjectVisibility,
) -> bool:
    """Whether the caller may list the children of *parent*.

    The query returns a sub-agent on the strength of this check, whoever its own row names.
    """
    row = storage.get_workstream(parent)
    return (
        row is not None
        and row["state"] not in ("creating", "deleted")
        and row["kind"] in kinds
        and visibility.row_visible(row)
    )


async def _saved_page_response(kinds: list[WorkstreamKind], request: Request) -> Response:
    """One saved-list page of *kinds* for the request's principal.

    The shared body of :func:`make_saved_handler` and
    :func:`make_unified_saved_handler`. Project visibility is applied in SQL
    (service scope reads everything), so ``total`` counts exactly the rows this
    caller can page through. Malformed parameters answer 400; a failed query
    answers 503 rather than an empty list. With ``parent`` the page has the
    saved rows directly below that workstream, and one that doesn't exist, isn't
    visible or is of a kind this caller may not list answers 404. So does one
    whose project or conversation can't be read at the moment: like the other
    routes that go by ``row_visible``, this one then treats it as not visible.
    """
    from turnstone.core.auth import WorkstreamProjectVisibility, require_permission

    try:
        query = _parse_saved_page_query(request)
    except _SavedParamError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    not_found = JSONResponse({"error": "Workstream not found"}, status_code=404)
    if not kinds:
        if query.parent is not None:
            return not_found
        # Every kind was refused: answer the empty page here rather than
        # trusting each storage backend to read an empty kind list as none.
        return JSONResponse(
            {"workstreams": [], "total": 0, "limit": query.limit, "offset": query.offset}
        )
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return JSONResponse({"error": "Saved sessions unavailable"}, status_code=503)
    visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)
    # Search and sort read project names only for a caller who may list them:
    # the gate of GET /v1/api/projects, where the dashboards get the names.
    project_names = require_permission(request, "project.read") is None
    try:
        if query.parent is not None and not await asyncio.to_thread(
            _saved_parent_listable, storage, query.parent, kinds, visibility
        ):
            return not_found
        page = await asyncio.to_thread(
            storage.list_saved_workstreams,
            kinds=kinds,
            viewer=visibility.viewer,
            project_names=project_names,
            search=query.search,
            sort=query.sort,
            descending=query.descending,
            limit=query.limit,
            offset=query.offset,
            parent=query.parent,
        )
    except Exception:
        log.warning("ws.saved.query_failed kinds=%s", [kind.value for kind in kinds], exc_info=True)
        return JSONResponse({"error": "Saved sessions unavailable"}, status_code=503)
    return JSONResponse(
        {
            "workstreams": [_saved_row_payload(row) for row in page.rows],
            "total": page.total,
            "limit": query.limit,
            "offset": query.offset,
        }
    )


def make_saved_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}/saved`` — one page of saved workstreams.

    A saved workstream has conversation history and no live owner lease: no
    process has it loaded, so it can be resumed (see
    :meth:`StorageBackend.list_saved_workstreams`). The query string selects
    the page: ``limit`` (default :data:`SAVED_PAGE_DEFAULT_LIMIT`, at most
    :data:`SAVED_PAGE_MAX_LIMIT`), ``offset``, ``q`` (substring search),
    ``sort`` (a column key), ``order`` (``asc`` / ``desc``, default ``desc``)
    and ``parent`` (the saved children of that workstream). The response is
    ``{workstreams, total, limit, offset}``, where ``total`` counts every
    matching row: without ``q`` and ``parent``, the top-level ones.

    Per-kind divergence:

    - ``cfg.permission_gate`` — coord's ``admin.coordinator`` check.
    - ``cfg.list_kind`` — required ``WorkstreamKind`` passed straight
      through to ``list_saved_workstreams(kinds=...)``. The handler treats a
      missing value as a configuration error and surfaces 500 with a clear
      log line — fails loud rather than silently filtering for the wrong
      kind. Distinct from ``audit_action_prefix`` (audit-action namespacing)
      so adding a third kind doesn't have to overload the audit prefix as a
      kind classifier.

    Args:
        cfg: per-kind policy bundle.
    """

    async def saved_workstreams_handler(request: Request) -> Response:
        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err

        if cfg.list_kind is None:
            # Misconfig: a kind mounted the saved handler without
            # wiring ``cfg.list_kind``. Fail loud instead of silently
            # filtering for the wrong kind — pre-fix the lifted body
            # defaulted to INTERACTIVE on any non-"coordinator"
            # ``audit_action_prefix``, which would have leaked
            # interactive rows on any future kind that forgot the
            # cfg field.
            log.error("ws.saved.misconfigured_no_list_kind")
            return JSONResponse(
                {"error": "saved handler misconfigured"},
                status_code=500,
            )
        return await _saved_page_response([cfg.list_kind], request)

    return saved_workstreams_handler


def make_unified_saved_handler(cfgs: list[SessionEndpointConfig]) -> Handler:
    """Saved-list handler that pages through several kinds as one list.

    The console's L-shell dashboard wants ONE saved list covering both
    coordinator and interactive sessions. Storage is shared across kinds, so
    the admitted kinds are queried together and sorted, searched and paged as
    one list, with the same query string and response as
    :func:`make_saved_handler`.

    Each kind's own permission gate controls its admission: a 403 omits that
    kind before querying storage; authentication and other errors propagate.
    Admitted rows retain their project visibility checks.

    Each ``cfg`` must wire ``list_kind`` (a missing value is a mount-time
    misconfiguration); the handler 500s loud rather than silently
    filtering for the wrong kind, matching :func:`make_saved_handler`.

    Args:
        cfgs: per-kind policy bundles to merge, in any order (rows are
            sorted by the requested key regardless of cfg order).
    """

    async def unified_saved_handler(request: Request) -> Response:
        # Fail loud BEFORE any query (same contract as the single-kind
        # handler): a cfg mounted into the union without a kind would
        # otherwise filter for the wrong (or all) kinds.
        kinded: list[tuple[SessionEndpointConfig, WorkstreamKind]] = []
        for cfg in cfgs:
            if cfg.list_kind is None:
                log.error("ws.saved.unified.misconfigured_no_list_kind")
                return JSONResponse(
                    {"error": "saved handler misconfigured"},
                    status_code=500,
                )
            kinded.append((cfg, cfg.list_kind))

        kinds: list[WorkstreamKind] = []
        for cfg, kind in kinded:
            err = cfg.permission_gate(request) if cfg.permission_gate else None
            if err is not None:
                if err.status_code == 403:
                    continue
                return err
            kinds.append(kind)
        return await _saved_page_response(kinds, request)

    return unified_saved_handler


def _resume_cursor_and_trim(
    messages: list[dict[str, Any]],
    ui: Any,
    awaiting_approval: bool,
) -> tuple[list[dict[str, Any]], int | None]:
    """Decide the fresh-connect resume cursor and trim the in-flight turn.

    Returns ``(messages_to_project, cursor)``.

    When the trailing turn is an *executing* in-flight orphan — an
    assistant ``tool_calls`` message whose results aren't all saved yet,
    with the ws NOT awaiting approval — AND the live ring buffer can
    replay the delta past the last resolved-turn boundary, this DROPS the
    orphan turn from ``/history`` and returns ``cursor`` = the resolved
    boundary's ``_event_id``.  The client opens its initial SSE with that
    cursor and the existing ``replay_ok`` path fast-forwards the orphan
    turn whole (content tokens, ``tool_info``, ``tool_result``, …), so the
    committed snapshot and the live delta are disjoint — no double-render,
    no lost siblings (the cursor sits *below* all the orphan's events, so
    out-of-order result saves can't move it).

    Otherwise returns ``(messages, None)`` unchanged, so the connect takes
    the synthetic-snapshot floor:
      - awaiting approval → the ``_pending_approval`` re-emit paints it;
      - reloaded / evicted (empty or truncated buffer) → the orphan keeps
        its #610 history-rendered block (never left unrenderable);
      - quiescent / cursorless history → plain fresh connect.

    Pure + defensive — reads only ``role`` / ``tool_calls`` /
    ``tool_call_id`` / ``_event_id``.  The ``_event_id`` side-channel
    survives reconstruct → decorate → extract_reasoning; this runs on the
    pre-projection list, and ``project_history_messages`` then surfaces it
    as the top-level ``event_id`` for the frontend.
    """
    if awaiting_approval or not messages:
        return messages, None
    # A journal row is visible through the live history handoff but has not
    # completed its durable acknowledgement yet. It is already part of the
    # authoritative REST snapshot; trimming it in favour of ring replay would
    # discard exactly the row the handoff journal exists to preserve (and a
    # tool-call-only row need not be reconstructable from numeric events).
    if any(m.get("_pending_durability") for m in messages):
        return messages, None
    can_replay = getattr(ui, "can_replay_from", None)
    if not callable(can_replay):
        return messages, None
    # Locate the trailing assistant tool-call turn (break at the first
    # one from the end — mirrors project_history_messages' #610 gate) and
    # whether it still has an unresolved tool_call (an in-flight orphan).
    # Only the results after it are its own: some servers repeat their ids.
    orphan_idx: int | None = None
    resulted: set[str] = set()
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "tool":
            resulted.add(str(messages[i].get("tool_call_id")))
        tcs = messages[i].get("tool_calls")
        if tcs:
            has_orphan = any(
                (tc.get("id") or "") and str(tc.get("id")) not in resulted for tc in tcs
            )
            orphan_idx = i if has_orphan else None
            break
    if not orphan_idx:  # None (no orphan) or 0 (no resolved boundary before it)
        return messages, None
    resolved_ids = [
        m["_event_id"] for m in messages[:orphan_idx] if isinstance(m.get("_event_id"), int)
    ]
    if not resolved_ids:
        return messages, None  # no committed cursor → snapshot floor
    cursor = max(resolved_ids)
    if not can_replay(cursor):
        return messages, None  # buffer can't fast-forward → #610 floor
    return messages[:orphan_idx], cursor


# One /history flight's result: (messages, resume cursor, load_failed,
# live-handoff token, cold storage-only read).
# ``load_failed`` is True when the durable load or the canonical public
# decoration/projection pipeline raised — never for a legitimately empty
# workstream; see ``_reconstruct`` inside :func:`make_history_handler`.
type _HistoryFlightResult = tuple[list[dict[str, Any]], int | None, bool, str | None, bool]
"""``(messages, cursor, load_failed, handoff_token, storage_fallback)``.

``storage_fallback`` marks the cold storage-only read — the workstream is
not loaded on this node, so there is no live writer and no splice to
witness. The transcript is authoritative but carries no handoff token: it
can seed a render and a tokenless stream bootstrap, never a cursor handoff.
"""


def make_history_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}/{ws_id}/history`` — message history.

    Returns the tail of the workstream's reconstructed conversation as
    OpenAI-like message dicts. Used by coord's page-load handshake (the
    dashboard fetches history once, then SSE handles updates). The lift
    also adds the endpoint to interactive as a feature gain — pre-lift
    interactive only exposed history through the SSE replay on
    ``/events``, so SDK consumers had to subscribe to a stream just to
    read message rows.

    Per-kind divergence captured by:

    - ``cfg.permission_gate`` — coord's ``admin.coordinator`` check;
      interactive ``None``.
    - ``cfg.manager_lookup`` — already used by every other lifted verb.
    - ``cfg.list_kind`` — required for the storage-fallback kind check
      so an interactive ws_id can't read history through the coord
      process and vice versa. Pre-lift coord went through
      :func:`_resolve_coordinator_or_404` for the same isolation; the
      lifted body uses ``cfg.list_kind`` (already wired by both
      production lifespans for the list/saved factories) instead of
      adding a new cfg field. **Required when this handler is mounted**
      — a missing value fails loud (500 + ``log.error``) rather than
      silently leaking cross-kind history through the storage
      fallback. Mirrors :func:`make_saved_handler`'s same gate.
    - ``cfg.not_found_label`` — per-kind 404 wording.

    Pre-lift coord behaviour preserved with one performance lift:
    both the storage-row kind check and the ``load_messages`` call now
    run through ``asyncio.to_thread`` (matched to the rest of the
    lifted verbs' storage offload pattern; pre-lift coord ran them
    inline on the event loop).

    Restart-herd coalescing (issue #884): concurrent requests for the
    same ``(ws_id, limit, history_generation)`` share ONE reconstruction
    (single-flight) —
    after a node restart every open pane resyncs via REST ``/history``
    inside the same jitter window, and each un-coalesced request repeats
    the full ``load_messages`` → decoration → projection pipeline
    against a cold process.  Deliberately single-flight only, NO
    result/TTL cache: the payload depends on live-mutable inputs with no
    total cheap invalidation signal (the ``surface_persisted_reasoning``
    registry toggle emits no per-ws event; cold workstreams have no
    event counter at all), so a cached payload could serve stale
    reasoning/approval/cursor state for the whole TTL, while a joiner's
    worst-case staleness equals the flight duration — the same window a
    lone slow request already exposes.  All auth/existence gates run
    per-request BEFORE a request may join a flight; only the
    caller-independent reconstruction is shared.

    Args:
        cfg: per-kind policy bundle.
    """

    # In-flight reconstructions, keyed ``(ws_id, limit,
    # history_generation)`` — the third component isolates flights across
    # rewind/retry truncations (see ChatSession._persist_truncation), so
    # a post-truncation request can never join a pre-truncation
    # reconstruction.  Holds ONLY
    # live flights — each task pops its own key in a ``finally`` before
    # completing, so a later request can never read a completed (stale)
    # result: this map is a single-flight, not a cache.  Scoped to this
    # cfg's closure (one map per mount) so interactive and coordinator
    # ws_ids can never collide across kinds, mirroring the cfg-level
    # isolation of every other lifted verb.  Touched only from the event
    # loop thread — no lock needed; the ``limit`` component is required
    # (a limit=10 caller must not receive a limit=500 payload).
    flights: dict[tuple[str, int, int | None], asyncio.Task[_HistoryFlightResult]] = {}

    async def history(request: Request) -> Response:
        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err

        # Fail-closed misconfig gate. Without ``cfg.list_kind`` the
        # storage-fallback path below has no way to enforce cross-kind
        # isolation — an interactive ws_id requested through a coord
        # process would silently serve coord history from storage (and
        # vice versa). Mirrors :func:`make_saved_handler`'s same gate
        # for the same reason; a future kind / hand-rolled test cfg
        # that drops the field fails loud instead of leaking rows.
        if cfg.list_kind is None:
            log.error("ws.history.misconfigured_no_list_kind")
            return JSONResponse(
                {"error": "history handler misconfigured"},
                status_code=500,
            )

        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        # Cross-tenant gate.  Pre-PR-447 the response carried only message
        # rows that an owning user wrote and that owning user's tools
        # produced — sensitive but bounded to the same ``user_id`` as the
        # workstream.  Even so, every other lifted session verb (send /
        # approve / close / cancel / events / attachments) calls
        # ``cfg.tenant_check`` and history was the outlier.  Coord wires
        # ``_coordinator_tenant_check`` (project tenancy; the cluster-wide
        # ``admin.coordinator`` permission_gate covers the rest) and
        # interactive wires ``_interactive_tenant_check``.  Each answers a
        # row it can't read itself (coord denies it as an unknown id,
        # interactive answers 503), so the lookup below meets a failed read
        # only when storage fails after the check passed.
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        # Existence + kind check — a read verb that never (re)hydrates.  A
        # session is loaded exactly when a pane opened this workstream on
        # this node (panes POST /open before /history), which is the only
        # case with a live writer whose REST -> SSE splice needs witnessing;
        # its capture carries the opaque handoff token.  A not-loaded row has
        # no live writer and is served straight from storage, tokenless: the
        # payload seeds a render plus the tokenless stream bootstrap, never a
        # cursor handoff.  Constructing a ChatSession here would turn history
        # browsing into session-pool churn (and a capacity-refusal 503) for
        # consumers that never open a stream.
        storage = getattr(request.app.state, "auth_storage", None)
        live_session = mgr.get(ws_id)
        if live_session is None:
            if storage is None:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)
            try:
                row = await asyncio.to_thread(storage.get_workstream, ws_id)
            except Exception:
                # The 503 a failed history load answers, not a 404: an
                # outage is not a missing workstream, and both panes keep
                # their transcript on a non-2xx.
                log.warning("ws.history.lookup_failed ws=%s", ws_id[:8], exc_info=True)
                return JSONResponse({"error": "History temporarily unavailable"}, status_code=503)
            if row is None or row.get("kind") != cfg.list_kind:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        # Bound the row count. Pre-lift coord clamped to [1, 500].
        try:
            limit = int(request.query_params.get("limit", "100"))
        except (TypeError, ValueError):
            limit = 100
        limit = max(1, min(limit, 500))

        # ---- single-flight join (issue #884) --------------------------
        # Everything ABOVE this line is per-request (auth, tenant, kind,
        # existence, limit) and must stay above it: a request may only
        # join a flight after its own gates passed.  Everything below is
        # the caller-independent reconstruction, shared via ``flights``.
        # The ws's truncation generation joins the key (#894): a request
        # dispatched after a rewind/retry must never join a flight whose
        # load_messages ran before it — the joined pre-rewind payload
        # reads as fresh truth client-side (the dispatch stamp is
        # current) and reopened the over-rewind window.
        # mgr.get returns the Workstream WRAPPER — the counter lives on
        # its ChatSession (the G7 harness caught a direct getattr
        # silently defaulting to 0 forever, which re-enabled joining).
        # Typed access, not getattr chains, so mypy carries the shape.
        # A loaded session (pane-opened) has a concrete generation here; a
        # cold row keys its flight on ``None`` — every cold read shares one
        # storage-only reconstruction, and a session installed mid-flight
        # only changes LATER requests' keys.
        live_gen: int | None = (
            live_session.session._history_generation
            if live_session is not None and live_session.session is not None
            else None
        )
        key = (ws_id, limit, live_gen)
        task = flights.get(key)
        joined = task is not None
        if task is None:
            task = asyncio.create_task(_run_flight(key, mgr, storage, request.app.state))
            flights[key] = task
        else:
            # The coalescing tests synchronize on this record — keep the
            # ``ws.history.coalesced ws=`` prefix stable (a rename turns
            # their join-wait into a confusing 5s timeout, not a clean
            # failure).
            log.debug("ws.history.coalesced ws=%s", ws_id[:8])
        # ``shield``: this request disconnecting must not cancel the
        # shared reconstruction other joiners are awaiting — the flight
        # is a detached task that completes (and pops its key) on its
        # own.  A cancelled REQUEST still propagates CancelledError out
        # of the shield to Starlette as usual.  Accepted cost: a LONE
        # reader's mid-flight disconnect no longer aborts the
        # reconstruction (pre-coalescing, the inline pipeline was
        # cancellable at its next await) — the detached flight runs its
        # bounded pipeline to completion once, unobserved.  Reviewed
        # and kept as-is: refcounting awaiters to cancel-at-zero would
        # add a join-vs-cancel race (a late joiner grabbing a task the
        # last leaver is cancelling) to a seam that is race-free
        # precisely because the flight is never cancelled.
        messages, cursor, load_failed, handoff_token, storage_fallback = await asyncio.shield(task)
        if joined and load_failed:
            # The shared draw hit a transient durable-load or canonical
            # public-projection failure and produced an unavailable result.
            # Retry once independently so one transient fault is not fanned
            # out to every joined pane.
            #
            # Before the explicit 503 contract this result was a 200-empty
            # payload, which both clients rendered as authoritative history;
            # with a pending handoff journal it could instead be a 200
            # containing only the pending suffix plus a valid token.  Either
            # shape hid the older durable transcript and cleared a repair
            # latch on incomplete truth.  The final ``load_failed`` bit must
            # therefore survive this retry and drive the non-2xx below.
            log.debug("ws.history.coalesced_retry ws=%s", ws_id[:8])
            messages, cursor, load_failed, handoff_token, storage_fallback = await _reconstruct(
                mgr, storage, request.app.state, ws_id, limit
            )
        if load_failed:
            # Never authorize a browser to replace its transcript or complete
            # a REST -> SSE handoff from an incomplete durable prefix.  The
            # pending journal merge above remains useful internally (and for
            # diagnostics), but a client cannot distinguish "pending-only"
            # from complete history.  Both panes already treat non-2xx as a
            # render no-op; handoff-repair mode retains its latch and retries
            # without opening a cursorless/tokenless EventSource.
            return JSONResponse(
                {"error": "History temporarily unavailable"},
                status_code=503,
            )
        if not handoff_token and not storage_fallback:
            # A 200 history payload is allowed to seed a live EventSource, so
            # tokenless snapshots are not authoritative: a row admitted after
            # this response and before fresh listener registration would be
            # absent from both halves.  Production ChatSession captures always
            # return a token; reaching this arm means rehydration raced close or
            # a session implementation lacks the handoff protocol.  The
            # deliberate tokenless 200 is the cold storage-only read for any
            # workstream not loaded on this node: its payload may seed a
            # render plus a tokenless stream bootstrap, never a cursor handoff.
            log.warning("ws.history.handoff_unavailable ws=%s", ws_id[:8])
            return JSONResponse(
                {"error": "History temporarily unavailable"},
                status_code=503,
            )
        # Each awaiter serializes its own JSONResponse from the shared
        # payload — cost parity with the un-coalesced endpoint (one
        # render per request).  Sharing pre-rendered bytes across
        # awaiters was reviewed and declined: it reshapes the flight
        # result to (bytes, flag), splitting the _HistoryFlightResult
        # contract the retry path still needs, for a herd-only
        # serialization micro-win.
        return JSONResponse(
            {
                "ws_id": ws_id,
                "messages": messages,
                "cursor": cursor,
                "handoff_token": handoff_token,
            }
        )

    async def _run_flight(
        key: tuple[str, int, int | None],
        mgr: SessionManager,
        storage: Any,
        app_state: Any,
    ) -> _HistoryFlightResult:
        # The key MUST be popped when (and only when) this flight
        # settles — success, internal exception, or task cancellation —
        # and from inside the task itself, so ``flights`` never holds a
        # completed task: a finished (stale) or poisoned flight can
        # never be joined late and replay an old result or exception.
        try:
            return await _reconstruct(mgr, storage, app_state, key[0], key[1])
        finally:
            flights.pop(key, None)

    async def _reconstruct(
        mgr: SessionManager,
        storage: Any,
        app_state: Any,
        ws_id: str,
        limit: int,
    ) -> _HistoryFlightResult:
        """The shareable reconstruction: rows → decorated, projected payload.

        Runs once per flight and is awaited by every coalesced request,
        so it must not read anything request- or caller-specific — the
        auth/tenant/kind gates all ran per-request before the flight
        was joined.  Resolves its own ``mgr.get(ws_id)`` handle (rather
        than inheriting the flight owner's) so the live reads below
        (``_pending_approval``, the replay ring, agent trajectories)
        anchor to flight start; a joiner can observe live state up to
        one flight-duration old — the same window a single slow request
        already exposes.  A stale resume ``cursor`` handed to a joiner
        degrades gracefully: if the ring evicts past it before that
        client connects, the stream answers ``replay_truncated`` and
        the client resyncs.

        Returns ``(messages, cursor, load_failed, handoff_token,
        storage_fallback)`` —
        ``load_failed`` is True when either the durable load or the canonical
        public decoration/projection pipeline failed, never for a legitimately
        empty workstream.  The caller uses it both to retry a joined shared
        failure independently and to return 503 instead of authorizing an
        incomplete or unprojected history render.
        """
        load_failed = False
        storage_fallback = False
        live_session = mgr.get(ws_id)
        if live_session is None or live_session.session is None:
            # Cold storage-only read — /history never (re)hydrates. A loaded
            # session exists exactly when a pane opened this workstream on
            # this node, the only case with a live writer whose splice needs
            # witnessing. Tokenless payloads cannot seed a cursor handoff;
            # the stream bootstrap re-renders. A vanished durable row keeps
            # the 503 path: the caller's existence gates saw the row moments
            # ago, so this is a delete race, not an empty workstream.
            live_session = None
            if storage is None:
                return [], None, True, None, False
            try:
                row_probe = await asyncio.to_thread(storage.get_workstream, ws_id)
            except Exception:
                log.warning("ws.history.cold_lookup_failed ws=%s", ws_id[:8], exc_info=True)
                return [], None, True, None, False
            if row_probe is None:
                return [], None, True, None, False
            storage_fallback = True
        messages: list[dict[str, Any]] = []
        handoff_token: str | None = None
        # Fresh-connect resume cursor (the ``Last-Event-ID`` the client
        # opens its initial SSE with).  Non-None only when the trailing
        # turn is an executing in-flight orphan that the ring buffer can
        # fast-forward — see :func:`_resume_cursor_and_trim`.  Stays None
        # on every other path (and on any decoration failure below) so
        # the client takes the synthetic-snapshot floor.
        cursor: int | None = None
        live_chat = live_session.session if live_session is not None else None
        capture_handoff = (
            concrete_method(live_chat, "capture_history_handoff") if live_chat is not None else None
        )
        if storage is not None or live_chat is not None:
            try:
                # repair=False — display read; include_compaction=True so a
                # persisted compaction marker projects as an in-place
                # source="compaction" system row and the UI re-renders its
                # compaction card after a reload.  See the
                # reconstruct_messages docstring for both flags.
                def _load_messages(overscan: int = 0) -> list[dict[str, Any]]:
                    # ``overscan`` is the pending-journal size: widening the
                    # tail window by that many rows guarantees any committed
                    # twin of a pending key is inside the loaded window, so
                    # the merge never re-renders an already-committed row at
                    # the transcript tail (out of order).
                    if storage is None:
                        return []
                    return cast(
                        "list[dict[str, Any]]",
                        storage.load_messages(
                            ws_id,
                            limit=limit + max(0, overscan),
                            repair=False,
                            include_compaction=True,
                        ),
                    )

                if capture_handoff is not None:
                    messages, handoff_token = await asyncio.to_thread(
                        capture_handoff, _load_messages
                    )
                    if storage is None:
                        # No route-visible storage: the durable prefix is
                        # unreadable here, so this render must not claim
                        # transcript authority. Serve the live/journal view
                        # as a deliberate tokenless render — the client's
                        # bootstrap downgrade owns convergence via clear_ui.
                        handoff_token = None
                        storage_fallback = True
                    # The storage read was tail-bounded to limit+overscan;
                    # journal rows append after it, so re-apply the public
                    # response bound to the merged authoritative view.
                    messages = messages[-limit:]
                else:
                    messages = await asyncio.to_thread(_load_messages)
            except Exception:
                # Warning, not debug: the caller returns 503 and handoff
                # repair remains latched until a later complete read.  Under
                # coalescing this also triggers the joiner's one independent
                # retry, so a storage blip here is operationally interesting
                # for the same reason ``decoration_failed`` below is.
                load_failed = True
                log.warning("ws.history.load_failed ws=%s", ws_id[:8], exc_info=True)
                # Preserve the exact pending journal suffix in the internal
                # reconstruction result as a fail-visible floor.  It is NOT
                # complete browser truth without the durable prefix: the
                # caller keeps ``load_failed=True`` and returns 503, so no
                # handoff token from this fallback can authorize a render.
                if capture_handoff is not None:
                    try:
                        messages, handoff_token = await asyncio.to_thread(
                            capture_handoff,
                            lambda _overscan: [],
                        )
                        messages = messages[-limit:]
                    except Exception:
                        log.warning(
                            "ws.history.pending_handoff_failed ws=%s",
                            ws_id[:8],
                            exc_info=True,
                        )
        # Audit-trail decoration — attach persisted intent_verdict and
        # output_assessment data to each assistant.tool_calls entry so
        # the dashboard's history replay paints the same verdict pills
        # / output-warning bubbles the live SSE path shows.  Both
        # storage queries are off-loop via ``to_thread``.  This is part of the
        # authoritative public-history boundary: an uncaught failure anywhere
        # in the decoration/reasoning/projection pass makes the reconstruction
        # unavailable rather than authorizing its raw intermediate shape.
        if messages:
            try:
                from turnstone.core.history_decoration import (
                    decorate_history_messages,
                    extract_reasoning_for_history,
                    load_verdict_indexes,
                    project_history_messages,
                )

                indexes = await asyncio.to_thread(load_verdict_indexes, ws_id)
                # Pure transform but iterates every message and every
                # tool_call dict — for a long workstream the pass takes
                # tens of milliseconds and would otherwise block the
                # event loop's hot path on the request handler.
                # ``decorate_history_messages`` is thread-safe (no
                # shared mutable state beyond the per-call message
                # list) so the off-loop hop is free.
                await asyncio.to_thread(decorate_history_messages, messages, indexes[0], indexes[1])
                # Active-model ``surface_persisted_reasoning`` flag.  Three-tier
                # resolution so the operator's flag-flip takes effect
                # uniformly — live session, storage-rehydratable cold
                # workstream, or unknown workstream:
                #
                # 1. Live session in memory → read from its registry
                #    (already-warm path).
                # 2. Cold workstream → ``workstream_config.model_alias``
                #    persisted at first send (see
                #    ``session_manager.py:628`` rehydrate path) →
                #    resolve through the kind-appropriate registry on
                #    ``app.state``.
                # 3. Neither available → conservative default ``True``,
                #    matching the migration server_default and the
                #    rehydration default in spec.
                surface_persisted_reasoning = True
                resolved_alias = ""
                resolved_registry: Any = None
                if live_chat is not None:
                    # ``live_session`` is the Workstream wrapper; the registry
                    # and alias live on the wrapped ChatSession.
                    resolved_registry = getattr(live_chat, "_registry", None)
                    resolved_alias = getattr(live_chat, "_model_alias", "") or ""
                if not resolved_alias and storage is not None:
                    # Off-loop the sync storage call (mirrors get_workstream
                    # / load_messages / load_verdict_indexes / decorate /
                    # extract_reasoning_for_history above).  A failed read
                    # fails the pass rather than falling back to the
                    # default, which would surface reasoning the model's
                    # settings may hide.
                    ws_cfg = await asyncio.to_thread(storage.load_workstream_config, ws_id) or {}
                    resolved_alias = ws_cfg.get("model_alias") or ""
                if resolved_registry is None:
                    # Interactive server stores the registry as
                    # ``app.state.registry``; console stores its coord
                    # registry as ``app.state.coord_registry``.  The
                    # lifted handler is shared, so we try both.
                    resolved_registry = getattr(app_state, "registry", None) or getattr(
                        app_state, "coord_registry", None
                    )
                if resolved_registry is not None and resolved_alias:
                    try:
                        surface_persisted_reasoning = bool(
                            resolved_registry.get_config(resolved_alias).surface_persisted_reasoning
                        )
                    except Exception:
                        surface_persisted_reasoning = True
                await asyncio.to_thread(
                    extract_reasoning_for_history, messages, surface_persisted_reasoning
                )
                # ``pending`` on the trailing tool-call turn must track the
                # LIVE awaiting-approval signal, not orphan-detection — an
                # executing or interrupted orphan is not awaiting approval
                # and must render its tool block on a fresh connect (else it
                # vanishes until a reconnect replays the buffered events).
                # Read ``_pending_approval`` off the loaded session; a
                # storage-only / closed ws has no live session → never
                # pending.  Stays in lockstep with the approve_request
                # re-emit in the SSE replay (``_interactive_events_replay``).
                # Asserted as ``dict`` (its only real production shape) to
                # match the detail handler below, so a MagicMock-based unit
                # test's auto-vivified attribute doesn't trip the path.
                awaiting_approval = isinstance(
                    getattr(getattr(live_session, "ui", None), "_pending_approval", None),
                    dict,
                )
                # Fresh-connect fast-forward: when the trailing turn is an
                # executing in-flight orphan the ring buffer can replay,
                # drop it from the committed snapshot and hand back a
                # resume cursor so the client's initial SSE rebuilds it via
                # the existing delta replay (disjoint from /history — no
                # double-render).  No-op on every other path (returns the
                # list unchanged + cursor=None).  Runs on the pre-project
                # list while the ``_event_id`` side-channel is still present.
                to_project, cursor = _resume_cursor_and_trim(
                    messages, getattr(live_session, "ui", None), awaiting_approval
                )
                # Final structural projection: flatten nested tool_calls,
                # collapse multipart content, surface the
                # ``_source`` / ``_attachments_meta`` side-channels
                # top-level, and derive
                # ``denied`` / ``is_error`` / ``pending``.  Runs last (reads
                # decorate's in-place verdict/advisory mutations + the
                # stamped ``reasoning``) and returns a fresh list, so the
                # wire payload is the canonical render shape both the
                # interactive ``replayHistory`` and the coordinator history
                # rebuild consume directly — no client-side normaliser.
                messages = await asyncio.to_thread(
                    project_history_messages, to_project, awaiting_approval
                )
            except Exception:
                # This pipeline is the public-schema and privacy boundary, not
                # optional decoration. Raw reconstructed rows may carry
                # provider-native reasoning/signatures, producer identity,
                # audit provenance, and storage idempotency fields. Never let
                # an exception skip that boundary and turn its partially
                # transformed input into an authoritative token-bearing 200.
                # Clear every output axis and let the caller return 503 (or a
                # joined request retry once independently).
                messages = []
                cursor = None
                handoff_token = None
                load_failed = True
                log.warning(
                    "ws.history.decoration_failed ws=%s",
                    ws_id[:8],
                    exc_info=True,
                )
        # Internal audit/journal metadata is never part of the public history
        # schema. Projection constructs fresh dicts and drops it; this final
        # scrub remains defense in depth for any future canonical projection
        # that preserves an input mapping. Provenance can carry an acting
        # principal id, so that key must always fail closed.
        # The native lane's replay cost is an estimator input, a turn's time is for
        # requests, and what ended a turn early is for the child report; the projection
        # already leaves all three out, and the pops keep this list honest for the same
        # future-projection case.
        for message in messages:
            message.pop("_commit_key", None)
            message.pop("_pending_durability", None)
            message.pop("_provenance", None)
            message.pop("_native_tokens", None)
            message.pop("_time", None)
            message.pop("_finish", None)
        return messages, cursor, load_failed, handoff_token, storage_fallback

    return history


def make_export_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}/{ws_id}/export`` — conversation download.

    Serves the workstream's full conversation as an OpenAI-style
    envelope (``{"messages": [...]}``) for download. Reuses the same
    :class:`SessionEndpointConfig` (and therefore the same gate ladder)
    as :func:`make_history_handler`, so ownership + cross-kind isolation
    come for free.

    The HTTP surface is **conversation-only**: it never bundles
    children and always returns ``application/json``. The
    children/zip capability of :func:`export_workstream` is reserved
    for the admin CLI, so the handler calls it with the default
    ``children=False``.

    Per-kind divergence captured by the same fields history consults:

    - ``cfg.permission_gate`` — coord's ``admin.coordinator`` check;
      interactive ``None``.
    - ``cfg.manager_lookup`` — the kind's manager.
    - ``cfg.list_kind`` — required for the storage-fallback kind check
      so an interactive ws_id can't be exported through the coord
      process and vice versa. **Required when this handler is
      mounted** — a missing value fails loud (500 + ``log.error``)
      rather than silently leaking cross-kind history.
    - ``cfg.tenant_check`` — per-``ws_id`` access gate.
    - ``cfg.not_found_label`` — per-kind 404 wording.

    Args:
        cfg: per-kind policy bundle.
    """

    async def export(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err

        # Fail-closed misconfig gate. Without ``cfg.list_kind`` the
        # storage-fallback path below has no way to enforce cross-kind
        # isolation — an interactive ws_id requested through a coord
        # process would silently export coord history from storage (and
        # vice versa). Mirrors :func:`make_history_handler`'s same gate.
        if cfg.list_kind is None:
            log.error("ws.export.misconfigured_no_list_kind")
            return JSONResponse(
                {"error": "export handler misconfigured"},
                status_code=500,
            )

        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        # Cross-tenant gate — same posture as history (interactive wires
        # ``_interactive_tenant_check``; coord wires
        # ``_coordinator_tenant_check`` behind the ``admin.coordinator``
        # permission_gate above). Always offloaded via ``to_thread`` since
        # both resolvers fall through to a synchronous storage read on a
        # cache miss.
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        # Existence + kind check. The workstream may live only in
        # storage (closed coordinators / persisted-but-not-loaded
        # interactives are still exportable without rehydrating).
        # Mirrors history's ladder: in-memory mgr.get → storage row +
        # kind check → 404. Falling back to storage without the kind
        # check would leak interactive rows through the coord endpoint
        # (and vice versa) on a process that shares storage with the
        # other kind. ``cfg.list_kind`` is guaranteed non-None above.
        storage = getattr(request.app.state, "auth_storage", None)
        live_session = mgr.get(ws_id)
        if live_session is None:
            if storage is None:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)
            try:
                row = await asyncio.to_thread(storage.get_workstream, ws_id)
            except Exception:
                # An outage is not a missing workstream; history answers the
                # same race with its own 503.
                log.warning("ws.export.lookup_failed ws=%s", ws_id[:8], exc_info=True)
                return JSONResponse({"error": "Export temporarily unavailable"}, status_code=503)
            if row is None or row.get("kind") != cfg.list_kind:
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        # Past the gate but no storage handle — the live-session branch
        # above skips the storage requirement, but the serializer needs
        # a real handle. Degrade to the same 404 the fallback uses for a
        # missing storage rather than serving an empty / 500 export.
        if storage is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)

        from starlette.responses import Response as _Response

        from turnstone.core.export import WorkstreamNotFoundError, export_workstream
        from turnstone.core.web_helpers import latin1_safe_filename

        # Conversation-only: never bundle children, always JSON.  A live
        # session whose storage row was deleted skips the fallback
        # existence gate above, so guard the serializer's own not-found
        # raise and degrade to the same 404 rather than surfacing a 500.
        try:
            result = await asyncio.to_thread(export_workstream, storage, ws_id)
        except WorkstreamNotFoundError:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        # ws_ids are hex so the filename is already safe, but run the shared
        # sanitizer anyway so a future non-hex id can't break the
        # Content-Disposition (latin-1 fold + control-char strip).
        safe_name = latin1_safe_filename(result.filename)
        return _Response(
            result.data,
            media_type=result.content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}"',
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, no-store",
            },
        )

    return export


def make_detail_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``GET {prefix}/{ws_id}`` — workstream display fields.

    Returns ``{ws_id, name, state, user_id, kind}`` for the workstream.
    Lazy-rehydrates on miss via ``mgr.open(ws_id)`` so a closed/evicted
    workstream comes back into memory before the response. Mirrors the
    error-handling pattern from :func:`make_open_handler`: ``ValueError``
    from the session factory surfaces as 503 with the factory's
    remediation text; any other rehydrate failure surfaces as a
    correlation-id'd 500 with the per-kind noun in the user-facing
    message.

    Loaded metadata needs only read scope. Cold rehydration also requires
    write scope, just like POST /open. For a reader, a storage check
    preserves missing/wrong-kind/tombstone 404s before denying rehydration.
    Writers retain the manager's existence and kind checks.

    Per-kind divergence:

    - ``cfg.permission_gate`` — coord's ``admin.coordinator`` check;
      interactive ``None``.
    - ``cfg.manager_lookup`` — already used by every other lifted verb.
    - ``cfg.not_found_label`` — per-kind 404 wording.
    - ``cfg.audit_action_prefix`` — per-kind noun in the 500 error.

    Pre-lift coord behaviour preserved verbatim. The lift adds the
    endpoint to interactive as a feature gain — pre-lift interactive
    had no HTTP detail endpoint (SDK consumers had to subscribe to
    SSE just to read display fields).

    Args:
        cfg: per-kind policy bundle.
    """

    async def detail(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        # Both kinds authorize project access before exposing metadata
        # or the inline pending-approval payload.
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        auth = getattr(request.state, "auth_result", None)
        may_open = auth is not None and auth.has_scope("write")
        if ws is not None and mgr.loaded(ws_id) is None and (may_open or ws.session is not None):
            # A slot whose session is still being built belongs to an open in
            # flight, which a writer joins below (a reader reads the slot as
            # is); a copy whose lease moved cannot serve anyone.
            ws = None
        if ws is None:
            if auth is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not may_open:
                storage = getattr(request.app.state, "auth_storage", None)
                if storage is None or cfg.list_kind is None:
                    return JSONResponse({"error": "Storage unavailable"}, status_code=503)
                try:
                    row = await asyncio.to_thread(storage.get_workstream, ws_id)
                except Exception:
                    log.warning("ws.detail.lookup_failed ws=%s", ws_id[:8], exc_info=True)
                    return JSONResponse({"error": "Storage unavailable"}, status_code=503)
                if (
                    row is None
                    or row.get("kind") != cfg.list_kind
                    or row.get("state") in {"creating", "deleted"}
                ):
                    return JSONResponse({"error": cfg.not_found_label}, status_code=404)
                return JSONResponse(
                    {"error": "Reopening a saved session requires write scope"}, status_code=403
                )
            loaded = await _load_or_refusal(request, mgr, ws_id, cfg, "detail", refuse_closed=False)
            if isinstance(loaded, JSONResponse):
                return loaded
            ws = loaded

        # A client is looking at it: a watch restore's blanket approval ends here.
        ws.note_client()

        # Pending-approval snapshot — lets a freshly-loaded chat tab
        # paint the inline approval gate from this single response
        # instead of waiting for the SSE approve_request replay (which
        # introduces a brief --running flash on reload).  Both keys
        # (``pending_approval`` + ``pending_approval_details``) are
        # always present in the response: a UI that doesn't expose
        # ``serialize_pending_approval_details`` (CLI / channel
        # adapters) reports ``False`` / ``[]`` for them.  The oldest
        # question, this workstream's or a sub-agent's below it, is
        # asserted as ``dict`` (a card is its only real production
        # shape) so a MagicMock-based unit test or other non-dict
        # sentinel doesn't trip the path.
        pending_approval = False
        pending_approval_details: list[dict[str, Any]] = []
        ui = ws.ui
        find_question = getattr(ui, "find_approval_cycle", None)
        pending_raw = find_question() if callable(find_question) else None
        if isinstance(pending_raw, dict):
            pending_approval = True
            # Full per-cycle list — parallel task agents can have
            # several prompts live; the reload path paints them all.
            serializer = getattr(ui, "serialize_pending_approval_details", None)
            if callable(serializer):
                try:
                    maybe_list = serializer()
                    if isinstance(maybe_list, list):
                        pending_approval_details = maybe_list
                except Exception:
                    # Defensive: a malformed verdict object inside the
                    # serializer shouldn't fail the entire detail
                    # response.  The boolean still informs the UI that
                    # an approval is pending; SSE replay carries the
                    # full payload.
                    log.warning(
                        "ws.detail.pending_serialize_failed ws_id=%s",
                        ws_id[:8] if ws_id else "",
                        exc_info=True,
                    )

        return JSONResponse(
            {
                "ws_id": ws.id,
                "name": ws.name,
                "state": ws.state.value,
                "user_id": ws.user_id,
                "kind": ws.kind,
                "persistence_state": workstream_persistence_state(ws),
                "pending_approval": pending_approval,
                "pending_approval_details": pending_approval_details,
            }
        )

    return detail


# ---------------------------------------------------------------------------
# Deferred sends (command windows / order barrier)
# ---------------------------------------------------------------------------

# The dataclass, the order-barrier predicate, and the saturation bound
# all live with the Workstream fields they annotate
# (turnstone.core.workstream, imported at module top): _PendingSend
# carries the "drain not alive ⇒ nothing claimed" invariant,
# Workstream.send_barrier_active() is the ONE definition of the two-term
# barrier every dispatch surface consults, and PENDING_SENDS_MAX is the
# shared backpressure bound ChatSession._QUEUE_MAX aliases — one
# constant, structurally incapable of diverging between the interjection
# queue and the deferred list.


def _make_drain_thread(ws: Workstream) -> threading.Thread:
    """Construct (never start) the pending-send drain thread for *ws*.

    A module-level seam so tests can inject spawn failure without
    touching the global ``threading`` module; ``_defer_send`` owns the
    slot write, the ``start()`` call, and the rollback discipline.
    """
    import threading  # matches the file's handler-scope import style

    return threading.Thread(
        target=_drain_pending_sends,
        args=(ws,),
        name=f"pending-drain-{ws.id[:8]}",
        daemon=True,
    )


def _emit_send_ui(ws: Workstream, ui: Any, hook_name: str, *args: Any) -> None:
    """Best-effort UI hook dispatch for send-worker closures.

    Each call is wrapped in try/except so a failure in one hook (e.g.
    listener-queue full → on_error raises) doesn't suppress the others.
    Mirrors the pre-P1.5 coord_adapter.send per-hook defense.
    """
    if ui is None:
        return
    method = getattr(ui, hook_name, None)
    if method is None:
        return
    try:
        method(*args)
    except Exception:
        log.debug(
            "ws.send.ui_hook_failed ws=%s hook=%s",
            ws.id[:8] if ws.id else "",
            hook_name,
            exc_info=True,
        )


def _make_dispatch_attempt(
    ws: Workstream,
    cfg: SessionEndpointConfig,
    ui: Any,
    *,
    message: str,
    resolved_atts: list[Any],
    ordered_taken: list[str],
    send_id: str,
    acting_uid: str,
    client_send_id: str = "",
    defer_fidelity: bool = False,
) -> Callable[[ChatSession], tuple[bool, dict[str, Any]]]:
    """Build one atomic queue-or-spawn attempt bound to ONE session capture.

    The single dispatch implementation shared by the /send route's
    immediate path and :func:`_drain_pending_sends` — session re-capture,
    the cross-user and attachment queue guards, ``send_id`` threading (the
    queue path reuses it as ``queue_msg_id`` so the client's DELETE targets
    one id either way), and the spawn-path metrics all live here, once.
    Callers re-capture ``ws.session`` before every attempt and pass it in,
    so a dispatch never reaches a session the slot no longer holds.

    ``queue_outcome`` (second element of the return) is written only
    when the dispatcher takes the live-worker reuse path; empty after a
    fresh-spawn dispatch.

    ``defer_fidelity=True`` marks a deferred entry's attempt: it was
    answered "queued" under the full-fidelity defer contract, so the
    interjection fallback — which truncates at ``queue_message``'s cap
    (``workstream.INTERJECTION_CAP_CHARS``) and cannot carry
    attachments — is refused for
    oversized or attachment-bearing entries (the drain waits for the
    slot and retries into the fresh-spawn arm instead).  The refusal
    happens inside the enqueue callback, under the same ``ws._lock``
    acquisition as the queue-vs-spawn decision, so a turn claiming the
    slot between the drain's poll and this dispatch can never route the
    entry into truncation.
    """
    import threading

    from turnstone.core import session_worker
    from turnstone.core.session import (
        AttachmentsNotQueueableError,
        CrossUserInterjectionError,
        GenerationCancelled,
    )

    def attempt(session: ChatSession) -> tuple[bool, dict[str, Any]]:
        queue_outcome: dict[str, Any] = {}

        def _enqueue() -> None:
            # Runs under ``ws._lock`` (session_worker.send calls it inside
            # the same acquisition that reads _worker_running), so this
            # worker_kind read cannot race the spawn write.  A command
            # window must NEVER reach queue_message — its cap and
            # cross-user guard are turn semantics — so report it and let
            # the route defer (or the drain re-park).
            if ws.worker_kind == "command":
                queue_outcome["rejected"] = "command_window"
                return
            # Measures the RAW message while queue_message caps the
            # post-!!!-strip CLEANED text — deliberate: parse_priority
            # only strips, so raw >= cleaned and the raw measure can
            # only ever OVER-refuse (a borderline fold-in costs one
            # full-fidelity fresh spawn, never a truncation); measuring
            # cleaned here would run parse_priority twice per dispatch
            # for zero safety gain.
            if defer_fidelity and (resolved_atts or len(message) > INTERJECTION_CAP_CHARS):
                queue_outcome["rejected"] = "defer_full_fidelity"
                return
            admission = session_worker.claimed_slot_queue_admission(ws, acting_uid)
            if admission is None:
                queue_outcome["rejected"] = "cross_user_interjection"
                return
            _claimed, queue_kwargs = admission
            try:
                queue_kwargs.update(
                    {
                        "attachment_ids": list(ordered_taken),
                        "queue_msg_id": send_id or None,
                    }
                )
                if client_send_id:
                    queue_kwargs["client_send_id"] = client_send_id
                cleaned, priority, msg_id = session.queue_message(message, **queue_kwargs)
            except AttachmentsNotQueueableError:
                queue_outcome["rejected"] = "attachments_busy"
                return
            except CrossUserInterjectionError:
                # A different authenticated participant tried to interject
                # into someone else's in-flight turn; folding it in would
                # borrow the initiator's credentials and misattribute the
                # message.  Reject so they resend as a fresh turn once the
                # worker idles (the drain instead waits and re-attempts).
                queue_outcome["rejected"] = "cross_user_interjection"
                return
            queue_outcome["cleaned"] = cleaned
            queue_outcome["priority"] = priority
            queue_outcome["msg_id"] = msg_id

        def _before_spawn() -> bool:
            if session_worker.foreign_queue_conflict(session, acting_uid):
                queue_outcome["rejected"] = "cross_user_interjection"
                return False
            return True

        def _run() -> None:
            me = threading.current_thread()
            try:
                kwargs: dict[str, Any] = {}
                if resolved_atts:
                    kwargs["attachments"] = resolved_atts
                if send_id:
                    kwargs["send_id"] = send_id
                if client_send_id:
                    kwargs["client_send_ids"] = (client_send_id,)
                # Fresh turn: rebind per-user MCP credentials to the
                # authenticated sender. Bound here (not via a send()
                # kwarg) so per-kind session stubs with explicit send
                # signatures keep working; getattr-guarded for the same
                # reason. The queue path above never rebinds.
                bind = getattr(session, "bind_acting_user", None)
                if acting_uid and callable(bind):
                    bind(acting_uid)
                session.send(message, **kwargs)
            except GenerationCancelled:
                # Safety net — send() normally handles this internally.
                # If this thread was force-abandoned, ws.worker_thread
                # was set to None — don't emit spurious events.
                if ws.worker_thread is me:
                    _emit_send_ui(ws, ui, "on_stream_end")
                    _emit_send_ui(ws, ui, "on_state_change", "idle")
            except Exception:
                # Undrained staged uploads aren't locked (the buffer is a
                # peek, not a reservation) — they expire on the buffer TTL
                # — so the only cleanup owed here is the UI streaming
                # hook: ``session.send()`` already fired ``on_error``
                # (with sanitized text), persisted ``last_error``, and
                # emitted ``state='error'`` via
                # :meth:`ChatSession._record_fatal_error` before
                # re-raising.
                if ws.worker_thread is me:
                    _emit_send_ui(ws, ui, "on_stream_end")

        ok = session_worker.send(
            ws,
            enqueue=_enqueue,
            run=_run,
            expected_session=session,
            before_spawn=_before_spawn,
            thread_name=f"send-worker-{ws.id[:8]}",
            principal_id=acting_uid,
        )
        if ok and not queue_outcome and cfg.spawn_metrics is not None:
            # Fresh spawn — the kind's per-turn metrics fire exactly once,
            # from the shared attempt so the drain's dispatches count too.
            try:
                cfg.spawn_metrics(ui)
            except Exception:
                log.debug(
                    "ws.send.spawn_metrics_failed ws=%s",
                    ws.id[:8] if ws.id else "",
                    exc_info=True,
                )
        if ok and defer_fidelity and "rejected" not in queue_outcome and cfg.emit_message_queued:
            # A deferred entry actually dispatched — the settle signal the
            # panes' queued chips wait on (the busy→idle sweep skips
            # deferred chips: "idle ⇒ drained" is untrue for them).  Lives
            # HERE, not in the drain, which is endpoint-agnostic by design:
            # this arm has ``cfg``/``ui`` in scope and fires for BOTH
            # dispatch shapes.  ``folded`` marks the interjection fold-in
            # (non-empty outcome): the message moved to the live turn's
            # queue where DELETE still genuinely removes it, so the client
            # clears only its deferred flag and lets the chip resume the
            # normal interjection lifecycle — a flat promote there would
            # strip the ✕ while retraction is still honored.  Pane-tier
            # like ``message_queued`` (not SDK-typed); best-effort via
            # _emit_send_ui — an emission failure must not look like a
            # dispatch failure (the drain would re-insert and DOUBLE-send).
            event: dict[str, Any] = {"type": "message_dispatched", "msg_id": send_id}
            if queue_outcome:
                event["folded"] = True
            _emit_send_ui(ws, ui, "_enqueue", event)
        return ok, queue_outcome

    return attempt


def _drain_pending_sends(ws: Workstream) -> None:
    """Dispatch a workstream's deferred sends once its command window closes.

    Per-workstream single-flight (``ws._pending_drain``), started by the
    /send route when it defers an entry and run on a small daemon thread
    (the dispatch machinery is synchronous and thread-shaped like every
    other worker here, and a thread's lifetime is independent of any
    event loop's — the request loop owes this drain nothing once the
    route has answered).  It owns the waiting the parked POST used to do
    — but server-side, so a client timeout or abort can no longer become
    message loss.  Entries dispatch in arrival order via their prebuilt
    attempt closures, re-capturing ``ws.session`` per attempt.

    Terminal outcomes per entry: dispatched (fresh spawn — or, for a
    queue-shaped entry, the interjection fallback into a live turn,
    msg_id preserved so the client's DELETE still targets it),
    retracted (dismissed before dispatch), or dropped because the
    workstream closed.  There is deliberately no give-up bound: an entry
    acknowledged "queued" is never silently dropped while the workstream
    lives — rejections wait for the slot to free and retry into the
    fresh-spawn arm.

    Claim discipline: an entry is popped under ``ws._lock`` immediately
    before its dispatch attempt and re-inserted at head on ANY
    non-dispatch outcome — rejection or a crash inside the attempt — so
    the DELETE fall-through (which marks only in-list entries) can never
    "remove" a message whose dispatch already left the station, and the
    :class:`_PendingSend` invariant (drain not alive ⇒ nothing claimed)
    holds on every exit path.  A claimed entry answers ``not_found``
    ("already sent"), which its eventual dispatch makes true.

    Clean-exit wake backstop: the drain's retirement is the moment the
    /send order barrier clears, and a list that empties by RETRACTION
    never runs a deferred turn — so no worker exit would ever re-run the
    wake gate that yielded to us (see the pending-sends yield in
    :func:`~turnstone.core.idle_nudge_watcher.wake_workstream_if_pending`).
    Re-running the gate here, outside ``ws._lock`` (session_worker's
    exit-backstop discipline), closes that strand; when entries DID
    dispatch, it's a cheap no-op re-check after the last turn's own exit
    backstop.
    """
    # Function-local imports (file style): ``threading`` is NEEDED here —
    # the module-top import is TYPE_CHECKING-only, and the except arm's
    # identity guard below would otherwise NameError at runtime inside
    # the last-resort handler (masking the original exception and leaving
    # the slot permanently held — the exact wedge the handler prevents);
    # mypy can't catch that because the type-only import satisfies it.
    import threading
    import time

    from turnstone.core.idle_nudge_watcher import wake_workstream_if_pending

    clean_exit = False
    try:
        while True:
            with ws._lock:
                pending = ws._pending_sends
                while pending and pending[0].retracted:
                    pending.pop(0)
                if ws._closed:
                    if pending:
                        log.warning(
                            "ws.send.pending_dropped_on_close ws=%s count=%d",
                            ws.id[:8],
                            len(pending),
                        )
                        pending.clear()
                    ws._pending_drain = None
                    return
                if not pending:
                    ws._pending_drain = None
                    clean_exit = True
                    break  # clean exit — wake backstop AFTER the try block
                entry = pending[0]
            if ws._worker_running and ws.worker_kind == "command":
                # The park, relocated server-side: the poll cadence
                # matches the old request-handler loop's.
                time.sleep(0.25)
                continue
            session_now = ws.session
            if session_now is None:
                # Mid-swap / partial-construction gap; the loop-top close
                # check terminates this if it's a close in progress.
                time.sleep(0.25)
                continue
            claimed = False
            try:
                with ws._lock:
                    if not ws._pending_sends or ws._pending_sends[0] is not entry:
                        continue  # list reshaped under us — re-evaluate
                    if entry.retracted:
                        ws._pending_sends.pop(0)
                        continue
                    ws._pending_sends.pop(0)  # claim
                    claimed = True
                ok, outcome = entry.attempt(session_now)
            except Exception:
                # An entry acknowledged "queued" must never be eaten by a
                # crash (Thread.start under thread exhaustion, MemoryError
                # in the dispatch path): restore the claim, back off, and
                # retry — the docstring's no-give-up contract.  ``claimed``
                # gates the re-insert so a claim-section failure can't
                # duplicate the head entry.
                log.exception(
                    "ws.send.pending_dispatch_crashed ws=%s msg_id=%s — entry retained",
                    ws.id[:8] if ws.id else "",
                    entry.msg_id,
                )
                if claimed:
                    with ws._lock:
                        ws._pending_sends.insert(0, entry)
                time.sleep(1.0)
                continue
            if not ok or outcome.get("rejected") in (
                "command_window",
                "defer_full_fidelity",
                "attachments_busy",
                "cross_user_interjection",
            ):
                # Window re-claimed between the poll and the dispatch, a
                # live turn holds the slot against a full-fidelity entry,
                # the interjection queue is saturated
                # (session_worker.send → False on queue.Full), or the ws
                # closed (resolved at the loop top).  Unclaim, pace, wait.
                with ws._lock:
                    ws._pending_sends.insert(0, entry)
                time.sleep(0.25)
                if outcome.get("rejected") != "command_window":
                    # Every non-window rejection is stable for the CURRENT
                    # worker (cross-user / attachments / full-fidelity are
                    # per-turn structural; queue.Full clears only at the
                    # turn's drain seams and the entry is already acked, so
                    # turn-bounded delay is contract-legal) — wait on the
                    # cheap flags instead of re-running the full dispatch
                    # machinery against ``ws._lock`` at 4 Hz for the length
                    # of a turn.  Lockless reads: DELETE only MARKS
                    # ``retracted`` (the loop-top purge under the lock is
                    # authoritative), a ``worker_kind`` flip to "command"
                    # exits into the window arm above, and force-cancel's
                    # flag-clear releases this exactly as it released the
                    # old park.  One dispatch attempt per slot-state change.
                    while (
                        ws._worker_running
                        and ws.worker_kind != "command"
                        and not entry.retracted
                        and not ws._closed
                    ):
                        time.sleep(0.25)
                continue
            # Dispatched: fresh spawn (empty outcome) or interjection
            # fallback (msg_id preserved) — this entry is done.  The
            # settle event (message_dispatched) fired inside the attempt.
    except Exception:
        # Never die holding the single-flight slot — a wedged drain would
        # strand every future deferred send for this workstream.  With the
        # per-iteration handler above, reaching here means the loop
        # machinery itself failed; entries stay on the list and the
        # route's barrier arm re-ensures a drain on the next /send
        # (deliberately NO successor spawn here: Thread.start fails under
        # the same exhaustion that gets you here, and the route staying
        # the single spawn site is what makes single-flight structural).
        log.exception("ws.send.pending_drain_failed ws=%s", ws.id[:8] if ws.id else "")
        with ws._lock:
            # Identity-guarded, like every sibling exit seam: on paths
            # that already RELEASED the slot before raising, an
            # unconditional clear here would null a SUCCESSOR drain's
            # live registration (two drains servicing one list — FIFO
            # inversion, and the barrier reads inactive while the
            # survivor holds a claimed entry).  The guard makes any
            # future post-release statement inside the try safe by
            # construction.
            if ws._pending_drain is threading.current_thread():
                ws._pending_drain = None
        return
    # Clean-exit wake backstop — AFTER the try/except, deliberately: this
    # runs once the drain has already retired its slot, so a raise out of
    # the wake (session_worker.send re-raises Thread.start failures) must
    # not reach the last-resort handler above and mutate state this
    # thread no longer owns.  Own guard, mirroring _retry_pending_wake's
    # discipline around the same gate.  Not run on the closed arm (the
    # workstream is torn down) nor after the except (entries remain, the
    # barrier still holds — the gate would just yield).
    if clean_exit:
        try:
            wake_workstream_if_pending(ws, trigger="drain-exit")
        except Exception:
            log.warning(
                "ws.send.drain_exit_wake_failed ws=%s", ws.id[:8] if ws.id else "", exc_info=True
            )


def make_send_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``POST {prefix}/{ws_id}/send`` — message dispatch.

    Resolves any attachment ids the request carries from the per-node upload
    buffer (a peek — the bytes stay buffered for a retry if the queue rejects
    the turn), captures a ``send_id`` tracking token, then dispatches via
    :func:`turnstone.core.session_worker.send` (atomic spawn-or-enqueue under
    ``ws._lock``). The committing ``send`` drains the buffer and writes the
    bytes content-addressed; no reservation is taken or released.

    Capability flags on ``cfg`` toggle the kind-specific behaviour:

    - ``supports_attachments``: when ``False``, the entire
      attachment-resolution block (buffer peek + scope-check)
      short-circuits and any ``attachment_ids`` in the body are
      silently ignored — no resolution, no error. Both kinds wire
      ``True`` post-P1.5; the flag exists so a kind that hasn't
      lit up its UI surface yet can defer.
    - ``spawn_metrics``: when set, fires once on the spawn path with
      ``(ui)``. Interactive wires its WebUI per-conversation counters
      here; coord wires its per-UI-counter analog.
    - ``emit_message_queued``: when ``True``, the queue-reuse path
      pushes a ``message_queued`` event onto the listener queue.

    Response shape (both kinds, P1.5 onwards). Every successful
    response carries ``attached_ids`` and ``dropped_attachment_ids``
    (empty lists when no attachments are involved), so SDK
    consumers don't have to branch on whether the request had
    attachments:

    - 200 ``{"status": "ok", "attached_ids", "dropped_attachment_ids"}``
      — fresh worker spawned. ``attached_ids`` is the subset of
      requested attachments that landed (may be a strict subset on
      reservation race losses).
    - 200 ``{"status": "queued", "priority", "msg_id", "attached_ids",
      "dropped_attachment_ids"}`` — reused live worker (queued for
      injection at the next tool-result seam), OR — with ``"deferred":
      true`` — parked on ``ws._pending_sends`` (a slash-command window
      holds the slot, or earlier deferred sends hold the order barrier)
      and dispatched full-fidelity by :func:`_drain_pending_sends` when
      the slot frees — see :class:`_PendingSend` for the durability
      contract.  ``DELETE {prefix}/{ws_id}/send`` with the ``msg_id``
      retracts either kind before dispatch; a deferred dispatch also
      emits the pane-tier ``message_dispatched`` settle event (see
      :func:`_make_dispatch_attempt`).
    - 200 ``{"status": "queue_full", "attached_ids",
      "dropped_attachment_ids"}`` — the send was refused with
      retry-shortly semantics: the live worker's interjection queue is
      at capacity, the deferred-send list hit its saturation bound
      (``PENDING_SENDS_MAX`` — the shared backpressure bound), or the
      drain thread could not be started under resource exhaustion (the
      entry is rolled back, never phantom-parked). Reservations
      released; caller should retry. The ``attached_ids`` list is
      always empty here (the dispatch didn't take ownership of any
      reservations).
    - 4xx / 500 — auth / not-found / no-session per the usual
      :class:`SessionEndpointConfig` semantics.
    """
    import asyncio
    import uuid

    from turnstone.core.tool_advisory import parse_priority
    from turnstone.core.web_helpers import auth_user_id, read_json_or_400

    async def send(request: Request) -> Response:
        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)

        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body

        ws_id = request.path_params.get("ws_id", "")
        message = (body.get("message") or "").strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        raw_client_send_id = body.get("client_send_id")
        if raw_client_send_id is None:
            client_send_id = ""
        elif not isinstance(raw_client_send_id, str) or not _CLIENT_SEND_ID_RE.fullmatch(
            raw_client_send_id
        ):
            return JSONResponse(
                {"error": "client_send_id must match [A-Za-z0-9_-]{1,128}"},
                status_code=400,
            )
        else:
            client_send_id = raw_client_send_id

        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None:
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        ui = ws.ui
        if ui is None:
            return JSONResponse({"error": "session UI not available"}, status_code=409)

        # The authenticated sender: threaded into the fresh-turn dispatch
        # below so per-user MCP credentials follow whoever is actually
        # driving a shared workstream. Deliberately NOT applied on the
        # live-worker queue path — an interjection folds into the current
        # turn under the initiator's identity (no mid-turn credential
        # switch); the next fresh turn rebinds.
        acting_uid = auth_user_id(request)

        # ----- Attachment resolution (from the per-node upload buffer) -----
        send_id = ""
        requested_ids: list[str] = []
        ordered_taken: list[str] = []
        taken_set: set[str] = set()
        resolved_atts: list[Any] = []
        attach_user_id = ""

        if cfg.supports_attachments:
            from turnstone.core.attachment_buffer import get_attachment_buffer
            from turnstone.core.attachments import resolve_staged_attachments

            if cfg.attachment_owner_resolver is None:
                # Mis-wired config — the resolver is mandatory when
                # attachments are enabled. Fail loudly rather than
                # silently filing under the wrong owner.
                return JSONResponse({"error": "attachment_owner_resolver missing"}, status_code=500)
            attach_user_id, owner_err = await asyncio.to_thread(
                cfg.attachment_owner_resolver, request, ws_id, mgr
            )
            if owner_err is not None:
                return owner_err

            send_id = uuid.uuid4().hex
            raw_ids = body.get("attachment_ids")
            if raw_ids is None:
                # Auto-consume: every pending (staged) upload for this caller,
                # in stage order.
                buffer = get_attachment_buffer()
                requested_ids = [
                    s.attachment_id for s in buffer.list_for(ws_id=ws_id, user_id=attach_user_id)
                ]
            elif isinstance(raw_ids, list) and raw_ids:
                requested_ids = [str(x) for x in raw_ids if x]

            # Peek (not drain): the bytes stay buffered so an attachment-bearing
            # turn the queue rejects can still be retried; the committing
            # ``send`` drains them at write time.  ``resolved`` carries the
            # bytes the session persists content-addressed.
            resolved_atts, ordered_taken, _dropped_resolve = resolve_staged_attachments(
                requested_ids, ws_id, attach_user_id
            )
            taken_set = set(ordered_taken)

        # If a cancel was just issued, briefly poll for the worker to
        # exit before dispatching — avoids spawning into a stale
        # worker. ``_worker_running`` flips False under ws._lock when
        # the thread reaches its finally block (same gate the
        # dispatcher uses). Async sleep keeps the event loop free.
        if ws._worker_running and ws.session and ws.session._cancel_event.is_set():
            for _ in range(30):  # up to 3s in 100ms steps
                await asyncio.sleep(0.1)
                if not ws._worker_running:
                    break

        # Defer-and-drain.  While a slash-command worker holds the slot (a
        # manual /compact can hold it for MINUTES), a send must not take
        # the interjection-queue path — its INTERJECTION_CAP_CHARS cap and
        # cross-user guard are mid-TURN semantics.  Instead
        # of parking THIS request until the window closes (which encoded
        # "client disconnected" as "message retracted" — deterministic
        # message loss for every bounded caller: the coordinator client
        # and console proxy time out at 30s, and the web composers' long
        # abort bound raced the compaction card), the send is answered
        # "queued" immediately and registered on ``ws._pending_sends``;
        # the per-workstream drain thread dispatches it full-fidelity when
        # the window closes.  Dismissal is the same DELETE /send
        # {msg_id} the interjection queue uses — server-confirmed, no
        # POST-abort side channel.
        #
        # Two triggers share ``_defer_send`` below: the command-window
        # rejection (the attempt's enqueue closure reports it), and the
        # ORDER BARRIER — once entries are pending (or a claimed entry's
        # dispatch is in flight: the drain-alive term, backed by the
        # _PendingSend invariant), the pending list is the order
        # authority, and a fresh send lines up behind it instead of
        # overtaking messages already acknowledged "queued".  The barrier
        # check and the append happen under ONE ``ws._lock`` acquisition —
        # ws._lock is not reentrant and session_worker.send takes it, so
        # the lock is always released before any dispatch attempt; the
        # command-window trigger re-acquires for its append, which is safe
        # because that rejection was reported under the lock the attempt
        # itself held.
        def _queue_full_response() -> Response:
            # Shared refusal shape (see the not-ok arm below for the
            # rationale): retry-shortly semantics, no ownership taken.
            return JSONResponse(
                {
                    "status": "queue_full",
                    "attached_ids": [],
                    "dropped_attachment_ids": list(requested_ids),
                }
            )

        def _defer_send(*, require_barrier: bool) -> Response | None:
            with ws._lock:
                # Probe FIRST, before constructing anything: in the
                # overwhelmingly common no-barrier case this costs two
                # field reads instead of a discarded closure tree +
                # parse_priority per ordinary send.
                if require_barrier and not ws.send_barrier_active():
                    return None  # no barrier — caller dispatches directly
                if ws._closed:
                    # Mirror the dispatch-refusal 404 below: a "queued"
                    # answer for a workstream whose next resolution 404s
                    # would promise a dispatch that can never happen.
                    return JSONResponse({"error": cfg.not_found_label}, status_code=404)
                if len(ws._pending_sends) >= PENDING_SENDS_MAX:
                    # Saturation backpressure — the SHARED bound
                    # (workstream.PENDING_SENDS_MAX, which the
                    # interjection queue's _QUEUE_MAX aliases): without
                    # a bound, each acked entry pins its message text
                    # plus materialized attachment bytes for a whole
                    # command window and then costs one unattended turn
                    # — an automated caller could OOM the node with 200s.
                    # len() deliberately counts retract-marked husks
                    # awaiting the drain's loop-top purge (DELETE only
                    # marks): a live-only count would let park/retract
                    # churn re-open the unbounded-growth hole.  Transient
                    # over-refusal self-heals at the next purge.
                    return _queue_full_response()
                # ``send_id`` is minted only when attachments are enabled
                # — the deferred entry needs a truthy id regardless: it
                # is the client's dismiss/bind handle and the drain's
                # queue_msg_id/send_id thread.  Constructed INSIDE the
                # lock: closure creation is microsecond-cheap (the same
                # argument session_worker.send makes for Thread()), and
                # it keeps probe→append atomic.
                pending_msg_id = send_id or uuid.uuid4().hex
                cleaned_display, pending_priority = parse_priority(message)
                entry = _PendingSend(
                    msg_id=pending_msg_id,
                    attempt=_make_dispatch_attempt(
                        ws,
                        cfg,
                        ui,
                        message=message,
                        resolved_atts=resolved_atts,
                        ordered_taken=ordered_taken,
                        send_id=pending_msg_id,
                        acting_uid=acting_uid,
                        client_send_id=client_send_id,
                        defer_fidelity=True,
                    ),
                )
                ws._pending_sends.append(entry)
                drain = ws._pending_drain
                if drain is None or not drain.is_alive():
                    # Single drain-spawn site — also the recovery path
                    # for a drain that died in its last-resort handler.
                    # ``t.start()`` stays INSIDE this lock acquisition,
                    # deliberately unlike session_worker.send's
                    # outside-lock start (d3028234): that site's readers
                    # gate on the ``_worker_running`` flag, which is
                    # valid before start — this slot's only liveness
                    # signal is ``Thread.is_alive()``, which reads False
                    # for a constructed-but-unstarted thread, so an
                    # outside-lock start would let a concurrent defer's
                    # eligibility check see the pending drain as dead
                    # and spawn a SECOND dispatcher (FIFO inversion; the
                    # drain's exit slot-clears are single-flight-only).
                    # Holding the lock through start makes that state
                    # unobservable and keeps single-flight structural;
                    # the cost is thread-spawn latency (~100µs) on a
                    # cold path.
                    t = _make_drain_thread(ws)
                    ws._pending_drain = t
                    try:
                        t.start()
                    except Exception:
                        # Thread creation failed (exhaustion,
                        # MemoryError).  Roll back BOTH writes — the
                        # lock was held throughout, so the entry is
                        # provably the tail and the slot is provably
                        # ``t`` — and refuse with queue_full: the SDK's
                        # existing retry-shortly vocabulary.  Never a
                        # 500 after registration (a phantom entry the
                        # client can't retract that dispatches later as
                        # a duplicate), and never a queued ack (it would
                        # promise a dispatch whose only revival trigger
                        # is a FUTURE send).  Entries acked by earlier
                        # successful defers stay parked under the
                        # next-send-re-ensures policy — no respawn
                        # attempt here under the same exhaustion that
                        # just failed.
                        ws._pending_sends.pop()
                        ws._pending_drain = None
                        log.exception(
                            "ws.send.pending_drain_spawn_failed ws=%s — send refused",
                            ws.id[:8],
                        )
                        return _queue_full_response()
            # Best-effort ack event — a raising UI hook must not convert
            # an ACCEPTED deferred send into a 500 (the client would
            # retry and deliver twice); same never-mask-acceptance rule
            # as message_dispatched.
            if cfg.emit_message_queued:
                _emit_send_ui(
                    ws,
                    ui,
                    "_enqueue",
                    {
                        "type": "message_queued",
                        "message": cleaned_display,
                        "priority": pending_priority,
                        "msg_id": pending_msg_id,
                        **({"sender": acting_uid} if acting_uid else {}),
                        **({"client_send_id": client_send_id} if client_send_id else {}),
                    },
                )
            return JSONResponse(
                {
                    "status": "queued",
                    # Parked on ws._pending_sends, NOT in a live turn's
                    # interjection queue: the panes keep the chip's ✕ past
                    # the busy→idle edge until message_dispatched settles
                    # it.  See SendResponse for the SDK-facing contract.
                    "deferred": True,
                    "priority": pending_priority,
                    "msg_id": pending_msg_id,
                    "attached_ids": list(ordered_taken),
                    "dropped_attachment_ids": [
                        aid for aid in requested_ids if aid not in taken_set
                    ],
                }
            )

        barrier_resp = _defer_send(require_barrier=True)
        if barrier_resp is not None:
            return barrier_resp

        attempt = _make_dispatch_attempt(
            ws,
            cfg,
            ui,
            message=message,
            resolved_atts=resolved_atts,
            ordered_taken=ordered_taken,
            send_id=send_id,
            acting_uid=acting_uid,
            client_send_id=client_send_id,
        )
        session_now = ws.session
        if session_now is None:
            return JSONResponse({"error": "No session"}, status_code=500)
        ok, queue_outcome = attempt(session_now)
        if queue_outcome.get("rejected") == "command_window":
            window_resp = _defer_send(require_barrier=False)
            if window_resp is None:  # unreachable: only the barrier probe returns None
                return JSONResponse({"error": "defer failed"}, status_code=500)
            return window_resp
        if queue_outcome.get("rejected") == "cross_user_interjection":
            # A different participant tried to interject into someone else's
            # in-flight turn or to claim a fresh turn while that participant's
            # persistence-failure-retained input still awaits delivery.
            return JSONResponse(
                {
                    "status": "cross_user_interjection",
                    "error": (
                        "Another participant's turn is in progress. Wait for it "
                        "to finish, then send your message."
                    ),
                    "attached_ids": [],
                    "dropped_attachment_ids": list(requested_ids),
                },
                status_code=409,
            )

        if not ok:
            if ws._closed or getattr(session_now, "_queue_closed", False) is True:
                # ``send`` refused because the workstream closed between our
                # resolution and the dispatch, or is a sub-agent that closes
                # now that its work is done — a ``queue_full`` here would
                # tell the client to retry a workstream whose very next
                # resolution 404s.  Mirror the resolution miss instead.
                return JSONResponse({"error": cfg.not_found_label}, status_code=404)
            # queue.Full or session-disappeared race — surface as
            # queue_full so clients retry rather than 500.  ``attached_ids``
            # is always empty on this path (the dispatch never took
            # ownership); the empty arrays preserve the response-shape
            # guarantee so SDK consumers don't branch on status.
            return _queue_full_response()

        if queue_outcome.get("rejected") == "attachments_busy":
            # Attachments can't ride a queued user turn (see
            # AttachmentsNotQueueableError for the role-ordering reason).
            # The staged uploads stay in the buffer (peek, not drain) so the
            # client can hold the file and retry once the worker idles.
            return JSONResponse(
                {
                    "status": "attachments_busy",
                    "attached_ids": [],
                    "dropped_attachment_ids": list(requested_ids),
                }
            )

        dropped = [aid for aid in requested_ids if aid not in taken_set]
        if queue_outcome:
            # Reused a live worker; ``queue_message`` succeeded.  Best-
            # effort like the defer arm's ack: the message is already
            # accepted, so a raising UI hook must not 500 this into a
            # client retry (duplicate delivery).
            if cfg.emit_message_queued:
                _emit_send_ui(
                    ws,
                    ui,
                    "_enqueue",
                    {
                        "type": "message_queued",
                        "message": queue_outcome["cleaned"],
                        "priority": queue_outcome["priority"],
                        "msg_id": queue_outcome["msg_id"],
                        **({"sender": acting_uid} if acting_uid else {}),
                        **({"client_send_id": client_send_id} if client_send_id else {}),
                    },
                )
            return JSONResponse(
                {
                    "status": "queued",
                    "priority": queue_outcome["priority"],
                    "msg_id": queue_outcome["msg_id"],
                    "attached_ids": list(ordered_taken),
                    "dropped_attachment_ids": dropped,
                }
            )

        # Spawned a fresh worker — the kind's per-turn metrics fired inside
        # the shared attempt (see _make_dispatch_attempt), where the drain
        # task's dispatches fire them too.
        return JSONResponse(
            {
                "status": "ok",
                "attached_ids": list(ordered_taken),
                "dropped_attachment_ids": dropped,
            }
        )

    return send


def make_attachment_handlers(cfg: SessionEndpointConfig) -> AttachmentHandlers:
    """Lifted bodies for the four per-workstream attachment endpoints.

    Both kinds share the storage layer
    (:mod:`turnstone.core.memory` calls are kind-agnostic) and the
    same per-(``ws_id``, ``user_id``) scope semantics. Differences
    factor into ``cfg.permission_gate`` (auth) and
    ``cfg.attachment_owner_resolver`` (scope + 404 mask).

    ``cfg.supports_attachments`` is checked at registration time —
    callers should only invoke this factory when it's ``True``. The
    factory still returns four working handlers if you call it
    otherwise; they'll just no-op-with-500 when
    ``attachment_owner_resolver`` is unset.
    """

    async def _gate(request: Request) -> JSONResponse | None:
        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        return None

    async def _resolve_owner(request: Request, ws_id: str) -> tuple[str, JSONResponse | None]:
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return "", err503
        mgr = cast("SessionManager", mgr_opt)
        if cfg.attachment_owner_resolver is None:
            return "", JSONResponse({"error": "attachment_owner_resolver missing"}, status_code=500)
        return await asyncio.to_thread(cfg.attachment_owner_resolver, request, ws_id, mgr)

    async def upload(request: Request) -> Response:
        from turnstone.core.attachment_buffer import get_attachment_buffer
        from turnstone.core.attachments import LARGEST_KIND_SIZE_CAP, gated_upload_content
        from turnstone.core.web_helpers import read_multipart_file_or_400

        # The file-classification policy (sniff order, per-kind caps, allowlists)
        # lives in one place — core.attachments.classify_upload — handed in via
        # the upload-helper hook so the console surface can wire it without
        # depending on the node-side server module.
        if cfg.attachment_helpers is None:
            return JSONResponse({"error": "attachment_helpers missing"}, status_code=500)
        classify = cfg.attachment_helpers.classify_upload
        flatten_gate = cfg.attachment_helpers.flatten_gate

        err_gate = await _gate(request)
        if err_gate is not None:
            return err_gate

        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)

        user_id, err = await _resolve_owner(request, ws_id)
        if err:
            return err

        got = await read_multipart_file_or_400(
            request, field="file", max_bytes=LARGEST_KIND_SIZE_CAP
        )
        if isinstance(got, JSONResponse):
            return got
        filename, claimed_mime, data = got
        if not data:
            return JSONResponse({"error": "Empty file"}, status_code=400)

        # Off the event loop: classifying reads the whole file (the JPEG scan
        # count, for one).
        kind, mime, rejection = await asyncio.to_thread(classify, filename, claimed_mime, data)
        if rejection is not None:
            return JSONResponse(
                {"error": rejection.message, "code": rejection.code},
                status_code=rejection.status,
            )
        assert kind is not None and mime is not None  # success ⟹ both set
        content = await gated_upload_content(kind, data, flatten_gate)

        # Stage in the per-node upload buffer (content-addressed: the id is the
        # content hash, so re-uploading identical bytes is idempotent).  The
        # bytes are written to storage only at send-commit.  No DB write, no
        # per-user cap — the buffer's size/TTL ceilings bound a flood.
        staged = get_attachment_buffer().stage(
            ws_id=ws_id,
            user_id=user_id,
            filename=filename,
            mime_type=mime,
            kind=kind,
            content=content,
        )
        return JSONResponse(
            {
                "attachment_id": staged.attachment_id,
                "filename": staged.filename,
                "mime_type": staged.mime_type,
                "size_bytes": staged.size_bytes,
                "kind": staged.kind,
            }
        )

    async def list_pending(request: Request) -> Response:
        from turnstone.core.attachment_buffer import get_attachment_buffer

        err_gate = await _gate(request)
        if err_gate is not None:
            return err_gate
        ws_id = request.path_params.get("ws_id", "")
        if not ws_id:
            return JSONResponse({"error": "ws_id is required"}, status_code=400)
        user_id, err = await _resolve_owner(request, ws_id)
        if err:
            return err
        # Pending uploads live in the buffer; project to the same wire shape
        # the DB-backed listing used (no content bytes).
        rows = [
            {
                "attachment_id": s.attachment_id,
                "filename": s.filename,
                "mime_type": s.mime_type,
                "size_bytes": s.size_bytes,
                "kind": s.kind,
            }
            for s in get_attachment_buffer().list_for(ws_id=ws_id, user_id=user_id)
        ]
        return JSONResponse({"attachments": rows})

    async def _resolve_served_blob(
        request: Request,
    ) -> tuple[bytes, str, str, str] | Response:
        """Gate + resolve an attachment blob for serving (content or thumbnail).

        Returns ``(body, kind, mime, filename)`` or an error ``Response``.
        Pending (staged) blobs serve from the buffer scoped to the uploader;
        committed blobs serve from the store gated by ownership — the requester
        (already gated to own ``ws_id``) must have a turn whose ref-list names the
        id.  Cross-user / cross-ws / unreferenced → 404 so existence doesn't leak.
        """
        import asyncio

        from turnstone.core.attachment_buffer import get_attachment_buffer
        from turnstone.core.memory import attachment_referenced_in_ws, get_attachment

        err_gate = await _gate(request)
        if err_gate is not None:
            return err_gate
        ws_id = request.path_params.get("ws_id", "")
        attachment_id = request.path_params.get("attachment_id", "")
        if not ws_id or not attachment_id:
            return JSONResponse({"error": "ws_id and attachment_id are required"}, status_code=400)
        user_id, err = await _resolve_owner(request, ws_id)
        if err:
            return err
        staged = get_attachment_buffer().get(attachment_id, ws_id=ws_id, user_id=user_id)
        if staged is not None:
            return (
                staged.content,
                staged.kind,
                staged.mime_type or "application/octet-stream",
                staged.filename or "attachment",
            )
        # Committed-blob gates are sync DB I/O — the ref check is an unbounded
        # ws-scoped LIKE scan (O(turns-in-ws)), so keep it off the event loop.
        row = await asyncio.to_thread(get_attachment, attachment_id)
        if not row or not await asyncio.to_thread(
            attachment_referenced_in_ws, attachment_id, ws_id
        ):
            return JSONResponse({"error": "Not found"}, status_code=404)
        return (
            row.get("content") or b"",
            row.get("kind") or "",
            row.get("mime_type") or "application/octet-stream",
            str(row.get("filename") or "attachment"),
        )

    async def get_content(request: Request) -> Response:
        from turnstone.core.file_responses import file_content_response

        resolved = await _resolve_served_blob(request)
        if not isinstance(resolved, tuple):
            return resolved
        body, kind, stored_mime, filename = resolved
        # Force text/plain for text kinds — avoids same-origin HTML/SVG
        # rendering if a user uploaded an HTML-ish text file.  Images keep their
        # sniffed MIME (allowlist is strict: png/jpeg/gif/webp).
        response_mime = "text/plain; charset=utf-8" if kind == "text" else stored_mime
        return file_content_response(body, response_mime, filename)

    async def get_preview(request: Request) -> Response:
        from turnstone.core.file_responses import file_preview_response

        resolved = await _resolve_served_blob(request)
        if not isinstance(resolved, tuple):
            return resolved
        body, _kind, stored_mime, filename = resolved
        # The stored type renders under the same MIME allowlist and sandbox
        # policy as live files. Preserve this route's existing truthy query
        # flags and error wording; authorization already ran above.
        return file_preview_response(
            body,
            stored_mime,
            filename,
            allow_remote_assets=bool(request.query_params.get("assets")),
            probe=bool(request.query_params.get("probe")),
            unsupported_message="attachment is not previewable",
        )

    async def get_thumbnail(request: Request) -> Response:
        import asyncio

        from starlette.responses import Response as _Response

        from turnstone.core.thumbnails import make_thumbnail

        resolved = await _resolve_served_blob(request)
        if not isinstance(resolved, tuple):
            return resolved
        body, kind, _mime, _filename = resolved
        if kind not in ("image", "pdf"):
            return JSONResponse({"error": "no thumbnail for this attachment kind"}, status_code=415)
        png = await asyncio.to_thread(make_thumbnail, body, kind)
        if png is None:
            return JSONResponse({"error": "thumbnail unavailable"}, status_code=415)
        return _Response(
            png,
            media_type="image/png",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; sandbox",
                "Cache-Control": "private, max-age=300",
            },
        )

    async def delete_(request: Request) -> Response:
        from turnstone.core.attachment_buffer import get_attachment_buffer

        err_gate = await _gate(request)
        if err_gate is not None:
            return err_gate
        ws_id = request.path_params.get("ws_id", "")
        attachment_id = request.path_params.get("attachment_id", "")
        if not ws_id or not attachment_id:
            return JSONResponse({"error": "ws_id and attachment_id are required"}, status_code=400)
        user_id, err = await _resolve_owner(request, ws_id)
        if err:
            return err
        # Only pending (staged) uploads are deletable — a committed blob is
        # owned by the turn that references it and is GC'd by refcount.
        deleted = get_attachment_buffer().discard(attachment_id, ws_id=ws_id, user_id=user_id)
        if not deleted:
            return JSONResponse({"error": "Not found"}, status_code=404)
        return JSONResponse({"status": "deleted"})

    return AttachmentHandlers(
        upload=upload,
        list=list_pending,
        get_content=get_content,
        thumbnail=get_thumbnail,
        preview=get_preview,
        delete=delete_,
    )


def make_dequeue_handler(cfg: SessionEndpointConfig) -> Handler:
    """Lifted body for ``DELETE {prefix}/{ws_id}/send`` — cancel a queued message.

    Removes a previously-queued message identified by ``msg_id`` —
    first from the session's interjection queue, then (fall-through)
    from the workstream's deferred-send list (``ws._pending_sends``,
    sends answered "queued" during a command window).  Returns
    ``status: removed`` when either held the entry and
    ``status: not_found`` otherwise.  Interjection-queued messages
    don't carry attachments (see :class:`AttachmentsNotQueueableError`)
    and a deferred entry's resolved attachments die with it (the staged
    bytes were peeked, not reserved — they expire on the buffer TTL),
    so there's no reservation side-effect to undo here; the client
    surfaces the discarded-attachments consequence to the user.
    """
    from turnstone.core.web_helpers import read_json_or_400

    async def dequeue(request: Request) -> Response:
        import asyncio

        if cfg.permission_gate is not None:
            err = cfg.permission_gate(request)
            if err is not None:
                return err
        mgr_opt, err503 = cfg.manager_lookup(request)
        if err503 is not None:
            return err503
        mgr = cast("SessionManager", mgr_opt)

        body = await read_json_or_400(request)
        if isinstance(body, JSONResponse):
            return body
        msg_id = body.get("msg_id")
        if not msg_id:
            return JSONResponse({"error": "msg_id required"}, status_code=400)

        ws_id = request.path_params.get("ws_id", "")
        if cfg.tenant_check is not None:
            err_tenant = await asyncio.to_thread(cfg.tenant_check, request, ws_id, mgr)
            if err_tenant is not None:
                return err_tenant

        ws = mgr.get(ws_id)
        if ws is None or ws.ui is None:
            # ``ws.ui is None`` mirrors the pre-P1.5 ``_get_ws`` check —
            # a workstream observed during a partial-construction or
            # close window can have no UI; dequeue would otherwise
            # answer for a session whose listener queues are gone.
            return JSONResponse({"error": cfg.not_found_label}, status_code=404)
        if ws.session is None:
            return JSONResponse({"error": "No session"}, status_code=400)
        removed = ws.session.dequeue_message(msg_id)
        if not removed:
            # Fall through to the deferred-send list: a send answered
            # "queued" during a command window lives on the workstream
            # (see _PendingSend), not in the session's interjection
            # queue.  Marked under the same lock the drain claims under,
            # so a retracted entry can never dispatch; an entry the
            # drain already claimed is gone from the list and correctly
            # answers not_found ("already sent" — its dispatch is in
            # flight).
            with ws._lock:
                for entry in ws._pending_sends:
                    if entry.msg_id == msg_id and not entry.retracted:
                        entry.retracted = True
                        removed = True
                        break
        return JSONResponse({"status": "removed" if removed else "not_found"})

    return dequeue
