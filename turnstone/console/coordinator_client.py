"""In-process helper for coordinator workstream tool execs.

A coordinator's ChatSession runs on a worker thread inside
``turnstone-console`` and drives its child workstreams through two
channels:

- **Mutating ops** (``spawn``, ``send``, ``approve``, ``cancel``,
  ``close``, ``delete``) go through the console's own HTTP routing
  proxy (``/v1/api/route/*``).  Sending over HTTP keeps the normal
  middleware stack (auth, rate limit, route pinning) in the loop —
  the coordinator gets no special privileges the proxy can't see.
- **Read ops** (``list_children``, ``inspect``) hit the shared
  storage backend directly because the routing proxy doesn't cover
  list/inspect paths today.  Storage is same-process and same-DB, so
  this is as safe as any other read inside the console.

The client is **synchronous by design** — coordinator tool execs run
on the ChatSession's worker thread, not on the event loop — so it uses
``httpx2.Client`` rather than the async client.  A per-session
:class:`CoordinatorTokenManager` mints short-lived console-audience
JWTs carrying the real user's identity + scopes.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

import httpx2

from turnstone.core.auth import JWT_AUD_CONSOLE, create_jwt
from turnstone.core.http_failures import (
    REQUEST_FAILURES,
    UPSTREAM_NO_REPLY_CODE,
    may_have_reached_server,
)
from turnstone.core.log import get_logger
from turnstone.core.memory import LAST_ERROR_CONFIG_KEY
from turnstone.core.metacognition import (
    TASK_NOTE_MAX,
    TASK_TITLE_MAX,
    sanitize_display,
    task_too_long_message,
    task_unrenderable_message,
)
from turnstone.core.workstream import WorkstreamKind

# ---------------------------------------------------------------------------
# wait_for_workstream constants — module-level so ``turnstone.core.session``
# can import them without reading a class internal (see #12).  The
# ``CoordinatorClient`` ClassVar aliases below are kept so external callers
# that still import via the class surface don't break.
# ---------------------------------------------------------------------------

# Real terminal states for the wait_for_workstream tool — these drive the
# any/all completion condition.  A workstream in one of these states has
# actually finished work the coordinator can observe.
WAIT_REAL_TERMINAL_STATES: frozenset[str] = frozenset({"idle", "error", "closed", "deleted"})

# Reportable terminal states — superset of the real ones, also includes the
# ``not_found`` shape returned for foreign / missing / mid-wait-deleted
# ws_ids.  ``not_found`` is NOT a completion state: the wait loop fails
# fast the moment any polled id reports it (an unobservable member makes
# the requested wait unsatisfiable — see the fail-fast block in
# ``wait_for_workstream``), and the resolved-count summary counts only
# real terminals.  This set's remaining job is the message-sentinel
# branch in the result enrichment: states whose ``message`` is a fixed
# sentinel rather than a storage read.
WAIT_TERMINAL_STATES: frozenset[str] = WAIT_REAL_TERMINAL_STATES | frozenset({"not_found"})

# Hard cap on ws_ids per call.  Polling happens once per ws_id per tick, so a
# runaway list would amplify storage load without giving the model anything
# useful — coordinators rarely fan out past a handful of children at once.
WAIT_MAX_WS_IDS: int = 32

# Cap on the total wait so a stuck child can't pin a coordinator worker
# thread indefinitely.  Coordinators that need a longer wait call
# wait_for_workstream again with the same ws_ids — each call re-arms freshly.
WAIT_MAX_TIMEOUT: float = 600.0

# Maximum ``event.wait`` interval in the bus-driven wait loop.  A long-running stuck child would
# otherwise look dead to an SSE listener because the ``wait_progress`` emission piggybacks on the
# wait loop — capping at 2 s keeps the heartbeat visible without flooding storage.  The pre-bus
# loop polled every 500 ms; 2 s preserves a similar liveness feel while cutting per-listener SSE
# traffic ~4x in the steady-state-quiescent case.  Tunable if profiling shows storage-read
# pressure on state-change wakes.
#
# **Worst-case completion latency**: 2 s.  ``SessionManager.set_state``
# buffers non-ERROR storage writes through ``StateWriter`` (async-flushed
# at ~1 s cadence) while ``emit_state`` fans the event out immediately —
# a bus-driven wake can therefore beat the flusher and read pre-transition
# state on a terminal transition, then re-block on ``event.wait`` until
# the heartbeat cap fires.  Pre-bus the 0.5 s poll bounded this at 0.5 s.
# Going to 2 s is intentional: the 4x SSE-traffic reduction in the
# steady-state-quiescent case outweighs the worst-case latency
# regression on the most common terminal transition, and a model issuing
# a follow-up ``inspect_workstream`` (the pre-bus pattern this tool
# replaces) was already paying multi-second model-turn latency per probe.
WAIT_HEARTBEAT_INTERVAL: float = 2.0

# How many tail messages ``wait_for_workstream`` reads when extracting a
# child's last assistant turn.  The conversation tail almost always
# contains the final assistant message within the last few rows
# (assistant + a handful of tool results); 20 is generous head-room
# without scanning the full history of a long-lived workstream.
_WAIT_MESSAGE_TAIL_LIMIT: int = 20

# What a wait reports when its children's rows or token counts can't be
# read: the wait ends with this error instead of reading the failure as
# children that don't exist or that changed.
_WAIT_READ_FAILED = "the workstreams being waited on could not be read."

# What ``list_nodes`` reports when a node-metadata read fails, in place of
# the storage error, which can quote SQL.
_NODE_METADATA_READ_FAILED = "the node metadata could not be read."

# Sentinel strings used when a terminal state has no usable assistant
# content to return.  Pinned as constants so callers (and tests) can
# rely on the exact text rather than a fuzzed message.  The
# ``NO_RECENT_ASSISTANT`` sentinel is intentionally hedged ("recent")
# rather than absolute — the message walk only looks at the
# ``_WAIT_MESSAGE_TAIL_LIMIT`` row tail, so an assistant turn buried
# beyond that window (e.g. a single burst of >18 parallel tool calls
# followed by an error) would otherwise produce a sentinel that
# falsely claims no output exists at all.
_WAIT_SENTINEL_CLOSED = "(workstream closed)"
_WAIT_SENTINEL_NOT_FOUND = "(no workstream with this id among your children)"
_WAIT_SENTINEL_NO_RECENT_ASSISTANT = "(no recent assistant output)"
# The fit keeps these whole before any other message, so a closed or unknown child never reads as
# a cut message while anything can stay whole.
_WAIT_SENTINELS: frozenset[str] = frozenset(
    {_WAIT_SENTINEL_CLOSED, _WAIT_SENTINEL_NOT_FOUND, _WAIT_SENTINEL_NO_RECENT_ASSISTANT}
)

# A wait result entry's message fields.  The ``wait_ended`` event leaves them out: the children's
# text rides the tool result.
_WAIT_MESSAGE_FIELDS: frozenset[str] = frozenset({"message", "truncated", "message_chars"})

# ---------------------------------------------------------------------------
# Model-supplied workstream-id validation — the coordinator LLM hand-copies
# ws_ids between tool results and tool calls, and models garble long hex
# runs (the canonical incident: a 32-char id whose ``aaa`` run collapsed to
# a single ``a``, leaving a 30-char id no tool could act on, which then
# read back to the model as a dead child).  ws_id arguments are therefore
# validated at the tool boundary:
#
# - a full 32-hex id passes straight through (ownership still enforced by
#   the per-verb guards, at unchanged storage cost);
# - a direct child's exact id of any other shape still resolves (legacy /
#   synthetic ids predate the 32-hex convention);
# - anything else — truncated, garbled, non-hex, or a display name —
#   fails fast with a did-you-mean + a roster of the coordinator's own
#   children, so a garbled id is recoverable in one round-trip.
#
# Near-miss ids are NEVER auto-resolved — a mutating verb must not guess.
# Display names are NOT addresses (they're mutable and non-unique); a ref
# matching a child's name errors with a pointer at the right ws_id.
# Validation and every hint consult ONLY the coordinator's own direct
# children, preserving the no-existence-oracle guarantee for foreign ids.
# ---------------------------------------------------------------------------

# A well-formed ws_id: exactly 32 lowercase hex chars (``uuid4().hex``).
_WS_REF_ID_RE = re.compile(r"^[0-9a-f]{32}$")

# Max Levenshtein distance for a did-you-mean candidate.  The incident
# class (character-run collapse / duplication / single-char typo) sits at
# distance 1-2; unrelated 32-hex ids sit at ~28+, so 3 is generous
# headroom with no false-positive risk in practice.
_WS_REF_SUGGEST_DISTANCE: int = 3

# Children listed inline in an unresolvable-ws_id error.  Enough to
# re-orient the model without flooding the tool result on wide fan-outs;
# the error text points at list_workstreams for the rest.
_WS_REF_ROSTER_CAP: int = 8

# Page size for the validation roster query — far above any practical
# direct-children count, so the exact-match / did-you-mean scans never
# judge against a silently truncated page.
_WS_REF_ROSTER_QUERY_LIMIT: int = 1000

# Did-you-mean candidates surfaced per unresolvable ref.
_WS_REF_SUGGEST_CAP: int = 2

# Echoed-ref clip applied inside error STRINGS — the structured
# ``ws_id`` field carries the full value and the format note reports
# the true length, so the clip only bounds operator-facing text.
# Covers a full 32-hex id with slack.
_WS_REF_ECHO_CLIP: int = 48

# Cap on the assembled top-level ``error`` string when several refs
# fail in one wait call.
_WS_REF_ERROR_TEXT_CAP: int = 2000

# Single source of truth for the task-status vocabulary.  Every status
# MUST be classified here — ``_TASK_STATUSES`` (the validation set) and
# ``TASK_OPEN_STATUSES`` (the idle-tasks nudge trigger set) are both
# derived, so adding a value without deciding whether it counts as
# unfinished work is impossible by construction.  The remaining surfaces
# that cannot derive from Python (``tools/tasks.json``'s enum, the JS
# ``TASK_STATUS_LABELS`` map, the ``.status-*`` CSS rules) are pinned to
# this dict by cross-surface tests, so a new status fails CI until every
# surface knows it.
#
# ``blocked`` and ``needs_user`` are deliberately distinct, and the
# split is the whole point of the second value: ``blocked`` is waiting on
# a dependency the coordinator may be able to clear itself (a build, a
# sibling task, a child still running) — open=False because nudging is
# noise while the dependency stands, but the model owns it.
# ``needs_user`` is waiting on a decision, approval, or grant that
# ONLY the user can make — open=False because nudging there pushes
# the model to guess on a question it correctly escalated, the exact
# failure the idle-tasks nudge exists to prevent.  And beyond the
# trigger set, it is a PARK SIGNAL: any
# ``needs_user`` row suppresses the advice nudge entirely, open tasks
# or not — there is no task graph, so an open task may be gated on
# exactly the question a parked one escalated, and "take the next
# step" is unsafe until the user answers.  The earlier
# fire-on-the-pending-one reading is REVERSED; its silence concern is
# accepted as the cost, carried by the pane's "needs you" chip, with
# the operator's answer as the re-arm.  The park lives in the
# observer (``_has_needs_user``), not in this classification —
# ``needs_user`` stays out of ``TASK_OPEN_STATUSES`` for counting,
# and additionally parks at the fire gate and the drain predicate.
_TASK_STATUS_IS_OPEN: dict[str, bool] = {
    "pending": True,
    "in_progress": True,
    "done": False,
    "blocked": False,
    "needs_user": False,
}
_TASK_STATUSES = frozenset(_TASK_STATUS_IS_OPEN)
TASK_OPEN_STATUSES: frozenset[str] = frozenset(
    status for status, is_open in _TASK_STATUS_IS_OPEN.items() if is_open
)
# Hard cap on tasks per coordinator — the full list is read and re-serialized
# on every mutation, so unbounded growth is both a storage and a tool-output-size
# hazard.  Hitting the cap is an explicit signal to prune done/blocked rows.
_TASKS_MAX = 500
# The title/note caps live in :mod:`turnstone.core.metacognition`
# (``TASK_TITLE_MAX`` / ``TASK_NOTE_MAX``), beside the sanitiser family
# and ``field_str``, because ``ChatSession._prepare_tasks`` enforces them
# early too and a private copy here would let the two layers drift.  The
# reject-don't-truncate rule they carry is stated there, and so is the
# wording of both refusals — ``_prepare_tasks`` speaks the same two
# sentences to the same model, so a literal on this side would be half a
# pair with nothing holding it to the other half.  What stays here is the
# dict shape: the write path answers in ``{"error": ...}``, the prepare
# path in a tool-error turn.


def _too_long_error(field: str, length: int, cap: int) -> dict[str, Any]:
    """The shared reject-don't-truncate error for over-cap task fields.

    One builder for title and note in both ``tasks_add`` and
    ``tasks_update`` so the cap reference and the measure-after-strip
    rule can never drift between the four sites; the sentence itself
    comes from :func:`task_too_long_message`, which the prepare-side
    copy reads too.  Silent truncation is the alternative being refused:
    mutating the coordinator's planning state under its nose masks real
    planning bugs (the model may rely on the value it SENT, not the
    stored one).
    """
    return {"error": task_too_long_message(field, length, cap)}


def _unrenderable_error(field: str, length: int) -> dict[str, Any]:
    """The shared reject for text that sanitises to nothing.

    A value made entirely of characters every operator surface strips
    (C0/C1 controls, zero-width and bidi steering codepoints, Unicode tag
    chars) would store verbatim, render as NOTHING on every operator
    display, and be fed back to the model on every ``tasks(list)`` — and
    from there into the compaction summariser's input and the
    cross-workstream ``recall`` index: an operator-invisible,
    model-visible payload.  Storage stays verbatim for text that renders
    (see the ruling in ``tasks_add``); text that cannot render at all is
    rejected with a hint instead, mirroring ``_too_long_error``'s
    reject-don't-mutate rule.  ``_prepare_tasks`` carries an early
    refusal so the operator is never shown an approval card for a call
    that cannot land; this builder is the authoritative gate, covering
    the HTTP/maintenance callers too, and both read their wording from
    :func:`task_unrenderable_message` so "authoritative" is about which
    layer decides, not about which sentence the model hears.

    The renderability oracle is ``sanitize_display`` at every caller —
    angle brackets do NOT count as unrenderable, because the operator
    surfaces now show them.  A title of ``"<>"`` is therefore storable.
    """
    return {"error": task_unrenderable_message(field, length)}


# Short TTL on the per-ws_id live-inspect cache.  Back-to-back inspect()
# calls in a model's tool loop hit this hot-path; 2s is short enough
# that cached data stays meaningful to a human watching output and long
# enough to bound one stall per child per turn regardless of how many
# inspect calls the model fires.
_LIVE_CACHE_TTL_SECONDS = 2.0


def _levenshtein_capped(a: str, b: str, cap: int) -> int:
    """Levenshtein distance with an early-exit band.

    Returns ``cap + 1`` as soon as the distance provably exceeds ``cap``,
    so did-you-mean scans across a coordinator's children stay cheap per
    candidate instead of O(len^2).  Plain DP otherwise — inputs are short
    (ws_ids are 32 chars) so nothing cleverer is warranted.
    """
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        cur = [j] + [0] * la
        bj = b[j - 1]
        row_best = cur[0]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            cur[i] = min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost)
            row_best = min(row_best, cur[i])
        if row_best > cap:
            return cap + 1
        prev = cur
    return prev[la] if prev[la] <= cap else cap + 1


def _roster_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """The roster an unresolvable-id payload carries, absent when it couldn't be read."""
    return {key: payload[key] for key in ("children", "children_truncated") if key in payload}


def _trim_ws_ref_hint(payload: dict[str, Any]) -> dict[str, Any]:
    """Per-ref entry for wait's ``invalid_ws_ids`` / ``not_found``
    channels — one shared shape: ``{ws_id, error, did_you_mean?}``.
    The children roster is identical across refs in one call, so it
    rides ONCE at the response top level instead of per entry.
    """
    return {key: payload[key] for key in ("ws_id", "error", "did_you_mean") if key in payload}


def _utc_now_iso() -> str:
    """ISO-8601 UTC timestamp with seconds precision.

    Format matches the storage row format used elsewhere in the codebase
    (``YYYY-MM-DDTHH:MM:SS``, no trailing offset) — both sides are UTC by
    convention, kept as bare ISO for visual consistency when an operator
    grep-correlates a task envelope's ``created`` / ``updated`` against a
    workstream row.  No code currently joins or sorts the two together.
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")


class CoordinatorReadError(RuntimeError):
    """A storage read behind a coordinator tool failed.

    Raised by :class:`CoordinatorClient` in place of the storage
    exception, which stays chained as ``__cause__``.  Its message is
    written for the model: the tool reports it as the call's error.
    """


def _read_or_raise[ReadResultT](
    ws_id: str, read: str, what: str, fn: Callable[[], ReadResultT]
) -> ReadResultT:
    """Run one storage read behind a coordinator tool.

    A raise is logged and becomes a :class:`CoordinatorReadError` chained
    from it, whose message is ``what`` followed by the advice to retry, so
    an outage never reaches the model as a missing, empty or zero value.
    """
    try:
        return fn()
    except Exception as exc:
        log.warning("coord_client.read_failed read=%s ws=%s", read, ws_id, exc_info=True)
        raise CoordinatorReadError(f"{what} Retry after storage recovers.") from exc


def load_task_envelope(storage: Any, ws_id: str) -> tuple[dict[str, Any], bool]:
    """Decode the persisted task envelope for ``ws_id``.

    Shared by :class:`CoordinatorClient` (the model-tool write path), the
    coordinator UI's read endpoint, the idle observer and the nudge eval
    (its stimulus and its scorer), so all agree on the schema and
    corruption-tolerant semantics.  Returns ``(envelope, corrupt)``:

    - ``corrupt=False, envelope={"version": 1, "tasks": []}`` — row absent
      or empty.
    - ``corrupt=False, envelope=stored_dict`` — parseable and shape-checks.
    - ``corrupt=True, envelope={"version": 1, "tasks": []}`` — a non-empty
      stored value failed decode / shape check.  Callers that mutate the
      list refuse to overwrite a corrupt blob (preserve for operator
      inspection); the UI read path treats it as an empty envelope.

    A STORAGE READ failure is a separate axis from corruption, and it
    raises: an absorbed failure is indistinguishable from "no tasks", so
    a mutator would save its change over the stored list and the idle
    observer's fire decision could not fail closed on a read it never
    made.  A caller that can answer something better catches the
    exception and chooses that answer itself, as the UI read endpoint
    does with a 503.  Corruption is not a failed read: it still reports
    through the flag in the tuple, never by raising.
    """
    empty: dict[str, Any] = {"version": 1, "tasks": []}
    raw = storage.load_workstream_config(ws_id) or {}
    payload = raw.get("tasks")
    if not payload:
        return empty, False
    try:
        data = json.loads(payload)
    except (TypeError, ValueError, RecursionError):
        # ``RecursionError``: JSON nested too deeply for the parser is as
        # unparseable as malformed JSON, and the read itself succeeded.
        log.warning("tasks.corrupt_envelope ws=%s (unparseable JSON)", ws_id)
        return empty, True
    if not (isinstance(data, dict) and isinstance(data.get("tasks"), list)):
        log.warning("tasks.corrupt_envelope ws=%s (wrong shape)", ws_id)
        return empty, True
    return data, False


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable

    from turnstone.core.child_event_bus import ChildEventBus
    from turnstone.core.storage._protocol import LeaseFence, StorageBackend

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Per-session coordinator JWT
# ---------------------------------------------------------------------------


class CoordinatorTokenManager:
    """Auto-rotating console-audience JWT for a single coordinator session.

    Mints a token with:

    - ``sub`` — the coordinator's real creator ``user_id``.
    - ``scopes`` — the creator's scopes (narrowed in the creator's identity
      already; the coordinator inherits without escalation).
    - ``src`` — ``"coordinator"`` so server-side audit can attribute tool
      calls to a coordinator session.
    - ``aud`` — :data:`JWT_AUD_CONSOLE` because the issued token is
      consumed by the console's own routing-proxy auth middleware.
    - ``coord_ws_id`` — the coordinator session's ``ws_id`` for forensics.

    Thread-safe: :attr:`token` re-mints on demand when the current JWT is
    within the refresh margin of expiry.
    """

    def __init__(
        self,
        user_id: str,
        scopes: frozenset[str],
        permissions: frozenset[str],
        secret: str,
        coord_ws_id: str,
        ttl_seconds: int = 300,
        refresh_margin: float = 0.2,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._user_id = user_id
        self._scopes = scopes
        self._permissions = permissions
        self._secret = secret
        self._coord_ws_id = coord_ws_id
        self._ttl = ttl_seconds
        self._margin = ttl_seconds * refresh_margin
        self._token: str = ""
        self._expires_at: float = 0.0
        self._lock = threading.Lock()

    def _mint(self) -> None:
        self._token = create_jwt(
            user_id=self._user_id,
            scopes=self._scopes,
            source="coordinator",
            secret=self._secret,
            audience=JWT_AUD_CONSOLE,
            permissions=self._permissions,
            expiry_seconds=self._ttl,
            extra_claims={"coord_ws_id": self._coord_ws_id},
        )
        self._expires_at = time.time() + self._ttl
        # Observability — without this, mint races + premature-401
        # diagnostics require ad-hoc logging.  Mirrors the pattern in
        # ServiceTokenManager._mint (turnstone/core/auth.py).
        log.debug(
            "coordinator.token_mint coord_ws_id=%s user=%s ttl=%ds expires_at=%.1f",
            self._coord_ws_id,
            self._user_id,
            self._ttl,
            self._expires_at,
        )

    @property
    def token(self) -> str:
        with self._lock:
            if time.time() >= self._expires_at - self._margin:
                self._mint()
            return self._token


# ---------------------------------------------------------------------------
# Coordinator client
# ---------------------------------------------------------------------------


# URL paths on the console's routing proxy — must match the routes
# registered in turnstone/console/server.py.  Templates with
# ``{ws_id}`` are formatted at call time in ``_post`` (path-keyed
# shape post-#422 legacy URL adapter removal). The legacy body-keyed
# variants (``/v1/api/route/{verb}`` with ws_id in the JSON body)
# were deleted in the URL unification — keep this table aligned with
# what's actually mounted, see ``test_coordinator_client_route_table``
# for the live-route consistency check.
_ROUTE_PATHS: dict[str, str] = {
    "spawn": "/v1/api/route/workstreams/new",
    "send": "/v1/api/route/workstreams/{ws_id}/send",
    "approve": "/v1/api/route/workstreams/{ws_id}/approve",
    "cancel": "/v1/api/route/workstreams/{ws_id}/cancel",
    "rewind": "/v1/api/route/workstreams/{ws_id}/rewind",
    "retry": "/v1/api/route/workstreams/{ws_id}/retry",
    "close": "/v1/api/route/workstreams/{ws_id}/close",
    # ``delete`` is the only surviving body-keyed routing proxy path
    # — it has its own ``route_workstream_delete`` handler instead of
    # going through the generic ``route_proxy``.
    "delete": "/v1/api/route/workstreams/delete",
    # The cascade endpoints live on the console itself (not a node), so
    # the path uses the coordinator ws_id in the URL rather than a
    # routing-proxy prefix.
    "close_all_children": "/v1/api/workstreams/{ws_id}/close_all_children",
}

# The longest wait a refused create is resent after.  A node's rate limiter names 1 or 2
# seconds (``ratelimit.requests_per_second`` is at least 1); a longer wait isn't sat out.
_RESEND_MAX_WAIT_S = 5
# The wait is sat out in slices this many to the second, each one checking for a stop, so a
# Stop or close cuts it short.  Counted rather than timed by the clock.
_RESEND_WAIT_SLICES_PER_S = 10


def _rate_limit_wait(resp: httpx2.Response) -> int | None:
    """The seconds a 429 names in ``Retry-After``, when they're few enough to wait out.

    Only delta-seconds count.  A node at capacity answers a create 429 with no
    ``Retry-After``, so only its rate limiter's refusal comes back with a wait.
    """
    if resp.status_code != 429:
        return None
    value = resp.headers.get("retry-after", "")
    if not (value.isascii() and value.isdigit() and len(value) <= 3):
        return None
    wait = int(value)
    return wait if wait <= _RESEND_MAX_WAIT_S else None


def _wait_unless_stopped(wait: int, stopped: Callable[[], bool]) -> bool:
    """Sit out *wait* seconds unless *stopped* turns true first; True when the wait ran out."""
    for _ in range(wait * _RESEND_WAIT_SLICES_PER_S):
        if stopped():
            return False
        time.sleep(1 / _RESEND_WAIT_SLICES_PER_S)
    return not stopped()


# How long a message the coordinator dispatched may go unstarted before wait and inspect call
# the child ``stalled`` instead of ``starting``.  The child's row shows the turn only once the
# turn loop reports ``thinking``, after the send preamble, which normally takes seconds; the
# model admission wait comes later, so it doesn't count against this.
_DISPATCH_STALL_AFTER_S: float = 120.0

# How long after the dispatch a record lapses, so the child reads as stored again.  Storage
# never shows some records ending: a turn that reported no token usage and whose
# ``thinking`` no wait read, or a message cancelled from elsewhere before it started.  Such a
# child would otherwise stay ``stalled``, and a ``mode='all'`` wait on it could never finish.
_DISPATCH_RECORD_TTL_S: float = 600.0

# Cap on the dispatches one client remembers.  A record ends when storage shows its turn began
# or ended, when the child is closed, cancelled or deleted through the client, or when it
# lapses; the cap bounds the rest by evicting the oldest.
_DISPATCH_RECORD_MAX: int = 512

# The states wait and inspect show for a child whose dispatched message hasn't started.
_DISPATCH_PENDING_STATES: frozenset[str] = frozenset({"starting", "stalled"})


def _stored_state_tokens(
    row: dict[str, Any], tokens_by_wid: dict[str, int], ws_id: str
) -> tuple[str, int]:
    """``ws_id``'s stored ``(state, tokens)``, normalized as a wait snapshot reads them."""
    return str(row.get("state") or ""), int(tokens_by_wid.get(ws_id, 0) or 0)


@dataclass(slots=True)
class _Dispatch:
    """A message the client dispatched to a child whose turn storage doesn't show yet.

    ``baseline`` is the child's ``(state, tokens)`` from before the dispatch, always
    ``idle``.  The turn's first state write changes it, and so does the token count a
    finished turn records.  ``baseline_at`` is when the baseline held: the start of the
    send's read of it, or the start of the spawn, before the child existed.
    """

    baseline: tuple[str, int]
    baseline_at: float
    dispatched_at: float
    # Set once a wait has listed the child stalled; later waits don't end on it.
    stall_reported: bool = False


class CoordinatorClient:
    """Sync helper driving a coordinator session's children.

    See module docstring.  Not part of the public SDK — internal to
    ``turnstone-console`` only.
    """

    def __init__(
        self,
        console_base_url: str,
        storage: StorageBackend,
        token_factory: Callable[[], str],
        *,
        coord_ws_id: str,
        user_id: str,
        timeout: float = 30.0,
        http_client: httpx2.Client | None = None,
        child_event_bus: ChildEventBus,
    ) -> None:
        self._base_url = console_base_url.rstrip("/")
        self._storage = storage
        self._token_factory = token_factory
        self._coord_ws_id = coord_ws_id
        self._user_id = user_id
        self._timeout = timeout
        # ``http_client`` override exists for testing — prod always
        # constructs a fresh sync client so connection pools live and die
        # with the coordinator session.
        self._http = http_client or httpx2.Client(timeout=timeout)
        self._owns_http = http_client is None
        # In-process wakeup bus for ``wait_for_workstream``.  The wait
        # loop blocks on a ``threading.Event`` keyed by ws_id and only
        # re-snapshots storage on state-change wakes or the heartbeat
        # cap.  Owned by ``CoordinatorAdapter`` in production; tests
        # pass their own instance.
        self._child_event_bus = child_event_bus
        # tasks per-ws lock cache — populated lazily by _task_lock().
        # Single-session so a plain dict behind a coarse lock is fine;
        # WeakValueDictionary isn't needed (entries live as long as the
        # CoordinatorClient instance).
        self._task_lock_cache: dict[str, threading.Lock] = {}
        self._task_lock_cache_lock = threading.Lock()
        # Per-ws_id short-TTL cache for the cluster-inspect live block.
        # Back-to-back inspect() calls against the same child (common
        # when a model is iterating over its children) would otherwise
        # each fire an HTTP round-trip at the 1s timeout and stall the
        # session thread.  2s is short enough that cached data stays
        # meaningful for a human reading model output.
        # OrderedDict + size cap turns the cache into an LRU — long-
        # running coordinators that walk many spawned-and-closed
        # children no longer accumulate dict entries for every ws_id
        # ever inspected.  256 entries is comfortably larger than any
        # realistic fan-out batch while bounding memory at ~O(256 *
        # tuple-size + dict-overhead) per coordinator.
        self._live_cache: OrderedDict[str, tuple[float, dict[str, Any] | None]] = OrderedDict()
        self._live_cache_lock = threading.Lock()
        # Messages this client dispatched that the child's row doesn't show starting yet,
        # keyed by child ws_id, oldest first (see ``_dispatch_state``).  Spawns, sends, waits
        # and cancels run on different threads (spawn_batch's pool, the console's cancel
        # cascade), hence the lock.
        self._dispatches: OrderedDict[str, _Dispatch] = OrderedDict()
        self._dispatch_lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        if self._owns_http:
            self._http.close()

    # -- internal helpers ---------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token_factory()}"}

    def _post(
        self,
        path_key: str,
        body: dict[str, Any],
        *,
        ws_id: str | None = None,
        resend_unless: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """POST to a routing-proxy path. ``ws_id`` is interpolated into
        the path template when it has a ``{ws_id}`` slot (post-#422
        path-keyed shape); body-keyed paths (delete, close_all_children
        callsite) ignore the kwarg. ``log_path`` keeps the template
        un-formatted so telemetry aggregates across sessions instead
        of fragmenting on per-call ws_ids."""
        template = _ROUTE_PATHS[path_key]
        if "{ws_id}" in template:
            if not ws_id:
                raise ValueError(f"ws_id required for path key {path_key!r}")
            path = template.format(ws_id=ws_id)
        else:
            path = template
        return self._post_url(
            f"{self._base_url}{path}", body, log_path=template, resend_unless=resend_unless
        )

    def _post_url(
        self,
        url: str,
        body: dict[str, Any],
        *,
        log_path: str,
        resend_unless: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """POST a pre-built URL with the canonical error handling.

        Split out so endpoints whose path slots in runtime data (e.g.
        the coord's own ``ws_id`` for cascade ops) can reuse the same
        transport-error / JSON-fallback / setdefault-status shape
        without duplicating the body of ``_post``.  ``log_path`` is a
        stable key for telemetry grouping — the URL itself embeds
        per-session ids that would fragment log aggregation.

        A transport failure reads "unreachable" only when the request never
        reached the console. Any other may have come after the request was
        acted on, a create outlasting the client's timeout say, so its error
        says the request may have been processed and carries
        ``UPSTREAM_NO_REPLY_CODE``.

        With ``resend_unless`` given, a 429 that names a short wait in
        ``Retry-After`` is sent once more after that wait, unless
        ``resend_unless()`` turns true during it; the refusal comes back otherwise.
        Only a create passes it: a node's rate limiter answers before any
        handler runs, so the create it refused made nothing.
        """
        try:
            resp = self._http.post(url, json=body, headers=self._headers())
        except REQUEST_FAILURES as exc:
            log.warning("coord_client.http_error path=%s err=%s", log_path, exc)
            if not may_have_reached_server(exc):
                return {"error": f"upstream unreachable: {exc}", "status": 0}
            return {
                "error": (
                    f"no reply was read from upstream ({exc}), so the request may have been "
                    "processed"
                ),
                "code": UPSTREAM_NO_REPLY_CODE,
                "status": 0,
            }
        if resend_unless is not None:
            wait = _rate_limit_wait(resp)
            if wait is not None and _wait_unless_stopped(wait, resend_unless):
                log.info("coord_client.resend_after_rate_limit path=%s wait=%ds", log_path, wait)
                return self._post_url(url, body, log_path=log_path)
        try:
            data = resp.json() if resp.content else {}
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict):
            data = {"raw": resp.text}
        if not resp.is_success:
            # A 3xx is an error too: the client does not follow redirects, so nothing was done.
            data.setdefault("error", f"HTTP {resp.status_code}")
        data.setdefault("status", resp.status_code)
        return data

    # -- tenant guard -------------------------------------------------------

    def _owns_subtree(self, ws_id: str) -> bool:
        """Return True if ``ws_id`` is the coordinator itself or one of its
        own children.  Defense-in-depth gate for every model-invoked
        mutating op (send / close / cancel / delete) so a coordinator
        can't drive a foreign tenant's workstream even if the upstream
        node forgets to enforce ownership.  Read ops use the same gate
        inline (see ``inspect`` / ``wait_for_workstream``).

        The child must match BOTH the coord's ws_id in ``parent_ws_id``
        AND the coord's owner in ``user_id`` — a corrupted or
        cross-tenant ``parent_ws_id`` alone is not enough, so the
        trusted-send auto-approval path can't be fooled into sending
        to a foreign-tenant workstream.

        404-shape on miss matches the shape inspect() uses to avoid
        being an existence oracle.  A row read that fails raises
        :class:`CoordinatorReadError`: an outage is not a foreign or
        missing workstream.
        """
        if not ws_id:
            return False
        if ws_id == self._coord_ws_id:
            return True
        row = _read_or_raise(
            ws_id,
            "workstream",
            "the workstream could not be read.",
            lambda: self._storage.get_workstream(ws_id),
        )
        return self._row_in_own_subtree(ws_id, row)

    def _is_own_subtree(self, ws_id: str) -> bool:
        """:meth:`_owns_subtree` for the trusted-send auto-approval, which
        only decides whether to ask first: a row that can't be read answers
        False, so the send asks for approval, the fail-closed answer."""
        try:
            return self._owns_subtree(ws_id)
        except CoordinatorReadError:
            return False

    def _row_in_own_subtree(self, ws_id: str, row: dict[str, Any] | None) -> bool:
        """Row-level subtree predicate, the one home of the ownership rule.

        :meth:`_owns_subtree` (used by mutating ops) and both of
        :meth:`wait_for_workstream`'s reads (its pre-loop ownership filter
        and its inner ``_snapshot_all``, which have the rows in hand from
        ``get_workstreams_batch``) apply it, so all require
        ``parent_ws_id`` AND ``user_id`` parity: a corrupted or forged
        ``parent_ws_id`` alone can't satisfy the gate on any path.
        Returns False on a missing / None row so callers can safely pass
        ``rows.get(wid)``.
        """
        if row is not None and row.get("state") == "creating":
            return False
        if ws_id == self._coord_ws_id:
            return True
        if row is None:
            return False
        if row.get("parent_ws_id") != self._coord_ws_id:
            return False
        return bool(row.get("user_id")) and row.get("user_id") == self._user_id

    # -- model-supplied ws_id validation ------------------------------------

    def _children_roster(self) -> list[dict[str, Any]]:
        """Direct children of this coordinator (any kind, own tenant only).

        Powers ws_id validation and the did-you-mean / roster blocks in
        unresolvable-id errors.  Unlike :meth:`list_children` this does
        NOT filter ``kind`` — a coordinator-kind child passes the
        per-verb ownership guards (``_owns_subtree`` checks parent +
        user only), so validation must see the same set or a legacy
        exact id could validate for one verb and 404 on another.  One
        SQL page capped at ``_WS_REF_ROSTER_QUERY_LIMIT``.  A failed read
        raises :class:`CoordinatorReadError`, since an empty roster would
        tell the model it has no children; :meth:`_roster_hint` is the
        form for hints on an answer that is already decided.
        """
        raw = _read_or_raise(
            self._coord_ws_id,
            "roster",
            "the list of your children could not be read.",
            lambda: self._storage.list_workstreams(
                limit=_WS_REF_ROSTER_QUERY_LIMIT,
                parent_ws_id=self._coord_ws_id,
                user_id=self._user_id or None,
            ),
        )
        roster: list[dict[str, Any]] = []
        for row in raw:
            try:
                m = row._mapping  # SQLAlchemy Row
            except AttributeError:
                # Fallback for non-Row tuples (test doubles, etc.) —
                # column order mirrors list_children's fallback map.
                m = {"ws_id": row[0], "name": row[2], "state": row[3]}
            roster.append(
                {
                    "ws_id": str(m["ws_id"] or ""),
                    "name": str(m["name"] or ""),
                    "state": str(m["state"] or ""),
                }
            )
        return roster

    def _roster_hint(self) -> list[dict[str, Any]] | None:
        """:meth:`_children_roster` for hints, ``None`` when it can't be read.

        The answer the hints decorate was decided by reads that succeeded,
        so a roster that can't be read leaves the hints out instead of
        failing that answer or reporting an empty roster.
        """
        try:
            return self._children_roster()
        except CoordinatorReadError:
            return None

    def _ws_ref_error(
        self,
        ref: str,
        *,
        roster: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Uniform unresolvable-ws_id error payload.

        One shape for malformed / foreign / nonexistent ids: the message
        never distinguishes "exists but isn't yours" from "doesn't
        exist" (no existence oracle), and every hint it carries
        (did-you-mean, roster) is computed from the coordinator's OWN
        children only.  Suggestions are advisory text — nothing here
        auto-resolves, so a near-miss id can never route a mutating verb
        to a guessed target.  ``roster`` is ``None`` when it couldn't be
        read (:meth:`_roster_hint`); the payload then carries no hints.
        """
        ref_l = (ref or "").strip().lower()
        # Clip the echoed ref in the STRING — a hostile / oversize ws_id
        # must not flood operator-facing text (see _WS_REF_ECHO_CLIP).
        shown = ref if len(ref) <= _WS_REF_ECHO_CLIP else ref[: _WS_REF_ECHO_CLIP - 3] + "..."
        parts = [f"no workstream matching {shown!r} among your children"]
        known = roster or []
        did: list[dict[str, str]] = []
        name_hits = [c for c in known if c["name"] and c["name"].strip().lower() == ref_l]
        if name_hits:
            # The model pasted a display NAME.  Point it straight at the
            # id — names are mutable, non-unique labels, deliberately not
            # addresses.
            did = [
                {"ws_id": c["ws_id"], "name": c["name"]} for c in name_hits[:_WS_REF_SUGGEST_CAP]
            ]
            parts.append(
                "that is a child NAME, not an id — names are display "
                f"labels; did you mean ws_id {did[0]['ws_id']}?"
            )
        else:
            scored = sorted(
                (
                    (_levenshtein_capped(ref_l, c["ws_id"], _WS_REF_SUGGEST_DISTANCE), c)
                    for c in known
                ),
                key=lambda pair: pair[0],
            )
            did = [
                {"ws_id": c["ws_id"], "name": c["name"]}
                for dist, c in scored
                if dist <= _WS_REF_SUGGEST_DISTANCE
            ][:_WS_REF_SUGGEST_CAP]
            if did:
                parts.append(
                    "did you mean "
                    + " or ".join(f"{c['ws_id']} ({c['name'] or 'unnamed'})" for c in did)
                    + "?"
                )
        if not _WS_REF_ID_RE.fullmatch(ref_l):
            parts.append(
                f"ws ids are exactly 32 lowercase hex chars (got {len(ref_l)}) — "
                "copy them verbatim from spawn_batch / list_workstreams results"
            )
        parts.append("use list_workstreams to re-check ids")
        payload: dict[str, Any] = {
            "error": "; ".join(parts),
            "status": 404,
            "ws_id": ref,
        }
        if did:
            payload["did_you_mean"] = did
        if roster is not None:
            payload["children"] = [
                {"ws_id": c["ws_id"], "name": c["name"], "state": c["state"]}
                for c in roster[:_WS_REF_ROSTER_CAP]
            ]
            payload["children_truncated"] = len(roster) > _WS_REF_ROSTER_CAP
        return payload

    def _resolve_ws_ref(
        self,
        ref: str,
        *,
        roster: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Validate a model-supplied ws_id argument.

        Returns ``(ws_id, None)`` on success, ``("", error_payload)``
        otherwise.  Accepted shapes, in match order:

        1. the coordinator's own ws_id, verbatim;
        2. a full 32-lowercase-hex id (case-folded) — passes through
           WITHOUT a roster read, so the hot path costs exactly what it
           did before validation existed; ownership stays with the
           per-verb guards;
        3. a direct child's EXACT id of any other shape — covers
           legacy / synthetic ids that predate the 32-hex convention.

        Anything else — truncated, garbled, non-hex, a display name —
        fails with the did-you-mean payload.  The pasted-a-name case is
        called out explicitly in the error; near-miss ids are NEVER
        auto-resolved.  Shape 3 needs the roster, so when it can't be read
        the call raises :class:`CoordinatorReadError` rather than reject an
        id it could not check.
        """
        r = (ref or "").strip()
        if not r:
            return "", self._ws_ref_error(
                r, roster=roster if roster is not None else self._roster_hint()
            )
        if r == self._coord_ws_id:
            return r, None
        rl = r.lower()
        if _WS_REF_ID_RE.fullmatch(rl):
            return rl, None
        if roster is None:
            roster = self._children_roster()
        for c in roster:
            if c["ws_id"] in (r, rl):
                return c["ws_id"], None
        return "", self._ws_ref_error(r, roster=roster)

    def _resolve_owned(self, ws_id: str) -> tuple[str, dict[str, Any] | None]:
        """Resolve + ownership-guard a model-supplied ws_id in one step.

        Shared preamble for the mutating verbs (send / close / cancel /
        delete): format-resolve via :meth:`_resolve_ws_ref`, then the
        tenant gate via :meth:`_owns_subtree`.  Returns
        ``(ws_id, None)`` or ``("", error_payload)`` — one home so a
        future guard change (audit hook, logging) lands once.
        """
        resolved, ref_err = self._resolve_ws_ref(ws_id)
        if ref_err is not None:
            return "", ref_err
        if not self._owns_subtree(resolved):
            return "", self._ws_ref_error(resolved, roster=self._roster_hint())
        return resolved, None

    # -- model-invoked mutating ops (HTTP) ---------------------------------

    def spawn(
        self,
        *,
        initial_message: str,
        parent_ws_id: str,
        user_id: str,
        skill: str = "",
        name: str = "",
        model: str = "",
        target_node: str = "",
        project: str = "",
        persona: str = "",
        resend_unless: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Create a child workstream via the routing proxy.

        With ``resend_unless`` given, a create a node's rate limiter refused is
        sent once more after the wait the refusal names, unless
        ``resend_unless()`` says the caller has been stopped by then.

        A child created with a non-empty ``initial_message`` is recorded as
        starting it (see :meth:`_dispatch_state`), unless the reply carries
        ``initial_message_status``, which the node sets only when the message
        was not delivered.
        """
        body: dict[str, Any] = {
            "kind": WorkstreamKind.INTERACTIVE.value,
            "parent_ws_id": parent_ws_id,
            "user_id": user_id,
            "initial_message": initial_message,
        }
        if skill:
            body["skill"] = skill
        if name:
            body["name"] = name
        if model:
            body["model"] = model
        if target_node:
            body["target_node"] = target_node
        if project:
            body["project_id"] = project
        if persona:
            # Re-resolved and stamped by the receiving node's create
            # handler at child-creation time.  Omitted = the interactive
            # kind default — never the parent's persona.
            body["persona"] = persona
        baseline_at = time.monotonic()
        result = self._post("spawn", body, resend_unless=resend_unless)
        child_ws_id = str(result.get("ws_id") or "")
        if (
            initial_message.strip()
            and child_ws_id
            and not result.get("error")
            and not result.get("initial_message_status")
        ):
            # A new child's row starts idle with no tokens, so the spawn reads nothing.
            self._record_dispatch(child_ws_id, ("idle", 0), baseline_at)
        return result

    def send(self, ws_id: str, message: str) -> dict[str, Any]:
        """Send a user message to a child via the routing proxy.

        A reply with ``status: "ok"`` means a fresh turn took the message, so
        a child that was ``idle`` just before the send is recorded as starting
        it (see :meth:`_dispatch_state`); :meth:`_read_dispatch_baseline` says
        why only an idle one.  ``queued`` means a live turn or a parked send
        holds it, and records nothing.
        """
        resolved, ref_err = self._resolve_owned(ws_id)
        if ref_err is not None:
            return ref_err
        baseline_at = time.monotonic()
        baseline = self._read_dispatch_baseline(resolved)
        result = self._post("send", {"message": message}, ws_id=resolved)
        if baseline is not None and result.get("status") == "ok":
            self._record_dispatch(resolved, baseline, baseline_at)
        return result

    def emit_audit(self, action: str, detail: dict[str, Any]) -> None:
        """Record an audit row attributed to this coordinator session.

        Uses the client's own ``storage``, ``user_id``, and
        ``coord_ws_id`` so callers don't need to reach into the client's
        private attributes.  ``resource_type`` is always ``"coordinator"``
        and ``resource_id`` is the coord's ws_id.
        """
        from turnstone.core.audit import record_audit

        record_audit(
            self._storage,
            user_id=self._user_id,
            action=action,
            resource_type="coordinator",
            resource_id=self._coord_ws_id,
            detail=detail,
        )

    def close_workstream(self, ws_id: str, reason: str = "") -> dict[str, Any]:
        resolved, ref_err = self._resolve_owned(ws_id)
        if ref_err is not None:
            return ref_err
        body: dict[str, Any] = {}
        if reason:
            body["reason"] = reason
        result = self._post("close", body, ws_id=resolved)
        if not result.get("error"):
            self._forget_dispatch(resolved)
        return result

    def close_all_children(self, reason: str = "") -> dict[str, Any]:
        """Soft-close every direct child of this coordinator (console-side fan-out).

        Returns ``{closed, failed, skipped}``.
        The console does the Semaphore-bounded gather so the model-side
        tool call stays a single HTTP round-trip regardless of fan-out
        size.  No tenant guard here: ownership is enforced on the
        endpoint via ``_resolve_coord_session``.
        """
        body: dict[str, Any] = {}
        if reason:
            body["reason"] = reason
        result = self._post("close_all_children", body, ws_id=self._coord_ws_id)
        closed = result.get("closed")
        if not result.get("error") and isinstance(closed, list):
            for child_ws_id in closed:
                if isinstance(child_ws_id, str):
                    self._forget_dispatch(child_ws_id)
        return result

    def delete(self, ws_id: str) -> dict[str, Any]:
        resolved, ref_err = self._resolve_owned(ws_id)
        if ref_err is not None:
            return ref_err
        result = self._post("delete", {"ws_id": resolved})
        if not result.get("error"):
            self._forget_dispatch(resolved)
        return result

    # -- console-endpoint helpers (NOT model-invoked tools) -----------------

    def approve(
        self,
        ws_id: str,
        *,
        call_id: str,
        approved: bool,
        feedback: str = "",
        always: bool = False,
    ) -> dict[str, Any]:
        body = {
            "call_id": call_id,
            "approved": approved,
            "feedback": feedback,
            "always": always,
        }
        return self._post("approve", body, ws_id=ws_id)

    def cancel(self, ws_id: str) -> dict[str, Any]:
        resolved, ref_err = self._resolve_owned(ws_id)
        if ref_err is not None:
            return ref_err
        result = self._post("cancel", {}, ws_id=resolved)
        if not result.get("error"):
            # A cancelled message may never start, and the row can keep its baseline.
            self._forget_dispatch(resolved)
        return result

    def rewind(self, ws_id: str, turns: int) -> dict[str, Any]:
        if not self._owns_subtree(ws_id):
            return {"error": f"workstream not in coordinator subtree: {ws_id}", "status": 404}
        return self._post("rewind", {"turns": turns}, ws_id=ws_id)

    def retry(self, ws_id: str) -> dict[str, Any]:
        if not self._owns_subtree(ws_id):
            return {"error": f"workstream not in coordinator subtree: {ws_id}", "status": 404}
        return self._post("retry", {}, ws_id=ws_id)

    # -- dispatched messages a child hasn't started -------------------------
    #
    # A child's row shows a dispatched message only once its turn reports
    # ``thinking``, after the send preamble.  Until then a just-spawned child
    # reads ``idle``, and a child sent a new message keeps its last turn's
    # state, which a wait reads as finished.  The client remembers what it
    # dispatched so wait and inspect can show such a child as ``starting`` (or
    # ``stalled``).  Neither state is written to the child's row or its state
    # events; only wait's and inspect's results carry them.
    #
    # The record is this client's, kept in memory, so it has limits:
    # - It covers only what this client dispatched to an idle child.  A send
    #   from elsewhere (the UI, another console), one the node parks behind a
    #   slash-command window (``deferred``), one to a child in ``error``, and
    #   any send before a console restart leave none, so a wait right after
    #   one still reads the child's last state.
    # - It ends when a read no older than its baseline finds the row's state
    #   or token count moved.  A turn that reports no token usage, and whose
    #   ``thinking`` no wait reads, or a message cancelled from elsewhere
    #   before it started, keeps the child ``starting``, then ``stalled``,
    #   until the record lapses (``_DISPATCH_RECORD_TTL_S``).  Tokens spent
    #   before the turn shows end it early: after a pre-send compaction's
    #   summary call (a resumed child already over its window), a wait can
    #   read the last turn's ``idle`` in the moment before ``thinking`` is
    #   stored.
    # - A long pre-send compaction shows ``stalled`` while the child already
    #   has the message.

    def _record_dispatch(self, ws_id: str, baseline: tuple[str, int], baseline_at: float) -> None:
        """Remember a message just dispatched to ``ws_id``, replacing any earlier record."""
        with self._dispatch_lock:
            self._dispatches.pop(ws_id, None)
            self._dispatches[ws_id] = _Dispatch(baseline, baseline_at, time.monotonic())
            while len(self._dispatches) > _DISPATCH_RECORD_MAX:
                self._dispatches.popitem(last=False)

    def _forget_dispatch(self, ws_id: str) -> None:
        """Drop ``ws_id``'s record once the child is closed, cancelled or deleted."""
        with self._dispatch_lock:
            self._dispatches.pop(ws_id, None)

    def _read_dispatch_baseline(self, ws_id: str) -> tuple[str, int] | None:
        """``ws_id``'s stored ``(state, tokens)`` before a send, when it's ``idle``.

        Only an idle child is tracked.  A child in ``error`` can fail its next
        turn before the turn shows (its model is held, say) and end in
        ``error`` with the same tokens, so a record would hide the new failure
        behind ``starting``.  A busy row means the read raced a turn that was
        still ending, and the next turn's ``thinking`` would match it.
        ``None`` for those, and when the row is missing or a read fails; the
        send then records nothing.  Callers pass an id that already passed the
        ownership guard, which the batch reads leave to them.
        """
        try:
            row = self._storage.get_workstreams_batch([ws_id]).get(ws_id)
            if row is None or row.get("state") != "idle":
                return None
            tokens_by_wid = self._storage.sum_workstream_tokens_batch([ws_id])
        except Exception:
            log.debug("coord_client.send.baseline_read_failed ws=%s", ws_id, exc_info=True)
            return None
        return _stored_state_tokens(row, tokens_by_wid, ws_id)

    def _dispatch_state(
        self, ws_id: str, current: tuple[str, int], read_at: float
    ) -> tuple[str, int, _Dispatch | None] | None:
        """The state wait and inspect show for ``ws_id`` while its dispatched message waits.

        ``current`` is the child's ``(state, tokens)`` from a storage read that
        started at ``read_at`` (``time.monotonic()``).  ``None`` means show the
        stored state: nothing is pending, the record lapsed, or a read no older
        than the baseline found ``current`` off it because the turn began, ended
        or failed, which ends the record for good.  A read older than the
        baseline (an inspect running beside the send) is older news than the
        baseline itself, so it never ends the record and reads as pending.
        Otherwise returns ``(state, dispatch_age_s, unreported)``: ``starting``
        until ``_DISPATCH_STALL_AFTER_S`` seconds have passed since the
        dispatch, ``stalled`` after.  ``unreported`` is the record of a stall no
        wait has listed yet, which the wait that lists it marks
        (:meth:`_mark_stalls_reported`), and ``None`` otherwise.
        """
        with self._dispatch_lock:
            record = self._dispatches.get(ws_id)
            if record is None:
                return None
            age = time.monotonic() - record.dispatched_at
            if age >= _DISPATCH_RECORD_TTL_S or (
                current != record.baseline and read_at >= record.baseline_at
            ):
                del self._dispatches[ws_id]
                return None
            if age < _DISPATCH_STALL_AFTER_S:
                return "starting", int(age), None
            return "stalled", int(age), None if record.stall_reported else record

    def _overlay_dispatches(
        self, snaps: dict[str, dict[str, Any]], read_at: float
    ) -> tuple[dict[str, str], dict[str, _Dispatch]]:
        """Show the children of one wait tick whose dispatched message hasn't started.

        Rewrites ``snaps``, read starting at ``read_at``, in place: such a
        child's ``state`` reads ``starting`` or ``stalled`` (see
        :meth:`_dispatch_state`) and its entry gains ``dispatch_age_s``.
        Returns each such child's stored state, which the ``since`` diff
        compares instead, and the stalls no wait has listed yet, with their
        records; they end this wait.
        """
        stored: dict[str, str] = {}
        first_stalls: dict[str, _Dispatch] = {}
        for wid, snap in snaps.items():
            shown = self._dispatch_state(wid, (snap["state"], snap["tokens"]), read_at)
            if shown is None:
                continue
            stored[wid] = snap["state"]
            snap["state"], snap["dispatch_age_s"], unreported = shown
            if unreported is not None:
                first_stalls[wid] = unreported
        return stored, first_stalls

    def _mark_stalls_reported(self, records: Iterable[_Dispatch]) -> None:
        """Mark stalls a wait has listed, so later waits don't end on them.

        Called once the wait's response is built, so a wait that raised before
        returning leaves its stalls for the next one.
        """
        with self._dispatch_lock:
            for record in records:
                record.stall_reported = True

    def _inspect_dispatch_state(
        self, ws_id: str, row: dict[str, Any], read_at: float
    ) -> tuple[str, int] | None:
        """``(state, dispatch_age_s)`` for :meth:`inspect` from ``ws_id``'s row, or ``None``.

        ``read_at`` is when inspect began reading ``row``.  Inspect reads no
        token count of its own, so this reads one, and only while a message
        dispatched to ``ws_id`` is pending.  Inspect calls it after reading the
        history, so a turn that ended before that read shows by its tokens
        rather than as ``starting`` beside its own reply.  A failed read shows
        the stored state rather than failing the inspect.
        """
        with self._dispatch_lock:
            if ws_id not in self._dispatches:
                return None
        try:
            tokens_by_wid = self._storage.sum_workstream_tokens_batch([ws_id])
        except Exception:
            log.debug("coord_client.inspect.dispatch_tokens_failed ws=%s", ws_id, exc_info=True)
            return None
        current = _stored_state_tokens(row, tokens_by_wid, ws_id)
        shown = self._dispatch_state(ws_id, current, read_at)
        return None if shown is None else (shown[0], shown[1])

    # -- model-invoked block-wait -----------------------------------------

    # ClassVar aliases for the module-level wait_for_workstream constants.
    # Kept so existing callers that read ``CoordinatorClient._WAIT_*`` keep
    # working; prefer the module-level ``WAIT_*`` constants in new code
    # (see #12 — the class-nesting was an inline-import smell).
    _WAIT_REAL_TERMINAL_STATES: ClassVar[frozenset[str]] = WAIT_REAL_TERMINAL_STATES
    _WAIT_TERMINAL_STATES: ClassVar[frozenset[str]] = WAIT_TERMINAL_STATES
    _WAIT_MAX_WS_IDS: ClassVar[int] = WAIT_MAX_WS_IDS
    _WAIT_MAX_TIMEOUT: ClassVar[float] = WAIT_MAX_TIMEOUT
    _WAIT_HEARTBEAT_INTERVAL: ClassVar[float] = WAIT_HEARTBEAT_INTERVAL

    def wait_for_workstream(
        self,
        ws_ids: list[str],
        *,
        timeout: float = 60.0,
        mode: str = "any",
        since: dict[str, dict[str, Any]] | None = None,
        progress_callback: Callable[[dict[str, dict[str, Any]], float], None] | None = None,
        interrupt: Callable[[], str | None] | None = None,
        wake_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Block until child workstreams reach a terminal state.

        ``mode='any'`` returns as soon as the first ws_id reaches a
        real terminal state (``idle`` / ``error`` / ``closed`` /
        ``deleted``; the last is unreachable in normal operation
        because hard-delete cascades the row out of storage, but it
        stays in the set so a legacy / synthetic-test row carrying
        that state still counts).  ``mode='all'`` returns once every
        ws_id is real-terminal — an id that can't be observed never
        rides along to a "complete" result (see the not_found fail-fast
        below).  Returns
        ``{"results": {ws_id: {state, tokens, updated, name, message,
        truncated}}, "elapsed": float, "complete": bool, "mode": mode}``,
        plus ``changed`` when ``since`` is given (below).  ``complete``
        is True when the mode condition held when the wait returned,
        False when the timeout fired, ``interrupt`` ended the wait, or a
        ``since`` change ended it first (results carry whatever last
        state was observed).

        ``message`` carries the child's last assistant message text for ``idle`` / ``error`` states,
        or a short status sentinel for ``closed`` / ``not_found``.  Non-terminal entries (e.g.
        ``running`` after a timeout) and ``deleted`` rows carry ``None`` — hard deletes cascade rows
        out of storage so a real ``deleted`` state is never observed; the legacy/synthetic-row path
        falls into the same null-message shape as a still-running ws.  The message comes whole, with
        ``truncated`` False: the coordinator session fits the messages into the room it grants the
        result when it admits it (:func:`_fit_wait_result`), cutting the longest, marking them
        ``truncated`` and giving them ``message_chars``.  Bundled inline so the coordinator LLM
        doesn't need an extra round-trip per child to see what came back.  Only a completed wait (or
        a not_found abort) bundles every finished child's message; one that a ``since`` change ends
        first bundles only the finished ``changed`` children's (see ``since`` below).  A wait that
        times out or is interrupted returns states only, ``None`` for every entry and no storage
        read for them (#1339).  The model waits again after either, and the wait that completes
        carries the finished children's messages, so a re-issued wait never repeats a child's text
        in the model's context.  A child that closed before the completing wait carries only the
        ``closed`` sentinel there; ``inspect_workstream`` still reads its transcript.

        ``since`` — optional prior snapshot (typically the ``results``
        dict from an earlier ``wait_for_workstream`` call).  It adds a
        trigger, not a completion: the wait also returns as soon as ANY
        polled ws_id that ALSO has a ``since`` entry differs from that
        prior snapshot (``state`` / ``tokens`` / ``updated``).  The
        response's ``changed`` lists those ws_ids in request order.  It
        is present whenever ``since`` parsed to at least one entry, and
        empty when the wait returned for another reason (the mode
        condition alone, a timeout, an interrupt, a not_found abort).
        ``complete`` stays False unless the mode condition held too, so
        a child that merely moved on (``idle`` to ``thinking``) never
        reads as done.  When a change alone ends the wait, only the
        ``changed`` children that are real-terminal carry their
        message, so a child that just finished delivers its answer
        then; every other entry carries ``None``, as on a timeout.  A
        later wait that completes bundles every finished child again.
        An unchanged entry triggers nothing, so an unchanged child that
        is already real-terminal still meets the mode condition
        (``mode='any'`` returns at once for it).  ws_ids absent from
        ``since`` do NOT themselves trigger the early return — they
        count toward the ``mode`` condition only.  This prevents a
        disjoint ``since`` dict from exiting on tick one (which the
        naive missing-entry-counts-as-changed rule would cause).  A
        child reported ``starting`` or ``stalled`` (below) differs only
        once its stored state or token count does.

        Unresolvable ids fail fast.  Refs are validated up front — a
        malformed ws_id (truncated / garbled / non-hex / a display
        name) errors immediately, before any waiting happens, with
        top-level ``error`` / ``invalid_ws_ids`` / ``children`` fields.
        Per-ref entries in ``invalid_ws_ids`` and ``not_found`` share
        one shape — ``{ws_id, error, did_you_mean}`` — and the children
        roster rides once at top level on both channels (on the
        ``not_found`` one only when it can be read).  A well-formed id
        that is foreign, nonexistent, or hard-deleted mid-wait surfaces
        as ``state="not_found"`` and aborts the wait on the tick that
        observes it: ``complete=False`` plus top-level ``error`` /
        ``not_found`` fields and that roster.  Without this,
        an unobservable member either burns the whole timeout
        (``mode='all'`` could never satisfy) or silently rides along to
        a "complete" result missing a lane — the original incident
        shape.  Foreign and nonexistent ids collapse into one
        indistinguishable payload (no existence oracle); every hint
        references only this coordinator's own children.  Results are
        keyed by the validated ws_id and share one key set —
        ``not_found`` entries carry empty ``updated`` / ``name`` — with
        the display ``name`` filled in for own children as orientation
        (names are labels, NOT addresses).

        A child whose stored state and token count haven't changed since this
        client dispatched it a message (a spawn's initial message, or a send
        that started a fresh turn on an idle child) reports
        ``state="starting"``, which isn't terminal, so a wait issued right
        after a dispatch doesn't read the child as finished.
        After ``_DISPATCH_STALL_AFTER_S`` it reports ``stalled`` instead, and
        both carry ``dispatch_age_s``, the whole seconds since the dispatch;
        after ``_DISPATCH_RECORD_TTL_S`` it reads as stored again.
        The first wait tick to see a child stalled ends that wait with
        ``complete=False`` (unless the wait condition also held on that tick),
        and the response lists the child in a top-level ``stalled``.  Later
        waits still report the child ``stalled`` but neither end on it nor
        list it, so ``stalled`` names the stalls that ended the wait, as
        ``changed`` names the changes.  See :meth:`_dispatch_state`.

        ``progress_callback`` is invoked once per poll cycle with the current snapshot dict +
        elapsed seconds.  Swallows callback errors so a buggy observer can't break the wait loop.
        The coordinator session uses it to emit ``wait_progress`` SSE events (#14); tests pass it
        to assert loop cadence.

        ``interrupt`` ends the wait early for a reason outside the
        children (#1339).  It is consulted once per tick, after the
        exit checks and the deadline, right before the loop would
        block; a non-empty return stops the wait with ``complete=False``,
        that tick's states (without messages, as on a timeout), and the
        returned string as the response's ``interrupted`` field.  The
        coordinator session passes ``"user_message"`` when the user has
        sent a message the next tool-result seam will deliver.  A tick
        that also meets the mode condition, or sees a ``since`` change,
        returns on that and carries no ``interrupted``.  ``wake_event``
        is the Event the loop blocks on, registered on the child-event
        bus in place of a fresh one, so a caller that sets it cuts the
        block short.  The loop clears it at the top of every tick and
        consults ``interrupt`` after the clear, so a caller that makes
        ``interrupt`` return its reason before setting the Event never
        loses the wake.

        Performance: each tick issues exactly two storage calls
        (``get_workstreams_batch`` + ``sum_workstream_tokens_batch``),
        independent of ``len(ws_ids)``.  At the
        ``_WAIT_MAX_WS_IDS`` / ``_WAIT_MAX_TIMEOUT`` cap that's ~2400
        round-trips for a 600s wait — far below the ~38k of the naive
        per-id polling shape.
        """
        # Single source of truth for input validation — the session-side
        # tool prepare just builds a header and dispatches.  Returns an
        # error-shaped dict (matching the rest of the client surface) on
        # bad input rather than raising, so the session exec can surface
        # it through ``_report_tool_result`` like any other tool error.
        mode = str(mode if mode is not None else "any").strip().lower()
        if mode not in {"any", "all"}:
            return {
                "error": f"invalid mode: {mode!r} (must be 'any' or 'all')",
                "results": {},
                "complete": False,
                "elapsed": 0.0,
                "mode": mode,
            }
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in ws_ids or []:
            if not isinstance(raw, str):
                continue
            wid = raw.strip()
            if not wid or wid in seen:
                continue
            seen.add(wid)
            cleaned.append(wid)
        if not cleaned:
            return {
                "error": "ws_ids must contain at least one valid id",
                "results": {},
                "complete": False,
                "elapsed": 0.0,
                "mode": mode,
            }
        # Reject overflow rather than silently truncating — a mode='all'
        # wait with N>cap ids that returns complete=True after polling
        # only the first cap would falsely signal "all done" while the
        # dropped ids were never tracked.
        if len(cleaned) > self._WAIT_MAX_WS_IDS:
            return {
                "error": (f"too many ws_ids ({len(cleaned)}); cap is {self._WAIT_MAX_WS_IDS}"),
                "results": {},
                "complete": False,
                "elapsed": 0.0,
                "mode": mode,
            }
        # Validate model-supplied refs before anything else touches them.
        # The roster query is skipped when every ref is already the coord
        # itself or a full 32-hex id (the overwhelmingly common case), so
        # validation adds no storage cost to the hot path.
        needs_roster = any(
            w != self._coord_ws_id and not _WS_REF_ID_RE.fullmatch(w.lower()) for w in cleaned
        )
        roster = self._children_roster() if needs_roster else None
        resolved_ids: list[str] = []
        resolved_seen: set[str] = set()
        invalid: list[dict[str, Any]] = []
        for ref in cleaned:
            rid, ref_err = self._resolve_ws_ref(ref, roster=roster)
            if ref_err is not None:
                invalid.append(ref_err)
                continue
            if rid not in resolved_seen:
                resolved_seen.add(rid)
                resolved_ids.append(rid)
        if invalid:
            # Tool-boundary fail-fast: error the whole call rather than
            # waiting on the valid subset — the model asked to observe a
            # set it can't observe, and a partial wait hides exactly the
            # lost-lane failure this guards against.  Entries share the
            # ``not_found`` channel's per-ref shape; the roster rides
            # once at top level.
            return {
                "error": " | ".join(str(e.get("error") or "") for e in invalid)[
                    :_WS_REF_ERROR_TEXT_CAP
                ],
                "invalid_ws_ids": [_trim_ws_ref_hint(e) for e in invalid],
                **_roster_fields(invalid[0]),
                "results": {},
                "complete": False,
                "elapsed": 0.0,
                "mode": mode,
            }
        cleaned = resolved_ids
        try:
            timeout_f = float(timeout)
        except (TypeError, ValueError):
            timeout_f = 60.0
        timeout_f = max(0.0, min(timeout_f, self._WAIT_MAX_TIMEOUT))
        # Normalize since into a per-ws_id dict of the fields we diff
        # against.  Hostile / malformed entries silently drop — the
        # wait is advisory, not a gatekeeper, so an invalid hint
        # degrades to "no diff signal" rather than failing the call.
        since_map: dict[str, dict[str, Any]] = {}
        if isinstance(since, dict):
            for wid, prev in since.items():
                if isinstance(wid, str) and isinstance(prev, dict):
                    since_map[wid] = prev
        start = time.monotonic()
        deadline = start + timeout_f

        def _snapshot_all() -> tuple[
            dict[str, dict[str, Any]], dict[str, str], dict[str, _Dispatch]
        ]:
            """One-tick snapshot for every cleaned ws_id.

            Issues two storage calls per tick (workstreams batch + token
            aggregate batch) instead of two-per-id, cutting per-tick
            round-trips from O(N) to O(1) at the documented cap.
            Cross-tenant + missing-row cases collapse into a single
            ``not_found`` shape so wait can't be used as an existence
            oracle.  A read that fails raises
            :class:`CoordinatorReadError`, which ends the wait: rows it
            could not read are not missing children, and token counts it
            could not read are not a change.  A child whose dispatched
            message hasn't started reads ``starting`` or ``stalled``, and
            the stored states of those children and the stalls no wait has
            listed come back beside the snapshot
            (:meth:`_overlay_dispatches`).
            """
            read_at = time.monotonic()
            rows = _read_or_raise(
                self._coord_ws_id,
                "wait_rows",
                _WAIT_READ_FAILED,
                lambda: self._storage.get_workstreams_batch(cleaned),
            )
            tokens_by_wid = _read_or_raise(
                self._coord_ws_id,
                "wait_tokens",
                _WAIT_READ_FAILED,
                lambda: self._storage.sum_workstream_tokens_batch(cleaned),
            )
            snaps: dict[str, dict[str, Any]] = {}
            for wid in cleaned:
                row = rows.get(wid)
                if row is None or not self._row_in_own_subtree(wid, row):
                    # Same key set as real entries (updated/name empty)
                    # so callers consume results[ws_id] uniformly.
                    snaps[wid] = {
                        "state": "not_found",
                        "tokens": 0,
                        "updated": "",
                        "name": "",
                    }
                    continue
                state, tokens = _stored_state_tokens(row, tokens_by_wid, wid)
                snaps[wid] = {
                    "state": state,
                    "tokens": tokens,
                    "updated": row.get("updated") or "",
                    "name": str(row.get("name") or ""),
                }
            pending_stored, first_stalls = self._overlay_dispatches(snaps, read_at)
            return snaps, pending_stored, first_stalls

        def _is_real_terminal(snap: dict[str, Any]) -> bool:
            # Real-terminal — these states drive ``complete=True``.
            # ``not_found`` is intentionally excluded: an unobservable
            # member can't satisfy ``mode="any"`` — it aborts the wait
            # via the fail-fast below instead.
            return snap.get("state", "") in self._WAIT_REAL_TERMINAL_STATES

        def _diff_since(
            snap: dict[str, Any], prev: dict[str, Any], stored_state: str | None
        ) -> bool:
            """True when ``snap`` differs from the ``since`` hint on any
            of the diffed fields.  Called only for ws_ids that appear in
            ``since_map`` — callers handling missing entries is the
            wrong default (it would make a disjoint since-dict exit
            the wait on tick one).

            ``stored_state`` is the stored state of a child reported
            ``starting`` or ``stalled``, else ``None``.  Those states are
            this client's, not a change in storage, and the row's
            ``updated`` moves when the dispatched message lands, before the
            turn shows.  Such a child compares by its stored state, which a
            hint reporting either state matches, and its token count."""
            if stored_state is None:
                return _since_entry_changed(snap, prev)
            prev_state = prev.get("state")
            if prev_state not in _DISPATCH_PENDING_STATES and prev_state != stored_state:
                return True
            return bool(snap.get("tokens") != prev.get("tokens"))

        last_results: dict[str, dict[str, Any]] = {}
        complete = False
        changed: list[str] = []
        # The latest tick's stored states of children reported starting or
        # stalled, and the stalls no wait had listed; those end the wait.
        pending_stored: dict[str, str] = {}
        first_stalls: dict[str, _Dispatch] = {}
        interrupted: str | None = None
        not_found_ids: list[str] = []
        # Subscribe to in-process state-change events for the watched
        # ws_ids.  ``register_waiter`` registers a single
        # ``threading.Event`` against every id so a wait on [A, B, C]
        # wakes on any of A/B/C changing.  The Event is the caller's
        # ``wake_event`` when it brought one, so the caller can cut the
        # block short too; otherwise a private one.  With no own-subtree
        # id registered, nothing but the caller sets it and the heartbeat
        # timeout alone paces the loop.
        #
        # **Defense-in-depth ownership filter**: ``_dispatch_child_event``
        # fires ``bus.notify(ws_id)`` for every ws_id in *any* coord's
        # registry on this console process, so a foreign ws_id passed by
        # an untrusted coord LLM (prompt injection) would otherwise leak
        # wake-up timing as a side channel — _snapshot_all returns
        # ``not_found`` for the content, but the *time* at which the wait
        # un-blocked would correlate with the foreign ws_id's next
        # state-class event.  Filter ``cleaned`` to own-subtree ids
        # before registering; foreign / missing ws_ids stay in the
        # snapshot list so they still surface as ``not_found`` in
        # ``_snapshot_all`` and exit via the not_found fail-fast in the
        # loop.  Predicate shared with ``_snapshot_all`` via
        # :meth:`_row_in_own_subtree`.
        # A failed read here only skips the wake registration: the heartbeat
        # still paces the loop, and the snapshot's own read raises.
        try:
            pre_rows = self._storage.get_workstreams_batch(cleaned)
        except Exception:
            log.debug("coord_client.wait.ownership_filter_failed", exc_info=True)
            pre_rows = {wid: None for wid in cleaned}
        own_subtree = [wid for wid in cleaned if self._row_in_own_subtree(wid, pre_rows.get(wid))]
        bus = self._child_event_bus
        if wake_event is None:
            wake_event = threading.Event()
        if own_subtree:
            bus.register_waiter(own_subtree, event=wake_event)
        try:
            while True:
                # Clear BEFORE the storage snapshot to close the
                # subscribe/check race: any ``notify`` between clear
                # and the next ``wake_event.wait`` leaves the Event
                # set, so the wait returns immediately and the loop
                # re-snapshots without losing the wake-up.  The same
                # holds for the caller's ``interrupt``, consulted after
                # this clear.
                wake_event.clear()
                results, pending_stored, first_stalls = _snapshot_all()
                last_results = results
                if progress_callback is not None:
                    try:
                        progress_callback(results, time.monotonic() - start)
                    except Exception:
                        log.debug("coord_client.wait.progress_cb_failed", exc_info=True)
                real_terminal = [_is_real_terminal(snap) for snap in results.values()]
                # Fail fast on unobservable members — foreign, nonexistent,
                # or hard-deleted mid-wait.  Checked BEFORE the since-diff
                # and mode conditions: an unobservable member invalidates
                # the requested wait regardless of what the rest are doing
                # (``mode='all'`` could never satisfy; ``mode='any'`` /
                # ``since`` could "succeed" while silently dropping a
                # lane).  The snapshot already collapsed foreign and
                # missing into one ``not_found`` shape, so exiting here
                # leaks nothing a single-tick wait wouldn't.
                not_found_ids = [
                    wid for wid, snap in results.items() if snap.get("state") == "not_found"
                ]
                if not_found_ids:
                    break
                # Only the mode condition sets ``complete``.  Under
                # ``mode='all'`` every ws_id actually finished observable
                # work: ``not_found`` members can't ride along to a
                # "complete" result — the fail-fast above exits first — so
                # ``complete=True`` means every lane really resolved.
                mode_met = any(real_terminal) if mode == "any" else all(real_terminal)
                # ``since`` adds a trigger, not a completion: any diff on a
                # ws_id that IS in ``since_map`` also ends the wait, named in
                # ``changed`` (``results`` is keyed in request order), while
                # ``complete`` stays with the mode condition — a child that
                # only moved on (idle -> thinking) must not read as done.  An
                # unchanged entry triggers nothing, so an unchanged child that
                # is already real-terminal still meets the mode condition.
                # ws_ids absent from ``since_map`` are ignored here — they
                # count toward the mode condition only, so a disjoint
                # since-dict can't end the wait on tick one.
                changed = [
                    wid
                    for wid, snap in results.items()
                    if wid in since_map
                    and _diff_since(snap, since_map[wid], pending_stored.get(wid))
                ]
                # A message a child hasn't started within
                # ``_DISPATCH_STALL_AFTER_S`` also ends the first wait to see
                # it, so the model can look at the child; ``complete`` still
                # follows the mode condition alone.
                if mode_met or changed or first_stalls:
                    complete = mode_met
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                # The caller's reason to stop early, consulted only where
                # the loop would otherwise block: a tick that met the mode
                # condition, saw a ``since`` change or a first stall broke
                # above.
                reason = interrupt() if interrupt is not None else None
                if reason:
                    interrupted = reason
                    break
                # Block until a child state-change notify fires, the
                # caller sets the Event, or the heartbeat cap expires (so
                # a stuck child still emits a periodic ``wait_progress``
                # for SSE listeners).  Heartbeat cap is the only timer.
                # See ``WAIT_HEARTBEAT_INTERVAL`` (module top) for the
                # worst-case completion-latency rationale: 2 s is a
                # deliberate 4x trade vs the pre-bus 0.5 s poll.  Foreign
                # / missing ids can't park here past one tick: the
                # not_found fail-fast above exits on the tick that
                # observes them.
                wake_event.wait(min(remaining, self._WAIT_HEARTBEAT_INTERVAL))
        finally:
            # Always unregister so a crash mid-wait can't leak the
            # registration past one wait's lifetime.  Bus discards
            # empty buckets so long-lived buses don't accumulate dead
            # keys after many waits.  Unregister against the same
            # ``own_subtree`` list the register call used — passing
            # ``cleaned`` here would silently no-op for foreign ids
            # but pass an unknown bucket to ``unregister_waiter``.
            if own_subtree:
                bus.unregister_waiter(own_subtree, wake_event)
        # Fresh per-ws dicts (the helper never mutates ``last_results``) so
        # any in-flight ``wait_progress`` SSE event still holds a reference
        # to the tick's pre-enrichment snapshot — its shape is documented as
        # separate from the returned tool result and must not silently grow
        # new fields just because the wait completed.
        enriched_results = _enrich_wait_results(
            self._storage,
            last_results,
            complete=complete,
            not_found=bool(not_found_ids),
            changed=changed,
        )
        response: dict[str, Any] = {
            "results": enriched_results,
            "complete": complete,
            "elapsed": round(time.monotonic() - start, 3),
            "mode": mode,
        }
        if since_map:
            # Every usable ``since`` gets an answer: the ids whose change
            # ended the wait, or ``[]`` when something else ended it.
            response["changed"] = changed
        if interrupted:
            response["interrupted"] = interrupted
        if first_stalls and not not_found_ids:
            # Stalls first seen on the tick that ended the wait, which they
            # ended unless something else did on that tick too.  A timeout or
            # an interrupt never carries one: a first stall ends the wait
            # before either is checked.  A not_found abort is an error the
            # model fixes and waits again on, so it leaves them for that wait.
            response["stalled"] = list(first_stalls)
            self._mark_stalls_reported(first_stalls.values())
        if not_found_ids:
            # The wait aborted on unobservable members — surface a loud
            # top-level error with recovery hints (did-you-mean + child
            # roster) so a garbled id reads as "fix the id and re-issue",
            # not as a dead child.  Hints reference only this
            # coordinator's own children; foreign and nonexistent ids
            # produce identical payloads (no existence oracle).
            hint_roster = self._roster_hint()
            hints = [self._ws_ref_error(wid, roster=hint_roster) for wid in not_found_ids]
            response["not_found"] = [_trim_ws_ref_hint(h) for h in hints]
            response["error"] = " | ".join(str(h.get("error") or "") for h in hints)[
                :_WS_REF_ERROR_TEXT_CAP
            ]
            response.update(_roster_fields(hints[0]))
        return response

    # -- model-invoked read ops (direct storage) ---------------------------

    def list_children(
        self,
        parent_ws_id: str,
        *,
        state: str | None = None,
        skill: str | None = None,
        limit: int = 100,
        include_closed: bool = False,
    ) -> dict[str, Any]:
        """Return children of ``parent_ws_id`` excluding other coordinators.

        ``skill`` matches on ``skill_id`` (template id) when provided.
        ``include_closed`` controls whether soft-closed children appear;
        default False so the common "what's active?" query doesn't have
        to filter them out post-hoc.  Explicit ``state="closed"`` filter
        still works regardless (overrides the default).  Deleted rows
        are never returned because hard-delete cascades the row out of
        storage.

        Returns a dict ``{"children": [...], "truncated": bool}``.  The
        ``truncated`` flag is ``True`` when the SQL fetch returned a full
        ``limit``-sized page — the model can signal to the user there may
        be more rows and request pagination.  ``kind`` is pushed into the
        SQL query so coordinator-siblings never burn the row budget here.

        Cross-tenant guard: the coordinator's LLM input is untrusted
        (prompt injection is a first-class threat), so ``parent_ws_id``
        is constrained to the coordinator's own ws_id.  A model that
        emits some other ws_id gets an empty result rather than a peek
        into another tenant's subtree.
        """
        if parent_ws_id != self._coord_ws_id:
            return {"children": [], "truncated": False}
        # Tenant filter: push the coord's owner into SQL.  Children of a
        # coord share its owner by construction (the create-path
        # parent_ws_id gate at server.py enforces this), but the filter
        # is defense-in-depth for migration-era rows where that gate
        # didn't exist yet.
        raw = _read_or_raise(
            self._coord_ws_id,
            "children",
            "the list of your children could not be read.",
            lambda: self._storage.list_workstreams(
                limit=limit,
                parent_ws_id=parent_ws_id,
                kind=WorkstreamKind.INTERACTIVE,
                user_id=self._user_id or None,
            ),
        )
        # ``deleted`` stays in the filter set so any legacy/synthetic row
        # that still carries that state (e.g. unmigrated data) is treated
        # as terminal.  Hard-delete cascades the row out of storage in the
        # normal path, so this only affects edge cases.
        _terminal_states = {"closed", "deleted"}
        children: list[dict[str, Any]] = []
        for row in raw:
            # Dict access via ``._mapping`` is resilient to SELECT
            # column-order changes; a positional row[6] lookup would
            # silently corrupt the response if a future migration added
            # a column earlier in the projection.
            try:
                m = row._mapping  # SQLAlchemy Row
            except AttributeError:
                # Fallback for non-Row tuples (test doubles, etc.).
                m = {
                    "ws_id": row[0],
                    "node_id": row[1],
                    "name": row[2],
                    "state": row[3],
                    "created": row[4],
                    "updated": row[5],
                    "kind": WorkstreamKind.from_raw(row[6] if len(row) > 6 else None),
                    "parent_ws_id": row[7] if len(row) > 7 else None,
                    "skill_id": row[8] if len(row) > 8 else None,
                    "skill_version": row[9] if len(row) > 9 else None,
                }
            if state is not None and m["state"] != state:
                continue
            # Default-exclude terminal states.  An explicit state
            # filter takes precedence (caller asking for state="closed"
            # clearly wants them); only drop terminal rows when the
            # caller didn't specify a state at all.
            if state is None and not include_closed and m["state"] in _terminal_states:
                continue
            child: dict[str, Any] = {
                "ws_id": m["ws_id"],
                "node_id": m["node_id"],
                "name": m["name"],
                "state": m["state"],
                "created": m["created"],
                "updated": m["updated"],
                "kind": m["kind"],
                "parent_ws_id": m["parent_ws_id"],
            }
            if skill is not None:
                # skill_id / skill_version are projected by list_workstreams —
                # no per-row get_workstream round-trip needed.
                if m["skill_id"] != skill:
                    continue
                child["skill_id"] = m["skill_id"]
                child["skill_version"] = m["skill_version"]
            children.append(child)
        # The DB filled a full page → more matching rows may exist behind
        # the cap; tell the model so it can re-query with a narrower filter
        # or larger limit.  Python-side post-filtering is unrelated to
        # whether the DB has more pages.
        truncated = len(raw) >= limit
        return {"children": children, "truncated": truncated}

    # Auto-metadata keys that expose internal network topology (RFC 1918
    # addresses, interface maps) without contributing to any routing
    # decision a coordinator makes.  Stripped from the default response
    # so the output guard's private_ip_disclosure check doesn't fire on
    # every ``list_nodes`` call.  Operators who need this for
    # debugging can opt back in via ``include_network_detail=True``.
    _NODES_NETWORK_KEYS: ClassVar[frozenset[str]] = frozenset({"interfaces"})

    # A node counts as "routable" for coordinator spawn targeting when
    # its service-registry heartbeat is within this window.  Matches
    # the default max_age_seconds on storage.list_services and the
    # ClusterCollector's own discovery freshness.
    _NODES_HEARTBEAT_WINDOW_S: ClassVar[int] = 120

    def list_nodes(
        self,
        *,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
        include_network_detail: bool = False,
        include_inactive: bool = False,
    ) -> dict[str, Any]:
        """Return ``{"nodes": [...], "truncated": bool}``.

        Each row carries the node's metadata dict — both auto-populated
        keys (``arch``, ``cpu_count``, ``fqdn``, ``hostname``, ``os``,
        ``os_release``, ``python``; always present, ``source="auto"``) and
        operator-supplied user keys (deployment-specific, ``source="user"``).
        ``filters`` matches all key=value pairs (AND semantics) and is
        pushed into SQL via ``filter_nodes_by_metadata`` — no per-row
        lookups.

        Internal network metadata (``interfaces`` — container IPs and
        interface names) is stripped by default; pass
        ``include_network_detail=True`` to include it.  The model never
        needs this for routing decisions (routing is by capability/region
        tags) and it trips the private-IP output guard.

        Storage stores metadata values as JSON-encoded strings (the write
        path in ``server.py`` / ``admin.py`` / ``console/server.py`` all
        go through ``json.dumps``).  Filter values get re-encoded so the
        stored-text comparison succeeds, and read values get decoded so
        the model sees the natural Python form (``"x86_64"`` not
        ``'"x86_64"'``, ``4`` not ``"4"``).
        """
        page_size = max(1, min(int(limit), 500))
        # Liveness filter: node_metadata rows persist across node
        # restarts and never get deleted automatically, so
        # ``get_all_node_metadata`` returns every node that ever
        # registered — including long-dead container ids.  Intersect
        # against the service registry (last_heartbeat within
        # _NODES_HEARTBEAT_WINDOW_S) so target_node suggestions actually
        # route.  Operators debugging stale registrations can pass
        # include_inactive=True.
        active_ids: set[str] | None = None
        if not include_inactive:
            services = _read_or_raise(
                self._coord_ws_id,
                "live_nodes",
                "the list of live nodes could not be read.",
                lambda: self._storage.list_services(
                    "server", max_age_seconds=self._NODES_HEARTBEAT_WINDOW_S
                ),
            )
            active_ids = {s["service_id"] for s in services if s.get("service_id")}

        if filters:
            # Filtered case: narrow to the matching ids first, then pull
            # metadata only for the ``page_size``-bounded slice.  Avoids
            # the full-cluster ``get_all_node_metadata`` scan when the
            # model is asking for a handful of nodes.  Per-node lookups
            # are bounded at 500 by the limit clamp.
            encoded_filters = {str(k): json.dumps(v) for k, v in filters.items()}
            matching = _read_or_raise(
                self._coord_ws_id,
                "node_metadata",
                _NODE_METADATA_READ_FAILED,
                lambda: self._storage.filter_nodes_by_metadata(encoded_filters),
            )
            if active_ids is not None:
                matching = {nid for nid in matching if nid in active_ids}
            node_ids = sorted(matching)
            truncated = len(node_ids) > page_size
            node_ids = node_ids[:page_size]
            meta_rows_by_node: dict[str, list[dict[str, Any]]] = _read_or_raise(
                self._coord_ws_id,
                "node_metadata",
                _NODE_METADATA_READ_FAILED,
                lambda: {nid: self._storage.get_node_metadata(nid) for nid in node_ids},
            )
        else:
            # Unfiltered case: one wide query.  The caller is paging
            # through the whole cluster and needs metadata for every
            # node anyway — per-node lookups would be a true N+1.
            all_meta = _read_or_raise(
                self._coord_ws_id,
                "node_metadata",
                _NODE_METADATA_READ_FAILED,
                self._storage.get_all_node_metadata,
            )
            meta_node_ids = set(all_meta.keys())
            if active_ids is not None:
                meta_node_ids &= active_ids
            node_ids = sorted(meta_node_ids)
            truncated = len(node_ids) > page_size
            node_ids = node_ids[:page_size]
            meta_rows_by_node = {nid: all_meta.get(nid, []) for nid in node_ids}
        nodes: list[dict[str, Any]] = []
        for nid in node_ids:
            meta: dict[str, dict[str, Any]] = {}
            for r in meta_rows_by_node.get(nid, []):
                key = r.get("key")
                if not key:
                    continue
                key_str = str(key)
                if not include_network_detail and key_str in self._NODES_NETWORK_KEYS:
                    continue
                raw_value = r.get("value", "")
                try:
                    decoded = json.loads(raw_value) if isinstance(raw_value, str) else raw_value
                except (TypeError, ValueError, RecursionError):
                    decoded = raw_value
                meta[key_str] = {
                    "value": decoded,
                    "source": str(r.get("source", "")),
                }
            # Project ``metadata.models`` (a list of
            # ``{alias, provider, healthy, offered}`` written by the node's
            # heartbeat loop — see ``_collect_node_models_metadata``
            # in ``turnstone/server.py``) down to the rows offered to a
            # coordinator, and those down to the healthy-alias
            # shortlist the coordinator passes back as ``model=`` to
            # ``spawn_workstream`` / ``spawn_batch``.  The top-level
            # field is named ``model_aliases`` (not ``models``) so it
            # doesn't collide with ``metadata.models`` — the two
            # carry different shapes (list of strings vs list of
            # dicts) and a coord that conflates them gets a runtime
            # error.  Empty list when the node hasn't published a
            # models entry yet — older nodes without the heartbeat-
            # side projection, or a brand new node mid-startup before
            # the first metadata write.
            models_entry = meta.get("models", {}).get("value")
            healthy_aliases: list[str] = []
            if isinstance(models_entry, list):
                offered_rows = [
                    {k: v for k, v in row.items() if k != "offered"}
                    for row in models_entry
                    if isinstance(row, dict) and row.get("offered", True)
                ]
                meta["models"]["value"] = offered_rows
                for row in offered_rows:
                    if not row.get("healthy", False):
                        continue
                    alias = row.get("alias")
                    if isinstance(alias, str) and alias:
                        healthy_aliases.append(alias)
            nodes.append(
                {
                    "node_id": nid,
                    "metadata": meta,
                    "model_aliases": healthy_aliases,
                }
            )
        return {"nodes": nodes, "truncated": truncated}

    # ------------------------------------------------------------------
    # tasks — coordinator-local planning state persisted on workstream_config
    # ------------------------------------------------------------------

    def tasks_get(self, ws_id: str) -> dict[str, Any]:
        """Return the task envelope ``{"version": 1, "tasks": [...]}``.

        Corrupt / legacy config rows return an empty envelope rather than
        raising — a hand-edited DB shouldn't break the read path, and the
        mutating methods take the corrupt flag from ``_load_task_envelope``
        and refuse to overwrite.  A failed storage read is different:
        nothing was read, so it raises :class:`CoordinatorReadError` here,
        as for the mutators, instead of answering that there are no tasks.
        """
        env, _ = self._load_task_envelope(ws_id)
        return env

    def _load_task_envelope(self, ws_id: str) -> tuple[dict[str, Any], bool]:
        """Return ``(envelope, corrupt)``; ``corrupt=True`` iff the stored
        payload is non-empty and unparseable as the expected shape.

        Enforces the coordinator's cross-tenant guard (untrusted LLM input
        cannot be used to peek at another coordinator's task list), then
        delegates to :func:`load_task_envelope` so the HTTP read endpoint
        and this method share the same decoder + corruption semantics.

        A failed storage read raises :class:`CoordinatorReadError`, which
        the ``tasks`` tool reports as the call's error.  Every caller reads
        before it writes, so nothing has changed when it raises and the
        call can be retried.
        """
        empty: dict[str, Any] = {"version": 1, "tasks": []}
        if ws_id != self._coord_ws_id:
            return empty, False
        return _read_or_raise(
            ws_id,
            "task_list",
            "the stored task list could not be read; no task was changed.",
            lambda: load_task_envelope(self._storage, ws_id),
        )

    def _save_tasks(
        self,
        ws_id: str,
        envelope: dict[str, Any],
        lease: LeaseFence | None,
    ) -> None:
        # Save only the ``tasks`` key so concurrent writers to other
        # workstream_config keys (e.g. reasoning_effort from the admin UI)
        # aren't clobbered by a read-modify-write on the full row. ``lease``
        # is the coordinator session's owner-lease fence.
        self._storage.save_workstream_config(
            ws_id, {"tasks": json.dumps(envelope, separators=(",", ":"))}, lease=lease
        )

    def _task_lock(self, ws_id: str) -> threading.Lock:
        """Per-ws lock cached on the client.

        Coordinator tool execs run on a single worker thread so contention
        is unlikely in practice, but the lock is cheap defence-in-depth
        for any future caller (maintenance script, HTTP handler) that
        mutates the list outside the worker thread.
        """
        with self._task_lock_cache_lock:
            lk = self._task_lock_cache.get(ws_id)
            if lk is None:
                lk = threading.Lock()
                self._task_lock_cache[ws_id] = lk
            return lk

    def tasks_add(
        self,
        ws_id: str,
        *,
        title: str,
        status: str = "pending",
        child_ws_id: str = "",
        note: str = "",
        lease: LeaseFence | None = None,
    ) -> dict[str, Any]:
        if ws_id != self._coord_ws_id:
            return {"error": f"tasks scope violation: {ws_id}"}
        # Stored VERBATIM (bar the strip).  Sanitising here once looked
        # attractive — storage is the chokepoint every stored reader
        # shares — but the strict sanitiser also removes ``<`` and
        # ``>``, which silently rewrites ordinary planning text: a title
        # of "cut p99 latency to <200ms" would store as "...to 200ms",
        # inverting the constraint the model wrote.  That is precisely
        # the mutation ``TASK_TITLE_MAX``'s reject-don't-truncate rule
        # forbids, applied to a far wider character class than the
        # steering vectors it was aimed at.  Sanitisation therefore
        # belongs at each render, in the flavour that render's AUDIENCE
        # needs: the operator-facing ones (approval preview, tasks HTTP
        # read, idle-tasks card) use ``sanitize_display`` and KEEP
        # brackets, because they exist to show what storage holds; the
        # model-facing nudge body keeps ``sanitize_name`` and deletes
        # them, because it is interpolated into a system turn.  Storage
        # and the model's own ``tasks(list)`` see what the model sent.
        # ONE carve-out: text that sanitises to NOTHING is rejected
        # outright (``_unrenderable_error``) rather than stored — verbatim
        # storage is for text that renders somewhere; a value invisible on
        # every operator surface but re-read by the model on each ``list``
        # is a payload channel, not planning text.  That carve-out is
        # measured with ``sanitize_display``, so it now covers only the
        # genuinely-invisible class.
        clean_title = (title or "").strip()
        if not clean_title:
            return {"error": "title is required"}
        clean_note = (note or "").strip()
        if len(clean_title) > TASK_TITLE_MAX:
            return _too_long_error("title", len(clean_title), TASK_TITLE_MAX)
        if len(clean_note) > TASK_NOTE_MAX:
            return _too_long_error("note", len(clean_note), TASK_NOTE_MAX)
        # Length first (measured on what the model sent), THEN
        # renderability — a 250-char run of zero-widths should hear "too
        # long", not "unrenderable", so the two hints cannot mask each
        # other.
        if not sanitize_display(clean_title):
            return _unrenderable_error("title", len(clean_title))
        if clean_note and not sanitize_display(clean_note):
            return _unrenderable_error("note", len(clean_note))
        if status not in _TASK_STATUSES:
            return {"error": f"invalid status: {status}"}
        with self._task_lock(ws_id):
            envelope, corrupt = self._load_task_envelope(ws_id)
            if corrupt:
                return {
                    "error": (
                        "tasks envelope is corrupt on disk; refusing to "
                        "overwrite.  Inspect workstream_config.tasks manually "
                        "or clear it before retrying."
                    )
                }
            if len(envelope["tasks"]) >= _TASKS_MAX:
                return {
                    "error": (
                        f"tasks capacity reached ({_TASKS_MAX}).  "
                        "Remove completed tasks before adding more."
                    )
                }
            now = _utc_now_iso()
            task = {
                "id": "tsk_" + secrets.token_hex(6),
                "title": clean_title,
                "status": status,
                "child_ws_id": child_ws_id,
                "created": now,
                "updated": now,
            }
            # ``note`` is written only when non-empty, so the key is
            # absent on the overwhelming majority of rows.  The full
            # envelope is read and re-serialised on every mutation and
            # fed back to the model by ``tasks(action='list')``, where
            # ``tasks`` sits in ``_STRUCTURAL_FLOOR_TOOLS`` — an
            # always-present ``"note": ""`` on 200 rows would spend
            # budget on nothing and push the result closer to the
            # head+tail floor, which cuts mid-JSON.  Readers must
            # therefore treat the key as absent-by-default (there is no
            # backfill for rows written before this field existed), and
            # the absence goes all the way to the wire: the tasks
            # endpoint returns this envelope as unvalidated JSON with
            # its display sanitiser preserving the missing key (the
            # spec-side response model is generation-only and never
            # serves the route), and the FE tasks pane reads ``note``
            # truthily, rendering a note row only when a non-empty one
            # is present.
            if clean_note:
                task["note"] = clean_note
            envelope["tasks"].append(task)
            self._save_tasks(ws_id, envelope, lease)
            return task

    def tasks_update(
        self,
        ws_id: str,
        *,
        task_id: str,
        title: str | None = None,
        status: str | None = None,
        child_ws_id: str | None = None,
        note: str | None = None,
        lease: LeaseFence | None = None,
    ) -> dict[str, Any]:
        if ws_id != self._coord_ws_id:
            return {"error": f"tasks scope violation: {ws_id}"}
        if status is not None and status not in _TASK_STATUSES:
            return {"error": f"invalid status: {status}"}
        clean_note: str | None = None
        if note is not None:
            clean_note = note.strip()
            if len(clean_note) > TASK_NOTE_MAX:
                return _too_long_error("note", len(clean_note), TASK_NOTE_MAX)
            # ``""`` stays a legal CLEAR; only a non-empty note that
            # sanitises to nothing is rejected (see ``_unrenderable_error``).
            if clean_note and not sanitize_display(clean_note):
                return _unrenderable_error("note", len(clean_note))
        with self._task_lock(ws_id):
            envelope, corrupt = self._load_task_envelope(ws_id)
            if corrupt:
                return {"error": ("tasks envelope is corrupt on disk; refusing to overwrite.")}
            for t in envelope["tasks"]:
                if t.get("id") == task_id:
                    if title is not None:
                        clean = title.strip()
                        if not clean:
                            return {"error": "title cannot be empty"}
                        if len(clean) > TASK_TITLE_MAX:
                            return _too_long_error("title", len(clean), TASK_TITLE_MAX)
                        if not sanitize_display(clean):
                            return _unrenderable_error("title", len(clean))
                        t["title"] = clean
                    if status is not None:
                        t["status"] = status
                    if child_ws_id is not None:
                        t["child_ws_id"] = child_ws_id
                    if clean_note is not None:
                        # ``note`` follows ``child_ws_id``, not ``title``:
                        # it is optional, so an empty string is a CLEAR
                        # rather than an error.  Deleting the key instead
                        # of storing "" keeps the absent-by-default shape
                        # ``tasks_add`` writes, so a cleared note costs
                        # the same as one that never existed.
                        if clean_note:
                            t["note"] = clean_note
                        else:
                            t.pop("note", None)
                    t["updated"] = _utc_now_iso()
                    self._save_tasks(ws_id, envelope, lease)
                    # t is a dict pulled out of a json-decoded list; mypy
                    # sees it as Any from the decode path.  Cast back to
                    # the annotated return type.
                    return dict(t)
            return {"error": f"task not found: {task_id}"}

    def tasks_remove(
        self, ws_id: str, *, task_id: str, lease: LeaseFence | None = None
    ) -> dict[str, Any]:
        """Remove a task by id.  Returns a result dict shaped like the
        other mutators — the caller can then distinguish scope violation
        vs corrupt envelope vs genuine not-found rather than collapsing
        all three into ``False`` (which would mis-report a corrupt DB
        as "task not found" to the coordinator LLM).
        """
        if ws_id != self._coord_ws_id:
            return {"error": f"tasks scope violation: {ws_id}"}
        with self._task_lock(ws_id):
            envelope, corrupt = self._load_task_envelope(ws_id)
            if corrupt:
                return {"error": ("tasks envelope is corrupt on disk; refusing to overwrite.")}
            before = len(envelope["tasks"])
            envelope["tasks"] = [t for t in envelope["tasks"] if t.get("id") != task_id]
            if len(envelope["tasks"]) == before:
                return {"error": f"task not found: {task_id}"}
            self._save_tasks(ws_id, envelope, lease)
            return {"ok": True, "task_id": task_id}

    def tasks_reorder(
        self, ws_id: str, *, task_ids: list[str], lease: LeaseFence | None = None
    ) -> dict[str, Any]:
        """Reject unless ``task_ids`` is an exact permutation of the
        current set — prevents silent task loss from a partial reorder.
        """
        if ws_id != self._coord_ws_id:
            return {"error": f"tasks scope violation: {ws_id}"}
        with self._task_lock(ws_id):
            envelope, corrupt = self._load_task_envelope(ws_id)
            if corrupt:
                return {"error": ("tasks envelope is corrupt on disk; refusing to overwrite.")}
            current = [t.get("id") for t in envelope["tasks"]]
            if set(task_ids) != set(current) or len(task_ids) != len(current):
                return {
                    "error": (
                        "task_ids must be a permutation of the existing set. "
                        f"current={sorted(filter(None, current))}"
                    ),
                }
            by_id = {t.get("id"): t for t in envelope["tasks"]}
            envelope["tasks"] = [by_id[tid] for tid in task_ids]
            self._save_tasks(ws_id, envelope, lease)
            return {"ok": True, "order": task_ids}

    def inspect(
        self,
        ws_id: str,
        *,
        message_limit: int = 20,
        include_provider_content: bool = False,
    ) -> dict[str, Any]:
        """Return persisted workstream state + tail-N messages.

        Cross-tenant guard: the coordinator's LLM input is untrusted, so
        the inspectable scope is restricted to (a) the coordinator
        itself or (b) one of its own children — ``parent_ws_id`` AND
        ``user_id`` parity via :meth:`_row_in_own_subtree`, matching
        the wait / mutating paths.  Any other ws_id returns the same
        not-found shape used for genuine misses, avoiding an existence
        oracle.

        ``include_provider_content`` defaults to False.  Provider-native
        content blocks (``_provider_content`` / ``provider_blocks``)
        duplicate the plain ``content`` string and roughly double the
        response size on longer conversations.  The model only needs
        them for provider-fidelity replay tooling; regular inspect
        calls get the trimmed shape.

        A child that hasn't started a message this client dispatched to it
        reports ``state`` ``starting`` or ``stalled`` with ``dispatch_age_s``,
        as :meth:`wait_for_workstream` does; its messages are returned as read.
        """
        resolved, ref_err = self._resolve_ws_ref(ws_id)
        if ref_err is not None:
            return ref_err
        ws_id = resolved
        read_at = time.monotonic()
        full = _read_or_raise(
            ws_id,
            "workstream",
            "the workstream could not be read.",
            lambda: self._storage.get_workstream(ws_id),
        )
        # Misses return the same did-you-mean payload for nonexistent and
        # cross-tenant rows alike, so the existence-leak guarantee is
        # preserved while a garbled id stays recoverable in one
        # round-trip (the structured ``ws_id`` field echoes the value
        # the caller asked about).
        if full is None:
            return self._ws_ref_error(ws_id, roster=self._roster_hint())
        # Ownership parity with every other verb: parent AND user_id
        # (``_row_in_own_subtree``).  The parent-only check this
        # replaces let a forged / migration-era row (parent_ws_id=coord,
        # user_id=other-tenant) be read through inspect while the wait
        # and mutating paths rejected the same shape (#506).
        if not self._row_in_own_subtree(ws_id, full):
            return self._ws_ref_error(ws_id, roster=self._roster_hint())

        # repair=False — inspect is a display read (admin viewing a
        # child's history in the tree UI).  The LLM-context repair pass
        # would strip trailing partial turns the operator is watching.  A
        # failed read raises rather than inspecting as an empty history,
        # which the model would read as a child that produced nothing.
        def _history(limit: int | None) -> list[Any]:
            return _read_or_raise(
                ws_id,
                "history",
                "the workstream's history could not be read.",
                lambda: self._storage.load_messages(ws_id, limit=limit, repair=False),
            )

        if message_limit and message_limit > 0:
            # The row cap bounds the read to the tail; slicing again gives
            # the exact count.  A tool-call group split at the cap's edge
            # can leave fewer messages than rows, so a read that comes back
            # short of the limit falls back to the whole history: either
            # the history is short and the second read cheap, or rare.
            messages: list[Any] = _history(2 * message_limit + 8)[-message_limit:]
            if len(messages) < message_limit:
                messages = _history(None)[-message_limit:]
        else:
            messages = _history(None)
        # Intent-judge verdicts are deliberately NOT surfaced here.
        # Their fields (``recommendation="review"``, ``user_decision="policy"``
        # for auto-approved-by-policy, etc.) read as workflow status to
        # coordinator LLMs and produced repeated misreads of healthy
        # children as "stuck on policy review".  The child's actual
        # blocking status lives on the ``state`` field (``"attention"``)
        # and the ``live.pending_approval`` block — both still present
        # in the result below.  Verdict history remains queryable
        # through the admin / audit surfaces.
        result: dict[str, Any] = {
            # ``lease_node_id`` is an internal routing hint, not child state.
            **{key: value for key, value in full.items() if key != "lease_node_id"},
            "messages": _serialize_messages(
                messages, include_provider_content=include_provider_content
            ),
        }
        # After the history read, so a turn that ended before it shows by its tokens.
        pending_dispatch = self._inspect_dispatch_state(ws_id, full, read_at)
        if pending_dispatch is not None:
            result["state"], result["dispatch_age_s"] = pending_dispatch
        # Surface the operator-supplied close reason (persisted via
        # workstream_config by the server's close handler) and any
        # last-error text persisted by the worker-thread error path.
        # Only the terminal-state shapes can carry these — gating on
        # state avoids a per-inspect DB read on the hot live-child path.
        if result.get("state") in {"closed", "error", "deleted"}:
            cfg = (
                _read_or_raise(
                    ws_id,
                    "close_reason",
                    "the workstream's close reason and last error could not be read.",
                    lambda: self._storage.load_workstream_config(ws_id),
                )
                or {}
            )
            close_reason = cfg.get("close_reason")
            if close_reason:
                result["close_reason"] = close_reason
            last_error = cfg.get(LAST_ERROR_CONFIG_KEY)
            if last_error and result.get("state") == "error":
                # Only attach on error rows — closed/deleted may carry a
                # historic last_error from a prior failed turn that was
                # later resolved, and surfacing it would mislead the
                # coordinator into thinking the close was an error close.
                # The result key is the public API surface read by the
                # coord LLM via inspect_workstream — match the storage
                # key for symmetry, but don't import a constant that
                # would couple internal storage layout to the model
                # contract.
                result["last_error"] = last_error
        live = self._fetch_cluster_live(ws_id)
        if live is not None:
            result["live"] = live
        return result

    def _fetch_cluster_live(self, ws_id: str) -> dict[str, Any] | None:
        """Optionally merge live state from the cluster-inspect endpoint.

        Best-effort: an error / non-2xx / missing ``live`` key all fall
        back to ``None`` so a node outage never breaks ``inspect``.  The
        model-facing tool schema is unchanged — the returned dict just
        gains an optional ``live`` key when available.

        Permission inheritance: the coordinator's per-session JWT carries
        the creator's scopes and permissions (see
        :class:`CoordinatorTokenManager`).  The cluster-inspect endpoint
        is gated on ``admin.cluster.inspect`` — creators without that
        permission get a 403 here and ``inspect`` silently degrades to
        storage-only.  This is correct behavior (the coordinator cannot
        exceed its creator's privilege), not a bug.  Operators who want
        live state in coordinator outputs must explicitly grant
        ``admin.cluster.inspect`` to those users.
        """
        # Short-TTL cache: repeated inspect() against the same child
        # (e.g. a model walking its children in a loop) amortizes to
        # one HTTP call per 2s instead of one per inspect.
        now = time.time()
        with self._live_cache_lock:
            cached = self._live_cache.get(ws_id)
            if cached is not None and now - cached[0] < _LIVE_CACHE_TTL_SECONDS:
                # LRU touch — move the fresh entry to the most-recent
                # position so it's not the next eviction candidate.
                self._live_cache.move_to_end(ws_id)
                return cached[1]
        try:
            # limit=0: only the live block is used, so the route skips
            # loading and sending a message tail.
            url = f"{self._base_url}/v1/api/cluster/ws/{ws_id}/detail?limit=0"
            # 1s timeout is ample for a same-host console call.  The
            # previous 2s was conservatively generous and stalled the
            # session thread visibly when a node was unhealthy.
            resp = self._http.get(url, headers=self._headers(), timeout=1.0)
        except REQUEST_FAILURES:
            log.debug("coord_client.cluster_inspect.http_error ws=%s", ws_id, exc_info=True)
            self._store_live_cache(ws_id, now, None)
            return None
        if resp.status_code < 200 or resp.status_code >= 300:
            self._store_live_cache(ws_id, now, None)
            return None
        try:
            payload = resp.json()
        except (ValueError, RecursionError):
            self._store_live_cache(ws_id, now, None)
            return None
        if not isinstance(payload, dict):
            self._store_live_cache(ws_id, now, None)
            return None
        live = payload.get("live")
        result: dict[str, Any] | None = live if isinstance(live, dict) else None
        if result is not None and not result.get("tokens"):
            # Idle children's live block carries tokens=0 because the
            # node-dashboard counters only surface in-flight values; fall
            # back to the persisted aggregate so a child that already
            # burned thousands doesn't read as 0.  Folded into the live
            # cache (not done at the inspect call site) so back-to-back
            # inspects of an idle child don't each fire a fresh
            # ``sum_workstream_tokens`` aggregation.
            try:
                persisted = self._storage.sum_workstream_tokens(ws_id)
            except Exception:
                # A failed read is not a zero: leave the count out rather
                # than report a child that spent nothing.  Cached like the
                # other failures, so a burst of inspects asks once per TTL.
                log.debug("coord_client.sum_tokens.failed ws=%s", ws_id, exc_info=True)
                result = {key: value for key, value in result.items() if key != "tokens"}
            else:
                if persisted:
                    result = {**result, "tokens": persisted}
        self._store_live_cache(ws_id, now, result)
        return result

    _LIVE_CACHE_MAX = 256

    def _store_live_cache(self, ws_id: str, ts: float, value: dict[str, Any] | None) -> None:
        """Write an entry and evict the oldest if over the cap.

        Thread-safe: all mutation + eviction happens under
        ``_live_cache_lock``.  Eviction is LRU — ``OrderedDict`` orders
        by insertion order, ``move_to_end`` on read turns it into the
        LRU touch, and ``popitem(last=False)`` drops the least-recent.
        """
        with self._live_cache_lock:
            if ws_id in self._live_cache:
                self._live_cache.move_to_end(ws_id)
            self._live_cache[ws_id] = (ts, value)
            while len(self._live_cache) > self._LIVE_CACHE_MAX:
                self._live_cache.popitem(last=False)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


_PROVIDER_FIDELITY_KEYS: frozenset[str] = frozenset({"_provider_content", "provider_blocks"})
_PRIVATE_MESSAGE_KEYS: frozenset[str] = frozenset(
    {"_commit_key", "_provenance", "_native_tokens", "_time"}
)


def _serialize_messages(
    rows: list[Any], *, include_provider_content: bool = False
) -> list[dict[str, Any]]:
    """Normalize load_messages rows to JSON-friendly dicts.

    ``load_messages`` historically returns provider-specific message dicts
    (``role``/``content``/``tool_name``/...).  Keep the passthrough but
    ensure the list is serializable.

    When ``include_provider_content=False`` (default), strip
    provider-native content blocks — they duplicate the plain
    ``content`` string and roughly double response size on longer
    conversations.  Callers that need the full provider-fidelity
    payload (replay tooling, round-trip tests) pass True to restore.
    """
    out: list[dict[str, Any]] = []
    for r in rows:
        if isinstance(r, dict):
            if include_provider_content:
                out.append({k: v for k, v in r.items() if k not in _PRIVATE_MESSAGE_KEYS})
            else:
                out.append(
                    {
                        k: v
                        for k, v in r.items()
                        if k not in _PROVIDER_FIDELITY_KEYS and k not in _PRIVATE_MESSAGE_KEYS
                    }
                )
        else:
            # Fall back to a string repr so at least something lands.
            out.append({"raw": str(r)})
    return out


# ---------------------------------------------------------------------------
# inspect_workstream — tiered output compression
# ---------------------------------------------------------------------------
#
# A coord doing a fan-out wave of inspect_workstream calls against
# tool-heavy children can blow the context budget on raw output alone
# (one child with a 100 KB bash result × N children).  The previous
# safety net was ``_truncate_output``'s head+tail strategy, which
# silently drops *middle* messages — exactly the wrong shape for a
# coordinator trying to understand a child's trajectory (the LAST
# message tells the model what the child concluded; the FIRST sets
# the brief; the middle is the connective tissue).
#
# The three-tier degradation pattern matches the ``search`` tool's
# Tier-1/Tier-2/Tier-3 ladder at ``session.py:_format_search_results``.
# First tier whose serialized size fits the budget wins; the LLM
# learns which tier it got via the ``_tier`` field in the response
# (no API change to the coordinator tool).
#
# The executor passes the smaller of this budget and the cap the result
# fold will apply, so the head+tail safety net never fires for a tier
# that fit — that strategy silently drops middle messages, which is
# exactly the pathology this formatter exists to avoid.

_INSPECT_OUTPUT_BUDGET: int = 32_768
# Per-message head/tail snip when Tier 2 needs to compress content.
# Head dominates because the first ~600 chars of an assistant message
# usually contains the conclusion / direction; the tail is the
# follow-through.  Tool results compress similarly: head shows what
# the tool was asked / what it found at the top; tail shows the final
# state / error suffix.
_INSPECT_MSG_CONTENT_HEAD: int = 600
_INSPECT_MSG_CONTENT_TAIL: int = 300
# Skeleton-tier preview length on the last assistant message.  Single
# value because the skeleton wants ONE meaningful signal ("what did
# the child last say"), not a head/tail snip.
_INSPECT_SKELETON_LAST_PREVIEW: int = 400

# Snip lengths for tool-call ``function.arguments`` strings on
# assistant turns.  Tighter than content snipping because tool calls
# often appear in clusters (10+ per turn for a fan-out) and the
# arguments JSON is dense — keep just enough to see what was invoked
# and the head of the args structure.
_INSPECT_TOOL_ARG_HEAD: int = 300
_INSPECT_TOOL_ARG_TAIL: int = 100

# Bytes ``_snip_head_tail`` reserves for the elision marker itself
# (``\n...[N chars elided]...\n``).  A text shorter than
# ``head + tail + this margin`` passes through unsnipped — snipping
# would cost more bytes (the marker) than it saves.
_INSPECT_ELISION_MARGIN: int = 64

# Message-list trim ladder for the compact tier when per-message
# content snipping alone doesn't free enough budget.  Each rung is
# ``(head_count, tail_count)`` — keep the first N + last M messages,
# elide the middle as ``{"_omitted": K}``.  Tail-weighted because the
# last assistant turn carries the load-bearing "what did the child
# conclude" signal (same rationale as ``_inspect_skeleton``'s
# last-assistant preview).  Tried in order; first rung whose
# serialized emission fits the budget wins.  Mirrors the per-file
# sample ladder in ``_format_search_results`` at session.py:254.
_INSPECT_LIST_TRIM_LADDER: tuple[tuple[int, int], ...] = ((20, 30), (10, 20), (5, 10))


def _snip_head_tail(text: str, head: int, tail: int) -> str:
    """Head/tail snip with elision marker; passthrough when shorter than threshold."""
    if not isinstance(text, str) or len(text) <= head + tail + _INSPECT_ELISION_MARGIN:
        return text
    elided = len(text) - head - tail
    return text[:head] + f"\n...[{elided} chars elided]...\n" + text[-tail:]


def _compact_tool_calls(tool_calls: Any) -> Any:
    """Snip ``function.arguments`` on each tool-call entry; keep ``id`` and
    ``function.name`` verbatim.

    OpenAI shape: ``[{"id": ..., "type": "function", "function":
    {"name": ..., "arguments": "<json-string>"}}, ...]``.  The
    arguments string is the dominant size term on a fan-out turn that
    issued many tool calls with multi-KB JSON arguments each;
    preserving them verbatim re-opens the same size pressure the
    compact tier is trying to relieve.  Non-list / non-dict entries
    pass through so a future shape change doesn't crash the formatter.
    """
    if not isinstance(tool_calls, list):
        return tool_calls
    out: list[Any] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            out.append(call)
            continue
        compact_call: dict[str, Any] = {}
        for k in ("id", "type"):
            v = call.get(k)
            if v:
                compact_call[k] = v
        func = call.get("function")
        if isinstance(func, dict):
            compact_func: dict[str, Any] = {}
            name = func.get("name")
            if name:
                compact_func["name"] = name
            args = func.get("arguments", "")
            if args:
                compact_func["arguments"] = _snip_head_tail(
                    args, _INSPECT_TOOL_ARG_HEAD, _INSPECT_TOOL_ARG_TAIL
                )
            compact_call["function"] = compact_func
        out.append(compact_call)
    return out


def _compact_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Tier-2 per-message projection: keep role + identifier keys, snip content + tool_calls.

    Tool-call linkage is the load-bearing "what happened" signal:
    ``tool_call_id`` on the result side matches an ``id`` in
    ``tool_calls`` on the issuing assistant turn.  Stripping
    ``tool_calls`` (the pre-fix shape) left tool results dangling
    against an invisible call — the audit reader could see "bash
    returned X" but not "the assistant asked for ``ls /tmp``".  The
    ``arguments`` string is the size offender, so we snip it head/tail
    rather than dropping the call entirely.
    """
    content = msg.get("content", "")
    snipped = _snip_head_tail(content, _INSPECT_MSG_CONTENT_HEAD, _INSPECT_MSG_CONTENT_TAIL)
    compact: dict[str, Any] = {"role": msg.get("role"), "content": snipped}
    # Tool-result linkage (result-side keys).
    for k in ("tool_name", "tool_call_id", "name"):
        v = msg.get(k)
        if v:
            compact[k] = v
    # Tool-call request linkage (issuing-side list), snipped per-call.
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        compact["tool_calls"] = _compact_tool_calls(tool_calls)
    return compact


def _inspect_skeleton(result: dict[str, Any]) -> dict[str, Any]:
    """Tier-3 fallback: state + counts + last assistant preview + terminal info.

    Drops every message, keeping only aggregate signal: state, message
    count, role distribution, and a short preview of the most recent
    assistant turn (the "what did this child last say" signal).
    Terminal-state fields (``close_reason``, ``last_error``) and the
    ``live`` block pass through unchanged because they're already small
    and load-bearing.
    """
    messages = result.get("messages") or []
    role_counts: dict[str, int] = {}
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role:
            role_counts[role] = role_counts.get(role, 0) + 1
    last_preview = ""
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        c = m.get("content", "")
        if isinstance(c, str) and c:
            last_preview = c[:_INSPECT_SKELETON_LAST_PREVIEW]
            if len(c) > _INSPECT_SKELETON_LAST_PREVIEW:
                last_preview += "..."
            break
    skeleton: dict[str, Any] = {
        # Storage row keys verbatim from ``get_workstreams_batch``
        # (the projection backing ``get_workstream`` → ``inspect()``):
        # ``ws_id``, ``skill_id``.  No fallback to ``id`` / ``skill``
        # — fail loud on storage column drift rather than silently
        # emitting null.
        "ws_id": result["ws_id"],
        "state": result.get("state"),
        "title": result.get("title"),
        "skill": result["skill_id"],
        "message_count": len(messages),
        "roles": role_counts,
        "last_assistant_preview": last_preview,
        "_tier": "skeleton",
        "_tier_note": (
            "Output exceeded the inspect_workstream budget at both full and compact "
            "tiers; skeleton-only.  Re-call with a smaller ``message_limit`` to fit "
            "the compact tier, or read individual messages via the storage admin path."
        ),
    }
    for k in ("close_reason", "last_error", "live"):
        v = result.get(k)
        if v:
            skeleton[k] = v
    # Present only for a ``starting`` / ``stalled`` child, and 0 is a real age.
    if "dispatch_age_s" in result:
        skeleton["dispatch_age_s"] = result["dispatch_age_s"]
    return skeleton


def _format_inspect_tiered(result: dict[str, Any], *, budget: int = _INSPECT_OUTPUT_BUDGET) -> str:
    """Serialize an ``inspect_workstream`` result with tiered degradation.

    Tier 1 (full):    every message verbatim — used when the size fits.
    Tier 2 (compact): per-message ``{role, head/tail-snipped content,
                      tool linkage, snipped tool_calls.arguments}`` for
                      every message, then a head+tail message-list trim
                      ladder when content snipping alone doesn't free
                      enough budget.
    Tier 3 (skeleton): no messages — counts + last assistant preview only.

    First emission whose JSON serialization fits ``budget`` wins.
    ``_tier`` appears on every non-error emission so the coordinator
    LLM (and any audit reader) can see which compression rung the
    output landed on without inferring from length.  Error-shape
    results (missing or cross-tenant ws_id) bypass tiering entirely —
    they're already small and the ``error`` key signals the shape.

    The intermediate Tier-2 list-trim rungs exist because content
    snipping alone fails on workloads where many small messages
    overflow the budget by sheer count (``message_limit=200`` × a few
    hundred chars each).  In that regime, dropping content-snipping
    saves zero bytes per message, so without the list-trim ladder
    Tier-2 produces output strictly larger than Tier-1 (added
    ``_tier_note``) and the formatter fell through to skeleton —
    losing every message when a head+tail message-list trim would
    have preserved dozens.  Mirrors the per-file sample ladder in
    ``_format_search_results`` (session.py:_SEARCH_TIER2_SAMPLE_LADDER).
    """
    if "error" in result:
        # Cross-tenant guard / not-found responses — pass through.
        return json.dumps(result, default=str, separators=(",", ":"))
    tier1 = {**result, "_tier": "full"}
    out1 = json.dumps(tier1, default=str, separators=(",", ":"))
    if len(out1) <= budget:
        return out1
    messages = result.get("messages") or []
    compact_msgs = [_compact_message(m) if isinstance(m, dict) else m for m in messages]
    tier2_note_full = (
        "Output exceeded the inspect_workstream budget at the full tier; messages "
        "are head/tail-snipped at "
        f"{_INSPECT_MSG_CONTENT_HEAD}/{_INSPECT_MSG_CONTENT_TAIL} chars.  Re-call "
        "with a smaller ``message_limit`` for a tighter tail, or include_provider_"
        "content=False if it was on."
    )
    tier2 = {
        **result,
        "messages": compact_msgs,
        "_tier": "compact",
        "_tier_note": tier2_note_full,
    }
    out2 = json.dumps(tier2, default=str, separators=(",", ":"))
    if len(out2) <= budget:
        return out2
    # Tier-2 list-trim ladder: keep head N + tail M, elide the middle.
    # Tail-weighted because the recent turns carry the load-bearing
    # signal ("what did the child conclude") — same reason
    # ``_inspect_skeleton`` keeps a last-assistant preview rather than
    # a first-user preview.
    total = len(compact_msgs)
    for head_n, tail_n in _INSPECT_LIST_TRIM_LADDER:
        if head_n + tail_n >= total:
            # Rung doesn't actually trim — would re-emit Tier-2 verbatim.
            continue
        omitted = total - head_n - tail_n
        trimmed: list[Any] = (
            compact_msgs[:head_n] + [{"_omitted": omitted}] + compact_msgs[-tail_n:]
        )
        tier2_trim_note = (
            f"Output exceeded the inspect_workstream budget at the compact tier; "
            f"keeping first {head_n} + last {tail_n} of {total} messages, eliding "
            f"{omitted} middle messages.  Re-call with a smaller ``message_limit`` "
            "to fit the full compact tier."
        )
        tier2_trim = {
            **result,
            "messages": trimmed,
            "_tier": "compact",
            "_tier_note": tier2_trim_note,
        }
        out2_trim = json.dumps(tier2_trim, default=str, separators=(",", ":"))
        if len(out2_trim) <= budget:
            return out2_trim
    skeleton = _inspect_skeleton(result)
    return json.dumps(skeleton, default=str, separators=(",", ":"))


# ---------------------------------------------------------------------------
# wait_for_workstream — last-message extraction
# ---------------------------------------------------------------------------


def _wait_result_json(value: Any) -> str:
    """Serialize a wait result, or one of its values, as the model reads it.

    :func:`_fit_wait_result` measures every size with this, so the room it shares is the room the
    sent string takes.
    """
    return json.dumps(value, separators=(",", ":"), default=str)


def _json_text_chars(text: str) -> int:
    """Characters ``text`` takes in :func:`_wait_result_json`'s output, without its quotes.

    Escapes count at their serialized width: a newline takes two characters, and a non-ASCII
    character six, or twelve outside the BMP.
    """
    return len(_wait_result_json(text)) - 2


def _json_text_prefix(text: str, limit: int) -> str:
    """The longest prefix of ``text`` that takes at most ``limit`` serialized characters."""
    # Every character takes at least one serialized character, so the prefix is at most ``limit``
    # long.  Serialized width only grows with the prefix, so a binary search finds the cut.
    lo, hi = 0, min(len(text), max(0, limit))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _json_text_chars(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def _share_room(sizes: dict[str, int], room: int) -> dict[str, int]:
    """Split ``room`` between entries of the given ``sizes``, fairly.

    Smallest first, each entry takes what it needs or an even share of the room still left,
    whichever is less, so entries under an even share take all they need and the larger ones split
    the rest evenly.
    """
    shares: dict[str, int] = {}
    room = max(0, room)
    order = sorted(sizes, key=sizes.__getitem__)
    for left, key in zip(range(len(order), 0, -1), order, strict=True):
        shares[key] = min(sizes[key], room // left)
        room -= shares[key]
    return shares


def _wait_states(results: dict[str, Any]) -> dict[str, Any]:
    """Each child's wait result entry without its message fields, as ``wait_ended`` carries it."""
    return {
        wid: (
            {key: value for key, value in entry.items() if key not in _WAIT_MESSAGE_FIELDS}
            if isinstance(entry, dict)
            else entry
        )
        for wid, entry in results.items()
    }


def _fit_wait_result(result: dict[str, Any], *, budget: int) -> str:
    """Serialize a wait result with its messages fitted into ``budget`` characters.

    A result that fits is sent as it is.  Otherwise as many messages as fit stay whole, status texts
    (a closed child, an unknown id) first and then the smallest, and the rest share what is left
    evenly, each cut from the end (the lead is usually more informative than the tail), marked
    ``truncated`` and given ``message_chars``, the whole message's length.  Keeping the smallest
    whole cuts the fewest messages, so the fewest need a follow-up read.  A message an earlier fit
    cut stays cut.  Only messages are cut, never a child's state, id or name, so the JSON survives
    any budget that holds the result with every message cut to nothing; below that the result goes
    out in its shortest form, the messages cheaper whole than cut kept whole and the rest emptied,
    and the fold's own cut decides.  ``result`` is never mutated.
    """
    entries = result.get("results")
    if not isinstance(entries, dict):
        return _wait_result_json(result)
    texts = {
        wid: entry["message"]
        for wid, entry in entries.items()
        if isinstance(entry, dict) and isinstance(entry.get("message"), str)
    }
    if not texts:
        return _wait_result_json(result)
    emptied = {wid: {**entries[wid], "message": ""} for wid in texts}
    skeleton = len(_wait_result_json({**result, "results": {**entries, **emptied}}))
    # A message takes at least its length in serialized characters, so a result over the budget
    # by this bound alone can't fit whole, and isn't serialized whole to find that out.
    if skeleton + sum(len(text) for text in texts.values()) <= budget:
        whole = _wait_result_json(result)
        if len(whole) <= budget:
            return whole
    # A message an earlier fit cut stays cut and keeps the whole message's length it carries.
    sticky = {
        wid
        for wid in texts
        if entries[wid].get("truncated") is True
        and isinstance(entries[wid].get("message_chars"), int)
    }
    whole_chars = {
        wid: entries[wid]["message_chars"] if wid in sticky else len(text)
        for wid, text in texts.items()
    }

    def _cut(wid: str, message: str) -> dict[str, Any]:
        return {
            **entries[wid],
            "message": message,
            "truncated": True,
            "message_chars": whole_chars[wid],
        }

    # Entry widths add up in the serialized result, so every choice is priced from the skeleton:
    # a whole message adds its width, a cut one its marker fields plus the text it keeps.  A marker
    # an odd entry would make negative counts as nothing, which only overprices the cut.
    marker = {
        wid: max(0, len(_wait_result_json(_cut(wid, ""))) - len(_wait_result_json(emptied[wid])))
        for wid in texts
    }
    # No message can stay whole past the room the skeleton leaves, and only one no wider than its
    # marker can be cheaper whole than cut, so none is measured past both.
    cap = max(budget - skeleton, *marker.values()) + 1
    sizes = {wid: _json_text_chars(text[:cap]) for wid, text in texts.items()}
    # Start from the shortest form: every message cut to nothing but those no wider than their
    # marker, which take less room whole, so it is never longer than the result whole.  Then keep
    # whole what still fits, status texts first and then the smallest, skipping any that doesn't,
    # so each message left out needs more than the room that is left.
    candidates = sorted(
        (wid for wid in texts if wid not in sticky),
        key=lambda wid: (texts[wid] not in _WAIT_SENTINELS, sizes[wid]),
    )
    whole_ids = {wid for wid in candidates if sizes[wid] <= marker[wid]}
    total = skeleton + sum(sizes[wid] if wid in whole_ids else marker[wid] for wid in texts)
    for wid in candidates:
        if wid not in whole_ids and total + sizes[wid] - marker[wid] <= budget:
            whole_ids.add(wid)
            total += sizes[wid] - marker[wid]
    cut = [wid for wid in texts if wid not in whole_ids]
    shares = _share_room({wid: sizes[wid] for wid in cut}, budget - total)
    fitted = dict(entries)
    for wid in cut:
        fitted[wid] = _cut(wid, _json_text_prefix(texts[wid], shares[wid]))
    return _wait_result_json({**result, "results": fitted})


def _last_assistant_text(storage: Any, ws_id: str) -> str | None:
    """Walk the conversation tail backward and return the most recent
    assistant message's text content.

    A same-named Turn-based walk with DIFFERENT deliberate semantics
    lives in ``core/trajectory.last_assistant_text`` (flattens
    multi-block content via ``Turn.text``, skips whitespace-only says,
    two-state return); this dict-row walk deliberately skips
    list-content rows and keeps its tri-state contract for the storage
    try/except.  A substantiveness-rule change there does not reach
    here, and vice versa; keep both docstrings pointing at each other.

    Returns:
    - The content string when the tail contains an assistant message
      with a non-empty ``content`` field.
    - Empty string when no qualifying assistant message exists in the
      fetched tail (e.g. a workstream that errored before emitting any
      assistant output, or one whose final assistant turn is buried
      beyond the tail window).
    - ``None`` when the storage read itself failed — distinct from the
      empty-string case so callers can leave ``message: null`` instead
      of substituting a sentinel.

    The tail load is bounded by ``_WAIT_MESSAGE_TAIL_LIMIT`` so a
    long-running workstream's full message log never has to be paged
    in just to surface its final turn.
    """
    try:
        # repair=False — this reads the tail for display ("waiting on" bubble).
        # The repair pass would strip a trailing partial assistant turn,
        # making us return the penultimate assistant message instead of the
        # one the operator is watching.
        rows = storage.load_messages(ws_id, limit=_WAIT_MESSAGE_TAIL_LIMIT, repair=False)
    except Exception:
        log.debug("coord_client.wait.load_messages_failed ws=%s", ws_id, exc_info=True)
        return None
    for msg in reversed(rows):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content
    return ""


def _load_last_error(storage: Any, ws_id: str) -> str | None:
    """Return the persisted ``last_error`` for ``ws_id``: ``""`` when none is
    stored, ``None`` when the read failed.

    Worker threads write the (sanitized) exception text into
    ``workstream_config`` when a child enters the ``error`` terminal
    state (see :func:`turnstone.core.memory.persist_last_error`);
    reading it back lets ``wait_for_workstream`` and
    ``inspect_workstream`` surface the actual cause (provider 4xx/5xx
    after retries, model misconfig, etc.) instead of the assistant-tail
    sentinel.

    Reads via the per-storage handle the client was constructed with
    rather than ``turnstone.core.memory.load_last_error`` (which uses
    the process-global ``get_storage()``) so the wait path participates
    in the test harness's per-call storage isolation.  A failed read is
    ``None``, not ``""``: an empty string sends the caller to the
    assistant tail, which would report the child's last turn as if no
    error text were stored.
    """
    try:
        cfg = storage.load_workstream_config(ws_id) or {}
    except Exception:
        log.debug("coord_client.wait.load_last_error_failed ws=%s", ws_id, exc_info=True)
        return None
    raw = cfg.get(LAST_ERROR_CONFIG_KEY)
    return str(raw) if raw else ""


def _wait_message_for(storage: Any, ws_id: str, state: str) -> str | None:
    """Return the whole ``message`` for a wait_for_workstream result entry.

    The message is appended to each per-ws snapshot so the coordinator LLM doesn't need a follow-up
    ``inspect_workstream`` round-trip to read what each child actually produced.  It is never cut
    here: the coordinator session fits the result to its budget (:func:`_fit_wait_result`).

    Branching by ``state``:

    - ``idle`` — last assistant message text from the conversation
      tail, or a hedged sentinel when the tail has no assistant
      content (covers both 'never emitted a turn' and 'last turn is
      buried beyond the tail window' — the sentinel doesn't claim
      either way).
    - ``error`` — persisted ``last_error`` (provider exception after
      retries, model misconfig, etc.) when present, falling back to
      the assistant tail otherwise.  An API error after retry
      exhaustion is more actionable than the prior assistant turn,
      and the prior shape's "(no recent assistant output)" sentinel
      hid that signal entirely.
    - ``closed`` / ``not_found`` — short status sentinel.  No
      message-history read because there's nothing meaningful to
      return — a partial last message could be misleading mid-thought.
    - any other state (e.g. ``running``, or a ``deleted`` synthetic / legacy row) — ``None`` so the
      coordinator sees null inline and knows to keep waiting / inspect explicitly.  Hard deletes
      cascade rows out of storage, so the wait poll never observes a real ``deleted`` state in
      normal operation.

    Storage failures during the message or last-error read collapse to ``None`` so a transient read
    error degrades gracefully (the wait itself already completed; the model just gets ``message:
    null`` for the affected ws and can fall back to inspect).
    """
    if state == "not_found":
        return _WAIT_SENTINEL_NOT_FOUND
    if state == "closed":
        return _WAIT_SENTINEL_CLOSED
    if state == "error":
        last_error = _load_last_error(storage, ws_id)
        if last_error is None:
            return None
        if last_error:
            return last_error
        # No persisted error — fall through to the assistant-tail walk
        # below so a legacy / pre-fix error row still surfaces SOMETHING
        # (the last assistant turn before the failure, if any).
    if state in ("idle", "error"):
        text = _last_assistant_text(storage, ws_id)
        if text is None:
            return None
        return text or _WAIT_SENTINEL_NO_RECENT_ASSISTANT
    return None


def _since_entry_changed(snap: dict[str, Any], prev: dict[str, Any]) -> bool:
    """True when a wait snapshot differs from its ``since`` hint.

    The fields ``wait_for_workstream``'s ``since`` compares; the eval
    harness's synthesized wait shares the rule.
    """
    return any(snap.get(key) != prev.get(key) for key in ("state", "tokens", "updated"))


def _enrich_wait_results(
    storage: Any,
    snaps: dict[str, dict[str, Any]],
    *,
    complete: bool,
    not_found: bool,
    changed: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """Return a fresh copy of each wait snapshot with ``message`` and ``truncated``.

    Each message is whole and ``truncated`` False; the coordinator session cuts the messages that
    don't fit its budget and marks them (:func:`_fit_wait_result`).

    Only a wait that completed, or one that aborted on not_found ids, carries
    every finished child's message.  A wait that timed out or was interrupted
    returns states only (#1339): no child's message and no storage read.  The
    model waits again, and the wait that completes bundles the finished
    children's messages, so each child's text enters context once however many
    timeouts or user messages come first.  The not_found abort keeps its
    messages: it is an error the model fixes, not a wait it re-issues as it
    stands.

    ``changed`` names the children whose ``since`` snapshot changed.  When that
    change ends a wait before it completes, only the real-terminal ones among
    them carry a message, so a child that just finished delivers its answer
    with the change; every other child stays states-only, as on a timeout.  A
    later wait that completes bundles every finished child, that one included.

    :meth:`CoordinatorClient.wait_for_workstream` and the eval harness's stub
    client both build their results here, so the synthesized wait follows the
    same rule as the real one.  ``snaps`` is never mutated.
    """
    if complete or not_found:
        bundled: Collection[str] = snaps
    else:
        bundled = {
            wid
            for wid in changed
            if str(snaps.get(wid, {}).get("state") or "") in WAIT_REAL_TERMINAL_STATES
        }
    if not bundled:
        return {wid: {**snap, "message": None, "truncated": False} for wid, snap in snaps.items()}
    # Bundle each terminal child's last assistant message inline so the
    # coordinator LLM doesn't have to follow up with one
    # ``inspect_workstream`` per ws.  Only ``idle`` / ``error`` ws_ids
    # actually hit storage (``closed`` / ``not_found`` return a sentinel
    # without I/O), so split them and parallelize the storage-bound subset
    # across a small thread pool — at the WAIT_MAX_WS_IDS=32 cap, 8 workers
    # cuts a worst-case all-idle fan-out from 32 sequential storage
    # round-trips down to 4 batches, which lands inside the
    # WAIT_HEARTBEAT_INTERVAL the model already tolerates between ticks.
    # Storage backends use SQLAlchemy with ``check_same_thread=False``
    # (SQLite) / a connection pool (Postgres), so concurrent reads from the
    # worker pool are safe.
    io_wids = [
        wid
        for wid, snap in snaps.items()
        if wid in bundled and str(snap.get("state") or "") in ("idle", "error")
    ]
    io_messages: dict[str, str | None] = {}
    if io_wids:

        def _enrich(wid: str) -> tuple[str, str | None]:
            state = str(snaps[wid].get("state") or "")
            return wid, _wait_message_for(storage, wid, state)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(8, len(io_wids)),
            thread_name_prefix="coord-wait-enrich",
        ) as ex:
            for wid, msg in ex.map(_enrich, io_wids):
                io_messages[wid] = msg

    enriched: dict[str, dict[str, Any]] = {}
    for wid, snap in snaps.items():
        state = str(snap.get("state") or "")
        if wid in io_messages:
            message = io_messages[wid]
        elif wid in bundled and state in WAIT_TERMINAL_STATES:
            message = _wait_message_for(storage, wid, state)
        else:
            message = None
        enriched[wid] = {**snap, "message": message, "truncated": False}
    return enriched
