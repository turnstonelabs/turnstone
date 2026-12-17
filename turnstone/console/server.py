"""Cluster dashboard HTTP server for turnstone.

Serves the cluster-level dashboard UI and provides REST/SSE APIs
backed by the ClusterCollector.  Uses Starlette/ASGI with uvicorn.

Also provides:
- Workstream creation via HTTP dispatch to target server nodes
- Reverse proxy for server UIs so users only need console port access
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import math
import os
import queue
import re
import secrets
import textwrap
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import httpx2
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route

from turnstone.api.console_spec import build_console_spec
from turnstone.api.docs import make_docs_handler, make_openapi_handler
from turnstone.console.collector import ClusterCollector
from turnstone.console.coordinator_alias import resolve_coordinator_alias
from turnstone.console.coordinator_client import _serialize_messages, load_task_envelope
from turnstone.console.log_preview import bounded_body_preview, bounded_stream_preview
from turnstone.console.metrics import ConsoleMetrics
from turnstone.console.router import ConsoleRouter
from turnstone.console.schedule_timing import (
    compute_next_run,
    next_cron_runs,
    no_next_run_reason,
    resolve_zone,
)
from turnstone.core.audit import record_audit
from turnstone.core.auth import (
    AUTH_COOKIE_CONSOLE,
    JWT_AUD_CONSOLE,
    JWT_AUD_SERVER,
    AuthMiddleware,
    create_jwt,
    jwt_version_slot,
    require_permission,
)
from turnstone.core.avatar_routes import (
    delete_own_avatar_picture,
    get_user_avatar_picture,
    set_own_avatar_color,
    upload_own_avatar_picture,
)
from turnstone.core.deadline import DeadlineExceededError, run_with_deadline
from turnstone.core.http_failures import (
    REQUEST_FAILURES,
    UPSTREAM_NO_REPLY_CODE,
    may_have_reached_server,
)
from turnstone.core.http_headers import HEADER_VALUE_RE, HeaderValueError
from turnstone.core.mcp_oauth import (
    OAUTH_REGISTRATION_MODES,
    is_user_scoped_auth,
    registers_a_client,
)
from turnstone.core.memory import get_workstream_display_names
from turnstone.core.metacognition import field_str, sanitize_display
from turnstone.core.model_oauth import MEMO_EVICTION_WINDOW_S, get_model_token_client
from turnstone.core.model_registry import (
    APP_IDENTITY_MODEL_AUTH_MODES,
    DYNAMIC_MODEL_AUTH_MODES,
    MAX_MODEL_CONCURRENCY,
    MODEL_AUTH_MODE_PROFILES,
    MODEL_AUTH_TEXT_MAX_LEN,
    SCOPES_MODEL_AUTH_MODES,
    DynamicAuthKeyError,
    describe_skipped,
    dynamic_auth_key_error,
    sanitize_backend_auth_scopes,
    stored_definition_error,
    strip_control_characters,
)
from turnstone.core.model_registry import MODEL_AUTH_MODES as _MODEL_AUTH_MODES
from turnstone.core.node_affinity import NodeAffinityError, requested_node_requirement
from turnstone.core.oauth.context import oauth_context
from turnstone.core.oauth.runtime import shutdown_oauth_runtime
from turnstone.core.project_access import fold_role_permissions
from turnstone.core.rendezvous import NoAvailableNodeError, NodeRef
from turnstone.core.rerank_calibrate import canonical_caps_value
from turnstone.core.session_replay import (
    request_replay_project_name,
    session_replay_preamble,
)
from turnstone.core.session_routes import (
    MODEL_NOT_LOADED_CODE,
    AttachmentUploadHelpers,
    CoordOnlyVerbHandlers,
    ModelWording,
    SessionEndpointConfig,
    SharedSessionVerbHandlers,
    echoable_alias,
    make_approve_handler,
    make_attachment_handlers,
    make_cancel_handler,
    make_close_handler,
    make_command_handler,
    make_create_handler,
    make_dequeue_handler,
    make_detail_handler,
    make_events_handler,
    make_export_handler,
    make_history_handler,
    make_list_handler,
    make_open_handler,
    make_refresh_title_handler,
    make_retry_handler,
    make_rewind_handler,
    make_send_handler,
    make_set_title_handler,
    make_unified_saved_handler,
    register_coord_verbs,
    register_session_routes,
)
from turnstone.core.skill_field_validation import SKILL_RUNTIME_CONFIG_FIELDS
from turnstone.core.skill_kind import SkillKind
from turnstone.core.skill_parser import MAX_SKILL_DESCRIPTION_LEN
from turnstone.core.storage import (
    WorkstreamLeaseHeldError,
    WorkstreamLeaseLostError,
    storage_errors,
)
from turnstone.core.storage._protocol import MCP_SECRET_UNCHANGED
from turnstone.core.token_store.crypto import STARTUP_KEY_REQUIRED_HINT
from turnstone.core.web_helpers import (
    WORKSTREAM_UNREADABLE_CODE,
    RevalidatingStaticFiles,
    is_safe_static_asset_path,
    lease_refusal_response,
    read_json_or_400,
    require_storage_or_503,
    static_asset_cache_control,
    version_html,
)
from turnstone.core.workstream import (
    Workstream,
    WorkstreamKind,
    workstream_persistence_state,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable

    from starlette.requests import Request
    from starlette.types import Message, Receive, Scope, Send

    from turnstone.core.mcp_crypto import MCPTokenStore
    from turnstone.core.session import ChatSession
    from turnstone.core.session_manager import SessionManager
    from turnstone.core.storage._protocol import StorageBackend

log = logging.getLogger("turnstone.console.server")

# A model-definition write and its follow-up refresh are separate operations.
# Serialize the whole strict snapshot load + in-place install so a slow reader
# that captured an older DB snapshot cannot land after a newer CRUD request's
# refresh and roll the live coordinator registry backward.
_COORD_REGISTRY_REFRESH_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Static assets — loaded once at startup
# ---------------------------------------------------------------------------

_STATIC_DIR = Path(__file__).parent / "static"
_SHARED_DIR = Path(__file__).parent.parent / "shared_static"
_HTML = ""
_HTML_ETAG = ""


def _load_static() -> None:
    global _HTML, _HTML_ETAG
    _HTML = version_html((_STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    _HTML_ETAG = '"' + hashlib.md5(_HTML.encode()).hexdigest()[:16] + '"'  # noqa: S324


# ---------------------------------------------------------------------------
# Query parameter helpers
# ---------------------------------------------------------------------------


def _parse_int(
    params: dict[str, str],
    name: str,
    default: int,
    minimum: int = 0,
    maximum: int = 10000,
) -> int:
    try:
        val = int(params.get(name, str(default)))
    except (ValueError, IndexError):
        val = default
    return max(minimum, min(val, maximum))


# ---------------------------------------------------------------------------
# Pure ASGI middleware
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Proxy helpers
# ---------------------------------------------------------------------------

# Inline JS injected into proxied server-UI pages.  Two responsibilities:
#
#   1. Prefix shim — rewrites root-relative fetch() and EventSource()
#      URLs to /node/{id}/... so the proxied page's API calls land
#      at the console (which forwards them to the right server node).
#
#   2. Back to console — repoints the proxied page's rail brand at "/",
#      so the console stays reachable from inside a node view.
_JS_PROXY_SHIM = """\
(function(){
  var _pfx = "PREFIX_PLACEHOLDER";
  // Native media src/href requests bypass the fetch/EventSource wrappers.
  // Publish this trusted page prefix so tool images can target the same node.
  window.TURNSTONE_PROXY_PREFIX = _pfx;
  var _oF = window.fetch;
  window.fetch = function(u, o){
    if (typeof u === "string" && u.startsWith("/")) u = _pfx + u;
    return _oF.call(this, u, o);
  };
  var _oE = window.EventSource;
  window.EventSource = function(u, o){
    if (typeof u === "string" && u.startsWith("/")) u = _pfx + u;
    return new _oE(u, o);
  };
  window.EventSource.prototype = _oE.prototype;
  window.EventSource.CONNECTING = _oE.CONNECTING;
  window.EventSource.OPEN = _oE.OPEN;
  window.EventSource.CLOSED = _oE.CLOSED;

  // Repoint the rail brand at the console.  Only proxied pages get this shim,
  // so a standalone server keeps shell.js's showHome().  The node's own
  // dashboard stays reachable as the non-closable first tab.
  function wireBrandHome(){
    var brand = document.querySelector(".rail-brand .brand-home");
    if (!brand) return;
    brand.setAttribute("aria-label", "Back to console");
    brand.setAttribute("title", "Back to console");
    var sub = brand.querySelector(".brand-sub");
    if (sub) sub.textContent = "← console";
    // Capture at the document so this runs during the capture walk, before
    // any listener on the button itself; stopPropagation() then keeps
    // shell.js's showHome() bubble listener from ever being reached.
    document.addEventListener("click", function(e){
      if (!brand.contains(e.target)) return;
      e.preventDefault();
      e.stopPropagation();
      window.location.href = "/";
    }, true);
  }

  // shell.js builds the rail synchronously in mountShell (before its first
  // await), and deferred modules run before DOMContentLoaded — so
  // .brand-home exists by the time this fires.
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wireBrandHome);
  } else {
    wireBrandHome();
  }
})();
"""

_VALID_NODE_ID = re.compile(r"^[a-zA-Z0-9._-]+$")
_VALID_WS_ID_RE = re.compile(r"^[a-f0-9]{1,64}$")
_VALID_CREATE_WS_ID_RE = re.compile(r"^[a-f0-9]{32}$")
# An id the routed delete places in an upstream path: no separator, query,
# fragment or dot segment can reach the URL. Not hex-only, matching what the
# node's own delete route accepts.
_PATH_SAFE_WS_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_ROUTE_RESUME_LEN = 256
# The schedule API keeps this many characters (code points) of a task's
# initial message and of its name.  The console launcher and the admin shelf
# mirror the values; tests/test_schedule_api.py keeps them in step.
SCHEDULE_MESSAGE_MAX_CHARS = 4096
SCHEDULE_NAME_MAX_CHARS = 256
_GENERATED_WS_ID_COLLISION_RETRY_CAP = 3

# Client timeout for the REST proxy pool (BOTH constructions: startup and
# the mTLS re-create).  Node endpoints that answer degraded-but-in-time
# responses size their backstops strictly UNDER this bound — e.g. the
# quick-command ``running`` answer (turnstone/core/session_routes.py
# _COMMAND_RESPONSE_BACKSTOP_S) and a dictation's wait for its model's
# admission slot and its backend I/O budget (turnstone/server.py
# _STT_ADMISSION_WAIT_S / _STT_REQUEST_TIMEOUT_S); tests pin these bounds.
# The SSE proxy client's granular Timeout is a separate contract.
_PROXY_CLIENT_TIMEOUT_S = 30

# How long the console waits for a node's ``tts`` answer, and only for that
# wait: connecting, writing and the pool keep _PROXY_CLIENT_TIMEOUT_S.
#
# The node answers only once the whole clip is synthesized, so ordinary request
# latency does not describe this route.  The node accepts up to _TTS_TEXT_CAP
# (8,000) characters, ~75 s at the slowest backend measured (~107 chars/s), and
# bounds its own backend call at _TTS_BACKEND_TIMEOUT_S (80 s) so that it answers
# first.  test_the_console_outwaits_a_full_cap_clip pins the three numbers.  A
# proxy in front of the console has to allow this long without data; the
# repository's AWS module sets its load balancer's idle timeout to 120 s.
_TTS_PROXY_READ_TIMEOUT_S = 90.0

# How often a forwarded ``tts`` call checks whether the browser is still there.
_TTS_DEPARTURE_POLL_S = 1.0


_PROXY_JWT_EXPIRY_SECONDS = 300  # 5 min — ample for any request round-trip


def _dispatch_failed(node_id: str) -> JSONResponse:
    """The sanitized 502 the cluster-create proxy returns for every masked node
    outcome (network failure, unparseable 2xx body, and any non-require_project
    node status). One wording, one status — each caller keeps its own distinct log."""
    return JSONResponse({"error": f"Dispatch to node {node_id} failed"}, status_code=502)


def _proxy_auth_headers(request: Request) -> dict[str, str]:
    """Build auth headers for proxied requests to upstream servers.

    Mints a short-lived JWT carrying the real user's identity and scopes
    so the upstream server records correct audit attribution and enforces
    scope narrowing.  Falls back to the ServiceTokenManager when no user
    context is available.

    Coordinator-minted JWTs preserve their source and ``coord_ws_id`` custom
    claim.  The console service identity also preserves ``source="console"``,
    but only when the inbound token carries the unassignable ``service``
    scope; that is the node create handler's signal that a body ``user_id``
    override is trusted.  Every ordinary principal is re-minted as
    ``"console-proxy"`` even if its untrusted ``src`` claim says ``console``.
    """
    auth_result = getattr(getattr(request, "state", None), "auth_result", None)
    jwt_secret: str = getattr(request.app.state, "jwt_secret", "")

    if auth_result is not None and auth_result.user_id and jwt_secret:
        # Preserve coordinator-origin source on re-mint — otherwise
        # every upstream call from a coordinator session would be
        # indistinguishable from a human-originated console proxy call.
        is_coord = auth_result.token_source == "coordinator"
        is_console_service = (
            auth_result.token_source == "console" and "service" in auth_result.scopes
        )
        source = "coordinator" if is_coord else "console" if is_console_service else "console-proxy"
        extra: dict[str, Any] = {}
        if is_coord:
            coord_ws_id = auth_result.extra_claims.get("coord_ws_id")
            if coord_ws_id:
                extra["coord_ws_id"] = coord_ws_id
        token = create_jwt(
            user_id=auth_result.user_id,
            scopes=auth_result.scopes,
            source=source,
            secret=jwt_secret,
            audience=JWT_AUD_SERVER,
            permissions=auth_result.permissions,
            expiry_seconds=_PROXY_JWT_EXPIRY_SECONDS,
            extra_claims=extra or None,
        )
        return {"Authorization": f"Bearer {token}"}

    # Fallback: service identity via ServiceTokenManager.
    mgr = getattr(request.app.state, "proxy_token_mgr", None)
    if mgr is not None:
        return dict(mgr.bearer_header)

    return {}


# Action-name map for the routing proxy.  See ``turnstone/core/audit.py``
# module docstring for the canonical action-namespace registry.
_ROUTE_PROXY_AUDIT_ACTIONS: dict[str, str] = {
    "send": "route.workstream.send",
    "dequeue": "route.workstream.dequeue",
    "approve": "route.approve",
    "cancel": "route.cancel",
    "rewind": "route.rewind",
    "retry": "route.retry",
    "command": "route.command",
    "close": "route.workstream.close",
}


def _emit_route_audit(
    request: Request,
    action: str,
    ws_id: str,
    node_id: str,
) -> None:
    """Record an audit event for a successful routing-proxy hop.

    Caller must ensure the upstream response was 2xx; auditing failures
    is deferred (4xx/5xx are observable via ``_record_route``'s metrics
    path).  Reads the inbound ``auth_result`` directly so that
    coordinator-origin attribution lands in ``detail.src`` without
    relying on the ``_proxy_auth_headers`` re-mint.

    ``detail`` carries ``{src, node_id, coord_ws_id?}`` — ``coord_ws_id``
    only when the inbound JWT carried it (i.e. the call originated from
    a coordinator session).  Failures are swallowed; the proxied
    response must never break because of an audit-emission bug.
    """
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    auth = getattr(getattr(request, "state", None), "auth_result", None)
    user_id: str = (getattr(auth, "user_id", "") or "") if auth is not None else ""
    src: str = (getattr(auth, "token_source", "") or "") if auth is not None else ""
    coord_ws_id: str = ""
    if auth is not None:
        coord_ws_id = (getattr(auth, "extra_claims", None) or {}).get("coord_ws_id", "") or ""
    detail: dict[str, Any] = {"src": src, "node_id": node_id}
    if coord_ws_id:
        detail["coord_ws_id"] = coord_ws_id
    try:
        from turnstone.core.audit import record_audit

        record_audit(
            storage,
            user_id,
            action,
            "workstream",
            ws_id,
            detail,
            request.client.host if request.client else "",
        )
    except Exception:
        log.debug("route.audit_failed action=%s", action, exc_info=True)


def _get_server_url(request: Request, node_id: str) -> str | None:
    """Resolve node_id to its server_url via the collector."""
    if not node_id or not _VALID_NODE_ID.match(node_id) or len(node_id) > 256:
        return None
    collector: ClusterCollector = request.app.state.collector
    detail = collector.get_node_detail(node_id)
    if detail and detail.get("server_url"):
        url: str = detail["server_url"]
        return url.rstrip("/")
    return None


def _pick_best_node(collector: ClusterCollector) -> str:
    """Select the reachable node with the most available capacity."""
    nodes = collector.get_all_nodes()
    best_id = ""
    best_headroom = -1
    for n in nodes:
        if not n.get("reachable", False):
            continue
        headroom = n.get("max_ws", 10) - n.get("ws_total", 0)
        if headroom > best_headroom:
            best_headroom = headroom
            best_id = n["node_id"]
    return best_id


# ---------------------------------------------------------------------------
# Route handlers — dashboard
# ---------------------------------------------------------------------------


async def index(request: Request) -> Response:
    if request.headers.get("If-None-Match") == _HTML_ETAG:
        return Response(status_code=304, headers={"ETag": _HTML_ETAG, "Cache-Control": "no-cache"})
    resp = HTMLResponse(_HTML)
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["ETag"] = _HTML_ETAG
    return resp


async def cluster_overview(request: Request) -> JSONResponse:
    collector: ClusterCollector = request.app.state.collector
    return JSONResponse(collector.get_overview())


async def cluster_nodes(request: Request) -> JSONResponse:
    collector: ClusterCollector = request.app.state.collector
    params = dict(request.query_params)
    sort_by = params.get("sort", "activity")
    limit = _parse_int(params, "limit", 100, minimum=1, maximum=1000)
    offset = _parse_int(params, "offset", 0)

    # Extract meta.* filters for node metadata filtering
    meta_filters = {k[5:]: v for k, v in params.items() if k.startswith("meta.") and k[5:]}
    node_ids: set[str] | None = None
    if meta_filters:
        import json as _mf_json

        storage = getattr(request.app.state, "auth_storage", None)
        if storage is not None:
            # Values in the DB are JSON-encoded.  Try to use raw value if it is
            # already valid JSON (e.g. meta.cpu_count=4), otherwise wrap as string.
            encoded = {}
            for mk, mv in meta_filters.items():
                try:
                    _mf_json.loads(mv)
                    encoded[mk] = mv
                except (ValueError, TypeError, RecursionError):
                    encoded[mk] = _mf_json.dumps(mv)
            try:
                node_ids = storage.filter_nodes_by_metadata(encoded)
            except Exception:
                log.warning("cluster.metadata_filter_failed", exc_info=True)
                node_ids = None  # fall back to unfiltered
        if node_ids is not None and not node_ids:
            return JSONResponse({"nodes": [], "total": 0})

    nodes, total = collector.get_nodes(
        sort_by=sort_by, limit=limit, offset=offset, node_ids=node_ids
    )
    return JSONResponse({"nodes": nodes, "total": total})


def _coordinator_rows(request: Request) -> list[dict[str, Any]]:
    """Build per-coordinator dashboard rows for cluster_workstreams.

    Coordinators live on the console process, not on a cluster node, so
    they aren't represented in the collector's node SSE streams.  Merge
    them into the cluster view so the dashboard tree grouping can nest
    spawned children under their coordinator parent.

    Sources two lanes and merges by ws_id:

    - **In-memory** via :meth:`SessionManager.list_all` — carries live
      session state (model / model_alias / current workstream state)
      for currently-loaded coordinators.
    - **Persisted** via ``storage.list_workstreams(kind=COORDINATOR)``
      — includes closed / error / soft-deleted rows the manager has
      evicted from memory.  Without this, closed coordinators
      disappeared from the landing page the moment ``close`` fired.

    In-memory wins on ws_id conflict so live state stays authoritative
    for active sessions.

    Display name resolves ``alias > title > name`` from the persisted
    row for BOTH lanes.  ``ws.name`` on the in-memory Workstream is the
    synthetic ``ws-xxxx`` placeholder; the LLM auto-title
    (``update_workstream_title``) and the user alias
    (``set_workstream_alias``) live only in the DB, so without the
    persisted lookup the live lane would show ``ws-xxxx`` and the
    auto-title would never survive a dashboard refresh.

    Trusted-team visibility (post-#400): the cluster dashboard shows
    every coordinator regardless of caller identity; ``user_id`` is
    surfaced on each row as display metadata.
    """
    coord_mgr = getattr(request.app.state, "coord_mgr", None)
    if coord_mgr is None:
        return []
    try:
        wss = coord_mgr.list_all()
    except Exception:
        log.debug("cluster_workstreams.coord_list_failed", exc_info=True)
        return []

    def _str_sess_attr(sess: Any, name: str) -> str:
        val = getattr(sess, name, "") if sess else ""
        return val if isinstance(val, str) else ""

    # Persisted coordinator rows serve two purposes: (1) surface
    # closed / error / deleted coordinators the manager has already
    # evicted from ``self._workstreams``, and (2) supply the persisted
    # display name (``alias > title > name``) for the LIVE coordinators
    # too — ``ws.name`` is the synthetic placeholder.  Cluster-wide
    # (trusted-team visibility).  Indexed by ws_id so both lanes resolve
    # the same way.  ``updated`` is the last conversation change (closing
    # or opening one leaves it alone), so the 200 rows are the coordinators
    # used most recently.
    storage = getattr(request.app.state, "auth_storage", None)
    persisted: list[Any] = []
    if storage is not None:
        try:
            persisted = storage.list_workstreams(
                kind=WorkstreamKind.COORDINATOR,
                user_id=None,
                limit=200,
            )
        except Exception:
            log.debug("cluster_workstreams.coord_persisted_failed", exc_info=True)
            persisted = []
    # SQLAlchemy Row — access via _mapping so future SELECT reorders /
    # new columns don't silently corrupt the projection (per the
    # storage-protocol guidance on list_workstreams).  Test doubles must
    # expose the same ._mapping attribute.
    meta: dict[str, Any] = {}
    for row in persisted:
        m = row._mapping
        rid = m.get("ws_id") or ""
        if rid:
            meta[rid] = m

    # Live coordinators resolve their display name through the bulk
    # helper keyed on their EXACT ids (one round-trip, no row cap) rather
    # than the ``limit=200`` ``meta`` map: a live coord that has dropped
    # below the 200-row ``updated DESC`` window would otherwise revert to
    # its synthetic ``ws.name``.  Closed/evicted rows (the persisted lane
    # below) already carry alias/title in their own ``_mapping``.
    live_display = get_workstream_display_names([ws.id for ws in wss]) if wss else {}

    def _display_name(ws_id: str, fallback: str) -> str:
        m = meta.get(ws_id)
        if m is None:
            return fallback
        return m.get("alias") or m.get("title") or m.get("name") or fallback

    def _title(ws_id: str) -> str:
        # Best-effort: the secondary ``title`` field is sourced from the
        # ``limit=200`` ``meta`` map, so a live coord outside that window
        # reports ``""`` here. The user-visible ``name`` stays correct
        # (resolved via the uncapped ``live_display`` above, and the UI
        # renders ``title || name``), so the empty title is harmless.  A live
        # coord can sit outside the window: opening one does not move its
        # ``updated``, only its conversation does.
        m = meta.get(ws_id)
        return str(m.get("title") or "") if m is not None else ""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ws in wss:
        sess = getattr(ws, "session", None)
        rows.append(
            {
                "id": ws.id,
                "name": live_display.get(ws.id) or ws.name,
                "state": ws.state.value,
                "title": _title(ws.id),
                "node": "console",
                "server_url": "",
                "model": _str_sess_attr(sess, "model"),
                "model_alias": _str_sess_attr(sess, "model_alias"),
                "tokens": 0,
                "context_ratio": 0.0,
                "activity": "",
                "activity_state": "",
                "tool_calls": 0,
                "kind": WorkstreamKind.COORDINATOR.value,
                "parent_ws_id": None,
                "user_id": ws.user_id or "",
                "project_id": ws.project_id or "",
                "persona": ws.persona or "",
                "persistence_state": workstream_persistence_state(ws),
            }
        )
        seen.add(ws.id)

    for row in persisted:
        m = row._mapping
        row_id = m.get("ws_id") or ""
        if not row_id or row_id in seen:
            continue
        row_owner = m.get("user_id") or ""
        rows.append(
            {
                "id": row_id,
                "name": _display_name(row_id, f"coord-{row_id[:4]}"),
                "state": str(m.get("state") or "idle"),
                "title": _title(row_id),
                "node": "console",
                "server_url": "",
                "model": "",
                "model_alias": "",
                "tokens": 0,
                "context_ratio": 0.0,
                "activity": "",
                "activity_state": "",
                "tool_calls": 0,
                "kind": WorkstreamKind.COORDINATOR.value,
                "parent_ws_id": None,
                "user_id": row_owner,
                "project_id": m.get("project_id") or "",
                "persona": m.get("persona") or "",
                # Persisted-only rows have no in-memory journal to inspect.
                "persistence_state": "healthy",
            }
        )
    return rows


async def cluster_workstreams(request: Request) -> JSONResponse:
    from turnstone.core.auth import WorkstreamProjectVisibility

    collector: ClusterCollector = request.app.state.collector
    params = dict(request.query_params)
    state = params.get("state")
    node = params.get("node")
    search = params.get("search")
    sort_by = params.get("sort", "state")
    page = _parse_int(params, "page", 1, minimum=1)
    per_page = _parse_int(params, "per_page", 50, minimum=1, maximum=200)
    extra_rows = _coordinator_rows(request)
    visibility = WorkstreamProjectVisibility.for_request(request)
    # Executor: the tenancy row_filter resolves project rows from storage,
    # so the whole collect+filter+paginate runs off the event loop.
    ws_list, total = await asyncio.to_thread(
        collector.get_workstreams,
        state=state,
        node=node,
        search=search,
        sort_by=sort_by,
        page=page,
        per_page=per_page,
        extra_rows=extra_rows,
        row_filter=lambda ws: visibility.ws_visible(
            ws.get("project_id") or "", ws_owner=ws.get("user_id") or ""
        ),
    )
    pages = math.ceil(total / per_page) if per_page > 0 else 0
    return JSONResponse(
        {
            "workstreams": ws_list,
            "total": total,
            "page": page,
            "per_page": per_page,
            "pages": pages,
        }
    )


_CLUSTER_WS_LIVE_KEYS = (
    "state",
    "tokens",
    "context_ratio",
    "activity",
    "activity_state",
    "tool_calls",
    "model",
    "model_alias",
    "title",
    "name",
    "persistence_state",
    # Carries the inline approve/deny payloads (one per live cycle,
    # items + judge_verdict each) so coord live-bulk callers can render
    # row-level UI without a per-child round-trip. ``[]`` when no
    # approval is pending; several entries when parallel task agents
    # gate concurrently.  Cross-tenant exposure follows the trusted-team
    # posture documented on
    # ``SessionUIBase.serialize_pending_approval_details``.
    "pending_approval_details",
    # Ring buffer of the child's recent auto-approves (last 10) for
    # the coord-tree's "auto-approved by skill X" pill.  Without this
    # the operator has no surface to see WHICH tool calls bypassed
    # the gate or WHY (skill allowlist / blanket / admin policy /
    # explicit "Always" click) — the SSE ``tool_info`` event fires
    # only on the per-ws stream the coord doesn't subscribe to.
    "recent_auto_approvals",
)


class _NodeDashboardCache:
    """Short-TTL per-node ``/v1/api/dashboard`` response cache.

    Prevents the O(N·M) fan-in that cluster_ws_detail would otherwise
    produce when a coordinator inspects N children hosted on a handful
    of nodes each serving M workstreams: one concurrent fetch per node
    per TTL window, de-duplicated via a per-node asyncio.Lock so a
    burst of concurrent requests collapses into a single upstream call.

    TTL is intentionally short (2s) — dashboard data is used for
    live-badge rendering where a 1–2s lag is acceptable.  Bounded cache
    size is unnecessary in practice: node_id count scales with cluster
    size (typically O(10–100)), not with request volume.
    """

    _TTL_SECONDS = 2.0

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._locks_lock = asyncio.Lock()

    async def get(
        self,
        node_id: str,
        server_url: str,
        client: httpx2.AsyncClient,
        headers: dict[str, str],
    ) -> dict[str, Any] | None:
        now = time.monotonic()
        cached = self._cache.get(node_id)
        if cached is not None and now - cached[0] < self._TTL_SECONDS:
            return cached[1]
        async with self._locks_lock:
            lock = self._locks.get(node_id)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[node_id] = lock
        async with lock:
            # Re-check — a coalesced peer may have populated while we
            # waited on the per-node lock.
            cached = self._cache.get(node_id)
            if cached is not None and time.monotonic() - cached[0] < self._TTL_SECONDS:
                return cached[1]
            payload: dict[str, Any] | None = None
            try:
                resp = await client.get(
                    f"{server_url}/v1/api/dashboard",
                    headers=headers,
                    timeout=2.0,
                )
            except (*REQUEST_FAILURES, TimeoutError):
                resp = None
            if resp is not None:
                status = resp.status_code
                if 200 <= status < 300:
                    try:
                        raw = resp.json()
                    except (ValueError, json.JSONDecodeError, RecursionError):
                        raw = None
                    if isinstance(raw, dict):
                        payload = raw
                elif 400 <= status < 500:
                    # 4xx on the /dashboard fetch means the caller's
                    # JWT (user or service-token fallback) lacks the
                    # required scopes — surface at WARNING so the
                    # drift doesn't hide behind a silent empty
                    # dashboard.  Return without caching so an
                    # operator scope fix is visible on the next
                    # request instead of after the TTL window; the
                    # per-node lock above is the hot-loop guard.
                    log.warning(
                        "proxy.dashboard_cache.4xx node=%s status=%d url=%s body=%s",
                        node_id,
                        status,
                        server_url,
                        bounded_body_preview(resp.content),
                    )
                    return None
            self._cache[node_id] = (time.monotonic(), payload)
            return payload


def _coordinator_live_snapshot(ws: Any) -> dict[str, Any]:
    """Build a ``live`` block for an in-process coordinator workstream.

    Mirrors the shape a node's ``/v1/api/dashboard`` would produce for a
    workstream entry so the cluster-inspect merge is source-independent
    (the UI can't tell a coordinator's live block from a node's).  The
    ``pending_approval`` derived field is set to match the node branch
    (see :func:`_fetch_live_block`) — both origins must produce the same
    keys or the UI can't reliably read the flag.
    """
    sess = getattr(ws, "session", None)
    ui = getattr(ws, "ui", None)
    # `_pending_approval` is set precisely when an approval is actively
    # being awaited (populated by approve_tools, cleared by the resolve
    # path).  A freshly-constructed UI has `_pending_approval=None` and
    # `_approval_event` in its default unset state — the earlier
    # implementation read `not _approval_event.is_set()` as the signal
    # which fired True on every new coordinator, making the flag useless.
    pending_approval = ui is not None and getattr(ui, "_pending_approval", None) is not None

    def _str_attr(obj: Any, name: str) -> str:
        val = getattr(obj, name, "") if obj else ""
        return val if isinstance(val, str) else ""

    # Coord rows synthesize the same ``pending_approval_details`` shape
    # the node-side dashboard produces — single source of truth via
    # ``SessionUIBase.serialize_pending_approval_details``. The console
    # coord LLM judge isn't wired today (``coordinator_ui.py:138``
    # hardcodes ``judge_pending=False``), so ``judge_verdict`` will
    # always be ``None`` for these rows; the coord-self stretch in
    # the plan covers that follow-up. ``ui`` may be ``None`` in
    # transient states (newly-created ws before activation); every
    # active coord UI is a ``SessionUIBase`` and supports the method.
    pending_approval_details = ui.serialize_pending_approval_details() if ui is not None else []
    recent_auto_approvals = ui.serialize_recent_auto_approvals() if ui is not None else []

    return {
        "state": ws.state.value if hasattr(ws.state, "value") else str(ws.state),
        "tokens": 0,
        "context_ratio": 0.0,
        "activity": "",
        "activity_state": "approval" if pending_approval else "",
        "tool_calls": 0,
        "model": _str_attr(sess, "model"),
        "model_alias": _str_attr(sess, "model_alias"),
        "title": "",
        "name": getattr(ws, "name", "") or "",
        "pending_approval": pending_approval,
        "pending_approval_details": pending_approval_details,
        "recent_auto_approvals": recent_auto_approvals,
        "persistence_state": workstream_persistence_state(ws),
    }


async def _fetch_live_block(
    request: Request, row: dict[str, Any], ws_id: str
) -> dict[str, Any] | None:
    """Fetch the per-workstream ``live`` block for cluster-inspect.

    For coordinator-hosted workstreams, read live state from the
    in-process :class:`SessionManager` (coordinator kind).  For
    node-backed workstreams, issue a short-timeout HTTP GET against
    the owning node's ``/v1/api/dashboard`` and project the matching
    entry.

    Always returns ``None`` on coordinator-not-loaded, node unreachable,
    wrong status, un-parseable payload, or no matching entry — the
    caller surfaces this as ``live=null`` with a 200 response.  Any
    unexpected exception propagates to the caller's correlation-id
    handler; internal degradations stay silent.
    """
    row_node_id = row.get("node_id") or ""
    row_kind = WorkstreamKind.from_raw(row.get("kind"))

    # Kind is the authoritative discriminator; the `"console"` node_id
    # sentinel is paired with coordinator rows only (see
    # ``ClusterCollector.CONSOLE_PSEUDO_NODE_ID``).  Branching purely
    # on kind avoids a subtle collision if a real node ever registers
    # with ``node_id="console"``.
    if row_kind == WorkstreamKind.COORDINATOR:
        coord_mgr = getattr(request.app.state, "coord_mgr", None)
        if coord_mgr is None:
            return None
        ws = coord_mgr.get(ws_id)
        if ws is None:
            return None
        return _coordinator_live_snapshot(ws)

    server_url = _get_server_url(request, row_node_id)
    if not server_url:
        return None
    client: httpx2.AsyncClient = request.app.state.proxy_client
    # Route through the per-node dashboard cache — N concurrent
    # cluster_ws_detail calls to children on the same node collapse
    # to one upstream GET per 2s TTL window instead of N full
    # /dashboard fetches per call.
    cache = getattr(request.app.state, "dashboard_cache", None)
    if cache is not None:
        payload = await cache.get(row_node_id, server_url, client, _proxy_auth_headers(request))
    else:
        # Test harnesses / legacy embeddings may skip the cache; fall
        # back to the direct fetch so this function still works.
        try:
            resp = await client.get(
                f"{server_url}/v1/api/dashboard",
                headers=_proxy_auth_headers(request),
                timeout=2.0,
            )
        except (*REQUEST_FAILURES, TimeoutError):
            return None
        status = resp.status_code
        if 400 <= status < 500:
            # 4xx on the direct /dashboard fetch is the same class
            # of auth/scope drift as the cached path above — surface
            # at WARNING so operators see it in ops logs.
            log.warning(
                "proxy.live_block.4xx node=%s status=%d url=%s body=%s",
                row_node_id,
                status,
                server_url,
                bounded_body_preview(resp.content),
            )
            return None
        if not (200 <= status < 300):
            return None
        try:
            raw = resp.json()
        except (ValueError, *REQUEST_FAILURES, RecursionError):
            return None
        payload = raw if isinstance(raw, dict) else None
    if payload is None:
        return None
    for entry in payload.get("workstreams", []) or []:
        if isinstance(entry, dict) and entry.get("ws_id") == ws_id:
            live = {k: entry.get(k) for k in _CLUSTER_WS_LIVE_KEYS if k in entry}
            live.setdefault("persistence_state", "healthy")
            # Derived field — kept in lockstep with
            # _coordinator_live_snapshot so both origins produce the
            # same keys. ``state="attention"`` is the canonical signal;
            # ``activity_state="approval"`` is set inside approve_tools
            # AFTER the state transition fires, so a bulk fetch that
            # races with that window can see state=attention and
            # activity_state="" simultaneously. A non-empty
            # ``pending_approval_details`` is also a definitive signal
            # (the serializer emits entries only for live cycles). Any
            # of the three flips this true; the frontend reducer
            # mirrors the same disjunction.
            live["pending_approval"] = (
                live.get("activity_state") == "approval"
                or entry.get("state") == "attention"
                or bool(live.get("pending_approval_details"))
            )
            return live
    return None


async def cluster_ws_detail(request: Request) -> JSONResponse:
    """GET /v1/api/cluster/ws/{ws_id}/detail — persisted row + live merge.

    Gated on ``admin.cluster.inspect``.  Aggregates the workstream's stored
    row with its live state from the owning node's ``/v1/api/dashboard``
    (for node-backed workstreams) or the in-process :class:`SessionManager`
    (for ``kind="coordinator"`` rows).

    Behavior:

    - ``persisted`` — the full ``get_workstream`` row (never ``None``).
    - ``live`` — live fields merged from the owning node, or ``null`` when
      the node is unreachable / the workstream isn't on its roster / the
      coordinator isn't in memory.  Node unreachability is signalled by
      ``live=null`` rather than an error status: once the row and the
      requested tail are read, the caller sees ``persisted`` populated and
      a 200 response.
    - ``messages`` — tail-N conversation messages, default 20, capped at
      200; ``limit=0`` skips the read, and a read that fails answers 503.

    404 masks ownership failures (match :func:`make_detail_handler`).
    Correlation-id masks unexpected exceptions in the merge path.
    """
    from turnstone.core.auth import WorkstreamProjectVisibility, require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    err = require_permission(request, "admin.cluster.inspect")
    if err is not None:
        return err
    storage, err503 = require_storage_or_503(request)
    if err503 is not None:
        return err503

    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)

    # ``admin.cluster.inspect`` gates the surface, but a workstream attached
    # to a private project stays confidential to its members — a permitted
    # admin who isn't the owner/creator/member sees a 404, same existence
    # masking as an unknown ws_id below (no private-project oracle).
    visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)

    # Accept either ``?limit=`` (the canonical name used by
    # the lifted history factory and the list_workstreams tool) or the
    # transitional ``?message_limit=`` from earlier phase-3 drafts.
    # ``?limit`` wins when both are set so callers migrating from the
    # older name can overlap without surprise.
    try:
        raw_limit = request.query_params.get("limit")
        if raw_limit is None:
            raw_limit = request.query_params.get("message_limit", "20")
        limit = int(raw_limit)
    except (TypeError, ValueError):
        limit = 20
    limit = max(0, min(limit, 200))

    # Offload the sync DB fetch to the default executor so the SSE event
    # loop doesn't stall on a slow query.  This handler is hit once per
    # child-row state tick in the tree UI (debounced 250ms, cached 5s
    # client-side) and cluster_ws_detail shares the event loop with
    # every coordinator's SSE stream.
    try:
        row = await asyncio.to_thread(storage.get_workstream, ws_id)
    except Exception:
        correlation_id = secrets.token_hex(4)
        log.warning(
            "cluster_ws_detail.storage_failed correlation_id=%s ws_id=%s",
            correlation_id,
            ws_id[:8],
            exc_info=True,
        )
        return JSONResponse(
            {
                "error": (
                    f"failed to read workstream (internal error). correlation_id={correlation_id}"
                )
            },
            status_code=500,
        )

    if row is None:
        return JSONResponse({"error": "workstream not found"}, status_code=404)

    # Private-project tenancy — the memoized predicate may resolve a project
    # row + membership from storage, so judge it off the event loop.
    ws_visible = await asyncio.to_thread(
        visibility.ws_visible, row.get("project_id") or "", row.get("user_id") or ""
    )
    if not ws_visible:
        return JSONResponse({"error": "workstream not found"}, status_code=404)

    try:
        live = await _fetch_live_block(request, row, ws_id)
    except Exception:
        correlation_id = secrets.token_hex(4)
        log.warning(
            "cluster_ws_detail.live_merge_failed correlation_id=%s ws_id=%s",
            correlation_id,
            ws_id[:8],
            exc_info=True,
        )
        live = None

    messages: list[dict[str, Any]] = []
    if limit > 0:
        try:
            # Tail-N bound pushed into SQL (load_messages supports limit
            # on both backends).  Offloaded to the default executor so
            # the async SSE loop stays unblocked under rapid fan-out.
            messages = _serialize_messages(
                await asyncio.to_thread(storage.load_messages, ws_id, limit=limit, repair=False)
            )
        except Exception:
            # An empty tail would read as a workstream with no messages.
            log.warning("cluster_ws_detail.load_messages_failed ws_id=%s", ws_id[:8], exc_info=True)
            return JSONResponse({"error": "workstream messages could not be read"}, status_code=503)

    return JSONResponse(
        {
            # ``lease_node_id`` is an internal routing hint, as in coordinator inspect.
            "persisted": (
                {key: value for key, value in row.items() if key != "lease_node_id"}
                if isinstance(row, dict)
                else row
            ),
            "live": live,
            "messages": messages,
        }
    )


# Upper bound on ids per bulk request.  Matches the per-coordinator
# fanout cap + leaves headroom; larger batches would defeat the per-node
# /v1/api/dashboard cache's batching benefit once the id set spans many
# nodes, at which point the caller should paginate client-side.
_CLUSTER_WS_LIVE_BULK_CAP = 50


async def cluster_ws_live_bulk(request: Request) -> JSONResponse:
    """GET /v1/api/cluster/ws/live?ids=a,b,c — bulk live-block fetch.

    Returns ``{results: {ws_id: live | null}, denied: [ws_id, ...],
    truncated: bool}``.

    Collapses the per-row fan-out that tree UIs with 30+ visible
    children produce — one HTTP round-trip per TTL window instead of
    one-per-row.  Reuses the same ``_fetch_live_block`` path as
    ``cluster_ws_detail`` so node-dashboard cache behaviour, coordinator
    in-process snapshots, and ownership masking stay consistent.

    Permission + tenancy semantics match ``cluster_ws_detail``:
    gated on ``admin.cluster.inspect``, and rows the caller can't see —
    private-project workstreams they don't own / aren't a member of —
    surface in ``denied`` rather than ``results`` (so the endpoint can't
    be used as a private-project oracle).  Missing ids also route to
    ``denied`` for the same reason.  ``ids`` over the cap is truncated
    with ``truncated=true`` so the model / frontend knows to paginate.
    """
    from turnstone.core.auth import WorkstreamProjectVisibility, require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    err = require_permission(request, "admin.cluster.inspect")
    if err is not None:
        return err
    storage, err503 = require_storage_or_503(request)
    if err503 is not None:
        return err503
    visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)

    raw_ids = request.query_params.get("ids", "") or ""
    # Split on comma; strip whitespace; drop empty / invalid entries.
    # Dedupe while preserving order so a caller passing the same id
    # twice doesn't double-bill the round-trip budget.
    seen: set[str] = set()
    cleaned: list[str] = []
    for chunk in raw_ids.split(","):
        wid = chunk.strip()
        if not wid or not _VALID_WS_ID_RE.match(wid):
            continue
        if wid in seen:
            continue
        seen.add(wid)
        cleaned.append(wid)
    truncated = False
    if len(cleaned) > _CLUSTER_WS_LIVE_BULK_CAP:
        truncated = True
        cleaned = cleaned[:_CLUSTER_WS_LIVE_BULK_CAP]
    if not cleaned:
        return JSONResponse({"results": {}, "denied": [], "truncated": False})

    try:
        rows = await asyncio.to_thread(storage.get_workstreams_batch, cleaned)
    except Exception:
        correlation_id = secrets.token_hex(4)
        log.warning(
            "cluster_ws_live_bulk.storage_failed correlation_id=%s count=%d",
            correlation_id,
            len(cleaned),
            exc_info=True,
        )
        return JSONResponse(
            {"error": f"storage error (internal). correlation_id={correlation_id}"},
            status_code=500,
        )

    results: dict[str, dict[str, Any] | None] = {}

    def _partition() -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
        # Missing rows AND private-project rows the caller isn't a member of
        # both route to ``denied`` rather than ``results`` — neither an
        # existence oracle for unknown ids nor a private-project oracle for
        # workstreams the admin can't see. The tenancy predicate resolves
        # project rows + membership from storage, so this runs off the
        # event loop.
        visible: list[tuple[str, dict[str, Any]]] = []
        hidden: list[str] = []
        for wid in cleaned:
            row = rows.get(wid)
            if row is None or not visibility.ws_visible(
                row.get("project_id") or "", row.get("user_id") or ""
            ):
                hidden.append(wid)
                continue
            visible.append((wid, row))
        return visible, hidden

    owned_rows, denied = await asyncio.to_thread(_partition)

    # Fetch live blocks concurrently — ``_fetch_live_block`` already
    # routes node-backed reads through the per-node dashboard cache,
    # so N concurrent fetches against the same node collapse to a
    # single upstream call per TTL window.
    async def _one(wid: str, row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        try:
            live = await _fetch_live_block(request, row, wid)
        except Exception:
            log.debug(
                "cluster_ws_live_bulk.one_failed ws=%s",
                wid[:8],
                exc_info=True,
            )
            live = None
        return wid, live

    gathered = await asyncio.gather(*(_one(wid, row) for wid, row in owned_rows))
    for wid, live in gathered:
        results[wid] = live
    return JSONResponse({"results": results, "denied": denied, "truncated": truncated})


async def cluster_node_detail(request: Request) -> JSONResponse:
    from turnstone.core.auth import WorkstreamProjectVisibility

    collector: ClusterCollector = request.app.state.collector
    node_id = request.path_params["node_id"]
    nv = _validate_node_id(node_id)
    if nv:
        return nv
    detail = collector.get_node_detail(node_id)
    if not detail:
        return JSONResponse({"error": "Node not found"}, status_code=404)
    # Private-project tenancy — same predicate as the cluster list.
    # Executor: the predicate resolves project rows from storage.
    visibility = WorkstreamProjectVisibility.for_request(request)

    def _filter_ws_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            ws
            for ws in rows
            if visibility.ws_visible(ws.get("project_id") or "", ws_owner=ws.get("user_id") or "")
        ]

    detail["workstreams"] = await asyncio.to_thread(_filter_ws_rows, detail.get("workstreams", []))

    # Attach metadata if available
    import json as _nd_json

    storage = getattr(request.app.state, "auth_storage", None)
    if storage is not None:
        try:
            raw = await asyncio.to_thread(storage.get_node_metadata, node_id)
        except Exception:
            log.warning("cluster.node_metadata_load_failed node_id=%s", node_id, exc_info=True)
            return JSONResponse({"error": "node metadata could not be read"}, status_code=503)
        entries = []
        for r in raw:
            try:
                val = _nd_json.loads(r["value"])
            except (ValueError, TypeError, RecursionError):
                val = r["value"]
            entries.append({"key": r["key"], "value": val, "source": r["source"]})
        detail["metadata"] = entries
    else:
        detail["metadata"] = []
    return JSONResponse(detail)


def _collector_scope_error(request: Request) -> JSONResponse | None:
    """Return a 503 if the boot self-check detected collector scope drift.

    Used by cluster-wide data endpoints so they refuse to serve an
    empty dashboard when the operator's configuration is broken —
    a clear 503 with remediation text is better than rendering a
    blank table full of "missing data" bugs.
    """
    err = getattr(request.app.state, "collector_scope_error", "") or ""
    if err:
        return JSONResponse(
            {"error": err, "reason": "collector_scope_drift"},
            status_code=503,
        )
    return None


class _ClusterTenancyFilter:
    """Per-connection/request private-project tenancy for cluster payloads.

    Wraps a :class:`WorkstreamProjectVisibility` with the state the
    cluster surfaces need: the snapshot carries full rows (project_id +
    user_id) but follow-up SSE events are sparse (usually just ws_id),
    so invisible workstreams are recorded in ``_hidden`` at
    snapshot/ws_created time and every later event naming them is
    swallowed. A row whose project lookup fails transiently lands in
    ``_unresolved`` instead — suppressed but re-judged (rate-limited) on
    its later events, so a DB blip neither leaks a private workstream
    nor pins a public one invisible until reconnect. Access changes
    (membership grant/revoke) still take effect on reconnect — same
    resolve-once precedent as session construction. The visibility
    instance memoizes project rows, so the steady-state per-event cost
    is a set lookup.
    """

    _RETRY_INTERVAL_S = 5.0

    def __init__(self, visibility: Any) -> None:
        self._vis = visibility
        # Bypass principals (service scope only — the collector/machine
        # plumbing) get the payload UNTOUCHED — no row drops, and crucially
        # no overview recompute (their header should reflect the
        # collector's own aggregates). Human admins are NOT bypass; they
        # see the same private-project filtering as any other user.
        self._bypass = bool(getattr(visibility, "bypass", False))
        self._hidden: set[str] = set()
        # wid -> (project_id, ws_owner) awaiting a definitive verdict.
        self._unresolved: dict[str, tuple[str, str]] = {}
        self._retry_after: dict[str, float] = {}

    @staticmethod
    def _row_ws_id(ws: dict[str, Any]) -> str:
        return str(ws.get("ws_id") or ws.get("id") or "")

    def _judge(self, wid: str, project_id: str, ws_owner: str) -> bool:
        """Tri-state check folded into the connection state.

        Undetermined (storage blip) suppresses the row/event but leaves
        it re-judgeable; definitive verdicts settle into shown/hidden.
        """
        verdict = self._vis.ws_visibility(project_id, ws_owner=ws_owner)
        if verdict is None:
            if wid:
                self._unresolved[wid] = (project_id, ws_owner)
                self._retry_after[wid] = time.monotonic() + self._RETRY_INTERVAL_S
            return False
        if wid:
            self._unresolved.pop(wid, None)
            self._retry_after.pop(wid, None)
            if verdict:
                self._hidden.discard(wid)
            else:
                self._hidden.add(wid)
        return bool(verdict)

    def filter_snapshot(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Drop invisible rows from every node list and re-derive the
        overview aggregates the collector computed over the UNFILTERED
        rows — otherwise the header count/state histogram leaks the
        existence and lifecycle of hidden workstreams."""
        if self._bypass:
            return snap
        total = 0
        states: dict[str, int] = {}
        for node in snap.get("nodes", []):
            kept: list[dict[str, Any]] = []
            for ws in node.get("workstreams", []):
                wid = self._row_ws_id(ws)
                if self._judge(wid, ws.get("project_id") or "", ws.get("user_id") or ""):
                    kept.append(ws)
                    state = str(ws.get("state") or "idle")
                    states[state] = states.get(state, 0) + 1
                    total += 1
            node["workstreams"] = kept
        overview = snap.get("overview")
        if isinstance(overview, dict):
            overview["workstreams"] = total
            prior_states = overview.get("states")
            if isinstance(prior_states, dict):
                rebuilt = dict.fromkeys(prior_states, 0)
                rebuilt.update(states)
                overview["states"] = rebuilt
        return snap

    def event_visible(self, event: dict[str, Any]) -> bool:
        if self._bypass:
            return True
        etype = event.get("type")
        wid = str(event.get("ws_id") or "")
        if etype in ("ws_created", "ws_unloaded"):
            # Both carry the row's project and owner: judged afresh, never let
            # through just because a close cleared the id from the hidden set.
            return self._judge(wid, event.get("project_id") or "", event.get("user_id") or "")
        if etype == "ws_closed" and wid:
            was_suppressed = wid in self._hidden or wid in self._unresolved
            self._hidden.discard(wid)
            self._unresolved.pop(wid, None)
            self._retry_after.pop(wid, None)
            return not was_suppressed
        if wid and wid in self._unresolved:
            if time.monotonic() >= self._retry_after.get(wid, 0.0):
                pid, owner = self._unresolved[wid]
                return self._judge(wid, pid, owner)
            return False
        return not (wid and wid in self._hidden)

    def event_touches_storage(self, event: dict[str, Any]) -> bool:
        """True when judging this event may perform a project lookup —
        the caller offloads those to the executor."""
        if self._bypass:
            return False
        wid = str(event.get("ws_id") or "")
        return event.get("type") in ("ws_created", "ws_unloaded") or wid in self._unresolved


async def cluster_snapshot(request: Request) -> JSONResponse:
    from turnstone.core.auth import WorkstreamProjectVisibility

    err = _collector_scope_error(request)
    if err is not None:
        return err
    collector: ClusterCollector = request.app.state.collector
    # Same tenancy treatment as the SSE snapshot and the cluster list —
    # this endpoint served the raw collector state and was the one
    # remaining unfiltered window into private-project workstreams.
    tenancy = _ClusterTenancyFilter(WorkstreamProjectVisibility.for_request(request))

    def _collect() -> dict[str, Any]:
        return tenancy.filter_snapshot(collector.get_snapshot())

    return JSONResponse(await asyncio.to_thread(_collect))


async def cluster_events_sse(request: Request) -> Response:
    from turnstone.core.auth import WorkstreamProjectVisibility

    err = _collector_scope_error(request)
    if err is not None:
        return err
    collector: ClusterCollector = request.app.state.collector
    client_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2000)

    # Per-connection private-project tenancy — see _ClusterTenancyFilter.
    tenancy = _ClusterTenancyFilter(WorkstreamProjectVisibility.for_request(request))

    async def event_generator() -> AsyncGenerator[dict[str, str]]:
        loop = asyncio.get_running_loop()
        try:
            # Atomic snapshot+register — no event gap possible.
            snap = await loop.run_in_executor(
                None, collector.get_snapshot_and_register, client_queue
            )
            snap["type"] = "snapshot"
            # Executor: the snapshot filter resolves project rows from
            # storage — never block the event loop on DB I/O.
            snap = await loop.run_in_executor(None, tenancy.filter_snapshot, snap)
            yield {"data": json.dumps(snap)}

            while True:
                try:
                    event = await loop.run_in_executor(
                        None, functools.partial(client_queue.get, timeout=5)
                    )
                    # Judgments that may hit storage (ws_created, or a
                    # retry of an unresolved row) run on the executor;
                    # everything else is a pure set-membership check and
                    # stays on the loop.
                    if tenancy.event_touches_storage(event):
                        visible = await loop.run_in_executor(None, tenancy.event_visible, event)
                    else:
                        visible = tenancy.event_visible(event)
                    if visible:
                        yield {"data": json.dumps(event)}
                except queue.Empty:
                    pass  # poll timeout, retry
                if await request.is_disconnected():
                    break
        finally:
            collector.unregister_listener(client_queue)

    return EventSourceResponse(event_generator(), ping=5)


async def health(request: Request) -> JSONResponse:
    collector: ClusterCollector = request.app.state.collector
    overview = collector.get_overview()
    return JSONResponse(
        {
            "status": "ok",
            "service": "turnstone-console",
            "nodes": overview["nodes"],
            "workstreams": overview["workstreams"],
            "version_drift": overview.get("version_drift", False),
            "versions": overview.get("versions", []),
        }
    )


async def console_metrics_endpoint(request: Request) -> Response:
    """GET /metrics — Prometheus text exposition format for console metrics."""
    cm: ConsoleMetrics = request.app.state.console_metrics
    text = cm.generate_text()
    return Response(text, media_type="text/plain; version=0.0.4; charset=utf-8")


async def auth_login(request: Request) -> Response:
    """Authenticate via username:password or legacy token, return JWT."""
    from turnstone.core.auth import handle_auth_login

    return await handle_auth_login(request, JWT_AUD_CONSOLE, cookie_name=AUTH_COOKIE_CONSOLE)


async def auth_logout(request: Request) -> Response:
    """POST /v1/api/auth/logout — clear auth cookie."""
    from turnstone.core.auth import handle_auth_logout

    return await handle_auth_logout(request, cookie_name=AUTH_COOKIE_CONSOLE)


async def auth_status(request: Request) -> Response:
    """GET /v1/api/auth/status — public endpoint for login UI state detection."""
    from turnstone.core.auth import handle_auth_status

    return await handle_auth_status(request)


async def auth_setup(request: Request) -> Response:
    """POST /v1/api/auth/setup — create first admin user (public, one-time only)."""
    from turnstone.core.auth import handle_auth_setup

    return await handle_auth_setup(request, JWT_AUD_CONSOLE, cookie_name=AUTH_COOKIE_CONSOLE)


async def auth_whoami(request: Request) -> Response:
    """GET /v1/api/auth/whoami — return authenticated user info."""
    from turnstone.core.auth import handle_auth_whoami

    return await handle_auth_whoami(request, cookie_name=AUTH_COOKIE_CONSOLE)


async def auth_refresh(request: Request) -> Response:
    """POST /v1/api/auth/refresh — extend the auth cookie's expiry.

    Requires a currently-valid cookie (auth middleware enforces).  Re-
    resolves user permissions from storage so role changes propagate.
    """
    from turnstone.core.auth import handle_auth_refresh

    return await handle_auth_refresh(request, JWT_AUD_CONSOLE, cookie_name=AUTH_COOKIE_CONSOLE)


async def oidc_authorize(request: Request) -> Response:
    """GET /v1/api/auth/oidc/authorize — redirect to OIDC provider."""
    from turnstone.core.auth import handle_oidc_authorize

    return await handle_oidc_authorize(request, JWT_AUD_CONSOLE)


async def oidc_callback(request: Request) -> Response:
    """GET /v1/api/auth/oidc/callback — OIDC callback, exchange code for JWT."""
    from turnstone.core.auth import handle_oidc_callback

    return await handle_oidc_callback(request, JWT_AUD_CONSOLE, cookie_name=AUTH_COOKIE_CONSOLE)


async def mcp_oauth_authorize(request: Request) -> Response:
    """GET /v1/api/mcp/oauth/start — begin per-(user, server) OAuth flow."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_authorize

    return await handle_mcp_oauth_authorize(request)


async def mcp_oauth_callback(request: Request) -> Response:
    """GET /v1/api/mcp/oauth/callback — AS-redirected OAuth callback."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_callback

    return await handle_mcp_oauth_callback(request)


async def mcp_oauth_list_connections(request: Request) -> Response:
    """GET /v1/api/mcp/oauth/connections — list this user's MCP server consents."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_list_connections

    return await handle_mcp_oauth_list_connections(request)


async def mcp_oauth_revoke_connection(request: Request) -> Response:
    """DELETE /v1/api/mcp/oauth/connections/{server_name} — revoke a consent."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_revoke_connection

    return await handle_mcp_oauth_revoke_connection(request)


async def mcp_oauth_list_pending(request: Request) -> Response:
    """GET /v1/api/mcp/oauth/pending — list deferred-consent records (Phase 9)."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_list_pending

    return await handle_mcp_oauth_list_pending(request)


async def mcp_oauth_clear_pending(request: Request) -> Response:
    """DELETE /v1/api/mcp/oauth/pending/{server_name} — dismiss a deferred-consent record."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_clear_pending

    return await handle_mcp_oauth_clear_pending(request)


async def mcp_oauth_clear_all_pending(request: Request) -> Response:
    """DELETE /v1/api/mcp/oauth/pending — bulk-dismiss deferred-consent records."""
    from turnstone.core.mcp_oauth import handle_mcp_oauth_clear_all_pending

    return await handle_mcp_oauth_clear_all_pending(request)


# ---------------------------------------------------------------------------
# Route handlers — available models (lightweight, no admin permission)
# ---------------------------------------------------------------------------


async def list_available_models(request: Request) -> JSONResponse:
    """GET /v1/api/models — enabled model aliases for workstream creation."""
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err

    rows = await asyncio.to_thread(storage.list_model_definitions, enabled_only=True)
    # Only expose alias/model/provider — rows also contain api_key, base_url, etc.
    models = [{"alias": r["alias"], "model": r["model"], "provider": r["provider"]} for r in rows]

    # Include effective defaults for clients (web UI, channel gateway). The
    # default, channel and coordinator aliases are reported as configured even
    # when no enabled row matches: a create that relies on one fails with
    # ``model_not_loaded`` rather than moving to another model (#1359). The
    # pickers name it rather than hide it; ``models`` holds only stored
    # definitions, so a config.toml model isn't in it and nothing here can say
    # whether the alias is loaded.
    default_alias = ""
    channel_default_alias = ""
    coordinator_default_alias = ""
    judge_default_alias = ""
    cs = getattr(request.app.state, "config_store", None)
    if cs is not None:
        default_alias = (cs.get("model.default_alias") or "").strip()
        channel_default_alias = (cs.get("channels.default_model_alias") or "").strip()
        judge_default_alias = (cs.get("judge.model") or "").strip()
    # Coordinator default walks the standard three-tier chain (see
    # :func:`turnstone.console.coordinator_alias.resolve_coordinator_alias`),
    # the same one the session factory walks.
    coord_registry = getattr(request.app.state, "coord_registry", None)
    if cs is not None and coord_registry is not None:
        coordinator_default_alias = resolve_coordinator_alias(
            explicit=cs.get("coordinator.model_alias"),
            config_store=cs,
            registry=coord_registry,
        )
    elif coord_registry is not None:
        # ConfigStore failed lifespan but coord_registry is still bound —
        # report the helper's tier 3 so the home composer isn't blank.
        coordinator_default_alias = getattr(coord_registry, "default", "") or ""
    # An empty ``judge.model`` means the session's own model judges, which on this launcher is
    # the coordinator's. A set alias is reported as configured, like the ones above: a judge
    # naming one it can't use doesn't judge rather than moving to another model (#1529).
    if not judge_default_alias:
        judge_default_alias = coordinator_default_alias
    return JSONResponse(
        {
            "models": models,
            "default_alias": default_alias,
            "channel_default_alias": channel_default_alias,
            "coordinator_default_alias": coordinator_default_alias,
            "judge_default_alias": judge_default_alias,
        }
    )


# ---------------------------------------------------------------------------
# Route handlers — workstream creation
# ---------------------------------------------------------------------------


async def create_workstream(request: Request) -> JSONResponse:
    """POST /v1/api/cluster/workstreams/new — create a workstream via HTTP.

    Three targeting modes:
    - ``node_id`` set to a specific node ID → POST to that node
    - ``node_id`` omitted or ``"auto"`` → console picks the node with most headroom
    - ``node_id`` set to ``"pool"`` → console picks any available node
    """
    from turnstone.core.attachments import (
        CREATE_ATTACHMENTS_TOTAL_CAP,
        LARGEST_KIND_SIZE_CAP,
        classify_uploaded_files,
    )
    from turnstone.core.auth import require_any_permission
    from turnstone.core.web_helpers import read_json_or_400, read_multipart_create_or_400

    # Gate on workstreams.create OR admin.coordinator before proxying —
    # keeps the 403 attributed at the console (audit clarity) and avoids
    # a cluster round-trip on a forbidden request.  The node-side lift
    # gates again as defense in depth.  See ``interactive_endpoint_config``
    # in ``turnstone/server.py`` for the OR rationale (coord sessions
    # spawning interactive children).
    err = require_any_permission(request, ("workstreams.create", "admin.coordinator"))
    if err is not None:
        return err

    # Create-with-attachments: the launcher sends multipart (a ``meta`` JSON
    # field + ``file`` parts) instead of JSON.  The node create endpoint already
    # accepts that shape (create_supports_attachments on interactive_endpoint_config
    # in turnstone/server.py); the proxy just picks the node as usual and forwards
    # the files instead of re-serialising JSON.  Caps mirror the node-side parse so
    # an oversized upload is rejected here, before the cluster hop.  So are the
    # files the node would refuse: its 400 would reach the launcher only as the
    # opaque 502 below, so the console checks them with the node's own rules and
    # names the refused one.
    content_type = (request.headers.get("content-type") or "").lower()
    uploaded_files: list[tuple[str, str, bytes]] = []
    body: dict[str, Any]
    if content_type.startswith("multipart/form-data"):
        parsed = await read_multipart_create_or_400(
            request,
            max_files=10,
            max_per_file_bytes=LARGEST_KIND_SIZE_CAP,
            max_total_bytes=CREATE_ATTACHMENTS_TOTAL_CAP,
        )
        if isinstance(parsed, JSONResponse):
            return parsed
        body, uploaded_files = parsed
        _classified, refusal = await asyncio.to_thread(classify_uploaded_files, uploaded_files)
        if refusal is not None:
            return refusal
    else:
        json_body = await read_json_or_400(request)
        if isinstance(json_body, JSONResponse):
            return json_body
        body = json_body

    collector: ClusterCollector = request.app.state.collector

    raw_node_id = body.get("node_id", "")
    raw_name = body.get("name", "")
    raw_model = body.get("model", "")
    raw_judge_model = body.get("judge_model", "")
    raw_initial_message = body.get("initial_message", "")
    raw_skill = body.get("skill", "")
    raw_persona = body.get("persona", "")
    raw_resume_ws = body.get("resume_ws", "")
    raw_project_id = body.get("project_id", "")
    if not isinstance(raw_node_id, str):
        raw_node_id = "" if raw_node_id is None else None
    if not isinstance(raw_name, str):
        raw_name = "" if raw_name is None else None
    if not isinstance(raw_model, str):
        raw_model = "" if raw_model is None else None
    if not isinstance(raw_judge_model, str):
        raw_judge_model = "" if raw_judge_model is None else None
    if not isinstance(raw_initial_message, str):
        raw_initial_message = "" if raw_initial_message is None else None
    if not isinstance(raw_skill, str):
        raw_skill = "" if raw_skill is None else None
    if not isinstance(raw_persona, str):
        raw_persona = "" if raw_persona is None else None
    if not isinstance(raw_resume_ws, str):
        raw_resume_ws = "" if raw_resume_ws is None else None
    if not isinstance(raw_project_id, str):
        raw_project_id = "" if raw_project_id is None else None
    if (
        raw_node_id is None
        or raw_name is None
        or raw_model is None
        or raw_judge_model is None
        or raw_initial_message is None
        or raw_skill is None
        or raw_persona is None
        or raw_resume_ws is None
        or raw_project_id is None
    ):
        return JSONResponse(
            {
                "error": "node_id, name, model, judge_model, initial_message, skill, persona, resume_ws, and project_id must be strings"
            },
            status_code=400,
        )
    node_id = raw_node_id
    name = raw_name[:256]
    model = raw_model[:128]
    judge_model = raw_judge_model[:128]
    initial_message = raw_initial_message[:4096]
    skill = raw_skill[:256]
    persona = raw_persona[:64]
    resume_ws = raw_resume_ws[:64]
    project_id = raw_project_id[:64]

    auth = getattr(getattr(request, "state", None), "auth_result", None)
    uid: str = getattr(auth, "user_id", "") or ""

    try:
        explicit_required = requested_node_requirement(
            body.get("required_node_id"), node_id if node_id not in {"", "auto", "pool"} else None
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    source_row = await _resolve_fork_source(request, body)
    if isinstance(source_row, JSONResponse):
        return source_row
    if source_row is not None:
        resume_ws = body["resume_ws"]
    effective_required = explicit_required or (
        source_row.get("required_node_id") if source_row else None
    )
    if effective_required:
        node_id = effective_required

    # Automatic placement is a mode only when no node identity is required.
    if not effective_required and node_id in {"", "auto", "pool"}:
        node_id = _pick_best_node(collector)
        if not node_id:
            return JSONResponse({"error": "No reachable nodes available"}, status_code=503)

    # Validate node exists and get its URL
    detail = collector.get_node_detail(node_id)
    if not detail:
        if effective_required:
            error = NodeAffinityError(effective_required, unavailable=True)
            return JSONResponse(error.as_dict(), status_code=error.status_code)
        return JSONResponse({"error": "Node not found"}, status_code=404)

    server_url = detail.get("server_url", "")
    if not server_url:
        return JSONResponse({"error": "Node has no URL"}, status_code=502)

    ws_body = {
        "name": name,
        "model": model,
        "judge_model": judge_model,
        "initial_message": initial_message,
        "skill": skill,
        "persona": persona,
        "resume_ws": resume_ws,
        "resume_ws_exact": bool(resume_ws),
        "required_node_id": explicit_required,
        "user_id": uid,
        "project_id": project_id,
    }

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    node_url = f"{server_url.rstrip('/')}/v1/api/workstreams/new"
    try:
        if uploaded_files:
            # Re-frame for the node: create metadata rides one ``meta`` JSON
            # field, each blob a ``file`` part — the shape the node's
            # read_multipart_create_or_400 expects.  ``ws_body`` already carries
            # the authenticated user's uid (set above, as on the JSON path); the
            # caller-supplied meta never overrides the owner.
            files_payload = [("file", (fn, data, ctype)) for (fn, ctype, data) in uploaded_files]
            resp = await client.post(
                node_url,
                data={"meta": json.dumps(ws_body)},
                files=files_payload,
                headers=headers,
            )
        else:
            resp = await client.post(node_url, json=ws_body, headers=headers)
    except REQUEST_FAILURES as exc:
        log.warning("Workstream dispatch to %s failed: %s", node_id, exc)
        # A create that outlasted the timeout may have made the workstream, which the mask hides.
        if may_have_reached_server(exc):
            return _upstream_failure(exc, f"node {node_id}")
        return _dispatch_failed(node_id)

    # Preserve the coded project-required and wrong-executor refusals. Mask
    # other node failures as an opaque 502. Rationale (do not "simplify" by re-emitting the node
    # status/body generically):
    #   * a node 401 re-emitted here trips authFetch's reactive refresh +
    #     force-logout, dumping a VALID operator to the login overlay and
    #     double-sending the (non-idempotent) create;
    #   * a node 429 re-emitted here trips authFetch's auto-retry, minting a
    #     DUPLICATE workstream;
    #   * any non-require_project node body may carry internal detail
    #     ("cannot fork <id>: <persona ValueError>", skill/persona/path text)
    #     that would land in the operator's browser DOM.
    # The discriminator is an EXACT code match: coded-but-different bodies
    # (too_many/too_large/upload) and every un-coded 400 mask to 502. The
    # actionable attach-denied 403 and factory-misconfig 503 are also masked
    # to 502 — a deliberate leak boundary; do NOT surface 403/503 here without
    # re-checking the leak. Branch on the explicit success range (not
    # raise_for_status) so a future httpx2 that lets a 3xx through still cannot
    # reach the 2xx json parse. Guard BOTH body reads (a 204 / non-JSON 2xx
    # would otherwise raise a JSONDecodeError → console 500 → operator retry →
    # orphan/duplicate ws).
    try:
        _raw = resp.json()
        node_body = _raw if isinstance(_raw, dict) else None
    except Exception:
        # Broad by design at this console->node proxy boundary: ANY parse failure
        # (a 204 with no body, an intermediary's HTML, a truncated body) must fall
        # through to the 502 mask below, never propagate. Deliberately wider than
        # the codebase's narrow (ValueError, JSONDecodeError) json-guard.
        node_body = None

    if 200 <= resp.status_code < 300:
        if node_body is None:
            log.warning(
                "Workstream dispatch to %s: unparseable %s success body: %s",
                node_id,
                resp.status_code,
                bounded_body_preview(resp.content),
            )
            return _dispatch_failed(node_id)
        return JSONResponse(
            {
                "status": "ok",
                "correlation_id": node_body.get("ws_id", ""),
                "target_node": node_id,
            }
        )

    from turnstone.core.auth import REQUIRE_PROJECT_CODE, REQUIRE_PROJECT_ERROR

    if node_body and node_body.get("code") == "wrong_execution_node" and resp.status_code == 409:
        # Use validated canonical fields, keeping the node's arbitrary error
        # text behind the existing dispatch boundary.
        try:
            required = requested_node_requirement(node_body.get("required_node_id"))
        except ValueError:
            required = None
        if required:
            error = NodeAffinityError(required)
            return JSONResponse(error.as_dict(), status_code=error.status_code)

    if (
        resp.status_code == 503
        and node_body is not None
        and node_body.get("code") == MODEL_NOT_LOADED_CODE
    ):
        # The node holds no model this create can use and substitutes none
        # (#1359). Console-owned wording, as for require_project: only the
        # node's alias crosses this boundary, and only in an alias's shape.
        alias = echoable_alias(node_body.get("alias"))
        noun = "The model" if model.strip() else "The default model"
        named = f" '{alias}'" if alias else ""
        log.info("Workstream dispatch to %s refused: model %r not loaded", node_id, alias)
        return JSONResponse(
            {
                "error": (
                    f"{noun}{named} isn't loaded on node {node_id}. Choose another model, "
                    "or check it in the Models tab."
                ),
                "code": MODEL_NOT_LOADED_CODE,
            },
            status_code=503,
        )

    if (
        resp.status_code == 400
        and node_body is not None
        and node_body.get("code") == REQUIRE_PROJECT_CODE
    ):
        # Surface OUR canonical wording, not the node's echoed `error` string: a
        # version-skewed or misbehaving node must not control the operator-facing
        # text, and this keeps the message identical across every refusal cause.
        log.info("Workstream dispatch to %s refused: require_project", node_id)
        return JSONResponse(
            {"error": REQUIRE_PROJECT_ERROR, "code": REQUIRE_PROJECT_CODE},
            status_code=400,
        )

    log.warning(
        "Workstream dispatch to %s failed: node status %s: %s",
        node_id,
        resp.status_code,
        bounded_body_preview(resp.content),
    )
    return _dispatch_failed(node_id)


# ---------------------------------------------------------------------------
# Route handlers — workstream routing proxy (rendezvous)
# ---------------------------------------------------------------------------


def _record_route(
    request: Request, method: str, status: int, t0: float, resp: Response
) -> Response:
    """Record routing metrics and return the response unchanged."""
    cm: ConsoleMetrics | None = getattr(request.app.state, "console_metrics", None)
    if cm is not None:
        cm.record_route(method, status, time.monotonic() - t0)
    return resp


def _upstream_failure(exc: Exception, node: str, *, unreachable: str = "") -> JSONResponse:
    """The 502 for a request forwarded to *node*, a phrase like ``upstream node n1``, that failed in
    transport. It says unreachable (*unreachable*, if given) only when the request never reached the
    node: after that the node may have acted on it, a create that outlasted the proxy's timeout
    say, so the reply says the request may have been processed and carries
    ``UPSTREAM_NO_REPLY_CODE`` for the caller to check before retrying.
    """
    if not may_have_reached_server(exc):
        return JSONResponse({"error": unreachable or f"{node} unreachable"}, status_code=502)
    return JSONResponse(
        {
            "error": f"no reply was read from {node}, so the request may have been processed",
            "code": UPSTREAM_NO_REPLY_CODE,
        },
        status_code=502,
    )


async def _refresh_unready_router(
    request: Request, router: ConsoleRouter, method: str, t0: float
) -> Response | None:
    """Reload the node list of a router that knows no live node; a recorded 503 when that fails."""
    if router.is_ready():
        return None
    try:
        await asyncio.to_thread(router.refresh_cache)
    except Exception:
        log.warning("route.refresh_failed method=%s", method, exc_info=True)
        return _record_route(
            request,
            method,
            503,
            t0,
            JSONResponse({"error": "routing failed"}, status_code=503),
        )
    return None


async def route_create(request: Request) -> Response:
    """POST /v1/api/route/workstreams/new — create via rendezvous routing.

    Accepts both `application/json` and `multipart/form-data`. Multipart
    callers must include ``?ws_id=<hex>`` in the URL query string so the
    console can hash to the owning node. The console parses only the cached
    ``meta`` field to require the same destination id, then forwards the
    original body and boundary unchanged.
    """
    from turnstone.core.auth import require_any_permission

    t0 = time.monotonic()
    # Fail fast on forbidden requests — the upstream node's lift gates
    # too (see ``make_create_handler`` in session_routes.py).
    # ``admin.coordinator`` is accepted so coord sessions can spawn
    # interactive children via the route proxy without holding
    # ``workstreams.create``.
    err = require_any_permission(request, ("workstreams.create", "admin.coordinator"))
    if err is not None:
        return _record_route(request, "create", 403, t0, err)
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            "create",
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )
    refused = await _refresh_unready_router(request, router, "create", t0)
    if refused is not None:
        return refused

    raw_content_type = request.headers.get("content-type") or ""
    is_multipart = raw_content_type.lower().startswith("multipart/form-data")
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    pin = False
    body: dict[str, Any] = {}
    # Routing strategy is surfaced on the response so callers (the
    # coordinator's spawn_workstream tool especially) can explain why a
    # given node was chosen.  Set on every branch below.
    routing_strategy = "rendezvous"
    multipart_fork: dict[str, Any] | None = None
    meta: dict[str, Any] = {}

    if is_multipart:
        # Multipart: caller must pass ws_id as a query param. Parse only the
        # cached metadata to verify identity, then stream the original bytes
        # through so we do not lose the multipart framing.
        ws_id = request.query_params.get("ws_id", "")
        if not _VALID_CREATE_WS_ID_RE.fullmatch(ws_id):
            return _record_route(
                request,
                "create",
                400,
                t0,
                JSONResponse(
                    {
                        "error": (
                            "ws_id query parameter must be a 32-character "
                            "lowercase hexadecimal string for multipart create"
                        )
                    },
                    status_code=400,
                ),
            )
        # Placement and durable identity must be the same value.  The node
        # reads ``meta.ws_id`` from the multipart body, while the console uses
        # the query value for rendezvous; forwarding a mismatch would create
        # the row on a node that follow-up requests do not select.  Buffering
        # is already part of this proxy path, so parse only the metadata here
        # and still forward the original bytes and boundary verbatim.
        raw_body = await request.body()
        form = None
        try:
            form = await request.form()
            meta_raw = form.get("meta")
            parsed_meta = json.loads(meta_raw) if isinstance(meta_raw, str) else None
            has_files = any(not isinstance(value, str) for value in form.values())
        except Exception:
            parsed_meta = None
        finally:
            if form is not None:
                await form.close()
        if not isinstance(parsed_meta, dict) or parsed_meta.get("ws_id") != ws_id:
            return _record_route(
                request,
                "create",
                400,
                t0,
                JSONResponse(
                    {"error": "multipart meta.ws_id must match the ws_id query parameter"},
                    status_code=400,
                ),
            )
        meta = parsed_meta
        if meta.get("resume_ws"):
            if has_files:
                return _record_route(
                    request,
                    "create",
                    400,
                    t0,
                    JSONResponse(
                        {
                            "error": "Attachments cannot be combined with resume_ws; fork first, then upload"
                        },
                        status_code=400,
                    ),
                )
            # With no uploads there is no binary framing to preserve. Route
            # metadata-only forks through the common JSON path, which resolves
            # the exact source and inherits its execution requirement.
            multipart_fork = meta
            is_multipart = False

    if is_multipart:
        try:
            required = requested_node_requirement(
                meta.get("required_node_id"), meta.get("target_node")
            )
        except ValueError as exc:
            return _record_route(
                request, "create", 400, t0, JSONResponse({"error": str(exc)}, status_code=400)
            )
        try:
            ref = (
                router.required_node(required)
                if required
                else await _request_route(request, router, ws_id)
            )
        except NodeAffinityError as exc:
            return _record_route(
                request,
                "create",
                exc.status_code,
                t0,
                JSONResponse(exc.as_dict(), status_code=exc.status_code),
            )
        except NoAvailableNodeError:
            return _record_route(
                request,
                "create",
                503,
                t0,
                JSONResponse(
                    {"error": "No available node for routing"},
                    status_code=503,
                ),
            )
        # Multipart callers pre-allocate a fresh destination id. Placement is
        # ordinary rendezvous over that id; ``resume`` is reserved for the JSON
        # atomic-fork path keyed by its source workstream.
        routing_strategy = "target_node" if required else "rendezvous"
        # Forward the raw header verbatim — the multipart `boundary=` parameter
        # is case-sensitive and must match the bytes in the body exactly.
        upstream_headers = {**headers, "Content-Type": raw_content_type}
        try:
            resp = await client.post(
                f"{ref.url}/v1/api/workstreams/new",
                content=raw_body,
                headers=upstream_headers,
            )
        except REQUEST_FAILURES as exc:
            return _record_route(
                request, "create", 502, t0, _upstream_failure(exc, f"upstream node {ref.node_id}")
            )
    else:
        parsed_body = (
            multipart_fork if multipart_fork is not None else await read_json_or_400(request)
        )
        if isinstance(parsed_body, JSONResponse):
            return _record_route(request, "create", parsed_body.status_code, t0, parsed_body)
        body = parsed_body

        for field in ("resume_ws", "target_node", "ws_id"):
            if field in body and not isinstance(body[field], str):
                return _record_route(
                    request,
                    "create",
                    400,
                    t0,
                    JSONResponse({"error": f"{field} must be a string"}, status_code=400),
                )

        resume_ws = body.get("resume_ws", "")
        resume_ws_exact = body.get("resume_ws_exact", False)
        if not isinstance(resume_ws_exact, bool) or (resume_ws_exact and not resume_ws):
            message = (
                "resume_ws_exact must be a boolean"
                if not isinstance(resume_ws_exact, bool)
                else "resume_ws_exact requires resume_ws"
            )
            return _record_route(
                request, "create", 400, t0, JSONResponse({"error": message}, status_code=400)
            )
        target_node = body.get("target_node", "")
        requested_ws_id = body.get("ws_id", "")
        if resume_ws and len(resume_ws) > _MAX_ROUTE_RESUME_LEN:
            return _record_route(
                request,
                "create",
                400,
                t0,
                JSONResponse(
                    {"error": f"resume_ws must be at most {_MAX_ROUTE_RESUME_LEN} characters"},
                    status_code=400,
                ),
            )
        if target_node and (
            len(target_node) > 256 or _VALID_NODE_ID.fullmatch(target_node) is None
        ):
            return _record_route(
                request,
                "create",
                400,
                t0,
                JSONResponse({"error": "invalid target_node format"}, status_code=400),
            )
        if requested_ws_id and _VALID_CREATE_WS_ID_RE.fullmatch(requested_ws_id) is None:
            return _record_route(
                request,
                "create",
                400,
                t0,
                JSONResponse({"error": "invalid ws_id format"}, status_code=400),
            )

        source_row = await _resolve_fork_source(request, body)
        if isinstance(source_row, JSONResponse):
            return _record_route(request, "create", source_row.status_code, t0, source_row)
        resume_ws = body.get("resume_ws", "")
        try:
            explicit_required = requested_node_requirement(
                body.get("required_node_id"), target_node
            )
        except ValueError as exc:
            return _record_route(
                request, "create", 400, t0, JSONResponse({"error": str(exc)}, status_code=400)
            )
        # Inheritance is resolved again at the node's authorized source read.
        # Forward only explicit intent, so a stale console snapshot cannot
        # turn an inherited requirement into an explicit policy override.
        body["required_node_id"] = explicit_required
        effective_required = explicit_required or (
            source_row.get("required_node_id") if source_row else None
        )

        fixed_ws_id = bool(requested_ws_id)
        try:
            if effective_required:
                ref = router.required_node(effective_required)
                if not requested_ws_id and not resume_ws:
                    ws_id = secrets.token_hex(16)
                    body["ws_id"] = ws_id
                pin = bool(explicit_required)
                routing_strategy = "target_node" if explicit_required else "resume"
            elif requested_ws_id:
                ref = await _request_route(request, router, requested_ws_id)
                routing_strategy = "rendezvous"
            elif resume_ws:
                ref = await _request_route(request, router, resume_ws)
                routing_strategy = "resume"
            else:
                ws_id = secrets.token_hex(16)
                body["ws_id"] = ws_id
                ref = await _request_route(request, router, ws_id)
        except NodeAffinityError as exc:
            return _record_route(
                request,
                "create",
                exc.status_code,
                t0,
                JSONResponse(exc.as_dict(), status_code=exc.status_code),
            )
        except NoAvailableNodeError:
            return _record_route(
                request,
                "create",
                503,
                t0,
                JSONResponse(
                    {"error": "No available node for routing"},
                    status_code=503,
                ),
            )

        collision_retries = 0
        capacity_retried = False
        while True:
            try:
                resp = await client.post(
                    f"{ref.url}/v1/api/workstreams/new", json=body, headers=headers
                )
            except REQUEST_FAILURES as exc:
                return _record_route(
                    request,
                    "create",
                    502,
                    t0,
                    _upstream_failure(exc, f"upstream node {ref.node_id}"),
                )

            # The console chooses the destination id before routing, so the
            # node necessarily receives it as an explicit value. Preserve the
            # ordinary generated-id contract here: an atomic registration
            # collision draws another id, while a caller-selected id remains
            # authoritative and returns the node's 409 unchanged.
            try:
                collision = resp.status_code == 409 and resp.json() == {
                    "error": "Workstream already exists"
                }
            except (ValueError, RecursionError):
                collision = False
            if (
                collision
                and not resume_ws
                and not fixed_ws_id
                and collision_retries < _GENERATED_WS_ID_COLLISION_RETRY_CAP
            ):
                collision_retries += 1
                try:
                    ws_id = secrets.token_hex(16)
                    ref = (
                        router.required_node(effective_required)
                        if effective_required
                        else await _request_route(request, router, ws_id)
                    )
                except NodeAffinityError as exc:
                    return _record_route(
                        request,
                        "create",
                        exc.status_code,
                        t0,
                        JSONResponse(exc.as_dict(), status_code=exc.status_code),
                    )
                except NoAvailableNodeError:
                    return _record_route(
                        request,
                        "create",
                        503,
                        t0,
                        JSONResponse(
                            {"error": "No available node for routing"},
                            status_code=503,
                        ),
                    )
                body["ws_id"] = ws_id
                continue

            # Retry one capacity failure with a new generated id that hashes
            # to a different node. Multipart, resume, caller-selected, and
            # target-pinned creates retain their existing placement contract.
            if (
                resp.status_code == 503
                and not capacity_retried
                and not pin
                and not resume_ws
                and not fixed_ws_id
                and router.node_count() > 1
            ):
                capacity_retried = True
                failed_node = ref.node_id
                found_alt = False
                for _ in range(10):
                    ws_id = secrets.token_hex(16)
                    try:
                        if router.rendezvous_node(ws_id).node_id == failed_node:
                            continue
                        ref = await _request_route(request, router, ws_id)
                    except NodeAffinityError as exc:
                        return _record_route(
                            request,
                            "create",
                            exc.status_code,
                            t0,
                            JSONResponse(exc.as_dict(), status_code=exc.status_code),
                        )
                    except NoAvailableNodeError:
                        break
                    if ref.node_id != failed_node:
                        found_alt = True
                        break
                if not found_alt:
                    return _record_route(
                        request,
                        "create",
                        resp.status_code,
                        t0,
                        Response(
                            content=resp.content,
                            status_code=resp.status_code,
                            headers=dict(resp.headers),
                        ),
                    )
                body["ws_id"] = ws_id
                continue

            break

    if resp.status_code == 200:
        try:
            raw_data = resp.json()
        except Exception:
            raw_data = None
        if not isinstance(raw_data, dict):
            log.warning(
                "route_create.invalid_success_body node=%s body=%s",
                ref.node_id,
                bounded_body_preview(resp.content),
            )
            return _record_route(request, "create", 502, t0, _dispatch_failed(ref.node_id))
        destination_ws_id = raw_data.get("ws_id")
        destination_name = raw_data.get("name")
        if (
            not isinstance(destination_ws_id, str)
            or _VALID_CREATE_WS_ID_RE.fullmatch(destination_ws_id) is None
            or not isinstance(destination_name, str)
        ):
            log.warning(
                "route_create.invalid_success_shape node=%s ws_id_type=%s name_type=%s",
                ref.node_id,
                type(destination_ws_id).__name__,
                type(destination_name).__name__,
            )
            return _record_route(request, "create", 502, t0, _dispatch_failed(ref.node_id))

        data = dict(raw_data)
        data["node_url"] = ref.url
        # Return the storage-authoritative node_id so subsequent
        # inspect / list calls agree on the binding.  ``ref.node_id`` is
        # the rendezvous target AT SPAWN TIME — stale once membership
        # changes — and the node's own create handler is the source of
        # truth for what node_id got persisted on the workstream row.
        # Fall back to ref.node_id only when the storage lookup fails,
        # matching the previous behaviour so this change is strictly
        # additive.
        bound_node_id = ref.node_id
        storage = getattr(request.app.state, "auth_storage", None)
        if storage is not None:
            try:
                row = await asyncio.to_thread(storage.get_workstream, destination_ws_id)
                stored_node = row.get("node_id") if isinstance(row, dict) else None
                if isinstance(stored_node, str) and stored_node:
                    bound_node_id = stored_node
            except Exception:
                log.debug(
                    "route_create.node_id_lookup_failed ws=%s",
                    destination_ws_id[:8],
                    exc_info=True,
                )
        data["node_id"] = bound_node_id
        data["routing_strategy"] = routing_strategy
        # The node transaction has already persisted destination -> serving
        # node as a durable override.  Publish the same confirmed placement to
        # this console's cache before returning so an immediate follow-up does
        # not rendezvous the fresh id to another node while the collector is
        # still between refresh ticks.
        await asyncio.to_thread(router.remember_override, destination_ws_id, ref)
        await asyncio.to_thread(
            _emit_route_audit,
            request,
            "route.workstream.create",
            destination_ws_id,
            bound_node_id,
        )
        return _record_route(request, "create", 200, t0, JSONResponse(data))
    return _record_route(
        request,
        "create",
        resp.status_code,
        t0,
        Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=dict(resp.headers),
        ),
    )


async def route_attachment_proxy(request: Request) -> Response:
    """Proxy ws-id-keyed attachment endpoints through the router.

    Handles all four shapes mounted under
    ``/v1/api/route/workstreams/{ws_id}/attachments[/...]``:

    - ``POST .../attachments`` — multipart upload (raw-body forward)
    - ``GET  .../attachments`` — list pending (JSON pass-through)
    - ``GET  .../attachments/{attachment_id}/content`` — raw bytes
    - ``DELETE .../attachments/{attachment_id}`` — JSON pass-through

    All variants forward ``Content-Type`` + auth headers so multipart
    framing survives, and propagate upstream response headers so the
    ``Content-Disposition`` / ``X-Content-Type-Options`` set by
    ``get_attachment_content`` reach the original caller intact.
    """
    method = "attach"
    t0 = time.monotonic()
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            method,
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )
    refused = await _refresh_unready_router(request, router, method, t0)
    if refused is not None:
        return refused

    ws_id = request.path_params.get("ws_id", "").strip()
    if not ws_id:
        return _record_route(
            request,
            method,
            400,
            t0,
            JSONResponse({"error": "ws_id required"}, status_code=400),
        )
    try:
        ref = await _request_route(request, router, ws_id)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            method,
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )
    except (NoAvailableNodeError, ValueError):
        return _record_route(
            request,
            method,
            503,
            t0,
            JSONResponse({"error": "routing failed"}, status_code=503),
        )

    upstream_path = request.url.path.replace("/api/route/", "/api/", 1)
    if request.url.query:
        upstream_path += f"?{request.url.query}"

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    upstream_headers: dict[str, str] = dict(headers)
    if request.method in ("POST", "PUT", "DELETE"):
        upstream_headers["Content-Type"] = request.headers.get(
            "content-type", "application/octet-stream"
        )
        body = await request.body()
        try:
            resp = await client.request(
                request.method,
                f"{ref.url}{upstream_path}",
                content=body,
                headers=upstream_headers,
            )
        except REQUEST_FAILURES as exc:
            return _record_route(
                request, method, 502, t0, _upstream_failure(exc, f"upstream node {ref.node_id}")
            )
    else:
        try:
            resp = await client.get(f"{ref.url}{upstream_path}", headers=upstream_headers)
        except REQUEST_FAILURES:
            return _record_route(
                request,
                method,
                502,
                t0,
                JSONResponse(
                    {"error": f"upstream node {ref.node_id} unreachable"},
                    status_code=502,
                ),
            )

    # Preserve upstream headers — Content-Disposition + CSP set by the
    # /content handler must reach the original caller, and the upstream
    # already produced the correct Content-Type for both JSON and binary
    # payloads.  Drop hop-by-hop headers that the underlying transport
    # will manage itself.
    response_headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower()
        not in {"transfer-encoding", "content-encoding", "connection", "content-length"}
    }
    return _record_route(
        request,
        method,
        resp.status_code,
        t0,
        Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=response_headers,
        ),
    )


def _lease_refusal_holder(resp: httpx2.Response) -> str | None:
    """The holder a node's owner-lease refusal names ("" when unknown); None otherwise."""
    if resp.status_code != WorkstreamLeaseHeldError.status_code:
        return None
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        return None
    if not isinstance(body, dict) or body.get("code") != WorkstreamLeaseHeldError.code:
        return None
    holder = body.get("holder_node_id")
    return holder if isinstance(holder, str) else ""


def _is_lease_refusal(resp: httpx2.Response) -> bool:
    """A node refused because another process owns the workstream's lease."""
    return _lease_refusal_holder(resp) is not None


def _is_unreadable_refusal(resp: httpx2.Response) -> bool:
    """A node's access check could not read the workstream's row (a coded 503)."""
    if resp.status_code != 503:
        return False
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        return False
    return isinstance(body, dict) and body.get("code") == WORKSTREAM_UNREADABLE_CODE


async def _prepare_reroute(router: ConsoleRouter, resp: httpx2.Response, ref: NodeRef) -> bool:
    """Ready a re-route after a 404, an unreadable-row 503 or a lease refusal.

    Returns False when the route cannot move.  A 404 or an unreadable-row
    503 may come from stale membership or overrides, so refresh first. A
    lease refusal names the holder: the refusing node itself means the route
    cannot move, so its 409 stands. An empty holder or a node the router
    already knows needs no refresh, because ``route()`` re-reads the holder
    from the row on every call; an unknown holder refreshes membership first.
    A burst of these shares one refresh: each passes the refresh generation
    it saw on arrival, so a refresh that started later serves it too.
    """
    since = router.refresh_generation
    holder = _lease_refusal_holder(resp)
    if holder is None:
        await asyncio.to_thread(router.force_refresh, since=since)
        return True
    if holder and holder == ref.node_id:
        return False
    if holder and not router.knows_node(holder):
        await asyncio.to_thread(router.force_refresh, since=since)
    return True


async def _resend_if_route_moved(
    request: Request,
    router: ConsoleRouter,
    ws_id: str,
    verb: str,
    t0: float,
    ref: NodeRef,
    resp: httpx2.Response,
    send: Callable[[NodeRef], Awaitable[httpx2.Response]],
) -> tuple[NodeRef, httpx2.Response] | Response:
    """Re-route once after ``resp`` and resend when the route moved.

    The caller decides which responses warrant this. Returns the node and
    response to report (unchanged when the route cannot move or stays the
    same, so there is no loop and no scan), or a finished response when the
    workstream's durable node requirement refuses the new route, the new
    node is unreachable, or a 404 can't be checked again.
    """
    try:
        if not await _prepare_reroute(router, resp, ref):
            return ref, resp
        new_ref = await _request_route(request, router, ws_id)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            verb,
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )
    except Exception:
        # Membership or the route couldn't be read again. A 404 passed on
        # here would read as closed to a channel, so it becomes the proxy's
        # 503; any other answer passes through.
        log.warning("route.reroute_unresolved ws=%s verb=%s", ws_id[:8], verb, exc_info=True)
        if resp.status_code != 404:
            return ref, resp
        return _record_route(
            request,
            verb,
            503,
            t0,
            JSONResponse({"error": "routing failed"}, status_code=503),
        )
    if (new_ref.node_id, new_ref.url) == (ref.node_id, ref.url):
        return ref, resp
    try:
        return new_ref, await send(new_ref)
    except REQUEST_FAILURES as exc:
        return _record_route(
            request, verb, 502, t0, _upstream_failure(exc, f"retry node {new_ref.node_id}")
        )


async def _delete_coordinator_on_console(
    request: Request,
    coord_mgr: Any,
    ws_id: str,
) -> JSONResponse | dict[str, Any] | None:
    """Delete a coordinator here, or say where the delete goes.

    Returns the response when this console answered: a coordinator's delete,
    or 404 for a row that does not exist (storage is shared, so there is
    nothing to delete anywhere). Returns the plain row read when it shows
    another kind, for the router to reuse, and ``None`` when it could not
    learn the kind or when only the incarnation snapshot showed another kind
    (that raw row carries the stored ``lease_node_id``, expired or not, so
    the router reads the live projection itself).

    Coordinators run on the console, which holds their owner leases, so a
    node would refuse the delete of a loaded one. Through the coordinator
    manager, a loaded coordinator drains its durability tail first and its
    lease fences the exact delete; an unloaded row is deleted unfenced and
    refused only if another console owns it. The auth middleware enforces
    the write scope (``WRITE_PATHS``). Like the console's other coordinator
    surfaces, an unknown, provisional or invisible private-project
    coordinator answers one 404 before ``admin.coordinator`` is checked, so
    the route reveals nothing about coordinators the caller cannot see. A
    lease refusal names the holder ``console``, the pseudo node every
    console shares.
    """
    from turnstone.core.auth import WorkstreamProjectVisibility, require_permission

    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        # Nothing marks a coordinator here without storage: the router sends
        # the delete to a node, where a coordinator this console holds stays
        # fenced by its lease, and interactive deletes keep working.
        return None
    if coord_mgr.get(ws_id) is None:
        # Learn the kind with a plain read: only a coordinator needs the
        # locking incarnation snapshot. When the read fails, the router sends
        # the delete to a node, and a coordinator this console holds stays
        # fenced by its lease there.
        try:
            probe = await asyncio.to_thread(storage.get_workstream, ws_id)
        except Exception:
            log.warning("route.coord_delete.kind_read_failed ws_id=%s", ws_id[:8], exc_info=True)
            return None
        if probe is None:
            return JSONResponse({"error": "Workstream not found"}, status_code=404)
        if probe.get("kind") != WorkstreamKind.COORDINATOR:
            return dict(probe)
    try:
        row = await asyncio.to_thread(storage.ensure_workstream_incarnation_snapshot, ws_id)
    except Exception:
        log.warning("route.coord_delete.snapshot_failed ws_id=%s", ws_id[:8], exc_info=True)
        return JSONResponse({"error": "Delete failed"}, status_code=500)
    miss = JSONResponse({"error": "Workstream not found"}, status_code=404)
    if row is None or row.get("state") == "creating":
        return miss
    if row.get("kind") != WorkstreamKind.COORDINATOR:
        # Never hand the router a raw snapshot (see the docstring).
        return None
    visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)
    try:
        visible = await asyncio.to_thread(
            visibility.ws_visible,
            row.get("project_id") or "",
            ws_owner=row.get("user_id") or "",
        )
    except Exception:
        log.warning("route.coord_delete.visibility_failed ws_id=%s", ws_id[:8], exc_info=True)
        return JSONResponse({"error": "Delete failed"}, status_code=500)
    if not visible:
        return miss
    err = require_permission(request, "admin.coordinator")
    if err is not None:
        return err
    # Never empty: the snapshot mints a token for a legacy row.
    token = str(row["fork_reservation_token"])
    delete_exact = functools.partial(storage.delete_workstream_if_fork_reserved, ws_id, token)
    try:
        deleted = await asyncio.to_thread(
            coord_mgr.delete_persisted,
            ws_id,
            delete_fn=delete_exact,
            name=str(row.get("name") or ""),
            expected_reservation_token=token,
        )
    except (WorkstreamLeaseHeldError, WorkstreamLeaseLostError) as exc:
        return lease_refusal_response(exc)
    except Exception:
        log.exception("route.coord_delete.failed ws_id=%s", ws_id[:8])
        return JSONResponse({"error": "Delete failed"}, status_code=500)
    if not deleted:
        return miss
    user_id, ip = _audit_context(request)
    try:
        await asyncio.to_thread(
            record_audit,
            storage,
            user_id,
            "workstream.deleted",
            "workstream",
            ws_id,
            {"kind": WorkstreamKind.COORDINATOR.value, "parent_ws_id": row.get("parent_ws_id")},
            ip,
        )
    except Exception:
        log.debug("route.coord_delete.audit_failed ws_id=%s", ws_id[:8], exc_info=True)
    return JSONResponse({"deleted": ws_id})


async def route_proxy(request: Request) -> Response:
    """Generic routing proxy for send/approve/cancel/command/close.

    Path-keyed shape: ``POST/DELETE /v1/api/route/workstreams/{ws_id}/<verb>``
    (or ``POST /v1/api/route/<verb>`` for the body-keyed ``command``
    legacy still in scope). ``verb`` drives the audit action lookup;
    DELETE on ``/send`` is treated as dequeue for audit attribution.
    """
    from turnstone.core.auth import require_any_permission

    t0 = time.monotonic()
    # Extract verb name from URL tail: /v1/api/route/.../send -> "send".
    # DELETE on /send is the dequeue path — audit attribution diverges.
    verb = request.url.path.rsplit("/", 1)[-1]
    if verb == "send" and request.method == "DELETE":
        verb = "dequeue"

    # Verb-scoped permission gate.  Redundant with the node-side lift's
    # check (the upstream server gates again), but failing fast at the
    # proxy avoids a cluster round-trip on a forbidden request and keeps
    # the 403 attributed to the proxy in audit logs.  Only the two verbs
    # whose perms exist; other verbs (send/cancel/dequeue/command)
    # remain authenticated-only and pre-existing — leaving them alone
    # rather than expanding scope.  ``admin.coordinator`` accepted as
    # an alternative on each so coord sessions driving interactive
    # children pass through without the operator-style perms.
    _verb_perms: dict[str, tuple[str, ...]] = {
        "approve": ("tools.approve", "admin.coordinator"),
        "close": ("workstreams.close", "admin.coordinator"),
    }
    if verb in _verb_perms:
        err = require_any_permission(request, _verb_perms[verb])
        if err is not None:
            return _record_route(request, verb, 403, t0, err)
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            verb,
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )
    refused = await _refresh_unready_router(request, router, verb, t0)
    if refused is not None:
        return refused

    try:
        body = await request.json()
    except Exception:
        if verb == "cancel":
            # Match the node endpoint: cancel is a recovery verb, so an
            # absent or malformed body remains cooperative ``force=false``.
            body = {}
        else:
            return _record_route(
                request,
                verb,
                400,
                t0,
                JSONResponse(
                    {"error": "Invalid JSON body"},
                    status_code=400,
                ),
            )
    if not isinstance(body, dict):
        if verb == "cancel":
            body = {}
        else:
            return _record_route(
                request,
                verb,
                400,
                t0,
                JSONResponse(
                    {"error": "Request body must be a JSON object"},
                    status_code=400,
                ),
            )

    # Path-keyed shape (post-1.5) carries ws_id in the URL; the
    # legacy command route still mounts at a body-keyed URL and
    # supplies ws_id via the JSON body. Try path first, fall back to body.
    ws_id = request.path_params.get("ws_id", "") or str(body.get("ws_id") or "")
    if not ws_id:
        return _record_route(
            request,
            verb,
            400,
            t0,
            JSONResponse(
                {"error": "ws_id required"},
                status_code=400,
            ),
        )
    try:
        ref = await _request_route(request, router, ws_id)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            verb,
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )
    except (NoAvailableNodeError, ValueError):
        return _record_route(
            request,
            verb,
            503,
            t0,
            JSONResponse(
                {"error": "routing failed"},
                status_code=503,
            ),
        )

    # Map /v1/api/route/... → /v1/api/... on the upstream server
    path = request.url.path
    upstream_path = path.replace("/api/route/", "/api/", 1)

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    http_method = request.method
    try:
        resp = await client.request(
            http_method, f"{ref.url}{upstream_path}", json=body, headers=headers
        )
    except REQUEST_FAILURES as exc:
        return _record_route(
            request, verb, 502, t0, _upstream_failure(exc, f"upstream node {ref.node_id}")
        )

    # Transparent retry on 404 (at most once): the selected node doesn't
    # have the workstream loaded. Refresh membership + overrides and
    # re-route; ``route()`` rereads the lease holder from the row, so a moved
    # workstream routes to its new owner. These verbs act on a loaded
    # workstream, so a node that does not host it answers 404, or 503 with
    # the unreadable-row code when its access check can't read the row
    # (refused before the verb acts), never a lease refusal; such a 409
    # passes through unchanged.
    if resp.status_code == 404 or _is_unreadable_refusal(resp):
        moved = await _resend_if_route_moved(
            request,
            router,
            ws_id,
            verb,
            t0,
            ref,
            resp,
            lambda node: client.request(
                http_method,
                f"{node.url}{upstream_path}",
                json=body,
                headers=headers,
            ),
        )
        if isinstance(moved, Response):
            return moved
        # The retried node is the one audit attribution names (2xx only).
        ref, resp = moved

    if 200 <= resp.status_code < 300:
        action = _ROUTE_PROXY_AUDIT_ACTIONS.get(verb)
        if action:
            await asyncio.to_thread(_emit_route_audit, request, action, ws_id, ref.node_id)
    return _record_route(
        request,
        verb,
        resp.status_code,
        t0,
        Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=dict(resp.headers),
        ),
    )


async def route_workstream_delete(request: Request) -> Response:
    """POST /v1/api/route/workstreams/delete — proxy to the upstream delete endpoint.

    The upstream server exposes delete at ``POST /v1/api/workstreams/{ws_id}/delete``
    (path parameter), so ``route_proxy``'s ``/api/route/... → /api/...``
    rewrite doesn't apply.  This dedicated handler reads ``ws_id`` from the
    request body, routes to the owning node, and forwards to the path-parameter
    form.  Used by the coordinator's ``delete_workstream`` tool and the
    saved-coordinators table. Coordinator rows are deleted on this console
    (see :func:`_delete_coordinator_on_console`), which also answers an id
    with no row; others go to the node that owns the workstream.
    """
    t0 = time.monotonic()
    try:
        body = await request.json()
    except Exception:
        return _record_route(
            request,
            "delete",
            400,
            t0,
            JSONResponse({"error": "Invalid JSON body"}, status_code=400),
        )

    ws_id = body.get("ws_id", "") if isinstance(body, dict) else ""
    if not isinstance(ws_id, str) or not _PATH_SAFE_WS_ID_RE.fullmatch(ws_id):
        return _record_route(
            request,
            "delete",
            400,
            t0,
            JSONResponse({"error": "ws_id required"}, status_code=400),
        )
    coord_mgr = getattr(request.app.state, "coord_mgr", None)
    known_row: dict[str, Any] | None = None
    if coord_mgr is not None:
        handled = await _delete_coordinator_on_console(request, coord_mgr, ws_id)
        if isinstance(handled, JSONResponse):
            if 200 <= handled.status_code < 300:
                await asyncio.to_thread(
                    _emit_route_audit, request, "route.workstream.delete", ws_id, "console"
                )
            return _record_route(request, "delete", handled.status_code, t0, handled)
        known_row = handled
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            "delete",
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )
    refused = await _refresh_unready_router(request, router, "delete", t0)
    if refused is not None:
        return refused
    try:
        ref = await _request_route(request, router, ws_id, known_row=known_row)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            "delete",
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )
    except (NoAvailableNodeError, ValueError):
        return _record_route(
            request,
            "delete",
            503,
            t0,
            JSONResponse({"error": "routing failed"}, status_code=503),
        )

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    upstream_url = f"{ref.url}/v1/api/workstreams/{ws_id}/delete"
    try:
        resp = await client.post(upstream_url, json=body, headers=headers)
    except REQUEST_FAILURES as exc:
        return _record_route(
            request,
            "delete",
            502,
            t0,
            _upstream_failure(exc, f"upstream node {ref.node_id}"),
        )

    # Only the node owning the workstream's lease may delete it (after its
    # durability tail drains). On a refusal, re-route once to the holder.
    if _is_lease_refusal(resp):
        moved = await _resend_if_route_moved(
            request,
            router,
            ws_id,
            "delete",
            t0,
            ref,
            resp,
            lambda node: client.post(
                f"{node.url}/v1/api/workstreams/{ws_id}/delete",
                json=body,
                headers=headers,
            ),
        )
        if isinstance(moved, Response):
            return moved
        ref, resp = moved

    if 200 <= resp.status_code < 300:
        await asyncio.to_thread(
            _emit_route_audit, request, "route.workstream.delete", ws_id, ref.node_id
        )
    return _record_route(
        request,
        "delete",
        resp.status_code,
        t0,
        Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=dict(resp.headers),
        ),
    )


async def _resolve_fork_source(
    request: Request, body: dict[str, Any]
) -> dict[str, Any] | JSONResponse | None:
    """Resolve and authorize saved history before exposing its node requirement."""
    from turnstone.core.auth import WorkstreamProjectVisibility

    source = body.get("resume_ws")
    exact = body.get("resume_ws_exact", False)
    if not isinstance(exact, bool):
        return JSONResponse({"error": "resume_ws_exact must be a boolean"}, status_code=400)
    if exact and not source:
        return JSONResponse({"error": "resume_ws_exact requires resume_ws"}, status_code=400)
    if not source:
        return None
    if not isinstance(source, str) or len(source) > 256:
        return JSONResponse(
            {"error": "resume_ws must be a string of at most 256 characters"}, status_code=400
        )
    storage, error = require_storage_or_503(request)
    if error is not None:
        return error
    if storage is None:
        return JSONResponse({"error": "Storage not available"}, status_code=503)
    try:
        row: dict[str, Any] | None = None
        if body.get("resume_ws_exact") or _VALID_CREATE_WS_ID_RE.fullmatch(source):
            row = await asyncio.to_thread(storage.get_workstream, source)
        if row is None and not body.get("resume_ws_exact"):
            canonical = await asyncio.to_thread(storage.resolve_workstream, source)
            row = await asyncio.to_thread(storage.get_workstream, canonical) if canonical else None
        visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)
        if (
            row is None
            or row.get("state") in {"creating", "deleted"}
            or not await asyncio.to_thread(
                visibility.ws_visible,
                row.get("project_id") or "",
                ws_owner=row.get("user_id") or "",
            )
        ):
            return JSONResponse({"error": "Workstream not found"}, status_code=404)
    except Exception:
        log.warning("route_create.resume_lookup_failed", exc_info=True)
        return JSONResponse({"error": "Storage not available"}, status_code=503)
    body["resume_ws"] = row["ws_id"]
    body["resume_ws_exact"] = True
    return row


async def _request_route(
    request: Request,
    router: ConsoleRouter,
    ws_id: str,
    *,
    known_row: dict[str, Any] | None = None,
) -> NodeRef:
    """Resolve durable policy off-loop, with the request's history visibility.

    ``known_row`` is the workstream row the caller already read, if any, with
    ``get_workstream`` or ``get_workstreams_batch`` (see ``ConsoleRouter.route``).
    """
    from turnstone.core.auth import WorkstreamProjectVisibility

    visibility = WorkstreamProjectVisibility.for_request(
        request, storage=getattr(request.app.state, "auth_storage", None)
    )
    return await asyncio.to_thread(
        router.route,
        ws_id,
        can_read=lambda row: visibility.ws_visible(
            row.get("project_id") or "", ws_owner=row.get("user_id") or ""
        ),
        known_row=known_row,
    )


async def route_lookup(request: Request) -> JSONResponse:
    """GET /v1/api/route — look up which node owns a workstream."""
    t0 = time.monotonic()
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            "route",
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )  # type: ignore[return-value]
    refused = await _refresh_unready_router(request, router, "route", t0)
    if refused is not None:
        return refused  # type: ignore[return-value]

    ws_id = request.query_params.get("ws_id", "")
    if not ws_id:
        return _record_route(
            request,
            "route",
            400,
            t0,
            JSONResponse(
                {"error": "ws_id required"},
                status_code=400,
            ),
        )  # type: ignore[return-value]

    try:
        ref = await _request_route(request, router, ws_id)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            "route",
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )  # type: ignore[return-value]
    except NoAvailableNodeError:
        return _record_route(
            request,
            "route",
            503,
            t0,
            JSONResponse(
                {"error": "No available node for routing"},
                status_code=503,
            ),
        )  # type: ignore[return-value]

    return _record_route(
        request,
        "route",
        200,
        t0,
        JSONResponse(
            {"node_url": ref.url, "node_id": ref.node_id},
        ),
    )  # type: ignore[return-value]


async def route_workstream_live(request: Request) -> Response:
    """Read-only probe for live membership on a workstream's routed node.

    The console deliberately asks the rendezvous owner instead of its
    eventually-consistent collector. The upstream active-list handler is
    manager-authoritative, excludes deferred ``creating`` rows, and applies
    the caller's normal project visibility rules. Only a boolean returns, so
    an unloaded, missing, or caller-invisible workstream has the same shape.
    """
    t0 = time.monotonic()
    router: ConsoleRouter | None = request.app.state.router
    if router is None:
        return _record_route(
            request,
            "live",
            503,
            t0,
            JSONResponse(
                {"error": "Cluster routing not initialized"},
                status_code=503,
            ),
        )
    refused = await _refresh_unready_router(request, router, "live", t0)
    if refused is not None:
        return refused

    ws_id = request.path_params.get("ws_id", "").strip()
    if not ws_id:
        return _record_route(
            request,
            "live",
            400,
            t0,
            JSONResponse({"error": "ws_id required"}, status_code=400),
        )

    try:
        ref = await _request_route(request, router, ws_id)
    except NodeAffinityError as exc:
        return _record_route(
            request,
            "live",
            exc.status_code,
            t0,
            JSONResponse(exc.as_dict(), status_code=exc.status_code),
        )
    except (NoAvailableNodeError, ValueError):
        return _record_route(
            request,
            "live",
            503,
            t0,
            JSONResponse({"error": "routing failed"}, status_code=503),
        )

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)

    async def _active_rows(route_ref: NodeRef) -> tuple[list[Any] | None, Response | None]:
        try:
            resp = await client.get(
                f"{route_ref.url}/v1/api/workstreams",
                headers=headers,
            )
        except REQUEST_FAILURES:
            return None, JSONResponse(
                {"error": f"upstream node {route_ref.node_id} unreachable"},
                status_code=502,
            )

        if not 200 <= resp.status_code < 300:
            return None, Response(
                content=resp.content,
                status_code=resp.status_code,
                headers={"Content-Type": resp.headers.get("content-type", "application/json")},
            )

        try:
            payload = resp.json()
        except (ValueError, RecursionError, *REQUEST_FAILURES):
            payload = None
        rows = payload.get("workstreams") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return None, JSONResponse(
                {"error": f"upstream node {route_ref.node_id} returned an invalid active list"},
                status_code=502,
            )
        return rows, None

    rows, probe_error = await _active_rows(ref)
    if probe_error is not None:
        return _record_route(request, "live", probe_error.status_code, t0, probe_error)
    assert rows is not None

    live = any(
        isinstance(row, dict) and row.get("ws_id") == ws_id and row.get("state") != "creating"
        for row in rows
    )
    if not live:
        # A clean miss is ambiguous while the collector cache may predate a
        # freshly committed destination override.  Refresh the shared-storage
        # view and re-probe exactly once only when placement changed.  ACL and
        # upstream errors remain fail-closed; a stable owner can safely report
        # the original miss without another round trip.
        try:
            await asyncio.to_thread(router.force_refresh)
            refreshed_ref = await _request_route(request, router, ws_id)
        except Exception:
            log.warning("route_workstream_live.refresh_failed ws=%s", ws_id[:8], exc_info=True)
            return _record_route(
                request,
                "live",
                503,
                t0,
                JSONResponse({"error": "routing refresh failed"}, status_code=503),
            )
        if (refreshed_ref.node_id, refreshed_ref.url) != (ref.node_id, ref.url):
            rows, probe_error = await _active_rows(refreshed_ref)
            if probe_error is not None:
                return _record_route(request, "live", probe_error.status_code, t0, probe_error)
            assert rows is not None
            live = any(
                isinstance(row, dict)
                and row.get("ws_id") == ws_id
                and row.get("state") != "creating"
                for row in rows
            )
    return _record_route(
        request,
        "live",
        200,
        t0,
        JSONResponse({"ws_id": ws_id, "live": live}),
    )


# ---------------------------------------------------------------------------
# Route handlers — reverse proxy
# ---------------------------------------------------------------------------


async def proxy_index(request: Request) -> Response:
    """GET /node/{node_id}/ — serve proxied server UI with URL rewriting."""
    node_id = request.path_params["node_id"]
    server_url = _get_server_url(request, node_id)
    if not server_url:
        return JSONResponse({"error": "Node not found"}, status_code=404)

    client: httpx2.AsyncClient = request.app.state.proxy_client
    safe_node = urllib.parse.quote(node_id, safe="")
    prefix = f"/node/{safe_node}"
    try:
        resp = await client.get(f"{server_url}/", headers=_proxy_auth_headers(request))
    except REQUEST_FAILURES as exc:
        log.debug("Proxy index error for %s: %s", node_id, exc)
        return JSONResponse({"error": "Node unreachable"}, status_code=502)
    if resp.status_code < 200 or resp.status_code >= 300:
        log.debug("Upstream %s returned status %s", node_id, resp.status_code)
        return JSONResponse(
            {"error": "Upstream server error", "status_code": resp.status_code},
            status_code=resp.status_code,
        )
    page = resp.text
    # Rewrite static asset paths
    page = page.replace('href="/static/', f'href="{prefix}/static/')
    page = page.replace('src="/static/', f'src="{prefix}/static/')
    page = page.replace('href="/shared/', f'href="{prefix}/shared/')
    page = page.replace('src="/shared/', f'src="{prefix}/shared/')
    # Inject the proxy shim (prefix rewriting + back-to-console) after
    # <body>.  prefix is built from a node_id already validated against
    # _VALID_NODE_ID, so json.dumps is the only escaping the JS literal
    # needs.
    shim_js = _JS_PROXY_SHIM.replace('"PREFIX_PLACEHOLDER"', json.dumps(prefix))
    page = page.replace("<body>", "<body><script>" + shim_js + "</script>", 1)
    html_resp = HTMLResponse(page)
    html_resp.headers["Cache-Control"] = "no-cache"
    return html_resp


def _proxy_static_request_headers(request: Request) -> dict[str, str]:
    """Build upstream headers for a cache-aware static asset request."""
    headers = _proxy_auth_headers(request)
    for name in ("if-none-match", "if-modified-since"):
        value = request.headers.get(name)
        if value:
            headers[name] = value
    return headers


def _proxy_static_response(resp: httpx2.Response, path: str) -> Response:
    """Preserve upstream validators and apply the local static cache policy."""
    cache_control = "no-store"
    if resp.status_code in (200, 304):
        cache_control = resp.headers.get("cache-control") or static_asset_cache_control(path)
    headers = {"Cache-Control": cache_control}
    for name in ("content-type", "etag", "last-modified"):
        value = resp.headers.get(name)
        if value:
            headers[name] = value
    return Response(content=resp.content, status_code=resp.status_code, headers=headers)


def _static_proxy_error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        {"error": message}, status_code=status_code, headers={"Cache-Control": "no-store"}
    )


async def _proxy_static_mount(request: Request, mount: str) -> Response:
    """Proxy one validated static mount without URL-normalization ambiguity."""
    node_id = request.path_params["node_id"]
    path = request.path_params["path"]
    if not is_safe_static_asset_path(path):
        return _static_proxy_error("Invalid static asset path", 400)
    server_url = _get_server_url(request, node_id)
    if not server_url:
        return _static_proxy_error("Node not found", 404)

    encoded_path = "/".join(urllib.parse.quote(segment, safe="") for segment in path.split("/"))
    client: httpx2.AsyncClient = request.app.state.proxy_client
    try:
        resp = await client.get(
            f"{server_url}/{mount}/{encoded_path}",
            headers=_proxy_static_request_headers(request),
        )
    except REQUEST_FAILURES as exc:
        log.debug("Proxy %s error for %r: %s", mount, f"{node_id}/{path}", exc)
        return _static_proxy_error("Node unreachable", 502)
    return _proxy_static_response(resp, path)


async def proxy_static(request: Request) -> Response:
    """GET /node/{node_id}/static/{path} — proxy static files."""
    return await _proxy_static_mount(request, "static")


async def proxy_shared_static(request: Request) -> Response:
    """GET /node/{node_id}/shared/{path} — proxy shared static files."""
    return await _proxy_static_mount(request, "shared")


# Auth endpoints the console handles locally instead of forwarding to
# the upstream node.  Single source of truth for the dispatch table and
# the path set used by both the 405 short-circuit and the
# test parametrize, so a new entry can't drift between code and tests.
#
# Values are handler NAMES (strings) rather than function references.
# ``proxy_api`` resolves them via ``globals()`` at call time so test
# ``patch("turnstone.console.server.auth_login")`` is observed; a dict
# of refs would capture the original function at module load.
_PROXY_AUTH_LOCAL_HANDLERS: dict[tuple[str, str], str] = {
    ("POST", "auth/login"): "auth_login",
    ("POST", "auth/logout"): "auth_logout",
    ("POST", "auth/setup"): "auth_setup",
    ("POST", "auth/refresh"): "auth_refresh",
    ("GET", "auth/status"): "auth_status",
    ("GET", "auth/whoami"): "auth_whoami",
    ("GET", "auth/oidc/authorize"): "oidc_authorize",
    ("GET", "auth/oidc/callback"): "oidc_callback",
}
_PROXY_AUTH_LOCAL_PATHS: frozenset[str] = frozenset(path for _, path in _PROXY_AUTH_LOCAL_HANDLERS)


async def proxy_api(request: Request) -> Response:
    """Proxy API requests to target node, with two exceptions handled in-process:

    1. ``auth/*`` endpoints in ``_PROXY_AUTH_LOCAL_HANDLERS`` are
       dispatched to the console's own auth handlers so JWTs carry
       ``JWT_AUD_CONSOLE`` and Set-Cookie lands on the console origin.
       Forwarding upstream would mint ``JWT_AUD_SERVER`` tokens that the
       console's ``AuthMiddleware`` rejects on the next proxied call,
       locking the user out of the proxied UI — and ``_proxy_post``
       drops Set-Cookie when forwarding anyway.  ``refresh`` and
       ``whoami`` are intentionally NOT in ``PUBLIC_PATHS`` (caller must
       still hold a valid cookie); local dispatch is about cookie-origin
       and audience, not public access.
    2. SSE endpoints (per-ws + global events) stream via ``_proxy_sse``.

    Everything else is forwarded to ``server_url`` via ``_proxy_post`` /
    ``_proxy_get``.
    """
    node_id = request.path_params["node_id"]
    path = request.path_params["path"]

    handler_name = _PROXY_AUTH_LOCAL_HANDLERS.get((request.method, path))
    if handler_name is not None:
        # Resolve via ``globals()`` so ``patch("...auth_login")`` in
        # tests is observed.  A direct function-ref dict would have
        # captured the original at module load.
        handler = globals()[handler_name]
        return await handler(request)  # type: ignore[no-any-return]
    # Path matches a local-dispatch auth endpoint but the method does not:
    # short-circuit with 405 so the request can't fall through to
    # ``_proxy_post`` / ``_proxy_get`` and reach the upstream
    # authenticated as the console's service token
    # (``_proxy_auth_headers`` falls back to the service identity when
    # there's no user context).  Harmless today because every upstream
    # auth route 405s on the wrong method too, but kept tight so a
    # future upstream patch can't widen the surface by accident.
    if path in _PROXY_AUTH_LOCAL_PATHS:
        return JSONResponse({"error": "Method not allowed"}, status_code=405)

    server_url = _get_server_url(request, node_id)
    if not server_url:
        return JSONResponse({"error": "Node not found"}, status_code=404)

    # Detect if this came through the /v1/ proxy route
    api_prefix = "api"
    safe_node = urllib.parse.quote(node_id, safe="")
    if request.url.path.startswith(f"/node/{safe_node}/v1/api/"):
        api_prefix = "v1/api"

    # SSE detection: GET requests to events endpoints. The bare
    # ``events`` / ``events/global`` paths are the legacy / global
    # streams; ``workstreams/{ws_id}/events`` is the per-workstream
    # stream the interactive WebUI subscribes to. Without matching
    # the per-ws shape, the EventSource API can't consume the
    # response (gets a one-shot GET instead of text/event-stream)
    # and Firefox surfaces it as "can't establish a connection".
    is_sse = path in ("events", "events/global") or (
        path.startswith("workstreams/") and path.endswith("/events")
    )
    if request.method == "GET" and is_sse:
        # ``events/global`` requires service scope on the upstream
        # (carries cluster-wide cross-tenant inventory by design);
        # end-user JWTs don't have it, so proxy as the console's
        # service identity instead. Per-ws + bare events stay on
        # the user's identity for upstream audit attribution.
        use_service = path == "events/global"
        if use_service:
            # Elevating to the console's SERVICE identity bypasses the
            # node's per-user filtering, so the raw cross-tenant firehose
            # must be operator-gated — otherwise any authenticated user
            # could read every tenant's (incl. private-project) workstream
            # inventory through the node proxy. admin.cluster.inspect is
            # the same permission the cluster-inspect surfaces use.
            from turnstone.core.auth import require_permission

            perm_err = require_permission(request, "admin.cluster.inspect")
            if perm_err is not None:
                return perm_err
        return await _proxy_sse(
            request,
            server_url,
            path,
            api_prefix=api_prefix,
            use_service_auth=use_service,
        )

    if request.method in ("POST", "PUT", "DELETE"):
        if path == "tts":
            return await _proxy_tts(request, server_url, path, api_prefix=api_prefix)
        return await _proxy_post(request, server_url, path, api_prefix=api_prefix)

    return await _proxy_get(request, server_url, f"{api_prefix}/{path}")


async def proxy_non_api(request: Request) -> Response:
    """Proxy non-API GET endpoints (health, metrics) to target node."""
    node_id = request.path_params["node_id"]
    path = request.path_params["path"]
    server_url = _get_server_url(request, node_id)
    if not server_url:
        return JSONResponse({"error": "Node not found"}, status_code=404)
    return await _proxy_get(request, server_url, path)


# Upstream response headers the generic proxy must carry through.  These are
# the node's hardening + disposition headers: dropping Content-Security-Policy
# would serve previewed attacker HTML from the CONSOLE origin with no CSP
# sandbox — opened top-level, its scripts would run with the operator's
# console cookies, where the same bytes on the node origin are inert.  The
# rendezvous attachment proxy (route_attachment_proxy) already preserves
# these; the /node/{id} lane must match.
_PROXY_PASS_HEADERS = (
    "content-security-policy",
    "x-content-type-options",
    "content-disposition",
    "cache-control",
    "x-preview-truncated",
    "x-preview-bytes",
    "x-file-size",
)


def _proxy_pass_headers(resp: httpx2.Response) -> dict[str, str]:
    return {h: resp.headers[h] for h in _PROXY_PASS_HEADERS if h in resp.headers}


async def _proxy_get(request: Request, server_url: str, path: str) -> Response:
    """Forward a GET request to the target server."""
    client: httpx2.AsyncClient = request.app.state.proxy_client
    target = f"{server_url}/{path}"
    if request.url.query:
        target += f"?{request.url.query}"
    try:
        resp = await client.get(target, headers=_proxy_auth_headers(request))
    except REQUEST_FAILURES as exc:
        log.debug("Proxy GET error for %r: %s", target, exc)
        return JSONResponse({"error": "Node unreachable"}, status_code=502)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
        headers=_proxy_pass_headers(resp),
    )


async def _proxy_post(
    request: Request, server_url: str, path: str, *, api_prefix: str = "api"
) -> Response:
    """Forward a non-GET request (POST/PUT/DELETE) to the target server."""
    from turnstone.core.web_helpers import BoundedUploadStream, UploadBodyError

    client: httpx2.AsyncClient = request.app.state.proxy_client
    upload_stream: BoundedUploadStream | None = None
    body: bytes | BoundedUploadStream
    if re.fullmatch(r"workstreams/[^/]+/files/upload", path):
        from turnstone.core.auth import require_permission
        from turnstone.core.filesystem import UPLOAD_SIZE_CAP

        for permission in ("files.read", "files.write"):
            err = require_permission(request, permission)
            if err is not None:
                return err
        try:
            upload_stream = BoundedUploadStream(request, max_bytes=UPLOAD_SIZE_CAP)
        except UploadBodyError as exc:
            return exc.response()
        body = upload_stream
    else:
        body = await request.body()
    content_type = request.headers.get("content-type", "application/json")
    target = f"{server_url}/{api_prefix}/{path}"
    if request.url.query:
        target += f"?{request.url.query}"
    headers = {"Content-Type": content_type}
    headers.update(_proxy_auth_headers(request))
    # The tts wait is extended from the client's own timeout rather than
    # rebuilt from a constant, so connect/write/pool keep whatever bound the
    # pool was actually constructed with (startup, or the mTLS re-create).
    timeout = (
        httpx2.Timeout(**{**client.timeout.as_dict(), "read": _TTS_PROXY_READ_TIMEOUT_S})
        if path == "tts"
        else client.timeout
    )
    try:
        resp = await client.request(
            request.method,
            target,
            content=body,
            headers=headers,
            timeout=timeout,
        )
    except UploadBodyError as exc:
        return exc.response()
    except REQUEST_FAILURES as exc:
        if upload_stream is not None and upload_stream.error is not None:
            return upload_stream.error.response()
        log.debug("Proxy %s error for %r: %s", request.method, f"{api_prefix}/{path}", exc)
        return _upstream_failure(exc, "the node", unreachable="Node unreachable")
    except Exception:
        if upload_stream is not None and upload_stream.error is not None:
            return upload_stream.error.response()
        raise
    # A busy node's 429 names its wait in Retry-After, and the browser's
    # authFetch waits that long before retrying.  Only delta-seconds pass.
    retry_after = resp.headers.get("retry-after", "")
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
        headers=(
            {"Retry-After": retry_after}
            if retry_after.isascii() and retry_after.isdigit()
            else None
        ),
    )


async def _proxy_tts(request: Request, server_url: str, path: str, *, api_prefix: str) -> Response:
    """Forward a speech-synthesis call, and drop it if the browser leaves.

    Starlette doesn't cancel a handler whose client has gone, so the console
    would otherwise hold the node request until the clip is done or
    _TTS_PROXY_READ_TIMEOUT_S passes, and the node would keep synthesizing for
    nobody.  Cancelling the forwarded call closes the node connection, which the
    node's own watcher turns into an abort of its backend call.
    """
    # Read the body first: is_disconnected() would otherwise swallow it.
    await request.body()
    call = asyncio.create_task(_proxy_post(request, server_url, path, api_prefix=api_prefix))
    try:
        while True:
            done, _ = await asyncio.wait({call}, timeout=_TTS_DEPARTURE_POLL_S)
            if done:
                return call.result()
            if await request.is_disconnected():
                call.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await call
                return JSONResponse({"error": "Speech synthesis was cancelled"}, status_code=499)
    finally:
        call.cancel()


async def _proxy_sse(
    request: Request,
    server_url: str,
    path: str,
    *,
    api_prefix: str = "api",
    use_service_auth: bool = False,
) -> Response:
    """Proxy an SSE stream from the target server to the browser.

    Relays raw bytes verbatim so server-side ping comments, event framing,
    and keepalives all pass through unchanged.

    ``use_service_auth=True`` swaps the user's re-minted JWT for the
    console's service token. The ``events/global`` upstream
    (``server.py``'s ``global_events_sse``) requires ``service`` scope
    by design — end-user JWTs lack it, so a user-scoped proxy call
    would 403, and the fatal-status pass-through below makes that a
    closed stream instead of a retry storm. Treating it as a
    service-to-service call mirrors how the cluster collector itself
    subscribes; the user identity stays with the console-side gate
    (the ``/node/{node_id}/v1/api/`` route is already gated by the
    console's ``AuthMiddleware``).

    A non-200 upstream status is passed through as the browser-facing
    status.  The legacy shape demoted it to an in-band ``event: error``
    frame on an already-committed 200 stream: to the browser's
    EventSource a 200 is a *successful* connection, so it announced
    ``open`` — which resets ``workstream_sync.js``'s strike budget —
    and native-retried when the stream then ended, looping a permanent
    404 (closed workstream, session gone) through "Reconnecting…"
    forever without ever reaching the dead state whose banner offers
    the designed ``POST /open`` revive.  Per the HTML spec — the ES9
    rule this repo's JS contract tests pin — a non-2xx reply is a
    *fatal* connection failure: ``error`` fires, ``readyState`` is
    ``CLOSED``, no native retry follows, and the sync core counts the
    refusal against its strike budget.  A transport failure (node
    down) is transient by contrast, so it keeps the legacy 200 +
    immediate close whose native retry self-heals when the node
    returns.
    """
    target = f"{server_url}/{api_prefix}/{path}"
    if request.url.query:
        target += f"?{request.url.query}"

    sse_client: httpx2.AsyncClient = request.app.state.proxy_sse_client
    sse_auth: dict[str, str]
    if use_service_auth:
        proxy_token_mgr = getattr(request.app.state, "proxy_token_mgr", None)
        if proxy_token_mgr is None:
            # Fail fast on misconfig — without a service token the
            # upstream 401/403s on every request.  Surface as 503 so
            # the operator sees a single clear signal; as a non-2xx
            # it is fatal to the browser's EventSource, so the
            # misconfig cannot produce a retry storm either.
            log.error(
                "proxy.sse.no_service_token url=%s — proxy_token_mgr "
                "not configured; events/global proxy unavailable",
                target,
            )
            return JSONResponse(
                {"error": "console service token unavailable"},
                status_code=503,
                headers={"Cache-Control": "no-store"},
            )
        sse_auth = dict(proxy_token_mgr.bearer_header)
    else:
        sse_auth = _proxy_auth_headers(request)

    # Forward ``Last-Event-ID`` from the browser to the upstream node so
    # the per-ws / global SSE handlers can serve the reconnect-with-replay
    # buffer slice.  Without this, multi-node deployments lose replay
    # entirely (the proxy is the only inbound SSE path in that shape);
    # the per-ws handler would treat every reconnect as a fresh connect
    # and silently drop events emitted during the disconnect window.
    # The query-param fallback (``?last_event_id=N``) is already
    # forwarded via the existing ``request.url.query`` propagation at
    # the top of this function — only the header needs an explicit
    # carry-over.  Header lookups in Starlette are case-insensitive.
    upstream_headers: dict[str, str] = {
        **sse_auth,
        "Accept": "text/event-stream",
        "Cache-Control": "no-store",
    }
    last_event_id_hdr = request.headers.get("last-event-id")
    if last_event_id_hdr is not None:
        upstream_headers["Last-Event-ID"] = last_event_id_hdr

    return _SSEProxyResponse(sse_client, target, upstream_headers)


# Bound pool acquisition, connection and response headers together. An established
# event stream can legitimately be silent indefinitely. A log preview can wait
# only briefly once we already know which status to send to the browser.
_SSE_OPEN_TIMEOUT_S = 15.0
_SSE_PREVIEW_TIMEOUT_S = 0.5
_SSE_RESPONSE_HEADERS = {
    "Cache-Control": "no-store",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class _SSEProxyResponse(Response):
    """Watch for disconnects from before the node request through the final browser write."""

    def __init__(self, client: httpx2.AsyncClient, target: str, headers: dict[str, str]) -> None:
        super().__init__()
        self._client = client
        self._target = target
        self._upstream_headers = headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def watch_browser() -> None:
            while True:
                if (await receive())["type"] == "http.disconnect":
                    return

        async def write(message: Message) -> None:
            # ASGI 2.4 may signal a disconnect here before receive wakes.
            try:
                await send(message)
            except OSError as exc:
                raise ClientDisconnect from exc

        # Cancel the loser once. Repeated cancellation at each await can
        # interrupt httpx2's own cleanup while unwinding a blocked read.
        async with contextlib.AsyncExitStack() as cleanup:
            try:
                async with asyncio.TaskGroup() as group:
                    relay = group.create_task(self._relay(scope, receive, write, cleanup))
                    watcher = group.create_task(watch_browser())
                    _, pending = await asyncio.wait(
                        (relay, watcher), return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in pending:
                        task.cancel()
            except* ClientDisconnect:
                pass

    async def _relay(
        self, scope: Scope, receive: Receive, send: Send, cleanup: contextlib.AsyncExitStack
    ) -> None:
        # Resolve the status before committing a 200 to EventSource. Building
        # the request can itself raise on an invalid URL.
        try:
            request = self._client.build_request(
                "GET",
                self._target,
                headers=self._upstream_headers,
                timeout=httpx2.Timeout(connect=10, read=None, write=5, pool=None),
            )
            async with asyncio.timeout(_SSE_OPEN_TIMEOUT_S):
                upstream = await self._client.send(request, stream=True)
        except (*REQUEST_FAILURES, TimeoutError):
            # A transient failure must leave EventSource free to reconnect.
            log.debug("SSE proxy stream ended for %r", self._target)
            await Response(media_type="text/event-stream", headers=_SSE_RESPONSE_HEADERS)(
                scope, receive, send
            )
            return

        # Own the response outside both tasks. A browser write can fail before
        # the iterator starts or while it is suspended at a yield.
        cleanup.push_async_callback(upstream.aclose)
        if upstream.status_code != 200:
            status = upstream.status_code
            if status in (204, 205, 304):
                # EventSource can be told to stop with 204. These statuses
                # forbid a response body, including our usual JSON error.
                await Response(status_code=status, headers={"Cache-Control": "no-store"})(
                    scope, receive, send
                )
                return
            try:
                async with asyncio.timeout(_SSE_PREVIEW_TIMEOUT_S):
                    body_preview = await bounded_stream_preview(upstream)
            except TimeoutError:
                body_preview = "<timed out>"
            log.warning(
                "proxy.sse.non_200 status=%d url=%r body=%s",
                status,
                self._target,
                body_preview,
            )
            await JSONResponse(
                {"error": f"Upstream returned status {status}"},
                status_code=status,
                headers={"Cache-Control": "no-store"},
            )(scope, receive, send)
            return

        async def raw_stream() -> AsyncGenerator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            except REQUEST_FAILURES:
                log.debug("SSE proxy stream ended for %r", self._target)

        # The outer listener already owns receive, including during idle periods.
        response = StreamingResponse(
            raw_stream(), media_type="text/event-stream", headers=_SSE_RESPONSE_HEADERS
        )
        await response.stream_response(send)


# ---------------------------------------------------------------------------
# Coordinator workstream endpoints — mounted under /v1/api/workstreams/*
# via register_session_routes + register_coord_verbs. Handler bodies stay
# named ``coordinator_*`` for now; the body-convergence follow-on lifts
# them into turnstone.core.session_routes with kind branching.
# ---------------------------------------------------------------------------


def _require_coord_mgr(request: Request) -> tuple[Any, JSONResponse | None]:
    """Resolve the coordinator manager or return a 503 with remediation.

    Returns ``(coord_mgr, None)`` on success, ``(None, JSONResponse)``
    when the coordinator subsystem isn't configured.
    """
    coord_mgr = getattr(request.app.state, "coord_mgr", None)
    if coord_mgr is None:
        # One message for every down state. The recorded cause
        # (``coord_registry_error``) can be the loader's own text, which names
        # secret reference paths, and every coordinator verb's caller reads
        # this; admins see the cause in the Models tab's replies
        # (:func:`_coord_registry_warning`) and the console log (#1359).
        msg = (
            "Coordinator subsystem not initialized. Add a model definition in the "
            "admin Models tab; if one exists, an admin can see why by pressing Sync "
            "to Nodes there, or in the console log."
        )
        return None, JSONResponse({"error": msg}, status_code=503)
    # The coordinator's model is not resolved here: every coordinator verb
    # passes this gate, and an unloaded default must not take list, open,
    # events, send or close down with it. Only a create needs the model; its
    # factory raises, and the create route answers ``model_not_loaded`` (#1359).
    return coord_mgr, None


def _require_admin_coordinator(
    request: Request, *, allow_service_bypass: bool = True
) -> JSONResponse | None:
    """Gate a coordinator endpoint on the ``admin.coordinator`` permission.

    Destructive endpoints (/restrict, /close_all_children) pass
    ``allow_service_bypass=False`` so a service-scoped caller whose
    ``user_id`` matches the coord owner still needs an explicit grant.
    """
    return require_permission(
        request, "admin.coordinator", allow_service_bypass=allow_service_bypass
    )


async def _resolve_coordinator_or_404(
    request: Request,
    coord_mgr: Any,
    ws_id: str,
) -> tuple[Any, JSONResponse | None]:
    """Resolve a coordinator workstream by id for the coord-only verbs.

    Runs :func:`_coordinator_tenant_check`, the gate the shared verbs
    (history, detail, ...) use, off the event loop, so every coordinator
    route answers the same id the same way.  Returns ``(None, 404)`` when
    the gate refuses, else ``(ws, None)``: ``ws`` is the in-memory
    ``Workstream`` when present, ``None`` when the coordinator is
    persisted but not loaded (callers may then fall through to
    ``storage`` directly or trigger lazy rehydration).
    """
    err404 = await asyncio.to_thread(_coordinator_tenant_check, request, ws_id, coord_mgr)
    if err404 is not None:
        return None, err404
    return (coord_mgr.get(ws_id) if coord_mgr is not None else None), None


def _coordinator_tenant_check(request: Request, ws_id: str, mgr: Any) -> JSONResponse | None:
    """The coordinator gate: project tenancy for every coordinator route.

    Wired onto ``coord_endpoint_config.tenant_check`` (invoked SYNC in a
    thread) so history / export / detail / set_title / send / approve / …
    all enforce it, and :func:`_resolve_coordinator_or_404` runs it for the
    coord-only verbs.  Turnstone is a trusted-team tool: ``admin.coordinator``
    gates the coordinator surface cluster-wide, so row OWNERSHIP is not
    enforced (any operator may drive any coordinator) — but a coordinator
    attached to a PRIVATE project stays confidential to its members, so a
    non-member (even an ``admin.coordinator`` holder) is 404-masked, same as
    a missing row.

    The ladder is manager-first, storage-fallback, coordinator-kind (the
    in-memory manager is the existence/kind authority; a storage row covers
    saved/closed coordinators) plus the project-visibility gate.  Everything
    that fails — unknown id, wrong kind, a private project the caller can't
    see, or a read that fails — 404-masks identically, so the surface is
    neither an existence nor a private-project oracle, during an outage too:
    an unloaded coordinator's failed row read denies just as a loaded one's
    failed project read does.  Reusing the manager-first + kind ladder also
    preserves the coord kind-isolation that :func:`make_set_title_handler`
    previously got from the ``tenant_check is None`` manager-lookup guard.
    """
    from turnstone.core.auth import WorkstreamProjectVisibility

    miss = JSONResponse({"error": "coordinator not found"}, status_code=404)
    # Use the request's configured storage (like cluster_ws_detail) — NOT
    # the global registry, which can resolve a different/auto-init'd
    # backend and evaluate the tenancy decision against the wrong DB
    # (fail-open on a missing project row).
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return miss
    ws = mgr.get(ws_id) if mgr is not None else None
    if ws is not None:
        # coord_mgr only holds coordinators, so kind is implied.
        project_id = getattr(ws, "project_id", "") or ""
        owner = ws.user_id or ""
    else:
        try:
            row = storage.get_workstream(ws_id)
        except Exception:
            log.warning("coordinator_tenant_check.storage_failed ws=%s", ws_id[:8], exc_info=True)
            return miss
        if (
            row is None
            or row.get("state") == "creating"
            or row.get("kind") != WorkstreamKind.COORDINATOR
        ):
            return miss
        project_id = row.get("project_id") or ""
        owner = row.get("user_id") or ""
    visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)
    if not visibility.ws_visible(project_id, ws_owner=owner):
        return miss
    return None


def _auth_user_id(request: Request) -> str:
    """Thin shim over :func:`turnstone.core.web_helpers.auth_user_id`.

    Kept as a module-level alias so existing call sites don't need a
    sweeping rename; the lifted helper is the canonical version
    (shared with the node side since P1.5).
    """
    from turnstone.core.web_helpers import auth_user_id

    return auth_user_id(request)


def _auth_scopes(request: Request) -> set[str]:
    auth = getattr(getattr(request, "state", None), "auth_result", None)
    return set(getattr(auth, "scopes", []) or [])


def _audit_close_coordinator(
    request: Request,
    ws_id: str,
    ws_before: Workstream | None,  # noqa: ARG001 — coord audit detail doesn't use it yet
    reason: str,  # noqa: ARG001 — coord doesn't expose close_reason yet
) -> None:
    """Record the ``coordinator.close`` audit event.

    Passed to :func:`make_close_handler` as the ``audit_emit``
    callable. ``storage`` is guaranteed non-``None`` by the lifted
    handler's upstream gate; the ``getattr`` fallback is defensive
    consistency with the rest of the storage access pattern.
    """
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    record_audit(
        storage,
        _auth_user_id(request),
        "coordinator.close",
        "workstream",
        ws_id,
        {"coord_ws_id": ws_id, "src": "coordinator"},
        request.client.host if request.client else "",
    )


def _audit_cancel_coordinator(
    request: Request,
    ws_id: str,
    ws_before: Workstream,  # noqa: ARG001 — coord audit detail doesn't use it yet
    force: bool,
) -> None:
    """Record the ``coordinator.cancel`` audit event.

    Passed to :func:`make_cancel_handler` as the ``audit_emit``
    callable. Mirrors :func:`_audit_close_coordinator`. The ``force``
    flag rides into the audit detail so an operator-driven recovery
    is distinguishable from a routine cancel.
    """
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    record_audit(
        storage,
        _auth_user_id(request),
        "coordinator.cancel",
        "workstream",
        ws_id,
        {"coord_ws_id": ws_id, "src": "coordinator", "force": force},
        request.client.host if request.client else "",
    )


def _audit_rewind_coordinator(
    request: Request,
    ws_id: str,
    ws_before: Workstream,  # noqa: ARG001 — coord audit detail keys off ws_id
    turns: int,
) -> None:
    """Record the ``conversation.rewind`` audit event for coord rewind.

    Passed to :func:`make_rewind_handler` as ``audit_emit``. The action is
    hardcoded ``conversation.rewind`` (matching interactive — there is
    deliberately no ``coordinator.rewind`` split).
    """
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    record_audit(
        storage,
        _auth_user_id(request),
        "conversation.rewind",
        "workstream",
        ws_id,
        {"coord_ws_id": ws_id, "src": "coordinator", "turns": turns},
        request.client.host if request.client else "",
    )


def _audit_retry_coordinator(
    request: Request,
    ws_id: str,
    ws_before: Workstream,  # noqa: ARG001 — coord audit detail keys off ws_id
) -> None:
    """Record the ``conversation.retry`` audit event for coord retry."""
    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    record_audit(
        storage,
        _auth_user_id(request),
        "conversation.retry",
        "workstream",
        ws_id,
        {"coord_ws_id": ws_id, "src": "coordinator"},
        request.client.host if request.client else "",
    )


def _coord_events_replay(
    ws: Workstream,
    ui: Any,
    request: Request,
) -> Iterable[dict[str, Any]]:
    """Initial SSE replay payload for coord ``events`` connections.

    Yields ``connected`` plus optional ``status``, then the pending approval
    prompt (if any) and cached LLM verdicts that fired since it surfaced. The
    shared handler resolves viewer-specific project metadata off-loop before
    invoking this callback. Without the control replay a refresh loses the
    judge chip until the operator re-invokes the action.

    Coord still skips conversation history — the dashboard fetches it
    via a separate ``GET /history`` endpoint and doesn't want a
    multi-MB inline replay on every reconnect.

    Pure read — never mutates ``ui`` / ``ws`` / ``session``.
    """
    yield from session_replay_preamble(
        ws.session,
        ui,
        project_name=request_replay_project_name(request),
    )

    # EVERY live approval cycle replays (parallel task agents can have
    # several outstanding), each card followed once by the cached LLM
    # verdicts — without this replay, a reconnecting / refreshing tab
    # sees the approve_request prompts but no judge chips, and since
    # intent_verdict only fires once per call_id (no push to a late
    # subscriber), the chips would never appear until the operator
    # re-invokes the action. Mirrors the interactive path in
    # ``turnstone/server.py`` (fresh-connect replay).
    cards_fn = getattr(ui, "pending_approval_cards", None)
    pending_cards = cards_fn() if callable(cards_fn) else []
    if pending_cards:
        yield from pending_cards
        llm_verdicts = getattr(ui, "_llm_verdicts", None)
        ws_lock = getattr(ui, "_ws_lock", None)
        if llm_verdicts and ws_lock is not None:
            with ws_lock:
                cached_verdicts = list(llm_verdicts.values())
            for v in cached_verdicts:
                yield {"type": "intent_verdict", **v}


#: How a coordinator create or reopen words a model that isn't loaded (#1359): a
#: coordinator runs on this console, on ``coordinator.model_alias`` when set.
COORDINATOR_MODEL_WORDING = ModelWording(
    noun="The coordinator model",
    host="the console",
    remedy="Ask an admin to check its definition, or to set coordinator.model_alias.",
)


async def _coord_create_validate_request(
    request: Request,
    body: dict[str, Any],
    uid: str,
    uploaded_files: list[tuple[str, str, bytes]],
) -> JSONResponse | None:
    """Per-kind pre-create gate for coord.

    Wired onto :attr:`SessionEndpointConfig.create_validate_request`
    and called by :func:`make_create_handler` after body parsing
    but before skill resolution / ``mgr.create``. The single gate is
    a 401 when the auth result resolved to an empty user id —
    coord's ``admin.coordinator`` scope check at the
    ``permission_gate`` is the primary access boundary, but a token
    that passes the scope check with ``sub=""`` would still land
    here, and ``mgr.create`` requires a non-empty ``user_id``.
    """
    if not uid:
        return JSONResponse({"error": "authentication required"}, status_code=401)
    # Project attach gate — same canonical active-runtime read rule as the
    # interactive validator. A nonexistent project_id 400s rather than
    # minting a dangling link.
    project_raw = body.get("project_id")
    attach_pid = (project_raw.strip() if isinstance(project_raw, str) else "") or ""
    if attach_pid:
        from turnstone.core.auth import ensure_project_attachable

        denied = ensure_project_attachable(uid, attach_pid)
        if denied is not None:
            status, message = denied
            return JSONResponse({"error": message}, status_code=status)
    return None


def _coord_create_build_kwargs(
    request: Request,
    body: dict[str, Any],
    uid: str,
    skill_data: dict[str, Any] | None,
    skill_id: str,
    applied_skill_version: int,
) -> dict[str, Any]:
    """Build kwargs for ``coord_mgr.create`` from a parsed coord create body.

    Coord's create still takes a smaller set than interactive's
    (no ``client_type`` / ``parent_ws_id`` / ``ws_id`` — coord ws_id
    is always server-generated and coord has no parent), but
    per-call ``model`` and ``judge_model`` overrides flow through
    here onto the coord session factory the same way they flow
    through interactive's: ConfigStore (``coordinator.model_alias``
    / ``judge.model``) sets the default; this body field overrides
    for one session.
    """
    # Use the canonical skill name from the resolved row when one was
    # found; falls back to the stripped body value (which is what the
    # validator already normalised) so the persisted skill name stays
    # whitespace-clean regardless of how the request shape changes.
    canonical_skill: str | None
    if skill_data and skill_data.get("name"):
        canonical_skill = str(skill_data["name"])
    else:
        canonical_skill = (body.get("skill") or "").strip() or None
    name = (body.get("name") or "").strip()
    # Empty / non-string / whitespace-only body fields collapse to None
    # so the factory falls back to ConfigStore defaults rather than
    # treating "" (or a hostile dict / list) as a request to override
    # with the empty alias.  The isinstance guard also keeps a
    # truthy-non-string body (e.g. ``{"model": {"url": "x"}}``) from
    # reaching ``.strip()`` and crashing into the lifted handler's
    # generic 500 path.
    model_raw = body.get("model")
    judge_raw = body.get("judge_model")
    model = (model_raw.strip() if isinstance(model_raw, str) else "") or None
    judge_model = (judge_raw.strip() if isinstance(judge_raw, str) else "") or None
    project_raw = body.get("project_id")
    project_id = (project_raw.strip() if isinstance(project_raw, str) else "") or None
    return {
        "user_id": uid,
        "name": name,
        "skill": canonical_skill,
        "skill_id": skill_id,
        "skill_version": applied_skill_version,
        "model": model,
        "judge_model": judge_model,
        "project_id": project_id,
    }


async def _coord_create_post_install(
    request: Request,
    ws: Workstream,
    body: dict[str, Any],
    uid: str,
    skill_data: dict[str, Any] | None,
    applied_skill_version: int,
    attachment_ids: list[str],
) -> dict[str, Any]:
    """Tail end of coord create: dispatch the initial message.

    Wired onto :attr:`SessionEndpointConfig.create_post_install`. When
    an ``initial_message`` is provided, dispatches via
    :meth:`CoordinatorAdapter.send`; any uploaded ``attachment_ids``
    are resolved from the buffer onto the first turn so
    the worker picks them up exactly the way interactive's
    ``post_install`` worker thread does.

    Returns ``{}`` — coord's response carries only the always-include
    parity fields populated by the factory.
    """
    import uuid as _uuid

    from turnstone.core.attachments import resolve_staged_attachments

    initial_message = (body.get("initial_message") or "").strip()
    if not initial_message:
        return {}
    coord_adapter = getattr(request.app.state, "coord_adapter", None)
    if coord_adapter is None:
        return {}

    # Resolve (peek) the staged uploads for the dispatched first turn. The
    # accepted USER journal admission atomically transfers their buffer
    # ownership; a refusal before admission leaves them staged for retry.
    send_id = _uuid.uuid4().hex
    resolved_atts: list[Any] = []
    if attachment_ids:
        resolved_atts, _ord, _drop = resolve_staged_attachments(attachment_ids, ws.id, uid)
    coord_adapter.send(
        ws.id,
        initial_message,
        attachments=resolved_atts or None,
        send_id=send_id if resolved_atts else None,
        acting_user_id=uid,
    )
    return {}


def _audit_coordinator_create(
    request: Request,
    ws: Workstream,
    body: dict[str, Any],
    uid: str,
) -> None:
    """Audit emitter for the coord ``coordinator.create`` event.

    Wired onto :func:`make_create_handler` as ``audit_emit``. Failures
    are caught + logged at ``warning`` by the factory.
    """
    from turnstone.core.audit import record_audit

    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return
    record_audit(
        storage,
        uid,
        "coordinator.create",
        "workstream",
        ws.id,
        {"coord_ws_id": ws.id, "src": "coordinator", "name": ws.name},
        request.client.host if request.client else "",
    )


def _coord_spawn_metrics(ui: Any) -> None:
    """Per-spawn counter writes for coord — mirrors interactive's pattern.

    Wired onto :attr:`SessionEndpointConfig.spawn_metrics`. Increments
    ``_ws_messages`` and resets ``_ws_turn_tool_calls`` so the rich
    ``ws_state`` cluster broadcast renders the same per-turn shape
    coord rows on the dashboard need. Console-side Prometheus runs
    through :class:`ConsoleMetrics` (lighter than the per-node collector
    — judge verdicts and routing/membership only); the interactive
    analog ``_metrics.record_message_sent()`` has no console counterpart
    yet, so this hook only owns the per-UI counter writes.
    """
    if (
        hasattr(ui, "_ws_lock")
        and hasattr(ui, "_ws_messages")
        and hasattr(ui, "_ws_turn_tool_calls")
    ):
        with ui._ws_lock:
            ui._ws_messages += 1
            ui._ws_turn_tool_calls = 0


async def coordinator_page(request: Request) -> Response:
    """GET /coordinator/{ws_id} — serve the one-pane coordinator HTML.

    The handler injects ``data-ws-id`` on the <html> tag so
    ``coordinator.js`` can read it without a separate API round-trip.
    Auth gating happens on the API endpoints the page calls — this
    handler simply serves the static template (same model as /static).
    """
    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)
    template_path = _STATIC_DIR / "coordinator" / "index.html"
    if not template_path.is_file():
        return JSONResponse({"error": "coordinator UI template missing"}, status_code=500)
    try:
        body = version_html(template_path.read_text(encoding="utf-8"))
    except OSError:
        return JSONResponse({"error": "failed to read coordinator UI template"}, status_code=500)
    # Inject the ws_id as an HTML attribute.  ws_id passed the
    # ``_VALID_WS_ID_RE`` gate above (hex only) so there's nothing
    # to HTML-escape; leave the replacement simple.
    body = body.replace("{{WS_ID}}", ws_id)
    etag = '"' + hashlib.md5(body.encode()).hexdigest()[:16] + '"'  # noqa: S324
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if request.headers.get("If-None-Match") == etag:
        return Response(status_code=304, headers=headers)
    return HTMLResponse(body, headers=headers)


_CHILDREN_PAGE_LIMIT = 200


def _coord_children_row(row: Any) -> dict[str, Any]:
    """Serialize a ``list_workstreams`` row for the /children response.

    Matches the ``list_children`` tool output shape so the tool and the UI
    endpoint agree: ``ws_id / node_id / name / state / created / updated
    / kind / parent_ws_id / skill_id / skill_version``.
    """
    try:
        m = row._mapping  # SQLAlchemy Row
    except AttributeError:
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
    return {
        "ws_id": m["ws_id"],
        "node_id": m["node_id"],
        "name": m["name"],
        "state": m["state"],
        "created": m["created"],
        "updated": m["updated"],
        "kind": m["kind"],
        "parent_ws_id": m["parent_ws_id"],
        "skill_id": m["skill_id"],
        "skill_version": m["skill_version"],
    }


async def coordinator_children(request: Request) -> JSONResponse:
    """GET /v1/api/workstreams/{ws_id}/children — list direct children.

    Returns ``{items, truncated}`` with one row per interactive workstream
    whose ``parent_ws_id`` is the coordinator.  Matches the shape of the
    ``list_children`` tool so the tree UI and the model-facing tool see
    the same rows.

    Same ownership / 404-on-mismatch / admin-bypass semantics as
    :func:`make_detail_handler`.  Reads don't audit.
    """
    from turnstone.core.web_helpers import require_storage_or_503

    err = _require_admin_coordinator(request)
    if err is not None:
        return err
    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503
    storage, err503s = require_storage_or_503(request)
    if err503s is not None:
        return err503s

    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)
    _ws, err404 = await _resolve_coordinator_or_404(request, coord_mgr, ws_id)
    if err404 is not None:
        return err404

    # Trusted-team visibility: any caller with admin.coordinator sees
    # the full child subtree.  ``user_id`` stays on each row as
    # metadata, not a filter.
    try:
        raw = await asyncio.to_thread(
            storage.list_workstreams,
            limit=_CHILDREN_PAGE_LIMIT + 1,
            parent_ws_id=ws_id,
            kind=None,
            user_id=None,
        )
    except Exception:
        correlation_id = secrets.token_hex(4)
        log.warning(
            "coordinator_children.list_failed correlation_id=%s ws_id=%s",
            correlation_id,
            ws_id[:8],
            exc_info=True,
        )
        return JSONResponse(
            {"error": f"failed to list children. correlation_id={correlation_id}"},
            status_code=500,
        )

    # Compute truncated BEFORE the coordinator-filter pass so a
    # filtered-out sentinel row doesn't mask "there's more data".
    # Fetched `_CHILDREN_PAGE_LIMIT + 1` rows above as the sentinel;
    # if the DB returned that many, there's at least one more page.
    truncated = len(raw) > _CHILDREN_PAGE_LIMIT
    items: list[dict[str, Any]] = []
    for row in raw:
        serialized = _coord_children_row(row)
        # Drop nested coordinators defensively — current schema can't
        # produce them (the interactive-side SessionManager rejects
        # kind!=interactive), but the filter keeps the tree UI contract
        # stable across schema changes.
        if serialized.get("kind") == WorkstreamKind.COORDINATOR:
            continue
        items.append(serialized)
        if len(items) >= _CHILDREN_PAGE_LIMIT:
            break
    return JSONResponse({"items": items, "truncated": truncated})


def _coordinator_metrics_payload(
    *,
    ws_id: str,
    spawns_total: int = 0,
    spawns_last_hour: int = 0,
    child_state_counts: dict[str, int] | None = None,
    judge_fallback_rate: float = 0.0,
    intent_verdicts_sample: int = 0,
) -> dict[str, Any]:
    """Build the ``coordinator_metrics`` response dict.

    One source of truth for the response shape — the DENY short-circuit
    and the happy path both call this so a new field added tomorrow
    can't appear in one branch and not the other.  Wait-tool metrics
    are always zero placeholders; the harness doesn't persist them
    yet but scrapers key on the keys being present.
    """
    return {
        "ws_id": ws_id,
        "spawns_total": spawns_total,
        "spawns_last_hour": spawns_last_hour,
        "child_state_counts": child_state_counts or {},
        "judge_fallback_rate": judge_fallback_rate,
        "intent_verdicts_sample": intent_verdicts_sample,
        "wait_completions": 0,
        "wait_timeouts": 0,
        "wait_avg_elapsed": 0.0,
    }


async def coordinator_metrics(request: Request) -> JSONResponse:
    """GET /v1/api/workstreams/{ws_id}/metrics — per-coordinator health snapshot.

    Aggregates cheap, already-persisted signals into a one-shot "is
    this coordinator healthy?" answer for operators (#16).  No new
    persistence — everything derives from ``list_workstreams``
    (children) and ``list_intent_verdicts`` (judge telemetry).

    Fields:

    - ``spawns_total`` — children ever created under this coordinator
      (closed / deleted children included; the row persists through
      close and hard-delete cascades the row out but is rare).
    - ``spawns_last_hour`` — subset of the above whose ``created``
      timestamp is within the last 3600s.
    - ``child_state_counts`` — ``{state: count}`` grouped on the live
      children's state column.  Useful for spotting a coordinator
      whose children are all stuck in ``attention`` (approval queue).
    - ``judge_fallback_rate`` — fraction of recent intent verdicts
      whose ``tier`` contained ``fallback`` — indicates the judge's
      primary path is unavailable or misconfigured.  0.0 when no
      verdicts have been recorded.
    - ``wait_completions`` / ``wait_timeouts`` / ``wait_avg_elapsed``
      — placeholders returning 0 / 0 / 0.0; these require explicit
      wait-tool instrumentation (future work — the SSE events from
      #14 carry the data live but aren't persisted yet).

    Ownership / authz: same gate as :func:`make_detail_handler` —
    404-mask rows the caller doesn't own (no existence-oracle leak).
    A read that fails answers 503 rather than zeros, which would read
    as a healthy, idle coordinator.
    """
    from turnstone.core.web_helpers import require_storage_or_503

    err = _require_admin_coordinator(request)
    if err is not None:
        return err
    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503
    storage, err503s = require_storage_or_503(request)
    if err503s is not None:
        return err503s

    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)
    _ws, err404 = await _resolve_coordinator_or_404(request, coord_mgr, ws_id)
    if err404 is not None:
        return err404

    # Children metrics derived from aggregate SQL — avoids pulling
    # every hydrated row just to group by state and filter on created
    # (#perf-1).  Two cheap queries instead of a ``list_workstreams``
    # scan up to 10k rows.
    #
    # Trusted-team visibility: aggregates run cluster-wide per the
    # unified ownership model; ``user_id`` is not a filter here.
    from datetime import UTC, datetime

    now_epoch = time.time()
    hour_ago_iso = datetime.fromtimestamp(now_epoch - 3600, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S")
    try:
        state_counts = await asyncio.to_thread(
            storage.count_workstreams_by_state,
            parent_ws_id=ws_id,
            user_id=None,
        )
        spawns_last_hour = await asyncio.to_thread(
            storage.count_workstreams_since,
            hour_ago_iso,
            parent_ws_id=ws_id,
            user_id=None,
        )
        # Intent verdicts — scoped to the coordinator itself (child
        # verdicts would require iterating every child's verdicts;
        # deferred).  Small cap (last 200) keeps this a cheap query;
        # enough to compute a meaningful rate for a busy coordinator.
        verdicts = await asyncio.to_thread(storage.list_intent_verdicts, ws_id=ws_id, limit=200)
    except Exception:
        log.warning("coordinator_metrics.read_failed ws=%s", ws_id[:8], exc_info=True)
        return JSONResponse({"error": "coordinator metrics could not be read"}, status_code=503)
    spawns_total = sum(state_counts.values())
    total_verdicts = len(verdicts)
    fallback_count = 0
    for v in verdicts:
        tier = ""
        if isinstance(v, dict):
            tier = str(v.get("tier") or "")
        else:
            try:
                tier = str(v._mapping.get("tier") or "")
            except AttributeError:
                tier = ""
        if "fallback" in tier.lower():
            fallback_count += 1
    judge_fallback_rate = round(fallback_count / total_verdicts, 3) if total_verdicts > 0 else 0.0

    return JSONResponse(
        _coordinator_metrics_payload(
            ws_id=ws_id,
            spawns_total=spawns_total,
            spawns_last_hour=spawns_last_hour,
            child_state_counts=state_counts,
            judge_fallback_rate=judge_fallback_rate,
            intent_verdicts_sample=total_verdicts,
        )
    )


_RESTRICT_MAX_TOOLS = 256
_RESTRICT_MAX_TOOL_NAME_LEN = 128
# Bounded concurrency on bulk coordinator fan-out (close_all_children,
# coordinator-cancel cascade).  Upstream coord_client calls have a 30s timeout;
# a 100-child cascade at this cap finishes in ~200s worst case,
# comfortably inside typical 300s proxy limits.
_COORD_FANOUT_MAX_CONCURRENCY = 16


def _stored_coordinator_child_ids(storage: StorageBackend, ws_id: str, owner_id: str) -> list[str]:
    """Read all published direct children without changing registry membership.

    Callers supply their request-bound storage and the coordinator's owner, which may differ
    from the acting operator. Failed reads propagate so each operation applies its own policy.
    """
    if not owner_id:
        raise ValueError("a coordinator owner is required to discover its children")
    rows = storage.list_workstreams(parent_ws_id=ws_id, user_id=owner_id, limit=None)
    return [row._mapping["ws_id"] for row in rows]


async def _fanout_on_children(
    child_ids: list[str],
    coord_client: Any,
    action: Callable[[str], Any],
    *,
    log_tag: str,
    concurrency: int = _COORD_FANOUT_MAX_CONCURRENCY,
) -> tuple[list[str], list[str], list[str]]:
    """Bounded-concurrency fan-out over a coordinator's children.

    Returns ``(ok, failed, skipped)`` — ``ok`` = action succeeded,
    ``skipped`` = upstream 404 (already gone), ``failed`` = everything
    else (dispatch errors, exceptions, non-dict returns).  Routes all
    ids to ``failed`` when ``coord_client`` is None so the operator
    sees the unexpected state rather than a silent no-op.  Callers map
    the three buckets to endpoint-specific response keys (cancelled /
    closed / ...).
    """
    ok: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    if not child_ids:
        return ok, failed, skipped
    if coord_client is None:
        return ok, list(child_ids), skipped

    sem = asyncio.Semaphore(concurrency)

    async def _one(cid: str) -> tuple[str, str]:
        async with sem:
            try:
                result = await asyncio.to_thread(action, cid)
                if not isinstance(result, dict):
                    return cid, "failed"
                if not result.get("error"):
                    return cid, "ok"
                # Stale registry entry (child row deleted) or upstream
                # 404 both mean "already gone".  Route to skipped so
                # operators can distinguish from dispatch failures.
                if result.get("status") == 404:
                    return cid, "skipped"
                # Lifted ``cancel`` returns 400 with "No session" for
                # placeholder / build-failed workstreams (the in-memory
                # row exists but its ChatSession was never constructed,
                # so there's nothing to cancel). Treat the same as
                # 404 — the child has no work to stop, not a dispatch
                # failure that should fire alerts. Pre-lift coord
                # silently no-op'd on placeholders; this keeps cascade
                # behaviour parity with the pre-lift outcome.
                # NOTE: this branch is reachable from the cancel-cascade
                # caller (``_cascade_cancel_to_children``) but unreachable
                # from the close-cascade caller (``close_all_children``):
                # ``make_close_handler``'s not-found path 404s for both
                # missing and already-closed-evicted rows and never emits a
                # 400 "No session". Kept as shared code rather than gated by
                # caller — the branch is cheap and the symmetry makes future
                # cascade verbs easier to add.
                if result.get("status") == 400 and result.get("error") == "No session":
                    return cid, "skipped"
                return cid, "failed"
            except Exception:
                log.debug("%s.child_failed ws=%s", log_tag, cid[:8], exc_info=True)
                return cid, "failed"

    outcomes = await asyncio.gather(*(_one(cid) for cid in child_ids), return_exceptions=False)
    for cid, bucket in outcomes:
        if bucket == "ok":
            ok.append(cid)
        elif bucket == "skipped":
            skipped.append(cid)
        else:
            failed.append(cid)
    return ok, failed, skipped


async def _resolve_coord_session(
    request: Request,
    *,
    allow_service_bypass: bool = True,
) -> tuple[ChatSession, StorageBackend, str, str] | JSONResponse:
    """Return ``(session, storage, user_id, ws_id)`` or a gate-failure response.

    Destructive / capability-escalating handlers pass
    ``allow_service_bypass=False`` so a service token whose ``user_id``
    matches the coord owner still needs an explicit ``admin.coordinator``
    grant — matching the treatment ``/trust`` gives its perm gate.
    """
    err = _require_admin_coordinator(request, allow_service_bypass=allow_service_bypass)
    if err is not None:
        return err
    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503
    storage, err503s = require_storage_or_503(request)
    if err503s is not None:
        return err503s
    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)
    user_id = _auth_user_id(request)
    ws, err404 = await _resolve_coordinator_or_404(request, coord_mgr, ws_id)
    if err404 is not None:
        return err404
    if ws is None or ws.session is None:
        return JSONResponse({"error": "coordinator not found"}, status_code=404)
    return ws.session, storage, user_id, ws_id


async def _emit_coord_audit(
    storage: StorageBackend,
    user_id: str,
    action: str,
    ws_id: str,
    detail: dict[str, Any],
    client_host: str,
) -> None:
    """Record a coordinator governance audit event off the event loop.

    Uses the console's dedicated audit executor when available so
    cancel-cascade bursts can't starve audit writes (and vice versa).
    Falls back to the default executor for test harnesses that don't
    wire one.
    """
    audit_exec = _audit_executor()
    loop = asyncio.get_running_loop()
    try:
        if audit_exec is not None:
            await loop.run_in_executor(
                audit_exec,
                record_audit,
                storage,
                user_id,
                action,
                "coordinator",
                ws_id,
                detail,
                client_host,
            )
        else:
            await asyncio.to_thread(
                record_audit,
                storage,
                user_id,
                action,
                "coordinator",
                ws_id,
                detail,
                client_host,
            )
    except Exception:
        log.debug("coord.audit.dispatch_failed", exc_info=True)


_audit_executor_ref: ThreadPoolExecutor | None = None


def _audit_executor() -> ThreadPoolExecutor | None:
    """Return the shared audit-writes executor, if the lifespan built one."""
    return _audit_executor_ref


def _set_audit_executor(executor: ThreadPoolExecutor | None) -> None:
    """Install or clear the process-wide audit executor (lifespan-owned)."""
    global _audit_executor_ref
    _audit_executor_ref = executor


# The slash commands a coordinator's ``/command`` route runs. The coordinator
# composer's coordSend names the same list in a regex; change both together.
_COORDINATOR_COMMANDS = frozenset({"/model"})


async def coordinator_trust(request: Request) -> JSONResponse:
    """POST /v1/api/workstreams/{ws_id}/trust — toggle trusted-session mode."""
    trust_err = require_permission(request, "coordinator.trust.send", allow_service_bypass=False)
    if trust_err is not None:
        return trust_err
    resolved = await _resolve_coord_session(request)
    if isinstance(resolved, JSONResponse):
        return resolved
    session, storage, user_id, ws_id = resolved

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    raw_send = body.get("send")
    if not isinstance(raw_send, bool):
        return JSONResponse({"error": "body must carry {'send': bool}"}, status_code=400)

    before = session.get_trust_send()
    session.set_trust_send(raw_send)
    await _emit_coord_audit(
        storage,
        user_id,
        "coordinator.trust.toggled",
        ws_id,
        {"src": "coordinator", "send_before": before, "send_after": raw_send},
        request.client.host if request.client else "",
    )
    return JSONResponse({"status": "ok", "trust_send": raw_send})


def _restrict_tool_names(
    body: dict[str, Any], key: str, known: frozenset[str], revoked: frozenset[str]
) -> frozenset[str] | JSONResponse:
    """The tool names under ``key`` in a ``/restrict`` body, trimmed, or the 400.

    A name with whitespace inside, or one that differs only in case from a tool the session knows,
    withholds nothing, so it is refused; a name no tool matches (a typo, or a tool of an MCP server
    not connected yet) is accepted, and the caller reports it back. A name in ``revoked`` passes
    as it is: an entry placed before its tool was known under another spelling must stay
    liftable.
    """
    raw = body.get(key)
    if not isinstance(raw, list) or not all(isinstance(t, str) and t for t in raw):
        return JSONResponse(
            {"error": f"{key!r} must be a list of tool names: {{'{key}': [<tool_name>, ...]}}"},
            status_code=400,
        )
    if len(raw) > _RESTRICT_MAX_TOOLS:
        return JSONResponse(
            {"error": f"{key} list exceeds {_RESTRICT_MAX_TOOLS} entries"},
            status_code=400,
        )
    if any(len(t) > _RESTRICT_MAX_TOOL_NAME_LEN for t in raw):
        return JSONResponse(
            {"error": f"tool names must be <= {_RESTRICT_MAX_TOOL_NAME_LEN} chars"},
            status_code=400,
        )
    by_folded = {name.casefold(): name for name in known}
    names: set[str] = set()
    for raw_name in raw:
        name = raw_name.strip()
        if name in revoked:
            names.add(name)
            continue
        if not name or any(ch.isspace() for ch in name):
            return JSONResponse(
                {"error": f"tool names may not be blank or contain whitespace: {raw_name!r}"},
                status_code=400,
            )
        if name not in known and name.casefold() in by_folded:
            suggestion = by_folded[name.casefold()]
            return JSONResponse(
                {"error": f"no tool is named {name!r}; did you mean {suggestion!r}?"},
                status_code=400,
            )
        names.add(name)
    return frozenset(names)


async def coordinator_restrict(request: Request) -> JSONResponse:
    """POST /v1/api/workstreams/{ws_id}/restrict — revoke or restore tool access mid-session.

    The body carries exactly one of ``revoke`` and ``restore``. The revoked set is saved with the
    workstream, so a rebuild keeps it. Each change takes effect in the safe direction first: a
    revoke applies to the running session, then is saved (a failed save answers 503: active here,
    lost on a rebuild); a restore is saved, then lifted (a failed save answers 503 and lifts
    nothing). Names no tool matches are applied and listed back in ``unknown_tools``.
    """
    resolved = await _resolve_coord_session(request, allow_service_bypass=False)
    if isinstance(resolved, JSONResponse):
        return resolved
    _session, storage, user_id, ws_id = resolved
    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503  # pragma: no cover — _resolve_coord_session already gated this

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    has_revoke = body.get("revoke") is not None
    if has_revoke == (body.get("restore") is not None):
        return JSONResponse(
            {"error": "body must carry exactly one of {'revoke': [...]} or {'restore': [...]}"},
            status_code=400,
        )
    key = "revoke" if has_revoke else "restore"

    def change() -> JSONResponse | tuple[frozenset[str], frozenset[str], frozenset[str], str]:
        # On the workstream's lifecycle lane, which an open holds until its rebuild has applied
        # the saved set. A session is reachable before that; a save taken from it would write
        # its still-empty set over the saved one.
        with coord_mgr.settled(ws_id) as slot:
            if slot is None:
                return JSONResponse({"error": "coordinator not found"}, status_code=404)
            session = slot.session
            known = session.known_tool_names()
            names = _restrict_tool_names(
                body, key, known, frozenset() if has_revoke else session.get_revoked_tools()
            )
            if isinstance(names, JSONResponse):
                return names
            refusal = ""
            if has_revoke:
                session.revoke_tools(names)
                try:
                    session.save_revoked_tools()
                except Exception:
                    log.warning("coordinator.restrict.save_failed ws=%s", ws_id[:8], exc_info=True)
                    refusal = (
                        "The restriction is active for the running session but was not saved: "
                        "it will not survive a rebuild (a console restart, or a close and "
                        "reopen). Retry to save it."
                    )
            else:
                try:
                    session.restore_tools(names)
                except Exception:
                    log.warning(
                        "coordinator.restrict.restore_save_failed ws=%s", ws_id[:8], exc_info=True
                    )
                    refusal = "Nothing was lifted: the change could not be saved. Retry shortly."
            return names, names - known, session.get_revoked_tools(), refusal

    changed = await asyncio.to_thread(change)
    if isinstance(changed, JSONResponse):
        return changed
    names, unknown, after, refusal = changed
    await _emit_coord_audit(
        storage,
        user_id,
        "coordinator.restricted",
        ws_id,
        {
            "src": "coordinator",
            "revoked": sorted(names) if has_revoke else [],
            "restored": [] if has_revoke else sorted(names),
            "revoked_total": sorted(after),
            "saved": not refusal,
        },
        request.client.host if request.client else "",
    )
    answer = {"revoked_tools": sorted(after), "unknown_tools": sorted(unknown)}
    if refusal:
        return JSONResponse({"error": refusal, **answer}, status_code=503)
    return JSONResponse({"status": "ok", **answer})


async def _cascade_cancel_to_children(
    request: Request, ws_id: str, ws: Any
) -> BackgroundTask | None:
    """Fan a coordinator's cancel out to its direct children.

    Wired into the coordinator cancel handler via ``post_cancel`` so that
    cancelling a coordinator propagates down its spawned subtree — the
    cancellation appendix's "cancel flows down the subtree."  The
    coordinator's own session is already cancelled by ``make_cancel_handler``
    before this runs; here we authorize and snapshot the registry plus the
    stored children, then hand the per-child fan-out back as a ``BackgroundTask``.

    Returns a ``BackgroundTask`` (run AFTER the 200 is sent) or ``None``.
    Returning it rather than awaiting it inline is the "trigger, not drain"
    contract: the owner's cancel response is never blocked on the child HTTP
    round-trips (which can each hit a 30s timeout under a 16-wide semaphore).
    Each child cancel is itself cooperative; we do not wait on the subtree
    reaching a terminal state.  Children are one level deep today (a
    coordinator spawns only interactive leaves), so the direct-child fan-out
    is the whole subtree.

    Authorization: the destructive subtree cancel is gated at
    ``allow_service_bypass=False`` — matching the bar the removed
    ``stop_cascade`` held and that ``/restrict`` / ``/close_all_children``
    still use.  A plain cancel by an under-privileged service token still
    cancels the coordinator's own turn (the handler already did that) but does
    NOT cascade.
    """
    if _require_admin_coordinator(request, allow_service_bypass=False) is not None:
        log.debug("coordinator.cancel_cascade.skipped_unauthorized ws=%s", ws_id[:8])
        return None
    coord_adapter = getattr(request.app.state, "coord_adapter", None)
    if coord_adapter is None:
        return None
    child_ids = await asyncio.to_thread(coord_adapter.registered_children_snapshot, ws_id)

    storage, _storage_err = require_storage_or_503(request)
    coord_user_id = ws.user_id
    children_unreadable = storage is None or not coord_user_id
    if not children_unreadable:
        try:
            stored_child_ids = await asyncio.to_thread(
                _stored_coordinator_child_ids, storage, ws_id, coord_user_id
            )
            # The query excludes creating reservations, but includes every published
            # state. Keep this union local: seeding the registry would consume a
            # delayed ws_created event before it could announce the child to the UI.
            child_ids = sorted(set(child_ids).union(stored_child_ids))
        except Exception:
            # The known registry targets remain useful when this read fails. Each
            # cancel still checks current ownership; never bypass that storage read.
            children_unreadable = True
            log.warning(
                "coordinator.cancel_cascade.storage_read_failed ws=%s", ws_id[:8], exc_info=True
            )
    if children_unreadable:
        log.warning("coordinator.cancel_cascade.children_unreadable ws=%s", ws_id[:8])
    if not child_ids and not children_unreadable:
        return None
    session = getattr(ws, "session", None)
    coord_client: Any = getattr(session, "_coord_client", None) if session is not None else None
    if coord_client is None and not children_unreadable:
        return None
    # Capture the audit inputs now, while the request is fresh — the task
    # below runs after the response is sent.
    user_id = _auth_user_id(request)
    client_host = request.client.host if request.client else ""

    async def _run_cascade() -> None:
        ok, failed, skipped = await _fanout_on_children(
            child_ids,
            coord_client,
            lambda cid: coord_client.cancel(cid),
            log_tag="coordinator_cancel_cascade",
        )
        # Restore the per-child forensic record the removed stop_cascade
        # wrote (the coordinator's own cancel is audited separately).
        if storage is not None:
            detail: dict[str, Any] = {
                "src": "coordinator",
                "cancelled": ok,
                "failed": failed,
                "skipped": skipped,
            }
            if children_unreadable:
                detail["error"] = "the coordinator's children could not be read"
            await _emit_coord_audit(
                storage,
                user_id,
                "coordinator.cancel_cascaded",
                ws_id,
                detail,
                client_host,
            )
        log.info(
            "coordinator.cancel_cascaded ws=%s cancelled=%d failed=%d skipped=%d",
            ws_id[:8],
            len(ok),
            len(failed),
            len(skipped),
        )

    return BackgroundTask(_run_cascade)


_CLOSE_ALL_CHILDREN_MAX_REASON_LEN = 512


async def coordinator_close_all_children(request: Request) -> JSONResponse:
    """POST /v1/api/workstreams/{ws_id}/close_all_children — soft-close the direct children.

    Combines registered children with a fresh stored-child snapshot, then dispatches through
    ``_fanout_on_children`` and returns ``{closed, failed, skipped}``. Discovery failures return
    503 before any close is sent. Soft-close only: this does not recurse into grandchildren.
    """
    resolved = await _resolve_coord_session(request, allow_service_bypass=False)
    if isinstance(resolved, JSONResponse):
        return resolved
    session, storage, user_id, ws_id = resolved

    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503  # pragma: no cover — _resolve_coord_session already gated this
    coord_adapter = getattr(request.app.state, "coord_adapter", None)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    raw_reason = body.get("reason", "")
    if raw_reason is not None and not isinstance(raw_reason, str):
        return JSONResponse(
            {"error": "reason must be a string"},
            status_code=400,
        )
    reason = (raw_reason or "").strip()
    if len(reason) > _CLOSE_ALL_CHILDREN_MAX_REASON_LEN:
        return JSONResponse(
            {"error": f"reason exceeds {_CLOSE_ALL_CHILDREN_MAX_REASON_LEN} chars"},
            status_code=400,
        )

    try:
        coord_ws = coord_mgr.get(ws_id)
        if coord_ws is None or coord_adapter is None:
            raise RuntimeError("coordinator child discovery is unavailable")
        child_ids = await asyncio.to_thread(coord_adapter.registered_children_snapshot, ws_id)
        stored_child_ids = await asyncio.to_thread(
            _stored_coordinator_child_ids, storage, ws_id, coord_ws.user_id
        )
        # Keep discovery local so delayed creation events can still announce their children.
        child_ids = sorted(set(child_ids).union(stored_child_ids))
    except Exception:
        log.warning(
            "coordinator.close_all_children.children_unreadable ws=%s", ws_id[:8], exc_info=True
        )
        return JSONResponse(
            {
                "error": (
                    "the coordinator's children could not be read, so none was "
                    "closed; retry after storage recovers"
                )
            },
            status_code=503,
        )

    coord_client: Any = getattr(session, "_coord_client", None)
    closed, failed, skipped = await _fanout_on_children(
        child_ids,
        coord_client,
        lambda cid: coord_client.close_workstream(cid, reason),
        log_tag="coordinator_close_all_children",
    )

    await _emit_coord_audit(
        storage,
        user_id,
        "coordinator.closed_all_children",
        ws_id,
        {
            "src": "coordinator",
            "reason": reason,
            "closed": closed,
            "failed": failed,
            "skipped": skipped,
        },
        request.client.host if request.client else "",
    )
    return JSONResponse(
        {
            "status": "ok",
            "closed": closed,
            "failed": failed,
            "skipped": skipped,
        }
    )


async def coordinator_tasks(request: Request) -> JSONResponse:
    """GET /v1/api/workstreams/{ws_id}/tasks — read task list envelope.

    Returns ``{"version": 1, "tasks": [...]}`` — the same shape the
    ``tasks(action="list")`` tool returns (less the list-tool's
    client-side 200-row slice; the UI handles its own pagination).

    Corrupt envelopes return an empty list for UI resilience.  A failed
    storage read answers 503 instead, so the pane keeps the list it last
    rendered rather than showing an empty one.  The ``tasks`` tool
    remains the authoritative write path; it surfaces corruption errors
    to the model on mutation attempts and a failed read on every action.
    """
    from turnstone.core.web_helpers import require_storage_or_503

    err = _require_admin_coordinator(request)
    if err is not None:
        return err
    coord_mgr, err503 = _require_coord_mgr(request)
    if err503 is not None:
        return err503
    storage, err503s = require_storage_or_503(request)
    if err503s is not None:
        return err503s

    ws_id = request.path_params.get("ws_id", "")
    if not _VALID_WS_ID_RE.match(ws_id):
        return JSONResponse({"error": "invalid ws_id"}, status_code=400)
    _ws, err404 = await _resolve_coordinator_or_404(request, coord_mgr, ws_id)
    if err404 is not None:
        return err404

    try:
        envelope, _corrupt = await asyncio.to_thread(load_task_envelope, storage, ws_id)
    except Exception:
        log.warning("coordinator.tasks_read_failed ws_id=%s", ws_id[:8], exc_info=True)
        return JSONResponse({"error": "task list could not be read"}, status_code=503)
    envelope = _sanitize_task_envelope_for_display(envelope)
    return JSONResponse(envelope)


def _sanitize_task_envelope_for_display(envelope: dict[str, Any]) -> dict[str, Any]:
    """Sanitise the operator-facing copy of a task envelope.

    ``title`` and ``note`` are model-authored free text and this response
    feeds the operator's tasks pane, so a bidi override or zero-width run
    could make the pane display an ask in an order different from the one
    stored — on a ``needs_user`` row, the one the operator acts on.

    Sanitising happens at each operator-facing render (here, the nudge
    card's producer, the approval preview) rather than at the write:
    storing the sanitised form would rewrite the model's planning text
    under it, which is the mutation the reject-don't-truncate rule
    forbids.  Storage stays verbatim, so the model reads back what it
    sent through ``tasks(action='list')``.

    ``sanitize_display`` — not ``sanitize_name`` — is the sanitiser on
    this path, so what it removes is exactly the invisible class:
    control chars (including newlines, which would ragged the pane's
    rows), bidi overrides, zero-width runs and tag chars.  Angle
    brackets are KEPT here, because this response IS the operator's view
    of storage and deleting them turned a stored "cut p99 latency to
    <200ms" into "...to 200ms" — the constraint inverted on the pane
    while ``tasks(action='list')`` showed the model the original.  The
    model-facing nudge body keeps the bracket-deleting sanitiser; see
    ``metacognition.sanitize_display``.

    Ragged-row coercion goes through ``metacognition.field_str`` — the
    same single coercion point the nudge card's producer uses — so the
    two operator-facing surfaces cannot disagree on a ragged row (the
    previous ``str(x or "")`` mapped ``0``/``False`` to ``""`` while the
    card rendered ``"0"``).  ``status`` is coerced too, which keeps a
    falsy-but-real value (``0``/``False``) out of the FE's
    ``task.status || "pending"`` fallback — but ``field_str(None)`` is
    the falsy ``""``, so a null/absent status still hits that fallback:
    the row renders a ``pending`` chip on the pane while the idle-tasks
    nudge (whose ``_open_tasks`` coerces the same way and drops the
    row) is blind to it.  Accepted ragged-row residual, same
    hand-edited-envelope class as ``created``/``updated`` below;
    server-side normalisation is deferred.  ``id``/``child_ws_id`` are
    coerced for contract compliance (``CoordinatorTaskInfo`` publishes
    them as required strings while this handler returns unvalidated
    JSON).
    ``child_ws_id`` is additionally SANITISED where ``id`` is not: the
    id is server-minted (``tsk_`` + hex), while ``child_ws_id`` is
    whatever the model passed, so it carries the same steering risk as
    ``title``/``note`` and renders on the same pane.
    ``created``/``updated`` stay uncoerced — accepted residual under the
    same contract caveat.

    Rows that are not dicts pass through untouched — the envelope is a
    JSON blob and ``load_task_envelope`` shape-checks only its top level.
    """
    rows = envelope.get("tasks")
    if not isinstance(rows, list):
        return envelope
    clean: list[Any] = []
    for row in rows:
        if not isinstance(row, dict):
            clean.append(row)
            continue
        row = {
            **row,
            "id": field_str(row.get("id")),
            "title": sanitize_display(field_str(row.get("title"))),
            "status": field_str(row.get("status")),
            "child_ws_id": sanitize_display(field_str(row.get("child_ws_id"))),
        }
        if "note" in row:
            row["note"] = sanitize_display(field_str(row.get("note")))
        clean.append(row)
    return {**envelope, "tasks": clean}


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


_PROBE_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_PROBE_TIMEOUT_SECONDS = 2.0


def _probe_candidate_url(services: list[dict[str, Any]] | None) -> tuple[str, str]:
    """Pick the first service-registry entry usable as a scope-probe target.

    Returns ``(url, service_id)`` or ``("", "")`` when nothing is usable.
    The URL must carry an ``http``/``https`` scheme and a non-link-local
    host; the service-registry integrity is the primary defense, but
    the scheme + host filter here is defense-in-depth so a poisoned
    entry can't redirect the probe to a cloud metadata endpoint.
    """
    for svc in services or []:
        raw_url = (svc.get("url") or "").rstrip("/")
        nid = svc.get("service_id") or ""
        if not raw_url or not nid:
            continue
        try:
            parsed = urllib.parse.urlparse(raw_url)
        except ValueError:
            continue
        if parsed.scheme not in _PROBE_ALLOWED_SCHEMES:
            continue
        host = (parsed.hostname or "").lower()
        # Cheap, DNS-free rejection of an entry that NAMES a bad address. A
        # poisoned registry pointing straight at cloud metadata is refused here
        # without touching the resolver, so selection stays pure and console
        # startup does no I/O; a hostname that RESOLVES somewhere bad is caught
        # by _probe_url_is_safe, off the event loop, before the request.
        if not host or _names_never_allowed_address(host):
            continue
        return raw_url, nid
    return "", ""


def _names_never_allowed_address(host: str) -> bool:
    """True when *host* is an IP literal in the never-allowed lane. No DNS."""
    import ipaddress

    from turnstone.core.ip_classify import AddressLane, classify_address

    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False  # a name, not a literal — resolved later by the caller
    return classify_address(addr) is AddressLane.NEVER


def _probe_url_is_safe(url: str) -> bool:
    """True when *url* resolves entirely outside the never-allowed lane.

    Blocking: the caller runs it off the event loop under a deadline.  Uses the
    same screen as the fetch tools rather than a private copy, so a new lane or
    a new metadata prefix reaches this guard automatically.

    Fails CLOSED.  The probe sends ``Authorization: Bearer <collector token>``,
    so a registry entry that SERVFAILs here and resolves at request time must
    not be probed.  Note this bounds the DAMAGE, not the audience: any
    resolvable public host in the registry still receives that token, which is
    a property of the registry being trusted input, not of this check.
    """
    from turnstone.core.ip_classify import AddressLane
    from turnstone.core.web import screen_url

    return screen_url(url).lane is not AddressLane.NEVER


_PROBE_RESOLVE_TIMEOUT_SECONDS = 2.0


async def _first_safe_candidate(services: list[dict[str, Any]] | None) -> tuple[str, str, int]:
    """Return the first registry entry that passes the safety screen.

    Returns ``(url, node_id, refused)``.  ``refused`` counts entries that were
    selectable but screened out, so the caller can tell "registry is malformed"
    (an operator-actionable alarm) from "the entries are fine, none is reachable
    right now" — logging the former for the latter sends operators to audit a
    healthy registry.

    Walks the WHOLE registry rather than a fixed prefix: capping the walk meant
    a cluster whose first few entries were briefly unresolvable skipped the boot
    check entirely and still raised the malformed alarm.

    Each resolution runs off the event loop under a deadline, because this is
    awaited before the console lifespan yields and ``getaddrinfo`` has no
    timeout of its own.  A deadline bounds the AWAIT, not the work — the thread
    stays parked until the resolver gives up — so a timeout stops the walk
    rather than starting another one, keeping at most one thread parked on the
    shared executor.
    """
    remaining = list(services or [])
    refused = 0
    while True:
        url, nid = _probe_candidate_url(remaining)
        if not url:
            return "", "", refused
        remaining = [s for s in remaining if s.get("service_id") != nid]
        try:
            async with asyncio.timeout(_PROBE_RESOLVE_TIMEOUT_SECONDS):
                safe = await asyncio.to_thread(_probe_url_is_safe, url)
        except TimeoutError:
            log.warning("collector_scope_probe.resolver_timeout node=%s", nid)
            return "", "", refused + 1
        if safe:
            return url, nid, refused
        refused += 1
        log.warning("collector_scope_probe.candidate_refused node=%s", nid)


async def _verify_collector_service_scope(app: Starlette, client: httpx2.AsyncClient) -> None:
    """Probe one upstream node to confirm the collector token's scopes.

    The console's :class:`ClusterCollector` authenticates to upstream
    nodes' ``/v1/api/events/global`` SSE endpoint, which is hard-gated
    on the ``service`` scope.  A collector token missing that scope
    silently 403s on every SSE connect and the cluster dashboard
    renders empty; this probe surfaces the drift at boot.

    Probes with ``expected_node_id=_scope-probe_`` so the upstream
    returns 409 (identity mismatch) immediately — a 409 means the
    scope gate was passed.  Any other 4xx = configuration drift:
    ``app.state.collector_scope_error`` is set non-empty, ``log.error``
    fires, and the cluster-snapshot endpoints return 503 with a
    remediation hint so the operator sees the problem in the first
    failing UI load instead of days later.

    Transient failures (network errors, 5xx, no nodes discovered yet)
    are logged at info/warning and do NOT refuse to serve — they
    can't be distinguished from legitimate "cluster is coming up"
    states.
    """
    storage = getattr(app.state, "auth_storage", None)
    token_mgr = getattr(app.state, "collector_token_mgr", None)
    if storage is None or token_mgr is None:
        log.info("collector_scope_probe.skipped reason=storage_or_token_missing")
        return
    # list_services is blocking DB I/O — offload so a slow / Postgres
    # backend doesn't stall the event loop during the probe window.
    try:
        services = await asyncio.to_thread(storage.list_services, "server", max_age_seconds=120)
    except Exception:
        # Storage-backend drift is itself a class of configuration
        # error worth surfacing — the original silent-skip here hid
        # exactly the kind of failure the probe was added to catch.
        log.warning(
            "collector_scope_probe.service_registry_unavailable",
            exc_info=True,
        )
        return
    probe_url, probe_node, refused = await _first_safe_candidate(services)
    if not probe_url:
        # Three distinct states, three distinct log lines: an empty registry is
        # normal pre-discovery, entries that screened out are a reachability
        # problem, and entries that could not even be selected are the
        # operator-actionable drift the malformed alarm is for.
        if refused:
            log.warning(
                "collector_scope_probe.no_reachable_candidate count=%d refused=%d",
                len(services or []),
                refused,
            )
        elif services:
            log.warning(
                "collector_scope_probe.registry_malformed count=%d",
                len(services),
            )
        else:
            log.info("collector_scope_probe.skipped reason=no_nodes_registered")
        return
    headers = {"Authorization": f"Bearer {token_mgr.token}"}
    probe_target = f"{probe_url}/v1/api/events/global"
    try:
        resp = await client.get(
            probe_target,
            params={"expected_node_id": "_scope-probe_"},
            headers=headers,
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except (*REQUEST_FAILURES, TimeoutError) as exc:
        log.warning(
            "collector_scope_probe.transient_error node=%s url=%s — %s",
            probe_node,
            probe_target,
            exc,
        )
        return
    status = resp.status_code
    if status == 409:
        # Identity mismatch is expected — it means the scope gate was
        # accepted and the handler got as far as the node_id check.
        log.info("collector_scope_probe.ok node=%s url=%s", probe_node, probe_target)
        return
    body_preview = bounded_body_preview(resp.content)
    if 400 <= status < 500:
        # 403 = missing ``service`` scope on the collector token; 401 =
        # JWT rejected outright (secret mismatch / audience drift).
        # Either way refuse to serve the dashboard until the operator
        # fixes it.  Upstream body is attacker-controllable so we
        # delimit it explicitly in the 503 error text; the preview
        # already passed through the control-char scrub in
        # bounded_body_preview.
        app.state.collector_scope_error = (
            f"collector token rejected by {probe_node} ({probe_target}): "
            f"HTTP {status} — upstream_body=<<<{body_preview}>>>. "
            "The collector's ServiceTokenManager scopes must include "
            "'service' and the JWT audience must match what upstream "
            "enforces."
        )
        log.error(
            "collector_scope_probe.drift node=%s url=%s status=%d — %s",
            probe_node,
            probe_target,
            status,
            body_preview,
        )
        return
    # 5xx / unexpected: likely a transient upstream problem rather
    # than our configuration — warn but don't refuse to serve.
    log.warning(
        "collector_scope_probe.unexpected_status node=%s url=%s status=%d — %s",
        probe_node,
        probe_target,
        status,
        body_preview,
    )


def _coord_idle_cleanup_thread(
    mgr: SessionManager,
    timeout_sec: float,
    stop_event: threading.Event | None = None,
    min_sweep_interval: float = 5.0,
    wake_event: threading.Event | None = None,
) -> None:
    """Run coordinator idle eviction plus hidden-create recovery.

    Mirrors the regular server's ``_idle_cleanup_thread`` (turnstone/server.py)
    but skips the rate-limiter / global-queue arms — the console doesn't have
    those.  ``mgr.close_idle`` does the work: closes loaded IDLE rows AND
    bulk-closes DB rows of this kind whose ``updated`` is past the cutoff
    and which aren't currently loaded.  The latter pass catches coords left
    behind by prior console process incarnations.

    Runs an initial sweep BEFORE the first wait so cold-start orphans are
    reaped immediately. A short tick also reconciles due accepted-row writes.
    ``timeout_sec == 0`` disables ordinary idle eviction, but both persistence
    and provisional-create recovery remain active at their independent
    cadences.

    When idle eviction is enabled, the wait subscribes to manager state and a
    transition can request the next idle sweep early. The persistence tick does
    not accelerate those idle/orphan storage scans.

    ``min_sweep_interval`` is the hard floor between successive
    ``close_idle`` calls (default 5 s) — without it, sustained
    state-change activity (each turn typically fires
    thinking/running/attention/idle on the coord SessionManager) would
    cause every ``tick_now.set`` mid-sweep to leave the next ``wait``
    returning immediately, and the loop would tight-spin ``close_idle``
    at the rate of its own DB latency (~20-50 calls/sec). The floor
    bounds DB-call traffic at ``1 / min_sweep_interval`` per second
    under any external activity while still letting a quiet system
    fire on every state-change wake-up. Tests inject 0.0 to keep the
    suite fast.

    Default 5 s is a 6x improvement on the pre-refactor fixed 30 s
    cadence while bounding DB-call traffic at ~0.2 calls/sec under
    sustained activity — an order of magnitude below ``close_idle``'s
    DB-latency budget, but tight enough that idle-row reaping still
    feels prompt to a human watching the sidebar.  Tunable post-merge
    if profiling shows close_idle latency dominates the cadence.

    ``stop_event`` is the lifecycle shutdown signal and ``wake_event`` is the
    shared state-change/shutdown wake path. Lifecycle owners set both so an
    idle-enabled thread exits immediately.
    """
    from turnstone.core.session_manager import (
        PERSISTENCE_RECONCILE_INTERVAL_SECONDS,
        STALE_CREATE_GRACE_SECONDS,
        STALE_CREATE_SWEEP_INTERVAL_SECONDS,
    )

    idle_enabled = timeout_sec > 0
    lifecycle_check_every = (
        min(STALE_CREATE_SWEEP_INTERVAL_SECONDS, timeout_sec / 4)
        if idle_enabled
        else float(STALE_CREATE_SWEEP_INTERVAL_SECONDS)
    )
    check_every = min(PERSISTENCE_RECONCILE_INTERVAL_SECONDS, lifecycle_check_every)
    tick_now = wake_event if wake_event is not None else threading.Event()

    def _on_state_change(_ws_id: str, _state: Any) -> None:
        # Any workstream state-change resets the idle clock for that
        # ws AND may make a different ws newly-eligible (close-idle
        # pass 2 evaluates DB rows by timestamp).  Cheap signal, full
        # re-evaluation deferred to the next loop iteration.
        tick_now.set()

    if idle_enabled:
        mgr.subscribe_to_state(_on_state_change)

    last_create_sweep_at: float | None = None

    def _sweep(*, initial: bool = False) -> None:
        nonlocal last_create_sweep_at
        if idle_enabled:
            try:
                mgr.close_idle(timeout_sec)
            except Exception:
                log.debug("console.coord_idle_cleanup_failed", exc_info=True)
        now = time.monotonic()
        if (
            initial
            or last_create_sweep_at is None
            or now - last_create_sweep_at >= STALE_CREATE_SWEEP_INTERVAL_SECONDS
        ):
            # State changes may wake ordinary idle eviction every few seconds;
            # hidden-create GC retains its independent five-minute cadence.
            last_create_sweep_at = now
            try:
                mgr.reap_stale_creating_reservations(STALE_CREATE_GRACE_SECONDS)
            except Exception:
                log.debug("console.coord_stale_create_cleanup_failed", exc_info=True)

    try:
        try:
            mgr.reconcile_unresolved_persistence()
        except Exception:
            log.debug("console.coord_persistence_reconcile_initial_failed", exc_info=True)
        # Initial sweep — runs once before entering the wait loop.
        # ``tick_now`` is intentionally not cleared here: any
        # state-change event that arrives between subscribe and the
        # first ``wait`` should fire close_idle immediately, not be
        # discarded.
        _sweep(initial=True)
        last_sweep_at = time.monotonic()
        early_sweep_requested = False
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            if idle_enabled:
                if tick_now.wait(check_every):
                    early_sweep_requested = True
            elif stop_event is not None:
                stop_event.wait(check_every)
            else:
                time.sleep(check_every)
            if stop_event is not None and stop_event.is_set():
                return
            tick_now.clear()
            try:
                mgr.reconcile_unresolved_persistence()
            except Exception:
                log.debug("console.coord_persistence_reconcile_failed", exc_info=True)
            # Persistence repair has a one-second heartbeat, but expensive
            # close-idle/orphan scans retain their original heartbeat and
            # state-wake floor. Keep an early request latched instead of
            # sleeping through persistence ticks during the cooldown.
            since_last = time.monotonic() - last_sweep_at
            heartbeat_due = since_last >= lifecycle_check_every
            early_due = idle_enabled and early_sweep_requested and since_last >= min_sweep_interval
            if not heartbeat_due and not early_due:
                continue
            _sweep()
            last_sweep_at = time.monotonic()
            early_sweep_requested = False
    finally:
        if idle_enabled:
            mgr.unsubscribe_from_state(_on_state_change)


# Guards concurrent attempts to bootstrap the coord subsystem from the
# admin model-CRUD path on a freshly-installed console (no model rows at
# boot ⇒ lifespan deferred the build).  Two simultaneous create-model
# requests would otherwise both see ``coord_mgr is None`` and race to
# attach two SessionManagers, two idle observers, etc., with the second
# silently overwriting the first's app.state attrs while the first's
# StateWriter / cleanup threads kept running detached.
_COORD_BOOTSTRAP_LOCK = threading.Lock()


def _bootstrap_coord_subsystem(
    app: Starlette,
    storage: Any,
    config_store: Any,
    coord_registry: Any,
) -> None:
    """Build the console-side coord subsystem (manager, adapter, idle
    observer, idle-nudge watcher, child-event fan-out, optional cleanup
    thread) and stamp the resulting handles on ``app.state``.

    Shared between the lifespan startup path (when the console boots
    with at least one model row in the DB) and the admin model-CRUD
    path (when the operator adds the first row to a freshly-installed
    console at runtime — no restart required).
    """
    from turnstone.console.coordinator_adapter import CoordinatorAdapter
    from turnstone.console.coordinator_client import (
        CoordinatorClient,
        CoordinatorTokenManager,
    )
    from turnstone.console.coordinator_idle_observer import (
        CoordinatorIdleObserver,
    )
    from turnstone.console.coordinator_ui import ConsoleCoordinatorUI
    from turnstone.console.session_factory import build_console_session_factory
    from turnstone.core.idle_nudge_watcher import install_idle_nudge_watcher
    from turnstone.core.session_manager import SessionManager
    from turnstone.core.state_writer import StateWriter

    jwt_secret: str = getattr(app.state, "jwt_secret", "")
    console_bind_url: str = getattr(app.state, "console_url", "") or "http://127.0.0.1:8001"

    def _ui_factory(ws: Workstream) -> ConsoleCoordinatorUI:
        return ConsoleCoordinatorUI(ws_id=ws.id, user_id=ws.user_id or "")

    def _coord_client_factory(ws_id: str, user_id: str) -> CoordinatorClient:
        # No empty-uid fallback: CoordinatorTokenManager's contract is
        # "sub — the coordinator's real creator user_id", and
        # ChatSession.__init__ refuses to construct an anonymous
        # coordinator before any token is minted (minting is lazy).
        # Masking an empty uid as a phantom principal here would hand
        # a read/write/approve + admin.coordinator token to a user
        # that doesn't exist and persist its children under that name.
        ttl = int(config_store.get("coordinator.session_jwt_ttl_seconds"))
        tm = CoordinatorTokenManager(
            user_id=user_id,
            scopes=frozenset({"read", "write", "approve"}),
            permissions=frozenset({"admin.coordinator"}),
            secret=jwt_secret,
            coord_ws_id=ws_id,
            ttl_seconds=ttl,
        )

        def _token_factory() -> str:
            return tm.token

        # ``coord_adapter`` is bound later in this same
        # ``_bootstrap_coord_subsystem`` call, after the adapter and
        # manager are constructed but before any session is created
        # — so this factory is *defined* before the adapter exists but
        # only ever *called* after it does.  The free-variable lookup
        # at call time resolves to the adapter built in this same
        # bootstrap pass, giving the client a handle to the in-process
        # wakeup bus the dispatch sink notifies on every child
        # state-change event.
        return CoordinatorClient(
            console_base_url=console_bind_url,
            storage=storage,
            token_factory=_token_factory,
            coord_ws_id=ws_id,
            user_id=user_id,
            child_event_bus=coord_adapter.child_event_bus,
        )

    # Resolve the idle timeout before starting the subsystem's threads. A failed read must raise:
    # as 0 it would turn off idle cleanup, the only thing that unloads idle coordinators.
    idle_minutes = int(config_store.get("server.workstream_idle_timeout"))

    # Build phase: construct everything as locals.  No ``app.state``
    # writes here so a concurrent dashboard request running through
    # :func:`_require_coord_mgr` cannot observe a partially-wired
    # subsystem (``coord_mgr`` set without ``coord_registry`` would
    # otherwise surface a misleading "Restart the console" 503 during
    # the bootstrap window).
    coord_factory = build_console_session_factory(
        registry=coord_registry,
        config_store=config_store,
        node_id="console",
        coord_client_factory=_coord_client_factory,
        # Getter, not the instance: the console MCP ensure-helper can
        # (re)construct the manager after this bootstrap (#725).
        mcp_client_getter=lambda: getattr(app.state, "mcp_client", None),
        model_token_client_getter=lambda: get_model_token_client(app.state),
    )
    coord_adapter = CoordinatorAdapter(
        collector=app.state.collector,
        ui_factory=_ui_factory,
        session_factory=coord_factory,
    )
    coord_state_writer = StateWriter(storage)
    coord_mgr = SessionManager(
        coord_adapter,
        storage=storage,
        # Uncapped: the coordinator events route resumes an unloaded coordinator only on an
        # uncapped manager (``events_resume_live``), since an eviction writes nothing durable.
        max_active=None,
        node_id=ClusterCollector.CONSOLE_PSEUDO_NODE_ID,
        state_writer=coord_state_writer,
        # CoordinatorAdapter implements SessionEventEmitter in full —
        # every lifecycle transition fans out to the cluster collector's
        # pseudo-node so the dashboard tree mirrors child state.
        event_emitter=coord_adapter,
        # Filter out persisted aliases that aren't loaded, so a coordinator on
        # one still opens instead of 500-ing on every reopen: it is built on
        # the registry default as a stand-in and held on its own alias (#1359).
        model_validator=coord_registry.has_alias,
        default_alias_reader=lambda: resolve_coordinator_alias(
            explicit="", config_store=config_store, registry=coord_registry
        ),
    )
    # Late-bind the manager onto the adapter so
    # ``_rebuild_children_registry`` / ``send`` / fan-out dispatch can
    # call ``mgr.get(ws_id)``.
    coord_adapter.attach(coord_mgr)
    coord_idle_observer = CoordinatorIdleObserver(coord_mgr, storage)
    cleanup_thread: threading.Thread | None = None
    cleanup_stop = threading.Event()
    cleanup_wake = threading.Event()

    # Side-effect phase: start threads + register subscriptions.  Any
    # failure here rolls back via locally-held handles BEFORE the
    # exception propagates — no dangling daemons, no stale class attrs
    # on ``ConsoleCoordinatorUI``, no leftover watchers in
    # ``app.state._idle_nudge_watchers``.
    try:
        coord_state_writer.start()
        # Renew the owner leases of loaded coordinators (#988).
        coord_mgr.start_lease_keeper()
        # Coord-side observer: enqueues idle_children / idle_tasks
        # nudges when a coord goes IDLE with unfinished work — children
        # still running, open tasks still held, or both (the two fire
        # independently and may co-deliver).
        # MUST register BEFORE the IdleNudgeWatcher so subscriber-fire
        # order on the same IDLE event has the observer enqueueing
        # first, then the watcher peeking.
        coord_idle_observer.start()
        # Idle wake-trigger for coords.  Subscribes to coord IDLE
        # transitions and dispatches a synthetic empty-user-turn send
        # when the coord's NudgeQueue is non-empty.
        install_idle_nudge_watcher(app, coord_mgr)
        # Wire the cluster-event subscription so the coordinator's SSE
        # stream fans out filtered child_ws_* events.  Safe to call
        # even when the collector has no nodes yet — the subscription
        # just sits idle until the first node event.  Inner failure
        # only loses fan-out (a degraded-but-functional state); we
        # log + continue rather than abort the whole bootstrap.
        try:
            coord_adapter.start_child_event_fanout(app.state.collector)
        except Exception:
            log.warning("console.coordinator_child_fanout_init_failed", exc_info=True)
        # Idle cleanup: closes loaded-but-stale coords AND DB orphans
        # left behind by prior console processes.  The thread runs an
        # initial sweep on entry (no synchronous lifespan call needed
        # — see ``_coord_idle_cleanup_thread``) so cold-start cleanup
        # doesn't block startup.  Reuses the regular-server
        # ``server.workstream_idle_timeout`` setting — same cadence
        # makes sense for both kinds and avoids a redundant config
        # knob.
        timeout_sec = float(idle_minutes * 60) if idle_minutes > 0 else 0.0
        cleanup_thread = threading.Thread(
            target=_coord_idle_cleanup_thread,
            args=(coord_mgr, timeout_sec, cleanup_stop),
            kwargs={"wake_event": cleanup_wake},
            name="coord-idle-cleanup",
            daemon=True,
        )
        cleanup_thread.start()
    except Exception:
        # Roll back partial side-effects from locals (no app.state
        # writes have happened yet, so the cleanup is local-ref-driven).
        # Each shutdown is independently try-wrapped so one failure
        # doesn't block the next; the whole rollback is best-effort.
        from turnstone.core.idle_nudge_watcher import shutdown_idle_nudge_watchers

        cleanup_stop.set()
        cleanup_wake.set()
        if cleanup_thread is not None and cleanup_thread.ident is not None:
            cleanup_thread.join(timeout=2.0)
        try:
            coord_state_writer.shutdown(timeout=2.0)
        except Exception:
            log.warning("console.coord_bootstrap_rollback_state_writer_failed", exc_info=True)
        try:
            coord_mgr.release_leases()
        except Exception:
            log.warning("console.coord_bootstrap_rollback_lease_release_failed", exc_info=True)
        try:
            coord_idle_observer.shutdown()
        except Exception:
            log.warning("console.coord_bootstrap_rollback_idle_observer_failed", exc_info=True)
        try:
            coord_adapter.shutdown()
        except Exception:
            log.warning("console.coord_bootstrap_rollback_adapter_failed", exc_info=True)
        try:
            coord_registry.shutdown()
        except Exception:
            log.warning("console.coord_bootstrap_rollback_registry_failed", exc_info=True)
        try:
            shutdown_idle_nudge_watchers(app)
        except Exception:
            log.warning("console.coord_bootstrap_rollback_idle_nudge_failed", exc_info=True)
        raise

    # Atomic commit phase: stamp ``app.state`` and class attrs.  Order
    # matters — readers gate on ``coord_mgr`` and only then read the
    # rest (``coord_registry`` included), so everything MUST land
    # BEFORE ``coord_mgr``.  Under CPython's GIL each
    # individual ``setattr`` is atomic and ordering is preserved, so
    # any concurrent reader observing a populated ``coord_mgr`` is
    # guaranteed to see all the prior commits including the registry.
    app.state.coord_state_writer = coord_state_writer
    app.state.coord_adapter = coord_adapter
    app.state.coord_idle_observer = coord_idle_observer
    if cleanup_thread is not None:
        app.state.coord_idle_cleanup_thread = cleanup_thread
        app.state.coord_idle_cleanup_stop = cleanup_stop
        app.state.coord_idle_cleanup_wake = cleanup_wake
    # Shared refs so ConsoleCoordinatorUI.on_state_change flows state
    # transitions through the unified manager, on_rename fans out to
    # the cluster dashboard, and _record_judge_metric /
    # on_intent_verdict feed the console's /metrics endpoint with coord
    # verdicts.
    ConsoleCoordinatorUI._coord_mgr = coord_mgr
    ConsoleCoordinatorUI._collector = app.state.collector
    ConsoleCoordinatorUI._console_metrics = app.state.console_metrics
    app.state.coord_registry = coord_registry
    app.state.coord_registry_error = ""
    # Final commit — every reader gates on ``coord_mgr is not None``,
    # so this assignment is the "subsystem ready" signal.
    app.state.coord_mgr = coord_mgr
    log.info("console.coordinator_mgr_ready")


def _record_coord_key_refusal(app_state: Any, key_err: str) -> None:
    """Record a dynamic-auth key refusal from a coordinator install/swap path.

    Shared by the lifespan bootstrap, the CRUD-triggered runtime bootstrap
    and :func:`_refresh_coord_registry` so the three cannot drift: an ERROR
    log (the observable while the coordinator is live) plus
    ``coord_registry_error``, which the Models tab's replies show admins
    (:func:`_coord_registry_warning`); the coordinator 503 stays neutral.
    """
    log.error("console.model_auth_key_missing: %s", key_err)
    app_state.coord_registry_error = key_err


def _refuse_keyless_registry(app_state: Any, registry: Any) -> bool:
    """Refuse a freshly-loaded registry whose dynamic aliases lack the key.

    The shared refusal step of both bootstrap twins. Derives the error
    against the REGISTRY, not raw rows — config.toml overrides DB.
    Returns True when the registry was refused (the caller must not
    install it).
    """
    key_err = dynamic_auth_key_error(registry.models, app_state)
    if not key_err:
        return False
    _record_coord_key_refusal(app_state, key_err)
    # Defensive teardown of the throwaway, mirroring
    # _refresh_coord_registry's finally: iterates empty dicts today, kept
    # against the day the loader grows eager client init.
    try:
        registry.shutdown()
    except Exception:
        log.warning("console.coord_bootstrap_shutdown_failed", exc_info=True)
    return True


def _load_and_bootstrap_coord_subsystem(app: Starlette, storage: Any, config_store: Any) -> None:
    """Synchronous lifespan-startup entry point: load the model
    registry from storage, run :func:`_bootstrap_coord_subsystem` on
    success, fall back to recording the load error on
    ``app.state.coord_registry_error`` when the DB has no model rows.

    Wraps the full startup-time bootstrap path so the lifespan can
    offload it to ``asyncio.to_thread`` — every shutdown call inside
    the rollback path (notably :meth:`StateWriter.shutdown`, which
    joins a daemon thread + runs sync DB writes for up to 2 seconds)
    runs on a worker thread instead of blocking the event loop while
    the console is still coming up.
    """
    from turnstone.core.model_registry import load_model_registry

    coord_registry: Any | None = None
    try:
        try:
            coord_registry = load_model_registry(storage=storage, detect_context_windows=True)
        except ValueError as exc:
            # No model rows configured.  Recorded for the Models tab's
            # replies (the coordinator 503 says to add a model); the
            # operator can recover at runtime by adding a model in the
            # admin panel (see :func:`_maybe_bootstrap_coord_subsystem`).
            app.state.coord_registry_error = str(exc)
            return
        # Console-side twin of initialize_mcp_crypto_state's dynamic-auth key
        # requirement: that guard runs before this registry exists and can
        # only see the MCP half. Non-fatal by design — the subsystem reports
        # through coord_registry_error rather than killing the admin surface.
        if _refuse_keyless_registry(app.state, coord_registry):
            return
        _bootstrap_coord_subsystem(app, storage, config_store, coord_registry)
    except Exception:
        log.warning("console.coordinator_init_failed", exc_info=True)
        if coord_registry is not None:
            try:
                coord_registry.shutdown()
            except Exception:
                log.warning("console.coord_startup_registry_shutdown_failed", exc_info=True)
        # ``_bootstrap_coord_subsystem`` rolls back its own partial
        # side-effects from locals before re-raising, so this helper
        # is normally redundant — kept as defence-in-depth in case
        # future code drift leaves anything stamped on ``app.state``
        # despite the local-rollback contract.
        _teardown_partial_coord_subsystem(app)


def _teardown_partial_coord_subsystem(app: Any) -> None:
    """Best-effort cleanup of any handles partially stamped on
    ``app.state`` (and the ``ConsoleCoordinatorUI`` class attrs).

    Defense-in-depth fallback used by the runtime-bootstrap and
    lifespan-startup error paths.  ``_bootstrap_coord_subsystem`` rolls
    back its own partial side-effects from locals before re-raising,
    so this helper is normally a near-no-op — it exists to catch any
    state that future code drift might leave on ``app.state`` despite
    the local-rollback contract, and to ensure ``ConsoleCoordinatorUI``
    class attrs aren't left pointing at a half-built subsystem (the
    normal lifespan teardown clears them too, line ~4629).

    Idempotent — safe to call when nothing is partially built.
    """
    from turnstone.console.coordinator_ui import ConsoleCoordinatorUI
    from turnstone.core.idle_nudge_watcher import shutdown_idle_nudge_watchers

    state = app.state
    cleanup_stop = getattr(state, "coord_idle_cleanup_stop", None)
    cleanup_wake = getattr(state, "coord_idle_cleanup_wake", None)
    cleanup_thread = getattr(state, "coord_idle_cleanup_thread", None)
    if cleanup_stop is not None:
        cleanup_stop.set()
    if cleanup_wake is not None:
        cleanup_wake.set()
    if cleanup_thread is not None and cleanup_thread is not threading.current_thread():
        cleanup_thread.join(timeout=2.0)
        if cleanup_thread.is_alive():
            log.warning("console.coord_partial_idle_cleanup_join_timed_out")
    state.coord_idle_cleanup_stop = None
    state.coord_idle_cleanup_wake = None
    state.coord_idle_cleanup_thread = None

    sw = getattr(state, "coord_state_writer", None)
    if sw is not None:
        try:
            sw.shutdown(timeout=2.0)
        except Exception:
            log.warning("console.coord_partial_state_writer_shutdown_failed", exc_info=True)
        state.coord_state_writer = None

    obs = getattr(state, "coord_idle_observer", None)
    if obs is not None:
        try:
            obs.shutdown()
        except Exception:
            log.warning("console.coord_partial_idle_observer_shutdown_failed", exc_info=True)
        state.coord_idle_observer = None

    adapter = getattr(state, "coord_adapter", None)
    if adapter is not None:
        try:
            # Tears down the ChildSource if start_child_event_fanout had
            # already fired; idempotent if it hadn't.
            adapter.shutdown()
        except Exception:
            log.warning("console.coord_partial_adapter_shutdown_failed", exc_info=True)

    registry = getattr(state, "coord_registry", None)
    if registry is not None:
        try:
            registry.shutdown()
        except Exception:
            log.warning("console.coord_partial_registry_shutdown_failed", exc_info=True)

    # Idle nudge watchers are tracked in a list on app.state; the
    # console only ever installs one (the coord watcher), so a blanket
    # shutdown is safe — there is no other watcher to tear down by
    # accident on a console-side app.
    try:
        shutdown_idle_nudge_watchers(app)
    except Exception:
        log.warning("console.coord_partial_idle_nudge_shutdown_failed", exc_info=True)

    mgr = getattr(state, "coord_mgr", None)
    if mgr is not None:
        try:
            mgr.release_leases()
        except Exception:
            log.warning("console.coord_partial_lease_release_failed", exc_info=True)

    state.coord_mgr = None
    state.coord_adapter = None
    state.coord_registry = None
    # Match the lifespan shutdown's cleanup of these class-level refs
    # (server.py ~line 4629) so a failed bootstrap doesn't leave stale
    # process-global pointers at a half-built coord_mgr / collector /
    # console_metrics that the next bootstrap would never reset.
    ConsoleCoordinatorUI._coord_mgr = None
    ConsoleCoordinatorUI._collector = None
    ConsoleCoordinatorUI._console_metrics = None


@asynccontextmanager
async def _lifespan(app: Starlette) -> AsyncGenerator[None]:
    # Create async HTTP clients for proxy routes.  Auth headers are NOT baked
    # in — _proxy_auth_headers() injects a fresh token per-request so JWTs
    # auto-rotate via ServiceTokenManager instead of expiring after 1 hour.
    # Size the pool above the fan-out limit to leave headroom for non-fan-out
    # proxy traffic (UI proxying, SSE streams, etc.).
    #
    # Build a ConfigStore so console settings reads get type validation and
    # caching instead of raw storage.get_system_setting() calls.
    storage = getattr(app.state, "auth_storage", None)
    config_store = None
    if storage:
        from turnstone.core.config_store import ConfigStore
        from turnstone.core.storage import storage_errors

        # Settings that can't be read end startup rather than run the console
        # on every default; a supervisor restart retries the read.
        try:
            config_store = ConfigStore(storage)
        except storage_errors() as exc:
            log.error("settings.load_failed: %s", exc)
            raise SystemExit(1) from exc
    app.state.config_store = config_store

    # Initialize rule registry for configurable judge rules
    app.state.rule_registry = None
    if config_store is not None:
        try:
            from turnstone.core.rule_registry import RuleRegistry

            app.state.rule_registry = RuleRegistry(storage=config_store.storage)
        except Exception:
            log.warning("Failed to initialise RuleRegistry", exc_info=True)

    fan_out = (
        config_store.get("cluster.node_fan_out_limit") if config_store else _NODE_FAN_OUT_LIMIT
    )
    app.state.fan_out_limit = fan_out
    # Build mTLS context for proxy clients if TLS is enabled
    _tls_mgr = getattr(app.state, "tls_manager", None)
    _proxy_ssl = _tls_mgr.get_client_ssl_context() if _tls_mgr and _tls_mgr.ca_initialized else None
    _proxy_verify: Any = _proxy_ssl if _proxy_ssl else True

    app.state.proxy_client = httpx2.AsyncClient(
        timeout=_PROXY_CLIENT_TIMEOUT_S,
        limits=httpx2.Limits(
            max_connections=fan_out + 50,
            max_keepalive_connections=min(fan_out // 4, 100),
        ),
        verify=_proxy_verify,
    )
    app.state.proxy_sse_client = httpx2.AsyncClient(
        timeout=httpx2.Timeout(connect=5, read=30, write=5, pool=5),
        limits=httpx2.Limits(
            max_connections=1100, max_keepalive_connections=100, keepalive_expiry=30
        ),
        verify=_proxy_verify,
    )
    # Short-TTL per-node /v1/api/dashboard cache — coalesces the
    # cluster_ws_detail fan-in so N concurrent child-inspect calls to
    # the same node collapse to one upstream GET per TTL window.
    app.state.dashboard_cache = _NodeDashboardCache()
    # Dedicated small executor for governance audit writes.  Without
    # this, audit dispatches share the default thread pool with
    # ``coord_client.cancel`` calls from the coordinator-cancel cascade
    # and any other ``asyncio.to_thread`` caller — a burst on one path can
    # starve the other.  4 workers is ample headroom for
    # admin-driven audit traffic.
    audit_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="coord-audit")
    app.state.audit_executor = audit_exec
    _set_audit_executor(audit_exec)
    # Dedicated executor for coord SSE queue polling, mirroring the
    # interactive-side ``sse_executor`` in ``turnstone/server.py``.
    # Each coord ``events`` SSE listener parks a thread on
    # ``client_queue.get(timeout=5)`` for the connection lifetime.
    # Without this pool, those parks land on Python's default
    # ThreadPoolExecutor (~min(32, cpu_count+4)) and compete with
    # every other ``asyncio.to_thread`` caller — a few coord tabs
    # against a multi-child workstream are enough to stall new
    # request handlers.
    app.state.coord_sse_executor = ThreadPoolExecutor(
        max_workers=200, thread_name_prefix="coord-sse"
    )
    # Populate the router's services cache if a router is configured
    _router: ConsoleRouter | None = getattr(app.state, "router", None)
    if _router is not None:
        _router.refresh_cache()
        if not _router.is_ready():
            log.warning("Router cache is empty after refresh — no nodes assigned")
    # Prove the collector's service-auth token is accepted by an
    # upstream node before the lifespan yields — a scope mismatch
    # otherwise only surfaces once an operator notices missing
    # dashboard rows.  See :func:`_verify_collector_service_scope`.
    await _verify_collector_service_scope(app, app.state.proxy_client)
    # Start scheduler if configured
    scheduler = getattr(app.state, "scheduler", None)
    if scheduler is not None:
        scheduler.start()
    from turnstone.core.oauth.oidc import initialize_oidc_state

    await initialize_oidc_state(app.state)

    # MCP-OAuth token-at-rest encryption — fail-loud on misconfiguration
    # when any mcp_servers row has auth_type='oauth_user'.  The console
    # acts as the cluster admin surface and is the canonical writer for
    # OAuth client secrets, so it needs the cipher even when no node
    # currently dispatches.
    from turnstone.core.mcp_crypto import initialize_mcp_crypto_state
    from turnstone.core.secret_refs import SecretConfigError, get_resolver

    # A malformed [secrets] table (or a CA bundle that cannot be loaded) is a
    # boot failure, like a malformed keyring, not a per-row surprise at the
    # first secret:// reference. Building the resolver touches no store.
    try:
        get_resolver()
    except SecretConfigError as exc:
        log.error("secret_refs.config_invalid: %s", exc)
        raise SystemExit(1) from exc
    initialize_mcp_crypto_state(app.state, node_id="console")
    get_model_token_client(app.state)

    # Per-(user, server) OAuth flow state — long-lived HTTP client +
    # in-process refresh lock + metadata cache.
    from turnstone.core.mcp_oauth import initialize_mcp_oauth_state

    await initialize_mcp_oauth_state(app.state)

    # Register console in service registry so other services can discover it
    console_url = getattr(app.state, "console_url", "")
    _console_heartbeat_task: Any = None
    if console_url and storage:
        try:
            storage.register_service("console", "console", console_url)

            # Periodic heartbeat to keep the registration alive
            async def _console_heartbeat() -> None:
                from turnstone.core.storage._registry import StorageUnavailableError

                while True:
                    await asyncio.sleep(30)
                    try:
                        storage.heartbeat_service("console", "console")
                    except StorageUnavailableError:
                        pass  # already logged by storage layer
                    except Exception:
                        log.warning("console.heartbeat_failed", exc_info=True)

            _console_heartbeat_task = asyncio.create_task(_console_heartbeat())
        except Exception:
            log.warning("Failed to register console service", exc_info=True)

    # TLS: init CA, issue console certs, start renewal. main() exits when the CA
    # can't start; a failure here is logged and the console keeps serving, since
    # nodes still enroll through that CA, and a restart retries.
    tls_mgr = getattr(app.state, "tls_manager", None)
    if tls_mgr is not None:
        try:
            if not tls_mgr.ca_initialized:
                await tls_mgr.init_ca()
            from turnstone.core.tls import build_cert_hostnames

            # Primary SAN = the console's advertised host so the cert is keyed
            # by a stable name (not the container ID) and covers the name peers
            # use to reach it.
            cert_hostnames = build_cert_hostnames(
                console_url,
                extra_sans=os.environ.get("TURNSTONE_TLS_SANS", ""),
            )
            await tls_mgr.issue_console_certs(cert_hostnames)
            await tls_mgr.start_renewal()
            # Reclaim cert rows for long-departed nodes; re-run periodically.
            # Bind a stable non-None local so the closure keeps the narrowing.
            gc_mgr = tls_mgr
            # Contain the startup sweep (like the periodic one) so a malformed
            # legacy cert row can't abort the TLS block and skip the mTLS
            # proxy/collector client setup below.
            try:
                gc_mgr.gc_expired_certs()
            except Exception:
                log.warning("tls.certs.gc_failed", exc_info=True)

            async def _tls_gc_loop() -> None:
                while True:
                    await asyncio.sleep(6 * 3600)
                    try:
                        gc_mgr.gc_expired_certs()
                    except Exception:
                        log.warning("tls.certs.gc_failed", exc_info=True)

            app.state.tls_gc_task = asyncio.create_task(_tls_gc_loop())
            # Re-create proxy clients with mTLS context now that certs are ready
            client_ctx = tls_mgr.get_client_ssl_context()
            if client_ctx:
                await app.state.proxy_client.aclose()
                await app.state.proxy_sse_client.aclose()
                app.state.proxy_client = httpx2.AsyncClient(
                    timeout=_PROXY_CLIENT_TIMEOUT_S,
                    limits=httpx2.Limits(
                        max_connections=app.state.fan_out_limit + 50,
                        max_keepalive_connections=min(app.state.fan_out_limit // 4, 100),
                    ),
                    verify=client_ctx,
                )
                app.state.proxy_sse_client = httpx2.AsyncClient(
                    timeout=httpx2.Timeout(connect=5, read=30, write=5, pool=5),
                    limits=httpx2.Limits(
                        max_connections=1100,
                        max_keepalive_connections=100,
                        keepalive_expiry=30,
                    ),
                    verify=client_ctx,
                )
                # Upgrade collector httpx2 client for mTLS node polling
                app.state.collector.upgrade_tls(tls_verify=client_ctx)
                log.info("tls.proxy_clients.upgraded")
        except Exception:
            log.warning(
                "tls.console_setup_failed: the console's certificate, renewal or mTLS clients "
                "didn't start; it keeps serving, but can't reach nodes that require mTLS until "
                "it restarts",
                exc_info=True,
            )

    # Coordinator workstream plumbing.  Lazy — failure here is non-fatal;
    # the coordinator endpoints return 503 with a remediation message
    # when coord_mgr is None, so the rest of the console still works.
    app.state.coord_mgr = None
    app.state.coord_adapter = None
    app.state.coord_registry = None
    app.state.coord_registry_error = ""
    app.state.coord_idle_cleanup_stop = None
    app.state.coord_idle_cleanup_wake = None
    app.state.coord_idle_cleanup_thread = None
    if storage and config_store:
        # Run the whole load-and-bootstrap synchronously on a worker
        # thread so a slow ``StateWriter.shutdown(timeout=2.0)`` on the
        # rollback path can't block the console event loop during
        # startup.  Mirrors the runtime CRUD-triggered path's
        # ``asyncio.to_thread`` invocation.
        await asyncio.to_thread(_load_and_bootstrap_coord_subsystem, app, storage, config_store)

    # Console-hosted MCP client manager for coordinator workstreams
    # (#725) — node-boot parity: same constructor, same catalog
    # resolution (DB → mcp.config_path → config.toml), same bounded
    # inline connect wait, None when nothing is configured.  Later
    # convergence rides the reload fan-out (_ensure_console_mcp_client).
    app.state.mcp_client = None
    if storage and config_store:
        from turnstone.core.mcp_client import create_mcp_client

        try:
            app.state.mcp_client = await asyncio.to_thread(
                create_mcp_client,
                config_store.get("mcp.config_path") or None,
                storage=storage,
            )
            if app.state.mcp_client is not None:
                app.state.mcp_client.set_storage(storage)
                app.state.mcp_client.set_app_state(app.state)
        except Exception:
            log.warning(
                "console MCP manager boot failed — coordinators get no MCP "
                "until the next admin MCP write or reload",
                exc_info=True,
            )

    # With a secret store configured, the coordinator's models reload on its
    # cache interval as Sync to Nodes would, so a key rotated in the store
    # reaches this console without an operator. Each node runs its own timer.
    from turnstone.core.secret_refs import start_refresh

    _secret_refresh_task = (
        start_refresh(
            lambda: _refresh_coord_registry(app.state, storage, from_timer=True),
            what="console models",
        )
        if storage
        else None
    )

    yield
    # Shutdown
    if _secret_refresh_task is not None:
        _secret_refresh_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await _secret_refresh_task
    if _console_heartbeat_task is not None:
        _console_heartbeat_task.cancel()
    # Deregister console from services table
    if console_url and storage:
        try:
            storage.deregister_service("console", "console")
        except Exception:
            log.debug("console.deregister_failed", exc_info=True)
    tls_mgr = getattr(app.state, "tls_manager", None)
    if tls_mgr is not None:
        await tls_mgr.stop_renewal()
    _tls_gc_task = getattr(app.state, "tls_gc_task", None)
    if _tls_gc_task is not None:
        _tls_gc_task.cancel()
    if scheduler is not None:
        scheduler.stop()
    from turnstone.core.idle_nudge_watcher import shutdown_idle_nudge_watchers

    shutdown_idle_nudge_watchers(app)
    coord_cleanup_stop = getattr(app.state, "coord_idle_cleanup_stop", None)
    coord_cleanup_wake = getattr(app.state, "coord_idle_cleanup_wake", None)
    coord_cleanup_thread = getattr(app.state, "coord_idle_cleanup_thread", None)
    if coord_cleanup_stop is not None:
        coord_cleanup_stop.set()
    if coord_cleanup_wake is not None:
        coord_cleanup_wake.set()
    if coord_cleanup_thread is not None:
        await asyncio.to_thread(coord_cleanup_thread.join, 2.0)
        if coord_cleanup_thread.is_alive():
            log.warning("console.coord_idle_cleanup_join_timed_out")
    app.state.coord_idle_cleanup_stop = None
    app.state.coord_idle_cleanup_wake = None
    app.state.coord_idle_cleanup_thread = None
    coord_idle_observer_shutdown = getattr(app.state, "coord_idle_observer", None)
    if coord_idle_observer_shutdown is not None:
        try:
            coord_idle_observer_shutdown.shutdown()
        except Exception:
            log.debug("console.coord_idle_observer_shutdown_failed", exc_info=True)
    coord_adapter_shutdown = getattr(app.state, "coord_adapter", None)
    if coord_adapter_shutdown is not None:
        try:
            coord_adapter_shutdown.shutdown()
        except Exception:
            log.debug("console.coord_adapter_shutdown_failed", exc_info=True)
    coord_registry_shutdown = getattr(app.state, "coord_registry", None)
    if coord_registry_shutdown is not None:
        try:
            # The adapter has stopped its child-event source; the registry can
            # now retire pooled model and rerank transports. Coordinator
            # sessions stay loaded (see the MCP note below); a running turn
            # fails on its closed transport, and records that failure only if
            # its write lands before ``release_leases`` latches the session.
            await asyncio.to_thread(coord_registry_shutdown.shutdown)
        except Exception:
            log.debug("console.coord_registry_shutdown_failed", exc_info=True)
    coord_state_writer_shutdown = getattr(app.state, "coord_state_writer", None)
    if coord_state_writer_shutdown is not None:
        try:
            # shutdown() joins a daemon thread + runs sync DB writes;
            # offload to keep the console lifespan event loop moving.
            await asyncio.to_thread(coord_state_writer_shutdown.shutdown)
        except Exception:
            log.debug("console.coord_state_writer_shutdown_failed", exc_info=True)
    coord_mgr_shutdown = getattr(app.state, "coord_mgr", None)
    if coord_mgr_shutdown is not None:
        try:
            # Last, after the state writer: release_leases drains each
            # coordinator's admitted writes before handing its lease back, so
            # another console can open it at once instead of waiting out the
            # TTL.
            await asyncio.to_thread(coord_mgr_shutdown.release_leases)
        except Exception:
            log.debug("console.coord_lease_release_failed", exc_info=True)
    # Drop the shared ConsoleCoordinatorUI refs on teardown so tests
    # that spin up multiple lifespan instances don't carry stale
    # manager/collector references across them.
    try:
        from turnstone.console.coordinator_ui import ConsoleCoordinatorUI

        ConsoleCoordinatorUI._coord_mgr = None
        ConsoleCoordinatorUI._collector = None
        ConsoleCoordinatorUI._console_metrics = None
    except Exception:
        log.debug("console.coord_ui_refs_reset_failed", exc_info=True)
    await app.state.proxy_sse_client.aclose()
    await app.state.proxy_client.aclose()
    # Console-hosted MCP manager: coordinator sessions stay LOADED at
    # console shutdown (there is no session-close loop here, unlike the
    # node), so their MCP listeners are intentionally still registered
    # when the manager dies — acceptable because the process is exiting
    # and the manager's listener fan-out swallows per-callback
    # exceptions.  shutdown() blocks (mcp-loop join + transport
    # teardown), so offload like coord_state_writer above.  Ordered
    # before close_mcp_oauth_state per LIFO teardown.
    _console_mcp_shutdown = getattr(app.state, "mcp_client", None)
    if _console_mcp_shutdown is not None:
        try:
            await asyncio.to_thread(_console_mcp_shutdown.shutdown)
        except Exception:
            log.debug("console.mcp_client_shutdown_failed", exc_info=True)
    # Sessions, the coordinator registry and MCP manager have stopped. Drain
    # OAuth before closing the token store and OIDC holder it depends on.
    await asyncio.to_thread(shutdown_oauth_runtime, app.state)
    from turnstone.core.mcp_oauth import close_mcp_oauth_state

    await close_mcp_oauth_state(app.state)
    from turnstone.core.mcp_crypto import close_mcp_crypto_state

    close_mcp_crypto_state(app.state)
    from turnstone.core.oauth.oidc import close_oidc_state

    await close_oidc_state(app.state)
    app.state.collector.stop()
    # Stop the dispatcher after the collector — collector.stop() drops its
    # subscription, so the dispatcher's dispatch thread won't fire into a
    # half-torn-down collector during shutdown.
    notify_dispatcher = getattr(app.state, "notify_dispatcher", None)
    if notify_dispatcher is not None:
        notify_dispatcher.stop()
    audit_exec_shutdown = getattr(app.state, "audit_executor", None)
    if audit_exec_shutdown is not None:
        _set_audit_executor(None)
        audit_exec_shutdown.shutdown(wait=True)
    # Drain the coord SSE pool AFTER ``coord_adapter.shutdown()`` above:
    # adapter shutdown deregisters listeners so no new events handlers
    # arrive at this pool; in-flight ``client_queue.get`` futures
    # already running are bounded by their 5s timeout and finish
    # naturally. ``cancel_futures=True`` discards any queued-but-not-
    # started futures so we don't block lifespan teardown on them.
    coord_sse_exec_shutdown = getattr(app.state, "coord_sse_executor", None)
    if coord_sse_exec_shutdown is not None:
        coord_sse_exec_shutdown.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
# Admin API endpoints — user + token management
# ---------------------------------------------------------------------------


async def admin_list_users(request: Request) -> JSONResponse:
    """GET /v1/api/admin/users — list all users."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    from turnstone.core.avatars import descriptor

    users = storage.list_users()
    avatars = storage.list_user_avatars()
    for user in users:
        user["avatar"] = descriptor(
            user["user_id"],
            user.get("display_name") or "",
            user.get("username") or "",
            avatars.get(user["user_id"]),
        )
    return JSONResponse({"users": users})


async def admin_create_user(request: Request) -> JSONResponse:
    """POST /v1/api/admin/users — create a new user."""
    import uuid

    from turnstone.core.auth import hash_password, require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    from turnstone.core.web_helpers import read_json_or_400

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    username = body.get("username", "")
    display_name = body.get("display_name", "")
    password = body.get("password", "")
    if not all(isinstance(v, str) for v in (username, display_name, password)):
        return JSONResponse(
            {"error": "username, display_name and password must be strings"}, status_code=400
        )
    username = username.strip()
    display_name = display_name.strip()

    from turnstone.core.auth import is_valid_username

    if not is_valid_username(username):
        return JSONResponse(
            {"error": "Invalid username (1-64 chars: letters, digits, . _ -)"},
            status_code=400,
        )
    if not display_name:
        return JSONResponse({"error": "display_name is required"}, status_code=400)
    if not password or len(password) < 8:
        return JSONResponse({"error": "Password must be at least 8 characters"}, status_code=400)

    # Check username uniqueness
    if storage.get_user_by_username(username) is not None:
        return JSONResponse({"error": "Username already taken"}, status_code=409)

    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)
    storage.create_user(user_id, username, display_name, pw_hash)

    from turnstone.core.avatars import assign_avatar_color

    # Reads every account to pick the colour, so off the event loop.
    await asyncio.to_thread(assign_avatar_color, storage, user_id, display_name, username)

    from turnstone.core.audit import record_audit

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "user.create",
        "user",
        user_id,
        {"username": username},
        ip,
    )

    # Read back to get the storage-canonical created timestamp
    user = storage.get_user(user_id)
    from turnstone.core.avatars import descriptor_for_user

    return JSONResponse(
        {
            "user_id": user["user_id"],
            "username": user["username"],
            "display_name": user["display_name"],
            "created": user["created"],
            "avatar": descriptor_for_user(storage, user),
        }
    )


async def admin_delete_user(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/users/{user_id} — delete user + cascade tokens."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]
    # Prevent self-deletion
    auth_result = getattr(request.state, "auth_result", None)
    if auth_result and auth_result.user_id == user_id:
        return JSONResponse({"error": "Cannot delete your own account"}, status_code=400)
    # Look up username for the audit trail before deleting
    try:
        target_user = await asyncio.to_thread(storage.get_user, user_id)
    except storage_errors():
        log.warning("admin.user.delete_read_failed user=%s", user_id, exc_info=True)
        return _admin_change_not_saved()
    if target_user is None:
        return JSONResponse({"error": "User not found"}, status_code=404)
    in_doubt = False
    try:
        deleted = await asyncio.to_thread(storage.delete_user, user_id)
    except storage_errors():
        log.warning("admin.user.delete_failed user=%s", user_id, exc_info=True)
        # A failure as the commit was acknowledged may still have committed: read again.
        try:
            still_there = await asyncio.to_thread(storage.get_user, user_id) is not None
        except storage_errors():
            return JSONResponse({"error": _ADMIN_CHANGE_MAYBE_SAVED}, status_code=503)
        if still_there:
            return _admin_change_not_saved()
        deleted = in_doubt = True
    if not deleted:
        return JSONResponse({"error": "User not found"}, status_code=404)
    from turnstone.core.audit import record_audit

    # The deletion is audited as soon as it commits, so it is on record even if the process
    # stops during the eviction below.
    audit_uid, ip = _audit_context(request)
    await asyncio.to_thread(
        record_audit,
        storage,
        audit_uid,
        "user.delete",
        "user",
        user_id,
        {"username": target_user.get("username", "")},
        ip,
    )
    # The user's token rows went with the account; tokens a process memoized go now.
    eviction = await _evict_delegated_model_memos(request, storage, user_id)
    await asyncio.to_thread(
        record_audit,
        storage,
        audit_uid,
        "user.delete.memo_eviction",
        "user",
        user_id,
        {"model_memo_unconfirmed": eviction.unconfirmed(), "model_memo": eviction.report()},
        ip,
    )
    return JSONResponse(
        {
            "status": "ok" if eviction.complete and not in_doubt else "incomplete",
            "model_memo_unconfirmed": eviction.unconfirmed(),
            "model_memo": eviction.report(),
        }
    )


async def admin_delete_user_avatar_picture(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/users/{user_id}/avatar/picture — remove a user's picture.

    The user's colour stays; their avatar falls back to their initial.
    """
    from turnstone.core.avatars import descriptor_for_user, picture_version
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]
    user = storage.get_user(user_id)
    if user is None:
        return JSONResponse({"error": "User not found"}, status_code=404)
    # The version comes from the clear itself, so it names the picture removed
    # even when the user uploads a new one at the same moment.
    removed = storage.clear_user_avatar_image(user_id)
    if removed:
        audit_uid, ip = _audit_context(request)
        record_audit(
            storage,
            audit_uid,
            "user.avatar.remove_picture",
            "user",
            user_id,
            {"username": user.get("username", ""), "picture": picture_version(removed)},
            ip,
        )
    return JSONResponse({"avatar": descriptor_for_user(storage, user)})


async def admin_list_tokens(request: Request) -> JSONResponse:
    """GET /v1/api/admin/users/{user_id}/tokens — list tokens for a user."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]
    return JSONResponse({"tokens": storage.list_api_tokens(user_id)})


async def admin_create_token(request: Request) -> JSONResponse:
    """POST /v1/api/admin/users/{user_id}/tokens — create API token."""
    import uuid

    from turnstone.core.auth import generate_token, hash_token, require_permission, token_prefix
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]

    # Verify user exists
    if storage.get_user(user_id) is None:
        return JSONResponse({"error": "User not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = body.get("name", "")
    scopes = body.get("scopes", "read,write,approve")
    expires_days = body.get("expires_days")
    if not isinstance(name, str) or not isinstance(scopes, str):
        return JSONResponse({"error": "name and scopes must be strings"}, status_code=400)

    # Validate scopes — ``service`` is NOT user-assignable (it bypasses
    # private-project tenancy; only ServiceTokenManager / the JWT secret
    # may mint it).
    from turnstone.core.auth import reject_unassignable_scopes

    scope_err = reject_unassignable_scopes(scopes)
    if scope_err is not None:
        return JSONResponse({"error": scope_err}, status_code=400)

    expires: str | None = None
    if expires_days is not None:
        from datetime import UTC, datetime, timedelta

        # Not bool, which is an int: false made a token that had already expired.
        bad_days = JSONResponse(
            {"error": "expires_days must be a whole number of days, at least 1"}, status_code=400
        )
        if isinstance(expires_days, bool) or not isinstance(expires_days, int) or expires_days < 1:
            return bad_days
        try:
            expires = (datetime.now(UTC) + timedelta(days=expires_days)).strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
        except OverflowError:
            return bad_days

    raw = generate_token()
    tid = uuid.uuid4().hex
    storage.create_api_token(
        token_id=tid,
        token_hash=hash_token(raw),
        token_prefix=token_prefix(raw),
        user_id=user_id,
        name=name,
        scopes=scopes,
        expires=expires,
    )

    from turnstone.core.audit import record_audit

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "token.create",
        "token",
        tid,
        {"name": name},
        ip,
    )

    return JSONResponse(
        {
            "token": raw,
            "token_id": tid,
            "token_prefix": token_prefix(raw),
            "scopes": scopes,
        }
    )


async def admin_revoke_token(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/tokens/{token_id} — revoke an API token."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    token_id = request.path_params["token_id"]
    if storage.delete_api_token(token_id):
        from turnstone.core.audit import record_audit

        audit_uid, ip = _audit_context(request)
        record_audit(
            storage,
            audit_uid,
            "token.revoke",
            "token",
            token_id,
            {},
            ip,
        )
        return JSONResponse({"status": "ok"})
    return JSONResponse({"error": "Token not found"}, status_code=404)


# ---------------------------------------------------------------------------
# Admin: Channel user mapping
# ---------------------------------------------------------------------------


async def admin_list_channels(request: Request) -> JSONResponse:
    """GET /v1/api/admin/users/{user_id}/channels — list channel links for a user."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]
    channels = storage.list_channel_users_by_user(user_id)
    return JSONResponse({"channels": channels})


async def admin_create_channel(request: Request) -> JSONResponse:
    """POST /v1/api/admin/users/{user_id}/channels — link a channel account."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    user_id = request.path_params["user_id"]

    from turnstone.core.web_helpers import read_json_or_400

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    channel_type = body.get("channel_type", "").strip().lower()
    channel_user_id = body.get("channel_user_id", "").strip()

    if not channel_type:
        return JSONResponse({"error": "channel_type is required"}, status_code=400)
    if not channel_user_id:
        return JSONResponse({"error": "channel_user_id is required"}, status_code=400)
    if len(channel_type) > 64 or len(channel_user_id) > 256:
        return JSONResponse({"error": "Value too long"}, status_code=400)

    # Verify user exists
    if storage.get_user(user_id) is None:
        return JSONResponse({"error": "User not found"}, status_code=404)

    # Check for existing mapping
    existing = storage.get_channel_user(channel_type, channel_user_id)
    if existing is not None:
        return JSONResponse(
            {"error": f"Channel user already linked to user {existing['user_id']}"},
            status_code=409,
        )

    storage.create_channel_user(channel_type, channel_user_id, user_id)
    result = storage.get_channel_user(channel_type, channel_user_id)
    if result is None:
        return JSONResponse({"error": "Failed to create channel mapping"}, status_code=500)
    # Guard against race: another request may have claimed this channel_user_id.
    if result.get("user_id") != user_id:
        return JSONResponse(
            {"error": f"Channel user already linked to user {result['user_id']}"},
            status_code=409,
        )

    from turnstone.core.audit import record_audit

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "channel.link",
        "channel",
        channel_user_id,
        {"channel_type": channel_type, "user_id": user_id},
        ip,
    )

    return JSONResponse(result)


async def admin_delete_channel(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/channels/{channel_type}/{channel_user_id} — unlink."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err
    channel_type = request.path_params["channel_type"]
    channel_user_id = request.path_params["channel_user_id"]
    if storage.delete_channel_user(channel_type, channel_user_id):
        from turnstone.core.audit import record_audit

        audit_uid, ip = _audit_context(request)
        record_audit(
            storage,
            audit_uid,
            "channel.unlink",
            "channel",
            channel_user_id,
            {"channel_type": channel_type},
            ip,
        )
        return JSONResponse({"status": "ok"})
    return JSONResponse({"error": "Channel link not found"}, status_code=404)


# ---------------------------------------------------------------------------
# Admin API endpoints — OIDC identities
# ---------------------------------------------------------------------------


async def admin_list_oidc_identities(request: Request) -> JSONResponse:
    """GET /v1/api/admin/users/{user_id}/oidc-identities — list OIDC links for a user."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    user_id = request.path_params["user_id"]
    identities = storage.list_oidc_identities_for_user(user_id)
    return JSONResponse({"oidc_identities": identities})


@dataclass(frozen=True)
class _MemoEviction:
    """Where one user's delegated model tokens were confirmed dropped from memory.

    Each process memoizes the tokens it minted, outside any database transaction, so eviction
    runs after the database change commits. A process that did not confirm it keeps serving the
    user's cached tokens until they expire.
    """

    console_evicted: bool
    node_list_read: bool = True
    nodes_evicted: tuple[str, ...] = ()
    nodes_failed: tuple[str, ...] = ()
    nodes_not_reached: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.unconfirmed()

    def unconfirmed(self) -> list[str]:
        """The processes that may still hold the tokens, named for the admin."""
        names = [] if self.console_evicted else ["console"]
        names += [*self.nodes_failed, *self.nodes_not_reached]
        if not self.node_list_read:
            names.append("nodes (the node list could not be read)")
        return names

    def report(self) -> dict[str, Any]:
        return {
            "console": "evicted" if self.console_evicted else "failed",
            "node_list_read": self.node_list_read,
            "nodes_evicted": list(self.nodes_evicted),
            "nodes_failed": list(self.nodes_failed),
            "nodes_not_reached": list(self.nodes_not_reached),
        }


# The eviction asks every node registered within this window, not only those the collector lists
# now, and names any that do not confirm. No memo entry outlives it (``MEMO_EVICTION_WINDOW_S``),
# so a node outside it that still serves holds an evicted token at most that long.
_MEMO_EVICTION_NODE_WINDOW_S = MEMO_EVICTION_WINDOW_S


async def _evict_delegated_model_memos(
    request: Request, storage: Any, user_id: str
) -> _MemoEviction:
    """Drop one user's delegated model tokens from the console's memo and every node's.

    The nodes asked are the collector's and every node registered within
    ``_MEMO_EVICTION_NODE_WINDOW_S``: one whose heartbeat writes fail keeps serving, and the
    collector's list lags a new registration. Never raises: what it could not confirm is
    reported, for the caller to answer and audit.
    """
    from turnstone.core.token_store.store import MODEL_OBO_CACHE_PREFIX

    # Off the event loop: the eviction waits on the OAuth runtime's loop.
    try:
        await asyncio.to_thread(
            get_model_token_client(request.app.state).invalidate_model_mint_memo_sync,
            user_id=user_id,
            server_prefix=MODEL_OBO_CACHE_PREFIX,
        )
        console_evicted = True
    except Exception:
        log.warning(
            "admin.model_memo_invalidate_failed user=%s node=console", user_id, exc_info=True
        )
        console_evicted = False

    # The console runtime is not in the node collector; every node is asked separately.
    nodes: dict[str, str] = {}
    node_list_read = True
    collector = getattr(request.app.state, "collector", None)
    if collector is not None:
        try:
            for node in collector.get_all_nodes():
                if node_id := str(node.get("node_id") or ""):
                    nodes[node_id] = str(node.get("server_url") or "")
        except Exception:
            log.warning("admin.model_memo_node_list_failed user=%s", user_id, exc_info=True)
            node_list_read = False
    try:
        registered = await asyncio.to_thread(
            storage.list_services, "server", max_age_seconds=_MEMO_EVICTION_NODE_WINDOW_S
        )
        for service in registered:
            if node_id := str(service.get("service_id") or ""):
                nodes.setdefault(node_id, str(service.get("url") or ""))
    except Exception:
        log.warning("admin.model_memo_node_registry_failed user=%s", user_id, exc_info=True)
        node_list_read = False
    if not nodes:
        return _MemoEviction(console_evicted, node_list_read=node_list_read)
    node_ids = tuple(nodes)
    client = getattr(request.app.state, "proxy_client", None)
    token_mgr = getattr(request.app.state, "proxy_token_mgr", None)
    if client is None or token_mgr is None:
        return _MemoEviction(
            console_evicted, node_list_read=node_list_read, nodes_not_reached=node_ids
        )
    try:
        headers = dict(token_mgr.bearer_header)
        sem = asyncio.Semaphore(_get_fan_out_limit(request))
    except Exception:
        log.warning("admin.model_memo_fan_out_unavailable user=%s", user_id, exc_info=True)
        return _MemoEviction(
            console_evicted, node_list_read=node_list_read, nodes_not_reached=node_ids
        )

    async def _evict(node_id: str, url: str) -> Literal["evicted", "failed", "not_reached"]:
        url = url.rstrip("/")
        if not url:
            return "not_reached"
        try:
            async with sem:
                response = await client.post(
                    f"{url}/v1/api/_internal/model-auth-cache-invalidate",
                    headers=headers,
                    json={"user_id": user_id},
                    timeout=5,
                )
        except Exception:
            log.warning(
                "admin.model_memo_invalidate_failed user=%s node=%s",
                user_id,
                node_id,
                exc_info=True,
            )
            return "failed"
        if response.status_code != 200:
            log.warning(
                "admin.model_memo_invalidate_rejected user=%s node=%s status=%s",
                user_id,
                node_id,
                response.status_code,
            )
            return "failed"
        return "evicted"

    results = await asyncio.gather(*(_evict(node_id, url) for node_id, url in nodes.items()))
    outcomes = list(zip(node_ids, results, strict=True))
    return _MemoEviction(
        console_evicted,
        node_list_read=node_list_read,
        nodes_evicted=tuple(node_id for node_id, outcome in outcomes if outcome == "evicted"),
        nodes_not_reached=tuple(
            node_id for node_id, outcome in outcomes if outcome == "not_reached"
        ),
        # Every other outcome counts as failed, so no node can drop out of the report.
        nodes_failed=tuple(
            node_id for node_id, outcome in outcomes if outcome not in ("evicted", "not_reached")
        ),
    )


async def admin_delete_oidc_identity(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/oidc-identities?issuer=...&subject=... — unlink OIDC identity."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.token_store.store import MODEL_OBO_CACHE_PREFIX
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    issuer = request.query_params.get("issuer", "")
    subject = request.query_params.get("subject", "")
    if not issuer or not subject:
        return JSONResponse({"error": "issuer and subject required"}, status_code=400)

    try:
        identity = await asyncio.to_thread(storage.get_oidc_identity, issuer, subject)
    except storage_errors():
        log.warning("admin.oidc_identity.unlink_read_failed issuer=%s", issuer, exc_info=True)
        return _admin_change_not_saved()
    if not identity:
        return JSONResponse({"error": "Identity not found"}, status_code=404)
    # As for deleting an account: an admin can't cut off their own sign-in.
    auth_result = getattr(request.state, "auth_result", None)
    if auth_result and auth_result.user_id == identity["user_id"]:
        return JSONResponse({"error": "Cannot unlink your own OIDC identity"}, status_code=400)

    # #551: unlinking the identity revokes the captured IdP refresh credential (keyed on
    # (user_id, issuer)) and purges the minted oauth_obo and delegated model token rows, all in
    # one transaction with the identity: otherwise a deprovisioned user's scheduled and
    # autonomous runs keep calling MCP tools and models with a still-fresh cached bearer. When it
    # fails, nothing has changed and the admin can retry.
    user_id = str(identity["user_id"])
    credential_revoked: bool | None = None
    rows_purged: int | None = None
    try:
        unlinked = await asyncio.to_thread(
            storage.unlink_oidc_identity, issuer, subject, model_token_prefix=MODEL_OBO_CACHE_PREFIX
        )
    except storage_errors():
        log.warning("admin.oidc_identity.unlink_failed issuer=%s", issuer, exc_info=True)
        # A failure as the commit was acknowledged may still have committed: read again. The
        # identity gone, or now linking another user (whose sign-in created it again), means the
        # unlink committed, with counts no longer known.
        try:
            now = await asyncio.to_thread(storage.get_oidc_identity, issuer, subject)
        except storage_errors():
            return JSONResponse({"error": _ADMIN_CHANGE_MAYBE_SAVED}, status_code=503)
        if now is not None and str(now.get("user_id") or "") == user_id:
            return _admin_change_not_saved()
    else:
        if unlinked is None:  # another request unlinked it since the read above
            return JSONResponse({"error": "Identity not found"}, status_code=404)
        credential_revoked = unlinked["credential_deleted"]
        rows_purged = unlinked["delegated_token_rows_deleted"]

    # The unlink is audited as soon as it commits, so it is on record even if the process stops
    # during the eviction below.
    audit_uid, ip = _audit_context(request)
    resource = f"{issuer}:{subject}"
    await asyncio.to_thread(
        record_audit,
        storage,
        audit_uid,
        "oidc_identity.delete",
        "oidc_identity",
        resource,
        {
            "user_id": user_id,
            "obo_credential_revoked": credential_revoked,
            "obo_cache_rows_purged": rows_purged,
        },
        ip,
    )
    eviction = await _evict_delegated_model_memos(request, storage, user_id)
    await asyncio.to_thread(
        record_audit,
        storage,
        audit_uid,
        "oidc_identity.delete.memo_eviction",
        "oidc_identity",
        resource,
        {
            # First, among the keys the Audit tab shows: where the user's cached model tokens
            # may outlive the unlink until they expire.
            "model_memo_unconfirmed": eviction.unconfirmed(),
            "user_id": user_id,
            "model_memo": eviction.report(),
        },
        ip,
    )

    return JSONResponse(
        {
            "status": "ok" if eviction.complete and rows_purged is not None else "incomplete",
            "obo_credential_revoked": credential_revoked,
            "obo_cache_rows_purged": rows_purged,
            "model_memo_unconfirmed": eviction.unconfirmed(),
            "model_memo": eviction.report(),
        }
    )


# ---------------------------------------------------------------------------
# Admin API endpoints — scheduled tasks
# ---------------------------------------------------------------------------


def _normalize_task_dict(task: dict[str, Any]) -> dict[str, Any]:
    """Convert DB row ints/csv to JSON-friendly bools/lists."""
    tools_str = task.get("auto_approve_tools", "")
    task["auto_approve_tools"] = [s.strip() for s in tools_str.split(",") if s.strip()]
    task["auto_approve"] = bool(task.get("auto_approve", 0))
    task["enabled"] = bool(task.get("enabled", 1))
    # Normalize notify_targets from JSON string to list
    import json as _json

    raw_nt = task.get("notify_targets", "[]")
    try:
        task["notify_targets"] = _json.loads(raw_nt) if isinstance(raw_nt, str) else raw_nt
    except (ValueError, TypeError, RecursionError):
        task["notify_targets"] = []
    return task


def _validate_schedule_fields(
    schedule_type: str, cron_expr: str, at_time: str, timezone: str = "UTC"
) -> str | None:
    """Validate schedule type/expression/zone. Returns error string or None.

    The zone arrives normalized (``_schedule_timezone`` reads a blank one as
    UTC) and is checked for both types: an ``at`` schedule ignores it, but
    the row's invariant is one valid IANA name, so a later switch to ``cron``
    that keeps the stored zone cannot inherit a bad one.
    """
    if schedule_type not in ("cron", "at"):
        return "schedule_type must be 'cron' or 'at'"
    if resolve_zone(timezone) is None:
        return f"Unknown time zone: {timezone}"
    if schedule_type == "cron":
        if not cron_expr:
            return "cron_expr is required when schedule_type is 'cron'"
        from croniter import croniter

        if not croniter.is_valid(cron_expr):
            return f"Invalid cron expression: {cron_expr}"
    if schedule_type == "at":
        if not at_time:
            return "at_time is required when schedule_type is 'at'"
        try:
            dt = datetime.fromisoformat(at_time)
            if dt.tzinfo is None:
                return (
                    "at_time must include a timezone offset (e.g. 2024-01-01T12:00:00Z or +00:00)"
                )
            if dt <= datetime.now(UTC):
                return "at_time must be in the future"
        except ValueError:
            return "at_time must be a valid ISO8601 timestamp with timezone"
    return None


def _resolve_schedule_persona(storage: Any, persona: str) -> tuple[str, str | None]:
    """Validate a schedule's persona slug against the interactive kind.

    Schedules dispatch interactive workstreams, so the persona is resolved
    against that kind — the same eligibility rule the create handler applies,
    surfaced here so a bad slug fails at edit time rather than silently at the
    next firing.  Returns ``(canonical_slug, None)`` on success (the resolved
    row's name, never the raw input, per the persona contract) or
    ``("", error)`` on failure.  Empty persona = kind default, always valid.
    """
    if not persona:
        return "", None
    from turnstone.core.personas import resolve_persona_for_kind

    row, err = resolve_persona_for_kind(storage, persona, "interactive")
    if err:
        return "", err
    return (str(row["name"]) if row else persona), None


def _validate_schedule_project(
    storage: Any, user_id: str, project_id: str
) -> tuple[int, str] | None:
    """Gate attaching a schedule's dispatched workstream to *project_id*.

    Checked against *user_id* — the schedule's ``created_by``, the identity the
    scheduler dispatches under — so the same active-project read rule the node
    enforces at dispatch is applied up front. Returns ``None`` when allowed, else the
    ``(status, message)`` to surface.  Empty project_id = no attach, allowed.
    """
    if not project_id:
        return None
    from turnstone.core.auth import ensure_project_attachable

    return ensure_project_attachable(user_id, project_id, storage=storage)


# The fields that decide when a schedule fires: a change to any recomputes
# next_run, and a value resent unchanged is not a change.
_TIMING_FIELDS = ("schedule_type", "cron_expr", "at_time", "timezone")


def _same_timing_value(field: str, value: str, existing: dict[str, Any]) -> bool:
    """Whether *value* resends the stored timing *field* unchanged.

    ``at_time`` is compared as an instant: the shelf re-emits it in its own
    spelling (UTC offset, minute precision), so a one-shot stored with a
    ``Z`` suffix, another offset or seconds would otherwise read as a
    change on every edit and be rewritten in passing.
    """
    stored = str(existing.get(field) or "")
    if value == stored:
        return True
    if field != "at_time":
        return False
    try:
        return datetime.fromisoformat(value) == datetime.fromisoformat(stored)
    except ValueError:
        return False


def _null_field(body: dict[str, Any]) -> str | None:
    """The first field sent as null, or None when there is none.

    The update schema advertises every field as nullable and the SDK
    forwards a caller's None, but a null has no meaning here.  Read as a
    value it became bool(None) (a schedule disabled), the string "None" (a
    schedule named None) or a zone reset to UTC; read as "not sent" it made
    a caller's intent to clear a privilege-bearing field such as
    auto_approve a silent no-op.  Refusing it keeps both directions loud,
    under one rule for every field on every schedule endpoint.
    """
    for key, value in body.items():
        if value is None:
            return str(key)
    return None


def _schedule_timezone(raw: Any) -> str:
    """The zone a schedule request names; absent or blank is UTC — the
    meaning every schedule had before the zone was stored."""
    return str(raw if raw is not None else "").strip()[:64] or "UTC"


async def admin_preview_schedule(request: Request) -> JSONResponse:
    """POST /v1/api/admin/schedules/preview — validate timing, return next runs.

    Pure compute (no storage): powers the schedule editor's NEXT RUNS read-out,
    re-queried as the user types.  Invalid input is a normal preview outcome
    (the read-out renders the message live), so it answers 200 with
    ``valid: false`` rather than a 4xx.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400

    err = require_permission(request, "admin.schedules")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    null_field = _null_field(body)
    if null_field:
        return JSONResponse({"valid": False, "error": f"{null_field} must not be null", "next": []})

    schedule_type = str(body.get("schedule_type", "")).strip()
    cron_expr = str(body.get("cron_expr", "")).strip()[:256]
    at_time = str(body.get("at_time", "")).strip()[:64]
    timezone = _schedule_timezone(body.get("timezone"))

    verr = _validate_schedule_fields(schedule_type, cron_expr, at_time, timezone)
    if verr:
        return JSONResponse({"valid": False, "error": verr, "next": []})

    if schedule_type == "at":
        return JSONResponse({"valid": True, "error": "", "next": [at_time]})

    runs = next_cron_runs(cron_expr, 3, timezone)
    if runs is None:
        # croniter.is_valid passes these, but the date never exists
        # (e.g. ``0 0 30 2 *``) — a preview outcome, not a server error.
        return JSONResponse(
            {
                "valid": False,
                "error": "Cron expression never matches a real calendar date",
                "next": [],
            }
        )
    # The 'at' branch echoes an offset-bearing ISO; keep next[] uniform so
    # consumers parse every element identically.
    return JSONResponse({"valid": True, "error": "", "next": [r + "+00:00" for r in runs]})


async def admin_list_schedules(request: Request) -> JSONResponse:
    """GET /v1/api/admin/schedules — list all scheduled tasks."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err
    tasks = storage.list_scheduled_tasks()
    for t in tasks:
        _normalize_task_dict(t)
    return JSONResponse({"schedules": tasks})


async def admin_create_schedule(request: Request) -> JSONResponse:
    """POST /v1/api/admin/schedules — create a scheduled task."""
    import uuid

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    null_field = _null_field(body)
    if null_field:
        return JSONResponse({"error": f"{null_field} must not be null"}, status_code=400)

    name = str(body.get("name", "")).strip()[:SCHEDULE_NAME_MAX_CHARS]
    description = str(body.get("description", "")).strip()[:1024]
    schedule_type = str(body.get("schedule_type", "")).strip()
    cron_expr = str(body.get("cron_expr", "")).strip()[:256]
    at_time = str(body.get("at_time", "")).strip()[:64]
    timezone = _schedule_timezone(body.get("timezone"))
    target_mode = str(body.get("target_mode", "auto")).strip()[:256]
    model = str(body.get("model", "")).strip()[:128]
    initial_message = str(body.get("initial_message", "")).strip()[:SCHEDULE_MESSAGE_MAX_CHARS]
    auto_approve, err_resp = _parse_strict_bool(
        body.get("auto_approve"), default=False, field="auto_approve"
    )
    if err_resp is not None:
        return err_resp
    raw_tools = body.get("auto_approve_tools", [])
    auto_approve_tools = raw_tools if isinstance(raw_tools, list) else []
    skill_name = str(body.get("skill", "")).strip()[:256]
    persona = str(body.get("persona", "")).strip()[:64]
    project_id = str(body.get("project_id", "")).strip()[:64]
    enabled, err_resp = _parse_strict_bool(body.get("enabled"), default=True, field="enabled")
    if err_resp is not None:
        return err_resp
    # created_by is the authenticated admin — read via auth_result like every
    # other console endpoint (AuthMiddleware never sets request.state.user_id,
    # so the previous ``state.user_id`` read silently stored ""). It is now
    # load-bearing: the scheduler dispatches under this identity and the node
    # gates the project attach against it, so an empty value would make every
    # project-scoped schedule fail the attach.
    auth_result = getattr(getattr(request, "state", None), "auth_result", None)
    created_by = getattr(auth_result, "user_id", "") or ""

    # Validate notify_targets
    from turnstone.core.notify_targets import validate_notify_targets

    raw_nt = body.get("notify_targets", "[]")
    if isinstance(raw_nt, list):
        import json as _json

        raw_nt = _json.dumps(raw_nt)
    notify_targets, nt_err = validate_notify_targets(raw_nt)
    if nt_err:
        return JSONResponse({"error": nt_err}, status_code=400)

    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    if not initial_message:
        return JSONResponse({"error": "initial_message is required"}, status_code=400)
    if skill_name and not storage.get_prompt_template_by_name(skill_name):
        return JSONResponse({"error": f"Skill not found: {skill_name}"}, status_code=400)
    persona, persona_err = _resolve_schedule_persona(storage, persona)
    if persona_err:
        return JSONResponse({"error": persona_err}, status_code=400)
    project_denied = _validate_schedule_project(storage, created_by, project_id)
    if project_denied is not None:
        status_code, message = project_denied
        return JSONResponse({"error": message}, status_code=status_code)

    validation_err = _validate_schedule_fields(schedule_type, cron_expr, at_time, timezone)
    if validation_err:
        return JSONResponse({"error": validation_err}, status_code=400)

    if not target_mode:
        return JSONResponse({"error": "target_mode is required"}, status_code=400)

    # Cap total schedule count to prevent unbounded growth
    max_schedules = 200
    existing = storage.list_scheduled_tasks()
    if len(existing) >= max_schedules:
        return JSONResponse(
            {"error": f"Maximum of {max_schedules} schedules reached"}, status_code=409
        )

    next_run = compute_next_run(schedule_type, cron_expr, at_time, timezone)
    if schedule_type == "cron" and not next_run:
        # croniter.is_valid passes an expression no calendar date matches;
        # a schedule that can never fire is refused rather than stored.
        return JSONResponse(
            {"error": "Schedule has no next run: " + no_next_run_reason(cron_expr, timezone)},
            status_code=400,
        )
    task_id = uuid.uuid4().hex

    storage.create_scheduled_task(
        task_id=task_id,
        name=name,
        description=description,
        schedule_type=schedule_type,
        cron_expr=cron_expr,
        at_time=at_time,
        target_mode=target_mode,
        model=model,
        initial_message=initial_message,
        auto_approve=auto_approve,
        auto_approve_tools=auto_approve_tools,
        created_by=created_by,
        next_run=next_run if enabled else "",
        timezone=timezone,
        skill=skill_name,
        notify_targets=notify_targets,
        persona=persona,
        project_id=project_id,
    )

    if not enabled:
        # Storage backends default enabled=1 on create; persist user's choice
        storage.update_scheduled_task(task_id, enabled=False)

    task = storage.get_scheduled_task(task_id)
    if task:
        _normalize_task_dict(task)
    return JSONResponse(task)


async def admin_get_schedule(request: Request) -> JSONResponse:
    """GET /v1/api/admin/schedules/{task_id} — get single task."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err
    task_id = request.path_params["task_id"]
    task = storage.get_scheduled_task(task_id)
    if task is None:
        return JSONResponse({"error": "Schedule not found"}, status_code=404)
    _normalize_task_dict(task)
    return JSONResponse(task)


async def admin_update_schedule(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/schedules/{task_id} — partial update."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err
    task_id = request.path_params["task_id"]

    existing = storage.get_scheduled_task(task_id)
    if existing is None:
        return JSONResponse({"error": "Schedule not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    null_field = _null_field(body)
    if null_field:
        return JSONResponse({"error": f"{null_field} must not be null"}, status_code=400)

    updates: dict[str, Any] = {}
    if "name" in body:
        updates["name"] = str(body["name"]).strip()[:SCHEDULE_NAME_MAX_CHARS]
    if "description" in body:
        updates["description"] = str(body["description"]).strip()[:1024]
    if "schedule_type" in body:
        updates["schedule_type"] = str(body["schedule_type"]).strip()
    if "cron_expr" in body:
        updates["cron_expr"] = str(body["cron_expr"]).strip()[:256]
    if "at_time" in body:
        updates["at_time"] = str(body["at_time"]).strip()[:64]
    if "timezone" in body:
        # On create a blank zone is UTC, since there is no prior meaning to
        # lose; on update it would silently re-zone the schedule, so a change
        # has to name a zone.
        if not str(body["timezone"]).strip():
            return JSONResponse(
                {"error": "timezone must not be blank; name a zone to change it"},
                status_code=400,
            )
        updates["timezone"] = _schedule_timezone(body["timezone"])
    if "target_mode" in body:
        updates["target_mode"] = str(body["target_mode"]).strip()[:256]
    if "model" in body:
        updates["model"] = str(body["model"]).strip()[:128]
    if "initial_message" in body:
        updates["initial_message"] = str(body["initial_message"]).strip()[
            :SCHEDULE_MESSAGE_MAX_CHARS
        ]
    if "auto_approve" in body:
        auto_approve, err_resp = _parse_strict_bool(
            body["auto_approve"], default=False, field="auto_approve"
        )
        if err_resp is not None:
            return err_resp
        updates["auto_approve"] = auto_approve
    if "auto_approve_tools" in body:
        raw = body["auto_approve_tools"]
        updates["auto_approve_tools"] = raw if isinstance(raw, list) else []
    if "skill" in body:
        skill_val = str(body["skill"]).strip()[:256]
        if skill_val and not storage.get_prompt_template_by_name(skill_val):
            return JSONResponse({"error": f"Skill not found: {skill_val}"}, status_code=400)
        updates["skill"] = skill_val
    if "persona" in body:
        persona_val = str(body["persona"]).strip()[:64]
        # Re-validate only when the persona actually changes: the edit shelf
        # always resends the current slug, and a schedule whose persona was
        # since disabled (or the picker couldn't show) must stay editable for
        # its other fields. A stale persona still fails loudly at dispatch,
        # where the node re-resolves it.
        if persona_val != (existing.get("persona") or ""):
            persona_val, persona_err = _resolve_schedule_persona(storage, persona_val)
            if persona_err:
                return JSONResponse({"error": persona_err}, status_code=400)
        updates["persona"] = persona_val
    if "project_id" in body:
        project_val = str(body["project_id"]).strip()[:64]
        # Re-gate only when the project actually changes: the edit shelf
        # resends the current value, and membership churn (or a project the
        # editing admin can't see) must not block unrelated edits — the node
        # re-gates against the owner at dispatch. On an actual change, the
        # schedule dispatches under created_by and the node gates the attach
        # against it, so a schedule created before the created_by fix ("")
        # could never attach. When a project is assigned to such an orphaned
        # schedule, adopt the editing admin as its owner (never overriding a
        # real created_by) and persist it so the create-time check and the
        # dispatch identity agree.
        if project_val != (existing.get("project_id") or ""):
            editing_admin = (
                getattr(
                    getattr(getattr(request, "state", None), "auth_result", None),
                    "user_id",
                    "",
                )
                or ""
            )
            owner = existing.get("created_by", "") or editing_admin
            project_denied = _validate_schedule_project(storage, owner, project_val)
            if project_denied is not None:
                status_code, message = project_denied
                return JSONResponse({"error": message}, status_code=status_code)
            if project_val and not existing.get("created_by", ""):
                updates["created_by"] = owner
        updates["project_id"] = project_val
    if "enabled" in body:
        enabled, err_resp = _parse_strict_bool(body["enabled"], default=True, field="enabled")
        if err_resp is not None:
            return err_resp
        updates["enabled"] = enabled
    if "notify_targets" in body:
        from turnstone.core.notify_targets import validate_notify_targets

        raw_nt = body["notify_targets"]
        if isinstance(raw_nt, list):
            import json as _json

            raw_nt = _json.dumps(raw_nt)
        nt_str, nt_err = validate_notify_targets(raw_nt)
        if nt_err:
            return JSONResponse({"error": nt_err}, status_code=400)
        updates["notify_targets"] = nt_str

    # Only a value that differs from the stored one is a change: the edit
    # shelf resends every timing field on any edit, and a schedule whose
    # zone this host can no longer resolve must stay editable for its other
    # fields rather than fail re-validation of timing it did not touch.
    for field in _TIMING_FIELDS:
        if field in updates and _same_timing_value(field, updates[field], existing):
            del updates[field]
    # The shelf resends the enabled flag on every edit as well: only a
    # transition is a toggle, so a name edit neither re-validates timing an
    # enabled schedule already has nor advances a pending next_run.
    was_enabled = bool(existing.get("enabled", 1))
    if "enabled" in updates and updates["enabled"] == was_enabled:
        del updates["enabled"]

    stype = updates.get("schedule_type", existing["schedule_type"])
    cexpr = updates.get("cron_expr", existing["cron_expr"])
    atime = updates.get("at_time", existing["at_time"])
    tzone = updates.get("timezone", existing.get("timezone") or "UTC")
    timing_changed = any(field in updates for field in _TIMING_FIELDS)
    enabled = updates.get("enabled", was_enabled)
    # Validate the timing when it changes, and again on re-enable: a
    # one-shot's time may have passed, and a zone may no longer resolve on
    # this host — refused here rather than re-enabled with no next run.
    if timing_changed or ("enabled" in updates and enabled):
        validation_err = _validate_schedule_fields(stype, cexpr, atime, tzone)
        if validation_err:
            return JSONResponse({"error": validation_err}, status_code=400)

    # Recompute next_run if the timing changed or enabled toggled
    if timing_changed or "enabled" in updates:
        if enabled:
            next_run = compute_next_run(stype, cexpr, atime, tzone)
            if stype == "cron" and not next_run:
                return JSONResponse(
                    {"error": "Schedule has no next run: " + no_next_run_reason(cexpr, tzone)},
                    status_code=400,
                )
            updates["next_run"] = next_run
        else:
            updates["next_run"] = ""

    storage.update_scheduled_task(task_id, **updates)
    task = storage.get_scheduled_task(task_id)
    if task:
        _normalize_task_dict(task)
    return JSONResponse(task)


async def admin_delete_schedule(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/schedules/{task_id} — delete task + runs."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err
    task_id = request.path_params["task_id"]
    if storage.delete_scheduled_task(task_id):
        return JSONResponse({"status": "ok"})
    return JSONResponse({"error": "Schedule not found"}, status_code=404)


async def admin_list_schedule_runs(request: Request) -> JSONResponse:
    """GET /v1/api/admin/schedules/{task_id}/runs — run history."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.schedules")
    if err:
        return err
    task_id = request.path_params["task_id"]

    # Verify task exists
    if storage.get_scheduled_task(task_id) is None:
        return JSONResponse({"error": "Schedule not found"}, status_code=404)

    try:
        limit = max(1, min(int(request.query_params.get("limit", "50")), 200))
    except (ValueError, TypeError):
        limit = 50
    runs = storage.list_task_runs(task_id, limit=limit)
    return JSONResponse({"runs": runs})


# ---------------------------------------------------------------------------
# Admin API endpoints — watches (aggregated from nodes)
# ---------------------------------------------------------------------------


async def admin_list_watches(request: Request) -> JSONResponse:
    """GET /v1/api/admin/watches — aggregate watches from all nodes."""
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.watches")
    if err:
        return err
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _fetch_node(node: dict[str, Any]) -> list[dict[str, Any]]:
        server_url = (node.get("server_url") or "").rstrip("/")
        if not server_url:
            return []
        async with sem:
            try:
                resp = await client.get(f"{server_url}/v1/api/watches", headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    watches: list[dict[str, Any]] = data.get("watches", [])
                    # Tag each watch with node_id in case the server omits it
                    for w in watches:
                        if not w.get("node_id"):
                            w["node_id"] = node["node_id"]
                    return watches
            except Exception:
                log.debug(
                    "Failed to fetch watches from node %s",
                    node.get("node_id"),
                    exc_info=True,
                )
        return []

    tasks = [_fetch_node(n) for n in nodes]
    results = await asyncio.gather(*tasks)
    all_watches: list[dict[str, Any]] = []
    for batch in results:
        all_watches.extend(batch)
    # Sort: active first, then by created descending (stable sort trick)
    all_watches.sort(key=lambda w: w.get("created", ""), reverse=True)
    all_watches.sort(key=lambda w: not w.get("active", False))
    return JSONResponse({"watches": all_watches})


_VALID_WATCH_ID = re.compile(r"^[a-fA-F0-9]+$")

# Max concurrent outbound requests when fanning out to cluster nodes.
# Must stay below the httpx2 pool limit (set in _lifespan) to leave
# headroom for non-fan-out proxy traffic (UI proxying, SSE streams).
_NODE_FAN_OUT_LIMIT = 200  # fallback; prefer cluster.node_fan_out_limit from storage


def _get_fan_out_limit(request: Request) -> int:
    """Return the fan-out limit cached at startup on app.state."""
    return int(getattr(request.app.state, "fan_out_limit", _NODE_FAN_OUT_LIMIT))


async def admin_cancel_watch(request: Request) -> Response:
    """POST /v1/api/admin/watches/{watch_id}/cancel — proxy cancel to the owning node."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400

    err = require_permission(request, "admin.watches")
    if err:
        return err
    watch_id = request.path_params["watch_id"]
    if not watch_id or not _VALID_WATCH_ID.match(watch_id) or len(watch_id) > 128:
        return JSONResponse({"error": "Invalid watch_id"}, status_code=400)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    node_id = str(body.get("node_id", "") or request.query_params.get("node_id", "")).strip()
    if not node_id:
        return JSONResponse({"error": "node_id is required"}, status_code=400)

    server_url = _get_server_url(request, node_id)
    if not server_url:
        return JSONResponse({"error": "Node not found"}, status_code=404)

    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = {"Content-Type": "application/json"}
    headers.update(_proxy_auth_headers(request))
    try:
        resp = await client.post(
            f"{server_url}/v1/api/watches/{watch_id}/cancel",
            content=b"{}",
            headers=headers,
        )
    except REQUEST_FAILURES as exc:
        return _upstream_failure(exc, "the node", unreachable="Node unreachable")
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ---------------------------------------------------------------------------
# Admin API endpoints — governance (roles, orgs, policies, templates, usage, audit)
# ---------------------------------------------------------------------------


def _audit_context(request: Request) -> tuple[str, str]:
    """Extract (user_id, ip_address) from request for audit logging."""
    from turnstone.core.web_helpers import audit_context

    return audit_context(request)


_VALID_PERMISSIONS = frozenset(
    {
        "read",
        "write",
        "approve",
        "admin.users",
        "admin.roles",
        "admin.orgs",
        "admin.policies",
        "admin.prompt_policies",
        "admin.skills",
        "admin.audit",
        "admin.usage",
        "admin.schedules",
        "admin.watches",
        "admin.judge",
        "admin.memories",
        "admin.nodes",
        "admin.settings",
        "admin.mcp",
        "admin.models",
        # Coordinator workstream kind — granted to builtin-admin via
        # migration 040 so admins can create / manage coordinator
        # sessions out of the box.  Also grantable to non-admin users
        # via a custom role when per-user opt-in is desired.
        "admin.coordinator",
        # Cluster-wide live workstream inspect — troubleshooting
        # surface for GET /v1/api/cluster/ws/{ws_id}/detail.  Granted
        # to builtin-admin via migration 040.
        "admin.cluster.inspect",
        # Model-facing write capability over the skill catalog.  Gates
        # the ``skills(action=create|update|enable|disable)`` tool path
        # (in-process, not HTTP — distinct from ``admin.skills`` which
        # gates admin-UI traffic).  Default-ungranted on every role
        # including builtin-admin — operators must opt themselves in
        # explicitly before their coordinator sessions can mutate the
        # catalog.
        "model.skills.write",
        # Coordinator out-of-band send capability — granted to
        # ``builtin-admin`` by migration 042 but previously absent
        # from this validator, which made it impossible to add to a
        # custom role or restore via the overrides editor.
        "coordinator.trust.send",
        "tools.approve",
        "workstreams.create",
        "workstreams.close",
        "conversation.modify",
        # Direct node filesystem browsing, distinct from tool execution.
        "files.read",
        "files.write",
        # Projects — shared resource containers.  Granted to builtin-admin via
        # migration 062; grantable to non-admin users via a custom role.
        # ``project.read``/``project.write`` compose with the per-project ACL
        # (owner / member / public) in ``auth.user_can_access_project``.
        "project.create",
        "project.read",
        "project.write",
        # Project deletion — destroys the container and its scoped memory, so
        # it is a distinct capability from project.write (admin-default).
        "project.delete",
        # Personas — workstream capability-envelope templates.  Granted to
        # builtin-admin via migration 063; grantable outward via custom
        # roles / the overrides editor (selection at workstream creation is
        # deliberately ungated — these gate authoring and management only).
        "persona.create",
        "persona.read",
        "persona.write",
    }
)


def _enrich_role(row: dict[str, Any], eff: dict[str, list[str]]) -> dict[str, Any]:
    """Add overlay fields (effective / grants / revokes) to a role dict.

    For builtin rows, ``effective`` is the post-overlay set; for custom
    rows it's just the parsed ``permissions`` column with empty deltas.
    Keeps a single round-trip shape so the admin UI can render chips +
    "modified" indicators without per-row fetches.

    Caller supplies the prefetched ``eff`` dict from
    :meth:`effective_role_permissions_bulk` so admin_list_roles needs
    one storage round-trip total instead of 1 + 2*builtin_count.
    """
    return {
        **row,
        "effective": eff["effective"],
        "grants": eff["grants"] if row.get("builtin") else [],
        "revokes": eff["revokes"] if row.get("builtin") else [],
    }


async def admin_list_roles(request: Request) -> JSONResponse:
    """GET /v1/api/admin/roles — list all roles with overlay info."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err
    rows = storage.list_roles()
    eff_map = storage.effective_role_permissions_bulk([r["role_id"] for r in rows])
    return JSONResponse(
        {
            "roles": [
                _enrich_role(
                    r, eff_map.get(r["role_id"], {"effective": [], "grants": [], "revokes": []})
                )
                for r in rows
            ]
        }
    )


async def admin_create_role(request: Request) -> JSONResponse:
    """POST /v1/api/admin/roles — create a new role."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import is_valid_username, require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:128]
    display_name = str(body.get("display_name", "")).strip()[:256]
    permissions = str(body.get("permissions", "")).strip()

    if not is_valid_username(name):
        return JSONResponse(
            {"error": "Invalid name (1-64 chars: letters, digits, . _ -)"},
            status_code=400,
        )
    if not display_name:
        display_name = name

    # Validate permissions against the allowed set
    if permissions:
        perm_list = [p.strip() for p in permissions.split(",") if p.strip()]
        invalid = [p for p in perm_list if p not in _VALID_PERMISSIONS]
        if invalid:
            return JSONResponse(
                {"error": f"Invalid permissions: {', '.join(invalid)}"},
                status_code=400,
            )

    # Check for duplicate name
    if storage.get_role_by_name(name) is not None:
        return JSONResponse({"error": f"Role '{name}' already exists"}, status_code=409)

    role_id = uuid.uuid4().hex
    storage.create_role(
        role_id=role_id,
        name=name,
        display_name=display_name,
        permissions=permissions,
        builtin=False,
        org_id="",
    )

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "role.create", "role", role_id, {"name": name}, ip)

    role = storage.get_role(role_id)
    if role is None:
        return JSONResponse({"error": "Role creation failed"}, status_code=500)
    return JSONResponse(role)


async def admin_update_role(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/roles/{role_id} — update a custom role."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err

    role_id = request.path_params["role_id"]
    existing = storage.get_role(role_id)
    if existing is None:
        return JSONResponse({"error": "Role not found"}, status_code=404)
    if existing.get("builtin"):
        return JSONResponse({"error": "Cannot modify builtin role"}, status_code=400)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    updates: dict[str, Any] = {}
    if "display_name" in body:
        updates["display_name"] = str(body["display_name"]).strip()[:256]
    if "permissions" in body:
        raw_perms = str(body["permissions"]).strip()
        if raw_perms:
            perm_list = [p.strip() for p in raw_perms.split(",") if p.strip()]
            invalid = [p for p in perm_list if p not in _VALID_PERMISSIONS]
            if invalid:
                return JSONResponse(
                    {"error": f"Invalid permissions: {', '.join(invalid)}"},
                    status_code=400,
                )
        updates["permissions"] = raw_perms

    storage.update_role(role_id, **updates)

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "role.update", "role", role_id, updates, ip)

    role = storage.get_role(role_id)
    return JSONResponse(role)


async def admin_delete_role(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/roles/{role_id} — delete a custom role."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err

    role_id = request.path_params["role_id"]
    existing = storage.get_role(role_id)
    if existing is None:
        return JSONResponse({"error": "Role not found"}, status_code=404)
    if existing.get("builtin"):
        return JSONResponse({"error": "Cannot delete builtin role"}, status_code=400)

    storage.delete_role(role_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "role.delete",
        "role",
        role_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse({"status": "ok"})


async def admin_role_effective(request: Request) -> JSONResponse:
    """GET /v1/api/admin/roles/{role_id}/effective — baseline + overrides."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err

    role_id = request.path_params["role_id"]
    if storage.get_role(role_id) is None:
        return JSONResponse({"error": "Role not found"}, status_code=404)
    return JSONResponse(storage.effective_role_permissions(role_id))


def _check_admin_lockout(
    storage: Any,
    role_id: str,
    grants: set[str],
    revokes: set[str],
) -> JSONResponse | None:
    """Refuse override changes that would leave nobody with admin.roles.

    ``admin.roles`` is the only permission whose loss is self-locking —
    without it, no user can reach the Roles tab to undo the change.  Other
    revoked permissions (``model.skills.write``, ``admin.skills``, etc.)
    can always be restored by an admin, so they don't get this guard.

    PUT-replace semantics on ``set_role_overrides`` mean the lockout
    surface isn't just "did the new payload revoke admin.roles" — it's
    also "did the new payload omit a previously-granted admin.roles
    override."  Either path lands at the same effective state, so the
    check computes the post-PUT effective set on the target role and
    falls through to a bulk users_with_permission query for any user
    who retains the perm via another role.

    Two queries total (one ``get_role`` for the target's baseline, one
    join over ``user_roles ⋈ roles`` plus IN-fetch on overrides for the
    builtin role ids), regardless of cluster user/role count.  Caller
    is expected to wrap this in ``asyncio.to_thread`` since both
    SQLite and asyncpg-via-sync-wrapper open new connections.
    """
    role = storage.get_role(role_id)
    if role is None:
        return None  # caller already validated existence; defensive no-op
    baseline = fold_role_permissions(str(role.get("permissions") or ""))
    # Simulate the proposed PUT on the target role.  If admin.roles
    # survives there, every user assigned to the target keeps it; we're
    # done.
    target_effective = fold_role_permissions(baseline, grants=grants, revokes=revokes)
    if "admin.roles" in target_effective:
        return None
    # admin.roles is leaving the target role.  Only need a single user
    # who still holds it through some OTHER role to keep the cluster
    # recoverable.  ``exclude_role_id`` makes that one SQL question
    # instead of N+M round-trips.
    if storage.users_with_permission("admin.roles", exclude_role_id=role_id):
        return None
    return JSONResponse(
        {"error": "Refusing change: would leave no user with admin.roles"},
        status_code=409,
    )


async def admin_role_overrides(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/roles/{role_id}/overrides — replace grant/revoke set."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.roles")
    if err:
        return err

    role_id = request.path_params["role_id"]
    existing = storage.get_role(role_id)
    if existing is None:
        return JSONResponse({"error": "Role not found"}, status_code=404)
    if not existing.get("builtin"):
        return JSONResponse(
            {"error": "Overrides apply only to builtin roles; edit custom roles directly"},
            status_code=400,
        )

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    grant_list = body.get("grant", []) or []
    revoke_list = body.get("revoke", []) or []
    if not isinstance(grant_list, list) or not isinstance(revoke_list, list):
        return JSONResponse({"error": "grant and revoke must be arrays"}, status_code=400)
    grants = {str(p) for p in grant_list}
    revokes = {str(p) for p in revoke_list}

    invalid = sorted((grants | revokes) - _VALID_PERMISSIONS)
    if invalid:
        return JSONResponse(
            {"error": f"Invalid permissions: {', '.join(invalid)}"},
            status_code=400,
        )
    if grants & revokes:
        return JSONResponse(
            {"error": "A permission cannot appear in both grant and revoke"},
            status_code=400,
        )

    # Strip no-ops: grants already in baseline and revokes not in baseline both
    # have zero effect on the merged set. Storing them wastes rows and clutters
    # the audit detail without changing behavior.
    baseline = {p.strip() for p in (existing.get("permissions") or "").split(",") if p.strip()}
    grants = grants - baseline
    revokes = revokes & baseline

    # Block in a worker thread — even bulk-querying the lockout state
    # touches sync DB connections (SQLite open, asyncpg sync wrapper)
    # and should never run inline on the asyncio event loop.
    lockout = await asyncio.to_thread(_check_admin_lockout, storage, role_id, grants, revokes)
    if lockout is not None:
        return lockout

    audit_uid, ip = _audit_context(request)
    storage.set_role_overrides(role_id, grants, revokes, created_by=audit_uid)
    record_audit(
        storage,
        audit_uid,
        "role.overrides.set",
        "role",
        role_id,
        {"grants": sorted(grants), "revokes": sorted(revokes)},
        ip,
    )

    return JSONResponse(storage.effective_role_permissions(role_id))


async def admin_list_user_roles(request: Request) -> JSONResponse:
    """GET /v1/api/admin/users/{user_id}/roles — list roles assigned to a user."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    user_id = request.path_params["user_id"]
    return JSONResponse({"roles": storage.list_user_roles(user_id)})


async def admin_assign_role(request: Request) -> JSONResponse:
    """POST /v1/api/admin/users/{user_id}/roles — assign a role to a user."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    user_id = request.path_params["user_id"]

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    role_id = str(body.get("role_id", "")).strip()
    if not role_id:
        return JSONResponse({"error": "role_id is required"}, status_code=400)

    audit_uid, ip = _audit_context(request)

    # Validate that user exists
    if storage.get_user(user_id) is None:
        return JSONResponse({"error": "User not found"}, status_code=404)

    # Validate that role exists
    target_role = storage.get_role(role_id)
    if target_role is None:
        return JSONResponse({"error": "Role not found"}, status_code=404)

    # Prevent self-assignment
    auth_result = getattr(request.state, "auth_result", None)
    if auth_result and auth_result.user_id == user_id:
        return JSONResponse({"error": "Cannot modify own role assignments"}, status_code=403)

    # Ensure caller holds all permissions present in the target role.
    # Read the EFFECTIVE perm set (post-overlay) rather than the raw
    # ``permissions`` baseline column — builtin roles can carry an
    # override layer added via PUT ``/v1/api/admin/roles/{id}/overrides``,
    # and skipping the overlay here would let an admin.roles holder
    # silently bypass the subset gate by granting a perm to e.g.
    # builtin-operator before assigning that role to a new user.
    target_perms = set(storage.effective_role_permissions(role_id)["effective"])
    if (
        auth_result
        and auth_result.permissions
        and not target_perms.issubset(auth_result.permissions)
    ):
        return JSONResponse(
            {"error": "Cannot assign role with permissions you do not hold"},
            status_code=403,
        )

    try:
        storage.assign_role(user_id, role_id, assigned_by=audit_uid)
    except ValueError:
        # The storage transaction revalidates both parents after the checks
        # above. A concurrent user/role deletion must fail closed without an
        # orphan assignment or a misleading success response.
        if storage.get_user(user_id) is None:
            return JSONResponse({"error": "User not found"}, status_code=404)
        if storage.get_role(role_id) is None:
            return JSONResponse({"error": "Role not found"}, status_code=404)
        raise
    record_audit(
        storage,
        audit_uid,
        "role.assign",
        "user",
        user_id,
        {"role_id": role_id},
        ip,
    )

    return JSONResponse({"status": "ok"})


async def admin_unassign_role(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/users/{user_id}/roles/{role_id} — unassign a role."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.users")
    if err:
        return err

    user_id = request.path_params["user_id"]
    role_id = request.path_params["role_id"]

    audit_uid, ip = _audit_context(request)

    # Prevent self-modification
    if audit_uid and audit_uid == user_id:
        return JSONResponse({"error": "Cannot modify own role assignments"}, status_code=403)

    if storage.unassign_role(user_id, role_id):
        record_audit(
            storage,
            audit_uid,
            "role.unassign",
            "user",
            user_id,
            {"role_id": role_id},
            ip,
        )
        return JSONResponse({"status": "ok"})
    return JSONResponse({"error": "Role assignment not found"}, status_code=404)


async def admin_list_orgs(request: Request) -> JSONResponse:
    """GET /v1/api/admin/orgs — list all organizations."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.orgs")
    if err:
        return err
    return JSONResponse({"orgs": storage.list_orgs()})


async def admin_get_org(request: Request) -> JSONResponse:
    """GET /v1/api/admin/orgs/{org_id} — get a single organization."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.orgs")
    if err:
        return err

    org_id = request.path_params["org_id"]
    org = storage.get_org(org_id)
    if org is None:
        return JSONResponse({"error": "Organization not found"}, status_code=404)
    return JSONResponse(org)


async def admin_update_org(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/orgs/{org_id} — update an organization."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.orgs")
    if err:
        return err

    org_id = request.path_params["org_id"]
    existing = storage.get_org(org_id)
    if existing is None:
        return JSONResponse({"error": "Organization not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    updates: dict[str, Any] = {}
    if "display_name" in body:
        updates["display_name"] = str(body["display_name"]).strip()[:256]
    if "settings" in body:
        settings_str = str(body["settings"]).strip()
        try:
            json.loads(settings_str)
        except (ValueError, TypeError, RecursionError):
            return JSONResponse({"error": "settings must be valid JSON"}, status_code=400)
        updates["settings"] = settings_str

    storage.update_org(org_id, **updates)

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "org.update", "org", org_id, updates, ip)

    org = storage.get_org(org_id)
    return JSONResponse(org)


async def admin_list_policies(request: Request) -> JSONResponse:
    """GET /v1/api/admin/policies — list all tool policies."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.policies")
    if err:
        return err
    return JSONResponse({"policies": storage.list_tool_policies()})


async def admin_create_policy(request: Request) -> JSONResponse:
    """POST /v1/api/admin/policies — create a tool policy."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.policies")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:256]
    tool_pattern = str(body.get("tool_pattern", "")).strip()[:256]
    action = str(body.get("action", "")).strip().lower()
    priority = int(body.get("priority", 0)) if isinstance(body.get("priority"), (int, float)) else 0
    org_id = str(body.get("org_id", "")).strip()[:64]
    enabled = bool(body.get("enabled", True))

    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    if not tool_pattern:
        return JSONResponse({"error": "tool_pattern is required"}, status_code=400)
    if action not in ("allow", "deny", "ask"):
        return JSONResponse(
            {"error": "action must be one of: allow, deny, ask"},
            status_code=400,
        )

    audit_uid, ip = _audit_context(request)

    policy_id = uuid.uuid4().hex
    storage.create_tool_policy(
        policy_id=policy_id,
        name=name,
        tool_pattern=tool_pattern,
        action=action,
        priority=priority,
        org_id=org_id,
        enabled=enabled,
        created_by=audit_uid,
    )
    # Drop the cached policy snapshot so the next ``approve_tools`` read
    # picks up this rule without waiting for the TTL window to expire.
    from turnstone.core.policy import invalidate_policy_cache

    invalidate_policy_cache(org_id)

    record_audit(
        storage,
        audit_uid,
        "policy.create",
        "policy",
        policy_id,
        {"name": name},
        ip,
    )

    policy = storage.get_tool_policy(policy_id)
    return JSONResponse(policy)


async def admin_update_policy(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/policies/{policy_id} — update a tool policy."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.policies")
    if err:
        return err

    policy_id = request.path_params["policy_id"]
    existing = storage.get_tool_policy(policy_id)
    if existing is None:
        return JSONResponse({"error": "Policy not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    updates: dict[str, Any] = {}
    if "name" in body:
        updates["name"] = str(body["name"]).strip()[:256]
    if "tool_pattern" in body:
        updates["tool_pattern"] = str(body["tool_pattern"]).strip()[:256]
    if "action" in body:
        act = str(body["action"]).strip().lower()
        if act not in ("allow", "deny", "ask"):
            return JSONResponse(
                {"error": "action must be one of: allow, deny, ask"},
                status_code=400,
            )
        updates["action"] = act
    if "priority" in body:
        updates["priority"] = (
            int(body["priority"]) if isinstance(body["priority"], (int, float)) else 0
        )
    if "enabled" in body:
        updates["enabled"] = bool(body["enabled"])

    storage.update_tool_policy(policy_id, **updates)
    # Drop the cached policy snapshot so the next ``approve_tools`` read
    # picks up this update without waiting for the TTL window. Use the
    # existing row's org_id so the right slot is invalidated.
    from turnstone.core.policy import invalidate_policy_cache

    invalidate_policy_cache(existing.get("org_id", "") if isinstance(existing, dict) else None)

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "policy.update", "policy", policy_id, updates, ip)

    policy = storage.get_tool_policy(policy_id)
    return JSONResponse(policy)


async def admin_delete_policy(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/policies/{policy_id} — delete a tool policy."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.policies")
    if err:
        return err

    policy_id = request.path_params["policy_id"]
    existing = storage.get_tool_policy(policy_id)
    if existing is None:
        return JSONResponse({"error": "Policy not found"}, status_code=404)

    storage.delete_tool_policy(policy_id)
    # Drop the cached policy snapshot so the next ``approve_tools`` read
    # stops applying the deleted rule. Use the existing row's org_id.
    from turnstone.core.policy import invalidate_policy_cache

    invalidate_policy_cache(existing.get("org_id", "") if isinstance(existing, dict) else None)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "policy.delete",
        "policy",
        policy_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Admin: Skills (thin layer over prompt templates with extended fields)
# ---------------------------------------------------------------------------

# Re-exported from the shared validator module (top-of-file import) so
# both this HTTP path and the model-tool path
# (``ChatSession._exec_skills_update``) read the same source of truth
# for runtime-field membership.  Drift between the two would let one
# surface accept a field the other rejects.
_SKILL_RUNTIME_CONFIG_FIELDS = SKILL_RUNTIME_CONFIG_FIELDS


def _parse_skill_session_config(body: dict[str, Any]) -> tuple[dict[str, Any], JSONResponse | None]:
    """HTTP adapter over :func:`parse_skill_session_config`.

    Validation lives in ``turnstone.core.skill_field_validation`` so the
    in-process model-tool path (``_exec_skills_*``) shares the exact same
    rules — neither side can drift.  This wrapper translates a non-None
    string error into a 400 JSONResponse for the admin endpoint.
    """
    from turnstone.core.skill_field_validation import parse_skill_session_config

    fields, err = parse_skill_session_config(body)
    if err:
        return {}, JSONResponse({"error": err}, status_code=400)
    return fields, None


def _canonicalize_skill_string_list(raw: Any) -> str:
    """Normalize the wire shape of a JSON-array-string skill field.

    Accepts a Python list, a JSON-array string, a comma-separated
    string, ``None``, or an empty value, and returns the canonical
    JSON-array string ready for storage.  Used for ``paths`` today;
    follow-up PRs (#572) reuse this for ``arguments`` once the wire
    contract on that field stabilises.

    ``None`` and unparseable JSON both collapse to ``"[]"`` — a client
    that sends ``{"paths": null}`` deliberately intends "no value", not
    a CSV-split corruption of the literal string ``"None"``.  Empty
    list elements are trimmed out so the stored array never carries
    blank strings.

    Note: this helper's ``None``-to-``"[]"`` rule is the **normalization**
    contract.  The update endpoint (`admin_update_skill`) intercepts
    ``body["paths"] is None`` *before* calling this helper and treats
    it as "leave unchanged" — that's the update-semantics contract,
    layered on top of normalization rather than baked in here.  Both
    contracts coexist intentionally: create defaults to empty, update
    skips no-ops.
    """
    import json as _json

    if raw is None:
        return "[]"
    if isinstance(raw, list):
        return _json.dumps([str(p).strip() for p in raw if str(p).strip()])
    candidate = str(raw).strip()
    if not candidate:
        return "[]"
    if candidate.startswith("["):
        try:
            parsed = _json.loads(candidate)
        except (ValueError, TypeError, RecursionError):
            return "[]"
        if not isinstance(parsed, list):
            return "[]"
        return _json.dumps([str(p).strip() for p in parsed if str(p).strip()])
    return _json.dumps([p.strip() for p in candidate.split(",") if p.strip()])


def _parse_strict_bool(
    raw: Any, *, default: bool, field: str = ""
) -> tuple[bool, JSONResponse | None]:
    """Strictly parse a boolean-shaped admin body field.

    Accepts:
    * Python ``bool`` (canonical JSON ``true``/``false``)
    * ``int`` ``0`` or ``1``

    ``None`` (a key read with ``body.get`` that is absent, or a JSON
    null) returns ``(default, None)``.  A caller for which a sent null
    must not fall back to *default* refuses it first, as the schedule
    endpoints do with :func:`_null_field`.

    Anything else returns a 400 ``JSONResponse`` — admin clients on
    this surface speak typed JSON, and silently coercing the string
    ``"false"`` (which Python truthiness reads as ``True``) would flip
    a field opposite to the obvious intent.  Caught by ``/review`` on
    PR #577: ``bool(body.get(..., False))`` accepted strings unsafely.
    The error names *field* when one is given.

    Returns ``(value, None)`` on success or ``(default, response_400)``
    on failure — callers return the 400 early.
    """
    if isinstance(raw, bool):
        return raw, None
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw), None
    if raw is None:
        return default, None
    return default, JSONResponse(
        {"error": f"{field or 'boolean field'} expects true/false (or 0/1)"},
        status_code=400,
    )


def _skill_to_response(r: dict[str, Any], resource_count: int = 0) -> dict[str, Any]:
    """Convert a storage skill dict to a JSON-safe response dict."""
    import json as _json

    tags: list[str] = []
    with contextlib.suppress(ValueError, TypeError, RecursionError):
        tags = _json.loads(r.get("tags", "[]"))
    return {
        "template_id": r.get("template_id", ""),
        "name": r.get("name", ""),
        "category": r.get("category", ""),
        "description": r.get("description", ""),
        "content": r.get("content", ""),
        "tags": tags,
        "origin": r.get("origin", "manual"),
        "mcp_server": r.get("mcp_server", ""),
        "readonly": r.get("readonly", False),
        "author": r.get("author", ""),
        "version": r.get("version", "1.0.0"),
        "variables": r.get("variables", "[]"),
        "token_estimate": r.get("token_estimate", 0),
        "source_url": r.get("source_url", ""),
        "org_id": r.get("org_id", ""),
        "created_by": r.get("created_by", ""),
        # Session config fields
        "auto_approve": r.get("auto_approve", False),
        # Coerce the legacy ``"{}"`` sentinel from rows pre-migration 051;
        # the field is contractually a JSON-array string everywhere else.
        "notify_on_complete": (
            "[]"
            if (r.get("notify_on_complete") or "[]") == "{}"
            else r.get("notify_on_complete", "[]")
        ),
        "enabled": r.get("enabled", True),
        "priority": r.get("priority", 0),
        "allowed_tools": r.get("allowed_tools", "[]"),
        "license": r.get("license", ""),
        "compatibility": r.get("compatibility", ""),
        "kind": r.get("kind", "any"),
        "risk_level": r.get("risk_level", ""),
        "scan_report": r.get("scan_report", "{}"),
        "scan_version": r.get("scan_version", ""),
        # SKILL.md spec uplift (migration 056).  ``paths`` and
        # ``arguments`` are JSON-array strings on the wire to match
        # ``allowed_tools`` / ``notify_on_complete``; the admin UI
        # parses them client-side.
        "paths": r.get("paths", "[]"),
        "hidden_from_menu": r.get("hidden_from_menu", False),
        "arguments": r.get("arguments", "[]"),
        "argument_hint": r.get("argument_hint", ""),
        "resource_count": resource_count,
        "created": r.get("created", ""),
        "updated": r.get("updated", ""),
    }


async def admin_list_skills(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills — list all skills."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err
    params = dict(request.query_params)
    limit = _parse_int(params, "limit", 0, minimum=0, maximum=10000)
    offset = _parse_int(params, "offset", 0, minimum=0, maximum=100000)
    rows = storage.list_prompt_templates(limit=limit, offset=offset)
    total = storage.count_prompt_templates()
    skill_ids = [r["template_id"] for r in rows]
    rc_map = storage.count_skill_resources_bulk(skill_ids) if skill_ids else {}
    skills = [_skill_to_response(r, resource_count=rc_map.get(r["template_id"], 0)) for r in rows]
    return JSONResponse({"skills": skills, "total": total})


async def admin_get_skill(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills/{skill_id} — get a single skill."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    skill = storage.get_prompt_template(skill_id)
    if skill is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    rc_map = storage.count_skill_resources_bulk([skill_id])
    return JSONResponse(_skill_to_response(skill, resource_count=rc_map.get(skill_id, 0)))


async def admin_create_skill(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills — create a skill."""
    import json as _json
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    # Treat an explicit JSON null the same as a missing key — ``.get(k, "")``
    # only falls back when the key is absent, so ``str(None)`` would otherwise
    # yield the literal string "None" and slip past the non-empty guards.
    name = str(body.get("name") or "").strip()[:256]
    content = str(body.get("content") or "").strip()[:32768]
    category = str(body.get("category") or "general").strip()[:64]
    description = str(body.get("description") or "").strip()[:MAX_SKILL_DESCRIPTION_LEN]
    try:
        kind = SkillKind(str(body.get("kind") or "any").strip().lower()).value
    except ValueError:
        return JSONResponse(
            {"error": "kind must be one of: " + ", ".join(sorted(k.value for k in SkillKind))},
            status_code=400,
        )
    variables = str(body.get("variables", "[]")).strip()
    try:
        _json.loads(variables)
    except (ValueError, TypeError, RecursionError):
        return JSONResponse({"error": "variables must be a valid JSON array"}, status_code=400)
    org_id = str(body.get("org_id", "")).strip()[:64]
    author = str(body.get("author", "")).strip()[:256]
    version = str(body.get("version", "1.0.0")).strip()[:64]
    license_val = str(body.get("license", "")).strip()[:128]
    compatibility = str(body.get("compatibility", "")).strip()[:500]

    raw_tags = body.get("tags", [])
    if isinstance(raw_tags, list):
        tags_str = _json.dumps(raw_tags)
    else:
        tags_str = str(raw_tags).strip()
        try:
            _json.loads(tags_str)
        except (ValueError, TypeError, RecursionError):
            tags_str = "[]"

    # SKILL.md spec ``paths:`` — glob patterns gating autoload.
    # ``_canonicalize_skill_string_list`` accepts a list, a JSON-array
    # string, a comma-separated string, or ``None``, and returns the
    # canonical JSON-array string for storage.
    paths_str = _canonicalize_skill_string_list(body.get("paths"))

    # SKILL.md spec ``user-invocable: false`` lands here as
    # ``hidden_from_menu=true`` — the user-facing picker
    # (``/v1/api/skills``) filters these out while the model still
    # sees them.  Strict-bool parse so a string like ``"false"`` (which
    # ``bool()`` would silently flip True) returns a 400 instead.
    hidden_from_menu, hidden_err = _parse_strict_bool(body.get("hidden_from_menu"), default=False)
    if hidden_err is not None:
        return hidden_err

    # SKILL.md spec ``arguments:`` — named positional slots for
    # $<name> substitution.  Same wire shape as ``paths:`` — JSON-array
    # string in storage, list-or-CSV-or-JSON-string on the wire.
    arguments_str = _canonicalize_skill_string_list(body.get("arguments"))
    argument_hint = str(body.get("argument_hint") or "").strip()[:128]

    token_estimate = len(content) // 4 if content else 0

    # Session config fields via shared helper
    session_fields, session_err = _parse_skill_session_config(body)
    if session_err:
        return session_err

    try:
        priority = max(-1000, min(1000, int(body.get("priority", 0) or 0)))
    except (ValueError, TypeError):
        priority = 0

    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    if not content:
        return JSONResponse({"error": "content is required"}, status_code=400)
    if not description:
        return JSONResponse({"error": "description is required"}, status_code=400)
    if storage.get_prompt_template_by_name(name):
        return JSONResponse({"error": "Skill name already exists"}, status_code=409)

    audit_uid, ip = _audit_context(request)

    skill_id = uuid.uuid4().hex
    storage.create_prompt_template(
        template_id=skill_id,
        name=name,
        category=category,
        content=content,
        variables=variables,
        org_id=org_id,
        created_by=audit_uid,
        description=description,
        tags=tags_str,
        version=version,
        author=author,
        skill_license=license_val,
        compatibility=compatibility,
        token_estimate=token_estimate,
        priority=priority,
        kind=kind,
        paths=paths_str,
        hidden_from_menu=hidden_from_menu,
        arguments=arguments_str,
        argument_hint=argument_hint,
        **session_fields,
    )

    record_audit(
        storage,
        audit_uid,
        "skill.create",
        "skill",
        skill_id,
        {"name": name},
        ip,
    )

    skill = storage.get_prompt_template(skill_id)
    return JSONResponse(_skill_to_response(skill))


# Optional skill fields a PUT may send as null to mean "leave unchanged". ``description`` refuses
# null on purpose, and the session config fields keep their own null rules.
_SKILL_NULL_MEANS_UNCHANGED = frozenset(
    {
        "name",
        "content",
        "category",
        "variables",
        "author",
        "version",
        "license",
        "compatibility",
        "tags",
        "priority",
    }
)


async def admin_update_skill(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/skills/{skill_id} — update a skill."""
    import json as _json

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    existing = storage.get_prompt_template(skill_id)
    if existing is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    is_readonly = bool(existing.get("readonly"))

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    if is_readonly:
        # A locked row changes only its runtime config. Every other field is dropped before any is
        # parsed or compared: the skill editor sends them all back, and a value that would not be
        # written (a mirrored prompt's name the editor trimmed, say) must not refuse the save, a
        # disable included.
        body = {k: v for k, v in body.items() if k in _SKILL_RUNTIME_CONFIG_FIELDS}
    # A null optional field is left unchanged, as an absent one is; the request schema allows it.
    body = {k: v for k, v in body.items() if v is not None or k not in _SKILL_NULL_MEANS_UNCHANGED}

    # Session config fields via shared helper
    session_fields, session_err = _parse_skill_session_config(body)
    if session_err:
        return session_err

    updates: dict[str, Any] = dict(session_fields)
    if "name" in body:
        updates["name"] = str(body["name"]).strip()[:256]
        if existing.get("origin") == "mcp" and updates["name"] != existing.get("name"):
            # The sync finds a mirrored prompt by the name its server gives it: a renamed row
            # would be left behind while the prompt came back under that name as a new skill.
            return JSONResponse(
                {"error": "A skill mirrored from an MCP server cannot be renamed"},
                status_code=400,
            )
        existing_by_name = storage.get_prompt_template_by_name(updates["name"])
        if existing_by_name and existing_by_name["template_id"] != skill_id:
            return JSONResponse({"error": "Skill name already exists"}, status_code=409)
    if "content" in body:
        content = str(body["content"]).strip()[:32768]
        updates["content"] = content
        updates["token_estimate"] = len(content) // 4 if content else 0
    if "category" in body:
        updates["category"] = str(body["category"]).strip()[:64]
    if "description" in body:
        # Match create: an operator can rewrite the description but
        # cannot blank it out — and ``null`` is treated the same as
        # blank so it can't coerce to the literal string "None".
        raw_description = body["description"]
        new_description = str(raw_description or "").strip()[:MAX_SKILL_DESCRIPTION_LEN]
        if not new_description:
            return JSONResponse({"error": "description must not be empty"}, status_code=400)
        updates["description"] = new_description
    if "kind" in body:
        try:
            updates["kind"] = SkillKind(str(body["kind"] or "").strip().lower()).value
        except ValueError:
            return JSONResponse(
                {"error": "kind must be one of: " + ", ".join(sorted(k.value for k in SkillKind))},
                status_code=400,
            )
    if "variables" in body:
        var_str = str(body["variables"]).strip()
        try:
            _json.loads(var_str)
        except (ValueError, TypeError, RecursionError):
            return JSONResponse({"error": "variables must be a valid JSON array"}, status_code=400)
        updates["variables"] = var_str
    if "author" in body:
        updates["author"] = str(body["author"]).strip()[:256]
    if "version" in body:
        updates["version"] = str(body["version"]).strip()[:64]
    if "license" in body:
        updates["license"] = str(body["license"]).strip()[:128]
    if "compatibility" in body:
        updates["compatibility"] = str(body["compatibility"]).strip()[:500]
    if "tags" in body:
        raw_tags = body["tags"]
        if isinstance(raw_tags, list):
            updates["tags"] = _json.dumps(raw_tags)
        else:
            tag_str = str(raw_tags).strip()
            try:
                _json.loads(tag_str)
            except (ValueError, TypeError, RecursionError):
                tag_str = "[]"
            updates["tags"] = tag_str
    if "paths" in body and body["paths"] is not None:
        # ``None`` is treated as "leave unchanged" to match
        # UpdateSkillRequest's optional-None semantics.  See
        # ``_canonicalize_skill_string_list``.
        updates["paths"] = _canonicalize_skill_string_list(body["paths"])
    if "hidden_from_menu" in body and body["hidden_from_menu"] is not None:
        # Strict-bool parse — see ``_parse_strict_bool``.  A malformed
        # client sending ``"false"`` would flip the flag the wrong way
        # under plain ``bool()`` truthiness; 400 instead.
        hidden_value, hidden_err = _parse_strict_bool(body["hidden_from_menu"], default=False)
        if hidden_err is not None:
            return hidden_err
        updates["hidden_from_menu"] = hidden_value
    if "arguments" in body and body["arguments"] is not None:
        updates["arguments"] = _canonicalize_skill_string_list(body["arguments"])
    if "argument_hint" in body and body["argument_hint"] is not None:
        updates["argument_hint"] = str(body["argument_hint"]).strip()[:128]
    if "priority" in body:
        try:
            updates["priority"] = max(-1000, min(1000, int(body["priority"] or 0)))
        except (ValueError, TypeError):
            updates["priority"] = 0

    # Installed (readonly) skills: restrict updates to runtime config only.
    # Spec/content fields are locked to preserve external-source fidelity.
    if is_readonly:
        updates = {k: v for k, v in updates.items() if k in _SKILL_RUNTIME_CONFIG_FIELDS}
        if not updates:
            return JSONResponse({"error": "No runtime config fields to update"}, status_code=400)

    # Snapshot current state for version history before applying update
    existing_versions = storage.list_skill_versions(skill_id)
    version_int = len(existing_versions) + 1
    audit_uid_pre, _ = _audit_context(request)
    storage.create_skill_version(
        skill_id=skill_id,
        version=version_int,
        snapshot=_json.dumps(existing, default=str),
        changed_by=audit_uid_pre,
    )

    if not storage.update_prompt_template(skill_id, **updates):
        # Deleted since it was read (by another host's MCP prompt sync, for one): nothing
        # changed, so nothing is audited as done.
        return JSONResponse({"error": "Skill not found"}, status_code=404)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "skill.update.config" if is_readonly else "skill.update",
        "skill",
        skill_id,
        updates,
        ip,
    )

    updated_skill = storage.get_prompt_template(skill_id)
    if updated_skill is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    rc_map = storage.count_skill_resources_bulk([skill_id])
    return JSONResponse(_skill_to_response(updated_skill, resource_count=rc_map.get(skill_id, 0)))


async def admin_delete_skill(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/skills/{skill_id} — delete a skill."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    existing = storage.get_prompt_template(skill_id)
    if existing is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)

    storage.delete_skill_resources(skill_id)
    storage.delete_skill_versions(skill_id)
    storage.delete_prompt_template(skill_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "skill.delete",
        "skill",
        skill_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse({"status": "ok"})


async def admin_list_skill_versions(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills/{skill_id}/versions — version history."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    versions = storage.list_skill_versions(skill_id)
    return JSONResponse({"versions": versions})


async def list_skills_summary(request: Request) -> JSONResponse:
    """GET /v1/api/skills — list available skills (summary)."""
    from turnstone.core.web_helpers import require_storage_or_503, skill_summary_rows

    storage, err = require_storage_or_503(request)
    if err:
        return err
    return JSONResponse({"skills": skill_summary_rows(storage)})


async def admin_usage(request: Request) -> JSONResponse:
    """GET /v1/api/admin/usage — query usage data."""
    from datetime import UTC, datetime, timedelta

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.usage")
    if err:
        return err

    params = dict(request.query_params)
    since = params.get("since", "")
    until = params.get("until", "")
    user_id = params.get("user_id", "")
    model = params.get("model", "")
    group_by = params.get("group_by", "day")

    if group_by not in ("day", "hour", "model", "user"):
        return JSONResponse(
            {"error": "group_by must be one of: day, hour, model, user"},
            status_code=400,
        )

    if not since:
        since = (datetime.now(UTC) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S")

    summary = storage.query_usage(since=since, until=until, user_id=user_id, model=model)
    breakdown = storage.query_usage(
        since=since,
        until=until,
        user_id=user_id,
        model=model,
        group_by=group_by,
    )

    # Resolve user_id hex → username for display when grouped by user
    if group_by == "user" and breakdown:
        uid_to_name: dict[str, str] = {}
        for u in storage.list_users():
            uid_to_name[u["user_id"]] = u.get("username") or u["user_id"]
        for row in breakdown:
            raw_key = row.get("key", "")
            if raw_key and raw_key in uid_to_name:
                row["key"] = uid_to_name[raw_key]

    return JSONResponse({"summary": summary, "breakdown": breakdown})


async def admin_audit(request: Request) -> JSONResponse:
    """GET /v1/api/admin/audit — query audit events."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.audit")
    if err:
        return err

    params = dict(request.query_params)
    action = params.get("action", "")
    user_id = params.get("user_id", "")
    since = params.get("since", "")
    until = params.get("until", "")
    try:
        limit = max(1, min(int(params.get("limit", "50")), 200))
    except (ValueError, TypeError):
        limit = 50
    try:
        offset = max(int(params.get("offset", "0")), 0)
    except (ValueError, TypeError):
        offset = 0

    events = storage.list_audit_events(
        action=action,
        user_id=user_id,
        since=since,
        until=until,
        limit=limit,
        offset=offset,
    )
    total = storage.count_audit_events(
        action=action,
        user_id=user_id,
        since=since,
        until=until,
    )

    # Resolve user_id hex → username for display
    if events:
        uid_to_name: dict[str, str] = {}
        for u in storage.list_users():
            uid_to_name[u["user_id"]] = u.get("username") or u["user_id"]
        for ev in events:
            raw_uid = ev.get("user_id", "")
            if raw_uid and raw_uid in uid_to_name:
                ev["username"] = uid_to_name[raw_uid]

    return JSONResponse({"events": events, "total": total})


async def admin_list_verdicts(request: Request) -> JSONResponse:
    """GET /v1/api/admin/verdicts — list intent verdicts."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    params = dict(request.query_params)
    ws_id = params.get("ws_id", "")
    since = params.get("since", "")
    until = params.get("until", "")
    risk_level = params.get("risk_level", "")
    try:
        limit = max(1, min(int(params.get("limit", "100")), 500))
    except (ValueError, TypeError):
        limit = 100
    try:
        offset = max(int(params.get("offset", "0")), 0)
    except (ValueError, TypeError):
        offset = 0

    verdicts = storage.list_intent_verdicts(
        ws_id=ws_id,
        since=since,
        until=until,
        risk_level=risk_level,
        limit=limit,
        offset=offset,
    )

    total = storage.count_intent_verdicts(
        ws_id=ws_id,
        since=since,
        until=until,
        risk_level=risk_level,
    )
    return JSONResponse({"verdicts": verdicts, "total": total})


async def admin_list_output_assessments(request: Request) -> JSONResponse:
    """GET /v1/api/admin/output-assessments — list output guard assessments."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    params = dict(request.query_params)
    ws_id = params.get("ws_id", "")
    risk_level = params.get("risk_level", "")
    since = params.get("since", "")
    until = params.get("until", "")
    try:
        limit = max(1, min(int(params.get("limit", "100")), 500))
    except (ValueError, TypeError):
        limit = 100
    try:
        offset = max(int(params.get("offset", "0")), 0)
    except (ValueError, TypeError):
        offset = 0

    assessments = storage.list_output_assessments(
        ws_id=ws_id,
        risk_level=risk_level,
        since=since,
        until=until,
        limit=limit,
        offset=offset,
    )
    total = storage.count_output_assessments(
        ws_id=ws_id, risk_level=risk_level, since=since, until=until
    )
    return JSONResponse({"assessments": assessments, "total": total})


async def admin_rescan_skill(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills/{skill_id}/rescan — re-scan skill security."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    skill = storage.get_prompt_template(skill_id)
    if not skill:
        return JSONResponse({"error": "Skill not found"}, status_code=404)

    from turnstone.core.storage._utils import scan_skill_content

    content = skill.get("content", "")
    allowed_tools = skill.get("allowed_tools", "[]")
    risk_level, scan_report, scan_version = scan_skill_content(content, allowed_tools)
    if not storage.update_prompt_template(
        skill_id,
        risk_level=risk_level,
        scan_report=scan_report,
        scan_version=scan_version,
    ):
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    return JSONResponse(
        {
            "risk_level": risk_level,
            "scan_report": scan_report,
            "scan_version": scan_version,
        }
    )


async def admin_unlock_skill(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills/{skill_id}/unlock — detach an installed skill from upstream.

    Flips ``readonly`` False so spec fields and resources become editable. The
    pre-unlock state is snapshotted into ``skill_versions`` so an operator can
    diff against — or restore — what we got from the upstream source. ``origin``
    stays ``"source"`` so the UI can still surface "modified from upstream"
    against unlocked installs.
    """
    import json as _json

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    existing = storage.get_prompt_template(skill_id)
    if existing is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    if existing.get("origin") == "mcp":
        # Its server owns the text, and the sync keeps the row in step with it.
        return JSONResponse(
            {"error": "A skill mirrored from an MCP server cannot be unlocked"}, status_code=400
        )
    if not existing.get("readonly"):
        return JSONResponse({"error": "Skill is already unlocked"}, status_code=400)

    audit_uid, ip = _audit_context(request)

    snapshot = _json.dumps(existing, default=str)
    version_int = storage.unlock_skill(skill_id, snapshot, audit_uid)
    if version_int is None:
        # Row vanished between the existence check and the atomic unlock —
        # treat as 404 rather than 500.
        return JSONResponse({"error": "Skill not found"}, status_code=404)

    record_audit(
        storage,
        audit_uid,
        "skill.unlock",
        "skill",
        skill_id,
        {
            "name": existing.get("name") or "",
            "source_url": existing.get("source_url") or "",
            "origin": existing.get("origin") or "",
            "snapshot_version": version_int,
        },
        ip,
    )

    updated = storage.get_prompt_template(skill_id)
    if updated is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    rc_map = storage.count_skill_resources_bulk([skill_id])
    return JSONResponse(_skill_to_response(updated, resource_count=rc_map.get(skill_id, 0)))


# ---------------------------------------------------------------------------
# Admin: Skill Resources
# ---------------------------------------------------------------------------

_ALLOWED_RESOURCE_DIRS = ("scripts/", "references/", "assets/")
_MAX_RESOURCE_SIZE = 100 * 1024  # 100KB
_MAX_RESOURCES_PER_SKILL = 10


async def admin_list_skill_resources(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills/{skill_id}/resources — list resources."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    skill = storage.get_prompt_template(skill_id)
    if skill is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)

    rows = storage.list_skill_resources(skill_id)
    resources = [
        {
            "resource_id": r.get("resource_id", ""),
            "skill_id": r.get("skill_id", ""),
            "path": r.get("path", ""),
            "content_type": r.get("content_type", "text/plain"),
            "size": len(r.get("content", "")),
            "created": r.get("created", ""),
        }
        for r in rows
    ]
    return JSONResponse({"resources": resources})


async def admin_get_skill_resource(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills/{skill_id}/resources/{path:path} — get one resource."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    path = request.path_params["path"]
    resource = storage.get_skill_resource(skill_id, path)
    if resource is None:
        return JSONResponse({"error": "Resource not found"}, status_code=404)
    return JSONResponse(
        {
            "resource_id": resource.get("resource_id", ""),
            "skill_id": resource.get("skill_id", ""),
            "path": resource.get("path", ""),
            "content": resource.get("content", ""),
            "content_type": resource.get("content_type", "text/plain"),
            "size": len(resource.get("content", "")),
            "created": resource.get("created", ""),
        }
    )


async def admin_create_skill_resource(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills/{skill_id}/resources — upload resource."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    skill = storage.get_prompt_template(skill_id)
    if skill is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    if skill.get("readonly"):
        return JSONResponse({"error": "Installed skills are read-only"}, status_code=403)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    path = str(body.get("path", "")).strip()
    content = str(body.get("content", ""))
    content_type = str(body.get("content_type", "text/plain")).strip()[:64]

    if not path:
        return JSONResponse({"error": "path is required"}, status_code=400)
    # Normalize and reject path traversal
    import posixpath

    path = posixpath.normpath(path)
    if ".." in path.split("/") or "\x00" in path:
        return JSONResponse({"error": "Invalid path"}, status_code=400)
    if not any(path.startswith(d) for d in _ALLOWED_RESOURCE_DIRS):
        return JSONResponse(
            {"error": "path must start with scripts/, references/, or assets/"},
            status_code=400,
        )
    if len(content) > _MAX_RESOURCE_SIZE:
        return JSONResponse(
            {"error": f"Resource exceeds {_MAX_RESOURCE_SIZE // 1024}KB limit"},
            status_code=400,
        )

    existing = storage.list_skill_resources(skill_id)
    if len(existing) >= _MAX_RESOURCES_PER_SKILL:
        return JSONResponse(
            {"error": f"Maximum {_MAX_RESOURCES_PER_SKILL} resources per skill"},
            status_code=400,
        )
    if storage.get_skill_resource(skill_id, path) is not None:
        return JSONResponse({"error": "Resource path already exists"}, status_code=409)

    resource_id = uuid.uuid4().hex
    storage.create_skill_resource(
        resource_id=resource_id,
        skill_id=skill_id,
        path=path,
        content=content,
        content_type=content_type,
    )

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "skill_resource.create", "skill", skill_id, {"path": path}, ip)

    created = storage.get_skill_resource(skill_id, path)
    return JSONResponse(
        {
            "resource_id": resource_id,
            "skill_id": skill_id,
            "path": path,
            "content_type": content_type,
            "size": len(content),
            "created": (created or {}).get("created", ""),
        },
        status_code=201,
    )


async def admin_delete_skill_resource(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/skills/{skill_id}/resources/{path:path} — delete resource."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    skill_id = request.path_params["skill_id"]
    skill = storage.get_prompt_template(skill_id)
    if skill is None:
        return JSONResponse({"error": "Skill not found"}, status_code=404)
    if skill.get("readonly"):
        return JSONResponse({"error": "Installed skills are read-only"}, status_code=403)

    path = request.path_params["path"]
    deleted = storage.delete_skill_resource_by_path(skill_id, path)
    if not deleted:
        return JSONResponse({"error": "Resource not found"}, status_code=404)

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "skill_resource.delete", "skill", skill_id, {"path": path}, ip)

    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Admin: Skill Discovery
# ---------------------------------------------------------------------------


def _get_discovery_url(request: Request) -> str:
    """Get skills discovery URL via ConfigStore, config.toml, or default."""
    from turnstone.core.config import load_config
    from turnstone.core.skill_sources import DEFAULT_DISCOVERY_URL

    # ConfigStore: validated + cached
    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        val = config_store.get("skills.discovery_url")
        if val:
            return str(val)

    # Fall back to config.toml [skills] section
    skills_cfg = load_config("skills")
    url = skills_cfg.get("discovery_url", "")
    if url:
        return str(url)
    return DEFAULT_DISCOVERY_URL


# Authoritative cap on ``raw`` itself — code points, matching the Pydantic
# ``max_length`` on ``ParseSkillRequest.raw`` and the ``content[:32768]``
# truncation in ``admin_create_skill``.
_PARSE_SKILL_MAX_CHARS = 32_768

# Generous coarse Content-Length pre-check.  The HTTP body carries the JSON
# wrapper (``{"raw":"..."}`` + escaping) plus any UTF-8 multi-byte expansion,
# so a legitimate max-length ``raw`` produces a body well above the char cap
# — rejecting at exactly 32 KiB would 413 valid near-max requests.  This
# threshold only needs to refuse obviously oversized payloads before
# ``request.json()`` buffers them; the per-string ``len(raw)`` check below
# is the authoritative limit.
_PARSE_SKILL_MAX_BODY_BYTES = _PARSE_SKILL_MAX_CHARS * 4


async def admin_parse_skill(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills/parse — parse SKILL.md frontmatter + body.

    Used by the admin UI's create/edit skill modals: when a user pastes a
    full SKILL.md document, the frontend posts the raw text here and uses
    the returned fields to populate the form, then drops the body into
    the content textarea.  Reusing the Python parser keeps admin imports
    and external skill installs in lockstep on edge cases (Hermes/nested
    metadata layouts, malformed-YAML recovery, length caps).

    Hardening: size cap + threadpool offload guard against deeply-nested
    YAML; alias amplification is not a concern with ``safe_load``.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.skill_parser import parse_skill_md
    from turnstone.core.web_helpers import read_json_or_400

    err = require_permission(request, "admin.skills")
    if err:
        return err

    # Reject oversized bodies before buffering — protects worker memory from
    # an admin token spraying multi-GB JSON.  Threshold is generous enough
    # to admit a max-length ``raw`` plus its JSON wrapper and escaping; the
    # per-string check below enforces the exact 32 KiB rule.
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > _PARSE_SKILL_MAX_BODY_BYTES:
        return JSONResponse({"error": "request body too large"}, status_code=413)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    raw = body.get("raw")
    if not isinstance(raw, str) or not raw.strip():
        return JSONResponse({"error": "raw is required"}, status_code=400)
    if len(raw) > _PARSE_SKILL_MAX_CHARS:
        return JSONResponse({"error": "raw exceeds 32 KiB"}, status_code=413)

    try:
        parsed = await asyncio.to_thread(parse_skill_md, raw)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "name": parsed.name,
            "description": parsed.description,
            "content": parsed.content,
            "tags": list(parsed.tags),
            "author": parsed.author,
            "version": parsed.version,
            "allowed_tools": list(parsed.allowed_tools),
            "license": parsed.license,
            "compatibility": parsed.compatibility,
            "paths": list(parsed.paths),
            # ``when_to_use`` is already concatenated into
            # ``description``; surface it separately too so the admin
            # parse-preview UI can show what came from where.
            "when_to_use": parsed.when_to_use,
            # Invocation-control axes (#571), echoed back to the admin UI, which reads
            # ``user_invocable`` to pre-fill the ``hidden-from-menu`` checkbox on the create
            # modal; nothing reads ``disable_model_invocation``.
            "disable_model_invocation": parsed.disable_model_invocation,
            "user_invocable": parsed.user_invocable,
            "arguments": list(parsed.arguments),
            "argument_hint": parsed.argument_hint,
        }
    )


async def admin_skill_discover(request: Request) -> JSONResponse:
    """GET /v1/api/admin/skills/discover — search external skill registries."""
    from turnstone.core.auth import require_permission
    from turnstone.core.skill_sources import SkillSourceError, SkillsShClient
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    q = str(request.query_params.get("q", "")).strip()
    if not q:
        return JSONResponse({"error": "Search query is required"}, status_code=400)
    try:
        limit = max(1, min(int(request.query_params.get("limit", "20")), 100))
    except (ValueError, TypeError):
        limit = 20

    discovery_url = _get_discovery_url(request)
    client = SkillsShClient(base_url=discovery_url)
    try:
        listings = await client.search(query=q, limit=limit)
    except SkillSourceError as exc:
        log.warning(
            "skill.discover.source_error q=%s discovery_url=%s err=%s",
            q,
            discovery_url,
            exc,
            exc_info=True,
        )
        return JSONResponse({"error": f"Discovery error: {exc}"}, status_code=502)
    except Exception as exc:
        log.exception(
            "skill.discover.unexpected q=%s discovery_url=%s err=%s",
            q,
            discovery_url,
            exc,
        )
        return JSONResponse({"error": f"Unexpected discovery error: {exc}"}, status_code=500)

    # Mark which skills are already installed (by source_url match)
    installed_map: dict[str, dict[str, str]] = {}
    for row in storage.list_installed_skill_urls():
        installed_map[row["source_url"]] = {
            "risk_level": row.get("risk_level", ""),
            "template_id": row.get("template_id", ""),
        }

    skills_out = []
    for listing in listings:
        is_installed = listing.source_url in installed_map if listing.source_url else False
        entry: dict[str, Any] = {
            "id": listing.id,
            "name": listing.name,
            "description": listing.description,
            "author": listing.author,
            "source": listing.source,
            "source_url": listing.source_url,
            "install_count": listing.install_count,
            "tags": listing.tags,
            "installed": is_installed,
        }
        if is_installed and listing.source_url:
            info = installed_map[listing.source_url]
            entry["risk_level"] = info["risk_level"]
            entry["template_id"] = info["template_id"]
        skills_out.append(entry)

    return JSONResponse({"skills": skills_out})


async def admin_skill_install(request: Request) -> JSONResponse:
    """POST /v1/api/admin/skills/install — install a skill from external source."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.skill_sources import (
        SkillNotFoundError,
        SkillSourceError,
        SkillsShClient,
        fetch_skill_from_github,
        fetch_skills_from_github_repo,
    )
    from turnstone.core.storage._protocol import StorageConflictError
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.skills")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    source = str(body.get("source", "")).strip()
    if source not in ("skills.sh", "github"):
        return JSONResponse({"error": "source must be 'skills.sh' or 'github'"}, status_code=400)

    skill_id_param = str(body.get("skill_id", "")).strip()
    url_param = str(body.get("url", "")).strip()
    log.debug(
        "skill.install.start source=%s skill_id=%s url=%s",
        source,
        skill_id_param or "-",
        url_param or "-",
    )

    def _log_install_failure(level: int, event: str, exc: BaseException) -> None:
        log.log(
            level,
            "%s source=%s skill_id=%s url=%s err=%s",
            event,
            source,
            skill_id_param or "-",
            url_param or "-",
            exc,
            exc_info=True,
        )

    try:
        if source == "skills.sh":
            if not skill_id_param:
                return JSONResponse({"error": "skill_id is required"}, status_code=400)

            discovery_url = _get_discovery_url(request)
            client = SkillsShClient(base_url=discovery_url)
            packages = [await client.download_skill(skill_id_param)]
            log.debug(
                "skill.install.downloaded skill_id=%s name=%s resources=%d",
                skill_id_param,
                packages[0].parsed.name,
                len(packages[0].resources),
            )
        else:
            if not url_param:
                return JSONResponse({"error": "url is required"}, status_code=400)
            try:
                packages = [await fetch_skill_from_github(url_param)]
            except SkillNotFoundError:
                # No root SKILL.md — try scanning for a multi-skill repo
                log.debug("skill.install.repo_scan url=%s", url_param)
                packages = await fetch_skills_from_github_repo(url_param)
    except SkillNotFoundError as exc:
        _log_install_failure(logging.WARNING, "skill.install.not_found", exc)
        return JSONResponse({"error": str(exc)}, status_code=404)
    except SkillSourceError as exc:
        _log_install_failure(logging.WARNING, "skill.install.source_error", exc)
        return JSONResponse({"error": str(exc)}, status_code=502)
    except ValueError as exc:
        _log_install_failure(logging.WARNING, "skill.install.value_error", exc)
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        _log_install_failure(logging.ERROR, "skill.install.unexpected", exc)
        return JSONResponse({"error": f"Unexpected error fetching skill: {exc}"}, status_code=500)

    import json as _json

    audit_uid, ip = _audit_context(request)
    installed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for package in packages:
        pkg_source_url = package.listing.source_url

        # Check for duplicate by source_url
        if pkg_source_url and storage.get_skill_by_source_url(pkg_source_url):
            log.debug(
                "skill.install.skip name=%s reason=already_installed source_url=%s",
                package.parsed.name,
                pkg_source_url,
            )
            skipped.append({"name": package.parsed.name, "reason": "already installed"})
            continue

        # Check for duplicate by name
        if storage.get_prompt_template_by_name(package.parsed.name):
            log.debug(
                "skill.install.skip name=%s reason=name_exists",
                package.parsed.name,
            )
            skipped.append({"name": package.parsed.name, "reason": "name exists"})
            continue

        skill_id = uuid.uuid4().hex
        parsed = package.parsed
        tags_str = _json.dumps(parsed.tags)
        allowed_tools_str = _json.dumps(parsed.allowed_tools)
        paths_str = _json.dumps(parsed.paths)
        arguments_str = _json.dumps(parsed.arguments)
        content = parsed.content[:32768]
        token_estimate = len(content) // 4 if content else 0

        # Installer mirrors migration 043's placeholder — a SKILL.md
        # with no description otherwise fails the new non-empty
        # invariant, blocking installs from upstream catalogs the
        # operator doesn't control.
        skill_description = parsed.description.strip() or f"Skill: {parsed.name}"

        # Invocation-control axes (#571).  A skill applies only when named, so
        # ``disable-model-invocation: true`` changes nothing at install.  The interesting axis is
        # ``user-invocable: false``, which sets ``hidden_from_menu`` so the skill doesn't show up in
        # the user-facing picker but stays available to the model.
        install_hidden_from_menu = not parsed.user_invocable

        try:
            storage.create_prompt_template(
                template_id=skill_id,
                name=parsed.name,
                category="general",
                content=content,
                variables="[]",
                org_id="",
                created_by=audit_uid,
                origin="source",
                readonly=True,
                description=skill_description,
                tags=tags_str,
                source_url=pkg_source_url,
                version=parsed.version,
                author=parsed.author,
                skill_license=parsed.license,
                compatibility=parsed.compatibility,
                token_estimate=token_estimate,
                allowed_tools=allowed_tools_str,
                paths=paths_str,
                hidden_from_menu=install_hidden_from_menu,
                # SKILL.md spec ``arguments:`` + ``argument-hint:`` —
                # named positional slots + autocomplete display.  Round-
                # trip through install so the renderer's $<name>
                # substitution finds the slot map at load time.
                # ``argument_hint`` is bounded here to match the
                # admin-create-time cap (.strip()[:128]); upstream
                # SKILL.md sources are untrusted on the install path so
                # length-clamping at the storage boundary is the right
                # place to enforce.
                arguments=arguments_str,
                argument_hint=parsed.argument_hint.strip()[:128],
            )
        except StorageConflictError as exc:
            # Genuine uniqueness/constraint violation racing past the
            # pre-checks above — operator can re-try.
            log.warning(
                "skill.install.create_conflict name=%s skill_id=%s err=%s",
                parsed.name,
                skill_id,
                exc,
                exc_info=True,
            )
            skipped.append({"name": parsed.name, "reason": "conflict"})
            continue
        except Exception as exc:
            # Anything else — DB connection, disk full, permission — is
            # operational and shouldn't be relabeled "conflict".
            log.exception(
                "skill.install.create_failed name=%s skill_id=%s err=%s",
                parsed.name,
                skill_id,
                exc,
            )
            skipped.append({"name": parsed.name, "reason": "internal error"})
            continue

        # Store bundled resources, tallying any failures so the caller can
        # see that the skill row was committed but is missing some assets
        # (the SKILL.md is still usable on its own — we don't roll back).
        failed_resources: list[str] = []
        for res_path, res_content in package.resources.items():
            try:
                storage.create_skill_resource(
                    resource_id=uuid.uuid4().hex,
                    skill_id=skill_id,
                    path=res_path,
                    content=res_content,
                )
            except Exception as exc:
                failed_resources.append(res_path)
                log.warning(
                    "skill.install.resource_failed name=%s skill_id=%s path=%s err=%s",
                    parsed.name,
                    skill_id,
                    res_path,
                    exc,
                    exc_info=True,
                )

        record_audit(
            storage,
            audit_uid,
            "skill.install",
            "skill",
            skill_id,
            {
                "name": parsed.name,
                "source": source,
                "source_url": pkg_source_url,
                "failed_resources": failed_resources,
            },
            ip,
        )

        skill = storage.get_prompt_template(skill_id)
        if skill:
            stored_resources = len(package.resources) - len(failed_resources)
            entry = _skill_to_response(skill, resource_count=stored_resources)
            if failed_resources:
                entry["failed_resources"] = failed_resources
            installed.append(entry)
            log.info(
                "skill.install.ok name=%s skill_id=%s resources=%d failed_resources=%d",
                parsed.name,
                skill_id,
                stored_resources,
                len(failed_resources),
            )

    if not installed and skipped:
        # All skills were duplicates
        log.debug(
            "skill.install.done source=%s installed=0 skipped=%d total=%d",
            source,
            len(skipped),
            len(packages),
        )
        return JSONResponse(
            {
                "error": "All skills already installed",
                "installed": [],
                "skipped": skipped,
                "total": len(packages),
            },
            status_code=409,
        )

    log.debug(
        "skill.install.done source=%s installed=%d skipped=%d total=%d",
        source,
        len(installed),
        len(skipped),
        len(packages),
    )
    # Consistent envelope for both single and batch installs
    return JSONResponse(
        {
            "installed": installed,
            "skipped": skipped,
            "total": len(packages),
        }
    )


# ---------------------------------------------------------------------------
# Admin: Memories
# ---------------------------------------------------------------------------


def _validate_memory_scope_filter(scope: str, scope_id: str) -> JSONResponse | None:
    """Validate scope/scope_id consistency for memory queries."""
    scope = scope.strip()
    scope_id = scope_id.strip()
    if scope == "global" and scope_id:
        return JSONResponse({"error": "scope_id is not allowed with global scope"}, status_code=400)
    if scope_id and not scope:
        return JSONResponse(
            {"error": "scope is required when scope_id is provided"}, status_code=400
        )
    return None


def _memory_scope_label(
    scope: str, scope_id: str, storage: Any, cache: dict[tuple[str, str], str]
) -> str:
    """Resolve a memory's ``scope_id`` to a human label — username for user /
    coordinator scope, workstream title for workstream scope, project name for
    project scope.  Cached per (scope, scope_id) so a list of 200 memories costs
    one lookup per distinct target; falls back to the raw id on miss/error."""
    if not scope_id:
        return ""
    key = (scope, scope_id)
    if key in cache:
        return cache[key]
    label = scope_id
    try:
        if scope in ("user", "coordinator"):
            user = storage.get_user(scope_id)
            label = (user or {}).get("username") or scope_id
        elif scope == "workstream":
            ws = storage.get_workstream(scope_id)
            label = (ws or {}).get("title") or (ws or {}).get("name") or scope_id
        elif scope == "project":
            proj = storage.get_project(scope_id)
            label = (proj or {}).get("name") or scope_id
    except Exception:
        label = scope_id
    cache[key] = label
    return label


def _enrich_memory_scope_labels(rows: list[dict[str, Any]], storage: Any) -> list[dict[str, Any]]:
    """Stamp a ``scope_label`` (human name for the scope_id) on each memory row
    so the admin view renders 'project · NC Data Centers' rather than a hex id."""
    cache: dict[tuple[str, str], str] = {}
    for row in rows:
        row["scope_label"] = _memory_scope_label(
            row.get("scope", ""), row.get("scope_id", ""), storage, cache
        )
    return rows


async def admin_list_memories(request: Request) -> JSONResponse:
    """GET /v1/api/admin/memories — list structured memories with filters."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err

    mem_type = request.query_params.get("type", "")
    scope = request.query_params.get("scope", "")
    scope_id = request.query_params.get("scope_id", "")
    err = _validate_memory_scope_filter(scope, scope_id)
    if err:
        return err
    try:
        limit = max(1, min(int(request.query_params.get("limit", "100")), 200))
    except (ValueError, TypeError):
        return JSONResponse({"error": "limit must be an integer"}, status_code=400)

    rows = storage.list_structured_memories(
        mem_type=mem_type, scope=scope, scope_id=scope_id, limit=limit
    )
    rows = _enrich_memory_scope_labels(rows, storage)
    total = storage.count_structured_memories(mem_type=mem_type, scope=scope, scope_id=scope_id)
    return JSONResponse({"memories": rows, "total": total})


async def admin_search_memories(request: Request) -> JSONResponse:
    """GET /v1/api/admin/memories/search — search memories by query."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err

    query = request.query_params.get("q", "").strip()
    if not query:
        return JSONResponse({"error": "q is required"}, status_code=400)
    mem_type = request.query_params.get("type", "")
    scope = request.query_params.get("scope", "")
    scope_id = request.query_params.get("scope_id", "")
    err = _validate_memory_scope_filter(scope, scope_id)
    if err:
        return err
    try:
        limit = max(1, min(int(request.query_params.get("limit", "20")), 50))
    except (ValueError, TypeError):
        return JSONResponse({"error": "limit must be an integer"}, status_code=400)

    rows = storage.search_structured_memories(
        query, mem_type=mem_type, scope=scope, scope_id=scope_id, limit=limit
    )
    rows = _enrich_memory_scope_labels(rows, storage)
    return JSONResponse({"memories": rows, "total": len(rows)})


async def admin_get_memory(request: Request) -> JSONResponse:
    """GET /v1/api/admin/memories/{memory_id} — get a single memory."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err

    memory_id = request.path_params["memory_id"]
    try:
        mem = storage.get_and_touch_structured_memory(memory_id)
    except Exception:
        log.warning("memory.admin_get_failed memory_id=%s", memory_id, exc_info=True)
        return JSONResponse({"error": "Memory storage unavailable"}, status_code=500)
    if not mem:
        return JSONResponse({"error": "Memory not found"}, status_code=404)
    _enrich_memory_scope_labels([mem], storage)
    return JSONResponse(mem)


async def admin_update_memory_description(request: Request) -> JSONResponse:
    """PATCH /v1/api/admin/memories/{memory_id} — edit the authored hook."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.memory import update_structured_memory_description_strict
    from turnstone.core.memory_index import normalize_memory_description
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err
    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    try:
        description = normalize_memory_description(body.get("description"))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    memory_id = request.path_params["memory_id"]
    try:
        updated = update_structured_memory_description_strict(
            memory_id,
            description,
            storage=storage,
        )
    except Exception:
        log.warning("memory.admin_description_update_failed memory_id=%s", memory_id, exc_info=True)
        return JSONResponse({"error": "Failed to update memory"}, status_code=500)
    if updated is None:
        return JSONResponse({"error": "Memory not found"}, status_code=404)
    _enrich_memory_scope_labels([updated], storage)
    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "memory.description_update",
        "memory",
        memory_id,
        {"name": updated["name"], "scope": updated["scope"]},
        ip,
    )
    return JSONResponse(updated)


async def admin_memory_index_health(request: Request) -> JSONResponse:
    """GET /v1/api/admin/memories/index-health — persistent derived warning state."""
    from turnstone.core.auth import require_permission
    from turnstone.core.memory import memory_index_health
    from turnstone.core.memory_index import MEMORY_INDEX_DEFAULT_BUDGET_CHARS
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err
    config_store = getattr(request.app.state, "config_store", None)
    budget = (
        int(config_store.get("memory.index_budget_chars"))
        if config_store is not None
        else MEMORY_INDEX_DEFAULT_BUDGET_CHARS
    )
    try:
        report = await asyncio.to_thread(
            memory_index_health,
            budget_chars=budget,
            storage=storage,
        )
        return JSONResponse(report)
    except Exception:
        log.warning("memory.admin_index_health_failed", exc_info=True)
        return JSONResponse({"error": "Memory storage unavailable"}, status_code=500)


async def admin_delete_memory(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/memories/{memory_id} — delete a memory by ID."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.memories")
    if err:
        return err

    memory_id = request.path_params["memory_id"]
    try:
        existing = storage.delete_structured_memory_by_id_returning(memory_id)
    except Exception:
        log.warning("memory.admin_delete_failed memory_id=%s", memory_id, exc_info=True)
        return JSONResponse({"error": "Failed to delete memory"}, status_code=500)
    if not existing:
        return JSONResponse({"error": "Memory not found"}, status_code=404)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "memory.delete",
        "memory",
        memory_id,
        {"name": existing.get("name", ""), "scope": existing.get("scope", "")},
        ip,
    )

    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Admin: System Settings
# ---------------------------------------------------------------------------


def _emit_models_changed(request: Request) -> None:
    """Fan a ``models_changed`` SSE notice to connected browsers, if any.

    Best-effort: silently no-ops when the collector isn't attached
    (e.g. test fixtures that bypass the cluster collector).
    """
    collector = getattr(request.app.state, "collector", None)
    if collector is not None:
        collector.emit_models_changed()


# Settings whose change should refresh the model dropdown / Roles UI in
# every connected browser — covers the global default plus the per-role
# overrides surfaced in the admin Models → Roles sub-tab.  Additions
# here are purely additive (e.g. future ``perception.*.model`` keys).
_MODEL_AFFECTING_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "model.default_alias",
        "model.task_alias",
        "model.task_effort",
        "coordinator.model_alias",
        "coordinator.reasoning_effort",
        "judge.model",
        "channels.default_model_alias",
    }
)


async def _publish_config_change(request: Request) -> None:
    """Fan out config-reload to all known server nodes (best-effort, async).

    Uses the collector's node registry, the shared async proxy client,
    and bounded concurrency via the fan-out semaphore.
    """
    # Reload the console's own ConfigStore so cached values stay fresh
    # (must happen even when collector is absent — e.g. standalone console)
    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        config_store.reload()

    collector = getattr(request.app.state, "collector", None)
    if not collector:
        return
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _notify(url: str) -> None:
        async with sem:
            try:
                await client.post(
                    f"{url.rstrip('/')}/v1/api/_internal/config-reload",
                    headers=headers,
                    timeout=5.0,
                )
            except Exception:
                log.warning("Config reload failed for %s", url, exc_info=True)

    nodes = collector.get_all_nodes()
    tasks = [_notify(n["server_url"]) for n in nodes if n.get("server_url")]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def admin_list_settings(request: Request) -> JSONResponse:
    """GET /v1/api/admin/settings — list all settings with effective values."""
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import SETTINGS, deserialize_value
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.settings")
    if err:
        return err

    stored = {r["key"]: r for r in storage.list_system_settings() if r.get("node_id", "") == ""}

    settings: list[dict[str, Any]] = []
    for key, defn in sorted(SETTINGS.items()):
        row = stored.get(key)
        if row:
            try:
                val = deserialize_value(key, row["value"], clamp_range=True)
            except (ValueError, KeyError):
                val = row["value"]
            info = {
                "key": key,
                "value": "***" if defn.is_secret else val,
                "source": "storage",
                "type": defn.type,
                "description": defn.description,
                "section": defn.section,
                "is_secret": defn.is_secret,
                "node_id": row.get("node_id", ""),
                "changed_by": row.get("changed_by", ""),
                "updated": row.get("updated", ""),
                "restart_required": defn.restart_required,
            }
        else:
            info = {
                "key": key,
                "value": "***" if defn.is_secret else defn.default,
                "source": "default",
                "type": defn.type,
                "description": defn.description,
                "section": defn.section,
                "is_secret": defn.is_secret,
                "node_id": "",
                "changed_by": "",
                "updated": "",
                "restart_required": defn.restart_required,
            }
        settings.append(info)

    return JSONResponse({"settings": settings})


async def admin_settings_schema(request: Request) -> JSONResponse:
    """GET /v1/api/admin/settings/schema — return the full settings registry."""
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import SETTINGS

    err = require_permission(request, "admin.settings")
    if err:
        return err

    schema: list[dict[str, Any]] = []
    for key, defn in sorted(SETTINGS.items()):
        schema.append(
            {
                "key": key,
                "type": defn.type,
                "default": defn.default,
                "description": defn.description,
                "section": defn.section,
                "is_secret": defn.is_secret,
                "min_value": defn.min_value,
                "max_value": defn.max_value,
                "choices": defn.choices,
                "restart_required": defn.restart_required,
                "help": defn.help,
                "reference_url": defn.reference_url,
            }
        )

    return JSONResponse({"schema": schema})


async def admin_update_setting(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/settings/{key} — set a setting value."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import (
        serialize_value,
        validate_key,
        validate_value,
    )
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.settings")
    if err:
        return err

    key = request.path_params["key"]
    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    try:
        defn = validate_key(key)
    except ValueError:
        return JSONResponse({"error": f"Unknown setting: {key}"}, status_code=400)

    if "value" not in body:
        return JSONResponse({"error": "value is required"}, status_code=400)

    raw_value = body.get("value")

    # Secret sentinel: "***" means "keep existing value"
    if defn.is_secret and raw_value == "***":
        existing = storage.get_system_setting(key)
        return JSONResponse(
            {
                "key": key,
                "value": "***",
                "source": "storage" if existing else "default",
                "type": defn.type,
                "description": defn.description,
                "section": defn.section,
                "is_secret": True,
                "node_id": existing.get("node_id", "") if existing else "",
                "changed_by": existing.get("changed_by", "") if existing else "",
                "updated": existing.get("updated", "") if existing else "",
                "restart_required": defn.restart_required,
                "unchanged": True,
            }
        )

    try:
        typed_value = validate_value(key, raw_value)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    node_id = str(body.get("node_id", ""))
    audit_uid, ip = _audit_context(request)

    storage.upsert_system_setting(
        key=key,
        value=serialize_value(typed_value),
        node_id=node_id,
        is_secret=defn.is_secret,
        changed_by=audit_uid,
    )

    record_audit(
        storage,
        audit_uid,
        "setting.update",
        "setting",
        key,
        {"value": "***" if defn.is_secret else typed_value, "node_id": node_id},
        ip,
    )

    await _publish_config_change(request)
    if key in _MODEL_AFFECTING_SETTING_KEYS:
        _emit_models_changed(request)

    return JSONResponse(
        {
            "key": key,
            "value": "***" if defn.is_secret else typed_value,
            "source": "storage",
            "type": defn.type,
            "description": defn.description,
            "section": defn.section,
            "is_secret": defn.is_secret,
            "node_id": node_id,
            "changed_by": audit_uid,
            "updated": "",
            "restart_required": defn.restart_required,
        }
    )


async def admin_delete_setting(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/settings/{key} — reset a setting to default."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import validate_key
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.settings")
    if err:
        return err

    key = request.path_params["key"]
    try:
        defn = validate_key(key)
    except ValueError:
        return JSONResponse({"error": f"Unknown setting: {key}"}, status_code=400)

    node_id = request.query_params.get("node_id", "")
    deleted = storage.delete_system_setting(key, node_id=node_id)
    if not deleted:
        return JSONResponse({"error": f"Setting '{key}' not found in storage"}, status_code=404)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "setting.delete",
        "setting",
        key,
        {"node_id": node_id},
        ip,
    )

    await _publish_config_change(request)
    if key in _MODEL_AFFECTING_SETTING_KEYS:
        _emit_models_changed(request)

    return JSONResponse({"status": "ok", "key": key, "default": defn.default})


# ---------------------------------------------------------------------------
# Admin: MCP Registry
# ---------------------------------------------------------------------------


def _get_registry_url(request: Request) -> str:
    """Get the MCP Registry URL via ConfigStore, config.toml, or default."""
    from turnstone.core.config import load_config
    from turnstone.core.mcp_registry import DEFAULT_REGISTRY_URL

    # ConfigStore: validated + cached
    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        val = config_store.get("mcp.registry_url")
        if val:
            return str(val)

    # Fall back to config.toml [mcp] section
    mcp_cfg = load_config("mcp")
    url = mcp_cfg.get("registry_url", "")
    if url:
        return str(url)

    return DEFAULT_REGISTRY_URL


async def admin_registry_search(request: Request) -> JSONResponse:
    """GET /v1/api/admin/mcp-registry/search — search the MCP Registry."""
    from turnstone.core.auth import require_permission
    from turnstone.core.mcp_registry import (
        MCPRegistryClient,
        MCPRegistryError,
        RegistryServer,
        registry_server_to_dict,
    )
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    q = str(request.query_params.get("search", "")).strip()
    try:
        limit = max(1, min(int(request.query_params.get("limit", "20")), 100))
    except (ValueError, TypeError):
        limit = 20
    cursor = request.query_params.get("cursor") or None

    registry_url = _get_registry_url(request)

    async with MCPRegistryClient(base_url=registry_url) as client:
        try:
            result = await client.search(q=q, limit=limit, cursor=cursor)
        except MCPRegistryError as exc:
            return JSONResponse({"error": f"Registry error: {exc}"}, status_code=502)

    # Deduplicate: keep only isLatest entries, first occurrence per name wins.
    # Skip servers with no install source (no remotes and no packages).
    seen: dict[str, RegistryServer] = {}
    for srv in result.servers:
        if srv.meta and not srv.meta.is_latest:
            continue
        if not srv.remotes and not srv.packages:
            continue
        if srv.name not in seen:
            seen[srv.name] = srv
    deduped = list(seen.values())

    # Mark which servers are already installed
    installed: dict[str, dict[str, Any]] = {}
    for s in storage.list_mcp_servers():
        rn = s.get("registry_name")
        if rn:
            installed[rn] = s

    servers_out = []
    for srv in deduped:
        d = registry_server_to_dict(srv)
        existing = installed.get(srv.name)
        if existing:
            d["installed"] = True
            d["installed_server_id"] = existing["server_id"]
            d["installed_version"] = existing.get("registry_version", "")
            d["update_available"] = existing.get("registry_version", "") != srv.version
        else:
            d["installed"] = False
            d["installed_server_id"] = ""
            d["installed_version"] = ""
            d["update_available"] = False
        servers_out.append(d)

    return JSONResponse(
        {
            "servers": servers_out,
            "total": result.total_count,
            "next_cursor": result.next_cursor,
        }
    )


async def admin_registry_install(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-registry/install — install a server from the registry."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.mcp_registry import (
        MCPRegistryClient,
        MCPRegistryError,
        resolve_install_config,
        sanitize_registry_name,
    )
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    registry_name = str(body.get("registry_name", "")).strip()
    if not registry_name:
        return JSONResponse({"error": "registry_name is required"}, status_code=400)

    source = str(body.get("source", "")).strip()
    if source not in ("remote", "package"):
        return JSONResponse({"error": "source must be 'remote' or 'package'"}, status_code=400)

    try:
        index = int(body.get("index", 0))
    except (ValueError, TypeError):
        return JSONResponse({"error": "index must be an integer"}, status_code=400)
    variables = body.get("variables") or {}
    env_values = body.get("env") or {}
    header_values = body.get("headers") or {}
    if not isinstance(variables, dict):
        return JSONResponse({"error": "variables must be an object"}, status_code=400)
    if not isinstance(env_values, dict):
        return JSONResponse({"error": "env must be an object"}, status_code=400)
    if not isinstance(header_values, dict):
        return JSONResponse({"error": "headers must be an object"}, status_code=400)
    custom_name = str(body.get("name", "")).strip()

    # Check for duplicates
    existing = storage.get_mcp_server_by_registry_name(registry_name)
    if existing:
        return JSONResponse(
            {
                "error": (
                    f"Registry server '{registry_name}' is already installed "
                    f"as '{existing['name']}'"
                )
            },
            status_code=409,
        )

    # Check max servers
    current = storage.list_mcp_servers()
    max_servers = _get_mcp_max_servers(request)
    if len(current) >= max_servers:
        return JSONResponse({"error": f"Maximum {max_servers} servers"}, status_code=400)

    # Fetch the specific server from the registry
    registry_url = _get_registry_url(request)
    async with MCPRegistryClient(base_url=registry_url) as client:
        try:
            result = await client.search(q=registry_name, limit=100)
        except MCPRegistryError as exc:
            return JSONResponse({"error": f"Registry error: {exc}"}, status_code=502)

    # Find the exact server by name
    server = None
    for s in result.servers:
        if s.name == registry_name:
            server = s
            break
    if server is None:
        return JSONResponse(
            {"error": f"Server '{registry_name}' not found in registry"},
            status_code=404,
        )

    # Resolve install configuration
    try:
        config = resolve_install_config(server, source, index, variables)
    except MCPRegistryError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except (IndexError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    # Determine server name
    try:
        name = custom_name or sanitize_registry_name(registry_name)
    except MCPRegistryError as exc:
        return JSONResponse({"error": f"{exc}; provide a custom 'name'"}, status_code=400)
    if not name or _mcp_name_error(name):
        return JSONResponse(
            {"error": f"Name '{name}' is invalid; provide a custom 'name'"},
            status_code=400,
        )
    if storage.get_mcp_server_by_name(name):
        return JSONResponse(
            {"error": f"Server name '{name}' already exists; provide a custom 'name'"},
            status_code=409,
        )

    # Merge user-provided env and header values
    merged_env = config.get("env", {})
    if isinstance(env_values, dict):
        merged_env.update(env_values)
    merged_headers = config.get("headers", {})
    if isinstance(header_values, dict):
        merged_headers.update(header_values)
    if config["transport"] == "streamable-http":
        input_error = _mcp_url_error(config.get("url", "")) or _mcp_headers_error(merged_headers)
        if input_error:
            return JSONResponse({"error": input_error}, status_code=400)
    err = await _check_mcp_secret_fields(request, merged_headers, merged_env)
    if err is not None:
        return err

    server_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    try:
        created = storage.create_mcp_server(
            server_id=server_id,
            name=name,
            transport=config["transport"],
            command=config.get("command", ""),
            args=json.dumps(config.get("args", [])),
            url=config.get("url", ""),
            headers=json.dumps(merged_headers),
            env=json.dumps(merged_env),
            auto_approve=False,
            enabled=True,
            created_by=audit_uid,
            registry_name=registry_name,
            registry_version=config["registry_version"],
            registry_meta=json.dumps(config["registry_meta"]),
        )
    except storage_errors():
        log.warning("admin.mcp.install_failed name=%s", name, exc_info=True)
        return _admin_change_not_saved()
    if not created:
        # Another request installed this registry server, or took the name, since the checks above.
        # A retry's checks say which.
        return JSONResponse(
            {
                "error": (
                    f"Another request installed '{registry_name}' or took the name '{name}' "
                    "first; try again, or provide a custom 'name'"
                )
            },
            status_code=409,
        )

    install_detail: dict[str, Any] = {
        "name": name,
        "registry_name": registry_name,
        "source": source,
    }
    if config["transport"] == "streamable-http":
        # Where the server points, never its path or query, which can carry a credential.
        install_detail["url"] = _audit_url_origin(config.get("url", ""))
    if header_refs := _header_references(merged_headers):
        install_detail["header_references"] = header_refs
    record_audit(
        storage,
        audit_uid,
        "mcp_server.registry_install",
        "mcp_server",
        server_id,
        install_detail,
        ip,
    )

    server_row = storage.get_mcp_server(server_id)
    # Auto-reload nodes for one-click UX — scheduled after the response so the
    # install isn't blocked on cluster fan-out (see _schedule_mcp_reload).
    return JSONResponse(
        _mcp_server_to_detail(_mask_mcp_secrets(server_row or {})),
        background=_schedule_mcp_reload(request),
    )


# ---------------------------------------------------------------------------
# Admin: MCP Servers
# ---------------------------------------------------------------------------

_MCP_NAME_RE = re.compile(r"[a-zA-Z0-9._-]+")
_MCP_MAX_SERVERS = 200  # fallback; prefer cluster.mcp_max_servers from storage
_MCP_AUTH_TYPES = frozenset({"none", "static", "oauth_user", "oauth_obo"})


def _clean_oauth_text(value: Any, *, max_length: int = 512) -> str | None:
    """Normalize an admin form OAuth text field — empty string -> None.

    Caps the input to ``max_length`` characters to bound DB row size on
    the admin.mcp write path.  Pass a larger ``max_length`` (e.g. 2048)
    for URL fields where the default would otherwise truncate valid long
    URLs; model backend-auth sites (``obo_audience``/``obo_scopes``) pass
    the REGISTRY's bound, :data:`MODEL_AUTH_TEXT_MAX_LEN`, so the console
    never stores a length the registry load then refuses and the gate's
    stored-side normalization truncates identically to the twins' input
    cleaning.
    """
    if value is None:
        return None
    # OAuth identifiers/URLs have no valid C0 controls. Removing them here
    # (via the one shared spelling of the control class) prevents log/header
    # ambiguity and benefits both MCP and model auth.
    text = strip_control_characters(str(value)).strip()
    if not text:
        return None
    return text[:max_length]


def _parse_obo_scopes_field(raw: Any, stored: Any = None) -> tuple[str | None, JSONResponse | None]:
    """Parse a submitted ``obo_scopes`` field against the length policy.

    The ONE parser both write twins use. Returns ``(value, None)`` to store
    ``value``, ``(None, error)`` for a refused over-length submission, or
    ``(None, None)`` — over-length but IDENTICAL to *stored* under the same
    uncapped transform — which the update twin maps to "omit the column so
    the server preserves the stored value". That omit-unchanged arm is what
    keeps a DB-direct over-length row disarmable and full-form-resavable:
    the echo of the row's own residue is not a change, and refusing it would
    wedge the row (in particular, the pure-disable carve-out must never be
    blocked by residue the operator is not touching).

    The bound measures the CLEANED value: length policy bounds what is
    STORED, and the stored form is the sanitized spelling — measuring the
    raw paste would refuse input whose stored form fits (control bytes a
    terminal paste smuggles in are stripped, never counted). ``stored=None``
    (the create twin) has no residue to echo, so over-length always refuses.
    """
    full = sanitize_backend_auth_scopes(raw)
    if len(full) <= MODEL_AUTH_TEXT_MAX_LEN:
        return full, None
    if stored is not None and full == sanitize_backend_auth_scopes(stored):
        return None, None
    return None, JSONResponse({"error": _SCOPES_TOO_LONG_ERROR}, status_code=400)


def _purge_model_mint_cache(storage: Any, definition_id: str, alias: str) -> None:
    """Best-effort purge of a model definition's mint-cache rows.

    Deletes the definition's rows under BOTH synthetic prefixes — the
    per-user OBO rows and the shared app-identity row — for the *alias* that
    owned them. Sound because the keys are IDENTITY-keyed on the unique
    alias, exactly as the MCP-server purges above key on the unique server
    name: one owning definition per key, so a sibling definition's rows are
    untouchable by construction. Purging a prefix the row's mode never
    minted under is a no-op, so the helper needs no mode dispatch. The ONE
    spelling both write twins call — update (rename / re-aim / scope
    change) and delete — so the key build and the failure posture cannot
    drift between them. Best-effort: the definition write is already
    committed, and the mint-side freshness gate refuses a superseded row
    regardless — this purge is at-rest hygiene, the gate is the serving
    guarantee.
    """
    from turnstone.core.model_oauth import model_app_cache_server, model_obo_cache_server

    if not alias:
        return
    # Per-prefix isolation: a failure deleting one prefix's rows must not
    # abort the other's — the both-prefixes contract holds under partial
    # storage failure, each miss logged on its own.
    for server_key in (model_obo_cache_server(alias), model_app_cache_server(alias)):
        try:
            storage.delete_oauth_tokens_by_key(server_key)
        except Exception:
            log.warning(
                "admin.models.purge_mint_cache_failed definition_id=%s server=%s",
                definition_id,
                server_key,
                exc_info=True,
            )


def _parse_auth_type(body: dict[str, Any]) -> tuple[str | None, JSONResponse | None]:
    """Validate ``auth_type`` from a request body.

    Returns ``(value, None)`` for a valid value, ``(None, error)`` for
    a present-but-invalid value (caller returns ``error``), or
    ``(None, None)`` when ``auth_type`` is absent (caller skips the
    update / falls back to a default).
    """
    if "auth_type" not in body:
        return None, None
    auth_type = str(body["auth_type"]).strip()
    if auth_type not in _MCP_AUTH_TYPES:
        return None, JSONResponse(
            {"error": "auth_type must be 'none', 'static', 'oauth_user', or 'oauth_obo'"},
            status_code=400,
        )
    return auth_type, None


def _tls_skip_verify_for_write(
    body: dict[str, Any], stored: bool, *, transport: str | None, auth_type: str | None
) -> tuple[bool, str | None]:
    """The ``tls_skip_verify`` a row has after a write of *body*, or why the write is refused.

    Absent keeps *stored*. Otherwise only a JSON boolean is accepted: coercing a value such as
    the string ``"false"`` would turn certificate verification off, and a null could mean keeping
    the setting as well as clearing it, so it is refused as on the schedule endpoints. It can be
    on only for a streamable-http server without per-user auth. Per-user rows send each user's
    bearer token, and only a verified certificate keeps that token from whoever answers in the
    server's place. A request that turns it on anywhere else is refused. A *stored* value that
    stops applying (the row moves to stdio or to per-user auth) is cleared, so a later move back
    does not restore it.
    """
    from turnstone.core.mcp_client import tls_skip_verify_applies

    if "tls_skip_verify" in body and body["tls_skip_verify"] is None:
        return stored, "tls_skip_verify must not be null"
    requested = body.get("tls_skip_verify")
    if requested is not None and not isinstance(requested, bool):
        return stored, "tls_skip_verify must be true or false"
    if requested and not tls_skip_verify_applies(transport, auth_type):
        if transport != "streamable-http":
            return stored, "tls_skip_verify applies only to streamable-http servers"
        if is_user_scoped_auth(auth_type):
            return stored, "tls_skip_verify cannot be set for auth_type 'oauth_user' or 'oauth_obo'"
        return stored, "tls_skip_verify cannot be set for this server"
    skip = stored if requested is None else requested
    return skip and tls_skip_verify_applies(transport, auth_type), None


def _effective_tls_skip_verify(row: dict[str, Any]) -> bool:
    """Whether connections to the server in *row* skip certificate verification.

    The column counts only on the rows nodes apply it to, as
    :func:`turnstone.core.mcp_client.tls_skip_verify_applies` decides for both. Two edits that
    cross, one moving the row to stdio or per-user auth while the other turns the setting on, can
    leave it set on another row, where it changes no connection; reads report it as off, and the
    row's next edit clears it.
    """
    from turnstone.core.mcp_client import tls_skip_verify_applies

    return bool(row.get("tls_skip_verify")) and tls_skip_verify_applies(
        row.get("transport"), row.get("auth_type")
    )


def _mcp_null_flag(body: dict[str, Any]) -> str | None:
    """The first of ``auto_approve`` and ``enabled`` that *body* sends as null, or None.

    Both grant or withhold authority, so a null is refused, as on the schedule endpoints
    (:func:`_null_field`): read as false it cleared the flag, and read as "not sent" it would make
    an attempt to clear auto-approval a silent no-op. ``tls_skip_verify`` follows the same rule in
    :func:`_tls_skip_verify_for_write`.
    """
    return next(
        (key for key in ("auto_approve", "enabled") if key in body and body[key] is None), None
    )


def _audit_url_target(url: str) -> dict[str, Any] | None:
    """The scheme, host and port *url* points at, for an audit event, or None unless it is an
    http(s) URL with a host. Never its path or query: either can carry a credential."""
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    return {
        "scheme": parsed.scheme,
        "host": parsed.hostname,
        "port": port if port is not None else (443 if parsed.scheme == "https" else 80),
    }


def _audit_url_origin(url: str) -> str | None:
    """*url* as ``scheme://host:port`` for an audit event (an IPv6 host in brackets), or None
    unless it is an http(s) URL with a host. One string, so the console's audit list shows it."""
    target = _audit_url_target(url)
    if target is None:
        return None
    host = f"[{target['host']}]" if ":" in target["host"] else target["host"]
    return f"{target['scheme']}://{host}:{target['port']}"


def _mcp_name_error(name: str) -> str | None:
    """Why *name* cannot name an MCP server, or None when it can (presence is checked apart)."""
    if not _MCP_NAME_RE.fullmatch(name):
        return "name must match [a-zA-Z0-9._-]+"
    if "__" in name:
        return "name must not contain '__' (reserved delimiter)"
    return None


# urllib's errors that quote nothing of a URL before its host, where a password can sit. Its
# others can (the netloc whole, or a port cut from a password with a "/" in it), so they are not
# echoed.
_SAFE_URL_ERRORS = (
    "Invalid IPv6 URL",
    "Port out of range 0-65535",
    "IPvFuture address is invalid",
    "An IPv4 address cannot be in brackets",
)


def _mcp_url_error(url: str) -> str | None:
    """Why *url* cannot be a streamable-http MCP server's URL, or None when it can.

    Every write of an MCP server (create, update, import, registry install) and the connection
    test share it, so a test refuses the URLs a save refuses. It checks the URL's form only, with
    no address screening.
    """
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.hostname
        parsed.port  # noqa: B018 - raises ValueError for a port out of range
    except ValueError as exc:
        reason = str(exc)
        # The address check quotes only the bracketed host.
        if reason in _SAFE_URL_ERRORS or reason.endswith(
            "does not appear to be an IPv4 or IPv6 address"
        ):
            return f"url: {reason}"
        return "url has an invalid host or port"
    if parsed.scheme not in ("http", "https") or not hostname:
        return "url must be an http:// or https:// URL with a host"
    return None


_HTTP_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def _mcp_headers_error(headers: dict[Any, Any]) -> str | None:
    """Why *headers* cannot go out on an MCP server's requests, or None when they can.

    Names must be HTTP tokens and values printable ASCII with no space or tab at either end:
    httpx2 refuses to send anything else, so the server could never connect, and its error would
    quote the value. Shared like :func:`_mcp_url_error`. The message names a valid header, never
    its value, and never an invalid name, which can be a pasted ``Name: value`` line.
    """
    for name, value in headers.items():
        if not isinstance(name, str) or not _HTTP_TOKEN_RE.fullmatch(name):
            return "headers: a header name is not a valid HTTP header name"
        if not isinstance(value, str):
            return f"headers: the value of '{name}' must be a string"
        if not HEADER_VALUE_RE.fullmatch(value):
            return (
                f"headers: the value of '{name}' has a space at either end, a control character, "
                "or a character outside ASCII"
            )
    return None


def _json_object(raw: Any) -> dict[str, Any]:
    """A stored JSON column (``headers``, ``env``) as a dict, or an empty one."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _changed_entries(sent: Any, stored: Any) -> dict[str, Any] | None:
    """The entries of a request's *sent* object (``headers``, ``env``) that its *stored* JSON
    column does not hold already, or None when *sent* is not an object.

    The admin form re-sends every field, so checking only these keeps a row stored before a
    check editable.
    """
    if not isinstance(sent, dict):
        return None
    kept = _json_object(stored)
    return {k: v for k, v in sent.items() if kept.get(k) != v}


def _enforce_oauth_user_https(auth_type: str, url: str | None) -> JSONResponse | None:
    """Reject per-user-auth MCP server URLs that aren't https (or loopback http).

    Applies to both pool-backed types — ``oauth_user`` and ``oauth_obo`` —
    since both transmit per-user bearers to the server URL. Belt-and-braces
    with :func:`turnstone.core.mcp_client._validate_oauth_user_url`
    so a misconfigured row never persists. Returns the error response or
    ``None`` when the input is acceptable.
    """

    if not is_user_scoped_auth(auth_type):
        return None
    if not url:
        return None  # presence checked elsewhere; this helper only checks scheme
    from turnstone.core.mcp_client import _validate_oauth_user_url

    try:
        _validate_oauth_user_url(url)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return None


def _canonical_oauth_user_url(
    auth_type: str | None, url: str, *, strict: bool = True
) -> tuple[str, JSONResponse | None]:
    """Canonicalize the MCP server URL for a user-scoped row at the write boundary.

    Returns ``(url, None)`` unchanged for other auth types and for an empty
    URL (presence is checked elsewhere). For ``oauth_user`` and
    ``oauth_obo`` the stored value becomes the canonical RFC 8707 resource
    identifier that discovery and every token request use, so the row
    shows the value that goes on the wire, and a fragment or embedded
    credentials are a 400 here with a plain message instead of an opaque
    ``mcp_oauth_error`` redirect at the first consent.

    *strict* is on whenever the request supplies the URL, so the operator
    is told to fix what they typed. It is off when this write only inherits
    an existing row's URL: an edit to some other field must not be refused
    because the row predates this validation, so the stored value is healed
    in place instead.
    """
    if not is_user_scoped_auth(auth_type) or not url:
        return url, None
    from turnstone.core.mcp_oauth import canonical_resource

    try:
        return canonical_resource(url, strict=strict), None
    except ValueError as exc:
        return url, JSONResponse({"error": f"url: {exc}"}, status_code=400)


# The reply to an admin change refused because storage failed partway: nothing was written, and
# the same request can be sent again.
_ADMIN_CHANGE_NOT_SAVED = "The change could not be saved, and nothing was changed. Try again."

# Returned when a server update's compare-and-set finds the row changed since the request read it.
_MCP_SERVER_CHANGED_MEANWHILE = (
    "The server was changed by another request since this one read it. Reload it and try again."
)

# The columns an MCP server update takes its purge, issuer and client decisions from; the write
# applies only while the row still holds the values the request read.
_MCP_BINDING_COLUMNS = (
    "name",
    "auth_type",
    "url",
    "oauth_authorization_server_url",
    "oauth_audience",
    "oauth_scopes",
    "oauth_registration_mode",
)


# Returned when a write failed in a way that may still have committed, and reading again could
# not tell.
_ADMIN_CHANGE_MAYBE_SAVED = "The change may not have been saved. Check before trying again."


def _admin_change_not_saved() -> JSONResponse:
    return JSONResponse({"error": _ADMIN_CHANGE_NOT_SAVED}, status_code=503)


def _mcp_write_in_doubt(
    storage: Any, server_id: str, landed: Callable[[dict[str, Any] | None], bool]
) -> JSONResponse | None:
    """After a storage error on an MCP server write, read the row again: a failure as the commit
    was acknowledged may still have committed.

    Returns ``None`` when *landed* says the row shows the write, for the caller to go on as after
    a success (audit, reload); otherwise the 503 that nothing was changed, or, when the row
    cannot be read, the 503 that the change may have been saved.
    """
    try:
        row = storage.get_mcp_server(server_id)
    except storage_errors():
        return JSONResponse({"error": _ADMIN_CHANGE_MAYBE_SAVED}, status_code=503)
    return None if landed(row) else _admin_change_not_saved()


def _parse_registration_mode(value: Any) -> tuple[str | None, JSONResponse | None]:
    """Return the cleaned ``oauth_registration_mode``, or a 400 for a value no flow runs."""
    mode = _clean_oauth_text(value)
    if mode is None or mode in OAUTH_REGISTRATION_MODES:
        return mode, None
    allowed = " or ".join(repr(name) for name in OAUTH_REGISTRATION_MODES)
    return None, JSONResponse(
        {"error": f"oauth_registration_mode must be {allowed}"}, status_code=400
    )


def _same_oauth_resource(existing_url: str, new_url: str) -> bool:
    """True when two server URLs name the same RFC 8707 resource.

    A stored value that predates canonicalization compares by canonical
    form, so a spelling-only rewrite (host case, default port, root slash)
    is not a URL change. A stored value that cannot be canonicalized
    compares byte-for-byte, as it did before.
    """
    from turnstone.core.mcp_oauth import canonical_resource

    try:
        return canonical_resource(existing_url) == canonical_resource(new_url)
    except ValueError:
        return existing_url == new_url


def _obo_profile(request: Request) -> str:
    """Deployment-level ``[oidc] obo_grant_profile`` (``""`` when OIDC absent).

    One reader for the profile so the create handler, the update handler, and
    the write-time enforcement never diverge on how they resolve it.
    """
    oidc_config = oauth_context(request.app.state).oidc_config
    return str(getattr(oidc_config, "obo_grant_profile", "") or "")


def _oauth_columns_to_clear(auth_type: str | None) -> dict[str, None]:
    """OAuth columns to force-NULL for a row of *auth_type* (shared write policy).

    Single source of the "which OAuth columns does this auth model use" policy,
    consumed by both the create and update handlers so they cannot drift.
    ``oauth_user`` uses every column (nothing cleared); ``oauth_obo`` uses
    ``oauth_audience`` (+ ``oauth_scopes`` under rfc8693) but none of the
    oauth_user-only columns; ``static``/``none`` use no OAuth columns at all.
    ``oauth_client_secret_ct`` is owned by a dedicated write path and is not
    included here. The create and update paths pass every key, the cached
    issuer included.
    """
    if auth_type == "oauth_user":
        return {}
    if auth_type == "oauth_obo":
        return {
            "oauth_client_id": None,
            "oauth_registration_mode": None,
            "oauth_authorization_server_url": None,
            "oauth_as_issuer_cached": None,
        }
    return {  # static / none
        "oauth_client_id": None,
        "oauth_scopes": None,
        "oauth_audience": None,
        "oauth_registration_mode": None,
        "oauth_authorization_server_url": None,
        "oauth_as_issuer_cached": None,
    }


def _enforce_oauth_obo_requirements(
    request: Request,
    auth_type: str,
    *,
    audience: str | None,
    scopes: str | None,
    check_oidc_deployment: bool = True,
) -> JSONResponse | None:
    """Write-time validation for ``oauth_obo`` rows (issue #551).

    ``check_oidc_deployment`` splits the checks by what they guard. The
    DEPLOYMENT-level checks (token-encryption key, OIDC configured/enabled,
    capture opt-in, valid grant profile) reject configuring a NEW obo mint that
    could never work — they run on create and on a flip INTO obo. They are
    SKIPPED for a same-type edit of an existing obo server (``False``): OIDC
    being operator-disabled is a deployment state, not a per-server one, so
    blocking every edit — including the natural remedy of setting
    ``enabled=false`` — would only lock the operator out (the row can still be
    DELETEd, but not disabled). The PER-SERVER validity checks (audience
    required; ``oauth_scopes`` rejected under the entra profile) always run so a
    same-type edit can't leave the row itself invalid.

    Rejects at the write choke point what would otherwise fail per-dispatch at
    runtime (or worse, at the next boot):

    - **No token-encryption key** → 503. An oauth_obo row persists encrypted
      per-user mint-cache rows AND makes ``initialize_mcp_crypto_state``
      ``SystemExit(1)`` at the next restart, so accepting one keyless plants a
      deferred whole-cluster boot failure.
    - **OIDC not enabled / no captured-credential source** → 400. The mint
      redeems the user's captured IdP credential, so an install with no
      ``[oidc]`` issuer (or OIDC operator-disabled) can NEVER mint — every tool
      call would return ``mcp_refresh_unavailable`` ("please retry") forever, a
      permanent misconfig dressed as a transient. Reject at write time.
    - **Invalid ``obo_grant_profile``** → 400. A typo'd deployment profile
      leaves the mint leg unresolved (``obo_misconfigured`` per dispatch), so
      surface it here rather than as a runtime transient that never heals.
    - **No ``oauth_audience``** → 400. The mint engine hard-requires the
      downstream audience; without it every tool call fails transient and logs
      ``obo_misconfigured``. Reject here, exactly as bad URL schemes are.
    - **``oauth_scopes`` under the entra grant profile** → 400. Entra's ``scope``
      is its only audience carrier (the leg pins ``<audience>/.default``), so a
      per-server scope list is silently ignored at mint time — reject it at the
      form instead of letting the operator believe it took effect. (The rfc8693
      profile does use ``oauth_scopes``, so it is allowed there.)
    """
    if auth_type != "oauth_obo":
        return None
    profile = _obo_profile(request)
    if check_oidc_deployment:
        if oauth_context(request.app.state).token_store is None:
            return JSONResponse({"error": _OAUTH_TOKEN_STORE_503_MSG}, status_code=503)
        oidc_config = oauth_context(request.app.state).oidc_config
        # Accept a config that is enabled OR merely transiently un-discovered
        # (``discovery_retryable`` — the IdP was unreachable at this process's
        # boot). OIDC is still CONFIGURED there (issuer set); reject only a
        # genuinely absent / operator-disabled OIDC (neither flag set).
        oidc_configured = oidc_config is not None and (
            getattr(oidc_config, "enabled", False)
            or getattr(oidc_config, "discovery_retryable", False)
        )
        if not oidc_configured:
            return JSONResponse(
                {
                    "error": (
                        "auth_type=oauth_obo requires OIDC sign-in to be configured and "
                        "enabled (it mints per-server tokens from each user's Turnstone "
                        "sign-in). Configure [oidc] and capture_user_credential, or use "
                        "auth_type=oauth_user for per-server consent."
                    )
                },
                status_code=400,
            )
        if not getattr(oidc_config, "capture_user_credential", False):
            # The mint redeems the user's CAPTURED IdP refresh token; with capture
            # off, login persists nothing, so every dispatch returns kind="missing"
            # and the "sign in again" remedy can never succeed — a permanent
            # misconfig this choke point exists to reject. (Enabling capture also
            # requires the encryption key, checked at boot.)
            return JSONResponse(
                {
                    "error": (
                        "auth_type=oauth_obo requires [oidc] capture_user_credential=true "
                        "so each user's sign-in credential is captured for minting; it is "
                        "currently disabled, so this server could never obtain a token."
                    )
                },
                status_code=400,
            )
        from turnstone.core.oauth.grants import OBO_GRANT_PROFILES

        if profile not in OBO_GRANT_PROFILES:
            return JSONResponse(
                {
                    "error": (
                        f"[oidc] obo_grant_profile={profile!r} is not a valid grant profile "
                        f"({', '.join(sorted(OBO_GRANT_PROFILES))}); fix the deployment "
                        "config before configuring oauth_obo servers"
                    )
                },
                status_code=400,
            )
    if not (audience or "").strip():
        return JSONResponse(
            {
                "error": (
                    "auth_type=oauth_obo requires oauth_audience "
                    "(the downstream resource the access token is minted for)"
                )
            },
            status_code=400,
        )
    if (scopes or "").strip() and profile == "entra":
        return JSONResponse(
            {
                "error": (
                    "oauth_scopes is not used by the entra grant profile "
                    "(it mints <audience>/.default); leave it empty or switch "
                    "the deployment to the rfc8693 profile"
                )
            },
            status_code=400,
        )
    return None


def _get_mcp_max_servers(request: Request) -> int:
    """Read cluster.mcp_max_servers via ConfigStore (validated + cached)."""
    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        return int(config_store.get("cluster.mcp_max_servers"))
    return _MCP_MAX_SERVERS


def _audit_oauth_client_secret_set(
    storage: Any,
    actor_id: str,
    server_id: str,
    *,
    cleared: bool,
    cipher: Any,
    ip: str,
) -> None:
    """Emit ``mcp_server.oauth.client_secret_set`` after a write.

    ``cleared=True`` means the operator cleared the secret (empty input);
    ``cleared=False`` means a new secret was stored.  ``cipher`` carries
    the active key fingerprint so audit consumers can correlate decrypt
    failures with the key in use at write time.
    """
    from turnstone.core.audit import record_audit

    fingerprints = getattr(cipher, "key_fingerprints", ()) if cipher is not None else ()
    detail: dict[str, Any] = {"server_id": server_id, "cleared": cleared}
    if fingerprints:
        detail["key_fingerprint"] = fingerprints[0]
    record_audit(
        storage,
        actor_id,
        "mcp_server.oauth.client_secret_set",
        "mcp_server",
        server_id,
        detail,
        ip,
    )


_OAUTH_TOKEN_STORE_503_MSG = (
    "OAuth-MCP encryption key not configured. Set "
    "[security] mcp_token_encryption_key (or mcp_token_encryption_keys "
    "for rotation) in config.toml and restart."
)


# Caps the plaintext, which defends against pathological input blowing up the Fernet ciphertext
# column. Real OAuth client secrets from production AS implementations are well under 256 chars.
_OAUTH_CLIENT_SECRET_MAX_CHARS = 1024
_OAUTH_CLIENT_SECRET_TOO_LONG = (
    f"oauth_client_secret must be {_OAUTH_CLIENT_SECRET_MAX_CHARS} characters or fewer"
)


def _require_token_store_for_oauth_secret(
    request: Request, body: dict[str, Any], *, auth_type: str
) -> JSONResponse | None:
    """Pre-mutation gate for the OAuth client-secret write path.

    Returns a 503 ``JSONResponse`` when ``oauth_client_secret`` is in
    ``body`` and ``auth_type == 'oauth_user'`` but the cluster has no
    Fernet key configured.  Returns ``None`` otherwise (caller proceeds).

    A 400 is returned when the body field is present but not a string or
    null, or longer than ``_OAUTH_CLIENT_SECRET_MAX_CHARS`` — the caller
    should not need to re-validate it.

    Used to fail-fast before ``storage.create_mcp_server`` /
    ``storage.update_mcp_server`` so a refusal never leaves a partially
    written row behind, with no audit event or node reload for it.
    """
    if "oauth_client_secret" not in body or auth_type != "oauth_user":
        return None
    secret_input = body.get("oauth_client_secret")
    if secret_input is not None and not isinstance(secret_input, str):
        return JSONResponse(
            {"error": "oauth_client_secret must be a string or null"},
            status_code=400,
        )
    if secret_input is not None and len(secret_input) > _OAUTH_CLIENT_SECRET_MAX_CHARS:
        return JSONResponse({"error": _OAUTH_CLIENT_SECRET_TOO_LONG}, status_code=400)
    if oauth_context(request.app.state).token_store is None:
        return JSONResponse({"error": _OAUTH_TOKEN_STORE_503_MSG}, status_code=503)
    return None


def _client_secret_write(
    request: Request, body: dict[str, Any], *, auth_type: str
) -> tuple[Any, JSONResponse | None]:
    """The client-secret ciphertext a create or update stores with the server row.

    ``oauth_client_secret`` is read from ``body``; ``None`` or an empty string clears the column.
    Returns ``MCP_SECRET_UNCHANGED`` when the field is absent or ``auth_type`` is not
    ``oauth_user``, and ``(None, error_response)`` when no encryption key is configured.
    Encryption stays in ``MCPTokenStore``; the write itself commits with the change.
    """
    if "oauth_client_secret" not in body or auth_type != "oauth_user":
        return MCP_SECRET_UNCHANGED, None
    err = _require_token_store_for_oauth_secret(request, body, auth_type=auth_type)
    if err is not None:
        return None, err
    token_store = cast("MCPTokenStore | None", oauth_context(request.app.state).token_store)
    if token_store is None:
        return None, JSONResponse({"error": _OAUTH_TOKEN_STORE_503_MSG}, status_code=503)
    secret_text = (body.get("oauth_client_secret") or "").strip()
    return (token_store.encrypt_oauth_client_secret(secret_text) if secret_text else None), None


def _audit_client_secret_write(
    request: Request, storage: Any, audit_uid: str, server_id: str, secret_ct: Any, ip: str
) -> None:
    """Audit a client-secret set or clear that committed with the server row."""
    if secret_ct is MCP_SECRET_UNCHANGED:
        return
    token_store = cast("MCPTokenStore | None", oauth_context(request.app.state).token_store)
    _audit_oauth_client_secret_set(
        storage,
        audit_uid,
        server_id,
        cleared=secret_ct is None,
        cipher=token_store.cipher if token_store is not None else None,
        ip=ip,
    )


def _mask_mcp_secrets(server: dict[str, Any], reveal: bool = False) -> dict[str, Any]:
    """Mask secret fields on an MCP server response dict.

    ``env`` and ``headers`` are masked only when ``reveal`` is False.
    ``oauth_client_secret_ct`` is always masked regardless of ``reveal``
    — it's a write-only field (the admin form accepts plaintext but
    the response just signals presence-or-absence as ``"***"`` /
    ``None``).
    """
    s = dict(server)
    # OAuth client secret ciphertext is write-only at every read path.
    raw_secret = s.get("oauth_client_secret_ct")
    s["oauth_client_secret_ct"] = "***" if raw_secret is not None else None
    if reveal:
        return s
    if s.get("env") and s["env"] != "{}":
        try:
            env_dict = json.loads(s["env"]) if isinstance(s["env"], str) else s["env"]
        except (ValueError, TypeError, RecursionError):
            env_dict = {}
        # A stored value that is not an object (hand-edited rows) shows as empty.
        s["env"] = json.dumps({k: "***" for k in env_dict} if isinstance(env_dict, dict) else {})
    if s.get("headers") and s["headers"] != "{}":
        from turnstone.core.secret_refs import is_reference

        try:
            hdr_dict = json.loads(s["headers"]) if isinstance(s["headers"], str) else s["headers"]
        except (ValueError, TypeError, RecursionError):
            hdr_dict = {}
        # A secret:// reference is not itself a secret; it stays visible. A
        # stored value that is not an object (hand-edited rows) shows as empty.
        s["headers"] = json.dumps(
            {k: (v if is_reference(v) else "***") for k, v in hdr_dict.items()}
            if isinstance(hdr_dict, dict)
            else {}
        )
    return s


async def _secret_reference_problem(value: str) -> tuple[str, int] | None:
    """Resolve a ``secret://`` reference once, off the event loop, before it is stored.

    Returns ``(message, status)`` for a reference the store rejects, so a typo
    never reaches the database: 400 for a malformed or unconfigured reference
    and for a definitive answer (not found, denied, missing field), 503 while
    the store cannot answer. ``None`` means the reference resolved.
    """
    from turnstone.core.secret_refs import SecretError, resolve

    try:
        await asyncio.to_thread(resolve, value)
    except SecretError as exc:
        return str(exc), (503 if exc.retryable else 400)
    return None


async def _check_secret_reference(value: str) -> JSONResponse | None:
    """JSON-response form of :func:`_secret_reference_problem`."""
    problem = await _secret_reference_problem(value)
    if problem is None:
        return None
    message, status = problem
    return JSONResponse({"error": message}, status_code=status)


async def _mcp_secret_fields_problem(headers: Any, env: Any) -> tuple[str, int] | None:
    """Validate ``secret://`` use in an MCP server's headers and env before a write.

    A header value is either a whole reference (resolved once here) or a
    literal; ``Bearer secret://...`` would be sent verbatim, so it is refused.
    stdio ``env`` takes no references at all: its values reach a child
    process unresolved.
    """
    from turnstone.core.secret_refs import contains_reference_text, is_reference

    if isinstance(env, dict):
        for key, value in env.items():
            if is_reference(value):
                return f"env {key!r}: env does not take secret:// references", 400
    if isinstance(headers, dict):
        for key, value in headers.items():
            if contains_reference_text(value):
                return (
                    f"header {key!r}: a secret:// reference must be the whole value; "
                    "store the complete header value (for example 'Bearer ...') in the secret",
                    400,
                )
            if is_reference(value):
                problem = await _secret_reference_problem(value)
                if problem is not None:
                    message, status = problem
                    return f"header {key!r}: {message}", status
    return None


def _header_references(headers: Any) -> dict[str, str]:
    """The header names of *headers* that hold a ``secret://`` reference, with the text.

    A reference is not secret, and which store entry a server was pointed at is
    the one fact an audit reader needs, so it goes into the audit row verbatim.
    """
    from turnstone.core.secret_refs import is_reference

    if not isinstance(headers, dict):
        return {}
    return {str(k): v for k, v in headers.items() if is_reference(v)}


async def _check_mcp_secret_fields(request: Request, headers: Any, env: Any) -> JSONResponse | None:
    """JSON-response form of :func:`_mcp_secret_fields_problem`, behind the reference gate.

    A header reference lets its holder read whatever the store allows and send
    it to the server's URL, so introducing one takes ``admin.mcp`` without the
    service-token bypass, as it does for a model definition's api_key.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.secret_refs import has_reference

    if isinstance(headers, dict) and has_reference(headers):
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err
    problem = await _mcp_secret_fields_problem(headers, env)
    if problem is None:
        return None
    message, status = problem
    return JSONResponse({"error": message}, status_code=status)


async def _probe_model_key(value: str) -> tuple[str, JSONResponse | None]:
    """A model's stored or submitted api_key as Detect and Re-calibrate send it, or the refusal.

    :func:`turnstone.core.model_registry.probe_api_key` off the loop: a ``secret://`` reference
    resolves, and the value follows the rule every key does, so a probe agrees with the loader.
    """
    from turnstone.core.model_registry import probe_api_key
    from turnstone.core.secret_refs import SecretError

    try:
        return await asyncio.to_thread(probe_api_key, value), None
    except SecretError as exc:
        return "", JSONResponse({"error": str(exc)}, status_code=503 if exc.retryable else 400)
    except HeaderValueError as exc:
        return "", JSONResponse({"error": str(exc)}, status_code=400)


async def _resolve_mcp_header_reference(value: str) -> tuple[str, JSONResponse | None]:
    """An MCP header's ``secret://`` reference resolved for a connection test, or the refusal.

    The store round trip runs off the loop. The caller passes references only; a model key
    goes through :func:`_probe_model_key` instead.
    """
    from turnstone.core.secret_refs import SecretError, resolve

    try:
        return await asyncio.to_thread(resolve, value), None
    except SecretError as exc:
        return "", JSONResponse({"error": str(exc)}, status_code=503 if exc.retryable else 400)


def _coord_registry_warning(app_state: Any) -> str:
    """The console registry's current problem, if any, for write and reload replies.

    A refused swap (``coord_registry_error``) comes first; otherwise the aliases
    the last load recorded in ``skipped_aliases`` are named.
    """
    error = str(getattr(app_state, "coord_registry_error", "") or "")
    if error:
        return error
    registry = getattr(app_state, "coord_registry", None)
    skipped = getattr(registry, "skipped_aliases", None) or {}
    if not skipped:
        return ""
    return "model definitions skipped on the console: " + describe_skipped(skipped)


def _mcp_server_to_detail(
    server: dict[str, Any],
    node_statuses: dict[str, dict[str, Any]] | None = None,
    consented_users_count: int | None = None,
) -> dict[str, Any]:
    """Convert a storage dict to a McpServerDetail-shaped dict.

    *consented_users_count* is the Phase 9 admin pill data — distinct
    non-expired tokens issued for this ``(server_name)``.  Omitted
    (``None``) when the row's ``auth_type`` is not ``oauth_user``, so
    static / none rows don't carry an irrelevant ``0``.
    """
    d = dict(server)
    d["tls_skip_verify"] = _effective_tls_skip_verify(server)
    d["status"] = node_statuses or {}
    if consented_users_count is not None:
        d["consented_users_count"] = consented_users_count
    return d


async def _collect_mcp_status(
    request: Request,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Query all nodes — and the console's own manager — for MCP status.

    Returns {node_id: {server_name: status}}.  The console's manager
    reports under the collector's console pseudo-node id (#725): the
    admin MCP view must show the surface coordinators actually dispatch
    through.  Its rows carry the same admin projection node rows give
    the forwarded admin.mcp caller (``has_error`` and the ``error`` text,
    no command/url); on failure the console key is omitted, matching
    ``_fetch``'s None contract.
    """
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _fetch(node: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]] | None]:
        node_id = node.get("node_id", "")
        url = node.get("server_url", "")
        if not url:
            return node_id, None
        async with sem:
            try:
                resp = await client.get(
                    f"{url.rstrip('/')}/v1/api/_internal/mcp-status",
                    headers=headers,
                    timeout=10,
                )
                if resp.status_code == 200:
                    return node_id, resp.json().get("servers", {})
            except Exception:
                log.debug("Failed to fetch MCP status from node %s", node_id, exc_info=True)
        return node_id, None

    async def _console() -> tuple[str, dict[str, dict[str, Any]] | None]:
        # Class constant, not the collector instance: several callers
        # exercise this collector with minimal stubs, and the pseudo-node
        # key must not depend on runtime state they never provided.
        console_id = ClusterCollector.CONSOLE_PSEUDO_NODE_ID
        mgr = getattr(request.app.state, "mcp_client", None)
        if mgr is None:
            return console_id, None
        from turnstone.core.mcp_utils import strip_server_status_for_admin

        # Mirrors internal_mcp_status's admin path: cross-user aggregate
        # view scoped to the requesting admin, with the error text.
        uid = _auth_user_id(request)

        def _status() -> dict[str, dict[str, Any]]:
            all_status = mgr.get_all_server_status(uid, aggregate=True)
            return {n: strip_server_status_for_admin(s) for n, s in all_status.items()}

        try:
            return console_id, await asyncio.to_thread(_status)
        except Exception:
            log.debug("console MCP status read failed", exc_info=True)
            return console_id, None

    results = await asyncio.gather(*[_fetch(n) for n in nodes], _console())
    return {nid: servers for nid, servers in results if servers is not None}


async def admin_list_mcp_servers(request: Request) -> JSONResponse:
    """GET /v1/api/admin/mcp-servers — list all MCP server definitions."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    reveal = str(request.query_params.get("reveal", "")).lower() in ("true", "1")
    servers = storage.list_mcp_servers()

    # Phase 9: bulk-aggregate consented-users-count across all oauth_user
    # rows in a single GROUP BY query (rather than N per-row sync DB
    # round-trips inside this async handler).  Run in parallel with the
    # cross-node HTTP status fan-out below — neither has a data
    # dependency on the other, so awaiting them sequentially would
    # stack the DB latency on top of the fan-out latency.  Skipped
    # entirely when no row is oauth_user so static-only installs
    # exercise zero new storage queries.

    # Both pool-backed types populate oauth_tokens (oauth_user: consents;
    # oauth_obo: minted cache), so run the count for either — it drives the
    # per-row pill: oauth_user's consented-users count and oauth_obo's
    # flush-cache action (gated on count>0 in the UI).
    has_user_scoped = any(is_user_scoped_auth(s.get("auth_type")) for s in servers)
    status_task: asyncio.Task[dict[str, dict[str, dict[str, Any]]]] = asyncio.create_task(
        _collect_mcp_status(request)
    )
    count_task: asyncio.Task[dict[str, int]] | None = (
        asyncio.create_task(asyncio.to_thread(storage.count_mcp_consented_users_grouped_by_server))
        if has_user_scoped
        else None
    )

    node_statuses = await status_task
    consent_counts: dict[str, int] = {}
    if count_task is not None:
        try:
            consent_counts = await count_task
        except Exception:
            log.debug("admin.mcp_consented_users_bulk_count_failed", exc_info=True)

    db_names: set[str] = set()
    result = []
    for s in servers:
        db_names.add(s["name"])
        # Build per-node status for this server
        per_node: dict[str, dict[str, Any]] = {}
        for node_id, node_servers in node_statuses.items():
            status = node_servers.get(s["name"])
            if status:
                per_node[node_id] = status
        # Surface the count for both pool-backed types (oauth_user consents /
        # oauth_obo minted-token cache). Aggregate was pre-computed above with a
        # single bulk GROUP BY query; we just look up here.
        consent_count: int | None = None
        if is_user_scoped_auth(s.get("auth_type")):
            consent_count = consent_counts.get(s["name"], 0)
        s = _mask_mcp_secrets(s, reveal)
        result.append(_mcp_server_to_detail(s, per_node, consent_count))

    # Merge config-sourced servers visible on nodes but not in DB
    config_names: set[str] = set()
    for node_servers in node_statuses.values():
        for name in node_servers:
            if name not in db_names:
                config_names.add(name)
    for name in sorted(config_names):
        # Build a synthetic read-only entry from node-reported data
        per_node = {}
        transport = "stdio"
        command = ""
        url = ""
        for node_id, node_servers in node_statuses.items():
            ns = node_servers.get(name)
            if ns:
                per_node[node_id] = ns
                transport = ns.get("transport", "stdio")
                command = ns.get("command", "")
                url = ns.get("url", "")
        result.append(
            {
                "server_id": "",
                "name": name,
                "transport": transport,
                "command": command,
                "args": "[]",
                "url": url,
                "headers": "{}",
                "env": "{}",
                "auto_approve": False,
                "enabled": True,
                "tls_skip_verify": False,
                "created_by": "",
                "auth_type": "static",
                "created": "",
                "updated": "",
                "source": "config",
                "status": per_node,
            }
        )

    return JSONResponse({"servers": result})


async def admin_create_mcp_server(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers — create an MCP server definition."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:64]
    transport = str(body.get("transport", "")).strip()
    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    name_error = _mcp_name_error(name)
    if name_error:
        return JSONResponse({"error": name_error}, status_code=400)
    if transport not in ("stdio", "streamable-http"):
        return JSONResponse(
            {"error": "transport must be 'stdio' or 'streamable-http'"},
            status_code=400,
        )
    if transport == "stdio" and not str(body.get("command", "")).strip():
        return JSONResponse({"error": "command is required for stdio transport"}, status_code=400)
    if transport == "streamable-http" and not str(body.get("url", "")).strip():
        return JSONResponse(
            {"error": "url is required for streamable-http transport"}, status_code=400
        )
    if transport == "streamable-http":
        raw_headers = body.get("headers")
        input_error = _mcp_url_error(str(body.get("url", "")).strip()) or (
            _mcp_headers_error(raw_headers) if isinstance(raw_headers, dict) else None
        )
        if input_error:
            return JSONResponse({"error": input_error}, status_code=400)

    auth_type_value, err_resp = _parse_auth_type(body)
    if err_resp is not None:
        return err_resp
    # Helper returns None when key is absent — fall back to the default.
    auth_type = auth_type_value if auth_type_value is not None else "static"
    tls_skip_verify, tls_error = _tls_skip_verify_for_write(
        body, False, transport=transport, auth_type=auth_type
    )
    if tls_error:
        return JSONResponse({"error": tls_error}, status_code=400)
    if null_flag := _mcp_null_flag(body):
        return JSONResponse({"error": f"{null_flag} must not be null"}, status_code=400)
    auto_approve, err_resp = _parse_strict_bool(
        body.get("auto_approve"), default=False, field="auto_approve"
    )
    if err_resp is not None:
        return err_resp
    enabled, err_resp = _parse_strict_bool(body.get("enabled"), default=True, field="enabled")
    if err_resp is not None:
        return err_resp

    # Clean the OAuth text fields ONCE — reused by both the write-time validator
    # and the persisted ``oauth_cols`` below, so the validated and persisted
    # values (and the 2048 max_length) can't silently diverge.
    clean_audience = _clean_oauth_text(body.get("oauth_audience"), max_length=2048)
    clean_scopes = _clean_oauth_text(body.get("oauth_scopes"))

    # A user-scoped row stores its URL in canonical RFC 8707 form (the value
    # discovery and every token request use); other rows keep the typed value.
    server_url, err_resp = _canonical_oauth_user_url(auth_type, str(body.get("url", "")).strip())
    if err_resp is not None:
        return err_resp

    # sec-1: oauth_user/oauth_obo must use https:// (loopback http allowed for dev).
    err_resp = _enforce_oauth_user_https(auth_type, server_url)
    if err_resp is not None:
        return err_resp

    # #551: oauth_obo needs an encryption key + an audience at write time.
    err_resp = _enforce_oauth_obo_requirements(
        request,
        auth_type,
        audience=clean_audience,
        scopes=clean_scopes,
    )
    if err_resp is not None:
        return err_resp

    # Check max servers
    existing = storage.list_mcp_servers()
    max_servers = _get_mcp_max_servers(request)
    if len(existing) >= max_servers:
        return JSONResponse(
            {"error": f"Maximum {max_servers} servers"},
            status_code=400,
        )

    # Check name uniqueness
    if storage.get_mcp_server_by_name(name):
        return JSONResponse(
            {"error": f"Server '{name}' already exists"},
            status_code=409,
        )

    # bug-1 / sec-1: validate token-store availability and JSON shape BEFORE
    # any storage mutation so a missing key leaves no orphan oauth_user row.
    err_resp = _require_token_store_for_oauth_secret(request, body, auth_type=auth_type)
    if err_resp is not None:
        return err_resp

    server_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    args_list = body.get("args", [])
    headers_dict = body.get("headers", {})
    env_dict = body.get("env", {})
    err = await _check_mcp_secret_fields(request, headers_dict, env_dict)
    if err is not None:
        return err

    # Column policy — the SAME ``_oauth_columns_to_clear`` rule the update
    # handler applies on a flip: persist only the OAuth columns the target
    # auth_type actually uses, so a row created as oauth_obo can't carry a
    # client_id / registration_mode / AS-URL straight into a later oauth_user
    # flip. ``oauth_as_issuer_cached`` (nulled by the cleared set for a
    # non-oauth_user type) IS a valid create parameter, so it passes through
    # to ``create_mcp_server`` as its default None.
    registration_mode, err_resp = _parse_registration_mode(body.get("oauth_registration_mode"))
    if err_resp is not None:
        return err_resp
    oauth_cols: dict[str, Any] = {
        "oauth_client_id": _clean_oauth_text(body.get("oauth_client_id")),
        "oauth_scopes": clean_scopes,
        "oauth_audience": clean_audience,
        "oauth_registration_mode": registration_mode,
        "oauth_authorization_server_url": _clean_oauth_text(
            body.get("oauth_authorization_server_url"), max_length=2048
        ),
    }
    oauth_cols.update(_oauth_columns_to_clear(auth_type))

    secret_ct, err_resp = _client_secret_write(request, body, auth_type=auth_type)
    if err_resp is not None:
        return err_resp
    if secret_ct is not MCP_SECRET_UNCHANGED:
        oauth_cols["oauth_client_secret_ct"] = secret_ct
    try:
        created = storage.create_mcp_server(
            server_id=server_id,
            name=name,
            transport=transport,
            command=str(body.get("command", "")).strip(),
            args=json.dumps(args_list) if isinstance(args_list, list) else "[]",
            url=server_url,
            headers=json.dumps(headers_dict) if isinstance(headers_dict, dict) else "{}",
            env=json.dumps(env_dict) if isinstance(env_dict, dict) else "{}",
            auto_approve=auto_approve,
            enabled=enabled,
            tls_skip_verify=tls_skip_verify,
            created_by=audit_uid,
            auth_type=auth_type,
            **oauth_cols,
        )
    except storage_errors():
        log.warning("admin.mcp.create_failed name=%s", name, exc_info=True)
        # The id is this request's own, so a row under it is this create.
        in_doubt = _mcp_write_in_doubt(storage, server_id, lambda row: row is not None)
        if in_doubt is not None:
            return in_doubt
        created = True
    if not created:  # another request took the name since the check above
        return JSONResponse({"error": f"Server '{name}' already exists"}, status_code=409)

    _audit_client_secret_write(request, storage, audit_uid, server_id, secret_ct, ip)

    audit_detail: dict[str, Any] = {"name": name, "auth_type": auth_type}
    if tls_skip_verify:
        # First, as on an update: the Audit tab shows only a detail's first three keys.
        audit_detail = {"tls_skip_verify": True, **audit_detail}
    if header_refs := _header_references(headers_dict):
        audit_detail["header_references"] = header_refs
    if "oauth_client_secret" in body:
        audit_detail["oauth_client_secret"] = "(redacted)"
        if secret_ct is not MCP_SECRET_UNCHANGED:
            audit_detail["oauth_client_secret_set"] = secret_ct is not None
    if transport == "streamable-http":
        # Where the server points, never its path or query, which can carry a credential. Last,
        # so a header reference or client-secret marker keeps its place among those three keys.
        audit_detail["url"] = _audit_url_origin(server_url)
    record_audit(
        storage,
        audit_uid,
        "mcp_server.create",
        "mcp_server",
        server_id,
        audit_detail,
        ip,
    )

    server = storage.get_mcp_server(server_id)
    # Auto-reload nodes so the new server reaches them (and per-user pools
    # re-prime for active sessions) without a separate /reload — scheduled after
    # the response so the write isn't blocked on cluster fan-out.
    return JSONResponse(
        _mcp_server_to_detail(_mask_mcp_secrets(server or {})),
        background=_schedule_mcp_reload(request),
    )


async def admin_get_mcp_server(request: Request) -> JSONResponse:
    """GET /v1/api/admin/mcp-servers/{server_id} — get single MCP server."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    server_id = request.path_params["server_id"]
    server = storage.get_mcp_server(server_id)
    if server is None:
        return JSONResponse({"error": "MCP server not found"}, status_code=404)

    node_statuses = await _collect_mcp_status(request)
    per_node: dict[str, dict[str, Any]] = {}
    for node_id, node_servers in node_statuses.items():
        status = node_servers.get(server["name"])
        if status:
            per_node[node_id] = status

    reveal = str(request.query_params.get("reveal", "")).lower() in ("true", "1")
    server = _mask_mcp_secrets(server, reveal)
    return JSONResponse(_mcp_server_to_detail(server, per_node))


async def admin_update_mcp_server(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/mcp-servers/{server_id} — update an MCP server."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.storage._protocol import StorageConflictError
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    server_id = request.path_params["server_id"]
    existing = storage.get_mcp_server(server_id)
    if existing is None:
        return JSONResponse({"error": "MCP server not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    updates: dict[str, Any] = {}
    if "name" in body:
        name = str(body["name"]).strip()[:64]
        if not name:
            return JSONResponse({"error": "name cannot be empty"}, status_code=400)
        name_error = _mcp_name_error(name)
        if name_error:
            return JSONResponse({"error": name_error}, status_code=400)
        if name != existing["name"] and storage.get_mcp_server_by_name(name):
            return JSONResponse(
                {"error": f"Server '{name}' already exists"},
                status_code=409,
            )
        updates["name"] = name
    if "transport" in body:
        transport = str(body["transport"]).strip()
        if transport not in ("stdio", "streamable-http"):
            return JSONResponse(
                {"error": "transport must be 'stdio' or 'streamable-http'"},
                status_code=400,
            )
        updates["transport"] = transport
    if "command" in body:
        updates["command"] = str(body["command"]).strip()
    if "args" in body:
        updates["args"] = json.dumps(body["args"]) if isinstance(body["args"], list) else "[]"
    if "url" in body:
        updates["url"] = str(body["url"]).strip()
    if "headers" in body:
        updates["headers"] = (
            json.dumps(body["headers"]) if isinstance(body["headers"], dict) else "{}"
        )
    if "env" in body:
        updates["env"] = json.dumps(body["env"]) if isinstance(body["env"], dict) else "{}"
    # A stored reference echoed back unchanged (GET shows it verbatim) is keep-existing: only
    # new or changed values face the gate and the store round trip.
    changed_headers = _changed_entries(body.get("headers"), existing.get("headers"))
    changed_env = _changed_entries(body.get("env"), existing.get("env"))
    err = await _check_mcp_secret_fields(request, changed_headers, changed_env)
    if err is not None:
        return err
    if null_flag := _mcp_null_flag(body):
        return JSONResponse({"error": f"{null_flag} must not be null"}, status_code=400)
    for _bool_key in ("auto_approve", "enabled"):
        if _bool_key in body:
            bool_value, err_resp = _parse_strict_bool(
                body[_bool_key], default=bool(existing.get(_bool_key)), field=_bool_key
            )
            if err_resp is not None:
                return err_resp
            updates[_bool_key] = bool_value
    auth_type_value, err_resp = _parse_auth_type(body)
    if err_resp is not None:
        return err_resp
    if auth_type_value is not None:
        updates["auth_type"] = auth_type_value
    for _oauth_key in (
        "oauth_client_id",
        "oauth_scopes",
    ):
        if _oauth_key in body:
            updates[_oauth_key] = _clean_oauth_text(body[_oauth_key])
    # A stored mode sent back unchanged (a client writing the row back) is kept, whatever it is,
    # as an unchanged URL or header is; only a change is checked.
    if "oauth_registration_mode" in body and _clean_oauth_text(body["oauth_registration_mode"]) != (
        existing.get("oauth_registration_mode") or None
    ):
        updates["oauth_registration_mode"], err_resp = _parse_registration_mode(
            body["oauth_registration_mode"]
        )
        if err_resp is not None:
            return err_resp
    for _oauth_url_key in (
        "oauth_audience",
        "oauth_authorization_server_url",
    ):
        if _oauth_url_key in body:
            updates[_oauth_url_key] = _clean_oauth_text(body[_oauth_url_key], max_length=2048)
    # A streamable-http row's URL and headers are checked where this request changes them, and
    # the URL also when the row moves onto streamable-http. The admin form re-sends every field,
    # so checking an unchanged value would make a row stored before the check uneditable.
    transport_after = updates.get("transport", existing.get("transport"))
    if transport_after == "streamable-http":
        url_after = str(updates.get("url", existing.get("url")) or "")
        moved = transport_after != existing.get("transport")
        input_error = None
        if moved or url_after != (existing.get("url") or ""):
            input_error = _mcp_url_error(url_after)
        if not input_error and changed_headers is not None:
            input_error = _mcp_headers_error(changed_headers)
        if input_error:
            return JSONResponse({"error": input_error}, status_code=400)

    old_auth = existing.get("auth_type")
    new_auth = updates.get("auth_type")
    # A flip is any auth_type transition. ``oauth_audience`` and ``oauth_scopes``
    # keep their meaning only WITHIN an auth type — across oauth_user↔oauth_obo
    # the audience is a resource indicator vs. an IdP-side app identifier, and
    # the scopes are AS-consent scopes vs. an rfc8693 exchange scope — so on a
    # flip they must NEVER carry from the old row; they are recomputed from the
    # request body (or NULLed) for the target type below.
    is_flip = new_auth is not None and new_auth != old_auth

    if not is_flip:
        # SAME-TYPE edit: a re-send of oauth_scopes / oauth_audience equal to the
        # row's current value is a genuine no-op — drop it from ``updates`` so the
        # admin form's unconditional re-send of pre-filled fields doesn't (a)
        # trip the mint-cache purge triggers or (b) trip the entra scope
        # rejection that would otherwise make a legacy-scoped row un-editable.
        # (On a flip this comparison is meaningless — the old value is in the
        # other auth model's semantics — so it is skipped.)
        for _noop_key in ("oauth_scopes", "oauth_audience"):
            if _noop_key in updates and (updates[_noop_key] or None) == (
                existing.get(_noop_key) or None
            ):
                del updates[_noop_key]

    # Scrub the OAuth columns the target auth_type does NOT use — on EVERY write,
    # not just a flip. This is a SECURITY invariant, not a flip nicety: a
    # same-type edit can still inject a column the type doesn't use (e.g. an API
    # PUT of {"auth_type":"static","oauth_authorization_server_url":"…attacker…"}
    # onto a static row), which — because oauth_user legitimately USES that
    # column — would then survive a later flip to oauth_user and redirect every
    # consenting user's OAuth traffic. The persisted OAuth columns must be a pure
    # function of the target auth_type (the create handler enforces the same via
    # ``_oauth_columns_to_clear``). ``oauth_client_secret_ct`` is owned by a
    # dedicated write path (see below). ``target_auth`` is the effective
    # post-update auth type — reused below by the write-time validators.
    target_auth = new_auth if new_auth is not None else (old_auth or "static")
    if is_flip and new_auth is not None and is_user_scoped_auth(new_auth):
        # FLIP into a user-scoped type: the columns whose MEANING differs across
        # oauth_user↔oauth_obo must be recomputed from the body — present → that
        # value, absent → NULL — never inherited from the old model's row. For
        # oauth_audience/oauth_scopes this is the semantic-boundary rule; for a
        # flip INTO oauth_user the oauth_user-only columns (client_id /
        # registration / AS-URL) are also recomputed, so a stale/injected value
        # left on the pre-flip static/none/obo row cannot carry in (those models
        # don't use these columns, so the operator supplies them fresh here).
        updates["oauth_audience"] = updates.get("oauth_audience")
        updates["oauth_scopes"] = updates.get("oauth_scopes")
        if new_auth == "oauth_user":
            for _user_col in (
                "oauth_client_id",
                "oauth_registration_mode",
                "oauth_authorization_server_url",
            ):
                updates[_user_col] = updates.get(_user_col)
    updates.update(_oauth_columns_to_clear(target_auth))
    # Judged on the row as it will be, like the OAuth columns above. A new URL keeps the stored
    # value, as it keeps the headers. A value the request sends is stored, so of two saves that
    # cross the later one wins, as for auto_approve and enabled. The comparison with the column
    # itself clears a value left where it does not apply.
    tls_skip_verify, tls_error = _tls_skip_verify_for_write(
        body,
        _effective_tls_skip_verify(existing),
        transport=transport_after,
        auth_type=target_auth,
    )
    if tls_error:
        return JSONResponse({"error": tls_error}, status_code=400)
    if "tls_skip_verify" in body or tls_skip_verify != bool(existing.get("tls_skip_verify")):
        updates["tls_skip_verify"] = tls_skip_verify
    # A user-scoped row stores its URL in canonical RFC 8707 form, judged on
    # the post-update auth type and applied to the merged URL, so a flip into
    # oauth_user that omits ``url`` canonicalizes (or rejects) the stored value
    # exactly as a create would.
    if is_user_scoped_auth(target_auth):
        merged_url = str(updates.get("url", existing.get("url")) or "")
        canonical_url, err_resp = _canonical_oauth_user_url(
            target_auth, merged_url, strict="url" in updates or is_flip
        )
        if err_resp is not None:
            return err_resp
        if "url" in updates or canonical_url != merged_url:
            updates["url"] = canonical_url
    # Renaming a pool-backed row needs the same per-user-token purge as
    # delete: the tokens are keyed on the OLD ``server_name`` and a row
    # later created with that old name (with attacker-controlled URL)
    # would otherwise silently rebind them.
    name_changing = "name" in updates and existing.get("name", "") != updates["name"]
    # Any auth_type transition touching a pool-backed type (oauth_user or
    # oauth_obo) purges the per-user rows: leaving to static/none orphans them;
    # oauth_user↔oauth_obo mixes semantically different rows (per-server-AS
    # refresh tokens vs minted cache) and would otherwise leave a live grant at
    # the old AS unrevoked and refresh-bearing rows in the mint cache.
    auth_type_purge = is_flip and (is_user_scoped_auth(old_auth) or is_user_scoped_auth(new_auth))
    # URL change on a pool-backed row needs the same purge: bearer tokens
    # are bound (via OAuth resource / audience) to the URL active at
    # mint/consent time, so sending them to a new URL is a token-binding
    # violation. A compromised admin who flips the URL to an attacker
    # endpoint would otherwise replay every user's bearer there silently.
    # Compared by resource, not by spelling: the first re-save of a row stored
    # before canonicalization rewrites `https://Host/` to `https://host` and
    # must not read as a target change that purges every user's tokens.
    url_changing = (
        is_user_scoped_auth(old_auth)
        and "url" in updates
        and not _same_oauth_resource(str(existing.get("url") or ""), updates["url"])
    )
    # The cached AS issuer was discovered from the URL and the AS override
    # the row had at the time; a change to either makes it describe a
    # different row, and nothing else ever clears it.
    as_url_changing = "oauth_authorization_server_url" in body and (
        updates.get("oauth_authorization_server_url") or None
    ) != (existing.get("oauth_authorization_server_url") or None)
    if url_changing or as_url_changing:
        updates["oauth_as_issuer_cached"] = None
    # Pointing a row at a different authorization server is a token-binding
    # change like a URL change: the stored refresh tokens were issued by the
    # OLD authorization server, and the next refresh would present them to the
    # new one.
    as_url_purge = as_url_changing and is_user_scoped_auth(old_auth)
    # A dynamically registered client, id and secret alike, was issued by the authorization
    # server the row pointed at. On either event that drops the cached issuer it goes, and
    # registration runs again wherever the row points now. Either mode counts: one save can
    # switch out of dynamic registration or into it. An id this request sets is the operator's
    # and stays; one that only repeats the stored id is cleared. A pre-registered row keeps both.
    stored_mode = existing.get("oauth_registration_mode") or None
    mode_after = updates.get("oauth_registration_mode", stored_mode)
    clear_dcr_client = (url_changing or as_url_changing) and (
        registers_a_client(stored_mode) or registers_a_client(mode_after)
    )
    if clear_dcr_client and (updates.get("oauth_client_id") or None) in (
        None,
        existing.get("oauth_client_id") or None,
    ):
        updates["oauth_client_id"] = None
    # Changing oauth_audience on a pool-backed row is a token-binding change too:
    # minted obo bearers (and oauth_user tokens) are audience-scoped, so cached
    # rows for the OLD audience must be purged or a privilege reduction silently
    # doesn't take effect until they expire. (auth_type flips already purge, so
    # only guard the same-type edit here.) Like ``scopes_changing`` below, the
    # same-type no-op normalization above already dropped an equal re-sent value
    # from ``updates``, so "in updates" already means a genuine change.
    audience_changing = (
        is_user_scoped_auth(old_auth) and not is_flip and "oauth_audience" in updates
    )
    # Changing oauth_scopes on an oauth_obo row is the same token-binding
    # change under the rfc8693 profile: the exchange scope shapes the minted
    # bearer's privileges, so cached rows minted with the OLD scopes must be
    # purged or a scope narrowing silently doesn't take effect until token
    # TTL — inconsistent with the audience purge above. oauth_user scope
    # edits deliberately do NOT purge (consent scopes bind per-grant at the
    # AS; step-up re-consent handles widening). The no-op normalization
    # above guarantees "in updates" here means a genuine change.
    scopes_changing = old_auth == "oauth_obo" and not is_flip and "oauth_scopes" in updates
    # Leaving oauth_user (to static/none OR to oauth_obo, which doesn't use the
    # per-server client secret) clears the encrypted secret column below.
    leaving_oauth_user = (
        old_auth == "oauth_user" and new_auth is not None and new_auth != "oauth_user"
    )

    # bug-2 / sec-1: validate token-store availability and JSON shape BEFORE
    # ``storage.update_mcp_server`` so a missing key doesn't leave partial
    # column changes persisted. ``target_auth`` (above) is the effective
    # post-update auth type — one derivation feeds both the column scrub and
    # these validators so they can't disagree on the row's type.
    auth_type_now = target_auth
    err_resp = _require_token_store_for_oauth_secret(request, body, auth_type=auth_type_now)
    if err_resp is not None:
        return err_resp
    # The client secret commits with the change. A secret this request sets is written; leaving
    # oauth_user, or a dynamically registered client being dropped, clears it.
    secret_ct, err_resp = _client_secret_write(request, body, auth_type=auth_type_now)
    if err_resp is not None:
        return err_resp
    if secret_ct is MCP_SECRET_UNCHANGED and (leaving_oauth_user or clear_dcr_client):
        secret_ct = None

    # sec-1: enforce https:// for the post-update url+auth_type combination,
    # using the new url if present in updates, else the existing row's url.
    url_now = updates.get("url", existing.get("url", ""))
    err_resp = _enforce_oauth_user_https(auth_type_now, url_now)
    if err_resp is not None:
        return err_resp

    # #551: an oauth_obo row (whether newly flipped or edited) needs an
    # encryption key + an audience — validated against the merged post-update
    # audience. The entra-scope reject fires ONLY when this request actually
    # CHANGES scopes ("oauth_scopes" in updates — the no-op normalization
    # above already dropped a re-sent equal value), never on the carried-over
    # existing value: otherwise a pre-existing scoped row under the entra
    # profile becomes un-editable — the admin form always re-submits the
    # pre-filled field, so every unrelated save would 400.
    audience_now = updates.get("oauth_audience", existing.get("oauth_audience"))
    scopes_being_set = updates.get("oauth_scopes") if "oauth_scopes" in updates else None
    # Run the DEPLOYMENT-level OIDC checks only when this write is a NEW obo
    # enablement (a flip INTO obo); a same-type edit of an existing obo server
    # keeps only the per-server validity checks, so an operator can still
    # disable / edit an obo server after OIDC was operator-disabled.
    err_resp = _enforce_oauth_obo_requirements(
        request,
        auth_type_now,
        audience=audience_now,
        scopes=scopes_being_set,
        check_oidc_deployment=is_flip,
    )
    if err_resp is not None:
        return err_resp

    # Purge per-user tokens + pending OAuth states keyed on the row's name on
    # rename, on any pool-backed auth_type transition, on URL change, or on an
    # audience / obo-scope change for a pool-backed row. All cases would
    # otherwise leave tokens orphaned-and-rebindable or bound to a superseded
    # URL/audience/scope set (the OAuth tables key on the mutable
    # ``server_name`` and tokens are bound to the URL + audience + scopes
    # active at mint/consent time). The purge and the change commit in one
    # transaction, so neither lands without the other.
    purge_oauth_rows = (
        name_changing
        or auth_type_purge
        or url_changing
        or as_url_purge
        or audience_changing
        or scopes_changing
    )
    # Written even when *updates* is empty (it then stamps only ``updated``): the write is what
    # says whether the row still exists, so a server deleted since the read above answers 404
    # before any secret write, audit event or reload.
    try:
        found = storage.update_mcp_server(
            server_id,
            purge_oauth_rows=purge_oauth_rows,
            oauth_client_secret_ct=secret_ct,
            # Every decision above was taken from the row read before the body: the write applies
            # only while the row still holds those values.
            expected={column: existing.get(column) for column in _MCP_BINDING_COLUMNS},
            **updates,
        )
    except StorageConflictError:
        if not name_changing:
            raise
        # Another request took the name since the check above.
        return JSONResponse(
            {"error": f"Server '{updates['name']}' already exists"}, status_code=409
        )
    except storage_errors():
        log.warning("admin.mcp.update_failed server_id=%s", server_id, exc_info=True)
        # The row shows this write by what the request set. The clears the update derives (the
        # cached issuer, a dynamically registered client's id and secret) go with a URL,
        # authorization-server or auth-type change the other columns show, and discovery or a
        # registration may have set them again before this read.
        written = {
            k: v
            for k, v in updates.items()
            if k != "oauth_as_issuer_cached" and not (k == "oauth_client_id" and clear_dcr_client)
        }
        if (
            secret_ct is not MCP_SECRET_UNCHANGED
            and "oauth_client_secret" in body
            and not clear_dcr_client
        ):
            written["oauth_client_secret_ct"] = secret_ct
        in_doubt = _mcp_write_in_doubt(
            storage,
            server_id,
            lambda row: row is not None and all(row.get(k) == v for k, v in written.items()),
        )
        if in_doubt is not None:
            return in_doubt
        found = True
    if not found:
        # Deleted since the read above, or changed by another request: either way nothing was
        # written, and the decisions above may not hold for the row as it is now.
        try:
            gone = storage.get_mcp_server(server_id) is None
        except storage_errors():
            return _admin_change_not_saved()
        if gone:
            return JSONResponse({"error": "MCP server not found"}, status_code=404)
        return JSONResponse({"error": _MCP_SERVER_CHANGED_MEANWHILE}, status_code=409)

    audit_uid, ip = _audit_context(request)

    # sec-2: leaving ``oauth_user`` cleared the encrypted client secret in the write above, as
    # "disable OAuth" should: stale ciphertext would resurface if the row were flipped back. A
    # clear is audited when it removed a secret or the request asked for one.
    if (
        secret_ct is not None
        or "oauth_client_secret" in body
        or existing.get("oauth_client_secret_ct") is not None
    ):
        _audit_client_secret_write(request, storage, audit_uid, server_id, secret_ct, ip)

    audit_detail = dict(updates)
    # Values that can carry a credential: a stdio server's arguments (--api-key ...) as much as
    # its environment or a server's headers.
    for _secret_key in ("env", "headers", "args"):
        if _secret_key in audit_detail:
            audit_detail[_secret_key] = "(updated)"
    # Where a new URL points, never its path or query, which can carry a credential. The form
    # re-sends an unchanged URL with every save, which says nothing.
    if "url" in audit_detail:
        if audit_detail["url"] == (existing.get("url") or ""):
            del audit_detail["url"]
        elif audit_detail["url"]:
            audit_detail["url"] = _audit_url_origin(audit_detail["url"]) or "(updated)"
    # The same for the OAuth settings that hold a URL: an oauth_user audience is the server's own
    # URL (the form fills it in from there), and the form re-sends the authorization server's URL
    # with every save. Every http(s) value is cut to its origin, a URL-form obo app identifier or
    # an issuer's tenant path included; another value, such as an api:// identifier, is kept.
    for _url_key in ("oauth_audience", "oauth_authorization_server_url"):
        _url_value = audit_detail.get(_url_key)
        if isinstance(_url_value, str) and _url_value.lower().startswith(("http:", "https:")):
            audit_detail[_url_key] = _audit_url_origin(_url_value) or "(updated)"
    # Any edit of a server that skips certificate verification says so, whatever it changed: a
    # new URL or new headers then go to a server whose certificate goes unchecked. So does the
    # edit that clears the setting. First, since the Audit tab shows only a detail's first three
    # keys and a full-form save stores many more; *updates* holds the same value when it holds
    # one. The false a form re-sends for a server that verifies stays among the other settings.
    if tls_skip_verify or tls_skip_verify != bool(existing.get("tls_skip_verify")):
        audit_detail = {"tls_skip_verify": tls_skip_verify, **audit_detail}
    if header_refs := _header_references(body.get("headers")):
        audit_detail["header_references"] = header_refs
    if "oauth_client_secret" in body:
        audit_detail["oauth_client_secret"] = "(redacted)"
        if secret_ct is not MCP_SECRET_UNCHANGED and auth_type_now == "oauth_user":
            audit_detail["oauth_client_secret_set"] = secret_ct is not None
    record_audit(
        storage,
        audit_uid,
        "mcp_server.update",
        "mcp_server",
        server_id,
        audit_detail,
        ip,
    )

    server = storage.get_mcp_server(server_id)
    # Auto-reload nodes so the edit (incl. a pool auth_type flip) reaches them
    # and active sessions re-prime — scheduled after the response so the write
    # isn't blocked on cluster fan-out.
    return JSONResponse(
        _mcp_server_to_detail(_mask_mcp_secrets(server or {})),
        background=_schedule_mcp_reload(request),
    )


async def admin_delete_mcp_server(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/mcp-servers/{server_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    server_id = request.path_params["server_id"]
    existing = storage.get_mcp_server(server_id)
    if existing is None:
        return JSONResponse({"error": "MCP server not found"}, status_code=404)

    # The per-user tokens + pending OAuth states keyed on this name go in the
    # same transaction as the row. The OAuth tables are keyed on the mutable
    # ``server_name``; left behind, they would be rebound by a future server
    # with the same name (and an attacker-controlled URL).
    existing_name = existing.get("name", "")
    try:
        deleted = storage.delete_mcp_server(server_id)
    except storage_errors():
        log.warning("admin.mcp.delete_failed server_id=%s", server_id, exc_info=True)
        in_doubt = _mcp_write_in_doubt(storage, server_id, lambda row: row is None)
        if in_doubt is not None:
            return in_doubt
        deleted = True
    if not deleted:  # another request deleted the server since the read above
        return JSONResponse({"error": "MCP server not found"}, status_code=404)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "mcp_server.delete",
        "mcp_server",
        server_id,
        {"name": existing_name},
        ip,
    )

    # Auto-reload nodes so they drop the removed server — scheduled after the
    # response so the delete isn't blocked on cluster fan-out.
    return JSONResponse({"status": "ok"}, background=_schedule_mcp_reload(request))


# Guards construction and reconciliation of the console's MCP client manager. Overlapping
# admin-write fan-outs must share one manager; creating two would leave an unreferenced
# manager's event-loop thread and connections running.
_CONSOLE_MCP_ENSURE_LOCK = threading.Lock()


def _ensure_console_mcp_client(app: Any) -> dict[str, Any]:
    """Reconcile — and lazily construct — the console's own MCP client manager.

    The console hosts an ``MCPClientManager`` so coordinator-kind
    workstreams get an MCP tool surface (#725).  Node parity throughout:
    construction goes through ``create_mcp_client`` — the same catalog
    resolution as a node host (DB rows, then ``mcp.config_path``, then
    this host's config.toml; ``None`` when nothing is configured) — and
    the reconcile arm runs whenever a manager exists, so running
    coordinators track admin edits exactly like node sessions do.

    This is the ONE lazy-construct/reconcile path for every post-boot trigger — the admin-write
    reload fan-out and the operator ``POST /reload`` — mirroring the node's ``internal_mcp_reload``.
    Both hosts serialize construction and reconciliation so concurrent triggers share one manager.

    Plain SYNC function: construction connects to static servers and
    ``reconcile_sync`` performs bounded sync waits, so every caller
    (all async) MUST invoke via ``asyncio.to_thread``.

    Returns a reconcile-shaped dict (``added``/``removed``/``updated``,
    or ``skipped``) so the operator reload view reports the console
    alongside the nodes.
    """
    with _CONSOLE_MCP_ENSURE_LOCK:
        storage = getattr(app.state, "auth_storage", None)
        if storage is None:
            return {"skipped": "storage not initialized"}
        mgr = getattr(app.state, "mcp_client", None)
        if mgr is None:
            from turnstone.core.mcp_client import create_mcp_client

            cs = getattr(app.state, "config_store", None)
            cfg_path = cs.get("mcp.config_path") if cs is not None else None
            mgr = create_mcp_client(cfg_path or None, storage=storage)
            if mgr is None:
                return {"skipped": "no MCP servers configured"}
            app.state.mcp_client = mgr
            mgr.set_storage(storage)
            mgr.set_app_state(app.state)
        result = mgr.reconcile_sync(storage)
        return result


async def _notify_nodes_mcp_reload(request: Request) -> dict[str, Any]:
    """Tell all nodes to re-read the mcp_servers DB table and reconcile.

    Drain-style: awaited inline only by the operator-triggered ``POST /reload``,
    which reports the per-node results and must fail loudly if the fan-out infra
    is absent. Admin *writes* (create/update/delete/registry-install) never await
    this — they schedule it best-effort via ``_schedule_mcp_reload`` so a write's
    response isn't blocked on (nor failed by) cluster reachability.
    """
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _notify(node: dict[str, Any]) -> tuple[str, Any]:
        node_id = node.get("node_id", "")
        url = node.get("server_url", "")
        if not url:
            return node_id, None
        async with sem:
            try:
                resp = await client.post(
                    f"{url.rstrip('/')}/v1/api/_internal/mcp-reload",
                    headers=headers,
                    timeout=30,
                )
                # A non-2xx reply is a failed reload, not a reached node (httpx2
                # does not raise on status); surface it as an error so _run warns.
                resp.raise_for_status()
                return node_id, resp.json()
            except Exception as exc:
                log.debug("Failed to notify node %s for MCP reload", node_id, exc_info=True)
                return node_id, {"error": str(exc)}

    async def _console() -> tuple[str, Any]:
        # The console hosts its own MCP manager for coordinator sessions
        # (#725) — ensure/reconcile it in the SAME gather as the node
        # fan-out so EVERY producer (post-write background hooks and the
        # operator POST /reload alike) covers it, and so the console's
        # (up to ~30s) construct/connect work OVERLAPS the node HTTP
        # window instead of stacking after it on the operator-inline
        # reload path.  Keyed under the collector's console pseudo-node
        # id: get_nodes hides that id from fan-out enumeration, so the
        # key can neither collide with a real node nor self-HTTP.
        # Deliberately OUTSIDE ``sem`` — that semaphore paces node POSTs,
        # and a ~30s worker-thread hold would starve a slot.  Exceptions
        # are caught HERE (the gather runs return_exceptions=False): a
        # console failure must not abandon collected node results.  Class
        # constant for the key, like the sibling arms: stub collectors
        # may not carry the instance attr.
        console_id = ClusterCollector.CONSOLE_PSEUDO_NODE_ID
        try:
            return (
                console_id,
                await asyncio.to_thread(_ensure_console_mcp_client, request.app),
            )
        except Exception as exc:
            log.warning("console MCP self-reconcile failed", exc_info=True)
            return console_id, {"error": str(exc)}

    results = await asyncio.gather(*[_notify(n) for n in nodes], _console())
    return {nid: data for nid, data in results if data is not None}


def _schedule_mcp_reload(request: Request) -> BackgroundTask:
    """Best-effort node-reload fan-out to run AFTER an admin MCP write's 200.

    Returned as a ``BackgroundTask`` — the "trigger, not drain" contract also
    used by ``_cascade_cancel_to_children``: the admin write's response is never
    blocked on the per-node fan-out (each node POST can hit a 30s timeout under
    the fan-out semaphore), so a fan-out failure can't fail a write that already
    committed.

    There is no periodic node→DB reconcile — a node that misses this reload
    keeps serving a stale MCP catalog until the next ``POST /reload`` (or a node
    restart). So ``_run`` does NOT swallow failures: any unreached node (or a
    systemic fan-out fault) is logged at WARNING (visible at the default INFO
    level), and the per-node status view surfaces the divergence. Only
    ``POST /reload`` awaits the fan-out inline, where draining and reporting
    per-node results to the operator is the point.
    """

    async def _run() -> None:
        try:
            results = await _notify_nodes_mcp_reload(request)
        except Exception:
            log.warning(
                "auto mcp-reload fan-out failed after admin write; nodes may serve a "
                "stale MCP catalog until the next POST /reload",
                exc_info=True,
            )
            return
        # The console's ensure entry rides the same results dict but is
        # NOT a node: its failures are already logged with console
        # wording at their production sites, and counting it here would
        # both warn with node-remediation prose for a console-local
        # failure and inflate the denominator (a node-less install with
        # a console error would log "1 of 1 node(s)").  Class constant,
        # not request.app.state.collector: the accounting must not
        # depend on runtime state the (possibly patched) fan-out never
        # touched.
        console_id = ClusterCollector.CONSOLE_PSEUDO_NODE_ID
        node_results = {nid: data for nid, data in results.items() if nid != console_id}
        unreached = sorted(
            nid for nid, data in node_results.items() if isinstance(data, dict) and "error" in data
        )
        if unreached:
            log.warning(
                "auto mcp-reload did not reach %d of %d node(s) after admin write "
                "(stale MCP catalog until next reload): %s",
                len(unreached),
                len(node_results),
                ", ".join(unreached),
            )

    return BackgroundTask(_run)


def _console_mcp_action_outcome(mgr: Any, action: str, name: str) -> dict[str, Any]:
    """Run one per-server MCP action against the console's own manager.

    COPY of the node endpoints' outcome classification
    (``internal_mcp_refresh_one`` / ``internal_mcp_reconnect_one`` in
    turnstone/server.py) minus the HTTP mapping — deliberately a copy,
    not an extraction, so the node endpoint bodies stay untouched; the
    equivalence is pinned by TestConsoleActionOutcomeParity in
    tests/test_mcp_admin_api.py, which drives both sides with identical
    managers and fails if either drifts.  See the node endpoints for the
    full rationale comments (authoritative-outcome re-check;
    error-beats-skip).

    Sync + blocking (``refresh_sync``/``reconnect_sync`` park on manager
    locks up to their caller timeouts) — call via ``asyncio.to_thread``.
    """
    from turnstone.core.mcp_utils import public_server_status

    if action == "refresh":
        try:
            mgr.refresh_sync(server_name=name)
        except Exception as exc:
            log.warning("console MCP refresh failed for %s: %s", name, exc)
            return {"status": "error", "error": "refresh failed"}
        status = public_server_status(mgr, name)
        if status.get("error"):
            log.warning("console MCP refresh reported error for %s: %s", name, status["error"])
            return {"status": "error", "error": "refresh failed", "server": status}
        if mgr.last_refresh_outcome(name) == "skipped":
            return {"status": "skipped", "server": status}
        return {"status": "ok", "server": status}

    try:
        result = mgr.reconnect_sync(name)
    except Exception as exc:
        log.warning("console MCP reconnect failed for %s: %s", name, exc)
        return {"status": "error", "error": "reconnect failed"}
    if result.get("error"):
        log.warning(
            "console MCP reconnect reported error for %s: %s",
            name,
            result.get("error", ""),
        )
        return {
            "status": "error",
            "error": "reconnect failed",
            "server": public_server_status(mgr, name),
        }
    return {"status": "ok", "server": public_server_status(mgr, name)}


async def _notify_nodes_mcp_action(request: Request, action: str, name: str) -> dict[str, Any]:
    """Tell all nodes — and the console's own manager — to perform a per-server MCP action.

    Console arm (#725): the console's manager serves coordinator
    dispatch, so the operator's per-server recovery actions must reach
    it like any node's — otherwise reconnecting a wedged server heals
    every node while the surface coordinators actually dispatch through
    stays wedged until a console restart.  The arm runs the pinned copy
    of the node outcome classification (see
    ``_console_mcp_action_outcome``), keyed under the collector's
    console pseudo-node id, gated on manager PRESENCE (nothing here
    reads settings — a live manager must stay operable).  Names the
    console's catalog never carried (e.g. servers from a node's own
    config file) report skipped, not error.

    *action* is the suffix of the internal endpoint — currently
    ``"refresh"`` or ``"reconnect"``.  Each node is hit at
    ``/v1/api/_internal/mcp-{action}/{name}``.
    """
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))
    safe_name = urllib.parse.quote(name, safe="")

    async def _notify(node: dict[str, Any]) -> tuple[str, Any]:
        node_id = node.get("node_id", "")
        url = node.get("server_url", "")
        if not url:
            return node_id, None
        async with sem:
            try:
                resp = await client.post(
                    f"{url.rstrip('/')}/v1/api/_internal/mcp-{action}/{safe_name}",
                    headers=headers,
                    timeout=30,
                )
                # A non-2xx reply is a failed action, not a reached node (httpx2
                # does not raise on status); surface it as an error to the operator.
                resp.raise_for_status()
                return node_id, resp.json()
            except Exception as exc:
                log.debug(
                    "Failed to notify node %s for MCP %s of %s",
                    node_id,
                    action,
                    name,
                    exc_info=True,
                )
                return node_id, {"error": str(exc)}

    def _console_action() -> dict[str, Any]:
        # Sync body for the worker thread.
        mgr = getattr(request.app.state, "mcp_client", None)
        if mgr is None:
            return {"skipped": "console MCP manager not running"}
        # Membership via the public status API (covers static AND
        # pool-backed names): a name only nodes know must skip, not
        # error through reconnect_sync's "unknown server" arm.
        if name not in mgr.get_all_server_status(None, aggregate=True):
            return {"skipped": "not in console catalog"}
        return _console_mcp_action_outcome(mgr, action, name)

    async def _console() -> tuple[str, Any]:
        # Gather sibling OUTSIDE ``sem`` (that semaphore paces node
        # POSTs; a long worker-thread hold would starve a slot),
        # self-caught so a console failure never abandons collected node
        # results — mirroring the reload fan-out's console arm.  Class
        # constant for the key: stub collectors may not carry the attr.
        console_id = ClusterCollector.CONSOLE_PSEUDO_NODE_ID
        try:
            return console_id, await asyncio.to_thread(_console_action)
        except Exception as exc:
            log.warning("console MCP %s of %s failed", action, name, exc_info=True)
            return console_id, {"error": str(exc)}

    results = await asyncio.gather(*[_notify(n) for n in nodes], _console())
    return {nid: data for nid, data in results if data is not None}


async def _notify_nodes_mcp_refresh_one(request: Request, name: str) -> dict[str, Any]:
    """Tell all nodes to refresh a single MCP server's catalog."""
    return await _notify_nodes_mcp_action(request, "refresh", name)


async def _notify_nodes_mcp_reconnect_one(request: Request, name: str) -> dict[str, Any]:
    """Tell all nodes to force-reconnect a single MCP server."""
    return await _notify_nodes_mcp_action(request, "reconnect", name)


# Headroom over the longest a connection test blocks (``probe_http_server_max_s``), so a test
# that ends in time reports its own outcome rather than this wait's.
_MCP_TEST_WAIT_HEADROOM_S = 15.0
# Connection tests running at once. Each runs on a thread of its own, never one the console's other
# work shares; a test past its wait keeps its slot until it ends.
_MCP_TEST_SLOTS = threading.BoundedSemaphore(2)


def _mcp_test_input_error(url: str, headers: Any) -> str | None:
    """Why a connection test cannot run with *url* and *headers*, or None when it can."""
    url_error = _mcp_url_error(url)
    if url_error:
        return url_error
    if not isinstance(headers, dict):
        return "headers must be an object"
    return _mcp_headers_error(headers)


async def admin_test_mcp_server(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/test — test a server's connection without saving it.

    Connects once from the console, with the form's unsaved values, the way a save's connect
    would, and reports the server's tool names and its resource and prompt counts, or why the
    connect failed. Nothing is stored and no catalog is published; the test itself is audited.
    Streamable HTTP servers with auth ``none`` or ``static`` only. The name, URL, headers and
    ``tls_skip_verify`` get the checks a save gives them (:func:`_mcp_name_error`,
    :func:`_mcp_url_error`, :func:`_mcp_headers_error`, :func:`_tls_skip_verify_for_write`), which
    judge their form alone. A header holding a ``secret://`` reference also gets a save's
    reference checks (:func:`_check_mcp_secret_fields`), and the test sends the value it names.
    There is no address screening: the admin.mcp gate is the control here, as it is on the save
    that makes the console and every node connect to the URL.
    """
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.mcp_client import (
        ConnectFailure,
        ConnectionProbe,
        probe_http_server,
        probe_http_server_max_s,
    )
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err
    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    transport = str(body.get("transport", "streamable-http")).strip()
    if transport != "streamable-http":
        return JSONResponse(
            {"error": "Only streamable-http servers can be tested"}, status_code=400
        )
    auth_type, err_resp = _parse_auth_type(body)
    if err_resp is not None:
        return err_resp
    if auth_type not in (None, "none", "static"):
        return JSONResponse(
            {"error": "Servers with auth_type 'oauth_user' or 'oauth_obo' cannot be tested"},
            status_code=400,
        )
    url = str(body.get("url", "")).strip()
    headers = body.get("headers") or {}
    name = str(body.get("name", "")).strip()[:64]
    tls_skip_verify, tls_error = _tls_skip_verify_for_write(
        body, False, transport=transport, auth_type=auth_type
    )
    input_error = (
        _mcp_test_input_error(url, headers)
        or (_mcp_name_error(name) if name else None)
        or tls_error
    )
    if input_error:
        return JSONResponse({"error": input_error}, status_code=400)
    # The test answers in time for the SDKs' read timeout; resolving references counts against it.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + probe_http_server_max_s() + _MCP_TEST_WAIT_HEADROOM_S
    # The edit form loads a header's secret:// reference as stored. The test sends the value it
    # names to the form's URL, so the reference gets a save's checks, the gate included, and the
    # test connects with the value, read from the cache the check has just filled.
    err = await _check_mcp_secret_fields(request, headers, {})
    if err is not None:
        return err
    header_references = _header_references(headers)
    headers = dict(headers)
    for key, reference in header_references.items():
        headers[key], err = await _resolve_mcp_header_reference(reference)
        if err is not None:
            return err
    if header_references and loop.time() >= deadline:
        # No time is left to wait for a connect, so none is started.
        return JSONResponse(
            {"error": "The secret store took too long to answer; the connection was not tested"},
            status_code=503,
        )

    if not _MCP_TEST_SLOTS.acquire(blocking=False):
        return JSONResponse(
            {"error": "Other connection tests are still running; try again shortly"},
            status_code=429,
        )
    finished: asyncio.Future[ConnectionProbe] = loop.create_future()
    context = contextvars.copy_context()  # the request's log fields, as asyncio.to_thread copies

    def _deliver(outcome: ConnectionProbe | BaseException) -> None:
        if finished.done():  # the wait ran out first
            return
        if isinstance(outcome, BaseException):
            finished.set_exception(outcome)
        else:
            finished.set_result(outcome)

    def _test() -> None:
        outcome: ConnectionProbe | BaseException
        try:
            outcome = context.run(
                probe_http_server, url, headers, name=name, tls_skip_verify=tls_skip_verify
            )
        except BaseException as exc:
            outcome = exc
        finally:
            _MCP_TEST_SLOTS.release()
        with contextlib.suppress(RuntimeError):  # the console's loop closed meanwhile
            loop.call_soon_threadsafe(_deliver, outcome)

    try:
        threading.Thread(target=_test, name="mcp-connection-test", daemon=True).start()
    except BaseException:
        _MCP_TEST_SLOTS.release()
        raise
    try:
        async with asyncio.timeout_at(deadline):
            probe = await finished
    except TimeoutError:
        message = "The connection test did not finish in time"
        probe = ConnectionProbe(failure=ConnectFailure("timeout", message))
    failure = probe.failure
    # The test sent a request on the admin's behalf: audit where and how it ended, never the
    # headers or the full URL. The URL passed its check above, so it parses.
    audit_detail: dict[str, Any] = {
        **(_audit_url_target(url) or {}),
        "outcome": failure.kind if failure else "ok",
    }
    if tls_skip_verify:
        # First, as on an update: the Audit tab shows only a detail's first three keys.
        audit_detail = {"tls_skip_verify": True, **audit_detail}
    if failure is not None and failure.status is not None:
        audit_detail["status"] = failure.status
    if header_references:
        audit_detail["header_references"] = header_references
    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "mcp_server.test", "mcp_server", name, audit_detail, ip)
    return JSONResponse(
        {
            "ok": failure is None,
            "tools": probe.tools,
            "skipped_tools": [asdict(tool) for tool in probe.skipped_tools],
            "resources": probe.resources,
            "prompts": probe.prompts,
            "error": failure.message if failure else None,
            "kind": failure.kind if failure else None,
            "status": failure.status if failure else None,
        }
    )


async def admin_mcp_reload(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/reload — tell nodes to re-read DB."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    results = await _notify_nodes_mcp_reload(request)
    return JSONResponse({"status": "ok", "results": results})


async def _admin_mcp_action(request: Request, action: str) -> JSONResponse:
    """Shared body for the per-server MCP admin actions.

    *action* is the verb suffix — ``"refresh"`` or ``"reconnect"``.
    Auth, name validation, audit, and per-node fan-out are identical
    across the two; only the audit action string and the notify call
    vary, both keyed on *action*.
    """
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    name = request.path_params["name"]
    if "__" in name:
        return JSONResponse({"error": "invalid server name"}, status_code=400)

    existing = storage.get_mcp_server_by_name(name)
    target_id = existing.get("server_id", name) if existing else name

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        f"mcp_server.{action}",
        "mcp_server",
        target_id,
        {"name": name},
        ip,
    )

    results = await _notify_nodes_mcp_action(request, action, name)
    return JSONResponse({"status": "ok", "results": results})


async def admin_mcp_refresh_one(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/{name}/refresh — refresh one server's catalog."""
    return await _admin_mcp_action(request, "refresh")


async def admin_mcp_reconnect_one(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/{name}/reconnect — force-reconnect one server."""
    return await _admin_mcp_action(request, "reconnect")


async def admin_mcp_bulk_revoke(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/{name}/bulk-revoke — clear every user's token (Phase 9).

    Admin-side counterpart to the per-user
    ``DELETE /v1/api/mcp/oauth/connections/{server_name}`` revoke that
    shipped in Phase 8.  Used to drop orphaned tokens after an
    ``auth_type`` transition (oauth_user → static) or after rotating
    the configured OAuth client.

    Authoritative local delete via
    :meth:`StorageBackend.delete_mcp_oauth_rows_by_server_name` —
    purges both ``oauth_tokens`` and ``mcp_oauth_pending`` rows for
    the named server.  Upstream RFC 7009 revoke is intentionally NOT
    attempted in bulk (would require per-row decrypt + N upstream HTTP
    calls); operators who need upstream cleanup should use the per-
    user revoke endpoint or let tokens expire naturally.  The audit
    detail records ``upstream_revoke_outcome="bulk_admin_no_upstream"``
    so the deferral is visible.

    Pool eviction is NOT performed by this handler.  Per-user revoke
    has a per-(user, server) eviction primitive
    (``MCPClientManager.evict_user_session``); bulk-revoke would need a
    per-server iteration over consented users that no current primitive
    supports.  Stale in-flight sessions surface as a per-user 401 on
    the next dispatch, which refreshes through the now-empty token row
    and emits ``mcp_consent_required`` — the documented v1 fallback.
    See :func:`turnstone.core.mcp_client._dispatch_pool` retry path.
    """
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    name = request.path_params.get("name", "").strip()
    if not name or "__" in name:
        return JSONResponse({"error": "invalid server name"}, status_code=400)

    existing = storage.get_mcp_server_by_name(name)
    if existing is None:
        return JSONResponse({"error": "No such server"}, status_code=404)
    # Both pool-backed types populate oauth_tokens, but the semantics differ
    # and must be honest (issue #551): for oauth_user, deleting the rows is a
    # durable REVOCATION — users lose access until they re-consent. For
    # oauth_obo, the per-server rows are a mint CACHE; the shared per-user
    # credential survives (it is issuer-scoped, not per-server, and IdP-governed),
    # so the next dispatch simply re-mints. Bulk-revoke on an obo server is
    # therefore a cache FLUSH (force re-mint, e.g. after narrowing the audience),
    # NOT a consent revocation — surfaced via a distinct audit event + response
    # ``effect`` so an operator is never told access was cut when it re-mints.
    is_obo = existing.get("auth_type") == "oauth_obo"
    if not is_user_scoped_auth(existing.get("auth_type")):
        return JSONResponse(
            {"error": "bulk-revoke is only valid for oauth_user or oauth_obo servers"},
            status_code=400,
        )

    target_id = existing.get("server_id", name)
    consented_before = 0
    try:
        consented_before = storage.count_mcp_consented_users_by_server(name)
    except Exception:
        log.debug("admin.mcp_bulk_revoke_pre_count_failed server=%s", name, exc_info=True)

    deleted = storage.delete_mcp_oauth_rows_by_server_name(name)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "mcp_server.oauth.obo_cache_flushed" if is_obo else "mcp_server.oauth.bulk_revoked",
        "mcp_server",
        target_id,
        {
            "name": name,
            "rows_deleted": deleted,
            "consented_users_before": consented_before,
            "upstream_revoke_outcome": "bulk_admin_no_upstream",
            "effect": "cache_flush_remints" if is_obo else "revoked_until_reconsent",
        },
        ip,
    )

    return JSONResponse(
        {
            "status": "ok",
            "rows_deleted": deleted,
            "consented_users_before": consented_before,
            # Honest semantics: obo re-mints on next use (revoke at the IdP or
            # unlink the identity to cut a user off); oauth_user needs re-consent.
            "effect": "cache_flush_remints" if is_obo else "revoked_until_reconsent",
        }
    )


async def admin_import_mcp_config(request: Request) -> JSONResponse:
    """POST /v1/api/admin/mcp-servers/import — import from pasted JSON config."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.mcp")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    data = body.get("config")
    if not isinstance(data, dict):
        return JSONResponse(
            {"error": "config is required (JSON object with mcpServers key)"}, status_code=400
        )

    servers = data.get("mcpServers", {})
    if not isinstance(servers, dict) or not servers:
        return JSONResponse(
            {"error": "No mcpServers found in config"},
            status_code=400,
        )

    imported: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    unverified: list[str] = []  # imported with certificate verification off
    origins: dict[str, str | None] = {}  # each imported streamable-http server's scheme://host:port
    header_references: dict[str, dict[str, str]] = {}
    audit_uid, ip = _audit_context(request)
    current_count = len(storage.list_mcp_servers())
    max_servers = _get_mcp_max_servers(request)

    # Introducing a header reference takes admin.mcp without the service-token
    # bypass, as on every other MCP write (see ``_check_mcp_secret_fields``).
    if any(
        _header_references(cfg.get("headers")) for cfg in servers.values() if isinstance(cfg, dict)
    ):
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err

    for srv_name, cfg in servers.items():
        srv_name = str(srv_name).strip()[:64]
        if not srv_name or _mcp_name_error(srv_name):
            errors.append(f"{srv_name}: invalid server name")
            continue
        if not isinstance(cfg, dict):
            errors.append(f"{srv_name}: entry must be an object")
            continue
        if storage.get_mcp_server_by_name(srv_name):
            skipped.append(srv_name)
            continue
        if current_count >= max_servers:
            errors.append(f"{srv_name}: max servers reached")
            break

        transport = "stdio"
        if "url" in cfg or cfg.get("type") in ("http", "streamable-http"):
            transport = "streamable-http"

        # Coerce fields to expected types
        raw_args = cfg.get("args", [])
        raw_headers = cfg.get("headers", {})
        raw_env = cfg.get("env", {})
        if not isinstance(raw_args, list):
            errors.append(f"{srv_name}: args must be a list")
            continue
        if not isinstance(raw_headers, dict):
            errors.append(f"{srv_name}: headers must be an object")
            continue
        if not isinstance(raw_env, dict):
            errors.append(f"{srv_name}: env must be an object")
            continue
        url = str(cfg.get("url", "")).strip()
        tls_skip_verify, tls_error = _tls_skip_verify_for_write(
            cfg, False, transport=transport, auth_type="static"
        )
        if tls_error:
            errors.append(f"{srv_name}: {tls_error}")
            continue
        if transport == "streamable-http":
            input_error = _mcp_url_error(url) or _mcp_headers_error(raw_headers)
            if input_error:
                errors.append(f"{srv_name}: {input_error}")
                continue
        secret_problem = await _mcp_secret_fields_problem(raw_headers, raw_env)
        if secret_problem is not None:
            errors.append(f"{srv_name}: {secret_problem[0]}")
            continue
        if refs := _header_references(raw_headers):
            header_references[srv_name] = refs

        server_id = uuid.uuid4().hex
        try:
            created = storage.create_mcp_server(
                server_id=server_id,
                name=srv_name,
                transport=transport,
                command=str(cfg.get("command", "")),
                args=json.dumps(raw_args),
                url=url,
                headers=json.dumps(raw_headers),
                env=json.dumps(raw_env),
                auto_approve=False,
                enabled=True,
                tls_skip_verify=tls_skip_verify,
                created_by=audit_uid,
            )
        except storage_errors():
            log.warning("admin.mcp.import_failed name=%s", srv_name, exc_info=True)
            errors.append(f"{srv_name}: could not be saved; nothing was changed")
            continue
        except Exception as exc:
            errors.append(f"{srv_name}: {exc}")
            continue
        if not created:  # another request took the name since the check above
            skipped.append(srv_name)
            continue
        imported.append(srv_name)
        if transport == "streamable-http":
            origins[srv_name] = _audit_url_origin(url)
        if tls_skip_verify:
            unverified.append(srv_name)
        current_count += 1

    if imported:
        import_detail: dict[str, Any] = {"imported": imported, "skipped": skipped}
        if unverified:
            import_detail["tls_skip_verify"] = unverified
        if imported_refs := {n: r for n, r in header_references.items() if n in imported}:
            import_detail["header_references"] = imported_refs
        if origins:
            # Where each server points, never a URL's path or query, which can carry a credential.
            # Last, as on a create.
            import_detail["origins"] = origins
        record_audit(
            storage,
            audit_uid,
            "mcp_server.import",
            "mcp_server",
            "",
            import_detail,
            ip,
        )

    # Conditional like the audit record above: import is the one write
    # whose 200 can mean zero row changes (every name already present) —
    # fan out only when rows actually changed, matching the CRUD
    # siblings' newly-written-row semantics.
    return JSONResponse(
        {"imported": imported, "skipped": skipped, "errors": errors},
        background=_schedule_mcp_reload(request) if imported else None,
    )


# ---------------------------------------------------------------------------
# Admin: Model Definitions
# ---------------------------------------------------------------------------

_MODEL_ALIAS_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_MODEL_PROVIDERS = frozenset(
    {"openai", "anthropic", "openai-compatible", "anthropic-compatible", "google", "xai"}
)
_REASONING_EFFORT_CHOICES = frozenset(
    {"", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
# Keep in sync with turnstone.core.providers._VALID_API_SURFACES.
_API_SURFACE_CHOICES = frozenset({"chat", "responses"})


def _model_auth_audience_allowlist(request: Request) -> frozenset[str]:
    """Exact operator-approved resource audiences for dynamic model auth."""
    config_store = getattr(request.app.state, "config_store", None)
    raw = config_store.get("model.auth_audience_allowlist") if config_store is not None else ""
    return frozenset(item.strip() for item in re.split(r"[,\n]", str(raw or "")) if item.strip())


def _oidc_configured_for_model_auth(request: Request) -> bool:
    """Whether ``[oidc]`` is configured, counting the healing state as yes.

    Mirrors the MCP ``oauth_obo`` validator's disjunction: a host that booted
    during a transient IdP outage is ``discovery_retryable`` and heals on the
    next token validation, so it must not be refused config work meanwhile.
    """
    oidc_config = oauth_context(request.app.state).oidc_config
    return bool(
        getattr(oidc_config, "enabled", False) or getattr(oidc_config, "discovery_retryable", False)
    )


# Provably auth-NEUTRAL model-definition columns. The update gate below is
# built by EXCLUSION — fail-safe defaults + complete mediation: any OTHER
# column whose VALUE changes on a row that is or becomes dynamic is an
# auth-relevant change requiring admin.mcp plus row validation, so a new
# column fails CLOSED until classified here (pinned by
# test_model_definition_schema_auth_classification). Every entry claims
# "changing this column can neither redirect where a minted credential is
# sent nor re-arm minting that a disable or revocation stopped": the four
# sampling/shaping knobs hit the same endpoint with the same credential,
# the admission knob only limits callers of that alias, and the two reasoning
# toggles only select what history surfaces.
MODEL_AUTH_NEUTRAL_FIELDS = frozenset(
    {
        "context_window",
        "max_concurrency",
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "surface_persisted_reasoning",
        "replay_reasoning_to_model",
    }
)


def _parse_model_max_concurrency(raw: Any) -> tuple[int, JSONResponse | None]:
    """Parse the strict model-definition concurrency scalar.

    JSON booleans are integer subclasses in Python, so exact type equality is
    load-bearing.  Strings and integral floats are also refused rather than
    silently normalized into a materially different admission policy.
    """
    if type(raw) is not int or raw < 0 or raw > MAX_MODEL_CONCURRENCY:
        return 0, JSONResponse(
            {
                "error": (
                    f"max_concurrency must be an integer between 0 and {MAX_MODEL_CONCURRENCY}"
                )
            },
            status_code=400,
        )
    return raw, None


# The two cross-field refusal messages, shared verbatim by the create and
# update twins (their guard CONDITIONS differ — raw body vs post-merge pair —
# but the text must not drift). Mode lists come from the frozenset so a
# fourth dynamic mode cannot make either message lie.
_AUDIENCE_REQUIRED_ERROR = (
    "obo_audience is required when auth_mode is dynamic "
    f"({'/'.join(sorted(DYNAMIC_MODEL_AUTH_MODES))})"
)
_AUDIENCE_FORBIDS_STATIC_ERROR = (
    "obo_audience requires a dynamic auth_mode "
    f"({'/'.join(sorted(DYNAMIC_MODEL_AUTH_MODES))}); "
    "omit it when auth_mode is 'static'"
)
# The scopes staging guard's refusal, shared by both twins like its audience
# siblings above. Mode list derived, same rationale.
_SCOPES_REQUIRE_EXCHANGE_MODE_ERROR = (
    "obo_scopes is only used by auth_mode "
    f"({'/'.join(sorted(SCOPES_MODEL_AUTH_MODES))}); "
    "omit it for other modes"
)
# Over-length scopes are refused, not truncated: a silently shortened scope
# list changes what the exchange leg requests. Shared by both twins.
_SCOPES_TOO_LONG_ERROR = f"obo_scopes exceeds {MODEL_AUTH_TEXT_MAX_LEN} characters"


def _canonical_capabilities(raw: Any) -> str | None:
    """Canonical form of a ``capabilities`` blob.

    Return ``None`` when parsing or canonicalization fails.

    Canonicalized through ``canonical_caps_value`` — the ONE normalization
    this column's two comparators share, so this guard and the calibrate
    confinement guard cannot disagree on an edge. Equality on the result
    ignores exactly the serialization noise the shelf introduces (key order,
    whitespace, integral-float spelling) while preserving every value-level
    difference, including bool-vs-int.
    """
    try:
        parsed = json.loads(str(raw or "") or "{}")
        return canonical_caps_value(parsed)
    except (ValueError, RecursionError):
        return None


def _capabilities_value_changed(stored: Any, submitted: Any) -> bool:
    """Whether a submitted ``capabilities`` blob VALUE-differs from the row's.

    Canonicalized compare, so serialization noise on a full-form shelf save
    does not gate while value-level changes still do; pinned by
    test_reserialized_capabilities_do_not_defeat_pure_disable and
    test_capabilities_value_change_still_gates_dynamic_row.

    A stored blob that cannot be parsed or canonicalized compares as CHANGED (fail closed).
    The ONE exception is the update twin's pure-disable derivation, which treats it as
    not-blocking (see :func:`_derive_auth_gate`).
    """
    stored_canonical = _canonical_capabilities(stored)
    return stored_canonical is None or stored_canonical != _canonical_capabilities(submitted)


@dataclass(frozen=True)
class ModelAuthGateDecision:
    """The update twin's auth-gate facts, derived purely from (row, updates).

    Produced only by :func:`_derive_auth_gate`; the handler maps fields to
    responses and never re-derives. Exclusivity invariants, each directly
    unit-pinned:

    - ``pure_disable`` implies ``not pair_changed`` and
      ``not auth_config_changed`` — the carve-out never coexists with a
      gated change.
    - ``pure_disable`` implies ``not audience_required_violation`` — the
      audience-required refusal yields to de-escalation.
    - ``enabled_armed`` implies ``not pure_disable`` — arming and
      disarming are directional opposites.
    - ``posture_event`` is exactly ``pair_changed or enabled_armed``.

    ``scopes_value_changed`` is the gate's scopes comparator — exposed
    because it is also a mint-cache purge trigger (a scope change re-shapes
    the bearer the alias's rows hold), and the handler must fire the purge
    on exactly the comparison the gate made, never a re-derivation that
    could drift.
    """

    eff_auth_mode: str
    eff_audience: str
    audience_required_violation: bool
    static_new_audience_violation: bool
    scopes_staging_violation: bool
    scopes_value_changed: bool
    pair_changed: bool
    dynamic_involved: bool
    enabled_armed: bool
    pure_disable: bool
    auth_config_changed: bool
    posture_event: bool


def _derive_auth_gate(existing: dict[str, Any], updates: dict[str, Any]) -> ModelAuthGateDecision:
    """Derive every auth-gate fact the update twin consumes, purely.

    ``existing`` is the stored row, ``updates`` the validated + normalized
    presence-keyed column ladder the handler built from the body. No
    request, no I/O, so the gate semantics are testable without endpoint
    scaffolding.

    The effective pair merges updates over the row, with both existing-side
    values normalized the same way a submission is — auth_mode ""-residue
    reads as static, and the stored audience passes through
    ``_clean_oauth_text`` — or every full-form save on such a row reads as
    a pair change. Two-arg ``.get`` on the updates side, not ``or``: a
    deliberate ""-clear of obo_audience must still win over the stored
    value.

    Default-deny (fail-safe defaults): enumerate the provably NEUTRAL
    columns and treat every other VALUE change as auth-relevant whenever
    the row is or becomes dynamic. Value-diff, not key-presence — the admin
    UI always submits the full form (pinned:
    test_unchanged_dynamic_auth_fields_do_not_require_admin_mcp).
    ``enabled`` compares bool-normalized, ``capabilities`` compares
    canonical forms, and the pair is EXCLUDED from the value-diff loop
    because ``pair_changed`` is its dedicated normalization-correct
    comparator; the remaining gated columns are TEXT and compare
    None-as-"".

    PURE DISABLE: the only non-neutral change is ``enabled`` true→false.
    De-escalation is the one monotone exception to default-deny — a
    de-listed audience must never block its own disarm, so admin.models
    suffices and the validator is skipped entirely. Re-enabling re-arms
    minting and stays gated + posture-validated (``enabled_armed`` feeds
    ``posture_event``); a disable BUNDLED with any other gated change still
    gates. For THIS derivation only, an unparseable STORED capabilities
    blob does not block the disarm — the row is leaving every registry
    (pinned: test_corrupt_stored_capabilities_does_not_block_pure_disable).
    ``not pair_changed`` is implied but stated, so the predicate cannot
    silently widen.  The audience-required refusal yields to the disarm for
    the same reason: a row already STORED dynamic with an empty audience
    (DB-direct writes) fails the post-merge check on every submission, so
    without the exemption it could never be disabled (pinned:
    test_empty_audience_dynamic_row_disarms_under_admin_models).
    """
    old_auth_mode = str(existing.get("auth_mode") or "static")
    old_audience = (
        _clean_oauth_text(existing.get("obo_audience"), max_length=MODEL_AUTH_TEXT_MAX_LEN) or ""
    )
    eff_auth_mode = str(updates.get("auth_mode", old_auth_mode))
    eff_audience = str(updates.get("obo_audience", old_audience))
    # The staging guard, mirrored on the create twin: a row whose effective
    # mode is static must not store a NEW non-empty audience, or an
    # unvalidated value (the validator returns at static, never reaching the
    # allow-list) is staged for a later flip to inherit. VALUE CHANGE only,
    # so a legacy row carrying stale residue keeps saving.
    static_new_audience_violation = (
        eff_auth_mode == "static"
        and "obo_audience" in updates
        and bool(updates["obo_audience"])
        and str(updates["obo_audience"]) != old_audience
    )
    # The scopes twin of the staging guard: a mode that never reads scopes
    # must not store a NEW value for a later mode flip to inherit. VALUE
    # CHANGE only, so residue re-saves keep working — and a pure disable can
    # never trip this (an unchanged or omitted scopes field is no violation,
    # and a changed one already forecloses the carve-out via the gated-change
    # loop below; pinned:
    # test_pure_disable_with_stored_scopes_stays_carved_out).
    # The stored-side baseline is the UNCAPPED shared sanitize: a DB-direct
    # raw stored value must compare equal to its own collapsed re-save (the
    # update ladder normalizes the incoming side), or every full-form
    # submit — including the disarm — misreads residue as a change. The cap
    # deliberately does NOT apply here: a capped baseline would let the
    # capped SPELLING of over-cap residue compare as "no change", so an
    # admin.models-only caller could rewrite a registry-refused value into
    # a loadable, mintable one under the escalation gate's radar. Over-cap
    # residue can never equal a storable submission, so any write to it is
    # auth-gated; the wedge protection for untouched residue lives in the
    # parser's omit-unchanged arm, not in this compare.
    old_scopes = sanitize_backend_auth_scopes(existing.get("obo_scopes"))
    # THE scopes comparator — the staging guard and the gated-change loop
    # below both consume it, so the two predicates cannot drift on what
    # counts as a value change.
    scopes_value_changed = "obo_scopes" in updates and str(updates["obo_scopes"]) != old_scopes
    scopes_staging_violation = (
        eff_auth_mode not in SCOPES_MODEL_AUTH_MODES
        and scopes_value_changed
        and bool(updates["obo_scopes"])
    )
    # One derivation, two consumers: the outer gate and the validator's
    # posture tier.
    pair_changed = eff_auth_mode != old_auth_mode or eff_audience != old_audience
    dynamic_involved = (
        old_auth_mode in DYNAMIC_MODEL_AUTH_MODES or eff_auth_mode in DYNAMIC_MODEL_AUTH_MODES
    )
    # Named booleans, not a set: the consumers need direction and
    # exclusivity, facts a collapsed any() cannot carry.
    enabled_flip = "enabled" in updates and bool(existing.get("enabled")) != bool(
        updates["enabled"]
    )
    enabled_armed = enabled_flip and bool(updates["enabled"])
    caps_changed = "capabilities" in updates and _capabilities_value_changed(
        existing.get("capabilities"), updates["capabilities"]
    )
    # obo_scopes joins the pair and capabilities in the loop's exclusion
    # list: each excluded column has a dedicated normalization-correct
    # comparator (scopes_value_changed above), and the raw-string loop
    # would misread a DB-direct stored value's collapsed re-save as a
    # change.
    non_caps_gated_changed = (
        any(
            key not in ("enabled", "capabilities", "auth_mode", "obo_audience", "obo_scopes")
            and key not in MODEL_AUTH_NEUTRAL_FIELDS
            and str(existing.get(key) or "") != str(value or "")
            for key, value in updates.items()
        )
        or scopes_value_changed
    )
    other_gated_changed = non_caps_gated_changed or caps_changed
    caps_blocks_disarm = (
        caps_changed and _canonical_capabilities(existing.get("capabilities")) is not None
    )
    pure_disable = (
        enabled_flip
        and not bool(updates["enabled"])
        and not non_caps_gated_changed
        and not caps_blocks_disarm
        and not pair_changed
    )
    # A dynamic effective pair without an audience is unmintable and refused
    # — except for the pure disable, whose de-escalation must never be
    # blocked (the row is leaving the registry; nothing is armed).
    audience_required_violation = (
        eff_auth_mode in DYNAMIC_MODEL_AUTH_MODES and not eff_audience and not pure_disable
    )
    auth_config_changed = pair_changed or (
        dynamic_involved and (other_gated_changed or enabled_flip) and not pure_disable
    )
    return ModelAuthGateDecision(
        eff_auth_mode=eff_auth_mode,
        eff_audience=eff_audience,
        audience_required_violation=audience_required_violation,
        static_new_audience_violation=static_new_audience_violation,
        scopes_staging_violation=scopes_staging_violation,
        scopes_value_changed=scopes_value_changed,
        pair_changed=pair_changed,
        dynamic_involved=dynamic_involved,
        enabled_armed=enabled_armed,
        pure_disable=pure_disable,
        auth_config_changed=auth_config_changed,
        posture_event=pair_changed or enabled_armed,
    )


def _validate_dynamic_model_auth(
    request: Request,
    *,
    auth_mode: str,
    audience: str,
    posture_event: bool = True,
    pair_changed: bool = True,
) -> JSONResponse | None:
    """Validate a dynamic model-auth config at the write choke point.

    A structural sibling of the MCP ``oauth_obo`` validator, in two tiers:

    **Row validity — always runs when the mode is dynamic.** Exactly one
    check: the audience must be operator-approved. Value-based, so a revoked
    audience blocks even a base-URL-only edit (pinned:
    test_delisted_audience_blocks_base_url_edit). One exception, on the
    caller's side: a PURE DISABLE never calls this validator at all, so
    de-escalation is not blocked by an audience that has left the allow-list
    (pinned: test_pure_disable_with_admin_mcp_skips_validator_on_delisted_audience).

    **Deployment posture — runs only on a ``posture_event``**: when this
    request CHOOSES the ``(auth_mode, obo_audience)`` pair rather than
    inheriting it, or RE-ARMS a disabled dynamic row (pinned:
    test_keyless_reenable_of_dynamic_row_returns_503). Checks, in sibling
    order: token store present, OIDC configured, grant profile valid. A
    same-pair edit is never posture-blocked — an existing row must not be
    held hostage to posture that changed after it was saved; the mint warns
    at runtime instead, exactly as the MCP contract documents (pinned:
    test_base_url_edit_allowed_despite_typod_profile).

    The mode/profile PAIRING is narrower still — a pair-CHOOSE rule, gated
    on ``pair_changed``: re-arming an untouched pair keeps the row's
    standing, whatever profile the deployment now runs (its mint refuses at
    runtime with ``grant_profile_mismatch``, fallback-eligible by ruling),
    while any request that picks the pair must pick one this deployment can
    mint.

    Every refusal names its actual cause and echoes what the operator
    configured. A missing token store is 503 (deployment fault,
    remedy-and-retry), matching the MCP sibling; config choices are 400.

    DELIBERATELY a mirror of :func:`_enforce_oauth_obo_requirements`, not an
    extraction from it. One accepted divergence: the sibling additionally
    gates on ``capture_user_credential``, which the model mint never reads
    (pinned: test_entra_obo_allowed_without_user_credential_capture). Any
    rule change here must be weighed against the sibling, and vice versa.
    """
    if auth_mode == "static":
        return None

    # --- Row validity: every write that touches a dynamic config -----------
    # ONLY the allow-list lives here: a revoked audience must never be
    # re-aimable at a new base_url, whichever field the operator edited. The
    # profile checks are deployment config, not row facts, so they sit in the
    # posture tier below — matching the MCP sibling.
    if audience not in _model_auth_audience_allowlist(request):
        return JSONResponse(
            {
                "error": (
                    "obo_audience is not in the operator-configured model.auth_audience_allowlist"
                )
            },
            status_code=400,
        )

    # --- Deployment posture: pair chosen by this request, or re-arming -----
    if not posture_event:
        return None
    # Validate against the same shared grant registry as the MCP validator.
    from turnstone.core.oauth.grants import OBO_GRANT_PROFILES

    # Check ORDER mirrors the MCP sibling: token store first, then
    # OIDC-configured, then profile semantics — so a no-SSO host is told
    # "single sign-on is not set up" rather than being steered at a profile
    # knob whose emptiness is a symptom (pinned by
    # test_no_sso_posture_refusal_names_sso_not_profile).
    if oauth_context(request.app.state).token_store is None:
        # 503, not 400: a missing encryption key is a deployment fault the
        # operator remedies and retries — the MCP sibling's classification
        # for the identical state (_OAUTH_TOKEN_STORE_503_MSG).
        return JSONResponse(
            {
                "error": (
                    f"auth_mode {auth_mode!r} mints and caches encrypted tokens, but "
                    f"{STARTUP_KEY_REQUIRED_HINT}"
                )
            },
            status_code=503,
        )
    if not _oidc_configured_for_model_auth(request):
        return JSONResponse(
            {
                "error": (
                    f"auth_mode {auth_mode!r} requires a configured [oidc] deployment; "
                    "single sign-on is not set up"
                )
            },
            status_code=400,
        )
    profile = _obo_profile(request)
    if profile not in OBO_GRANT_PROFILES:
        # Echo the configured value — the typo is the diagnosis. Mirrors the
        # MCP validator's unknown-profile reject rather than coercing at load.
        return JSONResponse(
            {
                "error": (
                    f"[oidc] obo_grant_profile={profile!r} is not a valid grant profile "
                    f"({', '.join(sorted(OBO_GRANT_PROFILES))}); dynamic model auth "
                    "cannot mint until it is fixed"
                )
            },
            status_code=400,
        )
    if pair_changed:
        # Type-pairing: every dynamic mode names its grant dialect, so
        # "mode matches deployment profile" is one derived rule instead of a
        # per-mode special case. Only a pair CHOICE reaches this, so legacy
        # rows persisted under the pre-pairing overload keep accepting
        # same-pair edits and re-arms (pinned:
        # test_base_url_edit_allowed_on_legacy_entra_obo_rfc8693_row,
        # test_legacy_cross_profile_row_reenables_unchanged).
        required = MODEL_AUTH_MODE_PROFILES.get(auth_mode)
        if required is None:
            # Fail-closed IN code, not by map absence: a dynamic mode nobody
            # paired must be refused here with its remedy named — the
            # registry drift test stays as the belt.
            return JSONResponse(
                {
                    "error": (
                        f"auth_mode {auth_mode!r} has no registered grant-profile "
                        "pairing; add it to MODEL_AUTH_MODE_PROFILES before use"
                    )
                },
                status_code=400,
            )
        elif profile != required:
            if auth_mode in APP_IDENTITY_MODEL_AUTH_MODES:
                remedy = "; RFC 8693 client-credentials is not supported"
            else:
                alternates = "/".join(
                    sorted(
                        mode
                        for mode, mode_profile in MODEL_AUTH_MODE_PROFILES.items()
                        if mode_profile == profile and mode not in APP_IDENTITY_MODEL_AUTH_MODES
                    )
                )
                remedy = (
                    f"; delegated tokens under this profile use auth_mode {alternates!r}"
                    if alternates
                    else ""
                )
            return JSONResponse(
                {
                    "error": (
                        f"auth_mode {auth_mode!r} requires [oidc] obo_grant_profile="
                        f"{required!r} (configured: {profile!r}){remedy}"
                    )
                },
                status_code=400,
            )
    return None


def _validate_api_surface(caps: Any) -> str | None:
    """Return an error message if ``caps["server_compat"]["api_surface"]`` is invalid.

    Strict equality match (no strip/lower normalisation): the persisted value
    is bound directly to the admin ``<select>`` whose options are the canonical
    ``"chat"`` / ``"responses"`` strings, so anything else fails to round-trip
    through edit/save.  The provider factory raises ``ValueError`` at request
    time for an unknown surface; validating here turns that into a 400 at
    write time so an admin can't poison a model alias via direct API calls.
    """
    if not isinstance(caps, dict):
        return None
    sc = caps.get("server_compat")
    if not isinstance(sc, dict):
        return None
    raw = sc.get("api_surface")
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or raw not in _API_SURFACE_CHOICES:
        return f"Invalid server_compat.api_surface: {raw!r}"
    return None


def _validate_anthropic_workspace_id(caps: Any, provider: str) -> str | None:
    """Return an error message if ``caps["server_compat"]["anthropic_workspace_id"]`` is invalid.

    The value becomes an HTTP header on every request the alias makes, so the
    write path refuses anything a header must not carry (control characters,
    whitespace, non-ASCII) instead of trusting the transport to reject it, and
    bounds the length with the registry (:data:`ANTHROPIC_WORKSPACE_ID_MAX_LEN`)
    so the two layers cannot drift into "console stores it, registry refuses to
    load it".  Refused outright on providers that do not speak the Anthropic
    protocol: the console hides the field there, so a stored value could only
    come from a direct API call and would be silently inert.
    """
    from turnstone.core.model_registry import (
        ANTHROPIC_PROTOCOL_PROVIDERS,
        ANTHROPIC_WORKSPACE_ID_MAX_LEN,
        anthropic_workspace_id_error,
    )

    if not isinstance(caps, dict):
        return None
    sc = caps.get("server_compat")
    if not isinstance(sc, dict):
        return None
    raw = sc.get("anthropic_workspace_id")
    if raw is None or raw == "":
        return None
    # Messages lead with the label the operator saw in the editor and keep
    # the JSON path for direct API callers.
    if not isinstance(raw, str):
        return "Workspace ID (server_compat.anthropic_workspace_id) must be a string"
    reason = anthropic_workspace_id_error(raw)
    if reason:
        return (
            f"Workspace ID (server_compat.anthropic_workspace_id) {reason}; use one "
            f"unbroken token of at most {ANTHROPIC_WORKSPACE_ID_MAX_LEN} visible ASCII characters"
        )
    if provider not in ANTHROPIC_PROTOCOL_PROVIDERS:
        return (
            "Workspace ID (server_compat.anthropic_workspace_id) applies only to the "
            f"anthropic and anthropic-compatible providers, not {provider!r}"
        )
    return None


def _stored_workspace_id(row: dict[str, Any], provider: str) -> str:
    """A definition row's Anthropic workspace scope, when *provider* sends it."""
    from turnstone.core.model_registry import ANTHROPIC_PROTOCOL_PROVIDERS

    if provider not in ANTHROPIC_PROTOCOL_PROVIDERS:
        return ""
    try:
        caps = json.loads(row.get("capabilities") or "{}")
    except (ValueError, TypeError, RecursionError):
        return ""
    sc = caps.get("server_compat") if isinstance(caps, dict) else None
    raw = sc.get("anthropic_workspace_id") if isinstance(sc, dict) else None
    return raw if isinstance(raw, str) else ""


# Keep in sync with turnstone.core.providers._google.GOOGLE_DEFAULT_BASE_URL
_PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


def _mask_model_secrets(model: dict[str, Any]) -> dict[str, Any]:
    """Replace a literal api_key with '***' (write-only).

    A ``secret://`` reference is not itself a secret: it is returned verbatim so
    the operator can see which store entry the definition uses.
    """
    from turnstone.core.secret_refs import is_reference

    m = dict(model)
    if m.get("api_key") and not is_reference(m["api_key"]):
        m["api_key"] = "***"
    return m


async def _collect_model_status(
    request: Request,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Query all nodes for model status. Returns {node_id: {alias: info}}."""
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _fetch(node: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]] | None]:
        node_id = node.get("node_id", "")
        url = node.get("server_url", "")
        if not url:
            return node_id, None
        async with sem:
            try:
                resp = await client.get(
                    f"{url.rstrip('/')}/v1/api/_internal/model-status",
                    headers=headers,
                    timeout=10,
                )
                if resp.status_code == 200:
                    return node_id, resp.json().get("models", {})
            except Exception:
                log.debug("Failed to fetch model status from node %s", node_id, exc_info=True)
        return node_id, None

    results = await asyncio.gather(*[_fetch(n) for n in nodes])
    return {nid: models for nid, models in results if models is not None}


def _refresh_coord_registry(app_state: Any, storage: Any, *, from_timer: bool = False) -> None:
    """Serialize one strict DB snapshot load and live-registry install."""
    with _COORD_REGISTRY_REFRESH_LOCK:
        _refresh_coord_registry_locked(app_state, storage, from_timer=from_timer)


def _refresh_coord_registry_locked(
    app_state: Any, storage: Any, *, from_timer: bool = False
) -> None:
    """Rebuild ``app_state.coord_registry`` in place from DB model definitions.

    *from_timer* marks the secret refresh timer's tick: it probes for a
    context window only definitions not already detected from the same
    endpoint, leaves the live registry alone when nothing changed, and a model
    whose key the loader refuses (see ``model_registry._materialize_row_key``)
    keeps the config it is running with (a Sync or a save applies the refusal).

    Caller holds :data:`_COORD_REGISTRY_REFRESH_LOCK` across both the strict
    snapshot load and ``ModelRegistry.reload``.  Keeping the lock outside the
    registry's own client lock is intentional: that lock protects one reload's
    mutation, but cannot order the database snapshots feeding two reloads.

    The console-side coordinator session factory closes over the
    ``coord_registry`` instance built at lifespan startup
    (see this module's lifespan setup and ``console/session_factory.py``).
    Replacing the attribute would orphan the closure — new sessions would
    still resolve through the stale object.  Mutating in place via
    ``ModelRegistry.reload()`` preserves identity, so:

    - new coordinator sessions see the new state at create-time;
    - active coordinator sessions auto-pick up the swap at next ``send()``
      via ``ChatSession._refresh_model_from_registry``: the per-send check
      compares the registry's reload generation as well as ``cfg.model``
      against ``self.model``, so the swap propagates even when an alias
      keeps its backend model id (base-URL or auth redirects included).

    Errors are logged + swallowed.  The DB write that triggered this
    refresh has already succeeded, and the explicit reload button
    remains the user-facing recovery path.  Validation failures leave
    the existing registry intact rather than tearing down a working
    coordinator; a default whose model was deleted is not one of them,
    since the default names its model whether or not it loaded (#1359).

    The swap runs through the chokepoint in ``ModelRegistry.reload``: a
    keyless console must not acquire dynamic aliases through a peer
    console's DB write or a reload click, so that refusal keeps the
    last-good registry and is recorded via
    :func:`_record_coord_key_refusal`.
    """
    from turnstone.core.model_registry import load_model_registry
    from turnstone.core.secret_refs import invalidate_cache as invalidate_secret_cache

    existing = getattr(app_state, "coord_registry", None)
    if existing is None:
        # Lifespan didn't build a coord_registry (no DB model rows at boot)
        # — the entire coord subsystem stayed uninitialized, so a console
        # restart is required after the operator adds the first row.
        return
    try:
        # ``strict=True`` so a transient DB read error surfaces here.
        # Without it, the loader degrades to a config.toml-only registry
        # and ``existing.reload()`` would silently drop every DB-sourced
        # alias.
        # An operator-triggered refresh asks the secret store again, so a value
        # rotated in the store is picked up now, not after the cache TTL.
        invalidate_secret_cache()
        new_registry = load_model_registry(
            storage=storage,
            strict=True,
            # Nothing loading (every row disabled or skipped) keeps the live
            # registry, below, but must still name the aliases recorded in
            # skipped_aliases rather than raise into a warning log.
            allow_empty=True,
            detect_context_windows=True,
            prior=existing.models,
            reprobe_known_windows=not from_timer,
            keep_refused=existing.models if from_timer else None,
        )
    except ValueError as exc:
        # The loader reports a configuration problem as a ValueError: log the
        # actual reason so operators can fix it. Existing registry stays in
        # place either way.
        log.warning("console.coord_registry_refresh_skipped reason=%s", exc)
        return
    except Exception:
        log.warning("console.coord_registry_refresh_load_failed", exc_info=True)
        return
    if not new_registry.models:
        existing.adopt_skips(new_registry)
        log.warning(
            "console.coord_registry_refresh_skipped reason=no model definitions loaded skipped=%s",
            existing.skipped_aliases,
        )
        return
    if from_timer:
        unchanged = (
            new_registry.models == existing.models
            and {a: c.max_concurrency for a, c in new_registry.models.items()}
            == {a: c.max_concurrency for a, c in existing.models.items()}
            and new_registry.default == existing.default
            and new_registry.agent_model == existing.agent_model
            and new_registry.task_model == existing.task_model
            and new_registry.task_effort == existing.task_effort
        )
        if unchanged:
            existing.adopt_skips(new_registry)
            try:
                new_registry.shutdown()
            except Exception:
                log.warning("console.coord_registry_refresh_shutdown_failed", exc_info=True)
            return
    try:
        existing.reload(
            new_registry.models,
            new_registry.default,
            agent_model=new_registry.agent_model,
            app_state=app_state,
            task_model=new_registry.task_model,
            task_effort=new_registry.task_effort,
        )
    except DynamicAuthKeyError as exc:
        # The swap chokepoint refused (dynamic aliases, no key): the live
        # coordinator keeps its last-good registry. The ERROR log is the
        # observable here, but the string is still set so a later subsystem
        # outage names the real blocker instead of a stale cause.
        _record_coord_key_refusal(app_state, str(exc))
    except Exception:
        log.warning("console.coord_registry_refresh_reload_failed", exc_info=True)
    else:
        # A completed swap is the registry passing its own admission check,
        # so any earlier refusal no longer describes it. Same staleness rule
        # as the refusal arm, in the recovery direction (pinned:
        # test_refresh_clears_key_refusal_after_recovery).
        app_state.coord_registry_error = ""
        existing.adopt_skips(new_registry)
        model_client = get_model_token_client(app_state)
        coord_mgr = getattr(app_state, "coord_mgr", None)
        if coord_mgr is not None:
            for ws in coord_mgr.list_all():
                session = getattr(ws, "session", None)
                if session is not None:
                    session.set_model_mint_client(model_client)
    finally:
        # Defensive — load_model_registry doesn't eagerly create clients
        # (ModelRegistry.__init__ leaves _clients/_providers empty; they
        # populate lazily on first resolve), so shutdown() iterates empty
        # dicts in practice.  Kept against the day the loader grows
        # eager-init or a future caller pre-warms the throwaway, and
        # wrapped because shutdown() in finally would otherwise escape
        # after a successful in-place reload — surfacing as 500 with the
        # registry actually mutated and the audit row recording success.
        try:
            new_registry.shutdown()
        except Exception:
            log.warning("console.coord_registry_refresh_shutdown_failed", exc_info=True)


def _maybe_bootstrap_coord_subsystem(app: Any, storage: Any) -> None:
    """Bootstrap the coord subsystem if a freshly-installed console added
    its first model row at runtime.

    On a fresh install with no model rows, the lifespan path catches the
    ``ValueError`` from :func:`load_model_registry` and leaves
    ``coord_mgr`` / ``coord_adapter`` / ``coord_registry`` all ``None``
    (the rest of the console still works — coord endpoints just 503 with
    a remediation message).  Without this helper, the operator would have
    to restart the console after adding their first model definition;
    :func:`_refresh_coord_registry` short-circuits when there's no
    existing registry to mutate in place, so the create / update / reload
    paths alone wouldn't recover.

    Idempotent — fast-paths to a no-op when the subsystem is already
    built.  The strictly-required ``app.state`` attributes
    (``config_store``, ``collector``, ``console_metrics``) are normally
    populated by the same lifespan that may have skipped the coord build;
    if any are missing (e.g. unit-test shim) this is a quiet no-op so a
    CRUD write that already succeeded never 500s on a bootstrap follow-on.
    A failed builder run replaces the boot-time "no model definitions"
    error string with a builder-failure message and tears down any partial
    state so a subsequent retry doesn't leak a daemon thread.
    """
    from turnstone.core.model_registry import load_model_registry

    if getattr(app.state, "coord_mgr", None) is not None:
        return
    config_store = getattr(app.state, "config_store", None)
    collector = getattr(app.state, "collector", None)
    # console_metrics is read directly (no getattr default) inside
    # _bootstrap_coord_subsystem when stamping ConsoleCoordinatorUI's
    # class attrs; check it here so a missing value short-circuits to a
    # clean no-op instead of an AttributeError swallowed by the broad
    # except below.
    console_metrics = getattr(app.state, "console_metrics", None)
    if config_store is None or collector is None or console_metrics is None:
        # Test harness or partial init — nothing to bootstrap onto.
        return
    with _COORD_BOOTSTRAP_LOCK:
        # Re-check inside the lock so two simultaneous CRUD writes don't
        # both stand up a SessionManager / StateWriter / observer set.
        if getattr(app.state, "coord_mgr", None) is not None:
            return
        try:
            coord_registry = load_model_registry(storage=storage, detect_context_windows=True)
        except ValueError as exc:
            # Still no usable rows (e.g. all disabled).  Record the
            # reason via the same channel the lifespan path uses, for
            # the Models tab's replies.
            app.state.coord_registry_error = str(exc)
            return
        except Exception:
            log.warning("console.coord_bootstrap_load_failed", exc_info=True)
            return
        # Same refusal as the lifespan twin: a CRUD write must not revive
        # a keyless coordinator and erase the remediation banner.
        if _refuse_keyless_registry(app.state, coord_registry):
            return
        try:
            # ``_bootstrap_coord_subsystem`` stamps ``coord_registry``
            # and clears ``coord_registry_error`` itself as the final
            # commit step, so the success path needs no follow-on writes.
            _bootstrap_coord_subsystem(app, storage, config_store, coord_registry)
        except Exception as exc:
            log.warning("console.coord_bootstrap_failed", exc_info=True)
            try:
                coord_registry.shutdown()
            except Exception:
                log.warning("console.coord_bootstrap_registry_shutdown_failed", exc_info=True)
            # Tear down any partially-stamped handles so a later retry
            # via the same CRUD path doesn't spawn duplicate daemons.
            _teardown_partial_coord_subsystem(app)
            # The "no models found" message captured at boot is
            # demonstrably stale — load_model_registry just succeeded
            # against N>0 rows.  Replace it with a builder-specific
            # diagnosis so the Models tab's replies name the actual
            # cause (operators can grep logs for the type name).
            app.state.coord_registry_error = (
                f"Coordinator subsystem failed to initialise "
                f"({type(exc).__name__}). See console logs and retry."
            )


async def _notify_nodes_model_reload(request: Request) -> dict[str, Any]:
    """Tell all nodes to re-read model definitions from DB and rebuild registry."""
    collector: ClusterCollector = request.app.state.collector
    nodes = collector.get_all_nodes()
    client: httpx2.AsyncClient = request.app.state.proxy_client
    headers = _proxy_auth_headers(request)
    sem = asyncio.Semaphore(_get_fan_out_limit(request))

    async def _notify(node: dict[str, Any]) -> tuple[str, Any]:
        node_id = node.get("node_id", "")
        url = node.get("server_url", "")
        if not url:
            return node_id, {"error": "missing server URL"}
        async with sem:
            try:
                resp = await client.post(
                    f"{url.rstrip('/')}/v1/api/_internal/model-reload",
                    headers=headers,
                    timeout=30,
                )
                reply = resp.json()
                if not isinstance(reply, dict) or (resp.is_error and reply.get("status") == "ok"):
                    return node_id, {"error": "invalid reload response"}
                return node_id, reply
            except Exception as exc:
                log.debug("Failed to notify node %s for model reload", node_id, exc_info=True)
                return node_id, {"error": str(exc)}

    results = await asyncio.gather(*[_notify(n) for n in nodes])
    return {nid: data for nid, data in results if data is not None}


def _node_sync_summary(results: dict[str, Any]) -> dict[str, list[str]]:
    """Report node IDs only. A partial registry is not a successful sync."""
    synced, failed = [], []
    for node_id, reply in results.items():
        if isinstance(reply, dict) and reply.get("status") == "ok" and not reply.get("skipped"):
            synced.append(node_id)
        else:
            failed.append(node_id)
    return {"synced": synced, "failed": failed}


async def _sync_saved_models(request: Request) -> dict[str, Any]:
    """The write has committed. Bound the wait and never make a failed sync look like a failed save."""
    try:
        async with asyncio.timeout(30):
            results = await _notify_nodes_model_reload(request)
        return _node_sync_summary(results)
    except Exception as exc:
        log.warning("Model sync unavailable after save: %s", type(exc).__name__)
        return {"unavailable": True}


# The routing settings that name one model and fail closed when it isn't
# loaded (#1359, #1529). The Models tab refuses to delete, disable or rename a
# definition one of them names: a routine swap (add a model, delete the old
# default) would otherwise block every create that relies on the setting,
# every new Slack conversation included, stop web_fetch reading pages, or
# leave tool calls without the judge the operator chose, until someone
# repoints it.
#
# Removing the last enabled model clears every one but the judge's. Nothing is
# left to route to, so they would only name a missing model, but an empty judge
# setting hands the role to the session's own model, which only an operator may
# choose (#1529). A set judge keeps refusing until someone repoints it.
_CLEARED_WITH_LAST_MODEL_KEYS: tuple[str, ...] = (
    "model.default_alias",
    "model.task_alias",
    "coordinator.model_alias",
    "channels.default_model_alias",
    "tools.web_fetch_alias",
)
_FAIL_CLOSED_ROUTING_KEYS: tuple[str, ...] = (
    *_CLEARED_WITH_LAST_MODEL_KEYS,
    "judge.model",
    "judge.output_guard_model",
)

# What a missing model stops, for each fail-closed routing setting. The 409 names only the
# clauses of the settings that name the model; a test holds every setting above to an entry.
_STOPS_CREATES = "creates that rely on a setting naming a missing model fail"
_STOPS_JUDGE = "a judge setting naming a missing model stops that judge"
_ROUTING_KEY_STOPS: dict[str, str] = {
    "model.default_alias": _STOPS_CREATES,
    "model.task_alias": "task_agent refuses its calls while model.task_alias names a missing model",
    "coordinator.model_alias": _STOPS_CREATES,
    "channels.default_model_alias": _STOPS_CREATES,
    "judge.model": _STOPS_JUDGE,
    "judge.output_guard_model": _STOPS_JUDGE,
    "tools.web_fetch_alias": (
        "web_fetch can't read pages while tools.web_fetch_alias names a missing model"
    ),
}


def _routing_settings_naming(
    storage: Any, alias: str, keys: tuple[str, ...] = _FAIL_CLOSED_ROUTING_KEYS
) -> list[tuple[str, str]]:
    """``(key, node_id)`` of each of the routing settings *keys* that names *alias*.

    Global and per-node rows alike, read from storage rather than a cache. A
    row whose value won't decode names nothing.
    """
    from turnstone.core.settings_registry import deserialize_value

    named: list[tuple[str, str]] = []
    for row in storage.list_system_settings():
        key = row.get("key")
        if key not in keys:
            continue
        try:
            value = deserialize_value(key, str(row.get("value") or ""))
        except (ValueError, TypeError):
            continue
        if isinstance(value, str) and value.strip() == alias:
            named.append((key, str(row.get("node_id") or "")))
    return named


def _console_config_default() -> str:
    """The ``[model] default`` in this console's config.toml, or ``""``."""
    from turnstone.core.config import load_config

    return str(load_config("model").get("default") or "").strip()


def _stored_default_alias(storage: Any) -> str:
    """The global ``model.default_alias`` value, or ``""`` (absent, cleared or unreadable)."""
    from turnstone.core.settings_registry import deserialize_value

    row = storage.get_system_setting("model.default_alias", node_id="")
    if row is None:
        return ""
    try:
        value = deserialize_value("model.default_alias", str(row.get("value") or ""))
    except (ValueError, TypeError):
        return ""
    return value.strip() if isinstance(value, str) else ""


def _row_serves_chat(row: dict[str, Any]) -> bool:
    """:func:`~turnstone.core.model_registry.serves_chat` for a stored row,
    whose capabilities are JSON text (or ``{}`` for a node-reported entry)."""
    from turnstone.core.model_registry import serves_chat

    raw = row.get("capabilities") or "{}"
    try:
        caps = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError, RecursionError):
        caps = {}
    return serves_chat(caps if isinstance(caps, dict) else {}, str(row.get("model") or ""))


def _is_only_enabled_definition(storage: Any, definition_id: str) -> bool:
    rows = storage.list_model_definitions(enabled_only=True)
    return len(rows) == 1 and rows[0].get("definition_id") == definition_id


def _model_in_use_refusal(storage: Any, alias: str, action: str) -> JSONResponse | None:
    """The 409 for removing a model a fail-closed routing setting names, else ``None``.

    *action* is the verb the message uses ("delete", "disable", "rename").
    """
    named = _routing_settings_naming(storage, alias)
    sources = [f"{key} (node {node_id})" if node_id else key for key, node_id in named]
    steps = []
    if len(sources) == 1:
        steps.append("Point that setting at another model, or clear it.")
    elif sources:
        steps.append("Point those settings at another model, or clear them.")
    # Clearing a judge setting doesn't stop that judge: it hands the role on, which the person
    # choosing between the two steps needs to know.  The chain rather than the values at each
    # scope, so it holds for a node's own row as for the global one.
    if {key for key, _ in named} & {"judge.model", "judge.output_guard_model"}:
        steps.append(
            "Clearing a judge setting hands its role on: a node's own row to the global one, "
            "judge.output_guard_model to judge.model, and judge.model to each session's own "
            "model, which then judges its own tool calls, and its tool output too when "
            "judge.output_guard_model is empty."
        )
    # The console's config.toml default routes while no stored default
    # outranks it, and takes over when a stored default naming this same
    # model is cleared.
    stored = _stored_default_alias(storage)
    stops = {_ROUTING_KEY_STOPS[key] for key, _ in named}
    if _console_config_default() == alias and stored in ("", alias):
        sources.append("[model] default in the console's config.toml")
        stops.add(_STOPS_CREATES)
        if stored:
            steps.append(
                "Clearing model.default_alias hands the default to that config.toml line, "
                "which names it too: change the line and restart the console."
            )
        else:
            steps.append("Change that config.toml line and restart the console.")
    if not sources:
        return None
    # Only what the settings naming this model stop, in the table's order.
    clauses = [clause for clause in dict.fromkeys(_ROUTING_KEY_STOPS.values()) if clause in stops]
    if len(clauses) > 1:
        clauses[-1] = f"and {clauses[-1]}"
    return JSONResponse(
        {
            "error": (
                f"'{alias}' is still named by {', '.join(sources)}. {' '.join(steps)} "
                f"Do this before you {action} it: "
                f"{(', ' if len(clauses) > 2 else ' ').join(clauses)}."
            ),
            "code": "model_in_use",
            "settings": sorted({key for key, _ in named}),
        },
        status_code=409,
    )


def _clear_routing_settings(
    storage: Any, named: list[tuple[str, str]], audit_uid: str, ip: str
) -> None:
    """Clear the routing settings naming the last enabled model as it goes.

    Nothing is left to route to, so the settings would only name a missing model.
    """
    from turnstone.core.audit import record_audit

    for key, node_id in named:
        if storage.delete_system_setting(key, node_id=node_id):
            record_audit(
                storage,
                audit_uid,
                "setting.delete",
                "setting",
                key,
                {"node_id": node_id, "reason": "last enabled model removed"},
                ip,
            )


def _enabled_chat_aliases(storage: Any) -> list[str]:
    """Aliases of the enabled stored definitions that can hold a chat
    (:func:`_row_serves_chat`), in alias order."""
    return [
        str(r.get("alias") or "")
        for r in storage.list_model_definitions(enabled_only=True)
        if r.get("alias") and _row_serves_chat(r)
    ]


def _first_chat_model_pending(storage: Any) -> bool:
    """Whether a write could give the cluster its first chat model with no
    default stored, read before the write. The cheap checks run first, so
    the usual state (a stored default) never lists the definitions."""
    if storage.get_system_setting("model.default_alias", node_id="") is not None:
        return False
    if _console_config_default():
        return False
    return not _enabled_chat_aliases(storage)


def _pin_first_chat_model(storage: Any, audit_uid: str, ip: str) -> str:
    """Store the cluster's first chat model as its default model (#1359).

    Called after an add or edit that found no enabled chat model before its
    write. Among the enabled chat definitions (:func:`_enabled_chat_aliases`),
    the one named ``default``, else the first in alias order, becomes
    ``model.default_alias``, unless a global row exists, cleared or not, or this
    console's config.toml names a default (that operator routes through
    config). Nothing else stores it, Sync and the timers included, so a Reset in
    the Settings tab stays reset until the cluster is left with no chat model
    and gets one again. Nothing is pushed to the nodes: they read the setting
    together with the model definitions it names, at a Sync or at their timer's
    settings reload (a settings push from another change, before then, sends it
    early). It outranks every node's config.toml default, which keeps a
    cluster's default uniform. Returns the alias stored, or ``""``.
    """
    from turnstone.core.audit import record_audit
    from turnstone.core.model_registry import pick_default_alias
    from turnstone.core.settings_registry import serialize_value

    if storage.get_system_setting("model.default_alias", node_id="") is not None:
        return ""
    if _console_config_default():
        return ""
    alias = pick_default_alias("", _enabled_chat_aliases(storage))
    if not alias:
        return ""
    storage.upsert_system_setting(
        key="model.default_alias",
        value=serialize_value(alias),
        node_id="",
        changed_by=audit_uid,
    )
    record_audit(
        storage,
        audit_uid,
        "setting.update",
        "setting",
        "model.default_alias",
        {"value": alias, "node_id": "", "reason": "first chat model added or enabled"},
        ip,
    )
    log.info("console.default_model_pinned alias=%s", alias)
    return alias


def _pin_default_and_reload(app_state: Any, storage: Any, audit_uid: str, ip: str) -> str:
    """:func:`_pin_first_chat_model`, best-effort; when a default was stored,
    this console's settings cache is reloaded so its coordinators use it. A
    failure is logged, and the add or edit that called it still stands."""
    try:
        alias = _pin_first_chat_model(storage, audit_uid, ip)
    except Exception:
        log.warning("console.default_model_pin_failed", exc_info=True)
        return ""
    if alias:
        cs = getattr(app_state, "config_store", None)
        if cs is not None:
            cs.reload()
    return alias


async def admin_list_model_definitions(request: Request) -> JSONResponse:
    """GET /v1/api/admin/model-definitions — list all model definitions."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    # NOT allow_service_bypass=False: every sibling model-definition endpoint
    # keeps the bypass, so refusing it here alone would break read-modify-write
    # automation while leaving the writes wide open. Tightening this is a
    # decision for the whole endpoint family, not one read.
    err = require_permission(request, "admin.models")
    if err:
        return err

    db_models = storage.list_model_definitions()

    # Collect live status from all nodes
    node_statuses = await _collect_model_status(request)

    db_aliases: set[str] = set()
    result = []
    for m in db_models:
        db_aliases.add(m["alias"])
        m["source"] = "db"
        result.append(_mask_model_secrets(m))

    # Merge config-sourced models visible on nodes but not in DB. One flat
    # pass first (first node reporting an alias wins, matching node_statuses
    # order) so the synthetic-entry loop below does not rescan every node's
    # payload per alias.
    config_aliases: set[str] = set()
    node_alias_info: dict[str, dict[str, Any]] = {}
    for node_models in node_statuses.values():
        for alias, nm in node_models.items():
            if alias in db_aliases:
                continue
            config_aliases.add(alias)
            if nm and alias not in node_alias_info:
                node_alias_info[alias] = nm
    for alias in sorted(config_aliases):
        # Build a synthetic read-only entry from node-reported data
        nm = node_alias_info.get(alias) or {}
        result.append(
            {
                "definition_id": "",
                "alias": alias,
                "model": nm.get("model", ""),
                "provider": nm.get("provider", "openai"),
                "base_url": "",
                "api_key": "",
                "context_window": nm.get("context_window", 0),
                "max_concurrency": nm.get("max_concurrency", 0),
                "capabilities": "{}",
                "enabled": True,
                "temperature": nm.get("temperature"),
                "max_tokens": nm.get("max_tokens"),
                "reasoning_effort": nm.get("reasoning_effort"),
                "auth_mode": nm.get("auth_mode", "static"),
                "obo_audience": nm.get("obo_audience", ""),
                "obo_scopes": nm.get("obo_scopes", ""),
                "source": "config",
                "created_by": "",
                "created": "",
                "updated": "",
            }
        )

    # Include the effective default alias so the UI can highlight it: the
    # ``model.default_alias`` setting, else config.toml [model].default, else
    # the rule the loader applies to the defined models (pick_default_alias).
    # A configured default is reported even when no enabled row matches, so
    # the tab can flag it instead of highlighting another model (#1359).
    from turnstone.core.model_registry import pick_default_alias

    configured_default = ""
    cs = getattr(request.app.state, "config_store", None)
    if cs:
        configured_default = (cs.get("model.default_alias") or "").strip()
    if not configured_default:
        configured_default = _console_config_default()

    chat_aliases = [
        m["alias"]
        for m in result
        if m.get("alias") and m.get("enabled", True) and _row_serves_chat(m)
    ]
    default_alias = pick_default_alias(configured_default, chat_aliases)

    # Deliberately NO auth constraints here: serving the allow-list and grant
    # profile under admin.models (or to a service token via the bypass) hands
    # out the enumeration the write siblings were reordered to prevent. The
    # shelf fetches them from the admin.mcp-gated auth-constraints route.
    from turnstone.core.secret_refs import refresh_seconds

    return JSONResponse(
        {
            "models": result,
            "default_alias": default_alias,
            # The admin UI clears its "Sync pending" marker once every node
            # has had a timed reload.
            "auto_sync_seconds": refresh_seconds(),
        }
    )


async def admin_model_auth_constraints(request: Request) -> JSONResponse:
    """GET /v1/api/admin/model-definitions/auth-constraints.

    The shelf's affordance data: the operator-approved audiences (rendered as
    datalist suggestions) and the deployment grant profile (labels the
    ``entra_app`` option and decides whether the Backend-auth section shows
    at all on a no-SSO deployment).

    Gated on ``admin.mcp`` as DEFENSE IN DEPTH, not confidentiality — each
    row's CHOSEN audience is already readable under ``admin.models`` on the
    list/get siblings. What the gate covers is the DEPLOYMENT-WIDE
    enumeration: the full approved audience set, including audiences no row
    has chosen, is not served to a cheaper scope than the write that uses it.

    Affordance, not gate: the shelf must fail OPEN on any failure to fetch
    this (free-text audience input, no modes disabled). The write validator
    is the authority; this exists so the common path never meets its 400s.
    """
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.mcp", allow_service_bypass=False)
    if err:
        return err
    return JSONResponse(
        {
            "auth_audience_allowlist": sorted(_model_auth_audience_allowlist(request)),
            "auth_grant_profile": (
                _obo_profile(request) if _oidc_configured_for_model_auth(request) else ""
            ),
            # Server-derived, so the shelf's dynamic-mode affordances track
            # the server's classification by data rather than a hand-kept
            # mirror across the language seam; the client's hand-list is only
            # the fail-open fallback for a missing/failed fetch.
            "dynamic_auth_modes": sorted(DYNAMIC_MODEL_AUTH_MODES),
            # Same contract for the scopes input's visibility and the mode
            # options' profile pairing (which options grey out for THIS
            # deployment's grant profile).
            "scopes_auth_modes": sorted(SCOPES_MODEL_AUTH_MODES),
            # And for the model list's auth badge: app-identity modes render
            # as a deployment identity, every other dynamic mode as per-user.
            "app_identity_auth_modes": sorted(APP_IDENTITY_MODEL_AUTH_MODES),
            "auth_mode_profiles": dict(sorted(MODEL_AUTH_MODE_PROFILES.items())),
        }
    )


async def admin_create_model_definition(request: Request) -> JSONResponse:
    """POST /v1/api/admin/model-definitions — create a model definition."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.secret_refs import is_reference as is_secret_reference
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    alias = str(body.get("alias", "")).strip()[:64]
    model_name = str(body.get("model", "")).strip()[:128]
    if not alias:
        return JSONResponse({"error": "alias is required"}, status_code=400)
    if not model_name:
        return JSONResponse({"error": "model is required"}, status_code=400)
    if not _MODEL_ALIAS_RE.match(alias):
        return JSONResponse(
            {"error": "alias must match [a-zA-Z0-9._-]+"},
            status_code=400,
        )

    # Check alias uniqueness
    if storage.get_model_definition_by_alias(alias):
        return JSONResponse(
            {"error": f"Model alias '{alias}' already exists"},
            status_code=409,
        )

    definition_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    provider = str(body.get("provider", "openai")).strip()
    if provider not in _MODEL_PROVIDERS:
        return JSONResponse(
            {"error": f"Unknown provider: {provider!r}"},
            status_code=400,
        )
    from turnstone.core.providers import LOCAL_PROVIDERS

    for field in ("base_url", "api_key"):
        # str() would store a JSON null as the text "None"; twin of the update check.
        if not isinstance(body.get(field, ""), str):
            return JSONResponse({"error": f"{field} must be a string"}, status_code=400)
    base_url = str(body.get("base_url", "")).strip()
    if provider in LOCAL_PROVIDERS and not base_url:
        # Fully knowable at save time; without it the SDK client would target
        # the provider's public endpoint (create_client refuses, but only on
        # the first turn, as a per-user construction error).
        return JSONResponse(
            {"error": f"base_url is required for provider {provider!r}"}, status_code=400
        )
    api_key = str(body.get("api_key", "")).strip()
    # The loader's own check, so a definition saved here is one it would load.
    placeholder_error = stored_definition_error({"api_key": api_key, "base_url": base_url})
    if placeholder_error:
        return JSONResponse({"error": placeholder_error}, status_code=400)
    if is_secret_reference(api_key):
        # A reference lets its holder read whatever the store's role allows and
        # send it to the definition's endpoint: the same capability-widening
        # choice as a dynamic auth mode, gated the same way.
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err
        err = await _check_secret_reference(api_key)
        if err is not None:
            return err
    ctx_raw = body.get("context_window", 0)  # omitted = auto-detect
    # json admits NaN/Infinity literals, which pass the isinstance check but
    # crash int(); refuse non-finite floats as invalid values instead.
    if isinstance(ctx_raw, float) and not math.isfinite(ctx_raw):
        return JSONResponse({"error": "context_window must be a finite number"}, status_code=400)
    context_window = max(0, int(ctx_raw)) if isinstance(ctx_raw, (int, float)) else 0
    max_concurrency, concurrency_err = _parse_model_max_concurrency(body.get("max_concurrency", 0))
    if concurrency_err is not None:
        return concurrency_err
    caps = body.get("capabilities", {})
    if not isinstance(caps, dict):
        # Mirror of the update twin's refusal: coercing a null or the STRING
        # shape GET returns to "{}" silently drops server_compat, thinking
        # keys and reranker calibration on a clone-via-GET script. Only a
        # PRESENT non-object is refused (twin parity pinned:
        # test_create_and_update_twins_agree_on_non_dict_capabilities).
        return JSONResponse(
            {"error": "capabilities must be an object; omit for defaults"},
            status_code=400,
        )
    err_msg = _validate_api_surface(caps) or _validate_anthropic_workspace_id(caps, provider)
    if err_msg:
        return JSONResponse({"error": err_msg}, status_code=400)
    capabilities = json.dumps(caps)
    enabled = bool(body.get("enabled", True))

    # Per-model sampling overrides (None = use global default)
    temperature: float | None = None
    if body.get("temperature") is not None:
        try:
            temperature = float(body["temperature"])
        except (ValueError, TypeError):
            return JSONResponse({"error": "temperature must be a number"}, status_code=400)
        if not 0.0 <= temperature <= 2.0:
            return JSONResponse(
                {"error": "temperature must be between 0.0 and 2.0"}, status_code=400
            )
    max_tokens: int | None = None
    if body.get("max_tokens") is not None:
        try:
            max_tokens = int(body["max_tokens"])
        except (ValueError, TypeError, OverflowError):
            return JSONResponse({"error": "max_tokens must be an integer"}, status_code=400)
        if max_tokens < 1:
            return JSONResponse({"error": "max_tokens must be >= 1"}, status_code=400)
    reasoning_effort: str | None = None
    if body.get("reasoning_effort") is not None:
        reasoning_effort = str(body["reasoning_effort"]).strip()
        if reasoning_effort and reasoning_effort not in _REASONING_EFFORT_CHOICES:
            return JSONResponse(
                {"error": f"Invalid reasoning_effort: {reasoning_effort!r}"},
                status_code=400,
            )
        if not reasoning_effort:
            reasoning_effort = None

    surface_persisted_reasoning = bool(body.get("surface_persisted_reasoning", True))
    replay_reasoning_to_model = bool(body.get("replay_reasoning_to_model", False))

    auth_mode = str(body.get("auth_mode", "static")).strip() or "static"
    if auth_mode not in _MODEL_AUTH_MODES:
        return JSONResponse({"error": f"Invalid auth_mode: {auth_mode!r}"}, status_code=400)
    obo_audience = (
        _clean_oauth_text(body.get("obo_audience"), max_length=MODEL_AUTH_TEXT_MAX_LEN) or ""
    )
    if auth_mode in DYNAMIC_MODEL_AUTH_MODES and not obo_audience:
        return JSONResponse({"error": _AUDIENCE_REQUIRED_ERROR}, status_code=400)
    # The staging guard, mirrored on the update twin: a static row must not
    # STORE an audience, or an admin.models-only caller (the escalation gate
    # below is skipped entirely for static) parks an unvalidated one for a
    # later flip to inherit. A request-shape 400, so it may precede the
    # permission gate — it discriminates only on the request's own fields.
    if auth_mode == "static" and obo_audience:
        return JSONResponse({"error": _AUDIENCE_FORBIDS_STATIC_ERROR}, status_code=400)
    # Scopes twin of the staging guard, same request-shape rationale: only a
    # scope-reading mode may store scopes. Over-length input is REFUSED
    # (audience keeps its truncate posture — the allow-list membership check
    # backstops whatever a truncation produces; scopes have no such list).
    # No stored row exists yet, so the parser's omit-unchanged arm never
    # applies here: over-length always refuses.
    obo_scopes_value, scopes_err = _parse_obo_scopes_field(body.get("obo_scopes"))
    if scopes_err is not None:
        return scopes_err
    obo_scopes = obo_scopes_value or ""
    if obo_scopes and auth_mode not in SCOPES_MODEL_AUTH_MODES:
        return JSONResponse({"error": _SCOPES_REQUIRE_EXCHANGE_MODE_ERROR}, status_code=400)
    if auth_mode != "static":
        # Redeeming an operator-chosen audience is the same capability as
        # configuring oauth_audience on MCP; service credentials do not bypass
        # it. Runs BEFORE the config validation below, whose 400s describe
        # deployment posture and allow-list contents this caller must not
        # enumerate one guess at a time.
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err
    dynamic_auth_error = _validate_dynamic_model_auth(
        request,
        auth_mode=auth_mode,
        audience=obo_audience,
    )
    if dynamic_auth_error is not None:
        return dynamic_auth_error

    # Read before the write: the cluster's first chat model becomes its stored
    # default (#1359).
    could_pin = _first_chat_model_pending(storage)
    storage.create_model_definition(
        definition_id=definition_id,
        alias=alias,
        model=model_name,
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        context_window=context_window,
        max_concurrency=max_concurrency,
        capabilities=capabilities,
        enabled=enabled,
        created_by=audit_uid,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        surface_persisted_reasoning=surface_persisted_reasoning,
        replay_reasoning_to_model=replay_reasoning_to_model,
        auth_mode=auth_mode,
        obo_audience=obo_audience,
        obo_scopes=obo_scopes,
    )

    # Record the auth pair, as the update path already does: it is a
    # capability-escalating choice, so the audit trail must cover the request
    # that INTRODUCES it, not only later edits.
    audit_detail: dict[str, Any] = {"alias": alias}
    if is_secret_reference(api_key):
        # Not a secret, and the one fact a later reader needs: which store
        # entry this definition was pointed at.
        audit_detail["api_key"] = api_key
    if auth_mode != "static":
        audit_detail["auth_mode"] = auth_mode
        audit_detail["obo_audience"] = obo_audience
        if obo_scopes:
            audit_detail["obo_scopes"] = obo_scopes
    record_audit(
        storage,
        audit_uid,
        "model_definition.create",
        "model_definition",
        definition_id,
        audit_detail,
        ip,
    )
    await asyncio.to_thread(_refresh_coord_registry, request.app.state, storage)
    # First-row bootstrap on a freshly-installed console: a runtime-added
    # model promotes the coord subsystem from "not initialized" to ready
    # without a console restart.  No-op when already built.
    await asyncio.to_thread(_maybe_bootstrap_coord_subsystem, request.app, storage)
    await asyncio.to_thread(_ensure_console_mcp_client, request.app)
    # After the refresh, so this console has loaded the model before its
    # coordinators route to it.
    pinned = ""
    if could_pin:
        pinned = await asyncio.to_thread(
            _pin_default_and_reload, request.app.state, storage, audit_uid, ip
        )
    _emit_models_changed(request)
    # Same surfacing as the update twin (see its comment): the row is stored,
    # but a keyless console's live registry may have refused to adopt it, or
    # its load skipped stored definitions, so the shelf warns instead of
    # toasting success.
    registry_warning = _coord_registry_warning(request.app.state)

    created = storage.get_model_definition(definition_id)
    if created is None:
        return JSONResponse(
            {"error": f"Model alias '{alias}' already exists (concurrent insert)"},
            status_code=409,
        )
    payload = _mask_model_secrets(created)
    if pinned:
        payload["default_pinned"] = pinned
    if registry_warning:
        payload["registry_warning"] = registry_warning
    payload["node_sync"] = await _sync_saved_models(request)
    return JSONResponse(payload)


async def admin_get_model_definition(request: Request) -> JSONResponse:
    """GET /v1/api/admin/model-definitions/{definition_id}."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    definition_id = request.path_params["definition_id"]
    model_def = storage.get_model_definition(definition_id)
    if model_def is None:
        return JSONResponse({"error": "Model definition not found"}, status_code=404)

    return JSONResponse(_mask_model_secrets(model_def))


async def admin_update_model_definition(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/model-definitions/{definition_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.secret_refs import is_reference as is_secret_reference
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    definition_id = request.path_params["definition_id"]
    existing = storage.get_model_definition(definition_id)
    if existing is None:
        return JSONResponse({"error": "Model definition not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    updates: dict[str, Any] = {}
    if "alias" in body:
        alias = str(body["alias"]).strip()[:64]
        if not alias:
            return JSONResponse({"error": "alias cannot be empty"}, status_code=400)
        if not _MODEL_ALIAS_RE.match(alias):
            return JSONResponse(
                {"error": "alias must match [a-zA-Z0-9._-]+"},
                status_code=400,
            )
        if alias != existing["alias"] and storage.get_model_definition_by_alias(alias):
            return JSONResponse(
                {"error": f"Model alias '{alias}' already exists"},
                status_code=409,
            )
        updates["alias"] = alias
    if "model" in body:
        model_val = str(body["model"]).strip()[:128]
        if not model_val:
            return JSONResponse({"error": "model cannot be empty"}, status_code=400)
        updates["model"] = model_val
    if "provider" in body:
        prov = str(body["provider"]).strip()
        if prov not in _MODEL_PROVIDERS:
            return JSONResponse(
                {"error": f"Unknown provider: {prov!r}"},
                status_code=400,
            )
        updates["provider"] = prov
    for field in ("base_url", "api_key"):
        # str() would store a JSON null as the text "None"; twin of the create check.
        if not isinstance(body.get(field, ""), str):
            return JSONResponse({"error": f"{field} must be a string"}, status_code=400)
    # The loader's own check, run before any gate as in the create twin. A value
    # echoing the stored one is refused too: the loader skips such a row, so a
    # form save names what to fix instead of storing it again. "", "***" and an
    # echoed reference pass, as the key branch below keeps the stored key for them.
    placeholder_error = stored_definition_error(
        {field: body[field].strip() for field in ("api_key", "base_url") if field in body}
    )
    if placeholder_error:
        return JSONResponse({"error": placeholder_error}, status_code=400)
    if "base_url" in body:
        updates["base_url"] = str(body["base_url"]).strip()
    if "provider" in body or "base_url" in body:
        # Only a request that chooses the endpoint is refused for it; an
        # unrelated update (enabled, alias) to an older row still goes through.
        from turnstone.core.providers import LOCAL_PROVIDERS

        effective_provider = updates.get("provider", existing.get("provider", "openai"))
        effective_base_url = updates.get("base_url", existing.get("base_url", ""))
        stored_url = str(existing.get("base_url") or "")
        # provider "openai" with a non-OpenAI host is a local server too — the
        # loader reclassifies it at load time — so blanking that host would
        # retarget the row to the commercial API.
        was_local = bool(stored_url) and "api.openai.com" not in stored_url
        if not effective_base_url and (
            effective_provider in LOCAL_PROVIDERS or (effective_provider == "openai" and was_local)
        ):
            return JSONResponse(
                {"error": f"base_url is required for provider {effective_provider!r}"},
                status_code=400,
            )
    if "api_key" in body:
        api_key = str(body["api_key"]).strip()
        # Sentinel "***" or empty string means "keep existing"; so does the
        # stored reference echoed back unchanged (GET shows it verbatim, and
        # a read-modify-write client sends it back). A literal is written
        # whether or not it changed, as it always was.
        echoed_reference = is_secret_reference(api_key) and api_key == str(
            existing.get("api_key") or ""
        )
        if api_key and api_key != "***" and not echoed_reference:
            if is_secret_reference(api_key):
                # Same gate as the create twin: a reference widens what this
                # definition can send to its endpoint.
                err = require_permission(request, "admin.mcp", allow_service_bypass=False)
                if err:
                    return err
                err = await _check_secret_reference(api_key)
                if err is not None:
                    return err
            updates["api_key"] = api_key
    if "context_window" in body:
        ctx_raw = body["context_window"]
        # Twin of the create guard: a NaN/Infinity literal passes the
        # isinstance check but crashes int(); refuse it as invalid.
        if isinstance(ctx_raw, float) and not math.isfinite(ctx_raw):
            return JSONResponse(
                {"error": "context_window must be a finite number"}, status_code=400
            )
        updates["context_window"] = max(0, int(ctx_raw)) if isinstance(ctx_raw, (int, float)) else 0
    if "max_concurrency" in body:
        max_concurrency, concurrency_err = _parse_model_max_concurrency(body["max_concurrency"])
        if concurrency_err is not None:
            return concurrency_err
        updates["max_concurrency"] = max_concurrency
    if "capabilities" in body:
        caps = body["capabilities"]
        if not isinstance(caps, dict):
            # Coercing a null or the STRING shape GET returns to "{}"
            # silently erases server_compat, thinking_mode and reranker
            # calibration on a read-modify-write; an absent key already
            # means "leave unchanged" (this ladder is presence-keyed).
            return JSONResponse(
                {"error": "capabilities must be an object; omit to leave unchanged"},
                status_code=400,
            )
        err_msg = _validate_api_surface(caps) or _validate_anthropic_workspace_id(
            caps, str(updates.get("provider", existing.get("provider", "openai")))
        )
        if err_msg:
            return JSONResponse({"error": err_msg}, status_code=400)
        updates["capabilities"] = json.dumps(caps)
    if "provider" in updates and "capabilities" not in updates:
        # A provider switch that leaves the stored capabilities in place must
        # still satisfy their provider-gated keys: a workspace scope on a row
        # that no longer speaks the Anthropic protocol would be inert yet
        # impossible to re-save, so the switch is refused until it is cleared.
        try:
            stored_caps = json.loads(existing.get("capabilities") or "{}")
        except (ValueError, TypeError, RecursionError):
            stored_caps = {}
        err_msg = _validate_anthropic_workspace_id(stored_caps, str(updates["provider"]))
        if err_msg:
            return JSONResponse(
                {"error": f"{err_msg}; clear it before switching the provider"},
                status_code=400,
            )
    if "enabled" in body:
        updates["enabled"] = bool(body["enabled"])

    # Per-model sampling overrides — explicit null clears to "use global default"
    if "temperature" in body:
        raw_temp = body["temperature"]
        if raw_temp is None:
            updates["temperature"] = None
        else:
            try:
                temp_val = float(raw_temp)
            except (ValueError, TypeError):
                return JSONResponse({"error": "temperature must be a number"}, status_code=400)
            if not 0.0 <= temp_val <= 2.0:
                return JSONResponse(
                    {"error": "temperature must be between 0.0 and 2.0"},
                    status_code=400,
                )
            updates["temperature"] = temp_val
    if "max_tokens" in body:
        raw_mt = body["max_tokens"]
        if raw_mt is None:
            updates["max_tokens"] = None
        else:
            try:
                mt_val = int(raw_mt)
            except (ValueError, TypeError, OverflowError):
                return JSONResponse({"error": "max_tokens must be an integer"}, status_code=400)
            if mt_val < 1:
                return JSONResponse({"error": "max_tokens must be >= 1"}, status_code=400)
            updates["max_tokens"] = mt_val
    if "reasoning_effort" in body:
        raw_re = body["reasoning_effort"]
        if raw_re is None:
            updates["reasoning_effort"] = None
        else:
            re_val = str(raw_re).strip()
            if not re_val:
                updates["reasoning_effort"] = None
            elif re_val not in _REASONING_EFFORT_CHOICES:
                return JSONResponse(
                    {"error": f"Invalid reasoning_effort: {re_val!r}"},
                    status_code=400,
                )
            else:
                updates["reasoning_effort"] = re_val
    if "surface_persisted_reasoning" in body:
        updates["surface_persisted_reasoning"] = bool(body["surface_persisted_reasoning"])
    if "replay_reasoning_to_model" in body:
        updates["replay_reasoning_to_model"] = bool(body["replay_reasoning_to_model"])

    if "auth_mode" in body:
        am = str(body["auth_mode"]).strip() or "static"
        if am not in _MODEL_AUTH_MODES:
            return JSONResponse({"error": f"Invalid auth_mode: {am!r}"}, status_code=400)
        updates["auth_mode"] = am
    if "obo_audience" in body:
        updates["obo_audience"] = (
            _clean_oauth_text(body["obo_audience"], max_length=MODEL_AUTH_TEXT_MAX_LEN) or ""
        )
    if "obo_scopes" in body:
        # Same refusal as the create twin — over-length scope lists never
        # truncate into the store (see the audience-asymmetry note there) —
        # via the shared parser, whose omit-unchanged arm drops the key when
        # the submission merely echoes over-length DB-direct residue: the
        # gate below then sees no scopes change and the stored value
        # survives verbatim, so the residue row stays disarmable and
        # full-form-resavable.
        scopes_value, scopes_err = _parse_obo_scopes_field(
            body["obo_scopes"], stored=existing.get("obo_scopes")
        )
        if scopes_err is not None:
            return scopes_err
        if scopes_value is not None:
            updates["obo_scopes"] = scopes_value
    # Every gate fact derives purely in _derive_auth_gate, whose docstring
    # carries the rulings; this handler only maps fields to responses.
    gate = _derive_auth_gate(existing, updates)
    # Cross-field: a dynamic mode needs an audience, validated on the
    # POST-merge state so a request touching only one of the pair still
    # checks against the other.
    if gate.audience_required_violation:
        return JSONResponse({"error": _AUDIENCE_REQUIRED_ERROR}, status_code=400)
    if gate.static_new_audience_violation:
        return JSONResponse({"error": _AUDIENCE_FORBIDS_STATIC_ERROR}, status_code=400)
    if gate.scopes_staging_violation:
        return JSONResponse({"error": _SCOPES_REQUIRE_EXCHANGE_MODE_ERROR}, status_code=400)
    if gate.auth_config_changed:
        # Permission first: the validation 400s below describe deployment OIDC
        # posture and allow-list membership, which a caller lacking this scope
        # must not be able to probe.
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err
        # An edit leaving the pair untouched still needs the scope above — it
        # can redirect or re-arm a live bearer — but is not held to deployment
        # posture it did not choose.
        dynamic_auth_error = _validate_dynamic_model_auth(
            request,
            auth_mode=gate.eff_auth_mode,
            audience=gate.eff_audience,
            posture_event=gate.posture_event,
            pair_changed=gate.pair_changed,
        )
        if dynamic_auth_error is not None:
            return dynamic_auth_error

    # A model a fail-closed routing setting names can't be renamed or disabled
    # out from under it (#1359). Disabling the last enabled model is allowed:
    # nothing is left to route to, and the routing settings naming it are
    # cleared, though not the judge's.
    existing_alias = str(existing.get("alias") or "")
    clear_after_update: list[tuple[str, str]] = []
    if existing.get("enabled", True):
        renaming = "alias" in updates and updates["alias"] != existing_alias
        disabling = updates.get("enabled") is False
        if disabling and _is_only_enabled_definition(storage, definition_id):
            clear_after_update = _routing_settings_naming(
                storage, existing_alias, _CLEARED_WITH_LAST_MODEL_KEYS
            )
        elif renaming or disabling:
            refusal = _model_in_use_refusal(
                storage, existing_alias, "rename" if renaming else "disable"
            )
            if refusal is not None:
                return refusal

    could_pin = False
    if updates:
        # Read before the write: an edit that leaves this row an enabled chat
        # model (enabling one, say), on a cluster that had none, stores it as
        # the default. The row's after-state decides, as the pin does.
        after = {**existing, **updates}
        could_pin = (
            bool(after.get("enabled", True))
            and _row_serves_chat(after)
            and _first_chat_model_pending(storage)
        )
        storage.update_model_definition(definition_id, **updates)
        old_alias = str(existing.get("alias") or "")
        alias_changed = "alias" in updates and updates["alias"] != old_alias
        if alias_changed or gate.pair_changed or gate.scopes_value_changed:
            # A rename orphans the OLD alias's identity keys outright; a
            # re-aim or scope change leaves rows whose bearer was minted for
            # the superseded shape. Either way the rows purge under the old
            # alias — the mint-side freshness gate refuses stale rows
            # regardless, so this is at-rest hygiene, not the serving
            # guarantee.
            _purge_model_mint_cache(storage, definition_id, old_alias)

    audit_uid, ip = _audit_context(request)
    audit_detail = dict(updates)
    if "api_key" in audit_detail and not is_secret_reference(audit_detail["api_key"]):
        audit_detail["api_key"] = "(updated)"
    if gate.auth_config_changed:
        # Make the gate decision reconstructable from the audit row alone.
        # Inserted FIRST: the audit tab renders only a detail's first three
        # keys, past which a full-form save buries an appended marker
        # (pinned: test_auth_markers_render_in_audit_detail_first_keys).
        audit_detail = {"auth_gated": True, **audit_detail}
    elif gate.dynamic_involved and gate.pure_disable:
        # The carve-out's own marker — auth_gated would claim a gate that
        # deliberately did not run, but a disarm is still an auth-relevant
        # event the trail must reconstruct. Same first-position insert.
        audit_detail = {"auth_disarmed": True, **audit_detail}
    record_audit(
        storage,
        audit_uid,
        "model_definition.update",
        "model_definition",
        definition_id,
        audit_detail,
        ip,
    )
    if clear_after_update:
        _clear_routing_settings(storage, clear_after_update, audit_uid, ip)
        await _publish_config_change(request)
    pinned = ""
    if updates:
        await asyncio.to_thread(_refresh_coord_registry, request.app.state, storage)
        await asyncio.to_thread(_maybe_bootstrap_coord_subsystem, request.app, storage)
        await asyncio.to_thread(_ensure_console_mcp_client, request.app)
        # After the refresh, as on create.
        if could_pin:
            pinned = await asyncio.to_thread(
                _pin_default_and_reload, request.app.state, storage, audit_uid, ip
            )
        _emit_models_changed(request)

    # Read outside the block: a save that changed nothing still reports the console's standing
    # problem. The DB write is committed either way, but THIS console's live registry swap may
    # have been refused (keyless host + dynamic rows), or its load may have skipped stored
    # definitions. The refresh's refusal arm records ``coord_registry_error`` and its success arm
    # clears it; the warning names that refusal first, else the skipped aliases. With the
    # subsystem UP the 503 remediation path never renders, so surfacing it on the response is the
    # only evidence the shelf can show.
    registry_warning = _coord_registry_warning(request.app.state)

    model_def = storage.get_model_definition(definition_id)
    payload = _mask_model_secrets(model_def or {})
    if pinned:
        payload["default_pinned"] = pinned
    if registry_warning:
        payload["registry_warning"] = registry_warning
    if updates:
        payload["node_sync"] = await _sync_saved_models(request)
    return JSONResponse(payload)


async def admin_delete_model_definition(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/model-definitions/{definition_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    definition_id = request.path_params["definition_id"]
    existing = storage.get_model_definition(definition_id)
    if existing is None:
        return JSONResponse({"error": "Model definition not found"}, status_code=404)

    # A model a fail-closed routing setting names can't be deleted out from
    # under it (#1359), unless it is the last enabled model: then nothing is
    # left to route to, and the routing settings naming it are cleared with
    # it, though not the judge's.
    existing_alias = str(existing.get("alias") or "")
    clear_after_delete: list[tuple[str, str]] = []
    if existing.get("enabled", True):
        if _is_only_enabled_definition(storage, definition_id):
            clear_after_delete = _routing_settings_naming(
                storage, existing_alias, _CLEARED_WITH_LAST_MODEL_KEYS
            )
        else:
            refusal = _model_in_use_refusal(storage, existing_alias, "delete")
            if refusal is not None:
                return refusal

    # Purge the definition's mint-cache rows before the row goes away —
    # after the delete, nothing owns the alias's identity keys and their
    # encrypted bearers would persist at rest until another definition
    # claimed the alias.
    _purge_model_mint_cache(storage, definition_id, str(existing.get("alias") or ""))

    storage.delete_model_definition(definition_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "model_definition.delete",
        "model_definition",
        definition_id,
        {"alias": existing.get("alias", "")},
        ip,
    )
    if clear_after_delete:
        _clear_routing_settings(storage, clear_after_delete, audit_uid, ip)
        await _publish_config_change(request)

    await asyncio.to_thread(_refresh_coord_registry, request.app.state, storage)
    await asyncio.to_thread(_maybe_bootstrap_coord_subsystem, request.app, storage)
    _emit_models_changed(request)

    # Same surfacing as the create/update twins: the row is gone from the DB,
    # but a keyless console's refused swap keeps SERVING the deleted alias to
    # running and new coordinator sessions; the warning also names the stored
    # definitions the console's last load skipped.
    registry_warning = _coord_registry_warning(request.app.state)
    payload: dict[str, Any] = {"status": "ok", "definition_id": definition_id}
    if registry_warning:
        payload["registry_warning"] = registry_warning
    payload["node_sync"] = await _sync_saved_models(request)
    return JSONResponse(payload)


async def admin_model_reload(request: Request) -> JSONResponse:
    """POST /v1/api/admin/model-definitions/reload — tell nodes to re-read DB."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    # Refresh the console's own coord_registry first.  The node fan-out
    # below carries DB→nodes propagation; the console hosts coordinator
    # sessions itself and must mutate its in-process registry too —
    # otherwise the coord LLM keeps calling the prior model name even
    # after a successful reload.
    await asyncio.to_thread(_refresh_coord_registry, request.app.state, storage)
    # This console's own settings next: after its registry refresh, so its
    # coordinators route to a stored default only once this console has loaded
    # the model, and before the bootstrap and models_changed, so a setting
    # another console wrote is read here first.
    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        config_store.reload()
    await asyncio.to_thread(_maybe_bootstrap_coord_subsystem, request.app, storage)
    _emit_models_changed(request)

    # Each node reloads its settings with the model definitions (after a
    # successful load, before the swap), so a stored default arrives with the
    # model it names; pushing the settings first switched nodes to a model they
    # hadn't loaded yet (#1359). The push follows, for a node whose load failed.
    results = await _notify_nodes_model_reload(request)
    await _publish_config_change(request)
    # This route's whole purpose is "make the live registry match the DB", so
    # a refused console swap, or a load that skipped stored definitions, must
    # not read as unqualified success. Same surfacing as the create/update twins.
    registry_warning = _coord_registry_warning(request.app.state)
    payload: dict[str, Any] = {
        "status": "ok",
        "results": results,
        "node_sync": _node_sync_summary(results),
    }
    if registry_warning:
        payload["registry_warning"] = registry_warning
    return JSONResponse(payload)


def _global_rerank_instruction(app_state: Any) -> str:
    """The global rerank query instruction (stored setting -> config.toml/env).

    The instruction applies to whichever rerank endpoint resolves, so it is read
    the same way for calibrate-on-detect and the per-model Re-calibrate endpoint.
    """
    from turnstone.core.config import get_rerank_instruction

    cs = getattr(app_state, "config_store", None)
    stored = str(cs.get("tools.rerank_instruction") or "").strip() if cs is not None else ""
    return stored or get_rerank_instruction()


def _run_rerank_calibration(
    base_url: str, model: str, api_key: str, instruction: str
) -> tuple[Any | None, str]:
    """Build a rerank client and calibrate it (blocking — call via executor).

    Returns ``(CalibrationResult, "")`` on success or ``(None, error)`` on any
    failure (unreachable endpoint, non-reranker, timeout). Never raises, so the
    caller can surface a graceful "not calibrated" rather than a 500.
    """
    from turnstone.core.rerank_calibrate import calibrate_model

    try:
        result = calibrate_model(base_url, model, api_key, instruction=instruction, timeout=60.0)
    except Exception as exc:
        err = str(exc)
        return None, (err[:500] + "..." if len(err) > 500 else err)
    return result, ""


async def admin_detect_model(request: Request) -> JSONResponse:
    """POST /v1/api/admin/model-definitions/detect — stateless endpoint probe."""
    import asyncio

    from turnstone.core.auth import require_permission
    from turnstone.core.model_registry import probe_model_endpoint
    from turnstone.core.secret_refs import is_reference as is_secret_reference
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    provider = str(body.get("provider", "openai")).strip()
    base_url = str(body.get("base_url", "")).strip()
    api_key = str(body.get("api_key", "")).strip()
    model = str(body.get("model", "")).strip()
    definition_id = str(body.get("definition_id", "")).strip()
    # The probe lists /v1/models with the operator's key, so an
    # organization-level Anthropic key needs its workspace here as well.
    workspace_id = str(body.get("anthropic_workspace_id", "")).strip()

    if provider not in _MODEL_PROVIDERS:
        return JSONResponse({"error": f"Unknown provider: {provider!r}"}, status_code=400)
    if workspace_id:
        from turnstone.core.model_registry import (
            ANTHROPIC_PROTOCOL_PROVIDERS,
            anthropic_workspace_id_error,
        )

        reason = anthropic_workspace_id_error(workspace_id)
        if reason:
            return JSONResponse(
                {"error": f"Workspace ID (anthropic_workspace_id) {reason}"}, status_code=400
            )
        if provider not in ANTHROPIC_PROTOCOL_PROVIDERS:
            return JSONResponse(
                {
                    "error": "Workspace ID (anthropic_workspace_id) applies only to the "
                    f"anthropic and anthropic-compatible providers, not {provider!r}"
                },
                status_code=400,
            )

    if is_secret_reference(api_key):
        # A typed reference is resolved with the console's store role and sent
        # to the base_url in this same body: the gate a save would apply. A
        # stored reference (below) was introduced through that gate already.
        err = require_permission(request, "admin.mcp", allow_service_bypass=False)
        if err:
            return err

    # Resolve api_key from DB when the UI sends the masked sentinel
    if (not api_key or api_key == "***") and definition_id:
        row = storage.get_model_definition(definition_id)
        if row:
            api_key = row.get("api_key", "")
            if not base_url:
                base_url = row.get("base_url", "")
            if "anthropic_workspace_id" not in body:
                # The stored scope belongs with the stored key: a client that
                # probes by definition_id alone must not lose it.  Keyed on
                # ABSENCE — the console sends "" for a cleared field, and a
                # cleared field must probe unscoped, exactly as the save that
                # follows will run.
                workspace_id = _stored_workspace_id(row, provider)

    # A secret:// reference (stored or submitted) resolves here, off the loop.
    api_key, key_err = await _probe_model_key(api_key)
    if key_err is not None:
        return key_err

    # Reranker endpoints speak the Cohere/Jina ``POST <url>`` protocol, not
    # ``/v1/models`` — their base_url is the full rerank path, which the OpenAI
    # probe below can't reach (that mismatch is why adding a reranker failed:
    # ``$host/v1`` made the probe pass but calibration POST to the wrong path,
    # ``$host/rerank`` made the probe fail outright). Calibrate directly instead
    # and let that round-trip be the reachability check; the three calibration
    # fields then autopopulate the way context_window does for a chat model.
    if bool(body.get("supports_rerank")):
        if not base_url:
            return JSONResponse(
                {
                    "reachable": False,
                    "error": "A reranker's base_url must be its full /rerank "
                    "endpoint (e.g. http://host:8000/rerank).",
                },
                status_code=400,
            )
        from turnstone.core.rerank_calibrate import calibration_caps_fields

        loop = asyncio.get_running_loop()
        instruction = _global_rerank_instruction(request.app.state)
        try:
            async with asyncio.timeout(90):
                cal, cal_err = await loop.run_in_executor(
                    None, _run_rerank_calibration, base_url, model, api_key, instruction
                )
        except TimeoutError:
            cal, cal_err = None, "calibration timed out"
        if cal is None:
            # Can't calibrate it -> it isn't a working reranker endpoint. There
            # is no independent /v1/models reachability signal to fall back on.
            return JSONResponse(
                {
                    "reachable": False,
                    "model_found": None,
                    "available_models": [],
                    "context_window": None,
                    "server_type": None,
                    "error": cal_err,
                }
            )
        payload: dict[str, Any] = {
            "reachable": True,
            "model_found": None,
            "available_models": [],
            "context_window": None,
            "server_type": None,
            "error": None,
            "capabilities": {"supports_rerank": True, **calibration_caps_fields(cal)},
        }
        if not cal.separated:
            payload["rerank_calibration_note"] = (
                "Calibrated, but no clean separation between relevant and "
                "irrelevant probes — check the model name and that this endpoint "
                "is a real reranker."
            )
        return JSONResponse(payload)

    # Apply provider default URL if still empty
    if not base_url:
        base_url = _PROVIDER_DEFAULT_URLS.get(provider, "")

    # For commercial endpoints an api_key is required
    _normalized = (base_url if "://" in base_url else f"https://{base_url}") if base_url else ""
    _hostname = (urllib.parse.urlparse(_normalized).hostname or "") if _normalized else ""
    if not api_key and (
        not base_url
        or _hostname == "api.openai.com"
        or _hostname.endswith(".openai.com")
        or _hostname == "api.anthropic.com"
        or _hostname.endswith(".anthropic.com")
        or _hostname.endswith(".googleapis.com")
    ):
        return JSONResponse({"error": "api_key is required"}, status_code=400)

    from turnstone.core.providers import LOCAL_PROVIDERS

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None,
        functools.partial(
            probe_model_endpoint,
            provider,
            base_url,
            api_key,
            model,
            # A local server serving a commercial model id must not be shown
            # (and then saved with) that model's commercial window; the
            # registry loader applies the same rule.
            static_table=provider not in LOCAL_PROVIDERS,
            workspace_id=workspace_id,
        ),
    )
    if result.get("reachable") and result.get("context_window") is None:
        # Tell the form what the node would run with, so the operator sees
        # the number before the first call instead of in the node log.
        from turnstone.core.model_registry import FALLBACK_CONTEXT_WINDOW

        result["fallback_context_window"] = FALLBACK_CONTEXT_WINDOW
    return JSONResponse(result)


async def admin_calibrate_model_definition(request: Request) -> JSONResponse:
    """POST /v1/api/admin/model-definitions/{definition_id}/calibrate.

    Probe a saved reranker model's /rerank endpoint with the labelled set,
    persist the three calibration fields onto its capabilities, and return a
    verdict. A calibration failure is graceful (``error`` set, ``separated``
    False, nothing persisted) — never a 500. The one 500 this route returns
    is the confinement refusal below, where the merge wrote outside its
    calibration-keys contract: an internal fault, not a calibration outcome.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.rerank_calibrate import (
        calibration_confinement_violations,
        merge_calibration_into_caps,
    )
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.models")
    if err:
        return err

    definition_id = request.path_params["definition_id"]
    existing = storage.get_model_definition(definition_id)
    if existing is None:
        return JSONResponse({"error": "Model definition not found"}, status_code=404)

    base_url = str(existing.get("base_url") or "").strip()
    if not base_url:
        return JSONResponse(
            {
                "separated": False,
                "suggested_threshold": None,
                "raw_scale": "",
                "relevant": [0.0, 0.0],
                "irrelevant": [0.0, 0.0],
                "applied": False,
                "error": "Model has no base_url (a reranker's base_url is its /rerank endpoint).",
            }
        )

    instruction = _global_rerank_instruction(request.app.state)
    stored_key, key_err = await _probe_model_key(str(existing.get("api_key") or ""))
    if key_err is not None:
        return key_err
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(90):
            cal, cal_err = await loop.run_in_executor(
                None,
                _run_rerank_calibration,
                base_url,
                str(existing.get("model") or ""),
                stored_key,
                instruction,
            )
    except TimeoutError:
        cal, cal_err = None, "calibration timed out"

    if cal is None:
        return JSONResponse(
            {
                "separated": False,
                "suggested_threshold": None,
                "raw_scale": "",
                "relevant": [0.0, 0.0],
                "irrelevant": [0.0, 0.0],
                "applied": False,
                "error": cal_err,
            }
        )

    # Merge the calibration fields into the stored capabilities JSON.
    #
    # ``capabilities`` is a GATED column on the model-definition write path
    # (its server_compat half selects the provider factory), yet this write
    # runs under admin.models: safe because merge_calibration_into_caps is
    # structurally confined to the probe-derived calibration keys and cannot
    # reach server_compat or carry request-controlled JSON (pinned:
    # test_calibrate_merge_confined_to_calibration_fields). ENFORCED, not
    # merely pinned (complete mediation on the column's second producer):
    # the merge is verified to have changed nothing outside its contract and
    # the write refused otherwise, so a future merge edit cannot smuggle a
    # gated change past the admin.mcp gate this endpoint deliberately lacks
    # (pinned: test_calibrate_refuses_merge_that_writes_out_of_band_keys).
    #
    # RE-READ the row at persist time, then write CONDITIONALLY: the probe
    # above holds no lock and can run for up to 90 seconds, so a capabilities
    # write landing in that window (an admin.mcp-gated PUT — the very writes
    # the gate protects) must survive this merge. The fresh read only NARROWS
    # the window; what closes it is the conditional persist
    # (``expected_capabilities``), where a write landing between read and
    # update misses the compare and the loop re-merges onto the newer value.
    # Bounded retries, so under sustained write pressure the calibration
    # yields with a 409 rather than last-writer-winning over a gated edit
    # (pinned: test_concurrent_capabilities_put_survives_calibrate and
    # test_calibrate_cas_retries_when_write_lands_between_reread_and_persist).
    persisted = False
    for _ in range(3):
        current = storage.get_model_definition(definition_id)
        if current is None:
            # The row was deleted while the probe ran; same not-found
            # classification as the head-of-handler check.
            return JSONResponse({"error": "Model definition not found"}, status_code=404)
        merged_caps = merge_calibration_into_caps(current.get("capabilities"), cal)
        violations = calibration_confinement_violations(
            current.get("capabilities"), merged_caps, cal
        )
        if violations:
            log.error(
                "model_calibrate.confinement_violation definition_id=%s keys=%s",
                definition_id,
                ",".join(violations),
            )
            return JSONResponse(
                {
                    "error": (
                        "calibration merge changed capabilities keys outside its "
                        f"contract ({', '.join(violations)}); write refused"
                    )
                },
                status_code=500,
            )
        if storage.update_model_definition(
            definition_id,
            capabilities=merged_caps,
            expected_capabilities=current.get("capabilities"),
        ):
            persisted = True
            break
    if not persisted:
        return JSONResponse(
            {
                "error": (
                    "capabilities changed concurrently on every persist attempt; "
                    "calibration not saved — retry once the edits settle"
                )
            },
            status_code=409,
        )

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "model_definition.calibrate",
        "model_definition",
        definition_id,
        {
            "separated": cal.separated,
            "suggested_threshold": cal.suggested_threshold,
            "raw_scale": cal.raw_scale,
        },
        ip,
    )

    await asyncio.to_thread(_refresh_coord_registry, request.app.state, storage)
    _emit_models_changed(request)

    # Same surfacing as the create/update twins: the calibration is stored,
    # but a keyless console's live registry may have refused to adopt it, or
    # its load skipped stored definitions.
    registry_warning = _coord_registry_warning(request.app.state)
    payload = {
        "separated": cal.separated,
        "suggested_threshold": cal.suggested_threshold,
        "raw_scale": cal.raw_scale,
        "relevant": [cal.relevant_min, cal.relevant_max],
        "irrelevant": [cal.irrelevant_min, cal.irrelevant_max],
        "applied": True,
        "error": "",
    }
    if registry_warning:
        payload["registry_warning"] = registry_warning
    return JSONResponse(payload)


async def admin_model_capabilities(request: Request) -> JSONResponse:
    """GET /v1/api/admin/model-capabilities — static capability lookup."""
    from turnstone.core.auth import require_permission
    from turnstone.core.providers import lookup_model_capabilities, static_model_capabilities

    err = require_permission(request, "admin.models")
    if err:
        return err

    provider = request.query_params.get("provider", "").strip()
    model = request.query_params.get("model", "").strip()

    if provider not in _MODEL_PROVIDERS:
        return JSONResponse({"error": f"Unknown provider: {provider!r}"}, status_code=400)
    if not model:
        return JSONResponse({"error": "model is required"}, status_code=400)

    caps = lookup_model_capabilities(provider, model)
    # An id with no row still runs on the provider's default row: return that
    # row for display, while ``known`` stays false so the form fills nothing in
    # from it.
    defaults = static_model_capabilities(provider, model) if caps is None else None
    return JSONResponse(
        {
            "model": model,
            "provider": provider,
            "known": caps is not None,
            "capabilities": caps or {},
            "defaults": defaults or {},
        }
    )


async def admin_effort_ladder(request: Request) -> JSONResponse:
    """POST /v1/api/admin/models/effort-ladder — knob→wire projection.

    Body: ``{"provider": ..., "model": ..., "capabilities": {...}}`` —
    capabilities are the (possibly unsaved) overrides from the model
    form, so the modal can annotate its effort select live while the
    operator edits thinking mode / effort param.  Pure computation; no
    stored state is read or written.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.providers.effort_ladder import effort_ladder_for_model

    err = require_permission(request, "admin.models")
    if err:
        return err

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        # json() happily parses null/arrays/strings — .get() on those
        # would 500 where the contract says 400.
        return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
    provider = str(body.get("provider") or "").strip()
    model = str(body.get("model") or "").strip()
    capabilities = body.get("capabilities")
    api_surface = str(body.get("api_surface") or "").strip()

    if provider not in _MODEL_PROVIDERS:
        return JSONResponse({"error": f"Unknown provider: {provider!r}"}, status_code=400)
    if not model:
        return JSONResponse({"error": "model is required"}, status_code=400)
    if capabilities is not None and not isinstance(capabilities, dict):
        return JSONResponse({"error": "capabilities must be an object"}, status_code=400)

    try:
        ladder = effort_ladder_for_model(
            provider, model, capabilities or {}, api_surface=api_surface
        )
    except Exception:
        # Garbage override values (wrong types for capability fields)
        # surface as a clean 400 rather than a 500 — the form's raw
        # JSON is operator-typed.  Log it: the same catch would
        # otherwise mask a genuine resolver bug as a silent 400.
        log.warning(
            "models.effort_ladder_resolve_failed provider=%s model=%s",
            provider,
            model,
            exc_info=True,
        )
        return JSONResponse({"error": "could not resolve capabilities"}, status_code=400)
    return JSONResponse({"provider": provider, "model": model, "ladder": ladder})


async def admin_known_models(request: Request) -> JSONResponse:
    """GET /v1/api/admin/model-capabilities/known — list known model name prefixes."""
    from turnstone.core.auth import require_permission
    from turnstone.core.providers import list_known_models

    err = require_permission(request, "admin.models")
    if err:
        return err

    provider = request.query_params.get("provider", "").strip()
    if provider not in _MODEL_PROVIDERS:
        return JSONResponse({"error": f"Unknown provider: {provider!r}"}, status_code=400)

    return JSONResponse({"provider": provider, "models": list_known_models(provider)})


# ---------------------------------------------------------------------------
# TLS endpoints
# ---------------------------------------------------------------------------


async def tls_ca_cert(request: Request) -> Response:
    """GET /v1/api/admin/tls/ca.pem — Download CA root certificate."""
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.settings")
    if err:
        return err
    mgr = getattr(request.app.state, "tls_manager", None)
    if mgr is None or not mgr.ca_initialized:
        return JSONResponse({"error": "TLS not enabled"}, status_code=404)
    return Response(
        content=mgr.get_root_cert_pem(),
        media_type="application/x-pem-file",
        headers={"Content-Disposition": "attachment; filename=turnstone-ca.pem"},
    )


# ---------------------------------------------------------------------------
# Admin: Prompt Policies (system message composition)
# ---------------------------------------------------------------------------


async def admin_list_prompt_policies(request: Request) -> JSONResponse:
    """GET /v1/api/admin/prompt-policies — list all prompt policies."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.prompt_policies")
    if err:
        return err

    policies = storage.list_prompt_policies()
    return JSONResponse({"policies": policies})


async def admin_create_prompt_policy(request: Request) -> JSONResponse:
    """POST /v1/api/admin/prompt-policies — create a prompt policy."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.prompt_policies")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:64]
    content = str(body.get("content", "")).strip()[:32768]
    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    if not content:
        return JSONResponse({"error": "content is required"}, status_code=400)

    try:
        priority = int(body.get("priority", 0))
    except (ValueError, TypeError):
        return JSONResponse({"error": "priority must be an integer"}, status_code=400)

    policy_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    storage.upsert_prompt_policy(
        {
            "policy_id": policy_id,
            "name": name,
            "content": content,
            "tool_gate": str(body.get("tool_gate", "")).strip(),
            "priority": priority,
            "enabled": bool(body.get("enabled", True)),
            "org_id": str(body.get("org_id", "")).strip(),
            "created_by": audit_uid,
        }
    )

    record_audit(
        storage,
        audit_uid,
        "prompt_policy.create",
        "prompt_policy",
        policy_id,
        {"name": name},
        ip,
    )

    return JSONResponse(storage.get_prompt_policy(policy_id) or {})


async def admin_get_prompt_policy(request: Request) -> JSONResponse:
    """GET /v1/api/admin/prompt-policies/{policy_id}."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.prompt_policies")
    if err:
        return err

    policy_id = request.path_params["policy_id"]
    policy = storage.get_prompt_policy(policy_id)
    if policy is None:
        return JSONResponse({"error": "Prompt policy not found"}, status_code=404)
    return JSONResponse(policy)


async def admin_update_prompt_policy(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/prompt-policies/{policy_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.prompt_policies")
    if err:
        return err

    policy_id = request.path_params["policy_id"]
    existing = storage.get_prompt_policy(policy_id)
    if existing is None:
        return JSONResponse({"error": "Prompt policy not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    update = dict(body)
    update["policy_id"] = policy_id
    if "name" in update:
        update["name"] = str(update["name"]).strip()[:64]
    if "priority" in update:
        try:
            update["priority"] = int(update["priority"])
        except (ValueError, TypeError):
            return JSONResponse({"error": "priority must be an integer"}, status_code=400)
    if "content" in update:
        update["content"] = str(update["content"]).strip()[:32768]
    if "tool_gate" in update:
        update["tool_gate"] = str(update["tool_gate"] or "").strip()
    if "enabled" in update:
        update["enabled"] = bool(update["enabled"])
    storage.upsert_prompt_policy(update)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "prompt_policy.update",
        "prompt_policy",
        policy_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse(storage.get_prompt_policy(policy_id) or {})


async def admin_delete_prompt_policy(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/prompt-policies/{policy_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.prompt_policies")
    if err:
        return err

    policy_id = request.path_params["policy_id"]
    existing = storage.get_prompt_policy(policy_id)
    if existing is None:
        return JSONResponse({"error": "Prompt policy not found"}, status_code=404)

    storage.delete_prompt_policy(policy_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "prompt_policy.delete",
        "prompt_policy",
        policy_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse({"status": "ok", "policy_id": policy_id})


# ---------------------------------------------------------------------------
# Admin: Personas (workstream capability/prompt templates)
# ---------------------------------------------------------------------------
# Authoring surface for the personas shelf.  Deliberately no DELETE handler:
# personas are archived (``enabled=false`` via PATCH), never hard-deleted, so
# a workstream's stamped provenance stays explicable forever.

_PERSONA_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_PERSONA_PROMPT_CAP = 32768  # same cap as prompt-policy content


def _parse_persona_body(body: dict[str, Any]) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Normalize the shared create/update persona fields.

    Returns ``(fields, None)`` on success or ``(None, 400-response)``.
    Only keys present in the body land in ``fields`` so PATCH stays
    partial; storage enforces the default-persona invariants.
    """
    fields: dict[str, Any] = {}
    if "display_name" in body:
        fields["display_name"] = str(body.get("display_name") or "").strip()[:128]
    if "description" in body:
        fields["description"] = str(body.get("description") or "").strip()[:1024]
    if "base_prompt" in body:
        prompt = body.get("base_prompt")
        if prompt is not None and not isinstance(prompt, str):
            return None, JSONResponse(
                {"error": "base_prompt must be a string or null"}, status_code=400
            )
        fields["base_prompt"] = prompt[:_PERSONA_PROMPT_CAP] if prompt else prompt
    if "tool_allowlist" in body:
        tools = body.get("tool_allowlist")
        if tools is not None and (
            not isinstance(tools, list) or not all(isinstance(t, str) for t in tools)
        ):
            return None, JSONResponse(
                {"error": "tool_allowlist must be a list of tool names or null"},
                status_code=400,
            )
        fields["tool_allowlist"] = tools
    if "applies_to_kinds" in body and body.get("applies_to_kinds") is not None:
        kinds = body.get("applies_to_kinds")
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            return None, JSONResponse(
                {"error": "applies_to_kinds must be a list of kinds"}, status_code=400
            )
        fields["applies_to_kinds"] = kinds
    # Explicit JSON null on a flag means "leave unchanged" (the
    # UpdatePersonaRequest schema types every flag as boolean|null) —
    # coercing null with bool() would silently archive a persona as a side
    # effect of an unrelated PATCH.
    for flag in ("mcp_enabled", "memory_enabled", "is_default", "enabled"):
        if flag in body and body.get(flag) is not None:
            fields[flag] = bool(body.get(flag))
    return fields, None


async def admin_list_personas(request: Request) -> JSONResponse:
    """GET /v1/api/admin/personas — all personas, archived included.

    Also carries ``tool_inventory``: the per-kind builtin tool names (plus
    the synthetic ``tool_search``) so the shelf's visibility checklist is
    derived from the server's authoritative sets instead of a hand-mirrored
    JS constant that drifts every time a tool ships.  A tool that only comes
    with another (``bash_output`` and ``kill_shell`` with ``bash``) is not a
    choice of its own, so it is not listed.
    """
    from turnstone.core.auth import require_permission
    from turnstone.core.personas import COMPANION_TOOL_NAMES
    from turnstone.core.tools import COORDINATOR_TOOLS, INTERACTIVE_TOOLS
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "persona.read")
    if err:
        return err

    def _names(tools: list[dict[str, Any]]) -> list[str]:
        # ``tool_search`` is synthetic (not a builtin) but listed because its
        # membership decides whether a visibility set is soft or hard.
        names = {t["function"]["name"] for t in tools} | {"tool_search"}
        return sorted(names - COMPANION_TOOL_NAMES)

    personas = await asyncio.to_thread(storage.list_personas, include_disabled=True)
    return JSONResponse(
        {
            "personas": personas,
            "tool_inventory": {
                "interactive": _names(INTERACTIVE_TOOLS),
                "coordinator": _names(COORDINATOR_TOOLS),
            },
        }
    )


async def admin_create_persona(request: Request) -> JSONResponse:
    """POST /v1/api/admin/personas — create a persona."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "persona.create")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:64]
    if not name or not _PERSONA_NAME_RE.match(name):
        return JSONResponse(
            {"error": "name is required (lowercase slug: a-z, 0-9, '-', '_')"},
            status_code=400,
        )
    fields, ferr = _parse_persona_body(body)
    if ferr is not None:
        return ferr
    assert fields is not None

    persona_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)
    fields.update(
        {
            "persona_id": persona_id,
            "name": name,
            # ``or ""`` guards explicit JSON null (str(None) would persist
            # the literal "None"); [:64] matches the org-handler caps.
            "org_id": str(body.get("org_id") or "").strip()[:64],
            "created_by": audit_uid,
        }
    )
    try:
        await asyncio.to_thread(storage.create_persona, fields)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    record_audit(
        storage,
        audit_uid,
        "persona.create",
        "persona",
        persona_id,
        {"name": name},
        ip,
    )

    return JSONResponse(await asyncio.to_thread(storage.get_persona, persona_id) or {})


async def admin_get_persona(request: Request) -> JSONResponse:
    """GET /v1/api/admin/personas/{persona_id}."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "persona.read")
    if err:
        return err

    persona = await asyncio.to_thread(storage.get_persona, request.path_params["persona_id"])
    if persona is None:
        return JSONResponse({"error": "Persona not found"}, status_code=404)
    return JSONResponse(persona)


async def admin_update_persona(request: Request) -> JSONResponse:
    """PATCH /v1/api/admin/personas/{persona_id} — edit / archive / default flip.

    Editing a persona NEVER touches existing workstreams: they run on the
    snapshot stamped at creation.
    """
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "persona.write")
    if err:
        return err

    import functools

    persona_id = request.path_params["persona_id"]
    existing = await asyncio.to_thread(storage.get_persona, persona_id)
    if existing is None:
        return JSONResponse({"error": "Persona not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    fields, ferr = _parse_persona_body(body)
    if ferr is not None:
        return ferr
    assert fields is not None
    if not fields:
        return JSONResponse({"error": "no editable fields in body"}, status_code=400)

    try:
        await asyncio.to_thread(functools.partial(storage.update_persona, persona_id, **fields))
    except ValueError as exc:
        # Storage-enforced invariants: default not archivable / must stay
        # single-kind / can't unset is_default directly / kinds validation.
        return JSONResponse({"error": str(exc)}, status_code=400)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "persona.update",
        "persona",
        persona_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return JSONResponse(await asyncio.to_thread(storage.get_persona, persona_id) or {})


# ---------------------------------------------------------------------------
# Admin: Judge (heuristic rules, output guard patterns, settings)
# ---------------------------------------------------------------------------

_JUDGE_RULE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_VALID_RISK_LEVELS = frozenset({"critical", "high", "medium", "low"})
_VALID_OG_RISK_LEVELS = frozenset({"high", "medium", "low"})  # no "critical" in output guard
_VALID_RECOMMENDATIONS = frozenset({"approve", "review", "deny"})
_VALID_TIERS = frozenset({"critical", "high", "medium", "low"})
_VALID_CATEGORIES = frozenset(
    {
        "prompt_injection",
        "credentials",
        "encoded_payloads",
        "adversarial_urls",
        "info_disclosure",
    }
)
_VALID_PATTERN_FLAGS = frozenset({"IGNORECASE", "MULTILINE", "DOTALL"})
_FLAG_NAME_RE = re.compile(r"^[a-z][a-z_]*$")


def _validate_regex_pattern(pattern: str, flags: int = 0) -> str | None:
    """Validate a regex pattern. Returns error message or None if valid.

    Compiles the pattern with the given flags, then probes against several
    test strings with a timeout to detect catastrophic backtracking.
    """
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        return f"Invalid regex: {exc}"

    # Probe against several string shapes to detect catastrophic backtracking.
    test_strings = ["a" * 1000, "b" * 30 + "!", "A1b2C3" * 100]

    def _probe() -> None:
        for s in test_strings:
            compiled.search(s)

    try:
        # Daemon worker: a catastrophically-backtracking regex must be
        # abandonable without pinning a non-daemon thread that would hang
        # interpreter exit (a ThreadPoolExecutor worker is joined at exit).
        # Budget is generous — a legitimately complex pattern can take a second
        # or two on the probe strings; only exponential blowup (which sails past
        # any few-second bound) should trip the catastrophic-backtracking guard.
        run_with_deadline(_probe, timeout=3.0, poll=0.1, thread_name="regex-redos-probe")
    except DeadlineExceededError:
        return "Regex appears to have catastrophic backtracking"
    except Exception:
        return "Regex caused an error during test"
    return None


# -- Judge settings ---------------------------------------------------------


async def admin_list_judge_settings(request: Request) -> JSONResponse:
    """GET /v1/api/admin/judge/settings — list judge settings with schema."""
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import SETTINGS, deserialize_value
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    stored = {r["key"]: r for r in storage.list_system_settings() if r.get("node_id", "") == ""}

    result: list[dict[str, Any]] = []
    for key, defn in sorted(SETTINGS.items()):
        if not key.startswith("judge."):
            continue
        row = stored.get(key)
        if row:
            try:
                val = deserialize_value(key, row["value"], clamp_range=True)
            except (ValueError, KeyError):
                val = row["value"]
            entry = {
                "key": key,
                "type": defn.type,
                "default": defn.default,
                "description": defn.description,
                "help": defn.help,
                "value": "***" if defn.is_secret else val,
                "source": "storage",
                "is_secret": defn.is_secret,
                "min_value": defn.min_value,
                "max_value": defn.max_value,
                "choices": defn.choices,
                "restart_required": defn.restart_required,
            }
        else:
            entry = {
                "key": key,
                "type": defn.type,
                "default": defn.default,
                "description": defn.description,
                "help": defn.help,
                "value": "***" if defn.is_secret else defn.default,
                "source": "default",
                "is_secret": defn.is_secret,
                "min_value": defn.min_value,
                "max_value": defn.max_value,
                "choices": defn.choices,
                "restart_required": defn.restart_required,
            }
        result.append(entry)
    return JSONResponse({"settings": result})


async def admin_update_judge_setting(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/judge/settings/{key} — update a judge setting."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import SETTINGS
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    key = request.path_params["key"]
    if not key.startswith("judge."):
        return JSONResponse({"error": "Only judge.* settings allowed"}, status_code=400)

    defn = SETTINGS.get(key)
    if defn is None:
        return JSONResponse({"error": f"Unknown setting: {key}"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    value = body.get("value")
    if value is None:
        return JSONResponse({"error": "value is required"}, status_code=400)

    # Use ConfigStore for validation and persistence
    config_store = getattr(request.app.state, "config_store", None)
    if config_store is None:
        return JSONResponse({"error": "ConfigStore not available"}, status_code=503)

    # Handle secret sentinel
    if defn.is_secret and value == "***":
        return JSONResponse({"status": "ok", "key": key, "value": "***"})

    audit_uid, ip = _audit_context(request)
    try:
        config_store.set(key, value, changed_by=audit_uid)
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    record_audit(
        storage,
        audit_uid,
        "setting.update",
        "setting",
        key,
        {"value": "***" if defn.is_secret else value},
        ip,
    )
    await _publish_config_change(request)
    if key in _MODEL_AFFECTING_SETTING_KEYS:
        _emit_models_changed(request)

    effective = config_store.get(key, defn.default)
    return JSONResponse(
        {"status": "ok", "key": key, "value": "***" if defn.is_secret else effective}
    )


async def admin_delete_judge_setting(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/judge/settings/{key} — reset a judge setting to default."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.settings_registry import SETTINGS
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    key = request.path_params["key"]
    if not key.startswith("judge."):
        return JSONResponse({"error": "Only judge.* settings allowed"}, status_code=400)

    defn = SETTINGS.get(key)
    if defn is None:
        return JSONResponse({"error": f"Unknown setting: {key}"}, status_code=404)

    config_store = getattr(request.app.state, "config_store", None)
    if config_store:
        config_store.delete(key)

    audit_uid, ip = _audit_context(request)
    record_audit(storage, audit_uid, "setting.delete", "setting", key, {}, ip)
    await _publish_config_change(request)
    if key in _MODEL_AFFECTING_SETTING_KEYS:
        _emit_models_changed(request)

    return JSONResponse({"status": "ok", "key": key, "default": defn.default})


# -- Heuristic rules -------------------------------------------------------


def _reload_judge_rules(request: Request) -> str | None:
    """Reload local rules, reporting invalid configuration without dropping the cache."""
    from turnstone.core.rule_registry import InvalidRuleConfigError, RuleRegistry

    registry = getattr(request.app.state, "rule_registry", None)
    try:
        if registry is not None:
            registry.reload()
        else:
            config_store = getattr(request.app.state, "config_store", None)
            if config_store is not None:
                request.app.state.rule_registry = RuleRegistry(storage=config_store.storage)
    except InvalidRuleConfigError as exc:
        log.warning("Failed to reload rule configuration: %s", exc)
        return str(exc)
    return None


async def _judge_write_response(
    request: Request, payload: dict[str, Any], *, status_code: int = 200
) -> JSONResponse:
    """Acknowledge a persisted edit even when other corrupt rules prevent its reload."""
    error = _reload_judge_rules(request)
    await _publish_config_change(request)
    if error:
        payload = {
            **payload,
            "warning": (
                f"Change saved, but rule configuration could not be loaded: {error}. "
                "Repair the rule before starting new sessions."
            ),
        }
    return JSONResponse(payload, status_code=status_code)


async def admin_list_heuristic_rules(request: Request) -> JSONResponse:
    """GET /v1/api/admin/judge/heuristic-rules — list merged heuristic rules."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    # Get DB rules
    db_rules = storage.list_heuristic_rules()

    # Get built-in rules
    from turnstone.core.judge import _HEURISTIC_RULES

    # Build merged list
    result: list[dict[str, Any]] = []

    # Start with DB rules
    seen_names: set[str] = set()
    for row in db_rules:
        name = row["name"]
        seen_names.add(name)
        entry = dict(row)
        if row.get("builtin"):
            entry["source"] = "builtin-overridden" if row.get("enabled") else "builtin-disabled"
        else:
            entry["source"] = "db"
        result.append(entry)

    # Add built-ins not overridden in DB
    import json as _json

    for rule in _HEURISTIC_RULES:
        if rule.name not in seen_names:
            result.append(
                {
                    "rule_id": "",
                    "name": rule.name,
                    "risk_level": rule.risk_level,
                    "confidence": rule.confidence,
                    "recommendation": rule.recommendation,
                    "tool_pattern": rule.tool_pattern,
                    "arg_patterns": _json.dumps(rule.arg_patterns),
                    "intent_template": rule.intent_template,
                    "reasoning_template": rule.reasoning_template,
                    "tier": rule.risk_level,
                    "priority": 0,
                    "builtin": True,
                    "enabled": True,
                    "source": "builtin",
                    "created_by": "",
                    "created": "",
                    "updated": "",
                }
            )

    return JSONResponse({"rules": result})


async def admin_create_heuristic_rule(request: Request) -> JSONResponse:
    """POST /v1/api/admin/judge/heuristic-rules — create a heuristic rule."""
    import json as _json
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:64]
    if not name or not _JUDGE_RULE_NAME_RE.match(name):
        return JSONResponse(
            {"error": "name must match [a-z][a-z0-9_-]* (max 64 chars)"},
            status_code=400,
        )

    # Check uniqueness
    if storage.get_heuristic_rule_by_name(name):
        return JSONResponse({"error": f"Rule with name '{name}' already exists"}, status_code=409)

    risk_level = str(body.get("risk_level", "medium"))
    if risk_level not in _VALID_RISK_LEVELS:
        return JSONResponse(
            {"error": f"risk_level must be one of {sorted(_VALID_RISK_LEVELS)}"}, status_code=400
        )

    recommendation = str(body.get("recommendation", "review"))
    if recommendation not in _VALID_RECOMMENDATIONS:
        return JSONResponse(
            {"error": f"recommendation must be one of {sorted(_VALID_RECOMMENDATIONS)}"},
            status_code=400,
        )

    tier = str(body.get("tier", risk_level))
    if tier not in _VALID_TIERS:
        return JSONResponse(
            {"error": f"tier must be one of {sorted(_VALID_TIERS)}"}, status_code=400
        )

    try:
        confidence = float(body.get("confidence", 0.7))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError
    except (ValueError, TypeError):
        return JSONResponse(
            {"error": "confidence must be a float between 0.0 and 1.0"}, status_code=400
        )

    tool_pattern = str(body.get("tool_pattern", "*"))
    if not tool_pattern:
        return JSONResponse({"error": "tool_pattern is required"}, status_code=400)

    # Validate arg_patterns
    arg_patterns = body.get("arg_patterns", [])
    if isinstance(arg_patterns, str):
        try:
            arg_patterns = _json.loads(arg_patterns)
        except (ValueError, RecursionError):
            return JSONResponse({"error": "arg_patterns must be a JSON array"}, status_code=400)
    if not isinstance(arg_patterns, list):
        return JSONResponse({"error": "arg_patterns must be a list"}, status_code=400)
    for i, pat in enumerate(arg_patterns):
        if not isinstance(pat, str):
            return JSONResponse({"error": f"arg_patterns[{i}] must be a string"}, status_code=400)
        err_msg = _validate_regex_pattern(pat)
        if err_msg:
            return JSONResponse({"error": f"arg_patterns[{i}]: {err_msg}"}, status_code=400)

    try:
        priority = int(body.get("priority", 0))
    except (ValueError, TypeError):
        return JSONResponse({"error": "priority must be an integer"}, status_code=400)

    rule_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    storage.create_heuristic_rule(
        rule_id=rule_id,
        name=name,
        risk_level=risk_level,
        confidence=confidence,
        recommendation=recommendation,
        tool_pattern=tool_pattern,
        arg_patterns=_json.dumps(arg_patterns),
        intent_template=str(body.get("intent_template", "")),
        reasoning_template=str(body.get("reasoning_template", "")),
        tier=tier,
        priority=priority,
        builtin=bool(body.get("builtin", False)),
        enabled=bool(body.get("enabled", True)),
        created_by=audit_uid,
    )

    record_audit(
        storage, audit_uid, "heuristic_rule.create", "heuristic_rule", rule_id, {"name": name}, ip
    )

    return await _judge_write_response(
        request, storage.get_heuristic_rule(rule_id) or {}, status_code=201
    )


async def admin_get_heuristic_rule(request: Request) -> JSONResponse:
    """GET /v1/api/admin/judge/heuristic-rules/{rule_id}."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    rule_id = request.path_params["rule_id"]
    rule = storage.get_heuristic_rule(rule_id)
    if rule is None:
        return JSONResponse({"error": "Heuristic rule not found"}, status_code=404)
    return JSONResponse(rule)


async def admin_update_heuristic_rule(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/judge/heuristic-rules/{rule_id}."""
    import json as _json

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    rule_id = request.path_params["rule_id"]
    existing = storage.get_heuristic_rule(rule_id)
    if existing is None:
        return JSONResponse({"error": "Heuristic rule not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    fields: dict[str, Any] = {}

    if "name" in body:
        name = str(body["name"]).strip()[:64]
        if not _JUDGE_RULE_NAME_RE.match(name):
            return JSONResponse({"error": "name must match [a-z][a-z0-9_-]*"}, status_code=400)
        existing_by_name = storage.get_heuristic_rule_by_name(name)
        if existing_by_name and existing_by_name.get("rule_id") != rule_id:
            return JSONResponse(
                {"error": f"Rule with name '{name}' already exists"}, status_code=409
            )
        fields["name"] = name

    if "risk_level" in body:
        if body["risk_level"] not in _VALID_RISK_LEVELS:
            return JSONResponse(
                {"error": f"risk_level must be one of {sorted(_VALID_RISK_LEVELS)}"},
                status_code=400,
            )
        fields["risk_level"] = body["risk_level"]

    if "recommendation" in body:
        if body["recommendation"] not in _VALID_RECOMMENDATIONS:
            return JSONResponse(
                {"error": f"recommendation must be one of {sorted(_VALID_RECOMMENDATIONS)}"},
                status_code=400,
            )
        fields["recommendation"] = body["recommendation"]

    if "tier" in body:
        if body["tier"] not in _VALID_TIERS:
            return JSONResponse(
                {"error": f"tier must be one of {sorted(_VALID_TIERS)}"}, status_code=400
            )
        fields["tier"] = body["tier"]

    if "confidence" in body:
        try:
            conf = float(body["confidence"])
            if not 0.0 <= conf <= 1.0:
                raise ValueError
            fields["confidence"] = conf
        except (ValueError, TypeError):
            return JSONResponse({"error": "confidence must be 0.0-1.0"}, status_code=400)

    if "tool_pattern" in body:
        fields["tool_pattern"] = str(body["tool_pattern"])

    if "arg_patterns" in body:
        ap = body["arg_patterns"]
        if isinstance(ap, str):
            try:
                ap = _json.loads(ap)
            except (ValueError, RecursionError):
                return JSONResponse({"error": "arg_patterns must be a JSON array"}, status_code=400)
        if not isinstance(ap, list):
            return JSONResponse({"error": "arg_patterns must be a list"}, status_code=400)
        for i, pat in enumerate(ap):
            if not isinstance(pat, str):
                return JSONResponse(
                    {"error": f"arg_patterns[{i}] must be a string"}, status_code=400
                )
            err_msg = _validate_regex_pattern(pat)
            if err_msg:
                return JSONResponse({"error": f"arg_patterns[{i}]: {err_msg}"}, status_code=400)
        fields["arg_patterns"] = _json.dumps(ap)

    if "intent_template" in body:
        fields["intent_template"] = str(body["intent_template"])
    if "reasoning_template" in body:
        fields["reasoning_template"] = str(body["reasoning_template"])
    if "priority" in body:
        try:
            fields["priority"] = int(body["priority"])
        except (ValueError, TypeError):
            return JSONResponse({"error": "priority must be an integer"}, status_code=400)
    if "builtin" in body:
        fields["builtin"] = bool(body["builtin"])
    if "enabled" in body:
        fields["enabled"] = bool(body["enabled"])

    if fields:
        storage.update_heuristic_rule(rule_id, **fields)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "heuristic_rule.update",
        "heuristic_rule",
        rule_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return await _judge_write_response(request, storage.get_heuristic_rule(rule_id) or {})


async def admin_delete_heuristic_rule(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/judge/heuristic-rules/{rule_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    rule_id = request.path_params["rule_id"]
    existing = storage.get_heuristic_rule(rule_id)
    if existing is None:
        return JSONResponse({"error": "Heuristic rule not found"}, status_code=404)

    storage.delete_heuristic_rule(rule_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "heuristic_rule.delete",
        "heuristic_rule",
        rule_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return await _judge_write_response(request, {"status": "ok", "rule_id": rule_id})


# -- Output guard patterns --------------------------------------------------


async def admin_list_output_guard_patterns(request: Request) -> JSONResponse:
    """GET /v1/api/admin/judge/output-guard-patterns — list merged output guard patterns."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    # Get DB patterns
    db_patterns = storage.list_output_guard_patterns()

    # Get built-in patterns
    from turnstone.core.output_guard import _BUILTIN_OG_PATTERNS

    # Build merged list
    result: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for row in db_patterns:
        name = row["name"]
        seen_names.add(name)
        entry = dict(row)
        if row.get("builtin"):
            entry["source"] = "builtin-overridden" if row.get("enabled") else "builtin-disabled"
        else:
            entry["source"] = "db"
        result.append(entry)

    # Add built-ins not overridden in DB
    import re as _re

    _flags_reverse = {
        _re.IGNORECASE: "IGNORECASE",
        _re.MULTILINE: "MULTILINE",
        _re.DOTALL: "DOTALL",
    }
    for pat in _BUILTIN_OG_PATTERNS:
        if pat.name not in seen_names:
            # Derive pattern_flags from compiled regex so overrides preserve them
            pf = ",".join(n for f, n in _flags_reverse.items() if pat.compiled.flags & f)
            result.append(
                {
                    "pattern_id": "",
                    "name": pat.name,
                    "category": pat.category,
                    "risk_level": pat.risk_level,
                    "pattern": pat.compiled.pattern,
                    "pattern_flags": pf,
                    "flag_name": pat.flag_name,
                    "annotation": pat.annotation,
                    "is_credential": pat.is_credential,
                    "redact_label": pat.redact_label,
                    "priority": pat.priority,
                    "builtin": True,
                    "enabled": True,
                    "source": "builtin",
                    "created_by": "",
                    "created": "",
                    "updated": "",
                }
            )

    return JSONResponse({"patterns": result})


async def admin_create_output_guard_pattern(request: Request) -> JSONResponse:
    """POST /v1/api/admin/judge/output-guard-patterns — create an output guard pattern."""
    import uuid

    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    name = str(body.get("name", "")).strip()[:64]
    if not name or not _JUDGE_RULE_NAME_RE.match(name):
        return JSONResponse(
            {"error": "name must match [a-z][a-z0-9_-]* (max 64 chars)"},
            status_code=400,
        )

    # Check uniqueness
    if storage.get_output_guard_pattern_by_name(name):
        return JSONResponse(
            {"error": f"Pattern with name '{name}' already exists"}, status_code=409
        )

    # Validate pattern_flags first (needed for pattern validation)
    pattern_flags_raw = body.get("pattern_flags", "")
    if isinstance(pattern_flags_raw, list):
        pattern_flags_list = pattern_flags_raw
    elif isinstance(pattern_flags_raw, str) and pattern_flags_raw:
        pattern_flags_list = [f.strip() for f in pattern_flags_raw.split(",") if f.strip()]
    else:
        pattern_flags_list = []
    re_flags = 0
    for flag in pattern_flags_list:
        if flag not in _VALID_PATTERN_FLAGS:
            return JSONResponse(
                {
                    "error": f"Invalid pattern_flag '{flag}'; must be one of {sorted(_VALID_PATTERN_FLAGS)}"
                },
                status_code=400,
            )
        re_flags |= {"IGNORECASE": re.IGNORECASE, "MULTILINE": re.MULTILINE, "DOTALL": re.DOTALL}[
            flag
        ]
    pattern_flags = ",".join(pattern_flags_list)

    pattern = str(body.get("pattern", ""))
    if not pattern:
        return JSONResponse({"error": "pattern is required"}, status_code=400)
    err_msg = _validate_regex_pattern(pattern, re_flags)
    if err_msg:
        return JSONResponse({"error": err_msg}, status_code=400)

    category = str(body.get("category", ""))
    if category not in _VALID_CATEGORIES:
        return JSONResponse(
            {"error": f"category must be one of {sorted(_VALID_CATEGORIES)}"}, status_code=400
        )

    risk_level = str(body.get("risk_level", "medium"))
    if risk_level not in _VALID_OG_RISK_LEVELS:
        return JSONResponse(
            {"error": f"risk_level must be one of {sorted(_VALID_OG_RISK_LEVELS)}"},
            status_code=400,
        )

    flag_name = str(body.get("flag_name", ""))
    if not flag_name or not _FLAG_NAME_RE.match(flag_name):
        return JSONResponse({"error": "flag_name must match [a-z][a-z_]*"}, status_code=400)

    annotation = str(body.get("annotation", ""))

    is_credential = bool(body.get("is_credential", False))
    redact_label = str(body.get("redact_label", ""))
    if is_credential and not redact_label:
        return JSONResponse(
            {"error": "redact_label is required when is_credential is true"}, status_code=400
        )

    try:
        priority = int(body.get("priority", 0))
    except (ValueError, TypeError):
        return JSONResponse({"error": "priority must be an integer"}, status_code=400)

    pattern_id = uuid.uuid4().hex
    audit_uid, ip = _audit_context(request)

    storage.create_output_guard_pattern(
        pattern_id=pattern_id,
        name=name,
        category=category,
        risk_level=risk_level,
        pattern=pattern,
        flag_name=flag_name,
        annotation=annotation,
        pattern_flags=pattern_flags,
        is_credential=is_credential,
        redact_label=redact_label,
        priority=priority,
        builtin=bool(body.get("builtin", False)),
        enabled=bool(body.get("enabled", True)),
        created_by=audit_uid,
    )

    record_audit(
        storage,
        audit_uid,
        "output_guard_pattern.create",
        "output_guard_pattern",
        pattern_id,
        {"name": name},
        ip,
    )

    return await _judge_write_response(
        request, storage.get_output_guard_pattern(pattern_id) or {}, status_code=201
    )


async def admin_get_output_guard_pattern(request: Request) -> JSONResponse:
    """GET /v1/api/admin/judge/output-guard-patterns/{pattern_id}."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    pattern_id = request.path_params["pattern_id"]
    pattern = storage.get_output_guard_pattern(pattern_id)
    if pattern is None:
        return JSONResponse({"error": "Output guard pattern not found"}, status_code=404)
    return JSONResponse(pattern)


async def admin_update_output_guard_pattern(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/judge/output-guard-patterns/{pattern_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    pattern_id = request.path_params["pattern_id"]
    existing = storage.get_output_guard_pattern(pattern_id)
    if existing is None:
        return JSONResponse({"error": "Output guard pattern not found"}, status_code=404)

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    fields: dict[str, Any] = {}

    if "name" in body:
        name = str(body["name"]).strip()[:64]
        if not _JUDGE_RULE_NAME_RE.match(name):
            return JSONResponse({"error": "name must match [a-z][a-z0-9_-]*"}, status_code=400)
        existing_by_name = storage.get_output_guard_pattern_by_name(name)
        if existing_by_name and existing_by_name.get("pattern_id") != pattern_id:
            return JSONResponse(
                {"error": f"Pattern with name '{name}' already exists"}, status_code=409
            )
        fields["name"] = name

    # Resolve pattern_flags first (needed for pattern validation)
    re_flags = 0
    if "pattern_flags" in body:
        pf_raw = body["pattern_flags"]
        if isinstance(pf_raw, list):
            pf_list = pf_raw
        elif isinstance(pf_raw, str) and pf_raw:
            pf_list = [f.strip() for f in pf_raw.split(",") if f.strip()]
        else:
            pf_list = []
        for flag in pf_list:
            if flag not in _VALID_PATTERN_FLAGS:
                return JSONResponse(
                    {
                        "error": f"Invalid pattern_flag '{flag}'; must be one of {sorted(_VALID_PATTERN_FLAGS)}"
                    },
                    status_code=400,
                )
        for flag in pf_list:
            re_flags |= {
                "IGNORECASE": re.IGNORECASE,
                "MULTILINE": re.MULTILINE,
                "DOTALL": re.DOTALL,
            }[flag]
        fields["pattern_flags"] = ",".join(pf_list)

    if "pattern" in body:
        pattern = str(body["pattern"])
        err_msg = _validate_regex_pattern(pattern, re_flags)
        if err_msg:
            return JSONResponse({"error": err_msg}, status_code=400)
        fields["pattern"] = pattern

    if "category" in body:
        if body["category"] not in _VALID_CATEGORIES:
            return JSONResponse(
                {"error": f"category must be one of {sorted(_VALID_CATEGORIES)}"}, status_code=400
            )
        fields["category"] = body["category"]

    if "risk_level" in body:
        if body["risk_level"] not in _VALID_OG_RISK_LEVELS:
            return JSONResponse(
                {"error": f"risk_level must be one of {sorted(_VALID_OG_RISK_LEVELS)}"},
                status_code=400,
            )
        fields["risk_level"] = body["risk_level"]

    if "flag_name" in body:
        fn = str(body["flag_name"])
        if not _FLAG_NAME_RE.match(fn):
            return JSONResponse({"error": "flag_name must match [a-z][a-z_]*"}, status_code=400)
        fields["flag_name"] = fn

    if "annotation" in body:
        fields["annotation"] = str(body["annotation"])

    if "is_credential" in body:
        fields["is_credential"] = bool(body["is_credential"])
    if "redact_label" in body:
        fields["redact_label"] = str(body["redact_label"])

    # Cross-field validation: is_credential requires redact_label
    final_is_cred = fields.get("is_credential", existing.get("is_credential", False))
    final_redact = fields.get("redact_label", existing.get("redact_label", ""))
    if final_is_cred and not final_redact:
        return JSONResponse(
            {"error": "redact_label is required when is_credential is true"}, status_code=400
        )

    if "priority" in body:
        try:
            fields["priority"] = int(body["priority"])
        except (ValueError, TypeError):
            return JSONResponse({"error": "priority must be an integer"}, status_code=400)
    if "builtin" in body:
        fields["builtin"] = bool(body["builtin"])
    if "enabled" in body:
        fields["enabled"] = bool(body["enabled"])

    if fields:
        storage.update_output_guard_pattern(pattern_id, **fields)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "output_guard_pattern.update",
        "output_guard_pattern",
        pattern_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return await _judge_write_response(request, storage.get_output_guard_pattern(pattern_id) or {})


async def admin_delete_output_guard_pattern(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/judge/output-guard-patterns/{pattern_id}."""
    from turnstone.core.audit import record_audit
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    storage, err = require_storage_or_503(request)
    if err:
        return err
    err = require_permission(request, "admin.judge")
    if err:
        return err

    pattern_id = request.path_params["pattern_id"]
    existing = storage.get_output_guard_pattern(pattern_id)
    if existing is None:
        return JSONResponse({"error": "Output guard pattern not found"}, status_code=404)

    storage.delete_output_guard_pattern(pattern_id)

    audit_uid, ip = _audit_context(request)
    record_audit(
        storage,
        audit_uid,
        "output_guard_pattern.delete",
        "output_guard_pattern",
        pattern_id,
        {"name": existing.get("name", "")},
        ip,
    )

    return await _judge_write_response(request, {"status": "ok", "pattern_id": pattern_id})


# -- Judge utility endpoints ------------------------------------------------


async def admin_judge_reload(request: Request) -> JSONResponse:
    """POST /v1/api/admin/judge/reload — reload rule registry on all nodes."""
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.judge")
    if err:
        return err

    error = _reload_judge_rules(request)
    if error:
        return JSONResponse({"error": error}, status_code=409)

    await _publish_config_change(request)
    return JSONResponse({"status": "ok"})


async def admin_validate_regex(request: Request) -> JSONResponse:
    """POST /v1/api/admin/judge/validate-regex — test-compile a regex."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400

    err = require_permission(request, "admin.judge")
    if err:
        return err

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    pattern = str(body.get("pattern", ""))
    if not pattern:
        return JSONResponse({"error": "pattern is required"}, status_code=400)

    err_msg = _validate_regex_pattern(pattern)
    if err_msg:
        return JSONResponse({"valid": False, "error": err_msg})
    return JSONResponse({"valid": True})


def _validate_node_id(node_id: str) -> JSONResponse | None:
    """Return an error response if node_id is invalid, else None."""
    if not node_id or len(node_id) > 256 or not _VALID_NODE_ID.match(node_id):
        return JSONResponse({"error": "Invalid node ID"}, status_code=400)
    return None


async def admin_get_all_node_metadata(request: Request) -> JSONResponse:
    """GET /v1/api/admin/node-metadata — metadata for all nodes."""
    import json as _anm_json

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    err = require_permission(request, "admin.nodes")
    if err:
        return err
    storage, serr = require_storage_or_503(request)
    if serr:
        return serr
    all_meta = storage.get_all_node_metadata()
    result: dict[str, list[dict[str, Any]]] = {}
    for nid, rows in all_meta.items():
        entries = []
        for r in rows:
            try:
                val = _anm_json.loads(r["value"])
            except (ValueError, TypeError, RecursionError):
                val = r["value"]
            entries.append({"key": r["key"], "value": val, "source": r["source"]})
        result[nid] = entries
    return JSONResponse({"nodes": result})


async def admin_get_node_metadata(request: Request) -> JSONResponse:
    """GET /v1/api/admin/nodes/{node_id}/metadata — all metadata for a node."""
    import json as _nm_json

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    err = require_permission(request, "admin.nodes")
    if err:
        return err
    node_id = request.path_params["node_id"]
    nv = _validate_node_id(node_id)
    if nv:
        return nv
    storage, serr = require_storage_or_503(request)
    if serr:
        return serr
    rows = storage.get_node_metadata(node_id)
    metadata = []
    for r in rows:
        try:
            val = _nm_json.loads(r["value"])
        except (ValueError, TypeError, RecursionError):
            val = r["value"]
        metadata.append({"key": r["key"], "value": val, "source": r["source"]})
    return JSONResponse({"node_id": node_id, "metadata": metadata})


async def admin_set_node_metadata(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/nodes/{node_id}/metadata — bulk set user metadata."""
    import json as _nm_json

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    err = require_permission(request, "admin.nodes")
    if err:
        return err
    node_id = request.path_params["node_id"]
    nv = _validate_node_id(node_id)
    if nv:
        return nv
    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    entries = body.get("entries", [])
    if not entries:
        return JSONResponse({"error": "No entries provided"}, status_code=400)

    storage, serr = require_storage_or_503(request)
    if serr:
        return serr

    # Validate entries
    existing = {r["key"]: r["source"] for r in storage.get_node_metadata(node_id)}
    for e in entries:
        key = e.get("key", "")
        if not key:
            return JSONResponse({"error": "Empty key"}, status_code=400)
        if len(key) > 128:
            return JSONResponse(
                {"error": f"Key too long (max 128): {key[:32]}..."}, status_code=400
            )
        if "value" not in e:
            return JSONResponse({"error": f"Missing value for key: {key}"}, status_code=400)
        if existing.get(key) == "auto":
            return JSONResponse(
                {"error": f"Cannot overwrite auto-populated key: {key}"},
                status_code=400,
            )

    bulk = [(e["key"], _nm_json.dumps(e["value"]), "user") for e in entries]
    storage.set_node_metadata_bulk(node_id, bulk)
    return JSONResponse({"ok": True, "count": len(bulk)})


async def admin_set_node_metadata_key(request: Request) -> JSONResponse:
    """PUT /v1/api/admin/nodes/{node_id}/metadata/{key} — set single key."""
    import json as _nm_json

    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import read_json_or_400, require_storage_or_503

    err = require_permission(request, "admin.nodes")
    if err:
        return err
    node_id = request.path_params["node_id"]
    nv = _validate_node_id(node_id)
    if nv:
        return nv
    key = request.path_params["key"]
    if not key:
        return JSONResponse({"error": "Empty key"}, status_code=400)
    if len(key) > 128:
        return JSONResponse({"error": "Key too long (max 128)"}, status_code=400)

    storage, serr = require_storage_or_503(request)
    if serr:
        return serr
    existing = storage.get_node_metadata(node_id)
    for r in existing:
        if r["key"] == key and r["source"] == "auto":
            return JSONResponse(
                {"error": f"Cannot overwrite auto-populated key: {key}"},
                status_code=400,
            )

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body
    if "value" not in body:
        return JSONResponse({"error": "Missing value"}, status_code=400)
    storage.set_node_metadata(node_id, key, _nm_json.dumps(body["value"]), source="user")
    return JSONResponse({"ok": True})


async def admin_delete_node_metadata_key(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/nodes/{node_id}/metadata/{key} — delete single key."""
    from turnstone.core.auth import require_permission
    from turnstone.core.web_helpers import require_storage_or_503

    err = require_permission(request, "admin.nodes")
    if err:
        return err
    node_id = request.path_params["node_id"]
    nv = _validate_node_id(node_id)
    if nv:
        return nv
    key = request.path_params["key"]
    if not key:
        return JSONResponse({"error": "Empty key"}, status_code=400)

    storage, serr = require_storage_or_503(request)
    if serr:
        return serr
    existing = storage.get_node_metadata(node_id)
    for r in existing:
        if r["key"] == key and r["source"] == "auto":
            return JSONResponse(
                {"error": f"Cannot delete auto-populated key: {key}"},
                status_code=400,
            )

    deleted = storage.delete_node_metadata(node_id, key)
    if not deleted:
        return JSONResponse({"error": "Key not found"}, status_code=404)
    return JSONResponse({"ok": True})


async def tls_ca_status(request: Request) -> JSONResponse:
    """GET /v1/api/admin/tls/ca — CA status."""
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.settings")
    if err:
        return err
    mgr = getattr(request.app.state, "tls_manager", None)
    if mgr is None or not mgr.ca_initialized:
        return JSONResponse({"enabled": False})
    from turnstone.console.tls import _CA_CN

    certs = mgr.list_certs()
    return JSONResponse(
        {
            "enabled": True,
            "ca_cn": _CA_CN,
            "cert_count": len(certs),
            "certs": [
                {
                    "domain": c.domain,
                    "issued_at": c.issued_at.isoformat(),
                    "expires_at": c.expires_at.isoformat(),
                }
                for c in certs
            ],
        },
    )


async def tls_list_certs(request: Request) -> JSONResponse:
    """GET /v1/api/admin/tls/certs — List managed certificates."""
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.settings")
    if err:
        return err
    mgr = getattr(request.app.state, "tls_manager", None)
    if mgr is None or not mgr.ca_initialized:
        return JSONResponse({"certs": []})
    certs = mgr.list_certs()
    return JSONResponse(
        {
            "certs": [
                {
                    "domain": c.domain,
                    "domains": list(c.domains),
                    "issued_at": c.issued_at.isoformat(),
                    "expires_at": c.expires_at.isoformat(),
                    "renewable": mgr.can_renew_cert(c.domain),
                    "deletable": mgr.can_delete_cert(c.domain),
                }
                for c in certs
            ],
        },
    )


async def tls_renew_cert(request: Request) -> JSONResponse:
    """POST /v1/api/admin/tls/certs/{domain}/renew — Force cert renewal."""
    from turnstone.console.tls import CertificateNotLocallyManagedError
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.settings")
    if err:
        return err
    mgr = getattr(request.app.state, "tls_manager", None)
    if mgr is None or not mgr.ca_initialized:
        return JSONResponse({"error": "TLS not enabled"}, status_code=404)
    domain = request.path_params["domain"]
    try:
        bundle = mgr.renew_cert(domain)
        return JSONResponse(
            {
                "domain": bundle.domain,
                "issued_at": bundle.issued_at.isoformat(),
                "expires_at": bundle.expires_at.isoformat(),
            },
        )
    except CertificateNotLocallyManagedError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


async def tls_delete_cert(request: Request) -> JSONResponse:
    """DELETE /v1/api/admin/tls/certs/{domain} — Delete a certificate."""
    from turnstone.console.tls import CertificateNotLocallyManagedError
    from turnstone.core.auth import require_permission

    err = require_permission(request, "admin.settings")
    if err:
        return err
    mgr = getattr(request.app.state, "tls_manager", None)
    if mgr is None or not mgr.ca_initialized:
        return JSONResponse({"error": "TLS not enabled"}, status_code=404)
    domain = request.path_params["domain"]
    try:
        deleted = mgr.delete_cert(domain)
    except CertificateNotLocallyManagedError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    if not deleted:
        return JSONResponse({"error": f"No cert for {domain}"}, status_code=404)
    return JSONResponse({"deleted": domain})


# ---------------------------------------------------------------------------
# ConfigStore env seeding
# ---------------------------------------------------------------------------


def _seed_config_from_env(config_store: Any, storage: Any) -> None:
    """Seed ConfigStore settings from environment variables.

    Checks for ``TURNSTONE_{SECTION}_{KEY}`` env vars and writes them
    to ConfigStore if they aren't already set. This allows container
    deployments to configure settings before the admin UI is available.

    Only seeds known settings from the registry to avoid storing garbage.
    Uses config_store.set() for proper validation, serialization, and
    cache invalidation.

    An empty value counts as unset, as a Compose ``${X:-}`` passthrough of an
    unset variable gives. Every other value is checked before anything is
    written: one its setting refuses is logged and the console exits with
    nothing seeded, so a mistyped value never leaves its setting at the
    default. A storage error while seeding is logged with its key and exits
    too. A value shadowed by a ``console-startup`` row (#1413) is reported,
    since the operator set the variable to change it.
    """
    from turnstone.core.settings_registry import SETTINGS, serialize_value, validate_value
    from turnstone.core.storage import storage_errors

    seeds: list[tuple[str, str, str, str]] = []
    refused = False
    for key in SETTINGS:
        env_name = "TURNSTONE_" + key.replace(".", "_").upper()
        env_val = os.environ.get(env_name)
        if env_val is None or not env_val.strip():
            continue
        try:
            seeds.append((key, env_name, env_val, serialize_value(validate_value(key, env_val))))
        except ValueError as exc:
            log.error("config.seed_refused: %s from %s: %s", key, env_name, exc)
            refused = True
    if refused:
        raise SystemExit(1)
    for key, env_name, env_val, serialized in seeds:
        # Only seed if not already stored (check raw storage to avoid
        # config_store cache, which may not reflect DB state yet)
        try:
            existing = storage.get_system_setting(key)
            if existing is None:
                config_store.set(key, env_val, changed_by="env")
        except storage_errors() as exc:
            log.error("config.seed_failed: %s from %s: %s", key, env_name, exc)
            raise SystemExit(1) from exc
        if existing is None:
            log.info("config.seeded_from_env: %s from %s", key, env_name)
        elif (
            existing.get("changed_by") == "console-startup" and existing.get("value") != serialized
        ):
            log.warning(
                "config.env_ignored: %s is stored as %s, so %s is not applied; reset %s in the "
                "Settings tab to apply it",
                key,
                existing.get("value"),
                env_name,
                key,
            )


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    collector: ClusterCollector,
    jwt_secret: str = "",
    auth_storage: Any = None,
    proxy_token_mgr: Any = None,
    cors_origins: list[str] | None = None,
    tls_manager: Any = None,
    console_url: str = "",
    router: ConsoleRouter | None = None,
    console_metrics: ConsoleMetrics | None = None,
    notify_dispatcher: Any = None,
) -> Starlette:
    """Build the Starlette ASGI application for the console dashboard."""
    _spec = build_console_spec()
    _openapi_handler = make_openapi_handler(_spec)
    _docs_handler = make_docs_handler()

    # Coord workstream HTTP tree mounts under the unified
    # ``/api/workstreams/`` shape. Lifted handlers (e.g. ``approve``,
    # ``close``) capture the kind-specific ``SessionEndpointConfig``
    # via the factory closure. Per-kind handlers (``coordinator_*``)
    # still look the coord manager up via ``request.app.state.coord_mgr``
    # at request time because the manager is built in the lifespan,
    # after this app construction; future verb lifts carry that lookup
    # into the config callable.
    def _coord_attachment_owner(
        request: Request, ws_id: str, mgr: Any
    ) -> tuple[str, JSONResponse | None]:
        """Resolve the attachment owner for a coord ws_id.

        Kind-strict — only resolves through ``coord_mgr.get(ws_id)``
        and DOES NOT fall back to storage. This keeps an
        ``admin.coordinator``-scoped caller from reading or mutating
        attachments on **interactive** workstreams via the coord
        attachment endpoints: the storage row for an interactive ws
        would otherwise resolve cleanly through the generic
        ``get_workstream_owner`` storage call (which doesn't filter
        by kind), granting cross-kind access. Persisted-but-not-loaded
        coordinators must be ``open``ed before they can accept
        attachment operations.
        """
        from turnstone.core.auth import WorkstreamProjectVisibility
        from turnstone.core.web_helpers import auth_user_id

        ws = mgr.get(ws_id)
        if ws is None:
            return "", JSONResponse({"error": "coordinator not found"}, status_code=404)
        # Private-project tenancy: a coordinator attached to a private project
        # serves attachments only to its members — admin.coordinator gates the
        # surface, not the tenancy. 404-mask non-members like the other verbs.
        # Use the request's configured storage (not the global registry) so the
        # visibility decision can't be evaluated against the wrong DB.
        storage = getattr(request.app.state, "auth_storage", None)
        if storage is None:
            return "", JSONResponse({"error": "coordinator not found"}, status_code=404)
        visibility = WorkstreamProjectVisibility.for_request(request, storage=storage)
        if not visibility.ws_visible(
            getattr(ws, "project_id", "") or "", ws_owner=ws.user_id or ""
        ):
            return "", JSONResponse({"error": "coordinator not found"}, status_code=404)
        return ws.user_id or auth_user_id(request), None

    from turnstone.core.attachments import classify_upload as _coord_classify_upload

    # Project CRUD handlers are storage-backed and console-identical, so the
    # console serves the server's handlers verbatim rather than re-deriving them
    # (local import — the console convention for borrowing server endpoints).
    from turnstone.server import (
        add_project_member_endpoint,
        create_project,
        delete_project_endpoint,
        get_project_endpoint,
        list_personas_endpoint,
        list_project_members_endpoint,
        list_projects,
        project_resources_endpoint,
        remove_project_member_endpoint,
        update_project_endpoint,
    )

    coord_attachment_helpers = AttachmentUploadHelpers(
        classify_upload=_coord_classify_upload,
    )
    coord_endpoint_config = SessionEndpointConfig(
        permission_gate=_require_admin_coordinator,
        manager_lookup=_require_coord_mgr,
        # admin.coordinator gates the surface; this gates private-project tenancy.
        tenant_check=_coordinator_tenant_check,
        not_found_label="coordinator not found",
        audit_action_prefix="coordinator",
        supports_attachments=True,
        attachment_owner_resolver=_coord_attachment_owner,
        attachment_helpers=coord_attachment_helpers,
        # Per-spawn counter writes — the rich ``ws_state`` payload
        # cluster broadcast (PR #420) reads ``_ws_messages`` and
        # resets ``_ws_turn_tool_calls`` per turn so coord rows render
        # the same activity / per-turn counts interactive rows do.
        # Judge verdicts on coord feed the console's /metrics endpoint
        # via :class:`ConsoleCoordinatorUI._record_judge_metric` /
        # ``on_intent_verdict``; this hook only owns the per-UI counter
        # writes that match interactive's pattern.
        spawn_metrics=_coord_spawn_metrics,
        emit_message_queued=True,
        events_replay=_coord_events_replay,
        # A coordinator's stream resumes it after a console restart. Every deliberate unload here
        # writes ``closed`` (the close verb, idle close, the orphan reaper) or, when that write or
        # a delete fails, marks the id in the manager; the manager is uncapped, which the route
        # checks per request; and the pane's stream client gives up after a bounded run of
        # refused attempts.
        events_resume_live=True,
        create_supports_attachments=True,
        create_supports_user_id_override=False,
        # Coordinator creates honour ``server.require_project`` exactly like
        # interactive creates — the operator's own token gets no exemption.
        # Distinct seam: the sessions a coordinator SPAWNS stay exempt via
        # the ``token_source == "coordinator"`` branch inside
        # ``require_project_denies_create``; that covers child spawns on
        # nodes, not creating the coordinator itself.
        create_gate_require_project=True,
        create_validate_request=_coord_create_validate_request,
        create_build_kwargs=_coord_create_build_kwargs,
        create_post_install=_coord_create_post_install,
        # No alias surface on coord today — the lifted body falls
        # back to ``ws.name`` when ``list_resolve_titles`` is None.
        list_resolve_titles=None,
        # Explicit kind classifier for the lifted factories that read
        # storage rows (saved, history, export, detail; drops the pre-fix
        # ``audit_action_prefix`` string compare that would have silently
        # leaked interactive rows for any future kind).
        list_kind=WorkstreamKind.COORDINATOR,
        # Isolate coord SSE polling on its own 200-thread pool so a
        # handful of coord tabs (each parking a thread on
        # ``client_queue.get``) can't starve the default executor and
        # stall every other ``asyncio.to_thread`` caller (storage,
        # router, audit). Mirrors the interactive endpoint's
        # ``sse_executor_lookup`` wiring on ``interactive_endpoint_config``
        # in ``turnstone/server.py``.
        sse_executor_lookup=lambda request: request.app.state.coord_sse_executor,
        model_wording=COORDINATOR_MODEL_WORDING,
    )
    # Minimal interactive cfg used ONLY by the unified saved-list handler
    # so the console's L-shell dashboard can show a single saved list
    # spanning both kinds. Storage is shared across kinds, so the handler
    # lists interactive rows alongside coordinators by the same rule: history
    # and no live owner lease. The verb fields
    # (manager_lookup / tenant_check / labels) are required by the
    # dataclass but never consulted on the read-only saved path — the
    # console mounts no interactive verb handlers, only the merged saved
    # list. Interactive discovery needs read scope and project visibility;
    # coordinator admission retains its own named permission gate.
    interactive_saved_cfg = SessionEndpointConfig(
        permission_gate=None,
        manager_lookup=lambda request: (None, None),
        tenant_check=None,
        not_found_label="Workstream not found",
        audit_action_prefix="workstream",
        list_kind=WorkstreamKind.INTERACTIVE,
    )
    coord_workstream_routes: list[Any] = []
    register_session_routes(
        coord_workstream_routes,
        prefix="/api/workstreams",
        handlers=SharedSessionVerbHandlers(
            list_workstreams=make_list_handler(coord_endpoint_config),  # lifted: shared body
            # Unified saved list: coordinator + interactive rows searched,
            # sorted and paged as one list for the L-shell dashboard. Each
            # kind keeps its own permission gate; both follow the saved rule
            # (history, no live owner lease).
            list_saved=make_unified_saved_handler(
                [coord_endpoint_config, interactive_saved_cfg],
            ),
            create=make_create_handler(  # lifted: shared body
                coord_endpoint_config,
                audit_emit=_audit_coordinator_create,
            ),
            detail=make_detail_handler(coord_endpoint_config),  # lifted: shared body
            open=make_open_handler(coord_endpoint_config),  # lifted: shared body
            close=make_close_handler(  # lifted: shared body
                coord_endpoint_config,
                audit_emit=_audit_close_coordinator,
                supports_close_reason=False,
                # A coordinator a stopped console left live is closed without loading it, so an
                # open pane's next events redial cannot bring it back.
                close_unloaded_rows=True,
            ),
            refresh_title=make_refresh_title_handler(coord_endpoint_config),  # lifted: shared body
            set_title=make_set_title_handler(coord_endpoint_config),  # lifted: shared body
            send=make_send_handler(coord_endpoint_config),  # lifted: shared body (P1.5)
            dequeue=make_dequeue_handler(coord_endpoint_config),  # lifted: shared body
            approve=make_approve_handler(coord_endpoint_config),  # lifted: shared body
            cancel=make_cancel_handler(  # lifted: shared body
                coord_endpoint_config,
                audit_emit=_audit_cancel_coordinator,
                # Auto-propagate: cancelling a coordinator fans the cancel
                # out to its spawned children (see
                # ``_cascade_cancel_to_children``).
                post_cancel=_cascade_cancel_to_children,
            ),
            rewind=make_rewind_handler(  # lifted: shared body (#549)
                coord_endpoint_config,
                audit_emit=_audit_rewind_coordinator,
            ),
            retry=make_retry_handler(  # lifted: shared body (#549)
                coord_endpoint_config,
                audit_emit=_audit_retry_coordinator,
            ),
            command=make_command_handler(  # lifted: shares the node /command body
                coord_endpoint_config,
                allowed_commands=_COORDINATOR_COMMANDS,
            ),
            events=make_events_handler(coord_endpoint_config),  # lifted: shared body
            history=make_history_handler(coord_endpoint_config),  # lifted: shared body
            export=make_export_handler(  # lifted: shared body (#613, conversation-only)
                coord_endpoint_config
            ),
            attachments=make_attachment_handlers(
                coord_endpoint_config
            ),  # lifted: shared body (P1.5)
        ),
    )
    register_coord_verbs(
        coord_workstream_routes,
        prefix="/api/workstreams",
        handlers=CoordOnlyVerbHandlers(
            children=coordinator_children,
            tasks=coordinator_tasks,
            metrics=coordinator_metrics,
            trust=coordinator_trust,
            restrict=coordinator_restrict,
            close_all_children=coordinator_close_all_children,
        ),
    )

    app = Starlette(
        routes=[
            Route("/", index),
            Mount(
                "/v1",
                routes=[
                    *coord_workstream_routes,
                    Route("/api/cluster/overview", cluster_overview),
                    Route("/api/cluster/nodes", cluster_nodes),
                    Route("/api/cluster/workstreams", cluster_workstreams),
                    Route("/api/cluster/workstreams/new", create_workstream, methods=["POST"]),
                    Route("/api/cluster/ws/live", cluster_ws_live_bulk),
                    Route("/api/cluster/ws/{ws_id}/detail", cluster_ws_detail),
                    Route("/api/cluster/node/{node_id}", cluster_node_detail),
                    Route("/api/cluster/snapshot", cluster_snapshot),
                    Route("/api/cluster/events", cluster_events_sse),
                    # Workstream routing (rendezvous proxy to server nodes)
                    Route("/api/route/workstreams/new", route_create, methods=["POST"]),
                    Route(
                        "/api/route/workstreams/{ws_id}/live",
                        route_workstream_live,
                        methods=["GET"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/send",
                        route_proxy,
                        methods=["POST", "DELETE"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/approve",
                        route_proxy,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/cancel",
                        route_proxy,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/rewind",
                        route_proxy,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/retry",
                        route_proxy,
                        methods=["POST"],
                    ),
                    Route("/api/route/command", route_proxy, methods=["POST"]),
                    Route(
                        "/api/route/workstreams/{ws_id}/close",
                        route_proxy,
                        methods=["POST"],
                    ),
                    # Hard delete: a coordinator is deleted here (the console
                    # holds its lease); any other workstream is forwarded to
                    # its node's /v1/api/workstreams/{ws_id}/delete.
                    Route(
                        "/api/route/workstreams/delete",
                        route_workstream_delete,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/attachments",
                        route_attachment_proxy,
                        methods=["POST", "GET"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/attachments/{attachment_id}",
                        route_attachment_proxy,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/route/workstreams/{ws_id}/attachments/{attachment_id}/content",
                        route_attachment_proxy,
                        methods=["GET"],
                    ),
                    Route("/api/route", route_lookup, methods=["GET"]),
                    Route("/api/models", list_available_models),
                    Route("/api/skills", list_skills_summary),
                    Route("/api/auth/login", auth_login, methods=["POST"]),
                    Route("/api/auth/logout", auth_logout, methods=["POST"]),
                    Route("/api/auth/status", auth_status),
                    Route("/api/auth/setup", auth_setup, methods=["POST"]),
                    Route("/api/auth/whoami", auth_whoami),
                    Route("/api/auth/refresh", auth_refresh, methods=["POST"]),
                    Route("/api/users/{user_id}/avatar", get_user_avatar_picture),
                    Route("/api/users/{user_id}/avatar", set_own_avatar_color, methods=["PUT"]),
                    Route(
                        "/api/users/{user_id}/avatar/picture",
                        upload_own_avatar_picture,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/users/{user_id}/avatar/picture",
                        delete_own_avatar_picture,
                        methods=["DELETE"],
                    ),
                    Route("/api/auth/oidc/authorize", oidc_authorize),
                    Route("/api/auth/oidc/callback", oidc_callback),
                    Route("/api/mcp/oauth/start", mcp_oauth_authorize),
                    Route("/api/mcp/oauth/callback", mcp_oauth_callback),
                    Route("/api/mcp/oauth/connections", mcp_oauth_list_connections),
                    Route(
                        "/api/mcp/oauth/connections/{server_name}",
                        mcp_oauth_revoke_connection,
                        methods=["DELETE"],
                    ),
                    Route("/api/mcp/oauth/pending", mcp_oauth_list_pending),
                    Route(
                        "/api/mcp/oauth/pending",
                        mcp_oauth_clear_all_pending,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/mcp/oauth/pending/{server_name}",
                        mcp_oauth_clear_pending,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/users", admin_list_users),
                    Route("/api/admin/users", admin_create_user, methods=["POST"]),
                    Route("/api/admin/users/{user_id}", admin_delete_user, methods=["DELETE"]),
                    Route(
                        "/api/admin/users/{user_id}/avatar/picture",
                        admin_delete_user_avatar_picture,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/users/{user_id}/tokens", admin_list_tokens),
                    Route(
                        "/api/admin/users/{user_id}/tokens", admin_create_token, methods=["POST"]
                    ),
                    Route("/api/admin/tokens/{token_id}", admin_revoke_token, methods=["DELETE"]),
                    Route(
                        "/api/admin/users/{user_id}/channels",
                        admin_list_channels,
                    ),
                    Route(
                        "/api/admin/users/{user_id}/channels",
                        admin_create_channel,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/channels/{channel_type}/{channel_user_id}",
                        admin_delete_channel,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/admin/users/{user_id}/oidc-identities",
                        admin_list_oidc_identities,
                    ),
                    Route(
                        "/api/admin/oidc-identities",
                        admin_delete_oidc_identity,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/schedules", admin_list_schedules),
                    Route("/api/admin/schedules", admin_create_schedule, methods=["POST"]),
                    # Registered before the {task_id} routes so the literal
                    # segment wins the match.
                    Route(
                        "/api/admin/schedules/preview",
                        admin_preview_schedule,
                        methods=["POST"],
                    ),
                    Route("/api/admin/schedules/{task_id}", admin_get_schedule),
                    Route("/api/admin/schedules/{task_id}", admin_update_schedule, methods=["PUT"]),
                    Route(
                        "/api/admin/schedules/{task_id}",
                        admin_delete_schedule,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/schedules/{task_id}/runs", admin_list_schedule_runs),
                    Route("/api/admin/watches", admin_list_watches),
                    Route(
                        "/api/admin/watches/{watch_id}/cancel",
                        admin_cancel_watch,
                        methods=["POST"],
                    ),
                    # Governance: Roles
                    Route("/api/admin/roles", admin_list_roles),
                    Route("/api/admin/roles", admin_create_role, methods=["POST"]),
                    Route("/api/admin/roles/{role_id}", admin_update_role, methods=["PUT"]),
                    Route("/api/admin/roles/{role_id}", admin_delete_role, methods=["DELETE"]),
                    Route("/api/admin/roles/{role_id}/effective", admin_role_effective),
                    Route(
                        "/api/admin/roles/{role_id}/overrides",
                        admin_role_overrides,
                        methods=["PUT"],
                    ),
                    Route("/api/admin/users/{user_id}/roles", admin_list_user_roles),
                    Route(
                        "/api/admin/users/{user_id}/roles",
                        admin_assign_role,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/users/{user_id}/roles/{role_id}",
                        admin_unassign_role,
                        methods=["DELETE"],
                    ),
                    # Governance: Orgs
                    Route("/api/admin/orgs", admin_list_orgs),
                    Route("/api/admin/orgs/{org_id}", admin_get_org),
                    Route("/api/admin/orgs/{org_id}", admin_update_org, methods=["PUT"]),
                    # Governance: Tool policies
                    Route("/api/admin/policies", admin_list_policies),
                    Route("/api/admin/policies", admin_create_policy, methods=["POST"]),
                    Route(
                        "/api/admin/policies/{policy_id}",
                        admin_update_policy,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/policies/{policy_id}",
                        admin_delete_policy,
                        methods=["DELETE"],
                    ),
                    # Governance: Skill Discovery
                    Route("/api/admin/skills/discover", admin_skill_discover),
                    Route(
                        "/api/admin/skills/install",
                        admin_skill_install,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/skills/parse",
                        admin_parse_skill,
                        methods=["POST"],
                    ),
                    # Governance: Skills
                    Route("/api/admin/skills", admin_list_skills),
                    Route("/api/admin/skills", admin_create_skill, methods=["POST"]),
                    Route("/api/admin/skills/{skill_id}", admin_get_skill),
                    Route(
                        "/api/admin/skills/{skill_id}",
                        admin_update_skill,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}",
                        admin_delete_skill,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}/versions",
                        admin_list_skill_versions,
                    ),
                    # Governance: Skill Resources
                    Route(
                        "/api/admin/skills/{skill_id}/resources",
                        admin_list_skill_resources,
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}/resources",
                        admin_create_skill_resource,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}/resources/{path:path}",
                        admin_get_skill_resource,
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}/resources/{path:path}",
                        admin_delete_skill_resource,
                        methods=["DELETE"],
                    ),
                    # Governance: Memories
                    Route("/api/admin/memories", admin_list_memories),
                    Route("/api/admin/memories/search", admin_search_memories),
                    Route("/api/admin/memories/index-health", admin_memory_index_health),
                    Route("/api/admin/memories/{memory_id}", admin_get_memory),
                    Route(
                        "/api/admin/memories/{memory_id}",
                        admin_update_memory_description,
                        methods=["PATCH"],
                    ),
                    Route(
                        "/api/admin/memories/{memory_id}",
                        admin_delete_memory,
                        methods=["DELETE"],
                    ),
                    # Governance: Projects (resource containers — server handlers
                    # served verbatim; see the local import in create_app).
                    Route("/api/projects", list_projects),
                    Route("/api/projects", create_project, methods=["POST"]),
                    Route("/api/projects/{project_id}", get_project_endpoint),
                    Route(
                        "/api/projects/{project_id}",
                        update_project_endpoint,
                        methods=["PATCH"],
                    ),
                    Route(
                        "/api/projects/{project_id}",
                        delete_project_endpoint,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/projects/{project_id}/resources",
                        project_resources_endpoint,
                    ),
                    Route(
                        "/api/projects/{project_id}/members",
                        list_project_members_endpoint,
                    ),
                    Route(
                        "/api/projects/{project_id}/members",
                        add_project_member_endpoint,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/projects/{project_id}/members/{user_id}",
                        remove_project_member_endpoint,
                        methods=["DELETE"],
                    ),
                    # Personas picker feed (server handler served verbatim —
                    # same borrow as the projects block above).
                    Route("/api/personas", list_personas_endpoint),
                    # System: Settings
                    Route("/api/admin/settings", admin_list_settings),
                    Route("/api/admin/settings/schema", admin_settings_schema),
                    Route(
                        "/api/admin/settings/{key:path}",
                        admin_update_setting,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/settings/{key:path}",
                        admin_delete_setting,
                        methods=["DELETE"],
                    ),
                    # System: MCP Registry
                    Route("/api/admin/mcp-registry/search", admin_registry_search),
                    Route(
                        "/api/admin/mcp-registry/install",
                        admin_registry_install,
                        methods=["POST"],
                    ),
                    # System: MCP Servers
                    Route("/api/admin/mcp-servers", admin_list_mcp_servers),
                    Route(
                        "/api/admin/mcp-servers",
                        admin_create_mcp_server,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/import",
                        admin_import_mcp_config,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/reload",
                        admin_mcp_reload,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/test",
                        admin_test_mcp_server,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/{name}/refresh",
                        admin_mcp_refresh_one,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/{name}/reconnect",
                        admin_mcp_reconnect_one,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/{name}/bulk-revoke",
                        admin_mcp_bulk_revoke,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/{server_id}",
                        admin_get_mcp_server,
                    ),
                    Route(
                        "/api/admin/mcp-servers/{server_id}",
                        admin_update_mcp_server,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/mcp-servers/{server_id}",
                        admin_delete_mcp_server,
                        methods=["DELETE"],
                    ),
                    # System: Model Definitions
                    Route("/api/admin/model-definitions", admin_list_model_definitions),
                    # Static path — must precede the {definition_id} routes or
                    # Starlette matches it as definition_id="auth-constraints".
                    Route(
                        "/api/admin/model-definitions/auth-constraints",
                        admin_model_auth_constraints,
                    ),
                    Route(
                        "/api/admin/model-definitions",
                        admin_create_model_definition,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/model-definitions/reload",
                        admin_model_reload,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/model-definitions/detect",
                        admin_detect_model,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/model-definitions/{definition_id}/calibrate",
                        admin_calibrate_model_definition,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/model-definitions/{definition_id}",
                        admin_get_model_definition,
                    ),
                    Route(
                        "/api/admin/model-definitions/{definition_id}",
                        admin_update_model_definition,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/model-definitions/{definition_id}",
                        admin_delete_model_definition,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/model-capabilities", admin_model_capabilities),
                    Route(
                        "/api/admin/model-capabilities/known",
                        admin_known_models,
                    ),
                    Route(
                        "/api/admin/models/effort-ladder",
                        admin_effort_ladder,
                        methods=["POST"],
                    ),
                    # Governance: Prompt Policies
                    Route("/api/admin/prompt-policies", admin_list_prompt_policies),
                    Route(
                        "/api/admin/prompt-policies",
                        admin_create_prompt_policy,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/prompt-policies/{policy_id}",
                        admin_get_prompt_policy,
                    ),
                    Route(
                        "/api/admin/prompt-policies/{policy_id}",
                        admin_update_prompt_policy,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/prompt-policies/{policy_id}",
                        admin_delete_prompt_policy,
                        methods=["DELETE"],
                    ),
                    # Governance: Personas (no DELETE — archive via PATCH)
                    Route("/api/admin/personas", admin_list_personas),
                    Route(
                        "/api/admin/personas",
                        admin_create_persona,
                        methods=["POST"],
                    ),
                    Route("/api/admin/personas/{persona_id}", admin_get_persona),
                    Route(
                        "/api/admin/personas/{persona_id}",
                        admin_update_persona,
                        methods=["PATCH"],
                    ),
                    # Governance: Judge Rules
                    Route("/api/admin/judge/settings", admin_list_judge_settings),
                    Route(
                        "/api/admin/judge/settings/{key:path}",
                        admin_update_judge_setting,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/judge/settings/{key:path}",
                        admin_delete_judge_setting,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/judge/heuristic-rules", admin_list_heuristic_rules),
                    Route(
                        "/api/admin/judge/heuristic-rules",
                        admin_create_heuristic_rule,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/judge/heuristic-rules/{rule_id}",
                        admin_get_heuristic_rule,
                    ),
                    Route(
                        "/api/admin/judge/heuristic-rules/{rule_id}",
                        admin_update_heuristic_rule,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/judge/heuristic-rules/{rule_id}",
                        admin_delete_heuristic_rule,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/admin/judge/output-guard-patterns", admin_list_output_guard_patterns
                    ),
                    Route(
                        "/api/admin/judge/output-guard-patterns",
                        admin_create_output_guard_pattern,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/judge/output-guard-patterns/{pattern_id}",
                        admin_get_output_guard_pattern,
                    ),
                    Route(
                        "/api/admin/judge/output-guard-patterns/{pattern_id}",
                        admin_update_output_guard_pattern,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/judge/output-guard-patterns/{pattern_id}",
                        admin_delete_output_guard_pattern,
                        methods=["DELETE"],
                    ),
                    Route(
                        "/api/admin/judge/reload",
                        admin_judge_reload,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/judge/validate-regex",
                        admin_validate_regex,
                        methods=["POST"],
                    ),
                    # Governance: Usage & Audit
                    Route("/api/admin/usage", admin_usage),
                    Route("/api/admin/audit", admin_audit),
                    # Governance: Intent Verdicts
                    Route("/api/admin/verdicts", admin_list_verdicts),
                    Route("/api/admin/output-assessments", admin_list_output_assessments),
                    Route(
                        "/api/admin/skills/{skill_id}/rescan",
                        admin_rescan_skill,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/skills/{skill_id}/unlock",
                        admin_unlock_skill,
                        methods=["POST"],
                    ),
                    # Node metadata
                    Route("/api/admin/node-metadata", admin_get_all_node_metadata),
                    Route(
                        "/api/admin/nodes/{node_id}/metadata/{key}",
                        admin_set_node_metadata_key,
                        methods=["PUT"],
                    ),
                    Route(
                        "/api/admin/nodes/{node_id}/metadata/{key}",
                        admin_delete_node_metadata_key,
                        methods=["DELETE"],
                    ),
                    Route("/api/admin/nodes/{node_id}/metadata", admin_get_node_metadata),
                    Route(
                        "/api/admin/nodes/{node_id}/metadata",
                        admin_set_node_metadata,
                        methods=["PUT"],
                    ),
                    # TLS / ACME
                    Route("/api/admin/tls/ca", tls_ca_status),
                    Route("/api/admin/tls/ca.pem", tls_ca_cert),
                    Route("/api/admin/tls/certs", tls_list_certs),
                    Route(
                        "/api/admin/tls/certs/{domain}/renew",
                        tls_renew_cert,
                        methods=["POST"],
                    ),
                    Route(
                        "/api/admin/tls/certs/{domain}",
                        tls_delete_cert,
                        methods=["DELETE"],
                    ),
                ],
            ),
            Route("/health", health),
            Route("/metrics", console_metrics_endpoint),
            Route("/openapi.json", _openapi_handler),
            Route("/docs", _docs_handler),
            Mount(
                "/static",
                app=RevalidatingStaticFiles(directory=str(_STATIC_DIR)),
                name="static",
            ),
            Mount(
                "/shared",
                app=RevalidatingStaticFiles(directory=str(_SHARED_DIR)),
                name="shared",
            ),
            # Coordinator one-pane UI — the route serves a single
            # index.html template with the ws_id injected via data-ws-id
            # so coordinator.js can pull it without an extra round-trip.
            Route("/coordinator/{ws_id}", coordinator_page),
            # Proxy routes — serve server UI through console port
            Route("/node/{node_id}/", proxy_index),
            Route("/node/{node_id}/static/{path:path}", proxy_static),
            Route("/node/{node_id}/shared/{path:path}", proxy_shared_static),
            Route(
                "/node/{node_id}/v1/api/{path:path}",
                proxy_api,
                methods=["GET", "POST", "PUT", "DELETE"],
            ),
            Route(
                "/node/{node_id}/api/{path:path}",
                proxy_api,
                methods=["GET", "POST", "PUT", "DELETE"],
            ),
            Route("/node/{node_id}/{path:path}", proxy_non_api),
        ],
        middleware=_build_console_middleware(cors_origins),
        lifespan=_lifespan,
    )
    app.state.collector = collector
    app.state.notify_dispatcher = notify_dispatcher
    app.state.jwt_secret = jwt_secret
    app.state.auth_storage = auth_storage
    app.state.proxy_token_mgr = proxy_token_mgr
    # Used by the boot scope probe to mint a token with the same
    # scopes the collector's SSE path uses.
    app.state.collector_token_mgr = getattr(collector, "_token_manager", None)
    # Set non-empty by the boot probe when upstream rejects the
    # collector token; cluster-dashboard endpoints then 503 with the
    # remediation hint until the operator fixes the scopes.
    app.state.collector_scope_error = ""
    app.state.console_url = console_url
    app.state.tls_manager = tls_manager
    app.state.router = router
    app.state.console_metrics = console_metrics or ConsoleMetrics()

    # Mount ACME responder whenever a TLS manager is configured.
    # ACMEResponder serves /ca.pem natively. AuthMiddleware leaves only
    # directory/nonce/CA bootstrap resources public; every signing route needs
    # the dedicated service enrollment JWT.
    if tls_manager is not None:
        from starlette.routing import Mount as RouteMount

        app.routes.insert(0, RouteMount("/acme", app=tls_manager.get_responder()))

    from turnstone.core.auth import LoginRateLimiter

    app.state.login_limiter = LoginRateLimiter()

    # OIDC configuration (opt-in via env vars)
    from turnstone.core.oauth.oidc import load_oidc_config

    oidc_config = load_oidc_config()
    oauth_context(app.state).oidc_config = oidc_config
    app.state.jwks_data = None  # populated after async discovery

    # Scheduler — start background thread if storage is available
    if auth_storage is not None:
        from turnstone.console.scheduler import TaskScheduler

        scheduler = TaskScheduler(
            collector=collector,
            storage=auth_storage,
            api_token="",
            token_manager=proxy_token_mgr,
        )
        app.state.scheduler = scheduler
    else:
        app.state.scheduler = None

    return app


def _build_console_middleware(cors_origins: list[str] | None = None) -> list[Middleware]:
    """Build the middleware stack with optional CORS."""
    stack: list[Middleware] = []
    if cors_origins:
        from turnstone.core.web_helpers import cors_middleware

        stack.append(cors_middleware(cors_origins))
    stack.append(
        Middleware(
            AuthMiddleware,
            jwt_audience=JWT_AUD_CONSOLE,
            jwt_version=jwt_version_slot(),
            cookie_name=AUTH_COOKIE_CONSOLE,
        )
    )
    return stack


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _get_console_storage(args: argparse.Namespace) -> Any:
    """Initialize console storage from config, environment, or defaults.

    Precedence matches the server and admin entry points: values parsed from
    ``config.toml`` win over ``TURNSTONE_DB_*`` environment variables, which
    in turn win over hardcoded defaults.
    """
    from turnstone.core.storage import init_storage

    def _pick(arg_name: str, env_name: str, default: str = "") -> Any:
        value = getattr(args, arg_name, None)
        if value is not None:
            return value
        return os.environ.get(env_name, default)

    return init_storage(
        str(_pick("db_backend", "TURNSTONE_DB_BACKEND", "sqlite")),
        path=str(_pick("db_path", "TURNSTONE_DB_PATH")),
        url=str(_pick("db_url", "TURNSTONE_DB_URL")),
        pool_size=int(_pick("db_pool_size", "TURNSTONE_DB_POOL_SIZE", "2")),
        sslmode=str(_pick("db_sslmode", "TURNSTONE_DB_SSLMODE")),
        sslrootcert=str(_pick("db_sslrootcert", "TURNSTONE_DB_SSLROOTCERT")),
        sslcert=str(_pick("db_sslcert", "TURNSTONE_DB_SSLCERT")),
        sslkey=str(_pick("db_sslkey", "TURNSTONE_DB_SSLKEY")),
        listen_url=str(_pick("db_listen_url", "TURNSTONE_DB_LISTEN_URL")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="turnstone console — cluster dashboard service.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              turnstone-console                              # default settings
              turnstone-console --port 9090                  # custom port
        """),
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8090,
        help="Port to listen on (default: 8090)",
    )
    from turnstone.core.log import add_log_args

    add_log_args(parser)
    from turnstone.core.config import add_config_arg, apply_config

    add_config_arg(parser)
    apply_config(parser, ["console", "auth", "database"])
    args = parser.parse_args()

    from turnstone.core.log import configure_logging_from_args

    configure_logging_from_args(args, "console")

    from turnstone.core.auth import load_jwt_secret

    jwt_secret = load_jwt_secret()

    # Initialize storage early — the collector needs it for service discovery.
    try:
        auth_storage = _get_console_storage(args)
    except Exception:
        log.exception("Console storage failed to initialize")
        raise SystemExit(1) from None

    from turnstone.core.auth import JWT_AUD_SERVER, ServiceTokenManager

    # ``service`` scope is REQUIRED — ``/v1/api/events/global`` on every
    # upstream node hard-gates on it (server.py global_events_sse).
    # ``read`` is kept for legacy read-path compatibility.
    collector_token_mgr = ServiceTokenManager(
        user_id="console-collector",
        scopes=frozenset({"read", "service"}),
        source="console",
        secret=jwt_secret,
        audience=JWT_AUD_SERVER,
        expiry_hours=1,
    )
    log.info("console.collector_token_manager_created")

    router = ConsoleRouter(storage=auth_storage)
    console_metrics = ConsoleMetrics()

    # NotifyDispatcher multiplexes the dedicated LISTEN connection for all
    # console-side consumers.  Currently one channel: ``services`` for
    # reactive node discovery.  Followup PRs (ConfigStore live reload,
    # scheduler immediate dispatch) add additional channels here.
    from turnstone.console.notify_dispatcher import NotifyDispatcher

    notify_dispatcher = NotifyDispatcher(auth_storage, channels=["services"])
    notify_dispatcher.start()

    collector = ClusterCollector(
        storage=auth_storage,
        token_manager=collector_token_mgr,
        router=router,
        console_metrics=console_metrics,
        notify_dispatcher=notify_dispatcher,
    )
    collector.start()

    _load_static()

    proxy_token_mgr = ServiceTokenManager(
        user_id="console-proxy",
        scopes=frozenset({"read", "write", "approve", "service"}),
        source="console",
        secret=jwt_secret,
        audience=JWT_AUD_SERVER,
        expiry_hours=1,
    )
    log.info("console.proxy_token_manager_created")

    from turnstone.core.web_helpers import parse_cors_origins

    cors_origins = parse_cors_origins()

    # TLS: initialize manager if enabled
    tls_mgr = None
    # Console URL for service registration — other services use this to discover the console.
    # Precedence: TURNSTONE_CONSOLE_URL env > auto-detect from bind address.
    # In Docker Compose, set TURNSTONE_CONSOLE_URL to the service name (e.g. http://console:8090).
    import socket as _socket

    _console_url_env = os.environ.get("TURNSTONE_CONSOLE_URL", "")
    if _console_url_env:
        console_url = _console_url_env
    else:
        _advertise_host = args.host
        if _advertise_host in ("0.0.0.0", "::", ""):
            _advertise_host = _socket.gethostname()
        console_url = f"http://{_advertise_host}:{args.port}"
    if auth_storage:
        from turnstone.core.config_store import ConfigStore
        from turnstone.core.storage import storage_errors

        # Settings that can't be read end startup rather than run the console on
        # every default; a supervisor restart retries.
        try:
            _cs = ConfigStore(auth_storage)
        except storage_errors() as exc:
            log.error("settings.load_failed: %s", exc)
            raise SystemExit(1) from exc
        # Seed ConfigStore from env vars (TURNSTONE_{SECTION}_{KEY})
        _seed_config_from_env(_cs, auth_storage)

        # Once TLS is enabled, a console that can't load or create its CA exits
        # rather than serve without the ACME responder nodes enroll through (a node
        # that can't enroll falls back to plain HTTP), and a supervisor restart
        # retries. The lifespan issues the console's own certificate, and logs a
        # failure there and serves on. Nothing is written back: nodes read
        # tls.enabled as stored, and unset reads as off (#1413).
        try:
            if _cs.get("tls.enabled"):
                from turnstone.console.tls import TLSManager

                tls_mgr = TLSManager(
                    auth_storage,
                    config_store=_cs,
                    acme_external_url=os.environ.get("TURNSTONE_ACME_EXTERNAL_URL") or None,
                )
                # Init CA before create_app so ACME responder can be mounted
                import asyncio

                asyncio.run(tls_mgr.init_ca())
                # console_url stays http://: the console serves HTTP (it's the
                # ACME bootstrap endpoint nodes reach before trusting the CA).
                # Browser HTTPS is terminated by a reverse proxy (caddy service
                # / docs/tls.md); rewriting the scheme to https here would
                # advertise an ACME URL nodes can't reach.
                log.info("TLS enabled")
        except Exception as exc:
            log.error("tls.init_failed: %s", exc, exc_info=True)
            raise SystemExit(1) from exc

    app = create_app(
        collector=collector,
        jwt_secret=jwt_secret,
        auth_storage=auth_storage,
        proxy_token_mgr=proxy_token_mgr,
        cors_origins=cors_origins,
        tls_manager=tls_mgr,
        console_url=console_url,
        router=router,
        console_metrics=console_metrics,
        notify_dispatcher=notify_dispatcher,
    )

    log.info("Console starting on %s", console_url)
    log.info("Auth: enabled (JWT)")
    print("Press Ctrl+C to stop.")

    import uvicorn

    # lifespan="on": a lifespan that can't start (its settings can't load) ends the
    # process instead of leaving it serving without one.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", lifespan="on")


if __name__ == "__main__":
    main()
