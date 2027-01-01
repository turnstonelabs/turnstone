"""Bearer token authentication and authorization for turnstone HTTP servers.

Supports two token types:

1. **API tokens** — database-backed, prefixed ``ts_``, stored as SHA-256
   hashes.  Exchanged for JWTs via ``/api/auth/login``.
2. **JWTs** — short-lived session tokens issued after login or by
   :class:`ServiceTokenManager`.  Validated locally via shared HMAC-SHA256
   secret.  Contain user_id and scopes in claims.

A deployment can also opt in to a third: an **access token issued by its OIDC
provider** to another application for a signed-in user, validated against the
provider's keys and capped at the ``read`` and ``write`` scopes (see
:func:`_authenticate_oidc_access_token`).

Public paths (``/``, ``/static/*``, ``/shared/*``, ``/health``, ``/metrics``,
``/openapi.json``, ``/docs``, ``/api/auth/login``, ``/api/auth/logout``) are
always accessible without authentication.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import secrets
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from turnstone.core.oauth.context import oauth_context

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.types import ASGIApp, Receive, Scope, Send

    from turnstone.core.oauth.oidc import OIDCConfig

from turnstone.core.log import get_logger
from turnstone.core.mcp_client import try_prime_user_pools
from turnstone.core.oauth.oidc import (
    _ALLOWED_ID_TOKEN_ALGS,
    OIDC_STATE_TTL_SECONDS,
    OIDCError,
    OIDCKeyNotFoundError,
    build_authorize_url,
    exchange_code,
    fetch_jwks,
    generate_pkce_verifier,
    maybe_rediscover_oidc,
    validate_api_access_token,
    validate_id_token,
)
from turnstone.core.oidc import oidc_identity_key, provision_oidc_user
from turnstone.core.project_access import (
    decide_project_access,
    decide_project_management_access,
)

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AUTH_COOKIE = "turnstone_auth"  # legacy unscoped name (pre-isolation); see per-surface names below
# Per-surface cookie names. The server (:8080) and console (:8090) are co-hostable
# on a single origin; cookies ignore port, so distinct *names* keep one surface's
# session from clobbering the other's. Keyed by role/audience, NOT by node — the
# cluster shares one JWT identity (same secret + audience), so a token stays
# portable across nodes and per-instance names would break proxy identity re-mint.
AUTH_COOKIE_SERVER = "turnstone_auth_server"
AUTH_COOKIE_CONSOLE = "turnstone_auth_console"
TOKEN_PREFIX = "ts_"
TOKEN_BYTES = 32  # 64 hex chars after prefix

JWT_ISSUER = "turnstone"
JWT_AUD_SERVER = "turnstone-server"
JWT_AUD_CONSOLE = "turnstone-console"
JWT_AUD_CHANNEL = "turnstone-channel"
TLS_ACME_TOKEN_SOURCE = "tls-acme-enrollment"
_MIN_SECRET_LENGTH = 32  # 256 bits minimum for HMAC-SHA256

VALID_SCOPES: frozenset[str] = frozenset({"read", "write", "approve", "service"})

# Scopes a principal may be GRANTED via a user-facing token mint (the admin
# token API / ``turnstone-admin create-token``).  ``service`` is deliberately
# excluded: it is a full cross-tenant bypass (see
# :meth:`WorkstreamProjectVisibility.for_request`) and must only ever be
# minted by :class:`ServiceTokenManager` / operators holding the JWT secret —
# never assigned to a user, or an admin could self-grant it and see every
# private project's workstreams.
ASSIGNABLE_SCOPES: frozenset[str] = VALID_SCOPES - frozenset({"service"})


def reject_unassignable_scopes(scopes_csv: str) -> str | None:
    """Validate a user-supplied comma-separated scope string for token mints.

    Returns an error message when the request is empty or names any scope
    outside :data:`ASSIGNABLE_SCOPES` (notably ``service``), else ``None``.
    Shared by the admin token API and the CLI so the rule can't drift.
    """
    requested = {s.strip() for s in scopes_csv.split(",") if s.strip()}
    if not requested or not requested.issubset(ASSIGNABLE_SCOPES):
        allowed = ", ".join(sorted(ASSIGNABLE_SCOPES))
        return f"Invalid scopes (allowed: {allowed})"
    return None


def jwt_version_slot() -> str:
    """Return ``major.minor`` from ``__version__`` for JWT version claims.

    Only major.minor is used so that patch/pre-release bumps do not
    force every user to re-authenticate.
    """
    from turnstone import __version__

    parts = __version__.split(".")
    return f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else __version__


_USERNAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
USERNAME_MAX_LEN = 64


def is_valid_username(username: str) -> bool:
    """Return True if *username* contains only safe characters (letters, digits, `.`, `_`, `-`)."""
    return (
        bool(username)
        and len(username) <= USERNAME_MAX_LEN
        and _USERNAME_RE.match(username) is not None
    )


# Hierarchical: each scope implies all lower scopes.
# "service" is a superset that grants full access + bypasses RBAC permission checks.
SCOPE_HIERARCHY: dict[str, frozenset[str]] = {
    "read": frozenset({"read"}),
    "write": frozenset({"read", "write"}),
    "approve": frozenset({"read", "write", "approve"}),
    "service": frozenset({"read", "write", "approve", "service"}),
}

# ---------------------------------------------------------------------------
# RBAC helpers
# ---------------------------------------------------------------------------


def _load_user_permissions(storage: Any, user_id: str) -> set[str]:
    """Load the union of all permissions from a user's assigned roles."""
    try:
        result: set[str] = storage.get_user_permissions(user_id)
        return result
    except Exception:
        log.warning("Failed to load permissions for user %s", user_id)
        return set()


def _session_permissions(storage: Any, user_id: str) -> set[str] | JSONResponse:
    """Resolve current role authority before issuing or renewing a human session."""
    from starlette.responses import JSONResponse

    try:
        permissions = set(storage.get_user_permissions(user_id))
    except Exception:
        log.warning("Session permission storage unavailable for user %s", user_id, exc_info=True)
        return JSONResponse({"error": "Permission storage unavailable"}, status_code=503)
    if not permissions:
        return JSONResponse({"error": "User has no active permissions"}, status_code=403)
    return permissions


def _can_refresh_session(source: str, scopes: frozenset[str]) -> bool:
    """Only human role-derived credentials use the public session renewal path."""
    return source in {"password", "oidc"} and "service" not in scopes


def user_has_permission(user_id: str, permission: str, *, storage: Any = None) -> bool:
    """Return True if *user_id* holds *permission*.

    For in-process callers — specifically the model-facing tool exec
    path — that need to gate a write capability without an HTTP
    middleware in the loop.  HTTP handlers stay on
    :func:`require_permission`, which carries the JSONResponse-shaped
    denial.  This helper returns a plain bool so the tool layer can
    surface the denial in whatever shape it already uses (typically a
    ``_coord_tool_error`` row).

    Empty ``user_id`` returns False without a storage lookup — there's
    no anonymous holder of any permission.  Storage lookup failures
    are swallowed (logged at warning by ``_load_user_permissions``) and
    return False — fail-closed on the permission check rather than
    fail-open if the roles backend is briefly unavailable.

    No service-scope bypass.  ``require_permission`` lets a service-
    scoped JWT skip the check by default; this helper has no equivalent
    because the in-process model-tool path doesn't carry an
    :class:`AuthResult` (scopes are an HTTP-layer concept).  A service
    token reaching here either resolves to a real ``user_id`` with the
    grant or has no ``user_id`` and short-circuits to False.  If a
    legitimate service-scope caller ever needs to bypass, expose
    ``allow_service_bypass`` here mirroring ``require_permission`` and
    thread the originating scope through the call site — don't try to
    infer it from the lone ``user_id``.
    """
    if not user_id:
        return False
    if storage is None:
        from turnstone.core.storage._registry import get_storage

        storage = get_storage()
    if storage is None:
        return False
    return permission in _load_user_permissions(storage, user_id)


class ProjectAccess(NamedTuple):
    """Resolved access + display fields for one project, from a single fetch.

    ``can_read`` / ``can_write`` are the ACL∧RBAC composition; ``name`` /
    ``state`` come free from the same ``get_project`` row so the session
    constructor needn't re-fetch them.  An all-deny result (missing project,
    empty ids, storage failure) carries ``""`` name/state.
    """

    can_read: bool
    can_write: bool
    name: str
    state: str  # "active" | "archived"


_PROJECT_DENY = ProjectAccess(False, False, "", "")


def _evaluate_project_row_access(
    user_id: str,
    project: dict[str, Any],
    *,
    storage: Any,
    management: bool,
) -> ProjectAccess:
    """Apply one named project policy to an already-fetched project row."""
    if not user_id or storage is None:
        return _PROJECT_DENY
    project_id = str(project.get("project_id") or "")
    if not project_id:
        return _PROJECT_DENY
    name = project.get("name", "") or ""
    state = project.get("state", "active") or "active"
    is_member = bool(storage.is_project_member(project_id, user_id))
    permissions = _load_user_permissions(storage, user_id)
    if management:
        decision = decide_project_management_access(
            principal_id=user_id,
            owner_id=str(project.get("owner_id") or ""),
            visibility=str(project.get("visibility") or "private"),
            is_member=is_member,
            permissions=permissions,
        )
    else:
        decision = decide_project_access(
            principal_id=user_id,
            owner_id=str(project.get("owner_id") or ""),
            visibility=str(project.get("visibility") or "private"),
            state=str(state),
            is_member=is_member,
            permissions=permissions,
        )
    return ProjectAccess(decision.can_read, decision.can_write, name, state)


def _resolve_project_access(
    user_id: str,
    project_id: str,
    *,
    storage: Any = None,
    management: bool,
) -> ProjectAccess:
    """Resolve project facts once, then apply the selected named policy."""
    if not user_id or not project_id:
        return _PROJECT_DENY
    if storage is None:
        from turnstone.core.storage._registry import get_storage

        storage = get_storage()
    if storage is None:
        return _PROJECT_DENY
    try:
        project = storage.get_project(project_id)
        if project is None:
            return _PROJECT_DENY
        return _evaluate_project_row_access(
            user_id,
            project,
            storage=storage,
            management=management,
        )
    except Exception:
        log.warning("project access check failed for user=%s project=%s", user_id, project_id)
        return _PROJECT_DENY


def resolve_project_access(
    user_id: str,
    project_id: str,
    *,
    storage: Any = None,
) -> ProjectAccess:
    """Resolve active-runtime access + name/state for *project_id* in one fetch.

    The single-fetch core behind :func:`user_can_access_project`.  The session
    constructor calls this directly to avoid three redundant ``get_project``
    round-trips per construction (read-check, write-check, name) — it gets both
    access bits, the display name, and the state from one row plus one
    membership lookup and one permission-set load.

    Composition (identical to the prior two-call form):

    * the project's **owner** reads and writes their own project;
    * every other access requires the matching capability — ``project.read``
      for reads, ``project.write`` for writes — AND a per-project grant: an
      explicit ``project_members`` row, or (read only) ``public`` visibility.

    Fail-closed: empty ids, a missing/unknown project, or a storage failure all
    return :data:`_PROJECT_DENY`.
    """
    return _resolve_project_access(user_id, project_id, storage=storage, management=False)


def resolve_project_management_access(
    user_id: str,
    project_id: str,
    *,
    storage: Any = None,
) -> ProjectAccess:
    """Resolve lifecycle-independent project management access in one fetch."""
    return _resolve_project_access(user_id, project_id, storage=storage, management=True)


def user_can_access_project(
    user_id: str,
    project_id: str,
    *,
    write: bool,
    storage: Any = None,
) -> bool:
    """Return True if *user_id* may read (or write, if ``write``) *project_id*.

    Thin boolean wrapper over :func:`resolve_project_access` — composes the RBAC
    capability gate with the per-project ACL, safe to call from contexts with no
    HTTP permission middleware (memory recall and session admission). Fail-closed
    via the resolver.
    """
    acc = resolve_project_access(user_id, project_id, storage=storage)
    return acc.can_write if write else acc.can_read


def user_can_manage_project(
    user_id: str,
    project_id: str,
    *,
    write: bool,
    storage: Any = None,
) -> bool:
    """Return whether a principal may manage a project in any lifecycle state."""
    acc = resolve_project_management_access(user_id, project_id, storage=storage)
    return acc.can_write if write else acc.can_read


class WorkstreamProjectVisibility:
    """Per-request memoized visibility predicate for project-scoped workstreams.

    Answers "may *user_id* see a workstream attached to *project_id*?" for
    listing filters and the row-access gate. Distinct from
    :func:`user_can_access_project` on purpose: that composes the RBAC
    capability (``project.read``, admin-default) with the ACL and gates active
    project *runtime* use, whereas workstream visibility is a
    tenancy question — an explicit ``project_members`` row (or ownership)
    IS the grant, no capability required, or members without ``project.read``
    would lose sight of their own shared workstreams.

    Rules (first match wins):

    * ``bypass`` instances see everything — but ONLY service-scope callers
      (the collector and other cluster machinery must never be blinded at
      the node edge; user-facing filtering happens per-principal at the
      console edge). No human principal bypasses: a private project's
      workstreams are confidential even from admins — ``admin.cluster.inspect``
      still gates the cluster-inspect *surfaces*, but a permitted admin only
      sees the private-project rows they own or are a member of.
    * No / dangling ``project_id`` → visible (a deleted project leaves the
      link behind by design — no row, no privacy to enforce).
    * Non-private visibility → visible (trusted-team default).
    * Private → the workstream's own creator, the project owner, or a
      project member; anonymous callers fail closed. A sub-agent has its
      conversation's creator, which :meth:`row_visible` looks up.
    * A storage failure while resolving a project fails closed (treated
      as private-and-not-a-member) rather than leaking on a blip.

    Project rows and membership verdicts are memoized per instance —
    construct one per request/connection, not per row.

    The saved-session list applies these rules in SQL instead, so it can page
    and count in the database: ``workstream_visible_predicate`` in
    ``core/storage/_saved.py``. A parity test pins the two together; change
    them in step.
    """

    def __init__(self, user_id: str, *, bypass: bool = False, storage: Any = None) -> None:
        self._user_id = user_id or ""
        self._bypass = bypass
        self._storage = storage
        self._projects: dict[str, dict[str, Any] | None] = {}
        self._member: dict[str, bool] = {}

    @classmethod
    def for_request(cls, request: Any, *, storage: Any = None) -> WorkstreamProjectVisibility:
        """Build a filter for an HTTP request's authenticated principal.

        Only service-scoped tokens get a bypass instance (node→console
        machine plumbing, re-filtered per-user at the console edge);
        everyone else — admins included — filters as themselves. An admin
        holding ``admin.cluster.inspect`` reaches the cluster-inspect
        surfaces but still only sees private-project workstreams they own
        or belong to.
        """
        auth: AuthResult | None = getattr(getattr(request, "state", None), "auth_result", None)
        uid = str(getattr(auth, "user_id", "") or "")
        bypass = bool(auth is not None and auth.has_scope("service"))
        return cls(uid, bypass=bypass, storage=storage)

    @property
    def bypass(self) -> bool:
        """True when this principal sees everything (service scope only) —
        callers that transform payloads (not just drop rows) use this to
        leave them untouched."""
        return self._bypass

    @property
    def viewer(self) -> str | None:
        """The ``viewer`` argument for storage-side visibility filters.

        ``None`` (no filter) for a bypass instance, else the user id, which
        is empty for an anonymous caller.
        """
        return None if self._bypass else self._user_id

    def _resolve_storage(self) -> Any:
        if self._storage is None:
            from turnstone.core.storage._registry import get_storage

            self._storage = get_storage()
        return self._storage

    def _project(self, project_id: str) -> dict[str, Any] | None:
        if project_id not in self._projects:
            storage = self._resolve_storage()
            if storage is None:
                raise RuntimeError("storage unavailable for project visibility check")
            self._projects[project_id] = storage.get_project(project_id)
        return self._projects[project_id]

    def _is_member(self, project_id: str) -> bool:
        if project_id not in self._member:
            storage = self._resolve_storage()
            self._member[project_id] = bool(
                storage is not None and storage.is_project_member(project_id, self._user_id)
            )
        return self._member[project_id]

    def _project_grants(self, project: dict[str, Any]) -> bool:
        """The tenancy rule for one already-fetched project row.

        This deliberately governs existing-row visibility only. Fresh project
        attachment uses canonical active-project RBAC in
        :func:`ensure_project_attachable`.
        """
        if (project.get("visibility") or "private") != "private":
            return True
        if not self._user_id:
            return False
        if project.get("owner_id") == self._user_id:
            return True
        return self._is_member(str(project.get("project_id") or ""))

    def ws_visibility(self, project_id: str | None, ws_owner: str = "") -> bool | None:
        """Tri-state form of :meth:`ws_visible`.

        ``True`` visible, ``False`` denied, ``None`` undetermined — the
        project could not be resolved (storage failure). Callers that
        can retry later (the SSE event filter) use this to avoid pinning
        a verdict on a transient blip; everything else goes through
        :meth:`ws_visible`, which maps ``None`` to fail-closed.
        """
        if self._bypass:
            return True
        # Only a real string can name a project — anything else (None,
        # a test double, a corrupted row) means "no project link", not
        # "private". Keeps the undetermined/fail-closed branch for
        # genuine lookup failures rather than type noise.
        if not project_id or not isinstance(project_id, str):
            return True
        pid = project_id.strip()
        if not pid:
            return True
        if ws_owner and ws_owner == self._user_id:
            return True
        try:
            project = self._project(pid)
            if project is None:
                return True
            return self._project_grants(project)
        except Exception:
            log.warning(
                "workstream project-visibility check undetermined user=%s project=%s",
                self._user_id,
                pid,
            )
            return None

    def ws_visible(self, project_id: str | None, ws_owner: str = "") -> bool:
        """Apply the class rules to one workstream row (fail-closed).

        An undetermined verdict (storage failure) hides the row rather
        than leaking on a blip.
        """
        return self.ws_visibility(project_id, ws_owner=ws_owner) is True

    def row_visible(self, row: dict[str, Any]) -> bool:
        """:meth:`ws_visible` for one stored row; every check that takes any id goes by it.

        A sub-agent's own row names the person whose turn started it, who may have left the
        project since. The creator that counts is that of its conversation.
        """
        project_id = row.get("project_id") or ""
        if project_id and row.get("parent_call_id") is not None and not self._bypass:
            try:
                row = conversation_row(self._resolve_storage(), row)
            except Exception:
                log.warning("a sub-agent's conversation could not be read", exc_info=True)
                return False
        return self.ws_visible(project_id, ws_owner=row.get("user_id") or "")


def conversation_row(storage: Any, row: dict[str, Any]) -> dict[str, Any]:
    """The conversation that *row* belongs to: the one a sub-agent works for, else *row* itself.

    Empty when a row on the way up is gone, so that nobody counts as its creator.
    """
    while row.get("parent_call_id") is not None:
        row = storage.get_workstream(row["parent_ws_id"]) or {}
    return row


def ensure_project_attachable(
    user_id: str,
    project_id: str,
    *,
    storage: Any = None,
) -> tuple[int, str] | None:
    """Gate attaching a NEW workstream to *project_id* at create time.

    Returns ``None`` when the attach is allowed, else ``(status_code,
    message)`` for the handler to surface. Stricter than
    :meth:`WorkstreamProjectVisibility.ws_visible` in one way — a
    nonexistent project is a 400 (a dangling link on an EXISTING row is
    tolerated because project deletion leaves links behind, but minting
    a fresh dangling link is a caller error). Existing projects use the
    canonical active-runtime policy: owners retain access, while members and
    public principals need ``project.read``. Project-memory writes remain
    independently gated by ``can_write`` at the session layer.

    Fail-closed: empty ``user_id`` or a storage failure denies with 403.
    """
    pid = (project_id or "").strip()
    if not pid:
        return None
    denied = (403, "project is not available for workstream attachment")
    if not user_id:
        return denied
    try:
        if storage is None:
            from turnstone.core.storage._registry import get_storage

            storage = get_storage()
        if storage is None:
            return denied
        project = storage.get_project(pid)
        if project is None:
            return (400, "unknown project_id")
        access = _evaluate_project_row_access(
            user_id,
            project,
            storage=storage,
            management=False,
        )
        if access.can_read:
            return None
        return denied
    except Exception:
        log.warning("project attach check failed user=%s project=%s — failing closed", user_id, pid)
        return denied


# ---------------------------------------------------------------------------
# server.require_project — opt-in, default-off gate refusing projectless
# creates on the gated mounts (interactive on nodes, coordinator on the
# console). One predicate is the ONLY flag read (gate + advisory both call
# it) so authoritative and advisory logic cannot drift.
# ---------------------------------------------------------------------------

# Discriminator on the node's 400 body. The console cluster-create proxy
# surfaces ONLY this coded 400 to the operator and masks every other node
# outcome to a sanitized 502, so this string is a shared contract — import it
# on both sides rather than re-spelling the literal.
REQUIRE_PROJECT_CODE = "require_project"

# Operator-facing 400 message for an accessible source that cannot supply the
# project required by this deployment. Missing and invisible fork sources are
# rejected earlier with the same generic 404, before destination creation, so
# project enforcement cannot become a visibility oracle.
REQUIRE_PROJECT_ERROR = (
    "This deployment requires every new chat to be filed under a project. "
    "Choose a project and try again."
)


def require_project_enabled(config_store: Any) -> bool:
    """Return True iff the ``server.require_project`` gate is switched on.

    The SINGLE flag read, shared by the authoritative create gate and the
    advisory ``list_projects`` field so the two cannot diverge in logic.
    Fail-open: a missing config store (storage unwired) reads as off. The
    ConfigStore returns the registered SettingDef default (``False``) on a
    cache miss — so an unset flag is off, not ``None`` — but only because the
    SettingDef IS registered; forgetting it silently disables the feature.
    """
    return config_store is not None and bool(config_store.get("server.require_project"))


def require_project_denies_create(config_store: Any, auth: Any, project_id: Any) -> bool:
    """Return True to REFUSE a gated create under ``server.require_project``.

    Serves both gated mounts: interactive creates on nodes and coordinator
    creates on the console. Refuses only when the gate is on, the caller is
    not exempt automation, and no project is attached. The gate counts a
    project as attached only when ``project_id`` is a non-empty string after
    stripping; absent, empty, whitespace-only, or a non-string body value
    (int / bool / list / dict) all read as "no project." Treating a
    non-string as absent matches how ``_coord_create_build_kwargs`` persists
    it (``None``) and stops a truthy non-string like ``project_id: 123`` from
    stringifying past the gate and minting a projectless session while the
    create stores no project.
    Exempt identities: the ``service`` scope (channel gateway,
    scheduler) and the sessions a coordinator spawns
    (``token_source == "coordinator"`` — minted per coordinator session for
    its child spawns and sends; no current path lets that token CREATE a
    coordinator, so the exemption is child-spawn-only in practice. If a
    coordinator tool ever gains the ability to create coordinators, decide
    then whether that path should stay exempt). NOT exempt on any admin
    permission — ``admin.coordinator`` is a human-operator permission and
    would leak every operator through the gate, including the console
    coordinator launcher this gate now covers. ``console-proxy`` (the normal
    proxied human) is deliberately NOT exempt: it carries the human's own
    scopes, which never include ``service``.
    """
    if not require_project_enabled(config_store):
        return False
    if auth is not None and auth.has_scope("service"):
        return False
    if getattr(auth, "token_source", "") == "coordinator":
        return False
    return not (project_id if isinstance(project_id, str) else "").strip()


def _permissions_to_scopes(permissions: set[str]) -> frozenset[str]:
    """Derive legacy scopes from a granular permission set."""
    scopes: set[str] = set()
    if not permissions:
        return frozenset()
    for perm in permissions:
        if perm in VALID_SCOPES and perm != "service":
            scopes.update(SCOPE_HIERARCHY.get(perm, {perm}))
    # Any admin.* permission requires access to admin endpoints → approve scope
    if any(p.startswith("admin.") for p in permissions):
        scopes.update(SCOPE_HIERARCHY["approve"])
    if not scopes:
        scopes.add("read")
    return frozenset(scopes)


def require_permission(
    request: Request,
    permission: str,
    *,
    allow_service_bypass: bool = True,
) -> JSONResponse | None:
    """Return a 403 JSONResponse if the user lacks *permission*, else None.

    Call from admin handlers after the middleware scope check passes.
    By default service tokens (scope ``service``) bypass the check so
    internal cluster callers don't need per-permission grants.

    Set ``allow_service_bypass=False`` on capability-escalating permissions
    (e.g. ``coordinator.trust.send``) where a service token — even one
    whose ``user_id`` happens to match a coord owner — should still
    need an explicit permission grant.  The service scope is the
    cluster-side trust boundary; capability-escalation gates have to
    be held explicitly regardless of that trust.
    """
    from starlette.responses import JSONResponse

    auth_result: AuthResult | None = getattr(getattr(request, "state", None), "auth_result", None)
    if auth_result is None:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if allow_service_bypass and auth_result.has_scope("service"):
        return None
    if auth_result.has_permission(permission):
        return None
    return JSONResponse(
        {"error": f"Forbidden: missing '{permission}' permission"},
        status_code=403,
    )


def require_any_permission(
    request: Request,
    permissions: tuple[str, ...],
    *,
    allow_service_bypass: bool = True,
) -> JSONResponse | None:
    """OR-semantics variant of :func:`require_permission`.

    Returns ``None`` if the caller holds at least one of ``permissions``;
    otherwise a 403 naming the full set so operators know which roles
    would satisfy the gate.  Used where multiple roles legitimately
    reach the same endpoint — e.g. workstream-create accepts both
    ``workstreams.create`` (operator) and ``admin.coordinator`` (coord
    sessions spawning interactive children).  ``permissions`` is
    required and must be non-empty; the empty tuple is almost certainly
    a programmer error and would produce an always-403 gate.

    This function is the OR-equivalent of the security choke point in
    :func:`require_permission` — every branch is intentional and the
    per-branch comments below should stay accurate as the policy
    evolves.  If a future change adds or reorders a branch, the comment
    must move with it; a stale comment on a security gate is worse than
    no comment.
    """
    from starlette.responses import JSONResponse

    # Defensive: an empty tuple here means a caller mis-wired the gate
    # and would silently 403 every request — fail loud at import-adjacent
    # time so the breakage shows up in tests, not under load.
    if not permissions:
        raise ValueError("require_any_permission needs at least one permission")

    # Pull the AuthResult attached by the auth middleware.  Using
    # ``getattr`` twice survives both "no state attribute" (Starlette
    # request not yet wrapped) and "state present but auth_result
    # unset" (middleware skipped the request) — both manifest as the
    # same "no identity" outcome and route to 401, never silently
    # admitting the call.
    auth_result: AuthResult | None = getattr(getattr(request, "state", None), "auth_result", None)
    if auth_result is None:
        # Distinguishing 401 from 403 here matters: 401 tells the client
        # "we don't know who you are, retry with credentials" while a
        # 403 would suggest the identity is known but lacks the perm,
        # which would mislead operators chasing an auth bug.
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    # Service-scope bypass: inter-cluster calls (collector → node,
    # console → upstream) carry a service token and must not be blocked
    # by per-user permission grants — the service scope itself is the
    # cluster-side trust boundary.  Callers that protect a capability-
    # escalation gate (e.g. ``coordinator.trust.send``) pass
    # ``allow_service_bypass=False`` to opt out.
    if allow_service_bypass and auth_result.has_scope("service"):
        return None

    # OR-semantics happy path: any single permission in the set is
    # enough.  ``any()`` short-circuits so the linear scan is cheap
    # even on a long permissions tuple.  Note: this is a pure set
    # membership check against the AuthResult — DB role lookups
    # already happened at middleware time, so the gate stays in-process.
    if any(auth_result.has_permission(p) for p in permissions):
        return None

    # Final fallthrough: identity present, not a service, no matching
    # perm.  Listing every accepted perm in the error body gives the
    # operator an actionable remediation — "grant one of {workstreams.create,
    # admin.coordinator}" — instead of guessing which role would
    # satisfy a generic 403.
    perm_list = ", ".join(f"'{p}'" for p in permissions)
    return JSONResponse(
        {"error": f"Forbidden: missing one of {perm_list} permissions"},
        status_code=403,
    )


# ---------------------------------------------------------------------------
# Path classification
# ---------------------------------------------------------------------------

PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/",
        "/health",
        "/metrics",
        "/openapi.json",
        "/docs",
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/status",
        "/api/auth/setup",
        "/api/auth/oidc/authorize",
        "/api/auth/oidc/callback",
    }
)
PUBLIC_PREFIXES: tuple[str, ...] = ("/static/", "/shared/")

# ACME discovery/bootstrap material is public because a node does not have a
# cluster identity yet.  Everything capable of creating or changing an order
# is authenticated separately below: lacme's lightweight responder deliberately
# does not validate ACME JWS signatures or nonces itself.
ACME_PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/acme/directory",
        "/acme/new-nonce",
        "/acme/ca.pem",
    }
)

WRITE_PATHS: frozenset[str] = frozenset(
    {
        "/api/command",
        "/api/cluster/workstreams/new",
        "/api/memories",
        "/api/tts",
        # The console deletes coordinators itself on this route, so no node
        # re-checks the caller's scope.
        "/api/route/workstreams/delete",
    }
)

APPROVE_PATHS: frozenset[str] = frozenset(
    {
        "/api/_internal/config-reload",
        "/api/_internal/mcp-reload",
        "/api/_internal/model-auth-cache-invalidate",
        "/api/_internal/model-reload",
    }
)
ADMIN_PREFIX = "/api/admin/"

# Under /api/workstreams/, every method but these changes a workstream or
# spends backend capacity, so required_scope classifies by method instead of
# by verb and a new route cannot fall through to read.
_WORKSTREAM_READ_METHODS = frozenset({"GET", "HEAD"})

# POST verbs under /api/workstreams/{ws_id}/ that settle approvals: ``approve``
# resolves pending tool calls, and ``trust`` lets a coordinator's sends to its
# own subtree skip approval.
_WORKSTREAM_APPROVE_VERBS = frozenset({"approve", "trust"})

# Workspace browsing exposes node-local bytes beyond conversation history.
# Keep it at the same scope as asking the workstream to read a file.
_FILESYSTEM_RE = re.compile(r"^/api/workstreams/[^/]+/files(?:/(?:preview|content|resolve))?$")

# Matches the avatar writes: PUT /api/users/{user_id}/avatar (colour) and
# PUT or DELETE /api/users/{user_id}/avatar/picture.
_AVATAR_WRITE_RE = re.compile(r"^/api/users/[^/]+/avatar(?:/picture)?$")


def _strip_version_prefix(path: str) -> str:
    """Strip ``/v1`` prefix for path classification."""
    if path.startswith("/v1/"):
        return path[3:]
    return path


def _is_protected_acme_path(path: str) -> bool:
    """Return whether *path* is an authenticated ACME responder resource."""
    normalized = _strip_version_prefix(path)
    return (
        normalized == "/acme" or normalized.startswith("/acme/")
    ) and normalized not in ACME_PUBLIC_PATHS


# ---------------------------------------------------------------------------
# AuthResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthResult:
    """Result of successful authentication."""

    user_id: str
    scopes: frozenset[str]
    token_source: str  # "jwt", "database", "password", or service origin (e.g. "console", "cli")
    permissions: frozenset[str] = frozenset()
    token_version: str = ""  # JWT ``ver`` claim (major.minor), empty for pre-upgrade tokens
    # Non-reserved JWT claims carried through from ``validate_jwt``.  Used
    # by the console's coordinator plumbing to preserve ``coord_ws_id``
    # across the proxy re-mint and surface it on audit rows.
    extra_claims: dict[str, Any] = field(default_factory=dict)

    def has_scope(self, scope: str) -> bool:
        """Return True if this result includes *scope*."""
        return scope in self.scopes

    def has_permission(self, permission: str) -> bool:
        """Return True if this result includes *permission*."""
        return permission in self.permissions


# ---------------------------------------------------------------------------
# Tenant-filter sentinel
# ---------------------------------------------------------------------------


class _DenyFilter:
    """Sentinel: caller must short-circuit with an empty-shape response.

    Returned from the ``_effective_user_filter`` helpers on both the
    console and node sides when a non-admin, non-service caller
    carries a blank ``sub`` claim.  Callers compare with ``is``; a
    fall-through to storage with ``user_id=None`` would be a service
    escape, and ``user_id=""`` would match legacy orphan rows.  The
    sentinel lives on :mod:`turnstone.core.auth` so both modules share
    one identity — importing from a different module would silently
    fail the ``is`` check.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — debug only
        return "<DENY_EMPTY_SUB>"


DENY_EMPTY_SUB: _DenyFilter = _DenyFilter()


# ---------------------------------------------------------------------------
# Token generation and hashing
# ---------------------------------------------------------------------------


def generate_token() -> str:
    """Generate a new API token: ``ts_`` + 64 hex chars (32 random bytes)."""
    return TOKEN_PREFIX + secrets.token_hex(TOKEN_BYTES)


def hash_token(token: str) -> str:
    """Return the SHA-256 hex digest of *token*."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def token_prefix(token: str) -> str:
    """Return the first 8 characters of a raw token (for display in listings)."""
    return token[:8]


# ---------------------------------------------------------------------------
# Password hashing (bcrypt)
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    """Hash a password with bcrypt. Returns the hash as a string."""
    import bcrypt

    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against a bcrypt hash.

    Returns ``False`` immediately for non-bcrypt hashes (e.g. the ``!oidc``
    sentinel used for OIDC-provisioned users) to avoid ``ValueError`` from
    ``bcrypt.checkpw``.
    """
    import bcrypt

    if not password_hash.startswith("$2"):
        return False  # Not a bcrypt hash (e.g. OIDC sentinel)
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def parse_scopes(scopes_str: str) -> frozenset[str]:
    """Parse comma-separated scopes and expand via hierarchy.

    ``"approve"`` expands to ``{"read", "write", "approve"}``.
    """
    raw = {s.strip() for s in scopes_str.split(",") if s.strip()}
    expanded: set[str] = set()
    for scope in raw:
        expanded |= SCOPE_HIERARCHY.get(scope, frozenset({scope}))
    return frozenset(expanded & VALID_SCOPES)


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------


# The JWT secret as resolved in this process: (as configured, as resolved). In
# the server, the console and the CLI tools every reader goes through
# load_jwt_secret or jwt_secret_if_configured, so a secret:// reference is
# fetched once per process and all of them sign and verify with one value; the
# reference text is never used as a key. The channel gateway resolves its copy
# at start through its own helper.
_resolved_jwt_secret: tuple[str, str] | None = None


def configured_jwt_secret() -> str:
    """The JWT signing secret as configured, stripped.

    ``TURNSTONE_JWT_SECRET`` wins, else ``[auth] jwt_secret`` in config.toml. A
    ``secret://`` reference is returned as written; the callers resolve it.
    """
    secret = os.environ.get("TURNSTONE_JWT_SECRET", "").strip()
    if not secret:
        from turnstone.core.config import load_config

        secret = str(load_config("auth").get("jwt_secret", "")).strip()
    return secret


def _remembered_jwt_secret(configured: str) -> str | None:
    if _resolved_jwt_secret is not None and _resolved_jwt_secret[0] == configured:
        return _resolved_jwt_secret[1]
    return None


def _remember_jwt_secret(configured: str, secret: str) -> str:
    global _resolved_jwt_secret
    _resolved_jwt_secret = (configured, secret)
    return secret


def load_jwt_secret() -> str:
    """Load the JWT signing secret from env or config and resolve it once.

    Either source may hold a ``secret://`` reference. Raises :class:`SystemExit`
    if no secret is configured, if the reference cannot be resolved, or if the
    resolved value is shorter than ``_MIN_SECRET_LENGTH``. Every host calls
    this at startup; the other readers in the process then share the value.
    """
    configured = configured_jwt_secret()
    if not configured:
        log.error(
            "TURNSTONE_JWT_SECRET is required but not set. "
            'Generate one with: python -c "import secrets; print(secrets.token_hex(32))"'
        )
        raise SystemExit(1)

    secret = _remembered_jwt_secret(configured)
    if secret is None:
        from turnstone.core.secret_refs import resolve_bootstrap_secret

        secret = _remember_jwt_secret(
            configured, resolve_bootstrap_secret("[auth] jwt_secret", configured)
        )

    if len(secret) < _MIN_SECRET_LENGTH:
        log.error(
            "JWT secret must be at least %d characters. "
            'Generate one with: python -c "import secrets; print(secrets.token_hex(32))"',
            _MIN_SECRET_LENGTH,
        )
        raise SystemExit(1)
    return secret


def jwt_secret_if_configured() -> str | None:
    """The resolved JWT secret, or ``None`` when none is configured or a
    reference cannot be resolved right now.

    For paths that must not stop the process, such as a notify delivery or a
    CLI helper: they log and go on without a token. In a host that called
    :func:`load_jwt_secret` at startup this is the value it resolved.
    """
    configured = configured_jwt_secret()
    if not configured:
        return None
    secret = _remembered_jwt_secret(configured)
    if secret is not None:
        return secret
    from turnstone.core.secret_refs import try_resolve_bootstrap_secret

    secret = try_resolve_bootstrap_secret("[auth] jwt_secret", configured)
    if secret is None:
        return None
    return _remember_jwt_secret(configured, secret)


def create_jwt(
    user_id: str,
    scopes: frozenset[str],
    source: str,
    secret: str,
    expiry_hours: int = 24,
    audience: str = "",
    permissions: frozenset[str] = frozenset(),
    expiry_seconds: int | None = None,
    version: str | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Create a signed JWT with user identity, scopes, and permissions.

    ``extra_claims`` is merged after the standard claims so callers can
    embed custom fields (e.g., ``coord_ws_id`` for coordinator-minted
    tokens).  Reserved standard names (``sub``, ``scopes``, ``src``,
    ``iss``, ``iat``, ``exp``, ``aud``, ``permissions``, ``ver``) take
    precedence and cannot be overridden — attempting to do so is a
    silent no-op to prevent accidental claim spoofing.
    """
    import jwt

    if expiry_seconds is not None and expiry_seconds <= 0:
        raise ValueError("expiry_seconds must be positive")
    now = int(time.time())
    ttl = expiry_seconds if expiry_seconds is not None else expiry_hours * 3600
    payload: dict[str, Any] = {
        "sub": user_id,
        "scopes": ",".join(sorted(scopes)),
        "src": source,
        "iss": JWT_ISSUER,
        "iat": now,
        "exp": now + ttl,
    }
    if audience:
        payload["aud"] = audience
    if permissions:
        payload["permissions"] = ",".join(sorted(permissions))
    if version:
        payload["ver"] = version
    if extra_claims:
        # Matches the reserved set used by validate_jwt when extracting
        # extra_claims — keep symmetric so a future caller of create_jwt
        # can't inject nbf/jti and have them survive a validate-then-remint
        # round trip.
        reserved = {
            "sub",
            "scopes",
            "src",
            "iss",
            "iat",
            "exp",
            "aud",
            "permissions",
            "ver",
            "nbf",
            "jti",
        }
        for k, v in extra_claims.items():
            if k not in reserved:
                payload[k] = v
    return jwt.encode(payload, secret, algorithm="HS256")


def validate_jwt(token: str, secret: str, audience: str = "") -> AuthResult | None:
    """Validate a JWT and return an AuthResult, or None on failure.

    When *audience* is non-empty the ``aud`` claim is verified.  Tokens
    without an ``aud`` claim are accepted when *audience* is empty (backward
    compatibility during the rollout window).

    The ``ver`` claim (if present) is carried through on
    :attr:`AuthResult.token_version` so callers can enforce version gating
    without a second decode.
    """
    import jwt

    decode_opts: Any = None
    if not audience:
        decode_opts = {"verify_aud": False}
    try:
        # leeway=30 absorbs small clock skew between hosts (multi-replica
        # console deployments) and minor drift between mint-time and
        # validate-time within the same process.  Standard tolerance for
        # short-lived tokens; revisit if clocks are NTP-drift-prone.
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            audience=audience if audience else None,
            options=decode_opts,
            leeway=30,
        )
    except jwt.InvalidTokenError:
        return None

    user_id = payload.get("sub", "")
    scopes_str = payload.get("scopes", "")
    source = payload.get("src", "jwt")
    perms_str = payload.get("permissions", "")
    token_ver = payload.get("ver", "")

    perms = frozenset(p for p in perms_str.split(",") if p) if perms_str else frozenset()

    # Extra claims: everything the JWT standard and our own mint function
    # don't reserve.  Used by the coordinator plumbing to pull
    # ``coord_ws_id`` across the console proxy re-mint.
    reserved = {
        "sub",
        "scopes",
        "src",
        "iss",
        "iat",
        "exp",
        "aud",
        "permissions",
        "ver",
        "nbf",
        "jti",
    }
    extra = {k: v for k, v in payload.items() if k not in reserved}

    return AuthResult(
        user_id=user_id,
        scopes=parse_scopes(scopes_str),
        token_source=source,
        permissions=perms,
        token_version=token_ver,
        extra_claims=extra,
    )


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def is_public_path(path: str) -> bool:
    """Return *True* if the path should be accessible without authentication."""
    normalized = _strip_version_prefix(path)
    if normalized in PUBLIC_PATHS or normalized in ACME_PUBLIC_PATHS:
        return True
    if any(normalized.startswith(prefix) for prefix in PUBLIC_PREFIXES):
        return True
    # Console proxy: a public proxied path is still public.  Without this
    # the login/status/setup endpoints are unreachable from inside a
    # ``/node/{id}/...`` proxied page once the cookie expires — the
    # AuthMiddleware 401s the login POST before any handler runs and the
    # user is locked out of the proxied UI.
    if normalized.startswith("/node/"):
        proxied = _extract_proxied_path(normalized)
        if proxied is not None:
            if proxied in PUBLIC_PATHS:
                return True
            if any(proxied.startswith(prefix) for prefix in PUBLIC_PREFIXES):
                return True
    return False


def required_scope(method: str, path: str) -> str:
    """Return the minimum scope needed for *method* + *path*.

    Returns ``"approve"`` for admin paths and the workstream verbs that settle
    approvals, ``"write"`` for other state-modifying endpoints (every method
    but GET and HEAD under ``/api/workstreams/``), ``"read"`` otherwise.
    """
    normalized = _strip_version_prefix(path)
    normalized = normalized.rstrip("/") if normalized != "/" else normalized

    # Workstream paths need the same scope through the console's proxy routes
    # (/node/{node_id}/api/... and /node/{node_id}/v1/api/...) as on the node.
    api_path = _extract_proxied_path(normalized) if normalized.startswith("/node/") else normalized
    if api_path and _FILESYSTEM_RE.fullmatch(api_path):
        return "write"
    if (
        api_path
        and api_path.startswith("/api/workstreams/")
        and method not in _WORKSTREAM_READ_METHODS
    ):
        if method == "POST" and api_path.rsplit("/", 1)[-1] in _WORKSTREAM_APPROVE_VERBS:
            return "approve"
        return "write"

    # The responder auto-approves challenges, so every non-bootstrap ACME route
    # is a cluster-CA signing surface.  ``service`` cannot be granted through
    # user-facing token mints; check_request additionally pins the token source
    # to the dedicated enrollment identity.
    if normalized == "/acme" or normalized.startswith("/acme/"):
        return "service"

    # Admin endpoints require approve scope
    if normalized.startswith(ADMIN_PREFIX):
        return "approve"

    # Approve endpoint
    if method == "POST" and normalized in APPROVE_PATHS:
        return "approve"

    # Path-keyed internal admin actions: /api/_internal/mcp-{refresh,reconnect}/{name}
    if method == "POST" and (
        normalized.startswith("/api/_internal/mcp-refresh/")
        or normalized.startswith("/api/_internal/mcp-reconnect/")
    ):
        return "approve"

    # The node's model-status readout carries per-alias backend-auth
    # configuration (auth mode, OBO audience, exchange scopes) — data the
    # console serves only behind admin permissions — so this GET is
    # classified with the admin endpoints instead of falling to the read
    # default. Service tokens carry ``approve``, so the console collector's
    # fan-out and scheduler lanes pass unchanged.
    if normalized == "/api/_internal/model-status":
        return "approve"

    # Write endpoints
    if method == "POST" and normalized in WRITE_PATHS:
        return "write"
    # Watch cancel has a path parameter: /api/watches/{id}/cancel, on the node or proxied
    if (
        method == "POST"
        and api_path
        and api_path.startswith("/api/watches/")
        and api_path.endswith("/cancel")
    ):
        return "write"
    # Memory delete: /api/memories/{name}
    if method == "DELETE" and normalized.startswith("/api/memories/"):
        return "write"
    # Avatar changes, the caller's own included: read means no writes.
    if method in ("PUT", "DELETE") and _AVATAR_WRITE_RE.match(normalized):
        return "write"

    # Console proxy routes: /node/{node_id}/api/{tail} or /node/{node_id}/v1/api/{tail}
    if method == "POST" and normalized.startswith("/node/"):
        proxied = _extract_proxied_path(normalized)
        if proxied:
            if proxied in APPROVE_PATHS:
                return "approve"
            if proxied.startswith("/api/_internal/mcp-refresh/") or proxied.startswith(
                "/api/_internal/mcp-reconnect/"
            ):
                return "approve"
            if proxied in WRITE_PATHS:
                return "write"

    # Proxied avatar changes: /node/.../api/users/{user_id}/avatar[/picture].
    if method in ("PUT", "DELETE") and normalized.startswith("/node/"):
        proxied = _extract_proxied_path(normalized)
        if proxied and _AVATAR_WRITE_RE.match(proxied):
            return "write"

    return "read"


def _extract_proxied_path(normalized: str) -> str | None:
    """Extract the inner API path from a console proxy route."""
    parts = normalized.split("/", 4)  # ['', 'node', '{id}', 'api'|'v1', ...]
    if len(parts) < 5:
        return None
    if parts[3] == "api":
        return "/api/" + parts[4]
    if parts[3] == "v1":
        remainder = parts[4]
        if remainder.startswith("api/"):
            return "/api/" + remainder[4:]
    return None


# ---------------------------------------------------------------------------
# Request checking
# ---------------------------------------------------------------------------


def check_request(
    method: str,
    path: str,
    auth_header: str | None,
    cookie_header: str | None = None,
    *,
    jwt_secret: str = "",
    jwt_audience: str = "",
    jwt_version: str = "",
    storage: Any = None,
    cookie_name: str,
    oidc_bearer: OIDCBearerContext | None = None,
) -> tuple[bool, int, str, AuthResult | None]:
    """Validate a request.

    Checks ``Authorization: Bearer <token>`` first, then falls back to the
    *cookie_name* cookie.  Token types are auto-detected:

    - Contains ``.`` → JWT (validated with *jwt_secret*)
    - Starts with ``ts_`` → API token (looked up in *storage* by hash)
    - Any other JWT, sent in the header, when *oidc_bearer* is given → IdP
      access token (never read from the cookie)

    Returns ``(allowed, status_code, message, auth_result)``.
    """
    if is_public_path(path):
        return True, 200, "", None

    # Extract token from header or cookie
    raw_token = _extract_bearer(auth_header)
    if raw_token is None:
        raw_token = _extract_cookie(cookie_header, cookie_name)
        oidc_bearer = None

    if not raw_token:
        return False, 401, "Unauthorized: missing or invalid token", None

    # Authenticate (single decode — version checked afterward)
    result = _authenticate_token(
        raw_token,
        jwt_secret=jwt_secret,
        jwt_audience=jwt_audience,
        storage=storage,
        oidc_bearer=oidc_bearer,
    )
    if result is None:
        return False, 401, "Unauthorized: missing or invalid token", None

    is_protected_acme = _is_protected_acme_path(path)
    is_enrollment_token = result.token_source == TLS_ACME_TOKEN_SOURCE
    if is_protected_acme and not is_enrollment_token:
        return False, 403, "Forbidden: token is not valid for ACME enrollment", None
    if is_enrollment_token and not is_protected_acme:
        return False, 403, "Forbidden: ACME enrollment token is not valid for this resource", None

    # Version gate — reject tokens minted by a different major.minor.
    # Tokens without a ``ver`` claim are accepted (backward compat).
    if jwt_version and result.token_version and result.token_version != jwt_version:
        return False, 401, "version_mismatch", None

    # Check scope
    needed = required_scope(method, path)
    if not result.has_scope(needed):
        return False, 403, f"Forbidden: token lacks '{needed}' scope", None

    return True, 200, "", result


def _authenticate_token(
    token: str,
    *,
    jwt_secret: str = "",
    jwt_audience: str = "",
    storage: Any = None,
    oidc_bearer: OIDCBearerContext | None = None,
) -> AuthResult | None:
    """Identify token type and authenticate it."""
    # 1. JWT (contains dots) — attempt validation, fall through on failure
    if "." in token and jwt_secret:
        try:
            jwt_result = validate_jwt(token, jwt_secret, audience=jwt_audience)
        except Exception:
            jwt_result = None
        if jwt_result is not None:
            return jwt_result

    # 2. API token (starts with ts_) — look up in storage
    if token.startswith(TOKEN_PREFIX) and storage is not None:
        return _authenticate_api_token(token, storage)

    # 3. IdP access token — only when the deployment opted in
    if oidc_bearer is not None and storage is not None and token.count(".") == 2:
        return _authenticate_oidc_access_token(token, oidc_bearer, storage)

    return None


# ---------------------------------------------------------------------------
# IdP access tokens as API credentials
# ---------------------------------------------------------------------------

#: ``token_source`` of a request authenticated by an IdP access token.
OIDC_BEARER_TOKEN_SOURCE = "oidc-bearer"

# The most such a caller gets, whatever the user's roles allow in a browser:
# another application acting for the user may run and read workstreams, and
# may neither settle approvals nor administer the deployment.
_OIDC_BEARER_SCOPES: frozenset[str] = frozenset({"read", "write"})

# One JWKS refetch per window for access tokens naming an unknown key, so a
# stream of forged ``kid`` values cannot turn into a stream of IdP requests.
_OIDC_BEARER_JWKS_REFETCH_INTERVAL_S = 60.0

# The cached key set is replaced once it is this old even when every token
# names a key it holds, so a key the IdP withdrew stops being trusted within
# the hour instead of at the next restart.  When the refresh fails the cached
# set stays in use and the refresh is retried once per refetch window.
_OIDC_BEARER_JWKS_MAX_AGE_S = 3600.0


class OIDCBearerContext(NamedTuple):
    """What validating an IdP access token needs: the config and the cached key set."""

    config: OIDCConfig
    jwks_data: dict[str, Any]


def _authenticate_oidc_access_token(
    token: str, oidc_bearer: OIDCBearerContext, storage: Any
) -> AuthResult | None:
    """Validate an IdP access token and resolve it to an existing user.

    The user is matched by Entra ``oid``+``tid`` when the token carries them
    (``sub`` differs per application there), else by ``(issuer, sub)``.  No
    user is provisioned here: someone who never signed in through the browser
    has no account, no roles and no captured credential, and is refused.
    """
    config = oidc_bearer.config
    try:
        claims = validate_api_access_token(token, oidc_bearer.jwks_data, config)
    except OIDCError as exc:
        log.info("oidc.bearer: token refused: %s", exc)
        return None

    oid = str(claims.get("oid") or "")
    tid = str(claims.get("tid") or "")
    if oid and tid:
        identities = storage.list_oidc_identities_by_oid(config.issuer, oid, tid)
    else:
        identity = storage.get_oidc_identity(config.issuer, str(claims["sub"]))
        identities = [identity] if identity is not None else []
    user_ids = {identity["user_id"] for identity in identities}
    if len(user_ids) != 1:
        log.info(
            "oidc.bearer: token refused: %s",
            "no user has signed in with this identity"
            if not user_ids
            else "identity is linked to more than one user",
        )
        return None
    user_id = user_ids.pop()
    if storage.get_user(user_id) is None:
        log.info("oidc.bearer: token refused: identity references a missing user")
        return None

    # Scopes come from the user's whole role authority, as a browser session's
    # do, and are then capped; the permissions lose what the cap excludes.
    perms = _load_user_permissions(storage, user_id)
    return AuthResult(
        user_id=user_id,
        scopes=_permissions_to_scopes(perms) & _OIDC_BEARER_SCOPES,
        token_source=OIDC_BEARER_TOKEN_SOURCE,
        permissions=frozenset(
            perm for perm in perms if perm != "approve" and not perm.startswith("admin.")
        ),
    )


def _authenticate_api_token(token: str, storage: Any) -> AuthResult | None:
    """Validate an API token against the database."""
    tok_hash = hash_token(token)
    row = storage.get_api_token_by_hash(tok_hash)
    if row is None:
        return None

    # Check expiry
    expires = row.get("expires")
    if expires:
        from datetime import UTC, datetime

        now = datetime.now(UTC)
        try:
            exp_dt = datetime.fromisoformat(expires).replace(tzinfo=UTC)
        except (ValueError, TypeError):
            return None  # malformed expiry → treat as expired
        if exp_dt < now:
            return None

    perms = _load_user_permissions(storage, row["user_id"]) if storage else set()
    return AuthResult(
        user_id=row["user_id"],
        scopes=parse_scopes(row["scopes"]),
        token_source="database",
        permissions=frozenset(perms),
    )


# ---------------------------------------------------------------------------
# Token extraction helpers
# ---------------------------------------------------------------------------


def _extract_bearer(header: str | None) -> str | None:
    """Extract the token from ``Bearer <token>`` header value."""
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return None


def _extract_cookie(cookie_header: str | None, name: str) -> str | None:
    """Extract a named value from a ``Cookie`` header."""
    if not cookie_header:
        return None
    for pair in cookie_header.split(";"):
        pair = pair.strip()
        if "=" in pair:
            k, v = pair.split("=", 1)
            if k.strip() == name:
                return v.strip()
    return None


# ---------------------------------------------------------------------------
# Cookie helpers for login/logout endpoints
# ---------------------------------------------------------------------------


def make_set_cookie(
    token: str, cookie_name: str, max_age: int = 86400, *, secure: bool | None = None
) -> str:
    """Return a ``Set-Cookie`` header value that stores the auth token.

    *cookie_name* selects the per-surface cookie (``AUTH_COOKIE_SERVER`` /
    ``AUTH_COOKIE_CONSOLE``) so co-hosted surfaces don't share a jar slot.
    When *secure* is ``None`` (default) the ``Secure`` flag is set
    unconditionally.  Pass ``secure=False`` only for plaintext development.
    *max_age* defaults to 24 hours to match the default JWT expiry.
    """
    val = f"{cookie_name}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}"
    if secure is None or secure:
        val += "; Secure"
    return val


def make_clear_cookie(cookie_name: str) -> str:
    """Return a ``Set-Cookie`` header value that expires the named auth cookie."""
    return f"{cookie_name}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"


def is_secure_request(headers: dict[str, str], scheme: str = "") -> bool:
    """Return ``True`` if the request arrived over HTTPS.

    Checks the URL scheme and the ``X-Forwarded-Proto`` header (set by
    reverse proxies and load balancers).
    """
    if scheme == "https":
        return True
    proto = headers.get("x-forwarded-proto", "")
    return proto.lower() == "https"


# ---------------------------------------------------------------------------
# Login rate limiter
# ---------------------------------------------------------------------------


class LoginRateLimiter:
    """Sliding-window rate limiter for login attempts.

    Tracks per-key (IP or username) attempt timestamps and rejects when
    *max_attempts* are exceeded within *window_seconds*.
    """

    MAX_KEYS: int = 50_000

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300) -> None:
        self._max_attempts = max_attempts
        self._window = window_seconds
        self._attempts: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``.

        Does **not** record a new attempt — call :meth:`record` after a
        failed login so successful logins don't consume the budget.
        """
        now = time.monotonic()
        with self._lock:
            timestamps = self._attempts.get(key)
            if timestamps is None:
                return True, 0
            # Prune expired
            cutoff = now - self._window
            timestamps[:] = [t for t in timestamps if t > cutoff]
            if not timestamps:
                del self._attempts[key]
                return True, 0
            if len(timestamps) >= self._max_attempts:
                retry_after = int(timestamps[0] - cutoff) + 1
                return False, max(retry_after, 1)
            return True, 0

    def record(self, key: str) -> None:
        """Record a failed login attempt."""
        now = time.monotonic()
        with self._lock:
            if len(self._attempts) >= self.MAX_KEYS and key not in self._attempts:
                return  # prevent memory exhaustion
            self._attempts.setdefault(key, []).append(now)

    def cleanup(self, max_age: float = 600.0) -> int:
        """Remove stale entries older than *max_age* seconds."""
        now = time.monotonic()
        cutoff = now - max_age
        with self._lock:
            stale = [k for k, ts in self._attempts.items() if all(t <= cutoff for t in ts)]
            for k in stale:
                del self._attempts[k]
        return len(stale)


# ---------------------------------------------------------------------------
# Service token manager (auto-rotating JWTs for service-to-service auth)
# ---------------------------------------------------------------------------


class ServiceTokenManager:
    """Auto-rotating service JWT.  Thread-safe.

    The :attr:`token` property returns a valid JWT, re-minting transparently
    when the current token is within *refresh_margin* of expiry.
    """

    def __init__(
        self,
        user_id: str,
        scopes: frozenset[str],
        source: str,
        secret: str,
        audience: str = "",
        expiry_hours: int = 1,
        refresh_margin: float = 0.2,
    ) -> None:
        self._user_id = user_id
        self._scopes = scopes
        self._source = source
        self._secret = secret
        self._audience = audience
        self._expiry_hours = expiry_hours
        self._margin_seconds = expiry_hours * 3600 * refresh_margin
        self._token: str = ""
        self._expires_at: float = 0.0
        self._lock = threading.Lock()

    def _mint(self) -> None:
        self._token = create_jwt(
            user_id=self._user_id,
            scopes=self._scopes,
            source=self._source,
            secret=self._secret,
            expiry_hours=self._expiry_hours,
            audience=self._audience,
        )
        self._expires_at = time.time() + self._expiry_hours * 3600
        log.debug("Service JWT minted for %s (expires in %dh)", self._user_id, self._expiry_hours)

    @property
    def token(self) -> str:
        """Return current token, re-minting if near expiry."""
        with self._lock:
            if time.time() >= self._expires_at - self._margin_seconds:
                self._mint()
            return self._token

    @property
    def bearer_header(self) -> dict[str, str]:
        """Return an ``Authorization`` header dict with the current token."""
        return {"Authorization": f"Bearer {self.token}"}


# ---------------------------------------------------------------------------
# Shared ASGI middleware
# ---------------------------------------------------------------------------


async def _oidc_bearer_context(
    request: Request, auth_header: str | None
) -> OIDCBearerContext | None:
    """Return what validating this request's IdP access token needs, else ``None``.

    ``None`` unless the deployment accepts access tokens and the header holds
    an asymmetrically signed JWT, so a session JWT or API token costs one
    header parse.  Refreshes the cached key set (rate-limited) when the token
    names a key it lacks, which is how IdP key rotation is picked up, and when
    the set has reached its maximum age, which is how a withdrawn key is
    dropped.  A deployment whose discovery failed at startup retries it here
    (cooldown-limited), so API callers recover without a browser sign-in.
    """
    token = _extract_bearer(auth_header)
    if not token or token.count(".") != 2:
        return None
    import jwt

    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError:
        return None
    if header.get("alg") not in _ALLOWED_ID_TOKEN_ALGS:
        return None
    app_state = request.app.state
    config = oauth_context(app_state).oidc_config
    if (
        config is not None
        and not config.enabled
        and config.api_allowed_clients
        and config.api_required_scope
    ):
        # Discovery failed at startup (IdP briefly unreachable).  The browser
        # sign-in handlers heal that; do the same here, or a deployment whose
        # only traffic is API callers answers 401 until someone restarts it.
        await maybe_rediscover_oidc(app_state)
        config = oauth_context(app_state).oidc_config
    if config is None or not config.api_bearer_enabled:
        return None

    jwks_data: dict[str, Any] | None = getattr(app_state, "jwks_data", None)
    kid = header.get("kid")
    now = time.monotonic()
    fresh_at: float | None = getattr(app_state, "oidc_bearer_jwks_fresh_monotonic", None)
    if fresh_at is None:
        # First access token since startup: the set was fetched at discovery.
        fresh_at = app_state.oidc_bearer_jwks_fresh_monotonic = now
    expired = now - fresh_at >= _OIDC_BEARER_JWKS_MAX_AGE_S
    if (expired or not _resolve_kid(jwks_data, kid)) and config.jwks_uri:
        last: float | None = getattr(app_state, "oidc_bearer_jwks_refetch_monotonic", None)
        if last is None or now - last >= _OIDC_BEARER_JWKS_REFETCH_INTERVAL_S:
            app_state.oidc_bearer_jwks_refetch_monotonic = now
            fetched = await _refetch_jwks_locked(request, config.jwks_uri, kid, force=expired)
            if fetched is not None:
                jwks_data = fetched
                app_state.oidc_bearer_jwks_fresh_monotonic = now
    if jwks_data is None:
        return None
    return OIDCBearerContext(config, jwks_data)


class AuthMiddleware:
    """ASGI middleware that enforces bearer-token / cookie authentication.

    Parameterized by *jwt_audience* so the same class serves both the node
    server (``JWT_AUD_SERVER``) and the console (``JWT_AUD_CONSOLE``).
    """

    def __init__(
        self,
        app: ASGIApp,
        jwt_audience: str = "",
        jwt_version: str = "",
        *,
        cookie_name: str,
    ) -> None:
        self.app = app
        self._jwt_audience = jwt_audience
        self._jwt_version = jwt_version
        self._cookie_name = cookie_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        from starlette.requests import Request
        from starlette.responses import JSONResponse

        request = Request(scope)
        # Skip auth for CORS preflight — CORSMiddleware handles it
        if request.method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        jwt_secret = getattr(request.app.state, "jwt_secret", "")
        storage = getattr(request.app.state, "auth_storage", None)
        method = request.method
        path = request.url.path
        auth_header = request.headers.get("Authorization")
        cookie_header = request.headers.get("Cookie")
        allowed, status, msg, auth_result = check_request(
            method,
            path,
            auth_header,
            cookie_header,
            jwt_secret=jwt_secret,
            jwt_audience=self._jwt_audience,
            jwt_version=self._jwt_version,
            storage=storage,
            cookie_name=self._cookie_name,
            oidc_bearer=await _oidc_bearer_context(request, auth_header),
        )
        if not allowed:
            body: dict[str, Any] = {"error": msg}
            if msg == "version_mismatch":
                body["error"] = "Unauthorized: session expired after server upgrade"
                body["code"] = "version_mismatch"
            response = JSONResponse(body, status_code=status)
            await response(scope, receive, send)
            return

        # Set user_id in log context and stash auth result for handlers
        if auth_result and auth_result.user_id:
            from turnstone.core.log import ctx_user_id

            ctx_user_id.set(auth_result.user_id)
        if "state" not in scope:
            scope["state"] = {}
        scope["state"]["auth_result"] = auth_result
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# Shared auth endpoint handlers
# ---------------------------------------------------------------------------


async def handle_auth_login(request: Request, audience: str, cookie_name: str) -> Response:
    """Shared ``POST /api/auth/login`` handler.

    Authenticates via username:password or a raw stored API token, returning
    a JWT and setting the auth cookie.  *audience* selects the JWT ``aud``
    claim (``JWT_AUD_SERVER`` or ``JWT_AUD_CONSOLE``).
    """
    from starlette.responses import JSONResponse

    from turnstone.core.web_helpers import read_json_or_400

    body = await read_json_or_400(request)
    if isinstance(body, JSONResponse):
        return body

    jwt_secret = getattr(request.app.state, "jwt_secret", "")
    storage = getattr(request.app.state, "auth_storage", None)
    login_limiter: LoginRateLimiter | None = getattr(request.app.state, "login_limiter", None)

    username = body.get("username", "")
    password = body.get("password", "")
    if not isinstance(username, str) or not isinstance(password, str):
        return JSONResponse({"error": "username and password must be strings"}, status_code=400)
    client_ip = request.client.host if request.client else "unknown"

    # Check login rate limits (per-IP and per-username)
    if login_limiter is not None:
        ip_ok, ip_retry = login_limiter.check(f"ip:{client_ip}")
        if not ip_ok:
            return JSONResponse(
                {"error": "Too many login attempts"},
                status_code=429,
                headers={"Retry-After": str(ip_retry)},
            )
        if username:
            user_ok, user_retry = login_limiter.check(f"user:{username}")
            if not user_ok:
                return JSONResponse(
                    {"error": "Too many login attempts"},
                    status_code=429,
                    headers={"Retry-After": str(user_retry)},
                )

    result: AuthResult | None = None
    user: dict[str, Any] | None = None

    if username and password and storage is not None:
        # Enforce OIDC-only mode: reject password login when disabled
        oidc_config = oauth_context(request.app.state).oidc_config
        if oidc_config and oidc_config.enabled and not oidc_config.password_enabled:
            return JSONResponse(
                {"error": "Password login is disabled — use SSO"},
                status_code=403,
            )
        user = storage.get_user_by_username(username)
        if user and verify_password(password, user["password_hash"]):
            # Derive scopes and permissions from assigned roles
            perms = _session_permissions(storage, user["user_id"])
            if isinstance(perms, JSONResponse):
                return perms
            scopes = _permissions_to_scopes(perms)
            result = AuthResult(
                user_id=user["user_id"],
                scopes=scopes,
                token_source="password",
                permissions=frozenset(perms),
            )
    elif body.get("token"):
        # JWT exchange would bypass live-role renewal checks and reset expiry.
        token = body["token"]
        if isinstance(token, str) and token.startswith(TOKEN_PREFIX) and storage is not None:
            result = _authenticate_api_token(token, storage)

    if result is None:
        # Record failed attempt for rate limiting
        if login_limiter is not None:
            login_limiter.record(f"ip:{client_ip}")
            if username:
                login_limiter.record(f"user:{username}")
        return JSONResponse({"error": "Invalid credentials"}, status_code=401)

    jwt_token = ""
    if jwt_secret:
        jwt_token = create_jwt(
            user_id=result.user_id,
            scopes=result.scopes,
            source=result.token_source,
            secret=jwt_secret,
            audience=audience,
            permissions=result.permissions,
            version=jwt_version_slot(),
        )

    role = "full" if result.has_scope("write") else "read"
    scopes_str = ",".join(sorted(result.scopes))
    resp_body: dict[str, Any] = {
        "status": "ok",
        "role": role,
        "scopes": scopes_str,
        "can_refresh": _can_refresh_session(result.token_source, result.scopes),
    }
    if result.permissions:
        resp_body["permissions"] = ",".join(sorted(result.permissions))
    if jwt_token:
        resp_body["jwt"] = jwt_token
    if result.user_id:
        resp_body["user_id"] = result.user_id
        resp_body.update(_identity_fields(storage, result.user_id, user))

    secure = is_secure_request(dict(request.headers), request.url.scheme)
    response = JSONResponse(resp_body)
    cookie_value = jwt_token if jwt_token else body.get("token", "")
    if cookie_value:
        response.headers["Set-Cookie"] = make_set_cookie(cookie_value, cookie_name, secure=secure)
    return response


async def handle_auth_logout(request: Request, cookie_name: str) -> Response:
    """Shared ``POST /api/auth/logout`` handler — clear auth cookie."""
    from starlette.responses import JSONResponse

    response = JSONResponse({"status": "ok"})
    response.headers["Set-Cookie"] = make_clear_cookie(cookie_name)
    return response


async def handle_auth_status(request: Request) -> Response:
    """Shared ``GET /api/auth/status`` handler — login UI state detection."""
    from starlette.responses import JSONResponse

    storage = getattr(request.app.state, "auth_storage", None)

    has_users = False
    if storage is not None:
        try:
            has_users = await asyncio.to_thread(storage.count_users) > 0
        except Exception:
            log.warning("Failed to check user existence for auth status", exc_info=True)

    # OIDC configuration
    oidc_config = oauth_context(request.app.state).oidc_config
    oidc_enabled = bool(oidc_config and oidc_config.enabled)

    resp: dict[str, Any] = {
        "auth_enabled": True,
        "has_users": has_users,
        "setup_required": not has_users,
    }
    if oidc_enabled and oidc_config is not None:
        resp["oidc_enabled"] = True
        resp["oidc_provider_name"] = oidc_config.provider_name
        resp["password_enabled"] = oidc_config.password_enabled

    return JSONResponse(resp)


async def handle_auth_setup(request: Request, audience: str, cookie_name: str) -> Response:
    """Shared ``POST /api/auth/setup`` handler — create first admin user.

    Only works when zero users exist.  Returns JWT on success.
    """
    from starlette.responses import JSONResponse

    storage = getattr(request.app.state, "auth_storage", None)
    jwt_secret = getattr(request.app.state, "jwt_secret", "")

    if storage is None:
        return JSONResponse({"error": "Storage not available"}, status_code=503)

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

    if not is_valid_username(username):
        return JSONResponse(
            {"error": "Invalid username (1-64 chars: letters, digits, . _ -)"},
            status_code=400,
        )
    if not display_name:
        return JSONResponse({"error": "display_name is required"}, status_code=400)
    if len(password) < 8:
        return JSONResponse({"error": "Password must be at least 8 characters"}, status_code=400)

    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)

    # Atomic: insert only if no users exist (prevents TOCTOU race)
    try:
        created = storage.create_first_user(user_id, username, display_name, pw_hash)
    except Exception:
        return JSONResponse({"error": "Storage error"}, status_code=503)
    if not created:
        return JSONResponse({"error": "Setup already completed"}, status_code=409)

    # Assign admin role to the first user — fail setup if this breaks,
    # otherwise the admin is created with read-only access and locked out.
    try:
        storage.assign_role(user_id, "builtin-admin", "")
    except Exception:
        log.error("Failed to assign admin role to first user %s — aborting setup", user_id)
        # Roll back the user creation so setup can be retried
        try:
            storage.delete_user(user_id)
        except Exception:
            log.error("Failed to roll back user %s during setup abort", user_id, exc_info=True)
        return JSONResponse(
            {"error": "Failed to assign admin role. Ensure migrations have run."},
            status_code=503,
        )

    # Derive permissions from roles
    perms = _session_permissions(storage, user_id)
    if isinstance(perms, JSONResponse):
        log.error(
            "First user %s has no permissions after role assignment — aborting setup", user_id
        )
        try:
            storage.delete_user(user_id)
        except Exception:
            log.error("Failed to roll back user %s during setup abort", user_id, exc_info=True)
        return JSONResponse(
            {"error": "Failed to load permissions. Ensure migrations have run."},
            status_code=503,
        )
    scopes = _permissions_to_scopes(perms)
    from turnstone.core.avatars import assign_avatar_color

    assign_avatar_color(storage, user_id, display_name, username)
    jwt_token = ""
    if jwt_secret:
        jwt_token = create_jwt(
            user_id=user_id,
            scopes=scopes,
            source="password",
            secret=jwt_secret,
            audience=audience,
            permissions=frozenset(perms),
            version=jwt_version_slot(),
        )

    resp_body: dict[str, Any] = {
        "status": "ok",
        "user_id": user_id,
        "username": username,
        **_identity_fields(storage, user_id),
        "role": "full",
        "scopes": ",".join(sorted(scopes)),
        "can_refresh": _can_refresh_session("password", scopes),
    }
    if perms:
        resp_body["permissions"] = ",".join(sorted(perms))
    if jwt_token:
        resp_body["jwt"] = jwt_token

    secure = is_secure_request(dict(request.headers), request.url.scheme)
    response = JSONResponse(resp_body)
    if jwt_token:
        response.headers["Set-Cookie"] = make_set_cookie(jwt_token, cookie_name, secure=secure)
    return response


def _identity_fields(
    storage: Any, user_id: str, user: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The signed-in person's ``username``, ``display_name`` and ``avatar``.

    ``username`` is the login name, and ``display_name`` falls back to it when
    the account has none.  The UI's user chip reads ``display_name`` and
    ``avatar`` from every response that sets the session (login, setup,
    refresh) and from whoami, so none of them leaves the chip without a name.
    ``user_id`` is an opaque uuid, never shown.  ``user`` is the account's
    users row when the caller already holds it.  Best-effort: a storage miss,
    or a principal with no users row, returns ``{}`` and the client keeps its
    generic placeholder.
    """
    if user is None:
        if storage is None or not user_id:
            return {}
        try:
            user = storage.get_user(user_id)
        except Exception:
            return {}
    if not isinstance(user, dict):
        return {}
    fields: dict[str, Any] = {}
    username = user.get("username")
    if username:
        fields["username"] = username
    display = user.get("display_name") or username
    if display:
        fields["display_name"] = display
    try:
        from turnstone.core.avatars import descriptor_for_user

        fields["avatar"] = descriptor_for_user(storage, user)
    except Exception:
        log.debug("avatar descriptor unavailable for %s", user_id, exc_info=True)
    return fields


async def handle_auth_whoami(request: Request, cookie_name: str) -> Response:
    """Shared ``GET /api/auth/whoami`` handler — return authenticated user info.

    Includes the JWT ``exp`` claim (epoch seconds) so the frontend can
    schedule a pre-emptive refresh before the cookie expires.  HttpOnly
    on the cookie itself means JS can't read the JWT body directly; the
    server has to surface ``exp`` separately.
    """
    from starlette.responses import JSONResponse

    auth_result: AuthResult | None = getattr(request.state, "auth_result", None)
    if not auth_result or not auth_result.user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    resp: dict[str, Any] = {
        "user_id": auth_result.user_id,
        "scopes": ",".join(sorted(auth_result.scopes)),
        "can_refresh": _can_refresh_session(auth_result.token_source, auth_result.scopes),
    }
    identity = _identity_fields(
        getattr(request.app.state, "auth_storage", None), auth_result.user_id
    )
    # whoami's ``username`` has always carried the display name, unlike the
    # login name it holds on login, setup and refresh; it keeps that meaning.
    if "display_name" in identity:
        identity["username"] = identity["display_name"]
    resp.update(identity)
    if auth_result.permissions:
        resp["permissions"] = ",".join(sorted(auth_result.permissions))
    # Surface the cookie/JWT expiry so the client can schedule refresh.
    # Decoded without re-validating (auth middleware already validated).
    cookie_token = request.cookies.get(cookie_name, "")
    if cookie_token:
        try:
            import jwt as _jwt

            unverified = _jwt.decode(cookie_token, options={"verify_signature": False})
            exp_value = unverified.get("exp")
            if isinstance(exp_value, int | float):
                resp["exp"] = int(exp_value)
        except Exception:
            # Best-effort surfacing; absence just disables proactive refresh.
            pass
    return JSONResponse(resp)


async def handle_auth_refresh(request: Request, audience: str, cookie_name: str) -> Response:
    """Shared ``POST /api/auth/refresh`` handler — re-mint the auth cookie.

    Requires a currently-valid, non-service password/OIDC session.
    Re-resolves the user's permissions from storage so a role change
    propagates within one refresh cycle (rather than persisting until
    the original token's natural expiry).  Returns the same JSON shape
    as ``/api/auth/login`` so clients can reuse the success-path code,
    and sets a fresh ``Set-Cookie`` header.

    Sliding-window: each successful refresh extends the session by the
    full default TTL.  An attacker who steals the cookie can keep
    extending it as long as the user record exists — same exposure as
    a stolen long-lived cookie, just with the refresh hop.  Mitigated
    by short-lived original cookies + standard cookie hygiene
    (HttpOnly, Secure, SameSite=Lax) which we already set.
    """
    from starlette.responses import JSONResponse

    auth_result: AuthResult | None = getattr(request.state, "auth_result", None)
    if not auth_result or not auth_result.user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)
    if not _can_refresh_session(auth_result.token_source, auth_result.scopes):
        return JSONResponse({"error": "Credential cannot renew a human session"}, status_code=403)

    jwt_secret = getattr(request.app.state, "jwt_secret", "")
    storage = getattr(request.app.state, "auth_storage", None)

    # An outage must not extend stale claims. The existing cookie remains valid
    # until expiry, so the browser can retry a 503 without treating it as logout.
    user_id = auth_result.user_id
    resolved = _session_permissions(storage, user_id)
    if isinstance(resolved, JSONResponse):
        return resolved
    perms = frozenset(resolved)
    scopes = _permissions_to_scopes(resolved)

    if not jwt_secret:
        return JSONResponse({"error": "JWT signing not configured"}, status_code=503)

    new_token = create_jwt(
        user_id=user_id,
        scopes=scopes,
        source=auth_result.token_source,
        secret=jwt_secret,
        audience=audience,
        permissions=perms,
        version=jwt_version_slot(),
    )

    role = "full" if "write" in scopes else "read"
    resp_body: dict[str, Any] = {
        "status": "ok",
        "role": role,
        "scopes": ",".join(sorted(scopes)),
        "user_id": user_id,
        "jwt": new_token,
        "can_refresh": _can_refresh_session(auth_result.token_source, scopes),
    }
    # The client stores this body the way it stores whoami's; without the
    # identity fields it would drop the chip's name on every refresh.
    resp_body.update(_identity_fields(storage, user_id))
    if perms:
        resp_body["permissions"] = ",".join(sorted(perms))
    # Surface the new cookie's exp (epoch seconds) so the frontend can
    # populate sessionStorage permissions AND schedule the next refresh
    # off the refresh response itself, without a follow-up /whoami round
    # trip.  Decoded without re-validating — we just minted it.  Mirrors
    # the same pattern handle_auth_whoami uses for the cookie's exp.
    try:
        import jwt as _jwt

        unverified = _jwt.decode(new_token, options={"verify_signature": False})
        exp_value = unverified.get("exp")
        if isinstance(exp_value, int | float):
            resp_body["exp"] = int(exp_value)
    except Exception:
        # Best-effort surfacing; absence falls the client back to its
        # whoami-based reschedule path.
        pass

    response = JSONResponse(resp_body)
    secure = is_secure_request(dict(request.headers), request.url.scheme)
    response.headers["Set-Cookie"] = make_set_cookie(new_token, cookie_name, secure=secure)
    return response


def _build_oidc_redirect_uri(oidc_config: OIDCConfig) -> str:
    """Build the OIDC callback redirect URI from the pinned ``redirect_base``.

    ``initialize_oidc_state`` refuses to enable OIDC unless ``redirect_base``
    is set, so any caller reaching this point may assume it is non-empty.
    A previous Host-header fallback was removed because a permissive front
    proxy could let an attacker spoof ``Host`` and mint an authorize URL
    pointing to an attacker-controlled callback origin.
    """
    return f"{oidc_config.redirect_base}/v1/api/auth/oidc/callback"


async def handle_oidc_authorize(request: Request, audience: str) -> Response:
    """Shared ``GET /api/auth/oidc/authorize`` handler — redirect to IdP."""
    from starlette.responses import JSONResponse, RedirectResponse

    oidc_config = oauth_context(request.app.state).oidc_config
    if oidc_config is not None and not oidc_config.enabled:
        # Self-heal a transient boot-time discovery outage: the LOGIN path is a
        # rediscovery trigger too, not just the obo mint path. Without this, a
        # single-node install (or one where every node booted during the outage)
        # would keep login dark until an operator restart — the exact symptom
        # maybe_rediscover_oidc exists to fix. No-op unless discovery_retryable.
        await maybe_rediscover_oidc(request.app.state)
        oidc_config = oauth_context(request.app.state).oidc_config
    if not oidc_config or not oidc_config.enabled:
        return JSONResponse({"error": "OIDC not configured"}, status_code=404)

    # Rate limit — prevents flooding oidc_pending_states table
    login_limiter: LoginRateLimiter | None = getattr(request.app.state, "login_limiter", None)
    client_ip = request.client.host if request.client else "unknown"
    if login_limiter is not None:
        ip_ok, _ip_retry = login_limiter.check(f"ip:{client_ip}")
        if not ip_ok:
            return RedirectResponse("/?oidc_error=Too+many+login+attempts", status_code=302)
        login_limiter.record(f"ip:{client_ip}")  # Count every authorize to bound pending states

    storage = getattr(request.app.state, "auth_storage", None)
    if storage is None:
        return JSONResponse({"error": "Storage not available"}, status_code=503)

    # Require setup to be complete before allowing OIDC login
    try:
        users_count = await asyncio.to_thread(storage.count_users)
    except Exception:
        return JSONResponse({"error": "Storage unavailable"}, status_code=503)
    if users_count == 0:
        return JSONResponse(
            {"error": "Initial setup required before OIDC login"},
            status_code=403,
        )

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = generate_pkce_verifier()

    # Store pending state in database
    await asyncio.to_thread(
        storage.create_oidc_pending_state, state, nonce, code_verifier, audience
    )

    # Build redirect URI (pinned by TURNSTONE_OIDC_REDIRECT_BASE)
    redirect_uri = _build_oidc_redirect_uri(oidc_config)

    url = build_authorize_url(oidc_config, redirect_uri, state, nonce, code_verifier)
    return RedirectResponse(url, status_code=302)


_OIDC_STATE_CLEANUP_INTERVAL_S = 60.0


def _resolve_kid(jwks: dict[str, Any] | None, kid: str | None) -> bool:
    """Return True iff *jwks* contains the supplied *kid* (or has a single key when kid is None)."""
    if jwks is None:
        return False
    keys = jwks.get("keys", [])
    if not isinstance(keys, list):
        return False
    if kid is None:
        return len(keys) == 1
    return any(isinstance(k, dict) and k.get("kid") == kid for k in keys)


async def _refetch_jwks_locked(
    request: Request, jwks_uri: str, kid: str | None, *, force: bool = False
) -> dict[str, Any] | None:
    """Acquire the per-app JWKS refetch lock, re-check the cache, and refetch on miss.

    Returns the JWKS dict on success or ``None`` if the fetch failed.  When
    another concurrent caller already refreshed the cache to include *kid*
    we return the existing snapshot without issuing another network call.
    *force* skips that re-check and always fetches: the caller wants the
    cached set replaced because of its age, not because a key is missing.
    """
    lock = getattr(request.app.state, "jwks_refetch_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        request.app.state.jwks_refetch_lock = lock
    http_client = getattr(request.app.state, "oidc_http_client", None)
    async with lock:
        cached: dict[str, Any] | None = getattr(request.app.state, "jwks_data", None)
        if not force and _resolve_kid(cached, kid):
            return cached
        try:
            fresh = await fetch_jwks(jwks_uri, client=http_client)
        except Exception:
            log.warning("JWKS fetch failed from %s", jwks_uri, exc_info=True)
            return None
        request.app.state.jwks_data = fresh
        return fresh


async def handle_oidc_callback(request: Request, audience: str, cookie_name: str) -> Response:
    """Shared ``GET /api/auth/oidc/callback`` handler — exchange code, provision user, issue JWT."""
    from starlette.responses import JSONResponse, RedirectResponse

    oidc_config = oauth_context(request.app.state).oidc_config
    if oidc_config is not None and not oidc_config.enabled:
        # Self-heal a transient boot-time discovery outage on the login path too
        # (see handle_oidc_authorize). A user mid-flow whose authorize landed on
        # a recovered node can still complete the callback here.
        await maybe_rediscover_oidc(request.app.state)
        oidc_config = oauth_context(request.app.state).oidc_config
    if not oidc_config or not oidc_config.enabled:
        return JSONResponse({"error": "OIDC not configured"}, status_code=404)

    storage = getattr(request.app.state, "auth_storage", None)
    jwt_secret = getattr(request.app.state, "jwt_secret", "")

    if storage is None:
        return JSONResponse({"error": "Storage not available"}, status_code=503)

    # Rate limiting
    login_limiter: LoginRateLimiter | None = getattr(request.app.state, "login_limiter", None)
    client_ip = request.client.host if request.client else "unknown"
    if login_limiter is not None:
        ip_ok, ip_retry = login_limiter.check(f"ip:{client_ip}")
        if not ip_ok:
            return RedirectResponse("/?oidc_error=Too+many+login+attempts", status_code=302)

    # Lazy cleanup of expired pending states — gated to once per
    # _OIDC_STATE_CLEANUP_INTERVAL_S so a high-rate callback path
    # doesn't fire a full DELETE per login.
    last_cleanup = getattr(request.app.state, "oidc_last_cleanup_monotonic", 0.0)
    now_mono = time.monotonic()
    if now_mono - last_cleanup > _OIDC_STATE_CLEANUP_INTERVAL_S:
        request.app.state.oidc_last_cleanup_monotonic = now_mono
        try:
            await asyncio.to_thread(storage.cleanup_expired_oidc_states, OIDC_STATE_TTL_SECONDS)
        except Exception:
            log.debug("OIDC state cleanup failed", exc_info=True)

    def _record_oidc_failure() -> None:
        if login_limiter is not None:
            login_limiter.record(f"ip:{client_ip}")

    # Check for IdP error
    error = request.query_params.get("error", "")
    if error:
        _record_oidc_failure()
        desc = request.query_params.get("error_description", error)
        return RedirectResponse(f"/?oidc_error={urllib.parse.quote(desc)}", status_code=302)

    # Validate state
    state = request.query_params.get("state", "")
    pending = await asyncio.to_thread(storage.pop_oidc_pending_state, state, OIDC_STATE_TTL_SECONDS)
    if not pending:
        _record_oidc_failure()
        return RedirectResponse("/?oidc_error=Login+session+expired", status_code=302)

    # Build redirect URI (must match what was sent in authorize)
    redirect_uri = _build_oidc_redirect_uri(oidc_config)

    try:
        # Exchange code for tokens
        code = request.query_params.get("code", "")
        http_client = getattr(request.app.state, "oidc_http_client", None)
        tokens = await exchange_code(
            oidc_config,
            code,
            redirect_uri,
            pending["code_verifier"],
            client=http_client,
        )
        id_token = tokens.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise OIDCError("Token endpoint response missing id_token")

        # Validate ID token against cached JWKS keys (no I/O).
        # On unknown kid, refresh JWKS once (async) for key rotation.
        jwks_data: dict[str, Any] | None = getattr(request.app.state, "jwks_data", None)
        if jwks_data is None and oidc_config.jwks_uri:
            # Lazy fetch: JWKS may have failed at startup but IdP recovered.
            # Coalesced via the per-app refetch lock so concurrent callbacks
            # don't fan out N parallel JWKS GETs.
            jwks_data = await _refetch_jwks_locked(request, oidc_config.jwks_uri, kid=None)
        if jwks_data is None:
            return RedirectResponse("/?oidc_error=OIDC+temporarily+unavailable", status_code=302)

        try:
            id_claims = validate_id_token(
                id_token,
                jwks_data,
                oidc_config,
                pending["nonce"],
            )
        except OIDCKeyNotFoundError:
            # Key rotation: re-fetch JWKS once (coalesced) and retry.
            import jwt as _jwt

            try:
                _kid = _jwt.get_unverified_header(id_token).get("kid")
            except Exception:
                _kid = None
            log.info("JWKS key not found — refreshing for possible key rotation")
            refreshed = await _refetch_jwks_locked(request, oidc_config.jwks_uri, kid=_kid)
            if refreshed is None:
                raise
            jwks_data = refreshed
            id_claims = validate_id_token(
                id_token,
                jwks_data,
                oidc_config,
                pending["nonce"],
            )

        # Verify setup is complete
        users_count = await asyncio.to_thread(storage.count_users)
        if users_count == 0:
            return RedirectResponse("/?oidc_error=Initial+setup+required", status_code=302)

        # Provision or match user (chains apply_role_mapping +
        # potentially a write to user_roles — wrap as a unit).
        user = await asyncio.to_thread(provision_oidc_user, storage, oidc_config, id_claims)

    except OIDCError as exc:
        log.warning("OIDC callback failed: %s", exc)
        _record_oidc_failure()
        return RedirectResponse("/?oidc_error=Authentication+failed", status_code=302)
    except Exception:
        log.exception("OIDC callback error")
        _record_oidc_failure()
        return RedirectResponse("/?oidc_error=Authentication+failed", status_code=302)

    perms = await asyncio.to_thread(_session_permissions, storage, user["user_id"])
    if isinstance(perms, JSONResponse):
        return perms

    # Capture the IdP refresh token as the user's single OBO credential (issue #551). A storage
    # error while capturing stays best-effort: login proceeds, and the mint path surfaces the
    # missing credential on the reconnect rail. A capture refused because the identity no longer
    # links the user fails the sign-in.
    if oidc_config.capture_user_credential:
        idp_refresh_token = tokens.get("refresh_token")
        token_store = oauth_context(request.app.state).token_store
        if not isinstance(idp_refresh_token, str) or not idp_refresh_token:
            log.info(
                "oidc.capture: no refresh_token in token response (user=%s) — "
                "check the IdP allows offline_access for this client",
                user["user_id"],
            )
        elif token_store is None:
            log.warning(
                "oidc.capture: enabled but no token encryption key configured — "
                "credential NOT captured (user=%s)",
                user["user_id"],
            )
        else:
            try:
                # Written only while the identity this sign-in matched still links the user: an
                # unlink that lands meanwhile can never be undone by the credential coming back.
                identity_issuer, identity_subject = oidc_identity_key(oidc_config, id_claims)
                captured = await asyncio.to_thread(
                    token_store.capture_oidc_credential,
                    user["user_id"],
                    identity_issuer,
                    identity_subject,
                    refresh_token=idp_refresh_token,
                )
            except Exception:
                log.exception("oidc.capture: failed to persist credential")
            else:
                if not captured:
                    # The admin unlinked this identity while the sign-in was in flight: no
                    # credential and no session for it.
                    log.warning(
                        "oidc.capture: identity unlinked during sign-in (user=%s)", user["user_id"]
                    )
                    _record_oidc_failure()
                    return RedirectResponse("/?oidc_error=Authentication+failed", status_code=302)
                # Re-login is the OBO restore moment (#836): a dropped
                # obo catalog (credential unlinked / mint rejected) has
                # no consent flow to heal through, so warm this user's
                # pools now — live sessions pick the tools back up via
                # their listeners. Gated on a LIVE session: routine SSO
                # re-logins by users with nothing open must not fan out
                # mints and transport connects at deployment scale.
                # Fire-and-forget; a failure changes nothing about login
                # (the credential is already persisted; the JWT is not
                # yet issued) — the helper owns the swallow.
                try_prime_user_pools(
                    getattr(request.app.state, "mcp_client", None),
                    user["user_id"],
                    require_live_listener=True,
                    context="oidc-capture",
                )

    # Issue the role-derived Turnstone JWT.
    scopes = _permissions_to_scopes(perms)
    jwt_token = ""
    if jwt_secret:
        # Bind the JWT to the audience stored at /authorize so it cannot be
        # silently re-targeted at the callback's handler-supplied audience.
        # ``pending["audience"]`` is always present (NOT NULL TEXT column,
        # filled by create_oidc_pending_state); falling back to *audience*
        # only matters if the column ever holds an empty string.
        jwt_audience = pending.get("audience") or audience
        jwt_token = create_jwt(
            user_id=user["user_id"],
            scopes=scopes,
            source="oidc",
            secret=jwt_secret,
            audience=jwt_audience,
            permissions=frozenset(perms),
            version=jwt_version_slot(),
        )

    # Set cookie and redirect to app
    response = RedirectResponse("/?oidc_success=1", status_code=302)
    if jwt_token:
        secure = is_secure_request(dict(request.headers), request.url.scheme)
        response.headers["Set-Cookie"] = make_set_cookie(jwt_token, cookie_name, secure=secure)
    return response
