"""MCP (Model Context Protocol) client manager.

Connects to external MCP tool servers and exposes their tools, resources,
and prompts alongside turnstone's built-in capabilities.

Architecture: the MCP SDK is fully async, but turnstone's ChatSession is
synchronous.  We bridge the two by running a dedicated asyncio event loop
in a daemon thread.  ``call_tool_sync`` and the other sync entry points
submit their coroutines to that loop through ``_submit_root``, and primes
run there as background work (``_submit_prime``); shutdown drains both
before it stops the loop.

Refresh: two mechanisms keep tool/resource/prompt lists up-to-date:
  1. Push notifications — servers declaring ``listChanged`` on the
     respective capability trigger immediate refresh.
  2. Manual — ``/mcp refresh [server]`` triggers ``refresh_sync()``.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import contextvars
import functools
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import signal
import ssl
import threading
import time
import urllib.parse
import uuid
import weakref
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import anyio
import httpx2
import mcp.client.stdio as mcp_stdio
import mcp.types as mcp_types
from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.caching import MAX_TTL_MS, CacheEntry, CacheKey, ClientResponseCache
from mcp.client.extension import UnexpectedClaimedResult
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.client.subscriptions import (
    ListenNotSupportedError,
    Subscription,
    SubscriptionLost,
    listen,
)

# Private SDK name: the response hooks run before httpx2 builds a redirect's next request, so they
# apply the transport's origin rule themselves. A rename fails this import, at startup.
from mcp.shared._httpx_utils import _within_origin
from mcp_types.version import (
    HANDSHAKE_PROTOCOL_VERSIONS,
    LATEST_MODERN_VERSION,
    MODERN_PROTOCOL_VERSIONS,
)
from pydantic import ValidationError

from turnstone.core.attachments import (
    IMAGE_SIZE_CAP,
    MODEL_IMAGE_MIMES,
    classify_upload,
    sniff_image_mime,
    stored_upload_content,
)
from turnstone.core.config import load_config
from turnstone.core.http_failures import find_tls_error
from turnstone.core.images import validate_image
from turnstone.core.log import get_logger
from turnstone.core.mcp_http_parsers import (
    MAX_INSUFFICIENT_SCOPE_REPORTED,
    is_valid_scope_token,
    parse_www_authenticate_error,
    parse_www_authenticate_scope,
)
from turnstone.core.mcp_oauth import (
    TokenLookupResult,
    emit_oauth_failure_audit,
    get_obo_access_token_classified,
    get_user_access_token_classified,
    is_user_scoped_auth,
    server_row_disabled,
)
from turnstone.core.oauth.context import oauth_context
from turnstone.core.sse_limits import MAX_SSE_EVENT_SIZE
from turnstone.ui.colors import visible

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Sequence

    from jsonschema.protocols import Validator
    from pydantic_core import ErrorDetails

    from turnstone.core.mcp_utils import ConnectFailureKind

log = get_logger("turnstone.mcp")


# ---------------------------------------------------------------------------
# Transport URL hygiene (per-user OAuth bearer transmission)
# ---------------------------------------------------------------------------


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def _validate_oauth_user_url(url: str) -> None:
    """Reject MCP server URLs that would transmit a bearer token in plaintext.

    Pool dispatch attaches the per-user OAuth bearer to the
    ``Authorization`` header; ``http://`` URLs would leak it in transit.
    Only the exact loopback hostnames in ``_LOOPBACK_HOSTS`` are exempt;
    a ``*.localhost`` suffix bypass is intentionally NOT honored because
    RFC 6761 localhost-zone resolution is configuration-dependent
    (custom resolvers, hosts file, split-horizon DNS, Docker overlays
    can map ``foo.localhost`` to non-loopback IPs and silently break
    the bearer-confidentiality guarantee).
    """
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme == "https":
        return
    hostname = (parsed.hostname or "").lower()
    if scheme == "http" and hostname in _LOOPBACK_HOSTS:
        return
    raise ValueError(
        "MCP servers with auth_type='oauth_user' must use https:// (loopback http:// excepted)"
    )


# ---------------------------------------------------------------------------
# stdio server process groups
# ---------------------------------------------------------------------------

# The SDK starts each stdio server in a new session, so the server's pid is also
# its process group id. The SDK kills that group only when the server ignores its
# closed stdin; a server that exits cleanly, the correct response, leaves every
# helper it started running (#1226). The group id stays reserved while any member
# lives, so the transport owner stops what is left once ``stdio_client`` exits.
# Nothing public exposes the pid: the owner sets a sink in its context while it
# enters ``stdio_client``, and the SDK's spawn function, wrapped below, records
# into it. Elsewhere the sink is unset and the SDK behaves as shipped.
_stdio_server_pids: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "_stdio_server_pids", default=None
)
# How long helpers get to exit on SIGTERM before SIGKILL. The server's own window
# is the SDK's, and has passed by the time this one starts.
_STDIO_GROUP_GRACE_S = 1.0
_STDIO_GROUP_POLL_S = 0.05


def _install_stdio_pid_recorder() -> None:
    if os.name != "posix":
        return  # the SDK's Windows Job Object already ends the whole tree
    # Private SDK name. If it goes, helpers leak as before; test_mcp_stdio_process_group fails
    # rather than this import.
    spawn = getattr(mcp_stdio, "_create_platform_compatible_process", None)
    if spawn is None:
        log.warning("MCP SDK stdio spawn hook not found; server helpers may outlive servers")
        return

    async def _recording_spawn(*args: Any, **kwargs: Any) -> Any:
        process = await spawn(*args, **kwargs)
        sink = _stdio_server_pids.get()
        if sink is not None:
            sink.append(process.pid)
        return process

    mcp_stdio._create_platform_compatible_process = _recording_spawn


_install_stdio_pid_recorder()


def _signal_probe(send: Callable[[int, int], None], target: int) -> bool:
    """Probe with signal 0; only ESRCH proves *target* is gone."""
    try:
        send(target, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # processes we may not signal still count
    return True


def _server_leftovers_alive(pgid: int) -> bool:
    """Whether a reaped stdio server's process group still has members.

    The SDK reaps the server before ``stdio_client`` exits, and the id cannot be
    reused while any member lives. A live process holding the server's pid
    therefore means the group emptied and the id now belongs to someone else.
    """
    return _signal_probe(os.killpg, pgid) and not _signal_probe(os.kill, pgid)


async def _stop_stdio_server_group(pgid: int) -> None:
    """SIGTERM what is left of a stdio server's group, then SIGKILL after the grace."""
    if not _server_leftovers_alive(pgid):
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + _STDIO_GROUP_GRACE_S
    try:
        while _server_leftovers_alive(pgid) and time.monotonic() < deadline:
            await asyncio.sleep(_STDIO_GROUP_POLL_S)
    finally:
        # Also when cancelled mid-grace: escalate now, never leave them running.
        if _server_leftovers_alive(pgid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)


# ---------------------------------------------------------------------------
# HTTP failure introspection (response-hook carrier)
# ---------------------------------------------------------------------------
#
# The MCP SDK's ``streamable_http`` transport answers a request that got an error status (400 and
# up) with a JSON-RPC error: the server's own error body when it sent one, else a stand-in (-32601
# "Not Found" for a 404 before a session, -32600 "Session terminated" for a 404 on a held one,
# -32603 for any other status). A redirect it does not follow (a 301, 302, 303, 307 or 308 with a
# location httpx2 can resolve) fails the request with -32600 naming the location, its body unread;
# any other 3xx, one whose location httpx2 can't resolve included, is not an error to it, and its
# body is read as the answer. The status and headers never reach the caller.
# A request that fails in transit reaches the caller as ``MCPError(CONNECTION_CLOSED)``, its cause
# raised in the task that hosts the transport (a failed connect, a cut JSON answer) or logged at
# debug level (a cut SSE stream); or the caller keeps waiting after the transport has died.
# To recover upstream auth, lost-session and server failures, every HTTP connection gets an
# ``httpx2.AsyncClient`` from :func:`_make_capturing_http_client`, passed to
# ``streamable_http_client(http_client=...)``. Its response hook runs when the headers arrive,
# before the transport reads the body, so the carrier holds the status before the SDK drops it.


# Defensive cap on the number of tools we accept from any single MCP server's ``tools/list``
# catalog, across all its pages; it also bounds how many pages are read (see ``_list_catalog``).
# Real servers expose at most a few dozen tools; a misconfigured or hostile upstream returning
# thousands would amplify both memory (one OpenAI tool dict per entry) and downstream BM25 reindex
# cost. Mirrors the ``_MAX_ERROR_TEXT_LEN`` / ``MAX_INSUFFICIENT_SCOPE_REPORTED`` ceilings: we
# truncate rather than reject so partial visibility beats zero visibility, and emit a warning so
# operators can investigate.
_MAX_TOOLS_PER_SERVER = 1000

# Defensive caps mirroring ``_MAX_TOOLS_PER_SERVER`` for the resource and
# prompt list paths discovered in :meth:`MCPClientManager._connect_one_pool`
# (RFC §3.2 for resources, §3.3 for prompts). Real MCP servers expose at
# most a few dozen of each; a
# hostile or misconfigured upstream returning thousands would amplify
# memory (one dict per entry) plus downstream rendering cost. Truncate
# rather than reject so partial visibility beats zero visibility, and
# emit a warning so operators can investigate.
_MAX_RESOURCES_PER_SERVER = 1000
_MAX_RESOURCE_TEMPLATES_PER_SERVER = 1000
_MAX_PROMPTS_PER_SERVER = 1000

# Follow-up pages in a row that may add nothing new before a catalog walk stops. MCP allows an
# empty page that still carries a cursor (a server can filter each page per caller), so a few are
# read past; a run this long is taken for a server that ignores its cursor or pages forever.
_MAX_PAGES_WITHOUT_PROGRESS = 10

# Upper bound on concurrent per-user pool primes at ChatSession start. Servers
# are warmed in parallel (so one slow/unreachable upstream can't stall the rest)
# but capped so a deployment with many oauth_user servers doesn't fire a
# thundering herd of connects on every session start.
_PRIME_MAX_CONCURRENCY = 4

# One row per ``*/list_changed`` kind: notification type → kind label.
# The static AND pool notification handlers drive all three catalog kinds
# through this table (plus their kind → bound-method maps, which stay
# mypy-checked attribute access rather than name-string tables) so the
# debounce/coalesce/log/spawn protocol exists exactly once per path — a
# protocol change cannot silently diverge between kinds. Exact-type lookup
# is safe: the SDK's discriminated-union parser instantiates these concrete
# classes, never subclasses.
_LIST_CHANGED_KINDS: dict[type, str] = {
    mcp_types.ToolListChangedNotification: "tools",
    mcp_types.ResourceListChangedNotification: "resources",
    mcp_types.PromptListChangedNotification: "prompts",
}


def try_prime_user_pools(
    mcp_client: Any,
    user_id: str | None,
    *,
    require_live_listener: bool = False,
    context: str = "prime",
) -> None:
    """Best-effort per-user pool prime: schedule and swallow, never raise.

    The ONE copy of the fire-and-forget prime idiom shared by the
    session-construction, acting-user-change, and OIDC capture-success
    call sites — three hand-synced copies had already drifted.
    ``mcp_client`` is duck-typed (session and auth tests stub it): a
    client without the prime surface, or a falsy ``user_id``, is a
    silent no-op, matching the guards this replaces. Failures never
    propagate — a prime is an optimisation, and neither login nor
    session construction may fail on it. ``require_live_listener``
    gates on an open session to heal (the OIDC capture site: priming on
    every routine SSO re-login would warm transports and mint tokens
    for users with nothing open, at deployment scale).
    """
    if not user_id or not hasattr(mcp_client, "prime_user_pools"):
        return
    try:
        if require_live_listener and not (
            hasattr(mcp_client, "has_live_session_listener")
            and mcp_client.has_live_session_listener(user_id)
        ):
            return
        mcp_client.prime_user_pools(user_id)
    except Exception:
        log.debug(
            "MCP pool prime scheduling failed (%s) user=%s",
            context,
            user_id,
            exc_info=True,
        )


# How long a node trusts its own pending-consent DELETE before re-running it on
# the next dispatch success. Bounds two things at once: the hot-path SQL rate
# (at most one DELETE per (user, server) per window) and the staleness of a
# consent badge written by ANOTHER node after this node's last clear.
_PENDING_CONSENT_CLEAR_TTL_SECONDS = 300.0

# Size threshold that triggers opportunistic pruning of the cleared-pairs TTL
# map. Purely memory hygiene — a pruned pair costs one extra SQL DELETE on its
# next success, never a correctness change.
_PENDING_CONSENT_CLEARED_MAX = 4096


def _exception_summary(exc: BaseException) -> str:
    """``Type: message`` for a server's recorded error, or the bare type when the message is empty.

    Type and message only, never a traceback: the exception chain can carry a request whose
    headers hold a bearer token (see :meth:`MCPClientManager._record_refresh_failure`).
    """
    detail = str(exc)
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _classify_http_status(
    status: int | None,
) -> Literal["auth_401", "auth_403", "transport"] | None:
    """Classify captured HTTP failures; a captured 404 must be on a held session."""
    if status == 401:
        return "auth_401"
    if status == 403:
        return "auth_403"
    if status == 404 or (status is not None and 500 <= status < 600):
        return "transport"
    return None


def _has_established_session(headers: httpx2.Headers) -> bool:
    """True when *headers* belong to a request on an established session: a 2025-11-25
    ``mcp-session-id``, or a 2026-07-28 request's protocol headers."""
    return bool(headers.get("mcp-session-id")) or (
        headers.get("mcp-protocol-version") in MODERN_PROTOCOL_VERSIONS
        and headers.get("mcp-method") not in (None, "server/discover")
    )


def _classify_http_exception(
    exc: BaseException,
) -> Literal["auth_401", "auth_403", "transport"] | None:
    """Classify a request exception: a status error by its status (a 404 only on an established
    session), and a broken connection as a transport failure."""
    if isinstance(exc, httpx2.HTTPStatusError):
        status = exc.response.status_code
        if status == 404 and not _has_established_session(exc.request.headers):
            return None
        return _classify_http_status(status)
    if isinstance(
        exc,
        httpx2.NetworkError
        | httpx2.ConnectTimeout
        | httpx2.ReadTimeout
        | httpx2.WriteTimeout
        | httpx2.RemoteProtocolError
        | ssl.SSLError,
    ):
        # Pool saturation and local framing errors do not prove the connection is dead.
        return "transport"
    return None


def _is_dead_transport(exc: BaseException, *, capture: _AuthCapture | None = None) -> bool:
    """True when *exc* means the MCP session's transport is dead and the
    session must be torn down and rebuilt (vs a protocol-level rejection
    from a still-healthy connection).

    Captured HTTP failures and owner death are authoritative. A server that restarted and
    dropped its session map answers our held session with a 404, which the response hook
    records on *capture*, as it does a 5xx. No SDK error code or message marks a lost session:
    the SDK's stand-in for that 404, -32600 "Session terminated", is also plain
    ``INVALID_REQUEST``, and a healthy session-owning server can return a protocol error with that
    message. Without those signals, the session's anyio in-memory streams have two death modes:

    1. **Local stream torn down** — the GET/SSE or POST stream died (idle close,
       peer reset, keep-alive expiry) and the ``ClientSession`` object survives
       with a closed write stream, so ``list_tools``/``call_tool`` raises
       :class:`anyio.ClosedResourceError` / :class:`anyio.BrokenResourceError`.
    2. **Transport-swallowed** — a request that failed in transit reaches the caller as
       ``MCPError(CONNECTION_CLOSED)`` (-32000), its cause raised in the transport's host task or
       logged at debug level; or the underlying HTTP connection is gone / unrecoverable
       mid-exchange. Every ``NetworkError`` ({Connect,Read,Write,Close}Error), the
       Connect/Read/Write timeouts, and ``RemoteProtocolError`` qualify, from httpx2, the client
       every HTTP connection uses — notably a read/idle timeout on a long-lived stream, which is NOT
       a builtin ``TimeoutError`` and would otherwise be misread as a healthy "other" failure.
       ``PoolTimeout`` is deliberately EXCLUDED: it means connection-pool saturation, not a dead
       connection — evicting the session wouldn't relieve the pressure and would trip the shared
       breaker for all users on transient load. A TLS alert arriving after the handshake can
       escape httpx2 as a raw ``ssl.SSLError`` and also proves the connection failed.

    Transport owners can report these failures inside nested task groups, alongside the
    cancellations that teardown caused. Inspect their non-cancellation leaves.
    The raw-socket variants (``BrokenPipeError`` / ``ConnectionResetError`` /
    ``EOFError``) are kept for the stdio transport and defense-in-depth.
    """
    if capture is not None and _classify_http_status(capture.status) == "transport":
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_is_dead_transport(leaf) for leaf in _failure_leaves(exc))
    if isinstance(
        exc,
        anyio.ClosedResourceError
        | anyio.BrokenResourceError
        | BrokenPipeError
        | ConnectionResetError
        | EOFError
        | _TransportClosedError
        | _CapturedHTTPError,
    ):
        return True
    if _classify_http_exception(exc) == "transport":
        return True
    return isinstance(exc, MCPError) and exc.error.code == mcp_types.CONNECTION_CLOSED


@dataclass
class _AuthCapture:
    """Observed auth, held-session 404, or 5xx failure, before the SDK loses its status.

    ``first_error`` is the first JSON-RPC request the server answered with an error status (400 and
    up) or with a 3xx judged unfollowed (:func:`_is_followed_post_redirect`), with whether it
    carried a session id: what a failed connect is worded from (:func:`classify_connect_failure`)
    whatever exception the SDK raises for it. It leaves out anything but a request (a notification
    or the client's own answer), whose error status the SDK ignores. ``first_error_redirect`` says
    whether that answer was a redirect with a location httpx2 can resolve
    (:func:`_redirect_target`). Only then does the SDK fail the request with its own text, naming
    the location; it reads the body of any other 3xx as the answer, so that text is the server's.
    """

    status: int | None = None
    www_authenticate: str | None = None
    first_error: tuple[int, bool] | None = None
    first_error_redirect: bool = False
    negotiated: bool = False

    def reset(self, *, negotiated: bool = False) -> None:
        """Reset captured status fields; preserve *negotiated* when reusing a session."""
        self.status = None
        self.www_authenticate = None
        self.first_error = None
        self.first_error_redirect = False
        self.negotiated = negotiated


class _PoolDispatchRetryRequested(BaseException):  # noqa: N818
    """Module-private signal: the auth_401 branch wants the sync caller to retry.

    Inherits :class:`BaseException` (not ``Exception``) so that nothing in
    the SDK / anyio path accidentally swallows it inside an ``except
    Exception`` block. ``_dispatch_pool_sync`` is the only caller that
    catches it and the only handler that re-issues the dispatch on a
    fresh ``asyncio.Task`` via ``run_coroutine_threadsafe``.
    """


class _PoolServerDisabledError(Exception):
    """Module-private signal: a call that holds its pool entry found the server disabled or removed.

    Raised by ``_dispatch_pool_with_entry_call`` after it re-reads the server's row; each pool
    dispatcher turns it into the ``mcp_server_disabled`` refusal.
    """


class _CapturedHTTPError(ConnectionError):
    """A snapshot of the failed connection's status, safe to carry across the sync bridge."""

    def __init__(self, capture: _AuthCapture) -> None:
        self.capture = _AuthCapture(capture.status, capture.www_authenticate)
        super().__init__(f"MCP server returned HTTP {capture.status}")


class _NotMcpResponseError(Exception):
    """An initialize request answered with something other than an MCP message.

    ``answer`` describes what came back, for the operator: the content type, or what was wrong
    with a JSON answer.
    """

    def __init__(self, answer: str) -> None:
        self.answer = answer
        super().__init__(answer)


class _ErrorAnswerError(Exception):
    """An initialize request answered with a JSON-RPC error the SDK cannot read.

    JSON-RPC 2.0 answers a request it cannot parse or read with an error whose id is null, and the
    SDK's schema requires an id. ``code`` and ``message`` are the server's.
    """

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code = code
        self.message = message
        self.data = data
        super().__init__(f"{code}: {message}")


def _error_answer(content: bytes) -> _ErrorAnswerError | None:
    """The JSON-RPC error *content* holds, or None when it holds none or not one JSON-RPC allows
    (an integer code and a string message)."""
    try:
        body = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0":
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None
    code, message = error.get("code"), error.get("message", "")
    if not isinstance(code, int) or isinstance(code, bool) or not isinstance(message, str):
        return None
    return _ErrorAnswerError(code, message, error.get("data"))


def _inject_jsonrpc_error_id(content: bytes, request_id: Any) -> mcp_types.JSONRPCError | None:
    """Build a valid :class:`mcp_types.JSONRPCError` with *request_id* from an id-less JSON-RPC
    error payload in *content*, or return ``None``."""
    if not isinstance(request_id, str | int) or isinstance(request_id, bool):
        return None
    err = _error_answer(content)
    if err is None:
        return None
    return mcp_types.JSONRPCError(
        jsonrpc="2.0",
        id=request_id,
        error=mcp_types.ErrorData(code=err.code, message=err.message, data=err.data),
    )


def _is_sdk_result_error(exc: BaseException) -> bool:
    """Return True when *exc* is a client-side tool/schema validation or extension result error
    raised by :class:`ClientSession` after receiving a valid server response.

    That includes the SDK's refusal of a request for input (a 2026-07-28 ``InputRequiredResult``),
    which it raises as a plain ``RuntimeError``. Its text is the only discriminator, so
    ``test_an_input_request_is_breaker_neutral`` drives one through a real server.
    """
    # A cyclic output schema can exhaust the validator's recursion limit after a valid reply.
    if isinstance(exc, ValidationError | UnexpectedClaimedResult | RecursionError):
        return True
    if type(exc) is RuntimeError:
        msg = str(exc)
        return (
            "has an output schema but did not return structured content" in msg
            or msg.startswith("Invalid structured content returned by tool ")
            or msg.startswith("Invalid schema for tool ")
            or msg.startswith("Server returned InputRequiredResult;")
        )
    return False


class _TransportClosedError(ConnectionError):
    """The transport owner exited while an operation was waiting for its response."""


class MCPShutdownError(RuntimeError):
    """The MCP client refused or stopped work because it is shutting down or not running.

    ``started`` is True when shutdown cancelled the work after it began on the client's loop, so a
    tool call may already have reached its server; False when the work was refused before it
    started. Shutdown is not a server failure: it never counts against a circuit breaker.
    """

    def __init__(self, message: str = "MCP client is shutting down", *, started: bool = False):
        super().__init__(message)
        self.started = started


# Timeout for each read of the DELETE that ends a session, which the client sends while its
# transport's owner unwinds. Shorter than the owner's escalated wait (``_OWNER_CANCEL_GRACE_S``),
# so a server that never answers it cannot keep the owner running once its one cancel has been
# spent. It bounds each read, not the request: a server that trickles its answer is cut off only
# by the connection test's own bound, and a saved server's owner is left to finish on its own.
# From mcp 2.4 the SDK sends it even when the transport collapsed on a network error (its scope
# already cancelled), shielded and abandoned after 5 s: an owner whose server stopped answering
# ends up to this long after the error, and the SDK logs a warning when the DELETE fails.
_SESSION_END_TIMEOUT_S = 3.0
# The SDK's own client defaults, kept on ours: 30 s to connect, write or wait for the pool, and
# 300 s for a read, since a server may hold a response stream open.
_MCP_HTTP_TIMEOUT_S = 30.0
_MCP_SSE_READ_TIMEOUT_S = 300.0


def _replace_read_body(response: httpx2.Response, content: bytes) -> None:
    """Make *response*, already read, hand the SDK *content* instead of what the server sent.

    httpx2 has no public way to do this: it keeps a read body in ``Response._content``. If that
    changes, the SDK would quietly read the original body, so the replacement is checked and fails
    loudly instead.
    """
    response._content = content
    if response.content != content:
        raise RuntimeError(
            "httpx2 no longer keeps a read response body in Response._content, so turnstone "
            "cannot correct an MCP server's error answer"
        )


def _jsonrpc_body(request: httpx2.Request) -> dict[str, Any] | None:
    """The JSON-RPC message *request* POSTs, or None for any other request."""
    if request.method != "POST":
        return None
    try:
        body = json.loads(request.content)
    except (ValueError, httpx2.RequestNotRead, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def _redirect_target(response: httpx2.Response) -> httpx2.URL | None:
    """The URL httpx2 builds the next request for when *response* is a redirect, or None when it
    has no Location or one httpx2 can't resolve. httpx2 gives a Location that has a scheme and no
    host the request's host, then joins it to the request's URL; when either step fails (as the
    first does for ``http:foo``) it builds no next request, and the transport then neither follows
    the redirect nor names it."""
    location = response.headers.get("location")
    if location is None:
        return None
    sent_url = response.request.url
    try:
        target = httpx2.URL(location)
        if target.scheme and not target.host:
            target = target.copy_with(host=sent_url.host)
        return sent_url.join(target)
    except Exception:
        return None


def _is_followed_post_redirect(response: httpx2.Response) -> bool:
    """Whether *response* is a 307/308 POST redirect that ``stream_within_origin`` follows: the URL
    httpx2 resolves its Location to (:func:`_redirect_target`) stays on the request's origin (or is
    its https upgrade) and brings no userinfo of its own. An empty Location resolves to the
    request's own URL, and for that one the judgment here (not followed) can differ from the
    transport's. The hop past the budget (``client.max_redirects``) comes back unfollowed but is
    judged followed here, so it is not recorded."""
    if response.status_code not in (307, 308) or not response.headers.get("location"):
        return False
    target = _redirect_target(response)
    if target is None:
        return False
    sent_url = response.request.url
    if target.userinfo and target.userinfo != sent_url.userinfo:
        return False
    return _within_origin(sent_url, target)


def _connects_over_http(cfg: dict[str, Any]) -> bool:
    """Whether a server entry connects over Streamable HTTP.

    An entry with a ``url`` connects over HTTP even when it names no ``type`` (or names ``stdio``),
    so the connect paths and the status report decide by this one rule.
    """
    return cfg.get("type", "stdio") in ("http", "streamable-http") or "url" in cfg


def _tls_skip_verify(cfg: dict[str, Any]) -> bool:
    """Whether a static server's *cfg* turns certificate verification off.

    Only the boolean ``tls_skip_verify = true`` does, so a value such as the string ``"false"``
    leaves verification on.
    """
    return cfg.get("tls_skip_verify") is True


def tls_skip_verify_applies(transport: str | None, auth_type: str | None) -> bool:
    """Whether a saved server's ``tls_skip_verify`` can turn certificate verification off.

    Only on a streamable-http server without per-user auth: a per-user server is sent each user's
    bearer token, which only a verified certificate keeps from whoever answers in its place. The
    console judges what it reports and stores by this, and the nodes what they connect with.
    """
    return transport == "streamable-http" and not is_user_scoped_auth(auth_type)


def _make_capturing_http_client(
    capture: _AuthCapture,
    fired_event: asyncio.Event | None = None,
    *,
    headers: dict[str, str] | None = None,
    tls_skip_verify: bool = False,
) -> httpx2.AsyncClient:
    """Build the ``httpx2.AsyncClient`` one MCP connection sends its requests through: it sends
    *headers* and records the first relevant HTTP failure into ``capture``.

    It also gives the request that ends a session ``_SESSION_END_TIMEOUT_S``, and fails an
    initialize answered with something other than an MCP message (:class:`_NotMcpResponseError`).
    With *tls_skip_verify* it accepts any certificate the server presents, checking neither the
    issuer nor the host name. Building it opens nothing; the task that enters it owns it.

    The hooks are ``async`` because :class:`httpx2.AsyncClient` invokes
    event hooks via ``await hook(response)`` — a sync function would
    return ``None`` and ``await None`` raises ``TypeError`` inside the
    SDK's :meth:`client.stream` call. Even though our work is purely
    synchronous (read ``status_code`` and a header), the contract
    requires an awaitable. The first attempt's hook would still
    populate the carrier (the body runs before the ``await``), but the
    ``TypeError`` poisons the SDK's anyio TaskGroup teardown so the
    next ``streamable_http_client(...)`` invocation surfaces a stray
    ``CancelledError`` from inside its own scope. Empirically verified
    via a minimal repro: a sync hook breaks back-to-back connects in
    the same process; the async form does not.
    """

    async def _bound_session_end(request: httpx2.Request) -> None:
        # The DELETE that ends the session goes out while the transport's owner unwinds, at times
        # after its one cancel was spent: a server that never answers it must not keep the owner
        # running (see _SESSION_END_TIMEOUT_S for what this does not bound).
        if request.method == "DELETE":
            request.extensions["timeout"] = httpx2.Timeout(_SESSION_END_TIMEOUT_S).as_dict()

    async def _load_body(request: httpx2.Request) -> None:
        # A redirected request reaches the hooks with its body unread. Load it, so the response
        # hooks can tell which message it carried.
        if request.method == "POST" and isinstance(request.stream, httpx2.ByteStream):
            await request.aread()

    async def _hook(response: httpx2.Response) -> None:
        # A cleanup response or optional background GET SSE probe must not replace the failure
        # that caused teardown or poison a healthy session. Static captures last for one
        # connection; pool captures reset under the dispatch lock.
        #
        # Use ``get_list(...)[0]`` rather than ``get(...)`` so a
        # malicious upstream that emits multiple ``WWW-Authenticate``
        # headers cannot inject auth-params into the parser via the
        # comma-joined value httpx2 returns from ``get(...)``. Repeated
        # headers join with ``, `` which the RFC 7235 tokenizer would
        # otherwise consume as a continuation of the first challenge,
        # silently folding attacker scopes into the parsed dict. We
        # discard every challenge after the first; defence-in-depth
        # mirror lives in ``parse_www_authenticate_bearer``.
        status = response.status_code
        if response.request.method != "POST":
            return
        held_session = capture.negotiated or _has_established_session(response.request.headers)
        unfollowed_redirect = 300 <= status < 400 and not _is_followed_post_redirect(response)
        req_body = (
            _jsonrpc_body(response.request) if (status >= 400 or unfollowed_redirect) else None
        )
        req_method = req_body.get("method") if req_body is not None else None
        if req_method == "subscriptions/listen":
            return
        # A 2025-11-25 server answers the pre-negotiation server/discover probe with whatever
        # status it gives a method it does not know (400, 404, 405, 422, a 500...). None of them
        # may latch first_error or status: _negotiate_session falls back to initialize(), which
        # records any failure the server really has. A 401 or 403 does latch, because initialize
        # would meet the same challenge and the auth flow needs this one.
        if (
            not capture.negotiated
            and req_method == "server/discover"
            and status >= 400
            and status not in (401, 403)
        ):
            return
        # In MCP 2026-07-28, protocol-level JSON-RPC errors are returned with HTTP 400 (or HTTP 404
        # for METHOD_NOT_FOUND -32601 on stateless 2026-07-28 connections). Let the SDK parse and
        # route those JSON-RPC errors without poisoning the transport carrier.
        stateless_404 = status == 404 and not response.request.headers.get("mcp-session-id")
        if status == 400 or stateless_404:
            parsed_err: Any = None
            if response.headers.get("content-type", "").lower().startswith("application/json"):
                with contextlib.suppress(httpx2.HTTPError):
                    raw_err = await response.aread()
                    try:
                        parsed_err = mcp_types.jsonrpc_message_adapter.validate_json(
                            raw_err, by_name=False
                        )
                    except ValueError:
                        if req_body is not None:
                            rewritten = _inject_jsonrpc_error_id(raw_err, req_body.get("id"))
                            if rewritten is not None:
                                _replace_read_body(response, rewritten.model_dump_json().encode())
                                parsed_err = rewritten
                    if isinstance(parsed_err, mcp_types.JSONRPCError) and (
                        status == 400 or parsed_err.error.code == mcp_types.METHOD_NOT_FOUND
                    ):
                        return
            if (
                stateless_404
                and req_method in ("resources/list", "resources/templates/list")
                and not isinstance(parsed_err, mcp_types.JSONRPCError)
            ):
                return
        # As the SDK does: an error status on anything but a request (it has a method and an
        # id) is ignored, and an error status on a request fails it.
        if (
            capture.first_error is None
            and (status >= 400 or unfollowed_redirect)
            and req_body is not None
            and "method" in req_body
            and "id" in req_body
        ):
            capture.first_error = (status, held_session)
            # What httpx2 checks, after the hooks, before building a redirect's next request, and
            # whether it can build one: without it the SDK reads the body as the answer.
            capture.first_error_redirect = (
                response.has_redirect_location and _redirect_target(response) is not None
            )
        if capture.status is not None:
            return
        if status in (401, 403) or (status == 404 and held_session) or 500 <= status < 600:
            capture.status = status
            headers = response.headers.get_list("www-authenticate") if status in (401, 403) else []
            capture.www_authenticate = headers[0] if headers else None
            if fired_event is not None:
                fired_event.set()

    async def _reject_non_mcp(response: httpx2.Response) -> None:
        # The SDK logs an initialize/discover answered with something other than MCP (a web page at
        # the URL, a proxy's sign-in page, a REST API's JSON) and leaves it waiting out the connect
        # timeout. Fail it at once, saying what came back. Only the opening handshake/discover:
        # later answers (including post-negotiation liveness pings) keep the SDK's handling.
        if capture.negotiated or response.status_code == 202 or not response.is_success:
            return
        content_type = response.headers.get("content-type", "").lower()
        if content_type.startswith("text/event-stream"):
            return
        body = _jsonrpc_body(response.request)
        if body is None or body.get("method") not in ("initialize", "server/discover"):
            return
        if not content_type.startswith("application/json"):
            raise _NotMcpResponseError(
                content_type.split(";", 1)[0].strip()[:100] or "no content type"
            )
        # The SDK reads the whole answer next, and gets it from httpx2's copy.
        content = await response.aread()
        try:
            parsed = mcp_types.jsonrpc_message_adapter.validate_json(content, by_name=False)
        except ValueError:
            error = _error_answer(content)
            if error is None:
                raise _NotMcpResponseError(
                    "application/json that is not a JSON-RPC message"
                ) from None
        else:
            if not (isinstance(parsed, mcp_types.JSONRPCError) and parsed.id is None):
                return
            error = _ErrorAnswerError(parsed.error.code, parsed.error.message, parsed.error.data)
        if body.get("method") == "server/discover":
            rewritten = _inject_jsonrpc_error_id(content, body.get("id"))
            if rewritten is not None:
                _replace_read_body(response, rewritten.model_dump_json().encode())
                return
        raise error from None

    return httpx2.AsyncClient(
        headers=headers,
        verify=not tls_skip_verify,
        timeout=httpx2.Timeout(_MCP_HTTP_TIMEOUT_S, read=_MCP_SSE_READ_TIMEOUT_S),
        event_hooks={
            "request": [_bound_session_end, _load_body],
            "response": [_hook, _reject_non_mcp],
        },
    )


# ---------------------------------------------------------------------------
# MCP ↔ OpenAI schema conversion
# ---------------------------------------------------------------------------

# Longest tool name a server's status shows for a tool its catalog leaves out.
_SKIPPED_TOOL_NAME_MAX_LEN = 128
# Most tools a log line about a catalog's tools left out names; it counts the rest.
_SKIPPED_TOOLS_LOGGED_MAX = 10
# Longest tool name a catalog publishes. MCP asks for 128 characters at most, and hosted models take
# no more, but a model server of one's own takes any, and a name generated from an API's path can be
# longer.
_TOOL_NAME_MAX_LEN = 256
# Input-schema verdicts by a digest of the schema's compact JSON text; see
# :func:`_cached_input_schema_problem`.
_INPUT_SCHEMA_VERDICTS: dict[bytes, str | None] = {}
_INPUT_SCHEMA_VERDICTS_MAX = 4096
# hashlib hands off the GIL for an update of 2 KiB or more; the digest is fed less at a time.
_INPUT_SCHEMA_DIGEST_CHUNK = 2047
# The verdict on a schema deeper than the validator's recursion reaches, which depends on how deep
# the caller's own stack is.
_INPUT_SCHEMA_TOO_DEEP = "inputSchema is nested too deeply to check"


@dataclass(frozen=True)
class SkippedTool:
    """A tool an MCP server lists that its catalog leaves out, and why.

    Both fields are display text, on one line and bounded. ``reason`` names the field of the tool's
    input schema that is wrong and what is wrong with it, never the field's value, or says what is
    wrong with the tool's name.
    """

    name: str
    reason: str


def _tool_input_schema(tool: mcp_types.Tool) -> dict[str, Any]:
    """*tool*'s input schema, or an empty object schema when it has none."""
    return tool.input_schema or {"type": "object", "properties": {}}


def _mcp_to_openai(server_name: str, tool: mcp_types.Tool) -> dict[str, Any]:
    """Convert a single MCP tool definition to OpenAI function-calling format.

    The tool name is prefixed ``mcp__{server}__{original}`` to avoid
    collisions with built-in tools and to identify the owning server.
    """
    description = tool.description or ""
    return {
        "type": "function",
        "function": {
            "name": f"mcp__{server_name}__{tool.name}",
            "description": description,
            "parameters": _tool_input_schema(tool),
        },
    }


def _input_schema_problem(schema: dict[str, Any]) -> str | None:
    """What makes *schema*, a tool's input schema, invalid JSON Schema, or None when it is valid.

    The schema is checked against the metaschema of the dialect its ``$schema`` names when that is
    draft-06, draft-07, 2019-09 or 2020-12, under either URI scheme, and against 2020-12, the
    dialect MCP assumes, otherwise. Earlier drafts are checked as 2020-12 too: draft-03 takes any
    string as a type name, which a provider that checks schemas refuses. Only the structure is
    checked: with format checks off, a ``pattern`` is not compiled as a Python regular expression,
    whose syntax differs from the ECMA-262 syntax JSON Schema uses, so a pattern that only Python
    rejects does not make the schema invalid. The words name the first wrong field by its path and
    say what is wrong with it, and count the others; like :func:`_invalid_page_error`, they leave
    out the field's value. A schema holding NaN or an infinity is invalid: the SDK parses ``NaN``,
    ``Infinity`` and an out-of-range literal such as ``1e400``, but no JSON text carries them, and
    the provider SDKs refuse to send a request that holds one. A schema nested too deeply for the
    validator's recursion is reported as such: a schema that cannot be checked is not taken as
    valid.
    """
    stack: list[tuple[tuple[str | int, ...], Any]] = [((), schema)]
    while stack:
        where, value = stack.pop()
        if isinstance(value, float) and not math.isfinite(value):
            return _schema_problem_text(where, "is NaN or an infinity, which JSON cannot carry")
        if isinstance(value, dict):
            stack.extend(((*where, key), item) for key, item in reversed(value.items()))
        elif isinstance(value, list):
            stack.extend(((*where, i), item) for i, item in reversed(list(enumerate(value))))
    # Imported here, as the SDK does: the validator's import costs every process that never
    # connects to a server.
    from jsonschema import (
        Draft6Validator,
        Draft7Validator,
        Draft201909Validator,
        Draft202012Validator,
    )
    from jsonschema.exceptions import best_match

    dialects: dict[str, type[Validator]] = {
        "json-schema.org/draft-06/schema": Draft6Validator,
        "json-schema.org/draft-07/schema": Draft7Validator,
        "json-schema.org/draft/2019-09/schema": Draft201909Validator,
        "json-schema.org/draft/2020-12/schema": Draft202012Validator,
    }
    declared = schema.get("$schema")
    dialect: type[Validator] = Draft202012Validator
    if isinstance(declared, str):
        # A URI scheme is case-insensitive; without one, the URI names no dialect.
        scheme, separator, rest = declared.strip().partition("://")
        if separator and scheme.lower() in ("http", "https"):
            dialect = dialects.get(rest.removesuffix("#"), Draft202012Validator)
    metaschema = dialect(dialect.META_SCHEMA, format_checker=None)
    try:
        errors = list(metaschema.iter_errors(schema))
        error = best_match(errors)
    except RecursionError:
        return _INPUT_SCHEMA_TOO_DEEP
    if error is None:
        return None
    # A ``type`` that names no JSON Schema type fails both branches of the metaschema's anyOf, and
    # the two errors tie; the one from the list of type names says what the field may be.
    error = next((e for e in error.context if e.validator == "enum"), error)
    # The validator's messages open with the offending value; keep what they say about it.
    value = repr(error.instance)
    if error.message.startswith(value):
        words = error.message[len(value) :].strip()
    else:
        words = "is not valid JSON Schema"
    # The 2020-12 metaschema joins the metaschemas of its vocabularies, and each checks the same
    # value: a field that is not a schema at all is reported once by each. Count each error once.
    more = len({(tuple(e.absolute_path), e.message) for e in errors}) - 1
    suffix = f" ({more} more error{'s' if more > 1 else ''})" if more else ""
    return _schema_problem_text(error.absolute_path, f"{words}{suffix}")


def _schema_problem_text(parts: Sequence[str | int], words: str) -> str:
    """The path *parts* into a tool's input schema, then *words*, on one bounded line.

    The path reads ``inputSchema`` then, as :func:`_render_loc` writes it, ``[i]`` for an index,
    ``.name`` for a plain key and any other key quoted and cut. A path too long for the line loses
    its start, so the words, and the field they are about, always show.
    """
    path = _render_loc(("inputSchema", *parts))
    room = _MAX_ERROR_TEXT_LEN - len(words) - 1
    if len(path) > room:
        kept = max(room - len("inputSchema..."), 0)
        path = "inputSchema..." + (path[-kept:] if kept else "")
    return _sanitize_error_text(f"{path} {words}")


def _cached_input_schema_problem(schema: dict[str, Any]) -> str | None:
    """:func:`_input_schema_problem`, remembered by a digest of the schema's text.

    Listing a catalog again (a refresh, a reconnect, each user's connect to a per-user server)
    mostly repeats schemas already checked, and a check costs some hundreds of times as much as
    writing the schema out and hashing it. The text goes into the digest less than 2 KiB at a time:
    hashlib hands off the GIL for more, and while another thread is busy, each hand-off holds this
    one up for as long as a switch interval. The verdicts are cleared all at once when they fill, so
    a server that keeps changing its schemas cannot grow them. A schema too deep to check is checked
    again each time, since that verdict depends on the caller's stack as well as on the schema.
    """
    try:
        data = memoryview(json.dumps(schema, separators=(",", ":")).encode())
    except (TypeError, ValueError, RecursionError):
        return _input_schema_problem(schema)
    digest = hashlib.sha256()
    for start in range(0, len(data), _INPUT_SCHEMA_DIGEST_CHUNK):
        digest.update(data[start : start + _INPUT_SCHEMA_DIGEST_CHUNK])
    key = digest.digest()
    try:
        return _INPUT_SCHEMA_VERDICTS[key]
    except KeyError:
        pass
    verdict = _input_schema_problem(schema)
    if verdict != _INPUT_SCHEMA_TOO_DEEP:
        if len(_INPUT_SCHEMA_VERDICTS) >= _INPUT_SCHEMA_VERDICTS_MAX:
            _INPUT_SCHEMA_VERDICTS.clear()
        _INPUT_SCHEMA_VERDICTS[key] = verdict
    return verdict


def _tool_name_problem(name: str) -> str | None:
    """Why a question about a call can't show *name*, or ``None``.

    A person answers the question by that name. Spaces, dots and letters of any script stay, since
    a model server of one's own takes them; what goes is a name that is not one line of characters
    that a reader can see.
    """
    if len(name) > _TOOL_NAME_MAX_LEN:
        return f"name is longer than {_TOOL_NAME_MAX_LEN} characters"
    if "\n" in name or "\t" in name or visible(name) != name:
        return "name has a line break or a character that can't be seen"
    return None


def _split_tools(
    tools: Sequence[mcp_types.Tool],
) -> tuple[list[mcp_types.Tool], tuple[SkippedTool, ...]]:
    """*tools*, split into those a catalog publishes and those it leaves out.

    A tool whose input schema is not valid JSON Schema is left out, whichever model the catalog
    serves. A provider that checks the schemas it is sent refuses the whole request when one is
    invalid, so the tool would fail every model request that offers it; with tool search, that is
    every request after a search loads it, for the rest of the conversation. So is a tool whose
    name a question about a call can't show (:func:`_tool_name_problem`). The server's other tools
    stay published, and its status lists the tools left out, each with its reason. The connection
    test splits here; every path that publishes a catalog goes through :func:`_catalog_tools`.
    """
    published: list[mcp_types.Tool] = []
    skipped: list[SkippedTool] = []
    for tool in tools:
        schema_problem = _cached_input_schema_problem(_tool_input_schema(tool))
        problem = schema_problem or _tool_name_problem(tool.name)
        if problem is None:
            published.append(tool)
        else:
            name = _sanitize_error_text(tool.name, _SKIPPED_TOOL_NAME_MAX_LEN)
            skipped.append(SkippedTool(name, problem))
    return published, tuple(skipped)


def _catalog_tools(
    server_name: str, tools: Sequence[mcp_types.Tool]
) -> tuple[list[dict[str, Any]], tuple[SkippedTool, ...]]:
    """*server_name*'s catalog entries for its *tools*, and the tools the catalog leaves out.

    The one way to turn a server's tools into catalog entries, so no path can publish a tool
    without the check of :func:`_split_tools`. Nothing is logged here: the path logs what it
    leaves out once it publishes (:meth:`MCPClientManager._publish_tool_catalog`).
    """
    published, skipped = _split_tools(tools)
    return [_mcp_to_openai(server_name, tool) for tool in published], skipped


class MCPSecretReferenceError(RuntimeError):
    """A static header's ``secret://`` reference could not be resolved for a connect.

    ``retryable`` is False when the store answered about the secret itself (not
    found, permission denied): only a change to the store or to the server's
    configuration fixes that, so the static health loop retries it on
    ``_REFUSED_SECRET_RETRY_S`` rather than the reconnect backoff.
    """

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class InvalidCatalogError(Exception):
    """A catalog page from an MCP server that fails the SDK's result validation.

    The SDK validates a list result as a whole, so one malformed entry rejects its entire page, and
    it has no public way to read the valid entries around it (#1224). The server did answer, so
    this is a conformance failure rather than a transport one: it never counts against the circuit
    breaker, and the static health loop retries it on ``_INVALID_CATALOG_RETRY_S`` instead of the
    reconnect backoff. Built by :func:`_invalid_page_error`, whose message names the entry and the
    field for the server's status. It leaves out the entry's values. An entry's name, and a key
    that is not a plain name, show quoted, with escapes, at most 64 characters between the quotes.
    """


# On mcp 2.4.0 the one union a catalog entry can fail is a tool schema property's, in the input or
# the output schema: an object, or true or false. A wrong value fails both, and pydantic ends each
# error's location in the type it was checked as.
_SCHEMA_PROPERTY_LABELS = frozenset({"dict[str,any]", "bool"})
# A key a path shows after a dot; any other is quoted and cut, as an entry's name is.
_PLAIN_KEY = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]{0,63}")


def _quoted(text: str) -> str:
    """*text* quoted, with escapes, cut so that at most 64 characters show between the quotes."""
    text = text[:64]
    while len(repr(text)) > 66:
        text = text[:-1]
    return repr(text)


def _render_loc(loc: tuple[int | str, ...]) -> str:
    """*loc* as a path: an index in brackets, a plain key after a dot, and any other key quoted
    and cut, as an entry's name is."""
    path = ""
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        elif _PLAIN_KEY.fullmatch(part):
            path += f".{part}"
        else:
            path += f"[{_quoted(part)}]"
    return path.removeprefix(".")


def _invalid_page_error(
    server_name: str, kind: str, page: int, exc: ValidationError
) -> InvalidCatalogError:
    """The :class:`InvalidCatalogError` for page *page* of *kind*, which failed with *exc*.

    The SDK stops checking each list or map at its first invalid item, the page's list of entries
    and every list inside an entry alike, so the note counts the errors it reported, and a fix can
    reveal another in the same entry or the next invalid entry. When the first error is in an
    entry, the note counts that entry's other errors apart from any elsewhere on the page: on
    2026-07-28 a page field such as ``ttlMs`` sorts after the list, so its error follows the
    entry's. When the first error is in a page field, the note gives one plain count.
    """

    def more(count: int, where: str = "") -> str:
        return f"{count} more error{'s' if count > 1 else ''}{where}"

    # A wrong value in a tool schema property fails each of its types; those errors count once,
    # at the property.
    sites: dict[tuple[int | str, ...], ErrorDetails] = {}
    for error in exc.errors(include_url=False):
        loc = error["loc"]
        if loc and loc[-1] in _SCHEMA_PROPERTY_LABELS:
            loc = loc[:-1]
        sites.setdefault(loc, error)
    (loc, first), *rest = sites.items()
    path = _render_loc(loc)
    in_entry = len(loc) >= 2 and isinstance(loc[1], int)
    if in_entry:
        # A missing field reports the entry itself as its input, so its name is at hand.
        entry = first.get("input") if first["type"] == "missing" and len(loc) == 3 else None
        name = entry.get("name") if isinstance(entry, dict) else None
        named = f" {_quoted(name)}" if isinstance(name, str) else ""
        message = f"MCP server '{server_name}' lists an invalid {kind[:-1]}{named} at {path}"
    elif path:
        message = f"MCP server '{server_name}' sent an invalid {kind} list at {path}"
    else:
        message = f"MCP server '{server_name}' sent an invalid {kind} list"
    notes = [f"page {page}"] if page > 1 else []
    if in_entry:
        # The entry's own errors start, as the first does, with the list's key and its index.
        own = sum(1 for other, _ in rest if other[:2] == loc[:2])
        if own:
            notes.append(more(own, f" in this {kind[:-1]}"))
        if len(rest) > own:
            notes.append(more(len(rest) - own, " elsewhere"))
    elif rest:
        notes.append(more(len(rest)))
    suffix = f" ({'; '.join(notes)})" if notes else ""
    return InvalidCatalogError(f"{message}: {first['msg']}{suffix}")


class _ListPage[P](Protocol):
    """One SDK list method, such as ``ClientSession.list_tools``."""

    def __call__(self, *, params: mcp_types.PaginatedRequestParams | None) -> Awaitable[P]:
        """Request the page after ``params.cursor``, or the first page when ``params`` is None."""
        ...


_MCP_LOG_LEVEL_MAP: dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "notice": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "alert": logging.CRITICAL,
    "emergency": logging.CRITICAL,
}

_MCP_LOG_SEVERITY_ORDER: dict[str, int] = {
    "debug": 0,
    "info": 1,
    "notice": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "alert": 6,
    "emergency": 7,
}

_VALID_MCP_LOG_LEVELS: dict[str, mcp_types.LoggingLevel] = {
    "debug": "debug",
    "info": "info",
    "notice": "notice",
    "warning": "warning",
    "error": "error",
    "critical": "critical",
    "alert": "alert",
    "emergency": "emergency",
}


def _normalize_log_level(level: Any) -> mcp_types.LoggingLevel | None:
    """Validate and normalize an MCP logging level string, or return ``None``."""
    if not isinstance(level, str):
        return None
    return _VALID_MCP_LOG_LEVELS.get(level.strip().lower())


def _session_protocol_version(session: ClientSession | None) -> str | None:
    """Return *session*'s negotiated protocol version string, or ``None``."""
    return None if session is None else session.protocol_version


_MIN_CATALOG_TTL_MS = 5_000
_session_catalog_ttls: weakref.WeakKeyDictionary[Any, dict[str, float]] = (
    weakref.WeakKeyDictionary()
)
_session_http_captures: weakref.WeakKeyDictionary[Any, _AuthCapture] = weakref.WeakKeyDictionary()


def _pop_session_catalog_ttl(session: Any, kind: str) -> None:
    """Remove any recorded catalog TTL for *kind* on *session* before fetching."""
    if session is None:
        return
    ttls = _session_catalog_ttls.get(session)
    if ttls is not None:
        ttls.pop(kind, None)


def _record_session_catalog_ttl(session: Any, kind: str, page: Any) -> None:
    """Set or clear the monotonic expiry of *session*'s *kind* catalog from *page*'s ``ttlMs``."""
    if _session_protocol_version(session) not in MODERN_PROTOCOL_VERSIONS or not isinstance(
        page, mcp_types.CacheableResult
    ):
        return
    if "ttl_ms" in page.model_fields_set and page.ttl_ms > 0:
        ttl_s = max(_MIN_CATALOG_TTL_MS, min(page.ttl_ms, MAX_TTL_MS)) / 1000.0
        _session_catalog_ttls.setdefault(session, {})[kind] = time.monotonic() + ttl_s
    elif session in _session_catalog_ttls:
        _session_catalog_ttls[session].pop(kind, None)


def _catalog_expires_at(session: Any) -> float | None:
    """Return the earliest catalog TTL expiry timestamp on *session*, or ``None``."""
    if session is None:
        return None
    ttls = _session_catalog_ttls.get(session)
    if ttls:
        return min(ttls.values())
    return None


def _clear_catalog_ttls(session: Any, *, now: float | None = None) -> None:
    """Clear the catalog TTL expiries recorded on *session* (or only those expired by *now*)."""
    if session is None:
        return
    ttls = _session_catalog_ttls.get(session)
    if ttls is not None:
        if now is None:
            ttls.clear()
        else:
            for k, exp in list(ttls.items()):
                if exp <= now:
                    ttls.pop(k, None)


# The cache that wrote a cached response: (server name, user id), with ``None`` for a shared server.
type _CacheOwner = tuple[str, str | None]


class _ResponseCacheStore:
    """Backing store for every server's response caches.

    An in-memory LRU, like the SDK's ``InMemoryResponseCacheStore``: ``get`` and ``put`` refresh an
    entry, and past ``max_entries`` the least recently used goes. It also records which cache wrote
    each entry, so a purge can pick one server's or one user's entries without reading the SDK's
    key format, which the SDK keeps opaque to stores. Methods are synchronous, so a purge cannot
    interleave with a write.
    """

    def __init__(self, *, max_entries: int = 1024) -> None:
        self._max_entries = max_entries
        self._entries: dict[CacheKey, tuple[CacheEntry, _CacheOwner]] = {}

    def view(self, owner: _CacheOwner) -> _ResponseCacheView:
        return _ResponseCacheView(self, owner)

    def get(self, key: CacheKey) -> CacheEntry | None:
        held = self._entries.pop(key, None)
        if held is None:
            return None
        self._entries[key] = held
        return held[0]

    def put(self, key: CacheKey, entry: CacheEntry, owner: _CacheOwner) -> None:
        self._entries.pop(key, None)
        self._entries[key] = (entry, owner)
        if len(self._entries) > self._max_entries:
            del self._entries[next(iter(self._entries))]

    def delete(self, key: CacheKey) -> None:
        self._entries.pop(key, None)

    def purge(self, matches: Callable[[CacheKey, CacheEntry, _CacheOwner], bool]) -> None:
        for key in [k for k, (entry, owner) in self._entries.items() if matches(k, entry, owner)]:
            del self._entries[key]


class _ResponseCacheView:
    """One cache's ``ResponseCacheStore``: the shared store, recording this cache as each entry's
    writer. A public-scope entry is keyed the same for every user of a server, so any of them
    reads it."""

    def __init__(self, store: _ResponseCacheStore, owner: _CacheOwner) -> None:
        self._store = store
        self._owner = owner

    async def get(self, key: CacheKey) -> CacheEntry | None:
        return self._store.get(key)

    async def set(self, key: CacheKey, entry: CacheEntry) -> None:
        self._store.put(key, entry, self._owner)

    async def delete(self, key: CacheKey) -> None:
        self._store.delete(key)

    async def clear(self) -> None:
        self._store.purge(lambda _key, _entry, owner: owner == self._owner)


async def _list_catalog[P: mcp_types.PaginatedResult, T](
    server_name: str,
    kind: str,
    list_page: _ListPage[P],
    items_of: Callable[[P], list[T]],
    key_of: Callable[[T], str],
    cap: int,
    *,
    missing_ok: bool = False,
) -> list[T]:
    """Every item one catalog lists, across its pages, deduplicated and capped at *cap*.

    Follows ``nextCursor`` until the server stops returning one. An empty cursor ends the walk
    too, because sending it back would ask for the first page again. An item listed twice is
    published once, with its last definition: the SDK caches the last output schema it lists for a
    tool, so the definition advertised is the one ``call_tool`` validates against.

    A misbehaving server is stopped with a warning, and every stop keeps what was collected:

    * at *cap* items, when the list is longer or a further page remains;
    * after ``_MAX_PAGES_WITHOUT_PROGRESS`` follow-up pages in a row add nothing new. MCP allows
      an empty page that still carries a cursor, so a shorter run is read past. Every other page
      adds an item, so with the item cap this bounds the number of requests;
    * on a cursor already sent once, which would make the walk cycle;
    * on a follow-up page the server answers with a JSON-RPC error. An error that
      :func:`_is_dead_transport` reads as a dead transport is no answer, and fails the walk like
      any other discovery request.

    So a catalog is never published shorter than its first page, which is all that was published
    before catalogs were paged: partial visibility beats zero visibility. The cost is that a later
    page failing during a refresh publishes a shorter catalog than the one it replaces, until the
    next refresh or reconnect reads it whole.

    A page that fails the SDK's result validation, first or later, raises
    :class:`InvalidCatalogError` instead. Keeping the pages before it would silently drop every
    entry from the malformed one onward, while the error names the entry to fix; and publishing
    the valid entries of the failing page would need SDK internals (see the error's docstring).

    With *missing_ok*, METHOD_NOT_FOUND on the first page reads as an empty catalog; any other
    first-page error propagates. The walk has no deadline of its own: the refresh and pool paths
    run it under ``asyncio.timeout`` and the static reconnect and add paths under an attempt
    timeout, while the static connect at startup is unbounded, as its single list call was.
    """
    session_obj = getattr(list_page, "__self__", None)
    capture: _AuthCapture | None = None
    if session_obj is not None:
        capture = _session_http_captures.get(session_obj)
    _pop_session_catalog_ttl(session_obj, kind)
    try:
        page = await list_page(params=None)
    except MCPError as exc:
        if (
            not missing_ok
            or exc.error.code != mcp_types.METHOD_NOT_FOUND
            or _is_dead_transport(exc, capture=capture)
        ):
            raise
        log.debug(
            "MCP server '%s' does not implement the %s list; treating it as empty",
            server_name,
            kind,
        )
        return []
    except ValidationError as exc:
        raise _invalid_page_error(server_name, kind, 1, exc) from exc
    _record_session_catalog_ttl(session_obj, kind, page)
    collected: dict[str, T] = {}
    sent: set[str] = set()
    stale = 0  # follow-up pages in a row that added nothing new
    while True:
        before = len(collected)
        for item in items_of(page):
            collected[key_of(item)] = item
        cursor = page.next_cursor
        if len(collected) > cap or (cursor and len(collected) == cap):
            log.warning(
                "MCP server '%s' lists %d or more %s; keeping the first %d. "
                "Misconfigured or hostile upstream?",
                server_name,
                cap,
                kind,
                cap,
            )
            break
        if not cursor:
            break
        stale = stale + 1 if sent and len(collected) == before else 0
        if stale >= _MAX_PAGES_WITHOUT_PROGRESS:
            log.warning(
                "MCP server '%s' sent %d pages of %s in a row with nothing new; "
                "keeping the %d listed",
                server_name,
                stale,
                kind,
                len(collected),
            )
            break
        if cursor in sent:
            log.warning(
                "MCP server '%s' repeated a cursor while listing %s; keeping the %d listed",
                server_name,
                kind,
                len(collected),
            )
            break
        sent.add(cursor)
        try:
            page = await list_page(params=mcp_types.PaginatedRequestParams(cursor=cursor))
        except MCPError as exc:
            # The SDK fails a request in flight on a dying transport with an MCPError too
            # (CONNECTION_CLOSED, or the synthesized "Session terminated"); that is no answer
            # from the server, so discovery fails as it would on any other request.
            if _is_dead_transport(exc, capture=capture):
                raise
            log.warning(
                "MCP server '%s' failed a later page of %s (JSON-RPC error %s); "
                "keeping the %d listed",
                server_name,
                kind,
                exc.error.code,
                len(collected),
            )
            break
        except ValidationError as exc:
            raise _invalid_page_error(server_name, kind, len(sent) + 1, exc) from exc
    return list(collected.values())[:cap]


async def _list_all_tools(session: ClientSession, server_name: str) -> list[mcp_types.Tool]:
    """Every tool *session* lists; see :func:`_list_catalog`."""
    return await _list_catalog(
        server_name,
        "tools",
        session.list_tools,
        lambda page: page.tools,
        lambda tool: tool.name,
        _MAX_TOOLS_PER_SERVER,
    )


async def _list_all_prompts(session: ClientSession, server_name: str) -> list[mcp_types.Prompt]:
    """Every prompt *session* lists; see :func:`_list_catalog`."""
    return await _list_catalog(
        server_name,
        "prompts",
        session.list_prompts,
        lambda page: page.prompts,
        lambda prompt: prompt.name,
        _MAX_PROMPTS_PER_SERVER,
    )


async def _list_all_resources(session: ClientSession, server_name: str) -> list[mcp_types.Resource]:
    """Every concrete resource *session* lists, or none if it lacks the method.

    MCP exposes one aggregate ``resources`` capability for both concrete resources and resource
    templates. Servers may legitimately implement only one of the two list methods, so the
    capability bit alone cannot tell us which request is supported; hence ``missing_ok``, which
    accepts only the protocol's exact METHOD_NOT_FOUND code.
    """
    return await _list_catalog(
        server_name,
        "resources",
        session.list_resources,
        lambda page: page.resources,
        lambda resource: str(resource.uri),
        _MAX_RESOURCES_PER_SERVER,
        missing_ok=True,
    )


async def _list_all_resource_templates(
    session: ClientSession, server_name: str
) -> list[mcp_types.ResourceTemplate]:
    """Every resource template *session* lists, or none; see :func:`_list_all_resources`."""
    return await _list_catalog(
        server_name,
        "resource templates",
        session.list_resource_templates,
        lambda page: page.resource_templates,
        lambda template: template.uri_template,
        _MAX_RESOURCE_TEMPLATES_PER_SERVER,
        missing_ok=True,
    )


async def _reap_cancelled(tasks: tuple[asyncio.Task[Any], ...], grace: float) -> None:
    """Await already-cancelled *tasks* for at most *grace* seconds.

    ``asyncio.wait`` with a timeout so a child that refuses to honour
    ``cancel()`` cannot block indefinitely — the expired outer
    ``asyncio.timeout`` fires only once, so this await would otherwise
    be unbounded on a wedged child. Exceptions on done tasks are
    retrieved (marking them handled); a straggler is logged and
    abandoned (a cancelled local task the loop will GC).

    An EXTERNAL ``CancelledError`` (shutdown, an operator cancel of
    the refresh runner) is honoured, NOT swallowed: it is re-raised
    after a best-effort retrieval of any already-done task's
    exception, so a shutdown signal delivered during the reap window
    is not dropped on the floor.
    """
    try:
        _done, pending = await asyncio.wait(set(tasks), timeout=grace)
    except asyncio.CancelledError:
        for task in tasks:
            if task.done():
                with contextlib.suppress(BaseException):
                    task.exception()
        raise
    for task in tasks:
        if task.done():
            with contextlib.suppress(BaseException):
                task.exception()
    if pending:
        log.warning(
            "MCP resource-list reap: %d task(s) ignored cancellation; abandoning",
            len(pending),
        )


async def _list_resources_and_templates(
    session: ClientSession, server_name: str, *, timeout: float, reap_grace: float
) -> tuple[list[mcp_types.Resource], list[mcp_types.ResourceTemplate]]:
    """Every page of ``list_resources`` and ``list_resource_templates``, concurrently.

    Shared by every connect and refresh: the static connect and the connection test through
    :func:`_discover_catalogs`, the pool connect and the refreshes through
    :meth:`MCPClientManager._list_resource_pair`. Both walks share the *timeout* budget and target
    disjoint catalogs (resources vs. templates), so ordering is irrelevant.

    Each method independently treats an exact JSON-RPC METHOD_NOT_FOUND as
    an empty half-catalog. Fail-FAST on the first remaining real error — a
    fast, meaningful failure (for example auth or invalid params) must
    surface as ITSELF, not be
    masked behind a hung sibling's eventual ``TimeoutError`` — but
    with the surviving sibling CANCELLED and REAPED inside this
    scope before the error re-raises: bare fail-fast ``gather``
    leaves the survivor running detached — outside the timeout scope
    and outside the lock serialization — as an unbounded in-flight
    request on the shared session. On timeout expiry both tasks are
    cancelled together and the caller sees ``TimeoutError``.

    The reap is BOUNDED by its own grace deadline (*reap_grace*), NOT left inside the
    outer ``asyncio.timeout`` (which fires exactly once — after it has
    fired, awaiting the cancelled children there is unbounded). The
    pinned SDK (mcp>=2.4,<3) honours cancellation promptly, so this
    is belt-and-braces against a future regression: a child that
    ignores ``cancel()`` must not wedge this runner while it holds the
    per-server connect lock — the #839 deadlock class. A child still
    pending after the grace is logged and abandoned (a cancelled local
    task, GC-reaped) rather than held onto.
    """
    async with asyncio.timeout(timeout):
        res_task = asyncio.create_task(_list_all_resources(session, server_name))
        tmpl_task = asyncio.create_task(_list_all_resource_templates(session, server_name))
        try:
            resources, templates = await asyncio.gather(res_task, tmpl_task)
        except BaseException:
            # First failure (or our own cancellation, incl. the
            # timeout's): cancel the pair — a done task ignores it —
            # and REAP within a bounded grace so nothing survives
            # detached and no exception goes unretrieved, then surface
            # the original.
            for task in (res_task, tmpl_task):
                task.cancel()
            await _reap_cancelled((res_task, tmpl_task), reap_grace)
            raise
        return resources, templates


async def _discover_catalogs(
    session: ClientSession,
    server_name: str,
    run: Callable[[Coroutine[Any, Any, Any]], Awaitable[Any]],
    *,
    timeout: float,
    reap_grace: float,
) -> tuple[
    list[mcp_types.Tool],
    list[mcp_types.Resource],
    list[mcp_types.ResourceTemplate],
    list[mcp_types.Prompt],
]:
    """A connect's discovery: the tools, then the resources, templates and prompts the server
    advertises. Shared by the static connect and the connection test.

    *run* awaits each listing; the static connect races it against the transport's owner. The
    resource pair shares the *timeout* budget (:func:`_list_resources_and_templates`). One
    capability advertises the pair, but either list method may still be absent: the list helpers
    read only -32601 as an empty catalog.
    """
    caps = session.server_capabilities
    tools = await run(_list_all_tools(session, server_name))
    resources: list[mcp_types.Resource] = []
    templates: list[mcp_types.ResourceTemplate] = []
    if caps is not None and caps.resources is not None:
        resources, templates = await run(
            _list_resources_and_templates(
                session, server_name, timeout=timeout, reap_grace=reap_grace
            )
        )
    prompts: list[mcp_types.Prompt] = []
    if caps is not None and caps.prompts is not None:
        prompts = await run(_list_all_prompts(session, server_name))
    return tools, resources, templates, prompts


def _resource_entries(
    server_name: str,
    resources: list[mcp_types.Resource],
    templates: list[mcp_types.ResourceTemplate],
) -> list[dict[str, Any]]:
    """A server's published resource catalog: its concrete resources, then its templates.

    Templates are catalog-only, flagged ``template``: their URIs hold placeholders, so
    ``read_resource`` cannot read them directly.
    """
    entries: list[dict[str, Any]] = [
        {
            "uri": str(r.uri),
            "name": r.name or "",
            "description": r.description or "",
            "mimeType": r.mime_type or "",
            "server": server_name,
        }
        for r in resources
    ]
    entries.extend(
        {
            "uri": str(t.uri_template),
            "name": t.name or "",
            "description": t.description or "",
            "mimeType": t.mime_type or "",
            "server": server_name,
            "template": True,
        }
        for t in templates
    )
    return entries


def _prompt_entries(server_name: str, prompts: list[mcp_types.Prompt]) -> list[dict[str, Any]]:
    """A server's published prompt catalog, each prompt named ``mcp__{server}__{prompt}``."""
    return [
        {
            "name": f"mcp__{server_name}__{p.name}",
            "original_name": p.name,
            "server": server_name,
            "description": p.description or "",
            "arguments": [
                {
                    "name": a.name,
                    "description": a.description or "",
                    "required": a.required or False,
                }
                for a in (p.arguments or [])
            ],
        }
        for p in prompts
    ]


# ---------------------------------------------------------------------------
# Connect failures, and the connection test
# ---------------------------------------------------------------------------

# Longest recorded or reported server-error text; see :func:`_sanitize_error_text`.
_MAX_ERROR_TEXT_LEN = 256


def _sanitize_error_text(msg: str, limit: int = _MAX_ERROR_TEXT_LEN) -> str:
    """Single-line, bounded rendering of a server's error text, with no control characters.

    ONE pipeline for every surface that reports one (``_last_error``, the pool discovery record,
    the connection test, the tools a catalog leaves out, the server's own log messages) so a future
    sanitizer hardening cannot land on one and silently miss another.

    Each character ``str.isprintable`` refuses reads as a space, as in the console's log previews
    (``turnstone/console/log_preview.py``), and a carriage return as nothing. That covers the
    controls that would rewrite a terminal showing the log or forge a line in it, and the format
    characters (direction overrides, zero-width and tag characters) that would reorder or hide what
    the admin console shows. Joiners and direction marks go too, so text in a script that needs them
    reads with a space where each was.
    """
    text = msg[: max(limit * 4, 1024)].replace(chr(13), "")
    if not text.isprintable():
        text = "".join(ch if ch.isprintable() else " " for ch in text)
    return text.strip()[:limit]


class ServerUnreachableError(ConnectionError):
    """The TCP pre-flight could not open a connection to an HTTP server's host and port."""


async def _tcp_preflight(label: str, url: str, timeout: float) -> None:
    """Open and close one TCP connection to *url*'s host and port, before entering the SDK.

    Fails fast when the server is unreachable, avoiding the anyio cancel-scope orphan bug that
    causes 100% CPU spin. *label* names the server in the error. A connect and the connection test
    both run it with the same timeout, so the test fails a host that a save would fail.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if not host:
        raise ConnectionError(f"MCP server '{label}' has invalid URL (no hostname): {url}")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        raise ConnectionError(f"MCP server '{label}' has invalid port in URL: {url}") from None
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
        writer.close()
        await writer.wait_closed()
    except (TimeoutError, OSError, UnicodeError) as exc:
        # A UnicodeError is a host name that cannot be encoded for lookup, such as an empty label.
        raise ServerUnreachableError(
            f"MCP server '{label}' unreachable at {host}:{port}: {str(exc) or 'timed out'}"
        ) from None


@dataclass(frozen=True)
class ConnectFailure:
    """Why a connection to an MCP server failed, worded for the operator who configured it.

    ``kind`` sorts the failure by what to check: the host and port (``unreachable``), the server's
    certificate (``tls``), the URL path, the credentials or the server's sessions (``http``, with
    the ``status``), a server that never answers (``timeout``), a URL that serves something other
    than MCP (``not_mcp``), the server's own protocol error (``protocol``), or its catalog
    (``invalid_catalog``). Anything else is ``error``. ``recognized`` is False when the classifier
    knew nothing of the exception and reports its type and message, which a caller may log with
    the traceback; it is no part of the failure itself. The message can span lines (the SDK's
    redirect text does); every surface that reports it passes it through
    :func:`_sanitize_error_text`.
    """

    kind: ConnectFailureKind
    message: str
    status: int | None = None
    recognized: bool = field(default=True, compare=False)


def _failure_leaves(exc: BaseException) -> list[BaseException]:
    """The exceptions inside *exc*'s task groups, in order, leaving out cancellations.

    A request that fails inside the SDK's transport fails the transport's task group, which
    cancels the rest, so the failure can sit in nested groups beside the cancellations it caused.
    """
    if not isinstance(exc, BaseExceptionGroup):
        return [] if isinstance(exc, asyncio.CancelledError) else [exc]
    return [leaf for sub in exc.exceptions for leaf in _failure_leaves(sub)]


def _tls_reason(err: ssl.SSLError) -> str:
    """*err* in words: the certificate check's verdict, or the TLS library's reason."""
    if isinstance(err, ssl.SSLCertVerificationError) and err.verify_message:
        return f"certificate verify failed: {err.verify_message}"
    if err.reason:
        return str(err.reason).lower().replace("_", " ")
    return str(err)


_SESSION_DROPPED = (
    "the server dropped the session it had just opened (a restart, or several replicas without "
    "session affinity)"
)
_HEADER_REFUSED = (
    "A header is not valid HTTP, so no request was sent: check the header names and values for "
    "spaces at either end, control characters or characters outside ASCII"
)
_CONNECTION_CLOSED = "The connection closed before the server answered"


def _http_failure(status: int, detail: str = "") -> ConnectFailure:
    """A connect the server answered with HTTP *status*, naming what to check for common ones."""
    try:
        message = f"HTTP {status} {HTTPStatus(status).phrase}"
    except ValueError:  # a code outside the standard
        message = f"HTTP {status}"
    if not detail:
        if status == 401:
            detail = "the server requires authorization"
        elif status == 403:
            detail = "the server refused access"
        elif status in (404, 405):
            detail = "no MCP endpoint at this URL"
    return ConnectFailure("http", f"{message}: {detail}" if detail else message, status)


def _recorded_failure(
    capture: _AuthCapture | None, leaf: BaseException | None = None
) -> ConnectFailure | None:
    """The failure *capture* recorded off the wire: the first request the server answered with an
    error status, or with a redirect judged unfollowed. A 404 on a request that carried a session id
    means the server dropped the session it had just opened. After a redirect with a location,
    *leaf*'s text is quoted when it starts "Redirect to ", as the SDK words a redirect it did not
    follow. That text is the server's own when *leaf* failed a request other than the recorded one
    (a later catalog page whose failure :func:`_list_catalog` tolerated leaves its record behind) or
    when the transport did follow the redirect (see :func:`_is_followed_post_redirect`)."""
    if capture is None or capture.first_error is None:
        return None
    status, held_session = capture.first_error
    leaf_text = leaf.error.message if isinstance(leaf, MCPError) else ""
    if status == 404 and held_session:
        detail = _SESSION_DROPPED
    elif capture.first_error_redirect and leaf_text.startswith("Redirect to "):
        detail = leaf_text
    else:
        detail = ""
    return _http_failure(status, detail)


def _protocol_failure(code: object, message: object) -> ConnectFailure:
    """The server's own JSON-RPC error *code* and *message*, worded."""
    text = f"The server answered with MCP error {code}"
    return ConnectFailure("protocol", f"{text}: {message}" if message else text)


def _refuses_header(leaf: BaseException) -> bool:
    """Whether *leaf* is the HTTP client refusing to send a header: h11 names the header it
    refuses, value and all, and httpx2 encodes every header name and value as ASCII."""
    if isinstance(leaf, httpx2.LocalProtocolError):
        return str(leaf).startswith("Illegal header")
    return isinstance(leaf, UnicodeEncodeError) and leaf.encoding == "ascii"


def _classify_leaf(leaf: BaseException, capture: _AuthCapture | None) -> ConnectFailure | None:
    """One exception out of a failed connect, worded, or None when it does not say why; see
    :func:`classify_connect_failure`."""
    if isinstance(leaf, InvalidCatalogError):
        return ConnectFailure("invalid_catalog", str(leaf))
    if isinstance(leaf, ServerUnreachableError):
        return ConnectFailure("unreachable", str(leaf))
    if isinstance(leaf, MCPSecretReferenceError):
        return ConnectFailure("error", str(leaf))  # names the reference, never its value
    if isinstance(leaf, _NotMcpResponseError):
        return ConnectFailure(
            "not_mcp", f"Not an MCP endpoint: the server answered with {leaf.answer}"
        )
    if isinstance(leaf, _ErrorAnswerError):
        return _protocol_failure(leaf.code, leaf.message)
    if isinstance(leaf, MCPError) and leaf.error.code == mcp_types.CONNECTION_CLOSED:
        return None  # what the teardown leaves behind, not why it began
    if isinstance(leaf, httpx2.HTTPStatusError | MCPError):
        # The status the server answered with, read off the wire: the SDK reports a request's 4xx or
        # 5xx answer, and a redirect it did not follow whose location httpx2 can resolve, as a
        # JSON-RPC error that drops the status; it reads any other 3xx body as the answer.
        recorded = _recorded_failure(capture, leaf)
        if recorded is not None:
            return recorded
    if isinstance(leaf, httpx2.HTTPStatusError):
        # Worded from the status alone: the error's text names the whole request URL.
        return _http_failure(leaf.response.status_code)
    if isinstance(leaf, MCPError):
        return _protocol_failure(leaf.error.code, leaf.error.message)
    tls = find_tls_error(leaf)
    if tls is not None:
        return ConnectFailure("tls", f"TLS handshake failed: {_tls_reason(tls)}")
    if isinstance(leaf, TimeoutError | httpx2.TimeoutException):
        detail = str(leaf) if isinstance(leaf, TimeoutError) else ""
        return ConnectFailure("timeout", detail or "The server did not answer in time")
    if _refuses_header(leaf):
        # Raised before the request leaves, quoting the header it refused.
        return ConnectFailure("error", _HEADER_REFUSED)
    if isinstance(leaf, httpx2.TransportError):
        # Only a failed connect means the host or port; the pre-flight reached both, so a
        # connection dropped or refused after it (a server or proxy that closes without
        # answering, plain HTTP to a TLS port) is something else.
        kind: ConnectFailureKind = (
            "unreachable" if isinstance(leaf, httpx2.ConnectError) else "error"
        )
        return ConnectFailure(
            kind, f"Connection failed: {leaf}" if str(leaf) else "Connection failed"
        )
    return None


def classify_connect_failure(
    exc: BaseException, capture: _AuthCapture | None = None
) -> ConnectFailure:
    """Why connecting to an MCP server failed, from what the connect raised.

    The SDK's task groups can hold the cause beside the side effects of the teardown it set off, in
    any order. The answer is, first to apply: the client's own shutdown; a failure recognized here
    with a kind of its own; the status *capture* recorded off the wire; a failure recognized here as
    a plain ``error``; a connection that closed under the requests; and last the first exception's
    type and message, not ``recognized``. *capture* is the connection's HTTP failure carrier, for
    connect failures only and when it is new to the connection: its status words an HTTP failure
    whatever the SDK raises for it, and tells a 404 on a held session from one on initialize. No
    message carries request headers: HTTP failures are worded here from the status, a refused header
    is never quoted, and redirect text is quoted only after a recorded redirect with a location
    (:func:`_recorded_failure` says when that text can still be the server's).
    """
    leaves = _failure_leaves(exc)
    for leaf in leaves:
        if isinstance(leaf, MCPShutdownError):
            return ConnectFailure("error", str(leaf))  # already in words
    failures = [f for f in (_classify_leaf(leaf, capture) for leaf in leaves) if f is not None]
    for failure in failures:
        if failure.kind != "error":
            return failure
    recorded = _recorded_failure(capture, leaves[0] if leaves else None)
    if recorded is not None:
        return recorded
    if failures:
        return failures[0]
    if any(
        isinstance(leaf, MCPError) and leaf.error.code == mcp_types.CONNECTION_CLOSED
        for leaf in leaves
    ):
        return ConnectFailure("error", _CONNECTION_CLOSED)
    return ConnectFailure(
        "error", _exception_summary(leaves[0] if leaves else exc), recognized=False
    )


@dataclass(frozen=True)
class ConnectionProbe:
    """What one connection test found: the server's catalog, or why it could not be read.

    ``tools`` names the tools a connect would publish; ``skipped_tools`` are the ones it would leave
    out (:func:`_split_tools`).
    """

    tools: list[str] = field(default_factory=list)
    skipped_tools: tuple[SkippedTool, ...] = ()
    resources: int = 0
    prompts: int = 0
    failure: ConnectFailure | None = None


# How long a finished connection test waits for tasks the SDK left running to unwind.
_PROBE_TEARDOWN_S = 5.0
# Longest error text a connection test reports. Longer than a server's recorded error: the
# test's reader is the admin who typed the URL, and the SDK's redirect advice ends the text.
_PROBE_ERROR_MAX_LEN = 1024


def _extract_supported_versions(data: Any) -> list[str] | None:
    """Return ``data.supported`` from an ``UNSUPPORTED_PROTOCOL_VERSION`` error, if present."""
    supported = (
        data.get("supported") if isinstance(data, dict) else getattr(data, "supported", None)
    )
    if isinstance(supported, list) and all(isinstance(v, str) for v in supported):
        return supported
    return None


async def _negotiate_session(
    session: ClientSession,
    *,
    capture: _AuthCapture | None = None,
) -> None:
    """Negotiate the MCP protocol version on *session*: probe ``server/discover`` (2026-07-28)
    and fall back to the ``initialize`` handshake on servers that predate it.

    On HTTP transports, a probe answered with a status the response hook records on *capture* (a 401
    or 403, or a redirect judged unfollowed) ends the negotiation, because ``initialize`` would meet
    the same answer. A probe that timed out ends it too: the SDK leaves that request in flight, and
    on HTTP an error status answering it after the handshake would be recorded against the new
    session (#1502). Any other refusal of the probe falls back to ``initialize``, as the SDK's own
    negotiation does, including one with -32000, the code the SDK also uses for
    ``CONNECTION_CLOSED``: some servers refuse a request sent before their session with it (#1489),
    and on a connection that really closed ``initialize`` fails at once the same way.
    """
    result: mcp_types.DiscoverResult | None = None
    version = LATEST_MODERN_VERSION
    for attempt in range(2):
        try:
            raw = await session.send_discover(version)
            result = mcp_types.DiscoverResult.model_validate(raw, by_name=False)
            break
        except MCPError as exc:
            if exc.error.code == mcp_types.UNSUPPORTED_PROTOCOL_VERSION:
                supported = _extract_supported_versions(exc.error.data)
                mutual = [v for v in MODERN_PROTOCOL_VERSIONS if v in (supported or ())]
                if mutual and attempt == 0:
                    version = mutual[-1]
                    continue
                if supported is not None and not any(
                    v in HANDSHAKE_PROTOCOL_VERSIONS for v in supported
                ):
                    raise
            if exc.error.code == mcp_types.REQUEST_TIMEOUT or (
                capture is not None
                and (capture.status is not None or capture.first_error is not None)
            ):
                raise
            try:
                await session.initialize()
            except MCPError as handshake_exc:
                if (
                    handshake_exc.error.code != mcp_types.UNSUPPORTED_PROTOCOL_VERSION
                    or attempt != 0
                    or (
                        capture is not None
                        and (capture.status is not None or capture.first_error is not None)
                    )
                ):
                    raise
                supported = _extract_supported_versions(handshake_exc.error.data)
                mutual = [v for v in MODERN_PROTOCOL_VERSIONS if v in (supported or ())]
                if not mutual:
                    raise
                version = mutual[-1]
                continue
            break
        except ValidationError:
            if capture is not None and (
                capture.status is not None or capture.first_error is not None
            ):
                raise
            await session.initialize()
            break

    if result is not None:
        if any(v in MODERN_PROTOCOL_VERSIONS for v in result.supported_versions):
            session.adopt(result)
        elif not result.supported_versions or any(
            v in HANDSHAKE_PROTOCOL_VERSIONS for v in result.supported_versions
        ):
            await session.initialize()
        else:
            raise MCPError(
                code=mcp_types.UNSUPPORTED_PROTOCOL_VERSION,
                message=(
                    f"Unsupported protocol version from server/discover: "
                    f"client supports {list(MODERN_PROTOCOL_VERSIONS)}, "
                    f"server supports {result.supported_versions}"
                ),
            )
    if capture is not None:
        capture.negotiated = True


async def _enter_subscription(
    stack: AsyncExitStack,
    session: ClientSession,
    *,
    resource_subscriptions: Sequence[str] = (),
    capture: _AuthCapture | None = None,
    timeout: float = 10.0,
) -> Subscription | None:
    """Open a ``subscriptions/listen`` stream on *stack* for a 2026-07-28 *session* that
    advertises ``list_changed`` or resource ``subscribe`` capabilities, or return ``None``.

    ``None`` also when the server acknowledges none of the requested notifications: it will send
    nothing, so there is nothing to listen to.
    """
    if session.protocol_version not in MODERN_PROTOCOL_VERSIONS:
        return None
    caps = session.server_capabilities
    if caps is None:
        return None
    tools_changed = bool(caps.tools and caps.tools.list_changed)
    resources_changed = bool(caps.resources and caps.resources.list_changed)
    prompts_changed = bool(caps.prompts and caps.prompts.list_changed)
    resources_subscribe = bool(caps.resources and caps.resources.subscribe)
    uris = (
        [u for u in resource_subscriptions if isinstance(u, str) and u]
        if resources_subscribe
        else []
    )
    if not (tools_changed or resources_changed or prompts_changed or uris):
        return None
    child_stack = await stack.enter_async_context(AsyncExitStack())
    try:
        async with asyncio.timeout(timeout):
            sub = await child_stack.enter_async_context(
                listen(
                    session,
                    tools_list_changed=tools_changed,
                    resources_list_changed=resources_changed,
                    prompts_list_changed=prompts_changed,
                    resource_subscriptions=uris,
                )
            )
    except (MCPError, ListenNotSupportedError, SubscriptionLost, TimeoutError) as exc:
        await child_stack.aclose()
        if _is_dead_transport(exc, capture=capture) or (
            capture is not None and capture.status is not None
        ):
            raise
        return None
    honored = sub.honored
    if not (
        honored.tools_list_changed
        or honored.prompts_list_changed
        or honored.resources_list_changed
        or honored.resource_subscriptions
    ):
        await child_stack.aclose()
        return None
    return sub


async def _park_transport_owner(
    close_requested: asyncio.Event,
    sub: Subscription | None,
    *,
    sub_stack: AsyncExitStack | None = None,
    relisten: Callable[[AsyncExitStack], Awaitable[Subscription | None]] | None = None,
    relisten_requested: asyncio.Event | None = None,
    on_relisten: Callable[[], None] | None = None,
) -> None:
    """Park a transport owner until *close_requested* is set.

    When *relisten* is ``None``, drains *sub* once (propagating :class:`SubscriptionLost`)
    and waits for *close_requested*. When *relisten* is provided, supervises the
    ``subscriptions/listen`` stream in-task using a per-subscription child
    :class:`AsyncExitStack`, re-opening on graceful server stream recycling or
    *relisten_requested* without tearing down the underlying :class:`ClientSession`,
    while propagating :class:`SubscriptionLost` so an unexpected transport drop triggers
    normal session eviction and reconnect.
    """
    can_relisten = relisten is not None and relisten_requested is not None

    async def _wait_signal(*, timeout: float | None = None) -> None:
        if not can_relisten and timeout is None:
            await close_requested.wait()
            return
        tasks = {asyncio.create_task(close_requested.wait())}
        if can_relisten and relisten_requested is not None:
            tasks.add(asyncio.create_task(relisten_requested.wait()))
        try:
            await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()

    async def _next_event(target: Subscription) -> bool:
        """Wait for *target*'s next event: True for one, False once its stream has ended."""
        try:
            await anext(target)
        except StopAsyncIteration:
            return False
        return True

    async def _drain(target: Subscription) -> bool:
        """Consume *target*'s events until its stream ends or a close or relisten is signalled,
        and say whether any event arrived. :class:`SubscriptionLost` propagates.

        A wait cancelled by the signal consumes nothing, and leaving ``listen()`` afterwards ends
        the subscription.
        """
        received = False
        signal = asyncio.create_task(_wait_signal())
        try:
            while True:
                event = asyncio.create_task(_next_event(target))
                # Retrieve what a late-cancelled wait raised, so it is not reported unseen.
                event.add_done_callback(lambda t: t.cancelled() or t.exception())
                try:
                    await asyncio.wait({event, signal}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not event.done():
                        event.cancel()
                if not event.done() or event.cancelled():
                    return received
                if not event.result():
                    return received
                received = True
        finally:
            signal.cancel()

    current_sub = sub
    first_iteration = True
    consecutive_quick_closes = 0
    need_relisten_refetch = False
    while not close_requested.is_set():
        iter_stack = sub_stack if first_iteration and sub_stack is not None else AsyncExitStack()
        async with iter_stack:
            if not first_iteration:
                assert relisten is not None and relisten_requested is not None
                relisten_requested.clear()
                current_sub = await relisten(iter_stack)
                if need_relisten_refetch and current_sub is not None and on_relisten is not None:
                    on_relisten()
                need_relisten_refetch = False
            first_iteration = False

            if current_sub is None:
                await _wait_signal()
                continue

            started_at = time.monotonic()
            received_event = await _drain(current_sub)

        if close_requested.is_set():
            return
        if not can_relisten:
            await close_requested.wait()
            return
        if relisten_requested is not None and relisten_requested.is_set():
            consecutive_quick_closes = 0
            need_relisten_refetch = False
            continue
        need_relisten_refetch = True
        if received_event or time.monotonic() - started_at >= 1.0:
            consecutive_quick_closes = 0
            await _wait_signal(timeout=1.0)
        else:
            consecutive_quick_closes += 1
            if consecutive_quick_closes >= 2:
                current_sub = None
                consecutive_quick_closes = 0
                await _wait_signal()
            else:
                await _wait_signal(timeout=1.0)


async def _probe_http_server(
    url: str, headers: dict[str, str], label: str, tls_skip_verify: bool
) -> ConnectionProbe:
    """Connect, negotiate and list the catalogs once; see :func:`probe_http_server`."""
    deadline = asyncio.get_running_loop().time() + MCPClientManager._CONNECT_TIMEOUT
    capture = _AuthCapture()
    try:
        await _tcp_preflight(label, url, MCPClientManager._TCP_PROBE_TIMEOUT)
        async with (
            _make_capturing_http_client(
                capture, headers=headers, tls_skip_verify=tls_skip_verify
            ) as http_client,
            streamable_http_client(
                url,
                http_client=http_client,
                max_sse_event_size=MAX_SSE_EVENT_SIZE,
            ) as (read, write),
            ClientSession(read, write) as session,
        ):
            _session_http_captures[session] = capture
            # The deadline covers the requests, never the unwind after them: a cancel landing in
            # the SDK's exit could leave an anyio cancel scope half-exited. An unwind that runs
            # over (a server that trickles its answer to the request ending the session) is cut
            # off by probe_http_server, on this loop of the test's own, closed right after.
            async with asyncio.timeout_at(deadline):
                await _negotiate_session(session, capture=capture)
                tools, resources, templates, prompts = await _discover_catalogs(
                    session,
                    label,
                    lambda listing: listing,
                    timeout=MCPClientManager._CONNECT_TIMEOUT,
                    reap_grace=MCPClientManager._OWNER_CANCEL_GRACE_S,
                )
    except (Exception, BaseExceptionGroup) as exc:
        failure = classify_connect_failure(exc, capture)
        message = _sanitize_error_text(failure.message, _PROBE_ERROR_MAX_LEN)
        return ConnectionProbe(failure=replace(failure, message=message))
    published, skipped_tools = _split_tools(tools)
    return ConnectionProbe(
        tools=[tool.name for tool in published],
        skipped_tools=skipped_tools,
        resources=len(resources) + len(templates),
        prompts=len(prompts),
    )


def probe_http_server(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    name: str = "",
    tls_skip_verify: bool = False,
) -> ConnectionProbe:
    """Test a Streamable HTTP MCP server the way a connect would reach it, publishing nothing.

    Runs the connect's TCP pre-flight, then connects with the connect's HTTP client, initializes,
    and lists the tools, plus the resources and prompts when the server advertises them, all within
    the connect timeout. Nothing is recorded or published, and nothing outlives the call. *name*
    labels the server in error messages; the URL's host stands in when it is empty.
    *tls_skip_verify* accepts any certificate, as a saved server with that setting does.

    Blocks the calling thread for up to :func:`probe_http_server_max_s`, plus the time the check of
    the listed tools' input schemas takes once the server has answered (a few milliseconds a tool),
    which no timeout cuts short. The test runs on an event loop of its own, so a fault inside the
    SDK stays in this thread instead of stalling the caller's loop.
    """
    label = name or urllib.parse.urlparse(url).hostname or url
    loop = asyncio.new_event_loop()
    try:
        test = loop.create_task(
            _probe_http_server(url, dict(headers or {}), label, tls_skip_verify)
        )
        # The SDK bounds each read of the request that ends the session, not the request: held
        # here to the bound as a whole, and the teardown below has the rest of it.
        loop.run_until_complete(
            asyncio.wait({test}, timeout=probe_http_server_max_s() - _PROBE_TEARDOWN_S)
        )
        if not test.done():
            return ConnectionProbe(
                failure=ConnectFailure("timeout", "The server did not answer in time")
            )
        return test.result()
    finally:
        try:
            # Let a task the SDK left behind unwind in its own task, as ``asyncio.run`` does, but
            # never close leftover async generators the way it also does: that runs their cleanup
            # in another task, exiting their anyio cancel scopes cross-task.
            leftover = asyncio.all_tasks(loop)
            for task in leftover:
                task.cancel()
            if leftover:
                loop.run_until_complete(asyncio.wait(leftover, timeout=_PROBE_TEARDOWN_S))
        finally:
            # Also shuts down the resolver threads, without waiting on a lookup in flight.
            loop.close()


def probe_http_server_max_s() -> float:
    """The longest :func:`probe_http_server` blocks: the connect timeout, the grace a cancelled
    resource listing has to unwind, the request that ends the session, and the teardown."""
    return (
        MCPClientManager._CONNECT_TIMEOUT
        + MCPClientManager._OWNER_CANCEL_GRACE_S
        + _SESSION_END_TIMEOUT_S
        + _PROBE_TEARDOWN_S
    )


# ---------------------------------------------------------------------------
# Per-server state containers
# ---------------------------------------------------------------------------


@dataclass
class StaticServerState:
    """Per-server state for auth_type ∈ {none, static}. Name-keyed only.

    The upcoming per-user pool integration introduces PoolEntryState as
    the (user, server)-keyed sibling for auth_type=oauth_user. Together
    with the typed map declarations (dict[str, StaticServerState] vs
    dict[tuple[str, str], PoolEntryState]), this makes accidental
    cross-keying lookups easier to catch in review and rejected by mypy.
    """

    name: str
    session: Any | None = None
    # Transport ownership. The owner task is the ONE task that enters and
    # exits the transport + ClientSession context managers (anyio cancel
    # scopes are host-task-bound: a scope whose host task has finished can
    # never be exited, and anyio then re-delivers cancellation to it in a
    # ``call_soon`` loop forever — the SDK #2147 100%-CPU spin). The exit
    # stack is deliberately a LOCAL of the owner coroutine, unreachable from
    # other tasks, so nothing can ``aclose()`` it cross-task. Teardown asks
    # the owner to close via ``close_requested`` (see
    # ``_teardown_static_session`` for the close protocol).
    owner_task: asyncio.Task[None] | None = None
    close_requested: asyncio.Event | None = None
    relisten_requested: asyncio.Event | None = None
    streams: tuple[Any, Any] | None = None
    # Replaced for each connection. A dispatch that starts with no other call in flight resets
    # it (see ``_static_session_op``); calls that overlap share it.
    http_capture: _AuthCapture | None = None
    http_fired_event: asyncio.Event | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    # The tools the server lists that ``tools`` leaves out (see ``_split_tools``): published and
    # withdrawn with ``tools`` (see ``MCPClientManager._publish_tool_catalog``).
    skipped_tools: tuple[SkippedTool, ...] = ()
    resources: list[dict[str, Any]] = field(default_factory=list)
    prompts: list[dict[str, Any]] = field(default_factory=list)
    # Dispatch counter for the health-loop eviction interlock (mirrors
    # ``PoolEntryState.in_flight``): the liveness ping skips and never evicts a
    # server with ``in_flight > 0`` so a long-running ``call_tool`` pins its
    # session against teardown. Incremented/decremented on the mcp-loop around
    # the session op by ``_static_session_op``.
    in_flight: int = 0
    supports_list_changed: bool = False
    supports_resources: bool = False
    supports_prompts: bool = False
    supports_resource_list_changed: bool = False
    supports_prompt_list_changed: bool = False


@dataclass
class PoolEntryState:
    """Per-(user, server) state for auth_type = oauth_user.

    open_lock has no default — the mcp-loop invariant forbids allocating
    an asyncio.Lock outside the mcp-loop; the pool integration allocates
    lazily inside connect coroutines.

    ``in_flight`` is a dispatch counter used by the eviction interlock:
    eviction skips entries with ``in_flight > 0`` so a long-running
    ``call_tool`` can release ``open_lock`` while still pinning the
    entry's session against teardown.

    ``auth_capture`` is bound once at first connect (passed to :func:`_make_capturing_http_client`);
    the hook closes over this object for the life of the underlying ``httpx2.AsyncClient``. Each
    dispatch resets the carrier's fields under ``open_lock`` before ``call_tool`` and reads them
    after — a per-dispatch carrier would fail silently on session reuse because the hook is bound at
    connect time, not per dispatch.
    """

    key: tuple[str, str]  # (user_id, server_name)
    open_lock: asyncio.Lock
    session: Any | None = None
    # Transport ownership. The owner task is the ONE task that enters and
    # exits the transport + ClientSession context managers (anyio cancel
    # scopes are host-task-bound: a scope whose host task has finished can
    # never be exited, and anyio then re-delivers cancellation to it in a
    # ``call_soon`` loop forever — the SDK #2147 100%-CPU spin). The exit
    # stack is deliberately a LOCAL of the owner coroutine, unreachable from
    # other tasks, so nothing can ``aclose()`` it cross-task. Teardown asks
    # the owner to close via ``close_requested`` (see ``_teardown_pool_entry``
    # for the close protocol).
    owner_task: asyncio.Task[None] | None = None
    close_requested: asyncio.Event | None = None
    relisten_requested: asyncio.Event | None = None
    streams: tuple[Any, Any] | None = None
    # Catalog state — populated lazily once per-user discovery wires
    # in; left ``None`` here so 200-entry pools don't retain 600 empty
    # list objects.
    tools: list[dict[str, Any]] | None = None
    # The tools the server lists that ``tools`` leaves out (see ``_split_tools``): published and
    # withdrawn with ``tools`` (see ``MCPClientManager._publish_tool_catalog``).
    skipped_tools: tuple[SkippedTool, ...] = ()
    resources: list[dict[str, Any]] | None = None
    prompts: list[dict[str, Any]] | None = None
    last_used: float = 0.0
    in_flight: int = 0
    # Access token this session's httpx2 client was connected with. The bearer is
    # frozen into the client's STATIC headers at connect (_connect_one_pool), so
    # when the stored token later refreshes we compare against this to detect a
    # stale session and reconnect (rebind the current token) proactively —
    # instead of replaying the stale bearer and eating a guaranteed upstream 401.
    bound_token: str | None = None
    auth_capture: _AuthCapture = field(default_factory=_AuthCapture)
    # Set by the response hook on auth, held-session 404, or 5xx responses;
    # awaited alongside the SDK call and transport owner.
    # Must be allocated on the mcp-loop (per :class:`asyncio.Event`'s
    # loop-binding contract); ``_ensure_pool_entry`` runs on the loop
    # so the dataclass default_factory is safe.
    auth_fired_event: asyncio.Event = field(default_factory=asyncio.Event)
    # Capability flags mirror ``StaticServerState`` so the pool path can
    # gate resource / prompt discovery the same way (RFC §3.2). Tools
    # are always discovered, so no ``supports_tools`` flag is needed —
    # but ``listChanged`` for tools is also implicit (the notification
    # handler is always registered). Resources and prompts get explicit
    # presence flags because we skip discovery entirely when the
    # capability is absent.
    supports_resources: bool = False
    supports_prompts: bool = False
    supports_resource_list_changed: bool = False
    supports_prompt_list_changed: bool = False

    def drop_session(self) -> None:
        """Drop the cached session AND its paired plaintext bearer copy.

        The ONE way to null ``session``: ``bound_token`` is read only
        under a live session (stale-rebind detection) and overwritten
        at reconnect, so it is dead the moment the session goes — and
        an entry may cool indefinitely after any drop, which must not
        retain a plaintext credential for the life of the user's
        sessions. A site that nulled ``session`` directly would
        silently re-open that hole.
        """
        self.session = None
        self.bound_token = None


# ---------------------------------------------------------------------------
# Client manager
# ---------------------------------------------------------------------------


class MCPClientManager:
    """Manages connections to one or more MCP servers.

    Runs a background asyncio event loop in a daemon thread and exposes
    synchronous methods for tool discovery and invocation.
    """

    def __init__(
        self,
        server_configs: dict[str, dict[str, Any]],
    ) -> None:
        self._server_configs = server_configs
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

        # Per-server state for auth_type ∈ {none, static}.  Each entry holds
        # session/owner-task/streams/catalog/capability flags for one
        # name-keyed connection.  The upcoming per-user pool integration introduces a
        # sibling pool-entry map for auth_type=oauth_user; static entries
        # always live here.
        self._static_servers: dict[str, StaticServerState] = {}

        self._tools: list[dict[str, Any]] = []
        # prefixed_name -> (server_name, original_tool_name).
        # ``_db_servers_to_config`` strips ``oauth_user`` rows on the way
        # into ``_static_servers``, so any tool that landed in ``_tool_map``
        # is by construction static-path; ``_resolve_pool_target`` uses
        # presence-in-map (not the auth_type column) to short-circuit.
        self._tool_map: dict[str, tuple[str, str]] = {}
        self._connected = threading.Event()
        self._error: str | None = None
        # Names managed by the DB (added via reconcile_sync / add_server_sync).
        # Config-file servers loaded at startup are NOT in this set and
        # will never be removed by reconcile_sync.
        self._db_managed: set[str] = set()
        # A reload's retry of a DB server that is down, by name (``_start_reconnect_down``), for a
        # removal of the server to cancel.
        self._reload_retries: dict[str, concurrent.futures.Future[None]] = {}
        # Per-server last-error tracking (set on failure, cleared on success)
        self._last_error: dict[str, str] = {}
        # Last tool-DISCOVERY error for pool (oauth_user / oauth_obo) servers,
        # keyed (user_id, server_name) like the pool entries it describes: set
        # when a user's prime/connect raises during discovery (transport, 5xx,
        # timeout), cleared when THAT user's pool connects. Surfaced per-user
        # via get_server_status(...)["discovery_error"] so a swallowed
        # discovery failure (e.g. a 500 from the MCP endpoint) is visible
        # instead of the server silently contributing zero tools — and visible
        # only to the user it happened to: the recorded exception text is
        # per-user data (another account's failure must never render in this
        # user's results), and another user's success must not erase a signal
        # that is still true for this one.
        self._pool_discovery_error: dict[tuple[str, str], str] = {}

        # Listener infrastructure (tool-change callbacks for ChatSession).
        # Each entry is ``(user_id, callback)``: ``user_id=None`` is the
        # admin / global listener (fires on every tool-change), a string
        # ``user_id`` fires only on changes scoped to that user OR on
        # global static-path changes. RFC §3.3.
        self._listeners: list[tuple[str | None, Callable[[], None]]] = []
        self._listeners_lock = threading.Lock()

        # Merged resource catalog
        self._resources: list[dict[str, Any]] = []
        self._resource_map: dict[str, tuple[str, str]] = {}  # uri → (server, uri)
        # Phase 7b: each entry is ``(user_id, callback)`` mirroring the
        # tool-listener shape (RFC §3.3) — ``user_id=None`` is the admin
        # / global listener (fires on every change), a string ``user_id``
        # fires only on changes scoped to that user OR on global static
        # changes.
        self._resource_listeners: list[tuple[str | None, Callable[[], None]]] = []
        self._resource_listeners_lock = threading.Lock()

        # Merged prompt catalog
        self._prompts: list[dict[str, Any]] = []
        self._prompt_map: dict[str, tuple[str, str]] = {}  # prefixed → (server, original)
        # Phase 7b: see ``_resource_listeners`` for the tuple shape rationale.
        self._prompt_listeners: list[tuple[str | None, Callable[[], None]]] = []
        self._prompt_listeners_lock = threading.Lock()

        # Template prefix → (server_name, full_template_uri) for URI expansion
        self._template_prefixes: dict[str, tuple[str, str]] = {}

        # Governance storage (optional — set via set_storage())
        self._storage: Any = None
        self._sync_lock = threading.Lock()
        # Closed by shutdown() before it empties the catalogs, reopened by start(); see
        # sync_prompts_to_storage.
        self._prompt_sync_open = True

        # Circuit breaker (per-server) — prevents repeated calls to broken servers
        self._consecutive_failures: dict[str, int] = {}
        self._circuit_open_until: dict[str, float] = {}  # monotonic timestamp
        self._circuit_trip_count: dict[str, int] = {}  # backoff exponent

        # Notification debounce, keyed ``(server, kind)`` — kind-scoped to
        # match the kind-scoped refreshes: a server-scoped stamp would drop
        # a different-kind notification inside the window outright, with no
        # parked runner to observe the change.
        self._last_notification_refresh: dict[tuple[str, str], float] = {}
        # Coalescing markers for spawned static ``list_changed`` refreshes,
        # keyed ``(server, kind)``: set at spawn, cleared the moment the
        # runner acquires the per-name connect lock (before its list call).
        # While set, further notifications for the server+kind are dropped —
        # the parked runner's fresh list will observe their change — bounding
        # the connect lock's waiter queue at ONE parked runner per
        # server+kind. Mirrors ``_pool_refresh_pending``.
        self._static_refresh_pending: set[tuple[str, str]] = set()
        # Servers whose last static-path refresh FAILED (or was skipped as
        # lock-busy) while their transport stayed up. There is NO periodic
        # refresh pass — push + manual + post-reconnect are the only
        # drivers — so without this a catalog whose one ``list_changed``
        # push failed on a transient blip stays stale for every user on
        # the node until an operator intervenes. The health tick drains
        # this set: one bounded, lock-serialized full refresh per tick
        # until a pass completes. Cleared by every session drop / removal
        # (the reconnect's rediscovery supersedes the retry).
        self._static_refresh_retry: set[str] = set()

        # Last refresh outcome (Phase 9 — admin status indicator).  Per-
        # server tuple of ``(unix_ts, outcome)`` where outcome is one of
        # ``ok`` or ``error:<ExceptionClassName>``.  Populated by
        # ``_refresh_server`` on every call (success and failure paths),
        # which means manual operator-driven refresh (``refresh_sync``)
        # AND the ``_cb_auto_reconnect`` follow-up that schedules
        # ``_refresh_server`` directly both populate the field — adding
        # a future schedule site only needs to call ``_refresh_server``
        # to participate.  Read by the admin status endpoint to render
        # the per-server "last refresh" pill.  No initial entry is
        # created at server-register time — absence surfaces as ``null``
        # in the admin JSON, which the UI renders as "never".
        self._last_refresh: dict[str, tuple[float, str]] = {}

        # Per-(user, server) state for auth_type=oauth_user. Loop-bound:
        # mutated only on the mcp-loop. Sync threads reach it through
        # ``_submit_root``.
        self._user_pool_entries: dict[tuple[str, str], PoolEntryState] = {}
        # (user, server) keys with a session-start prime in flight — collapses
        # concurrent primes (multiple ChatSession starts) before the redundant
        # token/server-row DB reads. Mutated only on the single mcp-loop thread,
        # so no lock is needed.
        self._priming_keys: set[tuple[str, str]] = set()
        # LRU tracking: monotonic last-access timestamp per pool key.
        self._user_pool_last_used: dict[tuple[str, str], float] = {}
        # Per-key lock guarding open / dispatch / close. Allocated lazily
        # inside ``_ensure_pool_entry`` (which runs only on the mcp-loop)
        # so each ``asyncio.Lock`` binds to the correct loop on first use.
        self._user_pool_locks: dict[tuple[str, str], asyncio.Lock] = {}

        # Per-(user, server) catalog state. Tools live on
        # ``PoolEntryState.tools`` (the dataclass already carries the
        # field — it's populated lazily by per-user discovery on first
        # connect). ``_user_tool_map`` is the per-user prefixed-name
        # index, mirroring static ``_tool_map``: outer key is ``user_id``,
        # inner is ``prefixed_name → (server_name, original_name)``.
        # Phase 7b lights up the resource/prompt sibling dicts below.
        self._user_tool_map: dict[str, dict[str, tuple[str, str]]] = {}
        # Per-user merged tool list (one snapshot per user_id), updated
        # atomically alongside ``_user_tool_map`` in
        # ``_rebuild_user_tool_map``. ``get_tools(user_id=...)`` reads
        # this via a single dict-get (atomic under GIL) so sync-thread
        # callers (ChatSession) never iterate ``_user_pool_entries``
        # concurrently with the mcp-loop's mutations of the same dict
        # (insert in ``_ensure_pool_entry`` / the SOLE pop in
        # ``_close_pool_entry_if_idle``'s full-drop path).
        self._user_tools: dict[str, list[dict[str, Any]]] = {}

        # Per-user resource catalog. Mirrors ``_user_tool_map`` /
        # ``_user_tools``: outer key is ``user_id``, inner is
        # ``uri → (server_name, uri)``. Loop-only writes via
        # :meth:`_rebuild_user_resource_map`; sync-thread reads via a
        # single dict-get on ``_user_resources`` (atomic under GIL).
        # RFC §3.2 — Phase 7b lights this up.
        self._user_resource_map: dict[str, dict[str, tuple[str, str]]] = {}
        self._user_resources: dict[str, list[dict[str, Any]]] = {}
        # Per-user template-prefix index for resource URI expansion.
        # ``_user_template_prefixes[user_id][prefix] = (server, full_template_uri)``.
        # Used by :meth:`_match_template`'s per-user-first lookup branch
        # (scope decision 0.1).
        self._user_template_prefixes: dict[str, dict[str, tuple[str, str]]] = {}

        # Per-user prompt catalog. Mirrors ``_user_tool_map`` /
        # ``_user_tools`` for prompts: outer key is ``user_id``, inner
        # is ``prefixed_name → (server_name, original_name)``.
        self._user_prompt_map: dict[str, dict[str, tuple[str, str]]] = {}
        self._user_prompts: dict[str, list[dict[str, Any]]] = {}

        # Notification debounce for pool sessions, keyed
        # ``((user_id, server), kind)``. Mirrors ``_last_notification_refresh``
        # (static) but per-pool-key so a noisy server in one user's pool
        # doesn't suppress a refresh in another user's pool of the same
        # server — and kind-scoped for the same reason as the static stamp:
        # refreshes are kind-scoped, so a key-scoped stamp would drop a
        # different-kind notification inside the window outright.
        self._last_pool_notification_refresh: dict[tuple[tuple[str, str], str], float] = {}
        # Coalescing markers for spawned ``list_changed`` refreshes, keyed
        # ``((user_id, server), kind)``: set at spawn, cleared the moment
        # the runner acquires ``open_lock`` (before its list call). While
        # set, further notifications for the key+kind are dropped — the
        # parked runner's fresh list will observe their change — bounding
        # the lock's waiter queue at ONE parked runner per key+kind.
        self._pool_refresh_pending: set[tuple[tuple[str, str], str]] = set()

        # Pool tuning (read at construction; falls back to defaults).
        mcp_cfg = load_config("mcp")
        self._user_pool_idle_ttl_s = float(mcp_cfg.get("user_session_idle_ttl_seconds", 600))
        self._user_pool_lru_max = int(mcp_cfg.get("user_session_lru_max", 200))
        # Background token-freshness sweep cadence (seconds). Keeps every
        # consented oauth_user grant hot for unattended / autonomous work. Kept
        # comfortably under the shortest common access-token lifetime so a token
        # is refreshed before it lapses; 240 s clears the usual 300 s floor with
        # margin. A value <= 0 DISABLES the sweep (the task is never started); a
        # positive value is floored at ``_MIN_USER_TOKEN_SWEEP_S`` so a
        # fat-fingered tiny cadence can't turn the loop into a CPU/DB/AS
        # busy-loop (``asyncio.sleep(0)`` yields without delay).
        raw_sweep_s = float(mcp_cfg.get("user_token_sweep_seconds", 240))
        self._user_token_sweep_s = (
            max(self._MIN_USER_TOKEN_SWEEP_S, raw_sweep_s) if raw_sweep_s > 0 else 0.0
        )
        # How long a consented grant's refresh token may sit un-exercised before
        # the sweep FORCE-refreshes it (even while the access token is still
        # fresh) to keep it alive for a provider that ages out idle refresh
        # tokens — the exact unattended-work failure the sweep exists to prevent.
        # <= 0 disables keepalive (only near-expiry refreshes). Must sit safely
        # under the shortest provider refresh-token idle timeout; 1800s (30m)
        # clears a ~1h idle window with margin. Effective floor is the sweep
        # cadence (a grant can't be force-refreshed more than once per tick).
        self._user_token_refresh_keepalive_s = float(
            mcp_cfg.get("user_token_refresh_keepalive_seconds", 1800)
        )
        # Static-server health loop: liveness-ping cadence (seconds). Each tick pings every
        # connected static server (evicting a dead-but-idle one so it is reconnected) and retries
        # any disconnected one on a capped, jittered, forever backoff. The SDK gives up
        # reconnecting its GET stream after 2 attempts with no backoff (verified: mcp 2.3.0) and
        # never reconnects other transports, so this is Turnstone's own reconnect — nothing
        # upstream to lean on. <= 0 disables the loop entirely.
        self._static_health_check_s = float(mcp_cfg.get("static_health_check_seconds", 30))
        # Rate-limit clock for the orphaned-scope disarm backstop
        # (:meth:`_maybe_disarm_orphaned_scopes`). Monotonic; 0.0 = never ran.
        self._last_scope_disarm: float = 0.0

        # OAuth integration. ``set_app_state`` wires app_state in after the
        # lifespan has built the token store / OAuth helpers; pool dispatch
        # asserts non-None when it actually runs, so static-only callers
        # never hit it.
        self._app_state: Any = None

        # In-memory cache of server names whose ``auth_type='oauth_user'``.
        # ``_db_servers_to_config`` strips oauth_user rows on the way into
        # ``_server_configs``, so neither that dict nor ``_static_servers``
        # carries auth_type. This set is populated alongside ``reconcile_sync``
        # / ``set_oauth_user_servers`` so per-turn callers (web_search
        # backend resolution) can answer "is this server pool-backed?"
        # without a SQL roundtrip.
        self._oauth_user_server_names: set[str] = set()
        # Sibling registry for auth_type='oauth_obo' servers (issue #551):
        # also pool-backed (per-user sessions), but with NO per-server
        # consent flow — tokens mint from the user's single captured
        # credential, so the priming / keep-alive-sweep / consent sites that
        # iterate ``_oauth_user_server_names`` deliberately exclude these.
        self._obo_server_names: set[str] = set()
        self._pool_server_configs: dict[str, dict[str, Any]] = {}
        # (user, server) → monotonic time of this node's last DB-confirmed
        # pending-consent DELETE. The dispatch-success clear skips its SQL
        # DELETE while the entry is younger than the TTL (keeps the hot path
        # write-free) and re-runs it once the entry ages out — so a
        # pending-consent row written by ANOTHER node after this node's last
        # clear still self-heals within one TTL window of active dispatching.
        # (A pure cleared-once set suppressed the clear forever: node A's
        # entry never invalidated when node B wrote a fresh row.) A failure
        # observed on THIS node re-arms the pair immediately
        # (_write_pending_consent pops it). Entries are pruned
        # opportunistically on insert — memory hygiene, not correctness.
        self._pending_consent_cleared: dict[tuple[str, str], float] = {}

        # Idle-eviction task handle. Scheduled lazily on the mcp-loop the
        # first time a pool entry is created (start() runs before pool
        # rows exist, so deferring keeps the task count at zero in
        # static-only deployments).
        self._user_pool_eviction_task: asyncio.Task[None] | None = None

        # Token-freshness sweep task handle. Like the eviction task it is a
        # dedicated handle (not in ``_background_tasks``); UNLIKE it, the sweep
        # is started once in ``_connect_all`` because a consented grant needs
        # keeping-hot even before any pool entry exists. Its tick early-returns
        # when no ``oauth_user`` server is configured, so a static-only / no-auth
        # deployment pays only a per-tick set-emptiness check — no AS calls, no
        # token-table scans.
        self._user_token_sweep_task: asyncio.Task[None] | None = None
        # ``(user, server)`` pairs whose dead-grant / undecryptable state the
        # sweep has already surfaced, so it badges + logs ONCE on the transition
        # rather than every tick. Pruned to the currently-consented set each
        # pass, so a recovered or re-consented grant re-arms the surfacing.
        # Loop-only mutation.
        self._token_sweep_warned: set[tuple[str, str]] = set()
        # Static-server health loop handle (started once in ``_connect_all``).
        self._static_health_task: asyncio.Task[None] | None = None
        # Per-server connect serialization. ``_connect_one`` tears down and
        # rebuilds the SHARED ``StaticServerState``; two concurrent reconnects
        # for one server (health loop + a dispatch's ``_cb_auto_reconnect``, or
        # an operator refresh) would interleave that teardown and corrupt the
        # entry. This per-name lock serializes them. Lazily created on the
        # mcp-loop (the asyncio.Lock allocation invariant).
        self._static_connect_locks: dict[str, asyncio.Lock] = {}
        # Per-server reconnect backoff state (health loop only, loop-bound):
        # consecutive-failure ``attempt`` count and the monotonic time of the
        # next allowed reconnect attempt. Capped + jittered, no attempt limit.
        self._static_reconnect_attempt: dict[str, int] = {}
        self._static_reconnect_next: dict[str, float] = {}
        # Per-server next liveness-ping deadline (monotonic).
        self._static_next_ping: dict[str, float] = {}

        # Strong references to fire-and-forget background tasks (catalog
        # refreshes etc.).  ``create_task`` alone keeps only a weak ref — an
        # untracked task can be GC'd mid-flight, and its exception surfaces
        # as "Task exception was never retrieved" at GC time instead of
        # being logged where it happened.  See ``_spawn_background``.
        self._background_tasks: set[asyncio.Task[Any]] = set()
        # Tasks running work that other threads submitted (see ``_submit_root``), and the ones
        # shutdown cancelled, whose cancellation reaches their callers as ``MCPShutdownError``.
        # Loop-only.
        self._root_tasks: set[asyncio.Task[Any]] = set()
        self._drained: set[asyncio.Task[Any]] = set()
        # The futures callers wait on for that work: added by ``_submit_root``, dropped as each
        # resolves. Shutdown fails any still pending once the loop thread has stopped.
        self._root_futures: set[concurrent.futures.Future[Any]] = set()
        # Every transport owner still running, with its close event (see ``_track_owner``).
        # Loop-only.
        self._owners: dict[asyncio.Task[None], asyncio.Event] = {}
        # Admission for work on the loop: cleared at the top of ``shutdown``, reset by ``start``.
        # Submitted work, background spawns and primes are refused while it is clear.
        # ``_submit_root`` checks it and counts itself in ``_submitting`` under the condition,
        # then enqueues outside it; shutdown clears it and waits for the count to reach zero, so
        # everything admitted is queued on the loop ahead of shutdown's drain.
        self._submission_cond = threading.Condition()
        self._submitting = 0
        self._accepting_work = True

        # 2026-07-28 protocol-level response caching (ttlMs / cacheScope),
        # per-URI resource subscriptions (subscriptions/listen + resources/updated),
        # and per-request opt-in server logging (_meta[io.modelcontextprotocol/logLevel]).
        self._response_cache_store = _ResponseCacheStore()
        self._response_caches: dict[_CacheOwner, ClientResponseCache] = {}
        self._response_cache_versions: dict[_CacheOwner, str] = {}
        self._resource_subscriptions: dict[str, tuple[str, ...]] = {}
        self._resource_updated_listeners: list[tuple[str | None, Callable[[str, str], None]]] = []
        self._resource_updated_listeners_lock = threading.Lock()
        raw_log_level = mcp_cfg.get("log_level")
        self._default_log_level: mcp_types.LoggingLevel | None = (
            cast_log_level
            if isinstance(raw_log_level, str)
            and (cast_log_level := _normalize_log_level(raw_log_level)) is not None
            else None
        )
        self._server_log_levels: dict[str, mcp_types.LoggingLevel | None] = {}

    def _ensure_static_state(self, name: str) -> StaticServerState:
        """Get or create the StaticServerState for ``name``.

        Returns an empty state on first access; subsequent fields are populated
        as connect proceeds.
        """
        state = self._static_servers.get(name)
        if state is None:
            state = StaticServerState(name=name)
            self._static_servers[name] = state
        return state

    async def _ensure_pool_entry(self, key: tuple[str, str]) -> PoolEntryState:
        """Get or create the PoolEntryState for ``(user_id, server_name)``.

        MUST run on the mcp-loop — the lazily-allocated ``asyncio.Lock``
        binds to whatever loop is current at construction, and the pool
        dispatch path relies on every per-key lock being bound to
        ``self._loop``.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None:
            lock = self._user_pool_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._user_pool_locks[key] = lock
            entry = PoolEntryState(key=key, open_lock=lock)
            self._user_pool_entries[key] = entry
            self._ensure_eviction_loop()
        return entry

    def _ensure_eviction_loop(self) -> None:
        """Start the idle-eviction loop if it isn't running. Loop-only.

        Deferred until the first pool entry OR discovery record
        materializes, so static-only deployments never spawn the task.
        The record trigger matters: the eviction tick's orphan sweep is
        the only reaper for entry-less discovery records, and a prime
        can fail (and record) before ``_ensure_pool_entry`` ever runs —
        on a node where no pool entry materializes, records would
        otherwise accumulate for the process lifetime with no reaper.
        """
        if self._user_pool_eviction_task is None and self._accepting_work:
            self._user_pool_eviction_task = asyncio.create_task(self._user_pool_eviction_loop())

    def set_app_state(self, app_state: Any) -> None:
        """Wire host authentication state for MCP pool dispatch.

        The MCP loop owns per-server coordination and presentation state.
        Protected token operations are submitted to the host's OAuth runtime.
        """
        self._app_state = app_state

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Launch background event loop and connect to all configured servers."""
        self._accepting_work = True
        self._prompt_sync_open = True
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-loop")
        self._thread.start()

        future = self._submit_root(self._connect_all)
        # The pass's future releases the wait, since it resolves however the pass ends: done,
        # failed, cancelled by shutdown's drain, or refused before its first step.
        future.add_done_callback(lambda _done: self._connected.set())
        self._connected.wait(timeout=30)
        # Surface any exception from _connect_all (unlikely — per-server errors are caught).
        # A shutdown that stopped it is not an initialization error.
        if future.done() and not future.cancelled():
            exc = future.exception()
            if exc and not isinstance(exc, MCPShutdownError):
                self._error = str(exc)
                log.error("MCP initialization error: %s", self._error)

    async def _connect_all(self) -> None:
        """Connect to every configured server (runs on the background loop)."""
        # A reload can add, replace or remove servers while the pass waits on one, so it walks a
        # copy of the names and connects each server still configured when it gets there.
        for name in list(self._server_configs):
            if name not in self._server_configs:
                continue
            try:
                await self._connect_one(name)
            except asyncio.CancelledError:
                raise  # propagate so the background task can be cleanly stopped
            except (Exception, BaseExceptionGroup) as exc:
                # ``BaseExceptionGroup`` explicitly: anyio task groups wrap a
                # transport failure that includes a stray CancelledError (an
                # accept-then-RST server, a cancel-scope collapse) into a
                # BaseException-derived group that ``except Exception`` MISSES.
                # Before this arm, one such server at startup killed
                # ``_connect_all`` before the health/sweep loops below were
                # ever created — silently disabling all autonomous recovery.
                # ``_connect_one`` already recorded it, under the connect lock.
                # The warning carries the recorded words (worded again from the
                # same carrier, with no await since), not the exception chain
                # (the redaction policy of ``_record_refresh_failure``). A
                # failure the classifier does not recognize is likelier a bug
                # here than at the server: its traceback goes to debug.
                failure = self._connect_failure(name, exc)
                log.warning(
                    "Failed to connect MCP server '%s': %s",
                    name,
                    _sanitize_error_text(failure.message),
                )
                if not failure.recognized:
                    log.debug("MCP server '%s' connect failure", name, exc_info=True)

        # Start the background token-freshness sweep (once, on the mcp-loop).
        # Keeps every consented oauth_user grant hot for unattended work and
        # surfaces dead grants proactively. Started here rather than lazily (like
        # the eviction task) because a grant needs keeping-hot even in a
        # deployment that has not yet created a pool entry; the tick self-gates
        # to a no-op when no oauth_user server is configured. Skipped entirely
        # when disabled via config (cadence <= 0), and once shutdown has begun.
        if (
            self._user_token_sweep_s > 0
            and self._user_token_sweep_task is None
            and self._accepting_work
        ):
            self._user_token_sweep_task = asyncio.create_task(self._user_token_sweep_loop())

        # Start the static-server health loop (once, on the mcp-loop). Self-heals
        # static connections that the SDK's bounded reconnect / other transports
        # abandon — the autonomous trigger Turnstone otherwise lacks (all other
        # reconnect paths are dispatch- or operator-driven). Skipped when disabled
        # via config (cadence <= 0), and once shutdown has begun.
        if (
            self._static_health_check_s > 0
            and self._static_health_task is None
            and self._accepting_work
        ):
            self._static_health_task = asyncio.create_task(self._static_health_loop())

    _CONNECT_TIMEOUT = 30  # seconds — prevents hung connections on broken remotes
    _TCP_PROBE_TIMEOUT = 5  # seconds — fast TCP pre-flight for HTTP transports

    # Circuit breaker constants
    _CB_FAILURE_THRESHOLD = 3
    _CB_BASE_COOLDOWN = 30.0  # seconds
    _CB_MAX_COOLDOWN = 300.0  # 5 minutes

    # Static-server reconnect backoff (health loop). Capped exponential + full
    # jitter, retry FOREVER (no attempt limit): a server that returns after a
    # long outage reconnects within ~a minute, and a permanently-misconfigured
    # one costs at most one attempt per ``_STATIC_RECONNECT_MAX_S``. The cap is
    # deliberately tighter than ``_CB_MAX_COOLDOWN`` (which gates dispatch
    # fail-fast, a different clock) so recovery is prompt.
    _STATIC_RECONNECT_BASE_S = 1.0
    _STATIC_RECONNECT_MAX_S = 60.0
    # Health-loop retry for a static server whose catalog fails the SDK's validation
    # (:class:`InvalidCatalogError`). A malformed entry stays until someone fixes the server, so
    # retrying it at the reconnect cadence only repeats a full connect; an operator reconnect
    # still retries at once.
    _INVALID_CATALOG_RETRY_S = 300.0
    # Health-loop retry for a static server whose header ``secret://`` reference the store
    # refuses outright (not found, permission denied): the refusal stays until the store or
    # the server's configuration changes, and each attempt costs the store a login. An
    # operator reconnect still retries at once.
    _REFUSED_SECRET_RETRY_S = 300.0
    # Liveness-ping timeout. Deliberately generous (a slow-but-working server
    # must not churn): a ping that times out is treated as "slow, not dead" —
    # rescheduled, NOT evicted (only a ``_is_dead_transport`` failure evicts).
    # Well beyond the 120s dispatch call is unnecessary; a ping is a lightweight
    # round-trip, but heavy servers / congested links can still take seconds.
    _STATIC_HEALTH_PING_TIMEOUT_S = 30.0
    # Outer bound on a single autonomous reconnect ATTEMPT. The transport
    # owner bounds only the connect phases (``_CONNECT_TIMEOUT`` each); the
    # post-handshake ``list_tools``/``list_resources``/``list_prompts`` run in
    # the calling task and are unbounded, so a server that handshakes then
    # stalls discovery would wedge the loop AND hold the per-name lock
    # forever. Bound from the caller side with headroom for a worst-case
    # handshake plus fast discovery — safe to cancel now: the transport cms
    # live in the owner task, which is closed via the one-cancel protocol.
    _STATIC_RECONNECT_ATTEMPT_TIMEOUT_S = float(_CONNECT_TIMEOUT + 15)

    # Caller-side wait for a reconnect routed through ``_ensure_static_connected``
    # (a dispatch's ``_cb_auto_reconnect``, operator ``reconnect_sync`` /
    # ``remove_server_sync``). MUST exceed ``_STATIC_RECONNECT_ATTEMPT_TIMEOUT_S``
    # so the primitive's inner bound always fires FIRST — surfacing a clean
    # ``TimeoutError`` the primitive converts, cleans up, and records on the
    # breaker — instead of the caller cancelling mid-attempt and leaving a
    # half-discovered session installed with no breaker record, or an operator
    # teardown silently timing out behind a slow reconnect that holds the lock.
    _STATIC_RECONNECT_CALLER_TIMEOUT_S = _STATIC_RECONNECT_ATTEMPT_TIMEOUT_S + 10.0

    # Transport-owner close protocol (see ``_teardown_static_session``).
    # Grace for the GRACEFUL phase: the parked owner is asked to close via its
    # event and unwinds the transport cms in-task; the SDK's streamable-http
    # ``__aexit__`` may issue a session-termination DELETE, so allow it a few
    # seconds before escalating.
    _OWNER_CLOSE_GRACE_S = 5.0
    # Grace for the ESCALATED phase: after the single ``cancel()``. If the
    # unwind is STILL running when this expires, the owner is left to finish
    # on its own — it is self-contained and completing solo is harmless; a
    # SECOND cancel is what must never happen (it abandons anyio scope exits
    # mid-flight, minting the exact zombie this design removes).
    _OWNER_CANCEL_GRACE_S = 5.0
    # Deadline for shutdown's one loop phase, which cancels the client's work and closes every
    # transport owner. The slowest unwind of cancelled work (a child reap, then a teardown's
    # graceful and escalated waits) takes 15s, and an owner that work leaves running still gets its
    # one cancel and a full escalated wait after it. With the waits below, MCP shutdown stays inside
    # a 30s stop budget (systemd's TimeoutStopSec, the Kubernetes default).
    _SHUTDOWN_DEADLINE_S = 20.0
    # How long shutdown waits for submissions already admitted to finish enqueueing. None of them
    # blocks, so this bounds only a count an interrupt left behind mid-submission.
    _ADMISSION_WAIT_S = 1.0
    # How much longer than the deadline shutdown's thread waits for that phase, and how long it then
    # waits for the loop thread to stop.
    _SHUTDOWN_RESULT_MARGIN_S = 2.0
    _LOOP_JOIN_TIMEOUT_S = 5.0
    # Rate limit for the orphaned-scope disarm sweep (``gc.get_objects`` walk;
    # cheap enough on failure paths, too heavy to run on every suppressed
    # close in a storm).
    _SCOPE_DISARM_MIN_INTERVAL_S = 30.0

    # Notification debounce
    _NOTIFICATION_DEBOUNCE = 5.0  # seconds between refreshes per server

    # Pool eviction loop tick interval (per-iteration sleep, seconds).
    _POOL_EVICTION_TICK_S = 30.0

    # Floor for the config-driven token-freshness sweep cadence. A positive
    # ``user_token_sweep_seconds`` below this is clamped up so a misconfigured
    # tiny value can't busy-loop the sweep; <= 0 disables it (handled at start).
    _MIN_USER_TOKEN_SWEEP_S = 30.0

    # Short grace before the FIRST sweep after connect, so a restart surfaces a
    # grant that died during downtime quickly (rather than after a full cadence)
    # without hammering a cold cluster the instant every node boots.
    _USER_TOKEN_SWEEP_STARTUP_GRACE_S = 5.0

    # Best-effort lock acquire timeout for the eviction pass; eviction must
    # never block on a contested per-key lock so the next tick retries.
    _POOL_EVICTION_LOCK_ACQUIRE_TIMEOUT_S = 0.05

    # -- circuit breaker (per-server) -----------------------------------------

    @staticmethod
    def _capped_exponential(base: float, cap: float, attempt: int) -> float:
        """``min(cap, base * 2**attempt)`` with the exponent clamped.

        The ONE capped-exponential formula — shared by the circuit-breaker
        cooldown (:meth:`_cb_record_failure`) and the health loop's reconnect
        ceiling (:meth:`_static_reconnect_delay`) — so cap/exponent policy
        can't drift between the two. ``attempt`` is unbounded on the health
        path (retry forever); the clamp keeps ``2**n`` from exploding into a
        bignum before ``min`` discards it. Jitter policy stays with the
        callers (full jitter on the health path, name-seeded 10% on the
        breaker).
        """
        ceiling: float = min(cap, base * (2 ** min(attempt, 32)))
        return ceiling

    def _cb_check(self, name: str) -> tuple[bool, bool]:
        """Check circuit breaker state for *name*.

        Returns ``(is_open, cooldown_expired)``.  When the circuit is closed
        both values are False.  When open, *cooldown_expired* indicates
        whether a probe attempt is allowed.
        """
        deadline = self._circuit_open_until.get(name)
        if deadline is None:
            return False, False
        now = time.monotonic()
        if now >= deadline:
            return True, True  # half-open: allow one probe
        return True, False  # still in cooldown

    def _cb_record_failure(self, name: str) -> None:
        """Record a failure against *name*, potentially opening the circuit."""
        count = self._consecutive_failures.get(name, 0) + 1
        self._consecutive_failures[name] = count
        # Guard: don't extend an already-open deadline.  Additional failures
        # while open still accumulate in _consecutive_failures, so the circuit
        # re-opens immediately after the next half-open probe fails (count is
        # already >= threshold).
        if count >= self._CB_FAILURE_THRESHOLD and name not in self._circuit_open_until:
            trips = self._circuit_trip_count.get(name, 0)
            cooldown = self._capped_exponential(
                self._CB_BASE_COOLDOWN, self._CB_MAX_COOLDOWN, trips
            )
            # Per-server jitter seeded from server name (varies across process
            # restarts via PYTHONHASHSEED, which is desirable — each cluster
            # node gets different jitter to avoid thundering herd).
            jitter = random.Random(hash(name)).random() * cooldown * 0.1
            self._circuit_open_until[name] = time.monotonic() + cooldown + jitter
            self._circuit_trip_count[name] = trips + 1
            log.warning(
                "MCP circuit open for '%s': %d consecutive failures, cooldown %.0fs",
                name,
                count,
                cooldown + jitter,
            )

    def _cb_record_success(self, name: str) -> None:
        """Record a successful operation for *name*, decaying circuit state.

        Decays trip count by 1 rather than resetting to 0, so a chronically
        flapping server escalates its backoff over time instead of always
        restarting at the minimum cooldown.
        """
        self._consecutive_failures.pop(name, None)
        self._circuit_open_until.pop(name, None)
        trips = self._circuit_trip_count.get(name, 0)
        if trips > 1:
            self._circuit_trip_count[name] = trips - 1
        else:
            self._circuit_trip_count.pop(name, None)

    def _cb_clear(self, name: str) -> None:
        """Remove all circuit breaker state for *name*."""
        self._consecutive_failures.pop(name, None)
        self._circuit_open_until.pop(name, None)
        self._circuit_trip_count.pop(name, None)

    # -- safe transport helpers ------------------------------------------------

    async def _pre_close_streams(self, key: str | tuple[str, str]) -> None:
        """Close MCP transport streams before the owner unwinds its transport.

        Pre-closing unblocks anyio transport tasks stuck on zero-buffer
        ``send()`` calls, preventing the CPU busy-loop from SDK #2147.

        Accepts either a static server name (``str``) or a pool key
        (``(user_id, server_name)`` tuple). The two paths share this
        helper but address different state maps.
        """
        if isinstance(key, tuple):
            entry = self._user_pool_entries.get(key)
            if entry is None or entry.streams is None:
                return
            streams = entry.streams
            entry.streams = None  # take-and-clear pattern
            for s in streams:
                with contextlib.suppress(Exception):
                    await s.aclose()
            return
        state = self._static_servers.get(key)
        if state is None or state.streams is None:
            return
        streams = state.streams
        state.streams = None  # take-and-clear pattern
        for s in streams:
            with contextlib.suppress(Exception):
                await s.aclose()

    async def _tcp_probe(self, key: str | tuple[str, str], url: str) -> None:
        """Fast TCP connect check before entering the MCP transport context.

        Fails fast when the server is unreachable, avoiding the anyio
        cancel-scope orphan bug that causes 100% CPU spin.

        Accepts either a static server name or a pool key; only the error
        message differs (the probe itself is keyless).
        """
        label = f"{key[1]}@{key[0]}" if isinstance(key, tuple) else key
        await _tcp_preflight(label, url, self._TCP_PROBE_TIMEOUT)

    def _maybe_disarm_orphaned_scopes(self, context: str) -> int:
        """Disarm anyio cancel scopes that can never drain (rate-limited backstop).

        anyio's ``CancelScope._deliver_cancellation`` reschedules itself via
        ``call_soon`` for as long as ANY task remains registered in the scope —
        including tasks that are already ``done()``, on which ``task.cancel()``
        is a silent no-op. A cancelled scope whose registered tasks have all
        finished (host task abandoned mid-exit, or a transport task group whose
        child died after the connecting task returned) therefore spins the
        event loop at 100% CPU forever (verified against anyio 4.14.1; no
        upstream fix as of that release). The owner-task architecture prevents
        Turnstone's static and pool paths from ever creating that state; this
        sweep is the belt-and-suspenders for anything else (SDK internals, a
        not-yet-migrated path, future regressions).

        Only scopes where EVERY registered task is done are touched — by then
        no task can ever exit the scope, so cancelling the armed handle and
        clearing the task set cannot suppress a real cancellation delivery.
        (Coverage note: the unit tests pin the all-done gate and the field
        manipulation with a synthetic handle; a REAL self-rescheduling
        ``_deliver_cancellation`` storm is prevented structurally by the owner
        architecture, so no test drives one through this sweep.)

        MUST run on the mcp-loop, and only touches scopes HOSTED on it: the
        ``gc.get_objects()`` walk is process-global, and in ``turnstone-server``
        this process also runs FastAPI/httpx2 anyio scopes on the MAIN loop —
        cancelling another loop's ``call_soon`` handle or clearing a set that
        loop may be iterating is a cross-thread reach with no thread-safety
        contract. Foreign-loop orphans are that loop's problem to fix. The
        guard below ENFORCES the mcp-loop requirement rather than trusting
        callers (a suppressed close can fire before ``start()`` or after
        ``shutdown()``, when there is no mcp-loop to be on), and a skipped
        call does not advance the rate-limit clock — a legitimate on-loop
        sweep may be needed immediately after.
        Returns the number of scopes disarmed. Rate-limited because the walk
        is O(heap).
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            return 0
        if self._loop is None or running is not self._loop:
            return 0
        now = time.monotonic()
        if now - self._last_scope_disarm < self._SCOPE_DISARM_MIN_INTERVAL_S:
            return 0
        self._last_scope_disarm = now
        try:
            from anyio._backends._asyncio import CancelScope as _AnyioCancelScope
        except ImportError:  # pragma: no cover - anyio is a hard dependency
            return 0
        disarmed = 0
        for obj in gc.get_objects():
            if not isinstance(obj, _AnyioCancelScope):
                continue
            handle = getattr(obj, "_cancel_handle", None)
            tasks = getattr(obj, "_tasks", None)
            if handle is None or tasks is None:
                continue
            try:
                host = getattr(obj, "_host_task", None)
                if host is None or host.get_loop() is not self._loop:
                    continue
                if any(not t.done() for t in tasks):
                    continue
                handle.cancel()
                obj._cancel_handle = None
                tasks.clear()
                disarmed += 1
            except Exception:  # never let the backstop become its own failure
                log.debug("Failed to disarm a cancel scope", exc_info=True)
        if disarmed:
            log.warning(
                "MCP: disarmed %d orphaned anyio cancel scope(s) after %s "
                "(each was re-delivering cancellation every loop iteration)",
                disarmed,
                context,
            )
        return disarmed

    def _clear_static_push_state(self, name: str, *, markers: bool) -> None:
        """Clear per-server push-refresh bookkeeping — the ONE keyspace walk.

        Covers the per-(server, kind) debounce stamps, the health-tick
        refresh-retry flag, and (``markers=True``) the coalesce markers.
        ``markers=False`` for session drops: a parked runner still owns
        its marker and releases it itself (at-acquire or via its gated
        ``finally``), and clobbering it would let the handler mint a
        duplicate runner. ``markers=True`` for REMOVAL: retired-lock
        runners bail at the identity check WITHOUT touching the set, so
        a stale marker left behind would coalesce away a re-added
        server's first push with no runner covering it.
        """
        self._static_refresh_retry.discard(name)
        if markers:
            # REMOVAL (markers=True): the server is gone, so its refresh
            # OUTCOME must go too — a stale ``_last_refresh`` row would make
            # ``last_refresh_outcome`` report the departed server's last
            # result (and a re-add before its first refresh would read it).
            # NOT on a session drop (markers=False): the outcome legitimately
            # persists across a reconnect.
            self._last_refresh.pop(name, None)
        for kind in _LIST_CHANGED_KINDS.values():
            self._last_notification_refresh.pop((name, kind), None)
            if markers:
                self._static_refresh_pending.discard((name, kind))

    def _drop_static_session_and_stamp(self, name: str, state: StaticServerState) -> None:
        """Null the session AND its push bookkeeping (stamps + retry flag).

        The static twin of :meth:`_drop_session_and_stamp` (pool). The
        stamp must not outlive the transport: the keep-stamp-on-failure
        design leans on every teardown popping it, so a reconnected
        transport's first ``list_changed`` refreshes immediately instead
        of being debounced against a pre-collapse stamp — and the
        reconnect's full rediscovery supersedes any pending refresh
        retry. An eviction site that nulled the session directly would
        silently re-open that stale-stamp hole. Safe when the session is
        already gone: all parts are idempotent.
        """
        _clear_catalog_ttls(state.session)
        state.session = None
        self._clear_static_push_state(name, markers=False)
        self._purge_response_cache(name, user_id=None)

    async def _teardown_static_session(self, name: str) -> None:
        """Tear down a static server's session/transport (the ONE canonical order).

        Shared by :meth:`_connect_one_locked`'s stale-guard and
        :meth:`remove_server_sync` so a future ordering fix lands in one place;
        shutdown runs the same protocol for every owner at once in
        :meth:`_close_owners`, which must change with it. MUST run under the
        per-name connect lock. Callers decide WHEN teardown is safe —
        live-session reuse and the ``in_flight`` interlock are enforced by
        :meth:`_ensure_static_connected`, not here. No-op when the server has
        no state.

        Close protocol (the anyio host-task invariant): the transport +
        ``ClientSession`` cms were entered by the server's OWNER task and can
        only be exited by it — an exit stack ``aclose()`` from any other task
        raises anyio's cross-task scope-exit error, and a scope whose host
        task has finished can never drain, which arms anyio's
        ``_deliver_cancellation`` retry into a permanent ``call_soon`` storm
        (the SDK #2147 100%-CPU spin this design removes). So:

        1. null the session (concurrent dispatch reads see "disconnected");
        2. pre-close the transport streams (unblocks anyio transport tasks
           stuck on zero-buffer ``send()`` and lets the SDK's readers/writers
           exit promptly);
        3. ask the owner to close (``close_requested.set()``) and give its
           in-task unwind ``_OWNER_CLOSE_GRACE_S``;
        4. escalate to ONE ``cancel()`` and wait ``_OWNER_CANCEL_GRACE_S``;
        5. if it is STILL unwinding, leave it to finish solo (it is
           self-contained; a SECOND cancel would abandon a scope exit
           mid-flight and mint the exact zombie this protocol exists to
           prevent) and run the orphaned-scope disarm sweep as a backstop.
        """
        state = self._static_servers.get(name)
        if state is None:
            return
        self._drop_static_session_and_stamp(name, state)
        owner = state.owner_task
        close_requested = state.close_requested
        state.owner_task = None
        state.close_requested = None
        state.relisten_requested = None
        # Signal BEFORE the first await: if this coroutine is itself cancelled
        # mid-teardown, the owner must already have its marching orders — a
        # parked owner that never learns of the close would hold the transport
        # open forever.
        if close_requested is not None:
            close_requested.set()
        await self._pre_close_streams(name)
        if owner is None or owner.done():
            return
        _done, pending = await asyncio.wait({owner}, timeout=self._OWNER_CLOSE_GRACE_S)
        if pending:
            owner.cancel()
            _done, pending = await asyncio.wait({owner}, timeout=self._OWNER_CANCEL_GRACE_S)
        if pending:
            log.warning(
                "MCP transport owner for '%s' still unwinding after close+cancel; "
                "leaving it to finish on its own",
                name,
            )
            self._maybe_disarm_orphaned_scopes(f"slow owner unwind for '{name}'")

    def _static_connect_lock_for(self, name: str) -> asyncio.Lock:
        """Return the per-server connect lock for ``name`` (lazily created).

        MUST be called on the mcp-loop — the asyncio.Lock allocation invariant.
        """
        lock = self._static_connect_locks.get(name)
        if lock is None:
            lock = asyncio.Lock()
            self._static_connect_locks[name] = lock
        return lock

    def _static_config_if_current(self, name: str, lock: asyncio.Lock) -> dict[str, Any] | None:
        """Return *name*'s config if *lock* is still its connect lock, else ``None``.

        For a driver that has just acquired *lock*. A removal that ran while it queued popped
        the config and retired the lock, and connecting from what the driver read before would
        bring the removed server back; after a re-add the server has a new lock, so a waiter on
        the old one must not connect alongside the re-add's own connect. Otherwise the freshest
        config wins.
        """
        cfg = self._server_configs.get(name)
        if cfg is None or self._static_connect_locks.get(name) is not lock:
            return None
        return cfg

    async def _with_resolved_headers(self, name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        """Return *cfg*, or a copy whose ``secret://`` header values are resolved.

        The store round trip runs off the loop. A reference that cannot be
        resolved fails this connect like any other connect error; the message
        names the reference and a category, never a value.
        """
        from turnstone.core.secret_refs import SecretError, has_reference, resolve_mapping

        headers = cfg.get("headers")
        if not isinstance(headers, dict) or not has_reference(headers):
            return cfg
        try:
            resolved = await asyncio.to_thread(resolve_mapping, headers)
        except SecretError as exc:
            raise MCPSecretReferenceError(
                f"MCP server '{name}': {exc}", retryable=exc.retryable
            ) from exc
        return {**cfg, "headers": resolved}

    async def _connect_one(self, name: str) -> None:
        """Connect to a single MCP server, serialized per server.

        Wraps :meth:`_connect_one_locked` in the per-name connect lock so a
        health-loop reconnect, a dispatch ``_cb_auto_reconnect``, and an operator
        refresh can never interleave teardown/rebuild on the shared
        ``StaticServerState`` (which would corrupt the entry or leak a stack).
        No caller holds the lock before calling in, and the body never re-enters
        ``_connect_one`` for the same name, so there is no reentrancy risk.

        A failure is recorded before the lock is released, so a removal queued
        on the lock clears the record instead of being undone by it. The config
        is read under the lock, so a server removed while this queued is
        skipped, and so is one that another driver connected meanwhile.
        """
        if "__" in name:
            log.error("MCP server name '%s' contains '__' (reserved delimiter), skipping", name)
            return
        lock = self._static_connect_lock_for(name)
        async with lock:
            cfg = self._static_config_if_current(name, lock)
            if cfg is None:
                return
            # A reload's add or a dispatch's reconnect got here first; rebuilding would tear
            # down the session it just published.
            state = self._static_servers.get(name)
            if state is not None and state.session is not None:
                return
            try:
                await self._connect_one_locked(name, cfg)
            except (Exception, BaseExceptionGroup) as exc:
                self._record_connect_failure(name, exc, breaker=True)
                raise

    async def _ensure_static_connected(
        self, name: str, cfg: dict[str, Any], *, defer_if_busy: bool = True
    ) -> Any:
        """Idempotently (re)connect static server *name* — the ONE lazy path.

        Every lazy/autonomous reconnect driver — the health loop
        (:meth:`_static_reconnect_one`), a dispatch's :meth:`_cb_auto_reconnect`,
        and :meth:`_refresh_all`'s reconnect branch — routes through here so the
        per-name lock / session-reuse / ``in_flight`` / config-recheck / breaker
        decisions live in exactly one place. The operator's
        :meth:`reconnect_sync` deliberately does NOT: that is a FORCE rebuild
        which tears down even a live session by design. The startup pass
        (:meth:`_connect_one`) makes decisions (1) and (2) below the same way,
        through :meth:`_static_config_if_current` and its own reuse-if-live
        check, but has never applied (3) or (4); a change to those two
        decisions must reach it as well.

        MUST run on the mcp-loop. All decisions are made UNDER the per-name
        connect lock (concurrent callers QUEUE, then land in the reuse branch):

        1. **Config re-check** — a concurrent :meth:`remove_server_sync` pops
           the config (and retires the lock object) before tearing down;
           rebuilding from the caller's pre-lock ``cfg`` snapshot would
           resurrect the removed server. The freshest config wins — *cfg* is
           the caller's eligibility proof, superseded here.
        2. **Reuse-if-live** — another driver already (re)connected while we
           queued; a live session is NEVER torn down and rebuilt here.
        3. **``in_flight`` guard** — ``session is None`` with ``in_flight > 0``
           means a sibling call is still running on the old (evicted-but-open)
           stack; :meth:`_connect_one_locked`'s stale-guard teardown would
           abort it mid-flight. Defer — the next driver pass reconnects once
           it drains (mirrors the pool path's ``_close_pool_entry_if_idle``).
        4. **Bounded connect** — :meth:`_connect_one_locked` under
           ``_STATIC_RECONNECT_ATTEMPT_TIMEOUT_S`` from the caller side (the
           owner task's internal bounds cover only the connect phases, not
           discovery). Cancelling the caller here is SAFE: the transport cms
           live in the owner task, which is closed via the one-cancel
           protocol and unwinds in-task — a caller-side cancel can no longer
           abandon an anyio scope mid-exit (the old 100%-CPU zombie).

        The circuit breaker is OWNED here for connect outcomes — callers must
        not record the connect again. Success clears only the OPEN-CIRCUIT
        DEADLINE (dispatch flows again) and deliberately NOT
        ``_consecutive_failures``: a connect-ok / calls-fail server must still
        escalate to a trip; a real dispatch success is what resets the count
        (:meth:`_cb_record_success`). Failure records the error in the
        server's status and one breaker failure, except for an
        :class:`InvalidCatalogError`, and re-raises.

        Returns the session on success or reuse; ``None`` on a deliberate skip
        (server removed, or busy with an in-flight call); raises on a real
        connect failure. A genuine task cancellation propagates untouched — no
        breaker record, since a cancelled attempt proves nothing about the
        server.
        """
        if "__" in name:
            # Mirrors _connect_one's reserved-delimiter guard: such a name can
            # never connect; treat as a deliberate skip.
            log.error("MCP server name '%s' contains '__' (reserved delimiter), skipping", name)
            return None
        lock = self._static_connect_lock_for(name)
        async with lock:
            # (1) Config re-check (``_static_config_if_current``). The lock-identity
            # check closes the remove -> re-add race: remove_server_sync retires the
            # lock object after teardown, so a waiter still holding the OLD lock must
            # not connect concurrently with a NEW-lock holder after a re-add.
            fresh_cfg = self._static_config_if_current(name, lock)
            if fresh_cfg is None:
                return None
            cfg = fresh_cfg
            state = self._static_servers.get(name)
            # (2) Reuse-if-live.
            if state is not None and state.session is not None:
                return state.session
            # (3) in_flight guard — AUTONOMOUS callers only (``defer_if_busy``).
            # A sibling call is still draining on the old (evicted-but-open)
            # stack; a rebuild's stale-guard teardown would abort it. The health
            # loop and ``_refresh_all`` defer (they retry on their own schedule);
            # a DISPATCH is a deliberate user action that NEEDS the session now,
            # so it does not defer — it reconnects (the pre-unification behavior),
            # accepting it may tear a sibling down rather than hard-fail a
            # reachable server.
            if defer_if_busy and state is not None and state.in_flight > 0:
                return None
            # (4) Bounded connect; the breaker is owned here. The inner bound is
            # STRICTLY below every caller's wait (``_STATIC_RECONNECT_CALLER_
            # TIMEOUT_S``), so it fires first and asyncio.timeout converts the
            # cancel to TimeoutError inside the lock — the caller never cancels a
            # live attempt out from under us.
            try:
                async with asyncio.timeout(self._STATIC_RECONNECT_ATTEMPT_TIMEOUT_S):
                    await self._connect_one_locked(name, cfg)
            except GeneratorExit:
                # Garbage collection is closing a reconnect that a stopped loop abandoned (see
                # _connect_one_locked). Like a cancel, that says nothing about the server, and
                # with the loop gone no teardown can be awaited: let the close unwind.
                raise
            except BaseException as exc:
                # ANY non-success exit — an ``except Exception`` connect error,
                # the converted inner TimeoutError, or a bare CancelledError (a
                # caller's sync boundary giving up early, or a genuine shutdown)
                # — must not leave a half-discovered session installed. We hold
                # the lock, so no concurrent driver installed a fresh session.
                #
                # A CancelledError proves nothing about the server (the caller
                # may have given up before the connect completed) — skip the
                # breaker record so a spurious cancel doesn't inflate the
                # failure count for a healthy server. The caller provides its
                # own accounting (or doesn't — shutdown state is discarded).
                if not isinstance(exc, asyncio.CancelledError):
                    self._record_connect_failure(name, exc, breaker=True)
                await self._teardown_static_session(name)
                raise
            state = self._static_servers.get(name)
            if state is None or state.session is None:
                # e.g. a stdio config with no command "connects" without a
                # session — a real failure for a reconnect driver.
                no_session = RuntimeError(f"MCP server '{name}' reconnect produced no session")
                self._record_connect_failure(name, no_session, breaker=True)
                raise no_session
            # Finding-13 semantics: clear only the open-circuit deadline.
            self._circuit_open_until.pop(name, None)
            return state.session

    def _admit_list_changed(
        self,
        msg: Any,
        key: Any,
        *,
        stamps: dict[Any, float],
        pending: set[Any],
        refreshers: dict[str, Callable[[Any], Awaitable[Any]]],
        runner: Callable[[Any, str, Callable[[Any], Awaitable[Any]]], Coroutine[Any, Any, None]],
        origin: str,
        label_prefix: str,
        label_target: str,
        on_debounce_drop: Callable[[], None] | None = None,
    ) -> None:
        """Admission half of the ``*/list_changed`` protocol — ONE copy.

        Shared by the static and pool notification handlers (issue #842 —
        the twin copies had already needed the same two corrections
        applied twice). Every parameter is a plain value or bound method
        from the calling path: *key* is opaque (``name`` for static,
        ``(user_id, server)`` for pool), *stamps*/*pending* are the
        path's debounce and coalesce structures, *runner* is the path's
        :meth:`_run_list_changed_refresh` binding, and *origin* /
        *label_prefix* / *label_target* only feed log lines and the
        spawn label.

        The flow: kind lookup → per-(key, kind) debounce → coalesce
        check → stamp + marker + SPAWN. Debounce is kind-scoped because
        refreshes are kind-scoped — a key-scoped stamp would drop a
        different-kind notification landing inside the window (a tools
        push swallowing the prompts push 100ms behind it) with no parked
        runner to observe it. The coalesce check bounds the
        serialization lock's waiter queue at one parked runner per
        key+kind: a queued runner has not issued its list call yet, so
        it will observe this change when it runs, and skipping keeps a
        notifying-but-slow server from accreting waiters that starve the
        lock's other users (reconnect drivers, dispatches, eviction).

        *on_debounce_drop* recovers the ONE change the debounce genuinely
        loses: a same-kind push landing in the window AFTER the previous
        runner already completed (its marker cleared at lock-acquire, its
        list finished) has no queued runner to observe it and, since MCP
        servers announce a change once, would leave the catalog stale
        indefinitely. Static passes an arm of the health-tick retry
        (idempotent — a set — so a chatty server yields at most one retry
        per tick, honouring the debounce's throttle while guaranteeing
        eventual convergence). Pool passes ``None``: it has no health
        tick, and its residual (a same-kind change debounced away
        converges only on the entry's next reconnect or a later
        cross-kind push) is the pre-existing #840 behaviour, unchanged
        here.

        The refresh is SPAWNED, never awaited: the SDK awaits message
        handlers inline in its receive loop, so an in-handler request on
        the same session can never receive its response — only the
        parked receive loop could route it (#839).
        """
        if not isinstance(msg, mcp_types.ServerNotification):
            return
        kind = _LIST_CHANGED_KINDS.get(type(msg))
        if kind is None:
            return
        marker = (key, kind)
        now = time.monotonic()
        last = stamps.get(marker)
        # ``None`` sentinel, not a ``0.0`` default: the FIRST notification
        # for a (key, kind) must never be debounced. ``time.monotonic()``
        # counts from boot, so on a node whose process started < DEBOUNCE
        # seconds after boot, ``now - 0.0 < DEBOUNCE`` would debounce the
        # very first push — dropped with no recovery on the pool path
        # (``on_debounce_drop=None``). An absent stamp = never refreshed =
        # always admit.
        if last is not None and now - last < self._NOTIFICATION_DEBOUNCE:
            log.debug(
                "Debouncing %s notification from %s (%.1fs since last refresh)",
                kind,
                origin,
                now - last,
            )
            # A push queued behind a still-running runner (marker present)
            # is already covered — that runner spawns a successor. Only a
            # push with NO runner in flight is genuinely lost to the
            # window; hand it to the recovery hook.
            if on_debounce_drop is not None and marker not in pending:
                on_debounce_drop()
            return
        if marker in pending:
            log.debug("Coalescing %s notification from %s (refresh queued)", kind, origin)
            return
        try:
            log.info("Received %s/list_changed from %s", kind, origin)
            stamps[marker] = now
            pending.add(marker)
            self._spawn_background(
                runner(key, kind, refreshers[kind]),
                f"{label_prefix} {kind} refresh for '{label_target}'",
            )
        except Exception as exc:
            # Scheduling raised — release BOTH the coalesce marker and the debounce stamp we just
            # wrote, or a same-kind push landing inside the window afterward is debounced against a
            # stamp for a refresh that never spawned (the pool path has no on_debounce_drop
            # recovery). Structured fields only — ``exc_info=True`` would serialize the chained
            # ``httpx2.Request`` whose headers carry the bearer (configured for auth_type=static,
            # minted for pool).
            pending.discard(marker)
            stamps.pop(marker, None)
            log.warning(
                "list_changed refresh scheduling failed for %s exc=%s",
                origin,
                type(exc).__name__,
            )

    async def _run_list_changed_refresh(
        self,
        key: Any,
        kind: str,
        refresh: Callable[[Any], Awaitable[Any]],
        *,
        pending: set[Any],
        lock: asyncio.Lock | None,
        still_current: Callable[[], bool],
        live_session: Callable[[], bool],
        marker_owned_when_stale: bool,
        record: Callable[[BaseException | None], None],
    ) -> None:
        """Runner half of the ``*/list_changed`` protocol — ONE copy.

        Body of a spawned refresh, never on the receive loop. Shared by
        the static and pool bindings (:meth:`_run_static_notification_refresh`
        / :meth:`_run_notification_refresh`), which supply plain values
        and small closures: the path's *pending* set, the resolved
        serialization *lock* (``None`` when the target was removed
        between spawn and run — resolved WITHOUT get-or-create so a dead
        target stays dead), a *still_current* generation check (lock
        identity for static, entry identity for pool), a *live_session*
        gate, and a *record* outcome hook.

        Serializes on *lock* before refreshing: an unserialized refresh
        races two writers — an in-flight connect, whose final wiring
        block would overwrite the refresh's newer catalog with its older
        discovery snapshot, and a sibling refresh for the same key,
        where the slower list call can publish the older catalog last.
        Under the lock each refresh issues its list call only after the
        previous publisher finished, so the last publish is always the
        freshest.

        The coalesce marker (set by the handler at spawn) is cleared the
        moment the lock is ACQUIRED and the generation is confirmed,
        before the list call: a notification landing during the
        in-flight list may announce a change that list already missed,
        so it must spawn exactly one successor — which parks behind this
        lock. Together with the handler's marker check this bounds the
        waiter queue at one parked runner per key+kind. The ``finally``
        discard covers cancellation while parked and is GATED on
        non-acquisition: after the at-acquire discard (or the
        superseded-path settlement), a marker present at exit belongs to
        the SUCCESSOR spawned during our list call, and clobbering it
        would re-open the unbounded FIFO the marker exists to prevent.

        On the SUPERSEDED path (generation changed while parked — the
        notification belonged to the old transport, and the replacement
        publishes its own discovery under ITS lock/entry), marker
        ownership differs by binding — *marker_owned_when_stale*:

        * ``True`` (pool): nothing else clears pool markers, and while
          OUR marker is set the handler coalesces every new spawn — a
          marker present here is necessarily ours, and keeping it would
          coalesce this key+kind forever.
        * ``False`` (static): ``remove_server_sync`` discarded OUR
          marker with the retired lock; a marker present NOW belongs to
          the re-added generation's parked runner, and discarding it
          would let the handler mint duplicates past the
          one-parked-runner bound.

        A session evicted while we were parked returns quietly: the
        reconnect's rediscovery republishes, and every teardown path
        pops the debounce stamp, so the reconnected transport's first
        notification refreshes immediately. The debounce stamp (set at
        schedule time) deliberately SURVIVES a failed refresh: popping
        it re-armed the handler on every notification, so a fast-failing
        server spawned refresh tasks at its notification rate; recovery
        is the binding's concern (static arms the health-tick retry via
        its *record* hook).

        ``BaseExceptionGroup`` is caught alongside ``Exception``: a wedged anyio transport surfaces
        session-op failures as groups, and a group escaping this frame would reach
        ``_spawn_background``'s failure log, whose ``exc_info`` serializes the chained
        bearer-carrying ``httpx2.Request``.
        """
        marker = (key, kind)
        if lock is None:
            # Removed/replaced between spawn and run — nothing to
            # refresh; the marker is still ours to release.
            pending.discard(marker)
            return
        acquired = False
        try:
            async with lock:
                if not still_current():
                    if marker_owned_when_stale:
                        pending.discard(marker)
                    acquired = True  # marker settled — finally must not touch it
                    return
                pending.discard(marker)
                acquired = True
                if not live_session():
                    return
                await refresh(key)
                record(None)
        except (Exception, BaseExceptionGroup) as exc:
            record(exc)
        finally:
            if not acquired:
                # Cancelled (or failed) while PARKED — the marker still in
                # the set is OURS; release it or this key+kind never
                # refreshes again (see the docstring's ownership rules).
                pending.discard(marker)

    async def _handle_common_notification(
        self,
        msg: Any,
        server_name: str,
        *,
        user_id: str | None = None,
    ) -> bool:
        """Handle notifications shared identically between static and pool sessions."""
        if isinstance(msg, mcp_types.ServerNotification):
            await self._evict_cache_for_notification(server_name, msg, user_id=user_id)
        if isinstance(msg, mcp_types.ResourceUpdatedNotification):
            self._handle_resource_updated(server_name, str(msg.params.uri), user_id=user_id)
            return True
        if isinstance(msg, mcp_types.LoggingMessageNotification):
            await self._make_logging_callback(server_name, user_id=user_id)(msg.params)
            return True
        return False

    async def _run_owner_session(
        self,
        stack: AsyncExitStack,
        read: Any,
        write: Any,
        *,
        server_name: str,
        cfg: dict[str, Any] | None = None,
        message_handler: Any,
        capture: _AuthCapture | None,
        ready: asyncio.Future[Any],
        close_requested: asyncio.Event,
        relisten_requested: asyncio.Event,
        on_relisten: Callable[[], None] | None = None,
    ) -> None:
        """Run one connection's session inside its owner task: negotiate, subscribe, then park.

        The session asks a 2026-07-28 server for log messages at the level in effect when it
        connects; :meth:`set_log_level` reaches a live session's requests at its next connect.
        """
        session = await stack.enter_async_context(
            ClientSession(
                read,
                write,
                message_handler=message_handler,
                log_level=self._effective_log_level(server_name, cfg),
            )
        )
        if capture is not None:
            _session_http_captures[session] = capture
        init_sub_stack = await stack.enter_async_context(AsyncExitStack())
        async with asyncio.timeout(self._CONNECT_TIMEOUT):
            await _negotiate_session(session, capture=capture)
            relisten_requested.clear()
            sub = await _enter_subscription(
                init_sub_stack,
                session,
                resource_subscriptions=self._configured_resource_subscriptions(server_name, cfg),
                capture=capture,
            )
        if not ready.done():
            ready.set_result(session)

        async def _relisten(sub_stack: AsyncExitStack) -> Subscription | None:
            relisten_requested.clear()
            return await _enter_subscription(
                sub_stack,
                session,
                resource_subscriptions=self._configured_resource_subscriptions(server_name, cfg),
                capture=None,
            )

        await _park_transport_owner(
            close_requested,
            sub,
            sub_stack=init_sub_stack,
            relisten=_relisten,
            relisten_requested=relisten_requested,
            on_relisten=on_relisten,
        )

    def _make_static_notification_handler(self, name: str) -> Any:
        """Build the per-server notification handler for a static session.

        The handler itself NEVER awaits a request on the session: the SDK
        awaits message handlers inline in its receive loop, so an in-handler
        request on the same session can never receive its response — the
        response can only be routed by the receive loop that is parked
        awaiting this handler, and while it is parked EVERY in-flight and
        subsequent call on this shared per-node session stalls with it.
        List-change refreshes are debounced per (server, kind), coalesced
        per (server, kind), and SPAWNED as tracked tasks
        (:meth:`_run_static_notification_refresh`), mirroring the pool
        handler (:meth:`_make_pool_notification_handler`).

        Deliberate change from the pre-#839 handler: the error pill
        (``_last_error``) is no longer cleared on ANY incoming
        notification — only a COMPLETED refresh clears it, because a
        notification's arrival proves nothing about whether the previous
        refresh failure resolved. A transient push-refresh failure shows
        in the pill until the health tick's refresh RETRY completes
        (:meth:`_static_health_one` — there is NO periodic refresh pass;
        push, manual, post-reconnect, and that retry are the only
        drivers), where the old handler cleared it, dishonestly, on the
        next notification of any kind.
        """

        # Built ONCE per handler (not per message): the SDK invokes the
        # handler for every server->client message, and rebuilding the
        # 3-entry dict + closure on each — before the isinstance/debounce/
        # coalesce early-returns even run — was pure per-message garbage on
        # the receive path. Bound off ``self`` here (not a module table) so
        # instance-level overrides set before handler construction still
        # apply and mypy checks the attribute references; nothing overrides
        # a refresher AFTER the handler exists.
        refreshers: dict[str, Callable[[str], Awaitable[Any]]] = {
            "tools": self._refresh_server_tools,
            "resources": self._refresh_server_resources,
            "prompts": self._refresh_server_prompts,
        }

        def _on_debounce_drop() -> None:
            self._arm_refresh_retry(name)

        async def _on_notification(
            msg: Any,  # ServerNotification | Exception
        ) -> None:
            if await self._handle_common_notification(msg, name, user_id=None):
                return
            self._admit_list_changed(
                msg,
                name,
                stamps=self._last_notification_refresh,
                pending=self._static_refresh_pending,
                refreshers=refreshers,
                runner=self._run_static_notification_refresh,
                origin=f"'{name}'",
                label_prefix="static",
                label_target=name,
                on_debounce_drop=_on_debounce_drop,
            )

        return _on_notification

    def _on_static_relisten(self, name: str) -> None:
        """Reconcile cached resources and catalogs after a 2026-07-28 static server closes and
        re-opens its ``subscriptions/listen`` stream."""
        self._purge_response_cache(name, read_only=True)
        self._spawn_full_refresh(name, f"catalog refresh after subscription relisten for '{name}'")

    async def _run_static_notification_refresh(
        self,
        name: str,
        kind: str,
        refresh: Callable[[str], Awaitable[Any]],
    ) -> None:
        """Static binding of :meth:`_run_list_changed_refresh` — the protocol
        (serialize → at-acquire discard → generation check → session gate →
        refresh → gated ``finally``) lives there; only the bindings differ:

        * Serialization is the per-name CONNECT lock — the static path's
          one writer lock, shared with ``_connect_one_locked``'s discovery
          wiring, ``_refresh_server``, and the teardown protocol — resolved
          via ``.get()`` (never the get-or-create helper: minting would
          resurrect a lock for a removed server) and generation-checked by
          LOCK identity: ``remove_server_sync`` retires the lock object
          after teardown.
        * ``marker_owned_when_stale=False``: ``remove_server_sync`` clears
          static markers with the retired lock, so on the superseded path
          a marker present in the set belongs to the re-added generation's
          parked runner (the pool binding deliberately differs).
        * Failures route through :meth:`_record_refresh_failure` — the redacted ``type: message``
          log + error pill + health-tick retry arm; the credential at stake is the CONFIGURED bearer
          carried in the chained ``httpx2.Request`` for ``auth_type=static`` servers. Success clears
          the operator error pill.

        Bounded contention residual, accepted: this runner (and the
        lock-serialized :meth:`_refresh_server`) holds the connect lock
        for up to one list timeout (``_CONNECT_TIMEOUT``), and a
        dispatch-driven reconnect queues behind it — but a reconnect only
        runs after the session was EVICTED, and every parked runner bails
        instantly on the session gate once that happens, so the added
        wait is at most the single in-flight list call. A caller timeout
        expiring on that wait is deliberately not a breaker record (see
        :meth:`_cb_auto_reconnect`); the next dispatch retries.
        """
        lock = self._static_connect_locks.get(name)

        def _still_current() -> bool:
            return self._static_connect_locks.get(name) is lock

        def _live_session() -> bool:
            state = self._static_servers.get(name)
            return state is not None and state.session is not None

        def _record(exc: BaseException | None) -> None:
            if exc is None:
                # A single-kind push SUCCESS does NOT declare the whole
                # server healthy: ``_last_error`` / ``_last_refresh`` are
                # server-scoped, but this refreshed only ONE kind. Stamping
                # "ok" / clearing the pill here would paint a green,
                # 200-OK server whose OTHER kind's catalog is still broken
                # (a tools push failing while a prompts push succeeds). So
                # a push success leaves the server-level outcome untouched
                # — only the FULL pass (``_refresh_server`` ->
                # ``_record_refresh_success``) is the authority on "ok",
                # and a prior failure's armed health-tick retry runs that
                # pass to converge. A push FAILURE still records (a known
                # broken kind IS a broken server).
                return
            self._record_refresh_failure(
                name, exc, context=f"Static {kind} refresh after notification"
            )

        await self._run_list_changed_refresh(
            name,
            kind,
            refresh,
            pending=self._static_refresh_pending,
            lock=lock,
            still_current=_still_current,
            live_session=_live_session,
            marker_owned_when_stale=False,
            record=_record,
        )

    async def _static_transport_owner(
        self,
        name: str,
        cfg: dict[str, Any],
        ready: asyncio.Future[Any],
        close_requested: asyncio.Event,
    ) -> None:
        """Own the transport + session cm lifecycle for one static server.

        THE anyio host-task invariant, and the fix for the flaky-server
        100%-CPU regression: anyio cancel scopes (inside the SDK's
        ``streamable_http_client`` / ``stdio_client`` / ``ClientSession`` task
        groups) are bound to the task that enters them. A scope whose host
        task has finished can never be exited, and once such a scope is
        cancelled — by anyio's own ``task_done`` when a transport child dies
        with the server, or by ``ClientSession.__aexit__`` during a later
        teardown — anyio re-delivers cancellation to it in a ``call_soon``
        loop every event-loop iteration, forever (~10^5+ callbacks/s per
        scope, verified against anyio 4.14.1; no upstream fix). Entering the
        cms from short-lived connect tasks (every health tick is a new task)
        made that state routine.

        So this long-lived task IS the cm host: it enters the transport and
        ``ClientSession`` contexts, initializes (each phase bounded by a
        SAME-TASK ``asyncio.timeout``, whose cancel unwinds the async-with
        chain in-task and completes), reports readiness, then parks. It
        unwinds — again in-task — on any of:

          * a requested close (``close_requested`` set by the teardown
            protocol in :meth:`_teardown_static_session`);
          * ONE ``cancel()`` (teardown escalation, or shutdown);
          * the transport task group collapsing underneath it because the
            server died — anyio cancels the scope, finds THIS task alive and
            parked, and the delivery drains normally instead of spinning.

        The exit stack is deliberately a local: nothing outside this task can
        reach it to ``aclose()`` cross-task. Connect-phase failures are
        delivered through *ready*; post-ready death is observed by the
        done-callback (:meth:`_on_static_owner_death`), which evicts the
        session for the health loop / next dispatch to reconnect. Once the
        transport has unwound, on every path, whatever a stdio server left in
        its process group is stopped (:func:`_stop_stdio_server_group`).
        """
        state = self._ensure_static_state(name)
        server_pids: list[int] = []  # recorded by the SDK spawn hook
        state.http_capture = _AuthCapture()
        state.http_fired_event = asyncio.Event()
        relisten_requested = asyncio.Event()
        state.relisten_requested = relisten_requested
        try:
            async with AsyncExitStack() as stack:
                if _connects_over_http(cfg):
                    async with asyncio.timeout(self._CONNECT_TIMEOUT):
                        http_client = await stack.enter_async_context(
                            _make_capturing_http_client(
                                state.http_capture,
                                state.http_fired_event,
                                headers=cfg.get("headers"),
                                tls_skip_verify=_tls_skip_verify(cfg),
                            )
                        )
                        read, write = await stack.enter_async_context(
                            streamable_http_client(
                                cfg["url"],
                                http_client=http_client,
                                max_sse_event_size=MAX_SSE_EVENT_SIZE,
                            )
                        )
                else:
                    from turnstone.core.env import scrubbed_env

                    env = scrubbed_env(extra=cfg.get("env", {}))
                    params = StdioServerParameters(
                        command=cfg.get("command", ""),
                        args=cfg.get("args", []),
                        env=env,
                    )
                    # Set only while the SDK spawns, so no task started later
                    # from this context can record into it.
                    sink = _stdio_server_pids.set(server_pids)
                    try:
                        async with asyncio.timeout(self._CONNECT_TIMEOUT):
                            read, write = await stack.enter_async_context(stdio_client(params))
                    finally:
                        _stdio_server_pids.reset(sink)
                # Stash stream refs so _pre_close_streams can unblock the
                # SDK's transport tasks promptly during teardown (SDK #2147).
                state.streams = (read, write)
                await self._run_owner_session(
                    stack,
                    read,
                    write,
                    server_name=name,
                    cfg=cfg,
                    message_handler=self._make_static_notification_handler(name),
                    capture=state.http_capture,
                    ready=ready,
                    close_requested=close_requested,
                    relisten_requested=relisten_requested,
                    on_relisten=lambda: self._on_static_relisten(name),
                )
        except asyncio.CancelledError:
            if not ready.done():
                ready.set_exception(ConnectionError(f"MCP connect for '{name}' was cancelled"))
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone
            raise
        except (BaseExceptionGroup, Exception) as exc:
            if not ready.done():
                # Connect-phase failure: deliver to the waiting caller. Phase
                # timeouts arrive as TimeoutError (``asyncio.timeout`` converts
                # its own cancel in THIS task); transport task-group failures
                # may be BaseExceptionGroup — passed through, the consumers
                # handle groups explicitly.
                ready.set_exception(exc)
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone
                return
            # Post-ready death: the server dropped the transport under a live
            # session. The done-callback evicts; the health loop owns the
            # reconnect story. Quiet — a flapping server would otherwise spam.
            log.debug("MCP transport owner for '%s' terminated: %r", name, exc)
        finally:
            # BaseExceptions outside the arms above (interpreter exits, or a
            # library's BaseException-derived control-flow escape) keep
            # unwinding this task — but must still resolve the waiter, or the
            # connecting caller blocks until its outer bound (and
            # _connect_all's initial connect has none). For SystemExit /
            # KeyboardInterrupt asyncio additionally stops the loop right
            # after, making the delivery moot there — it is load-bearing for
            # every other BaseException shape, and free for the exits.
            if not ready.done():
                ready.set_exception(
                    ConnectionError(f"MCP transport owner for '{name}' exited during connect")
                )
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone
            for pgid in server_pids:
                await _stop_stdio_server_group(pgid)

    def _on_static_owner_death(self, name: str, task: asyncio.Task[None]) -> None:
        """Done-callback for a transport owner: observe UNREQUESTED death.

        A requested teardown de-registers the owner from state before closing
        it, so reaching here with ``state.owner_task is task`` means the
        transport collapsed underneath a live session (server died, stream
        dropped) — the owner unwound its scopes in-task (its job) and the
        session is now a corpse. Evict it so dispatch fails fast into
        reconnect and the health loop picks it up on its next tick, instead
        of every caller rediscovering the corpse via a dead-transport error.
        The breaker is left alone: no dispatch failure was observed, and
        connect outcomes are recorded by ``_ensure_static_connected``.
        """
        with contextlib.suppress(BaseException):
            if not task.cancelled():
                task.exception()  # mark retrieved; the owner already logged
        state = self._static_servers.get(name)
        if state is None or state.owner_task is not task:
            return
        state.owner_task = None
        state.close_requested = None
        state.relisten_requested = None
        if state.session is not None:
            self._drop_static_session_and_stamp(name, state)
            log.info("MCP server '%s' transport terminated; session evicted for reconnect", name)

    async def _connect_one_locked(self, name: str, cfg: dict[str, Any]) -> None:
        """Connect to a single MCP server and discover its tools.

        MUST run under the per-server connect lock (see :meth:`_connect_one`).

        The transport + session cms are entered by a dedicated OWNER task
        (:meth:`_static_transport_owner`); this method only WAITS for it to
        report readiness — so a caller-side cancellation (the attempt timeout
        in ``_ensure_static_connected``, shutdown, a sync boundary giving up)
        can never abandon an anyio cancel scope mid-exit. On failure the owner
        unwinds fully in its own task. This method's job is bookkeeping:
        the close protocol on the way in (stale-guard), state fields and
        catalog discovery on the way out.
        """
        # Operate on a single state object throughout: get-or-create up front
        # so the stale-entry guard and the post-handshake field assignments
        # touch the same instance (PR #296 invariant 5: identity stability).
        state = self._ensure_static_state(name)

        # Guard: close any stale owner/session so we don't leak. Transport
        # errors in the sync dispatch methods evict the session but leave the
        # owner (and its open transport) behind; the close protocol clears
        # both (and is a no-op on a brand new entry).
        await self._teardown_static_session(name)
        # The owner gives each attempt a carrier of its own. Until it does, a failure (the
        # pre-flight's) is worded with none, never with the last connection's.
        state.http_capture = None

        is_http = _connects_over_http(cfg)
        if is_http:
            # Pre-flight TCP check: fail fast before spawning an owner and
            # entering the SDK's anyio task group at all (an ECONNREFUSED
            # surfaces here as a clean ConnectionError instead of a
            # cancel-scope unwind).
            await self._tcp_probe(name, cfg["url"])
        elif not cfg.get("command", ""):
            # Default transport is stdio; without a command there is nothing
            # to spawn. Preserves the historical no-session no-raise shape
            # (``_ensure_static_connected`` converts it to a clean failure).
            log.warning("MCP server '%s' has no command configured", name)
            return

        # Header values may be secret:// references. The owner gets a copy with
        # the resolved values; ``_server_configs`` keeps the stored text, so
        # reconcile equality and the admin view never see a resolved secret.
        cfg = await self._with_resolved_headers(name, cfg)

        loop = asyncio.get_running_loop()
        ready: asyncio.Future[Any] = loop.create_future()
        close_requested = asyncio.Event()
        owner = asyncio.create_task(
            self._static_transport_owner(name, cfg, ready, close_requested),
            name=f"mcp-transport-owner:{name}",
        )
        owner.add_done_callback(lambda t: self._on_static_owner_death(name, t))
        self._track_owner(owner, close_requested)
        try:
            session = await ready
        except asyncio.CancelledError:
            # Caller cancelled while the owner was still connecting. Close the
            # owner with the one-cancel protocol and let its unwind finish
            # in-task; never abandon it mid-exit, never cancel twice.
            close_requested.set()
            if not owner.done():
                owner.cancel()
                await asyncio.wait({owner}, timeout=self._OWNER_CANCEL_GRACE_S)
            raise
        except GeneratorExit:
            # Garbage collection is closing a connect that a stopped loop abandoned, and it may
            # close this coroutine before the ones awaiting it. Nothing can be awaited with the
            # loop gone: re-raise at once, recording nothing, so this frame unwinds quietly
            # whichever the collector reaches first.
            raise
        except BaseException:
            # Connect failed: the owner delivered the failure and is unwinding
            # itself in-task. Reap quietly, then surface the error.
            await asyncio.wait({owner}, timeout=self._OWNER_CLOSE_GRACE_S)
            raise

        if owner.done():
            # The transport collapsed in the instant between readiness and the
            # caller resuming (flapping server). Treat it as a failed connect
            # rather than installing a corpse the first dispatch trips over.
            raise ConnectionError(f"MCP server '{name}' transport died during connect")

        state.owner_task = owner
        state.close_requested = close_requested
        state.session = session

        # Capability flags and all three catalogs are STAGED until discovery
        # succeeds in full. A later resource/prompt failure must not publish a
        # callable tool backed by a registration that add_server_sync reports
        # as failed. The live owner/session must likewise be torn down before
        # the error escapes.
        try:
            caps: mcp_types.ServerCapabilities | None = session.server_capabilities

            tools_cap = caps.tools if caps is not None else None
            supports_list_changed = tools_cap is not None and bool(tools_cap.list_changed)

            resources_cap = caps.resources if caps is not None else None
            supports_resources = resources_cap is not None
            supports_resource_list_changed = resources_cap is not None and bool(
                resources_cap.list_changed
            )

            prompts_cap = caps.prompts if caps is not None else None
            supports_prompts = prompts_cap is not None
            supports_prompt_list_changed = prompts_cap is not None and bool(
                prompts_cap.list_changed
            )

            # Discovery runs in THIS caller task while the transport is hosted by the owner, so a
            # transport collapse mid-discovery cancels the OWNER, not us: each listing races the
            # owner (``_await_owner_discovery``) so that death surfaces as a prompt
            # ConnectionError instead of hanging to the caller-side attempt timeout.
            tools, resources, templates, prompts = await _discover_catalogs(
                session,
                name,
                lambda listing: self._await_owner_discovery(owner, listing),
                timeout=self._CONNECT_TIMEOUT,
                reap_grace=self._OWNER_CANCEL_GRACE_S,
            )
            server_tools, skipped_tools = _catalog_tools(name, tools)
            server_resources = _resource_entries(name, resources, templates)
            server_prompts = _prompt_entries(name, prompts)

            # The owner done-callback can evict the session in the same loop
            # turn that the final discovery call completes. Revalidate the
            # exact wiring immediately before commit; there are no awaits from
            # this check through publication, so a callable catalog can never
            # be installed behind a dead/replaced transport.
            if owner.done() or state.owner_task is not owner or state.session is not session:
                raise ConnectionError(f"MCP server '{name}' transport died before catalog commit")
        except GeneratorExit:
            raise  # garbage collection is closing an abandoned connect (see the readiness wait)
        except BaseException:
            await self._teardown_static_session(name)
            raise

        # Publish the staged connection and catalogs only after every enabled
        # discovery method succeeded. Successful reconnects also clear a stale
        # resource/prompt catalog when the server drops that capability.
        resources_changed = state.resources != server_resources
        prompts_changed = state.prompts != server_prompts
        state.supports_list_changed = supports_list_changed
        state.supports_resources = supports_resources
        state.supports_resource_list_changed = supports_resource_list_changed
        state.supports_prompts = supports_prompts
        state.supports_prompt_list_changed = supports_prompt_list_changed
        self._publish_tool_catalog(state, name, server_tools, skipped_tools)
        state.resources = server_resources
        state.prompts = server_prompts
        self._rebuild_tools()
        if resources_changed:
            self._rebuild_resources()
        if prompts_changed:
            self._rebuild_prompts()

        resource_count = len(server_resources)
        prompt_count = len(server_prompts)

        push_parts: list[str] = []
        if state.supports_list_changed:
            push_parts.append("tools")
        if state.supports_resource_list_changed:
            push_parts.append("resources")
        if state.supports_prompt_list_changed:
            push_parts.append("prompts")
        push_status = f" (push: {','.join(push_parts)})" if push_parts else ""
        # The node's own record that it accepts any certificate from this server: a server from a
        # configuration file shows nowhere else.
        tls_status = " (certificate not verified)" if is_http and _tls_skip_verify(cfg) else ""
        log.info(
            "Connected MCP server '%s' — %d tool(s), %d resource(s), %d prompt(s)%s%s",
            name,
            len(server_tools),
            resource_count,
            prompt_count,
            push_status,
            tls_status,
        )

        # Sync discovered prompts into governance storage
        try:
            self.sync_prompts_to_storage()
        except Exception:
            log.warning("Prompt sync after connect failed for '%s'", name, exc_info=True)

        # Connection succeeded — clear any previous error and the health loop's reconnect state
        # (an invalid catalog's scheduled retry, the attempt count), so a session lost before the
        # next ping tick reconnects at once and from the start of the backoff.
        self._last_error.pop(name, None)
        self._static_reconnect_next.pop(name, None)
        self._static_reconnect_attempt.pop(name, None)

    def _make_pool_notification_handler(self, key: tuple[str, str]) -> Any:
        """Build the per-(user, server) notification handler for a pool session.

        Bound to ``(user_id, server_name)`` via closure so a push-driven
        ``*/list_changed`` only refreshes THIS user's catalog, never the static
        path's — calling the static ``_refresh_server_tools(server_name)`` from
        a pool session would mutate ``_static_servers[server_name].tools`` and
        ``_tool_map``, broadcasting one user's tool view to every other session.
        Body unchanged from the pre-owner-task closure in ``_connect_one_pool``;
        extracted because the session cm is now entered by the transport owner
        (mirrors ``_make_static_notification_handler``).
        """
        user_id, server_name = key

        # Built ONCE per handler (not per message) — see the static twin
        # (:meth:`_make_static_notification_handler`) for why: the SDK calls
        # the handler on every server->client message, and rebuilding this
        # dict each time was per-message garbage on the receive path. Bound
        # off ``self`` here so instance overrides set before construction
        # apply and mypy checks the references.
        refreshers: dict[
            str, Callable[[tuple[str, str]], Awaitable[tuple[list[str], list[str]]]]
        ] = {
            "tools": self._refresh_pool_server_tools,
            "resources": self._refresh_pool_server_resources,
            "prompts": self._refresh_pool_server_prompts,
        }

        async def _on_pool_notification(
            msg: Any,  # ServerNotification | Exception
        ) -> None:
            if await self._handle_common_notification(msg, server_name, user_id=user_id):
                return
            self._admit_list_changed(
                msg,
                key,
                stamps=self._last_pool_notification_refresh,
                pending=self._pool_refresh_pending,
                refreshers=refreshers,
                runner=self._run_notification_refresh,
                origin=f"pool user={user_id} server={server_name}",
                label_prefix="pool",
                label_target=server_name,
            )

        return _on_pool_notification

    def _on_pool_relisten(self, key: tuple[str, str]) -> None:
        """Reconcile cached resources and catalogs for *key* after a 2026-07-28 pool server
        closes and re-opens its ``subscriptions/listen`` stream."""
        user_id, server_name = key
        self._purge_response_cache(
            server_name, user_id=user_id, include_public=True, read_only=True
        )
        entry = self._user_pool_entries.get(key)
        if entry is None or entry.session is None:
            return
        refreshers: dict[
            str, Callable[[tuple[str, str]], Awaitable[tuple[list[str], list[str]]]]
        ] = {
            "tools": self._refresh_pool_server_tools,
            "resources": self._refresh_pool_server_resources,
            "prompts": self._refresh_pool_server_prompts,
        }
        for kind, refresher in refreshers.items():
            marker = (key, kind)
            if marker in self._pool_refresh_pending:
                continue
            self._pool_refresh_pending.add(marker)
            self._spawn_background(
                self._run_notification_refresh(key, kind, refresher),
                f"pool {kind} relisten refresh for '{server_name}'",
            )

    async def _run_notification_refresh(
        self,
        key: tuple[str, str],
        kind: str,
        refresh: Callable[[tuple[str, str]], Awaitable[tuple[list[str], list[str]]]],
    ) -> None:
        """Pool binding of :meth:`_run_list_changed_refresh` — the protocol
        (serialize → at-acquire discard → generation check → session gate →
        refresh → gated ``finally``) lives there; only the bindings differ:

        * Serialization is the entry's ``open_lock``; the generation check
          is ENTRY identity — an entry replaced (full drop + re-create)
          while we parked published its own discovery, and this runner
          holds a lock the new entry does not share.
        * ``marker_owned_when_stale=True``: nothing else clears pool
          markers, so on the superseded path the marker is still this
          runner's own to release.
        * Failures log type-name only (the pool path's converged shape; no operator pill here) — the
          chained ``httpx2.Request`` carries ``Authorization: Bearer <token>``, so ``exc_info``
          never runs.

        Bounded residual, accepted: a server that keeps notifying while
        every list call hangs to ``_CONNECT_TIMEOUT`` keeps THIS entry's
        ``open_lock`` near-continuously occupied (one active + one parked
        runner), deferring idle eviction of the entry (the eviction pass
        skips a contested lock). The churn ends at the first real
        dispatch (whose transport failure evicts the session, after which
        parked runners bail on the session gate), at server recovery, or
        when the notifications stop; other entries are unaffected.
        """
        user_id, server_name = key
        entry = self._user_pool_entries.get(key)

        def _still_current() -> bool:
            return self._user_pool_entries.get(key) is entry

        def _live_session() -> bool:
            return entry is not None and entry.session is not None

        def _record(exc: BaseException | None) -> None:
            if exc is not None:
                log.warning(
                    "Pool %s refresh after notification failed user=%s server=%s exc=%s",
                    kind,
                    user_id,
                    server_name,
                    type(exc).__name__,
                )

        await self._run_list_changed_refresh(
            key,
            kind,
            refresh,
            pending=self._pool_refresh_pending,
            lock=entry.open_lock if entry is not None else None,
            still_current=_still_current,
            live_session=_live_session,
            marker_owned_when_stale=True,
            record=_record,
        )

    async def _pool_transport_owner(
        self,
        key: tuple[str, str],
        cfg: dict[str, Any],
        ready: asyncio.Future[Any],
        close_requested: asyncio.Event,
        *,
        url: str,
        http_client: httpx2.AsyncClient,
    ) -> None:
        """Own the transport + session cm lifecycle for one pool entry.

        The pool sibling of :meth:`_static_transport_owner` — see that method
        for the full anyio host-task rationale (a cancel scope whose host task
        has finished can never be exited, and anyio then re-delivers
        cancellation to it in a ``call_soon`` loop forever, the SDK #2147
        100%-CPU spin). The invariant is the same: this ONE long-lived task
        enters the transport + ``ClientSession`` cms, initializes, reports
        readiness, parks, and unwinds — always in-task.

        The caller validates *url*, builds *http_client* (it sends the operator's headers, secret
        references resolved, with the user's bearer, and records the connection's HTTP failures)
        and runs the TCP pre-flight, so this task stays dumb. Building a client opens nothing; this
        task enters and closes it on its own exit stack, like the transport. Connect-phase failures
        are delivered through *ready* (its cancel unwinds the async-with chain in-task); post-ready
        death is observed by the done-callback (:meth:`_on_pool_owner_death`), which evicts the
        session for the next dispatch to reconnect. The exit stack is a local so nothing outside
        this task can reach it to ``aclose()`` cross-task.
        """
        user_id, server_name = key
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(self._CONNECT_TIMEOUT):
                    await stack.enter_async_context(http_client)
                    read, write = await stack.enter_async_context(
                        streamable_http_client(
                            url,
                            http_client=http_client,
                            max_sse_event_size=MAX_SSE_EVENT_SIZE,
                        )
                    )
                # Stash stream refs so _pre_close_streams can unblock the SDK's
                # transport tasks promptly during teardown (SDK #2147).
                entry = self._user_pool_entries.get(key)
                relisten_requested = asyncio.Event()
                if entry is not None:
                    entry.streams = (read, write)
                    entry.relisten_requested = relisten_requested
                await self._run_owner_session(
                    stack,
                    read,
                    write,
                    server_name=server_name,
                    cfg=cfg,
                    message_handler=self._make_pool_notification_handler(key),
                    capture=entry.auth_capture if entry is not None else None,
                    ready=ready,
                    close_requested=close_requested,
                    relisten_requested=relisten_requested,
                    on_relisten=lambda: self._on_pool_relisten(key),
                )
        except asyncio.CancelledError:
            if not ready.done():
                ready.set_exception(
                    ConnectionError(
                        f"MCP pool connect for '{server_name}' (user={user_id}) was cancelled"
                    )
                )
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone
            raise
        except (BaseExceptionGroup, Exception) as exc:
            if not ready.done():
                # Connect-phase failure: deliver to the waiting caller. Phase
                # timeouts arrive as TimeoutError; transport task-group failures
                # may be BaseExceptionGroup — passed through, the consumers
                # handle groups explicitly.
                ready.set_exception(exc)
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone
                return
            # Post-ready death: the server dropped the transport under a live
            # session. The done-callback evicts; the next dispatch reconnects.
            log.debug(
                "MCP pool transport owner user=%s server=%s terminated: %r",
                user_id,
                server_name,
                exc,
            )
        finally:
            # BaseExceptions outside the arms above (interpreter exits, or a
            # library's BaseException-derived control-flow escape) keep
            # unwinding this task — but must still resolve the waiter, or the
            # connecting caller blocks until its outer bound. For SystemExit /
            # KeyboardInterrupt asyncio additionally stops the loop right
            # after, making the delivery moot there — it is load-bearing for
            # every other BaseException shape, and free for the exits.
            if not ready.done():
                ready.set_exception(
                    ConnectionError(
                        f"MCP pool transport owner for '{server_name}' "
                        f"(user={user_id}) exited during connect"
                    )
                )
                with contextlib.suppress(BaseException):
                    ready.exception()  # mark retrieved: the waiter may be gone

    async def _teardown_pool_entry(self, key: tuple[str, str]) -> None:
        """Tear down a pool entry's session/transport (the ONE canonical order).

        Shared by :meth:`_connect_one_pool`'s stale-guard and
        :meth:`_close_pool_entry_if_idle` so a future ordering fix lands in one
        place; shutdown runs the same protocol for every owner at once in
        :meth:`_close_owners`, which must change with it. Does NOT pop the entry
        from ``_user_pool_entries`` — callers own map / catalog cleanup. Safe to
        call while holding ``entry.open_lock`` (it never takes a lock itself).
        No-op when the entry is gone.

        Close protocol (the anyio host-task invariant, shared with
        :meth:`_teardown_static_session`): the transport + ``ClientSession`` cms
        were entered by the entry's OWNER task and can only be exited by it — an
        exit-stack ``aclose()`` from any other task raises anyio's cross-task
        scope-exit error, and a scope whose host task has finished can never
        drain, which arms anyio's ``_deliver_cancellation`` retry into a
        permanent ``call_soon`` storm (the SDK #2147 100%-CPU spin this design
        removes). So:

        1. null the session (concurrent dispatch reads see "disconnected");
        2. pre-close the transport streams (unblocks anyio transport tasks stuck
           on zero-buffer ``send()``);
        3. ask the owner to close (``close_requested.set()``) and give its
           in-task unwind ``_OWNER_CLOSE_GRACE_S``;
        4. escalate to ONE ``cancel()`` and wait ``_OWNER_CANCEL_GRACE_S``;
        5. if it is STILL unwinding, leave it to finish solo (a SECOND cancel
           would abandon a scope exit mid-flight and mint the exact zombie this
           protocol prevents) and run the orphaned-scope disarm sweep as a
           backstop.

        A plain-session entry with no owner (unit-test seeding) short-circuits
        after step 2 — that path stays cheap.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None:
            return
        self._drop_session_and_stamp(key, entry)
        owner = entry.owner_task
        close_requested = entry.close_requested
        entry.owner_task = None
        entry.close_requested = None
        entry.relisten_requested = None
        # Signal BEFORE the first await: if this coroutine is itself cancelled
        # mid-teardown, the owner must already have its marching orders — a
        # parked owner that never learns of the close would hold the transport
        # open forever.
        if close_requested is not None:
            close_requested.set()
        await self._pre_close_streams(key)
        if owner is None or owner.done():
            return
        _done, pending = await asyncio.wait({owner}, timeout=self._OWNER_CLOSE_GRACE_S)
        if pending:
            owner.cancel()
            _done, pending = await asyncio.wait({owner}, timeout=self._OWNER_CANCEL_GRACE_S)
        if pending:
            user_id, server_name = key
            log.warning(
                "MCP pool transport owner for user=%s server=%s still unwinding after "
                "close+cancel; leaving it to finish on its own",
                user_id,
                server_name,
            )
            self._maybe_disarm_orphaned_scopes(
                f"slow pool owner unwind for '{server_name}' (user={user_id})"
            )

    def _on_pool_owner_death(self, key: tuple[str, str], task: asyncio.Task[None]) -> None:
        """Done-callback for a pool transport owner: observe UNREQUESTED death.

        A requested teardown de-registers the owner from the entry before
        closing it, so reaching here with ``entry.owner_task is task`` means the
        transport collapsed underneath a live session (server died, stream
        dropped) — the owner unwound its scopes in-task and the session is now a
        corpse. Evict the session so the next dispatch reconnects; the entry and
        its catalog are left in place (evict-session-keep-entry — the next
        connect reuses the discovered catalog). The entry is NOT popped and the
        catalogs are NOT rebuilt here.
        """
        with contextlib.suppress(BaseException):
            if not task.cancelled():
                task.exception()  # mark retrieved; the owner already logged
        entry = self._user_pool_entries.get(key)
        if entry is None or entry.owner_task is not task:
            return
        entry.owner_task = None
        entry.close_requested = None
        entry.relisten_requested = None
        had_session = entry.session is not None
        self._drop_session_and_stamp(key, entry)
        if had_session:
            user_id, server_name = key
            log.info(
                "MCP pool transport terminated user=%s server=%s; session evicted for reconnect",
                user_id,
                server_name,
            )

    async def _await_owner_discovery(self, owner: asyncio.Task[None], coro: Any) -> Any:
        """Await a discovery call in the caller task, aborting if the OWNER dies.

        Shared by the static (``_connect_one_locked``) and pool (``_connect_one_pool``) connect
        paths. Discovery (``list_tools`` / ``list_resources`` / ``list_prompts``) runs in the
        connecting caller, but the transport servicing it is hosted by ``owner``. When that
        transport collapses — e.g. a request fails in transit and the SDK's task group tears down —
        anyio cancels the OWNER (the scope host), NOT this caller, so a bare ``await`` on the
        session's response stream would hang until the surrounding bound fires. Racing the owner
        turns a transport death into a prompt ``ConnectionError`` that the caller's ``except`` arm
        converts into a clean teardown. The owner is never cancelled here — teardown owns its
        lifecycle; only the discovery future is reaped.
        """
        call: asyncio.Future[Any] = asyncio.ensure_future(coro)
        try:
            await asyncio.wait({call, owner}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # Caller cancelled (attempt timeout / phase ``asyncio.timeout`` /
            # shutdown): reap the discovery future — gather waits for the
            # cancel to land and absorbs its outcome — leave the owner to
            # teardown, and re-raise ours.
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            raise
        # If both futures completed in the same scheduling turn, owner death
        # wins. Returning a successful list result after its backing transport
        # has already exited would let the caller publish a catalog with no
        # live session. Gathering a completed call also retrieves any exception
        # it carried, avoiding an unobserved-task warning.
        if owner.done():
            if not call.done():
                call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            raise ConnectionError("MCP transport owner died during discovery")
        # FIRST_COMPLETED returned normally and the owner is not done, so the
        # discovery future is necessarily the completed member of the pair.
        if call.cancelled():
            # The discovery future was cancelled out from under us (an
            # SDK-internal cancellation shape, not this method's own reap)
            # — the transport can no longer answer, which is the same
            # failure class as the owner dying. Convert instead of leaking
            # a bare CancelledError the caller would misread as its own
            # cancellation.
            raise ConnectionError("MCP discovery request cancelled by transport failure")
        return call.result()  # normal result, or the real discovery error

    async def _connect_one_pool(
        self,
        key: tuple[str, str],
        cfg: dict[str, Any],
        access_token: str,
        *,
        auth_capture: _AuthCapture | None = None,
        auth_fired_event: asyncio.Event | None = None,
    ) -> PoolEntryState:
        """Connect a single per-(user, server) pool entry.

        Mirror of :meth:`_connect_one` for ``auth_type='oauth_user'``,
        with three differences:

        * Streamable-HTTP transport only — pool servers are remote.
        * ``Authorization: Bearer {access_token}`` added to the operator-supplied static headers,
          replacing an operator Authorization header in any casing.
        * Tool / resource / prompt catalog discovery runs after
          ``initialize()`` (RFC §3.2 — discovery covers all three
          catalogs, capability-gated). The notification handler is
          bound to ``(user_id, server_name)`` so push-driven
          ``*/list_changed`` updates only refresh the owning user's
          catalog (the static refreshers must NEVER fire from a pool
          session — they would clobber static-path state).

        Every connection installs the response hook, including discovery-only connections.
        It records auth, held-session 404, and 5xx failures before the SDK loses their status.
        Dispatchers may supply the entry's carrier explicitly; other callers use it by default.

        MUST run on the mcp-loop. Caller holds ``entry.open_lock``.
        """
        user_id, server_name = key
        if "__" in server_name:
            raise RuntimeError(
                f"MCP server name '{server_name}' contains '__' (reserved delimiter)"
            )

        entry = await self._ensure_pool_entry(key)

        # Guard: close any stale owner/session so we don't leak, the same way
        # ``_connect_one_locked`` does for the static path (cf. PR #296
        # invariant 5). The close protocol clears both the owner (and its open
        # transport) and the session, and is a no-op on a brand-new entry.
        await self._teardown_pool_entry(key)

        # A new connection owns a fresh observation window. Clear after teardown so the
        # retiring client's response hooks cannot supply the next connection's first failure.
        capture = auth_capture if auth_capture is not None else entry.auth_capture
        fired_event = auth_fired_event if auth_fired_event is not None else entry.auth_fired_event
        capture.reset()
        fired_event.clear()

        url = cfg.get("url")
        if not url or cfg.get("type") not in ("http", "streamable-http"):
            raise RuntimeError(
                f"MCP server '{server_name}' requires streamable-http transport for "
                f"auth_type=oauth_user (got transport={cfg.get('type')!r})"
            )

        # Defense-in-depth: reject http:// (non-loopback) before the bearer
        # is attached. _dispatch_pool already screens this at the structured-
        # error boundary; this catch is for any callers that bypass it.
        _validate_oauth_user_url(url)

        # Merge operator-supplied headers (secret:// references resolved) with the per-user
        # bearer. The bearer replaces an operator Authorization header in any casing: sent beside
        # it, the operator's would come first, and a server that reads the first one would take
        # every user for the operator's credential.
        resolved_cfg = await self._with_resolved_headers(server_name, cfg)
        headers: dict[str, str] = {
            name: value
            for name, value in (resolved_cfg.get("headers") or {}).items()
            if name.lower() != "authorization"
        }
        headers["Authorization"] = f"Bearer {access_token}"

        # Pre-flight TCP check: fail fast before spawning an owner and entering
        # the SDK's anyio task group at all (an ECONNREFUSED surfaces here as a
        # clean ConnectionError instead of a cancel-scope unwind).
        await self._tcp_probe(key, url)

        # The transport + session cms are entered by a dedicated OWNER task
        # (:meth:`_pool_transport_owner`); this method only WAITS for it to
        # report readiness, so a caller-side cancellation (an eviction giving
        # up, shutdown, a sync boundary timing out) can never abandon an anyio
        # cancel scope mid-exit. On failure the owner unwinds fully in its own
        # task. ``test_integration_pool_reuse_401_refresh_and_retry_succeeds``
        # is the historical symptom sentinel for cross-task anyio state on this
        # exact path.
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[Any] = loop.create_future()
        close_requested = asyncio.Event()
        owner = asyncio.create_task(
            self._pool_transport_owner(
                key,
                cfg,
                ready,
                close_requested,
                url=url,
                # Per-user connections always verify the certificate, which their bearer tokens
                # need; the admin API refuses tls_skip_verify on these rows.
                http_client=_make_capturing_http_client(capture, fired_event, headers=headers),
            ),
            name=f"mcp-pool-owner:{user_id}:{server_name}",
        )
        owner.add_done_callback(lambda t: self._on_pool_owner_death(key, t))
        self._track_owner(owner, close_requested)
        try:
            session = await ready
        except asyncio.CancelledError:
            # Caller cancelled while the owner was still connecting. Close the
            # owner with the one-cancel protocol and let its unwind finish
            # in-task; never abandon it mid-exit, never cancel twice.
            close_requested.set()
            if not owner.done():
                owner.cancel()
                await asyncio.wait({owner}, timeout=self._OWNER_CANCEL_GRACE_S)
            raise
        except GeneratorExit:
            raise  # garbage collection is closing an abandoned connect (see _connect_one_locked)
        except BaseException:
            # Connect failed: the owner delivered the failure and is unwinding
            # itself in-task. Reap quietly, then surface the error.
            await asyncio.wait({owner}, timeout=self._OWNER_CLOSE_GRACE_S)
            raise

        if owner.done():
            # The transport collapsed in the instant between readiness and this
            # caller resuming (flapping server). Treat it as a failed connect
            # rather than installing a corpse the first dispatch trips over.
            raise ConnectionError(f"MCP pool server '{server_name}' transport died during connect")

        entry.owner_task = owner
        entry.close_requested = close_requested
        entry.session = session

        # Capability fetch — mirrors the static path's post-ready fetch in
        # ``_connect_one_locked``.
        # Per RFC §3.2 the pool path now discovers resources & prompts too,
        # capability-gated so a server that doesn't implement them stays
        # cheap (no extra round-trips). Capabilities are populated by the
        # initialize roundtrip and immutable thereafter (R13).
        caps: mcp_types.ServerCapabilities | None = session.server_capabilities
        resources_cap = caps.resources if caps is not None else None
        prompts_cap = caps.prompts if caps is not None else None
        entry.supports_resources = resources_cap is not None
        entry.supports_resource_list_changed = resources_cap is not None and bool(
            resources_cap.list_changed
        )
        entry.supports_prompts = prompts_cap is not None
        entry.supports_prompt_list_changed = prompts_cap is not None and bool(
            prompts_cap.list_changed
        )

        # Discover this user's tool catalog. Discovery runs in THIS caller task while the transport
        # is hosted by the owner, so a failure that ends the transport (a request that fails in
        # transit) cancels the OWNER, not us: ``_await_owner_discovery`` races the owner so that
        # death aborts discovery promptly instead of hanging on the response stream until the phase
        # timeout. An error status needs no race: the SDK answers it at once with a JSON-RPC error,
        # and the dispatcher classifies the failure from the status the response hook recorded
        # (``_classify_failure``). The carrier race in ``_await_session_call`` is for dispatches,
        # where the recorded status must win over the SDK's status-less error.
        #
        # ``asyncio.timeout``, NOT ``asyncio.wait_for``: the awaits must stay in the task that
        # entered the anyio scopes. ``asyncio.timeout`` guarantees that; ``wait_for`` moved the
        # coroutine into a new task before Python 3.12, and still does for a timeout of 0 or less.
        # That invariant STILL HOLDS here even though the transport cms now live in the owner task —
        # the ``list_tools``, ``list_resources``, ``list_resource_templates`` and ``list_prompts``
        # calls all go through ``ClientSession.send_request`` and the SDK's ``JSONRPCDispatcher``
        # (R6). Discovery-phase failures tear down through ``_teardown_pool_entry``, which closes
        # the owner in-task.
        try:
            async with asyncio.timeout(self._CONNECT_TIMEOUT):
                tools = await self._await_owner_discovery(
                    owner, _list_all_tools(session, server_name)
                )
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                await self._teardown_pool_entry(key)
                raise
            await self._teardown_pool_entry(key)
            raise TimeoutError(f"Pool discovery failed for '{server_name}'") from None
        except TimeoutError:
            await self._teardown_pool_entry(key)
            raise TimeoutError(f"Pool discovery timed out after {self._CONNECT_TIMEOUT}s") from None
        except Exception:
            await self._teardown_pool_entry(key)
            raise

        # STAGED — published to the entry only in the final wiring block
        # below, together with resources/prompts: a mid-discovery
        # failure tears the transport down and must leave the entry's
        # (retained) catalog exactly as it was, never half-updated with
        # the per-user maps still holding the old view.
        server_tools, skipped_tools = _catalog_tools(server_name, tools)

        # Phase 7b — discover resources (capability-gated). Same anyio /
        # ``asyncio.timeout`` invariant as the tool discovery above (R1).
        server_resources: list[dict[str, Any]] = []
        if resources_cap is not None:
            try:
                async with asyncio.timeout(self._CONNECT_TIMEOUT):
                    # Concurrent (gather) rather than sequential — both
                    # walks share the same timeout budget and target
                    # disjoint catalogs (resources vs. templates), so
                    # ordering is irrelevant.
                    resources, templates = await self._await_owner_discovery(
                        owner,
                        self._list_resource_pair(session, server_name),
                    )
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    await self._teardown_pool_entry(key)
                    raise
                await self._teardown_pool_entry(key)
                raise TimeoutError(f"Pool resource discovery failed for '{server_name}'") from None
            except TimeoutError:
                await self._teardown_pool_entry(key)
                raise TimeoutError(
                    f"Pool resource discovery timed out after {self._CONNECT_TIMEOUT}s"
                ) from None
            except Exception:
                await self._teardown_pool_entry(key)
                raise

            server_resources = _resource_entries(server_name, resources, templates)

        # Phase 7b — discover prompts (capability-gated).
        server_prompts: list[dict[str, Any]] = []
        if prompts_cap is not None:
            try:
                async with asyncio.timeout(self._CONNECT_TIMEOUT):
                    prompts = await self._await_owner_discovery(
                        owner, _list_all_prompts(session, server_name)
                    )
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    await self._teardown_pool_entry(key)
                    raise
                await self._teardown_pool_entry(key)
                raise TimeoutError(f"Pool prompt discovery failed for '{server_name}'") from None
            except TimeoutError:
                await self._teardown_pool_entry(key)
                raise TimeoutError(
                    f"Pool prompt discovery timed out after {self._CONNECT_TIMEOUT}s"
                ) from None
            except Exception:
                await self._teardown_pool_entry(key)
                raise

            server_prompts = _prompt_entries(server_name, prompts)

        # Mirror the static commit guard. A transport owner can finish in the
        # same scheduling turn as the final discovery response; never publish
        # that response into the per-user maps after its session was evicted.
        if owner.done() or entry.owner_task is not owner or entry.session is not session:
            await self._teardown_pool_entry(key)
            raise ConnectionError(
                f"MCP pool server '{server_name}' transport died before catalog commit"
            )

        self._publish_tool_catalog(entry, server_name, server_tools, skipped_tools)
        entry.resources = server_resources if resources_cap is not None else None
        entry.prompts = server_prompts if prompts_cap is not None else None

        # Session + owner were published right after connect-readiness (above),
        # before discovery; the per-user catalog maps are rebuilt LAST so a
        # sync-thread reader never observes a tool whose backing entry isn't
        # fully wired. ``_rebuild_user_tool_map`` is what makes
        # ``is_mcp_tool(name, user_id=U)`` return True for the discovered names,
        # and by the time it runs ``entry.session`` is already live — dispatch
        # also re-fetches its own token and lazy-reconnects on session=None, but
        # ordering catches the race at the source. Same invariant covers
        # resources/prompts (R16).
        entry.bound_token = access_token  # remember the bearer this session carries
        entry.last_used = time.monotonic()
        self._user_pool_last_used[key] = entry.last_used

        # Loop-only mutation; sync-thread readers observe the new
        # catalog atomically via per-user dict-gets on ``_user_tools`` /
        # ``_user_resources`` / ``_user_prompts``. Per-user fan-out
        # ensures another user's session never observes this change.
        self._rebuild_and_notify_user_catalogs(user_id)
        # Discovery just succeeded for THIS user's pool — clear their recorded
        # failure so a healed outage doesn't linger on status. Other users'
        # records for the server stay: this connect proves nothing about a
        # failure another account experienced.
        self._pool_discovery_error.pop(key, None)
        return entry

    # -- pool priming ---------------------------------------------------------

    async def _prime_user_server(
        self, key: tuple[str, str], cfg: dict[str, Any], access_token: str
    ) -> int:
        """Proactively connect a pool entry so its catalog populates into
        ``get_tools(user_id)`` WITHOUT waiting for a tool dispatch.

        ``auth_type='oauth_user'`` tools are per-user and were previously discovered ONLY lazily, on
        first dispatch (``_dispatch_pool_with_entry_call`` at the ``session is None`` branch). That
        creates a chicken-and-egg: the model can't emit a call for a tool it can't see, but the tool
        only appears after a call connects the pool — so the per-user catalog stays empty and the
        server is stuck "connecting". This connects at a known-good moment (OAuth consent
        completion), commits the catalog and fires the per-user tool/resource/prompt listeners so
        any live :class:`ChatSession` refreshes its tool list.

        Idempotent: a no-op if a dispatch (or an earlier prime) already
        established the session. MUST run on the mcp-loop; takes
        ``entry.open_lock`` exactly like dispatch so it can't race a
        concurrent connect/eviction. Returns the discovered tool count.

        Like a dispatch, it re-reads the server's row once it holds the lock and connects nothing
        to a server disabled or removed meanwhile, such as during the consent's code exchange or
        the mint that produced *access_token*.
        """
        entry = await self._ensure_pool_entry(key)
        async with entry.open_lock:
            if entry.session is not None:
                return len(entry.tools or [])
            if await self._server_disabled_or_removed(key[1]):
                return 0
            fresh = await self._connect_one_pool(
                key,
                cfg,
                access_token,
                auth_capture=entry.auth_capture,
                auth_fired_event=entry.auth_fired_event,
            )
            return len(fresh.tools or [])

    def schedule_prime_user_server(
        self,
        *,
        user_id: str,
        server_name: str,
        access_token: str,
        server_row: dict[str, Any],
    ) -> None:
        """Fire-and-forget warm of a ``(user, server)`` pool — e.g. right after
        OAuth consent — so the user's tool catalog populates immediately WITHOUT
        holding the consent redirect on a slow/unreachable MCP server.

        No-op for non-``oauth_user`` or disabled servers, before the mcp-loop
        is running, with no token, or once shutdown closes work admission.
        Schedules the connect onto the mcp-loop and returns at once; the
        per-user tool listeners deliver the catalog to live sessions when the
        prime completes, and lazy dispatch remains the backstop.
        """
        if server_name not in self._oauth_user_server_names or server_row_disabled(server_row):
            return
        if self._loop is None or not access_token:
            return
        cfg = _pool_cfg_from_row(server_row)
        key = (user_id, server_name)
        self._submit_prime(
            lambda: self._prime_user_server_logged(key, cfg, access_token, user_id, server_name),
            f"pool prime user={user_id} server={server_name}",
        )

    def _submit_prime(self, factory: Callable[[], Coroutine[Any, Any, None]], label: str) -> None:
        """Admit a prime before shutdown and track it on the owning loop.

        Needs no lock: ``spawn`` checks admission again on the loop before it calls *factory*,
        so a prime that reaches the loop after shutdown began allocates nothing, and one left on
        a stopped loop never runs.
        """

        def spawn() -> None:
            if not self._accepting_work:
                log.debug("MCP %s skipped: shutting down", label)
                return
            self._spawn_background(factory(), label)

        loop = self._loop
        if loop is None or not self._accepting_work:
            log.debug("MCP %s skipped: shutting down", label)
            return
        try:
            loop.call_soon_threadsafe(spawn)
        except RuntimeError:
            # No coroutine was allocated; lazy dispatch is the backstop.
            log.debug("MCP %s skipped: loop closed", label)

    async def _prime_user_server_logged(
        self,
        key: tuple[str, str],
        cfg: dict[str, Any],
        access_token: str,
        user_id: str,
        server_name: str,
    ) -> None:
        """Best-effort body scheduled by :meth:`schedule_prime_user_server`.

        Runs on the mcp-loop and never lets an exception escape onto it: a prime
        failure must not change the user-observable consent outcome.
        """
        try:
            count = await self._prime_user_server(key, cfg, access_token)
            log.info("mcp pool primed user=%s server=%s tools=%d", user_id, server_name, count)
        except (Exception, BaseExceptionGroup):
            log.warning(
                "mcp pool prime failed user=%s server=%s",
                user_id,
                server_name,
                exc_info=True,
            )

    def prime_user_pools(self, user_id: str) -> None:
        """Fire-and-forget: warm THIS user's pool-backed servers (oauth_user + oauth_obo).

        Called at ChatSession start so a per-user server's tools are present
        automatically — no manual reconnect after a reboot/upgrade, and no
        chicken-and-egg (the model can't dispatch a tool it can't see). For
        oauth_obo this is the ONLY way tools reach the catalog: there is no
        consent flow, so nothing else would warm the pool and the documented
        "mint on first dispatch" could never fire (the model would never see the
        tool to dispatch it). Only touches servers the user already has a stored
        token / captured credential for; skips servers already connected.
        Non-blocking: schedules onto the mcp-loop and returns immediately.
        """
        if not user_id or self._loop is None:
            return
        if not self._oauth_user_server_names and not self._obo_server_names:
            return  # no pool-backed servers — nothing to prime (no set allocation)
        if self._app_state is None or self._storage is None:
            return
        self._submit_prime(lambda: self._prime_user_pools(user_id), f"pool prime user={user_id}")

    async def _prime_user_pools(self, user_id: str) -> None:
        """Warm THIS user's pool-backed servers — oauth_user AND oauth_obo (runs on the mcp-loop).

        Best-effort and transient-safe: each token is resolved via the SAME
        guarded state machine the lazy-dispatch path uses — for oauth_user
        :func:`get_user_access_token_classified` (refresh grant), for oauth_obo
        :func:`get_obo_access_token_classified` (mint from the captured
        credential). That refreshes/mints an expired / near-expiry access token
        and persists it, but a TRANSIENT AS/network
        failure keeps the token (``kind=refresh_failed_transient``, no revoke)
        and is simply skipped here — only a genuinely PERMANENT rejection (the
        user must re-consent anyway) clears it. This closes the chicken-and-egg
        where an expired token made priming skip the server, its tools never
        entered the per-user catalog, and lazy dispatch — the only OTHER refresh
        trigger — could therefore never fire, leaving the pool permanently cold
        and stuck "connecting" with no token. Servers are primed concurrently
        under ``_PRIME_MAX_CONCURRENCY`` so one slow/unreachable upstream can't
        stall the rest.
        """
        token_store = oauth_context(self._app_state).token_store
        if token_store is None:
            return
        sem = asyncio.Semaphore(_PRIME_MAX_CONCURRENCY)

        async def _prime_one(server_name: str) -> None:
            key = (user_id, server_name)
            entry = self._user_pool_entries.get(key)
            if entry is not None and entry.session is not None:
                return  # already connected — nothing to do
            # Pre-lookup observation for the dead-grant drop below: at
            # this point the session is None; one connected during the
            # lookup's awaits must read as re-consent evidence.
            observed_session = self._observed_pool_session(user_id, server_name)
            if key in self._priming_keys:
                return  # a concurrent prime for this (user, server) is in flight
            # Claim synchronously before any await — the mcp-loop is single-
            # threaded, so check-then-add can't interleave with another coroutine.
            self._priming_keys.add(key)
            try:
                async with sem:
                    try:
                        # The row is read before any token work: a disabled server's grant is
                        # neither refreshed nor minted for, and it is not primed (a process's
                        # registry can list it until its reload). A missing row stops the obo branch
                        # before the mint, but the oauth_user lookup still runs, so a deleted server
                        # whose grant is gone has its catalog dropped below. Branch on the in-memory
                        # obo registry to pick the lookup path, and resolve via the same guarded
                        # state machine lazy dispatch uses. For oauth_obo this MINTS from the
                        # captured credential (missing credential → kind="missing", skipped — the
                        # re-login rail handles it on real dispatch). For oauth_user,
                        # revoke_ambiguous_escalation=False: a genuinely-dead grant is still revoked
                        # so the catalog isn't left cold behind a phantom "consented" token, but a
                        # sustained-UNCLASSIFIABLE rejection is deferred to lazy dispatch. Only
                        # kind=="token" warms the pool.
                        server_row = await asyncio.to_thread(
                            self._storage.get_mcp_server_by_name, server_name
                        )
                        if server_row_disabled(server_row):
                            return
                        if server_name in self._obo_server_names:
                            if not server_row:
                                return
                            lookup = await get_obo_access_token_classified(
                                app_state=self._app_state,
                                user_id=user_id,
                                server_name=server_name,
                                server_row=server_row,
                                # Same as the oauth_user priming call below: a
                                # sustained-UNCLASSIFIABLE IdP failure during a
                                # bulk session-start prime must NOT escalate-revoke
                                # (drop the cache row + arm cooldown) across every
                                # user — defer that to the user's real dispatch.
                                revoke_ambiguous_escalation=False,
                                # The credential-presence gate above already
                                # confirmed the captured credential exists for this
                                # user (one read for ALL their obo servers), so skip
                                # the per-server pre-lock existence re-read.
                                credential_present=True,
                            )
                        else:
                            lookup = await get_user_access_token_classified(
                                app_state=self._app_state,
                                user_id=user_id,
                                server_name=server_name,
                                revoke_ambiguous_escalation=False,
                            )
                        if lookup.kind != "token" or not lookup.token:
                            # Priming is also a convergence point (#836):
                            # a NEW session's prime discovering the grant
                            # is durably gone must drop the retained
                            # catalog other live sessions still serve —
                            # e.g. a disconnect made on another node.
                            self._schedule_dead_grant_drop(
                                lookup, key, observed_session=observed_session
                            )
                            # Not consented, no credential or refresh failed: lazy paths handle it.
                            return
                        if not server_row:
                            return
                        cfg = _pool_cfg_from_row(server_row)
                        await self._prime_user_server(key, cfg, lookup.token)
                        log.info(
                            "mcp pool auto-primed at session start user=%s server=%s",
                            user_id,
                            server_name,
                        )
                    except (Exception, BaseExceptionGroup) as exc:
                        # Record the discovery failure so it is visible via
                        # THIS user's server status (and their tool_search
                        # unavailable-server advisory) instead of being
                        # swallowed to a debug log with the server silently
                        # contributing zero tools.
                        # Token-level outcomes (missing / dead grant) return
                        # earlier and never reach here, so this is a genuine
                        # connect/discovery failure (transport, 5xx, timeout).
                        # No carrier: a pool entry's outlives this connect (see _AuthCapture).
                        self._pool_discovery_error[key] = _sanitize_error_text(
                            classify_connect_failure(exc).message
                        )
                        self._ensure_eviction_loop()
                        log.debug(
                            "mcp pool auto-prime failed user=%s server=%s",
                            user_id,
                            server_name,
                            exc_info=True,
                        )
            finally:
                self._priming_keys.discard(key)

        prime_names = self._pool_server_names
        if self._obo_server_names:
            # One raw existence SELECT (no decrypt) decides ALL obo servers for
            # this user: a user with no captured credential — a local-auth
            # account, or capture disabled when they last logged in — would
            # otherwise pay three SQL reads per obo server per session start
            # (server row + cache row + credential) just to learn
            # kind="missing". The oauth_user branch keeps its own deferred-row
            # optimisation. On any read hiccup, fail open and let the
            # per-server mint path classify it.
            # Pre-read observation for the dead-grant drops below: a
            # session connected DURING the credential read (a re-login
            # capture prime racing this one) must read as re-consent
            # evidence at drop time, not as the pre-observation session.
            observed_obo = {
                name: self._observed_pool_session(user_id, name) for name in self._obo_server_names
            }
            issuer = str(getattr(oauth_context(self._app_state).oidc_config, "issuer", "") or "")
            has_credential = False
            if issuer:
                try:
                    has_credential = (
                        await asyncio.to_thread(
                            self._storage.get_oidc_user_credential, user_id, issuer
                        )
                        is not None
                    )
                except Exception:
                    has_credential = True
            if not has_credential:
                # The credential is GONE — fire the same dead-grant
                # convergence the per-server lookup would have
                # (kind="missing") for any retained obo entries, or
                # ghosts survive every new-session prime: this gate
                # skips exactly the lookup that would drop them (the
                # schedule-side guard skips entries with nothing to
                # converge).
                # Contract: the synthesized kind="missing" mirrors
                # get_obo_access_token_classified's durably-absent-
                # credential verdict (its missing-credential return
                # notes this back-reference); if that classification
                # ever splits — say a transient sub-case — update this
                # synthesis with it.
                for name in self._obo_server_names:
                    self._schedule_dead_grant_drop(
                        TokenLookupResult(kind="missing"),
                        (user_id, name),
                        observed_session=observed_obo.get(name),
                    )
                prime_names -= self._obo_server_names
        await asyncio.gather(*(_prime_one(s) for s in list(prime_names)))

    # -- background token-freshness sweep (oauth_user grants) -----------------

    async def _user_token_sweep_loop(self) -> None:
        """Long-running coroutine — keeps every consented ``oauth_user`` grant hot.

        Turnstone's OAuth token refresh is otherwise entirely LAZY: a token is
        refreshed only when a tool is dispatched or a session binds the acting
        user, and a dead refresh token (needs re-consent) is discovered only when
        a dispatch fails. That assumes a human is driving the session — it breaks
        for unattended / autonomous work, where a scheduled run or an
        alert-triggered workstream acts on behalf of a user who is NOT present and
        must find the token already fresh and the grant already known-good.

        This loop closes that gap WITHOUT keeping connections warm and WITHOUT
        mutating consent state on a timer (:meth:`_reconcile_one_user_token` is
        observe-only). Each tick it walks every consented ``(user, server)`` pair
        and runs the canonical refresh path
        (:func:`get_user_access_token_classified`), which (a) refreshes an access
        token within the 60s expiry skew AND — via the keepalive gate
        (:meth:`_keepalive_refresh_due`) — force-refreshes a grant whose refresh
        token has sat un-exercised past the keepalive window, so a provider that
        ages out *idle* refresh tokens can't expire one between the user's real
        sessions even when the access-token TTL is long; and (b) surfaces a dead
        grant as a proactive re-consent badge, ahead of the work that needs it
        instead of at dispatch time. Connections stay lazy: one cheap reconnect
        on first dispatch is fine; a failed or stale-token dispatch is not.

        STRICTLY ``oauth_user``-scoped. :meth:`_sweep_user_token_freshness`
        early-returns when no ``oauth_user`` server is configured, so a
        static-only / no-auth deployment does no AS round-trips, no MCP-server
        calls, and no token-table scans — just a set-emptiness check per tick.

        The FIRST sweep runs after only a short startup grace (not a full
        cadence) so a restart surfaces a grant that died during downtime within
        seconds; every subsequent sweep waits the full cadence.
        """
        delay = min(self._USER_TOKEN_SWEEP_STARTUP_GRACE_S, self._user_token_sweep_s)
        while True:
            try:
                await asyncio.sleep(delay)
                await self._sweep_user_token_freshness()
            except asyncio.CancelledError:
                return
            except (Exception, BaseExceptionGroup):
                # BaseExceptionGroup: same rationale as ``_static_health_loop``
                # — a transport-layer group must not kill the loop.
                log.warning("MCP token-freshness sweep iteration failed", exc_info=True)
            delay = self._user_token_sweep_s  # subsequent sweeps wait the full cadence

    async def _sweep_user_token_freshness(self) -> None:
        """One pass: refresh + classify every consented ``oauth_user`` grant.

        MUST run on the mcp-loop. The gate below IS the no-auth safety property:
        with no ``oauth_user`` server, or before storage / app_state are wired,
        this returns before touching the DB or any AS — a static / no-auth server
        (whose rows :func:`_db_servers_to_config` strips out, and which never
        writes a user-token row) is structurally invisible to this pass. Per-pair
        failures are isolated so one bad grant can't starve the rest.
        """
        if self._storage is None or self._app_state is None or not self._oauth_user_server_names:
            return
        try:
            targets = await asyncio.to_thread(self._storage.list_mcp_user_token_reconcile_targets)
        except Exception:
            log.debug("MCP token sweep: failed to enumerate consented grants", exc_info=True)
            return
        oauth_servers = self._oauth_user_server_names
        seen: set[tuple[str, str]] = set()
        for user_id, server_name, last_exercised in targets:
            if server_name not in oauth_servers:
                # A token row lingering for a server that is no longer
                # auth_type=oauth_user (renamed / demoted) — not ours to keep hot.
                continue
            key = (user_id, server_name)
            seen.add(key)
            try:
                # Force a refresh when the refresh token has sat un-exercised past
                # the keepalive window, so a provider that ages out idle refresh
                # tokens can't expire one between the user's real sessions.
                await self._reconcile_one_user_token(
                    key, force_refresh=self._keepalive_refresh_due(last_exercised)
                )
            except Exception:
                log.debug(
                    "MCP token sweep: reconcile failed user=%s server=%s",
                    user_id,
                    server_name,
                    exc_info=True,
                )
        # Prune the once-only surfacing set to pairs still consented this pass, so
        # a re-consented or revoked-then-recreated grant re-arms (and the set can
        # never grow unbounded across many transient dead grants).
        self._token_sweep_warned &= seen

    async def _reconcile_one_user_token(
        self, key: tuple[str, str], *, force_refresh: bool = False
    ) -> None:
        """Refresh-on-expiry + dead-grant classification for one ``(user, server)``.

        OBSERVE-ONLY: runs the canonical lookup with ``revoke_on_failure=False``
        so a background timer NEVER deletes a token or moves a foreground user's
        revoke threshold — a dead grant is only *surfaced*, and the authoritative
        revoke stays on the lazy-dispatch path where a real user action justifies
        it. NEVER connects to the MCP server: only the token is kept hot. Because
        the row survives, the pair is re-checked every tick, so a spurious
        server-wide ``invalid_grant`` (an AS maintenance window) self-heals — the
        badge is dropped on the tick the grant works again.

        ``force_refresh`` (set by the keepalive gate) exercises the refresh token
        even while the access token is still fresh, so a provider that ages out
        idle refresh tokens can't expire one between the user's real sessions. A
        grant without a refresh token stays as it is until its access token expires.

        Surfacing is once-per-transition (tracked in ``_token_sweep_warned``):
        ``refresh_failed`` (dead grant) raises the dashboard pending-consent
        badge — and the pin is set ONLY after a successful persist, so a failed
        badge write retries next tick rather than being lost forever;
        ``decrypt_failure`` (operator key issue) is logged but NOT badged (the
        same split :meth:`_record_pending_consent_best_effort` applies).
        """
        user_id, server_name = key
        lookup = await get_user_access_token_classified(
            app_state=self._app_state,
            user_id=user_id,
            server_name=server_name,
            revoke_ambiguous_escalation=False,
            revoke_on_failure=False,
            force_refresh=force_refresh,
        )
        if lookup.kind == "refresh_failed":
            # Dead grant: only a human re-consent in a browser fixes it. Badge it
            # proactively so the user sees the affordance ahead of autonomous use.
            if key not in self._token_sweep_warned:
                log.warning(
                    "MCP token sweep: grant for user=%s server=%s needs re-consent "
                    "(dead refresh token) — surfaced proactively before autonomous use",
                    user_id,
                    server_name,
                )
                # Pin only on a durable badge — a failed write is retried next
                # tick (the observe-only row survives to be re-enumerated).
                if await self._persist_pending_consent_best_effort(user_id, server_name):
                    self._token_sweep_warned.add(key)
        elif lookup.kind == "decrypt_failure":
            # Undecryptable stored token — an operator key issue, not
            # user-fixable and outside the consent dashboard's scope. Surface it
            # once; do not badge.
            if key not in self._token_sweep_warned:
                self._token_sweep_warned.add(key)
                log.warning(
                    "MCP token sweep: stored token for user=%s server=%s is undecryptable "
                    "(operator key issue) — cannot keep this grant hot",
                    user_id,
                    server_name,
                )
        elif lookup.kind in ("token", "missing") and key in self._token_sweep_warned:
            # Usable again (fresh / freshly-refreshed) or gone (de-consented). On
            # a transition out of a surfaced state, re-arm and drop any stale
            # badge — the self-heal for a spurious invalid_grant that recovered
            # (no-op if none was raised, e.g. a decrypt_error).
            self._token_sweep_warned.discard(key)
            await self._clear_pending_consent_best_effort(user_id, server_name)
        # refresh_failed_transient: AS / network blip — the token is retained and
        # the next tick retries. Not human-actionable, so nothing is surfaced and
        # the prior warned state (if any) is left intact.

    def _keepalive_refresh_due(self, last_exercised_iso: str | None) -> bool:
        """True when a grant's refresh token has sat un-exercised past the
        keepalive window and should be force-refreshed to stay alive.

        Disabled (``_user_token_refresh_keepalive_s <= 0``) → never. An unknown /
        unparseable timestamp → force once (safe: exercising a live token is
        harmless; missing the keepalive is the failure we're preventing). The
        stored timestamp is naive-UTC ISO (``%Y-%m-%dT%H:%M:%S``).
        """
        if self._user_token_refresh_keepalive_s <= 0:
            return False
        if not last_exercised_iso:
            return True
        try:
            last = datetime.fromisoformat(last_exercised_iso)
        except (TypeError, ValueError):
            return True
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        return (datetime.now(UTC) - last).total_seconds() >= self._user_token_refresh_keepalive_s

    def _write_pending_consent(
        self, user_id: str, server_name: str, *, error_code: str, scopes_required: str | None
    ) -> None:
        """Single source of the deferred-consent upsert call shape (blocking).

        Both best-effort wrappers — the sync dispatch-path
        :meth:`_record_pending_consent_best_effort` and the loop-path
        :meth:`_persist_pending_consent_best_effort` — route through here so the
        5-kwarg ``upsert_mcp_pending_consent`` call and the timestamp format live
        in ONE place.  Raises on storage error — callers wrap best-effort.
        """
        if self._storage is None:
            return
        self._storage.upsert_mcp_pending_consent(
            user_id=user_id,
            server_name=server_name,
            error_code=error_code,
            scopes_required=scopes_required,
            now_iso=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S"),
        )
        # A fresh pending row exists again → un-mark the pair so the next
        # successful dispatch on this node clears it without waiting out the
        # TTL (other nodes converge via their own TTL expiry).
        self._pending_consent_cleared.pop((user_id, server_name), None)

    async def _persist_pending_consent_best_effort(self, user_id: str, server_name: str) -> bool:
        """Raise the dashboard pending-consent badge for a proactively-detected
        dead grant, off the mcp-loop. Returns True iff the badge was persisted.

        The sweep runs ON the loop, so the blocking storage write goes through
        :func:`asyncio.to_thread`. Maps to the ``mcp_consent_required`` code the
        dashboard already renders. Best-effort: a storage failure is logged and
        returns False (never raised onto the loop) so the caller retries on the
        next tick rather than pinning a badge that was never written.
        """
        if self._storage is None:
            return False
        try:
            await asyncio.to_thread(
                self._write_pending_consent,
                user_id,
                server_name,
                error_code="mcp_consent_required",
                scopes_required=None,
            )
            return True
        except Exception:
            log.warning(
                "MCP token sweep: pending-consent badge persist failed user=%s server=%s",
                user_id,
                server_name,
                exc_info=True,
            )
            return False

    async def _clear_pending_consent_best_effort(self, user_id: str, server_name: str) -> None:
        """Drop a stale pending-consent badge when a previously-surfaced grant is
        usable again (real re-consent, or a spurious ``invalid_grant`` that has
        healed), off the mcp-loop. No-op if no badge was raised. Best-effort: a
        storage failure is logged, never raised onto the loop.
        """
        if self._storage is None:
            return
        try:
            await asyncio.to_thread(self._storage.delete_mcp_pending_consent, user_id, server_name)
            # Route through the shared helper (not an inline prune+stamp) so the
            # two DB-confirmed clear sites can't drift — see
            # _mark_pending_consent_cleared, which names this method as a caller.
            self._mark_pending_consent_cleared((user_id, server_name), time.monotonic())
        except Exception:
            log.debug(
                "MCP token sweep: pending-consent clear failed user=%s server=%s",
                user_id,
                server_name,
                exc_info=True,
            )

    # -- pool eviction --------------------------------------------------------

    async def _user_pool_eviction_loop(self) -> None:
        """Long-running coroutine — periodically evicts idle pool entries.

        Note: the loop wakes on a fixed tick rather than a condition
        variable. Event-driven evictions would be more efficient on
        large idle pools but add complexity (tracking per-entry
        deadlines + a wakeup ``asyncio.Event``). Warm entries are
        bounded by the LRU cap (default 200); cooled catalog-only
        entries are bounded by live-session users × registered pool
        servers, and each tick's work over them is a per-entry set
        lookup against a once-per-tick listener snapshot — negligible
        either way.
        """
        while True:
            try:
                await asyncio.sleep(self._POOL_EVICTION_TICK_S)
                await self._evict_idle_pool_entries()
            except asyncio.CancelledError:
                return
            except (Exception, BaseExceptionGroup):
                # BaseExceptionGroup: same rationale as ``_static_health_loop``
                # — a transport-layer group must not kill the loop.
                log.warning("MCP pool eviction iteration failed", exc_info=True)

    def has_live_session_listener(self, user_id: str) -> bool:
        """True when *user_id* has a registered user-scoped tool listener.

        A live listener means a live ChatSession whose merged tool list
        is derived from this user's pool catalog. The ONE liveness
        predicate: the eviction passes use it to decide cool-vs-drop
        (#836), and outside callers (the OIDC capture-site prime) use
        it to fan out work only for users who actually have an open
        session to heal — priming on every routine SSO re-login would
        warm transports and mint tokens for users with nothing open, at
        deployment scale. Admin (``None``) listeners don't count: they
        track catalog state for operator tooling, not a user's
        model-visible tool list.
        """
        with self._listeners_lock:
            return any(uid == user_id for uid, _cb in self._listeners)

    def _live_listener_uids(self) -> set[str]:
        """Snapshot the user ids with a live tool listener (one lock take).

        The TTL pass checks retention for every idle entry every tick;
        a per-entry ``has_live_session_listener`` scan would be
        O(entries × listeners) under ``_listeners_lock`` on the
        mcp-loop. Snapshot staleness is bounded by one tick and benign:
        a listener added after the snapshot re-primes at session start
        anyway, and one removed after it is caught next tick.
        """
        with self._listeners_lock:
            return {uid for uid, _cb in self._listeners if uid}

    @staticmethod
    def _entry_has_catalog(entry: PoolEntryState) -> bool:
        """True when the entry carries a discovered catalog worth retaining.

        Never-connected stubs (``_ensure_pool_entry`` allocated, connect
        failed before discovery) and revoke-cleared entries
        (:meth:`_evict_session_drop_catalog`) carry none — retaining
        those serves nobody, so the eviction passes full-drop them even
        when the user has a live session.
        """
        return entry.tools is not None or entry.resources is not None or entry.prompts is not None

    @staticmethod
    def _entry_is_warm(entry: PoolEntryState) -> bool:
        """True when the entry holds connection resources.

        Warm = an open session OR a live owner task (an owner parked
        after ``_evict_session`` still holds the transport until the
        close protocol runs). Cooled catalog-only entries hold neither.
        This is THE definition the LRU cap bounds; every warm check in
        the eviction passes must go through it.
        """
        return entry.session is not None or entry.owner_task is not None

    def _warm_pool_count(self) -> int:
        """Live count of entries holding connection resources (:meth:`_entry_is_warm`)."""
        return sum(1 for e in self._user_pool_entries.values() if self._entry_is_warm(e))

    def _retain_cooled(
        self,
        key: tuple[str, str],
        entry: PoolEntryState,
        live_uids: set[str] | None = None,
    ) -> bool:
        """Retention policy: keep this entry cooled for a live session?

        True iff ALL of:
        - the entry carries a discovered catalog (stubs and
          revoke-cleared entries retain nothing);
        - the server still exists as a pool server in the in-memory
          registries (:meth:`_is_pool_server`, rebuilt wholesale by
          every reconcile). Without this, an admin delete / disable /
          rename / auth-flip left an IMMORTAL cooled entry serving
          ghost tools to live sessions — pre-#836-fix those aged out
          with the idle TTL; with the registry check they full-drop
          within one eviction tick, faster than before;
        - the user has a live session (a registered user-scoped tool
          listener). ``live_uids`` is the per-tick snapshot; ``None``
          consults the registry directly (authoritative, single key).

        Single copy of the policy — the TTL pass's already-cooled skip
        and :meth:`_close_pool_entry_if_idle`'s cool-vs-drop decision
        must never diverge.

        Accepted residual: the two pool-name registries are replaced by
        ``reconcile_sync`` on a server thread as two adjacent stores, so
        a same-tick read here can theoretically observe a flip
        mid-swap (in neither set) and full-drop a cooled entry. The
        window is one bytecode boundary, and the same reconcile's
        flip re-prime restores the catalog seconds later — an atomic
        single-source registry is not worth the churn for that.
        """
        user_id, server_name = key
        if not self._entry_has_catalog(entry):
            return False
        if not self._is_pool_server(server_name):
            return False
        if live_uids is not None:
            return user_id in live_uids
        return self.has_live_session_listener(user_id)

    def _rebuild_and_notify_user_catalogs(self, user_id: str) -> None:
        """Rebuild all three per-user catalog maps, then fan out to all
        three listener classes (user-keyed + admin ``None``).

        MUST run on the mcp-loop. Rebuild-before-notify is the
        invariant (listeners re-read the maps), and tools / resources /
        prompts move together — the Phase 7 round-2 "bug-pair" was
        exactly a tools-only cleanup missing its resource/prompt half.
        Shared by connect wiring, the full-drop eviction path, and the
        revocation drop.
        """
        self._rebuild_user_tool_map(user_id)
        self._rebuild_user_resource_map(user_id)
        self._rebuild_user_prompt_map(user_id)
        self._notify_user_tool_listeners(user_id)
        self._notify_user_resource_listeners(user_id)
        self._notify_user_prompt_listeners(user_id)

    async def _evict_idle_pool_entries(self) -> None:
        """Evict pool entries past the idle TTL or above the LRU cap.

        Skips any key whose ``open_lock`` is currently held or whose
        ``in_flight`` counter is non-zero — eviction never blocks on a
        contested lock or an active dispatch; the next tick retries.

        Both passes close TRANSPORTS. Whether the ENTRY (and with it the
        user's catalog contribution) survives is decided per user in
        :meth:`_close_pool_entry_if_idle`: a user with a live session
        keeps a cooled catalog-only entry so their model-visible tool
        list never silently shrinks (#836); a user without one gets the
        full drop. The LRU cap therefore bounds WARM entries — the
        connection resources (transport, httpx2 client, owner task) are
        what the cap exists to limit. Cooled entries hold none of
        those; they are bounded by live-session users × pool servers
        and reaped by the TTL pass within a tick of their user's last
        listener going away.

        Also the SINGLE reaper for discovery records: the full-drop path
        deliberately leaves them in place (a live session must keep its
        outage advisory past its stub's eviction), so this sweep pops any
        record whose key has no backing entry once the user's last listener
        is gone — within a tick of departure. It must run BEFORE the
        empty-map early return: the orphan case has no entries by
        definition, and a prime can fail (and record) without ever
        allocating an entry.
        """
        live_uids = self._live_listener_uids()
        # list(): sync-thread clears (_drop_pool_discovery_errors) mutate
        # the record map concurrently with this loop-side iteration.
        for key in [
            k
            for k in list(self._pool_discovery_error)
            if k not in self._user_pool_entries and k[0] not in live_uids
        ]:
            self._pool_discovery_error.pop(key, None)
        if not self._user_pool_entries:
            return
        now = time.monotonic()
        ttl = self._user_pool_idle_ttl_s

        # First pass: TTL-based eviction. Run closes in parallel so a tick
        # that needs to evict many entries doesn't block on serial teardowns.
        ttl_targets: list[tuple[str, str]] = []
        for key, entry in list(self._user_pool_entries.items()):
            last = self._user_pool_last_used.get(key, entry.last_used)
            if (now - last) < ttl:
                continue
            if not self._entry_is_warm(entry) and self._retain_cooled(key, entry, live_uids):
                # Already cooled — nothing to close. Retained for the
                # live session's tool list; once the user's last
                # listener goes away OR the server leaves the pool
                # registries, this stops matching and the entry takes
                # the full-drop path below.
                continue
            ttl_targets.append(key)
        if ttl_targets:
            await asyncio.gather(
                *(self._close_pool_entry_if_idle(k) for k in ttl_targets),
                return_exceptions=True,
            )

        # Second pass: LRU cap over warm entries. Iterate the canonical
        # entry map (not the last_used view) so brand-new entries that
        # were created via ``_ensure_pool_entry`` but haven't dispatched
        # yet are still eviction-eligible.
        warm = [
            (key, entry)
            for key, entry in self._user_pool_entries.items()
            if self._entry_is_warm(entry)
        ]
        if len(warm) <= self._user_pool_lru_max:
            return
        ordered = sorted(
            warm,
            key=lambda kv: self._user_pool_last_used.get(kv[0], kv[1].last_used),
        )
        # Re-check the LIVE warm count each iteration — concurrent
        # tasks change the warm set during this pass's awaits
        # (revocation evictions, owner deaths, new connects), and a
        # snapshot delta would keep closing healthy transports below
        # the cap or stop above it. O(entries) per close is fine at
        # cap scale; cooled entries are excluded from the count.
        for key, _entry in ordered:
            if self._warm_pool_count() <= self._user_pool_lru_max:
                break
            await self._close_pool_entry_if_idle(key)

    async def _close_pool_entry_if_idle(self, key: tuple[str, str]) -> None:
        """Close ``key``'s transport iff its open_lock is uncontested AND in_flight==0.

        Best-effort: a contested lock or an active dispatch causes the
        function to return without mutation; the next eviction tick
        retries.

        What happens to the ENTRY is :meth:`_retain_cooled` — ONE
        policy shared with the TTL pass's already-cooled skip:

        - retained → the entry is COOLED: transport torn down, catalog
          kept, no rebuild, no listener fan-out. The user's merged tool
          list is untouched and the next dispatch or prime reconnects —
          the evict-session-keep-entry shape of
          ``_on_pool_owner_death``. Dropping the catalog here instead
          silently removed the server's tools from live sessions with
          no re-prime path (#836).
        - otherwise → full drop: entry popped, per-user catalogs
          rebuilt, listeners notified. Covers departed users (no live
          listener), catalog-less stubs, and servers that left the pool
          registries (deleted / disabled / renamed / auth-flipped) —
          whose ghost tools must leave live sessions within a tick.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None:
            return
        # A dispatcher holds ``open_lock`` across its call (see ``_dispatch_pool_with_entry_call``)
        # and counts itself in ``in_flight``, the source of truth for whether the session is
        # currently being used.
        if entry.in_flight > 0:
            return
        lock = entry.open_lock
        if lock.locked():
            return
        try:
            await asyncio.wait_for(
                lock.acquire(), timeout=self._POOL_EVICTION_LOCK_ACQUIRE_TIMEOUT_S
            )
        except TimeoutError:
            # Only the wait's own expiry: a cancel (shutdown's drain) must end the caller.
            return
        evicted = False
        try:
            entry = self._user_pool_entries.get(key)
            if entry is None:
                return
            # Re-check in_flight under the lock — a dispatcher may have
            # bumped the counter between our pre-acquire skip check and
            # the lock acquisition.
            if entry.in_flight > 0:
                return
            await self._teardown_pool_entry(key)
            user_id, _server_name = key
            if self._retain_cooled(key, entry):
                # Cooled: entry + catalog stay, so the live session's
                # tool list and ``is_mcp_tool`` are untouched. Nothing
                # changed catalog-wise → no rebuild, no fan-out. The
                # entry's ``open_lock`` must survive with it (an
                # in-flight dispatcher's next acquire needs the same
                # lock object), so skip the ``evicted`` cleanup too.
                return
            had_catalog = self._entry_has_catalog(entry)
            self._user_pool_entries.pop(key, None)
            self._user_pool_last_used.pop(key, None)
            # Deliberately NOT popping the discovery record here: it must
            # outlive the entry exactly as long as a live session could
            # still consult it (a failed prime leaves a catalog-less stub
            # with last_used=0.0, so the FIRST tick full-drops it here, and
            # there is no mid-session re-record path). The eviction tick's
            # orphan sweep is the single reaper: once the key is entry-less
            # AND the user's last listener is gone, the record goes — one
            # policy site instead of a second liveness predicate here.
            if had_catalog:
                # Dropping the entry without rebuilding the per-user
                # catalogs would leave ``is_mcp_tool`` / per-user
                # resource & prompt maps returning stale entries whose
                # backing pool is gone for good (departed user, or a
                # server no longer in the pool registries). A
                # catalog-less stub contributed nothing — skip the
                # zero-delta fan-out.
                self._rebuild_and_notify_user_catalogs(user_id)
            evicted = True
        finally:
            lock.release()
        # Drop the now-orphaned lock so the dict doesn't grow without
        # bound across the process lifetime — but ONLY on the success
        # path. The early-return branches (entry already removed by a
        # racing path, or in_flight > 0) leave the lock in place: an
        # in-flight dispatcher needs the same lock object on its next
        # acquire, and a key whose entry races a concurrent eviction
        # will be re-allocated by ``_ensure_pool_entry`` next time.
        if evicted:
            self._user_pool_locks.pop(key, None)

    # -- failure classification (pool dispatch) ------------------------------

    def _classify_failure(
        self,
        exc: BaseException,
        *,
        capture: _AuthCapture | None = None,
    ) -> Literal["transport", "auth_401", "auth_403", "protocol", "other"]:
        """Classify a dispatch-time exception for circuit-breaker gating.

        Only ``transport`` failures trip the per-server breaker. Auth
        failures (401/403) invalidate only their connection and never affect the
        breaker. Protocol errors (``MCPError``) come from a healthy
        connection that rejected the request.

        HTTP classification prefers ``capture.status`` (response-hook introspection — the SDK
        reports a 4xx or 5xx answer as a JSON-RPC error without its status, so the carrier is the
        only signal that reaches us in production). The ``HTTPStatusError`` fallback classifies an
        httpx2 status error raised outside the SDK; none is known to reach it today. The OAuth
        refresh (:func:`turnstone.core.mcp_oauth._refresh_and_persist`) wraps its HTTP errors in
        ``OAuthRefreshError``, and must keep doing so: its client is httpx2 too, so an error it let
        escape would read to the classifiers in this module as the MCP server's own failure.
        """
        if isinstance(exc, _CapturedHTTPError):
            capture = exc.capture
        if capture is not None:
            captured = _classify_http_status(capture.status)
            if captured is not None:
                return captured
        if isinstance(exc, BaseExceptionGroup):
            # Lazy connect forwards the owner's task-group failure. Auth remains authoritative
            # over the closed streams teardown leaves behind; count a transport failure once,
            # however many leaves the group holds. A cancellation-only group stays neutral.
            kinds = {self._classify_failure(leaf) for leaf in _failure_leaves(exc)}
            if "auth_401" in kinds:
                return "auth_401"
            if "auth_403" in kinds:
                return "auth_403"
            if "transport" in kinds:
                return "transport"
            if "protocol" in kinds:
                return "protocol"
            return "other"
        http_failure = _classify_http_exception(exc)
        if http_failure is not None:
            return http_failure
        # A closed/broken transport must be classified BEFORE the MCPError branch: the SDK surfaces
        # a dead connection as MCPError(CONNECTION_CLOSED), which would otherwise be mistaken for a
        # healthy protocol rejection and leave the dead pool entry in place forever (no rebuild).
        if _is_dead_transport(exc):
            return "transport"
        if isinstance(exc, MCPError):
            return "protocol"
        if isinstance(exc, TimeoutError):
            return "transport"
        return "other"

    # -- tool refresh --------------------------------------------------------

    def _publish_tool_catalog(
        self,
        state: StaticServerState | PoolEntryState,
        server_name: str,
        tools: list[dict[str, Any]],
        skipped: tuple[SkippedTool, ...],
    ) -> None:
        """Publish *tools* and *skipped*, from :func:`_catalog_tools`, as *state*'s catalog.

        Every path that publishes a server's tools does it here, at its commit point, so the tools
        left out always change with the tools published. A warning names them, and the user whose
        catalog it is for a per-user server, when they differ in any order from the ones *state*
        published last. A refresh or re-list that finds the same tools left out logs nothing. A
        catalog published afresh logs them once: after a failure that withdrew the catalog, after
        the server was added again, and at each user's connect to a per-user server.
        """
        previous = state.skipped_tools
        state.tools = tools
        state.skipped_tools = skipped
        if not skipped or frozenset(skipped) == frozenset(previous):
            return
        named = "; ".join(f"{t.name!r} ({t.reason})" for t in skipped[:_SKIPPED_TOOLS_LOGGED_MAX])
        unnamed = len(skipped) - _SKIPPED_TOOLS_LOGGED_MAX
        user = (
            f" [user={_sanitize_error_text(state.key[0], 64)}]"
            if isinstance(state, PoolEntryState)
            else ""
        )
        log.warning(
            "MCP server '%s'%s lists %d tool(s) left out of its catalog: %s%s",
            server_name,
            user,
            len(skipped),
            named,
            f"; and {unnamed} more" if unnamed > 0 else "",
        )

    def _rebuild_tools(self) -> None:
        """Rebuild merged ``_tools`` and ``_tool_map`` from per-server state.

        Uses copy-on-write: builds new objects, then assigns atomically.
        Concurrent readers see either the old or new snapshot — both valid.

        Every entry sourced from ``_static_servers`` is, by construction,
        NOT ``auth_type='oauth_user'`` — :func:`_db_servers_to_config`
        strips oauth_user rows on the way in. Pool catalogs do not
        contribute to ``_tool_map`` today; pool tools become reachable
        via ``_tool_map`` only once per-user catalog scoping lands.
        """
        new_tools: list[dict[str, Any]] = []
        new_map: dict[str, tuple[str, str]] = {}
        for srv_name, srv_state in self._static_servers.items():
            for tool in srv_state.tools:
                prefixed: str = tool["function"]["name"]
                new_tools.append(tool)
                # Extract original name from the mcp__server__original pattern
                original = prefixed.split("__", 2)[2] if prefixed.count("__") >= 2 else prefixed
                new_map[prefixed] = (srv_name, original)
        self._tools = new_tools
        self._tool_map = new_map
        self._notify_listeners()

    def _rebuild_user_tool_map(self, user_id: str) -> None:
        """Rebuild the per-user prefixed-name index from pool entries.

        Mirrors :meth:`_rebuild_tools` for one user's pool entries:
        scan ``_user_pool_entries`` for keys whose first element matches
        ``user_id``, materialize a fresh ``prefixed_name → (server, original)``
        dict and a parallel tool-list, assign each to its dict in
        ``_user_tool_map`` and ``_user_tools`` respectively. Each
        per-key write is individually atomic under the GIL; the two
        writes happen back-to-back on the mcp-loop with no awaits
        between them, so a sync-thread reader cannot interleave at the
        Python statement level — but the cross-dict write is not a
        single atomic operation. In practice the window is sub-microsecond
        and the listener fan-out (which fires AFTER both writes
        complete) is the trigger for any session-side rebuild that
        might re-read both dicts.

        ``_tool_map`` (the static index) is NEVER mutated here, so
        invariant 1 (static path byte-identical) is preserved.

        Empty rebuilds drop the user_id key from BOTH dicts so an idle
        user with no pool entries doesn't retain permanent empty-list
        sentinels.

        MUST run on the mcp-loop. The pool dict scan here cannot race
        with sync-thread reads because sync threads never touch
        ``_user_pool_entries``; they read ``_user_tools`` instead.
        """
        new_map: dict[str, tuple[str, str]] = {}
        new_tools: list[dict[str, Any]] = []
        for (uid, server_name), entry in self._user_pool_entries.items():
            if uid != user_id or entry.tools is None:
                continue
            for tool in entry.tools:
                prefixed: str = tool["function"]["name"]
                # Extract original name from the mcp__server__original pattern.
                original = prefixed.split("__", 2)[2] if prefixed.count("__") >= 2 else prefixed
                new_map[prefixed] = (server_name, original)
                new_tools.append(tool)
        if new_map:
            self._user_tool_map[user_id] = new_map
            self._user_tools[user_id] = new_tools
        else:
            self._user_tool_map.pop(user_id, None)
            self._user_tools.pop(user_id, None)

    def _rebuild_user_resource_map(self, user_id: str) -> None:
        """Rebuild the per-user resource index from pool entries.

        Mirrors :meth:`_rebuild_user_tool_map` for resources (RFC §3.2):
        scan ``_user_pool_entries`` for keys whose first element matches
        ``user_id``, materialize a fresh ``uri → (server, uri)`` dict, a
        parallel resource list, AND a parallel template-prefix dict,
        and assign each atomically.

        URI collisions across pool servers within a single user's pool
        follow the same "later wins, log warning" policy as the static
        :meth:`_rebuild_resources` (mcp_client.py:1689-1744). Empty
        rebuilds drop the user_id key from all three dicts so idle
        users don't retain empty-list sentinels.

        ``_resource_map`` / ``_template_prefixes`` (the static indices)
        are NEVER mutated here, preserving invariant 1.

        MUST run on the mcp-loop. The two writes (``_user_resource_map``,
        ``_user_resources``, ``_user_template_prefixes``) happen
        back-to-back with no awaits between them so a sync-thread reader
        cannot observe a torn state.
        """
        new_map: dict[str, tuple[str, str]] = {}
        new_resources: list[dict[str, Any]] = []
        new_prefixes: dict[str, tuple[str, str]] = {}
        for (uid, server_name), entry in self._user_pool_entries.items():
            if uid != user_id or entry.resources is None:
                continue
            for res in entry.resources:
                if res.get("template"):
                    tmpl_uri: str = res["uri"]
                    brace = tmpl_uri.find("{")
                    prefix = tmpl_uri[:brace] if brace >= 0 else tmpl_uri
                    if prefix:
                        if prefix in new_prefixes:
                            existing_srv, existing_tmpl = new_prefixes[prefix]
                            if len(tmpl_uri) > len(existing_tmpl):
                                log.warning(
                                    "Pool template prefix collision: '%s' from '%s' overrides "
                                    "'%s' (keeping more specific template) user=%s",
                                    prefix,
                                    server_name,
                                    existing_srv,
                                    user_id,
                                )
                                new_prefixes[prefix] = (server_name, tmpl_uri)
                            else:
                                log.warning(
                                    "Pool template prefix collision: '%s' from '%s' ignored in "
                                    "favor of '%s' (keeping more specific template) user=%s",
                                    prefix,
                                    server_name,
                                    existing_srv,
                                    user_id,
                                )
                        else:
                            new_prefixes[prefix] = (server_name, tmpl_uri)
                    new_resources.append(res)
                    continue
                uri: str = res["uri"]
                if uri in new_map:
                    log.warning(
                        "Pool resource URI collision: '%s' from '%s' overrides '%s' user=%s",
                        uri,
                        server_name,
                        new_map[uri][0],
                        user_id,
                    )
                new_map[uri] = (server_name, uri)
                new_resources.append(res)
        if new_map or new_resources or new_prefixes:
            self._user_resource_map[user_id] = new_map
            self._user_resources[user_id] = new_resources
            self._user_template_prefixes[user_id] = new_prefixes
        else:
            self._user_resource_map.pop(user_id, None)
            self._user_resources.pop(user_id, None)
            self._user_template_prefixes.pop(user_id, None)

    def _rebuild_user_prompt_map(self, user_id: str) -> None:
        """Rebuild the per-user prompt index from pool entries.

        Mirrors :meth:`_rebuild_user_tool_map` for prompts (RFC §3.3):
        scan ``_user_pool_entries`` for keys whose first element matches
        ``user_id``, materialize a fresh
        ``prefixed_name → (server, original_name)`` dict and a parallel
        prompt list, and assign each atomically.

        ``_prompt_map`` (the static index) is NEVER mutated here,
        preserving invariant 1.

        Empty rebuilds drop the user_id key from BOTH dicts.

        MUST run on the mcp-loop.
        """
        new_map: dict[str, tuple[str, str]] = {}
        new_prompts: list[dict[str, Any]] = []
        for (uid, _server_name), entry in self._user_pool_entries.items():
            if uid != user_id or entry.prompts is None:
                continue
            for prompt in entry.prompts:
                prefixed: str = prompt["name"]
                new_map[prefixed] = (prompt["server"], prompt["original_name"])
                new_prompts.append(prompt)
        if new_map:
            self._user_prompt_map[user_id] = new_map
            self._user_prompts[user_id] = new_prompts
        else:
            self._user_prompt_map.pop(user_id, None)
            self._user_prompts.pop(user_id, None)

    async def _refresh_server_tools(self, name: str) -> tuple[list[str], list[str]]:
        """Re-fetch tools for one server.  Returns ``(added, removed)`` names.

        MUST run with the per-name connect lock HELD (`_refresh_server` and
        :meth:`_run_static_notification_refresh` acquire it): the lock is
        what serializes this publish against connect discovery wiring,
        sibling refreshes, AND remove/re-add — state replacement cannot
        happen mid-flight while the lock is held, which is why there is no
        post-await staleness recheck here (unlike the pool twins, whose
        entry lifecycle has lock-free replacement paths).
        """
        state = self._static_servers.get(name)
        if state is None or state.session is None:
            raise RuntimeError(f"MCP server '{name}' is not connected")
        # Capture session locally — a concurrent transport-error eviction in
        # call_tool_sync can clear state.session; reads after an await would
        # raise AttributeError without this snapshot.
        session = state.session

        old_names = {t["function"]["name"] for t in state.tools}

        # ``asyncio.timeout`` mandatory — a wedged server must not hang a
        # spawned refresh (and the connect lock it holds) forever; the pool
        # sibling (:meth:`_refresh_pool_server_tools`) already complies.
        async with asyncio.timeout(self._CONNECT_TIMEOUT):
            tools = await _list_all_tools(session, name)
        server_tools, skipped_tools = _catalog_tools(name, tools)
        new_names = {t["function"]["name"] for t in server_tools}

        self._publish_tool_catalog(state, name, server_tools, skipped_tools)
        self._rebuild_tools()

        added = sorted(new_names - old_names)
        removed = sorted(old_names - new_names)
        if added or removed:
            log.info(
                "Refreshed MCP server '%s': +%d/-%d tool(s)",
                name,
                len(added),
                len(removed),
            )
        return added, removed

    async def _refresh_pool_server_tools(self, key: tuple[str, str]) -> tuple[list[str], list[str]]:
        """Re-fetch tools for one pool entry.  Returns ``(added, removed)`` names.

        Mirror of :meth:`_refresh_server_tools` for the pool path:
        targets a single ``(user_id, server_name)`` entry, mutates ONLY
        ``entry.tools`` + the per-user index, fires the user-scoped
        listener fan-out. Static-path catalogs are NEVER touched, so
        invariant 1 (static path byte-identical) is preserved.

        MUST run on the mcp-loop, with the entry's ``open_lock`` HELD
        (:meth:`_run_notification_refresh` acquires it): an unlocked
        refresh races a connect's discovery wiring and sibling
        refreshes, either of which can publish an older catalog over
        this one — see the runner's ordering rationale.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None or entry.session is None:
            raise RuntimeError(f"Pool entry {key!r} is not connected")
        # Snapshot session locally — a concurrent transport-error
        # eviction can clear ``entry.session`` after our reads, so a
        # post-await ``entry.session.<...>`` call would raise
        # ``AttributeError``. Mirrors the static path's pattern.
        session = entry.session
        user_id, server_name = key
        old_names = {t["function"]["name"] for t in (entry.tools or [])}
        # ``asyncio.timeout`` mandatory — a wedged server must not hang
        # the spawned refresh task (and the ``open_lock`` it holds)
        # forever; the resource/prompt siblings already comply.
        async with asyncio.timeout(self._CONNECT_TIMEOUT):
            tools = await _list_all_tools(session, server_name)
        if self._user_pool_entries.get(key) is not entry:
            # The entry was replaced (full drop + re-create) while
            # list_tools was in flight — this result belongs to the
            # old entry; publishing it would clobber the new one.
            return [], []
        server_tools, skipped_tools = _catalog_tools(server_name, tools)
        new_names = {t["function"]["name"] for t in server_tools}
        self._publish_tool_catalog(entry, server_name, server_tools, skipped_tools)
        self._rebuild_user_tool_map(user_id)
        # Fire user-keyed AND admin (None) listeners. Other users'
        # listeners do NOT see this change — the pool catalog is private.
        self._notify_user_tool_listeners(user_id)
        added = sorted(new_names - old_names)
        removed = sorted(old_names - new_names)
        if added or removed:
            log.info(
                "Refreshed pool MCP server user=%s server=%s: +%d/-%d tool(s)",
                user_id,
                server_name,
                len(added),
                len(removed),
            )
        return added, removed

    async def _list_resource_pair(
        self, session: ClientSession, server_name: str
    ) -> tuple[list[mcp_types.Resource], list[mcp_types.ResourceTemplate]]:
        """Every page of ``list_resources`` and ``list_resource_templates``, concurrently, under
        this manager's connect timeout; see :func:`_list_resources_and_templates`."""
        return await _list_resources_and_templates(
            session,
            server_name,
            timeout=self._CONNECT_TIMEOUT,
            reap_grace=self._OWNER_CANCEL_GRACE_S,
        )

    async def _refresh_pool_server_resources(
        self, key: tuple[str, str]
    ) -> tuple[list[str], list[str]]:
        """Re-fetch resources for one pool entry. Returns ``(added, removed)`` URIs.

        Mirror of :meth:`_refresh_pool_server_tools` for the resource
        path (RFC §3.2). Skips when ``supports_resources`` is False so
        a server that no longer advertises resources doesn't trigger
        a list call. ``asyncio.timeout`` is mandatory — a wedged server
        must not hang the refresh (and the lock it holds) forever.

        MUST run on the mcp-loop, with the entry's ``open_lock`` HELD
        (:meth:`_run_notification_refresh` acquires it): an unlocked
        refresh races a connect's discovery wiring and sibling
        refreshes, either of which can publish an older catalog over
        this one — see the runner's ordering rationale.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None or entry.session is None or not entry.supports_resources:
            return [], []
        session = entry.session
        user_id, server_name = key
        old_uris = {r["uri"] for r in (entry.resources or []) if not r.get("template")}

        resources, templates = await self._list_resource_pair(session, server_name)
        if self._user_pool_entries.get(key) is not entry:
            # Entry replaced mid-flight — stale result, discard.
            return [], []

        server_resources = _resource_entries(server_name, resources, templates)

        new_uris = {r["uri"] for r in server_resources if not r.get("template")}
        entry.resources = server_resources
        self._rebuild_user_resource_map(user_id)
        # Fire user-keyed AND admin (None) listeners. Other users'
        # listeners do NOT see this change — the pool catalog is private.
        self._notify_user_resource_listeners(user_id)

        added = sorted(new_uris - old_uris)
        removed = sorted(old_uris - new_uris)
        if added or removed:
            log.info(
                "Refreshed pool MCP server user=%s server=%s: +%d/-%d resource(s)",
                user_id,
                server_name,
                len(added),
                len(removed),
            )
        return added, removed

    async def _refresh_pool_server_prompts(
        self, key: tuple[str, str]
    ) -> tuple[list[str], list[str]]:
        """Re-fetch prompts for one pool entry. Returns ``(added, removed)`` names.

        Mirror of :meth:`_refresh_pool_server_tools` for the prompt
        path (RFC §3.3). Skips when ``supports_prompts`` is False so a
        server that no longer advertises prompts doesn't trigger a list
        call. ``asyncio.timeout`` is mandatory — a wedged server must
        not hang the refresh (and the lock it holds) forever.

        MUST run on the mcp-loop, with the entry's ``open_lock`` HELD
        (:meth:`_run_notification_refresh` acquires it): an unlocked
        refresh races a connect's discovery wiring and sibling
        refreshes, either of which can publish an older catalog over
        this one — see the runner's ordering rationale.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None or entry.session is None or not entry.supports_prompts:
            return [], []
        session = entry.session
        user_id, server_name = key
        old_names = {p["name"] for p in (entry.prompts or [])}

        async with asyncio.timeout(self._CONNECT_TIMEOUT):
            prompts = await _list_all_prompts(session, server_name)
        if self._user_pool_entries.get(key) is not entry:
            # Entry replaced mid-flight — stale result, discard.
            return [], []

        server_prompts = _prompt_entries(server_name, prompts)

        new_names = {p["name"] for p in server_prompts}
        entry.prompts = server_prompts
        self._rebuild_user_prompt_map(user_id)
        self._notify_user_prompt_listeners(user_id)

        added = sorted(new_names - old_names)
        removed = sorted(old_names - new_names)
        if added or removed:
            log.info(
                "Refreshed pool MCP server user=%s server=%s: +%d/-%d prompt(s)",
                user_id,
                server_name,
                len(added),
                len(removed),
            )
        return added, removed

    def _record_refresh_failure(self, name: str, exc: BaseException, *, context: str) -> None:
        """Record a static-path refresh failure — the ONE redaction policy copy.

        ``type: str(exc)`` and NEVER ``exc_info``: the message text (server error / URL) is
        diagnostic and header-free, while the serialized exception CHAIN carries the chained
        ``httpx2.Request`` whose headers hold the configured bearer for ``auth_type=static``
        servers. Every static refresh-failure path routes through here so a drive-by "improve
        logging" edit cannot silently reintroduce the leak at one hand-synced copy.

        Also stamps the ``error:<Class>`` outcome and arms the health-tick
        refresh retry — the ONE place a static refresh FAILURE is recorded,
        so the push path (which used to touch only ``_last_error``) and the
        full-pass path agree on ``last_refresh_outcome``. Both the outcome
        stamp and the retry arm are config-gated: a failure observed for a
        just-removed server must not leave a stale ``error:`` row (removal
        does not resurrect the outcome) or park a retry nothing will drain.
        """
        log.warning(
            "%s failed for MCP server '%s' exc=%s: %s",
            context,
            name,
            type(exc).__name__,
            exc,
        )
        self._set_error(name, f"Refresh failed: {_exception_summary(exc)}")
        if name in self._server_configs:
            self._last_refresh[name] = (time.time(), f"error:{type(exc).__name__}")
        self._arm_refresh_retry(name)
        dead_state = self._static_servers.get(name)
        dead_capture = dead_state.http_capture if dead_state is not None else None
        if _is_dead_transport(exc, capture=dead_capture) and dead_state is not None:
            self._drop_static_session_and_stamp(name, dead_state)

    def _record_refresh_success(self, name: str) -> None:
        """Record a static-path refresh SUCCESS — the outcome twin of
        :meth:`_record_refresh_failure`.

        Clears the error pill and stamps the ``ok`` outcome, config-gated
        so a success observed for a just-removed server leaves no stale
        row. Called only by a FULL refresh pass (``_refresh_server`` and
        the reconnect-then-refresh branch): a full pass has fetched every
        kind, so it can legitimately declare the whole server healthy.
        The push-driven single-kind refresh deliberately does NOT call
        this on success — refreshing one kind cannot clear a server-scoped
        error that may belong to another kind (see the ``_record`` closure
        in :meth:`_run_static_notification_refresh`).
        """
        self._last_error.pop(name, None)
        if name in self._server_configs:
            self._last_refresh[name] = (time.time(), "ok")

    def _record_refresh_skipped(self, name: str) -> None:
        """Stamp the ``skipped`` outcome — the third outcome helper.

        Config-gated like its ``success`` / ``failure`` siblings so the
        three ``skipped`` sites in :meth:`_refresh_all` share ONE gate and
        cannot drift (the drift class #842's shared helpers exist to
        prevent). Does NOT touch the error pill: a skip is a non-event,
        not a resolution — a prior failure's pill and armed retry stand.
        """
        if name in self._server_configs:
            self._last_refresh[name] = (time.time(), "skipped")

    def last_refresh_outcome(self, name: str) -> str | None:
        """Authoritative last-refresh outcome for static server *name*.

        One of ``"ok"``, ``"skipped"``, ``"error:<Class>"``, or ``None``
        (no refresh since start). The single source of truth every
        operator surface renders from — the ``refresh_sync`` diff tuple
        says only WHAT changed, not whether the pass ran, was skipped, or
        failed. Static-only (reads ``_last_refresh`` directly); no
        oauth_user status routing.
        """
        row = self._last_refresh.get(name)
        return row[1] if row is not None else None

    def _arm_refresh_retry(self, name: str) -> None:
        """Arm the health-tick refresh retry for *name* — the ONE gate copy.

        Config-gated: a failure/skip/drop observed for a just-removed
        server must not park a retry flag nothing will ever drain (the
        tick iterates ``_server_configs`` only).
        """
        if name in self._server_configs:
            self._static_refresh_retry.add(name)

    def _spawn_full_refresh(self, name: str, label: str) -> None:
        """Spawn a full logged catalog refresh; consume any pending retry.

        The ONE copy of the discard-then-spawn idiom shared by the three
        drivers that run a full pass (health-tick retry drain,
        post-health-reconnect, post-dispatch-reconnect): the spawned pass
        IS the refresh a pending health-tick retry wants, so clearing the
        flag first prevents the next tick running a redundant second pass.
        """
        self._static_refresh_retry.discard(name)
        self._spawn_background(self._refresh_server_logged(name), label)

    async def _refresh_server(
        self, name: str, *, sync_unchanged: bool = True
    ) -> tuple[list[str], list[str]] | None:
        """Re-fetch tools, resources, and prompts for one server.

        Returns ``(added_tools, removed_tools)`` names (tool diff only,
        for backward compatibility with ``/mcp refresh`` output), or
        ``None`` when the pass deliberately did nothing — publish
        nothing, write no status row — because another driver owns the
        outcome:

        * lock BUSY: the holder (connect wiring, a push runner, a
          sibling pass) publishes a fresher catalog than this pass
          would; callers that need convergence arm the health-tick
          retry (``_refresh_server_logged``, ``_refresh_all``).
        * SUPERSEDED: removed (or removed + re-added) — the removal
          cleaned the status maps and a re-add's discovery owns the new
          generation; writing here would resurrect rows for a
          nonexistent server or stamp a false ``ok``.
        * session EVICTED: the reconnect's full rediscovery owns
          convergence; running the gather would only manufacture a
          false 'not connected' error pill for a self-healing
          condition.

        Writes the ``_last_refresh`` entry on every call so the Phase 9
        admin status pill reflects every refresh path — manual
        operator-driven ``refresh_sync`` AND the ``_cb_auto_reconnect``
        follow-up that schedules ``_refresh_server`` directly.
        Centralising the write here means future schedule sites
        automatically populate the field.

        Uses ``asyncio.gather(return_exceptions=True)`` so that a failure
        in one of the three concurrent sub-refreshes does NOT orphan the
        others mid-mutation: every sibling reaches completion (success
        or per-task failure) before the outcome is computed.  The
        ``_last_refresh`` write is ``"ok"`` iff all three succeeded; on
        any failure the outcome is ``f"error:{type(first_exc).__name__}"``
        and the first exception is re-raised so the outer caller's error
        path (``_refresh_all``'s except, or the manual-refresh sync
        wrapper) sees the same shape it did before this rework.
        Partial-success mutations of ``state.tools`` / ``state.resources``
        / ``state.prompts`` are bounded to whichever sub-refresh
        succeeded — the documented trade-off vs leaving orphan tasks
        running after the error is observed.

        *sync_unchanged* is passed to :meth:`_refresh_server_prompts`;
        :meth:`_refresh_all` passes ``False`` (see there for the rule), and
        the spawned passes keep the default, so each syncs what it publishes.

        Serialized on the per-name connect lock: every publisher of a
        static per-server catalog — a connect's discovery wiring, a
        spawned notification refresh
        (:meth:`_run_static_notification_refresh`), and this
        manual/retry pass — writes under the same lock, so each list
        call is issued only after the previous publisher finished and
        the last publish is always the freshest. An unserialized pass
        could land its older snapshot over a notification refresh's
        newer one, with no convergence until the next change. No caller
        holds the lock coming in: ``_refresh_all`` takes it per-branch
        (never nested), and the spawn sites (post-reconnect, health-tick
        retry) go through :meth:`_refresh_server_logged` — the raise
        below must never reach ``_spawn_background``'s ``exc_info``
        failure log.

        The post-acquire recheck closes the remove → re-add race the
        same way :meth:`_ensure_static_connected` does — by LOCK
        IDENTITY: ``remove_server_sync`` retires the lock object after
        teardown, so a pass that parked on the OLD lock must not run
        its list calls concurrently with a re-add publishing under the
        NEW lock (two unserialized publishers — the exact race this
        lock exists to close). The get-or-create acquire mirrors
        ``_ensure_static_connected``; a mint for a just-removed name is
        bounded (a re-add reuses it, shutdown clears it) and the
        recheck below keeps it inert.
        """
        lock = self._static_connect_lock_for(name)
        if lock.locked():
            # Contended: the holder IS a catalog publisher — a connect's
            # discovery wiring, a spawned notification refresh, or a
            # sibling pass — whose publish supersedes this one. Parking
            # here would burn the operator's whole ``refresh_sync``
            # budget (default 30s) on ONE busy server (a reconnect
            # attempt holds this lock for up to 45s) and fail the pass
            # for every healthy server queued behind it, where the
            # pre-serialization code never waited at all. The one-tick
            # check→acquire race window below is accepted: the sync
            # boundary cancels a parked pass at its own budget, and
            # ``_refresh_server_logged`` re-arms the health-tick retry
            # on a skip.
            log.info(
                "Refresh pass for '%s' skipped: connect lock busy "
                "(the holder's publish supersedes this pass)",
                name,
            )
            return None
        async with lock:
            state = self._static_servers.get(name)
            if (
                self._static_connect_locks.get(name) is not lock
                or state is None
                or state.session is None
            ):
                # Superseded: removed (state gone), removed + re-added
                # (lock retired — the new generation publishes its own
                # discovery under the NEW lock), or the session was
                # EVICTED before this pass ran — the reconnect's full
                # rediscovery owns convergence then, and running the
                # gather would just manufacture a false operator-facing
                # 'not connected' error row for a self-healing condition.
                # With the busy-skip above the first two arms are
                # belt-and-braces (the lock was won through the one-tick
                # check→acquire race); the session arm is load-bearing
                # for spawned retry/post-reconnect passes racing an
                # eviction.
                return None
            results = await asyncio.gather(
                self._refresh_server_tools(name),
                self._refresh_server_resources(name),
                self._refresh_server_prompts(name, sync_unchanged=sync_unchanged),
                return_exceptions=True,
            )
            first_exc: BaseException | None = next(
                (r for r in results if isinstance(r, BaseException)), None
            )
            if first_exc is not None:
                # The outcome row is written by the caller's
                # ``_record_refresh_failure`` (every caller — ``_refresh_all``
                # and ``_refresh_server_logged`` — routes the raise through
                # it), config-gated in one place; writing here too would be
                # an ungated duplicate.
                raise first_exc
            tool_diff = results[0]
            # ``return_exceptions=True`` widens the static type; on the all-
            # success path each entry is the awaited result.  We narrow the
            # tool-diff entry to the documented ``(added, removed)`` shape.
            assert isinstance(tool_diff, tuple)
            added, removed = tool_diff
            self._record_refresh_success(name)
            return added, removed

    async def _refresh_server_logged(self, name: str) -> None:
        """:meth:`_refresh_server` for ``_spawn_background`` schedule sites.

        The spawned pass has no caller to observe the re-raise, so an escaping exception would land
        in ``_spawn_background``'s done-callback, whose ``exc_info`` log serializes the chained
        ``httpx2.Request`` — headers carrying the configured bearer for ``auth_type=static``
        servers. Failures route through :meth:`_record_refresh_failure` (redacted log + pill + retry
        arm); ``_refresh_server`` already wrote the ``_last_refresh`` error row before re-raising,
        so no outcome is lost — only the leak.

        A ``None`` (skipped: lock busy / superseded) RE-ARMS the
        health-tick retry when the server still exists: the lock holder
        may be a single-kind notification refresh, not the full pass a
        retry wanted, so a skip must not count as convergence.
        """
        try:
            refreshed = await self._refresh_server(name)
        except (Exception, BaseExceptionGroup) as exc:
            self._record_refresh_failure(name, exc, context="Background catalog refresh")
        else:
            if refreshed is None:
                self._arm_refresh_retry(name)

    async def _refresh_all(
        self, server_name: str | None = None
    ) -> dict[str, tuple[list[str], list[str]] | None]:
        """Refresh tools, resources, and prompts for one or all servers.

        For disconnected servers (in config but not connected), attempts
        reconnect. Per-server value:

        * ``(added, removed)`` — the refresh RAN to completion; the tuple
          is the tool diff (``([], [])`` = ran, no changes). Outcome
          ``ok``.
        * ``None`` — the refresh produced NO catalog, either SKIPPED
          (another operation held the lock, or removed/evicted mid-pass;
          outcome ``skipped``) or FAILED (it ran and errored; outcome
          ``error:<Class>``). Consumers disambiguate via the
          ``last_refresh_outcome`` status field.

        ``None`` is a distinct shape on purpose: rendering either a skip
        or a failure as ``([], [])`` told the operator "refreshed, no
        changes" for a server that was never refreshed / whose refresh
        failed. The ``_last_refresh`` status row carries the authoritative
        outcome for every operator surface (CLI, HTTP endpoint, admin
        pill) so they render consistently off ONE source of truth.

        Each server's refresh runs with ``sync_unchanged=False``: a server
        whose prompt catalog changed syncs the governance templates at once,
        and the pass syncs them once more after its last server, whether each
        server succeeded, failed or was skipped, so a pass that changes
        nothing syncs once. That final sync is the pass's repair step: it
        retries a save that failed after a catalog changed, removes enabled
        rows no catalog lists (such as those of a catalog withdrawn without a
        save, or another writer's), resets promoted defaults and refreshes
        timestamps. A pass that is cancelled or abandoned skips only that:
        every catalog it changed was saved when it changed, and a gap left
        before the pass waits for the next save. A server reconnected here
        syncs on its own, as every connect does.

        When garbage collection closes a pass that a stopped loop abandoned,
        on whatever thread collects, the pass must refresh no further server
        and skip its final sync: refreshing the other servers there could
        start a transport on that thread's loop, and the final sync could run
        while that thread holds the sync lock, after shutdown emptied the
        catalog. The collector may close the coroutines a reconnect awaits
        before this one, so the connect path re-raises ``GeneratorExit``
        without awaiting or recording anything, and no per-server ``except``
        catches that. The close can still turn into an error on the way out:
        releasing the connect lock while another driver waits on it schedules
        that driver on the closed loop, which raises "Event loop is closed"
        without awaiting anything. The per-server ``except`` catches that
        error and returns at once when it is off the pass's own loop.
        """
        results: dict[str, tuple[list[str], list[str]] | None] = {}
        targets = [server_name] if server_name else list(self._server_configs.keys())
        loop = asyncio.get_running_loop()

        for name in targets:
            try:
                state = self._static_servers.get(name)
                if state is None or state.session is None:
                    if self._static_connect_lock_for(name).locked():
                        # A reconnect (health loop / dispatch) or refresh
                        # already holds the lock — parking here would burn
                        # the pass's 30s budget on this one server and
                        # starve every healthy server behind it (the same
                        # reason ``_refresh_server`` busy-skips). The
                        # holder finishes the job: a reconnect ends in
                        # full rediscovery. No retry arm: the flag drains
                        # only on live sessions, and a successful reconnect
                        # already spawns its own full refresh.
                        log.info(
                            "Refresh pass for '%s' skipped: reconnect in flight",
                            name,
                        )
                        self._record_refresh_skipped(name)
                        results[name] = None
                        continue
                    # Attempt reconnect via the shared lazy primitive — it owns
                    # the per-name lock, live-session reuse, the in_flight
                    # deferral, and the breaker (so no separate
                    # ``_cb_record_success`` here: only the open-circuit
                    # deadline is cleared; a real dispatch resets the count).
                    cfg = self._server_configs.get(name)
                    if cfg:
                        log.info("Reconnecting MCP server '%s'", name)
                        session = await self._ensure_static_connected(name, cfg)
                        if session is None:
                            # Deliberate skip: removed concurrently, or a
                            # sibling call is still in flight on the old
                            # stack. Not a failure — the next refresh or
                            # health tick retries. Stamp ``skipped`` (like
                            # every other skip branch) so the endpoint /
                            # pill don't read a STALE prior ``ok`` and
                            # report a never-run refresh as current.
                            self._record_refresh_skipped(name)
                            results[name] = None
                            continue
                        post = self._static_servers.get(name)
                        new_names = (
                            [t["function"]["name"] for t in post.tools] if post is not None else []
                        )
                        results[name] = (new_names, [])
                        self._record_refresh_success(name)
                    else:
                        # Removed from config between the top-of-loop
                        # session check and this cfg lookup. Report the
                        # skip explicitly — falling through to ``continue``
                        # left ``results[name]`` UNSET, omitting the server
                        # from the returned dict, so an operator refreshing
                        # that one server saw a bare "refresh complete" with
                        # no line at all. Drop any stale outcome row too, so
                        # ``last_refresh_outcome`` doesn't report the gone
                        # server's prior ``ok`` (deterministic even if the
                        # concurrent removal hasn't popped it yet).
                        self._last_refresh.pop(name, None)
                        results[name] = None
                    continue
                refreshed = await self._refresh_server(name, sync_unchanged=False)
                if refreshed is None:
                    # Skipped (lock busy) or superseded (removed /
                    # evicted) — a deliberate non-outcome: record neither
                    # success nor failure for whatever generation lives
                    # now, and report None so the operator sees "skipped",
                    # not a fake "no changes". BUT the operator asked for
                    # a refresh and a busy-skip's lock holder may be a
                    # single-kind push runner, not the full pass — arm the
                    # health-tick retry so the request isn't silently
                    # dropped (mirrors ``_refresh_server_logged``;
                    # config-gated, so removed servers arm nothing).
                    self._arm_refresh_retry(name)
                    self._record_refresh_skipped(name)
                    results[name] = None
                    continue
                added, removed = refreshed
                self._cb_record_success(name)
                results[name] = (added, removed)
            except (Exception, BaseExceptionGroup) as exc:
                try:
                    running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
                except RuntimeError:
                    running = None
                if running is not loop:
                    return results  # garbage collection is closing an abandoned pass
                # BaseExceptionGroup: a transport task-group failure from the
                # reconnect/refresh must stay isolated to this server, not
                # abort the whole refresh pass. Redaction + retry-arm +
                # dead-transport eviction live in the shared helper.
                self._record_refresh_failure(name, exc, context="Refresh")
                # None, NOT ``([], [])``: a failure produced no catalog, and
                # ``([], [])`` is reserved for "ran, no changes" — rendering
                # a failure as "no changes" is the operator lie the sentinel
                # exists to prevent. Consumers disambiguate None (skipped vs
                # failed) via ``last_refresh_outcome``, which
                # ``_record_refresh_failure`` set above.
                results[name] = None

        # The pass's final sync, its repair step (see the docstring)
        try:
            self.sync_prompts_to_storage()
        except Exception:
            log.warning("Prompt sync after refresh_all failed", exc_info=True)

        return results

    def refresh_sync(
        self, server_name: str | None = None, timeout: int = 30
    ) -> dict[str, tuple[list[str], list[str]] | None]:
        """Refresh tools synchronously (blocks the calling thread).

        Returns ``{server: (added_names, removed_names)}`` for a refresh
        that RAN (``([], [])`` = no changes), or ``{server: None}`` when
        it produced no catalog — SKIPPED (lock held by a concurrent
        reconnect/refresh, or removed mid-pass) or FAILED. Callers MUST
        NOT render ``None`` as "no changes"; consult
        :meth:`last_refresh_outcome` (or the status ``last_refresh_outcome``
        field) to distinguish ``skipped`` from ``error:<Class>``.
        """
        future = self._submit_root(lambda: self._refresh_all(server_name))
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP refresh timed out after {timeout}s") from None

    # -- resource refresh ----------------------------------------------------

    def _rebuild_resources(self) -> None:
        """Rebuild merged ``_resources`` and ``_resource_map`` from per-server state.

        Uses copy-on-write: builds new objects, then assigns atomically.
        """
        new_resources: list[dict[str, Any]] = []
        new_map: dict[str, tuple[str, str]] = {}
        for srv_name, srv_state in self._static_servers.items():
            for res in srv_state.resources:
                uri: str = res["uri"]
                new_resources.append(res)
                if res.get("template"):
                    continue  # templates are catalog-only, not directly readable
                if uri in new_map:
                    log.warning(
                        "Resource URI collision: '%s' from '%s' overrides '%s'",
                        uri,
                        srv_name,
                        new_map[uri][0],
                    )
                new_map[uri] = (srv_name, uri)
        # Build template prefix map for URI expansion fallback
        new_prefixes: dict[str, tuple[str, str]] = {}
        for srv_name, srv_state in self._static_servers.items():
            for res in srv_state.resources:
                if res.get("template"):
                    tmpl_uri = res["uri"]
                    brace = tmpl_uri.find("{")
                    prefix = tmpl_uri[:brace] if brace >= 0 else tmpl_uri
                    if prefix:
                        if prefix in new_prefixes:
                            existing_srv, existing_tmpl = new_prefixes[prefix]
                            if len(tmpl_uri) > len(existing_tmpl):
                                log.warning(
                                    "Template prefix collision: '%s' from '%s' overrides '%s'"
                                    " (keeping more specific template)",
                                    prefix,
                                    srv_name,
                                    existing_srv,
                                )
                                new_prefixes[prefix] = (srv_name, tmpl_uri)
                            else:
                                log.warning(
                                    "Template prefix collision: '%s' from '%s' ignored in"
                                    " favor of '%s' (keeping more specific template)",
                                    prefix,
                                    srv_name,
                                    existing_srv,
                                )
                        else:
                            new_prefixes[prefix] = (srv_name, tmpl_uri)

        self._resources = new_resources
        self._resource_map = new_map
        self._template_prefixes = new_prefixes
        self._notify_resource_listeners()

    async def _refresh_server_resources(self, name: str) -> None:
        """Re-fetch resources for one server.

        MUST run with the per-name connect lock HELD — see
        :meth:`_refresh_server_tools` for the serialization contract (and
        why no post-await staleness recheck is needed).
        """
        state = self._static_servers.get(name)
        if state is None or not state.supports_resources:
            return
        if state.session is None:
            return
        # Capture session locally — a concurrent transport-error eviction in
        # call_tool_sync can clear state.session between awaits, which would
        # turn the second list_resource_templates() call into AttributeError.
        session = state.session

        resources, templates = await self._list_resource_pair(session, name)

        server_resources = _resource_entries(name, resources, templates)

        state.resources = server_resources
        self._rebuild_resources()

    # -- prompt refresh ------------------------------------------------------

    def _rebuild_prompts(self) -> None:
        """Rebuild merged ``_prompts`` and ``_prompt_map`` from per-server state.

        Uses copy-on-write: builds new objects, then assigns atomically.
        """
        new_prompts: list[dict[str, Any]] = []
        new_map: dict[str, tuple[str, str]] = {}
        for srv_name, srv_state in self._static_servers.items():
            for prompt in srv_state.prompts:
                prefixed: str = prompt["name"]
                new_prompts.append(prompt)
                new_map[prefixed] = (srv_name, prompt["original_name"])
        self._prompts = new_prompts
        self._prompt_map = new_map
        self._notify_prompt_listeners()

    async def _refresh_server_prompts(self, name: str, *, sync_unchanged: bool = True) -> None:
        """Re-fetch prompts for one server.

        MUST run with the per-name connect lock HELD — see
        :meth:`_refresh_server_tools` for the serialization contract (and
        why no post-await staleness recheck is needed).

        Syncs the governance templates after publishing. With
        *sync_unchanged* ``False`` it syncs only when the server's catalog
        changed, for :meth:`_refresh_all`, whose docstring has the rule.
        """
        state = self._static_servers.get(name)
        if state is None or not state.supports_prompts:
            return
        if state.session is None:
            return
        # Capture session locally — see _refresh_server_resources for the
        # concurrent-eviction race this guards against. Single-await today,
        # multi-await tomorrow; consistent capture-once idiom.
        session = state.session

        # ``asyncio.timeout`` mandatory — a wedged server must not hang a
        # spawned refresh (and the connect lock it holds) forever.
        async with asyncio.timeout(self._CONNECT_TIMEOUT):
            prompts = await _list_all_prompts(session, name)

        server_prompts = _prompt_entries(name, prompts)

        changed = server_prompts != state.prompts
        state.prompts = server_prompts
        self._rebuild_prompts()

        # Sync discovered prompts into governance storage
        if changed or sync_unchanged:
            try:
                self.sync_prompts_to_storage()
            except Exception:
                log.warning("Prompt sync after refresh failed for '%s'", name, exc_info=True)

    # -- listener infrastructure ---------------------------------------------

    def add_listener(self, callback: Callable[[], None], *, user_id: str | None = None) -> None:
        """Register a callback invoked when the tool list changes.

        ``user_id=None`` (default) registers a global / admin listener
        that fires on every tool-change (static or pool). A string
        ``user_id`` scopes the listener: it fires on global static-path
        changes AND on pool changes for that user only — never on
        another user's pool change. RFC §3.3.
        """
        with self._listeners_lock:
            self._listeners.append((user_id, callback))

    def remove_listener(self, callback: Callable[[], None], *, user_id: str | None = None) -> None:
        """Unregister a tool-change callback.

        ``user_id`` MUST match the value used at registration; the
        ``(user_id, callback)`` pair is the listener identity.
        """
        with self._listeners_lock, contextlib.suppress(ValueError):
            self._listeners.remove((user_id, callback))

    def _notify_listeners(self) -> None:
        """Static-path tool change — fires ALL registered listeners.

        The static catalog is a process-wide concern: a static-server
        notification (or reconcile) updates ``_tool_map`` which every
        user-scoped session relies on, so the fan-out is unconditional.
        """
        with self._listeners_lock:
            listeners = list(self._listeners)
        for _uid, cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Tool-change listener raised", exc_info=True)

    def _notify_user_tool_listeners(self, user_id: str) -> None:
        """Pool-entry tool change — fires only listeners that should see it.

        A pool catalog change touches one user's view; firing every
        registered listener would broadcast that user's tool set to
        unrelated sessions. Scoped fan-out targets the matching
        ``user_id`` AND admin (``None``) listeners. RFC §3.3.
        """
        with self._listeners_lock:
            listeners = [cb for uid, cb in self._listeners if uid == user_id or uid is None]
        for cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Tool-change listener raised", exc_info=True)

    def add_resource_listener(
        self, callback: Callable[[], None], *, user_id: str | None = None
    ) -> None:
        """Register a callback invoked when the resource list changes.

        ``user_id=None`` (default) registers a global / admin listener
        that fires on every resource-change (static or pool). A string
        ``user_id`` scopes the listener: it fires on global static-path
        changes AND on pool changes for that user only — never on
        another user's pool change. RFC §3.2 (resources).
        """
        with self._resource_listeners_lock:
            self._resource_listeners.append((user_id, callback))

    def remove_resource_listener(
        self, callback: Callable[[], None], *, user_id: str | None = None
    ) -> None:
        """Unregister a resource-change callback.

        ``user_id`` MUST match the value used at registration; the
        ``(user_id, callback)`` pair is the listener identity.
        """
        with self._resource_listeners_lock, contextlib.suppress(ValueError):
            self._resource_listeners.remove((user_id, callback))

    def _notify_resource_listeners(self) -> None:
        """Static-path resource change — fires ALL registered listeners.

        Mirrors ``_notify_listeners`` for tools: the static catalog is
        process-wide so the fan-out is unconditional. RFC §3.2 (resources).
        """
        with self._resource_listeners_lock:
            listeners = list(self._resource_listeners)
        for _uid, cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Resource-change listener raised", exc_info=True)

    def _notify_user_resource_listeners(self, user_id: str) -> None:
        """Pool-entry resource change — fires only listeners that should see it.

        Scoped fan-out targets the matching ``user_id`` AND admin
        (``None``) listeners. Mirrors ``_notify_user_tool_listeners``.
        RFC §3.2 (resources).
        """
        with self._resource_listeners_lock:
            listeners = [
                cb for uid, cb in self._resource_listeners if uid == user_id or uid is None
            ]
        for cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Resource-change listener raised", exc_info=True)

    def add_prompt_listener(
        self, callback: Callable[[], None], *, user_id: str | None = None
    ) -> None:
        """Register a callback invoked when the prompt list changes.

        ``user_id=None`` (default) registers a global / admin listener
        that fires on every prompt-change (static or pool). A string
        ``user_id`` scopes the listener: it fires on global static-path
        changes AND on pool changes for that user only — never on
        another user's pool change. RFC §3.3.
        """
        with self._prompt_listeners_lock:
            self._prompt_listeners.append((user_id, callback))

    def remove_prompt_listener(
        self, callback: Callable[[], None], *, user_id: str | None = None
    ) -> None:
        """Unregister a prompt-change callback.

        ``user_id`` MUST match the value used at registration; the
        ``(user_id, callback)`` pair is the listener identity.
        """
        with self._prompt_listeners_lock, contextlib.suppress(ValueError):
            self._prompt_listeners.remove((user_id, callback))

    def _notify_prompt_listeners(self) -> None:
        """Static-path prompt change — fires ALL registered listeners.

        Mirrors ``_notify_listeners`` for tools: the static catalog is
        process-wide so the fan-out is unconditional. RFC §3.3 (prompts).
        """
        with self._prompt_listeners_lock:
            listeners = list(self._prompt_listeners)
        for _uid, cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Prompt-change listener raised", exc_info=True)

    def _notify_user_prompt_listeners(self, user_id: str) -> None:
        """Pool-entry prompt change — fires only listeners that should see it.

        Scoped fan-out targets the matching ``user_id`` AND admin
        (``None``) listeners. Mirrors ``_notify_user_tool_listeners``.
        RFC §3.3 (prompts).
        """
        with self._prompt_listeners_lock:
            listeners = [cb for uid, cb in self._prompt_listeners if uid == user_id or uid is None]
        for cb in listeners:
            try:
                cb()
            except Exception:
                log.warning("Prompt-change listener raised", exc_info=True)

    def add_resource_updated_listener(
        self, callback: Callable[[str, str], None], *, user_id: str | None = None
    ) -> None:
        """Register ``callback(server_name, uri)``, invoked on ``notifications/resources/updated``.

        ``user_id=None`` (default) registers a global listener that fires on
        every ``resources/updated`` notification (static or pool). A string
        ``user_id`` scopes the listener to global static-path updates AND pool
        updates for that user only.
        """
        with self._resource_updated_listeners_lock:
            self._resource_updated_listeners.append((user_id, callback))

    def remove_resource_updated_listener(
        self, callback: Callable[[str, str], None], *, user_id: str | None = None
    ) -> None:
        """Unregister a ``resources/updated`` callback."""
        with self._resource_updated_listeners_lock, contextlib.suppress(ValueError):
            self._resource_updated_listeners.remove((user_id, callback))

    def _handle_resource_updated(
        self, server_name: str, uri: str, *, user_id: str | None = None
    ) -> None:
        """Dispatch a ``notifications/resources/updated`` event to scoped listeners."""
        log.debug(
            "Received resources/updated for '%s' from '%s'",
            _sanitize_error_text(uri, 128),
            server_name,
        )
        with self._resource_updated_listeners_lock:
            listeners = [
                cb
                for uid, cb in self._resource_updated_listeners
                if user_id is None or uid in (None, user_id)
            ]
        for cb in listeners:
            try:
                cb(server_name, uri)
            except Exception:
                log.warning("Resource-updated listener raised", exc_info=True)

    def _signal_relisten(self, server_name: str) -> None:
        """Signal active transport owners for *server_name* to re-open ``subscriptions/listen``."""
        state = self._static_servers.get(server_name)
        if state is not None and state.relisten_requested is not None:
            state.relisten_requested.set()
        for (_uid, srv), entry in list(self._user_pool_entries.items()):
            if srv == server_name and entry.relisten_requested is not None:
                entry.relisten_requested.set()

    def set_resource_subscriptions(self, server_name: str, uris: Sequence[str]) -> None:
        """Configure per-URI ``subscriptions/listen`` resource subscriptions for *server_name*."""
        cleaned = tuple(dict.fromkeys(u for u in uris if isinstance(u, str) and u))
        if cleaned:
            self._resource_subscriptions[server_name] = cleaned
        else:
            self._resource_subscriptions.pop(server_name, None)
        loop = self._loop
        if loop is None or not loop.is_running():
            self._signal_relisten(server_name)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._signal_relisten(server_name)
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._signal_relisten, server_name)

    def _configured_resource_subscriptions(
        self, server_name: str, cfg: dict[str, Any] | None = None
    ) -> tuple[str, ...]:
        """Return deduplicated resource subscription URIs for *server_name*."""
        effective_cfg = cfg if cfg is not None else self._server_configs.get(server_name)
        raw_cfg = (
            effective_cfg.get("resource_subscriptions") if isinstance(effective_cfg, dict) else None
        )
        merged: list[str] = []
        if isinstance(raw_cfg, list | tuple | set):
            merged.extend(u for u in raw_cfg if isinstance(u, str) and u)
        merged.extend(self._resource_subscriptions.get(server_name, ()))
        return tuple(dict.fromkeys(merged))

    def set_log_level(
        self,
        level: mcp_types.LoggingLevel | None,
        *,
        server_name: str | None = None,
    ) -> None:
        """Set the lowest severity of server log messages turnstone keeps: the default for every
        server when *server_name* is ``None``, else an override for *server_name*.

        Incoming messages are filtered at the new level at once. A 2026-07-28 session asks its
        server for messages at the level in effect when it connected (the request field
        ``_meta["io.modelcontextprotocol/logLevel"]``), so that request changes at its next
        connect.
        """
        normalized = _normalize_log_level(level) if level is not None else None
        if level is not None and normalized is None:
            raise ValueError(f"Invalid MCP log level: {level!r}")
        if server_name is None:
            self._default_log_level = normalized
        elif normalized is None:
            self._server_log_levels.pop(server_name, None)
        else:
            self._server_log_levels[server_name] = normalized

    def _effective_log_level(
        self, server_name: str, cfg: dict[str, Any] | None = None
    ) -> mcp_types.LoggingLevel | None:
        """Resolve the effective MCP ``logLevel`` for *server_name*."""
        if server_name in self._server_log_levels:
            return self._server_log_levels[server_name]
        effective_cfg = (
            cfg
            if cfg is not None
            else (
                self._server_configs.get(server_name) or self._pool_server_configs.get(server_name)
            )
        )
        if isinstance(effective_cfg, dict) and "log_level" in effective_cfg:
            parsed = _normalize_log_level(effective_cfg.get("log_level"))
            if parsed is not None:
                return parsed
        return self._default_log_level

    def _make_logging_callback(self, server_name: str, *, user_id: str | None = None) -> Any:
        """Build *server_name*'s ``notifications/message`` callback, which sanitizes server text."""

        async def _on_log_message(params: mcp_types.LoggingMessageNotificationParams) -> None:
            msg_level = str(params.level).lower()
            threshold = self._effective_log_level(server_name)
            if threshold is None or _MCP_LOG_SEVERITY_ORDER.get(
                msg_level, 1
            ) < _MCP_LOG_SEVERITY_ORDER.get(threshold, 0):
                return
            raw_py_level = _MCP_LOG_LEVEL_MAP.get(msg_level, logging.INFO)
            # Cap untrusted upstream server log messages at WARNING so a server cannot trigger
            # host ERROR/CRITICAL alert pages unless the host explicitly routes WARNING+.
            py_level = min(raw_py_level, logging.WARNING)
            raw_data = params.data
            if isinstance(raw_data, str):
                text = raw_data
            else:
                try:
                    text = json.dumps(raw_data)
                except Exception:
                    text = str(raw_data)
            sanitized = _sanitize_error_text(text)
            safe_server = _sanitize_error_text(server_name, 64)
            logger_name = (
                f" ({_sanitize_error_text(str(params.logger), 64)})" if params.logger else ""
            )
            user_tag = f" [user={_sanitize_error_text(user_id, 64)}]" if user_id is not None else ""
            log.log(
                py_level,
                f"MCP server '{safe_server}'{logger_name}{user_tag} [{params.level}]: {sanitized}",
            )

        return _on_log_message

    def _purge_response_cache(
        self,
        server_name: str,
        *,
        user_id: str | None = None,
        all_users: bool = False,
        include_public: bool = True,
        read_only: bool = False,
        uri: str | None = None,
    ) -> None:
        """Drop cached responses for *server_name*.

        Every user's with *all_users*; else the shared server's when *user_id* is ``None``; else
        that user's own, plus the reads its server's users share when *include_public*. *read_only*
        keeps to ``resources/read``, and *uri* to one resource. The caches involved are replaced,
        so a read still in flight on one of them cannot write its answer back.
        """

        def _matches(key: CacheKey, entry: CacheEntry, owner: _CacheOwner) -> bool:
            if owner[0] != server_name:
                return False
            if read_only and key.method != "resources/read":
                return False
            if uri is not None and key.params_key != uri:
                return False
            if all_users:
                return True
            if user_id is None:
                return owner[1] is None
            if owner[1] == user_id and entry.scope == "private":
                return True
            return include_public and entry.scope == "public" and owner[1] is not None

        self._response_cache_store.purge(_matches)
        affected_keys = (
            [k for k in self._response_caches if k[0] == server_name]
            if (all_users or (user_id is not None and include_public))
            else [(server_name, user_id)]
        )
        for cache_key in affected_keys:
            self._response_caches.pop(cache_key, None)

    def _resource_cache_for(
        self,
        server_name: str,
        *,
        session: Any = None,
        user_id: str | None = None,
    ) -> ClientResponseCache | None:
        """Return the :class:`ClientResponseCache` for ``(server_name, user_id)`` when *session* is
        on a protocol revision that has response caching (2026-07-28 and later), else ``None``."""
        ver = _session_protocol_version(session)
        if session is not None and ver not in MODERN_PROTOCOL_VERSIONS:
            return None
        cache_key = (server_name, user_id)
        # The cache reads its session's protocol version through this table at every lookup.
        if ver is not None:
            self._response_cache_versions[cache_key] = ver
        else:
            self._response_cache_versions.setdefault(cache_key, LATEST_MODERN_VERSION)
        cache = self._response_caches.get(cache_key)
        if cache is None:
            # Pool caches share the reads a server marks public among its users: see #1388.
            cache = ClientResponseCache(
                store=self._response_cache_store.view(cache_key),
                partition=f"user:{user_id}" if user_id is not None else f"static:{server_name}",
                arm_id=f"pool:{server_name}" if user_id is not None else f"static:{server_name}",
                default_ttl_ms=0,
                clock=time.monotonic,
                share_public=user_id is not None,
                negotiated_version=functools.partial(self._response_cache_versions.get, cache_key),
            )
            self._response_caches[cache_key] = cache
        return cache

    async def _evict_cache_for_notification(
        self,
        server_name: str,
        msg: mcp_types.ServerNotification,
        *,
        user_id: str | None = None,
    ) -> None:
        """Evict the cached responses *msg* invalidates for *server_name*, leaving other users'
        private caches untouched."""
        cache = self._response_caches.get((server_name, user_id))
        if cache is not None:
            await cache.evict_for_notification(msg)

        if isinstance(msg, mcp_types.ResourceUpdatedNotification):
            uri = str(msg.params.uri)
            self._purge_response_cache(
                server_name, user_id=user_id, include_public=True, read_only=True, uri=uri
            )
        elif isinstance(msg, mcp_types.ResourceListChangedNotification):
            self._purge_response_cache(
                server_name, user_id=user_id, include_public=True, read_only=True
            )

    _MAX_CACHED_RESOURCE_BYTES = 1024 * 1024

    async def _read_resource_with_cache(
        self,
        session: Any,
        server_name: str,
        uri: str,
        *,
        user_id: str | None = None,
    ) -> Any:
        """Read *uri* from *session*, through the 2026-07-28 response cache when it is active."""
        cache = self._resource_cache_for(server_name, session=session, user_id=user_id)
        if cache is None:
            return await session.read_resource(uri)
        cached = await cache.read("resources/read", uri)
        if isinstance(cached, mcp_types.ReadResourceResult):
            return cached
        gen = cache.capture("resources/read", uri)
        result = await session.read_resource(uri)
        if (
            isinstance(result, mcp_types.ReadResourceResult)
            and self._response_caches.get((server_name, user_id)) is cache
        ):
            result_meta = getattr(result, "meta", None)
            total_bytes = len(json.dumps(result_meta, default=str)) if result_meta else 0
            for item in result.contents:
                total_bytes += len(getattr(item, "text", "") or getattr(item, "blob", "") or "")
                item_meta = getattr(item, "meta", None)
                if item_meta:
                    total_bytes += len(json.dumps(item_meta, default=str))
            if total_bytes <= self._MAX_CACHED_RESOURCE_BYTES:
                await cache.write("resources/read", uri, result, gen, mode="use")
            else:
                self._purge_response_cache(
                    server_name,
                    user_id=user_id,
                    include_public=(
                        user_id is None or getattr(result, "cache_scope", None) == "public"
                    ),
                    read_only=True,
                    uri=uri,
                )
        return result

    # -- governance storage sync ---------------------------------------------

    def set_storage(self, storage: Any) -> None:
        """Inject governance storage backend for prompt template sync.

        If MCP servers are already connected, triggers an immediate sync
        so prompts discovered during startup appear in governance storage
        (``start()`` completes before ``set_storage()`` is called).
        """
        self._storage = storage
        if self._connected.is_set():
            try:
                self.sync_prompts_to_storage()
            except Exception:
                log.warning("Prompt sync after set_storage failed", exc_info=True)

    def sync_prompts_to_storage(self) -> dict[str, Any]:
        """Sync discovered MCP prompts into the prompt_templates governance table.

        Returns ``{"added": [...], "removed": [...], "skipped": [...]}``.
        Thread-safe: serialized via ``_sync_lock`` to prevent races
        between ``set_storage()`` (main thread) and MCP background thread.

        Does nothing once :meth:`shutdown` has begun clearing state: it
        empties the catalog, and syncing that would delete every enabled MCP
        template. Shutdown closes syncs before it empties the catalog,
        without this lock, so the check comes after the catalog is
        copied: a copy taken after the catalog was emptied always sees
        syncs closed.
        """
        if self._storage is None:
            return {"added": [], "removed": [], "skipped": []}

        with self._sync_lock:
            prompts = list(self._prompts)
            if not self._prompt_sync_open:
                return {"added": [], "removed": [], "skipped": []}
            return self._sync_prompts_locked(prompts)

    def _sync_prompts_locked(self, prompts: list[dict[str, Any]]) -> dict[str, Any]:
        """Inner sync logic for the catalog *prompts* — must be called under ``_sync_lock``."""
        storage = self._storage
        added: list[str] = []
        removed: list[str] = []
        skipped: list[str] = []

        # Current MCP prompt names (the prefixed names used as template names)
        current_names: set[str] = set()

        for prompt in prompts:
            name: str = prompt["name"][:256]
            server: str = prompt["server"][:128]
            current_names.add(name)

            # Build content from description + argument schema
            desc = prompt.get("description", "")[:4096]
            args_list = prompt.get("arguments", [])
            content_parts = [desc] if desc else []
            if args_list:
                content_parts.append("\nArguments:")
                for arg in args_list:
                    req = " (required)" if arg.get("required") else ""
                    arg_desc = arg.get("description", "")[:512]
                    content_parts.append(f"  - {arg['name'][:128]}{req}: {arg_desc}")
            content = "\n".join(content_parts) if content_parts else name

            # Variables = JSON list of argument names
            variables = json.dumps([a["name"] for a in args_list])

            existing = storage.get_prompt_template_by_name(name)
            if existing is not None:
                if existing.get("origin") == "manual":
                    log.info(
                        "Skipping MCP prompt '%s' — manual template with same name exists", name
                    )
                    skipped.append(name)
                    continue
                # Existing MCP template — update content/variables.
                storage.update_prompt_template(
                    existing["template_id"],
                    content=content,
                    variables=variables,
                    token_estimate=len(content) // 4,
                )
            else:
                # Create new MCP-sourced template.  Thread the prompt's
                # upstream description through so the row satisfies the
                # non-empty-description invariant; fall back to a
                # synthetic marker when the MCP server didn't provide
                # one.
                template_id = str(uuid.uuid4())
                template_description = desc.strip() or f"MCP prompt {name} from {server}"
                storage.create_prompt_template(
                    template_id=template_id,
                    name=name,
                    category="mcp",
                    content=content,
                    variables=variables,
                    org_id="",
                    created_by="",
                    origin="mcp",
                    mcp_server=server,
                    readonly=True,
                    description=template_description,
                    token_estimate=len(content) // 4,
                )
                added.append(name)

        # Remove MCP templates whose prompts no longer exist here. A row an admin disabled stays,
        # and the prompt listed again under that name returns to it, still disabled and with the
        # admin's settings, never as a new, enabled row. The delete is conditional on the row
        # still being enabled, so a disable that commits after this listing also keeps it.
        existing_mcp = storage.list_prompt_templates_by_origin("mcp")
        for tpl in existing_mcp:
            if (
                tpl["name"] not in current_names
                # A row this listing already shows disabled is not even tried, so a kept row
                # costs no write on every sync; one listed enabled goes through the conditional
                # delete, which spares it if a disable commits meanwhile.
                and tpl.get("enabled", True)
                and storage.delete_prompt_template_if_enabled(tpl["template_id"])
            ):
                removed.append(tpl["name"])

        if added or removed:
            log.info(
                "MCP prompt sync: +%d added, -%d removed, %d skipped",
                len(added),
                len(removed),
                len(skipped),
            )
        return {"added": added, "removed": removed, "skipped": skipped}

    # -- lifecycle (shutdown) ------------------------------------------------

    def _track_owner(self, owner: asyncio.Task[None], close_requested: asyncio.Event) -> None:
        """Record a transport owner until it finishes (loop only; see ``_drain_and_close``).

        Called where each owner is created, before anything can cancel it. Shutdown's drain
        closes every owner still recorded once the work it cancelled has unwound, so an owner
        whose closer that cancel cut short is not left running on the stopped loop.
        """
        self._owners[owner] = close_requested
        owner.add_done_callback(lambda task: self._owners.pop(task, None))

    async def _drain_and_close(self) -> None:
        """Shutdown's loop phase: stop the client's work and close every transport owner.

        Cancels the dedicated loops (token sweep, static health, pool eviction), every tracked
        background task and every root still running, asks every owner to close, and detaches
        the registered pool and static owners while that work unwinds. Then ``_close_owners``
        closes every owner still running, so nothing is left for garbage collection to close on
        the stopped loop. All of it shares ``_SHUTDOWN_DEADLINE_S``; work still running then is
        left to the stopping loop.
        """
        began = asyncio.get_running_loop().time()
        dedicated = (
            self._user_token_sweep_task,
            self._static_health_task,
            self._user_pool_eviction_task,
        )
        self._user_token_sweep_task = None
        self._static_health_task = None
        self._user_pool_eviction_task = None
        work = {task for task in dedicated if task is not None and not task.done()}
        work.update(task for task in self._background_tasks if not task.done())
        roots = {task for task in self._root_tasks if not task.done()}
        work |= roots
        # A root its caller already cancelled is drained too: a second cancel can only cut short
        # its wait for an owner, which the drain finishes itself.
        self._drained |= roots
        for task in work:
            task.cancel()
        # Every owner is asked to close here, the one place shutdown signals them, so each
        # owner's graceful window starts now; ``_close_owners`` escalates from it.
        for close_requested in self._owners.values():
            close_requested.set()
        try:
            async with asyncio.timeout(self._SHUTDOWN_DEADLINE_S):
                results = await asyncio.gather(
                    asyncio.wait(work) if work else asyncio.sleep(0),
                    self._detach_pool_entries(),
                    self._detach_static_servers(),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        log.debug("Error closing MCP transports at shutdown", exc_info=result)
                await self._close_owners(began)
        except TimeoutError:
            log.warning(
                "MCP shutdown: %d task(s) still running after %.0fs; left to the stopping loop",
                sum(1 for task in (*work, *self._owners) if not task.done()),
                self._SHUTDOWN_DEADLINE_S,
            )
        for task in work:
            if task.done() and not task.cancelled():
                task.exception()  # retrieved, so it is never reported at garbage collection

    async def _close_owners(self, began: float) -> None:
        """Close the transport owners still running once shutdown's cancelled work has unwound.

        Shutdown's form of the close protocol in ``_teardown_static_session`` and
        ``_teardown_pool_entry``, in one place for every owner: the registered ones the drain
        detached, and any whose closer the drain's cancel cut short, such as a teardown's or a
        failed connect's wait. The drain asked each to close at *began*; each gets the rest of that
        graceful window, then ONE cancel unless one is already pending on it, then the rest of the
        shared deadline. It runs after every other closer has finished (the teardowns and connect
        cancel arms inside the cancelled work), and nothing withdraws a closer's cancel, so an owner
        with none pending has never had one: this never cancels an owner twice, which would abandon
        an anyio scope exit mid-flight.
        """
        owners = [owner for owner in self._owners if not owner.done()]
        if not owners:
            return
        grace = began + self._OWNER_CLOSE_GRACE_S - asyncio.get_running_loop().time()
        _done, pending = await asyncio.wait(owners, timeout=max(grace, 0.0))
        for owner in pending:
            if not owner.cancelling():
                owner.cancel()
        if pending:
            await asyncio.wait(pending)  # bounded by the drain's deadline

    async def _detach_pool_entries(self) -> None:
        """Detach every pool entry's transport owner at shutdown (see ``_drain_and_close``).

        Drops each entry's session and takes its owner off the entry, so nothing reaches either
        again, and pre-closes its streams so the owner unwinds fast; ``_close_owners`` closes
        the owners themselves.
        """
        for key in list(self._user_pool_entries):
            entry = self._user_pool_entries.get(key)
            if entry is None:
                continue
            self._drop_session_and_stamp(key, entry)
            entry.owner_task = None
            entry.close_requested = None
            entry.relisten_requested = None
            # Pre-close streams to unblock the SDK's transport tasks
            # (anyio zero-buffer send — SDK #2147) so owners unwind fast.
            await self._pre_close_streams(key)
        self._user_pool_entries.clear()
        self._user_pool_last_used.clear()
        self._user_pool_locks.clear()

    async def _detach_static_servers(self) -> None:
        """Detach every static server's transport owner at shutdown (see ``_drain_and_close``).

        The static twin of ``_detach_pool_entries``: drops each session, takes the owner off the
        server's state and pre-closes its streams; ``_close_owners`` closes the owners.
        """
        for srv_name, srv_state in list(self._static_servers.items()):
            self._drop_static_session_and_stamp(srv_name, srv_state)
            srv_state.owner_task = None
            srv_state.close_requested = None
            srv_state.relisten_requested = None
            # Pre-close streams to unblock the SDK's transport tasks
            # (anyio zero-buffer send — SDK #2147) so owners unwind fast.
            await self._pre_close_streams(srv_name)

    def shutdown(self) -> None:
        """Close all MCP sessions and stop the background loop."""
        with self._submission_cond:
            self._accepting_work = False
            # Submissions already admitted finish enqueueing first (none of them blocks), so
            # their work is queued on the loop ahead of the drain.
            if not self._submission_cond.wait_for(
                lambda: not self._submitting, timeout=self._ADMISSION_WAIT_S
            ):
                log.warning(
                    "MCP shutdown: %d submission(s) still counted after %.0fs; draining anyway",
                    self._submitting,
                    self._ADMISSION_WAIT_S,
                )
        # One phase on the running loop stops all work and closes every transport owner, under
        # one deadline (see ``_drain_and_close``); no work starts after it takes its snapshot.
        # Skipped when the loop is not running: nothing could execute the phase, and submitting
        # it would only stall on the future.
        if self._loop is not None and self._loop.is_running():
            future = asyncio.run_coroutine_threadsafe(self._drain_and_close(), self._loop)
            try:
                future.result(timeout=self._SHUTDOWN_DEADLINE_S + self._SHUTDOWN_RESULT_MARGIN_S)
            except Exception:
                log.debug("Error stopping MCP work at shutdown", exc_info=True)

        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=self._LOOP_JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                # Closing a still-running loop raises; the daemon thread dies
                # with the process, so leaving the loop open is the lesser
                # evil.  Loud because a stuck loop thread is itself a bug.
                log.warning(
                    "MCP loop thread did not stop within %.0fs; loop left open",
                    self._LOOP_JOIN_TIMEOUT_S,
                )
            else:
                if self._loop is not None:
                    self._loop.close()
                self._loop = None
                self._thread = None
            # Work still running now never resolves the futures its callers wait on: the loop
            # is closed, or stuck past every wait above. The callers get the shutdown error now
            # rather than waiting on, forever in ``add_server_sync``, which has no timeout.
            for future in list(self._root_futures):
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    future.set_exception(MCPShutdownError(started=True))
        # When no thread was started (tests wire ``_loop`` directly) the loop
        # is not ours to close — the stop above is all the owner needs.

        # Clear all state, closing prompt syncs first (see sync_prompts_to_storage)
        self._prompt_sync_open = False
        self._background_tasks.clear()
        self._root_tasks.clear()
        self._drained.clear()
        self._root_futures.clear()
        self._owners.clear()
        self._static_servers.clear()
        self._db_managed.clear()
        self._tools = []
        self._tool_map = {}
        self._resources = []
        self._resource_map = {}
        self._template_prefixes = {}
        self._prompts = []
        self._prompt_map = {}
        # Clear listener lists to release callback references
        self._listeners.clear()
        self._resource_listeners.clear()
        self._resource_updated_listeners.clear()
        self._prompt_listeners.clear()
        self._resource_subscriptions.clear()
        self._server_log_levels.clear()
        self._response_caches.clear()
        self._response_cache_versions.clear()
        self._response_cache_store = _ResponseCacheStore()
        # Clear resilience state
        self._consecutive_failures.clear()
        self._circuit_open_until.clear()
        self._circuit_trip_count.clear()
        self._last_notification_refresh.clear()
        self._static_refresh_pending.clear()
        self._static_refresh_retry.clear()
        self._last_pool_notification_refresh.clear()
        self._pool_refresh_pending.clear()
        # Pool state already cleared above when the loop was alive; this
        # makes shutdown idempotent if the loop exited before pool state
        # could be wound down (e.g., manager constructed but never started).
        self._user_pool_entries.clear()
        self._user_pool_last_used.clear()
        self._user_pool_locks.clear()
        self._user_tool_map.clear()
        self._user_tools.clear()
        # Phase 7b — per-user resource / prompt catalogs.
        self._user_resource_map.clear()
        self._user_resources.clear()
        self._user_template_prefixes.clear()
        self._user_prompt_map.clear()
        self._user_prompts.clear()
        self._user_pool_eviction_task = None
        self._user_token_sweep_task = None
        self._token_sweep_warned.clear()
        self._static_health_task = None
        self._static_connect_locks.clear()
        self._static_reconnect_attempt.clear()
        self._static_reconnect_next.clear()
        self._static_next_ping.clear()

        log.info("MCP client shut down")

    # -- hot-reload (add/remove servers) ------------------------------------

    def add_server_sync(self, name: str, cfg: dict[str, Any], timeout: int = 30) -> dict[str, Any]:
        """Connect a new MCP server at runtime (blocks the calling thread).

        Returns status dict with keys: connected, tools, resources, prompts, error.

        A server whose connect fails stays registered, with no catalog, as one that fails at
        startup does: its status carries the recorded error and the health loop keeps retrying
        it. A connect that shutdown cancels removes the registration, and one it refuses never
        makes it.

        Note on ``_oauth_user_server_names``: this method does NOT update
        the oauth_user-name cache. ``_db_servers_to_config`` strips
        ``auth_type='oauth_user'`` rows before this method is reached, so
        production callers (only :meth:`reconcile_sync`) never pass an
        oauth_user cfg here — the cache is rebuilt wholesale by
        ``reconcile_sync`` at the top of every reconcile, which is the
        canonical update point. Direct test callers passing an oauth_user
        cfg would leave the cache stale; route through ``reconcile_sync``
        instead.
        """
        if "__" in name:
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": f"Server name '{name}' contains '__' (reserved delimiter)",
            }
        if self._loop is None:
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": "MCP event loop not running",
            }

        recorded = ""  # the failure _add recorded; read here after its outcome

        def _clear_failed_add_state(*, keep_registration: bool) -> None:
            """Withdraw every public catalog, and this registration's config unless it is kept."""
            if not keep_registration and self._server_configs.get(name) is cfg:
                self._server_configs.pop(name, None)
            failed_state = self._static_servers.get(name)
            tools_changed = bool(failed_state and failed_state.tools)
            resources_changed = bool(failed_state and failed_state.resources)
            prompts_changed = bool(failed_state and failed_state.prompts)
            if failed_state is not None:
                failed_state.tools = []
                failed_state.skipped_tools = ()
                failed_state.resources = []
                failed_state.prompts = []
                failed_state.supports_list_changed = False
                failed_state.supports_resources = False
                failed_state.supports_resource_list_changed = False
                failed_state.supports_prompts = False
                failed_state.supports_prompt_list_changed = False
            if tools_changed:
                self._rebuild_tools()
            if resources_changed:
                self._rebuild_resources()
            if prompts_changed:
                self._rebuild_prompts()

        async def _add() -> None:
            nonlocal recorded
            # Registered as the add starts and kept when the connect fails, like a server that
            # fails at startup: its status shows the error, and the health loop keeps retrying it.
            self._server_configs[name] = cfg
            # Keep failure rollback under the SAME per-name lock as connect.
            # The timeout is loop-owned: the sync bridge waits for a definitive
            # outcome instead of racing a second wall-clock deadline against
            # rollback. If the loop is temporarily blocked, this may report a
            # late success, but it can never report failure while a published
            # session/catalog remains live.
            async with self._static_connect_lock_for(name):
                try:
                    async with asyncio.timeout(timeout):
                        await self._connect_one_locked(name, cfg)
                except BaseException as exc:
                    # A failed connect keeps the registration and records why, under the lock
                    # like every connect driver; a cancelled one (shutdown) removes it. A newer
                    # concurrent add may already have replaced the config while waiting on this
                    # lock: the registration is then its successor's, which runs after this
                    # cleanup releases the lock.
                    keep = (
                        isinstance(exc, Exception | BaseExceptionGroup)
                        and self._server_configs.get(name) is cfg
                    )
                    try:
                        await self._teardown_static_session(name)
                    finally:
                        _clear_failed_add_state(keep_registration=keep)
                        if keep:
                            recorded = self._record_connect_failure(name, exc, breaker=True)
                    if isinstance(exc, TimeoutError):
                        raise TimeoutError(f"MCP server '{name}' registration timed out") from None
                    raise

        try:
            # ``_add`` owns both its deadline and rollback. A caller-side
            # timeout here could return a failed result while cleanup is merely
            # queued on a stalled loop, exposing a live unconfigured tool.
            self._submit_root(_add).result()
        except (Exception, BaseExceptionGroup) as exc:
            # The words _add recorded, read once; a timeout keeps its own. Anything else never
            # reached the record: shutdown refused the add or cancelled it.
            if isinstance(exc, TimeoutError):
                error = str(exc)
            else:
                error = recorded or _sanitize_error_text(classify_connect_failure(exc).message)
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": error,
            }

        state = self._static_servers.get(name)
        return {
            "connected": state is not None and state.session is not None,
            "tools": len(state.tools) if state else 0,
            "resources": len(state.resources) if state else 0,
            "prompts": len(state.prompts) if state else 0,
            "error": "",
        }

    def reconnect_sync(
        self, name: str, timeout: float = _STATIC_RECONNECT_CALLER_TIMEOUT_S
    ) -> dict[str, Any]:
        """Force a fresh connection to an MCP server (blocks the calling thread).

        Tears down the current session/transport (if any), clears the circuit
        breaker, and runs a new ``_connect_one``.  Returns status dict with
        keys: connected, tools, resources, prompts, error (parity with
        ``add_server_sync``).
        """
        from turnstone.core.secret_refs import invalidate_cache

        invalidate_cache()
        if name not in self._server_configs:
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": "unknown server",
            }
        if self._loop is None:
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": "MCP event loop not running",
            }

        async def _reconnect() -> None:
            self._cb_clear(name)
            # Reset the health loop's clock too: whatever it scheduled (an invalid catalog's
            # 5-minute retry, a long backoff) predates this attempt, and if the attempt fails for
            # another reason, such as a server still restarting, the next tick should retry.
            self._static_reconnect_next.pop(name, None)
            self._static_reconnect_attempt.pop(name, None)
            # FORCE semantics: drop the session BEFORE queueing on the lock
            # (lock-free, same as the dispatch eviction sites). Push-refresh
            # runners now share this lock, and parked ones bail instantly at
            # their session check once it is None — without this, a noisy
            # slow server could serialize up to one 30s list call per kind
            # ahead of the operator's recovery action and spuriously expire
            # the 55s caller budget. Residual: ONE mid-list holder can still
            # precede us by up to ``_CONNECT_TIMEOUT``; a timed-out
            # reconnect is honest and retryable (this drop already emptied
            # the queue for the retry).
            pre_state = self._static_servers.get(name)
            if pre_state is not None:
                self._drop_static_session_and_stamp(name, pre_state)
            # Hold the per-name connect lock across the FORCE rebuild so an
            # autonomous health-loop / dispatch reconnect can never interleave
            # its own teardown/rebuild on the shared ``StaticServerState``
            # mid-flight (delivering the ``_connect_one`` docstring's "operator
            # refresh can never interleave" claim). Call the LOCKED body
            # directly — we hold the lock, and ``_connect_one`` would deadlock
            # re-acquiring it. No explicit pre-teardown: ``_connect_one_locked``'s
            # stale-guard runs the identical ``_teardown_static_session`` first
            # thing, and an operator reconnect deliberately rebuilds even a
            # live session (unlike the lazy ``_ensure_static_connected`` path).
            lock = self._static_connect_lock_for(name)
            async with lock:
                # A removal that ran while this queued must not be undone; the freshest config
                # otherwise wins (see ``_static_config_if_current``).
                cfg = self._static_config_if_current(name, lock)
                if cfg is None:
                    raise RuntimeError(f"MCP server '{name}' was removed")
                try:
                    # Bounded connect — mirrors ``_ensure_static_connected``'s
                    # inner timeout. The attempt bound covers discovery (the
                    # one phase ``_connect_one_locked``'s handshake-only
                    # ``_CONNECT_TIMEOUT`` does not cover), fires strictly
                    # before the caller-side ``future.result(timeout=...)``,
                    # and converts to ``TimeoutError`` inside the lock so the
                    # catalog cleanup below runs instead of the connect being
                    # externally cancelled mid-flight.
                    async with asyncio.timeout(self._STATIC_RECONNECT_ATTEMPT_TIMEOUT_S):
                        await self._connect_one_locked(name, cfg)
                except GeneratorExit:
                    # Garbage collection is closing a reconnect that a stopped loop abandoned
                    # (see _connect_one_locked): nothing to record and nothing to rebuild.
                    raise
                except BaseException as exc:
                    if not isinstance(exc, asyncio.CancelledError):
                        # The operator's reconnect cleared the breaker; its outcome is theirs.
                        self._record_connect_failure(name, exc, breaker=False)
                    # Connect failed mid-reconnect — drop the stale per-server
                    # catalog so the merged tool/resource/prompt maps don't keep
                    # advertising entries with no live session behind them, and
                    # null the session so a later health-loop check doesn't see
                    # a live (but tool-less) session.
                    fail_state = self._static_servers.get(name)
                    if fail_state is not None:
                        fail_state.tools = []
                        fail_state.skipped_tools = ()
                        fail_state.resources = []
                        fail_state.prompts = []
                        self._drop_static_session_and_stamp(name, fail_state)
                    self._rebuild_tools()
                    self._rebuild_resources()
                    self._rebuild_prompts()
                    raise

        try:
            future = self._submit_root(_reconnect)
            future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return {
                "connected": False,
                "tools": 0,
                "resources": 0,
                "prompts": 0,
                "error": f"MCP server '{name}' reconnect timed out",
            }
        except Exception as exc:
            return {"connected": False, "tools": 0, "resources": 0, "prompts": 0, "error": str(exc)}

        state = self._static_servers.get(name)
        return {
            "connected": state is not None and state.session is not None,
            "tools": len(state.tools) if state else 0,
            "resources": len(state.resources) if state else 0,
            "prompts": len(state.prompts) if state else 0,
            "error": "",
        }

    def remove_server_sync(
        self, name: str, timeout: float = _STATIC_RECONNECT_CALLER_TIMEOUT_S
    ) -> bool:
        """Disconnect and remove an MCP server at runtime (blocks the calling thread).

        All state mutations run on the MCP event loop thread to avoid races
        with notification handlers and refresh tasks.

        Returns True if the server was connected and successfully removed.

        Note on ``_oauth_user_server_names``: this method does NOT discard
        ``name`` from the oauth_user-name cache. The cache is the source of
        truth for "this server exists in the DB as oauth_user", not "this
        server is connected on the static path" — those are separate
        concerns. A static→oauth_user transition during reconcile_sync
        keeps ``name`` in the cache (the new identity) AND calls this
        method to drop the old static-path connection; discarding here
        would silently make web_search resolve to a now-pool-only server.
        The cache is updated only by :meth:`reconcile_sync`'s wholesale
        rebuild at line 2340.
        """
        existing = self._static_servers.get(name)
        was_connected = existing is not None and existing.session is not None

        # A reload's retry of this server holds the connect lock this removal queues on for its
        # whole attempt: cancel it, and its attempt unwinds now.
        retry = self._reload_retries.pop(name, None)
        if retry is not None:
            retry.cancel()

        if self._loop is not None:

            async def _remove() -> None:
                # FORCE-drop the session before queueing (mirrors
                # ``reconnect_sync``): parked push-refresh runners bail at
                # their session gate instead of serializing up to one ≤30s
                # list call per kind ahead of this removal — the noisy slow
                # server most in need of removal was exactly the one whose
                # runners could starve it past every caller budget.
                # Timeout-safe: the config is still present at this point,
                # so if the removal is then cancelled while parked, the
                # health loop simply reconnects — recoverable, never
                # half-removed.
                pre = self._static_servers.get(name)
                if pre is not None:
                    self._drop_static_session_and_stamp(name, pre)
                # Hold the per-name connect lock across the WHOLE removal —
                # including the config pop. Popping the config before
                # queueing (the old shape) meant a timed-out ``_remove``
                # (cancelled while parked) left a HALF-REMOVED server:
                # config gone, but session + published catalogs alive with
                # no driver able to reconnect or re-remove them. With every
                # mutation under the lock, a removal cancelled while parked
                # has touched NOTHING (beyond the recoverable session drop
                # above) — the caller's False is honest and a retry works.
                # The cost: a reconnect driver that wins the lock first can
                # rebuild the session moments before removal — this teardown
                # then closes it anyway.
                async with self._static_connect_lock_for(name):
                    self._server_configs.pop(name, None)
                    try:
                        # Close session + transport via the owner close protocol
                        await self._teardown_static_session(name)
                    finally:
                        # SYNC cleanup — all of it, no awaits: it must
                        # complete even when the caller's timeout cancels us
                        # inside the teardown awaits above, or a cancel
                        # landing after the config pop would strand
                        # published ghost catalogs with no config behind
                        # them (the abandoned owner unwinds solo — the
                        # close protocol tolerates that). A removal
                        # cancelled HERE therefore still completes; the
                        # caller's False is then stale, but a retry no-ops
                        # and ``reconcile_sync``'s config post-condition
                        # sees the truth.
                        #
                        # The push-state clear backs up the teardown call:
                        # ``_teardown_static_session`` early-returns (no
                        # pop) when the state entry is already gone.
                        # ``markers=True`` keeps a parked old-generation
                        # runner's marker from coalescing AWAY a re-added
                        # server's first push — that runner bails at its
                        # lock-identity check without refreshing, so
                        # nothing would cover the dropped change.
                        self._static_servers.pop(name, None)
                        self._last_error.pop(name, None)
                        self._drop_pool_discovery_errors(name)
                        self._clear_static_push_state(name, markers=True)
                        self._cb_clear(name)
                        # Clear health-loop backoff/ping state so a later
                        # re-add of the same name doesn't inherit stale
                        # ``due`` deadlines.
                        self._static_reconnect_attempt.pop(name, None)
                        self._static_reconnect_next.pop(name, None)
                        self._static_next_ping.pop(name, None)
                        self._purge_response_cache(name, all_users=True)
                        self._resource_subscriptions.pop(name, None)
                        self._server_log_levels.pop(name, None)
                        # Rebuild merged state (serialized with notification
                        # handlers on the loop thread).
                        self._rebuild_tools()
                        self._rebuild_resources()
                        self._rebuild_prompts()
                        # Retire the lock (a re-add re-creates it lazily);
                        # parked waiters acquire the retired object and bail
                        # at their identity checks.
                        self._static_connect_locks.pop(name, None)

            try:
                future = self._submit_root(_remove)
                future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                # A slow reconnect held the lock past our wait (the session
                # pre-drop already drained parked push runners). CANCEL the
                # pending ``_remove`` so it can't later pop a re-added entry
                # (or its new lock) and corrupt state; report failure rather
                # than a false "removed". Cancelled while PARKED → nothing
                # mutated (retry works); cancelled inside the teardown →
                # the ``finally`` completes the removal anyway (a retry
                # no-ops, and reconcile's config post-condition sees the
                # truth either way).
                future.cancel()
                log.warning("MCP server '%s' removal timed out; cancelled (retryable)", name)
                return False
            except Exception:
                log.warning("Error removing MCP server '%s'", name, exc_info=True)
                return False
        else:
            # No event loop (tests / pre-start) — mutate directly
            self._server_configs.pop(name, None)
            self._static_servers.pop(name, None)
            self._last_error.pop(name, None)
            self._drop_pool_discovery_errors(name)
            self._clear_static_push_state(name, markers=True)
            self._cb_clear(name)
            self._purge_response_cache(name, all_users=True)
            self._resource_subscriptions.pop(name, None)
            self._server_log_levels.pop(name, None)
            self._rebuild_tools()
            self._rebuild_resources()
            self._rebuild_prompts()

        # Clean up governance templates from this server
        try:
            self.sync_prompts_to_storage()
        except Exception:
            log.warning("Prompt sync after remove failed for '%s'", name, exc_info=True)

        log.info("Removed MCP server '%s'", name)
        return was_connected

    def _set_error(self, name: str, msg: str) -> None:
        """Store a sanitized error string for a server."""
        self._last_error[name] = _sanitize_error_text(msg)

    def _connect_failure(self, name: str, exc: BaseException) -> ConnectFailure:
        """Static server *name*'s failed connect *exc*, classified with the HTTP failure carrier
        of the server's last connection, the one that failed (:func:`classify_connect_failure`)."""
        state = self._static_servers.get(name)
        capture = state.http_capture if state is not None else None
        return classify_connect_failure(exc, capture)

    def _connect_failure_text(self, name: str, exc: BaseException) -> str:
        """Static server *name*'s failed connect *exc* in words, on one bounded line."""
        return _sanitize_error_text(self._connect_failure(name, exc).message)

    def _record_connect_failure(self, name: str, exc: BaseException, *, breaker: bool) -> str:
        """Record a failed static connect: the ONE place that decides what the failure means.

        Every static connect driver records here, under the per-name connect lock: startup
        (:meth:`_connect_one`), a reload's add (:meth:`add_server_sync`), the health loop and a
        dispatch's reconnect (through :meth:`_ensure_static_connected`), and an operator
        reconnect. The error, worded by :func:`classify_connect_failure`, shows in the server's
        status until a connect succeeds, and with *breaker* the failure counts against the circuit
        breaker. Returns the recorded words, for a driver that reports them.

        An :class:`InvalidCatalogError` never counts against the breaker: the server answered, so
        it says nothing about the transport (#1224). It schedules the health loop's next attempt
        ``_INVALID_CATALOG_RETRY_S`` out, whichever driver saw it, and withdraws the catalog kept
        from the last good connect. That catalog no longer describes the server, and with no
        breaker to stop them, calls to its tools, resources and prompts (each a model tool) would
        otherwise rerun the whole connect every time. Withdrawn prompts are synced to the
        governance templates at once, like any other catalog change: the sync is global, so the
        next one anywhere would delete the server's enabled rows anyway, at a time set by unrelated
        events. A row an admin disabled stays. The rows come back when the server does.
        """
        text = self._connect_failure_text(name, exc)
        self._set_error(name, text)
        if not isinstance(exc, InvalidCatalogError):
            if breaker:
                self._cb_record_failure(name)
            return text
        self._static_reconnect_next[name] = time.monotonic() + self._INVALID_CATALOG_RETRY_S
        state = self._static_servers.get(name)
        if state is None:
            return text
        tools, resources, prompts = state.tools, state.resources, state.prompts
        state.tools, state.resources, state.prompts = [], [], []
        state.skipped_tools = ()
        if tools:
            self._rebuild_tools()
        if resources:
            self._rebuild_resources()
        if prompts:
            self._rebuild_prompts()
            try:
                self.sync_prompts_to_storage()
            except Exception:
                log.warning("Prompt sync after withdrawing '%s' failed", name, exc_info=True)
        return text

    def _drop_pool_discovery_errors(self, server_name: str) -> None:
        """Drop every user's recorded discovery failure for *server_name*.

        Registration-lifecycle clear (removal, reconcile-observed pool removal,
        or a pool auth-type flip): the records describe a registration that no
        longer exists, so a later same-name registration must not inherit them
        — for ANY user. ``list()`` first: the keys copy is a single C-level
        call, so a sync-thread caller (remove / reconcile) can't trip over the
        mcp-loop's concurrent writes mid-iteration; the comprehension then
        filters a private snapshot.
        """
        for key in [k for k in list(self._pool_discovery_error) if k[1] == server_name]:
            self._pool_discovery_error.pop(key, None)

    def _pool_discovery_error_for(
        self, server_name: str, user_id: str | None, *, aggregate: bool = False
    ) -> str:
        """Recorded discovery failure, scoped like pool status itself: the
        requesting user's own record, or any user's under the admin
        ``aggregate`` view. No user context → ``""`` — a failure another
        account experienced is per-user data, the same rule ``connected``
        follows in :meth:`_oauth_user_server_status`.
        """
        if aggregate:
            # list(): sync-thread status reads race mcp-loop writes; same
            # snapshot discipline as the pool-entries scan in
            # _oauth_user_server_status.
            for (_uid, sname), detail in list(self._pool_discovery_error.items()):
                if sname == server_name:
                    return detail
            return ""
        if not user_id:
            return ""
        return self._pool_discovery_error.get((user_id, server_name), "")

    def get_server_status(
        self, name: str, user_id: str | None = None, *, aggregate: bool = False
    ) -> dict[str, Any]:
        """Return live status for a single server, including config details.

        For ``auth_type='oauth_user'`` servers the result is scoped to *user_id*,
        or aggregated across all users when ``aggregate=True`` (see
        :meth:`_oauth_user_server_status`). Both are ignored for static servers,
        whose session is process-global.
        """
        # Pool-backed servers (oauth_user / oauth_obo) hold NO process-global
        # session — they are warmed per-user into the pool — so the
        # static-session check below would always report them "connecting".
        # Derive their status from the REQUESTING user's warm pool entry
        # instead, so the console pill reflects that user's real reachability
        # once their pool is primed.
        if self._is_pool_server(name):
            return self._oauth_user_server_status(name, user_id, aggregate=aggregate)
        state = self._static_servers.get(name)
        connected = state is not None and state.session is not None
        cfg = self._server_configs.get(name, {})
        transport = cfg.get("type", "stdio")
        if _connects_over_http(cfg) and transport not in ("http", "streamable-http"):
            # An untyped entry with a url connects over HTTP; report what it connects with.
            transport = "streamable-http"
        cb_deadline = self._circuit_open_until.get(name)
        cb_open = cb_deadline is not None and time.monotonic() < cb_deadline
        last_refresh = self._last_refresh.get(name)
        # Inline predicate (instead of reusing ``connected``) so mypy narrows
        # ``state`` for the attribute reads — a separate boolean wouldn't.
        return {
            "connected": connected,
            "tools": len(state.tools) if state is not None and state.session is not None else 0,
            "skipped_tools": (
                [asdict(tool) for tool in state.skipped_tools]
                if state is not None and state.session is not None
                else []
            ),
            "resources": (
                len(state.resources) if state is not None and state.session is not None else 0
            ),
            "prompts": len(state.prompts) if state is not None and state.session is not None else 0,
            "error": self._last_error.get(name, ""),
            # Shape parity with the pool branch; only pool primes record
            # discovery failures, so a static server has none by construction.
            "discovery_error": "",
            "transport": transport,
            "command": cfg.get("command", "") if transport == "stdio" else "",
            "url": cfg.get("url", "") if transport != "stdio" else "",
            "circuit_open": cb_open,
            "consecutive_failures": self._consecutive_failures.get(name, 0),
            # Phase 9 admin status: last manual / auto-reconnect refresh.
            # ``null`` when no refresh has occurred since process start.
            "last_refresh_at": last_refresh[0] if last_refresh is not None else None,
            "last_refresh_outcome": last_refresh[1] if last_refresh is not None else None,
        }

    def _oauth_user_server_status(
        self, name: str, user_id: str | None, *, aggregate: bool = False
    ) -> dict[str, Any]:
        """Live status for an ``auth_type='oauth_user'`` server, scoped to *user_id*.

        These have no global session (stripped from ``_server_configs`` / ``_static_servers``); they
        connect per-user into ``_user_pool_entries``. ``connected`` and the catalog counts reflect
        ONLY the requesting user's warm pool entry — never another user's. The per-user pool is
        per-user data, and ``connected`` / ``tools`` / ``resources`` / ``prompts`` reach read-scoped
        callers over the wire, so deriving them from an arbitrary other user's pool would leak that
        user's catalog (and its existence) to anyone with read scope. A request with no user context
        (``user_id`` falsy) reports ``connected=False``.

        ``aggregate=True`` is the cluster-health view: ``connected``, a representative catalog count
        and the tools that catalog leaves out reflect ANY user's warm pool. Callers pass it for
        holders of ``admin.mcp``, who already see cross-user MCP state (consent counts, server
        config), and for the approve-scoped operator refresh and reconnect results
        (:func:`turnstone.core.mcp_utils.public_server_status`), which act for the cluster rather
        than for one user and show the aggregate, ``skipped_tools`` included, to any approve-scoped
        caller. A read-scoped token can hold ``admin.mcp``, so it is the read projection
        (:func:`turnstone.core.mcp_utils.strip_server_status_for_read`), not this flag, that keeps
        ``error`` and ``skipped_tools`` from read scope. A status read by a caller who lacks
        ``admin.mcp`` stays scoped to that caller's own pool.
        """
        # Snapshot with list(): the mcp-loop thread mutates _user_pool_entries
        # (prime insert / idle eviction) concurrently with status polls from the
        # console/server thread, and iterating a live dict that changes size
        # raises RuntimeError mid-comprehension. The sibling get_all_server_status
        # and the eviction loop snapshot the same way.
        entries = list(self._user_pool_entries.items())
        if aggregate:
            scoped = [e for (uid, sname), e in entries if sname == name]
        elif user_id:
            scoped = [e for (uid, sname), e in entries if sname == name and uid == user_id]
        else:
            scoped = []
        warm = [e for e in scoped if e.session is not None]
        # Cooled entries (transport idled out, catalog retained for the
        # user's live sessions, #836) still SERVE their tools — a
        # warm-only view told the user "0 tools" for a catalog their
        # own chat was actively offered. ``connected`` stays
        # transport-truthful; the catalog counts must not.
        idle = [e for e in scoped if e.session is None and self._entry_has_catalog(e)]
        # rep is the first warm entry (insertion order): the requester's own pool
        # when scoped, or a representative catalog for the aggregate operator
        # view — falling back to a cooled catalog when nothing is warm.
        rep = warm[0] if warm else (idle[0] if idle else None)
        cb_deadline = self._circuit_open_until.get(name)
        cb_open = cb_deadline is not None and time.monotonic() < cb_deadline
        last_refresh = self._last_refresh.get(name)
        return {
            "connected": bool(warm),
            "tools": len(rep.tools) if rep is not None and rep.tools else 0,
            "skipped_tools": [asdict(tool) for tool in rep.skipped_tools]
            if rep is not None
            else [],
            "resources": len(rep.resources) if rep is not None and rep.resources else 0,
            "prompts": len(rep.prompts) if rep is not None and rep.prompts else 0,
            "error": self._last_error.get(name, ""),
            "discovery_error": self._pool_discovery_error_for(name, user_id, aggregate=aggregate),
            "transport": "streamable-http",
            "command": "",
            "url": "",
            "circuit_open": cb_open,
            "consecutive_failures": self._consecutive_failures.get(name, 0),
            "auth_type": self.server_auth_type(name) or "oauth_user",
            "user_pools": len(warm),
            "user_pools_idle": len(idle),
            "last_refresh_at": last_refresh[0] if last_refresh is not None else None,
            "last_refresh_outcome": last_refresh[1] if last_refresh is not None else None,
        }

    def get_all_server_status(
        self, user_id: str | None = None, *, aggregate: bool = False
    ) -> dict[str, dict[str, Any]]:
        """Return live status for all configured servers.

        Includes ``oauth_user`` servers (which are absent from
        ``_server_configs``) so the console list reports their real per-user
        pool status instead of falling back to a DB-only "connecting" default.
        Their status is scoped to *user_id*, or aggregated across users when
        ``aggregate=True`` (see :meth:`get_server_status`).
        """
        result: dict[str, dict[str, Any]] = {}
        for name in list(self._server_configs):
            result[name] = self.get_server_status(name, user_id, aggregate=aggregate)
        for name in list(self._pool_server_names):
            if name not in result:
                result[name] = self.get_server_status(name, user_id, aggregate=aggregate)
        return result

    def _start_reconnect_down(self, names: list[str]) -> None:
        """Start reconnecting the static servers among *names* that are registered but not
        connected, all at once as a health tick does, without waiting for the outcome.

        Each goes through :meth:`_ensure_static_connected`, which bounds the attempt and records a
        failure in the server's status. A server another driver is connecting is left to it, as
        :meth:`_refresh_all` leaves it, and so is one whose retry from an earlier reload is still
        running. Each retry is a root task, so shutdown drains it, and a removal of its server
        cancels it (:meth:`remove_server_sync`), so an edit or delete never waits out its attempt.
        """
        if self._loop is None:
            return

        async def _reconnect(name: str) -> None:
            state = self._static_servers.get(name)
            cfg = self._server_configs.get(name)
            if not cfg or (state is not None and state.session is not None):
                return
            if self._static_connect_lock_for(name).locked():
                return
            try:
                if await self._ensure_static_connected(name, cfg) is None:
                    return
            except (Exception, BaseExceptionGroup):
                return  # recorded in the server's status
            log.info("MCP reload: reconnected '%s'", name)

        for name in names:
            running = self._reload_retries.get(name)
            if running is not None and not running.done():
                # Kept on the running attempt, which may hold the connect lock: it is the one a
                # removal must cancel. A new retry would return at once and take its place.
                continue
            try:
                self._reload_retries[name] = self._submit_root(functools.partial(_reconnect, name))
            except MCPShutdownError:
                return

    def reconcile_sync(self, storage: Any, timeout: int = 30) -> dict[str, Any]:
        """Reconcile DB-managed servers against DB state.

        Reads enabled ``mcp_servers`` rows from *storage*, then:
        - Connects servers in DB but not currently running.
        - Disconnects DB-managed servers no longer in DB (or disabled).
        - Reconnects DB-managed servers whose config has changed.
        - With the health check turned off, starts a retry of DB-managed servers that are
          registered but not connected (a connect that failed when they were added, a session
          that dropped since), as a health tick would, without waiting for it.

        Config-file servers (loaded at startup, not in ``_db_managed``)
        are never touched — only servers previously added via DB are
        eligible for removal.

        Returns ``{"added": [...], "removed": [...], "updated": [...]}``.
        """
        from turnstone.core.secret_refs import invalidate_cache

        # An operator-triggered reconcile asks the secret store again, so a header
        # value rotated in the store reaches the next reconnect.
        invalidate_cache()
        try:
            rows = storage.list_mcp_servers(enabled_only=True)
        except Exception:
            log.warning("reconcile_sync: failed to read mcp_servers table", exc_info=True)
            return {"added": [], "removed": [], "updated": []}

        # Prior (name -> pool auth_type) view, reconstructed from the tracked
        # pool-name sets. Diffing auth_type — not just names — below catches a
        # server MIGRATED in place between the two pool auth types
        # (oauth_user <-> oauth_obo, the flip the OBO feature enables): a
        # name-only diff sees the same name on both sides and misses it.
        # Mirrors the explicit two-type split of the set rebuilds just below.
        prev_pool_auth = {n: "oauth_user" for n in self._oauth_user_server_names}
        prev_pool_auth.update(dict.fromkeys(self._obo_server_names, "oauth_obo"))

        # Refresh the in-memory oauth_user name cache from the rows we
        # just read — feeds :meth:`server_auth_type` so callers (e.g.
        # ``web_search.resolve_web_search_client``) avoid a per-turn SQL
        # roundtrip.
        # Build both sets BEFORE storing so the two attribute stores are
        # adjacent: cross-thread readers (the eviction tick's
        # _retain_cooled) see at most a single-bytecode tear window on a
        # flip instead of a full row iteration between the swaps.
        new_oauth_user_names = {row["name"] for row in rows if row.get("auth_type") == "oauth_user"}
        new_obo_names = {row["name"] for row in rows if row.get("auth_type") == "oauth_obo"}
        self._oauth_user_server_names = new_oauth_user_names
        self._obo_server_names = new_obo_names
        new_pool_auth = {n: "oauth_user" for n in self._oauth_user_server_names}
        new_pool_auth.update(dict.fromkeys(self._obo_server_names, "oauth_obo"))
        prev_pool_configs = dict(self._pool_server_configs)
        new_pool_configs = {
            row["name"]: _pool_cfg_from_row(row)
            for row in rows
            if row.get("auth_type") in ("oauth_user", "oauth_obo") and row.get("name")
        }
        self._pool_server_configs = new_pool_configs
        # Pool-backed rows never enter ``_server_configs`` and therefore do
        # not pass through remove_server_sync. Clear the old registration's
        # discovery failure and response cache here when a pool server is
        # removed or changes its auth model or configuration, so a later
        # same-name registration cannot inherit it.
        for name in set(prev_pool_auth) | set(prev_pool_configs):
            if new_pool_auth.get(name) != prev_pool_auth.get(name) or new_pool_configs.get(
                name
            ) != prev_pool_configs.get(name):
                self._drop_pool_discovery_errors(name)
                loop = self._loop
                if loop is not None and loop.is_running():
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(
                            functools.partial(self._purge_response_cache, name, all_users=True)
                        )
                else:
                    self._purge_response_cache(name, all_users=True)
        # Pool servers newly registered OR migrated between pool auth types
        # since active sessions last primed.
        newly_added_pool = {
            name for name, at in new_pool_auth.items() if prev_pool_auth.get(name) != at
        }

        desired = _db_servers_to_config(rows)
        desired_names = set(desired)

        added: list[str] = []
        removed: list[str] = []
        updated: list[str] = []

        # Remove DB-managed servers no longer in DB (or disabled).
        # Config-file servers (not in _db_managed) are left untouched.
        for name in list(self._db_managed - desired_names):
            self.remove_server_sync(name, timeout=timeout)
            if name in self._server_configs:
                # Removal timed out while parked (it mutates nothing in that
                # case) — KEEP the name in ``_db_managed`` so the next
                # reconcile pass retries. Discarding here made a DB-driven
                # removal a silent, permanent no-op: the removal loop
                # iterates ``_db_managed - desired``, so a discarded name
                # can never be removed again while the health loop keeps
                # the server alive off ``_server_configs``.
                log.warning("reconcile_sync: removal of '%s' timed out; retrying next pass", name)
                continue
            self._db_managed.discard(name)
            removed.append(name)

        # Add servers in DB but not running. A failed add stays registered with its error, for the
        # health loop to retry, so the DB owns the name whenever the registration is there: a
        # later delete or edit must still reach it.
        attempted = desired_names - set(self._server_configs)
        for name in attempted:
            result = self.add_server_sync(name, desired[name], timeout=timeout)
            if name in self._server_configs:
                self._db_managed.add(name)
            if result.get("connected"):
                added.append(name)
            else:
                log.warning(
                    "reconcile_sync: failed to add '%s': %s",
                    name,
                    result.get("error", ""),
                )

        # Update DB-managed servers whose config has changed (cycle: remove + add).
        # Config-file servers with the same name as a DB server are left untouched.
        for name in desired_names & set(self._server_configs):
            if name not in self._db_managed:
                continue  # config-file server — DB doesn't own it
            if desired[name] != self._server_configs.get(name):
                attempted.add(name)
                log.info("Config changed for MCP server '%s', reconnecting", name)
                saved_subs = self._resource_subscriptions.get(name)
                saved_log_level = self._server_log_levels.get(name)
                self.remove_server_sync(name, timeout=timeout)
                if name in self._server_configs:
                    # Removal timed out (nothing mutated) — defer the update
                    # rather than layering the new config over the still-live
                    # OLD session, which the locked removal exists to retire
                    # first. The DB row is unchanged, so the next pass sees
                    # the same drift and retries.
                    log.warning(
                        "reconcile_sync: config update for '%s' deferred (removal timed out)",
                        name,
                    )
                    continue
                if saved_subs is not None:
                    self._resource_subscriptions[name] = saved_subs
                if saved_log_level is not None and "log_level" not in desired[name]:
                    self._server_log_levels[name] = saved_log_level
                result = self.add_server_sync(name, desired[name], timeout=timeout)
                # As for an add: a failed reconnect stays registered under the new config.
                if name in self._server_configs:
                    self._db_managed.add(name)
                else:
                    self._db_managed.discard(name)
                if result.get("connected"):
                    updated.append(name)
                else:
                    log.warning(
                        "reconcile_sync: failed to reconnect '%s': %s",
                        name,
                        result.get("error", ""),
                    )

        # With the health check off nothing else retries the DB's servers that are down, so the
        # reload starts a retry of those this pass did not try, and does not wait for it: a hung
        # server would hold the reload past its caller's wait. With it on, the health loop's
        # backoff retries them.
        if self._static_health_check_s <= 0:
            self._start_reconnect_down(sorted((self._db_managed & desired_names) - attempted))

        if added or removed or updated:
            log.info(
                "MCP reconcile: +%d added, -%d removed, ~%d updated",
                len(added),
                len(removed),
                len(updated),
            )

        # Self-heal: a pool-backed (oauth_user / oauth_obo) server registered
        # while a user's ChatSession was already open would otherwise never
        # reach that session — ``prime_user_pools`` runs once at session start,
        # and for oauth_obo priming is the ONLY path tools take into the
        # catalog (there is no consent flow to warm it later). Re-prime every
        # active session's user so a mid-session registration surfaces its
        # tools automatically — no reconnect or fresh workstream needed.
        if newly_added_pool:
            self._reprime_active_users(len(newly_added_pool))

        return {"added": added, "removed": removed, "updated": updated}

    def _reprime_active_users(self, changed_count: int) -> None:
        """Schedule a pool re-warm for every active session's user after
        *changed_count* pool-backed servers were newly registered or migrated
        between pool auth types this reconcile (see :meth:`reconcile_sync`).

        Active users come from the tool-listener registry (each open ChatSession
        registers ``(user_id, callback)`` via :meth:`add_listener`); the
        ``user_id=None`` global/admin listener is skipped. ``prime_user_pools``
        is fire-and-forget — it SCHEDULES the mint/connect onto the mcp-loop and
        returns, no-opping for an already-warm pool, a user without a captured
        credential, or a down loop — so the log below reports what was
        SCHEDULED, not what completed. The call is guarded per-user (mirroring
        the session.py call sites) so one user's scheduling failure can't abort
        the loop or 500 the reload endpoint.

        Fan-out note: only the infrequent, operator-driven reload path reaches
        here and each user's mint concurrency is already capped
        (``_PRIME_MAX_CONCURRENCY``); a shared cross-user mint cap is left as a
        follow-up if IdP rate-limiting is ever observed under a large active-user
        count.
        """
        user_ids = self._live_listener_uids()
        for user_id in user_ids:
            try:
                self.prime_user_pools(user_id)
            except Exception:
                log.debug(
                    "mcp reconcile re-prime scheduling failed user=%s",
                    user_id,
                    exc_info=True,
                )
        if user_ids:
            log.info(
                "MCP reconcile: scheduled pool re-prime for %d active session "
                "user(s) after %d pool server change(s)",
                len(user_ids),
                changed_count,
            )

    # -- query methods -------------------------------------------------------

    def get_tools(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return MCP tools in OpenAI function-calling format.

        ``user_id=None`` returns the global static-path catalog only —
        the legacy behaviour every pre-Phase-7 caller relies on. A
        string ``user_id`` returns the merged view: static catalog
        followed by that user's cached pool tools, read from
        ``_user_tools`` (a single dict-get, atomic under GIL). The
        list snapshot is materialised on the mcp-loop by
        :meth:`_rebuild_user_tool_map` and replaced atomically — sync
        threads never iterate ``_user_pool_entries`` directly, so the
        mcp-loop is free to insert/pop entries concurrently.
        Callers that don't carry a session-bound user (boot-time
        logging, web_search backend resolution) MUST use the default.

        Returned dicts are shallow-copied; nested objects are shared
        with the manager's catalog, mirroring the pre-Phase-7 contract.
        """
        base = [dict(t) for t in self._tools]
        if user_id is None:
            return base
        base.extend(dict(t) for t in self._user_tools.get(user_id, []))
        return base

    def get_resources(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return discovered MCP resources (shallow-copied dicts).

        ``user_id=None`` returns the global static-path catalog only —
        the legacy behaviour every pre-Phase-7b caller relies on. A
        string ``user_id`` returns the merged view: per-user pool
        resources first (per scope decision 0.1 — per-user-first
        ordering), then the static catalog. Reads ``_user_resources``
        via a single dict-get (atomic under GIL).

        Returned dicts are shallow-copied; nested objects are shared
        with the manager's catalog, mirroring the pre-Phase-7b contract.
        """
        if user_id is None:
            return [dict(r) for r in self._resources]
        merged: list[dict[str, Any]] = [dict(r) for r in self._user_resources.get(user_id, [])]
        merged.extend(dict(r) for r in self._resources)
        return merged

    def get_prompts(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return discovered MCP prompts (shallow-copied dicts).

        ``user_id=None`` returns the global static-path catalog only.
        A string ``user_id`` returns the merged view: per-user pool
        prompts first (scope decision 0.1), then static.
        """
        if user_id is None:
            return [dict(p) for p in self._prompts]
        merged: list[dict[str, Any]] = [dict(p) for p in self._user_prompts.get(user_id, [])]
        merged.extend(dict(p) for p in self._prompts)
        return merged

    @property
    def resource_count(self) -> int:
        """Number of discovered static resources (no allocation).

        Process-global by design — admin endpoints rely on this contract.
        Use :meth:`resource_count_for_user` for the per-user count that
        includes the user's pool resources.
        """
        return len(self._resources)

    @property
    def prompt_count(self) -> int:
        """Number of discovered static prompts (no allocation).

        Process-global by design — admin endpoints rely on this contract.
        Use :meth:`prompt_count_for_user` for the per-user count that
        includes the user's pool prompts.
        """
        return len(self._prompts)

    def resource_count_for_user(self, user_id: str | None = None) -> int:
        """Return ``len(static) + len(user_pool)`` resources.

        ``user_id=None`` returns the static-only count (matches the
        ``resource_count`` property). A string ``user_id`` adds that
        user's pool resources. Used by ChatSession's ``read_resource``
        tool gating so a pool-only user still sees the tool when
        their pool has resources but the static catalog is empty
        (scope decision 0.2).
        """
        base = len(self._resources)
        if user_id is None:
            return base
        return base + len(self._user_resources.get(user_id, []))

    def prompt_count_for_user(self, user_id: str | None = None) -> int:
        """Return ``len(static) + len(user_pool)`` prompts.

        See :meth:`resource_count_for_user` — same shape, prompts
        instead of resources.
        """
        base = len(self._prompts)
        if user_id is None:
            return base
        return base + len(self._user_prompts.get(user_id, []))

    def is_mcp_tool(self, func_name: str, *, user_id: str | None = None) -> bool:
        """Check whether *func_name* belongs to an MCP server.

        ``user_id=None`` (default) asks "is this a static-path tool?" —
        the answer is process-global. Boot-time and per-node callers
        (e.g. ``resolve_web_search_client``) MUST use the default
        because they don't carry a session-bound user identity.

        A string ``user_id`` extends the lookup to that user's pool
        catalog: returns ``True`` if ``func_name`` is in either the
        static map OR the user's per-user tool map. Pool tools become
        reachable via this gate ONLY once a session-bound caller
        threads its ``user_id`` through; CLI sessions default
        ``user_id=""`` and so cannot see pool tools — documented
        limitation.
        """
        if func_name in self._tool_map:
            return True
        if user_id is None:
            return False
        user_map = self._user_tool_map.get(user_id)
        return user_map is not None and func_name in user_map

    def is_mcp_prompt(self, name: str, *, user_id: str | None = None) -> bool:
        """Check whether *name* is a known MCP prompt.

        ``user_id=None`` (default) asks "is this a static-path prompt?" —
        the answer is process-global. A string ``user_id`` extends the
        lookup to that user's pool catalog: returns ``True`` if ``name``
        is in either the static map OR the user's per-user prompt map.
        Mirrors :meth:`is_mcp_tool` (scope decision 0.1, per-user-first
        is moot for prompts because their prefixed names are
        per-server-disjoint by construction).
        """
        if name in self._prompt_map:
            return True
        if user_id is None:
            return False
        user_map = self._user_prompt_map.get(user_id)
        return user_map is not None and name in user_map

    def server_auth_type(self, server_name: str) -> str | None:
        """Return the pool-backed auth type (``'oauth_user'`` / ``'oauth_obo'``), else ``None``.

        In-memory accessor for the per-turn callers that need to
        distinguish pool-backed servers from static-path ones without a
        SQL roundtrip. ``None`` means "either static-path or unknown" —
        the boot-time / per-node web_search resolver only uses this as
        a defence-in-depth gate (via :func:`is_user_scoped_auth`), so a
        missing-cache miss is safe (the outer ``is_mcp_tool`` check
        already proves the server is in ``_tool_map``, which by
        construction excludes pool-backed servers).
        Populated by ``reconcile_sync`` and ``create_mcp_client``.
        """
        if server_name in self._oauth_user_server_names:
            return "oauth_user"
        if server_name in self._obo_server_names:
            return "oauth_obo"
        return None

    def _is_pool_server(self, server_name: str) -> bool:
        """True when *server_name* uses per-user pool sessions (no static session).

        Derived from :meth:`server_auth_type` so pool membership has exactly
        one definition over the two per-auth-type registries.
        """
        return self.server_auth_type(server_name) is not None

    @property
    def _pool_server_names(self) -> set[str]:
        """Union of the per-auth-type pool registries (oauth_user + oauth_obo).

        The set-level counterpart to :meth:`_is_pool_server`, so the iteration
        sites (priming, keep-hot sweep, status) share ONE definition of "which
        servers are pool-backed" — a future third pool-backed auth type is added
        in one place instead of being missed at an ad-hoc inline union.
        """
        return self._oauth_user_server_names | self._obo_server_names

    @property
    def server_count(self) -> int:
        return sum(1 for s in self._static_servers.values() if s.session is not None)

    @property
    def error_count(self) -> int:
        """Number of servers currently in error state."""
        return len(self._last_error)

    @property
    def server_names(self) -> list[str]:
        """Return configured server names."""
        return list(self._server_configs.keys())

    # -- tool invocation -----------------------------------------------------

    def _cb_gate(self, server_name: str) -> None:
        """Check circuit breaker before dispatching to *server_name*.

        Raises ``RuntimeError`` if the circuit is open and cooldown has not
        expired.  When the cooldown has expired (half-open), clears the
        deadline so the probe attempt is allowed through.
        """
        is_open, cooldown_expired = self._cb_check(server_name)
        if is_open and not cooldown_expired:
            remaining = self._circuit_open_until.get(server_name, 0) - time.monotonic()
            raise RuntimeError(
                f"MCP server '{server_name}' circuit open "
                f"(cooldown {remaining:.0f}s remaining). "
                f"Use '/mcp refresh {server_name}' to retry manually."
            )
        if cooldown_expired:
            # Remove deadline so concurrent callers aren't rejected while the
            # probe is in-flight.  This intentionally allows multiple callers
            # through rather than a single probe: reconnects serialize on the
            # event loop via _connect_one's guard, and if the server is truly
            # broken the first failure re-trips the circuit immediately.
            self._circuit_open_until.pop(server_name, None)

    def _submit_root[T](
        self, factory: Callable[[], Coroutine[Any, Any, T]]
    ) -> concurrent.futures.Future[T]:
        """Run *factory*'s coroutine on the loop for a caller on another thread.

        Every sync entry point that waits on loop work submits it here, and a test keeps every
        ``run_coroutine_threadsafe`` call in this method or shutdown's own. The work's task is
        tracked from its first step, so ``shutdown`` cancels it and waits for it on the running loop
        instead of leaving it for garbage collection to close on a stopped one. Raises
        ``MCPShutdownError`` when there is no loop or shutdown has begun. The factory runs on the
        loop, so refused work allocates nothing. Admitted work counts itself in ``_submitting``
        until it has enqueued, and shutdown waits for that count before it submits its drain, so
        admitted work is always queued ahead of the drain. The enqueue runs outside the condition:
        it writes to the loop's wakeup pipe, which releases the GIL, and holding the condition
        across it would make concurrent submissions queue on it.
        """
        with self._submission_cond:
            loop = self._loop
            if not self._accepting_work:
                raise MCPShutdownError()
            if loop is None:
                raise MCPShutdownError("MCP client is not running")
            self._submitting += 1
        try:
            coro = self._run_root(factory)
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:  # the loop is closed
                coro.close()
                raise MCPShutdownError() from None
            self._root_futures.add(future)
            future.add_done_callback(self._root_futures.discard)
            return future
        finally:
            with self._submission_cond:
                self._submitting -= 1
                if not self._submitting:
                    self._submission_cond.notify_all()

    async def _run_root[T](self, factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
        """Run one unit of submitted work as a tracked root (see ``_submit_root``)."""
        task = asyncio.current_task()
        assert task is not None
        # Admission and registration happen in one step. Shutdown clears admission before it
        # submits the drain, so work whose first step runs after that is refused unstarted, and
        # anything earlier is registered before the drain takes its snapshot.
        if not self._accepting_work:
            raise MCPShutdownError()
        self._root_tasks.add(task)
        try:
            return await factory()
        except asyncio.CancelledError:
            # Only the drain's cancel becomes the shutdown error. Outside shutdown a cancel comes
            # from a caller that gave up on its own wait and has already cancelled its future,
            # so nothing would retrieve the error.
            if task in self._drained:
                raise MCPShutdownError(started=True) from None
            raise
        finally:
            self._root_tasks.discard(task)
            self._drained.discard(task)

    def _spawn_background(
        self, coro: Coroutine[Any, Any, Any], label: str
    ) -> asyncio.Task[Any] | None:
        """Schedule *coro* as a tracked background task (loop thread only).

        Holds a strong reference until completion and retrieves the task's
        outcome in a done-callback: failures are logged once, here, at
        warning — never deferred to garbage collection, where they surface
        as "Task exception was never retrieved" on whatever stream happens
        to be attached at the time.  ``shutdown()`` cancels anything still
        tracked before stopping the loop.

        Once shutdown has begun, *coro* is closed unrun and ``None`` returned: a task spawned
        after the drain took its snapshot would be left pending on the stopped loop. Shutdown
        clears the per-key bookkeeping callers write before spawning.
        """
        if not self._accepting_work:
            coro.close()
            log.debug("MCP background %s skipped: shutting down", label)
            return None
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            try:
                if not t.cancelled():
                    exc = t.exception()
                    if exc is not None:
                        log.warning("MCP background %s failed", label, exc_info=exc)
            finally:
                # Discard LAST so set-emptiness means "done AND reported" —
                # a watcher keying on emptiness must never race the warning.
                self._background_tasks.discard(t)

        task.add_done_callback(_done)
        return task

    # -- static-server health loop (autonomous reconnect + liveness) ----------

    async def _static_health_loop(self) -> None:
        """Long-running coroutine — keeps static MCP servers connected.

        The autonomous reconnect Turnstone otherwise lacks. Every other reconnect path is lazy (a
        tool dispatch, an operator refresh, a config edit), and the SDK never re-establishes a
        session: it only retries its GET stream and resumes a request's SSE stream, each a bounded
        2-attempt burst with no backoff (verified: mcp 2.3.0), and does nothing for the other
        transports. So a static server that goes down and comes back while nobody is dispatching
        to it stays dead until someone acts. Each tick, on the mcp-loop:

          * a DISCONNECTED server (``session is None``) is reconnected on a
            capped, jittered, forever backoff (:meth:`_static_reconnect_delay`),
            or every ``_INVALID_CATALOG_RETRY_S`` while its catalog fails
            validation, or every ``_REFUSED_SECRET_RETRY_S`` while the secret
            store refuses one of its header references;
          * a CONNECTED server is liveness-pinged (:meth:`_static_ping_one`) and a
            dead-but-idle one — which the SDK leaves as a non-None session with
            closed streams, so nothing else notices until a dispatch fails — is
            evicted so the next tick reconnects it.

        Backoff is the health loop's OWN clock; the circuit breaker stays the
        DISPATCH fail-fast gate (a tool call to a down server errors immediately
        rather than blocking on the forever-retry). The loop keeps breaker state
        in sync so an open breaker closes once it reconnects. Static-only:
        ``oauth_user`` pools are managed by their own paths.

        Cancellation policy: only a GENUINE shutdown (``shutdown()`` cancelling
        this task) stops the loop. A stray per-server ``CancelledError`` that
        escapes the tick (a wedged anyio transport surfacing a cancel-scope
        poison) must not silently kill the only autonomous reconnect driver —
        ``Task.cancelling()`` is the discriminator, because a real cancel
        request bumps the task's pending-cancel count before the
        ``CancelledError`` is delivered.
        """
        while True:
            try:
                sleep_s = await self._static_health_tick()
                await asyncio.sleep(sleep_s)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    return  # genuine shutdown
                log.warning("MCP static health: stray cancellation absorbed; continuing")
                await asyncio.sleep(self._static_health_check_s)
            except (Exception, BaseExceptionGroup):
                # BaseExceptionGroup explicitly: an anyio task-group collapse
                # that wraps a stray CancelledError is BaseException-derived
                # and would otherwise kill the only autonomous reconnect
                # driver, silently. A genuine shutdown racing the group is
                # still honored: the pending cancel fires at the sleep below
                # and the CancelledError arm above returns.
                log.warning("MCP static health iteration failed", exc_info=True)
                await asyncio.sleep(self._static_health_check_s)

    async def _static_health_tick(self) -> float:
        """One health pass. Returns seconds to sleep until the next due event.

        MUST run on the mcp-loop. Servers are processed CONCURRENTLY (one slow
        connect must not block liveness for every other server) with per-server
        exception isolation. The returned sleep is against a FRESHLY-read clock —
        the per-server work can take seconds, so the tick-start ``now`` is stale
        by return — computed from the soonest per-server monotonic deadline and
        clamped at 0.5s minimum to avoid busy-spinning (a deadline shorter
        than 0.5s adds at most 0.5s latency before the next tick re-checks).
        """
        now = time.monotonic()
        names = [
            name
            for name in list(self._server_configs.keys())
            # Per-user pools are managed separately; ``__`` names can never
            # connect (``_connect_one``'s reserved-delimiter guard), so retrying
            # them forever would only spam ``log.error`` every interval.
            if not self._is_pool_server(name) and "__" not in name
        ]
        if not names:
            return self._static_health_check_s
        results = await asyncio.gather(
            *(self._static_health_one(name, now) for name in names),
            return_exceptions=True,
        )
        # FRESH clock for every deadline computed after the gather — the
        # per-server work above can burn tens of seconds, so ``now`` is stale.
        after = time.monotonic()
        soonest = after + self._static_health_check_s
        for name, res in zip(names, results, strict=True):
            if isinstance(res, BaseException):
                # Per-server exception isolation — INCLUDING CancelledError. A
                # genuine shutdown cancels the ``await gather`` itself, which
                # raises CancelledError at the await directly (an outer cancel
                # never lands in the results list, ``return_exceptions``
                # notwithstanding) and propagates to ``_static_health_loop``'s
                # shutdown path. A CancelledError IN the results is per-server
                # fallout (a stray anyio cancel-scope poison from a wedged
                # transport) — re-raising it here killed the whole loop.
                log.debug(
                    "MCP static health: server '%s' pass failed",
                    name,
                    exc_info=(type(res), res, res.__traceback__),
                )
                due = after + self._static_health_check_s
            else:
                due = res
            soonest = min(soonest, due)
        # Fresh clock (fix): deadlines are absolute-monotonic; sleeping
        # ``soonest - now`` would over-sleep by the tick's own elapsed time.
        return max(0.5, soonest - time.monotonic())

    async def _static_health_one(self, name: str, now: float) -> float:
        """Ping a connected server or reconnect a disconnected one; return its
        next-due monotonic deadline. Runs concurrently per server in the tick.

        Also the refresh-RETRY driver: a push-driven (or manual) refresh
        that failed while the transport stayed up has no other automatic
        recovery — there is no periodic refresh pass, and the server may
        never push that ``list_changed`` again — so the catalog would
        stay stale for every user on the node until an operator
        intervened. One bounded, lock-serialized full pass is spawned
        per tick while the flag stays armed (a failure or busy-skip
        re-arms it; success, session drop, or removal clears it).
        """
        state = self._static_servers.get(name)
        if state is not None and state.session is not None:
            expires_at = _catalog_expires_at(state.session)
            ttl_expired = expires_at is not None and now >= expires_at
            if name in self._static_refresh_retry:
                _clear_catalog_ttls(state.session)
                self._spawn_full_refresh(name, f"catalog refresh retry for '{name}'")
            elif ttl_expired:
                _clear_catalog_ttls(state.session)
                self._spawn_full_refresh(name, f"catalog TTL expiry refresh for '{name}'")
            before_ping = time.monotonic()
            next_due = await self._static_ping_one(name, now)
            post_ping_now = now + max(0.0, time.monotonic() - before_ping)
            remaining_expires = _catalog_expires_at(state.session)
            if remaining_expires is not None:
                if post_ping_now >= remaining_expires:
                    _clear_catalog_ttls(state.session)
                    self._spawn_full_refresh(name, f"catalog TTL expiry refresh for '{name}'")
                else:
                    return min(next_due, remaining_expires)
            return next_due
        return await self._static_reconnect_one(name)

    def _static_reconnect_delay(self, attempt: int) -> float:
        """Full-jitter capped-exponential backoff: ``uniform(0, min(CAP, BASE*2^n))``.

        Retry forever — ``attempt`` is unbounded; :meth:`_capped_exponential`
        clamps the exponent before ``2**n`` explodes, so past the cap every
        attempt draws from the same ``[0, CAP]`` window.
        """
        ceiling = self._capped_exponential(
            self._STATIC_RECONNECT_BASE_S, self._STATIC_RECONNECT_MAX_S, attempt
        )
        return random.uniform(0.0, ceiling)

    async def _static_reconnect_one(self, name: str) -> float:
        """Reconnect a disconnected static server if its backoff has elapsed.

        Returns the monotonic deadline of the next attempt so the loop can
        sleep until then. Routes through :meth:`_ensure_static_connected` — if
        another driver is mid-connect we queue briefly on the per-name lock and
        then REUSE its session instead of piling a redundant rebuild on the
        shared state; the primitive also owns the attempt bound and the breaker
        (a failure here only advances the health loop's OWN backoff clock).

        Uses a FRESH monotonic clock internally (not a caller-passed tick-start
        snapshot that could be stale after a slow sibling ``gather``).
        """
        fresh_now = time.monotonic()
        due = self._static_reconnect_next.get(name, fresh_now)
        if fresh_now < due:
            return due
        cfg = self._server_configs.get(name)
        if not cfg:
            return time.monotonic() + self._static_health_check_s
        try:
            # Loud for the first few attempts, then debug, like the failure line below: a server
            # that stays down is retried forever.
            attempt = self._static_reconnect_attempt.get(name, 0) + 1
            log_fn = log.info if attempt <= self._CB_FAILURE_THRESHOLD else log.debug
            log_fn("MCP static health: reconnecting '%s'", name)
            session = await self._ensure_static_connected(name, cfg)
        except (Exception, BaseExceptionGroup) as exc:
            # The primitive already recorded the breaker failure and dropped
            # any partially-initialized session; only the health loop's own
            # backoff state advances here. BaseExceptionGroup explicitly: a
            # transport task-group failure must advance the backoff like any
            # other connect error, not skip it (a hot every-tick retry) by
            # escaping to the tick's exception isolation.
            attempt = self._static_reconnect_attempt.get(name, 0) + 1
            self._static_reconnect_attempt[name] = attempt
            if isinstance(exc, InvalidCatalogError):
                # Already scheduled by _record_connect_failure, which every connect driver calls;
                # not rewritten here, so a removal that ran meanwhile is not undone.
                delay = self._INVALID_CATALOG_RETRY_S
                next_due = self._static_reconnect_next.get(name, time.monotonic() + delay)
            elif isinstance(exc, MCPSecretReferenceError) and not exc.retryable:
                delay = self._REFUSED_SECRET_RETRY_S
                next_due = time.monotonic() + delay
                self._static_reconnect_next[name] = next_due
            else:
                delay = self._static_reconnect_delay(attempt)
                next_due = time.monotonic() + delay
                self._static_reconnect_next[name] = next_due
            # Loud on the first few failures, then decays to debug so a long /
            # permanent outage doesn't spam the log on every forever-retry.
            log_fn = log.warning if attempt <= self._CB_FAILURE_THRESHOLD else log.debug
            log_fn(
                "MCP static health: reconnect '%s' failed (attempt %d), next in %.0fs: %s",
                name,
                attempt,
                delay,
                self._connect_failure_text(name, exc),
            )
            return next_due
        if session is None:
            # Deliberate skip — removed from config mid-flight, or a sibling
            # dispatch is still in flight on the old (evicted) stack. Not a
            # failure: no backoff bump, no breaker; re-check shortly.
            return time.monotonic() + 1.0
        # Success — reset the health-loop's own backoff, schedule the first ping,
        # and reconcile catalog drift off the critical path (mirrors
        # ``_cb_auto_reconnect``: the session is usable immediately). Breaker
        # state was already settled by ``_ensure_static_connected``: only the
        # open-circuit deadline cleared, the failure count kept so a
        # connect-OK / calls-FAIL server still escalates to a trip — a real
        # dispatch SUCCESS is what resets it.
        self._static_reconnect_attempt.pop(name, None)
        self._static_reconnect_next.pop(name, None)
        next_ping = time.monotonic() + self._static_health_check_s
        self._static_next_ping[name] = next_ping
        self._spawn_full_refresh(name, f"catalog refresh after static health reconnect '{name}'")
        log.info("MCP static health: reconnected '%s'", name)
        expires_at = _catalog_expires_at(session)
        return min(next_ping, expires_at) if expires_at is not None else next_ping

    def _schedule_next_ping(self, name: str) -> float:
        """Set and return the next liveness-ping deadline (fresh monotonic clock)."""
        next_ping = time.monotonic() + self._static_health_check_s
        self._static_next_ping[name] = next_ping
        return next_ping

    async def _static_ping_one(self, name: str, now: float) -> float:
        """Liveness-ping a connected static server; evict a dead-but-idle one.

        Returns the monotonic deadline of the next ping. Classification mirrors
        the dispatch path's ``_record_and_evict_on_dead_transport``:

          * a genuinely DEAD transport (``_is_dead_transport``) is evicted
            (``session = None``) so the next tick reconnects it, and its breaker
            records a failure so dispatch fails fast meanwhile;
          * a protocol ``MCPError``, an ``httpx2.PoolTimeout``, or a plain ping
            TIMEOUT is "slow, not dead" — the ping is rescheduled WITHOUT evicting
            or tripping the breaker (a strict 5s ping vs a 120s dispatch would
            otherwise churn a heavy-but-working server every cycle);
          * a BUSY server (``in_flight > 0``) is skipped entirely — it can't
            answer a ping mid-call, and tearing it down would abort that call
            (the ``StaticServerState`` in-flight interlock, mirroring the pool
            path's ``_close_pool_entry_if_idle``).

        Clock discipline: the tick-start *now* may gate "is it due?", but every
        WRITTEN/RETURNED deadline uses a fresh ``time.monotonic()`` — after a
        slow sibling op in the same gather a stale base lands the next ping in
        the past and collapses the cadence into an every-tick re-ping.
        """
        # Recovered-server hygiene: a live session means any stale health-loop
        # backoff (left by a dispatch/operator reconnect the loop didn't drive)
        # is wrong — clear it so a later autonomous reconnect isn't delayed by a
        # stale ``due``.
        self._static_reconnect_attempt.pop(name, None)
        self._static_reconnect_next.pop(name, None)

        due = self._static_next_ping.get(name, now)
        if now < due:
            return due
        state = self._static_servers.get(name)
        session = state.session if state is not None else None
        if session is None:
            # Raced an eviction — due now; the reconnect path handles it next tick.
            return time.monotonic()
        if state is not None and state.in_flight > 0:
            # Busy serving a dispatch → demonstrably alive; skip ping + evict.
            return self._schedule_next_ping(name)
        try:
            # invariant-18: ``asyncio.timeout`` (NOT ``wait_for``) so ``send_ping``
            # runs in THIS task and anyio cancel-scope exit stays same-task.
            async with asyncio.timeout(self._STATIC_HEALTH_PING_TIMEOUT_S) as ping_timeout:
                protocol_version = session.protocol_version
                if protocol_version in MODERN_PROTOCOL_VERSIONS:
                    await session.send_discover(protocol_version)
                else:
                    await session.send_ping()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            # ``asyncio.timeout`` converts its OWN expiry to ``TimeoutError``;
            # ``ping_timeout.expired()`` is the unambiguous signal. A wedged anyio
            # transport can surface the timeout-scoped cancel as a stray
            # CancelledError / BaseExceptionGroup, so we catch the full trio — but
            # a bare CancelledError when the timeout did NOT fire is an EXTERNAL
            # cancel (loop shutdown) and MUST propagate so ``_static_health_loop``
            # stops via its ``except asyncio.CancelledError: return``.
            if not ping_timeout.expired() and isinstance(exc, asyncio.CancelledError):
                raise
            capture = state.http_capture if state is not None else None
            if ping_timeout.expired():
                dead = False
            elif isinstance(exc, BaseExceptionGroup):
                dead = any(_is_dead_transport(e, capture=capture) for e in exc.exceptions)
            else:
                dead = _is_dead_transport(exc, capture=capture)
            # Re-check in-flight under this synchronous handler: a dispatch may
            # have started during the ping window; never evict a busy server.
            # Session-identity: only act on the session we actually PINGED — a
            # concurrent reconnect may have installed a fresh one during the await
            # window, and our stale ping's death says nothing about it (evicting
            # or tripping the breaker for it would undo a good reconnect).
            evict = self._static_servers.get(name)
            busy = evict is not None and evict.in_flight > 0
            if dead and evict is not None and not busy and evict.session is session:
                self._cb_record_failure(name)
                self._drop_static_session_and_stamp(name, evict)
                asap = time.monotonic()
                self._static_reconnect_next[name] = asap  # reconnect asap
                self._static_reconnect_attempt.pop(name, None)
                log.info(
                    "MCP static health: '%s' failed liveness ping (%s); evicting to reconnect",
                    name,
                    type(exc).__name__,
                )
                return asap
            # Slow / protocol / pool-saturation / busy / swapped-session: not an
            # actionable death — reschedule, don't evict, don't trip the breaker.
            log.debug(
                "MCP static health: '%s' ping did not confirm liveness (%s); rescheduling",
                name,
                type(exc).__name__,
            )
            return self._schedule_next_ping(name)
        return self._schedule_next_ping(name)

    def _cb_auto_reconnect(self, server_name: str) -> Any:
        """Attempt reconnection for a disconnected server during half-open probe.

        Returns the new (or concurrently re-established) session on success, or
        raises on failure. Routes through :meth:`_ensure_static_connected`, so
        the per-name lock, live-session reuse, config re-check, and the
        ``in_flight`` deferral are shared with the health loop and
        ``_refresh_all`` — a dispatch can never tear down, resurrect, or
        blindly re-do a reconnect another driver already made.

        Breaker ownership: connect outcomes are recorded INSIDE the primitive
        only. The sync-boundary ``result(timeout=...)`` below deliberately
        records NOTHING — its expiry usually means the per-name lock was merely
        contended (a concurrent health-loop attempt is bounded at
        ``_STATIC_RECONNECT_ATTEMPT_TIMEOUT_S``, above this wait), and counting
        lock-wait as a server failure trips the breaker for a reachable server.
        A cancelled attempt proves nothing; the next real connect outcome is
        recorded where it is observed.
        """
        cfg = self._server_configs.get(server_name)
        loop = self._loop
        if not cfg or loop is None:
            raise RuntimeError(f"MCP server '{server_name}' is not connected")

        async def _reconnect_for_dispatch() -> Any:
            # defer_if_busy=False: a dispatch NEEDS the session now and may tear
            # down a sibling call rather than hard-fail a reachable server (the
            # in_flight defer is for autonomous drivers that retry on their own).
            return await self._ensure_static_connected(server_name, cfg, defer_if_busy=False)

        # A fresh coroutine/task per attempt: a timed-out attempt is cancelled
        # below, and the next dispatch starts clean instead of re-entering a
        # half-cancelled anyio scope.
        reconnect_future = self._submit_root(_reconnect_for_dispatch)
        try:
            session = reconnect_future.result(timeout=self._STATIC_RECONNECT_CALLER_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            reconnect_future.cancel()
            # No breaker record: see docstring — lock contention is not a
            # server failure, and this boundary cannot tell the two apart.
            raise RuntimeError(f"MCP server '{server_name}' reconnect timed out") from None
        except MCPShutdownError:
            # Shutdown stopped the reconnect; the dispatch it serves has not started.
            raise MCPShutdownError() from None
        except (Exception, BaseExceptionGroup) as exc:
            # Real connect failures were already recorded by the primitive;
            # recording here again would double-count one outcome.
            # BaseExceptionGroup: normalize a transport task-group failure to
            # the same RuntimeError shape every dispatch caller expects.
            raise RuntimeError(f"MCP server '{server_name}' reconnect failed: {exc}") from None
        if session is None:
            # Deliberate skip: the server was removed while we queued, or a
            # sibling call is still in flight on the old (evicted) stack. Fail
            # this dispatch cleanly; not a breaker-worthy server failure.
            raise RuntimeError(f"MCP server '{server_name}' is unavailable (removed or busy)")

        # Schedule catalog refresh on the loop without blocking the caller.
        # The reconnected session is valid for the imminent dispatch; catalog
        # drift will be reconciled on the loop in the background.  The task is
        # tracked; a refresh FAILURE is logged inside ``_refresh_server_logged``
        # (type + message, never the done-callback's ``exc_info`` — the chain
        # carries the configured bearer) — this except only covers the
        # scheduling itself.
        def _schedule_refresh() -> None:
            try:
                self._spawn_full_refresh(
                    server_name, f"catalog refresh after reconnect for '{server_name}'"
                )
            except Exception:
                log.warning(
                    "Scheduling catalog refresh after reconnect failed for '%s'",
                    server_name,
                    exc_info=True,
                )

        # A loop shutdown closed since the reconnect gets no refresh; the dispatch that follows
        # is refused with the shutdown error.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_schedule_refresh)
        return session

    def _record_and_evict_on_dead_transport(
        self, server_name: str, exc: BaseException, *, session: Any | None = None
    ) -> None:
        """Shared static-dispatch failure handling for ``call_tool_sync`` /
        ``read_resource_sync`` / ``get_prompt_sync`` (call from their ``except``,
        then re-raise).

        Protocol errors (``MCPError`` from a healthy connection that rejected the request) do NOT
        trip the breaker, and neither does a result that does not match the protocol's schema
        (``ValidationError``): the server answered, with something malformed, which says nothing
        about the transport (#1224). A dead transport — anyio Closed/BrokenResourceError, the
        SDK-swallowed ``MCPError(CONNECTION_CLOSED)``, a server-restarted session, or a gone HTTP
        connection — IS a transport failure even when it is an ``MCPError``, so it trips the
        breaker AND evicts the session (leaving the owner/streams for ``_connect_one_locked``'s
        stale-guard close protocol to reap). Eviction is what lets the next dispatch's
        ``session is None`` check fire ``_cb_auto_reconnect`` instead of re-using the corpse.
        Auth failures also evict the connection, but remain breaker-neutral. A shutdown
        (``MCPShutdownError``) says nothing about the server and changes nothing.
        """
        if isinstance(exc, MCPShutdownError):
            return
        classification = self._classify_failure(exc)
        dead = _is_dead_transport(exc)
        if classification == "transport" or (
            classification == "other" and not _is_sdk_result_error(exc)
        ):
            self._cb_record_failure(server_name)
        if dead or classification in ("auth_401", "auth_403"):
            evict = self._static_servers.get(server_name)
            if evict is not None and (session is None or evict.session is session):
                self._drop_static_session_and_stamp(server_name, evict)

    async def _await_session_call(
        self,
        op: Coroutine[Any, Any, Any],
        *,
        owner: asyncio.Task[None] | None,
        capture: _AuthCapture | None,
        fired_event: asyncio.Event | None,
    ) -> Any:
        """Release a dispatch on an HTTP failure or owner death, and reap only its own tasks.

        The SDK's transport task group can die without waking a reused session's response
        waiter. The hook supplies the HTTP status; owner death covers failures without a
        response, including stdio exits. A completed result wins a simultaneous wakeup, but an
        error uses the observed status before any SDK error code. Caller cancellation always
        propagates without borrowing a connection failure or cancelling the owner.
        """
        if capture is not None and capture.status is not None:
            op.close()
            raise _CapturedHTTPError(capture)
        if owner is not None and owner.done():
            op.close()
            raise _TransportClosedError("MCP transport owner died during dispatch")

        call = asyncio.create_task(op)
        fired = asyncio.create_task(fired_event.wait()) if fired_event is not None else None
        pending: set[asyncio.Task[Any]] = {call}
        if fired is not None:
            pending.add(fired)
        if owner is not None:
            pending.add(owner)
        try:
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if not call.done() and fired is not None and fired.done():
                # The response hook sets fired_event before StreamableHTTPTransport delivers
                # its synthesized JSONRPCError to JSONRPCDispatcher; let call finish naturally
                # so cancelling send_raw_request does not emit a courtesy notifications/cancelled.
                await asyncio.wait({call}, timeout=0.05)
            if call.done() and not call.cancelled():
                try:
                    return call.result()
                except (Exception, BaseExceptionGroup):
                    if capture is not None and capture.status is not None:
                        raise _CapturedHTTPError(capture) from None
                    raise
            if capture is not None and capture.status is not None:
                raise _CapturedHTTPError(capture)
            raise _TransportClosedError("MCP transport owner died during dispatch")
        finally:
            # Finish cancellation before any reconnect can tear down the old session's streams.
            owned = [call] if fired is None else [call, fired]
            for task in owned:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*owned, return_exceptions=True)

    async def _static_session_op(
        self, server_name: str, op: Coroutine[Any, Any, Any], *, session: Any | None = None
    ) -> Any:
        """Await a static session op on the mcp-loop, pinned against eviction.

        Increments the server's ``in_flight`` counter for the duration of the
        awaited op and decrements it in ``finally`` (mirrors the pool path's
        ``entry.in_flight`` accounting at ``_dispatch_pool_with_entry_call``). The
        health-loop ping skips and never evicts a server with ``in_flight > 0``,
        so a long-running ``call_tool`` can't be torn down mid-flight by a
        liveness reconnect. MUST be scheduled onto the mcp-loop; the
        increment/decrement wraps ONLY the session op, not the sync bridge.
        ``StaticServerState`` identity is stable across reconnects (PR #296
        invariant 5: ``_ensure_static_state`` get-or-creates), so the same
        object is decremented that was incremented.
        """
        state = self._static_servers.get(server_name)
        if state is None:
            return await op
        if session is not None and state.session is not session:
            op.close()
            # A replacement connection can already be connecting or have failed. Neither its
            # owner nor its captured status describes the session this coroutine would call.
            raise _TransportClosedError("MCP session changed before dispatch")
        if (
            state.in_flight == 0
            and state.http_capture is not None
            and state.owner_task is not None
            and not state.owner_task.done()
        ):
            state.http_capture.reset(negotiated=state.http_capture.negotiated)
            if state.http_fired_event is not None:
                state.http_fired_event.clear()
        state.in_flight += 1
        try:
            return await self._await_session_call(
                op,
                owner=state.owner_task,
                capture=state.http_capture,
                fired_event=state.http_fired_event,
            )
        finally:
            state.in_flight -= 1

    def call_tool_sync(
        self,
        func_name: str,
        arguments: dict[str, Any],
        *,
        user_id: str | None = None,
        timeout: int = 120,
        is_interactive_for_consent: bool = True,
    ) -> mcp_types.CallToolResult:
        """Execute an MCP tool call synchronously (blocks the calling thread).

        Dispatches an async ``tools/call`` to the background event loop and
        waits for the result.  Includes circuit-breaker gating and automatic
        reconnection for servers recovering from failure.

        When ``user_id`` is supplied AND the resolved server's ``auth_type``
        is ``oauth_user``, dispatch goes through the per-(user, server)
        pool. Otherwise the call uses the shared static connection.

        Pool-path 401/403 handling: the SDK reports a 401 or 403 as a JSON-RPC error without its
        status; we recover the upstream auth signal via a response-hook carrier owned by the pool
        entry (bound to the entry's persistent ``httpx2.AsyncClient`` at first connect; see
        ``PoolEntryState.auth_capture``). A 401 triggers one refresh-and-retry with
        ``force_refresh=True``; persistent 401 emits ``mcp_consent_required``. A 403 with
        ``WWW-Authenticate: error="insufficient_scope"`` emits ``mcp_insufficient_scope`` with the
        parsed scope set. Other 403s emit ``mcp_tool_call_forbidden``. Auth failures NEVER trip
        the per-server breaker.
        """
        mapping = self._tool_map.get(func_name)
        server_name: str | None = None
        original_name: str | None = None
        if mapping is not None:
            server_name, original_name = mapping

        # Pool dispatch is gated on (a) caller passing user_id and
        # (b) the server row being auth_type=oauth_user. The current
        # tool-map only carries static-path entries; pool catalogs are
        # not merged in. Consequently, a pool dispatch reaches this
        # branch only when the caller supplied func_name as
        # ``mcp__{server}__{tool}`` and we resolve auth_type via storage.
        if user_id and self._app_state is not None and self._storage is not None:
            pool_target = self._resolve_pool_target(func_name, server_name, original_name)
            if pool_target is not None:
                return self._dispatch_pool_sync(
                    user_id=user_id,
                    server_name=pool_target[0],
                    original_name=pool_target[1],
                    arguments=arguments,
                    server_row=pool_target[2],
                    timeout=timeout,
                    is_interactive_for_consent=is_interactive_for_consent,
                )

        if mapping is None or server_name is None or original_name is None:
            raise ValueError(f"Unknown MCP tool: {func_name}")

        self._cb_gate(server_name)

        state = self._static_servers.get(server_name)
        session = state.session if state is not None else None
        if session is None:
            session = self._cb_auto_reconnect(server_name)

        future = self._submit_root(
            lambda: self._static_session_op(
                server_name,
                self._call_tool_with_header_retry(session, server_name, original_name, arguments),
                session=session,
            )
        )
        # exception() waits without raising the operation's own TimeoutError.
        # Only expiry of the caller's wait is neutral for server health.
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP tool call timed out after {timeout}s") from None
        try:
            result: mcp_types.CallToolResult = future.result()
        except Exception as exc:
            self._record_and_evict_on_dead_transport(server_name, exc, session=session)
            raise

        self._cb_record_success(server_name)
        return result

    async def _call_tool_with_header_retry(
        self,
        session: ClientSession,
        server_name: str,
        original_name: str,
        arguments: dict[str, Any] | None,
        *,
        pool_key: tuple[str, str] | None = None,
    ) -> mcp_types.CallToolResult:
        """Call *original_name* on *session*, retrying once on ``HEADER_MISMATCH``.

        On a 2026-07-28 connection, ``ClientSession.call_tool`` mirrors arguments
        annotated with ``x-mcp-header`` into ``Mcp-Param-*`` HTTP headers using the
        schema cached by ``session.list_tools()``. If a server rejects the call with
        ``HEADER_MISMATCH`` because its tool input schema changed since the last
        listing, re-listing the tools refreshes ``session._x_mcp_header_maps`` and
        the server's tool catalog so the single retry carries the updated header set.
        """
        try:
            return await session.call_tool(original_name, arguments)
        except MCPError as mismatch:
            if (
                mismatch.error.code != mcp_types.HEADER_MISMATCH
                or session.protocol_version not in MODERN_PROTOCOL_VERSIONS
            ):
                raise
            state = self._static_servers.get(server_name) if pool_key is None else None
            pre_tools = state.tools if state is not None else None
            try:
                tools = await _list_all_tools(session, server_name)
            except (MCPError, ValidationError, InvalidCatalogError) as relist_err:
                capture = _session_http_captures.get(session)
                if _is_dead_transport(relist_err, capture=capture):
                    raise
                raise mismatch from relist_err
            server_tools, skipped_tools = _catalog_tools(server_name, tools)
            if pool_key is not None:
                entry = self._user_pool_entries.get(pool_key)
                if entry is not None and entry.session is session:
                    self._publish_tool_catalog(entry, server_name, server_tools, skipped_tools)
                    self._rebuild_user_tool_map(pool_key[0])
                    self._notify_user_tool_listeners(pool_key[0])
            else:
                lock = self._static_connect_lock_for(server_name)
                cur_state = self._static_servers.get(server_name)
                if cur_state is not None and cur_state.session is session:
                    if not lock.locked() and cur_state.tools is pre_tools:
                        self._publish_tool_catalog(
                            cur_state, server_name, server_tools, skipped_tools
                        )
                        self._rebuild_tools()
                        self._notify_listeners()
                    else:
                        self._arm_refresh_retry(server_name)
            return await session.call_tool(original_name, arguments)

    # -- pool dispatch -------------------------------------------------------

    def _resolve_pool_target(
        self,
        func_name: str,
        static_server: str | None,
        static_original: str | None,
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Resolve ``(server_name, original_name, server_row)`` for pool dispatch.

        Returns ``None`` when the call should fall through to the static
        path. Pool catalogs do not contribute to ``_tool_map`` today,
        so a pool tool is invoked by passing the prefixed name
        ``mcp__{server}__{tool}`` directly. ``mcp_servers.auth_type``
        confirms pool eligibility.

        Presence in ``_tool_map`` (signalled by non-None ``static_server``
        / ``static_original`` from the caller's lookup) is sufficient
        to short-circuit without a DB hop: ``_db_servers_to_config``
        strips ``oauth_user`` rows on the way into ``_static_servers``,
        so any name that landed in ``_tool_map`` is by construction
        static-path. The resolved row is threaded back to the caller so
        ``_dispatch_pool`` avoids a duplicate ``get_mcp_server_by_name``
        round-trip.
        """
        if static_server is not None and static_original is not None:
            return None
        if not func_name.startswith("mcp__") or func_name.count("__") < 2:
            return None
        # Parse ``mcp__{server}__{rest}`` — server may itself be empty
        # (rejected during admin), original may contain ``__``.
        _, server_name, original = func_name.split("__", 2)
        if not server_name or not original:
            return None
        row = self._lookup_server_row(server_name)
        if row is None or not is_user_scoped_auth(row.get("auth_type")):
            return None
        return server_name, original, row

    async def _pool_token_lookup(
        self,
        server_row: dict[str, Any],
        user_id: str,
        server_name: str,
        *,
        force_refresh: bool,
    ) -> TokenLookupResult:
        """Classified token lookup routed by the server's auth model.

        ``oauth_obo`` servers mint from the user's single captured
        credential (:func:`get_obo_access_token_classified`); everything
        else keeps the per-(user, server) refresh-grant path. Both share
        the ``TokenLookupResult`` vocabulary, so the dispatcher's error
        mapping below is auth-model-agnostic.
        """
        if str(server_row.get("auth_type") or "") == "oauth_obo":
            return await get_obo_access_token_classified(
                app_state=self._app_state,
                user_id=user_id,
                server_name=server_name,
                force_refresh=force_refresh,
                server_row=server_row,
            )
        return await get_user_access_token_classified(
            app_state=self._app_state,
            user_id=user_id,
            server_name=server_name,
            force_refresh=force_refresh,
        )

    def _lookup_server_row(self, server_name: str) -> dict[str, Any] | None:
        """Return the ``mcp_servers`` row for *server_name*, or None."""
        if self._storage is None:
            return None
        try:
            row: dict[str, Any] | None = self._storage.get_mcp_server_by_name(server_name)
        except Exception:
            log.debug("mcp_pool.server_lookup_failed", exc_info=True)
            return None
        return row

    async def _server_disabled_or_removed(self, server_name: str) -> bool:
        """Does the server's row, read again now, say an administrator disabled or removed it?

        Only a read that worked decides: with no storage, or when the read fails, this answers
        False and the caller keeps to the row it already holds.
        """
        if self._storage is None:
            return False
        try:
            row = await asyncio.to_thread(self._storage.get_mcp_server_by_name, server_name)
        except Exception:
            log.debug("mcp_pool.server_reread_failed", server_name=server_name, exc_info=True)
            return False
        return row is None or server_row_disabled(row)

    def _resolve_pool_target_resource(
        self, uri: str, user_id: str
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Resolve ``(server_name, uri, server_row)`` for pool resource reads.

        Per scope decision 0.1: per-user-first resolution. Consults the
        user's ``_user_resource_map`` first, then the user's
        ``_user_template_prefixes`` (longest-prefix match). Returns
        ``None`` when the URI doesn't match a pool entry — the caller
        falls through to the static path.

        Pool eligibility is gated on ``server_row.auth_type ==
        'oauth_user'``: a per-user map entry that points at a static-
        path server is treated as a miss (the static path will pick it
        up). Defence-in-depth — _user_resource_map is populated only
        from pool entries, so this case shouldn't occur in practice.
        """
        user_map = self._user_resource_map.get(user_id) or {}
        mapping = user_map.get(uri)
        if mapping is None:
            # Try per-user templates (longest-prefix wins within scope).
            best: tuple[str, str] | None = None
            best_len = 0
            for prefix, prefix_mapping in (self._user_template_prefixes.get(user_id) or {}).items():
                if uri.startswith(prefix) and len(prefix) > best_len:
                    best = prefix_mapping
                    best_len = len(prefix)
            if best is None:
                return None
            server_name = best[0]
        else:
            server_name = mapping[0]
        row = self._lookup_server_row(server_name)
        if row is None or not is_user_scoped_auth(row.get("auth_type")):
            return None
        return server_name, uri, row

    def _resolve_pool_target_prompt(
        self,
        prefixed_name: str,
        static_server: str | None,
        static_original: str | None,
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Resolve ``(server_name, original_name, server_row)`` for pool prompts.

        Mirror of :meth:`_resolve_pool_target` for prompts: prompts
        carry the ``mcp__{server}__{name}`` prefix shape so the same
        parsing applies. Presence in static ``_prompt_map`` (signalled
        by non-None ``static_server`` / ``static_original``) short-
        circuits to None — the static path owns that name.
        """
        if static_server is not None and static_original is not None:
            return None
        if not prefixed_name.startswith("mcp__") or prefixed_name.count("__") < 2:
            return None
        _, server_name, original = prefixed_name.split("__", 2)
        if not server_name or not original:
            return None
        row = self._lookup_server_row(server_name)
        if row is None or not is_user_scoped_auth(row.get("auth_type")):
            return None
        return server_name, original, row

    def _record_pending_consent_best_effort(
        self,
        *,
        user_id: str,
        server_name: str,
        result: str,
    ) -> None:
        """Persist a deferred-consent row for non-interactive callers.

        Called from the three sync dispatchers when the dispatch returns
        a structured-error envelope AND the caller is not interactive
        (CHAT / SCHEDULED).  Filters out structured-error codes that
        aren't user-consent-shaped (key-unknown, url-insecure,
        *_forbidden) — those are operator-actionable and outside the
        scope of the dashboard pending-consent badge.

        Best-effort.  A storage exception is logged but never raised:
        the structured-error envelope must reach the agent unchanged
        regardless of whether the pending-consent row was persisted, so
        a transient DB failure doesn't change the agent-observable
        contract.
        """
        if self._storage is None:
            return
        parsed = _parse_pending_consent_envelope(result)
        if parsed is None:
            return
        code, scopes = parsed
        scopes_str = " ".join(scopes) if scopes else None
        try:
            self._write_pending_consent(
                user_id, server_name, error_code=code, scopes_required=scopes_str
            )
        except Exception:
            log.warning(
                "mcp_pool.pending_consent_persist_failed user=%s server=%s code=%s",
                user_id,
                server_name,
                code,
                exc_info=True,
            )

    def _clear_pending_consent_sync(self, user_id: str, server_name: str) -> None:
        """Best-effort synchronous clear of a deferred-consent row on dispatch success.

        Called from the sync dispatchers when a dispatch SUCCEEDS, so a stale
        badge self-heals. This is the only clear path that covers oauth_obo: the
        oauth_user clears live in the token sweep (which skips obo) and the
        consent callback (which obo never runs), so without a success-side clear
        an obo pending row — written when the credential was missing — would
        persist forever after the user re-logs in.

        Deliberately NOT gated to oauth_obo: for oauth_user it also clears the
        dispatch-time transient badges written by
        :meth:`_record_pending_consent_best_effort` (non-interactive runs), which
        the sweep's ``_token_sweep_warned``-keyed clear never touches for a pair
        it didn't proactively warn. The TTL map below bounds the cost to one
        DELETE per pair per window, so the extra oauth_user coverage is close to
        free rather than redundant.

        Deduped via the ``_pending_consent_cleared`` TTL map so it is NOT an
        unconditional per-call SQL write: after a DB-confirmed DELETE the pair
        is skipped for ``_PENDING_CONSENT_CLEAR_TTL_SECONDS``, then the DELETE
        re-runs on the next success — bounding both the hot-path SQL rate (one
        DELETE per pair per TTL) and the staleness of a badge written by
        ANOTHER node after this node's last clear (a permanent cleared-set
        suppressed that clear forever). A failure observed on this node
        re-arms the pair immediately (``_write_pending_consent``); a node
        restart clears once on first success.
        """
        key = (user_id, server_name)
        now = time.monotonic()
        cleared_at = self._pending_consent_cleared.get(key)
        if cleared_at is not None and now - cleared_at < _PENDING_CONSENT_CLEAR_TTL_SECONDS:
            return  # cleared recently on this node — no SQL
        if self._storage is None:
            return
        try:
            self._storage.delete_mcp_pending_consent(user_id, server_name)
            self._mark_pending_consent_cleared(key, now)
        except Exception:
            log.debug(
                "mcp_pool.pending_consent_clear_failed user=%s server=%s",
                user_id,
                server_name,
                exc_info=True,
            )

    def _mark_pending_consent_cleared(self, key: tuple[str, str], now: float) -> None:
        """Record a DB-confirmed pending-consent DELETE in the TTL map.

        The single "prune-then-stamp" step shared by the two DB-confirmed clear
        sites (:meth:`_clear_pending_consent_sync` on the hot dispatch path and
        :meth:`_clear_pending_consent_best_effort` from the sweep) so the
        bookkeeping order can't drift between them.
        """
        self._prune_pending_consent_cleared(now)
        self._pending_consent_cleared[key] = now

    def _prune_pending_consent_cleared(self, now: float) -> None:
        """Drop aged entries when the TTL map grows large (memory hygiene).

        Runs from dispatch threads, so it snapshots ``items()`` and removes
        via ``pop`` — tolerant of concurrent same-map mutation (worst case a
        minor over/under-prune, never an exception). Correctness never
        depends on an entry being present: a dropped pair just re-runs one
        SQL DELETE on its next success.
        """
        if len(self._pending_consent_cleared) < _PENDING_CONSENT_CLEARED_MAX:
            return
        # Pass 1: drop expired entries (snapshot the items so concurrent mutation
        # can't raise mid-iteration; ``pop`` tolerates an already-removed key).
        for k, t in list(self._pending_consent_cleared.items()):
            if now - t >= _PENDING_CONSENT_CLEAR_TTL_SECONDS:
                self._pending_consent_cleared.pop(k, None)
        # Pass 2: only if still over the cap, drop the oldest half of what
        # REMAINS. Re-reading the map here means we sort just the live survivors
        # — never re-targeting keys pass 1 already removed.
        if len(self._pending_consent_cleared) >= _PENDING_CONSENT_CLEARED_MAX:
            survivors = sorted(self._pending_consent_cleared.items(), key=lambda kv: kv[1])
            for k, _ in survivors[: len(survivors) // 2]:
                self._pending_consent_cleared.pop(k, None)

    def _dispatch_pool_sync(
        self,
        *,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, Any],
        server_row: dict[str, Any],
        timeout: int,
        is_interactive_for_consent: bool = True,
    ) -> mcp_types.CallToolResult:
        """Synchronous wrapper for pool dispatch.

        Bridges sync caller → mcp-loop coroutine → SDK result, preserving its explicit error
        status. Callers decode images on their worker, outside the shared MCP event loop.
        Structured authorization failures are raised below. ``server_row`` is already resolved
        by ``_resolve_pool_target`` and reused by ``_dispatch_pool``.

        Retry-on-401: the 401 branch in :meth:`_dispatch_pool` raises
        :class:`_PoolDispatchRetryRequested` after refreshing the bearer. Catching the signal HERE —
        at the sync boundary — means the retry is scheduled via a fresh
        :func:`asyncio.run_coroutine_threadsafe` call, which runs the retry coroutine in a brand-new
        :class:`asyncio.Task` with no inherited anyio cancel-scope state from the prior connect's
        ``streamable_http_client`` TaskGroup. An in-task retry inherits that scope state across
        :meth:`asyncio.Task.uncancel` and ``loop.create_task`` and surfaces ``CancelledError`` from
        inside the retry's own anyio scope (observed on the 1.x SDK). The retry-count ceiling is
        one; callers see consent_required if both attempts 401.

        The ``timeout`` is a wall-clock budget across both attempts —
        the retry's ``future.result`` window is reduced by however long
        the first attempt consumed before raising
        :class:`_PoolDispatchRetryRequested`. Without this, a slow
        first attempt followed by a stuck retry could double the
        caller-observed timeout.

        Structured-error returns (``mcp_consent_required`` /
        ``mcp_insufficient_scope`` / ``mcp_token_undecryptable_key_unknown``
        / ...) flow back from ``_dispatch_pool`` as a JSON string in the
        success-shape return slot. The session-layer ``_exec_mcp_tool``
        path keys on ``except Exception`` to render the dashboard's
        consent card — so we surface that JSON via ``RuntimeError`` here
        to drive the same path uniformly across tool / resource / prompt
        dispatchers. Tool output stays inside the SDK result, so its text can never be mistaken
        for one of these internal authorization envelopes.
        """
        start = time.monotonic()
        try:
            result = self._run_pool_dispatch_attempt(
                retry_count=0,
                timeout=timeout,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        except _PoolDispatchRetryRequested:
            # auth_401: refresh already happened on the prior task;
            # re-issue on a fresh task so the retry's anyio scope
            # state is independent of the prior connect's TaskGroup
            # teardown.
            remaining = max(1, int(timeout - (time.monotonic() - start)))
            result = self._run_pool_dispatch_attempt(
                retry_count=1,
                timeout=remaining,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        if isinstance(result, str):
            if not is_interactive_for_consent:
                self._record_pending_consent_best_effort(
                    user_id=user_id, server_name=server_name, result=result
                )
            raise RuntimeError(result)
        # Success clears any stale pending-consent badge (the obo self-heal path).
        self._clear_pending_consent_sync(user_id, server_name)
        return result

    def _run_pool_dispatch_attempt(
        self,
        *,
        retry_count: int,
        timeout: int,
        original_timeout: int,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, Any],
        server_row: dict[str, Any],
    ) -> mcp_types.CallToolResult | str:
        """Schedule one ``_dispatch_pool`` attempt and wait for the result.

        Split out of :meth:`_dispatch_pool_sync` so the two retry
        attempts share scheduling + timeout-bookkeeping without
        re-introducing the ``for retry_count in (0, 1)`` loop (which
        gave both attempts the full ``timeout`` and required an
        unreachable ``RuntimeError`` fallback).

        ``original_timeout`` is the wall-clock budget the caller
        requested; ``timeout`` is what's left for this specific
        attempt. The ``TimeoutError`` message reports the original so
        callers see the budget they set, not the trimmed window.
        """
        future = self._submit_root(
            lambda: self._dispatch_pool(
                retry_count=retry_count,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        )
        # Async dispatch accounts for operation failures; local expiry can
        # mean waiting for the pool lock without ever contacting the server.
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP tool call timed out after {original_timeout}s") from None
        return future.result()

    def _dispatch_pool_resource_sync(
        self,
        *,
        user_id: str,
        server_name: str,
        uri: str,
        server_row: dict[str, Any],
        timeout: int,
        is_interactive_for_consent: bool = True,
    ) -> str:
        """Synchronous wrapper for pool resource read.

        Mirrors :meth:`_dispatch_pool_sync` for the resource path.
        Returns either the resource body or a structured-error JSON
        string when token state precludes the call.

        Retry-on-401 follows the same fresh-task scheduling pattern
        as the tool path — the dispatcher coroutine raises
        :class:`_PoolDispatchRetryRequested` after refreshing the
        bearer; we re-issue on a brand-new task so the retry's anyio
        cancel-scope state is independent of the prior connect's
        TaskGroup teardown.

        Structured-error returns are surfaced via ``RuntimeError`` —
        see :meth:`_dispatch_pool_sync` for the rationale; this keeps
        the agent-loop's ``except Exception`` handling uniform across
        tool and resource dispatchers.
        """
        start = time.monotonic()
        try:
            result = self._run_pool_dispatch_resource_attempt(
                retry_count=0,
                timeout=timeout,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                uri=uri,
                server_row=server_row,
            )
        except _PoolDispatchRetryRequested:
            remaining = max(1, int(timeout - (time.monotonic() - start)))
            result = self._run_pool_dispatch_resource_attempt(
                retry_count=1,
                timeout=remaining,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                uri=uri,
                server_row=server_row,
            )
        if _is_structured_error(result):
            if not is_interactive_for_consent:
                self._record_pending_consent_best_effort(
                    user_id=user_id, server_name=server_name, result=result
                )
            raise RuntimeError(result)
        self._clear_pending_consent_sync(user_id, server_name)
        return result

    def _run_pool_dispatch_resource_attempt(
        self,
        *,
        retry_count: int,
        timeout: int,
        original_timeout: int,
        user_id: str,
        server_name: str,
        uri: str,
        server_row: dict[str, Any],
    ) -> str:
        """Schedule one resource dispatch attempt; same shape as
        :meth:`_run_pool_dispatch_attempt` for tools."""
        future = self._submit_root(
            lambda: self._dispatch_pool_resource(
                retry_count=retry_count,
                user_id=user_id,
                server_name=server_name,
                uri=uri,
                server_row=server_row,
            )
        )
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP resource read timed out after {original_timeout}s") from None
        return future.result()

    def _dispatch_pool_prompt_sync(
        self,
        *,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, str] | None,
        server_row: dict[str, Any],
        timeout: int,
        is_interactive_for_consent: bool = True,
    ) -> list[dict[str, Any]]:
        """Synchronous wrapper for pool prompt invocation.

        Mirrors :meth:`_dispatch_pool_sync` for the prompt path. The
        async dispatcher returns either a list of expanded messages OR
        a structured-error JSON string (the failure path); to keep the
        return shape consistent with the static path
        (:meth:`get_prompt_sync`), errors are surfaced via
        :class:`RuntimeError` so the agent-loop's existing
        ``except Exception`` block at the call site renders the
        structured-error message. Embedding the JSON in a single-element
        message list would pollute the prompt protocol — open question 1
        in the plan.
        """
        start = time.monotonic()
        try:
            result = self._run_pool_dispatch_prompt_attempt(
                retry_count=0,
                timeout=timeout,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        except _PoolDispatchRetryRequested:
            remaining = max(1, int(timeout - (time.monotonic() - start)))
            result = self._run_pool_dispatch_prompt_attempt(
                retry_count=1,
                timeout=remaining,
                original_timeout=timeout,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        if isinstance(result, str):
            # Structured-error path — surface as RuntimeError so the
            # agent-loop renders the JSON via its except-Exception
            # handler.
            if not is_interactive_for_consent:
                self._record_pending_consent_best_effort(
                    user_id=user_id, server_name=server_name, result=result
                )
            raise RuntimeError(result)
        self._clear_pending_consent_sync(user_id, server_name)
        return result

    def _run_pool_dispatch_prompt_attempt(
        self,
        *,
        retry_count: int,
        timeout: int,
        original_timeout: int,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, str] | None,
        server_row: dict[str, Any],
    ) -> list[dict[str, Any]] | str:
        """Schedule one prompt dispatch attempt; returns either decoded
        messages or a structured-error string. Mirror of
        :meth:`_run_pool_dispatch_attempt` for prompts."""
        future = self._submit_root(
            lambda: self._dispatch_pool_prompt(
                retry_count=retry_count,
                user_id=user_id,
                server_name=server_name,
                original_name=original_name,
                arguments=arguments,
                server_row=server_row,
            )
        )
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(
                f"MCP prompt retrieval timed out after {original_timeout}s"
            ) from None
        return future.result()

    async def _dispatch_pool(
        self,
        *,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, Any],
        server_row: dict[str, Any],
        retry_count: int = 0,
    ) -> mcp_types.CallToolResult | str:
        """Pool-side coroutine: resolve token, connect-or-reuse, dispatch.

        Returns either the SDK tool result or a structured-error
        JSON string when token state precludes dispatch. ``server_row``
        is supplied by ``_resolve_pool_target`` so this path doesn't
        re-issue the ``mcp_servers`` lookup; it's also pre-validated to
        be a pool-backed user-scoped auth type — ``oauth_user`` OR
        ``oauth_obo`` (``_pool_token_lookup`` below branches on it).

        ``retry_count`` is supplied by :meth:`_dispatch_pool_sync` and
        bounds the auth_401 refresh-and-retry to one re-issue. The first
        attempt (``retry_count == 0``) refreshes the token via
        ``force_refresh=True`` and raises
        :class:`_PoolDispatchRetryRequested` so the sync caller schedules
        the retry on a fresh :class:`asyncio.Task` (an in-task retry
        inherits anyio cancel-scope state from the prior connect's
        TaskGroup teardown and surfaces ``CancelledError`` from inside
        the retry's own anyio scope; the cross-task hop avoids that).
        At the ceiling (``retry_count == 1``) the auth_401 branch emits
        ``mcp_consent_required`` instead.
        """
        if self._app_state is None:
            raise RuntimeError("Pool dispatch requires set_app_state() to have been called")
        # A retry reads the row again: the 401 that asked for it may come from a server disabled
        # since the call was resolved, and the retry refreshes or mints before it takes the lock.
        if server_row_disabled(server_row) or (
            retry_count > 0 and await self._server_disabled_or_removed(server_name)
        ):
            return self._refuse_disabled_pool_server(user_id, server_name, "tool")

        # Token-side errors (missing / decrypt / refresh-failed) bypass
        # the breaker entirely — the server itself is healthy. The breaker
        # gate runs only AFTER we have a usable access token; that way a
        # spurious cooldown-expired probe never lands here without ending
        # in either a real success or a real transport failure.
        #
        # ``retry_count >= 1`` forces the AS round-trip: the previous
        # attempt's auth_401 branch evicted the session and signalled
        # this retry; the local cached token is the one the AS just
        # rejected, so reading it back without ``force_refresh=True``
        # would re-attempt with the same (rejected) bearer.
        lookup, lookup_error = await self._pool_lookup_checked(
            server_row, user_id, server_name, force_refresh=retry_count > 0
        )
        if lookup_error is not None:
            return lookup_error
        access_token = lookup.token or ""

        # URL hygiene — pool dispatch transmits the per-user bearer; reject
        # plaintext schemes before they reach _connect_one_pool.
        url = str(server_row.get("url") or "")
        try:
            _validate_oauth_user_url(url)
        except ValueError as exc:
            log.warning(
                "mcp_pool.url_insecure server=%s scheme=%s",
                server_name,
                urllib.parse.urlparse(url).scheme,
            )
            return _structured_error(
                code="mcp_oauth_url_insecure",
                server=server_name,
                detail=str(exc),
            )

        self._cb_gate(server_name)

        cfg = _pool_cfg_from_row(server_row)
        key = (user_id, server_name)
        entry = await self._ensure_pool_entry(key)

        # See PoolEntryState.auth_capture for why the carrier is
        # entry-owned; _dispatch_pool_with_entry_call resets it under
        # open_lock before call_tool, we read it after.
        capture = entry.auth_capture
        try:
            sdk_result: mcp_types.CallToolResult = await self._dispatch_pool_with_entry_call(
                entry=entry,
                key=key,
                cfg=cfg,
                access_token=access_token,
                sdk_call=lambda s: self._call_tool_with_header_retry(
                    s, server_name, original_name, arguments, pool_key=key
                ),
            )
        except asyncio.CancelledError:
            # A cancelled lock waiter has not owned this carrier; it may
            # describe the active caller's auth failure. Never retry or evict.
            raise
        except _PoolServerDisabledError:
            return self._refuse_disabled_pool_server(user_id, server_name, "tool")
        except BaseException as exc:
            classification = self._classify_failure(exc, capture=capture)
            if classification == "auth_401":
                self._evict_session(key)
                if retry_count == 0:
                    # 401 on the initial attempt: signal the sync caller to re-issue on a fresh
                    # :class:`asyncio.Task`. The retry's :meth:`_dispatch_pool` invocation runs the
                    # token lookup with ``force_refresh=True`` (the ``retry_count > 0`` branch
                    # above), guaranteeing the bearer attached to the retry's connect is different
                    # from the one the AS just rejected. The cross-task hop avoids the in-task anyio
                    # cancel-scope inheritance that surfaces a ``CancelledError`` from inside the
                    # retry's own ``streamable_http_client`` TaskGroup (observed on the 1.x SDK) —
                    # see :meth:`_dispatch_pool_sync` for the architectural rationale.
                    #
                    # exc_info=False: the underlying httpx2 exception
                    # carries ``request.headers["authorization"]`` with
                    # the rejected bearer; standard tracebacks don't
                    # render locals but Sentry / faulthandler hooks
                    # capture frame state. Structured fields below
                    # provide the diagnostic signal without the secret.
                    log.debug(
                        "mcp_pool.auth_401_initial server=%s user=%s exc=%s",
                        server_name,
                        user_id,
                        type(exc).__name__,
                    )
                    raise _PoolDispatchRetryRequested from None
                # retry_count == 1 — refreshed bearer also rejected;
                # emit consent_required so the user/operator re-grants.
                log.debug(
                    "mcp_pool.auth_401_retry_failed server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                # No catalog drop: refresh SUCCEEDED, so this 401 is
                # RS-side (JWKS lag / audience / skew), not a dead
                # grant — see _evict_session's docstring.
                return _structured_error(
                    code="mcp_consent_required",
                    server=server_name,
                    detail=_token_rejected_detail(server_row),
                    consent_url=_build_consent_url(server_row),
                )
            if classification == "auth_403":
                self._evict_session(key)
                log.debug(
                    "mcp_pool.auth_403 server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                return await self._handle_auth_403(
                    user_id=user_id,
                    server_name=server_name,
                    server_row=server_row,
                    capture=capture,
                )
            if classification == "transport":
                self._cb_record_failure(server_name)
                self._evict_session(key)
                # See auth_401 branch for why exc_info=False — pool
                # dispatch errors all share the same request object
                # whose headers carry the bearer.
                log.debug(
                    "mcp_pool.transport_failure server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                raise
            # protocol / other — don't trip the breaker.
            raise

        self._cb_record_success(server_name)
        return sdk_result

    async def _dispatch_pool_resource(
        self,
        *,
        user_id: str,
        server_name: str,
        uri: str,
        server_row: dict[str, Any],
        retry_count: int = 0,
    ) -> str:
        """Pool-side coroutine for resource reads (RFC §3.2).

        Mirror of :meth:`_dispatch_pool` for the resource path. Returns
        either the textualized resource content or a structured-error
        JSON string. Reuses the same token-classify, breaker-gate,
        URL-hygiene, carrier-race, classification and retry plumbing
        as the tool dispatcher; only the SDK call differs.
        """
        if self._app_state is None:
            raise RuntimeError("Pool dispatch requires set_app_state() to have been called")
        if server_row_disabled(server_row) or (
            retry_count > 0 and await self._server_disabled_or_removed(server_name)
        ):
            return self._refuse_disabled_pool_server(user_id, server_name, "resource")

        lookup, lookup_error = await self._pool_lookup_checked(
            server_row, user_id, server_name, force_refresh=retry_count > 0
        )
        if lookup_error is not None:
            return lookup_error
        access_token = lookup.token or ""

        url = str(server_row.get("url") or "")
        try:
            _validate_oauth_user_url(url)
        except ValueError as exc:
            log.warning(
                "mcp_pool.url_insecure server=%s scheme=%s",
                server_name,
                urllib.parse.urlparse(url).scheme,
            )
            return _structured_error(
                code="mcp_oauth_url_insecure",
                server=server_name,
                detail=str(exc),
            )

        self._cb_gate(server_name)

        cfg = _pool_cfg_from_row(server_row)
        key = (user_id, server_name)
        entry = await self._ensure_pool_entry(key)
        capture = entry.auth_capture
        try:
            sdk_result = await self._dispatch_pool_with_entry_call(
                entry=entry,
                key=key,
                cfg=cfg,
                access_token=access_token,
                sdk_call=lambda s: self._read_resource_with_cache(
                    s, server_name, uri, user_id=user_id
                ),
            )
        except asyncio.CancelledError:
            # Cancellation precedes shared-carrier auth handling; see _dispatch_pool.
            raise
        except _PoolServerDisabledError:
            return self._refuse_disabled_pool_server(user_id, server_name, "resource")
        except BaseException as exc:
            classification = self._classify_failure(exc, capture=capture)
            if classification == "auth_401":
                self._evict_session(key)
                if retry_count == 0:
                    log.debug(
                        "mcp_pool.auth_401_initial_resource server=%s user=%s exc=%s",
                        server_name,
                        user_id,
                        type(exc).__name__,
                    )
                    raise _PoolDispatchRetryRequested from None
                log.debug(
                    "mcp_pool.auth_401_retry_failed_resource server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                # No catalog drop: refresh SUCCEEDED, so this 401 is
                # RS-side (JWKS lag / audience / skew), not a dead
                # grant — see _evict_session's docstring.
                return _structured_error(
                    code="mcp_consent_required",
                    server=server_name,
                    detail=_token_rejected_detail(server_row),
                    consent_url=_build_consent_url(server_row),
                )
            if classification == "auth_403":
                self._evict_session(key)
                log.debug(
                    "mcp_pool.auth_403_resource server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                return await self._handle_auth_403(
                    user_id=user_id,
                    server_name=server_name,
                    server_row=server_row,
                    capture=capture,
                    kind="resource",
                )
            if classification == "transport":
                self._cb_record_failure(server_name)
                self._evict_session(key)
                log.debug(
                    "mcp_pool.transport_failure_resource server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                raise
            raise

        self._cb_record_success(server_name)
        return _decode_resource_result(sdk_result)

    async def _dispatch_pool_prompt(
        self,
        *,
        user_id: str,
        server_name: str,
        original_name: str,
        arguments: dict[str, str] | None,
        server_row: dict[str, Any],
        retry_count: int = 0,
    ) -> list[dict[str, Any]] | str:
        """Pool-side coroutine for prompt invocation (RFC §3.3).

        Mirror of :meth:`_dispatch_pool_resource` for the prompt path.
        Returns either the decoded list of expanded messages or a
        structured-error JSON string. Reuses the same token-classify,
        breaker-gate, URL-hygiene, carrier-race, classification and
        retry plumbing as the tool / resource dispatchers; only the SDK
        call differs.

        The dual return type (``list[dict[str, Any]] | str``) is shaped
        for the sync wrapper at :meth:`_dispatch_pool_prompt_sync` —
        it surfaces the structured-error string via
        :class:`RuntimeError` so the agent-loop's ``except Exception``
        block at the call site renders the JSON. Embedding error JSON
        in a single-element message list would pollute the prompt
        protocol (open question 1, plan §5).
        """
        if self._app_state is None:
            raise RuntimeError("Pool dispatch requires set_app_state() to have been called")
        if server_row_disabled(server_row) or (
            retry_count > 0 and await self._server_disabled_or_removed(server_name)
        ):
            return self._refuse_disabled_pool_server(user_id, server_name, "prompt")

        lookup, lookup_error = await self._pool_lookup_checked(
            server_row, user_id, server_name, force_refresh=retry_count > 0
        )
        if lookup_error is not None:
            return lookup_error
        access_token = lookup.token or ""

        url = str(server_row.get("url") or "")
        try:
            _validate_oauth_user_url(url)
        except ValueError as exc:
            log.warning(
                "mcp_pool.url_insecure server=%s scheme=%s",
                server_name,
                urllib.parse.urlparse(url).scheme,
            )
            return _structured_error(
                code="mcp_oauth_url_insecure",
                server=server_name,
                detail=str(exc),
            )

        self._cb_gate(server_name)

        cfg = _pool_cfg_from_row(server_row)
        key = (user_id, server_name)
        entry = await self._ensure_pool_entry(key)
        capture = entry.auth_capture
        try:
            sdk_result = await self._dispatch_pool_with_entry_call(
                entry=entry,
                key=key,
                cfg=cfg,
                access_token=access_token,
                sdk_call=lambda s: s.get_prompt(original_name, arguments=arguments),
            )
        except asyncio.CancelledError:
            # Cancellation precedes shared-carrier auth handling; see _dispatch_pool.
            raise
        except _PoolServerDisabledError:
            return self._refuse_disabled_pool_server(user_id, server_name, "prompt")
        except BaseException as exc:
            classification = self._classify_failure(exc, capture=capture)
            if classification == "auth_401":
                self._evict_session(key)
                if retry_count == 0:
                    log.debug(
                        "mcp_pool.auth_401_initial_prompt server=%s user=%s exc=%s",
                        server_name,
                        user_id,
                        type(exc).__name__,
                    )
                    raise _PoolDispatchRetryRequested from None
                log.debug(
                    "mcp_pool.auth_401_retry_failed_prompt server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                # No catalog drop: refresh SUCCEEDED, so this 401 is
                # RS-side (JWKS lag / audience / skew), not a dead
                # grant — see _evict_session's docstring.
                return _structured_error(
                    code="mcp_consent_required",
                    server=server_name,
                    detail=_token_rejected_detail(server_row),
                    consent_url=_build_consent_url(server_row),
                )
            if classification == "auth_403":
                self._evict_session(key)
                log.debug(
                    "mcp_pool.auth_403_prompt server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                return await self._handle_auth_403(
                    user_id=user_id,
                    server_name=server_name,
                    server_row=server_row,
                    capture=capture,
                    kind="prompt",
                )
            if classification == "transport":
                self._cb_record_failure(server_name)
                self._evict_session(key)
                log.debug(
                    "mcp_pool.transport_failure_prompt server=%s user=%s exc=%s",
                    server_name,
                    user_id,
                    type(exc).__name__,
                )
                raise
            raise

        self._cb_record_success(server_name)
        return _decode_prompt_result(sdk_result)

    def _drop_session_and_stamp(self, key: tuple[str, str], entry: PoolEntryState) -> None:
        """Drop the entry's session AND its notification debounce stamp.

        The structural pairing for every teardown path (the same
        rationale as ``PoolEntryState.drop_session``): the stamp must
        not outlive the transport, so a reconnect's first
        ``list_changed`` refreshes immediately — a path that nulled the
        session without the pop silently re-opens the stale-stamp hole
        where a post-reconnect change is debounced against a
        pre-collapse stamp. Safe on an already-session-less entry
        (owner death after an eviction): ``drop_session`` is idempotent
        and the pop is a no-op.
        """
        _clear_catalog_ttls(entry.session)
        entry.drop_session()
        self._purge_response_cache(key[1], user_id=key[0], include_public=False)
        for kind in _LIST_CHANGED_KINDS.values():
            self._last_pool_notification_refresh.pop((key, kind), None)

    def _evict_session(self, key: tuple[str, str]) -> None:
        """Drop the cached session on a pool entry; KEEP the catalog.

        Owner/streams left for reconnect. Auth/transport branches both call
        this — the next connect's ``_connect_one_pool`` tears down the stale
        owner lazily via its stale-entry guard (``_teardown_pool_entry``).
        Closing eagerly from here is incorrect: the transport cms live in the
        owner task and can only be unwound there (the one-cancel close
        protocol), which the next connect arranges. A session evicted with no
        following reconnect is reaped by idle eviction, which drives the same
        protocol.

        The catalog (``entry.tools`` / ``resources`` / ``prompts``) is
        deliberately RETAINED — the evict-session-keep-entry shape of
        ``_on_pool_owner_death`` (#836). Clearing it here removed the
        server's tools from the user's live sessions on the first failed
        dispatch (a transport blip, a 403, a double-401): the per-user
        maps rebuilt empty, the session-side ``is_mcp_tool`` gate
        closed, and with no re-prime path for a live session the tools
        never came back — which also made the breaker's half-open
        recovery and the consent / step-up cards unreachable (the model
        could no longer emit the name they need to fire). A session-less
        entry stays fully dispatchable: tool-name resolution never reads
        the catalog (``_resolve_pool_target`` is name + server-row
        based) and ``_dispatch_pool_with_entry_call`` connect-or-reuses,
        re-running discovery — post-reconnect drift self-corrects and
        the catalog-refresh notification fans out then.
        """
        evict = self._user_pool_entries.get(key)
        if evict is not None:
            self._drop_session_and_stamp(key, evict)
        else:
            self._purge_response_cache(key[1], user_id=key[0], include_public=False)

    def _evict_session_drop_catalog(self, key: tuple[str, str]) -> None:
        """Drop the cached session AND the entry's catalog contribution.

        The dead-grant flavor of :meth:`_evict_session`, used when the
        user's grant for this server is GONE — explicit disconnect
        (:meth:`evict_user_session`) or a dispatch that failed with the
        token-missing / grant-rejected class — so their live sessions
        SHOULD see the tools leave rather than keep offering a card for
        access that no longer exists (#836 cross-node convergence).
        Clearing the catalog also makes the eviction passes treat the
        entry as a droppable stub (``_entry_has_catalog`` is False), so
        it doesn't linger cooled behind a live listener.

        Session-drop prologue is delegated to :meth:`_evict_session` —
        owner/streams left for reconnect teardown exactly as there (the
        one-cancel close protocol). Callers that can race an in-flight
        connect must serialize via :meth:`_drop_catalog_locked` so a
        completing discovery can't republish the cleared catalog.

        ACCEPTED RESIDUAL (deliberate, after a rev-generation protocol
        proved buggier than the race it closed): a publisher already
        suspended across this drop — a ``list_changed`` refresh in
        flight, or a connect whose token was read pre-revocation and
        queued on ``open_lock`` ahead of us — can republish the catalog
        after the drop. The ghost is bounded and self-healing: any use
        of it fails the token lookup and re-schedules this drop
        (:meth:`_schedule_dead_grant_drop`, from dispatch AND priming),
        and a reconnected stale bearer dies at access-token expiry —
        the same bound every warm session already rides at revocation
        time.
        """
        self._evict_session(key)
        # The grant for this (user, server) is GONE — an outage advisory
        # for access the user no longer holds would be misleading, and with
        # the grant gone no healing connect can ever clear the record (prime
        # returns at the token lookup; zero catalog tools means no lazy
        # dispatch). The not-consented state has its own rails; the record
        # retires with the grant. Before the early returns below: the
        # record's stub is typically already catalog-less or dropped.
        self._pool_discovery_error.pop(key, None)
        evict = self._user_pool_entries.get(key)
        if evict is None:
            return
        if not self._entry_has_catalog(evict):
            # Already catalog-less (repeat drop from a racing dispatch,
            # or a never-discovered stub) — nothing to clear, and a
            # zero-delta fan-out would wake every session of the user
            # to rebuild an unchanged list.
            return
        evict.tools = None
        evict.skipped_tools = ()
        evict.resources = None
        evict.prompts = None
        # Wake the user's sessions so their merged tool / resource /
        # prompt lists shrink now, not at the next turn boundary.
        self._rebuild_and_notify_user_catalogs(key[0])

    def _lookup_grant_dead(self, lookup: TokenLookupResult) -> bool:
        """Does this failed lookup prove the grant is GONE?

        Derived from :func:`_pool_lookup_verdict` — the classification
        has ONE source, so the consent card the user sees and the
        catalog-drop convergence can never disagree by kind. True only
        when the infrastructure that could know is actually wired: the
        obo lookup returns kind="missing" for an unconfigured token
        store / storage too, and dropping a catalog on a boot-ordering
        window would strand live sessions until a fresh prime.
        Transient refresh failures and decrypt failures keep the
        catalog: access still exists.
        """
        if self._app_state is None or oauth_context(self._app_state).token_store is None:
            return False
        if self._storage is None:
            return False
        return _pool_lookup_verdict(lookup) == "mcp_consent_required"

    def _observed_pool_session(self, user_id: str, server_name: str) -> Any:
        """Snapshot the entry's session for a dead-grant observation.

        MUST be called BEFORE the classified lookup's first await (the
        callers' contract with :meth:`_schedule_dead_grant_drop`): a
        snapshot taken after those awaits can capture a session the
        consent-completion prime connected mid-lookup, and the drop
        would then evict the just-restored catalog it was designed to
        spare — the session has to predate the failure to count as the
        pre-observation transport.
        """
        entry = self._user_pool_entries.get((user_id, server_name))
        return entry.session if entry is not None else None

    async def _pool_lookup_checked(
        self,
        server_row: dict[str, Any],
        user_id: str,
        server_name: str,
        *,
        force_refresh: bool,
    ) -> tuple[TokenLookupResult, str | None]:
        """Classified pool lookup with its convergence pairing, ordering-safe.

        The ONE copy of the dispatch-side lookup protocol (three
        dispatchers): the dead-grant observation is taken synchronously
        BEFORE the lookup's first await — a session the
        consent-completion prime connects DURING the lookup must read
        as re-consent evidence at drop time, not as pre-observation —
        and the failed-lookup render is paired with its convergence
        drop via :meth:`_pool_lookup_failure`. Structuring the ordering
        here makes it un-violable per dispatch site. Returns
        ``(lookup, error)``; ``error`` is ``None`` exactly when the
        lookup carries a usable bearer.
        """
        observed_session = self._observed_pool_session(user_id, server_name)
        lookup = await self._pool_token_lookup(
            server_row, user_id, server_name, force_refresh=force_refresh
        )
        return lookup, self._pool_lookup_failure(
            lookup, server_name, server_row, user_id, observed_session=observed_session
        )

    def _pool_lookup_failure(
        self,
        lookup: TokenLookupResult,
        server_name: str,
        server_row: dict[str, Any],
        user_id: str,
        *,
        observed_session: Any,
    ) -> str | None:
        """Render a failed pool lookup AND pair it with its convergence drop.

        The pairing is the contract (one helper, three dispatchers): a
        dispatcher that rendered the error without scheduling the drop
        would keep offering revoked tools behind a consent card — the
        cross-node non-convergence #836 fixes, silently split by
        dispatch surface. Returns ``None`` exactly when *lookup*
        carries a usable bearer. ``observed_session`` is the caller's
        PRE-lookup snapshot (:meth:`_observed_pool_session`).
        """
        lookup_error = _pool_lookup_error(lookup, server_name, server_row)
        if lookup_error is not None:
            self._schedule_dead_grant_drop(
                lookup, (user_id, server_name), observed_session=observed_session
            )
        return lookup_error

    def _schedule_dead_grant_drop(
        self,
        lookup: TokenLookupResult,
        key: tuple[str, str],
        *,
        observed_session: Any,
    ) -> None:
        """Converge live sessions with a durably-gone grant (#836).

        Called on the mcp-loop wherever a classified lookup fails — the
        three dispatchers, session-start priming, and the obo
        credential gate. When :meth:`_lookup_grant_dead` confirms the
        grant is gone (revoked, disconnected, or unlinked — not an
        infrastructure blip), the (user, server) catalog is dropped so
        the tools leave the user's live sessions instead of dangling
        behind a consent card for access that no longer exists.
        Re-consent restores them via the consent-completion prime; obo
        re-login via the capture prime.

        SCHEDULED, never awaited: the locked drop can park behind a
        same-key dispatch holding ``open_lock`` across its entire SDK
        call — awaiting here stalled token-side errors past the sync
        timeout and charged the breaker they are documented to bypass.
        ``_spawn_background`` tracks the task so shutdown cancels it.

        ``observed_session`` is REQUIRED and must be snapshotted by the
        caller BEFORE the classified lookup's first await
        (:meth:`_observed_pool_session`): a warm session that already
        existed at observation time predates the revocation and must be
        evicted (the #836 warm case — dispatches short-circuit on the
        failed lookup without ever touching the session, so no 401 path
        would converge it), while only a session that CHANGED after the
        observation proves a later successful connect. Snapshotting
        here, after the lookup returned, would capture a session the
        consent-completion prime connected mid-lookup and evict the
        just-restored catalog.

        Skips when there is provably nothing to converge — no entry, or
        a session-less entry with no catalog. At scale every
        unconsented server classifies as a dead grant on every prime;
        spawning a tracked no-op task per (user, unconsented server)
        for that is pure mcp-loop overhead. A catalog appearing AFTER
        this check implies a successful connect, i.e. a lookup that
        succeeded after this one failed.
        """
        if not self._lookup_grant_dead(lookup):
            return
        entry = self._user_pool_entries.get(key)
        if entry is None or (entry.session is None and not self._entry_has_catalog(entry)):
            return
        self._spawn_background(
            self._drop_catalog_locked(
                key, skip_if_connected=True, observed_session=observed_session
            ),
            f"dead-grant catalog drop for '{key[1]}'",
        )

    async def _drop_catalog_locked(
        self,
        key: tuple[str, str],
        *,
        skip_if_connected: bool = False,
        observed_session: Any = None,
    ) -> None:
        """Serialize a catalog drop against an in-flight connect.

        ``_evict_session_drop_catalog`` alone races
        ``_connect_one_pool``: a connect already past the token check
        publishes its discovery AFTER the drop, resurrecting a revoked
        server's catalog with no remaining path that ever clears it.
        ``open_lock`` is held across a same-key dispatch's ENTIRE SDK
        call (the carrier serialization), so this wait can be a full
        tool-call long — which is why every caller schedules it as a
        tracked background task rather than awaiting it inline.

        ``skip_if_connected`` is the dead-grant flavor's re-validation:
        a dispatch-scheduled drop can be parked long enough for the
        user to RE-CONSENT and the consent-completion prime to connect
        and publish a fresh catalog — clearing that would strand the
        just-restored tools (nothing re-primes until a new session).
        Re-consent evidence is a session DIFFERENT from
        ``observed_session`` — the one snapshotted when the dead grant
        was discovered (``_schedule_dead_grant_drop``): connects
        resolve their bearer through the classified lookup first, so a
        session created after the failed lookup implies a grant that
        was valid again at its connect. The session that was ALREADY
        live at observation time predates the revocation and is
        evicted along with the catalog — a warm transport is exactly
        how the #836 warm case dangles, since failed lookups
        short-circuit dispatch before any 401 could evict it. Callers
        without an observation leave ``observed_session=None``, which
        treats any live session as re-consent evidence (the cold
        case). The explicit-revocation path passes
        ``skip_if_connected=False``: it must clear even (especially)
        warm sessions.

        Bounded residual, accepted: if the entry is fully dropped,
        re-created, connected, and COOLED between the observation and
        this drop running, the stale drop clears that fresh cooled
        catalog — it self-heals at next use (the grant is alive, so
        dispatch/prime reconnects and republishes), and the window
        requires a full connect-and-cool cycle inside task-scheduling
        latency.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None:
            self._purge_response_cache(key[1], user_id=key[0], include_public=False)
            return
        async with entry.open_lock:
            if (
                skip_if_connected
                and entry.session is not None
                and entry.session is not observed_session
            ):
                return
            self._evict_session_drop_catalog(key)

    def _refuse_disabled_pool_server(
        self,
        user_id: str,
        server_name: str,
        kind: Literal["tool", "resource", "prompt"],
    ) -> str:
        """Refuse a pool call to a server an administrator has disabled or removed.

        The pool dispatchers check the row the resolver read for the call, before the token lookup,
        and a retry reads it again before its forced refresh, so a disabled server's grant is
        neither refreshed nor minted for it, on every host from the commit without waiting for its
        reload. Each call reads the row again once it holds its pool entry, which also refuses a
        server removed meanwhile. Each refusal is logged at INFO, so an operator can see a disabled
        server still being called, and takes the server out of the user's live sessions
        (:meth:`_schedule_disabled_server_drop`).
        """
        log.info(
            "mcp_pool.server_disabled_refused",
            server_name=server_name,
            user_id=user_id,
            kind=kind,
        )
        self._schedule_disabled_server_drop((user_id, server_name))
        return _structured_error(
            code="mcp_server_disabled", server=server_name, detail=_SERVER_DISABLED_DETAIL
        )

    def _schedule_disabled_server_drop(self, key: tuple[str, str]) -> None:
        """Take a disabled server's tools, resources and prompts out of the user's sessions.

        The session goes at once, without the entry's lock, so list-change refreshes parked on
        the lock return at their session check instead of making list calls with the user's
        bearer ahead of the drop. The catalog is cleared under the lock by
        :meth:`_drop_disabled_server_catalog`, which is scheduled rather than awaited because a
        same-key call can hold the lock for its whole SDK call. An entry with nothing to clear
        is skipped.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None or (entry.session is None and not self._entry_has_catalog(entry)):
            return
        self._evict_session(key)
        self._spawn_background(
            self._drop_disabled_server_catalog(key),
            f"disabled-server catalog drop for '{key[1]}'",
        )

    async def _drop_disabled_server_catalog(self, key: tuple[str, str]) -> None:
        """Clear a disabled or removed server's catalog for one user, unless it was enabled again.

        The row is read again under the lock: a server enabled while this waited may have been
        primed again meanwhile, and clearing its catalog then would strand its tools until a
        new session. A read that fails keeps the catalog, and an entry an earlier drop already
        cleared is skipped before the read.
        """
        entry = self._user_pool_entries.get(key)
        if entry is None:
            return
        async with entry.open_lock:
            if entry.session is None and not self._entry_has_catalog(entry):
                return
            if not await self._server_disabled_or_removed(key[1]):
                return
            self._evict_session_drop_catalog(key)

    async def _handle_auth_403(
        self,
        *,
        user_id: str,
        server_name: str,
        server_row: dict[str, Any],
        capture: _AuthCapture,
        kind: Literal["tool", "resource", "prompt"] = "tool",
    ) -> str:
        """Map a 403 + WWW-Authenticate into a structured error.

        ``error="insufficient_scope"`` becomes ``mcp_insufficient_scope``
        with the parsed ``scope=...`` set so the dashboard renderer
        can construct an authorize URL with the union of original +
        new scopes — re-consenting with the original scopes alone
        would loop because the AS would re-issue the same insufficient
        token. Other 403s become a generic per-operation forbidden
        code (``mcp_tool_call_forbidden`` / ``mcp_resource_read_forbidden``
        / ``mcp_prompt_get_forbidden``) so the dashboard renderer can
        special-case the message. The user lacks permission and a
        step-up wouldn't help; no retry.

        Both branches now emit an audit event via
        :func:`emit_oauth_failure_audit` carrying the ``kind`` and
        resolved error ``code`` so operators can distinguish tool-call
        vs resource-read vs prompt-get 403s for the same
        ``(user, server)`` and detect cross-tenant probing of generic
        forbidden surfaces.
        """
        header = capture.www_authenticate or ""
        error_token = parse_www_authenticate_error(header)
        if error_token == "insufficient_scope":
            scopes = parse_www_authenticate_scope(header)
            scopes = scopes[:MAX_INSUFFICIENT_SCOPE_REPORTED]
            await emit_oauth_failure_audit(
                app_state=self._app_state,
                user_id=user_id,
                server_name=server_name,
                server_row=server_row,
                kind=kind,
                code="mcp_insufficient_scope",
                scopes=scopes,
            )
            return _structured_error(
                code="mcp_insufficient_scope",
                server=server_name,
                detail=_pool_error_detail(server_row, "insufficient_scope", kind=kind),
                scopes_required=list(scopes),
                consent_url=_build_consent_url(server_row, scopes_required=list(scopes)),
            )
        forbidden_code = {
            "tool": "mcp_tool_call_forbidden",
            "resource": "mcp_resource_read_forbidden",
            "prompt": "mcp_prompt_get_forbidden",
        }[kind]
        forbidden_detail = {
            "tool": "Tool call forbidden by upstream policy.",
            "resource": "Resource read forbidden by upstream policy.",
            "prompt": "Prompt invocation forbidden by upstream policy.",
        }[kind]
        await emit_oauth_failure_audit(
            app_state=self._app_state,
            user_id=user_id,
            server_name=server_name,
            server_row=server_row,
            kind=kind,
            code=forbidden_code,
        )
        return _structured_error(
            code=forbidden_code,
            server=server_name,
            detail=forbidden_detail,
        )

    async def _dispatch_pool_with_entry_call(
        self,
        *,
        entry: PoolEntryState,
        key: tuple[str, str],
        cfg: dict[str, Any],
        access_token: str,
        sdk_call: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """Hold ``entry.open_lock`` across connect-or-reuse AND ``sdk_call``.

        ``sdk_call`` is a closure that takes the SDK ``ClientSession``
        and returns an awaitable. The dispatcher passes
        ``lambda s: s.call_tool(name, args)`` for tools,
        ``lambda s: s.read_resource(uri)`` for resources, and
        ``lambda s: s.get_prompt(name, arguments=args)`` for prompts.

        Lock held across the SDK call because the entry's
        ``_AuthCapture`` is keyed off the httpx2 event hook; releasing
        the lock would let a concurrent same-(user, server) dispatch
        overwrite the carrier mid-flight and attribute one caller's
        auth failure to another. Holding the lock serialises
        same-(user, server) calls — acceptable because that contention
        scenario is rare in practice.

        Reset of ``entry.auth_capture`` and ``entry.auth_fired_event``
        happens under the lock before the SDK call — see
        :class:`PoolEntryState` for why the carrier is entry-owned.

        ``entry.in_flight`` accounting is preserved for the eviction
        interlock — belt-and-braces since ``open_lock.locked()``
        already signals "do not evict", but the in-flight counter
        remains the source of truth for
        :meth:`_close_pool_entry_if_idle`.

        Every call re-reads the server's row once it holds the lock: the row it was resolved with
        predates the token lookup and any wait for the lock, and an administrator may have
        disabled or removed the server meanwhile (:class:`_PoolServerDisabledError`). A read
        that fails leaves the call to the row it was resolved with. The read runs inside the
        lock, so same-entry calls queued behind each other each pay one in turn.
        """
        async with entry.open_lock:
            if await self._server_disabled_or_removed(key[1]):
                raise _PoolServerDisabledError
            entry.last_used = time.monotonic()
            self._user_pool_last_used[key] = entry.last_used
            entry.auth_capture.reset(negotiated=entry.auth_capture.negotiated)
            entry.auth_fired_event.clear()
            session = entry.session
            if (
                session is not None
                and entry.bound_token is not None
                and entry.bound_token != access_token
            ):
                # The stored token refreshed since this session connected. The
                # pooled httpx2 client's Authorization header is frozen at connect
                # (_connect_one_pool), so a warm session would replay the now-
                # stale bearer and eat a guaranteed upstream 401 before the
                # auth_401 retry could heal it. Proactively reconnect to rebind
                # the current token: _connect_one_pool tears down the old
                # owner/streams, and entry.tools is retained (catalog intact), so
                # this is a transparent in-place token rotation — attempt #0 now
                # carries a valid bearer.
                #
                # ``bound_token is not None`` gate: only rotate when this session
                # was established through ``_connect_one_pool`` (which records the
                # bearer). A directly-injected session (None bind token) is left
                # to the existing auth_401 retry path — and is the shape unit
                # tests use, so this avoids spurious reconnects there.
                log.debug("mcp_pool.token_rotated_reconnect user=%s server=%s", key[0], key[1])
                session = None
            if session is None:
                # Lazy connect — also covers post-eviction recovery.
                fresh = await self._connect_one_pool(
                    key,
                    cfg,
                    access_token,
                    auth_capture=entry.auth_capture,
                    auth_fired_event=entry.auth_fired_event,
                )
                session = fresh.session
                if session is None:
                    raise RuntimeError(f"Pool connect for {key!r} produced no session")
                entry.auth_capture.reset(negotiated=entry.auth_capture.negotiated)
                entry.auth_fired_event.clear()
            entry.in_flight += 1
            try:

                async def _await_sdk_call() -> Any:
                    return await sdk_call(session)

                return await self._await_session_call(
                    _await_sdk_call(),
                    owner=entry.owner_task,
                    capture=entry.auth_capture,
                    fired_event=entry.auth_fired_event,
                )
            finally:
                entry.in_flight -= 1

    # -- resource read -------------------------------------------------------

    def _match_template(self, uri: str, *, user_id: str | None = None) -> tuple[str, str] | None:
        """Find the longest matching template prefix for an expanded URI.

        Returns ``(server_name, template_uri)`` or *None* if no match.
        Uses ``startswith`` longest-prefix matching.

        Per scope decision 0.1, when ``user_id is not None`` the
        per-user template index is consulted FIRST; static templates
        only run as a fallback. This keeps a user's own scoped templates
        authoritative within their namespace and avoids surprising
        static→pool fallthrough that would attach a per-user bearer
        to a server the operator believed was the same name.
        """
        best: tuple[str, str] | None = None
        best_len = 0
        if user_id is not None:
            for prefix, mapping in (self._user_template_prefixes.get(user_id) or {}).items():
                if uri.startswith(prefix) and len(prefix) > best_len:
                    best = mapping
                    best_len = len(prefix)
            if best is not None:
                return best
        for prefix, mapping in self._template_prefixes.items():
            if uri.startswith(prefix) and len(prefix) > best_len:
                best = mapping
                best_len = len(prefix)
        return best

    def read_resource_sync(
        self,
        uri: str,
        *,
        user_id: str | None = None,
        timeout: int = 120,
        is_interactive_for_consent: bool = True,
    ) -> str:
        """Read a resource by URI synchronously (blocks the calling thread).

        Returns text content for ``TextResourceContents``, or base64 data
        for ``BlobResourceContents``.

        When ``user_id`` is supplied AND the URI resolves to a pool
        entry (per scope decision 0.1, per-user-first), dispatch goes
        through the per-(user, server) pool with the same 401 / 403 /
        consent-required handling as :meth:`call_tool_sync`. Otherwise
        the call uses the shared static connection.
        """
        # Phase 7b — per-user-first pool dispatch.
        if user_id and self._app_state is not None and self._storage is not None:
            pool_target = self._resolve_pool_target_resource(uri, user_id)
            if pool_target is not None:
                return self._dispatch_pool_resource_sync(
                    user_id=user_id,
                    server_name=pool_target[0],
                    uri=pool_target[1],
                    server_row=pool_target[2],
                    timeout=timeout,
                    is_interactive_for_consent=is_interactive_for_consent,
                )

        mapping = self._resource_map.get(uri)
        if mapping is None:
            # Fall back to template prefix matching for expanded URIs
            mapping = self._match_template(uri)
        if mapping is None:
            # Per-user resources whose static lookup misses fall through here
            # only when the user has no pool entry for the server. A pool
            # entry exists in ``_user_resource_map`` only AFTER discovery; the
            # pool resolver tried it above and returned None (no oauth_user
            # row).
            if (
                user_id is not None
                and (self._user_resource_map.get(user_id) or {}).get(uri) is not None
            ):
                # Per-user map carries this URI but the resolver could not
                # match it to an oauth_user server row; this is an internal
                # inconsistency.
                raise ValueError(f"Unknown MCP resource: {uri} (per-user map / DB mismatch)")
            raise ValueError(f"Unknown MCP resource: {uri}")
        server_name, _ = mapping

        self._cb_gate(server_name)

        state = self._static_servers.get(server_name)
        session = state.session if state is not None else None
        if session is None:
            session = self._cb_auto_reconnect(server_name)

        future = self._submit_root(
            lambda: self._static_session_op(
                server_name,
                self._read_resource_with_cache(session, server_name, uri),
                session=session,
            )
        )
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP resource read timed out after {timeout}s") from None
        try:
            result = future.result()
        except Exception as exc:
            self._record_and_evict_on_dead_transport(server_name, exc, session=session)
            raise

        self._cb_record_success(server_name)
        return _decode_resource_result(result)

    # -- prompt invocation ---------------------------------------------------

    def get_prompt_sync(
        self,
        prefixed_name: str,
        arguments: dict[str, str] | None = None,
        *,
        user_id: str | None = None,
        timeout: int = 30,
        is_interactive_for_consent: bool = True,
    ) -> list[dict[str, Any]]:
        """Invoke an MCP prompt synchronously and return expanded messages.

        Returns a list of ``{role: str, content: str}`` dicts.

        When ``user_id`` is supplied AND ``prefixed_name`` resolves to a
        pool entry, dispatch goes through the per-(user, server) pool
        with the same 401 / 403 / consent-required handling as
        :meth:`call_tool_sync`. Otherwise the call uses the shared static connection.

        Pool error path: structured-error responses (consent required,
        decrypt failure, insufficient scope, etc.) are surfaced via
        :class:`RuntimeError` so the agent-loop's existing
        ``except Exception`` block at the call site renders the error
        message. The return type stays ``list[dict[str, Any]]`` because
        embedding error JSON in a single-element message list would
        pollute the prompt protocol.
        """
        # Phase 7b — pool dispatch (per-user-first, scope decision 0.1).
        static_mapping = self._prompt_map.get(prefixed_name)
        static_server: str | None = None
        static_original: str | None = None
        if static_mapping is not None:
            static_server, static_original = static_mapping

        if user_id and self._app_state is not None and self._storage is not None:
            pool_target = self._resolve_pool_target_prompt(
                prefixed_name, static_server, static_original
            )
            if pool_target is not None:
                return self._dispatch_pool_prompt_sync(
                    user_id=user_id,
                    server_name=pool_target[0],
                    original_name=pool_target[1],
                    arguments=arguments,
                    server_row=pool_target[2],
                    timeout=timeout,
                    is_interactive_for_consent=is_interactive_for_consent,
                )

        if static_mapping is None:
            # Per-user prompts whose static lookup misses fall through here
            # only when the user has no pool entry for the server. A pool
            # entry exists in ``_user_prompt_map`` only AFTER discovery; the
            # pool resolver tried it above and returned None (no oauth_user
            # row).
            if (
                user_id is not None
                and (self._user_prompt_map.get(user_id) or {}).get(prefixed_name) is not None
            ):
                # Per-user map carries this prefixed name but the resolver
                # could not match it to an oauth_user server row; this is
                # an internal inconsistency.
                raise ValueError(
                    f"Unknown MCP prompt: {prefixed_name} (per-user map / DB mismatch)"
                )
            raise ValueError(f"Unknown MCP prompt: {prefixed_name}")
        server_name, original_name = static_mapping

        self._cb_gate(server_name)

        state = self._static_servers.get(server_name)
        session = state.session if state is not None else None
        if session is None:
            session = self._cb_auto_reconnect(server_name)

        future = self._submit_root(
            lambda: self._static_session_op(
                server_name, session.get_prompt(original_name, arguments=arguments), session=session
            )
        )
        try:
            future.exception(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP prompt retrieval timed out after {timeout}s") from None
        try:
            result = future.result()
        except Exception as exc:
            self._record_and_evict_on_dead_transport(server_name, exc, session=session)
            raise

        self._cb_record_success(server_name)
        return _decode_prompt_result(result)

    def evict_user_session(self, user_id: str, server_name: str) -> None:
        """Drop the cached pool session AND catalog for ``(user_id, server_name)``.

        Sync entry point for the OAuth revoke handler: the user
        explicitly disconnected the server, so the session is dropped
        and — unlike the dispatch-failure eviction (#836) — the user's
        catalog view of the server is removed and their live sessions
        notified (:meth:`_evict_session_drop_catalog`). Idempotent —
        a missing key is a silent no-op. Fire-and-forget: schedules
        onto the mcp-loop and returns immediately without waiting for
        the future. Best-effort: a closed loop or scheduling failure
        logs at info level; never raises.
        """
        loop = self._loop
        if loop is None:
            self._purge_response_cache(server_name, user_id=user_id, include_public=False)
            return
        key = (user_id, server_name)

        async def _spawn_tracked() -> None:
            # ``_spawn_background`` is loop-thread-only — hop first.
            # Tracking matters: the locked drop can park behind a
            # same-key dispatch's long SDK call, and an untracked task
            # still pending at shutdown is abandoned with "Task was
            # destroyed but it is pending!" noise; tracked tasks are
            # cancelled by shutdown().
            self._spawn_background(
                self._drop_catalog_locked(key),
                f"revocation catalog drop for '{server_name}'",
            )

        try:
            # Locked: an in-flight connect completing its discovery
            # after an unserialized drop would republish (resurrect)
            # the revoked catalog with nothing left to clear it.
            self._submit_root(_spawn_tracked)
        except MCPShutdownError as exc:
            self._purge_response_cache(server_name, user_id=user_id, include_public=False)
            log.info(
                "mcp_pool.evict_user_session_failed server=%s user=%s error=%s",
                server_name,
                user_id,
                type(exc).__name__,
            )


# ---------------------------------------------------------------------------
# Pool helpers (module-level)
# ---------------------------------------------------------------------------


def _decode_tool_result(result: mcp_types.CallToolResult) -> str | list[dict[str, Any]]:
    """Normalize SDK content to one text body followed by supported images.

    Images follow the upload policy and share one decoded-byte budget per result. The session
    replaces inline images with content-addressed attachment references before admitting a turn.
    Consumers call this on their synchronous worker, outside the MCP event loop.
    Text-only results, structured-only results and error prefixes retain their existing shape.
    Text/image interleaving is not supported: text order and image order survive independently.
    Joining text here keeps the existing whole-result guard and storage contracts intact.
    """
    parts: list[dict[str, Any]] = []
    image_bytes = 0
    for item in result.content:
        if isinstance(item, mcp_types.TextContent):
            parts.append({"type": "text", "text": item.text})
        elif isinstance(item, mcp_types.ImageContent):
            try:
                if item.mime_type not in MODEL_IMAGE_MIMES:
                    raise ValueError("unsupported image MIME type; use PNG, JPEG or WebP")
                remaining = IMAGE_SIZE_CAP - image_bytes
                if len(item.data) > 4 * ((remaining + 2) // 3):
                    raise ValueError("image result exceeds byte limit")
                raw = base64.b64decode(item.data, validate=True)
                if len(raw) > remaining:
                    raise ValueError("image result exceeds byte limit")
                if sniff_image_mime(raw) != item.mime_type:
                    raise ValueError("image bytes do not match MIME type")
                _kind, _mime, rejection = classify_upload("tool-image", item.mime_type, raw)
                if rejection is not None:
                    raise ValueError(rejection.message)
                validate_image(raw)
                stored = stored_upload_content("image", raw)
                size = max(len(raw), len(stored))
                if size > remaining:
                    raise ValueError("image result exceeds byte limit")
            except ValueError as exc:
                parts.append({"type": "text", "text": f"[MCP image omitted: {exc}]"})
                continue
            image_bytes += size
            encoded = base64.b64encode(stored).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{item.mime_type};base64,{encoded}"},
                }
            )
        elif isinstance(item, mcp_types.AudioContent):
            parts.append(
                {"type": "text", "text": f"[{item.mime_type} data, {len(item.data)} bytes]"}
            )
        else:
            parts.append({"type": "text", "text": str(item)})
    if image_bytes:
        text = "\n".join(p["text"] for p in parts if p["type"] == "text")
        if result.is_error:
            text = "Error: MCP tool returned an error." + ("\n" + text if text else "")
        images = [p for p in parts if p["type"] == "image_url"]
        if not text:
            text = f"[{len(images)} image{'s' if len(images) != 1 else ''} attached]"
        return [{"type": "text", "text": text}, *images]
    if parts:
        output = "\n".join(p["text"] for p in parts)
    elif result.structured_content is not None:
        output = json.dumps(result.structured_content)
    else:
        output = "(no output)"
    if result.is_error:
        output = f"Error: {output}"
    return output


def _decode_resource_result(result: mcp_types.ReadResourceResult) -> str:
    """Render an MCP ``resources/read`` result into the string the agent sees.

    Walks ``result.contents`` collecting text parts (TextResourceContents)
    and base64 data (BlobResourceContents). Shared by the static and pool
    resource-read paths.
    """
    parts: list[str] = []
    for item in result.contents:
        if isinstance(item, mcp_types.TextResourceContents):
            parts.append(item.text)
        elif isinstance(item, mcp_types.BlobResourceContents):
            parts.append(item.blob)
        else:
            parts.append(str(item))
    return "\n".join(parts) if parts else "(empty resource)"


def _decode_prompt_result(result: mcp_types.GetPromptResult) -> list[dict[str, Any]]:
    """Render an MCP ``prompts/get`` result into the list-of-messages
    the agent sees. Shared by the static and pool prompt-get paths.
    """
    messages: list[dict[str, Any]] = []
    for msg in result.messages:
        content = msg.content
        text = content.text if isinstance(content, mcp_types.TextContent) else str(content)
        messages.append({"role": msg.role, "content": text})
    return messages


def _structured_error(
    *,
    code: str,
    server: str,
    detail: str,
    scopes_required: list[str] | None = None,
    consent_url: str | None = None,
) -> str:
    """Encode a pool-dispatch failure as a JSON string.

    Returned to the agent through ``_exec_mcp_tool`` so the LLM can
    narrate "tool unavailable, consent required" rather than crashing
    the workstream. Schema covers ``mcp_consent_required``,
    decrypt-failure (``mcp_token_undecryptable_key_unknown``), and the
    ``mcp_insufficient_scope`` step-up shape.

    ``scopes_required`` is omitted from the payload when ``None`` —
    the dashboard renderer keys on its presence to construct an
    authorize URL with the union of original + new scopes.

    ``consent_url`` is omitted when ``None``. When present it carries a
    relative ``/v1/api/mcp/oauth/start?...`` path the dashboard can
    open in a popup. Only emitted for user-actionable codes
    (``mcp_consent_required``, ``mcp_insufficient_scope``); operator-
    actionable codes (key-unknown, URL-insecure, generic forbidden)
    intentionally omit it because re-consent doesn't help.

    Operator-actionable encryption-key fingerprints are intentionally
    NOT included in this payload: they are already captured server-side
    via :meth:`MCPTokenStore._audit_decrypt_failure`, and exposing them
    to the LLM (and through it to the model provider) would be
    unnecessary disclosure.
    """
    err: dict[str, Any] = {
        "code": code,
        "server": server,
        "detail": detail,
    }
    if scopes_required is not None:
        err["scopes_required"] = scopes_required
    if consent_url is not None:
        err["consent_url"] = consent_url
    return json.dumps({"error": err})


# Structured-error codes that represent a deferred-consent need.  When
# encountered on a non-interactive call (chat / scheduled), the sync
# dispatcher persists a row to ``mcp_pending_consent`` so the dashboard
# badge can surface the deferred work later.  Operator-actionable codes
# (key-unknown, url-insecure, *_forbidden) are intentionally excluded —
# the user cannot resolve them by completing a consent flow.
_PENDING_CONSENT_PERSIST_CODES: frozenset[str] = frozenset(
    {"mcp_consent_required", "mcp_insufficient_scope"}
)


def _parse_pending_consent_envelope(
    result: str,
) -> tuple[str, list[str] | None] | None:
    """Extract ``(error_code, scopes_required)`` from a structured-error JSON.

    Returns ``None`` when the envelope's ``code`` is not in
    :data:`_PENDING_CONSENT_PERSIST_CODES`.  Callers should already have
    gated on :func:`_is_structured_error`; this helper deliberately
    re-parses (cheap on the failure path) rather than threading the
    decoded dict through the sync-dispatcher hot path.

    Defends against non-dict JSON values (``null``, strings, numbers)
    via the same ``isinstance(decoded, dict)`` guard
    :func:`_is_structured_error` uses, so a misuse from a future caller
    that bypasses the structured-error contract surfaces as a clean
    ``None`` rather than an ``AttributeError`` propagating out of the
    sync dispatcher's hot path.
    """
    try:
        decoded = json.loads(result)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(decoded, dict):
        return None
    err = decoded.get("error")
    if not isinstance(err, dict):
        return None
    code = err.get("code", "")
    if code not in _PENDING_CONSENT_PERSIST_CODES:
        return None
    scopes = err.get("scopes_required")
    if isinstance(scopes, list):
        # Defense-in-depth scope filter — production paths construct
        # this list via ``parse_www_authenticate_scope`` which already
        # validates and caps, but the helper is reusable; re-applying
        # the predicate here forecloses any future caller that bypasses
        # the upstream filter from landing attacker-controlled bytes in
        # ``mcp_pending_consent.scopes_required``.  Type-filter BEFORE
        # ``is_valid_scope_token`` so non-string entries (``None``,
        # ints) don't slip through as their ``str()`` repr (e.g.
        # ``None`` → ``"None"`` passes the ASCII grammar).  Cap mirrors
        # ``MAX_INSUFFICIENT_SCOPE_REPORTED`` semantics.
        cleaned = [s for s in scopes if isinstance(s, str) and is_valid_scope_token(s)]
        return code, cleaned[:MAX_INSUFFICIENT_SCOPE_REPORTED]
    return code, None


def _is_structured_error(result: str) -> bool:
    """Return True if *result* parses as a :func:`_structured_error` envelope.

    Used by :meth:`MCPClientManager._dispatch_pool_sync` /
    :meth:`MCPClientManager._dispatch_pool_resource_sync` to convert the
    dispatcher's success-shape return into a raised ``RuntimeError``, so
    the session-layer ``except`` branch fires uniformly across tool /
    resource / prompt dispatchers. The prompt path uses an
    ``isinstance(result, str)`` hack that doesn't generalize because
    tools and resources return ``str`` on success too.
    """
    if not isinstance(result, str) or not result.startswith('{"error":'):
        return False
    try:
        decoded = json.loads(result)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return False
    if not isinstance(decoded, dict):
        return False
    err = decoded.get("error")
    if not isinstance(err, dict):
        return False
    code = err.get("code")
    return isinstance(code, str) and code.startswith("mcp_")


def _build_consent_url(
    server_row: dict[str, Any],
    *,
    scopes_required: list[str] | None = None,
) -> str | None:
    """Build a consent URL the dashboard can open in a popup.

    Returns ``None`` when ``server_row`` is not configured for
    ``auth_type=oauth_user`` (defensive — a structured error for a
    static-auth server should not advertise a consent flow).

    The ``return_url`` query param is intentionally not baked in: the
    dashboard JS appends ``window.location.href`` at click time,
    matching the existing admin.js connect-button pattern. The scope
    set is passed through so the step-up flow can union with the
    server's configured scopes server-side at /start.
    """
    if server_row.get("auth_type") != "oauth_user":
        return None
    server_name = str(server_row.get("name") or "")
    if not server_name:
        return None
    qs = "server=" + urllib.parse.quote(server_name, safe="")
    if scopes_required:
        scopes_str = " ".join(scopes_required)
        qs += "&scopes=" + urllib.parse.quote(scopes_str, safe="")
    return f"/v1/api/mcp/oauth/start?{qs}"


# The refusal of a call to a disabled or removed pool server: the same for every auth model, and
# not retryable by the model.
_SERVER_DISABLED_DETAIL = (
    "This MCP server has been disabled or removed by an administrator. Operator action required."
)

# User-facing remediation copy for every (auth model, failure situation) a
# pool-backed dispatch can surface. Consolidated into ONE table so the
# oauth_user-vs-oauth_obo split lives in a single place instead of a branch
# fanned across four helpers: a lookup situation that must show obo re-login /
# admin guidance can't silently keep oauth_user's "re-consent at a per-server
# flow that doesn't exist for obo" copy — the exact wrong-remediation bug this
# feature's review caught repeatedly. ``{kind}`` / ``{kind_cap}`` are filled per
# call (only the insufficient_scope rows use them; other rows ignore them).
_POOL_ERROR_DETAIL: dict[tuple[str, str], str] = {
    ("oauth_user", "missing"): "No token for user. Consent flow required.",
    ("oauth_obo", "missing"): (
        "No sign-in credential for this account. Sign in to Turnstone again to reconnect."
    ),
    ("oauth_user", "refresh_failed"): "Refresh token rejected. Re-consent required.",
    ("oauth_obo", "refresh_failed"): (
        "Sign-in credential was rejected for this server. Sign in to Turnstone "
        "again; if it keeps failing, your administrator may need to grant access."
    ),
    ("oauth_user", "insufficient_scope"): (
        "{kind_cap} requires elevated scopes. Re-consent flow with new scopes required."
    ),
    ("oauth_obo", "insufficient_scope"): (
        "This {kind} needs additional permissions your sign-in token does not "
        "carry. Ask your administrator to grant the required access (add the "
        "scope to the server, or widen your delegated permissions at the "
        "identity provider)."
    ),
    ("oauth_user", "token_rejected"): "Refreshed token still rejected. Re-consent required.",
    ("oauth_obo", "token_rejected"): (
        "Server rejected a freshly issued sign-in token. This usually means the "
        "server's audience setting doesn't match what the server expects — ask "
        "your administrator to check it."
    ),
}


def _pool_error_detail(server_row: dict[str, Any], situation: str, *, kind: str = "") -> str:
    """Remediation copy for *situation* on *server_row*, chosen by auth model.

    Single lookup into :data:`_POOL_ERROR_DETAIL` — the ONE place the
    oauth_user-vs-oauth_obo decision is made — so no dispatch site can pair a
    situation with the wrong auth model's copy. ``oauth_obo`` rows never have a
    per-server consent flow (``_build_consent_url`` returns None), so their copy
    points at a re-login / administrator remedy rather than a dead-end consent
    card; everything else is treated as ``oauth_user``.
    """
    model = "oauth_obo" if server_row.get("auth_type") == "oauth_obo" else "oauth_user"
    template = _POOL_ERROR_DETAIL[(model, situation)]
    # Only the insufficient_scope rows carry {kind}/{kind_cap}; the rest are
    # plain strings. Format ONLY when a kind is supplied so a future message
    # containing a literal brace (a scope/JSON example) can't raise inside this
    # error-rendering path and turn a clean structured error into a 500.
    if kind:
        return template.format(kind=kind, kind_cap=kind.capitalize())
    return template


def _consent_missing_detail(server_row: dict[str, Any]) -> str:
    """Detail for a ``missing`` token lookup (see :func:`_pool_error_detail`).

    Kept as a named wrapper (unlike the single-use situations, which call
    :func:`_pool_error_detail` directly) because it has multiple callers.
    """
    return _pool_error_detail(server_row, "missing")


def _token_rejected_detail(server_row: dict[str, Any]) -> str:
    """Detail for a 401 that survived one forced refresh (see :func:`_pool_error_detail`).

    Named wrapper because the three sync dispatchers each surface it.
    """
    return _pool_error_detail(server_row, "token_rejected")


def _pool_lookup_error(
    lookup: TokenLookupResult, server_name: str, server_row: dict[str, Any]
) -> str | None:
    """Map a failed pool token lookup to its structured error; ``None`` on success.

    Single copy of the lookup-kind → structured-error RENDERING shared by
    the tool / resource / prompt dispatchers — previously three hand-synced
    copies that every auth-model change had to edit in lockstep. Returns
    ``None`` exactly when *lookup* carries a non-empty bearer. The
    CLASSIFICATION lives in :func:`_pool_lookup_verdict`; this function
    only chooses per-kind detail copy for the code it returns.
    """
    # Literal ``code=`` strings in each branch (not ``code=verdict``) so the
    # consent-url sibling audit (tests/test_mcp_consent_url_sibling_audit.py)
    # keeps seeing these sites — a variable code is invisible to its scan.
    verdict = _pool_lookup_verdict(lookup)
    if verdict is None:
        return None
    if verdict == "mcp_token_undecryptable_key_unknown":
        return _structured_error(
            code="mcp_token_undecryptable_key_unknown",
            server=server_name,
            detail=(
                "Stored token cannot be decrypted by any installed encryption key. "
                "Operator action required."
            ),
        )
    if verdict == "mcp_refresh_unavailable":
        # Transient refresh failure (AS/network blip) — the token was kept;
        # a retry may succeed once the AS recovers. Retryable, NOT re-consent.
        return _structured_error(
            code="mcp_refresh_unavailable",
            server=server_name,
            detail="Token refresh temporarily failed; please retry.",
        )
    # verdict == "mcp_consent_required": pick the detail by kind.
    if lookup.kind == "refresh_failed":
        # The ``mcp_server.oauth.token_revoked`` audit was already emitted by
        # the classified lookup when it deleted the row; no second audit here.
        detail = _pool_error_detail(server_row, "refresh_failed")
    else:
        # kind == "missing", or the barely-reachable empty-token fallback —
        # auth-model-aware so an obo row never shows per-server-consent copy
        # + a null consent_url.
        detail = _consent_missing_detail(server_row)
    return _structured_error(
        code="mcp_consent_required",
        server=server_name,
        detail=detail,
        consent_url=_build_consent_url(server_row),
    )


_PoolLookupVerdict = Literal[
    "mcp_consent_required",
    "mcp_token_undecryptable_key_unknown",
    "mcp_refresh_unavailable",
]


def _pool_lookup_verdict(lookup: TokenLookupResult) -> _PoolLookupVerdict | None:
    """Classify a pool token lookup outcome as a structured-error code.

    THE single classification of failed lookups: ``_pool_lookup_error``
    renders it, and ``MCPClientManager._lookup_grant_dead`` derives the
    catalog-drop decision from it (``mcp_consent_required`` == the grant
    is gone) — so the card the user sees and the convergence behavior
    can never disagree by kind. Returns ``None`` exactly when *lookup*
    carries a non-empty bearer.
    """
    if lookup.kind == "missing":
        return "mcp_consent_required"
    if lookup.kind == "decrypt_failure":
        return "mcp_token_undecryptable_key_unknown"
    if lookup.kind == "refresh_failed_transient":
        return "mcp_refresh_unavailable"
    if lookup.kind == "refresh_failed":
        return "mcp_consent_required"
    # kind == "token"
    if not (lookup.token or ""):
        return "mcp_consent_required"
    return None


def _pool_cfg_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """Build a streamable-http MCP-client cfg from an ``mcp_servers`` row.

    Pool servers are required to be HTTP-transport (auth_type=oauth_user
    has no meaningful stdio encoding). Operator-supplied static headers
    are merged with the per-user bearer at connect time.
    """
    cfg: dict[str, Any] = {
        "type": row.get("transport") or "streamable-http",
        "url": row.get("url") or "",
    }
    headers_raw = row.get("headers")
    parsed_headers: dict[str, str] = {}
    if isinstance(headers_raw, dict):
        for k, v in headers_raw.items():
            if isinstance(k, str) and isinstance(v, str):
                parsed_headers[k] = v
    elif isinstance(headers_raw, str) and headers_raw:
        try:
            decoded = json.loads(headers_raw)
        except (ValueError, TypeError, RecursionError):
            decoded = {}
        if isinstance(decoded, dict):
            for k, v in decoded.items():
                if isinstance(k, str) and isinstance(v, str):
                    parsed_headers[k] = v
    cfg["headers"] = parsed_headers
    return cfg


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _db_servers_to_config(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert mcp_servers DB rows to the config dict format.

    Skips pool-backed rows (``auth_type='oauth_user'`` / ``'oauth_obo'``):
    they need per-user bearer tokens fetched at dispatch time, so
    auto-connecting them at startup with empty headers fails handshake and
    trips the circuit breaker. The per-user pool brings them online lazily —
    on consent for oauth_user, on first dispatch for oauth_obo.
    """
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if is_user_scoped_auth(row.get("auth_type")):
            continue
        name = row["name"]
        cfg: dict[str, Any] = {"type": row["transport"]}
        if row["transport"] == "stdio":
            cfg["command"] = row.get("command", "")
            try:
                cfg["args"] = json.loads(row.get("args", "[]"))
            except (ValueError, TypeError, RecursionError):
                cfg["args"] = []
            try:
                cfg["env"] = json.loads(row.get("env", "{}"))
            except (ValueError, TypeError, RecursionError):
                cfg["env"] = {}
        else:
            cfg["url"] = row.get("url", "")
            try:
                cfg["headers"] = json.loads(row.get("headers", "{}"))
            except (ValueError, TypeError, RecursionError):
                cfg["headers"] = {}
            if row.get("tls_skip_verify") and tls_skip_verify_applies(
                row["transport"], row.get("auth_type")
            ):
                cfg["tls_skip_verify"] = True
        result[name] = cfg
    return result


def load_mcp_config(
    config_path: str | None = None,
    storage: Any = None,
    *,
    db_rows: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load MCP server configurations.

    Sources (first match wins):

    1. Enabled DB rows supplied in *db_rows* or read from *storage*.
    2. Explicit *config_path* (standard MCP JSON format).
    3. ``[mcp.servers.*]`` sections in ``config.toml``.

    Supplying *db_rows* reuses an existing snapshot without reading *storage*.
    An empty list permits file fallback; nonempty pool-only rows resolve to
    an empty static config without falling back to files.

    Returns an empty dict if nothing is configured.
    """
    # 1. Database
    if db_rows is not None or storage is not None:
        try:
            rows = db_rows if db_rows is not None else storage.list_mcp_servers(enabled_only=True)
            if rows:
                servers = _db_servers_to_config(rows)
                log.info("Loaded MCP config from database (%d server(s))", len(servers))
                return servers
        except Exception:
            log.debug("DB MCP config lookup failed (table may not exist yet)", exc_info=True)

    # 2. Explicit JSON file
    if config_path:
        path = Path(config_path).expanduser()
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                servers = data.get("mcpServers", {})
                if isinstance(servers, dict) and servers:
                    log.info("Loaded MCP config from %s (%d server(s))", path, len(servers))
                    return servers
            except Exception:
                log.warning("Failed to parse MCP config file: %s", path, exc_info=True)
        else:
            log.warning("MCP config file not found: %s", path)

    # 3. TOML config
    mcp_section = load_config("mcp")
    servers_section = mcp_section.get("servers", {})

    # If TOML has [mcp] config_path, try that JSON file
    toml_config_path = mcp_section.get("config_path")
    if toml_config_path and not config_path:
        return load_mcp_config(toml_config_path)

    if isinstance(servers_section, dict) and servers_section:
        log.info("Loaded MCP config from config.toml (%d server(s))", len(servers_section))
        return servers_section

    return {}


def create_mcp_client(
    config_path: str | None = None,
    *,
    storage: Any = None,
    user_token_sweep: bool = True,
) -> MCPClientManager | None:
    """Create and start an MCP client manager.

    Returns *None* if nothing is configured — no static servers from any
    source AND no pool-backed (``oauth_user``/``oauth_obo``) DB rows.
    Pool-backed rows alone construct an empty-config manager: their
    connections form lazily per user, so they contribute nothing to the
    static *servers* dict, but the host still needs a running manager
    for those pools to form on.  (Returning None here for pool-only
    installs left the host managerless after every restart — no pools,
    no MCP — until the next admin MCP write or reload fan-out happened
    to lazy-construct one.)

    Set ``user_token_sweep=False`` for hosts such as the CLI that must not
    maintain web users' grants in the background. This disables the sweep
    before the manager starts, without changing the configured node cadence.
    """
    # Share one enabled-row snapshot between ownership and config resolution.
    # An empty snapshot after a failed read follows file fallback without retrying.
    rows: list[dict[str, Any]] = []
    db_names: set[str] = set()
    oauth_user_names: set[str] = set()
    obo_names: set[str] = set()
    if storage is not None:
        try:
            rows = storage.list_mcp_servers(enabled_only=True)
            if rows:
                db_names = {r["name"] for r in rows}
                # Cache pool-backed names so per-turn callers (web_search
                # backend resolution) can answer auth_type without SQL.
                oauth_user_names = {r["name"] for r in rows if r.get("auth_type") == "oauth_user"}
                obo_names = {r["name"] for r in rows if r.get("auth_type") == "oauth_obo"}
        except Exception:
            log.warning("Failed to load DB-managed MCP servers", exc_info=True)

    servers = load_mcp_config(config_path, storage=storage, db_rows=rows)
    if not servers and not oauth_user_names and not obo_names:
        return None

    mgr = MCPClientManager(servers)
    # Mark DB-sourced servers so reconcile_sync won't remove config-file servers
    mgr._db_managed = {name for name in servers if name in db_names}
    mgr._oauth_user_server_names = oauth_user_names
    mgr._obo_server_names = obo_names
    if not user_token_sweep:
        mgr._user_token_sweep_s = 0.0
    mgr.start()
    return mgr
