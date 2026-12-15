"""Tests for the invariants that protect the console ↔ node
service-auth boundary from silent drift.

Covers:

- ``_effective_user_filter`` on ``turnstone.console.server`` — the
  three-way return (None / caller_uid / DENY_EMPTY_SUB) and the four
  decision branches (admin, service-scope, blank-sub non-service,
  normal uid).
- ``_effective_user_filter`` on ``turnstone.server`` — mirror of the
  above minus the admin bypass (node-side has no admin concept).
- ``_verify_collector_service_scope`` — 409 probe OK path,
  403 drift → ``collector_scope_error`` set + ERROR log,
  transient failures → no refuse-to-serve.
- ``cluster_snapshot`` + ``cluster_events_sse`` endpoints gate on
  ``collector_scope_error`` and return 503 with a remediation hint.
- ``_NodeDashboardCache.get`` logs 4xx at WARNING with status + body
  preview, and an unreachable node yields no payload.
- Cross-module identity of the ``DENY_EMPTY_SUB`` sentinel.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest

from tests._http_failure_cases import UNREACHABLE_REPLIES
from turnstone.core.auth import AuthResult

# ---------------------------------------------------------------------------
# Shared builders
# ---------------------------------------------------------------------------


def _request_with_auth(
    *,
    user_id: str = "",
    scopes: frozenset[str] = frozenset(),
    permissions: frozenset[str] = frozenset(),
) -> MagicMock:
    """Build a MagicMock Request with an AuthResult on ``request.state``.

    Matches the shape the auth middleware attaches so the helpers
    under test exercise the real auth-reading path.
    """
    request = MagicMock()
    request.state.auth_result = AuthResult(
        user_id=user_id,
        scopes=scopes,
        token_source="test",
        permissions=permissions,
    )
    return request


# ---------------------------------------------------------------------------
# _effective_user_filter — the console edition was deleted alongside the
# row-level ownership gates (trusted-team unification).  Only the server
# edition survives — it still differentiates service callers (cluster-
# wide) from scoped users (tenant-pinned aggregates on node endpoints).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _effective_user_filter — server edition (service, uid, DENY — no admin)
# ---------------------------------------------------------------------------


class TestServerEffectiveUserFilter:
    def test_service_scope_returns_none(self):
        from turnstone.server import _effective_user_filter

        req = _request_with_auth(user_id="console-proxy", scopes=frozenset({"service"}))
        assert _effective_user_filter(req) is None

    def test_scoped_caller_returns_uid(self):
        from turnstone.server import _effective_user_filter

        req = _request_with_auth(user_id="alice", scopes=frozenset({"read"}))
        assert _effective_user_filter(req) == "alice"

    def test_blank_sub_non_service_returns_deny(self):
        from turnstone.server import DENY_EMPTY_SUB, _effective_user_filter

        req = _request_with_auth(user_id="", scopes=frozenset({"read"}))
        assert _effective_user_filter(req) is DENY_EMPTY_SUB

    def test_server_has_no_admin_bypass(self):
        """Server-side has no admin-permissions concept — ``admin.users``
        must NOT bypass the tenant filter on node endpoints.  Only the
        service scope crosses tenants."""
        from turnstone.server import _effective_user_filter

        req = _request_with_auth(
            user_id="alice",
            scopes=frozenset({"read"}),
            permissions=frozenset({"admin.users"}),
        )
        # Admin perm is ignored; caller is a scoped user.
        assert _effective_user_filter(req) == "alice"


# ---------------------------------------------------------------------------
# Boot self-check — _verify_collector_service_scope
# ---------------------------------------------------------------------------


def _scope_probe_app(
    *,
    services: list[dict] | None = None,
    token: str = "probe-token",
) -> MagicMock:
    """Build a MagicMock ``app`` with the state the self-check reads."""
    storage = MagicMock()
    storage.list_services.return_value = services or []
    token_mgr = SimpleNamespace(token=token)
    app = MagicMock()
    app.state.auth_storage = storage
    app.state.collector_token_mgr = token_mgr
    app.state.collector_scope_error = ""
    return app


class TestVerifyCollectorServiceScope:
    @pytest.mark.anyio
    async def test_409_probe_leaves_scope_error_empty(self):
        """A 409 response means the scope gate passed; the probe's
        deliberately-wrong node_id tripped the identity check only
        after auth was accepted.  This is the happy path."""
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(
            services=[
                {"service_id": "node-1", "url": "http://127.0.0.1:8001"},
            ]
        )

        def handler(request: httpx2.Request) -> httpx2.Response:
            # Caller MUST probe with expected_node_id set to the
            # sentinel so the server returns 409 before opening a
            # stream.
            assert "expected_node_id=_scope-probe_" in str(request.url)
            assert request.headers["authorization"] == "Bearer probe-token"
            return httpx2.Response(409, text='{"error":"node_id mismatch"}')

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        await _verify_collector_service_scope(app, client)
        assert app.state.collector_scope_error == ""

    @pytest.mark.anyio
    async def test_403_probe_sets_scope_error_and_logs_error(self, caplog):
        """403 from the probe means the collector token is missing the
        ``service`` scope (or the JWT audience is misconfigured).  The
        probe must (1) set ``app.state.collector_scope_error`` non-empty
        with a remediation hint and (2) log at ERROR so operators see
        the drift at boot rather than chasing empty-dashboard reports."""
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(services=[{"service_id": "node-1", "url": "http://127.0.0.1:8001"}])

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(403, text='{"error":"service scope required"}')

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        with caplog.at_level(logging.ERROR, logger="turnstone.console.server"):
            await _verify_collector_service_scope(app, client)

        err = app.state.collector_scope_error
        assert err, "403 probe must populate collector_scope_error"
        assert "collector token rejected" in err
        assert "HTTP 403" in err
        assert any(
            rec.levelno == logging.ERROR and "collector_scope_probe.drift" in rec.getMessage()
            for rec in caplog.records
        ), "403 drift must log at ERROR so operators see it at boot"

    @pytest.mark.anyio
    async def test_401_also_sets_scope_error(self):
        """401 (JWT audience / secret mismatch) is the same configuration
        class as 403 — refuse to serve."""
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(services=[{"service_id": "node-1", "url": "http://127.0.0.1:8001"}])

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(401, text="unauthorized")

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        await _verify_collector_service_scope(app, client)
        assert "HTTP 401" in app.state.collector_scope_error

    @pytest.mark.anyio
    async def test_no_registered_nodes_skips_silently(self, caplog):
        """Single-node or pre-discovery states have no upstream to
        probe.  The self-check must NOT refuse to serve — the dashboard
        simply has no cluster data to render yet."""
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(services=[])
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: httpx2.Response(500)))
        with caplog.at_level(logging.INFO, logger="turnstone.console.server"):
            await _verify_collector_service_scope(app, client)
        assert app.state.collector_scope_error == ""

    @pytest.mark.anyio
    @UNREACHABLE_REPLIES
    async def test_network_error_does_not_refuse(self, reply):
        """Transient httpx2.ConnectError during probe is a "cluster is coming up" state; it must NOT
        be confused with scope drift. Leave ``collector_scope_error`` empty and log a warning. A
        reply httpx2 can't follow (InvalidURL), or a TLS alert on the first read, is the same, not a
        startup failure."""
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(services=[{"service_id": "node-1", "url": "http://127.0.0.1:8001"}])

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
        await _verify_collector_service_scope(app, client)
        assert app.state.collector_scope_error == ""

    @pytest.mark.anyio
    async def test_a_reply_in_a_charset_python_cant_decode_still_refuses(self):
        # Decoding with errors="replace" raises for the idna codec, so the preview reads the
        # body's bytes; a 403 still refuses rather than stopping the console from starting.
        from turnstone.console.server import _verify_collector_service_scope

        app = _scope_probe_app(services=[{"service_id": "node-1", "url": "http://127.0.0.1:8001"}])

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                403, headers={"content-type": "text/plain; charset=idna"}, content=b"denied"
            )

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        await _verify_collector_service_scope(app, client)
        assert "denied" in app.state.collector_scope_error


# ---------------------------------------------------------------------------
# Gated dashboard endpoints — cluster_snapshot + cluster_events_sse
# ---------------------------------------------------------------------------


class TestClusterDashboardGate:
    @pytest.mark.anyio
    async def test_cluster_snapshot_503_when_scope_error(self):
        from turnstone.console.server import cluster_snapshot

        request = MagicMock()
        request.app.state.collector_scope_error = "collector token rejected by node-1"
        resp = await cluster_snapshot(request)
        assert resp.status_code == 503
        import json

        body = json.loads(resp.body)
        assert body["reason"] == "collector_scope_drift"
        assert "collector token rejected" in body["error"]

    @pytest.mark.anyio
    async def test_cluster_snapshot_200_when_scope_ok(self):
        from turnstone.console.server import cluster_snapshot

        request = MagicMock()
        request.app.state.collector_scope_error = ""
        request.app.state.collector.get_snapshot.return_value = {"nodes": []}
        resp = await cluster_snapshot(request)
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Dashboard cache — 4xx log-warning floor (0d)
# ---------------------------------------------------------------------------


class TestDashboardCache4xxLogLevel:
    @pytest.mark.anyio
    async def test_403_logged_at_warning_with_preview(self, caplog):
        """A 4xx from the upstream dashboard fetch must log at WARNING
        with the upstream body preview — silence here hides auth/scope
        drift behind an empty dashboard."""
        from turnstone.console.server import _NodeDashboardCache

        cache = _NodeDashboardCache()

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(403, text='{"error":"service scope required"}')

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        with caplog.at_level(logging.WARNING, logger="turnstone.console.server"):
            payload = await cache.get("node-1", "http://node-1:8001", client, {})

        assert payload is None  # 4xx → no payload cached
        matches = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "dashboard_cache" in r.getMessage()
            and "403" in r.getMessage()
        ]
        assert matches, "4xx from dashboard fetch must log at WARNING"
        assert "service scope required" in matches[0].getMessage()

    @pytest.mark.anyio
    async def test_200_does_not_log(self, caplog):
        """The happy path stays quiet — only 4xx raises the log floor."""
        from turnstone.console.server import _NodeDashboardCache

        cache = _NodeDashboardCache()

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, json={"workstreams": []})

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        with caplog.at_level(logging.WARNING, logger="turnstone.console.server"):
            payload = await cache.get("node-1", "http://node-1:8001", client, {})

        assert payload == {"workstreams": []}
        assert not [r for r in caplog.records if "dashboard_cache" in r.getMessage()]

    @pytest.mark.anyio
    async def test_4xx_does_not_cache_payload_none(self):
        """On 4xx the dashboard cache must skip the TTL write so an
        operator scope fix shows up on the next request instead of
        after the cache expires.  Regression lock for the per-node
        ``asyncio.Lock`` already handling hot-loop protection."""
        from turnstone.console.server import _NodeDashboardCache

        cache = _NodeDashboardCache()
        calls = {"n": 0}

        def handler(_req: httpx2.Request) -> httpx2.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx2.Response(403, text="forbidden")
            return httpx2.Response(200, json={"workstreams": [{"ws_id": "ws-1"}]})

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        first = await cache.get("node-1", "http://node-1:8001", client, {})
        second = await cache.get("node-1", "http://node-1:8001", client, {})
        assert first is None
        assert second == {"workstreams": [{"ws_id": "ws-1"}]}
        assert calls["n"] == 2, "4xx must bypass the cache so the retry reaches upstream"


# ---------------------------------------------------------------------------
# Dashboard cache — an unreachable node
# ---------------------------------------------------------------------------


class TestDashboardCacheUnreachableNode:
    @pytest.mark.anyio
    async def test_transport_error_is_no_payload(self):
        """A node the proxy client cannot reach yields no dashboard, not an exception."""
        from turnstone.console.server import _NodeDashboardCache

        cache = _NodeDashboardCache()
        calls: list[str] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            calls.append(str(request.url))
            raise httpx2.ConnectError("Connection refused", request=request)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            payload = await cache.get("node-1", "http://node-1:8001", client, {})

        assert payload is None
        assert calls == ["http://node-1:8001/v1/api/dashboard"]


# ---------------------------------------------------------------------------
# _fetch_live_block — 4xx log floor on the direct-fetch fallback (0d)
# ---------------------------------------------------------------------------


class TestFetchLiveBlock4xxLogLevel:
    @pytest.mark.anyio
    async def test_direct_fallback_logs_warning_on_4xx(self, caplog, monkeypatch):
        """Test harnesses / legacy embeddings skip the dashboard cache
        and fall through to the direct-fetch path inside
        ``_fetch_live_block``.  4xx there must surface at WARNING —
        the silence the cache path previously had also applied here."""
        from turnstone.console.server import _fetch_live_block

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(401, text='{"error":"JWT audience mismatch"}')

        # Build the request with explicit state so _proxy_auth_headers
        # takes the empty-headers fallback (no auth_result, no
        # jwt_secret, no service-token manager); we're exercising the
        # 4xx branch, not the token-mint path.
        request = MagicMock()
        request.state = SimpleNamespace(auth_result=None)
        request.app.state = SimpleNamespace(
            proxy_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
            proxy_token_mgr=None,
            jwt_secret="",
            dashboard_cache=None,  # force the direct-fetch branch
            coord_mgr=None,
        )

        # Shim _get_server_url so we don't need the full cluster-
        # router wiring to resolve node_id → URL.  monkeypatch handles
        # the restore automatically.
        monkeypatch.setattr(
            "turnstone.console.server._get_server_url",
            lambda _req, _nid: "http://node-1:8001",
        )

        with caplog.at_level(logging.WARNING, logger="turnstone.console.server"):
            live = await _fetch_live_block(
                request, {"node_id": "node-1", "kind": "interactive"}, "ws-abc"
            )

        assert live is None
        matches = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "proxy.live_block.4xx" in r.getMessage()
        ]
        assert matches, "4xx from the direct fetch must log at WARNING"
        assert "401" in matches[0].getMessage()
        assert "JWT audience mismatch" in matches[0].getMessage()


# ---------------------------------------------------------------------------
# _proxy_sse — 4xx log floor on the streaming path (0d)
# ---------------------------------------------------------------------------


class TestProxySseNon200LogLevel:
    @pytest.mark.anyio
    async def test_non_200_upstream_logs_warning_with_preview(self, caplog):
        """Operators need the error preview even when the browser sees the refusal."""
        from starlette.requests import Request

        from turnstone.console.server import _proxy_sse

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(403, text='{"error":"service scope required' + chr(10) + '"}')

        sse_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        proxy_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/node/n/api/events",
            "headers": [],
            "query_string": b"",
            "app": MagicMock(
                state=SimpleNamespace(proxy_sse_client=sse_client, proxy_client=proxy_client)
            ),
        }

        async def _receive():
            return {"type": "http.request", "body": b""}

        request = Request(scope, receive=_receive)
        # MagicMock on app.state.proxy_sse_client above is covered by
        # the SimpleNamespace; auth headers fall through to the
        # fallback empty-dict path since _proxy_auth_headers sees no
        # auth_result.

        with caplog.at_level(logging.WARNING, logger="turnstone.console.server"):
            relay = await _proxy_sse(request, "http://node-1:8001", "events", api_prefix="api")
            response = await _read_sse_response(relay)

        # The upstream status must reach the browser as that status: a
        # 200 text/event-stream with an in-band error frame reads as a
        # successful connection that dropped, which the browser's
        # EventSource native-retries forever (see _proxy_sse's docstring).
        assert response.status_code == 403
        assert response.headers["content-type"].startswith("application/json")

        matches = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "proxy.sse.non_200" in r.getMessage()
        ]
        assert matches, "non-200 from SSE proxy must log at WARNING"
        # Control-char scrub replaces the literal \n byte with a
        # space so the preview can't forge a log-line break.
        assert "\n" not in matches[0].getMessage().split("body=", 1)[-1]


# ---------------------------------------------------------------------------
# _proxy_sse — fatal upstream statuses pass through to the browser (ES9)
# ---------------------------------------------------------------------------


def _sse_proxy_request(handler, header_pairs=()):
    """A Starlette Request wired to a MockTransport upstream for ``_proxy_sse``."""
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/node/n/api/workstreams/ws-1/events",
        "headers": list(header_pairs),
        "query_string": b"",
        "app": MagicMock(
            state=SimpleNamespace(
                proxy_sse_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
                proxy_client=MagicMock(),
            )
        ),
    }

    async def _receive():
        return {"type": "http.request", "body": b""}

    return Request(scope, receive=_receive)


async def _read_sse_response(response):
    """Drive the ASGI response so assertions see the headers and bytes sent to the browser."""
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=response)) as browser:
        return await browser.get("http://console/events")


class TestProxySseFatalStatusPassthrough:
    """A non-2xx upstream status must reach the browser as that status.

    The legacy shape demoted a non-200 to an in-band ``event: error``
    frame on an already-committed 200 ``text/event-stream``.  To the
    browser's EventSource a 200 is a successful connection: ``open``
    resets ``workstream_sync.js``'s strike budget, and when the stream
    ends the browser native-retries — so a permanent 404 (closed
    workstream, session gone) looped "Reconnecting…" forever without
    ever reaching the dead state whose banner offers the POST /open
    revive.  A non-2xx response is a *fatal* connection failure per the
    HTML spec (the ES9 rule the JS contract tests pin): ``error`` fires,
    ``readyState`` is ``CLOSED``, no native retry follows, and the sync
    core's strike budget bounds the recovery."""

    @pytest.mark.parametrize("status", [403, 404, 503])
    @pytest.mark.anyio
    async def test_non_200_upstream_passes_the_status_through(self, status):
        from turnstone.console.server import _proxy_sse

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(status, json={"error": "upstream says no"})

        request = _sse_proxy_request(handler)
        relay = await _proxy_sse(request, "http://node-1:8001", "events", api_prefix="api")
        response = await _read_sse_response(relay)

        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert body["error"] == f"Upstream returned status {status}"
        # And it must not be the legacy in-band error frame on a 200
        # stream — that is exactly the shape the browser looped on.
        assert b"event: error" not in response.content

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [204, 205, 304])
    async def test_bodyless_status_has_no_json_payload(self, status):
        from turnstone.console.server import _proxy_sse

        request = _sse_proxy_request(lambda _: httpx2.Response(status))
        relay = await _proxy_sse(request, "http://node", "events")
        response = await _read_sse_response(relay)
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert response.content == b""

    @pytest.mark.anyio
    async def test_200_upstream_stays_an_event_stream_and_relays_verbatim(self):
        from turnstone.console.server import _proxy_sse

        def handler(_req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                text="id: 1\ndata: {}\n\n: ping\n\n",
                headers={"content-type": "text/event-stream"},
            )

        request = _sse_proxy_request(handler)
        relay = await _proxy_sse(request, "http://node-1:8001", "events", api_prefix="api")
        response = await _read_sse_response(relay)

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.content == b"id: 1\ndata: {}\n\n: ping\n\n"


class TestSseProxyLifetime:
    @pytest.mark.anyio
    async def test_open_timeout_does_not_limit_an_established_stream(self, monkeypatch):
        from turnstone.console import server

        monkeypatch.setattr(server, "_SSE_OPEN_TIMEOUT_S", 0.05)

        class QuietStream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.sleep(0.1)
                yield b": ping\n\n"

        request = _sse_proxy_request(lambda _: httpx2.Response(200, stream=QuietStream()))
        response = await server._proxy_sse(request, "http://node", "events")
        reply = await _read_sse_response(response)
        assert reply.content == b": ping\n\n"

    @pytest.mark.anyio
    async def test_silent_node_times_out_as_a_transient_failure(self, monkeypatch):
        from turnstone.console import server

        monkeypatch.setattr(server, "_SSE_OPEN_TIMEOUT_S", 0.05)
        stopped = asyncio.Event()

        async def handler(_req):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        request = _sse_proxy_request(handler)
        async with asyncio.timeout(2):
            response = await server._proxy_sse(request, "http://node", "events")
            reply = await _read_sse_response(response)
        assert stopped.is_set()
        assert reply.status_code == 200
        assert reply.headers["content-type"].startswith("text/event-stream")
        assert reply.content == b""

    @pytest.mark.anyio
    async def test_stalled_error_preview_preserves_status_and_closes_stream(self, monkeypatch):
        from turnstone.console import server

        monkeypatch.setattr(server, "_SSE_PREVIEW_TIMEOUT_S", 0.05)
        closed = asyncio.Event()

        class StalledBody(httpx2.AsyncByteStream):
            async def __aiter__(self):
                yield b"partial"
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        request = _sse_proxy_request(lambda _: httpx2.Response(404, stream=StalledBody()))
        async with asyncio.timeout(2):
            response = await server._proxy_sse(request, "http://node", "events")
            reply = await _read_sse_response(response)
        assert reply.status_code == 404
        assert reply.json() == {"error": "Upstream returned status 404"}
        assert closed.is_set()

    @pytest.mark.anyio
    async def test_disconnect_cancels_the_error_preview(self, monkeypatch):
        from turnstone.console import server

        monkeypatch.setattr(server, "_SSE_PREVIEW_TIMEOUT_S", 30)
        reading = asyncio.Event()
        closed = asyncio.Event()

        class StalledBody(httpx2.AsyncByteStream):
            async def __aiter__(self):
                yield b"partial"
                reading.set()
                await asyncio.Event().wait()

            async def aclose(self):
                await asyncio.sleep(0)
                closed.set()

        async def receive():
            await reading.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pytest.fail(f"Unexpected write after disconnect: {message}")

        request = _sse_proxy_request(lambda _: httpx2.Response(404, stream=StalledBody()))
        async with asyncio.timeout(2):
            response = await server._proxy_sse(request, "http://node", "events")
            await response({"type": "http"}, receive, send)
        assert closed.is_set()

    @pytest.mark.parametrize("signal", ["disconnect", "write_error"])
    @pytest.mark.parametrize("during", ["http.response.start", "http.response.body"])
    @pytest.mark.anyio
    async def test_disconnect_during_send_releases_stream(self, during, signal):
        from turnstone.console.server import _proxy_sse

        sending = asyncio.Event()
        closed = asyncio.Event()

        class Events(httpx2.AsyncByteStream):
            async def __aiter__(self):
                yield b": ping\n\n"

            async def aclose(self):
                await asyncio.sleep(0)
                closed.set()

        async def send(message):
            if message["type"] == during:
                if signal == "write_error":
                    raise BrokenPipeError
                sending.set()
                await asyncio.Event().wait()

        async def receive():
            await sending.wait()
            return {"type": "http.disconnect"}

        request = _sse_proxy_request(lambda _: httpx2.Response(200, stream=Events()))
        spec = "2.4" if signal == "write_error" else "2.3"
        async with asyncio.timeout(2):
            response = await _proxy_sse(request, "http://node", "events")
            await response({"type": "http", "asgi": {"spec_version": spec}}, receive, send)
        assert closed.is_set()


# ---------------------------------------------------------------------------
# _proxy_sse — Last-Event-ID forwarding (PR-D reconnect-with-replay)
# ---------------------------------------------------------------------------


class TestProxySseLastEventIdForwarding:
    """The console SSE proxy is the inbound SSE path for multi-node
    deployments — every browser EventSource traverses it.  Without
    forwarding ``Last-Event-ID``, the per-ws / global SSE handlers on
    the node would treat every reconnect as a fresh connect and silently
    drop events emitted during the disconnect window.  PR-D's whole
    reconnect-with-replay foundation depends on these tests passing."""

    @pytest.mark.anyio
    async def test_forwards_last_event_id_header_to_upstream(self):
        """Browser sends ``Last-Event-ID``; upstream node must receive it."""
        from starlette.requests import Request

        from turnstone.console.server import _proxy_sse

        captured_headers: dict[str, str] = {}

        def handler(req: httpx2.Request) -> httpx2.Response:
            # httpx2 headers are case-insensitive; capture lowercased.
            captured_headers.update({k.lower(): v for k, v in req.headers.items()})
            return httpx2.Response(
                200, text="data: {}\n\n", headers={"content-type": "text/event-stream"}
            )

        sse_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        proxy_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/node/n/api/workstreams/ws-1/events",
            "headers": [(b"last-event-id", b"42")],
            "query_string": b"",
            "app": MagicMock(
                state=SimpleNamespace(proxy_sse_client=sse_client, proxy_client=proxy_client)
            ),
        }

        async def _receive():
            return {"type": "http.request", "body": b""}

        request = Request(scope, receive=_receive)
        response = await _proxy_sse(
            request, "http://node-1:8001", "workstreams/ws-1/events", api_prefix="api"
        )
        await _read_sse_response(response)

        assert captured_headers.get("last-event-id") == "42", (
            f"Last-Event-ID not forwarded to upstream; got headers={captured_headers!r}"
        )

    @pytest.mark.anyio
    async def test_omits_last_event_id_when_client_did_not_send_one(self):
        """Fresh connect (no header on the browser side) → no header
        added on the upstream side either.  Guards against
        accidentally injecting a stale or fabricated value."""
        from starlette.requests import Request

        from turnstone.console.server import _proxy_sse

        captured_headers: dict[str, str] = {}

        def handler(req: httpx2.Request) -> httpx2.Response:
            captured_headers.update({k.lower(): v for k, v in req.headers.items()})
            return httpx2.Response(
                200, text="data: {}\n\n", headers={"content-type": "text/event-stream"}
            )

        sse_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        proxy_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/node/n/api/workstreams/ws-1/events",
            "headers": [],
            "query_string": b"",
            "app": MagicMock(
                state=SimpleNamespace(proxy_sse_client=sse_client, proxy_client=proxy_client)
            ),
        }

        async def _receive():
            return {"type": "http.request", "body": b""}

        request = Request(scope, receive=_receive)
        response = await _proxy_sse(
            request, "http://node-1:8001", "workstreams/ws-1/events", api_prefix="api"
        )
        await _read_sse_response(response)

        assert "last-event-id" not in captured_headers, (
            f"upstream got an unexpected Last-Event-ID; headers={captured_headers!r}"
        )


# ---------------------------------------------------------------------------
# Gated cluster_events_sse — 503 on scope error (0a)
# ---------------------------------------------------------------------------


class TestClusterEventsSseGate:
    @pytest.mark.anyio
    async def test_cluster_events_sse_503_when_scope_error(self):
        from turnstone.console.server import cluster_events_sse

        request = MagicMock()
        request.app.state.collector_scope_error = (
            "collector token rejected by node-1 — upstream_body=<<<forbidden>>>"
        )
        resp = await cluster_events_sse(request)
        assert resp.status_code == 503
        import json

        body = json.loads(resp.body)
        assert body["reason"] == "collector_scope_drift"


# ---------------------------------------------------------------------------
# Cross-module identity of DENY_EMPTY_SUB (q-4)
# ---------------------------------------------------------------------------


class TestDenySentinelSharedIdentity:
    def test_core_and_server_share_one_sentinel(self):
        """The sentinel is compared with ``is``; a future refactor
        that re-introduced per-module duplicates would silently break
        the identity check.  Lock the cross-module invariant.

        Only the server + core surfaces consume the sentinel after the
        trusted-team unification — the console no longer gates on
        row ownership, so its ``_effective_user_filter`` was removed."""
        from turnstone.core.auth import DENY_EMPTY_SUB as CORE_DENY
        from turnstone.server import DENY_EMPTY_SUB as SERVER_DENY

        assert CORE_DENY is SERVER_DENY


# ---------------------------------------------------------------------------
# bounded_body_preview control-char scrub (sec-1)
# ---------------------------------------------------------------------------


class TestBoundedBodyPreviewScrub:
    def test_control_chars_replaced_with_space(self):
        """CR/LF/NUL/TAB in upstream bodies must not appear raw in
        logs or in the operator-facing 503 ``collector_scope_error``
        — otherwise an attacker-controllable upstream can forge
        additional log lines or embed fake remediation text."""
        from turnstone.console.log_preview import bounded_body_preview

        preview = bounded_body_preview("line-a\nline-b\r\nNUL\x00TAB\t")
        assert "\n" not in preview
        assert "\r" not in preview
        assert "\x00" not in preview
        assert "\t" not in preview
        # Structure is preserved with spaces, so operators can still
        # read the body preview meaningfully.
        assert "line-a" in preview
        assert "line-b" in preview

    def test_unicode_controls_and_separators_replaced_with_space(self):
        from turnstone.console.log_preview import bounded_body_preview

        text = "a" + chr(0x85) + "b" + chr(0x9B) + "c" + chr(0x2028) + "d" + chr(0x202E) + "e"
        assert bounded_body_preview(text) == "a b c d e"

    def test_accepts_bytes_and_decodes(self):
        from turnstone.console.log_preview import bounded_body_preview

        preview = bounded_body_preview(b"hello\nworld")
        assert preview == "hello world"

    def test_caps_at_requested_length(self):
        from turnstone.console.log_preview import bounded_body_preview

        preview = bounded_body_preview("x" * 1000, cap=50)
        assert len(preview) == 50


# ---------------------------------------------------------------------------
# coordinator_metrics DENY short-circuit — shape matches happy path (bug-1)
# ---------------------------------------------------------------------------


class TestCoordinatorMetricsDenyShape:
    def test_zero_payload_matches_success_keys(self):
        """The DENY short-circuit in coordinator_metrics must emit the
        same key set as the success path so strict-schema consumers
        don't break on the blank-sub branch."""
        from turnstone.console.server import _coordinator_metrics_payload

        zero = _coordinator_metrics_payload(ws_id="a" * 32)
        happy = _coordinator_metrics_payload(
            ws_id="a" * 32,
            spawns_total=5,
            spawns_last_hour=2,
            child_state_counts={"idle": 3},
            judge_fallback_rate=0.1,
            intent_verdicts_sample=10,
        )
        assert set(zero.keys()) == set(happy.keys()), (
            "DENY payload key set must match success payload — "
            "otherwise a future field addition silently drifts"
        )
        # The zero payload carries ws_id through so consumers that
        # key on it don't drop the response.
        assert zero["ws_id"] == "a" * 32


# ---------------------------------------------------------------------------
# Probe URL allowlist (sec-3)
# ---------------------------------------------------------------------------


class TestProbeUrlAllowlist:
    def test_rejects_non_http_scheme(self):
        """Probe URL picker must reject non-http(s) schemes so a
        poisoned service-registry entry can't redirect the probe
        through a ``file://`` or ``gs://`` transport."""
        from turnstone.console.server import _probe_candidate_url

        url, nid = _probe_candidate_url([{"service_id": "node-x", "url": "file:///etc/passwd"}])
        assert (url, nid) == ("", "")

    def test_rejects_link_local_host(self):
        """169.254.0.0/16 is the cloud metadata range; a poisoned
        entry pointing there would turn the probe into an SSRF to
        IMDS."""
        from turnstone.console.server import _probe_candidate_url

        url, nid = _probe_candidate_url(
            [{"service_id": "node-x", "url": "http://169.254.169.254:80"}]
        )
        assert (url, nid) == ("", "")

    def test_accepts_loopback_for_dev(self):
        """Single-box dev setups register the node at 127.0.0.1 — the
        allowlist must let that through."""
        from turnstone.console.server import _probe_candidate_url

        url, nid = _probe_candidate_url([{"service_id": "node-x", "url": "http://127.0.0.1:8001"}])
        assert nid == "node-x"
        assert url == "http://127.0.0.1:8001"

    def test_skips_malformed_entries(self):
        """Entries missing url or service_id are skipped so the loop
        falls through to the next candidate."""
        from turnstone.console.server import _probe_candidate_url

        url, nid = _probe_candidate_url(
            [
                {"service_id": "", "url": "http://node-a:8001"},
                {"service_id": "node-b", "url": ""},
                {"service_id": "node-c", "url": "http://node-c:8001"},
            ]
        )
        assert nid == "node-c"
