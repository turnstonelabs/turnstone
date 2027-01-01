"""Tests for turnstone.sdk.server — server client with mocked HTTP transport."""

from __future__ import annotations

import json

import httpx2
import pytest

from turnstone.sdk._sync import _SyncRunner
from turnstone.sdk._types import TurnstoneAPIError
from turnstone.sdk.server import AsyncTurnstoneServer, TurnstoneServer


def _mock_transport(
    responses: dict[str, httpx2.Response] | None = None,
) -> httpx2.MockTransport:
    """Create a mock transport that routes by method+path."""
    table = responses or {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        key = f"{request.method} {request.url.path}"
        if key in table:
            return table[key]
        return httpx2.Response(404, json={"error": "not found"})

    return httpx2.MockTransport(handler)


def _json_response(data: dict, status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=data)


# ---------------------------------------------------------------------------
# Workstream management
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_list_workstreams():
    transport = _mock_transport(
        {
            "GET /v1/api/workstreams": _json_response(
                {"workstreams": [{"ws_id": "ws1", "name": "test", "state": "idle"}]}
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.list_workstreams()
        assert len(resp.workstreams) == 1
        # Row key renamed id → ws_id in the Stage 2 list-verb lift.
        assert resp.workstreams[0].ws_id == "ws1"


@pytest.mark.anyio
async def test_dashboard():
    transport = _mock_transport(
        {
            "GET /v1/api/dashboard": _json_response(
                {
                    "workstreams": [
                        {
                            "ws_id": "ws1",
                            "name": "demo",
                            "state": "idle",
                            "tokens": 100,
                            "context_ratio": 0.1,
                        }
                    ],
                    "aggregate": {
                        "total_tokens": 100,
                        "total_tool_calls": 5,
                        "active_count": 1,
                        "total_count": 1,
                    },
                }
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.dashboard()
        assert resp.aggregate.total_tokens == 100
        assert len(resp.workstreams) == 1


@pytest.mark.anyio
async def test_create_workstream():
    transport = _mock_transport(
        {"POST /v1/api/workstreams/new": _json_response({"ws_id": "ws_new", "name": "Analysis"})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.create_workstream(name="Analysis")
        assert resp.ws_id == "ws_new"
        assert resp.name == "Analysis"


@pytest.mark.anyio
async def test_create_workstream_forwards_structured_notify_targets():
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content))
        return _json_response({"ws_id": "ws_new", "name": "Analysis"})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.create_workstream(
            name="Analysis",
            notify_targets=[{"channel_type": "slack", "channel_id": "C123"}],
        )

    assert captured["notify_targets"] == [{"channel_type": "slack", "channel_id": "C123"}]


@pytest.mark.anyio
async def test_close_workstream():
    transport = _mock_transport(
        {"POST /v1/api/workstreams/ws1/close": _json_response({"status": "ok"})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.close_workstream("ws1")
        assert resp.status == "ok"


@pytest.mark.anyio
async def test_close_workstream_sends_valid_json_body():
    """The interactive close handler reads the body via
    ``read_json_or_400`` (``supports_close_reason=True``), so a missing
    or non-JSON body 400s.  Regression-lock that the SDK never sends
    an empty body.  ``request.json()`` raises ``ValueError`` on empty
    bytes; this handler asserts the SDK actually transmitted a JSON
    object."""
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["content"] = bytes(request.content)
        captured["body"] = json.loads(request.content) if request.content else None
        return httpx2.Response(200, json={"status": "ok"})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        # Default call (no reason) — body must still be valid JSON.
        await client.close_workstream("ws1")
        assert captured["body"] == {}
        # With reason — field round-trips.
        await client.close_workstream("ws1", reason="task complete")
        assert captured["body"] == {"reason": "task complete"}


@pytest.mark.anyio
async def test_rewind_sends_turns_body():
    """``rewind()`` must transmit ``{"turns": N}`` — the path-keyed
    rewind handler reads the body via ``read_json_or_400``, so a no-body
    send would 400. Inspect the body, not just that the path answered
    (feedback_mock_transport_body_inspection)."""
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content) if request.content else None
        return httpx2.Response(200, json={"status": "ok", "removed": 4})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.rewind("ws1", turns=2)
        assert captured["path"] == "/v1/api/workstreams/ws1/rewind"
        assert captured["body"] == {"turns": 2}
        assert resp.status == "ok"


@pytest.mark.anyio
async def test_retry_posts_to_path_keyed_endpoint():
    transport = _mock_transport(
        {"POST /v1/api/workstreams/ws1/retry": _json_response({"status": "ok", "retried": True})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.retry("ws1")
        assert resp.status == "ok"


# ---------------------------------------------------------------------------
# Chat interaction
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_send():
    transport = _mock_transport(
        {"POST /v1/api/workstreams/ws1/send": _json_response({"status": "ok"})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.send("Hello", "ws1")
        assert resp.status == "ok"


@pytest.mark.anyio
async def test_send_threads_client_send_id_without_idempotency_semantics():
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content))
        return httpx2.Response(200, json={"status": "ok"})

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(handler), base_url="http://test"
    ) as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.send("Hello", "ws1", client_send_id="browser-send_1")

    assert captured == {"message": "Hello", "client_send_id": "browser-send_1"}


@pytest.mark.anyio
async def test_approve():
    transport = _mock_transport(
        {
            "POST /v1/api/workstreams/ws1/approve": _json_response(
                {"status": "ok", "cycle_id": "cycle-1"}
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.approve(ws_id="ws1", approved=True, feedback="looks good")
        assert resp.status == "ok"
        assert resp.cycle_id == "cycle-1"


@pytest.mark.anyio
async def test_cancel_preserves_dropped_snapshot():
    transport = _mock_transport(
        {
            "POST /v1/api/workstreams/ws1/cancel": _json_response(
                {"status": "cancelled", "dropped": {"tool_calls": ["call-1"]}}
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.cancel("ws1")
        assert resp.status == "cancelled"
        assert resp.dropped == {"tool_calls": ["call-1"]}


@pytest.mark.anyio
async def test_command():
    transport = _mock_transport({"POST /v1/api/command": _json_response({"status": "ok"})})
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.command(ws_id="ws1", command="/clear")
        assert resp.status == "ok"


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_get_history_preserves_handoff_fields_and_limit():
    captured: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["path"] = request.url.path
        captured["limit"] = request.url.params["limit"]
        return _json_response(
            {
                "ws_id": "ws1",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "source": "compaction", "content": "summary"},
                ],
                "cursor": 0,
                "handoff_token": "epoch.7",
            }
        )

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.get_history("ws1", limit=42)

    assert captured == {"path": "/v1/api/workstreams/ws1/history", "limit": "42"}
    assert resp.cursor == 0
    assert resp.handoff_token == "epoch.7"
    assert resp.messages[1]["role"] == "system"


@pytest.mark.anyio
async def test_list_saved_workstreams():
    transport = _mock_transport(
        {
            "GET /v1/api/workstreams/saved": _json_response(
                {
                    "workstreams": [
                        {
                            "ws_id": "s1",
                            "title": "test",
                            "name": "named",
                            "created": "2024-01-01",
                            "updated": "2024-01-02",
                            "message_count": 5,
                            "state": "idle",
                            "kind": "interactive",
                            "node_id": "node-1",
                            "model_alias": "m1",
                            "launch_skill": "news",
                            "child_count": 2,
                            "context_tokens": 500,
                            "context_ratio": 0.5,
                        }
                    ],
                    "total": 41,
                    "limit": 50,
                    "offset": 0,
                }
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.list_saved_workstreams()
        assert len(resp.workstreams) == 1
        assert (resp.total, resp.limit, resp.offset) == (41, 50, 0)
        ws = resp.workstreams[0]
        # enriched fields deserialize onto the model, incl. kind -> enum
        from turnstone.core.workstream import WorkstreamKind

        assert ws.name == "named"
        assert ws.model_alias == "m1"
        assert ws.launch_skill == "news"
        assert ws.context_ratio == 0.5
        assert ws.child_count == 2
        assert ws.kind == WorkstreamKind.INTERACTIVE


@pytest.mark.anyio
async def test_list_saved_workstreams_sends_page_search_sort_and_parent():
    seen: list[httpx2.URL] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url)
        return httpx2.Response(200, json={"workstreams": [], "total": 0, "limit": 20, "offset": 40})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.list_saved_workstreams(
            limit=20, offset=40, search="notes", sort="name", order="asc", parent="chat"
        )
        await client.list_saved_workstreams()
    assert dict(seen[0].params) == {
        "limit": "20",
        "offset": "40",
        "q": "notes",
        "sort": "name",
        "order": "asc",
        "parent": "chat",
    }
    assert dict(seen[1].params) == {}


def test_list_saved_workstreams_reads_the_children_of_one():
    """Through the sync client, which passes every argument on by hand."""
    seen: list[httpx2.URL] = []
    row = {"ws_id": "sub", "created": "2026-01-01", "updated": "2026-01-02", "message_count": 2}
    row |= {"parent_ws_id": "chat", "sub_agent": True}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url)
        return httpx2.Response(200, json={"workstreams": [row], "total": 1})

    hc = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), base_url="http://test")
    client = TurnstoneServer.__new__(TurnstoneServer)
    client._runner = _SyncRunner()
    client._async = AsyncTurnstoneServer(httpx_client=hc)
    try:
        resp = client.list_saved_workstreams(parent="chat")
    finally:
        client.close()
    assert dict(seen[0].params) == {"parent": "chat"}
    assert (resp.workstreams[0].parent_ws_id, resp.workstreams[0].sub_agent) == ("chat", True)


@pytest.mark.anyio
async def test_list_saved_workstreams_reads_a_server_older_than_paging():
    """An older server answers only ``workstreams`` (each without ``name``)."""
    row = {"ws_id": "s1", "created": "2024-01-01", "updated": "2024-01-02", "message_count": 5}
    transport = _mock_transport(
        {"GET /v1/api/workstreams/saved": _json_response({"workstreams": [row]})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        resp = await AsyncTurnstoneServer(httpx_client=hc).list_saved_workstreams()
    assert [ws.ws_id for ws in resp.workstreams] == ["s1"]
    assert (resp.total, resp.limit, resp.offset) == (0, 0, 0)
    assert resp.workstreams[0].name == ""
    assert (resp.workstreams[0].parent_ws_id, resp.workstreams[0].sub_agent) == (None, False)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_login():
    transport = _mock_transport(
        {"POST /v1/api/auth/login": _json_response({"status": "ok", "role": "full"})}
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.login("test_token")
        assert resp.role == "full"


@pytest.mark.anyio
async def test_logout():
    transport = _mock_transport({"POST /v1/api/auth/logout": _json_response({"status": "ok"})})
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.logout()
        assert resp.status == "ok"


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_save_memory_requires_and_sends_description():
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content))
        return _json_response(
            {
                "memory_id": "m1",
                "name": "deployment_process",
                "description": captured["description"],
                "type": "general",
                "scope": "global",
                "scope_id": "",
                "content": "Deploy from main",
                "created": "2026-08-11T00:00:00",
                "updated": "2026-08-11T00:00:00",
            },
            status=201,
        )

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        memory = await client.save_memory(
            "deployment_process",
            "Deploy from main",
            description="  Production deployment workflow  ",
        )

    assert captured["description"] == "Production deployment workflow"
    assert "type" not in captured
    assert memory.description == "Production deployment workflow"


@pytest.mark.anyio
async def test_save_memory_explicit_general_type_is_sent():
    captured: dict[str, object] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content))
        return _json_response(
            {
                "memory_id": "m1",
                "name": "deployment_process",
                "description": "Production deployment workflow",
                "type": captured["type"],
                "scope": "global",
                "scope_id": "",
                "created": "2026-08-11T00:00:00",
                "updated": "2026-08-11T00:00:00",
            }
        )

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        memory = await client.save_memory(
            "deployment_process",
            "Deploy from main",
            description="Production deployment workflow",
            mem_type="general",
        )

    assert captured["type"] == "general"
    assert memory.type == "general"


@pytest.mark.anyio
@pytest.mark.parametrize("description", [None, "", "   "])
async def test_save_memory_rejects_empty_description(description):
    def unexpected_request(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("invalid memory must not reach the server")

    transport = httpx2.MockTransport(unexpected_request)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        with pytest.raises(ValueError, match="description is required"):
            await client.save_memory(
                "deployment_process",
                "Deploy from main",
                description=description,  # type: ignore[arg-type]
            )


@pytest.mark.anyio
async def test_save_memory_rejects_overlong_description_without_request():
    def unexpected_request(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("invalid memory must not reach the server")

    transport = httpx2.MockTransport(unexpected_request)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        with pytest.raises(ValueError, match="512"):
            await client.save_memory(
                "deployment_process",
                "Deploy from main",
                description="x" * 513,
            )


@pytest.mark.anyio
async def test_get_memory_fetches_exact_body_with_scope():
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _json_response(
            {
                "memory_id": "m1",
                "name": "deployment_process",
                "description": "Production deployment workflow",
                "type": "general",
                "scope": "workstream",
                "scope_id": "ws1",
                "content": "Deploy from main",
                "created": "2026-08-11T00:00:00",
                "updated": "2026-08-11T00:00:00",
                "last_accessed": "",
                "access_count": 0,
            }
        )

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        memory = await client.get_memory(
            "deployment_process",
            scope="workstream",
            scope_id="ws1",
        )

    assert memory.content == "Deploy from main"
    assert captured[0].url.path == "/v1/api/memories/deployment_process"
    assert dict(captured[0].url.params) == {
        "scope": "workstream",
        "scope_id": "ws1",
    }


@pytest.mark.anyio
async def test_memory_name_path_segments_are_percent_encoded():
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        if request.method == "DELETE":
            return _json_response({"status": "ok"})
        return _json_response(
            {
                "memory_id": "m1",
                "name": "reserved_name",
                "description": "Reserved-name probe",
                "type": "general",
                "scope": "global",
                "scope_id": "",
                "content": "body",
                "created": "2026-08-11T00:00:00",
                "updated": "2026-08-11T00:00:00",
                "last_accessed": "",
                "access_count": 0,
            }
        )

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.get_memory("café/name?#")
        await client.delete_memory("café/name?#")

    expected = b"/v1/api/memories/caf%C3%A9%2Fname%3F%23?scope=global"
    assert [request.url.raw_path for request in captured] == [expected, expected]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_health():
    transport = _mock_transport(
        {
            "GET /health": _json_response(
                {
                    "status": "ok",
                    "version": "0.3.0",
                    "uptime_seconds": 120.0,
                    "model": "gpt-5",
                    "workstreams": {"total": 1, "idle": 1},
                }
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        resp = await client.health()
        assert resp.status == "ok"
        assert resp.version == "0.3.0"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_api_error_raised():
    transport = _mock_transport(
        {
            "POST /v1/api/workstreams/bad_ws/send": httpx2.Response(
                404, json={"error": "Unknown workstream"}
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        with pytest.raises(TurnstoneAPIError) as exc_info:
            await client.send("hi", "bad_ws")
        assert exc_info.value.status_code == 404
        assert "Unknown workstream" in exc_info.value.message
        assert exc_info.value.code == ""


@pytest.mark.anyio
async def test_api_error_carries_the_body_code():
    transport = _mock_transport(
        {
            "POST /v1/api/workstreams/new": httpx2.Response(
                503,
                json={
                    "error": "The default model 'x' isn't loaded",
                    "code": "model_not_loaded",
                    "alias": "x",
                },
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        with pytest.raises(TurnstoneAPIError) as exc_info:
            await client.create_workstream(name="w")
        assert exc_info.value.status_code == 503
        assert exc_info.value.code == "model_not_loaded"
        assert "isn't loaded" in exc_info.value.message


@pytest.mark.anyio
async def test_api_error_ignores_a_non_string_code():
    transport = _mock_transport(
        {
            "POST /v1/api/workstreams/new": httpx2.Response(
                503, json={"error": "boom", "code": {"nested": True}}
            )
        }
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        with pytest.raises(TurnstoneAPIError) as exc_info:
            await client.create_workstream(name="w")
        assert exc_info.value.code == ""


@pytest.mark.anyio
async def test_auth_header_injected():
    """Verify the Authorization header is set when a token is provided."""
    captured_headers: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_headers.update(dict(request.headers))
        return httpx2.Response(200, json={"workstreams": []})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        # Manually set auth header since we're injecting the client
        hc.headers["Authorization"] = "Bearer tok_test"
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.list_workstreams()
        assert captured_headers.get("authorization") == "Bearer tok_test"


@pytest.mark.anyio
async def test_request_body_correct():
    """Verify POST requests send the correct JSON body."""
    captured_body: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_body.update(json.loads(request.content))
        return httpx2.Response(200, json={"status": "ok"})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.send("Hello world", "ws_123")
        assert captured_body == {"message": "Hello world"}


# ---------------------------------------------------------------------------
# create_workstream extended params
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_create_workstream_extended_params():
    """New optional params appear in JSON body only when non-empty."""
    captured_body: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_body.update(json.loads(request.content))
        return httpx2.Response(200, json={"ws_id": "ws_ext", "name": "ext"})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.create_workstream(
            name="ext",
            judge_model="judge-fast",
            initial_message="hi",
            auto_approve_tools=["read_file", "write_file"],
            user_id="u42",
            ws_id="ws_custom",
            persona="researcher",
            project_id="proj_9",
        )
        assert captured_body["name"] == "ext"
        assert captured_body["judge_model"] == "judge-fast"
        assert captured_body["initial_message"] == "hi"
        assert captured_body["auto_approve_tools"] == ["read_file", "write_file"]
        assert captured_body["user_id"] == "u42"
        assert captured_body["ws_id"] == "ws_custom"
        assert captured_body["persona"] == "researcher"
        assert captured_body["project_id"] == "proj_9"


@pytest.mark.anyio
async def test_create_workstream_omits_empty_params():
    """Empty-string params should NOT appear in the JSON body."""
    captured_body: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_body.update(json.loads(request.content))
        return httpx2.Response(200, json={"ws_id": "ws_min", "name": "min"})

    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as hc:
        client = AsyncTurnstoneServer(httpx_client=hc)
        await client.create_workstream(name="min")
        assert captured_body == {"name": "min"}
        assert "judge_model" not in captured_body
        assert "initial_message" not in captured_body
        assert "auto_approve_tools" not in captured_body
        assert "user_id" not in captured_body
        assert "ws_id" not in captured_body
        assert "persona" not in captured_body
        assert "project_id" not in captured_body


def test_an_injected_client_must_be_an_httpx2_async_client():
    # Anything but an httpx2.AsyncClient, such as the httpx client the SDK took before 1.9.
    with httpx2.Client() as sync_client:
        for client in (sync_client, object()):
            with pytest.raises(TypeError, match=r"must be an httpx2\.AsyncClient, not "):
                AsyncTurnstoneServer(httpx_client=client)
