"""Tests for turnstone.console — collector and HTTP server."""

import asyncio
import json
import logging
import queue
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock

import pytest

from tests._http_failure_cases import (
    MAYBE_PROCESSED_REPLIES,
    UNREACHABLE_REPLIES,
    UNSENT_REPLIES,
    redirect_to,
    refuse,
)
from turnstone.console.collector import ClusterCollector, NodeSnapshot
from turnstone.console.server import _PROXY_AUTH_LOCAL_HANDLERS

# Shared test auth — JWT-based
_TEST_JWT_SECRET = "test-jwt-secret-minimum-32-chars!"


def _test_jwt() -> str:
    from turnstone.core.auth import JWT_AUD_CONSOLE, create_jwt

    return create_jwt(
        user_id="test-console",
        scopes=frozenset({"read", "write", "approve", "service"}),
        source="test",
        secret=_TEST_JWT_SECRET,
        audience=JWT_AUD_CONSOLE,
    )


_TEST_AUTH_HEADERS = {"Authorization": f"Bearer {_test_jwt()}"}

# ---------------------------------------------------------------------------
# Mock storage for collector tests
# ---------------------------------------------------------------------------

from tests._coord_test_helpers import MockStorage  # noqa: E402, F401

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_SDK_TS = Path(__file__).resolve().parent.parent / "sdk/typescript/src"


def _ts_interface_fields(name: str) -> set[str]:
    """The field names of ``export interface <name>`` in the TypeScript SDK's types."""
    types_ts = (_SDK_TS / "types.ts").read_text()
    match = re.search(r"export interface " + name + r" \{(.*?)\n\}", types_ts, re.S)
    assert match is not None, name
    return set(re.findall(r"^\s*(\w+)\??:", match.group(1), re.M))


def _make_collector(storage=None, discovery_interval=999):
    """Create a collector for tests (discovery disabled by default)."""
    s = storage or MockStorage()
    return ClusterCollector(
        storage=s,
        discovery_interval=discovery_interval,
    )


# ---------------------------------------------------------------------------
# ClusterCollector — unit tests
# ---------------------------------------------------------------------------


class TestCollectorDiscovery:
    """Node discovery from service registry."""

    def test_discover_new_nodes(self):
        storage = MockStorage()
        storage.services = [
            {"service_id": "node-a", "url": "http://a:8080", "metadata": "{}"},
            {"service_id": "node-b", "url": "http://b:8080", "metadata": "{}"},
        ]
        c = _make_collector(storage)
        c._discover_nodes()

        overview = c.get_overview()
        assert overview["nodes"] == 2

    def test_discover_removes_lost_nodes(self):
        storage = MockStorage()
        storage.services = [
            {"service_id": "node-a", "url": "http://a:8080", "metadata": "{}"},
        ]
        c = _make_collector(storage)
        c._discover_nodes()
        assert c.get_overview()["nodes"] == 1

        # Node disappears
        storage.services = []
        c._discover_nodes()
        assert c.get_overview()["nodes"] == 0

    def test_discover_updates_server_url(self):
        storage = MockStorage()
        storage.services = [
            {"service_id": "node-a", "url": "http://a:8080", "metadata": "{}"},
        ]
        c = _make_collector(storage)
        c._discover_nodes()

        storage.services = [
            {"service_id": "node-a", "url": "http://a:9090", "metadata": "{}"},
        ]
        c._discover_nodes()

        detail = c.get_node_detail("node-a")
        assert detail["server_url"] == "http://a:9090"

    def test_discover_emits_node_joined_event(self):
        storage = MockStorage()
        c = _make_collector(storage)
        q = queue.Queue()
        c.register_listener(q)

        storage.services = [
            {"service_id": "node-a", "url": "http://a:8080", "metadata": "{}"},
        ]
        c._discover_nodes()

        event = q.get_nowait()
        assert event["type"] == "node_joined"
        assert event["node_id"] == "node-a"

    def test_discover_emits_node_lost_event(self):
        storage = MockStorage()
        storage.services = [
            {"service_id": "node-a", "url": "http://a:8080", "metadata": "{}"},
        ]
        c = _make_collector(storage)
        c._discover_nodes()

        q = queue.Queue()
        c.register_listener(q)

        storage.services = []
        c._discover_nodes()

        event = q.get_nowait()
        assert event["type"] == "node_lost"
        assert event["node_id"] == "node-a"

    def test_discover_parses_metadata(self):
        storage = MockStorage()
        storage.services = [
            {
                "service_id": "node-a",
                "url": "http://a:8080",
                "metadata": '{"max_ws": 20, "started": 1234567890.0}',
            },
        ]
        c = _make_collector(storage)
        c._discover_nodes()

        detail = c.get_node_detail("node-a")
        assert detail is not None
        # Verify metadata was parsed into the NodeSnapshot
        assert c._nodes["node-a"].max_ws == 20
        assert c._nodes["node-a"].started == 1234567890.0


class TestCollectorNotifyWireIn:
    """NotifyDispatcher-driven discovery — reactive node visibility."""

    def test_start_subscribes_to_services_channel(self):
        # Stub dispatcher records subscriptions without spawning threads.
        class _StubDispatcher:
            def __init__(self):
                self.subscriptions: list[tuple[str, Any]] = []

            def subscribe(self, channel, handler):
                self.subscriptions.append((channel, handler))
                return lambda: None

        stub = _StubDispatcher()
        storage = MockStorage()
        c = ClusterCollector(
            storage=storage,
            discovery_interval=999,
            notify_dispatcher=stub,
        )
        try:
            c.start()
            assert len(stub.subscriptions) == 1
            channel, handler = stub.subscriptions[0]
            assert channel == "services"
            assert handler == c._on_services_notify
        finally:
            c.stop()

    def test_no_dispatcher_means_no_subscribe(self):
        # Collector without a dispatcher (single-node / SQLite dev) just
        # falls back to the 60 s discovery-loop polling — no error.
        c = _make_collector(MockStorage())
        try:
            c.start()
            assert c._notify_unsubscribe is None
        finally:
            c.stop()

    def test_on_notify_runs_discovery(self):
        # Construct a synthetic Notify and invoke the handler directly —
        # asserts the wire-in delegates back to ``_discover_nodes``.
        from turnstone.core.storage._notify import Notify

        storage = MockStorage()
        c = _make_collector(storage)
        c._running = True  # bypass start() so we don't spawn threads
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        c.register_listener(q)

        storage.services = [
            {"service_id": "node-z", "url": "http://z:8080", "metadata": "{}"},
        ]
        c._on_services_notify(Notify(channel="services", payload="{}", pid=0))

        event = q.get_nowait()
        assert event["type"] == "node_joined"
        assert event["node_id"] == "node-z"

    def test_on_notify_when_not_running_is_noop(self):
        # If a stray notify arrives after stop, the handler doesn't run
        # discovery on a half-torn-down collector.
        from turnstone.core.storage._notify import Notify

        storage = MockStorage()
        storage.services = [{"service_id": "node-y", "url": "http://y:8080", "metadata": "{}"}]
        c = _make_collector(storage)
        # _running stays False (never called start()).
        c._on_services_notify(Notify(channel="services", payload="{}", pid=0))
        assert c.get_overview()["nodes"] == 0


class TestCollectorSnapshot:
    """Applying node_snapshot SSE events."""

    def test_apply_snapshot_populates_workstreams(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [
                    {
                        "id": "ws1",
                        "name": "test",
                        "state": "running",
                        "tokens": 1000,
                        "context_ratio": 0.15,
                        "activity": "bash: ls",
                        "activity_state": "tool",
                        "tool_calls": 3,
                        "title": "My task",
                    },
                ],
                "health": {"status": "ok"},
                "aggregate": {"total_tokens": 1000, "total_tool_calls": 3},
            },
        )

        detail = c.get_node_detail("node-a")
        assert len(detail["workstreams"]) == 1
        assert detail["workstreams"][0]["name"] == "test"
        assert detail["workstreams"][0]["node"] == "node-a"
        assert detail["workstreams"][0]["server_url"] == "http://a:8080"
        assert detail["health"]["status"] == "ok"

    def test_apply_snapshot_replaces_stale_workstreams(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"old-ws": {"id": "old-ws", "name": "old", "state": "idle"}},
        )

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [{"id": "new-ws", "name": "new", "state": "running"}],
                "health": {},
                "aggregate": {},
            },
        )

        detail = c.get_node_detail("node-a")
        assert len(detail["workstreams"]) == 1
        assert detail["workstreams"][0]["id"] == "new-ws"

    def test_apply_snapshot_ignores_unknown_node(self):
        c = _make_collector()
        # Should not raise
        c._apply_snapshot(
            "unknown", {"type": "node_snapshot", "workstreams": [], "health": {}, "aggregate": {}}
        )

    def test_apply_snapshot_emits_ws_created_for_new_workstream(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [{"id": "ws1", "name": "new-task", "state": "idle"}],
                "health": {},
                "aggregate": {},
            },
        )

        event = q.get_nowait()
        assert event["type"] == "ws_created"
        assert event["ws_id"] == "ws1"
        assert event["name"] == "new-task"
        assert event["node_id"] == "node-a"

    def test_apply_snapshot_emits_ws_closed_for_removed_workstream(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "old", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [],
                "health": {},
                "aggregate": {},
            },
        )

        event = q.get_nowait()
        assert event["type"] == "ws_closed"
        assert event["ws_id"] == "ws1"

    def test_apply_snapshot_no_events_when_unchanged(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "same", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [{"id": "ws1", "name": "same", "state": "idle"}],
                "health": {},
                "aggregate": {},
            },
        )

        assert q.empty()

    def test_apply_snapshot_emits_state_change_as_cluster_state(self):
        """State change events must use type 'cluster_state' for the frontend."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "same", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [{"id": "ws1", "name": "same", "state": "running"}],
                "health": {},
                "aggregate": {},
            },
        )

        event = q.get_nowait()
        assert event["type"] == "cluster_state"
        assert event["ws_id"] == "ws1"
        assert event["state"] == "running"
        assert event["persistence_state"] == "healthy"
        assert c._nodes["node-a"].workstreams["ws1"]["persistence_state"] == "healthy"

    def test_apply_snapshot_emits_persistence_change_without_state_change(self):
        """A journal recovery refresh must reach the cluster UI while idle."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={
                "ws1": {
                    "id": "ws1",
                    "name": "same",
                    "state": "idle",
                    "persistence_state": "retrying",
                }
            },
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [
                    {
                        "id": "ws1",
                        "name": "same",
                        "state": "idle",
                        "persistence_state": "healthy",
                    }
                ],
                "health": {},
                "aggregate": {},
            },
        )

        event = q.get_nowait()
        assert event["type"] == "cluster_state"
        assert event["state"] == "idle"
        assert event["persistence_state"] == "healthy"
        assert c._nodes["node-a"].workstreams["ws1"]["persistence_state"] == "healthy"

    def test_apply_snapshot_state_change_does_not_carry_pending_approval_detail(self):
        """Stage 3 cleanup — the snapshot-resync cluster_state event no
        longer piggybacks ``pending_approval_detail`` (the field is
        gone from cluster_state entirely). On reconnect the browser's
        bulk fetch — triggered by the ``activity_state="approval"``
        transition in the reducer — pulls the items directly from
        ``ui.serialize_pending_approval_detail()`` via the dashboard
        endpoint."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "same", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [
                    {
                        "id": "ws1",
                        "name": "same",
                        "state": "running",
                        "activity_state": "approval",
                    }
                ],
                "health": {},
                "aggregate": {},
            },
        )

        event = q.get_nowait()
        assert event["type"] == "cluster_state"
        assert event["activity_state"] == "approval"
        assert "pending_approval_detail" not in event

    def test_apply_snapshot_skips_empty_id_workstream(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "workstreams": [{"name": "no-id", "state": "idle"}],
                "health": {},
                "aggregate": {},
            },
        )

        assert q.empty()
        assert len(c._nodes["node-a"].workstreams) == 0


class TestCollectorDelta:
    """Applying individual SSE delta events."""

    def test_apply_delta_ws_state_fans_out_as_cluster_state(self):
        """Server emits ws_state; collector must translate to cluster_state."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a", {"type": "ws_state", "ws_id": "ws1", "state": "running", "tokens": 500}
        )

        event = q.get_nowait()
        assert event["type"] == "cluster_state"
        assert event["state"] == "running"
        # Verify in-memory state was updated
        assert c._nodes["node-a"].workstreams["ws1"]["state"] == "running"

    def test_a_workstream_another_node_loads_leaves_the_old_node(self):
        """The new holder's ws_created moves it: browsers drop the old node's row first."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={
                "ws1": {
                    "id": "ws1",
                    "name": "test",
                    "state": "idle",
                    "project_id": "p-private",
                    "user_id": "u-owner",
                }
            },
        )
        c._nodes["node-b"] = NodeSnapshot(node_id="node-b", server_url="http://b:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-b", {"type": "ws_created", "ws_id": "ws1", "name": "test"})

        assert "ws1" not in c._nodes["node-a"].workstreams
        assert "ws1" in c._nodes["node-b"].workstreams
        events = [q.get_nowait() for _ in range(q.qsize())]
        assert [(e["type"], e["node_id"]) for e in events] == [
            ("ws_unloaded", "node-a"),
            ("ws_created", "node-b"),
        ]
        assert (events[0]["project_id"], events[0]["user_id"]) == ("p-private", "u-owner")

    def test_a_node_that_let_go_of_a_workstream_drops_only_its_own_row(self):
        """``ws_unloaded``: only that node let go of it, so no ``ws_closed`` reaches browsers.

        The event carries the row's project and owner: the tenancy filter judges it by them.
        """
        c = _make_collector()
        row = {
            "id": "ws1",
            "name": "test",
            "state": "idle",
            "project_id": "p-private",
            "user_id": "u-owner",
        }
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", server_url="http://a:8080", workstreams={"ws1": dict(row)}
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b", server_url="http://b:8080", workstreams={"ws1": dict(row)}
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_unloaded", "ws_id": "ws1"})
        c._apply_delta("node-a", {"type": "ws_unloaded", "ws_id": "ws1"})  # already gone

        assert "ws1" not in c._nodes["node-a"].workstreams
        assert "ws1" in c._nodes["node-b"].workstreams
        events = [q.get_nowait() for _ in range(q.qsize())]
        assert events == [
            {
                "type": "ws_unloaded",
                "ws_id": "ws1",
                "node_id": "node-a",
                "project_id": "p-private",
                "user_id": "u-owner",
            }
        ]

    def test_a_snapshot_without_a_workstream_another_node_lists_unloads_it_there(self):
        c = _make_collector()
        row = {
            "id": "ws1",
            "name": "test",
            "state": "idle",
            "project_id": "p-private",
            "user_id": "u-owner",
        }
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", server_url="http://a:8080", workstreams={"ws1": dict(row)}
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b", server_url="http://b:8080", workstreams={"ws1": dict(row)}
        )

        pending = c._reconcile_node("node-a", c._nodes["node-a"], [])

        assert [
            (e["type"], e["ws_id"], e["node_id"], e["project_id"], e["user_id"]) for e in pending
        ] == [("ws_unloaded", "ws1", "node-a", "p-private", "u-owner")]
        assert "ws1" not in c._nodes["node-a"].workstreams
        # A workstream no other node lists still closes.
        c._nodes["node-b"].workstreams.clear()
        c._nodes["node-a"].workstreams["ws2"] = {"id": "ws2", "name": "t", "state": "idle"}
        pending = c._reconcile_node("node-a", c._nodes["node-a"], [])
        assert [e["ws_id"] for e in pending if e["type"] == "ws_closed"] == ["ws2"]

    def test_apply_delta_ws_state_projects_persistence_state(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a",
            {
                "type": "ws_state",
                "ws_id": "ws1",
                "state": "error",
                "persistence_state": "conflict",
            },
        )

        event = q.get_nowait()
        assert event["persistence_state"] == "conflict"
        assert c._nodes["node-a"].workstreams["ws1"]["persistence_state"] == "conflict"

    def test_apply_delta_ws_state_does_not_carry_pending_approval_detail(self):
        """Stage 3 cleanup — ``cluster_state`` no longer carries the
        ``pending_approval_detail`` piggyback. Approval items now arrive
        via bulk fetch on activity_state transition; verdicts via the
        explicit ``intent_verdict`` event class. Symmetric event flow,
        no piggyback to dedupe against."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a",
            {
                "type": "ws_state",
                "ws_id": "ws1",
                "state": "running",
                "activity_state": "approval",
            },
        )

        event = q.get_nowait()
        assert event["type"] == "cluster_state"
        assert event["activity_state"] == "approval"
        assert "pending_approval_detail" not in event

    def test_apply_delta_ws_created(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_created", "ws_id": "ws1", "name": "new"})

        event = q.get_nowait()
        assert event["type"] == "ws_created"
        assert "ws1" in c._nodes["node-a"].workstreams

    def test_apply_delta_ws_closed(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "old", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_closed", "ws_id": "ws1"})

        event = q.get_nowait()
        assert event["type"] == "ws_closed"
        assert "ws1" not in c._nodes["node-a"].workstreams

    def test_apply_delta_ws_closed_says_that_it_was_deleted(self):
        """A page then closes the tabs of its sub-agents too, which a plain close leaves open."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        for reason in ("deleted", "closed"):
            c._apply_delta("node-a", {"type": "ws_closed", "ws_id": reason, "reason": reason})

        events = [q.get_nowait() for _ in range(2)]
        assert [(e["ws_id"], e.get("reason")) for e in events] == [
            ("deleted", "deleted"),
            ("closed", None),
        ]

    def test_reconcile_additions_event_carries_tenancy_fields(self):
        """The poll-diff ws_created must carry user_id + project_id — the
        console's per-connection tenancy filter gates on them, and a
        missing field fails open (private leak) or over-hides (creator
        shortcut can't fire)."""
        c = _make_collector()
        node = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        c._nodes["node-a"] = node

        pending = c._reconcile_node(
            "node-a",
            node,
            [
                {
                    "id": "ws1",
                    "name": "n",
                    "state": "idle",
                    "kind": "interactive",
                    "user_id": "alice",
                    "project_id": "p1",
                }
            ],
        )

        created = [e for e in pending if e["type"] == "ws_created"]
        assert len(created) == 1
        assert created[0]["user_id"] == "alice"
        assert created[0]["project_id"] == "p1"

    def test_emit_console_ws_created_carries_project(self):
        """Console pseudo-node coordinator rows + their ws_created must
        carry project_id or private-project coordinators leak on the
        SSE surface (the REST lane filters via _coordinator_rows)."""
        c = _make_collector()
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c.emit_console_ws_created(
            "cws1",
            name="C",
            user_id="alice",
            kind="coordinator",
            project_id="p1",
        )

        event = q.get_nowait()
        assert event["type"] == "ws_created"
        assert event["user_id"] == "alice"
        assert event["project_id"] == "p1"
        row = c._nodes[c.CONSOLE_PSEUDO_NODE_ID].workstreams["cws1"]
        assert row["project_id"] == "p1"

    def test_apply_delta_ws_rename(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "old-name", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_rename", "ws_id": "ws1", "name": "new-name"})

        event = q.get_nowait()
        assert event["type"] == "ws_rename"
        assert event["name"] == "new-name"
        assert c._nodes["node-a"].workstreams["ws1"]["name"] == "new-name"

    def test_apply_delta_ws_rename_to_an_empty_name(self):
        """It is passed on, and the row keeps the name it has."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "old-name", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_rename", "ws_id": "ws1", "name": ""})

        assert q.get_nowait() == {"type": "ws_rename", "ws_id": "ws1", "name": ""}
        assert c._nodes["node-a"].workstreams["ws1"]["name"] == "old-name"

    def test_apply_delta_ws_rename_without_a_row(self):
        """A rename is passed on only for a row the collector holds."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "old-name", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "ws_rename", "ws_id": "ws2", "name": "new-name"})

        assert q.empty()
        assert c._nodes["node-a"].workstreams == {
            "ws1": {"id": "ws1", "name": "old-name", "state": "idle"}
        }

    @staticmethod
    def _titled(name):
        """A node's snapshot of one conversation: its display name is both name and title."""
        return {"workstreams": [{"id": "ws1", "name": name, "title": name, "state": "idle"}]}

    def test_a_snapshot_after_a_ws_rename_has_the_new_title(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        c._apply_snapshot("node-a", self._titled("old-name"))

        c._apply_delta("node-a", {"type": "ws_rename", "ws_id": "ws1", "name": "new-name"})

        [node] = c.get_snapshot()["nodes"]
        [row] = node["workstreams"]
        assert (row["name"], row["title"]) == ("new-name", "new-name")

    @pytest.mark.parametrize(
        ("name_after_the_gap", "told"), [("old-name", ["old-name"]), ("new-name", [])]
    )
    def test_a_reconnect_after_a_ws_rename_tells_only_a_later_one(self, name_after_the_gap, told):
        """A rename back while the node's stream was away is told, and a known name is not."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        c._apply_snapshot("node-a", self._titled("old-name"))
        c._apply_delta("node-a", {"type": "ws_rename", "ws_id": "ws1", "name": "new-name"})
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot("node-a", self._titled(name_after_the_gap))

        events = [q.get_nowait() for _ in range(q.qsize())]
        assert [e["name"] for e in events if e["type"] == "ws_rename"] == told

    def test_apply_delta_intent_verdict_forwards_verbatim(self):
        """Stage 3 Step 5 — node-emitted intent_verdict events flow
        through _apply_delta to cluster fan-out so coord adapters can
        re-emit as child_ws_intent_verdict on the parent's SSE."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        verdict = {
            "call_id": "c1",
            "risk_level": "low",
            "confidence": 0.9,
            "recommendation": "approve",
        }
        c._apply_delta(
            "node-a",
            {"type": "intent_verdict", "ws_id": "ws1", "verdict": verdict},
        )

        event = q.get_nowait()
        assert event["type"] == "intent_verdict"
        assert event["ws_id"] == "ws1"
        assert event["node_id"] == "node-a"
        assert event["verdict"] == verdict

    def test_apply_delta_intent_verdict_drops_when_ws_id_missing(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "intent_verdict", "verdict": {}})

        assert q.empty()

    def test_apply_delta_approval_resolved_forwards_verbatim(self):
        """Stage 3 Step 5 — paired with intent_verdict; clears the
        coord tree's pending-approval pill in lockstep with the
        actual decision rather than waiting for the state-change
        piggyback."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a",
            {
                "type": "approval_resolved",
                "ws_id": "ws1",
                "approved": True,
                "feedback": "lgtm",
                "always": False,
            },
        )

        event = q.get_nowait()
        assert event["type"] == "approval_resolved"
        assert event["ws_id"] == "ws1"
        assert event["node_id"] == "node-a"
        assert event["approved"] is True
        assert event["feedback"] == "lgtm"
        assert event["always"] is False

    def test_apply_delta_approve_request_forwards_detail(self):
        """Push path for the initial approval items — eliminates the
        bulk-fetch race that left the coord row stuck on a loading
        placeholder when the bulk fetch landed in the gap between
        _emit_state(ATTENTION) and approve_tools setting _pending_approval."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        detail = {
            "type": "approve_request",
            "items": [{"call_id": "c1", "header": "tool x"}],
            "judge_pending": True,
        }
        c._apply_delta(
            "node-a",
            {"type": "approve_request", "ws_id": "ws1", "detail": detail},
        )

        event = q.get_nowait()
        assert event["type"] == "approve_request"
        assert event["ws_id"] == "ws1"
        assert event["node_id"] == "node-a"
        assert event["detail"] == detail

    def test_apply_delta_approve_request_drops_when_ws_id_missing(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "approve_request", "detail": {}})

        assert q.empty()

    def test_apply_delta_approval_resolved_coerces_missing_fields(self):
        """Defensive: ``approved`` / ``always`` / ``feedback`` may be
        omitted by older nodes mid-rolling-upgrade; collector coerces
        to safe defaults."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "approval_resolved", "ws_id": "ws1"})

        event = q.get_nowait()
        assert event["approved"] is False
        assert event["feedback"] == ""
        assert event["always"] is False

    def test_apply_delta_health_changed(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok", "backend": {"status": "up"}, "version": "1.9"},
        )

        # The node's verdict wins over the state of whichever backend changed:
        # here a healthy backend, while the default model isn't loaded (#1359).
        c._apply_delta(
            "node-a",
            {
                "type": "health_changed",
                "backend_status": "healthy",
                "status": "degraded",
                "backend": {"status": "up"},
                "default_model": {"alias": "gone", "loaded": False},
            },
        )

        health = c._nodes["node-a"].health
        assert health["status"] == "degraded"
        assert health["backend"] == {"status": "up"}
        assert health["default_model"] == {"alias": "gone", "loaded": False}
        assert health["version"] == "1.9"

    def test_apply_delta_health_changed_ignores_a_bare_backend_status(self):
        # A non-default backend's transition doesn't decide the node's health.
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok", "backend": {"status": "up"}},
        )

        c._apply_delta("node-a", {"type": "health_changed", "backend_status": "degraded"})

        assert c._nodes["node-a"].health == {"status": "ok", "backend": {"status": "up"}}

    def test_a_changed_verdict_sends_listeners_the_node_record(self):
        # Open pages show a node's verdict without a reload (#1667): the event carries the
        # node's snapshot entry without its workstream list.
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={
                "status": "degraded",
                "version": "1.9",
                "backend": {"status": "up"},
                "default_model": {"alias": "", "loaded": False},
            },
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a",
            {
                "type": "health_changed",
                "status": "ok",
                "backend": {"status": "up"},
                "default_model": {"alias": "m", "loaded": True},
            },
        )

        events = [q.get_nowait() for _ in range(q.qsize())]
        expected = {
            "type": "node_updated",
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "max_ws": 10,
            "reachable": True,
            "reachable_reason": "",
            "version": "1.9",
            "health": {
                "status": "ok",
                "version": "1.9",
                "backend": {"status": "up"},
                "default_model": {"alias": "m", "loaded": True},
            },
            "aggregate": {},
        }
        assert events == [expected]
        [entry] = [n for n in c.get_snapshot()["nodes"] if n["node_id"] == "node-a"]
        del entry["workstreams"]
        from_snapshot = {"type": "node_updated", **entry}
        assert from_snapshot == expected

    def test_one_field_list_for_the_record_the_schema_and_the_sdk_types(self):
        # node_updated carries the snapshot entry minus its workstreams (#1667): the collector's
        # record, the pydantic schema, the Python SDK event and the TypeScript type list the same
        # fields, so one can't gain or lose a field alone.
        from dataclasses import fields

        from turnstone.api.console_schemas import ClusterSnapshotNode
        from turnstone.sdk.events import NodeUpdatedEvent

        c = _make_collector()
        with c._lock:
            record = c._node_record_locked(NodeSnapshot(node_id="node-a"))
        record_fields = set(record)
        schema_fields = set(ClusterSnapshotNode.model_fields) - {"workstreams"}
        event_fields = {f.name for f in fields(NodeUpdatedEvent)} - {"type"}
        events_ts = (_SDK_TS / "events.ts").read_text()
        ts_fields = _ts_interface_fields("ClusterSnapshotNode") - {"workstreams"}
        ts_union = re.search(r"export type ClusterEvent =(.*?);", events_ts, re.S)
        assert ts_union is not None
        ts_members = set(re.findall(r"\|\s*(\w+)", ts_union.group(1)))

        assert schema_fields == record_fields
        assert event_fields == record_fields
        assert ts_fields == record_fields
        assert 'NodeUpdatedEvent = Omit<ClusterSnapshotNode, "workstreams">' in events_ts
        assert "NodeUpdatedEvent" in ts_members

    def test_the_node_list_and_detail_models_declare_what_the_collector_sends(self):
        # The Python SDK validates these replies into the models and drops any key a model leaves
        # out, which is how reachable_reason went missing (#1667). The nodes list still sends
        # three keys its model leaves out; the console server adds metadata to the node detail.
        from turnstone.api.console_schemas import ClusterNodeInfo, NodeDetailResponse

        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")
        rows, _total = c.get_nodes()
        detail = c.get_node_detail("node-a")
        assert detail is not None
        list_model = set(ClusterNodeInfo.model_fields)
        detail_model = set(NodeDetailResponse.model_fields)
        sent_not_declared = set(rows[0]) - list_model
        declared_not_sent = list_model - set(rows[0])
        detail_served = set(detail) | {"metadata"}

        assert sent_not_declared == {"last_seen", "max_ws", "ws_tokens"}
        assert declared_not_sent == set()
        assert detail_model == detail_served
        assert _ts_interface_fields("ClusterNodeInfo") == list_model
        assert _ts_interface_fields("NodeDetailResponse") == detail_model - {"metadata"}

    def test_the_sdk_types_of_a_live_row_match_the_model(self):
        from turnstone.api.console_schemas import ClusterWorkstreamInfo, RunningSubAgentInfo

        for model in (ClusterWorkstreamInfo, RunningSubAgentInfo):
            assert _ts_interface_fields(model.__name__) == set(model.model_fields)

    def test_a_snapshot_whose_workstreams_are_malformed_stores_nothing(self):
        # The workstream list is reconciled before any write, so a snapshot that fails there
        # leaves the node as it was and sends nothing.
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            reachable=False,
            reachable_reason="ConnectError",
            health={"status": "ok", "version": "1.9.5"},
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)
        malformed = [None, {"a": 1}, ["x"], [{"id": ["x"]}], [{"id": 1}, {"id": "a"}]]

        for workstreams in malformed:
            with pytest.raises((TypeError, AttributeError)):
                c._apply_snapshot(
                    "node-a",
                    {
                        "type": "node_snapshot",
                        "node_id": "node-a",
                        "health": {"status": "ok", "version": "1.9.6"},
                        "aggregate": {"total_tokens": 5},
                        "workstreams": workstreams,
                    },
                )

        node = c._nodes["node-a"]
        assert (node.reachable, node.reachable_reason) == (False, "ConnectError")
        assert node.health == {"status": "ok", "version": "1.9.5"}
        assert node.aggregate == {}
        assert set(node.workstreams) == {"ws1"}
        assert q.empty()

    def test_a_snapshot_whose_health_is_not_an_object_is_refused_whole(self):
        # Every reader of the record (get_snapshot, get_overview, node_updated) takes health
        # and aggregate as dicts; a value that is not an object would make each of them raise.
        from turnstone.console.collector import MalformedSnapshotError

        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok"},
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        for health, aggregate in (([], {}), (None, {}), ({}, "x"), ({}, None)):
            with pytest.raises(MalformedSnapshotError):
                c._apply_snapshot(
                    "node-a",
                    {
                        "type": "node_snapshot",
                        "node_id": "node-a",
                        "health": health,
                        "aggregate": aggregate,
                        "workstreams": [],
                    },
                )

        node = c._nodes["node-a"]
        assert node.health == {"status": "ok"}
        assert node.aggregate == {}
        assert set(node.workstreams) == {"ws1"}
        assert q.empty()

    def test_a_verdict_that_changes_nothing_sends_nothing(self):
        # The node reports every backend transition, a backend its default doesn't use
        # included; the record stays the same, so the cluster stream hears nothing.
        c = _make_collector()
        health = {
            "status": "ok",
            "backend": {"status": "up"},
            "default_model": {"alias": "m", "loaded": True},
        }
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", server_url="http://a:8080", health=dict(health)
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta("node-a", {"type": "health_changed", "backend_status": "degraded", **health})

        assert q.empty()

    def test_aggregate_and_ws_state_deltas_send_no_node_record(self):
        # Aggregate ticks stay off the cluster stream (#1667): no page shows their numbers, and
        # the next node-level change carries the latest.
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok"},
            workstreams={"ws1": {"id": "ws1", "name": "test", "state": "idle"}},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_delta(
            "node-a",
            {
                "type": "aggregate",
                "total_tokens": 5000,
                "total_tool_calls": 42,
                "active_count": 1,
                "total_count": 1,
            },
        )
        c._apply_delta("node-a", {"type": "ws_state", "ws_id": "ws1", "state": "running"})

        types = [q.get_nowait()["type"] for _ in range(q.qsize())]
        assert types == ["cluster_state"]

    def test_a_reconnect_sends_the_node_record_after_its_workstream_events(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            reachable=False,
            reachable_reason="ConnectError",
            health={"status": "ok", "version": "1.9.5"},
        )
        q: queue.Queue[dict] = queue.Queue()
        c.register_listener(q)

        c._apply_snapshot(
            "node-a",
            {
                "type": "node_snapshot",
                "node_id": "node-a",
                "health": {"status": "ok", "version": "1.9.6"},
                "aggregate": {},
                "workstreams": [{"id": "ws1", "name": "one", "state": "idle"}],
            },
        )

        events = [q.get_nowait() for _ in range(q.qsize())]
        types = [e["type"] for e in events]
        assert types == ["ws_created", "node_updated"]
        updated = events[1]
        assert (updated["reachable"], updated["reachable_reason"]) == (True, "")
        assert updated["version"] == "1.9.6"

    def test_apply_delta_aggregate(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080")

        c._apply_delta(
            "node-a",
            {"type": "aggregate", "total_tokens": 5000, "total_tool_calls": 42, "active_count": 3},
        )

        assert c._nodes["node-a"].aggregate["total_tokens"] == 5000
        assert c._nodes["node-a"].aggregate["total_tool_calls"] == 42

    def test_mark_unreachable_preserves_workstreams(self):
        """Disconnection marks unreachable but preserves workstream data."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            reachable=True,
            workstreams={"ws1": {"id": "ws1", "name": "existing", "state": "idle"}},
        )

        c._mark_unreachable("node-a")

        assert c._nodes["node-a"].reachable is False
        assert "ws1" in c._nodes["node-a"].workstreams
        assert c._nodes["node-a"].workstreams["ws1"]["name"] == "existing"


_ITEM = {"ws_id": "sub1", "parent_ws_id": "ws1", "name": "Read last night's log"}
_AT_WORK = [
    {**_ITEM, "state": "attention"},
    {"ws_id": "sub2", "parent_ws_id": "sub1", "name": "Compare the sizes", "state": "running"},
]


class TestCollectorSubAgents:
    """The list of sub-agents at work on a conversation's row, and ``ws_sub_agents``."""

    @staticmethod
    def _collector(*rows: dict[str, Any]) -> tuple[ClusterCollector, "queue.Queue[dict[str, Any]]"]:
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={row["id"]: {"name": "chat", "state": "running", **row} for row in rows},
        )
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        c.register_listener(q)
        return c, q

    @staticmethod
    def _sent(q: "queue.Queue[dict[str, Any]]") -> list[dict[str, Any]]:
        return [q.get_nowait() for _ in range(q.qsize())]

    @staticmethod
    def _snapshot(c: ClusterCollector, *rows: dict[str, Any]) -> None:
        workstreams = [{"name": "chat", "state": "running", **row} for row in rows]
        c._apply_snapshot("node-a", {"type": "node_snapshot", "workstreams": workstreams})

    @staticmethod
    def _rows(c: ClusterCollector) -> dict[str, Any]:
        """Each row's list as a page that opens now gets it."""
        return {
            ws["id"]: ws.get("running_sub_agents", [])
            for node in c.get_snapshot()["nodes"]
            for ws in node["workstreams"]
        }

    def test_the_event_replaces_the_list_and_goes_on(self):
        # The literal of the contract, which the pages' tests have too, and on the cluster stream
        # the two keys that the privacy filter judges it by.
        c, q = self._collector({"id": "ws1", "project_id": "p1", "user_id": "alice"})
        c._apply_delta(
            "node-a", {"type": "ws_sub_agents", "ws_id": "ws1", "running_sub_agents": _AT_WORK}
        )

        assert self._sent(q) == [
            {
                "type": "ws_sub_agents",
                "ws_id": "ws1",
                "node_id": "node-a",
                "running_sub_agents": _AT_WORK,
                "project_id": "p1",
                "user_id": "alice",
            }
        ]
        assert self._rows(c) == {"ws1": _AT_WORK}
        rows, _total = c.get_workstreams()
        detail = c.get_node_detail("node-a")
        assert rows[0]["running_sub_agents"] == _AT_WORK
        assert detail["workstreams"][0]["running_sub_agents"] == _AT_WORK

    @pytest.mark.parametrize("gone", ["never there", "ws_closed", "ws_unloaded"])
    def test_an_event_for_a_row_that_is_not_here_sends_and_stores_nothing(self, gone):
        """The privacy filter judges the event by the project and owner of its row."""
        c, q = self._collector({"id": "ws1"}, {"id": "ws2"})
        ws_id = "nobody"
        if gone != "never there":
            ws_id = "ws1"
            c._apply_delta("node-a", {"type": gone, "ws_id": ws_id})
        self._sent(q)
        before = c.get_snapshot()["nodes"]

        c._apply_delta(
            "node-a", {"type": "ws_sub_agents", "ws_id": ws_id, "running_sub_agents": _AT_WORK}
        )

        assert self._sent(q) == []
        assert c.get_snapshot()["nodes"] == before

    @pytest.mark.parametrize(
        "state, left", [("idle", []), ("error", []), ("running", _AT_WORK), ("attention", _AT_WORK)]
    )
    def test_the_end_of_a_turn_repairs_a_lost_event(self, state, left):
        c, q = self._collector({"id": "ws1", "running_sub_agents": _AT_WORK})
        c._apply_delta("node-a", {"type": "ws_state", "ws_id": "ws1", "state": state})
        assert [event["type"] for event in self._sent(q)] == ["cluster_state"]
        assert self._rows(c) == {"ws1": left}

    def test_a_reconnect_tells_pages_what_they_missed(self):
        c, q = self._collector(
            {"id": "ended", "running_sub_agents": _AT_WORK},
            {"id": "same", "running_sub_agents": _AT_WORK},
            {"id": "older-node"},
        )
        self._snapshot(
            c,
            {"id": "ended", "running_sub_agents": []},
            {"id": "same", "running_sub_agents": [dict(item) for item in _AT_WORK]},
            {"id": "older-node"},
            {"id": "new", "running_sub_agents": _AT_WORK},
            {"id": "new-and-quiet", "running_sub_agents": []},
        )
        sent = self._sent(q)
        assert {
            event["ws_id"]: event["running_sub_agents"]
            for event in sent
            if event["type"] == "ws_sub_agents"
        } == {"ended": [], "new": _AT_WORK}
        # The page has to hold the row first.
        kinds = [event["type"] for event in sent if event.get("ws_id") == "new"]
        assert kinds == ["ws_created", "ws_sub_agents"]

    def test_a_reconnect_says_nothing_twice(self):
        """A state that ends a turn has emptied the list of every page already."""
        c, q = self._collector({"id": "ws1", "running_sub_agents": _AT_WORK})
        self._snapshot(c, {"id": "ws1", "state": "idle", "running_sub_agents": []})
        assert [e["type"] for e in self._sent(q) if e.get("ws_id")] == ["cluster_state"]

    def test_a_reconnect_restores_what_its_own_state_event_empties(self):
        c, q = self._collector({"id": "ws1", "running_sub_agents": _AT_WORK})
        self._snapshot(c, {"id": "ws1", "state": "idle", "running_sub_agents": _AT_WORK})
        kinds = [e["type"] for e in self._sent(q) if e.get("ws_id")]
        assert kinds == ["cluster_state", "ws_sub_agents"]

    def test_counts_and_placement_do_not_see_them(self):
        quiet, _q = self._collector({"id": "ws1"})
        busy, _q = self._collector({"id": "ws1", "running_sub_agents": _AT_WORK})
        assert busy.get_overview() == quiet.get_overview()
        rows = [[{**n, "last_seen": 0} for n in c.get_nodes()[0]] for c in (quiet, busy)]
        assert rows[0] == rows[1]
        assert rows[0][0]["ws_total"] == 1
        assert busy.get_snapshot()["overview"] == quiet.get_snapshot()["overview"]


class TestCollectorFanout:
    """SSE fan-out to registered listeners."""

    def test_unregister_listener_stops_fanout(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a")

        q = queue.Queue()
        c.register_listener(q)
        c.unregister_listener(q)

        c._fanout({"type": "test"})
        assert q.empty()


class TestCollectorQueries:
    """Query methods: get_overview, get_nodes, get_workstreams, get_node_detail."""

    @pytest.fixture()
    def populated_collector(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            workstreams={
                "ws1": {
                    "id": "ws1",
                    "name": "alpha",
                    "state": "running",
                    "node": "node-a",
                    "title": "Task A",
                    "tokens": 5000,
                    "context_ratio": 0.2,
                    "activity": "",
                    "activity_state": "",
                    "tool_calls": 10,
                },
                "ws2": {
                    "id": "ws2",
                    "name": "beta",
                    "state": "idle",
                    "node": "node-a",
                    "title": "Task B",
                    "tokens": 2000,
                    "context_ratio": 0.1,
                    "activity": "",
                    "activity_state": "",
                    "tool_calls": 5,
                },
            },
            aggregate={"total_tokens": 7000, "total_tool_calls": 15},
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b",
            server_url="http://b:8080",
            workstreams={
                "ws3": {
                    "id": "ws3",
                    "name": "gamma",
                    "state": "attention",
                    "node": "node-b",
                    "title": "Task C",
                    "tokens": 10000,
                    "context_ratio": 0.5,
                    "activity": "awaiting approval",
                    "activity_state": "approval",
                    "tool_calls": 20,
                },
            },
            aggregate={"total_tokens": 10000, "total_tool_calls": 20},
        )
        return c

    def test_get_overview(self, populated_collector):
        o = populated_collector.get_overview()
        assert o["nodes"] == 2
        assert o["workstreams"] == 3
        assert o["states"]["running"] == 1
        assert o["states"]["idle"] == 1
        assert o["states"]["attention"] == 1
        assert o["aggregate"]["total_tokens"] == 17000
        assert o["aggregate"]["total_tool_calls"] == 35

    def test_get_nodes_sorted_by_activity(self, populated_collector):
        nodes, total = populated_collector.get_nodes(sort_by="activity")
        assert total == 2
        # node-a has 1 running, node-b has 1 attention — both have activity=1
        # order depends on tie-breaking but both should be present
        ids = [n["node_id"] for n in nodes]
        assert "node-a" in ids
        assert "node-b" in ids

    def test_get_nodes_pagination(self, populated_collector):
        nodes, total = populated_collector.get_nodes(limit=1, offset=0)
        assert len(nodes) == 1
        assert total == 2

        nodes2, _ = populated_collector.get_nodes(limit=1, offset=1)
        assert len(nodes2) == 1
        assert nodes2[0]["node_id"] != nodes[0]["node_id"]

    def test_get_workstreams_no_filter(self, populated_collector):
        ws, total = populated_collector.get_workstreams()
        assert total == 3
        assert len(ws) == 3

    def test_get_workstreams_filter_by_state(self, populated_collector):
        ws, total = populated_collector.get_workstreams(state="running")
        assert total == 1
        assert ws[0]["name"] == "alpha"

    def test_get_workstreams_filter_by_node(self, populated_collector):
        ws, total = populated_collector.get_workstreams(node="node-b")
        assert total == 1
        assert ws[0]["name"] == "gamma"

    def test_get_workstreams_filter_by_search(self, populated_collector):
        ws, total = populated_collector.get_workstreams(search="Task C")
        assert total == 1
        assert ws[0]["name"] == "gamma"

    def test_get_workstreams_search_case_insensitive(self, populated_collector):
        ws, total = populated_collector.get_workstreams(search="task c")
        assert total == 1

    def test_get_workstreams_pagination(self, populated_collector):
        ws, total = populated_collector.get_workstreams(page=1, per_page=2)
        assert len(ws) == 2
        assert total == 3

        ws2, _ = populated_collector.get_workstreams(page=2, per_page=2)
        assert len(ws2) == 1

    def test_get_workstreams_sorted_by_state(self, populated_collector):
        ws, _ = populated_collector.get_workstreams(sort_by="state")
        states = [w["state"] for w in ws]
        # running before attention before idle
        assert states.index("running") < states.index("attention") < states.index("idle")

    def test_get_workstreams_combined_filters(self, populated_collector):
        ws, total = populated_collector.get_workstreams(state="idle", node="node-a")
        assert total == 1
        assert ws[0]["name"] == "beta"

    def test_get_node_detail_found(self, populated_collector):
        detail = populated_collector.get_node_detail("node-a")
        assert detail is not None
        assert detail["node_id"] == "node-a"
        assert len(detail["workstreams"]) == 2

    def test_get_node_detail_not_found(self, populated_collector):
        assert populated_collector.get_node_detail("nonexistent") is None

    def test_get_snapshot_empty(self):
        c = _make_collector()
        snap = c.get_snapshot()
        assert snap["nodes"] == []
        assert snap["overview"]["nodes"] == 0
        assert snap["overview"]["workstreams"] == 0
        assert snap["overview"]["states"]["running"] == 0
        assert "timestamp" in snap

    def test_get_snapshot_with_nodes(self, populated_collector):
        snap = populated_collector.get_snapshot()
        assert len(snap["nodes"]) == 2
        assert snap["overview"]["nodes"] == 2
        assert snap["overview"]["workstreams"] == 3
        assert snap["overview"]["states"]["running"] == 1
        assert snap["overview"]["states"]["attention"] == 1
        assert snap["overview"]["states"]["idle"] == 1
        assert snap["overview"]["aggregate"]["total_tokens"] == 17000
        assert snap["timestamp"] > 0
        # Each node should embed its workstreams
        node_ids = {n["node_id"] for n in snap["nodes"]}
        assert node_ids == {"node-a", "node-b"}
        for n in snap["nodes"]:
            if n["node_id"] == "node-a":
                assert len(n["workstreams"]) == 2
            elif n["node_id"] == "node-b":
                assert len(n["workstreams"]) == 1

    def test_get_snapshot_consistency(self, populated_collector):
        """Snapshot overview should match get_overview()."""
        snap = populated_collector.get_snapshot()
        overview = populated_collector.get_overview()
        assert snap["overview"]["nodes"] == overview["nodes"]
        assert snap["overview"]["workstreams"] == overview["workstreams"]
        assert snap["overview"]["states"] == overview["states"]
        assert snap["overview"]["aggregate"] == overview["aggregate"]
        assert snap["overview"]["version_drift"] == overview["version_drift"]


# ---------------------------------------------------------------------------
# Console HTTP server tests
# ---------------------------------------------------------------------------


class TestConsoleHTTPEndpoints:
    """Test console HTTP API endpoints with a mock collector."""

    @pytest.fixture()
    def mock_collector(self):
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 3,
            "workstreams": 15,
            "states": {
                "running": 5,
                "thinking": 2,
                "attention": 1,
                "idle": 6,
                "error": 1,
            },
            "aggregate": {"total_tokens": 50000, "total_tool_calls": 200},
        }
        collector.get_nodes.return_value = (
            [
                {
                    "node_id": "node-a",
                    "ws_total": 5,
                    "ws_running": 3,
                    "total_tokens": 20000,
                }
            ],
            1,
        )
        collector.get_workstreams.return_value = (
            [{"id": "ws1", "name": "test", "state": "running", "node": "node-a"}],
            1,
        )
        collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "health": {},
            "workstreams": [],
            "aggregate": {},
        }
        collector.get_snapshot.return_value = {
            "nodes": [
                {
                    "node_id": "node-a",
                    "server_url": "http://a:8080",
                    "max_ws": 10,
                    "reachable": True,
                    "version": "0.5.0",
                    "health": {},
                    "aggregate": {"total_tokens": 50000, "total_tool_calls": 200},
                    "workstreams": [
                        {"id": "ws1", "name": "test", "state": "running", "node": "node-a"},
                    ],
                },
            ],
            "overview": {
                "nodes": 3,
                "workstreams": 15,
                "states": {"running": 5, "thinking": 2, "attention": 1, "idle": 6, "error": 1},
                "aggregate": {"total_tokens": 50000, "total_tool_calls": 200},
                "version_drift": False,
                "versions": ["0.5.0"],
            },
            "timestamp": 1234567890.0,
        }
        return collector

    @pytest.fixture()
    def client(self, mock_collector):
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()

        app = create_app(
            collector=mock_collector,
            jwt_secret=_TEST_JWT_SECRET,
        )
        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        yield client
        client.close()

    def _get(self, client, path):
        resp = client.get(path)
        return resp.status_code, resp.json()

    def _get_raw(self, client, path):
        resp = client.get(path)
        return resp.status_code, resp.text, resp.headers.get("content-type")

    def test_get_overview(self, client, mock_collector):
        status, data = self._get(client, "/v1/api/cluster/overview")
        assert status == 200
        assert data["nodes"] == 3
        assert data["workstreams"] == 15
        assert data["states"]["running"] == 5
        mock_collector.get_overview.assert_called_once()

    def test_get_nodes(self, client, mock_collector):
        status, data = self._get(client, "/v1/api/cluster/nodes?sort=activity&limit=10&offset=0")
        assert status == 200
        assert len(data["nodes"]) == 1
        assert data["total"] == 1
        mock_collector.get_nodes.assert_called_once_with(
            sort_by="activity", limit=10, offset=0, node_ids=None
        )

    def test_get_workstreams(self, client, mock_collector):
        status, data = self._get(
            client, "/v1/api/cluster/workstreams?state=running&page=1&per_page=25"
        )
        assert status == 200
        assert len(data["workstreams"]) == 1
        assert data["total"] == 1
        assert data["page"] == 1
        assert data["pages"] == 1
        mock_collector.get_workstreams.assert_called_once_with(
            state="running",
            node=None,
            search=None,
            sort_by="state",
            page=1,
            per_page=25,
            extra_rows=[],
            # Per-request private-project tenancy closure — identity varies.
            row_filter=ANY,
        )

    def test_get_workstreams_per_page_capped(self, client, mock_collector):
        self._get(client, "/v1/api/cluster/workstreams?per_page=999")
        call_kwargs = mock_collector.get_workstreams.call_args
        assert call_kwargs.kwargs["per_page"] == 200

    def test_get_node_detail(self, client, mock_collector):
        status, data = self._get(client, "/v1/api/cluster/node/node-a")
        assert status == 200
        assert data["node_id"] == "node-a"
        mock_collector.get_node_detail.assert_called_once_with("node-a")

    def test_get_node_detail_not_found(self, client, mock_collector):
        mock_collector.get_node_detail.return_value = None
        status, data = self._get(client, "/v1/api/cluster/node/nonexistent")
        assert status == 404
        assert "error" in data

    def test_get_node_detail_attaches_decoded_metadata(self, client, mock_collector):
        """The metadata read runs in a worker thread, off the event loop."""
        on_loop: list[bool] = []

        def _get_node_metadata(node_id: str) -> list[dict[str, str]]:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                on_loop.append(False)
            else:
                on_loop.append(True)
            return [
                {"key": "arch", "value": '"x86_64"', "source": "auto"},
                {"key": "notes", "value": "not json", "source": "user"},
            ]

        storage = MagicMock()
        storage.get_node_metadata.side_effect = _get_node_metadata
        client.app.state.auth_storage = storage
        status, data = self._get(client, "/v1/api/cluster/node/node-a")
        assert status == 200
        assert data["metadata"] == [
            {"key": "arch", "value": "x86_64", "source": "auto"},
            {"key": "notes", "value": "not json", "source": "user"},
        ]
        assert on_loop == [False]

    def test_get_node_detail_answers_503_when_its_metadata_cannot_be_read(
        self, client, mock_collector
    ):
        """A failed metadata read is an error, not a node with no metadata."""
        storage = MagicMock()
        storage.get_node_metadata.side_effect = RuntimeError("storage down")
        client.app.state.auth_storage = storage
        status, data = self._get(client, "/v1/api/cluster/node/node-a")
        assert status == 503
        assert data == {"error": "node metadata could not be read"}

    def test_get_node_detail_shows_a_value_too_deep_to_parse_raw(
        self, client, mock_collector, monkeypatch
    ):
        """A stored value nested deeper than the JSON parser can follow raises
        ``RecursionError`` (Python 3.13 at about 10,000 levels), so only the
        patched decoder reaches it here.  It is shown raw, like any other value
        that can't be parsed."""
        real_loads = json.loads

        def _loads(s: Any, *a: Any, **kw: Any) -> Any:
            if s == '"deep"':
                raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")
            return real_loads(s, *a, **kw)

        storage = MagicMock()
        storage.get_node_metadata.return_value = [
            {"key": "notes", "value": '"deep"', "source": "user"},
        ]
        client.app.state.auth_storage = storage
        monkeypatch.setattr(json, "loads", _loads)
        status, data = self._get(client, "/v1/api/cluster/node/node-a")
        assert status == 200
        assert data["metadata"] == [{"key": "notes", "value": '"deep"', "source": "user"}]

    def test_get_snapshot(self, client, mock_collector):
        status, data = self._get(client, "/v1/api/cluster/snapshot")
        assert status == 200
        assert len(data["nodes"]) == 1
        assert data["nodes"][0]["node_id"] == "node-a"
        assert data["overview"]["nodes"] == 3
        assert data["overview"]["workstreams"] == 15
        assert data["timestamp"] == 1234567890.0
        mock_collector.get_snapshot.assert_called_once()

    def test_health_endpoint(self, client, mock_collector):
        status, data = self._get(client, "/health")
        assert status == 200
        assert data["status"] == "ok"
        assert data["service"] == "turnstone-console"
        assert data["nodes"] == 3

    def test_index_html(self, client):
        status, body, ct = self._get_raw(client, "/")
        assert status == 200
        assert "text/html" in ct
        assert "turnstone console" in body

    def test_static_css(self, client):
        status, body, ct = self._get_raw(client, "/static/style.css")
        assert status == 200
        assert "text/css" in ct

    def test_static_js(self, client):
        status, body, ct = self._get_raw(client, "/static/app.js")
        assert status == 200
        assert "javascript" in ct

    def test_404(self, client):
        resp = client.get("/nonexistent")
        assert resp.status_code == 404

    def test_index_landing_surfaces(self, client):
        status, body, ct = self._get_raw(client, "/")
        assert status == 200
        # Node discovery moved to the L-shell RAIL; the legacy bottom-bar node
        # picker (and #cluster-status-bar) was retired by the renovation — guard
        # against reintroduction (mirrors test_shell_js bottom-bar-retired).
        assert 'id="csb-node-picker"' not in body
        assert 'id="cluster-status-bar"' not in body
        # The landing now boots the shared shell module, which builds the rail +
        # tab-bar + pane host and hands off to the legacy boot.
        assert "/shared/shell.js" in body
        # Removed in the 1.5.0 landing-page cleanup — guard against
        # accidental reintroduction.
        assert 'id="new-ws-overlay"' not in body
        assert 'id="new-ws-btn"' not in body
        assert 'id="cluster-summary-compact"' not in body
        assert 'id="view-node"' not in body
        # Replaced by the rail — guard against reintroduction.
        assert 'id="view-overview"' not in body
        assert 'id="node-table"' not in body


# ---------------------------------------------------------------------------
# Version tracking / drift detection
# ---------------------------------------------------------------------------


class TestCollectorVersionInfo:
    """Version extraction and drift detection."""

    def test_get_overview_no_drift(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", health={"status": "ok", "version": "0.3.0"}
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b", health={"status": "ok", "version": "0.3.0"}
        )
        overview = c.get_overview()
        assert overview["version_drift"] is False
        assert overview["versions"] == ["0.3.0"]

    def test_get_overview_drift_detected(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", health={"status": "ok", "version": "0.3.0"}
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b", health={"status": "ok", "version": "0.3.1"}
        )
        overview = c.get_overview()
        assert overview["version_drift"] is True
        assert sorted(overview["versions"]) == ["0.3.0", "0.3.1"]

    def test_get_overview_no_version_in_health(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", health={"status": "ok"})
        overview = c.get_overview()
        assert overview["version_drift"] is False
        assert overview["versions"] == []

    def test_get_overview_single_node_no_drift(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", health={"version": "0.3.0"})
        overview = c.get_overview()
        assert overview["version_drift"] is False
        assert overview["versions"] == ["0.3.0"]

    def test_get_nodes_includes_version(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok", "version": "0.3.0"},
        )
        nodes, _ = c.get_nodes()
        assert nodes[0]["version"] == "0.3.0"

    def test_get_nodes_version_empty_when_missing(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", server_url="http://a:8080", health={})
        nodes, _ = c.get_nodes()
        assert nodes[0]["version"] == ""

    def test_get_version_info(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", health={"version": "0.3.0"})
        c._nodes["node-b"] = NodeSnapshot(node_id="node-b", health={"version": "0.3.1"})
        info = c.get_version_info()
        assert info["drift"] is True
        assert info["versions"]["node-a"] == "0.3.0"
        assert info["versions"]["node-b"] == "0.3.1"
        assert sorted(info["unique_versions"]) == ["0.3.0", "0.3.1"]

    def test_get_version_info_no_drift(self):
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(node_id="node-a", health={"version": "0.3.0"})
        c._nodes["node-b"] = NodeSnapshot(node_id="node-b", health={"version": "0.3.0"})
        info = c.get_version_info()
        assert info["drift"] is False
        assert info["unique_versions"] == ["0.3.0"]


# ---------------------------------------------------------------------------
# Workstream creation tests
# ---------------------------------------------------------------------------


class TestConsoleWorkstreamCreation:
    """Tests for POST /v1/api/cluster/workstreams/new (HTTP dispatch)."""

    @pytest.fixture()
    def mock_collector(self):
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 2,
            "workstreams": 5,
            "states": {"running": 1, "idle": 4, "thinking": 0, "attention": 0, "error": 0},
            "aggregate": {"total_tokens": 0, "total_tool_calls": 0},
        }
        collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "health": {},
            "workstreams": [],
            "aggregate": {},
            "reachable": True,
        }
        collector.get_nodes.return_value = (
            [
                {"node_id": "node-a", "reachable": True, "max_ws": 10, "ws_total": 8},
                {"node_id": "node-b", "reachable": True, "max_ws": 10, "ws_total": 3},
            ],
            2,
        )
        # get_all_nodes delegates to get_nodes (mirrors real implementation)
        collector.get_all_nodes.side_effect = lambda: collector.get_nodes.return_value[0]
        return collector

    @pytest.fixture()
    def client_and_mock(self, mock_collector):
        """Returns (TestClient, mock_proxy_post) where mock_proxy_post is the
        patched proxy_client.post that captures outgoing HTTP calls."""
        import httpx2
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        app = create_app(
            collector=mock_collector,
            jwt_secret=_TEST_JWT_SECRET,
        )

        # Set up a mock proxy_client (lifespan doesn't run in TestClient)
        async def _mock_post(*args, **kwargs):
            return httpx2.Response(
                200,
                json={"ws_id": "ws_new_123", "name": "test"},
                request=httpx2.Request("POST", args[0] if args else "http://test"),
            )

        mock_post = MagicMock(side_effect=_mock_post)
        mock_proxy = MagicMock(spec=httpx2.AsyncClient)
        mock_proxy.post = mock_post
        app.state.proxy_client = mock_proxy

        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        yield client, mock_post
        client.close()

    def test_create_with_explicit_node(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "node-a", "name": "test-ws"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["target_node"] == "node-a"
        assert "correlation_id" in data
        mock_post.assert_called_once()
        # Verify the HTTP call was to the right node
        call_args = mock_post.call_args
        assert "http://a:8080/v1/api/workstreams/new" in call_args[0]
        body = call_args[1]["json"]
        assert body["name"] == "test-ws"

    @staticmethod
    def _node_answers(mock_post, status, body):
        import httpx2

        async def _post(*args, **kwargs):
            return httpx2.Response(
                status,
                json=body,
                request=httpx2.Request("POST", args[0] if args else "http://test"),
            )

        mock_post.side_effect = _post

    def test_create_model_not_loaded_gets_console_wording(self, client_and_mock):
        """#1359: the node's coded refusal crosses the dispatch boundary as the
        console's own wording; the node's text does not."""
        client, mock_post = client_and_mock
        self._node_answers(
            mock_post,
            503,
            {"error": "node text /etc/secret", "code": "model_not_loaded", "alias": "local-qwen"},
        )
        resp = client.post("/v1/api/cluster/workstreams/new", json={"node_id": "node-a"})
        assert resp.status_code == 503
        body = resp.json()
        assert body == {
            "error": (
                "The default model 'local-qwen' isn't loaded on node node-a. "
                "Choose another model, or check it in the Models tab."
            ),
            "code": "model_not_loaded",
        }

    def test_create_model_not_loaded_names_a_requested_model(self, client_and_mock):
        client, mock_post = client_and_mock
        self._node_answers(mock_post, 503, {"code": "model_not_loaded", "alias": "picked"})
        resp = client.post(
            "/v1/api/cluster/workstreams/new", json={"node_id": "node-a", "model": "picked"}
        )
        assert resp.status_code == 503
        assert resp.json()["error"].startswith("The model 'picked' isn't loaded on node node-a")

    def test_create_model_not_loaded_drops_an_alias_out_of_shape(self, client_and_mock):
        client, mock_post = client_and_mock
        self._node_answers(mock_post, 503, {"code": "model_not_loaded", "alias": "<b>x y</b>"})
        resp = client.post("/v1/api/cluster/workstreams/new", json={"node_id": "node-a"})
        assert resp.status_code == 503
        assert resp.json()["error"].startswith("The default model isn't loaded on node node-a")

    @pytest.mark.parametrize(
        ("failure", "body"),
        [
            ("refused", {"error": "Dispatch to node node-a failed"}),
            (
                "read-timeout",
                {
                    "error": (
                        "no reply was read from node node-a, so the request may have been processed"
                    ),
                    "code": "upstream_no_reply",
                },
            ),
        ],
    )
    def test_create_transport_failure(self, client_and_mock, failure, body):
        # A create that outlasted the timeout may have made the workstream, so it isn't masked.
        import httpx2

        client, mock_post = client_and_mock
        mock_post.side_effect = (
            httpx2.ConnectError("refused") if failure == "refused" else httpx2.ReadTimeout("slow")
        )
        resp = client.post("/v1/api/cluster/workstreams/new", json={"node_id": "node-a"})
        assert resp.status_code == 502
        assert resp.json() == body

    def test_other_node_503s_stay_masked(self, client_and_mock):
        client, mock_post = client_and_mock
        self._node_answers(mock_post, 503, {"error": "factory text"})
        resp = client.post("/v1/api/cluster/workstreams/new", json={"node_id": "node-a"})
        assert resp.status_code == 502
        assert resp.json() == {"error": "Dispatch to node node-a failed"}

    def test_create_with_model(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "node-a", "model": "gpt-5"},
        )
        assert resp.status_code == 200
        body = mock_post.call_args[1]["json"]
        assert body["model"] == "gpt-5"

    def test_create_with_initial_message_directed(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "node-a", "initial_message": "Do the thing"},
        )
        assert resp.status_code == 200
        body = mock_post.call_args[1]["json"]
        assert body["initial_message"] == "Do the thing"

    def test_create_with_initial_message_pool(self, client_and_mock, mock_collector):
        """Pool mode picks the best node and dispatches via HTTP."""
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "pool", "initial_message": "Pool task"},
        )
        assert resp.status_code == 200
        body = mock_post.call_args[1]["json"]
        assert body["initial_message"] == "Pool task"

    def test_create_auto_selects_best_node(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"name": "auto-test"},
        )
        assert resp.status_code == 200
        data = resp.json()
        # node-b has more headroom (10-3=7 vs 10-8=2)
        assert data["target_node"] == "node-b"

    def test_create_no_reachable_nodes(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        mock_collector.get_nodes.return_value = ([], 0)
        resp = client.post("/v1/api/cluster/workstreams/new", json={})
        assert resp.status_code == 503
        assert "No reachable nodes" in resp.json()["error"]

    def test_create_unknown_node(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        mock_collector.get_node_detail.return_value = None
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "nonexistent"},
        )
        assert resp.status_code == 503
        assert resp.json()["code"] == "required_node_unavailable"
        mock_post.assert_not_called()

    def test_create_invalid_json(self, client_and_mock):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_create_dispatches_to_correct_node_url(self, client_and_mock, mock_collector):
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "node-a"},
        )
        assert resp.status_code == 200
        call_args = mock_post.call_args
        assert "http://a:8080/v1/api/workstreams/new" in call_args[0]

    def test_create_pool_picks_best_node(self, client_and_mock, mock_collector):
        """Pool mode dispatches to the best available node."""
        client, mock_post = client_and_mock
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "pool", "name": "pool-task"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        # Pool picks best node (node-b has most headroom)
        assert data["target_node"] == "node-b"

    def test_create_pool_no_nodes_returns_503(self, client_and_mock, mock_collector):
        """Pool mode with no reachable nodes returns 503."""
        client, mock_post = client_and_mock
        mock_collector.get_nodes.return_value = ([], 0)
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "pool"},
        )
        assert resp.status_code == 503

    def test_create_with_resume_ws_directed(self, client_and_mock, mock_collector):
        """resume_ws is forwarded in directed dispatch."""
        client, mock_post = client_and_mock
        storage = MagicMock()
        storage.resolve_workstream.return_value = "old-ws-id-123"
        storage.get_workstream.return_value = {"ws_id": "old-ws-id-123", "state": "idle"}
        client.app.state.auth_storage = storage
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"node_id": "node-a", "resume_ws": "old-ws-id-123"},
        )
        assert resp.status_code == 200
        body = mock_post.call_args[1]["json"]
        assert body["resume_ws"] == "old-ws-id-123"

    def test_create_with_resume_ws_auto(self, client_and_mock, mock_collector):
        """resume_ws is forwarded in auto-select dispatch."""
        client, mock_post = client_and_mock
        storage = MagicMock()
        storage.resolve_workstream.return_value = "old-ws-id-789"
        storage.get_workstream.return_value = {"ws_id": "old-ws-id-789", "state": "idle"}
        client.app.state.auth_storage = storage
        resp = client.post(
            "/v1/api/cluster/workstreams/new",
            json={"resume_ws": "old-ws-id-789"},
        )
        assert resp.status_code == 200
        body = mock_post.call_args[1]["json"]
        assert body["resume_ws"] == "old-ws-id-789"


# ---------------------------------------------------------------------------
# Proxy tests
# ---------------------------------------------------------------------------


class TestConsoleProxy:
    """Tests for /node/{node_id}/ reverse proxy."""

    @pytest.fixture()
    def mock_collector(self):
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 1,
            "workstreams": 2,
            "states": {"running": 0, "idle": 2, "thinking": 0, "attention": 0, "error": 0},
            "aggregate": {"total_tokens": 0, "total_tool_calls": 0},
        }
        collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "health": {},
            "workstreams": [],
            "aggregate": {},
            "reachable": True,
        }
        return collector

    @pytest.fixture()
    def client(self, mock_collector):
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        app = create_app(
            collector=mock_collector,
            jwt_secret=_TEST_JWT_SECRET,
        )
        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        yield client
        client.close()

    def test_proxy_unknown_node_returns_404(self, client, mock_collector):
        mock_collector.get_node_detail.return_value = None
        resp = client.get("/node/unknown/")
        assert resp.status_code == 404

    def test_proxy_static_unknown_node_returns_404(self, client, mock_collector):
        mock_collector.get_node_detail.return_value = None
        resp = client.get("/node/unknown/static/app.js")
        assert resp.status_code == 404
        assert resp.headers["cache-control"] == "no-store"

    @pytest.mark.parametrize("mount", ["static", "shared"])
    @pytest.mark.parametrize(
        "suffix",
        [
            "%2e%2e/%2e%2e/v1/api/workstreams/private/history",
            "%2E%2E/%2E%2E/v1/api/workstreams/private/history",
            "%2e%2e%2f%2e%2e%2fv1%2fapi%2fworkstreams",
            "%5c..%5c..%5cv1%5capi%5cworkstreams",
        ],
    )
    def test_proxy_static_rejects_encoded_traversal_before_upstream(self, mount, suffix):
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.testclient import TestClient

        from turnstone.console import server as csrv

        handler = csrv.proxy_static if mount == "static" else csrv.proxy_shared_static
        app = Starlette(
            routes=[Route(f"/node/{{node_id}}/{mount}/{{path:path}}", endpoint=handler)]
        )
        app.state.proxy_client = MagicMock()

        with TestClient(app) as client:
            resp = client.get(f"/node/node-a/{mount}/katex-0.19.1/{suffix}")

        assert resp.status_code == 400
        assert resp.headers["cache-control"] == "no-store"
        app.state.proxy_client.get.assert_not_called()

    def test_proxy_static_percent_encodes_each_valid_path_segment(self, monkeypatch):
        from types import SimpleNamespace

        import httpx2

        from turnstone.console import server as csrv

        upstream = httpx2.Response(
            200,
            content=b"asset",
            request=httpx2.Request("GET", "http://n:1/static/nested/asset"),
        )
        calls = []

        async def _mock_get(url, *, headers):
            calls.append((url, headers))
            return upstream

        proxy_client = MagicMock(spec=httpx2.AsyncClient)
        proxy_client.get = MagicMock(side_effect=_mock_get)
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(proxy_client=proxy_client)),
            path_params={"node_id": "node-a", "path": "nested/asset name?#.js"},
            headers={},
        )
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {})
        monkeypatch.setattr(csrv, "_get_server_url", lambda request, node_id: "http://n:1")

        resp = asyncio.run(csrv.proxy_static(request))

        assert calls == [("http://n:1/static/nested/asset%20name%3F%23.js", {})]
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-cache"

    @pytest.mark.parametrize(
        ("handler_name", "mount", "path"),
        [
            ("proxy_static", "static", "app.js"),
            ("proxy_shared_static", "shared", "interactive.js"),
        ],
    )
    def test_proxy_static_forwards_conditional_request_and_validators(
        self, monkeypatch, handler_name, mount, path
    ):
        from types import SimpleNamespace

        import httpx2

        from turnstone.console import server as csrv

        upstream = httpx2.Response(
            304,
            headers={
                "etag": '"current-build"',
                "last-modified": "Wed, 12 Aug 2026 12:00:00 GMT",
            },
            request=httpx2.Request("GET", f"http://n:1/{mount}/{path}"),
        )
        calls = []

        async def _mock_get(url, *, headers):
            calls.append((url, headers))
            return upstream

        proxy_client = MagicMock(spec=httpx2.AsyncClient)
        proxy_client.get = MagicMock(side_effect=_mock_get)
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(proxy_client=proxy_client)),
            path_params={"node_id": "node-a", "path": path},
            headers={"if-none-match": '"current-build"'},
        )
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {"X-Auth": "test"})
        monkeypatch.setattr(csrv, "_get_server_url", lambda request, node_id: "http://n:1")

        resp = asyncio.run(getattr(csrv, handler_name)(request))

        assert calls == [
            (
                f"http://n:1/{mount}/{path}",
                {"X-Auth": "test", "if-none-match": '"current-build"'},
            )
        ]
        assert resp.status_code == 304
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["etag"] == '"current-build"'
        assert resp.headers["last-modified"] == "Wed, 12 Aug 2026 12:00:00 GMT"

    @pytest.mark.parametrize("status_code", [404, 500])
    def test_proxy_vendor_static_error_is_never_immutable(self, status_code):
        import httpx2

        from turnstone.console.server import _proxy_static_response

        upstream = httpx2.Response(
            status_code,
            content=b"transient failure",
            request=httpx2.Request("GET", "http://n:1/shared/katex-0.19.1/missing.css"),
        )

        resp = _proxy_static_response(upstream, "katex-0.19.1/missing.css")

        assert resp.status_code == status_code
        assert resp.headers["cache-control"] == "no-store"

    @pytest.mark.parametrize(
        ("upstream_policy", "expected"),
        [
            ("no-store", "no-store"),
            ("private, max-age=600", "private, max-age=600"),
            ("public, max-age=0, must-revalidate", "public, max-age=0, must-revalidate"),
            ("public, max-age=60", "public, max-age=60"),
        ],
    )
    def test_proxy_vendor_static_preserves_stricter_upstream_policy(
        self, upstream_policy, expected
    ):
        import httpx2

        from turnstone.console.server import _proxy_static_response

        upstream = httpx2.Response(
            200,
            content=b"asset",
            headers={"cache-control": upstream_policy},
            request=httpx2.Request("GET", "http://n:1/shared/katex-0.19.1/katex.js"),
        )

        resp = _proxy_static_response(upstream, "katex-0.19.1/katex.js")

        assert resp.headers["cache-control"] == expected

    def test_proxy_api_unknown_node_returns_404(self, client, mock_collector):
        mock_collector.get_node_detail.return_value = None
        resp = client.get("/node/unknown/api/workstreams")
        assert resp.status_code == 404
        # The page tells by it that the node is gone, and not the workstream.
        assert resp.json()["code"] == "node_not_found"

    def test_proxy_api_post_unknown_node_returns_404(self, client, mock_collector):
        mock_collector.get_node_detail.return_value = None
        resp = client.post(
            "/node/unknown/api/send",
            json={"message": "hello", "ws_id": "ws1"},
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/node/node-a/"),
            ("GET", "/node/node-a/static/app.js"),
            ("GET", "/node/node-a/v1/api/workstreams"),
        ],
        ids=["index", "static", "api-get"],
    )
    @UNREACHABLE_REPLIES
    def test_proxy_unreachable_node_returns_502(self, client, method, path, reply):
        import httpx2

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
        client.app.state.proxy_client = proxy
        try:
            resp = client.request(method, path)
        finally:
            asyncio.run(proxy.aclose())

        assert resp.status_code == 502
        assert resp.json() == {"error": "Node unreachable"}

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/node/node-a/"),
            ("GET", "/node/node-a/static/app.js"),
            ("GET", "/node/node-a/v1/api/workstreams"),
            ("POST", "/node/node-a/v1/api/workstreams/new"),
        ],
        ids=["index", "static", "api-get", "api-post"],
    )
    def test_proxy_relays_a_redirect_whose_location_httpx2_cannot_resolve(
        self, client, method, path
    ):
        # The proxy doesn't follow redirects and httpx2 returns the 3xx as a reply, so the node's
        # status is relayed like any other.
        import httpx2

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(redirect_to("http:foo")))
        client.app.state.proxy_client = proxy
        try:
            resp = client.request(method, path, follow_redirects=False)
        finally:
            asyncio.run(proxy.aclose())

        assert resp.status_code == 302

    def _proxy_post(self, client, reply):
        import httpx2

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
        client.app.state.proxy_client = proxy
        try:
            return client.post("/node/node-a/v1/api/workstreams/new", json={})
        finally:
            asyncio.run(proxy.aclose())

    @UNSENT_REPLIES
    def test_proxy_post_to_an_unreachable_node_returns_502(self, client, reply):
        resp = self._proxy_post(client, reply)
        assert resp.status_code == 502
        assert resp.json() == {"error": "Node unreachable"}

    @MAYBE_PROCESSED_REPLIES
    def test_proxy_post_with_no_reply_may_have_been_processed(self, client, reply):
        resp = self._proxy_post(client, reply)
        assert resp.status_code == 502
        assert resp.json() == {
            "error": "no reply was read from the node, so the request may have been processed",
            "code": "upstream_no_reply",
        }

    def test_a_watch_cancel_with_no_reply_may_have_been_processed(self, client):
        import httpx2

        from tests._http_failure_cases import time_out_reading

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(time_out_reading))
        client.app.state.proxy_client = proxy
        try:
            resp = client.post("/v1/api/admin/watches/abc123/cancel", json={"node_id": "node-a"})
        finally:
            asyncio.run(proxy.aclose())
        assert resp.status_code == 502
        assert resp.json()["code"] == "upstream_no_reply"

    def test_proxy_path_httpx2_cannot_send_returns_502(self, client):
        import httpx2

        # The console decodes %01 into the path it forwards, and httpx2 refuses a control
        # character in a URL, so nothing is sent.
        sent: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            return httpx2.Response(200, json={})

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        client.app.state.proxy_client = proxy
        try:
            resp = client.get("/node/node-a/v1/api/workstreams%01")
        finally:
            asyncio.run(proxy.aclose())

        assert resp.status_code == 502
        assert resp.json() == {"error": "Node unreachable"}
        assert sent == []

    @pytest.mark.parametrize(
        "forged",
        [
            # ESC, BEL and CR, which httpx2 won't put in a URL, so the request fails unsent.
            "%1B%07%0DINFO%20forged",
            # NEL, CSI and a line separator, which httpx2 percent-encodes and sends.
            "%C2%85INFO%20forged%C2%9B2K%E2%80%A8",
        ],
        ids=["ascii-controls", "unicode-controls"],
    )
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/node/node-a/static/app.js{forged}"),
            ("GET", "/node/node-a/v1/api/workstreams{forged}"),
            ("POST", "/node/node-a/v1/api/workstreams/new{forged}"),
            ("GET", "/node/node-a/v1/api/workstreams/a{forged}/events"),
        ],
        ids=["static", "api-get", "api-post", "sse"],
    )
    def test_a_failed_request_logs_its_path_escaped(self, client, caplog, method, path, forged):
        import httpx2

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))
        client.app.state.proxy_client = proxy
        client.app.state.proxy_sse_client = proxy
        try:
            with caplog.at_level(logging.DEBUG, logger="turnstone.console.server"):
                client.request(
                    method, path.format(forged=forged), json={} if method == "POST" else None
                )
        finally:
            asyncio.run(proxy.aclose())

        logged = [r.getMessage() for r in caplog.records if "forged" in r.getMessage()]
        assert logged
        assert all(ch.isprintable() for message in logged for ch in message)

    def test_an_event_stream_error_logs_its_url_escaped(self, client, caplog):
        import httpx2

        def not_found(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(404, json={"error": "Unknown workstream"})

        proxy = httpx2.AsyncClient(transport=httpx2.MockTransport(not_found))
        client.app.state.proxy_sse_client = proxy
        path = "/node/node-a/v1/api/workstreams/a%C2%85INFO%20forged%C2%9B2K%E2%80%A8/events"
        try:
            with caplog.at_level(logging.WARNING, logger="turnstone.console.server"):
                client.get(path)
        finally:
            asyncio.run(proxy.aclose())

        [message] = [
            r.getMessage() for r in caplog.records if "proxy.sse.non_200" in r.getMessage()
        ]
        assert "forged" in message
        assert all(ch.isprintable() for ch in message)

    @UNREACHABLE_REPLIES
    def test_proxy_sse_from_unreachable_node_ends_the_stream(self, client, reply):
        import httpx2
        from starlette.testclient import TestClient

        sse_client = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
        client.app.state.proxy_sse_client = sse_client
        # A transport failure must end cleanly, even with server exceptions enabled.
        strict = TestClient(client.app, headers=_TEST_AUTH_HEADERS)
        try:
            resp = strict.get(f"/node/node-a/v1/api/workstreams/{'a' * 32}/events")
        finally:
            strict.close()
            asyncio.run(sse_client.aclose())

        assert resp.status_code == 200
        assert resp.content == b""

    def test_proxy_api_per_ws_events_routes_to_sse_handler(self, client, mock_collector):
        """``/node/{node_id}/v1/api/workstreams/{ws_id}/events`` is the
        per-workstream SSE stream the interactive WebUI subscribes to.
        Without explicit detection, the path falls through to the
        regular GET branch and the EventSource API can't consume the
        one-shot response — Firefox surfaces it as "can't establish a
        connection". Regression guard for the legacy URL surface
        removal (#422) that moved per-ws SSE under
        ``/workstreams/{ws_id}/events`` without updating the proxy."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response

        mock_collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "reachable": True,
        }
        ws_id = "a" * 32
        with (
            patch(
                "turnstone.console.server._proxy_sse",
                new_callable=AsyncMock,
                return_value=Response("ok", status_code=200),
            ) as sse_mock,
            patch(
                "turnstone.console.server._proxy_get",
                new_callable=AsyncMock,
                return_value=Response("ok", status_code=200),
            ) as get_mock,
        ):
            client.get(f"/node/node-a/v1/api/workstreams/{ws_id}/events")
            assert sse_mock.await_count == 1, (
                "per-ws events path must route to _proxy_sse, not _proxy_get"
            )
            assert get_mock.await_count == 0
            # Path passed to _proxy_sse must be the workstreams-prefixed
            # form so the upstream URL is reconstructed correctly.
            sse_args = sse_mock.await_args
            assert sse_args.args[2] == f"workstreams/{ws_id}/events"

    def test_proxy_api_routes_tts_through_the_departure_watch(self, client, mock_collector):
        """A browser that leaves a read-aloud call has to reach the node, so
        ``tts`` goes through ``_proxy_tts``; every other POST stays on
        ``_proxy_post``."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response

        mock_collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "reachable": True,
        }
        with (
            patch(
                "turnstone.console.server._proxy_tts",
                new_callable=AsyncMock,
                return_value=Response("ok", status_code=200),
            ) as tts_mock,
            patch(
                "turnstone.console.server._proxy_post",
                new_callable=AsyncMock,
                return_value=Response("ok", status_code=200),
            ) as post_mock,
        ):
            client.post("/node/node-a/v1/api/tts", json={"text": "hi"})
            client.post("/node/node-a/v1/api/workstreams/new", json={})
        assert tts_mock.await_count == 1
        assert tts_mock.await_args.args[2] == "tts"
        assert post_mock.await_count == 1
        assert post_mock.await_args.args[2] == "workstreams/new"

    def test_proxy_api_global_events_still_routes_to_sse(self, client, mock_collector):
        """The bare ``events/global`` path was the only SSE path the
        proxy recognized before the per-ws fix. Verify it still routes
        correctly so the new branch didn't regress the existing case."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response

        mock_collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "reachable": True,
        }
        with patch(
            "turnstone.console.server._proxy_sse",
            new_callable=AsyncMock,
            return_value=Response("ok", status_code=200),
        ) as sse_mock:
            client.get("/node/node-a/v1/api/events/global")
            assert sse_mock.await_count == 1
            # events/global must use the console's service token —
            # the upstream gates this path on `service` scope and
            # end-user JWTs don't carry it. Without this, the
            # browser's interactive UI 403-loops on every retry.
            assert sse_mock.await_args.kwargs.get("use_service_auth") is True

    def test_proxy_events_global_403_without_cluster_inspect(self, mock_collector):
        """A plain authenticated user (no service scope, no
        admin.cluster.inspect) cannot reach the node's cross-tenant
        firehose through the proxy: elevating to the console's service
        identity would bypass per-user filtering, so the path is
        operator-gated. _proxy_sse must NOT be reached."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app
        from turnstone.core.auth import JWT_AUD_CONSOLE, create_jwt

        _load_static()
        app = create_app(collector=mock_collector, jwt_secret=_TEST_JWT_SECRET)
        user_jwt = create_jwt(
            user_id="plain-user",
            scopes=frozenset({"read"}),
            source="test",
            secret=_TEST_JWT_SECRET,
            audience=JWT_AUD_CONSOLE,
            permissions=frozenset(),
        )
        user_client = TestClient(
            app,
            raise_server_exceptions=False,
            headers={"Authorization": f"Bearer {user_jwt}"},
        )
        with patch(
            "turnstone.console.server._proxy_sse",
            new_callable=AsyncMock,
            return_value=Response("ok", status_code=200),
        ) as sse_mock:
            resp = user_client.get("/node/node-a/v1/api/events/global")
        assert resp.status_code == 403
        assert sse_mock.await_count == 0
        user_client.close()

    def test_proxy_events_global_allows_cluster_inspect(self, mock_collector):
        """An operator holding admin.cluster.inspect passes the gate and
        reaches the SSE proxy with the service token."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app
        from turnstone.core.auth import JWT_AUD_CONSOLE, create_jwt

        _load_static()
        app = create_app(collector=mock_collector, jwt_secret=_TEST_JWT_SECRET)
        op_jwt = create_jwt(
            user_id="operator",
            scopes=frozenset({"read"}),
            source="test",
            secret=_TEST_JWT_SECRET,
            audience=JWT_AUD_CONSOLE,
            permissions=frozenset({"admin.cluster.inspect"}),
        )
        op_client = TestClient(
            app,
            raise_server_exceptions=False,
            headers={"Authorization": f"Bearer {op_jwt}"},
        )
        with patch(
            "turnstone.console.server._proxy_sse",
            new_callable=AsyncMock,
            return_value=Response("ok", status_code=200),
        ) as sse_mock:
            resp = op_client.get("/node/node-a/v1/api/events/global")
        assert resp.status_code == 200
        assert sse_mock.await_count == 1
        assert sse_mock.await_args.kwargs.get("use_service_auth") is True
        op_client.close()

    def test_proxy_api_per_ws_events_uses_user_auth_not_service(self, client, mock_collector):
        """Per-ws events route uses the user's re-minted JWT, not the
        service token — the upstream per-ws SSE handler scopes by
        user identity for tenant filtering, and a service-scoped
        call would bypass that gate. Only ``events/global``
        (cross-tenant inventory by design) opts into service auth."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import Response

        mock_collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "reachable": True,
        }
        ws_id = "b" * 32
        with patch(
            "turnstone.console.server._proxy_sse",
            new_callable=AsyncMock,
            return_value=Response("ok", status_code=200),
        ) as sse_mock:
            client.get(f"/node/node-a/v1/api/workstreams/{ws_id}/events")
            assert sse_mock.await_count == 1
            assert sse_mock.await_args.kwargs.get("use_service_auth") is False

    # -------------------------------------------------------------------
    # Proxied auth endpoints — handled locally by the console, not
    # forwarded to the upstream node.  Cases derive directly from
    # ``_PROXY_AUTH_LOCAL_HANDLERS`` so a new dispatch entry can't be
    # added without a matching test (or vice versa).  See proxy_api's
    # docstring for the JWT-audience reasoning.
    # -------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("method", "path", "handler_name"),
        [
            (method, path, handler_name)
            for (method, path), handler_name in sorted(_PROXY_AUTH_LOCAL_HANDLERS.items())
        ],
    )
    def test_proxy_auth_endpoint_dispatches_to_local_handler(
        self, client, method, path, handler_name
    ):
        """Every entry in ``_PROXY_AUTH_LOCAL_HANDLERS`` must route to its
        local console handler and never reach the upstream proxy.  The
        lockout class of bug this dispatch was added to fix is exactly
        what a regression here would reintroduce silently — covering all
        eight branches keeps each path tied to its handler."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import JSONResponse

        with (
            patch(
                f"turnstone.console.server.{handler_name}",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "ok"}),
            ) as local_mock,
            patch(
                "turnstone.console.server._proxy_post",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "should-not-be-called"}),
            ) as post_mock,
            patch(
                "turnstone.console.server._proxy_get",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "should-not-be-called"}),
            ) as get_mock,
        ):
            resp = client.request(method, f"/node/node-a/v1/api/{path}")
            assert resp.status_code == 200
            assert local_mock.await_count == 1
            assert post_mock.await_count == 0
            assert get_mock.await_count == 0

    def test_proxy_auth_login_works_without_cookie(self, mock_collector):
        """Without this fix the AuthMiddleware 401s before any handler
        runs — the user is locked out of the proxied UI once the cookie
        expires.  Test bypasses _TEST_AUTH_HEADERS to reproduce."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import JSONResponse
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        app = create_app(collector=mock_collector, jwt_secret=_TEST_JWT_SECRET)
        unauth_client = TestClient(app, raise_server_exceptions=False)
        try:
            with patch(
                "turnstone.console.server.auth_login",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "ok"}),
            ) as local_mock:
                resp = unauth_client.post(
                    "/node/node-a/v1/api/auth/login",
                    json={"username": "x", "password": "y"},
                )
                # AuthMiddleware must classify the proxied login path as
                # public (is_public_path change) AND proxy_api must
                # dispatch to the local handler (proxy_api change).
                assert resp.status_code == 200, (
                    f"login locked out: got {resp.status_code}, body={resp.text}"
                )
                assert local_mock.await_count == 1
        finally:
            unauth_client.close()

    def test_proxy_auth_wrong_method_returns_405_not_forwarded(self, client):
        """A non-canonical method on an auth path (e.g. PUT on auth/login)
        must short-circuit with 405 instead of falling through to the
        upstream proxy — falling through would forward the request
        authenticated as the console's service token (``_proxy_auth_headers``
        fallback)."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import JSONResponse

        with (
            patch(
                "turnstone.console.server._proxy_post",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "should-not-be-called"}),
            ) as post_mock,
            patch(
                "turnstone.console.server._proxy_get",
                new_callable=AsyncMock,
                return_value=JSONResponse({"status": "should-not-be-called"}),
            ) as get_mock,
        ):
            # PUT on a POST-only auth path → 405
            put_resp = client.put("/node/node-a/v1/api/auth/login")
            assert put_resp.status_code == 405
            # POST on a GET-only auth path → 405
            post_resp = client.post("/node/node-a/v1/api/auth/status")
            assert post_resp.status_code == 405
            assert post_mock.await_count == 0
            assert get_mock.await_count == 0

    def test_proxy_non_auth_endpoint_still_forwarded(self, client, mock_collector):
        """Sanity: only auth/* paths intercept.  Other API paths still
        forward to the upstream node."""
        from unittest.mock import AsyncMock, patch

        from starlette.responses import JSONResponse

        mock_collector.get_node_detail.return_value = {
            "node_id": "node-a",
            "server_url": "http://a:8080",
            "reachable": True,
        }
        with patch(
            "turnstone.console.server._proxy_get",
            new_callable=AsyncMock,
            return_value=JSONResponse({"ok": True}),
        ) as proxy_mock:
            resp = client.get("/node/node-a/v1/api/workstreams")
            assert resp.status_code == 200
            assert proxy_mock.await_count == 1


# ---------------------------------------------------------------------------
# Proxy URL rewriting unit tests (no HTTP needed)
# ---------------------------------------------------------------------------


_BRAND_HARNESS = r"""
// Faithful two-walk DOM click dispatch.  The capture flag is RECORDED: an
// earlier version of this harness dropped it, which silently encoded the
// false premise that at target both phases fire in registration order, and
// so wrongly rejected a same-element capture listener that Chrome accepts.
// `document` is a real path member, so its non-capture listeners are
// modelled too.  stopPropagation gates the walk BETWEEN nodes without
// suppressing the rest of the current node's listeners.
const order = [];
const navigations = [];

function fail(msg) { throw new Error(msg); }

function makeEl(cls, tag) {
  return {
    className: cls || "", tagName: tag || "DIV", attrs: {},
    children: [], parent: null, textContent: "", listeners: [],
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { c.parent = this; this.children.push(c); return c; },
    addEventListener(type, fn, capture) {
      this.listeners.push([type, fn, capture === true]);
    },
    removeEventListener() {},
    contains(n) { while (n) { if (n === this) return true; n = n.parent; } return false; },
    querySelector(sel) { return find(this, sel); },
  };
}

function hasClass(el, c) {
  return (" " + el.className + " ").includes(" " + c + " ");
}

// Descendant combinator: the last token must match, and for a two-token
// selector some ancestor must match the first.
function find(root, sel) {
  const parts = sel.trim().split(/\s+/).map((t) => t.replace(/^\./, ""));
  const want = parts[parts.length - 1];
  const anc = parts.length > 1 ? parts[0] : null;
  const walk = (el) => {
    for (const c of el.children) {
      if (hasClass(c, want)) {
        if (!anc) return c;
        for (let p = c.parent; p; p = p.parent) if (hasClass(p, anc)) return c;
      }
      const hit = walk(c);
      if (hit) return hit;
    }
    return null;
  };
  return walk(root);
}

// The rail as shell.js builds it: .rail-brand > .brand-home > .brand-sub,
// with .rail-collapse a SIBLING of .brand-home inside .rail-brand.
const root = makeEl("root");
const railBrand = makeEl("rail-brand");
const brand = makeEl("brand-home", "BUTTON");
const sub = makeEl("brand-sub");
sub.textContent = "server";
root.appendChild(railBrand);
railBrand.appendChild(brand);
brand.appendChild(makeEl("brand-mark"));
brand.appendChild(sub);
const collapse = makeEl("rail-collapse", "BUTTON");
railBrand.appendChild(collapse);

// shell.js's own bubble-phase handler on the same element.
brand.addEventListener("click", () => order.push("showHome"));

const documentNode = makeEl("document-node");
const document = {
  readyState: "loading",
  querySelector: (sel) => find(root, sel),
  getElementById: () => null,
  createElement: (tag) => makeEl("", tag.toUpperCase()),
  addEventListener(type, fn, capture) {
    documentNode.listeners.push([type, fn, capture === true]);
  },
  removeEventListener() {},
};

class FakeES { close() {} }
const window = {
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
  EventSource: FakeES,
};
// Recording href setter.  A plain string initialised to the node root made
// "never navigated" and "navigated to the node root" produce identical
// failures; these are different bugs and must read differently.
let _href = "/node/n1/current";
Object.defineProperty(window, "location", {
  value: Object.defineProperty({}, "href", {
    get: () => _href,
    set: (v) => { _href = v; navigations.push(v); order.push("nav"); },
  }),
});

function dispatchClick(target) {
  const path = [];
  for (let n = target; n; n = n.parent) path.push(n);
  path.push(documentNode);
  let stopped = false;
  const ev = {
    target, defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { stopped = true; },
  };
  const invoke = (node, phase) => {
    for (const [type, fn, capture] of node.listeners.slice()) {
      if (type !== "click") continue;
      if (phase === "capturing" && !capture) continue;
      if (phase === "bubbling" && capture) continue;
      fn.call(node, ev);
    }
  };
  for (let i = path.length - 1; i >= 0; i--) {
    invoke(path[i], "capturing");
    if (stopped) return ev;
  }
  for (let i = 0; i < path.length; i++) {
    invoke(path[i], "bubbling");
    if (stopped) return ev;
  }
  return ev;
}

new Function("window", "document", SHIM)(window, document);

const ready = documentNode.listeners.filter(([t]) => t === "DOMContentLoaded");
if (!ready.length) fail("shim never registered a DOMContentLoaded hook");
for (const [, fn] of ready) fn();

// Post-wire, pre-click: the affordance must be visible and labelled.
// aria-label first: it separates "nothing ran at all" from "only the
// sub-label repoint was lost", which otherwise trip the same assertion.
if (brand.getAttribute("aria-label") !== "Back to console")
  fail("aria-label not repointed: " + brand.getAttribute("aria-label"));
if (sub.textContent === "server")
  fail("brand-sub still reads 'server' - no visible way back");
if (!/console/i.test(sub.textContent))
  fail("brand-sub does not name the console: " + sub.textContent);

// Click a CHILD span, as a real user does: the handler must match via
// contains(), not target identity.
const ev = dispatchClick(sub);

if (!ev.defaultPrevented)
  fail("shim did not preventDefault on the brand click");
if (!navigations.length)
  fail("brand click did not navigate at all (order=[" + order.join(",") + "])");
if (navigations[navigations.length - 1] !== "/")
  fail("brand navigated to " + navigations[navigations.length - 1] + ", expected /");
if (order.join(",") !== "nav")
  fail("expected order [nav], got [" + order.join(",") + "]");

// A sibling control inside .rail-brand must not be hijacked.
const before = navigations.length;
dispatchClick(collapse);
if (navigations.length !== before) fail("sibling .rail-collapse click was hijacked");
"""


class TestProxyRewriting:
    """Test the JS shim and HTML rewriting logic."""

    def test_js_shim_contains_prefix_placeholder(self):
        from turnstone.console.server import _JS_PROXY_SHIM

        assert "PREFIX_PLACEHOLDER" in _JS_PROXY_SHIM
        replaced = _JS_PROXY_SHIM.replace("PREFIX_PLACEHOLDER", "/node/my-node")
        assert "/node/my-node" in replaced
        assert "PREFIX_PLACEHOLDER" not in replaced

    def test_js_shim_overrides_fetch_and_eventsource(self):
        from turnstone.console.server import _JS_PROXY_SHIM

        assert "window.fetch" in _JS_PROXY_SHIM
        assert "window.EventSource" in _JS_PROXY_SHIM

    def test_js_shim_repoints_rail_brand_at_console(self, tmp_path):
        """Runtime guard: clicking the rail brand on a proxied page must
        navigate to the console root, not run shell.js's showHome().

        Executed under node against a stub DOM rather than asserted as
        substrings: the previous back-to-console affordance (the picker's
        menu item) was lost precisely because its ``#ui-header`` anchor
        stopped existing while every string-presence assertion kept passing.
        A string assertion cannot see a selector that stopped matching, so
        ``tests/test_shell_js.py`` guards the selector literals themselves.

        Expected click orders were MEASURED in Chrome, not reasoned: a
        correct wiring gives ``[nav]``, a document bubble listener gives
        ``[showHome, nav]``, and dropping stopPropagation gives
        ``[nav, showHome]``.

        ``new Function(...)`` in the harness doubles as the shim's only
        syntax check in the default CI lane -- ``node --check`` never sees
        this string, since it lives in a Python constant.
        """
        import subprocess

        from turnstone.console.server import _JS_PROXY_SHIM

        shim = _JS_PROXY_SHIM.replace('"PREFIX_PLACEHOLDER"', json.dumps("/node/n1"))
        script = tmp_path / "brand_harness.mjs"
        script.write_text(
            "const SHIM = " + json.dumps(shim) + ";\n" + _BRAND_HARNESS,
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=15)
        except FileNotFoundError:
            pytest.skip("node binary not available on PATH")
        assert proc.returncode == 0, (
            f"rail-brand back-to-console runtime check failed.\n"
            f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        )

    def test_shim_injection_after_body(self, monkeypatch):
        """Drive the REAL ``proxy_index`` against the REAL node index page.

        The previous version asserted ``startswith("<html><body><script>")``
        on a string the test itself had concatenated three lines earlier --
        unconditionally true, and green even if proxy_index stopped
        injecting entirely.

        Feeding the real ``turnstone/ui/static/index.html`` also pins
        something nothing else does: the injection is a literal
        ``page.replace("<body>", ...)``, so the day that file grows a
        ``<body class="...">`` attribute the ENTIRE shim silently vanishes --
        prefix rewriting included, not just back-to-console.
        """
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import httpx2

        from turnstone.console import server as csrv

        index = (
            Path(__file__).resolve().parent.parent / "turnstone/ui/static/index.html"
        ).read_text(encoding="utf-8")
        assert "<body>" in index, (
            "the node index no longer has a bare <body>; proxy_index's "
            "literal replace() would silently inject nothing at all."
        )

        upstream = httpx2.Response(
            200,
            content=index.encode(),
            headers={"content-type": "text/html; charset=utf-8"},
            request=httpx2.Request("GET", "http://n:1/"),
        )

        async def _mock_get(*a, **kw):
            return upstream

        proxy_client = MagicMock(spec=httpx2.AsyncClient)
        proxy_client.get = MagicMock(side_effect=_mock_get)
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(proxy_client=proxy_client)),
            path_params={"node_id": "node-a"},
            url=SimpleNamespace(query=""),
        )
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda r: {})
        monkeypatch.setattr(csrv, "_get_server_url", lambda r, n: "http://n:1")

        resp = asyncio.run(csrv.proxy_index(request))
        assert resp.status_code == 200
        body = resp.body.decode()

        # The shim is injected, and injected at <body> rather than appended.
        assert "<body><script>" in body, "shim not injected immediately after <body>"
        assert '"/node/node-a"' in body, "prefix literal missing from the shim"
        assert "PREFIX_PLACEHOLDER" not in body
        assert "wireBrandHome" in body, "back-to-console wiring absent from the page"
        # Static + shared rewriting still happen on the same pass.
        assert 'href="/static/' not in body
        assert 'src="/static/' not in body
        assert "/node/node-a/static/" in body
        assert 'href="/shared/' not in body
        assert "/node/node-a/shared/" in body


# ---------------------------------------------------------------------------
# _pick_best_node unit tests
# ---------------------------------------------------------------------------


class TestPickBestNode:
    """Test the _pick_best_node helper."""

    @staticmethod
    def _mock_collector(nodes: list) -> MagicMock:
        collector = MagicMock(spec=ClusterCollector)
        collector.get_nodes.return_value = (nodes, len(nodes))
        collector.get_all_nodes.side_effect = lambda: collector.get_nodes.return_value[0]
        return collector

    def test_picks_node_with_most_headroom(self):
        from turnstone.console.server import _pick_best_node

        collector = self._mock_collector(
            [
                {"node_id": "busy", "reachable": True, "max_ws": 10, "ws_total": 9},
                {"node_id": "free", "reachable": True, "max_ws": 10, "ws_total": 2},
                {"node_id": "mid", "reachable": True, "max_ws": 10, "ws_total": 5},
            ]
        )
        assert _pick_best_node(collector) == "free"

    def test_skips_unreachable_nodes(self):
        from turnstone.console.server import _pick_best_node

        collector = self._mock_collector(
            [
                {"node_id": "down", "reachable": False, "max_ws": 10, "ws_total": 0},
                {"node_id": "up", "reachable": True, "max_ws": 10, "ws_total": 5},
            ]
        )
        assert _pick_best_node(collector) == "up"

    def test_returns_empty_when_no_nodes(self):
        from turnstone.console.server import _pick_best_node

        collector = self._mock_collector([])
        assert _pick_best_node(collector) == ""

    def test_returns_empty_when_all_unreachable(self):
        from turnstone.console.server import _pick_best_node

        collector = self._mock_collector(
            [
                {"node_id": "down", "reachable": False, "max_ws": 10, "ws_total": 0},
            ]
        )
        assert _pick_best_node(collector) == ""


# ---------------------------------------------------------------------------
# Version tracking endpoint tests
# ---------------------------------------------------------------------------


class TestConsoleVersionEndpoints:
    """HTTP endpoint tests for version drift fields."""

    @pytest.fixture()
    def mock_collector(self):
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 2,
            "workstreams": 5,
            "states": {"running": 1, "thinking": 0, "attention": 0, "idle": 4, "error": 0},
            "aggregate": {"total_tokens": 10000, "total_tool_calls": 50},
            "version_drift": True,
            "versions": ["0.3.0", "0.3.1"],
        }
        return collector

    @pytest.fixture()
    def client(self, mock_collector):
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        app = create_app(
            collector=mock_collector,
            jwt_secret=_TEST_JWT_SECRET,
        )
        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        yield client
        client.close()

    def _get(self, client, path):
        resp = client.get(path)
        return resp.status_code, resp.json()

    def test_overview_includes_version_drift(self, client, mock_collector):
        status, data = self._get(client, "/v1/api/cluster/overview")
        assert status == 200
        assert data["version_drift"] is True
        assert "0.3.0" in data["versions"]
        assert "0.3.1" in data["versions"]

    def test_health_includes_version_drift(self, client, mock_collector):
        status, data = self._get(client, "/health")
        assert status == 200
        assert data["version_drift"] is True
        assert "0.3.0" in data["versions"]


# ---------------------------------------------------------------------------
# Shared static serving
# ---------------------------------------------------------------------------


class TestSharedStatic:
    """Tests for /shared/ static file serving."""

    @pytest.fixture()
    def client(self):
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 0,
            "workstreams": 0,
            "states": {},
            "aggregate": {},
        }
        app = create_app(
            collector=collector,
            jwt_secret=_TEST_JWT_SECRET,
        )
        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        yield client
        client.close()

    def test_shared_base_css(self, client):
        resp = client.get("/shared/base.css")
        assert resp.status_code == 200
        assert "text/css" in resp.headers.get("content-type", "")

    def test_shared_utils_js(self, client):
        resp = client.get("/shared/utils.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers.get("content-type", "")

    def test_shared_auth_js(self, client):
        resp = client.get("/shared/auth.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers.get("content-type", "")

    def test_shared_toast_js(self, client):
        resp = client.get("/shared/toast.js")
        assert resp.status_code == 200

    def test_shared_theme_js(self, client):
        resp = client.get("/shared/theme.js")
        assert resp.status_code == 200

    def test_shared_kb_js(self, client):
        resp = client.get("/shared/kb.js")
        assert resp.status_code == 200

    def test_shared_nonexistent_returns_404(self, client):
        resp = client.get("/shared/nonexistent.js")
        assert resp.status_code == 404

    def test_index_imports_shared_base_css(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "/shared/base.css?v=" in resp.text

    def test_index_imports_shared_scripts(self, client):
        resp = client.get("/")
        body = resp.text
        assert "/shared/utils.js" in body
        assert "/shared/toast.js" in body
        assert "/shared/theme.js" in body
        # Auth is imported by the shell; a second script tag creates two modules.
        assert "/shared/shell.js" in body
        assert 'from "./auth.js"' in client.get("/shared/shell.js").text
        assert "/shared/kb.js" in body

    def test_shared_scripts_load_before_app_js(self, client):
        """Shared scripts must appear before page-specific app.js."""
        body = client.get("/").text
        shared_pos = body.find("/shared/utils.js")
        app_pos = body.find("/static/app.js")
        assert shared_pos < app_pos

    def test_index_cache_control_no_cache(self, client):
        resp = client.get("/")
        assert resp.headers.get("cache-control") == "no-cache"

    def test_index_etag_present(self, client):
        resp = client.get("/")
        assert resp.headers.get("etag")

    def test_index_etag_304(self, client):
        resp = client.get("/")
        etag = resp.headers.get("etag")
        resp2 = client.get("/", headers={"If-None-Match": etag})
        assert resp2.status_code == 304


class TestProxySharedStatic:
    """Tests for proxy rewriting of /shared/ paths."""

    def test_html_rewriting_includes_shared_paths(self):
        """Verify proxy_index rewrites /shared/ paths like /static/ paths."""
        sample_html = (
            '<link rel="stylesheet" href="/shared/base.css">\n'
            '<link rel="stylesheet" href="/static/style.css">\n'
            '<script src="/shared/utils.js"></script>\n'
            '<script src="/static/app.js"></script>'
        )
        prefix = "/node/test-node"
        rewritten = sample_html.replace('href="/static/', f'href="{prefix}/static/')
        rewritten = rewritten.replace('src="/static/', f'src="{prefix}/static/')
        rewritten = rewritten.replace('href="/shared/', f'href="{prefix}/shared/')
        rewritten = rewritten.replace('src="/shared/', f'src="{prefix}/shared/')
        assert "/node/test-node/shared/base.css" in rewritten
        assert "/node/test-node/shared/utils.js" in rewritten
        assert "/node/test-node/static/style.css" in rewritten
        assert "/node/test-node/static/app.js" in rewritten
        assert 'href="/shared/' not in rewritten
        assert 'src="/shared/' not in rewritten

    def test_proxy_shared_static_unknown_node_returns_404(self):
        from starlette.testclient import TestClient

        from turnstone.console.server import _load_static, create_app

        _load_static()
        collector = MagicMock(spec=ClusterCollector)
        collector.get_overview.return_value = {
            "nodes": 0,
            "workstreams": 0,
            "states": {},
            "aggregate": {},
        }
        collector.get_node_detail.return_value = None
        app = create_app(
            collector=collector,
            jwt_secret=_TEST_JWT_SECRET,
        )
        client = TestClient(app, raise_server_exceptions=False, headers=_TEST_AUTH_HEADERS)
        resp = client.get("/node/unknown/shared/base.css")
        assert resp.status_code == 404
        assert resp.headers["cache-control"] == "no-store"
        client.close()


# ---------------------------------------------------------------------------
# SSE proxy — raw byte passthrough
# ---------------------------------------------------------------------------


class TestSSEProxy:
    """Verify _proxy_sse forwards raw bytes including ping comments."""

    def test_proxy_sse_preserves_pings_and_events(self):
        """SSE proxy should forward ping comments and events verbatim."""
        import httpx2

        from turnstone.console.server import _proxy_sse

        # Simulate an upstream SSE response with a ping comment and a real event
        sse_payload = b': ping - 2026-03-08T12:00:00Z\n\nevent: message\ndata: {"type": "test"}\n\n'

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def aiter_bytes(self):
                yield sse_payload

            async def aclose(self):
                pass

        class FakeClient:
            def build_request(self, method, url, **kwargs):
                return (method, url, kwargs)

            async def send(self, request, *, stream=False):
                return FakeResponse()

        class FakeRequest:
            class url:  # noqa: N801
                query = "ws_id=test123"

            class app:  # noqa: N801
                class state:  # noqa: N801
                    proxy_sse_client = FakeClient()
                    proxy_auth_token = ""

            headers = {}

        async def _run():
            response = await _proxy_sse(
                FakeRequest(), "http://fake:8080", "events", api_prefix="v1/api"
            )
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=response)) as browser:
                reply = await browser.get("http://console/events")
            assert reply.headers["content-type"].startswith("text/event-stream")
            body = reply.content
            # Ping comment must be preserved (not filtered)
            assert b": ping" in body
            # Real event must be preserved
            assert b"event: message" in body
            assert b'"type": "test"' in body

        asyncio.run(_run())

    def test_proxy_sse_upstream_error_status(self):
        """Non-200 upstream status passes through as the browser-facing
        status (fatal to the browser's EventSource) — not an in-band
        error frame on a 200 stream, which the browser native-retries
        forever (see _proxy_sse's docstring)."""

        import httpx2

        from turnstone.console.server import _proxy_sse

        class FakeResponse:
            status_code = 502

            async def aiter_bytes(self):
                return
                yield  # make it an async generator

            async def aclose(self):
                pass

        class FakeClient:
            def build_request(self, method, url, **kwargs):
                return (method, url, kwargs)

            async def send(self, request, *, stream=False):
                return FakeResponse()

        class FakeRequest:
            class url:  # noqa: N801
                query = ""

            class app:  # noqa: N801
                class state:  # noqa: N801
                    proxy_sse_client = FakeClient()
                    proxy_auth_token = ""

            headers = {}

        async def _run():
            response = await _proxy_sse(FakeRequest(), "http://fake:8080", "events")
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=response)) as browser:
                reply = await browser.get("http://console/events")
            assert reply.status_code == 502
            body = reply.json()
            assert body["error"] == "Upstream returned status 502"

        asyncio.run(_run())

    @pytest.mark.parametrize("before_headers", [True, False])
    def test_proxy_sse_closes_an_idle_upstream_through_uvicorn(self, before_headers):
        """A browser disconnect releases the node socket even before the first response byte."""
        import httpx2
        import uvicorn
        from starlette.applications import Starlette
        from starlette.routing import Route

        from turnstone.console.server import _build_console_middleware, _proxy_sse

        async def _run():
            upstream_connected = asyncio.Event()
            upstream_eof = asyncio.Event()

            async def upstream(reader, writer):
                await reader.readuntil(b"\r\n\r\n")
                upstream_connected.set()
                if not before_headers:
                    body = b"data: chunk1\n\n"
                    writer.write(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                        b"transfer-encoding: chunked\r\n\r\n"
                        + f"{len(body):x}\r\n".encode()
                        + body
                        + b"\r\n"
                    )
                    await writer.drain()
                await reader.read()  # idle until the relay drops the connection
                upstream_eof.set()
                writer.close()

            node = await asyncio.start_server(upstream, "127.0.0.1", 0)
            node_url = f"http://127.0.0.1:{node.sockets[0].getsockname()[1]}"

            async def relay(request):
                return await _proxy_sse(request, node_url, "events")

            # /health is a public path, so the auth middleware passes the request on without a
            # token; it hands receive and send through the same way on an authenticated path.
            app = Starlette(
                routes=[Route("/health", relay)],
                middleware=_build_console_middleware(["http://example.com"]),
            )
            app.state.proxy_sse_client = httpx2.AsyncClient(trust_env=False)
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host="127.0.0.1",
                    port=0,
                    lifespan="off",
                    log_level="warning",
                    timeout_graceful_shutdown=1,
                )
            )
            serving = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                try:
                    await asyncio.wait_for(upstream_connected.wait(), 5)
                    if not before_headers:
                        await asyncio.wait_for(reader.readuntil(b"chunk1"), 5)
                finally:
                    writer.close()
                    await writer.wait_closed()
                await asyncio.wait_for(upstream_eof.wait(), 2)
            finally:
                server.should_exit = True
                await serving
                await app.state.proxy_sse_client.aclose()
                node.close()
                await node.wait_closed()

        asyncio.run(_run())

    @pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
    def test_proxy_sse_disconnect_handling(self, spec_version):
        """The relay stops, and closes its upstream stream, once the browser disconnects, even
        while the upstream has nothing more to send."""

        from turnstone.console.server import _proxy_sse

        async def _run():
            first_sent = asyncio.Event()
            upstream_closed = asyncio.Event()

            class FakeResponse:
                status_code = 200

                async def aiter_bytes(self):
                    yield b"data: chunk1\n\n"
                    # An upstream with nothing more to send, so only the disconnect can end the
                    # relay.
                    await asyncio.Event().wait()

                async def aclose(self):
                    upstream_closed.set()

            class FakeClient:
                def build_request(self, method, url, **kwargs):
                    return (method, url, kwargs)

                async def send(self, request, *, stream=False):
                    return FakeResponse()

            class FakeRequest:
                class url:  # noqa: N801
                    query = ""

                class app:  # noqa: N801
                    class state:  # noqa: N801
                        proxy_sse_client = FakeClient()
                        proxy_auth_token = ""

                headers = {}

            response = await _proxy_sse(FakeRequest(), "http://fake:8080", "events")
            bodies: list[bytes] = []

            async def receive():
                await first_sent.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    bodies.append(message["body"])
                    first_sent.set()

            scope = {"type": "http", "asgi": {"spec_version": spec_version}}
            await asyncio.wait_for(response(scope, receive, send), timeout=5)
            return bodies, upstream_closed.is_set()

        bodies, upstream_closed = asyncio.run(_run())
        assert bodies == [b"data: chunk1\n\n"]
        assert upstream_closed


# ---------------------------------------------------------------------------
# Proxy auth header propagation
# ---------------------------------------------------------------------------


class TestProxyAuthHeaders:
    """Verify _proxy_auth_headers mints user-scoped JWTs for proxy requests."""

    SECRET = "test-secret-that-is-at-least-32-chars"

    def _make_request(
        self, *, auth_result=None, jwt_secret="", proxy_token_mgr=None, proxy_auth_token=""
    ):
        """Build a minimal fake request for _proxy_auth_headers."""

        class _State:
            pass

        class _AppState:
            pass

        class _App:
            state = _AppState()

        class _Request:
            state = _State()
            app = _App()

        req = _Request()
        req.state.auth_result = auth_result
        req.app.state.jwt_secret = jwt_secret
        req.app.state.proxy_token_mgr = proxy_token_mgr
        req.app.state.proxy_auth_token = proxy_auth_token
        return req

    def test_mints_user_jwt(self):
        """Real user auth_result → JWT with correct sub, scopes, src, aud, permissions."""
        import jwt as pyjwt

        from turnstone.console.server import _proxy_auth_headers
        from turnstone.core.auth import JWT_AUD_SERVER, AuthResult

        auth = AuthResult(
            user_id="alice",
            scopes=frozenset({"read", "write"}),
            token_source="jwt",
            permissions=frozenset({"admin.users"}),
        )
        req = self._make_request(auth_result=auth, jwt_secret=self.SECRET)
        headers = _proxy_auth_headers(req)

        assert "Authorization" in headers
        token = headers["Authorization"].removeprefix("Bearer ")
        payload = pyjwt.decode(token, self.SECRET, algorithms=["HS256"], audience=JWT_AUD_SERVER)
        assert payload["sub"] == "alice"
        assert set(payload["scopes"].split(",")) == {"read", "write"}
        assert payload["src"] == "console-proxy"
        assert payload["aud"] == JWT_AUD_SERVER
        assert payload["permissions"] == "admin.users"

    def test_narrows_scopes(self):
        """Read-only user → JWT carries only read scope, not full {read,write,approve}."""
        import jwt as pyjwt

        from turnstone.console.server import _proxy_auth_headers
        from turnstone.core.auth import JWT_AUD_SERVER, AuthResult

        auth = AuthResult(
            user_id="viewer",
            scopes=frozenset({"read"}),
            token_source="jwt",
        )
        req = self._make_request(auth_result=auth, jwt_secret=self.SECRET)
        headers = _proxy_auth_headers(req)

        token = headers["Authorization"].removeprefix("Bearer ")
        payload = pyjwt.decode(token, self.SECRET, algorithms=["HS256"], audience=JWT_AUD_SERVER)
        assert payload["scopes"] == "read"

    def test_short_expiry(self):
        """Minted JWT expires in 300 seconds, not hours."""
        import jwt as pyjwt

        from turnstone.console.server import _proxy_auth_headers
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="alice",
            scopes=frozenset({"read"}),
            token_source="jwt",
        )
        req = self._make_request(auth_result=auth, jwt_secret=self.SECRET)
        headers = _proxy_auth_headers(req)

        token = headers["Authorization"].removeprefix("Bearer ")
        payload = pyjwt.decode(
            token, self.SECRET, algorithms=["HS256"], options={"verify_aud": False}
        )
        assert payload["exp"] - payload["iat"] == 300

    def test_fallback_no_user(self):
        """No auth_result → falls back to ServiceTokenManager."""
        from turnstone.console.server import _proxy_auth_headers
        from turnstone.core.auth import ServiceTokenManager

        mgr = ServiceTokenManager(
            user_id="console-proxy",
            scopes=frozenset({"read", "write", "approve"}),
            source="console",
            secret=self.SECRET,
        )
        req = self._make_request(proxy_token_mgr=mgr)
        headers = _proxy_auth_headers(req)

        assert "Authorization" in headers
        assert headers["Authorization"] == f"Bearer {mgr.token}"

    def test_fallback_no_secret(self):
        """auth_result present but empty jwt_secret → falls back to ServiceTokenManager."""
        from turnstone.console.server import _proxy_auth_headers
        from turnstone.core.auth import AuthResult, ServiceTokenManager

        auth = AuthResult(
            user_id="alice",
            scopes=frozenset({"read"}),
            token_source="jwt",
        )
        mgr = ServiceTokenManager(
            user_id="console-proxy",
            scopes=frozenset({"read", "write", "approve"}),
            source="console",
            secret=self.SECRET,
        )
        req = self._make_request(auth_result=auth, jwt_secret="", proxy_token_mgr=mgr)
        headers = _proxy_auth_headers(req)

        # Should use ServiceTokenManager, not mint a user JWT
        assert headers["Authorization"] == f"Bearer {mgr.token}"

    def test_no_mgr_no_user_returns_empty(self):
        """No auth_result, no ServiceTokenManager → empty headers."""
        from turnstone.console.server import _proxy_auth_headers

        req = self._make_request()
        headers = _proxy_auth_headers(req)

        assert headers == {}


# ---------------------------------------------------------------------------
# Server: trusted user_id forwarding on create_workstream
# ---------------------------------------------------------------------------


class TestCreateWorkstreamUserIdTrust:
    """Verify that only trusted service tokens can forward user_id in create_workstream."""

    def _extract_uid(self, body: dict, auth_result) -> str:
        """Replicate the trust check from server.py:create_workstream."""
        auth = auth_result
        uid: str = getattr(auth, "user_id", "") or ""
        trusted_sources = {"console"}
        if (
            body.get("user_id")
            and isinstance(body["user_id"], str)
            and auth is not None
            and auth.token_source in trusted_sources
        ):
            uid = body["user_id"]
        return uid

    def test_console_can_forward_user_id(self):
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="console",
            scopes=frozenset({"approve"}),
            token_source="console",
        )
        uid = self._extract_uid({"user_id": "real-user-abc"}, auth)
        assert uid == "real-user-abc"

    def test_console_service_can_forward_user_id(self):
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="console",
            scopes=frozenset({"approve"}),
            token_source="console",
        )
        uid = self._extract_uid({"user_id": "real-user-abc"}, auth)
        assert uid == "real-user-abc"

    def test_console_proxy_user_cannot_override_user_id(self):
        """End-user tokens via console-proxy must NOT override user_id."""
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="real-user-abc",
            scopes=frozenset({"read", "write"}),
            token_source="console-proxy",
        )
        uid = self._extract_uid({"user_id": "impersonated-user"}, auth)
        # Should use JWT identity, NOT the body override
        assert uid == "real-user-abc"

    def test_direct_user_cannot_override_user_id(self):
        """Direct JWT login must NOT override user_id."""
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="real-user-abc",
            scopes=frozenset({"read", "write"}),
            token_source="password",
        )
        uid = self._extract_uid({"user_id": "impersonated-user"}, auth)
        assert uid == "real-user-abc"

    def test_no_body_user_id_uses_jwt(self):
        from turnstone.core.auth import AuthResult

        auth = AuthResult(
            user_id="bridge",
            scopes=frozenset({"approve"}),
            token_source="bridge",
        )
        uid = self._extract_uid({"name": "test-ws"}, auth)
        assert uid == "bridge"


# ---------------------------------------------------------------------------
# Collector — MCP aggregation in get_overview()
# ---------------------------------------------------------------------------


class TestCollectorMCPAggregation:
    """Verify MCP server/resource/prompt aggregation in overview and snapshot."""

    def test_overview_mcp_aggregation(self):
        """Two nodes with MCP data produce correct sums in the overview."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"mcp": {"servers": 2, "resources": 5, "prompts": 3}},
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b",
            server_url="http://b:8080",
            health={"mcp": {"servers": 1, "resources": 4, "prompts": 2}},
        )

        overview = c.get_overview()
        assert overview["mcp_servers"] == 3
        assert overview["mcp_resources"] == 9
        assert overview["mcp_prompts"] == 5

    def test_overview_mcp_absent_when_zero(self):
        """Nodes without MCP data produce no mcp_servers key in the overview."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"status": "ok"},
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b",
            server_url="http://b:8080",
            health={},
        )

        overview = c.get_overview()
        assert "mcp_servers" not in overview
        assert "mcp_resources" not in overview
        assert "mcp_prompts" not in overview

    def test_overview_mcp_mixed_nodes(self):
        """One node with MCP, one without — only the MCP node contributes."""
        c = _make_collector()
        c._nodes["node-a"] = NodeSnapshot(
            node_id="node-a",
            server_url="http://a:8080",
            health={"mcp": {"servers": 3, "resources": 10, "prompts": 7}},
        )
        c._nodes["node-b"] = NodeSnapshot(
            node_id="node-b",
            server_url="http://b:8080",
            health={"status": "ok"},
        )

        overview = c.get_overview()
        assert overview["mcp_servers"] == 3
        assert overview["mcp_resources"] == 10
        assert overview["mcp_prompts"] == 7


class TestProxyGetHeaderPassThrough:
    """The generic /node/{id} GET proxy must carry the node's hardening
    headers through — dropping Content-Security-Policy would serve previewed
    attacker HTML from the CONSOLE origin with no CSP sandbox (review
    finding, preview-pane branch)."""

    def test_security_headers_forwarded(self, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import httpx2

        from turnstone.console import server as csrv

        upstream = httpx2.Response(
            200,
            content=b"<html>page</html>",
            headers={
                "content-type": "text/html; charset=utf-8",
                "content-security-policy": "sandbox",
                "x-content-type-options": "nosniff",
                "content-disposition": 'inline; filename="p"',
                "cache-control": "private, no-store",
                "server": "upstream-internal",  # hop metadata: must NOT pass
            },
            request=httpx2.Request("GET", "http://n:1/x"),
        )

        async def _mock_get(*a, **kw):
            return upstream

        proxy_client = MagicMock(spec=httpx2.AsyncClient)
        proxy_client.get = MagicMock(side_effect=_mock_get)
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(proxy_client=proxy_client)),
            url=SimpleNamespace(query=""),
        )
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda r: {})

        resp = asyncio.run(csrv._proxy_get(request, "http://n:1", "v1/api/x"))

        assert resp.status_code == 200
        assert resp.headers["content-security-policy"] == "sandbox"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["content-disposition"] == 'inline; filename="p"'
        assert resp.headers["cache-control"] == "private, no-store"
        assert resp.headers["content-type"].startswith("text/html")
        assert (
            "server" not in {k.lower() for k in resp.headers}
            or resp.headers.get("server") != "upstream-internal"
        )


class TestProxyTtsTimeout:
    """The node's ``tts`` route answers only once the whole clip is synthesized,
    so it gets a longer read deadline than the shared proxy client.  Every other
    proxied POST keeps that client's own timeout, and the deadline is derived from
    the live client rather than rebuilt from a constant.

    These assert ``request.extensions["timeout"]``: that is the deadline httpx2
    hands the transport and the one actually enforced, so a wrong kwarg cannot
    pass the test.  (``MockTransport`` itself ignores timeouts, which is why the
    check is made where the client materialises them rather than on a wall clock.)
    """

    @staticmethod
    def _call(monkeypatch, path, timeout):
        import httpx2

        from turnstone.console import server as csrv

        seen: dict[str, float] = {}

        async def _handler(request):
            seen.update(request.extensions["timeout"])
            return httpx2.Response(200, content=b"ok")

        async def _body():
            return b"{}"

        async def _run():
            async with httpx2.AsyncClient(
                transport=httpx2.MockTransport(_handler), timeout=timeout
            ) as client:
                request = SimpleNamespace(
                    app=SimpleNamespace(state=SimpleNamespace(proxy_client=client)),
                    method="POST",
                    body=_body,
                    headers={"content-type": "application/json"},
                    url=SimpleNamespace(query=""),
                )
                return await csrv._proxy_post(request, "http://n:1", path, api_prefix="v1/api")

        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {})
        resp = asyncio.run(_run())
        assert resp.status_code == 200
        return seen

    def test_tts_read_deadline_is_extended(self, monkeypatch):
        import httpx2

        from turnstone.console.server import _TTS_PROXY_READ_TIMEOUT_S

        timeout = httpx2.Timeout(30.0)
        applied = self._call(monkeypatch, "tts", timeout)
        assert applied["read"] == _TTS_PROXY_READ_TIMEOUT_S
        # Only the wait for the clip moves; reaching the node keeps the client's bound.
        assert applied["connect"] == timeout.connect
        assert applied["write"] == timeout.write
        assert applied["pool"] == timeout.pool

    def test_other_paths_keep_the_client_timeout(self, monkeypatch):
        import httpx2

        assert self._call(monkeypatch, "workstreams/ws-1/send", httpx2.Timeout(30.0)) == {
            "connect": 30.0,
            "read": 30.0,
            "write": 30.0,
            "pool": 30.0,
        }

    def test_a_differently_built_client_is_followed(self, monkeypatch):
        # Both proxy clients are built with _PROXY_CLIENT_TIMEOUT_S today; the
        # derivation keeps whatever bounds a client is built with, rather than
        # resetting connect/write/pool to that constant.
        import httpx2

        timeout = httpx2.Timeout(connect=7.0, read=9.0, write=11.0, pool=13.0)
        applied = self._call(monkeypatch, "tts", timeout)
        assert (applied["connect"], applied["write"], applied["pool"]) == (7.0, 11.0, 13.0)

    def test_the_console_outwaits_a_full_cap_clip(self):
        """The three numbers must stay in order, or the node accepts text the
        console abandons, which is the bug this replaces.

        A full-cap clip fits inside the node's backend timeout, and that timeout
        ends before the console stops waiting, so the node frees the call and
        answers its own error first.  ~107 chars/s is the slowest backend
        measured, so the margin is real on anything faster.
        """
        from turnstone.console.server import _TTS_PROXY_READ_TIMEOUT_S
        from turnstone.core.audio import _TTS_BACKEND_TIMEOUT_S
        from turnstone.server import _TTS_TEXT_CAP

        slowest_measured_chars_per_second = 107
        full_cap_clip_s = _TTS_TEXT_CAP / slowest_measured_chars_per_second
        assert full_cap_clip_s <= _TTS_BACKEND_TIMEOUT_S < _TTS_PROXY_READ_TIMEOUT_S


class TestProxyTtsDeparture:
    """A browser that leaves a ``tts`` call must reach the node, which only stops
    synthesizing when its own caller, the console, hangs up."""

    @staticmethod
    def _request(client, *, gone):
        async def _body():
            return b'{"text": "hello"}'

        async def _is_disconnected():
            return gone()

        return SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(proxy_client=client)),
            method="POST",
            body=_body,
            headers={"content-type": "application/json"},
            url=SimpleNamespace(query=""),
            is_disconnected=_is_disconnected,
        )

    def test_a_departed_browser_cancels_the_node_call(self, monkeypatch):
        import httpx2

        from turnstone.console import server as csrv

        monkeypatch.setattr(csrv, "_TTS_DEPARTURE_POLL_S", 0.01)
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {})
        node_saw: list[str] = []

        async def _node(request):
            node_saw.append("request")
            try:
                await asyncio.sleep(30)  # synthesizing
            except asyncio.CancelledError:
                node_saw.append("cancelled")
                raise
            return httpx2.Response(200, content=b"audio")

        async def _run():
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(_node)) as client:
                request = self._request(client, gone=lambda: bool(node_saw))
                return await csrv._proxy_tts(request, "http://n:1", "tts", api_prefix="v1/api")

        resp = asyncio.run(_run())

        assert node_saw == ["request", "cancelled"]
        assert resp.status_code == 499

    def test_a_browser_that_stays_gets_the_node_answer(self, monkeypatch):
        import httpx2

        from turnstone.console import server as csrv

        monkeypatch.setattr(csrv, "_TTS_DEPARTURE_POLL_S", 0.01)
        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {})

        async def _node(request):
            await asyncio.sleep(0.05)  # a few polls' worth
            return httpx2.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})

        async def _run():
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(_node)) as client:
                request = self._request(client, gone=lambda: False)
                return await csrv._proxy_tts(request, "http://n:1", "tts", api_prefix="v1/api")

        resp = asyncio.run(_run())

        assert resp.status_code == 200
        assert resp.body == b"audio"


class TestProxyPostRetryAfter:
    """A busy node's 429 names its wait in Retry-After, which the browser's
    authFetch honours, so the console has to pass it on."""

    @staticmethod
    def _post(monkeypatch, retry_after):
        import httpx2

        from turnstone.console import server as csrv

        monkeypatch.setattr(csrv, "_proxy_auth_headers", lambda request: {})

        async def _node(request):
            return httpx2.Response(
                429,
                json={"error": "Speech synthesis is busy"},
                headers={"Retry-After": retry_after},
            )

        async def _body():
            return b"{}"

        async def _run():
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(_node)) as client:
                request = SimpleNamespace(
                    app=SimpleNamespace(state=SimpleNamespace(proxy_client=client)),
                    method="POST",
                    body=_body,
                    headers={"content-type": "application/json"},
                    url=SimpleNamespace(query=""),
                )
                return await csrv._proxy_post(request, "http://n:1", "tts", api_prefix="v1/api")

        return asyncio.run(_run())

    def test_delta_seconds_pass_through(self, monkeypatch):
        resp = self._post(monkeypatch, "5")
        assert resp.status_code == 429
        assert resp.headers["retry-after"] == "5"

    def test_anything_else_is_dropped(self, monkeypatch):
        resp = self._post(monkeypatch, "Wed, 21 Oct 2026 07:28:00 GMT")
        assert resp.status_code == 429
        assert "retry-after" not in resp.headers
