"""Cluster state collector — aggregates data from all turnstone nodes.

Discovers nodes via the service registry (StorageBackend) and subscribes
to each node's ``/v1/api/events/global`` SSE stream for real-time state
updates.  A single asyncio event loop on one dedicated thread multiplexes
all SSE connections, scaling to 1000+ nodes.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx2

from turnstone.console.log_preview import bounded_stream_preview
from turnstone.core.sse_limits import MAX_SSE_EVENT_SIZE
from turnstone.core.workstream import (
    WorkstreamKind,
    WorkstreamState,
    normalize_conversation_persistence_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from turnstone.console.metrics import ConsoleMetrics
    from turnstone.console.notify_dispatcher import NotifyDispatcher
    from turnstone.console.router import ConsoleRouter
    from turnstone.core.auth import ServiceTokenManager
    from turnstone.core.storage._notify import Notify
    from turnstone.core.storage._protocol import StorageBackend

log = logging.getLogger("turnstone.console.collector")

# Every workstream state, for the per-state counts: the enum is the one list.
_STATE_KEYS: tuple[str, ...] = tuple(state.value for state in WorkstreamState)

# ``sort=state`` rank for the cluster workstream list.  The console table
# sorts with its own copy (``stateOrder`` in console/static/app.js); a test
# keeps the two in agreement.
_STATE_SORT_RANK: dict[str, int] = {
    "running": 0,
    "thinking": 1,
    "attention": 2,
    "evaluation": 2,
    "error": 3,
    "idle": 4,
}


class MalformedSnapshotError(ValueError):
    """A node's ``node_snapshot`` the collector refuses to store (#1667).

    Raised before anything is stored, so the node's SSE loop handles it as a failed connection:
    the node reads as unreachable, with this class's name as the reason, and the loop reconnects
    with backoff.
    """


@dataclass
class NodeSnapshot:
    """In-memory snapshot of a single node's state."""

    node_id: str = ""
    server_url: str = ""
    started: float = 0.0
    last_seen: float = 0.0  # monotonic time of last successful data
    max_ws: int = 10  # max workstreams (capacity)
    workstreams: dict[str, dict[str, Any]] = field(default_factory=dict)
    health: dict[str, Any] = field(default_factory=dict)
    aggregate: dict[str, Any] = field(default_factory=dict)
    reachable: bool = True
    # Last unreachable-reason string (e.g. ``"HTTP 403"``,
    # ``"ConnectError"``, ``"node_id mismatch"``).  Surfaced through
    # ``get_snapshot`` / ``get_nodes`` / ``get_node_detail`` so ops
    # dashboards + the console node-list can show WHY a node is down
    # without operators having to tail the collector log.  Cleared
    # when the node reconnects successfully.
    reachable_reason: str = ""


# The states that end a turn.  Each empties the list of the sub-agents at work.
_TURN_OVER = frozenset({"idle", "error"})


def _sub_agents_event(ws_id: str, node_id: str, row: dict[str, Any]) -> dict[str, Any]:
    """``ws_sub_agents``: the whole list of the sub-agents at work below ``ws_id``.

    It has the start of each one's task, so it carries the row's project and owner, as
    ``ws_unloaded`` does, and each browser's tenancy filter judges it by them.
    """
    return {
        "type": "ws_sub_agents",
        "ws_id": ws_id,
        "node_id": node_id,
        "running_sub_agents": row.get("running_sub_agents") or [],
        "project_id": row.get("project_id", "") or "",
        "user_id": row.get("user_id", "") or "",
    }


def _unloaded_event(ws_id: str, node_id: str, row: dict[str, Any]) -> dict[str, Any]:
    """``ws_unloaded``: ``node_id`` no longer lists ``ws_id``; other nodes' rows stay.

    Carries the row's project and owner, as ``ws_created`` does, so each
    browser's tenancy filter can judge it.
    """
    return {
        "type": "ws_unloaded",
        "ws_id": ws_id,
        "node_id": node_id,
        "project_id": row.get("project_id", "") or "",
        "user_id": row.get("user_id", "") or "",
    }


class ClusterCollector:
    """Aggregates cluster state from the service registry and per-node SSE streams.

    Two daemon threads:
    1. Node discovery — queries the service registry every ``discovery_interval`` seconds
    2. SSE manager — single asyncio event loop multiplexing SSE connections to all nodes
    """

    def __init__(
        self,
        storage: StorageBackend,
        discovery_interval: float = 60.0,
        http_timeout: float = 30.0,
        token_manager: ServiceTokenManager | None = None,
        tls_verify: Any = True,
        router: ConsoleRouter | None = None,
        console_metrics: ConsoleMetrics | None = None,
        notify_dispatcher: NotifyDispatcher | None = None,
    ):
        self._storage = storage
        self._discovery_interval = discovery_interval
        self._http_timeout = http_timeout
        self._token_manager = token_manager
        self._router = router
        self._console_metrics = console_metrics
        self._tls_verify = tls_verify
        self._notify_dispatcher = notify_dispatcher
        self._notify_unsubscribe: Callable[[], None] | None = None

        self._lock = threading.Lock()
        self._nodes: dict[str, NodeSnapshot] = {}
        self._running = False
        self._threads: list[threading.Thread] = []
        # Wakes the discovery loop out of its inter-scan sleep so ``stop()``
        # can join it promptly instead of blocking up to ``discovery_interval``
        # (a long interval would otherwise leave the thread sleeping past
        # join's timeout — a leaked background thread).
        self._discovery_wake = threading.Event()

        # SSE fan-out to browser clients
        self._listeners: list[queue.Queue[dict[str, Any]]] = []
        self._listeners_lock = threading.Lock()

        # SSE manager state (managed by the asyncio event loop thread)
        self._sse_loop: asyncio.AbstractEventLoop | None = None
        self._sse_tasks: dict[str, asyncio.Task[None]] = {}
        self._sse_stop_events: dict[str, asyncio.Event] = {}
        self._sse_async_client: httpx2.AsyncClient | None = None

    def upgrade_tls(self, tls_verify: Any = True) -> None:
        """Update TLS settings for future SSE connections."""
        self._tls_verify = tls_verify
        # If the async client is running, replace it on the event loop.
        if self._sse_loop is not None and self._sse_loop.is_running():
            asyncio.run_coroutine_threadsafe(self._replace_async_client(), self._sse_loop)

    async def _replace_async_client(self) -> None:
        """Replace the async httpx2 client (called on the SSE event loop).

        Closing the old client terminates its underlying connections, which
        causes active ``_node_sse_task`` coroutines to raise and reconnect
        using the new client with updated TLS settings.
        """
        old = self._sse_async_client
        self._sse_async_client = httpx2.AsyncClient(
            timeout=httpx2.Timeout(connect=10, read=None, write=5, pool=None),
            limits=httpx2.Limits(max_connections=2000, max_keepalive_connections=1500),
            verify=self._tls_verify,
        )
        if old is not None:
            await old.aclose()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Start background threads."""
        self._running = True
        # Clear the shutdown wake so a restarted collector (stop() set it) sleeps
        # the full interval again instead of busy-spinning the discovery loop.
        self._discovery_wake.clear()
        # Subscribe to the ``services`` channel for reactive node discovery.
        # NOTIFY-driven wake-ups bring new-node visibility from up-to-60 s
        # (next discovery tick) down to ~500 ms on Postgres; the 60 s
        # discovery loop still runs as the backstop for crash-shaped node
        # loss (NOTIFY only fires on actual writes, not on crash exits).
        if self._notify_dispatcher is not None:
            self._notify_unsubscribe = self._notify_dispatcher.subscribe(
                "services", self._on_services_notify
            )
        for target, name in [
            (self._discovery_loop, "console-discovery"),
            (self._sse_manager_thread, "console-sse"),
        ]:
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        log.info("ClusterCollector started")

    def stop(self) -> None:
        """Stop all threads and clean up resources.

        Sets ``_running = False`` which causes the SSE manager coroutine to
        exit naturally (its ``while self._running`` loop terminates), running
        its ``finally`` cleanup (cancel tasks, close AsyncClient).
        """
        self._running = False
        self._discovery_wake.set()  # wake the discovery loop out of its sleep
        if self._notify_unsubscribe is not None:
            with contextlib.suppress(Exception):
                self._notify_unsubscribe()
            self._notify_unsubscribe = None
        # Request cancellation of all SSE tasks so they don't block the
        # manager's cleanup. The manager coroutine exits when _running is
        # False and handles remaining task cancellation in its finally block.
        if self._sse_loop is not None and self._sse_loop.is_running():
            for node_id in list(self._sse_tasks):
                asyncio.run_coroutine_threadsafe(self._stop_node(node_id), self._sse_loop)
        # Wait for background threads to finish their shutdown.
        for t in self._threads:
            t.join(timeout=5)
        log.info("ClusterCollector stopped")

    def _on_services_notify(self, notify: Notify) -> None:
        """Run a discovery tick when the ``services`` channel fires.

        The dispatcher delivers both real Postgres notifications and
        synthetic ``reconcile`` wake-ups after a reconnect — both shape
        the same way: re-read ``services`` and diff against in-memory
        state.  Re-uses :meth:`_discover_nodes` so the timer-driven
        backstop and the NOTIFY-driven fast-path share one code path.
        """
        from turnstone.core.storage._registry import StorageUnavailableError

        if not self._running:
            return
        try:
            self._discover_nodes()
        except StorageUnavailableError:
            pass  # already logged by storage layer
        except Exception:
            log.exception("Node discovery error (notify-driven)")

    def _fanout(self, event: dict[str, Any]) -> None:
        """Copy an event to all registered SSE listener queues."""
        with self._listeners_lock:
            for q in self._listeners:
                with contextlib.suppress(queue.Full):
                    q.put_nowait(event)

    # -- auth helpers --------------------------------------------------------

    def _auth_headers(self) -> dict[str, str]:
        """Build auth headers for the current SSE connection."""
        if self._token_manager is not None:
            return {"Authorization": f"Bearer {self._token_manager.token}"}
        return {}

    # -- SSE manager ---------------------------------------------------------

    def _sse_manager_thread(self) -> None:
        """Run asyncio event loop that manages all node SSE connections."""
        self._sse_loop = asyncio.new_event_loop()
        try:
            self._sse_loop.run_until_complete(self._sse_manager())
        finally:
            self._sse_loop.close()
            self._sse_loop = None

    async def _sse_manager(self) -> None:
        """Top-level coroutine — runs until collector stops."""
        self._sse_async_client = httpx2.AsyncClient(
            timeout=httpx2.Timeout(connect=10, read=None, write=5, pool=None),
            limits=httpx2.Limits(max_connections=2000, max_keepalive_connections=1500),
            verify=self._tls_verify,
        )
        try:
            while self._running:
                await asyncio.sleep(1)
        finally:
            # Cancel all remaining tasks
            for task in self._sse_tasks.values():
                task.cancel()
            for task in self._sse_tasks.values():
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self._sse_tasks.clear()
            self._sse_stop_events.clear()
            await self._sse_async_client.aclose()
            self._sse_async_client = None

    async def _start_node(self, node_id: str) -> None:
        """Start an SSE task for a node (called on the SSE event loop)."""
        if node_id in self._sse_tasks:
            return  # already running
        stop = asyncio.Event()
        self._sse_stop_events[node_id] = stop
        self._sse_tasks[node_id] = asyncio.create_task(
            self._node_sse_task(node_id, stop),
            name=f"sse-{node_id}",
        )

    async def _stop_node(self, node_id: str) -> None:
        """Stop an SSE task for a node (called on the SSE event loop)."""
        stop = self._sse_stop_events.pop(node_id, None)
        if stop:
            stop.set()
        task = self._sse_tasks.pop(node_id, None)
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _node_sse_task(self, node_id: str, stop_event: asyncio.Event) -> None:
        """Persistent SSE connection to a single server node.

        DELIBERATELY cursorless (#881 audit ruling): every (re)connect is
        fresh — no ``Last-Event-ID``, so the node answers with a full
        ``node_snapshot`` and the collector rebuilds wholesale.  That is
        this consumer's recovery model (idempotent state-of-world, not
        append-only history), it side-steps cursor staleness across node
        restarts entirely, and it means the epoch staleness check and
        the ``replay_truncated`` envelope can never fire here — the
        epoch-tagged ids themselves are on the wire, just never read.
        If a cursor is ever adopted, present the SSE ``id:`` VERBATIM
        (opaque ``"{boot_epoch}-{counter}"`` — never parse it) and handle
        ``replay_truncated`` explicitly; today an unknown event type
        no-ops in ``_apply_delta`` by design.
        """
        backoff = 1.0
        while not stop_event.is_set() and self._running:
            url = self._get_node_url(node_id)
            if not url or self._sse_async_client is None:
                break
            base = url.rstrip("/")
            try:
                async with self._sse_async_client.sse(
                    f"{base}/v1/api/events/global",
                    params={"expected_node_id": node_id},
                    headers=self._auth_headers(),
                    max_event_size=MAX_SSE_EVENT_SIZE,
                ) as source:
                    status = source.response.status_code
                    if status == 409:
                        log.warning("Node identity mismatch for %s at %s", node_id, url)
                        self._mark_unreachable(node_id, reason="node_id mismatch")
                        break  # stop reconnecting — wrong node at this URL
                    # 4xx from upstream is ALWAYS an operator-actionable
                    # configuration problem (missing service scope,
                    # expired JWT secret mismatch, tenant misconfig) —
                    # surface at warning so it shows up in ops logs
                    # instead of silently burning SSE reconnect budget
                    # at debug.  403 in particular was the long-standing
                    # "console dashboard is empty" footgun when the
                    # collector token lacked ``service`` scope.
                    if 400 <= status < 500:
                        # A bounded read with control characters replaced: an oversized
                        # error page isn't buffered, and a node can't forge log lines.
                        body_preview = await bounded_stream_preview(source.response)
                        log.warning(
                            "SSE %d from node %s at %s — %s",
                            status,
                            node_id,
                            url,
                            body_preview,
                        )
                        self._mark_unreachable(node_id, reason=f"HTTP {status}")
                        await asyncio.sleep(min(backoff, 30) + random.random())
                        backoff = min(backoff * 2, 30)
                        continue
                    source.response.raise_for_status()
                    async for sse in source:
                        if stop_event.is_set():
                            break
                        if not sse.data:
                            continue  # ping/comment frame
                        try:
                            data = json.loads(sse.data)
                        except (ValueError, RecursionError):
                            log.debug("Invalid SSE JSON from node %s", node_id)
                            continue
                        etype = data.get("type", "")
                        if etype == "node_snapshot":
                            # Client-side identity check (defense in depth)
                            if data.get("node_id") != node_id:
                                log.warning(
                                    "Snapshot node_id mismatch: expected %s, got %.200r",
                                    node_id,
                                    data.get("node_id"),
                                )
                                self._mark_unreachable(node_id, reason="node_id mismatch")
                                break
                            self._apply_snapshot(node_id, data)
                            backoff = 1.0
                        else:
                            self._apply_delta(node_id, data)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Network / timeout / TLS errors, and ``httpx2.SSEError`` for a reply that is not an
                # event stream or an event over ``MAX_SSE_EVENT_SIZE``. The FIRST failure
                # (reachable→unreachable) is operator-actionable — a persistent TLS verify failure,
                # refused connection, or DNS miss would otherwise be invisible — so surface it at
                # WARNING. Subsequent retry failures drop to DEBUG to avoid flooding the log on
                # every backoff cycle while the node stays down.
                first_failure = self._mark_unreachable(node_id, reason=type(exc).__name__)
                (log.warning if first_failure else log.debug)(
                    "SSE connection to node %s at %s failed: %r",
                    node_id,
                    url,
                    exc,
                    exc_info=first_failure,
                )
                await asyncio.sleep(min(backoff, 30) + random.random())
                backoff = min(backoff * 2, 30)
            else:
                # The stream ended without an error: the node closed it, or a check above stopped
                # reading. Pause as after a failure, so a node or proxy that ends every stream at
                # once reconnects, and sends open pages a node_updated, at most once per pause.
                if not stop_event.is_set():
                    await asyncio.sleep(min(backoff, 30) + random.random())
                    backoff = min(backoff * 2, 30)

    def _get_node_url(self, node_id: str) -> str:
        """Get the server URL for a node (thread-safe)."""
        with self._lock:
            node = self._nodes.get(node_id)
            return node.server_url if node else ""

    def _node_record_locked(self, node: NodeSnapshot) -> dict[str, Any]:
        """A node's cluster-snapshot entry without its workstream list. Caller holds ``_lock``.

        ``node_updated`` events carry the same record, so a browser that applies one holds the
        node's snapshot entry as of that moment, workstreams aside (#1667).
        """
        return {
            "node_id": node.node_id,
            "server_url": node.server_url,
            "max_ws": node.max_ws,
            "reachable": node.reachable,
            "reachable_reason": node.reachable_reason,
            "version": node.health.get("version", ""),
            "health": dict(node.health),
            "aggregate": dict(node.aggregate),
        }

    def _node_updated_locked(
        self, node: NodeSnapshot, before: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The ``node_updated`` event for *node* when its record differs from *before*, the
        record taken ahead of the change, else ``None``. Caller holds ``_lock`` and fans the
        event out after releasing it, as with every other collector event.

        *before* holds shallow copies of ``health`` and ``aggregate``, as do the events and
        snapshots read after the lock is released: a writer replaces a value in them and never
        changes a nested value in place, or the change goes unseen here and races those readers.
        """
        record = self._node_record_locked(node)
        if record == before:
            return None
        return {"type": "node_updated", **record}

    def _mark_unreachable(self, node_id: str, reason: str = "") -> bool:
        """Mark a node as unreachable (thread-safe).

        ``reason`` is a short human-readable diagnostic (e.g.
        ``"HTTP 403"``, ``"ConnectError"``, ``"SSLCertVerificationError"``)
        surfaced via the snapshot + node endpoints so operators can see WHY a
        node is down.  Returns ``True`` when this is a reachable→unreachable
        transition (the first failure), so callers can log it prominently and
        stay quiet on subsequent retries.

        Listeners get the node's record (``node_updated``) when this changed it: on that
        transition, or when the reason changes.
        """
        with self._lock:
            node = self._nodes.get(node_id)
            if not node:
                return False
            before = self._node_record_locked(node)
            was_reachable = node.reachable
            node.reachable = False
            if reason:
                node.reachable_reason = reason
            updated = self._node_updated_locked(node, before)
        if updated is not None:
            self._fanout(updated)
        return was_reachable

    # -- node discovery ------------------------------------------------------

    def _discovery_loop(self) -> None:
        """Periodically scan the service registry for active nodes."""
        from turnstone.core.storage._registry import StorageUnavailableError

        while self._running:
            try:
                self._discover_nodes()
            except StorageUnavailableError:
                pass  # already logged by storage layer
            except Exception:
                log.exception("Node discovery error")
            # Interruptible inter-scan sleep — ``stop()`` sets the event to
            # wake us immediately instead of blocking out the full interval.
            self._discovery_wake.wait(self._discovery_interval)

    def _discover_nodes(self) -> None:
        """Query the service registry and update the node map."""
        raw_services = self._storage.list_services("server", max_age_seconds=120)
        active_ids = set()
        pending_events: list[dict[str, Any]] = []
        new_nodes: list[str] = []
        lost_nodes: list[str] = []

        with self._lock:
            for svc in raw_services:
                nid = svc.get("service_id", "")
                if not nid:
                    continue
                active_ids.add(nid)
                # Parse optional metadata JSON for max_ws, started
                meta: dict[str, Any] = {}
                raw_meta = svc.get("metadata", "")
                if raw_meta:
                    with contextlib.suppress(ValueError, TypeError, RecursionError):
                        meta = json.loads(raw_meta)
                url = svc.get("url", "")
                if nid not in self._nodes:
                    self._nodes[nid] = NodeSnapshot(
                        node_id=nid,
                        server_url=url,
                        started=meta.get("started", 0.0),
                        max_ws=meta.get("max_ws", 10),
                    )
                    pending_events.append({"type": "node_joined", "node_id": nid})
                    new_nodes.append(nid)
                    log.info("Discovered node: %s", nid)
                else:
                    self._nodes[nid].server_url = url or self._nodes[nid].server_url
                    self._nodes[nid].max_ws = meta.get("max_ws", self._nodes[nid].max_ws)

            # Remove nodes whose heartbeats expired — the ``console``
            # pseudo-node is permanent (hosts coordinator workstreams,
            # not a real service-registered node) so it's exempt from
            # eviction.  Without this guard, every discovery tick
            # deleted the pseudo-node + fanned out a spurious
            # node_lost, breaking the home-view coordinator list (#9).
            lost = [
                nid
                for nid in self._nodes
                if nid not in active_ids and nid != self.CONSOLE_PSEUDO_NODE_ID
            ]
            for nid in lost:
                del self._nodes[nid]
                pending_events.append({"type": "node_lost", "node_id": nid})
                lost_nodes.append(nid)
                log.info("Lost node: %s", nid)
        for event in pending_events:
            self._fanout(event)

        # Manage SSE tasks for new/lost nodes
        if self._sse_loop is not None and self._sse_loop.is_running():
            for nid in new_nodes:
                asyncio.run_coroutine_threadsafe(self._start_node(nid), self._sse_loop)
            for nid in lost_nodes:
                asyncio.run_coroutine_threadsafe(self._stop_node(nid), self._sse_loop)

        # Drive the router's cache from the collector's discovery
        # thread so the async route() handlers stay pure-in-memory.
        # The unconditional refresh also picks up admin-written
        # workstream_overrides between membership events.
        if self._router is not None:
            try:
                self._router.refresh_cache()
            except Exception:
                log.debug("Router refresh failed", exc_info=True)
            if self._console_metrics is not None:
                self._console_metrics.set_router_info(
                    self._router.node_count(),
                    self._router.version,
                )

    # -- SSE event handlers --------------------------------------------------

    def _claim_for_node_locked(self, ws_id: str, node_id: str) -> list[dict[str, Any]]:
        """Drop ``ws_id`` from every other node: ``node_id`` just loaded it.

        One process at a time owns a workstream (#988), and a node that lost it
        to another announces ``ws_unloaded``, not a close, perhaps after this
        (or never, when partitioned). Only a ``ws_created`` delta claims: a node
        sends it right after it loads a workstream, while a snapshot can come
        from a holder that has not yet noticed its loss. Returns a
        ``ws_unloaded`` event per node it dropped the row from, so browsers drop
        it there too. Caller holds ``_lock``.
        """
        unloaded: list[dict[str, Any]] = []
        for other_id, other in self._nodes.items():
            row = other.workstreams.pop(ws_id, None) if other_id != node_id else None
            if row is not None:
                unloaded.append(_unloaded_event(ws_id, other_id, row))
        return unloaded

    def _listed_elsewhere_locked(self, ws_id: str, node_id: str) -> bool:
        """Whether a node other than ``node_id`` lists ``ws_id``. Caller holds ``_lock``."""
        return any(
            ws_id in other.workstreams
            for other_id, other in self._nodes.items()
            if other_id != node_id
        )

    def _reconcile_node(
        self, node_id: str, node: NodeSnapshot, new_ws_list: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Diff new workstream data against the current snapshot.

        Returns a list of pending events. Caller must hold ``_lock``.
        Updates ``node.workstreams`` in place.
        """
        pending: list[dict[str, Any]] = []
        old_ids = {k for k in node.workstreams if k}
        new_ws: dict[str, dict[str, Any]] = {}
        for ws in new_ws_list:
            ws_id = ws.get("id", "")
            if not ws_id:
                continue
            ws["node"] = node_id
            ws["server_url"] = node.server_url
            ws["persistence_state"] = normalize_conversation_persistence_state(
                ws.get("persistence_state")
            )
            new_ws[ws_id] = ws
        new_ids = set(new_ws.keys())
        # Additions
        for ws_id in sorted(new_ids - old_ids):
            ws = new_ws[ws_id]
            pending.append(
                {
                    "type": "ws_created",
                    "ws_id": ws_id,
                    "name": ws.get("title", "") or ws.get("name", ""),
                    "title": ws.get("title", ""),
                    "node_id": node_id,
                    "kind": WorkstreamKind.from_raw(ws.get("kind")),
                    "parent_ws_id": ws.get("parent_ws_id"),
                    "project_id": ws.get("project_id", "") or "",
                    "persona": ws.get("persona", "") or "",
                    "persistence_state": ws["persistence_state"],
                    # Mirror the SSE-relay path: the tenancy filter's
                    # ws-creator shortcut reads this.
                    "user_id": ws.get("user_id", "") or "",
                }
            )
        # Removals. One another node lists moved there: it did not close, and
        # only this node's row goes.
        for ws_id in sorted(old_ids - new_ids):
            if self._listed_elsewhere_locked(ws_id, node_id):
                pending.append(_unloaded_event(ws_id, node_id, node.workstreams[ws_id]))
            else:
                pending.append({"type": "ws_closed", "ws_id": ws_id})
        # State and name changes on existing workstreams
        for ws_id in sorted(new_ids & old_ids):
            old_ws = node.workstreams.get(ws_id, {})
            new_w = new_ws[ws_id]
            old_state = old_ws.get("state", "")
            new_state = new_w.get("state", "")
            old_persistence = normalize_conversation_persistence_state(
                old_ws.get("persistence_state")
            )
            new_persistence = new_w["persistence_state"]
            if old_state != new_state or old_persistence != new_persistence:
                pending.append(
                    {
                        "type": "cluster_state",
                        "ws_id": ws_id,
                        "state": new_state,
                        "node_id": node_id,
                        "tokens": new_w.get("tokens", 0),
                        "content": new_w.get("content", ""),
                        "kind": WorkstreamKind.from_raw(new_w.get("kind")),
                        "parent_ws_id": new_w.get("parent_ws_id"),
                        "activity_state": new_w.get("activity_state", ""),
                        "persistence_state": new_persistence,
                    }
                )
            old_name = old_ws.get("title", "") or old_ws.get("name", "")
            new_name = new_w.get("title", "") or new_w.get("name", "")
            if old_name != new_name and new_name:
                pending.append({"type": "ws_rename", "ws_id": ws_id, "name": new_name})
        # Sub-agents at work, where a page's list isn't the node's after the events above: it has
        # none for a new row, nor after a state that ends a turn.
        emptied = {
            event["ws_id"]
            for event in pending
            if event["type"] == "cluster_state" and event["state"] in _TURN_OVER
        }
        for ws_id in sorted(new_ids):
            known = node.workstreams.get(ws_id, {}) if ws_id not in emptied else {}
            if (known.get("running_sub_agents") or []) != (
                new_ws[ws_id].get("running_sub_agents") or []
            ):
                pending.append(_sub_agents_event(ws_id, node_id, new_ws[ws_id]))
        node.workstreams = new_ws
        return pending

    def _apply_snapshot(self, node_id: str, data: dict[str, Any]) -> None:
        """Apply a ``node_snapshot`` SSE event to the in-memory state.

        Raises :class:`MalformedSnapshotError`, storing nothing, when its ``health`` or
        ``aggregate`` is not an object: every reader of a node's record takes both as dicts.
        """
        health = data.get("health", {})
        aggregate = data.get("aggregate", {})
        if not isinstance(health, dict) or not isinstance(aggregate, dict):
            raise MalformedSnapshotError(
                f"node_snapshot from {node_id!r}: health and aggregate must be objects"
            )
        pending_events: list[dict[str, Any]] = []
        with self._lock:
            node = self._nodes.get(node_id)
            if not node:
                return
            before = self._node_record_locked(node)
            # Before any write: it raises on a malformed workstream list and assigns
            # node.workstreams only once it has succeeded, so a refused snapshot stores nothing.
            pending_events = self._reconcile_node(node_id, node, data.get("workstreams", []))
            node.last_seen = time.monotonic()
            node.reachable = True
            # Clear the diagnostic on successful reconnect so the
            # snapshot doesn't keep reporting a stale cause.
            node.reachable_reason = ""
            node.health = health
            node.aggregate = aggregate
            # After the workstream events: the record describes the node with the whole
            # snapshot applied.
            updated = self._node_updated_locked(node, before)
            if updated is not None:
                pending_events.append(updated)
        for event in pending_events:
            self._fanout(event)

    def _apply_delta(self, node_id: str, data: dict[str, Any]) -> None:
        """Apply a single delta SSE event to the in-memory state."""
        etype = data.get("type", "")
        if not etype:
            return
        pending_events: list[dict[str, Any]] = []
        with self._lock:
            node = self._nodes.get(node_id)
            if not node:
                return
            node.last_seen = time.monotonic()

            if etype == "ws_state":
                # Server emits ws_state; translate to cluster_state for browser.
                # Only fan out if the workstream is known — a ws_state arriving
                # before ws_created (race) is silently absorbed on reconnect.
                ws_id = data.get("ws_id", "")
                ws = node.workstreams.get(ws_id)
                if ws:
                    ws["state"] = data.get("state", ws.get("state", ""))
                    if ws["state"] in _TURN_OVER:
                        # Repairs a lost ``ws_sub_agents``.  Pages do the same.
                        ws["running_sub_agents"] = []
                    ws["tokens"] = data.get("tokens", ws.get("tokens", 0))
                    ws["context_ratio"] = data.get("context_ratio", ws.get("context_ratio", 0))
                    ws["activity"] = data.get("activity", ws.get("activity", ""))
                    ws["activity_state"] = data.get("activity_state", ws.get("activity_state", ""))
                    if "persistence_state" in data:
                        ws["persistence_state"] = normalize_conversation_persistence_state(
                            data["persistence_state"]
                        )
                    # kind/parent_ws_id: defensive update from ws_state event.
                    # These rarely change but the event carries them so the
                    # collector's entry stays authoritative even if a delta
                    # lands before the originating ws_created (e.g. on reconnect).
                    if "kind" in data:
                        ws["kind"] = data["kind"]
                    if "parent_ws_id" in data:
                        ws["parent_ws_id"] = data["parent_ws_id"]
                    pending_events.append(
                        {
                            "type": "cluster_state",
                            "ws_id": ws_id,
                            "state": data.get("state", ""),
                            "node_id": node_id,
                            "tokens": data.get("tokens", 0),
                            "content": data.get("content", ""),
                            "kind": WorkstreamKind.from_raw(ws.get("kind")),
                            "parent_ws_id": ws.get("parent_ws_id"),
                            "activity_state": ws.get("activity_state", ""),
                            "persistence_state": normalize_conversation_persistence_state(
                                ws.get("persistence_state")
                            ),
                        }
                    )

            elif etype == "ws_activity":
                ws_id = data.get("ws_id", "")
                ws = node.workstreams.get(ws_id)
                if ws:
                    ws["activity"] = data.get("activity", "")
                    ws["activity_state"] = data.get("activity_state", "")
                # Activity events are not forwarded to cluster SSE — only state changes

            elif etype == "ws_created":
                ws_id = data.get("ws_id", "")
                ws_kind = WorkstreamKind.from_raw(data.get("kind"))
                ws_parent = data.get("parent_ws_id")
                # user_id travels on the event so console-side fan-out
                # can enforce tenant isolation — a coordinator must
                # never receive child_ws_* events for workstreams it
                # doesn't own.  Empty string when the emitter didn't
                # populate it (older nodes).
                ws_user = data.get("user_id", "") or ""
                ws_project = data.get("project_id", "") or ""
                ws_persona = data.get("persona", "") or ""
                if ws_id:
                    pending_events.extend(self._claim_for_node_locked(ws_id, node_id))
                if ws_id and ws_id not in node.workstreams:
                    node.workstreams[ws_id] = {
                        "id": ws_id,
                        "name": data.get("name", ""),
                        "state": "idle",
                        "node": node_id,
                        "server_url": node.server_url,
                        "model": data.get("model", ""),
                        "model_alias": data.get("model_alias", ""),
                        "tokens": 0,
                        "context_ratio": 0.0,
                        "activity": "",
                        "activity_state": "",
                        "tool_calls": 0,
                        "title": "",
                        "kind": ws_kind,
                        "parent_ws_id": ws_parent,
                        "user_id": ws_user,
                        "project_id": ws_project,
                        "persona": ws_persona,
                        "persistence_state": normalize_conversation_persistence_state(
                            data.get("persistence_state")
                        ),
                    }
                pending_events.append(
                    {
                        "type": "ws_created",
                        "ws_id": ws_id,
                        "name": data.get("title", "") or data.get("name", ""),
                        "title": data.get("title", ""),
                        "node_id": node_id,
                        "kind": ws_kind,
                        "parent_ws_id": ws_parent,
                        "user_id": ws_user,
                        "project_id": ws_project,
                        "persona": ws_persona,
                    }
                )

            elif etype == "ws_closed":
                ws_id = data.get("ws_id", "")
                node.workstreams.pop(ws_id, None)
                closed = {"type": "ws_closed", "ws_id": ws_id}
                if data.get("reason") == "deleted":
                    closed["reason"] = "deleted"
                pending_events.append(closed)

            elif etype == "ws_unloaded":
                # This node let go of the workstream (another process took it
                # over, or its lease lapsed): browsers drop it from this node only.
                ws_id = data.get("ws_id", "")
                row = node.workstreams.pop(ws_id, None)
                if row is not None:
                    pending_events.append(_unloaded_event(ws_id, node_id, row))

            elif etype == "ws_rename":
                # Passed on only for a row that is here.
                ws_id = data.get("ws_id", "")
                name = data.get("name", "")
                ws = node.workstreams.get(ws_id)
                if ws:
                    if name:
                        # Both, as in the node's snapshot.
                        ws["name"] = ws["title"] = name
                    pending_events.append({"type": "ws_rename", "ws_id": ws_id, "name": name})

            elif etype == "ws_sub_agents":
                # Passed on only for a row that is here: each page's privacy filter judges it by the
                # row's project and owner.
                ws_id = data.get("ws_id", "")
                ws = node.workstreams.get(ws_id)
                if ws:
                    ws["running_sub_agents"] = data.get("running_sub_agents") or []
                    pending_events.append(_sub_agents_event(ws_id, node_id, ws))

            elif etype == "intent_verdict":
                # Pure pass-through for LLM judge verdicts. The node's
                # WebUI._broadcast_intent_verdict pushes onto the
                # global queue (Stage 3 Step 5); the cluster fan-out
                # forwards to subscribers (e.g. CoordinatorAdapter,
                # which dispatches to the parent's coord SSE as
                # ``child_ws_intent_verdict``).
                ws_id = data.get("ws_id", "")
                if ws_id:
                    pending_events.append(
                        {
                            "type": "intent_verdict",
                            "ws_id": ws_id,
                            "node_id": node_id,
                            "verdict": data.get("verdict") or {},
                        }
                    )

            elif etype == "approval_resolved":
                # Pure pass-through for approve/deny resolutions. Pairs
                # with ``intent_verdict`` above so the parent
                # coordinator's tree UI can clear the pending-approval
                # pill the moment the user decides, rather than waiting
                # for the subsequent state-change piggyback.
                # ``cycle_id`` / ``call_ids`` name WHICH cycle resolved —
                # a child running parallel task agents can have several
                # approval blocks live at once.
                ws_id = data.get("ws_id", "")
                if ws_id:
                    pending_events.append(
                        {
                            "type": "approval_resolved",
                            "ws_id": ws_id,
                            "node_id": node_id,
                            "approved": bool(data.get("approved", False)),
                            "feedback": data.get("feedback", "") or "",
                            "always": bool(data.get("always", False)),
                            "cycle_id": data.get("cycle_id", "") or "",
                            "call_ids": data.get("call_ids") or [],
                        }
                    )

            elif etype == "approve_request":
                # Push path for the initial approval items. Eliminates
                # the bulk-fetch race that otherwise leaves the coord
                # tree stuck on a loading placeholder when the bulk
                # fetch lands in the gap between the state transition
                # to ATTENTION and ``_pending_approval`` being set.
                ws_id = data.get("ws_id", "")
                if ws_id:
                    pending_events.append(
                        {
                            "type": "approve_request",
                            "ws_id": ws_id,
                            "node_id": node_id,
                            "detail": data.get("detail") or {},
                        }
                    )

            elif etype == "health_changed":
                # The node's own verdict (its default model's backend, and
                # whether that model is loaded), not the state of whichever
                # backend changed, which may not be the default's (#1359).
                before = self._node_record_locked(node)
                # Each value is replaced, never changed in place (see _node_updated_locked).
                for key in ("status", "backend", "default_model"):
                    if key in data:
                        node.health[key] = data[key]
                # Open pages show the new verdict (#1667); an event that changed nothing
                # sends nothing.
                updated = self._node_updated_locked(node, before)
                if updated is not None:
                    pending_events.append(updated)

            elif etype == "aggregate":
                node.aggregate = {
                    "total_tokens": data.get("total_tokens", 0),
                    "total_tool_calls": data.get("total_tool_calls", 0),
                    "active_count": data.get("active_count", 0),
                    "total_count": data.get("total_count", 0),
                }
                # Not forwarded (#1667): no page shows these numbers, and the ticks would
                # be most of the cluster stream.

        for event in pending_events:
            self._fanout(event)

    # -- query methods (thread-safe) -----------------------------------------

    def get_overview(self) -> dict[str, Any]:
        """Return cluster overview: state counts, totals, aggregate stats.

        Excludes the ``"console"`` pseudo-node — coordinators are not
        compute-node workstreams and counting them would inflate the
        cluster summary.  The rail's Workspaces tree + the saved-sessions
        list surface coordinators instead.
        """
        states = dict.fromkeys(_STATE_KEYS, 0)
        total_tokens = 0
        total_tool_calls = 0
        total_ws = 0
        mcp_servers = 0
        mcp_resources = 0
        mcp_prompts = 0
        versions: set[str] = set()
        with self._lock:
            for nid, node in self._nodes.items():
                if nid == self.CONSOLE_PSEUDO_NODE_ID:
                    continue
                for ws in node.workstreams.values():
                    state = ws.get("state", "idle")
                    states[state] = states.get(state, 0) + 1
                    total_ws += 1
                total_tokens += node.aggregate.get("total_tokens", 0)
                total_tool_calls += node.aggregate.get("total_tool_calls", 0)
                ver = node.health.get("version", "")
                if ver:
                    versions.add(ver)
                mcp = node.health.get("mcp", {})
                mcp_servers += mcp.get("servers", 0)
                mcp_resources += mcp.get("resources", 0)
                mcp_prompts += mcp.get("prompts", 0)
            node_count = sum(1 for nid in self._nodes if nid != self.CONSOLE_PSEUDO_NODE_ID)
        result: dict[str, Any] = {
            "nodes": node_count,
            "workstreams": total_ws,
            "states": states,
            "aggregate": {
                "total_tokens": total_tokens,
                "total_tool_calls": total_tool_calls,
            },
            "version_drift": len(versions) > 1,
            "versions": sorted(versions),
        }
        if mcp_servers:
            result["mcp_servers"] = mcp_servers
            result["mcp_resources"] = mcp_resources
            result["mcp_prompts"] = mcp_prompts
        return result

    def get_version_info(self) -> dict[str, Any]:
        """Return per-node version map and drift flag."""
        with self._lock:
            versions = {
                n.node_id: n.health.get("version", "")
                for n in self._nodes.values()
                if n.health.get("version")
            }
            unique = set(versions.values())
        return {
            "versions": versions,
            "unique_versions": sorted(unique),
            "drift": len(unique) > 1,
        }

    def get_nodes(
        self,
        sort_by: str = "activity",
        limit: int | None = 100,
        offset: int = 0,
        node_ids: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return sorted, paginated node list with per-node counts.

        Pass ``limit=None`` to return all nodes (no pagination).
        Pass ``node_ids`` to restrict results to the given set.
        """
        with self._lock:
            items = []
            for node in self._nodes.values():
                # Hide the ``"console"`` pseudo-node from compute-node
                # listings — it's a synthetic carrier for coordinator
                # workstreams, not a real node operators target.
                if node.node_id == self.CONSOLE_PSEUDO_NODE_ID:
                    continue
                if node_ids is not None and node.node_id not in node_ids:
                    continue
                ws_states = dict.fromkeys(_STATE_KEYS, 0)
                for ws in node.workstreams.values():
                    s = ws.get("state", "idle")
                    ws_states[s] = ws_states.get(s, 0) + 1
                # Use aggregate tokens if available, else sum from workstreams
                agg_tokens = node.aggregate.get("total_tokens", 0)
                if not agg_tokens:
                    agg_tokens = sum(ws.get("tokens", 0) for ws in node.workstreams.values())
                items.append(
                    {
                        "node_id": node.node_id,
                        "server_url": node.server_url,
                        "ws_total": len(node.workstreams),
                        **{f"ws_{state}": ws_states[state] for state in _STATE_KEYS},
                        "total_tokens": agg_tokens,
                        "ws_tokens": agg_tokens,
                        "max_ws": node.max_ws,
                        "started": node.started,
                        "last_seen": node.last_seen,
                        "reachable": node.reachable,
                        "reachable_reason": node.reachable_reason,
                        "health": dict(node.health),
                        "version": node.health.get("version", ""),
                    }
                )
            total = len(items)

        # Sort (secondary key: node_id for stable ordering)
        if sort_by == "activity":
            items.sort(
                key=lambda n: (
                    -(n["ws_running"] + n["ws_attention"] + n["ws_evaluation"]),
                    n["node_id"],
                )
            )
        elif sort_by == "tokens":
            items.sort(key=lambda n: (-n["total_tokens"], n["node_id"]))
        elif sort_by == "name":
            items.sort(key=lambda n: n["node_id"])

        if limit is None:
            return items[offset:], total
        return items[offset : offset + limit], total

    def get_all_nodes(self) -> list[dict[str, Any]]:
        """Return all nodes without pagination (for fan-out operations)."""
        nodes, _ = self.get_nodes(sort_by="activity", limit=None)
        return nodes

    def get_workstreams(
        self,
        state: str | None = None,
        node: str | None = None,
        search: str | None = None,
        sort_by: str = "state",
        page: int = 1,
        per_page: int = 50,
        extra_rows: list[dict[str, Any]] | None = None,
        row_filter: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return filtered, sorted, paginated workstreams + total count.

        ``extra_rows`` are merged into the unpaginated pool before
        filter / sort / paginate — used by callers that contribute
        console-local rows (e.g. coordinator workstreams) that aren't
        tracked on any node's SSE stream.

        ``row_filter`` (when provided) runs against the merged,
        UNPAGINATED pool so dropped rows never skew ``total`` or page
        boundaries — the private-project tenancy filter rides here.
        """
        with self._lock:
            all_ws = []
            for n in self._nodes.values():
                # Skip the ``"console"`` pseudo-node — coordinator rows
                # are contributed by the ``_coordinator_rows`` caller
                # (via ``extra_rows``) which applies tenancy filtering.
                # Without this skip, non-admin callers would see every
                # tenant's coordinators via ``/v1/api/cluster/workstreams``.
                if n.node_id == self.CONSOLE_PSEUDO_NODE_ID:
                    continue
                for ws in n.workstreams.values():
                    all_ws.append(dict(ws))
            if extra_rows:
                all_ws.extend(dict(r) for r in extra_rows)

        # Row-level tenancy filter first — before pagination math.
        if row_filter is not None:
            all_ws = [ws for ws in all_ws if row_filter(ws)]

        # Filter
        if state:
            all_ws = [ws for ws in all_ws if ws.get("state") == state]
        if node:
            all_ws = [ws for ws in all_ws if ws.get("node") == node]
        if search:
            q = search.lower()
            all_ws = [
                ws
                for ws in all_ws
                if q in ws.get("name", "").lower()
                or q in ws.get("title", "").lower()
                or q in ws.get("node", "").lower()
            ]

        # Sort
        if sort_by == "state":
            all_ws.sort(key=lambda ws: _STATE_SORT_RANK.get(ws.get("state", "idle"), 9))
        elif sort_by == "tokens":
            all_ws.sort(key=lambda ws: ws.get("tokens", 0), reverse=True)
        elif sort_by == "name":
            all_ws.sort(key=lambda ws: ws.get("name", ""))

        total = len(all_ws)
        start = (page - 1) * per_page
        page_ws = all_ws[start : start + per_page]
        return page_ws, total

    def get_node_detail(self, node_id: str) -> dict[str, Any] | None:
        """Return a single node's workstreams and health."""
        with self._lock:
            node = self._nodes.get(node_id)
            if not node:
                return None
            return {
                "node_id": node.node_id,
                "server_url": node.server_url,
                "health": dict(node.health),
                "workstreams": [dict(ws) for ws in node.workstreams.values()],
                "aggregate": dict(node.aggregate),
                "reachable": node.reachable,
                "reachable_reason": node.reachable_reason,
            }

    def get_snapshot(self) -> dict[str, Any]:
        """Build a complete cluster snapshot under a single lock.

        Returns everything the UI needs to render the full dashboard:
        all nodes with their workstreams plus pre-computed overview aggregates.
        """
        with self._lock:
            return self._build_snapshot_locked()

    def get_snapshot_and_register(self, q: queue.Queue[dict[str, Any]]) -> dict[str, Any]:
        """Build snapshot and register listener atomically.

        Acquiring both locks ensures no event can be published between
        the snapshot read and the listener registration — the client
        receives the snapshot followed by every subsequent event with
        no gap.
        """
        with self._lock:
            snap = self._build_snapshot_locked()
            with self._listeners_lock:
                self._listeners.append(q)
        return snap

    def _build_snapshot_locked(self) -> dict[str, Any]:
        """Build snapshot data — caller must hold ``_lock``."""
        nodes_out = []
        states = dict.fromkeys(_STATE_KEYS, 0)
        total_tokens = 0
        total_tool_calls = 0
        total_ws = 0
        mcp_servers = 0
        mcp_resources = 0
        mcp_prompts = 0
        versions: set[str] = set()

        for node in self._nodes.values():
            ws_list = []
            for ws in node.workstreams.values():
                ws_list.append(dict(ws))
                s = ws.get("state", "idle")
                states[s] = states.get(s, 0) + 1
                total_ws += 1

            total_tokens += node.aggregate.get("total_tokens", 0)
            total_tool_calls += node.aggregate.get("total_tool_calls", 0)
            ver = node.health.get("version", "")
            if ver:
                versions.add(ver)
            mcp = node.health.get("mcp", {})
            mcp_servers += mcp.get("servers", 0)
            mcp_resources += mcp.get("resources", 0)
            mcp_prompts += mcp.get("prompts", 0)

            nodes_out.append({**self._node_record_locked(node), "workstreams": ws_list})

        node_count = len(self._nodes)

        overview: dict[str, Any] = {
            "nodes": node_count,
            "workstreams": total_ws,
            "states": states,
            "aggregate": {
                "total_tokens": total_tokens,
                "total_tool_calls": total_tool_calls,
            },
            "version_drift": len(versions) > 1,
            "versions": sorted(versions),
        }
        if mcp_servers:
            overview["mcp_servers"] = mcp_servers
            overview["mcp_resources"] = mcp_resources
            overview["mcp_prompts"] = mcp_prompts

        return {
            "nodes": nodes_out,
            "overview": overview,
            "timestamp": time.time(),
        }

    # -- SSE listener management ---------------------------------------------

    def register_listener(self, q: queue.Queue[dict[str, Any]]) -> None:
        """Register a queue for SSE event fan-out."""
        with self._listeners_lock:
            self._listeners.append(q)

    def unregister_listener(self, q: queue.Queue[dict[str, Any]]) -> None:
        """Unregister a queue from SSE event fan-out."""
        with self._listeners_lock:
            if q in self._listeners:
                self._listeners.remove(q)

    # ------------------------------------------------------------------
    # Console pseudo-node — coordinator workstreams live here (#9)
    # ------------------------------------------------------------------
    #
    # Coordinators run on the console process, not on a cluster node,
    # so the SSE stream the collector manages for real nodes never
    # surfaces them.  To avoid a parallel polling channel the home view
    # had to drive itself, the coordinator manager drives a pseudo-node
    # here: register the node on startup, upsert workstream entries on
    # create / close / state-change, and fan out matching ws_created /
    # ws_closed / cluster_state events so the browser's existing
    # clusterState machinery picks them up live.

    CONSOLE_PSEUDO_NODE_ID = "console"

    def ensure_console_pseudo_node(self) -> None:
        """Install the ``"console"`` pseudo-node in the snapshot map.

        Idempotent — a second call is a no-op.  No SSE task is started
        for this node (it has no real server URL and no remote state to
        mirror); the coordinator manager feeds events directly via
        :meth:`emit_console_ws_created` / :meth:`emit_console_ws_closed`
        / :meth:`emit_console_ws_state`.
        """
        with self._lock:
            if self.CONSOLE_PSEUDO_NODE_ID in self._nodes:
                return
            self._nodes[self.CONSOLE_PSEUDO_NODE_ID] = NodeSnapshot(
                node_id=self.CONSOLE_PSEUDO_NODE_ID,
                server_url="",
                started=time.time(),
                last_seen=time.monotonic(),
                max_ws=0,
                reachable=True,
            )

    def emit_console_ws_created(
        self,
        ws_id: str,
        *,
        name: str,
        user_id: str,
        kind: str,
        state: str = "idle",
        parent_ws_id: str | None = None,
        project_id: str | None = None,
        persona: str | None = None,
    ) -> None:
        """Record a new coordinator row on the console pseudo-node + fan out.

        Best-effort: if the pseudo-node doesn't exist yet the call is
        dropped rather than raising.  Matches the shape
        :func:`_apply_delta` produces for real-node ``ws_created`` events
        so the browser's ``patchClusterState`` handler stays uniform.
        """
        self.ensure_console_pseudo_node()
        pending: list[dict[str, Any]] = []
        now = time.time()
        with self._lock:
            node = self._nodes.get(self.CONSOLE_PSEUDO_NODE_ID)
            if node is None:
                return
            if ws_id not in node.workstreams:
                node.workstreams[ws_id] = {
                    "id": ws_id,
                    "name": name,
                    "state": state,
                    "node": self.CONSOLE_PSEUDO_NODE_ID,
                    "server_url": "",
                    "tokens": 0,
                    "context_ratio": 0.0,
                    "activity": "",
                    "activity_state": "",
                    "tool_calls": 0,
                    "title": "",
                    "kind": kind,
                    "parent_ws_id": parent_ws_id,
                    "user_id": user_id or "",
                    # Tenancy-load-bearing: the per-connection SSE filter
                    # gates on this — a missing project_id fails open.
                    "project_id": project_id or "",
                    "persona": persona or "",
                    "persistence_state": "healthy",
                    "updated": now,
                }
            pending.append(
                {
                    "type": "ws_created",
                    "ws_id": ws_id,
                    "name": name,
                    "title": "",
                    "node_id": self.CONSOLE_PSEUDO_NODE_ID,
                    "kind": kind,
                    "parent_ws_id": parent_ws_id,
                    "user_id": user_id or "",
                    "project_id": project_id or "",
                    "persona": persona or "",
                    "persistence_state": "healthy",
                }
            )
        for event in pending:
            self._fanout(event)

    def emit_console_ws_closed(self, ws_id: str) -> None:
        """Drop the coordinator row from the console pseudo-node + fan out."""
        with self._lock:
            node = self._nodes.get(self.CONSOLE_PSEUDO_NODE_ID)
            if node is None:
                return
            node.workstreams.pop(ws_id, None)
        self._fanout({"type": "ws_closed", "ws_id": ws_id})

    def emit_console_ws_state(
        self,
        ws_id: str,
        state: str,
        *,
        tokens: int = 0,
        context_ratio: float = 0.0,
        activity: str = "",
        activity_state: str = "",
        content: str = "",
        persistence_state: str = "healthy",
    ) -> None:
        """Update the coordinator row's state on the console pseudo-node + fan out.

        The keyword args carry the rich-payload snapshot the cluster
        dashboard renders for both kinds (matches the interactive
        ``ws_state`` event shape the SSE relay produces in
        :meth:`_apply_delta`). Pre-rich-payload coord broadcast was
        state-only with ``tokens=0`` / ``content=""`` hardcoded —
        the dashboard's coord row showed the state column updating
        but no token count, no activity, no per-turn content. With
        the lift, all four populate (per the per-ws metric writes
        :class:`ConsoleCoordinatorUI` inherits from
        :class:`SessionUIBase`), so coord rows match interactive in
        the cluster overview.

        Defaults are kept so :class:`turnstone.console.coordinator_adapter.CoordinatorAdapter`
        is the only production caller wiring the rich kwargs; tests
        and any future call site can stay state-only without
        breaking.
        """
        with self._lock:
            node = self._nodes.get(self.CONSOLE_PSEUDO_NODE_ID)
            if node is None:
                return
            entry = node.workstreams.get(ws_id)
            if entry is None:
                return
            entry["state"] = state
            entry["tokens"] = tokens
            entry["context_ratio"] = context_ratio
            entry["activity"] = activity
            entry["activity_state"] = activity_state
            entry["persistence_state"] = normalize_conversation_persistence_state(persistence_state)
        self._fanout(
            {
                "type": "cluster_state",
                "ws_id": ws_id,
                "state": state,
                "node_id": self.CONSOLE_PSEUDO_NODE_ID,
                "tokens": tokens,
                "content": content,
                "kind": WorkstreamKind.COORDINATOR.value,
                "parent_ws_id": None,
                "activity_state": activity_state,
                "persistence_state": normalize_conversation_persistence_state(persistence_state),
            }
        )

    def update_console_ws_activity(
        self,
        ws_id: str,
        *,
        activity: str,
        activity_state: str,
    ) -> None:
        """Update a coord row's live activity transition (no fan-out).

        Mirrors :meth:`_apply_delta`'s ``ws_activity`` handler for
        real-node workstreams: writes the in-memory pseudo-node
        entry but does NOT fan out a separate event over the cluster
        SSE stream (interactive doesn't either — activity is
        snapshot data piggybacked on subsequent state-change
        broadcasts). The dashboard's per-ws polling reads the
        in-memory row, so live activity ticks land on the next
        snapshot fetch even without a dedicated SSE event.

        Named ``update_*`` rather than ``emit_*`` to flag the
        no-fan-out asymmetry vs. the rest of the
        ``emit_console_ws_*`` family (``_created`` / ``_closed`` /
        ``_state`` / ``_rename`` all call ``self._fanout`` — this
        one doesn't).

        Best-effort: drop silently if the pseudo-node or the row
        isn't present (e.g. activity tick arrives between row pop
        and listener re-registration during evict).
        """
        with self._lock:
            node = self._nodes.get(self.CONSOLE_PSEUDO_NODE_ID)
            if node is None:
                return
            entry = node.workstreams.get(ws_id)
            if entry is None:
                return
            entry["activity"] = activity
            entry["activity_state"] = activity_state

    def emit_console_ws_rename(self, ws_id: str, name: str) -> None:
        """Rename the coordinator row + fan out ``ws_rename``."""
        if not name:
            return
        with self._lock:
            node = self._nodes.get(self.CONSOLE_PSEUDO_NODE_ID)
            if node is None:
                return
            entry = node.workstreams.get(ws_id)
            if entry is None:
                return
            entry["name"] = name
        self._fanout({"type": "ws_rename", "ws_id": ws_id, "name": name})

    def emit_models_changed(self) -> None:
        """Fan out a ``models_changed`` notice to all SSE listeners.

        Browsers re-fetch :http:get:`/v1/api/models` on receipt so the
        coordinator-composer model dropdown + the admin Models tab
        reflect alias / underlying-model edits without a manual reload.
        Body is intentionally empty — listeners refetch authoritative
        state rather than diffing the event payload.
        """
        self._fanout({"type": "models_changed"})

    def emit_console_ws_intent_verdict(self, ws_id: str, verdict: dict[str, Any]) -> None:
        """Fan an LLM intent-judge verdict for a console-pseudo-node ws.

        Gives coord-spawned approval flows a first-class cluster-bus
        event so the parent's tree UI can render the risk pill +
        verdict result without polling.
        ``CoordinatorAdapter._dispatch_child_event`` re-emits these as
        ``child_ws_intent_verdict`` for the parent coordinator's SSE
        stream. The dispatch path filters by registry membership;
        downstream subscribers tolerate verdicts for ws_ids they don't
        own (silently drop), so we skip the membership pre-check that
        would otherwise add a lock acquisition per emit on a path
        that fires once per tool-call during heuristic+LLM judging.
        """
        self._fanout(
            {
                "type": "intent_verdict",
                "ws_id": ws_id,
                "node_id": self.CONSOLE_PSEUDO_NODE_ID,
                "verdict": verdict,
            }
        )

    def emit_console_ws_approval_resolved(
        self,
        ws_id: str,
        *,
        approved: bool,
        feedback: str = "",
        always: bool = False,
        cycle_id: str = "",
        call_ids: list[str] | None = None,
    ) -> None:
        """Fan an ``approval_resolved`` decision for a console-pseudo-node ws.

        Paired with :meth:`emit_console_ws_intent_verdict` so the
        coord tree UI clears the pending-approval pill in lockstep
        with the actual decision. Same lock-skip rationale as the
        intent-verdict emit above.
        """
        self._fanout(
            {
                "type": "approval_resolved",
                "ws_id": ws_id,
                "node_id": self.CONSOLE_PSEUDO_NODE_ID,
                "approved": approved,
                "feedback": feedback,
                "always": always,
                "cycle_id": cycle_id,
                "call_ids": call_ids or [],
            }
        )

    def emit_console_ws_approve_request(self, ws_id: str, detail: dict[str, Any]) -> None:
        """Fan an ``approve_request`` payload for a console-pseudo-node ws.

        Push path for the initial approval items so a coord parent's
        tree UI can render the inline approve/deny block immediately
        without a bulk-fetch round-trip. ``CoordinatorAdapter._dispatch_child_event``
        re-emits as ``child_ws_approve_request`` for the parent
        coordinator's SSE stream.
        """
        self._fanout(
            {
                "type": "approve_request",
                "ws_id": ws_id,
                "node_id": self.CONSOLE_PSEUDO_NODE_ID,
                "detail": detail,
            }
        )
