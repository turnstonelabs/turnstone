"""A console that follows the node of ``_sub_agent_node.py``, up to what a browser gets.

Everything that handles an event on its way is the real thing: the node's queue, its fan-out thread
and its stream, the console's collector, and the console's stream with its privacy filter.  Only
the two connections between them are left out.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from tests._coord_test_helpers import MockStorage
from tests._sub_agents import PATIENCE
from turnstone import server
from turnstone.console.collector import ClusterCollector, NodeSnapshot
from turnstone.console.server import cluster_events_sse

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests._sub_agent_node import Node

NODE_ID = "node-a"
# Goes through every stage behind the events so far, and no reader knows it.
_SO_FAR = {"type": "so_far"}


def _request(state: Any, user_id: str, *scopes: str) -> Any:
    async def is_disconnected() -> bool:  # noqa: RUF029 — async signature required
        return False

    return SimpleNamespace(
        app=SimpleNamespace(state=state),
        state=SimpleNamespace(
            auth_result=SimpleNamespace(
                user_id=user_id, scopes=scopes, has_scope=lambda scope: scope in scopes
            )
        ),
        headers={},
        query_params={},
        is_disconnected=is_disconnected,
    )


class _Stream:
    """One open connection, read when the test says so."""

    def __init__(self, runner: asyncio.Runner, endpoint: Any, request: Any) -> None:
        self._runner = runner
        response = runner.run(endpoint(request))
        assert response.status_code == 200
        self._chunks = response.body_iterator

    def next(self) -> dict[str, Any]:
        async def read() -> dict[str, Any]:
            async with asyncio.timeout(PATIENCE):
                while "data" not in (chunk := await anext(self._chunks)):
                    pass
                event: dict[str, Any] = json.loads(chunk["data"])
                return event

        return self._runner.run(read())

    def so_far(self) -> Iterator[dict[str, Any]]:
        while (event := self.next()) != _SO_FAR:
            yield event

    def close(self) -> None:
        self._runner.run(self._chunks.aclose())


class Page:
    """What one person's open page was sent: the snapshot, and every event since."""

    def __init__(self, stream: _Stream) -> None:
        self.stream = stream
        self.snapshot = stream.next()
        self.events: list[dict[str, Any]] = []

    def rows(self) -> list[dict[str, Any]]:
        return [ws for node in self.snapshot["nodes"] for ws in node["workstreams"]]

    def told(self, ws_id: str) -> list[dict[str, Any]]:
        """The events about *ws_id*."""
        return [event for event in self.events if event.get("ws_id") == ws_id]


class Console:
    def __init__(self, node: Node) -> None:
        self._runner = asyncio.Runner()
        self._node = node
        state = node.app.state
        state.sse_executor = None  # the loop's own
        self._fanout = threading.Thread(
            target=server._global_fanout_thread,
            args=(
                node.events,
                state.global_listeners,
                state.global_listeners_lock,
                state.global_event_buffer,
                [0],
            ),
        )
        self._fanout.start()
        self.collector = ClusterCollector(storage=MockStorage(), discovery_interval=999)
        self.collector._nodes[NODE_ID] = NodeSnapshot(
            node_id=NODE_ID, server_url="http://node-a.example"
        )
        self._pages: list[Page] = []
        self.connect()

    def connect(self) -> None:
        """Connect to the node, whose stream begins with a snapshot."""
        request = _request(self._node.app.state, "the console", "service")
        self._stream = _Stream(self._runner, server.global_events_sse, request)
        self._take(self._stream.next())

    def reconnect(self) -> None:
        """What the node has sent since the last look is lost."""
        self._stream.close()
        self.connect()

    def _take(self, event: dict[str, Any]) -> None:
        if event["type"] == "node_snapshot":
            self.collector._apply_snapshot(NODE_ID, event)
        else:
            self.collector._apply_delta(NODE_ID, event)

    def open(self, user_id: str) -> Page:
        """*user_id* opens the console."""
        request = _request(SimpleNamespace(collector=self.collector), user_id)
        page = Page(_Stream(self._runner, cluster_events_sse, request))
        self._pages.append(page)
        return page

    def follow(self) -> None:
        """Take in all that the node has said, and bring every open page up to date."""
        self._node.events.put(_SO_FAR)
        for event in self._stream.so_far():
            self._take(event)
        self.collector._fanout(_SO_FAR)
        for page in self._pages:
            page.events += page.stream.so_far()

    def close(self) -> None:
        for stream in (self._stream, *(page.stream for page in self._pages)):
            stream.close()
        self._runner.close()
        self._node.events.put(server._FANOUT_SHUTDOWN)
        self._fanout.join(PATIENCE)


@contextlib.contextmanager
def console_of(node: Node) -> Iterator[Console]:
    console = Console(node)
    try:
        yield console
    finally:
        console.close()
