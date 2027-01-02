"""What the node and the terminal show of a sub-agent: no row in a list, its history when asked.

Real sessions, UIs and routes over the selected storage backend; only the model is a stand-in.
"""

from __future__ import annotations

import io
import json
import queue
import re
import threading
import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from tests._session_helpers import make_result, make_session
from tests._sub_agents import (
    PATIENCE,
    add_sub_agent,
    rows_left,
    save_call,
    save_result,
    stored_ids,
)
from turnstone import server
from turnstone.cli import _close_all_sessions
from turnstone.core import session_worker
from turnstone.core.adapters.interactive_adapter import InteractiveAdapter
from turnstone.core.auth import JWT_AUD_SERVER, create_jwt
from turnstone.core.export import export_workstream
from turnstone.core.model_registry import ModelConfig, ModelRegistry
from turnstone.core.session import ChatSession
from turnstone.core.session_manager import SessionManager
from turnstone.core.watch import WatchWorkstreamUnrestorable
from turnstone.core.workstream import Workstream, WorkstreamState

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_SECRET = "sub-agent-surfaces-test-secret-of-32-chars"


def _headers(*scopes: str) -> dict[str, str]:
    token = create_jwt(
        user_id="alice",
        scopes=frozenset(scopes),
        permissions=frozenset(),
        source="test",
        secret=_SECRET,
        audience=JWT_AUD_SERVER,
    )
    return {"Authorization": f"Bearer {token}"}


class _Node:
    """One node with its manager, its app and a client that may read and write."""

    def __init__(self, storage: Any) -> None:
        self.storage = storage
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        adapter = InteractiveAdapter(
            global_queue=self.events,
            ui_factory=server.workstream_ui,
            session_factory=self._session,
        )
        self.manager = SessionManager(
            adapter, storage=storage, max_active=5, node_id="node-a", event_emitter=adapter
        )
        adapter.attach(self.manager)
        self.app = server.create_app(
            workstreams=self.manager,
            global_queue=self.events,
            global_listeners=[],
            global_listeners_lock=threading.Lock(),
            skip_permissions=False,
            jwt_secret=_SECRET,
            auth_storage=storage,
        )
        self.client = TestClient(self.app, headers=_headers("read", "write"))

    @staticmethod
    def _session(ui: Any, model: str | None, ws_id: str, **options: Any) -> Any:
        return make_session(
            ui=ui,
            ws_id=ws_id,
            user_id=ui._user_id,
            workstream_lease=options.get("workstream_lease"),
            fork_reservation_token=options.get("fork_reservation_token", ""),
        )

    def chat(self) -> Workstream:
        ws = self.manager.create(user_id="alice", name="the chat")
        ws.ui._ws_prompt_tokens = 10
        return ws

    def sub_agent(self, parent: Workstream, call_id: str = "c1") -> Workstream:
        """A sub-agent in the middle of its work, with tokens and tool calls to its name."""
        ws = self.manager.create(
            user_id="alice", name="the part", parent_ws_id=parent.id, parent_call_id=call_id
        )
        ws.ui._ws_prompt_tokens = 500
        ws.ui._ws_tool_calls = {"bash": 3}
        ws.state = WorkstreamState.RUNNING
        ws.ui.attach(parent.ui, call_id, hold=lambda _state: None, name=ws.name)
        ws.ui.say_started(1000)
        return ws

    def get(self, path: str) -> Any:
        response = self.client.get(path)
        assert response.status_code == 200, response.text
        return response.json()

    def tick(self) -> dict[str, Any]:
        """What one tick of the aggregate thread puts on the node's stream."""
        once = MagicMock()
        once.wait.side_effect = [False, True]
        stream: queue.Queue[dict[str, Any]] = queue.Queue()
        server._aggregate_emitter_thread(self.manager, stream, stop=once)
        return stream.get_nowait()


@pytest.fixture
def node(storage_backend: Any) -> Iterator[_Node]:
    host = _Node(storage_backend)
    yield host
    for ws in host.manager.list_all(include_sub_agents=True):
        host.manager.close(ws.id)
    host.client.close()


# -- Running ----------------------------------------------------------------------------------


def _dashboard(node: _Node) -> Any:
    body = node.get("/v1/api/dashboard")
    body["aggregate"].pop("uptime_seconds")
    return body


def _snapshot(node: _Node) -> Any:
    """Without the one field that is for them."""
    body = server._build_node_snapshot(node.app.state)
    for row in body["workstreams"]:
        del row["running_sub_agents"]
    return body["workstreams"], body["aggregate"], body["health"]["workstreams"]


def _health(node: _Node) -> Any:
    body = node.get("/health")
    return body["workstreams"], body["max_ws"]


def _metrics(node: _Node) -> list[str]:
    """All that names or counts workstreams. The lease counter counts leases, theirs too."""
    text = node.client.get("/metrics").text
    counts = re.compile(r"turnstone_workstream(?!_lease_events)")
    return [line for line in text.splitlines() if counts.match(line)]


_SURFACES: dict[str, Callable[[_Node], Any]] = {
    "the live list": lambda node: node.get("/v1/api/workstreams"),
    "the dashboard": _dashboard,
    "the snapshot for the console": _snapshot,
    "the numbers on the stream": lambda node: node.tick(),
    "the counts of /health": _health,
    "the workstreams in /metrics": _metrics,
}


@pytest.mark.parametrize("surface", list(_SURFACES))
def test_a_running_sub_agent_shows_on_no_surface(
    node: _Node, monkeypatch: pytest.MonkeyPatch, surface: str
) -> None:
    """Each surface with and without two levels of sub-agents. When the manager lists them, each
    one changes, so none passes because it had nothing to show."""
    read = _SURFACES[surface]
    chat = node.chat()
    before = read(node)

    node.sub_agent(node.sub_agent(chat))
    assert read(node) == before

    everything = node.manager.list_all(include_sub_agents=True)
    monkeypatch.setattr(node.manager, "list_all", lambda **_kwargs: everything)
    assert read(node) != before


def test_the_snapshot_for_the_console_names_them_in_their_conversations_row(node: _Node) -> None:
    chat, other = node.chat(), node.chat()
    c = node.sub_agent(chat)
    g = node.sub_agent(c)

    rows = server._build_node_snapshot(node.app.state)["workstreams"]

    assert {row["id"]: row["running_sub_agents"] for row in rows} == {
        chat.id: [
            {"ws_id": c.id, "parent_ws_id": chat.id, "name": "the part", "state": "running"},
            {"ws_id": g.id, "parent_ws_id": c.id, "name": "the part", "state": "running"},
        ],
        other.id: [],
    }


def test_the_nodes_stream_has_a_sub_agent_in_its_conversations_list_only(
    node: _Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.WebUI, "_global_queue", node.events)
    chat = node.chat()
    sub = node.sub_agent(chat)
    for ws in (chat, sub):
        ws.ui.on_state_change("running")
    assert node.manager.close(sub.id)
    told = [node.events.get_nowait() for _ in range(node.events.qsize())]
    assert [(event["type"], event["ws_id"]) for event in told] == [
        ("ws_created", chat.id),
        ("ws_sub_agents", chat.id),
        ("ws_state", chat.id),
    ]


def test_health_and_metrics_say_how_many_sub_agents_run(node: _Node) -> None:
    """Otherwise a node with one quiet chat could be at full load and nobody would see why."""
    assert node.get("/health")["sub_agents"] == {"running": 0, "max": 5}
    chat = node.chat()
    node.sub_agent(node.sub_agent(chat))

    assert node.get("/health")["sub_agents"] == {"running": 2, "max": 5}
    metrics = node.client.get("/metrics").text.splitlines()
    assert "turnstone_sub_agents_running 2" in metrics
    assert "turnstone_sub_agents_max 5" in metrics


def test_a_running_sub_agent_can_be_opened_by_its_id(node: _Node) -> None:
    """A tab on it shows its work while it runs."""
    sub = node.sub_agent(node.chat())
    response = node.client.post(f"/v1/api/workstreams/{sub.id}/open")
    assert response.status_code == 200, response.text
    assert node.manager.get(sub.id) is sub


def _shut_down(node: _Node, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server.WebUI, "_workstream_mgr", node.manager)
    with TestClient(node.app):
        pass


def _find_a_new_model(node: _Node, monkeypatch: pytest.MonkeyPatch) -> None:
    models = {
        name: ModelConfig(alias=name, base_url="http://x", api_key="k", model=name)
        for name in ("old", "new")
    }
    node.app.state.registry = ModelRegistry({"old": models["old"]}, default="old")
    monkeypatch.setattr(
        "turnstone.core.model_registry.load_model_registry",
        lambda **_kwargs: ModelRegistry(models, default="old"),
    )
    assert server._reload_model_registry_locked(node.app.state).status_code == 200


@pytest.mark.parametrize(
    ("work", "methods"),
    [
        (_shut_down, ["close"]),
        (lambda node, _monkeypatch: _close_all_sessions(node.manager), ["close"]),
        (_find_a_new_model, ["set_model_mint_client", "refresh_agent_tool_schemas"]),
    ],
    ids=["the node ends", "the terminal ends", "a sync of the models"],
)
def test_work_on_every_session_reaches_sub_agents(
    node: _Node, monkeypatch: pytest.MonkeyPatch, work: Callable[..., None], methods: list[str]
) -> None:
    """It goes by the same list that hides them from everybody else."""
    chat = node.chat()
    loaded = {chat.id, node.sub_agent(chat).id}
    reached: dict[str, set[str]] = {method: set() for method in methods}

    def note(method: str) -> Callable[..., Any]:
        real = getattr(ChatSession, method)

        def noted(session: ChatSession, *args: Any, **kwargs: Any) -> Any:
            reached[method].add(session._ws_id)
            return real(session, *args, **kwargs)

        return noted

    for method in methods:
        monkeypatch.setattr(ChatSession, method, note(method))
    work(node, monkeypatch)
    assert reached == dict.fromkeys(methods, loaded)


# -- Finished ---------------------------------------------------------------------------------


def _finished(storage: Any) -> None:
    """A saved conversation that handed a part on; the sub-agent has finished."""
    storage.register_workstream("chat", user_id="alice")
    storage.save_message("chat", "user", "please")
    save_call(storage, "chat", "c1")
    save_result(storage, "chat", "c1")
    add_sub_agent(storage, "sub", "chat", "c1", user_id="alice", state="closed")
    storage.save_message("sub", "user", "do the part")
    storage.save_message("sub", "assistant", "the part is done")


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/v1/api/workstreams/sub/open"), ("GET", "/v1/api/workstreams/sub")],
)
def test_a_finished_sub_agent_is_refused_with_a_code_of_its_own(
    node: _Node, method: str, path: str
) -> None:
    """A page that restores the tab after a reload tells by the code to show the history only."""
    _finished(node.storage)
    response = node.client.request(method, path)
    assert response.status_code == 409
    assert response.json()["code"] == "sub_agent_finished"
    assert "can't be opened again" in response.json()["error"]
    assert node.manager.list_all(include_sub_agents=True) == []


@pytest.mark.parametrize("scopes", [("read",), ("read", "write")])
def test_the_history_of_a_finished_sub_agent_is_read_without_loading_it(
    node: _Node, scopes: tuple[str, ...]
) -> None:
    _finished(node.storage)
    response = node.client.get("/v1/api/workstreams/sub/history", headers=_headers(*scopes))
    assert response.status_code == 200, response.text
    assert [message["content"] for message in response.json()["messages"]] == [
        "do the part",
        "the part is done",
    ]
    assert node.manager.list_all(include_sub_agents=True) == []


def test_the_saved_list_shows_a_sub_agent_below_its_conversation(node: _Node) -> None:
    _finished(node.storage)
    saved = node.get("/v1/api/workstreams/saved")
    assert [(row["ws_id"], row["child_count"]) for row in saved["workstreams"]] == [("chat", 1)]
    assert saved["total"] == 1
    below = node.get("/v1/api/workstreams/saved?parent=chat")
    assert [
        (row["ws_id"], row["parent_ws_id"], row["sub_agent"]) for row in below["workstreams"]
    ] == [("sub", "chat", True)]
    assert below["total"] == 1


def test_a_watch_of_a_finished_sub_agent_ends(node: _Node) -> None:
    """A crash can leave one behind. It would find the workstream refused at every poll."""
    _finished(node.storage)
    restore = server.make_watch_restore_fn(
        node.manager, runner=lambda: MagicMock(), global_queue=None
    )
    with pytest.raises(WatchWorkstreamUnrestorable):
        restore("sub")


def test_the_delete_button_takes_the_sub_agents_along(node: _Node) -> None:
    _finished(node.storage)
    add_sub_agent(node.storage, "below", "sub", "c1", user_id="alice", state="closed")
    response = node.client.post("/v1/api/workstreams/chat/delete")
    assert response.status_code == 200, response.text
    assert stored_ids(node.storage) == set()
    assert rows_left(node.storage, "chat", "sub", "below") == {}
    assert node.client.post("/v1/api/workstreams/sub/open").status_code == 404


@pytest.mark.parametrize("finished", [False, True])
def test_a_sub_agent_is_renamed_and_deleted_like_any_workstream(
    node: _Node, finished: bool
) -> None:
    if finished:
        _finished(node.storage)
        chat_id, sub_id = "chat", "sub"
    else:
        chat = node.chat()
        chat_id, sub_id = chat.id, node.sub_agent(chat).id
    add_sub_agent(node.storage, "below", sub_id, "c2", user_id="alice", state="closed")
    path = f"/v1/api/workstreams/{sub_id}"

    renamed = node.client.post(f"{path}/title", json={"title": "release notes"})
    assert renamed.status_code == 200, renamed.text
    assert node.storage.get_workstream_display_name(sub_id) == "release notes"

    deleted = node.client.post(f"{path}/delete")
    assert deleted.status_code == 200, deleted.text
    assert stored_ids(node.storage) == {chat_id}
    assert node.manager.get(sub_id) is None


def test_an_id_opens_its_own_workstream_whatever_another_is_called(node: _Node) -> None:
    """Whoever gave a chat the id of another as its name got the visitors of that one."""
    chat, other = node.chat(), node.chat()
    named = node.client.post(f"/v1/api/workstreams/{other.id}/title", json={"title": chat.id})
    assert named.status_code == 200, named.text
    opened = node.client.post(f"/v1/api/workstreams/{chat.id}/open")
    assert opened.json()["ws_id"] == chat.id

    node.client.post(f"/v1/api/workstreams/{other.id}/title", json={"title": "notes"})
    assert node.client.post("/v1/api/workstreams/notes/open").json()["ws_id"] == other.id


# -- The database away while sub-agents finish -------------------------------------------------


def _finish(node: _Node, ws: Workstream, monkeypatch: pytest.MonkeyPatch, reply: Any) -> bool:
    """One turn on the sub-agent's own worker, which closes it at the end and before it gives up
    its slot. Returns whether that close went through."""
    monkeypatch.setattr(ws.session, "_stream_response", reply)
    closed: list[bool] = []

    def run() -> None:
        try:
            ws.session.send("do the part", acting_user_id="alice")
        except Exception:  # the turn fails when its reply can't be saved
            pass
        finally:
            closed.append(node.manager.close(ws.id))

    assert session_worker.send(ws, enqueue=lambda: None, run=run)
    ws.worker_thread.join(PATIENCE)
    assert not ws.worker_thread.is_alive() and not ws._worker_running
    return closed[0]


def test_sub_agents_that_finish_without_a_database_close_once_it_is_back(
    node: _Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their last messages can't be saved, so they can't close and keep their places. The pass
    that saves the messages gives the places back, instead of the idle timeout two hours later."""
    down = False

    def unless_down(name: str) -> None:
        method = getattr(node.storage, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            if down:
                raise OSError("the database is away")
            return method(*args, **kwargs)

        monkeypatch.setattr(node.storage, name, call)

    for name in ("save_message", "update_workstream_state", "release_workstream_lease"):
        unless_down(name)

    def reply(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal down
        down = True
        return make_result("the part is done")

    chat = node.chat()
    subs = [node.sub_agent(chat, f"c{n}") for n in range(3)]
    for sub in subs:
        down = False
        assert not _finish(node, sub, monkeypatch, reply)
    node.manager.reconcile_unresolved_persistence(now=float("inf"))
    assert node.manager.sub_agent_count == 3
    assert node.get("/health")["sub_agents"]["running"] == 3

    down = False
    node.manager.reconcile_unresolved_persistence(now=float("inf"))

    assert node.manager.sub_agent_count == 0
    assert [ws.id for ws in node.manager.list_all(include_sub_agents=True)] == [chat.id]
    for sub in subs:
        assert node.storage.get_workstream(sub.id)["state"] == "closed"
        saved = node.storage.load_messages(sub.id)
        assert [message["content"] for message in saved][-1] == "the part is done"


# -- Export -----------------------------------------------------------------------------------


def _said(archive: zipfile.ZipFile, name: str) -> list[str]:
    return [message["content"] for message in json.loads(archive.read(name))["messages"]]


def test_an_export_holds_every_level(storage_backend: Any) -> None:
    """What a workstream started lies in a folder named after it."""
    storage = storage_backend
    storage.register_workstream("coordinator", kind="coordinator")
    storage.register_workstream("child", parent_ws_id="coordinator")
    add_sub_agent(storage, "sub", "child", "c1")
    add_sub_agent(storage, "below", "sub", "c1")
    for ws_id in ("coordinator", "child", "sub", "below"):
        storage.save_message(ws_id, "user", f"asked of {ws_id}")

    archive = zipfile.ZipFile(
        io.BytesIO(export_workstream(storage, "coordinator", children=True).data)
    )
    assert sorted(archive.namelist()) == [
        "children/child.json",
        "children/child/sub.json",
        "children/child/sub/below.json",
        "coordinator.json",
    ]
    assert _said(archive, "children/child/sub/below.json") == ["asked of below"]

    archive = zipfile.ZipFile(io.BytesIO(export_workstream(storage, "child", children=True).data))
    assert sorted(archive.namelist()) == [
        "child.json",
        "children/sub.json",
        "children/sub/below.json",
    ]


def test_an_export_of_one_conversation_is_that_conversation(storage_backend: Any) -> None:
    _finished(storage_backend)
    result = export_workstream(storage_backend, "chat")
    assert result.content_type == "application/json"
    assert "the part is done" not in result.data.decode()


# -- The terminal's notice about workstreams in the background ----------------------------------


def test_the_terminal_does_not_name_a_waiting_sub_agent(
    storage_backend: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """It asks through the conversation above it, and has no number to switch to."""
    from turnstone.cli import _notify_background_attention

    manager = SimpleNamespace(active_id="front", index_of=lambda _ws_id: 2)
    chat = Workstream(id="chat", name="the chat")
    sub = Workstream(id="sub", name="the part", parent_ws_id="chat", parent_call_id="c1")
    manager.get = {"chat": chat, "sub": sub}.get

    _notify_background_attention(manager, "sub", WorkstreamState.ATTENTION)
    _notify_background_attention(manager, "chat", WorkstreamState.RUNNING)
    _notify_background_attention(manager, "front", WorkstreamState.ATTENTION)
    assert capsys.readouterr().err == ""
    _notify_background_attention(manager, "chat", WorkstreamState.ATTENTION)
    assert "2:the chat needs attention" in capsys.readouterr().err
