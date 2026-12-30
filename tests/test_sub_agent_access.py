"""Who may reach a sub-agent: whoever may reach the conversation that it works for.

A private project lets in its owner, its members and the person who made the workstream.  The row
of a sub-agent names the person whose turn started it, who hasn't made the conversation and may
have left the project since.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import BaseRoute, Mount, Route
from starlette.testclient import TestClient

from tests._coord_test_helpers import _AuthMiddleware
from tests._storage_fakes import acquire_lease
from tests._sub_agent_node import Node, by_prompt, calls, hand_on, headers, nodes
from tests._sub_agents import add_sub_agent
from turnstone.console import server as console
from turnstone.console.router import ConsoleRouter
from turnstone.core.auth import AuthResult, WorkstreamProjectVisibility
from turnstone.core.storage._schema import workstreams

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from turnstone.core.workstream import Workstream

CHAT, PART, DEEPER = "a" * 32, "b" * 32, "c" * 32

#: Carol owns the project and Erin is a member of it.  Alice made the conversation, and a turn of
#: Bob's started the sub-agents; both were members and have been removed.  Dave never was one.
MAY = {"alice": True, "bob": False, "carol": True, "dave": False, "erin": True}

everybody = pytest.mark.parametrize(("who", "may"), MAY.items(), ids=MAY)
every_level = pytest.mark.parametrize("ws_id", [CHAT, PART, DEEPER], ids=["chat", "part", "deeper"])


@pytest.fixture
def stored(storage_backend: Any) -> Any:
    """The conversation with a sub-agent and one below that, all three in the private project."""
    storage = storage_backend
    storage.create_project("p1", "P1", "carol")
    storage.add_project_member("p1", "erin")
    storage.register_workstream(CHAT, user_id="alice", project_id="p1")
    for ws_id, parent in ((PART, CHAT), (DEEPER, PART)):
        add_sub_agent(
            storage,
            ws_id,
            parent,
            "c1",
            user_id="bob",
            project_id="p1",
            fork_reservation_token=f"tok-{ws_id}",
        )
    return storage


# -- The rule ----------------------------------------------------------------------------------


@every_level
@everybody
def test_a_sub_agent_is_judged_by_its_conversation(
    stored: Any, ws_id: str, who: str, may: bool
) -> None:
    row = stored.get_workstream(ws_id)
    assert WorkstreamProjectVisibility(who, storage=stored).row_visible(row) is may


def test_without_its_conversation_a_sub_agent_has_no_maker(stored: Any) -> None:
    """Nobody is let in for having made something that isn't there any more."""
    row = stored.get_workstream(DEEPER)
    with stored._engine.begin() as conn:
        conn.execute(sa.delete(workstreams).where(workstreams.c.ws_id == CHAT))
    seen = [who for who in MAY if WorkstreamProjectVisibility(who, storage=stored).row_visible(row)]
    assert seen == ["carol", "erin"]


def test_a_conversation_that_cannot_be_read_lets_nobody_in(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = stored.get_workstream(PART)
    monkeypatch.setattr(stored, "get_workstream", MagicMock(side_effect=RuntimeError("down")))
    for who in MAY:
        assert not WorkstreamProjectVisibility(who, storage=stored).row_visible(row)
    # What the console's collector may see doesn't depend on that read.
    assert WorkstreamProjectVisibility("", bypass=True, storage=stored).row_visible(row)


def test_without_a_project_nothing_is_read() -> None:
    storage = MagicMock()
    row = {"user_id": "bob", "parent_ws_id": CHAT, "parent_call_id": "c1", "project_id": None}
    assert WorkstreamProjectVisibility("dave", storage=storage).row_visible(row)
    assert storage.mock_calls == []


# -- On the console ----------------------------------------------------------------------------


def _request(storage: Any, who: str) -> Any:
    auth = AuthResult(who, frozenset({"read", "write"}), "test")
    return SimpleNamespace(
        state=SimpleNamespace(auth_result=auth),
        app=SimpleNamespace(state=SimpleNamespace(auth_storage=storage)),
    )


@every_level
@everybody
def test_the_consoles_views_of_one_workstream(stored: Any, ws_id: str, who: str, may: bool) -> None:
    """Both take any id, and the detail holds the last messages."""
    app = Starlette(
        routes=[
            Route("/live", console.cluster_ws_live_bulk),
            Route("/{ws_id}", console.cluster_ws_detail),
        ],
        middleware=[Middleware(_AuthMiddleware)],
    )
    app.state.auth_storage = stored
    app.state.collector = MagicMock(**{"get_node_detail.return_value": None})
    client = TestClient(app, headers={"X-Test-User": who, "X-Test-Perms": "admin.cluster.inspect"})
    assert client.get(f"/{ws_id}").status_code == (200 if may else 404)
    assert client.get(f"/live?ids={ws_id}").json()["denied"] == ([] if may else [ws_id])


@everybody
def test_the_console_sends_requests_for_a_sub_agent_to_its_node(
    stored: Any, who: str, may: bool
) -> None:
    """Only the node where it runs can answer for it.  Somebody without access is sent where an
    unknown id goes."""
    for name in "abc":
        stored.register_service("server", f"node-{name}", f"http://{name}:8080")
    router = ConsoleRouter(stored)
    router.refresh_cache()
    elsewhere = router.rendezvous_node(PART).node_id
    holder = "node-a" if elsewhere != "node-a" else "node-b"
    acquire_lease(stored, PART, holder=f"{holder}/1")

    ref = asyncio.run(console._request_route(_request(stored, who), router, PART))

    assert ref.node_id == (holder if may else elsewhere)


@every_level
@everybody
def test_what_the_console_lets_somebody_copy(stored: Any, ws_id: str, who: str, may: bool) -> None:
    source = asyncio.run(console._resolve_fork_source(_request(stored, who), {"resume_ws": ws_id}))
    if may:
        assert isinstance(source, dict) and source["ws_id"] == ws_id
    else:
        assert not isinstance(source, dict) and source is not None and source.status_code == 404


# -- On its node -------------------------------------------------------------------------------


@pytest.fixture
def node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Node]:
    storage_backend.create_project("p1", "P1", "carol")
    for who in ("alice", "bob", "erin"):
        storage_backend.add_project_member("p1", who)
    with nodes(storage_backend, monkeypatch) as make:
        yield make()


def _started_by_bob(node: Node) -> tuple[Workstream, Workstream, dict[str, Any]]:
    """Alice's conversation, the sub-agent of Bob's turn in it, and the question that it asks."""
    note = {
        "action": "save",
        "scope": "workstream",
        "name": "found",
        "description": "what the plan is",
        "content": "the plan is red",
    }
    node.model.script = by_prompt(
        {
            "go on": [hand_on("look into it"), "done"],
            "look into it": [calls(("memory", note), ("bash", {"command": "true"})), "it is red"],
        }
    )
    chat = node.chat(project_id="p1")
    node.send(chat, "go on", user_id="bob")
    [card] = node.cards(chat)
    [part] = node.below(chat)
    assert part.user_id == "bob"
    for who in ("alice", "bob"):
        node.storage.remove_project_member("p1", who)
    return chat, part, card


def _routes(routes: Iterable[BaseRoute], prefix: str = "") -> Iterator[tuple[str, str]]:
    """Every method and path that takes the id of a workstream."""
    for route in routes:
        if isinstance(route, Mount):
            yield from _routes(route.routes, prefix + route.path)
        elif isinstance(route, Route) and "{ws_id}" in route.path:
            for method in (route.methods or set()) - {"HEAD"}:
                yield method, prefix + route.path


#: Enough for every route to get past the check of its input.
_BODY = {"message": "x", "approved": False, "title": "x", "turns": 1, "msg_id": "x"}


def _answers(node: Node, ws_id: str, who: str) -> dict[str, int]:
    """What the node says to *who* on each of its routes, the open-ended stream last."""
    found = {}
    for method, path in sorted(_routes(node.app.routes), key=lambda r: r[1].endswith("/events")):
        if path.endswith("/events") and any(status != 403 for status in found.values()):
            break
        url = path.replace("{ws_id}", ws_id).replace("{attachment_id}", "a" * 64)
        body = None if method == "GET" else _BODY
        response = node.client.request(method, url, json=body, headers=headers(who))
        found[f"{method} {path}"] = response.status_code
    for path in ("watches?ws_id=", "memories?scope=workstream&scope_id="):
        found[path] = node.client.get(f"/v1/api/{path}{ws_id}", headers=headers(who)).status_code
    return found


@pytest.mark.parametrize("who", ["bob", "dave"])
def test_no_route_lets_somebody_in_whom_the_conversation_keeps_out(node: Node, who: str) -> None:
    """Bob knows the id from the card.  With it he could read what the sub-agent read, write to
    it, and allow the command that it asks about."""
    chat, part, card = _started_by_bob(node)
    for ws in (chat, part):
        answers = _answers(node, ws.id, who)
        assert len(answers) > 25
        assert {route: status for route, status in answers.items() if status != 403} == {}
    assert node.cards(chat) == [card]
    node.approve(chat, card)
    node.finish(chat)

    for ws in (chat, part):
        for what in ("history", "export"):
            assert node.get(ws, what, user_id=who).status_code == 403
        assert node.post(ws, "delete", user_id=who).status_code == 403
        copy = node.client.post(
            "/v1/api/workstreams/new", json={"resume_ws": ws.id}, headers=headers(who)
        )
        assert copy.status_code == 404  # as for an id that nothing has
    assert node.sub_agents(chat)


def test_whoever_made_the_conversation_reaches_all_of_it(node: Node) -> None:
    """What the sub-agent of somebody else's turn read and saved is part of Alice's conversation."""
    chat, part, card = _started_by_bob(node)
    assert node.get(part, "history").status_code == 200
    assert node.post(part, "approve", {"approved": True, "cycle_id": card["cycle_id"]}).is_success
    node.finish(chat)
    assert node.last(chat) == "done"

    assert "it is red" in node.get(part, "history").text
    assert node.get(part, "export").status_code == 200
    saved = f"/v1/api/memories/found?scope=workstream&scope_id={part.id}"
    assert node.client.get(saved, headers=headers()).json()["content"] == "the plan is red"
    assert node.client.delete(saved, headers=headers()).status_code == 200
    assert node.client.get(saved, headers=headers()).status_code == 404


# -- Once it is gone ---------------------------------------------------------------------------


def test_the_audit_log_leads_from_a_deleted_sub_agent_to_its_conversation(node: Node) -> None:
    """Its usage, its verdicts and its own audit rows stay, and name nothing but itself."""
    node.model.script = by_prompt(
        {"go": [hand_on("C: part"), "done"], "C:": [hand_on("G: part"), "C"], "G:": ["G"]}
    )
    chat = node.chat()
    node.ask(chat)
    node.end(chat, "delete")
    assert node.sub_agents() == []

    above = {
        json.loads(row["detail"])["ws_id"]: row["resource_id"]
        for row in node.storage.list_audit_events(action="workstream.sub_agent_started")
    }
    left = set(node.users())
    assert len(left) == 3
    for ws_id in left:
        while ws_id in above:
            ws_id = above[ws_id]
        assert ws_id == chat.id
