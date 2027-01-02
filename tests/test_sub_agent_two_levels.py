"""A conversation, its sub-agent, and a sub-agent of that one, end to end on one node.

The riskiest part first: a result, a question, *Always*, Stop and close, each through both levels.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import pytest

from tests._sub_agent_console import console_of
from tests._sub_agent_node import (
    Hang,
    Reply,
    by_prompt,
    call,
    hand_on,
    lines,
    nodes,
    wait_for,
    wait_longer,
)
from tests._sub_agents import PATIENCE
from turnstone.api.server_schemas import DashboardWorkstream
from turnstone.core import sub_agents

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests._sub_agent_node import Answer, Node
    from turnstone.core.workstream import Workstream


@pytest.fixture
def node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Node]:
    with nodes(storage_backend, monkeypatch) as make_node:
        yield make_node()


def _two_levels(node: Node, *lowest: Answer) -> None:
    """Each turn hands on to a C, which hands on to a G, which works through *lowest*."""
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: the first part"), lambda asked: f"P got: {asked.last_result}"] * 2,
            "C:": [hand_on("G: the lowest part"), lambda asked: f"C got: {asked.last_result}"],
            "G:": [*lowest, "G's answer"],
        }
    )


def _levels(node: Node, chat: Workstream) -> tuple[Workstream, Workstream]:
    """The sub-agent of *chat* and the one below it, once both work."""
    [c] = node.below(chat)
    [g] = node.below(c)
    return c, g


def _in_a_command(node: Node, chat: Workstream) -> tuple[Workstream, Workstream]:
    c, g = _levels(node, chat)
    assert wait_for(lambda: g.session._active_procs), "the command didn't start"
    return c, g


def test_a_result_comes_back_through_both_levels(node: Node) -> None:
    _two_levels(node, call("bash", command="echo from the lowest"))
    chat = node.chat(approve=True)

    assert node.ask(chat) == "P got: C got: G's answer"

    [c] = node.sub_agents(chat)
    [g] = node.sub_agents(c["ws_id"])
    assert [row["state"] for row in (c, g)] == ["closed", "closed"]
    assert [row["role"] for row in node.rows(g["ws_id"])] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "from the lowest" in node.result(g["ws_id"])["content"]
    result = node.result(chat)
    assert not result.get("is_error") and not result.get("_effect_status")
    node.quiet(chat)


def test_a_question_from_the_lowest_is_answered_in_the_conversation(node: Node) -> None:
    _two_levels(node, call("bash", command="echo one"), call("bash", command="echo two"))
    chat = node.chat()
    node.send(chat)

    [card] = node.cards(chat)
    c, g = _levels(node, chat)
    assert [ws.state.value for ws in (chat, c, g)] == ["attention"] * 3
    assert "echo one" in str(card["items"][0])
    assert node.approve(chat, card).status_code == 200
    assert wait_for(lambda: "echo two" in str(chat.ui.pending_approval_cards()))
    [second] = node.cards(chat)
    assert node.approve(chat, second, approved=False).status_code == 200

    node.finish(chat)
    assert node.last(chat) == "P got: C got: G's answer"
    results = [row["content"] for row in node.rows(g) if row["role"] == "tool"]
    assert "one" in results[0]
    assert "Denied by user" in results[1]
    node.quiet(chat)


def test_the_published_shape_of_a_question_says_who_asks(node: Node) -> None:
    """For a program that answers what waits: a sub-agent can ask for a tool that the conversation
    was kept from."""
    _two_levels(node, call("bash", command="echo one"))
    chat = node.chat()
    node.send(chat)
    node.cards(chat)
    c, _g = _levels(node, chat)

    [row] = node.dashboard()
    [question] = DashboardWorkstream.model_validate(row).pending_approval_details

    assert (question.agent_ws_id, question.parent_call_id) == (c.id, "call_0")
    [item] = question.items
    assert (item.parent_call_id, item.step_call_id) == ("call_0", f"{c.id[:8]}:1::call_0")


def test_always_covers_what_the_levels_below_ask_later(node: Node) -> None:
    _two_levels(node, call("bash", command="echo one"), call("bash", command="echo two"))
    chat = node.chat()
    node.send(chat)

    [card] = node.cards(chat)
    assert node.approve(chat, card, always=True).status_code == 200

    node.finish(chat)
    assert node.last(chat) == "P got: C got: G's answer"
    # The next turn's sub-agents are others, and ask nothing either.
    assert node.ask(chat, "go again") == "P got: C got: G's answer"
    assert len(node.sub_agents(chat)) == 2
    node.quiet(chat)


@pytest.mark.parametrize("waiting", [True, False], ids=["at-a-question", "in-a-command"])
def test_stop_ends_both_levels_and_says_what_was_done(node: Node, waiting: bool) -> None:
    done = call("bash", text="All good so far.", command="echo done")
    _two_levels(node, done, call("bash", command="sleep 300"))
    chat = node.chat(approve=() if waiting else ["bash"])
    node.send(chat)
    if waiting:
        node.approve(chat, node.cards(chat)[0])
        assert wait_for(lambda: "sleep 300" in str(chat.ui.pending_approval_cards()))
    else:
        _c, g = _levels(node, chat)
        assert wait_for(lambda: g.session._active_procs and len(node.rows(g)) == 4)

    assert node.post(chat, "cancel").status_code == 200
    node.finish(chat)

    result = node.result(chat)
    assert result["content"].startswith("(task cancelled by user before completion)")
    assert lines(result["content"], "Completed", "bash")
    assert bool(lines(result["content"], "UNKNOWN", "bash")) is not waiting
    assert bool(lines(result["content"], "no effect", "bash")) is waiting
    # The output guard reads no row of a stopped call, so nothing in it is a model's.
    assert "All good" not in result["content"]
    assert chat.state.value == "idle"
    assert not chat.ui.pending_approval_cards()
    node.quiet(chat)


def test_close_takes_both_levels_along(node: Node) -> None:
    _two_levels(node, call("bash", command="sleep 300"))
    chat = node.chat(approve=True)
    node.send(chat)
    _c, g = _in_a_command(node, chat)
    [command] = g.session._active_procs

    node.end(chat, "close")

    node.quiet()
    assert wait_for(lambda: command.poll() is not None)
    assert lines(node.result(chat)["content"], "UNKNOWN")


# -- the console's list of the sub-agents at work ------------------------------------------------


def _said(event: dict[str, Any]) -> Any:
    """A list by what its items are called, another event by its state or type."""
    if event["type"] == "ws_sub_agents":
        return [item["name"][:1] for item in event["running_sub_agents"]]
    return event.get("state") or event["type"]


@pytest.mark.parametrize("how", ["finish", "cancel", "close", "delete"])
def test_a_page_of_the_console_sees_both_levels_come_and_go(node: Node, how: str) -> None:
    go_on = threading.Event()
    last = (
        Hang(go_on, Reply("G's answer")) if how == "finish" else call("bash", command="sleep 300")
    )
    _two_levels(node, last)
    chat = node.chat(approve=True)
    with console_of(node) as console:
        page = console.open("alice")
        node.send(chat)
        assert wait_for(lambda: len(chat.ui._running_sub_agents) == 2)
        c, g = _levels(node, chat)
        console.follow()
        at_work = [
            {
                "ws_id": c.id,
                "parent_ws_id": chat.id,
                "name": "C: the first part",
                "state": "running",
            },
            {
                "ws_id": g.id,
                "parent_ws_id": c.id,
                "name": "G: the lowest part",
                "state": "running",
            },
        ]
        assert page.told(chat.id)[-1] == {
            "type": "ws_sub_agents",
            "ws_id": chat.id,
            "node_id": "node-a",
            "running_sub_agents": at_work,
            "project_id": "",
            "user_id": "alice",
        }
        # One who opens the page now, and the console after its connection broke.
        [row] = console.open("alice").rows()
        assert row["running_sub_agents"] == at_work
        console.reconnect()
        [row] = console.open("alice").rows()
        assert row["running_sub_agents"] == at_work

        if how == "finish":
            go_on.set()
            node.finish(chat)
        elif how == "cancel":
            assert node.post(chat, "cancel").status_code == 200
            node.finish(chat)
        else:
            node.end(chat, how)
        node.quiet(*([chat] if how in ("finish", "cancel") else []))
        console.follow()

    shown = [_said(event) for event in page.told(chat.id)]
    began = shown.index(["C", "G"])
    assert shown[began - 1 : began] == [["C"]]
    rest = shown[began + 1 :]
    if how == "delete":
        # Some of the ends can come before the close.  Nobody hears of those after it.
        assert (rest[-1], rest.count("ws_closed")) == ("ws_closed", 1)
    else:
        lists = [said for said in rest if isinstance(said, list)]
        assert lists[-1] == []
        over = rest.index([])
        after = {"finish": ["thinking", "idle"], "cancel": ["idle"], "close": ["ws_closed"]}
        assert rest[over + 1 :] == after[how]
        assert "idle" not in rest[:over]
    assert not any(e.get("ws_id") in (c.id, g.id) for e in page.events)


def test_a_renamed_sub_agent_has_its_new_name_in_the_list(node: Node) -> None:
    """The console holds no row for a sub-agent, so its pages get the list and no ``ws_rename``."""
    go_on = threading.Event()
    _two_levels(node, Hang(go_on, Reply("G's answer")))
    chat = node.chat(approve=True)
    with console_of(node) as console:
        pages = [console.open("alice"), console.open("bob")]
        node.send(chat)
        assert wait_for(lambda: len(chat.ui._running_sub_agents) == 2)
        c, g = _levels(node, chat)
        for ws, title in ((c, "C, renamed"), (g, "G, renamed"), (chat, "the chat, renamed")):
            assert node.post(ws, "title", {"title": title}).status_code == 200
        console.follow()

        for page in pages:
            renames = [event for event in page.events if event["type"] == "ws_rename"]
            assert renames == [{"type": "ws_rename", "ws_id": chat.id, "name": "the chat, renamed"}]
            lists = [event for event in page.told(chat.id) if event["type"] == "ws_sub_agents"]
            assert [item["name"] for item in lists[-1]["running_sub_agents"]] == [
                "C, renamed",
                "G, renamed",
            ]
        go_on.set()
        node.finish(chat)


@pytest.mark.parametrize("hung", [False, True], ids=["in-a-command", "hung"])
def test_no_list_follows_a_forced_stop(
    node: Node, monkeypatch: pytest.MonkeyPatch, hung: bool
) -> None:
    """It says that the conversation is idle and doesn't wait for its sub-agents, which end a
    moment later.  A page would show those once more."""
    never = threading.Event()
    if hung:
        wait_longer(monkeypatch, but_on=2)
    _two_levels(node, Hang(never, deaf=True) if hung else call("bash", command="sleep 300"))
    chat = node.chat(approve=True)
    with console_of(node) as console:
        page = console.open("alice")
        node.send(chat)
        assert wait_for(lambda: len(chat.ui._running_sub_agents) == 2)
        console.follow()

        assert node.post(chat, "cancel", {"force": True}).status_code == 200
        assert wait_for(lambda: not chat.ui._sub_agents), "its sub-agent didn't end"
        never.set()
        node.quiet(chat)
        console.follow()

        assert [_said(event) for event in page.told(chat.id)][-1] == "idle"
        [row] = console.open("alice").rows()
        assert row["running_sub_agents"] == []


def test_no_list_follows_a_forced_stop_that_overtakes_a_start(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sub-agent is created, and the conversation is idle before it can say that it works."""
    created, go_on = threading.Event(), threading.Event()
    record_audit = sub_agents.record_audit

    def slow(*args: Any, **kwargs: Any) -> None:
        created.set()
        assert go_on.wait(PATIENCE)
        record_audit(*args, **kwargs)

    monkeypatch.setattr(sub_agents, "record_audit", slow)
    c = [hand_on("G: the lowest part"), "C's answer"]
    start = hand_on("C: the first part")
    node.model.script = by_prompt({"go": [start, start, "done"], "C:": c, "G:": ["G's answer"]})
    chat = node.chat(approve=True)
    with console_of(node) as console:
        page = console.open("alice")
        node.send(chat)
        assert created.wait(PATIENCE)
        assert node.post(chat, "cancel", {"force": True}).status_code == 200
        go_on.set()
        node.quiet(chat)
        console.follow()
        told = [_said(event) for event in page.told(chat.id)]
        assert told[-1] == "idle"
        assert not [said for said in told if isinstance(said, list)]

        # The next turn's are listed as ever.
        assert node.ask(chat, "go again") == "done"
        node.quiet(chat)
        console.follow()
        assert ["C", "G"] in [_said(event) for event in page.told(chat.id)]
