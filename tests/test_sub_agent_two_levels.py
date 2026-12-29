"""A conversation, its sub-agent, and a sub-agent of that one, end to end on one node.

The riskiest part first: a result, a question, *Always*, Stop and close, each through both levels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests._sub_agent_node import by_prompt, call, hand_on, lines, nodes, wait_for
from turnstone.api.server_schemas import DashboardWorkstream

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
