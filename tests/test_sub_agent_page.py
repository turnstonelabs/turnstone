"""The way that a page goes from a conversation to its sub-agents, on the routes that it uses.

End to end on one node (``_sub_agent_node.py``).  The page's own part is in
``test_sub_agent_card_js.py`` and ``test_sub_agent_tab_js.py``, with answers that look like these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests._sub_agent_node import Node, Reply, by_prompt, hand_on, headers, nodes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from turnstone.core.workstream import Workstream


@pytest.fixture
def node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Node]:
    with nodes(storage_backend, monkeypatch) as make:
        yield make()


def _named(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Each call's result in *rows*, with the sub-agent that it names."""
    return [(row["content"], row["agent_ws_id"]) for row in rows if row["role"] == "tool"]


def _history(node: Node, ws: Workstream | str) -> list[dict[str, Any]]:
    response = node.get(ws, "history?limit=500")
    assert response.status_code == 200, response.text
    messages: list[dict[str, Any]] = response.json()["messages"]
    return messages


def test_a_page_finds_each_sub_agent_by_the_result_of_its_call(node: Node) -> None:
    """Both replies of the model number their calls from ``call_0``, as some servers do.  So only
    the sub-agent's id can tell whose steps a card has to show."""
    first = Reply(calls=(("read_file", {"path": "no-such-file"}),), ids=("call_0",))
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: one", "D: two"), hand_on("E: three"), "all done"],
            "C:": [first, "C's answer"],
            "D:": ["D's answer"],
            "E:": ["E's answer"],
        }
    )
    chat = node.chat()
    live = chat.ui._register_listener()
    assert node.ask(chat) == "all done"

    ids = {row["name"][0]: row["ws_id"] for row in node.sub_agents()}
    expected = [(f"{name}'s answer", ids[name]) for name in "CDE"]
    assert _named(_history(node, chat)) == expected
    settled = [live.get_nowait() for _ in range(live.qsize())]
    assert expected == [
        (event["output"], event["agent_ws_id"])
        for event in settled
        if event["type"] == "tool_result"
        and event.get("accepted")
        # A step of a sub-agent stands below the call that ran it.
        and "parent_call_id" not in event
    ]

    steps = _history(node, ids["C"])
    assert [row["role"] for row in steps] == ["user", "assistant", "tool", "assistant"]
    refused = node.post(ids["C"], "open")
    assert (refused.status_code, refused.json()["code"]) == (409, "sub_agent_finished")
    assert node.get(ids["C"]).json()["code"] == "sub_agent_finished"


def test_a_fork_names_them_too_until_they_go_with_the_original(node: Node) -> None:
    node.model.script = by_prompt(
        {"go": [hand_on("C: the part"), "all done"], "C:": ["C's answer"]}
    )
    chat = node.chat()
    node.ask(chat)
    (agent,) = node.sub_agents()
    made = node.client.post(
        "/v1/api/workstreams/new", json={"resume_ws": chat.id}, headers=headers()
    ).json()
    assert _named(_history(node, made["ws_id"])) == [("C's answer", agent["ws_id"])]

    node.end(chat, "delete")
    assert _named(_history(node, made["ws_id"])) == [("C's answer", agent["ws_id"])]
    gone = node.get(agent["ws_id"], "history?limit=500")
    assert (gone.status_code, gone.json()["error"]) == (404, "Workstream not found")


def test_a_copy_of_a_sub_agent_is_a_conversation_like_any_other(node: Node) -> None:
    node.model.script = by_prompt(
        {"go": [hand_on("C: the part"), "all done"], "C:": ["C's answer", "C goes on"]}
    )
    chat = node.chat()
    node.ask(chat)
    (agent,) = node.sub_agents()
    made = node.client.post(
        "/v1/api/workstreams/new",
        json={"resume_ws": agent["ws_id"], "resume_ws_exact": True},
        headers=headers(),
    ).json()
    copy = node.manager.get(made["ws_id"])
    assert copy is not None
    assert (copy.parent_ws_id, copy.is_sub_agent) == (None, False)
    assert made["ws_id"] in [row["ws_id"] for row in node.dashboard()]
    assert node.ask(copy, "and now?") == "C goes on"
