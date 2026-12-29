"""A sub-agent's question in Discord and Slack: the conversation's own, and a line that says who asks.

The question comes from a real node (``_sub_agent_node.py``), and the answer goes back to it.  How a
question shows its calls is in ``test_channel_discord.py`` and ``test_channel_slack.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests._channel_markup import MADE_UP_TOKEN, unescape
from tests._sub_agent_node import by_prompt, call, hand_on, nodes
from turnstone.channels._formatter import format_approval_request
from turnstone.sdk.events import ApproveRequestEvent, ServerEvent

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests._sub_agent_node import Node
    from turnstone.core.workstream import Workstream

discord = pytest.importorskip("discord")
pytest.importorskip("slack_bolt")

WARNING = "\U0001f7e0 Approve runs the unredacted call.\n"


@pytest.fixture
def node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Node]:
    with nodes(storage_backend, monkeypatch) as make:
        yield make()


def _answering(node: Node, chat: Workstream) -> AsyncMock:
    """The gateway's way to the node."""

    async def send_approval(
        ws_id: str, correlation_id: str, approved: bool, always: bool = False
    ) -> None:
        body = {"approved": approved, "always": always, "cycle_id": correlation_id}
        assert ws_id == chat.id
        assert node.post(ws_id, "approve", body).status_code == 200

    return AsyncMock(side_effect=send_approval)


def _in_slack(node: Node, chat: Workstream, event: ServerEvent) -> str:
    """Post the question in *event*, press Approve, and return what the message says."""
    from tests.test_channel_slack import _make_bot, _run
    from turnstone.channels.slack.routes import SlackRoute

    bot, router, client = _make_bot()
    router.send_approval = _answering(node, chat)
    route = SlackRoute(channel="C1", user_id="U1", thread_ts="1.2")
    _run(bot._on_ws_event(chat.id, route, event))  # type: ignore[attr-defined]
    section, actions = client.chat_postMessage.call_args[1]["blocks"]
    pressed = {
        "actions": [actions["elements"][0]],
        "user": {"id": "U1"},
        "container": {"channel_id": "C1", "message_ts": "1234567890.000100"},
    }
    _run(bot._resolve_approval(AsyncMock(), pressed, approved=True))  # type: ignore[attr-defined]
    return str(section["text"]["text"])


def _in_discord(node: Node, chat: Workstream, event: ServerEvent) -> str:
    from tests.test_channel_discord import (
        TestApprovalVerdictDisplay,
        _make_view_interaction,
        _run,
    )
    from turnstone.channels.discord.views import ApprovalView

    bot = TestApprovalVerdictDisplay()._make_bot()
    bot.storage = MagicMock()
    bot.storage.get_channel_route_by_ws.return_value = {"channel_user_id": "42"}
    bot.router.resolve_user = AsyncMock(return_value="alice")
    bot.router.send_approval = _answering(node, chat)
    thread = AsyncMock()
    _run(bot._on_ws_event(chat.id, thread, event))
    embed = thread.send.call_args[1]["embed"]
    pressed = _make_view_interaction(user_id=42, footer=embed.footer.text)
    pressed.message.edit = AsyncMock()
    _run(ApprovalView(bot)._handle(pressed, approved=True, always=False))
    return unescape(embed.description)


@pytest.mark.parametrize("ask_in", [_in_slack, _in_discord])
@pytest.mark.parametrize("level", [1, 2])
def test_it_says_who_asks_and_the_answer_runs_the_whole_command(
    node: Node, ask_in: Any, level: int
) -> None:
    command = f"echo first {'x' * 100}\necho {MADE_UP_TOKEN}\necho last"
    asks = [call("bash", command=command), lambda asked: asked.last_result]
    hands_on = [hand_on("G: `check` the *disk*"), lambda asked: asked.last_result]
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part" if level == 2 else "G: `check` the *disk*"), "done"],
            "C:": hands_on,
            "G:": asks,
        }
    )
    chat = node.chat(approve=["task_agent"])
    live = chat.ui._register_listener()
    node.send(chat)
    node.cards(chat)
    events = [live.get_nowait() for _ in range(live.qsize())]
    [asked] = [event for event in events if event["type"] == "approve_request"]
    event = ServerEvent.from_dict(asked)
    assert isinstance(event, ApproveRequestEvent)

    shown = ask_in(node, chat, event)
    node.finish(chat)

    assert shown.startswith(WARNING)
    assert "Asked by a sub-agent: `G: 'check' the *disk*`\n" in shown
    assert "`bash` (redacted)" in shown and MADE_UP_TOKEN not in shown
    assert "x" * 100 in shown and "echo last" in shown
    [ran] = [request.last_result for request in node.model.of("G:") if request.replies]
    assert ran.startswith(f"first {'x' * 100}\n") and ran.endswith("last")


def test_only_a_sub_agents_question_says_who_asks() -> None:
    item = {"func_name": "bash", "header": "⚙ bash: ls", "needs_approval": True}

    assert "sub-agent" not in format_approval_request([item])
    assert "Asked by a sub-agent: `x' [U+202E]y`" in format_approval_request(
        [item], asked_by="x` \u202ey"
    )


def test_a_long_question_with_its_asker_fits_the_card() -> None:
    items = [
        {"func_name": "bash", "header": f"⚙ bash: {'`' * 3000}", "needs_approval": True}
        for _ in range(60)
    ]

    assert len(format_approval_request(items, asked_by="|" * 200)) <= 4096
