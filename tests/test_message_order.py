"""What a person sends while the agent works reaches the model in the order they sent it.

A message sent while tools run goes in with the results, as an operator turn.  A comment typed with an
approval is a user turn behind the results, and takes the messages around it along.  The Messages API
takes no system message right before a user turn, so there an operator turn can have to move.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import anthropic
import httpx2
import openai
import pytest

from tests._session_helpers import NullUI, replace_session_lane, scripted_session
from tests.test_turn_clock import _preparer
from turnstone.core.compaction import SummaryResult
from turnstone.core.trajectory import dicts_from_turns
from turnstone.core.workstream import WorkstreamKind

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from turnstone.core.session import ChatSession

    Lane = tuple[str, bool]

# Each wire format, and whether the model takes system messages within the conversation.  Without
# them operator turns are folded into the turn before.
LANES = [
    ("openai-compatible", False),
    ("openai", True),
    ("anthropic-compatible", False),
    ("anthropic-compatible", True),
]


class _UI(NullUI):
    """Approves every call, with *comment*; *on_approval* and *on_state* see it happen."""

    comment: str | None = None
    on_approval: Callable[[], Any] = staticmethod(lambda: None)
    on_state: Callable[[str], Any] = staticmethod(lambda _state: None)

    def approve_tools(self, items: list[dict[str, Any]]) -> tuple[bool, str | None]:
        self.on_approval()
        return True, self.comment

    def on_state_change(self, state: str) -> None:
        self.on_state(state)


@pytest.fixture(params=LANES, ids=lambda lane: f"{lane[0]}{'-native' if lane[1] else ''}")
def lane(request: pytest.FixtureRequest) -> Lane:
    return request.param  # type: ignore[no-any-return]


@contextlib.contextmanager
def _conversation(
    lane: Lane, *replies: Any, ui: _UI, while_it_runs: str
) -> Iterator[tuple[ChatSession, list[dict[str, Any]]]]:
    """A session whose first reply calls a tool, while which the person sends *while_it_runs*."""
    family, native = lane
    with scripted_session(WorkstreamKind.INTERACTIVE, ["tool", *replies], family=family, ui=ui) as (
        session,
        _,
        requests,
    ):
        capabilities = dataclasses.replace(
            session._get_capabilities(), supports_mid_conversation_system=native
        )
        replace_session_lane(session, capabilities=capabilities)
        call = _preparer(lambda _call_id: session.queue_message(while_it_runs), needs_approval=True)
        with patch.object(session, "_prepare_tool_for_principal", side_effect=call):
            yield session, requests


def _refused(why: str = "backend cannot serve this request") -> httpx2.Response:
    error = {"type": "invalid_request_error", "message": why}
    return httpx2.Response(400, json={"type": "error", "error": error})


def _in_order(request: dict[str, Any], *messages: str) -> bool:
    """Whether *request* holds each of *messages* once, in this order."""
    sent = json.dumps(request["input" if "input" in request else "messages"])
    assert [sent.count(message) for message in messages] == [1] * len(messages), sent
    places = [sent.index(message) for message in messages]
    return places == sorted(places)


ASK, APPROVE, RETRACT = "Run the checks.", "Looks good, deploy it.", "Wait, do not deploy."


def test_a_message_sent_while_tools_ran_stays_ahead_of_the_next_when_the_request_failed(
    tmp_db: str, lane: Lane
) -> None:
    with _conversation(lane, _refused(), "answer", ui=_UI(), while_it_runs=APPROVE) as (
        session,
        requests,
    ):
        with pytest.raises((anthropic.BadRequestError, openai.BadRequestError)):
            session.send(ASK)
        session.send(RETRACT)
    assert _in_order(requests[1], ASK, APPROVE)
    assert _in_order(requests[2], ASK, APPROVE, RETRACT)
    if lane == ("anthropic-compatible", True):
        # An operator turn as long as no user turn follows it.
        assert requests[1]["messages"][-1]["role"] == "system"


def test_a_message_sent_while_tools_ran_stays_ahead_of_the_next_after_a_stop(
    tmp_db: str, lane: Lane
) -> None:
    ui = _UI()
    with _conversation(lane, "answer", ui=ui, while_it_runs=APPROVE) as (session, requests):
        thinking = []

        def stop_before_the_reply(state: str) -> None:
            thinking.append(state == "thinking")
            if sum(thinking) == 2:
                session.cancel()

        ui.on_state = stop_before_the_reply
        session.send(ASK)
        session.send(RETRACT)
    assert _in_order(requests[1], ASK, APPROVE, RETRACT)


def test_a_message_sent_during_a_compaction_stays_ahead_of_the_next_when_the_request_failed(
    tmp_db: str, lane: Lane
) -> None:
    replies = (_refused("prompt is too long"), _refused(), "answer")
    with _conversation(lane, *replies, ui=_UI(), while_it_runs="Use staging.") as (
        session,
        requests,
    ):

        def summarize(*_args: Any) -> SummaryResult:
            session.queue_message(APPROVE)
            return SummaryResult(text="The checks ran.", producer=None)

        with (
            patch.object(session._compaction_engine, "summarize_blocks", side_effect=summarize),
            pytest.raises((anthropic.BadRequestError, openai.BadRequestError)),
        ):
            session.send(ASK)
        session.send(RETRACT)
    assert _in_order(requests[2], ASK, "Use staging.", APPROVE)
    assert _in_order(requests[3], ASK, "Use staging.", APPROVE, RETRACT)


BEFORE, COMMENT, STOP = "Use staging.", "Forget staging, use production.", "Stop, wrong host."


def _approved_with_a_comment(ui: _UI, session: ChatSession) -> None:
    ui.comment = COMMENT
    ui.on_approval = lambda: session.queue_message(BEFORE)


def test_a_comment_on_an_approval_keeps_its_place_among_the_messages(
    tmp_db: str, lane: Lane
) -> None:
    ui = _UI()
    with _conversation(lane, "answer", ui=ui, while_it_runs=STOP) as (session, requests):
        _approved_with_a_comment(ui, session)
        session.send("Copy the files.")
        turns = dicts_from_turns(session.messages)
    assert _in_order(requests[1], BEFORE, COMMENT, STOP)
    assert [turn["role"] for turn in turns] == ["user", "assistant", "tool", "user", "assistant"]
    assert turns[3]["content"] == f"{BEFORE}\n\n{COMMENT}\n\n{STOP}"


def test_retry_sends_the_messages_around_a_comment_again(tmp_db: str, lane: Lane) -> None:
    ui = _UI()
    with _conversation(lane, "answer", "answer", ui=ui, while_it_runs=STOP) as (session, requests):
        _approved_with_a_comment(ui, session)
        session.send("Copy the files.")
        again = session.retry()
        assert again is not None
        session.send(again)
    assert _in_order(requests[2], BEFORE, COMMENT, STOP)
