"""The row of a call that ran a sub-agent names it, wherever the row goes.

A page opens a sub-agent, and reads its steps, by this id.  The call's own id can't stand in for
it: some servers number the calls of every reply from ``call_0``.
"""

from __future__ import annotations

import json
import queue
from typing import Any
from unittest.mock import patch

import pytest

from tests._session_helpers import make_registered_session, make_result
from tests._sub_agents import save_call, save_result
from turnstone.core import session as session_module
from turnstone.core.history_decoration import project_history_messages
from turnstone.core.storage import get_storage
from turnstone.core.trajectory import Role, Turn, turn_from_dict, turn_to_dict
from turnstone.sdk.events import ServerEvent
from turnstone.server import WebUI

AGENT = "a" * 32
CALL = {
    "id": "call_0",
    "type": "function",
    "function": {"name": "task_agent", "arguments": json.dumps({"prompt": "look into it"})},
}


def _row(**extra: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": "call_0", "content": "done", **extra}


def test_a_turn_keeps_the_id_of_its_sub_agent() -> None:
    turn = turn_from_dict(_row(_agent_ws_id=AGENT))

    assert turn.agent_ws_id == AGENT
    assert turn_to_dict(turn)["_agent_ws_id"] == AGENT
    # Any other call has none, and says nothing about it.
    assert turn_from_dict(_row()).agent_ws_id == ""
    assert "_agent_ws_id" not in turn_to_dict(turn_from_dict(_row()))


def test_a_stored_id_that_is_no_text_reads_as_none() -> None:
    turn = Turn.tool("call_0", "done")
    turn.meta.extra["agent_ws_id"] = {"not": "an id"}

    assert turn.agent_ws_id == ""


def test_the_id_survives_a_reload_and_a_fork(storage_backend: Any) -> None:
    """In a fork, the sub-agents are still those of the conversation it was made from."""
    db = storage_backend
    db.register_workstream("chat", user_id="u1")
    db.register_workstream("copy", user_id="u1", state="creating", fork_reservation_token="t")
    db.save_message("chat", "user", "go")
    save_call(db, "chat", "call_0", "call_1")
    # A row with nothing else in its envelope must not end up as display metadata.
    db.save_message(
        "chat",
        "tool",
        "done",
        tool_name="task_agent",
        tool_call_id="call_0",
        meta=json.dumps({"agent_ws_id": AGENT}),
    )
    save_result(db, "chat", "call_1")

    db.clone_workstream("chat", "copy", principal_id="u1")

    for ws_id in ("chat", "copy"):
        turns = [t for t in db.load_message_turns(ws_id) if t.role is Role.TOOL]
        assert [t.agent_ws_id for t in turns] == [AGENT, ""], ws_id
        assert "source_meta" not in turns[0].meta.extra
        rows = [m for m in db.load_messages(ws_id, repair=False) if m["role"] == "tool"]
        assert [m.get("_agent_ws_id") for m in rows] == [AGENT, None], ws_id


def test_history_names_the_sub_agent_on_the_calls_result() -> None:
    linked, plain = project_history_messages([_row(_agent_ws_id=AGENT), _row()])

    assert linked["agent_ws_id"] == AGENT
    assert "agent_ws_id" not in plain
    assert "_agent_ws_id" not in linked


# -- a turn that runs one ------------------------------------------------------


def _drain(listener: queue.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    events = []
    while True:
        try:
            events.append(listener.get_nowait())
        except queue.Empty:
            return [e for e in events if e["type"] == "tool_result"]


@pytest.fixture
def session(tmp_db: Any) -> Any:
    session = make_registered_session(ws_id="c" * 32, user_id="u1", ui=WebUI(ws_id="c" * 32))
    session._title_generated = True
    return session


def _stored_result(session: Any) -> Turn:
    [row] = [t for t in get_storage().load_message_turns(session.ws_id) if t.role is Role.TOOL]
    return row


def test_the_settled_result_and_the_stored_row_name_it(session: Any) -> None:
    listener = session.ui._register_listener()

    def execute(*_args: Any, **_kwargs: Any) -> tuple[list[tuple[str, str]], None]:
        session.ui.on_tool_result("call_0", "task_agent", "done")
        return [("call_0", "done")], None

    def with_its_sub_agent(message: dict[str, Any]) -> Turn:
        # What the runner does to the message of the call's result.
        if message["role"] == "tool":
            message["_agent_ws_id"] = AGENT
        return turn_from_dict(message)

    with (
        patch.object(
            session,
            "_stream_response",
            side_effect=[make_result("", tool_calls=[CALL]), make_result("all done")],
        ),
        patch.object(session, "_execute_tools", side_effect=execute),
        patch.object(session_module, "turn_from_dict", with_its_sub_agent),
    ):
        session.send("go")

    [_receipt, settled] = _drain(listener)
    assert (settled["accepted"], settled["call_id"]) == (True, "call_0")
    assert settled["agent_ws_id"] == AGENT
    assert _stored_result(session).agent_ws_id == AGENT


def test_a_stopped_calls_result_names_it_too(session: Any) -> None:
    """The conversation was stopped while the sub-agent ran.  Its steps are still there to read."""
    listener = session.ui._register_listener()
    session.messages.append(
        turn_from_dict({"role": "assistant", "content": "", "tool_calls": [CALL]})
    )
    session._msg_tokens.append(1)
    make_result_turn = Turn.tool

    def of_a_sub_agent(*args: Any, **kwargs: Any) -> Turn:
        turn = make_result_turn(*args, **kwargs)
        turn.meta.extra["agent_ws_id"] = AGENT
        return turn

    with patch.object(Turn, "tool", of_a_sub_agent):
        session._synthesize_cancelled_results("Cancelled by user.", stopped=True)

    settled = _drain(listener)[-1]
    assert settled["agent_ws_id"] == AGENT
    assert _stored_result(session).agent_ws_id == AGENT


def test_an_ordinary_result_says_nothing_of_a_sub_agent(session: Any) -> None:
    listener = session.ui._register_listener()

    session.ui.on_tool_turn_accepted("call_0", "bash", "ok")

    [settled] = _drain(listener)
    assert "agent_ws_id" not in settled
    assert session_module._tool_turn_meta(None) is None


# -- the SDK -------------------------------------------------------------------


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tool_pending", "items": []},
        {"type": "tool_info", "items": []},
        {"type": "tool_output_chunk", "call_id": "x", "chunk": "line"},
        {"type": "tool_result", "call_id": "x", "name": "bash", "output": "ok"},
        {"type": "output_warning", "call_id": "x", "risk_level": "high"},
        {"type": "approve_request", "items": [], "cycle_id": "1"},
        {"type": "approval_resolved", "approved": True, "cycle_id": "1"},
        {"type": "intent_verdict", "call_id": "x"},
        {"type": "agent_context", "parent_call_id": "task", "prompt_tokens": 1},
        {"type": "compaction", "target": "task_agent", "phase": "start"},
    ],
    ids=lambda event: event["type"],
)
def test_the_sdk_says_which_sub_agent_an_event_is_about(event: dict[str, Any]) -> None:
    assert ServerEvent.from_dict({**event, "agent_ws_id": AGENT}).agent_ws_id == AGENT  # type: ignore[attr-defined]
    assert ServerEvent.from_dict(event).agent_ws_id == ""  # type: ignore[attr-defined]
