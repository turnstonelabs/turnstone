"""A running sub-agent asks in its own session, and the levels above see it and can answer.

Each level here is a real session behind a real web UI, linked as the runner links them:
P is the conversation, C its sub-agent, G the sub-agent of C.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._replay_helpers import make_replay_mocks
from tests._session_helpers import log_has_field, make_session
from tests._sub_agents import PATIENCE
from turnstone.core.auth import AuthResult
from turnstone.core.personas import PersonaSnapshot
from turnstone.core.session_routes import (
    SessionEndpointConfig,
    make_approve_handler,
    make_detail_handler,
)
from turnstone.core.session_ui_base import CrossPrincipalApprovalError
from turnstone.core.workstream import Workstream
from turnstone.server import (
    SubAgentWebUI,
    WebUI,
    _capture_cancel_forensics,
    _interactive_events_replay,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from turnstone.core.session import ChatSession
    from turnstone.core.session_ui_base import SessionUIBase


MCP_TOOL = "mcp__docs__read"


def _persona(*tools: str, mcp: bool = True) -> PersonaSnapshot:
    """A persona with just *tools*, or with every tool when none is named."""
    return PersonaSnapshot("test", "", frozenset(tools) if tools else None, mcp, True)


LIMITED = _persona("read_file", "search", "task_agent")


def _mcp_client(*tools: str, resources: int = 1, prompts: int = 1) -> MagicMock:
    client = MagicMock()
    client.get_tools.return_value = [
        {
            "type": "function",
            "function": {"name": name, "description": name, "parameters": {"type": "object"}},
        }
        for name in tools
    ]
    client.get_resources.return_value = []
    client.get_prompts.return_value = []
    client.resource_count_for_user.return_value = resources
    client.prompt_count_for_user.return_value = prompts
    return client


def _call(call_id: str, tool: str = "bash", *, verdict: str = "", who: str = "") -> dict[str, Any]:
    """A prepared tool call, as a session hands it to its gate."""
    item: dict[str, Any] = {
        "call_id": call_id,
        "func_name": tool,
        "approval_label": tool,
        "header": f"⚙ {tool}",
        "preview": f"    run {call_id}",
        "needs_approval": True,
        "_principal_id": who,
    }
    if verdict:
        item["_heuristic_verdict"] = {
            "verdict_id": f"h-{call_id}",
            "call_id": call_id,
            "recommendation": verdict,
            "risk_level": "medium",
            "confidence": 0.5,
            "tier": "heuristic",
        }
    return item


class _Gate:
    """One session's turn at its gate, on a thread of its own."""

    def __init__(self, ui: SessionUIBase, items: list[dict[str, Any]]) -> None:
        self.ui, self.items = ui, items
        self.answer: tuple[bool, str | None] | None = None
        self.cycle_id = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self.answer = self.ui.approve_tools(self.items)

    def open(self) -> bool:
        return self._thread.is_alive()

    def wait(self) -> tuple[bool, str | None]:
        self._thread.join(PATIENCE)
        assert self.answer is not None, "the gate never got an answer"
        return self.answer


class _Conversation:
    """The levels of one conversation, and the gates waiting on them."""

    def __init__(self) -> None:
        # A UI holds its session weakly.
        self.sessions: dict[str, ChatSession] = {}
        self.holds: dict[str, list[str | None]] = {}
        self._gates: list[_Gate] = []

    def workstream(
        self,
        ws_id: str,
        *,
        above: WebUI | None = None,
        call_id: str = "task",
        persona: PersonaSnapshot | None = None,
        mcp_client: Any = None,
    ) -> Any:
        ui = (WebUI if above is None else SubAgentWebUI)(ws_id=ws_id)
        ui._APPROVAL_WAIT_TIMEOUT = PATIENCE  # an answer that never comes fails the test
        self.sessions[ws_id] = make_session(
            ui=ui, ws_id=ws_id, persona_snapshot=persona, mcp_client=mcp_client
        )
        if above is not None:
            self.holds[ws_id] = []
            ui.attach(above, call_id, hold=self.holds[ws_id].append, name=f"task of {ws_id[0]}")
        return ui

    def ask(self, ui: SessionUIBase, *items: dict[str, Any]) -> _Gate:
        """Open a question on *ui* and wait until it stands there."""
        before = len(ui.pending_approval_cards())
        gate = self.start(ui, *items)
        _until(lambda: len(ui.pending_approval_cards()) > before)
        [cycle] = [c for c in list(ui._approval_cycles.values()) if c.items is gate.items]
        # The card is on every stream once its publication is over.
        assert cycle.publication_done.wait(PATIENCE)
        gate.cycle_id = cycle.cycle_id
        return gate

    def start(self, ui: SessionUIBase, *items: dict[str, Any]) -> _Gate:
        gate = _Gate(ui, list(items))
        self._gates.append(gate)
        return gate

    def close(self) -> None:
        for gate in self._gates:
            while gate.open():
                gate.ui.resolve_all_approvals(False, "test over")
                time.sleep(0.002)


def _until(condition: Callable[[], Any]) -> None:
    deadline = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < deadline, "the expected state never came"
        time.sleep(0.002)


@pytest.fixture
def conversation(storage_backend: Any) -> Iterator[_Conversation]:
    WebUI._global_queue = queue.Queue()
    levels = _Conversation()
    try:
        yield levels
    finally:
        levels.close()
        WebUI._global_queue = None


@pytest.fixture
def three_levels(conversation: _Conversation) -> tuple[Any, Any, Any]:
    p = conversation.workstream("p" * 32)
    c = conversation.workstream("c" * 32, above=p, call_id="task-c")
    g = conversation.workstream("g" * 32, above=c, call_id="task-g")
    return p, c, g


def _events(stream: queue.Queue[dict[str, Any]], *kinds: str) -> list[dict[str, Any]]:
    """What came on *stream* so far, only *kinds* when some are named."""
    out = []
    while True:
        try:
            event = stream.get_nowait()
        except queue.Empty:
            return out
        if not kinds or event["type"] in kinds:
            out.append(event)


def _shown_id(ui: SessionUIBase, cycle_id: str) -> str:
    """The call id that *ui*'s stream shows on the question *cycle_id*."""
    [card] = [c for c in ui.pending_approval_cards() if c["cycle_id"] == cycle_id]
    return str(card["items"][0]["call_id"])


def _only_question(ui: SessionUIBase) -> str:
    [cycle] = ui._approval_cycles.values()
    return cycle.cycle_id


def _cycle_of(gate: _Gate) -> str:
    """The question that *gate* asked, whether it still waits or not."""
    assert gate.cycle_id
    return gate.cycle_id


# -- decision 1: which approvals given above cover a sub-agent's calls -------------------------


def _count_questions(
    levels: _Conversation,
    top: WebUI,
    asking: SessionUIBase,
    batches: list[list[dict[str, Any]]],
) -> int:
    """Run *batches* one after another at *asking*, answering at *top*.

    Returns how often a person was asked.
    """
    asked = 0
    for batch in batches:
        gate = levels.start(asking, *batch)
        deadline = time.monotonic() + PATIENCE
        while gate.open():
            assert time.monotonic() < deadline, "it waits, and nobody at the top can see it"
            for card in top.pending_approval_cards():
                asked += top.resolve_approval(True, cycle_id=card["cycle_id"]) == card["cycle_id"]
            time.sleep(0.002)
        assert gate.wait() == (True, None)
    return asked


@pytest.mark.parametrize("given_at", [0, 1], ids=["conversation", "in-between"])
def test_approve_everything_covers_what_is_below_whatever_that_one_has(
    conversation: _Conversation, given_at: int
) -> None:
    """Also tools that the conversation lacks, which the card of the call names."""
    client = _mcp_client(MCP_TOOL)
    top = conversation.workstream("0" * 32, persona=_persona("task_agent", mcp=False))
    middle = conversation.workstream("1" * 32, above=top, persona=LIMITED)
    lowest = conversation.workstream("2" * 32, above=middle, mcp_client=client)
    [top, middle][given_at].auto_approve = True

    batches = [[_call("call_0"), _call("call_1", "write_file")], [_call("call_2", MCP_TOOL)]]
    assert _count_questions(conversation, top, lowest, batches) == 0


def test_an_approval_from_above_says_where_it_came_from(conversation: _Conversation) -> None:
    top = conversation.workstream("a" * 32)
    below = conversation.workstream("b" * 32, above=top)
    top.auto_approve_tools = {"bash", "write_file"}
    top._auto_approve_tools_source = {"bash": "skill"}
    reasons = {}
    for tool, change in (
        ("bash", None),
        ("write_file", None),
        ("edit_file", lambda: setattr(top, "auto_approve", True)),
        ("web_fetch", lambda: (setattr(top, "auto_approve", False), top.grant_unattended())),
    ):
        if change is not None:
            change()
        item = _call(f"call-{tool}", tool)
        assert below.approve_tools([item]) == (True, None)
        reasons[tool] = item["auto_approve_reason"]

    assert reasons == {
        "bash": "skill",
        "write_file": "auto_approve_tools",
        "edit_file": "blanket",
        "web_fetch": "unattended_watch",
    }


def test_what_ran_unasked_below_is_listed_above(three_levels: tuple[Any, Any, Any]) -> None:
    """The coordinator's tree says there which calls went past the prompt, and no list has the
    sub-agents themselves."""
    p, c, g = three_levels
    p.auto_approve_tools = {"bash"}
    p._auto_approve_tools_source = {"bash": "always"}
    stream = p._register_listener()

    assert g.approve_tools([_call("call_0")]) == (True, None)
    assert c.approve_tools([_call("call_0")]) == (True, None)
    assert p.approve_tools([_call("call_0")]) == (True, None)

    listed = p.serialize_recent_auto_approvals()
    assert [(e["func_name"], e["auto_approve_reason"]) for e in listed] == [("bash", "always")] * 3
    [_pending, info, *_own] = _events(stream, "tool_pending", "tool_info")
    # Equal ids at three levels, as from a server that numbers the calls of every reply.
    shown = info["items"][0]["call_id"]
    assert [e["call_id"] for e in listed] == ["gggggggg:1::call_0", shown, "call_0"]
    for _ in range(20):
        g.approve_tools([_call("call_0")])
    assert len(p.serialize_recent_auto_approvals()) == p._RECENT_AUTO_APPROVALS_MAX


def test_a_person_in_a_sub_agents_tab_ends_the_unattended_grant_above(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    assert p.grant_unattended()
    assert _count_questions(conversation, p, g, [[_call("call_0")]]) == 0

    g._register_listener()

    assert p.client_seen()
    assert c.client_seen()
    assert _count_questions(conversation, p, g, [[_call("call_1")]]) == 1


# -- answering ---------------------------------------------------------------------------------


@pytest.mark.parametrize("selector", ["cycle_id", "call_id", "none"])
@pytest.mark.parametrize("answered_at", [0, 1, 2], ids=["conversation", "parent", "own"])
def test_a_question_is_answered_once_at_whichever_level(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation, answered_at: int, selector: str
) -> None:
    streams = [ui._register_listener() for ui in three_levels]
    gate = conversation.ask(three_levels[2], _call("call_0"))
    cycle_id = _only_question(three_levels[2])
    shown = [_shown_id(ui, cycle_id) for ui in three_levels]

    def answer(level: int, approved: bool) -> str | None:
        chosen = {"cycle_id": {"cycle_id": cycle_id}, "call_id": {"call_id": shown[level]}}
        return three_levels[level].resolve_approval(
            approved, f"from {level}", **chosen.get(selector, {})
        )

    assert answer(answered_at, True) == cycle_id
    assert [answer(level, False) for level in range(3)] == [None, None, None]
    assert gate.wait() == (True, f"from {answered_at}")

    assert len({*shown}) == 3
    for ui, stream, call_id in zip(three_levels, streams, shown, strict=True):
        asked, resolved = _events(stream, "approve_request", "approval_resolved")
        assert (asked["cycle_id"], resolved["cycle_id"]) == (cycle_id, cycle_id)
        assert [item["call_id"] for item in asked["items"]] == [call_id]
        assert resolved["call_ids"] == [call_id]
        assert (asked["ws_id"], resolved["ws_id"]) == (ui.ws_id, ui.ws_id)
        assert resolved["approved"] is True
        assert ui.pending_approval_cards() == []


def test_of_two_answers_at_the_same_moment_one_counts(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """A yes in the conversation and a no in the sub-agent's tab, both past the look for the
    question before either is taken."""
    p, _c, g = three_levels
    stream = p._register_listener()
    gate = conversation.ask(g, _call("call_0"))
    [cycle] = g._approval_cycles.values()
    cycle.publication_done.clear()
    said: dict[bool, str | None] = {}

    def answer(ui: Any, approved: bool) -> None:
        said[approved] = ui.resolve_approval(approved, cycle_id=gate.cycle_id)

    threads = [threading.Thread(target=answer, args=pair) for pair in ((p, True), (g, False))]
    for thread in threads:
        thread.start()
    _until(lambda: g._active_approval_admissions == 2)
    cycle.publication_done.set()
    for thread in threads:
        thread.join(PATIENCE)

    [counted] = [approved for approved, cycle_id in said.items() if cycle_id]
    assert [e["approved"] for e in _events(stream, "approval_resolved")] == [counted]
    assert gate.wait()[0] is counted


def test_an_id_of_another_sub_agent_matches_nothing(
    conversation: _Conversation, three_levels: tuple[Any, Any, Any]
) -> None:
    """Not even the oldest question, which is what an answer that names no question gets."""
    p, c, g = three_levels
    sibling = conversation.workstream("d" * 32, above=p, call_id="task-d")
    waits = {ui: conversation.ask(ui, _call("call_0")) for ui in (sibling, c, g)}
    cycles = {ui: _only_question(ui) for ui in waits}
    # What each level must not find: the names other streams use, and other levels' questions.
    foreign: list[tuple[Any, dict[str, str]]] = [
        (p, {"call_id": "call_0"}),
        (p, {"call_id": _shown_id(c, cycles[g])}),
        (c, {"call_id": _shown_id(p, cycles[c])}),
        (c, {"call_id": _shown_id(p, cycles[sibling])}),
        (c, {"cycle_id": cycles[sibling]}),
        (g, {"cycle_id": cycles[c]}),
        (g, {"cycle_id": cycles[sibling]}),
        (sibling, {"cycle_id": cycles[g]}),
        (sibling, {"cycle_id": cycles[c]}),
    ]

    for ui, selector in foreign:
        assert ui.find_approval_cycle(**selector) is None, selector
        assert ui.resolve_approval(True, **selector) is None, selector

    assert all(gate.open() for gate in waits.values())


def test_an_id_of_an_earlier_question_matches_nothing(
    conversation: _Conversation, three_levels: tuple[Any, Any, Any]
) -> None:
    """A server that numbers every reply's calls from ``call_0`` sends the same id again."""
    p, _c, g = three_levels
    first = conversation.ask(g, _call("call_0"))
    first_cycle = _only_question(g)
    first_id = _shown_id(p, first_cycle)
    assert p.resolve_approval(True, call_id=first_id) == first_cycle
    first.wait()
    second = conversation.ask(g, _call("call_0"))

    assert p.resolve_approval(True, call_id=first_id) is None
    assert p.resolve_approval(True, cycle_id=first_cycle) is None

    assert second.open()
    assert _shown_id(p, _only_question(g)) != first_id


@pytest.mark.parametrize("first", [0, 1])
def test_two_sub_agents_with_equal_call_ids_never_get_each_others_answer(
    conversation: _Conversation, first: int
) -> None:
    p = conversation.workstream("a" * 32)
    pair = [conversation.workstream(ws_id * 32, above=p, call_id=f"task-{ws_id}") for ws_id in "bc"]
    gates = [conversation.ask(ui, _call("call_0"), _call("call_1")) for ui in pair]
    shown = [_shown_id(p, _only_question(ui)) for ui in pair]
    assert shown[0] != shown[1]

    assert p.resolve_approval(True, "yes", call_id=shown[first]) == _only_question(pair[first])
    assert gates[first].wait() == (True, "yes")
    assert gates[1 - first].open()

    assert p.resolve_approval(False, "no", call_id=shown[1 - first]) is not None
    assert gates[1 - first].wait() == (False, "no")


def test_an_answer_that_names_no_question_goes_to_the_oldest_of_all_levels(
    conversation: _Conversation, three_levels: tuple[Any, Any, Any]
) -> None:
    p, c, g = three_levels
    late_sibling = conversation.workstream("d" * 32, above=p, call_id="task-d")
    order = [late_sibling, g, p, c]
    gates = {}
    for ui in order:
        gates[ui] = conversation.ask(ui, _call("call_0"))
    expected = [_only_question(ui) for ui in order]

    assert [card["cycle_id"] for card in p.pending_approval_cards()] == expected
    assert [d["cycle_id"] for d in p.serialize_pending_approval_details()] == expected
    assert p.find_approval_cycle()["cycle_id"] == expected[0]
    assert [p.resolve_approval(True) for _ in order] == expected


class _SignedIn(BaseHTTPMiddleware):
    async def dispatch(self, request: Any, call_next: Any) -> Any:
        scopes = frozenset({"read", "write", "approve", "tools.approve"})
        request.state.auth_result = AuthResult(
            user_id=request.headers["x-user"],
            scopes=scopes,
            token_source="config",
            permissions=scopes,
        )
        return await call_next(request)


def _node(*levels: Any) -> TestClient:
    """The approve and detail routes over the workstreams of one conversation."""
    loaded = {ui.ws_id: Workstream(id=ui.ws_id, name="w", ui=ui) for ui in levels}
    manager = MagicMock()
    manager.get.side_effect = loaded.get
    manager.loaded.side_effect = loaded.get
    cfg = SessionEndpointConfig(
        permission_gate=None,
        manager_lookup=lambda _request: (manager, None),
        tenant_check=None,
        not_found_label="Workstream not found",
        audit_action_prefix="workstream",
    )
    approve = Route("/{ws_id}/approve", make_approve_handler(cfg), methods=["POST"])
    detail = Route("/{ws_id}", make_detail_handler(cfg), methods=["GET"])
    return TestClient(Starlette(routes=[approve, detail], middleware=[Middleware(_SignedIn)]))


def test_the_routes_show_and_answer_a_question_two_levels_down(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    client = _node(*three_levels)
    first = conversation.ask(g, _call("call_0", who="u1"))
    first_id = _shown_id(p, _only_question(g))

    def post(ui: Any, who: str = "u1", **body: Any) -> Any:
        return client.post(f"/{ui.ws_id}/approve", json=body, headers={"x-user": who})

    page = client.get(f"/{p.ws_id}", headers={"x-user": "u1"}).json()
    assert page["pending_approval"] is True
    assert page["pending_approval_details"] == p.serialize_pending_approval_details()

    refused = post(p, "u2", approved=True, always=True, call_id=first_id)
    assert refused.status_code == 409
    assert "only the initiating principal" in refused.json()["error"]
    # A second person may say yes.
    assert post(p, "u2", approved=True, call_id=first_id).json()["cycle_id"] == _cycle_of(first)
    assert first.wait() == (True, None)

    second = conversation.ask(g, _call("call_0", who="u1"))
    stale = post(p, approved=True, call_id=first_id)
    assert (stale.status_code, stale.json()) == (
        409,
        {
            "error": "stale call_id",
            "current_call_id": _shown_id(p, _cycle_of(second)),
            "current_cycle_id": _cycle_of(second),
        },
    )
    assert post(c, approved=False, feedback="no", cycle_id=_cycle_of(second)).status_code == 200
    assert second.wait() == (False, "no")
    page = client.get(f"/{p.ws_id}", headers={"x-user": "u1"}).json()
    assert (page["pending_approval"], page["pending_approval_details"]) == (False, [])


# -- Always ------------------------------------------------------------------------------------


@pytest.mark.parametrize("pressed_at", [0, 1, 2], ids=["conversation", "parent", "own"])
def test_always_covers_what_lies_below_the_place_where_it_was_pressed(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation, pressed_at: int
) -> None:
    gate = conversation.ask(three_levels[2], _call("call_0", who="u1"))
    assert three_levels[pressed_at].resolve_approval(True, always=True, resolver_principal_id="u1")
    gate.wait()
    # A sub-agent that starts later lies below the place too.
    parent = three_levels[max(pressed_at - 1, 0)] if pressed_at else three_levels[0]
    beside = conversation.workstream("d" * 32, above=parent, call_id="task-d")

    def covered(ui: Any) -> bool:
        other = conversation.start(ui, _call("again", who="u1"))
        _until(lambda: not other.open() or ui._approval_cycles)
        asks = other.open()
        ui.resolve_all_approvals(False)
        return not asks

    assert [covered(ui) for ui in three_levels] == [level >= pressed_at for level in range(3)]
    assert covered(beside) is (pressed_at == 0)


def test_always_names_the_tools_of_the_question_and_the_person_it_ran_as(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    gate = conversation.ask(g, _call("call_0", who="u1"), _call("call_1", "write_file", who="u1"))
    p.resolve_approval(True, always=True, resolver_principal_id="u1")
    gate.wait()

    assert p._always_approve_tools_by_principal == {"u1": {"bash", "write_file"}}
    assert c._always_approve_tools_by_principal == {}
    assert g._always_approve_tools_by_principal == {}
    assert g.approve_tools([_call("call_2", who="u1")]) == (True, None)
    other_person = conversation.ask(g, _call("call_3", who="u2"))
    assert other_person.open()


def test_a_second_person_may_approve_but_not_choose_always(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    gate = conversation.ask(g, _call("call_0", who="u1"))

    for more in ({"always": True}, {"feedback": "do it another way"}):
        with pytest.raises(CrossPrincipalApprovalError):
            p.resolve_approval(True, resolver_principal_id="u2", **more)
    assert gate.open()
    assert all(not ui._always_approve_tools_by_principal for ui in (p, c, g))

    assert p.resolve_approval(True, resolver_principal_id="u2") is not None
    assert gate.wait() == (True, None)


# -- what the streams above show ---------------------------------------------------------------


def _verdict(call_id: str, recommendation: str = "deny") -> dict[str, Any]:
    return {
        "verdict_id": f"v-{call_id}-{recommendation}",
        "call_id": call_id,
        "recommendation": recommendation,
        "risk_level": "high",
        "confidence": 0.9,
        "tier": "llm",
    }


def test_a_verdict_that_comes_late_finds_its_row_on_every_stream(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    streams = [ui._register_listener() for ui in three_levels]
    gate = conversation.ask(g, _call("call_0", verdict="review"))
    cycle_id = _only_question(g)
    shown = [_shown_id(ui, cycle_id) for ui in three_levels]

    g.on_intent_verdict(_verdict("call_0"))
    p.resolve_approval(True)
    gate.wait()
    # A step later: a new batch began, under other ids.
    assert _count_questions(conversation, p, g, [[_call("call_1")]]) == 1
    g.on_intent_verdict(_verdict("call_0", "approve"))

    for stream, call_id in zip(streams, shown, strict=True):
        events = _events(stream)
        # The row and the judge's badge on it are both found by the call's id.
        asked = next(e for e in events if e["type"] == "approve_request")
        assert asked["items"][0]["heuristic_verdict"]["call_id"] == call_id
        verdicts = [e for e in events if e["type"] == "intent_verdict"]
        assert [v["call_id"] for v in verdicts] == [call_id, call_id]


def test_equal_call_ids_of_two_steps_have_two_names_above(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """Some servers number the calls of every reply from ``call_0``: two rows, not one."""
    p, c, _g = three_levels
    stream = p._register_listener()
    c.auto_approve = True
    for _step in range(2):
        c.approve_tools([_call("call_0")])
        c.on_tool_result("call_0", "bash", "done")

    events = _events(stream, "tool_pending", "tool_result")
    ids = [e["call_id"] if "call_id" in e else e["items"][0]["call_id"] for e in events]

    assert ids[0] == ids[1] != ids[2] == ids[3]


def test_a_verdict_goes_no_further_than_the_call_it_judges(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """The stream two levels up has a row only for a call that asked."""
    p, c, g = three_levels
    top, parent = p._register_listener(), c._register_listener()
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    p.auto_approve = True

    g.approve_tools([_call("call_0", verdict="review")])
    g.on_intent_verdict(_verdict("call_0"))

    assert len(_events(parent, "intent_verdict")) == 1
    assert _events(top) == []
    assert _events(node, "intent_verdict") == []


def test_a_client_that_connects_gets_every_open_question_and_verdict_once(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    streams = [ui._register_listener() for ui in three_levels]
    conversation.ask(g, _call("call_0", verdict="review"))
    conversation.ask(c, _call("call_0", verdict="review"))
    conversation.ask(p, _call("call_0", verdict="review"))
    for ui in three_levels:
        ui.on_intent_verdict(_verdict("call_0"))

    for ui, stream, questions in zip(three_levels, streams, (3, 2, 1), strict=True):
        ws, _mock, request = make_replay_mocks()
        events = list(_interactive_events_replay(ws, ui, request))
        cards = [e for e in events if e["type"] == "approve_request"]
        verdicts = [e for e in events if e["type"] == "intent_verdict"]
        rows = [card["items"][0]["call_id"] for card in cards]

        assert len({card["cycle_id"] for card in cards}) == len(cards) == questions
        assert sorted(v["call_id"] for v in verdicts) == sorted(rows)
        assert events.index(verdicts[0]) > events.index(cards[-1])
        # The same cards and names as on the live stream, so a client that saw both has each once.
        live = _events(stream)
        sent = {e["cycle_id"]: e["items"] for e in live if e["type"] == "approve_request"}
        assert {card["cycle_id"]: card["items"] for card in cards} == sent
        assert {v["call_id"] for v in live if v["type"] == "intent_verdict"} == set(rows)
        # A client that reconnects with its last event gets them from the buffer instead.
        _queue, missed, status, *_rest = ui.register_listener_with_replay(0)
        assert status == "replay_ok"
        assert [e["cycle_id"] for e in missed if e["type"] == "approve_request"] == [
            card["cycle_id"] for card in cards
        ]


def test_the_details_of_a_question_below_carry_its_verdicts_under_the_names_used_here(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    conversation.ask(g, _call("call_0", verdict="review"), _call("call_1", "write_file"))
    g.on_intent_verdict(_verdict("call_0"))
    # The conversation's own verdict for a call of the same id is another call's.
    p.on_intent_verdict(_verdict("call_0", "approve"))

    for ui in three_levels:
        [detail] = ui.serialize_pending_approval_details()
        [card] = ui.pending_approval_cards()
        ids = [item["call_id"] for item in card["items"]]
        assert [item["call_id"] for item in detail["items"]] == ids
        assert detail["call_id"] == ids[0]
        judged = detail["items"][0]
        assert judged["judge_verdict"]["recommendation"] == "deny"
        assert judged["judge_verdict"]["call_id"] == ids[0]
        assert judged["heuristic_verdict"]["call_id"] == ids[0]
        assert detail["items"][1]["judge_verdict"] is None


@pytest.mark.parametrize("everything", [True, False], ids=["skip-permissions", "nothing-approved"])
def test_its_own_page_learns_that_something_runs_unasked(
    conversation: _Conversation, everything: bool
) -> None:
    """Skip-permissions was said to the conversation.  Somebody who writes to the sub-agent has to
    see the warning too."""
    top = conversation.workstream("a" * 32)
    below = conversation.workstream("b" * 32, above=top)
    top.auto_approve = everything
    ws, _mock, request = make_replay_mocks()
    ws.session = conversation.sessions["b" * 32]

    [connected, *_rest] = _interactive_events_replay(ws, below, request)

    assert (connected["type"], connected["skip_permissions"]) == ("connected", everything)


def test_a_question_nests_under_the_task_call_of_each_level(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    conversation.ask(g, _call("call_0"))

    [own], [parent], [top] = (ui.pending_approval_cards() for ui in (g, c, p))

    assert "parent_call_id" not in own["items"][0]
    assert (parent["items"][0]["parent_call_id"], parent["agent_ws_id"]) == ("task-g", g.ws_id)
    assert (top["items"][0]["parent_call_id"], top["agent_ws_id"]) == ("task-c", c.ws_id)
    # The pane takes ``::`` in a call id to mean a sub-agent's call.
    assert parent["items"][0]["call_id"] == "gggggggg:1::call_0"
    assert top["items"][0]["call_id"].endswith("::gggggggg:1::call_0")
    # The card at the top has a row for the call of C that runs G, and the question belongs there.
    assert "step_call_id" not in parent["items"][0]
    assert top["items"][0]["step_call_id"] == c._name_above("task-g")


def test_a_question_says_above_which_sub_agent_asks(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """Its card names a tool, which the conversation may not even have, and two sub-agents can be
    at work.  The one that asks is named on every level, not the one it works for."""
    streams = [ui._register_listener() for ui in three_levels]
    for ui in reversed(three_levels):
        conversation.ask(ui, _call("call_0"))

    askers = ["task of g", "task of c", None]
    for ui, stream, expected in zip(
        three_levels, streams, (askers, ["task of g", None], [None]), strict=True
    ):
        for shown in (
            _events(stream, "approve_request"),
            ui.pending_approval_cards(),
            ui.serialize_pending_approval_details(),
        ):
            assert [question.get("asked_by") for question in shown] == expected
    node = _events(WebUI._global_queue, "approve_request")
    assert [event["detail"].get("asked_by") for event in node] == askers


def test_a_sub_agents_own_steps_show_on_its_parents_stream_only(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    streams = {ui: ui._register_listener() for ui in three_levels}
    p.auto_approve = True

    g.approve_tools([_call("call_0")])
    g.on_tool_output_chunk("call_0", "line\n")
    g.on_output_warning("call_0", {"risk_level": "high", "flags": ["x"]})
    g.on_tool_result("call_0", "bash", "line\n")
    # The settled copy: what is kept, with its pictures.
    picture = {"attachment_id": "a1", "kind": "image", "filename": "plot.png"}
    g.on_tool_turn_accepted("call_0", "bash", "kept", effect_status="none", attachments=[picture])
    g.on_content_token("What it says stays in its own tab.")
    g.on_stream_end()
    g.on_status({"prompt_tokens": 70, "completion_tokens": 5}, 1000, "")

    assert [e["type"] for e in _events(streams[p])] == ["output_warning"]
    steps = _events(streams[c])
    assert [e["type"] for e in steps] == [
        "tool_pending",
        "tool_info",
        "tool_output_chunk",
        "output_warning",
        "tool_result",
        "tool_result",
        "agent_context",
    ]
    first, settled = (step for step in steps if step["type"] == "tool_result")
    assert ("accepted" in first, first["output"]) == (False, "line\n")
    # The mark keeps it from clients that show each result once (``tool_turn=1`` asks for it).
    assert (settled["accepted"], settled["output"]) == (True, "kept")
    assert (settled["effect_status"], settled["attachments"]) == ("none", [picture])
    for step in steps[:-1]:
        for call in step.get("items", [step]):
            assert call["call_id"] == "gggggggg:1::call_0"
            assert call["parent_call_id"] == "task-g"
        assert (step["agent_ws_id"], step["ws_id"]) == (g.ws_id, c.ws_id)
    # The reading comes with the first reply, so it can be the first to name the sub-agent.  A
    # client that connects later gets it as well.
    [replayed] = c._snapshot_agent_contexts()
    for reading in (steps[-1], replayed):
        assert (reading["parent_call_id"], reading["agent_ws_id"]) == ("task-g", g.ws_id)
        assert (reading["prompt_tokens"], reading["context_window"]) == (70, 1000)


def test_a_warning_from_further_down_stands_where_the_next_question_will(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """The guard warns of what a sub-agent has just read, and the person who is asked next has to
    know it.  Above, the row of that call is the one of the call that runs the sub-agent."""
    p, c, g = three_levels
    top, parent = p._register_listener(), c._register_listener()
    c.approve_tools([{**_call("task-g", "task_agent"), "needs_approval": False}])

    g.on_output_warning("call_0", {"risk_level": "high", "flags": ["prompt_injection"]})
    conversation.ask(g, _call("call_1"))

    [near], [far] = _events(parent, "output_warning"), _events(top, "output_warning")
    assert (near["call_id"], near["parent_call_id"]) == ("gggggggg:0::call_0", "task-g")
    assert (far["call_id"], far["parent_call_id"]) == ("cccccccc:1::task-g", "task-c")
    assert (far["agent_ws_id"], far["flags"]) == (c.ws_id, ["prompt_injection"])
    [card] = p.pending_approval_cards()
    assert card["items"][0]["step_call_id"] == far["call_id"]


def test_a_call_stopped_before_it_showed_changes_no_row_above(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """Stop can come while a step is prepared.  A server that numbers the calls of every reply
    from ``call_0`` gave that step's calls the ids of calls that did run."""
    p, c, _g = three_levels
    stream, own = p._register_listener(), c._register_listener()
    p.auto_approve = True
    c.approve_tools([_call("call_0")])
    c.on_tool_result("call_0", "bash", "written")
    c.on_tool_turn_accepted("call_0", "bash", "written")

    for call_id in ("call_0", "call_1"):
        c.on_tool_result(call_id, "bash", "Cancelled; no side effects.", is_error=True)
        c.on_tool_turn_accepted(call_id, "bash", "Cancelled; no side effects.", is_error=True)

    results = _events(stream, "tool_result")
    assert [(r["call_id"], r["output"]) for r in results] == [("cccccccc:1::call_0", "written")] * 2
    assert len(_events(own, "tool_result")) == 6


def test_a_step_that_reports_no_result_of_its_own_ends_above_too(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """``tool_search`` is one: only the settled copy ends its row, in its own tab as well."""
    p, c, _g = three_levels
    stream = p._register_listener()

    search = {**_call("call_0", "tool_search"), "needs_approval": False}
    assert c.approve_tools([search]) == (True, None)
    c.on_tool_turn_accepted("call_0", "tool_search", "Found 2 tools")

    [result] = _events(stream, "tool_result")
    assert (result["call_id"], result["output"]) == ("cccccccc:1::call_0", "Found 2 tools")
    assert (result["accepted"], result["parent_call_id"]) == (True, "task-c")


def test_a_sub_agents_call_of_another_ends_above_as_its_own_step(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """Its result names the sub-agent one level further down, whose steps don't show here."""
    p, c, g = three_levels
    stream, own = p._register_listener(), c._register_listener()
    p.auto_approve_tools = {"bash", "task_agent"}
    assert c.approve_tools([_call("task-g", "task_agent")]) == (True, None)
    assert g.approve_tools([_call("call_0")]) == (True, None)
    g.on_tool_result("call_0", "bash", "found")

    c.on_tool_turn_accepted("task-g", "task_agent", "the answer", agent_ws_id=g.ws_id)

    [_step, settled] = _events(own, "tool_result")
    assert (settled["call_id"], settled["agent_ws_id"]) == ("task-g", g.ws_id)
    [result] = _events(stream, "tool_result")
    assert (result["call_id"], result["output"]) == ("cccccccc:1::task-g", "the answer")
    assert (result["parent_call_id"], result["agent_ws_id"]) == ("task-c", c.ws_id)


def test_a_step_that_asks_nobody_is_announced_once(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """A chat gateway puts up a message for each call of a ``tool_info``.  A sub-agent's calls
    that need no approval have never had one."""
    p, c, _g = three_levels
    stream = p._register_listener()
    p.auto_approve = True
    read = {**_call("call_0", "read_file"), "needs_approval": False}

    c.approve_tools([read])
    c.approve_tools([{**read, "call_id": "call_1"}, _call("call_2")])

    events = [
        (e["type"], [item["call_id"].split("::")[1] for item in e["items"]])
        for e in _events(stream)
    ]
    assert events == [
        ("tool_pending", ["call_0"]),
        ("tool_pending", ["call_1", "call_2"]),
        ("tool_info", ["call_2"]),
    ]


def test_a_compaction_shows_on_the_task_card_without_its_summary(
    three_levels: tuple[Any, Any, Any],
) -> None:
    p, c, g = three_levels
    streams = {ui: ui._register_listener() for ui in three_levels}
    started = {"phase": "start", "compaction_id": 3, "target": "workstream", "trigger": "auto"}
    failed = {**started, "phase": "end", "ok": False, "reason": "error", "notice": False}

    g.on_compaction(started)
    [live] = c._snapshot_agent_compactions()
    g.on_compaction({**failed, "message": "Compaction failed."})
    g.on_compaction({**started, "compaction_id": 4})
    g.on_compaction({**started, "phase": "end", "compaction_id": 4, "ok": True, "summary": "all"})

    assert (live["phase"], live["parent_call_id"]) == ("start", "task-g")
    assert c._snapshot_agent_compactions() == []
    shown = _events(streams[c], "compaction")
    assert [e["phase"] for e in shown] == ["start", "end", "start", "end"]
    assert {(e["target"], e["parent_call_id"]) for e in shown} == {("task_agent", "task-g")}
    # The error line that tells of it stays in the sub-agent's tab, so the card must.
    assert shown[1]["notice"] is True
    assert "summary" not in shown[3]
    assert _events(streams[p]) == []


# -- the workstreams above show that they wait -------------------------------------------------


def test_every_level_above_waits_with_its_sub_agent(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    _events(node)
    gate = conversation.ask(g, _call("call_0", verdict="review"))
    [card] = p.pending_approval_cards()
    shown = card["items"][0]["call_id"]
    g.on_intent_verdict(_verdict("call_0"))

    for ui in three_levels:
        assert ui._ws_current_activity.startswith("⏳ Awaiting approval: bash")
        assert ui._ws_activity_state == "approval"
    record = _capture_cancel_forensics(conversation.sessions[p.ws_id], p, was_running=True)
    assert record["pending_approval"] == {"tool_names": ["bash"], "call_id": shown}

    p.resolve_approval(True)
    gate.wait()
    g.on_tool_result("call_0", "bash", "done")

    assert [(ui._ws_current_activity, ui._ws_activity_state) for ui in three_levels] == [
        ("", "")
    ] * 3
    # The node's own stream hears of it under the conversation's id alone.
    events = _events(node)
    assert {e["ws_id"] for e in events} == {p.ws_id}
    assert [e["type"] for e in events if e["type"] != "ws_activity"] == [
        "approve_request",
        "intent_verdict",
        "approval_resolved",
    ]
    assert events[1]["detail"]["items"][0]["call_id"] == shown
    assert "arguments" not in events[1]["detail"]["items"][0]


@pytest.mark.parametrize("waiting_first", [True, False])
def test_a_busy_sibling_does_not_hide_what_the_conversation_waits_for(
    conversation: _Conversation, waiting_first: bool
) -> None:
    p = conversation.workstream("a" * 32)
    waiting, busy = (
        conversation.workstream(ws_id * 32, above=p, call_id=f"task-{ws_id}")
        for ws_id in ("bc" if waiting_first else "cb")
    )
    busy.auto_approve = True
    conversation.ask(waiting, _call("call_0"))

    def line() -> tuple[str, str]:
        return p._ws_current_activity, p._ws_activity_state

    waits = line()
    assert waits[1] == "approval"
    busy.approve_tools([_call("call_1", "write_file")])
    assert line() == waits
    busy.on_tool_result("call_1", "write_file", "done")
    assert line() == waits
    # Nor does a call of the conversation's own that runs beside its sub-agents.
    p.on_tool_result("own", "read_file", "done")
    assert line() == waits

    waiting.detach()
    p.on_tool_result("task-b", "task_agent", "done")
    assert line() == ("", "")


def test_an_answered_question_does_not_hide_one_that_still_waits(
    conversation: _Conversation,
) -> None:
    """The answered call can run for long, and until its result comes the line in its own tab
    still says that it waits."""
    p = conversation.workstream("a" * 32)
    pair = [conversation.workstream(ws_id * 32, above=p, call_id=f"task-{ws_id}") for ws_id in "bc"]
    conversation.ask(pair[0], _call("call_0", "write_file"))
    later = conversation.ask(pair[1], _call("call_0", "bash"))
    assert "bash" in p._ws_current_activity

    p.resolve_approval(True, cycle_id=later.cycle_id)
    later.wait()
    assert p._ws_current_activity.startswith("⏳ Awaiting approval: write_file")

    p.resolve_approval(True)
    assert (p._ws_current_activity, p._ws_activity_state) == (
        "⚙ write_file:     run call_0",
        "tool",
    )


def test_an_answered_call_reads_as_running_in_an_ordinary_conversation_too(
    conversation: _Conversation,
) -> None:
    """Of a batch, it is the call that was asked about.  Nothing runs after a no."""
    p = conversation.workstream("a" * 32)
    for approved, line in ((True, ("⚙ bash:     run call_1", "tool")), (False, ("", ""))):
        read = {**_call("call_0", "read_file"), "needs_approval": False}
        gate = conversation.ask(p, read, _call("call_1"))
        assert p._ws_current_activity.startswith("⏳ Awaiting approval: bash")
        p.resolve_approval(approved)
        gate.wait()
        assert (p._ws_current_activity, p._ws_activity_state) == line


def test_a_line_that_comes_late_does_not_bring_an_ended_sub_agent_back(
    three_levels: tuple[Any, Any, Any],
) -> None:
    p, c, _g = three_levels
    c.detach()

    p.show_sub_agent_activity(c, "late", "tool")

    assert (p._sub_agents, p._ws_current_activity) == ({}, "")


def test_a_call_that_a_policy_allows_is_told_above(
    three_levels: tuple[Any, Any, Any], storage_backend: Any
) -> None:
    p, c, _g = three_levels
    storage_backend.create_tool_policy("p-1", "allow bash", "bash", "allow", 0)
    stream = p._register_listener()

    assert c.approve_tools([_call("call_0")]) == (True, None)

    [info] = _events(stream, "tool_info")
    [item] = info["items"]
    assert (item["needs_approval"], item["auto_approve_reason"]) == (False, "policy")


def test_the_wait_is_held_above_until_the_sub_agent_goes_on(
    conversation: _Conversation,
) -> None:
    p = conversation.workstream("a" * 32)
    c = conversation.workstream("b" * 32, above=p)

    for state in ("running", "evaluation", "attention", "running", "thinking", "idle"):
        c._broadcast_state(state)

    assert conversation.holds[c.ws_id] == [None, "evaluation", "attention", None, None, None]


def test_all_that_the_nodes_stream_says_of_a_sub_agent_is_under_the_conversations_id(
    conversation: _Conversation,
) -> None:
    p = conversation.workstream("a" * 32)
    c = conversation.workstream("b" * 32, above=p)
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    _events(node)

    c.say_started(1000)
    c.on_state_change("running")
    c.on_thinking_start()
    c.on_stream_end()

    assert {(e["type"], e["ws_id"]) for e in _events(node)} == {
        ("ws_sub_agents", p.ws_id),
        ("ws_activity", p.ws_id),
    }


# -- the conversation's list of the sub-agents at work ------------------------------------------


def _item(ui: Any, parent: Any, state: str = "running", name: str = "") -> dict[str, str]:
    return {
        "ws_id": ui.ws_id,
        "parent_ws_id": parent.ws_id,
        "name": name or f"task of {ui.ws_id[0]}",
        "state": state,
    }


def _lists(node: queue.Queue[dict[str, Any]], top: Any) -> list[list[dict[str, str]]]:
    """The lists that *node*'s stream had for *top* since the last look."""
    events = _events(node, "ws_sub_agents")
    assert {event["ws_id"] for event in events} <= {top.ws_id}
    return [event["running_sub_agents"] for event in events]


@pytest.fixture
def stream(three_levels: tuple[Any, Any, Any]) -> queue.Queue[dict[str, Any]]:
    """The node's stream, with both sub-agents at work."""
    _p, c, g = three_levels
    c.say_started(1000)
    g.say_started(1000)
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    return node


def test_the_conversation_lists_every_level_from_when_it_began(
    three_levels: tuple[Any, Any, Any],
) -> None:
    p, c, g = three_levels
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    # Linked isn't begun: until the create is committed, nothing may show.
    c.on_state_change("running")
    c.on_rename("too early")
    assert _lists(node, p) == []

    c.say_started(1000)
    g.say_started(1000)

    assert _lists(node, p) == [[_item(c, p)], [_item(c, p), _item(g, c)]]


def test_the_list_follows_who_waits_and_who_goes_on(
    three_levels: tuple[Any, Any, Any], stream: queue.Queue[dict[str, Any]]
) -> None:
    p, c, g = three_levels
    _events(stream)
    for state in ("thinking", "running", "thinking"):
        g.on_state_change(state)
    assert _lists(stream, p) == []

    for state in ("evaluation", "attention", "attention", "running", "thinking"):
        g.on_state_change(state)
    c.on_state_change("attention")

    assert _lists(stream, p) == [
        [_item(c, p), _item(g, c, "evaluation")],
        [_item(c, p), _item(g, c, "attention")],
        [_item(c, p), _item(g, c)],
        [_item(c, p, "attention"), _item(g, c)],
    ]


def test_the_list_follows_a_new_name(
    three_levels: tuple[Any, Any, Any], stream: queue.Queue[dict[str, Any]]
) -> None:
    p, c, g = three_levels
    _events(stream)
    g.on_rename("the logs")
    g.on_rename("the logs")
    c.on_rename("the backup")

    assert _lists(stream, p) == [
        [_item(c, p), _item(g, c, name="the logs")],
        [_item(c, p, name="the backup"), _item(g, c, name="the logs")],
    ]


def test_an_end_takes_everything_below_along(
    three_levels: tuple[Any, Any, Any],
    stream: queue.Queue[dict[str, Any]],
    conversation: _Conversation,
) -> None:
    p, c, g = three_levels
    other = conversation.workstream("d" * 32, above=p, call_id="task-d")
    other.say_started(1000)
    _events(stream)

    # What a thread of the lowest still says while the one above it ends.
    c.sub_agent_ended(c.ws_id)
    g.on_state_change("attention")
    g.say_started(1000)
    c.detach()
    c.detach()
    g.on_rename("late")
    g.detach()

    assert _lists(stream, p) == [[_item(other, p)]]


def test_the_lowest_can_end_alone(
    three_levels: tuple[Any, Any, Any], stream: queue.Queue[dict[str, Any]]
) -> None:
    p, c, g = three_levels
    _events(stream)
    g.detach()
    g.detach()
    assert _lists(stream, p) == [[_item(c, p)]]


def test_a_start_that_fails_is_never_listed(
    three_levels: tuple[Any, Any, Any],
) -> None:
    p, c, _g = three_levels
    c.detach()
    assert _lists(WebUI._global_queue, p) == []  # type: ignore[arg-type]


@pytest.mark.parametrize("state", ["idle", "error"])
def test_no_list_follows_the_end_of_a_turn(
    three_levels: tuple[Any, Any, Any], stream: queue.Queue[dict[str, Any]], state: str
) -> None:
    """A forced Stop ends the turn first and its sub-agents afterwards."""
    p, c, g = three_levels
    _events(stream)
    p.on_state_change(state)
    g.on_state_change("attention")
    g.detach()
    c.detach()
    assert _lists(stream, p) == []
    assert p._running_sub_agents == {}


@pytest.mark.parametrize("state", ["idle", "error"])
def test_a_start_that_comes_after_the_turn_is_not_listed_and_the_next_turns_is(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation, state: str
) -> None:
    p, c, _g = three_levels
    later = conversation.workstream("d" * 32, above=p, call_id="task-d")
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    p.on_state_change("running")
    p.on_state_change(state)
    c.say_started(1000)
    c.detach()
    assert _lists(node, p) == []

    p.on_state_change("running")
    later.say_started(1000)
    assert _lists(node, p) == [[_item(later, p)]]


def test_of_many_that_end_at_once_the_last_list_is_empty(conversation: _Conversation) -> None:
    p = conversation.workstream("a" * 32)
    node: queue.Queue[dict[str, Any]] = WebUI._global_queue  # type: ignore[assignment]
    many = [
        conversation.workstream(f"{n:032x}", above=p, call_id=f"task-{n}") for n in range(1, 21)
    ]
    for ui in many:
        ui.say_started(1000)
    _events(node)
    together = threading.Barrier(len(many))

    def end(ui: Any) -> None:
        together.wait(PATIENCE)
        ui.detach()

    threads = [threading.Thread(target=end, args=(ui,)) for ui in many]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(PATIENCE)

    assert [len(items) for items in _lists(node, p)] == list(range(19, -1, -1))


def test_the_list_changes_and_goes_out_under_one_hold_of_the_lock(
    three_levels: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sent after the lock is given up, an older list could come behind a newer one."""
    p, c, _g = three_levels
    held: list[bool] = []
    monkeypatch.setattr(
        p, "_broadcast_sub_agents_locked", lambda _running: held.append(p._ws_lock.locked())
    )
    c.say_started(1000)
    c.on_rename("another name")
    c.detach()
    assert held == [True] * 3


def test_a_list_that_was_sent_is_never_changed(
    three_levels: tuple[Any, Any, Any], stream: queue.Queue[dict[str, Any]]
) -> None:
    """Rows, events and snapshots share it."""
    p, c, g = three_levels
    sent = _lists(stream, p)[-1]
    g.on_state_change("attention")
    c.detach()
    assert sent == [_item(c, p), _item(g, c)]


def test_nothing_goes_up_once_the_run_is_over(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    p, c, g = three_levels
    g.on_status({"prompt_tokens": 70, "completion_tokens": 5}, 1000, "")
    assert c._snapshot_agent_contexts()
    p.auto_approve = True
    g.detach()
    assert c._snapshot_agent_contexts() == []
    streams = [ui._register_listener() for ui in (p, c)]

    # A run given up while its thread hangs: what it still does shows in its own record only.
    gate = conversation.ask(g, _call("call_0"))
    assert (p.pending_approval_cards(), c.pending_approval_cards()) == ([], [])
    assert g.resolve_approval(False) is not None
    assert gate.wait() == (False, None)
    g.on_tool_result("call_0", "bash", "done")

    assert [_events(stream) for stream in streams] == [[], []]


# -- a repeat that fails, and the locks --------------------------------------------------------


def test_a_failing_repeat_is_logged_and_changes_no_result(
    three_levels: tuple[Any, Any, Any],
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    p, c, g = three_levels

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("the stream above is broken")

    for name in (
        "_enqueue_direct",
        "_broadcast_activity",
        "_broadcast_approve_request",
        "_broadcast_intent_verdict",
        "_broadcast_approval_resolved",
        "_broadcast_sub_agents_locked",
        "on_agent_context",
    ):
        monkeypatch.setattr(p, name, broken)
    monkeypatch.setattr(c, "_hold", broken)

    with caplog.at_level(logging.WARNING):
        c.say_started(1000)
        c._broadcast_state("attention")
        c.on_status({"prompt_tokens": 70, "completion_tokens": 5}, 1000, "")
        gate = conversation.ask(c, _call("call_0", verdict="review"))
        c.on_intent_verdict(_verdict("call_0"))
        # The question still stands above, for a client that connects now.
        [card] = p.pending_approval_cards()
        assert p.resolve_approval(True, "go on", cycle_id=card["cycle_id"]) == card["cycle_id"]
        assert gate.wait() == (True, "go on")
        c.on_tool_result("call_0", "bash", "done")

    failed = [r for r in caplog.records if "sub_agent.repeat_failed" in r.getMessage()]
    assert failed
    assert all(log_has_field(r, "ws_id", c.ws_id) for r in failed)
    assert any(log_has_field(r, "what", "began") for r in failed)


class _LevelLock:
    """A lock that knows its level and notes when a thread takes a lower one while it holds it."""

    held = threading.local()
    broken: list[str] = []

    def __init__(self, level: int, name: str) -> None:
        self._lock, self._level, self._name = threading.Lock(), level, name

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        above = getattr(self.held, "levels", [])
        if any(level < self._level for level, _name in above):
            self.broken.append(f"level {self._level} {self._name} while holding {above}")
        taken = self._lock.acquire(blocking, timeout)
        if taken:
            self.held.levels = [*above, (self._level, self._name)]
        return taken

    def release(self) -> None:
        levels = list(self.held.levels)
        levels.remove((self._level, self._name))
        self.held.levels = levels
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


@contextmanager
def _level_locks(levels: tuple[Any, ...]) -> Iterator[list[str]]:
    """Every lock of each level's UI, with the top level as 0; yields the rule's violations."""
    _LevelLock.broken = []
    for number, ui in enumerate(levels):
        for name, value in list(vars(ui).items()):
            if isinstance(value, type(threading.Lock())):
                setattr(ui, name, _LevelLock(number, name))
        ui._verdict_cond = threading.Condition(ui._ws_lock)
        ui._approval_admission_cond = threading.Condition(_LevelLock(number, "admission"))
    yield _LevelLock.broken


def test_nothing_calls_down_while_it_holds_a_lock(
    three_levels: tuple[Any, Any, Any], conversation: _Conversation
) -> None:
    """A sub-agent may call up while it holds its own locks, so the other direction would
    deadlock two threads that meet half way."""
    p, c, g = three_levels
    with _level_locks(three_levels) as broken:
        for ui in three_levels:
            ui._register_listener()
        c.say_started(1000)
        g.say_started(1000)
        for ui in three_levels:
            ui.on_state_change("attention")
            ui.on_rename("another name")
        assert len(p._running_sub_agents) == 2
        for ui, tool in ((g, "bash"), (c, "write_file"), (p, "edit_file")):
            gate = conversation.ask(ui, _call("call_0", tool, verdict="review"))
            ui.on_intent_verdict(_verdict("call_0"))
            for reader in three_levels:
                reader.pending_approval_cards()
                reader.serialize_pending_approval_details()
                reader.find_approval_cycle(call_id="nobody's")
                ws, _mock, request = make_replay_mocks()
                list(_interactive_events_replay(ws, reader, request))
            assert p.resolve_approval(True, always=True) is not None
            gate.wait()
            ui.on_tool_output_chunk("call_0", "line\n")
            ui.on_status({"prompt_tokens": 70, "completion_tokens": 5}, 1000, "")
            ui.on_tool_result("call_0", tool, "done")
        p.auto_approve = True
        g.approve_tools([_call("call_1", "web_fetch")])
        g.resolve_all_approvals(False, "stopped")
        g.detach()
        c.detach()

    assert broken == []
    assert getattr(_LevelLock.held, "levels", []) == []


def test_the_lock_check_notices_a_call_down() -> None:
    upper, lower = _LevelLock(0, "upper"), _LevelLock(1, "lower")
    _LevelLock.broken = []
    with lower, upper:
        pass
    assert _LevelLock.broken == []
    with upper, lower:
        pass
    assert _LevelLock.broken == ["level 1 lower while holding [(0, 'upper')]"]
