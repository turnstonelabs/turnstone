"""A task agent's calls are approved as the session's own are (#1296).

A call that needs approval, as its preparer says, is decided by the admin policies, the
auto-approve lists, the "Always" grants, Smart Approvals, then a person. One that needs none runs
without a prompt. These tests make the same calls in the main loop and in a task agent, on the
real preparers and the real gate, and replace only what a call would do once it runs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests._session_helpers import arm_session, make_registered_session
from tests.test_tool_offer_dispatch import _answer, _call, _GateUI, _mcp, _reply, _sent
from turnstone.cli import TerminalUI
from turnstone.core.judge import IntentVerdict, JudgeConfig

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from turnstone.core.session import ChatSession

LOOPS = ["session", "task agent"]
# The tools of an agent whose calls need no approval; the others do.
NEVER_ASK = {"bash_output", "diff_file", "kill_shell", "notify", "read_file", "search"}
WEB_CALLS = {
    "web_fetch": {"url": "https://docs.example.com/page", "question": "What changed?"},
    "web_search": {"query": "acme-sync changelog"},
}


@pytest.fixture
def session(storage_backend: Any, tmp_path: Path) -> Iterator[ChatSession]:
    """A session that can search the web and holds MCP tools, a resource and a prompt."""
    mcp = _mcp("mcp__docs__read")
    mcp.resource_count_for_user.return_value = mcp.prompt_count_for_user.return_value = 1
    mcp.is_mcp_prompt.return_value = True
    with patch("turnstone.core.session.get_searxng_url", return_value="http://searxng.example.com"):
        ui = _GateUI()
        session = make_registered_session(
            ui=ui, mcp_client=mcp, judge_config=JudgeConfig(enabled=False)
        )
        ui.ws_id = session._ws_id  # the gate files its verdicts under the UI's id
        # A question that nobody answers is refused, so a test never hangs on one.
        session._approval_wait_seconds = lambda: 10.0  # type: ignore[method-assign]
        yield session
        session.close()


def _run(
    loop: str, session: ChatSession, *calls: dict[str, Any]
) -> tuple[dict[str, str], set[str]]:
    """Have *loop* make *calls* in one step.

    Returns each result as the model reads it, by tool, and the tools that ran."""
    ran: set[str] = set()
    prepare = session._prepare_tool_item

    def prepare_to_record(tc: dict[str, Any], *, offer: Any) -> dict[str, Any]:
        item = prepare(tc, offer=offer)

        def execute(prepared: dict[str, Any]) -> tuple[str, str]:
            ran.add(prepared["func_name"])
            return prepared["call_id"], f"{prepared['func_name']} ran"

        return {**item, "execute": execute} if "execute" in item else item

    provider = arm_session(session, _reply(*calls), _answer())
    with patch.object(session, "_prepare_tool_item", side_effect=prepare_to_record):
        if loop == "session":
            session.send("go")
        else:
            session._exec_task({"call_id": "task-1", "prompt": "go"})
    messages = provider.create_streaming.call_args_list[1].kwargs["messages"]
    results = {
        message["tool_call_id"].removeprefix("call-"): message["content"]
        for message in messages
        if message["role"] == "tool"
    }
    return results, ran


@contextlib.contextmanager
def _person(ui: Any, approves: bool = True, **answer: Any) -> Iterator[list[list[str]]]:
    """Somebody who gives every question the same answer: the tools each one asked about."""
    asked: list[list[str]] = []
    left = threading.Event()

    def attend() -> None:
        while not left.wait(0.002):
            for card in ui.pending_approval_cards():
                asked.append([it["func_name"] for it in card["items"] if it["needs_approval"]])
                ui.resolve_approval(approves, cycle_id=card["cycle_id"], **answer)

    person = threading.Thread(target=attend)
    person.start()
    try:
        yield asked
    finally:
        left.set()
        person.join(5)


class _Judge:
    """An intent judge that is sure of every call at once, and keeps what it was shown."""

    def __init__(self) -> None:
        self.shown: list[tuple[dict[str, Any], str]] = []

    def arg_budget_chars(self) -> int:
        return 100_000

    def evaluate(
        self, items: list[dict[str, Any]], conversation: list[dict[str, Any]], **kwargs: Any
    ) -> list[IntentVerdict]:
        first_guesses = []
        for item in items:
            self.shown.append((item["func_args"], str(conversation)))
            sure = IntentVerdict(
                verdict_id=f"llm-{item['call_id']}",
                call_id=item["call_id"],
                func_name=item["func_name"],
                intent_summary="Reads a public page.",
                risk_level="low",
                confidence=0.99,
                recommendation="approve",
                reasoning="It serves the task.",
                tier="llm",
            )
            kwargs["callback"](sure)
            first_guesses.append(
                dataclasses.replace(sure, verdict_id=f"h-{item['call_id']}", tier="heuristic")
            )
        kwargs["done_callback"]()
        return first_guesses


@pytest.mark.parametrize("tool", WEB_CALLS)
@pytest.mark.parametrize("loop", LOOPS)
class TestWebCalls:
    """``web_fetch`` and ``web_search`` need approval, whoever calls them."""

    @pytest.mark.parametrize("approves", [True, False], ids=["approves", "refuses"])
    def test_a_person_decides(
        self, session: ChatSession, loop: str, tool: str, approves: bool
    ) -> None:
        answer = {} if approves else {"feedback": "read the local docs"}

        with _person(session.ui, approves, **answer) as asked:
            results, ran = _run(loop, session, _call(tool, WEB_CALLS[tool]))

        assert asked == [[tool]]
        assert ran == ({tool} if approves else set())
        assert results[tool].startswith(
            f"{tool} ran" if approves else "Denied by user: read the local docs"
        )

    def test_a_deny_policy_refuses_the_call(
        self, session: ChatSession, storage_backend: Any, loop: str, tool: str
    ) -> None:
        storage_backend.create_tool_policy("p1", "no web", "web_*", "deny", 10)

        with _person(session.ui) as asked:
            results, ran = _run(loop, session, _call(tool, WEB_CALLS[tool]))

        assert (asked, ran) == ([], set())
        assert results[tool].startswith(f"Blocked by tool policy (pattern match for '{tool}')")

    @pytest.mark.parametrize("approved_by", ["policy", "auto_approve_tools", "blanket"])
    def test_what_an_operator_approved_beforehand_runs_unasked(
        self, session: ChatSession, storage_backend: Any, loop: str, tool: str, approved_by: str
    ) -> None:
        if approved_by == "policy":
            storage_backend.create_tool_policy("p1", "web", tool, "allow", 10)
        elif approved_by == "auto_approve_tools":
            session.ui.auto_approve_tools = {tool}
        else:
            session.ui.auto_approve = True

        with _person(session.ui) as asked:
            _results, ran = _run(loop, session, _call(tool, WEB_CALLS[tool]))

        assert (asked, ran) == ([], {tool})
        [approval] = session.ui.serialize_recent_auto_approvals()
        assert (approval["func_name"], approval["auto_approve_reason"]) == (tool, approved_by)

    def test_the_judge_sees_the_call_and_can_clear_it(
        self, session: ChatSession, storage_backend: Any, loop: str, tool: str
    ) -> None:
        session._judge_config = JudgeConfig(enabled=True, smart_approvals=True, output_guard=False)
        judge = _Judge()

        with (
            patch.object(session, "_ensure_judge", return_value=judge),
            _person(session.ui) as asked,
        ):
            _results, ran = _run(loop, session, _call(tool, WEB_CALLS[tool]))

        assert (asked, ran) == ([], {tool})
        [(arguments, conversation)] = judge.shown
        assert arguments.items() >= WEB_CALLS[tool].items()
        # An agent's call is judged against the agent's own task, not the conversation.
        assert ("Task Agent" in conversation) is (loop == "task agent")
        recorded = storage_backend.list_intent_verdicts(ws_id=session._ws_id)
        assert {row["tier"] for row in recorded} == {"heuristic", "llm"}
        assert {row["user_decision"] for row in recorded} == {"smart_approval"}


@pytest.mark.parametrize(("first", "then"), [LOOPS, LOOPS[::-1]], ids=lambda loop: loop)
def test_always_covers_the_conversation_and_its_agents(
    session: ChatSession, first: str, then: str
) -> None:
    fetch = _call("web_fetch", WEB_CALLS["web_fetch"])

    with _person(session.ui, always=True) as asked:
        _run(first, session, fetch)
        _results, ran = _run(then, session, fetch)

    assert asked == [["web_fetch"]]
    assert ran == {"web_fetch"}


def test_an_agent_asks_about_exactly_the_calls_the_session_asks_about(
    session: ChatSession, tmp_path: Path
) -> None:
    """One call of every tool an agent is sent. A tool that agents gain later fails here until
    it is given a call."""
    notes = tmp_path / "notes.md"
    notes.write_text("old\n")
    session._read_files.add(str(notes.resolve()))
    calls = {
        **WEB_CALLS,
        "bash": {"command": "id"},
        "bash_output": {"id": "bash_1"},
        "diff_file": {"path_a": str(notes), "content_b": "new\n"},
        "edit_file": {"path": str(notes), "old_string": "old", "new_string": "new"},
        "kill_shell": {"id": "bash_1"},
        "mcp__docs__read": {"page": "1"},
        "notify": {"message": "done", "username": "admin"},
        "read_file": {"path": str(notes)},
        "read_resource": {"uri": "res://docs/1"},
        "search": {"query": "old", "path": str(tmp_path)},
        "use_prompt": {"name": "mcp__docs__summary"},
        "write_file": {"path": str(tmp_path / "new.md"), "content": "x"},
    }

    for loop in LOOPS:
        with _person(session.ui) as asked:
            _results, ran = _run(loop, session, *(_call(*call) for call in calls.items()))

        assert ran == calls.keys(), loop
        assert {name for question in asked for name in question} == calls.keys() - NEVER_ASK, loop

    assert _sent(session._primary_lane().provider, 0) == calls.keys()


def test_a_call_nobody_is_asked_about_is_a_step_on_the_task_card(session: ChatSession) -> None:
    listener = session.ui._register_listener()

    _run(
        "task agent",
        session,
        _call("read_file", {"path": "notes.md"}),
        _call("search", {"query": "x"}),
    )

    events = [listener.get_nowait() for _ in range(listener.qsize())]
    steps = [
        (event["type"], item["header"], item["parent_call_id"])
        for event in events
        for item in event.get("items", [])
    ]
    assert steps == [
        ("tool_pending", "⚙ read_file: notes.md", "task-1"),
        ("tool_pending", "⚙ search: /x/ in .", "task-1"),
    ]


class TestTerminal:
    """The terminal's gate is its own, so its agents are tested on it too."""

    @pytest.fixture
    def session(self, session: ChatSession) -> ChatSession:
        session.ui = TerminalUI()  # type: ignore[assignment]
        return session

    def test_a_fetch_asks_and_a_read_prints_its_line(self, session: ChatSession, capsys) -> None:
        with patch("builtins.input", return_value="n, read the local docs") as prompt:
            results, ran = _run(
                "task agent",
                session,
                _call("read_file", {"path": "notes.md"}),
                _call("web_fetch", WEB_CALLS["web_fetch"]),
            )

        assert ran == {"read_file"}
        assert results["web_fetch"].startswith("Denied by user: read the local docs")
        [question] = [str(call.args[0]) for call in prompt.call_args_list]
        assert "Allow web_fetch?" in question
        shown = capsys.readouterr().out
        assert "  - ⚙ read_file: notes.md" in shown
        assert "⚙ web_fetch: https://docs.example.com/page" in shown

    def test_a_deny_policy_refuses_a_fetch_unasked(
        self, session: ChatSession, storage_backend: Any
    ) -> None:
        storage_backend.create_tool_policy("p1", "no web", "web_*", "deny", 10)

        with patch("builtins.input") as prompt:
            results, ran = _run("task agent", session, _call("web_fetch", WEB_CALLS["web_fetch"]))

        prompt.assert_not_called()
        assert ran == set()
        assert results["web_fetch"].startswith("Blocked by tool policy ('web_fetch')")

    def test_a_read_goes_on_while_another_agents_question_is_open(
        self, session: ChatSession
    ) -> None:
        """Agents run side by side, and the terminal's gate holds a lock while it asks."""
        open_question, answered = threading.Event(), threading.Event()

        def wait_for_an_answer(_prompt: str) -> str:
            open_question.set()
            answered.wait(10)
            return "y"

        def ask() -> None:
            session.ui.approve_tools(
                [{"call_id": "b1", "func_name": "bash", "header": "bash", "needs_approval": True}]
            )

        done = threading.Event()

        def read() -> None:
            _run("task agent", session, _call("read_file", {"path": "notes.md"}))
            done.set()

        threads = [threading.Thread(target=ask), threading.Thread(target=read)]
        with patch("builtins.input", side_effect=wait_for_an_answer):
            threads[0].start()
            try:
                assert open_question.wait(5)
                threads[1].start()
                assert done.wait(5), "the read waits for the other agent's question"
            finally:
                answered.set()
                for thread in threads:
                    if thread.ident is not None:
                        thread.join(5)
