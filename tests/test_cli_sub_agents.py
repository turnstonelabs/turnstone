"""In the terminal a running sub-agent asks through the workstream above it.

There is one prompt at a time and one set of approvals, at any depth, and what goes wrong
in a sub-agent shows where the person is reading.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from tests._session_helpers import log_has_field, make_session
from tests._sub_agents import PATIENCE, hang
from turnstone.cli import SubAgentTerminalUI, WorkstreamTerminalUI
from turnstone.core.personas import PersonaSnapshot

if TYPE_CHECKING:
    from collections.abc import Callable

LIMITED = PersonaSnapshot("limited", "", frozenset({"read_file", "task_agent"}), True, True)


class _Terminal:
    """A conversation in front of the terminal, a sub-agent of it, and one of that."""

    def __init__(self, persona: PersonaSnapshot | None = None) -> None:
        self.manager = MagicMock()
        self.manager.active_id = "p"
        self.p = WorkstreamTerminalUI("p", self.manager)
        self.c = SubAgentTerminalUI("c", self.manager)
        self.g = SubAgentTerminalUI("g", self.manager)
        # A UI holds its session weakly.
        self.sessions = [
            make_session(ui=self.p, ws_id="p", persona_snapshot=persona),
            make_session(ui=self.c, ws_id="c", persona_snapshot=LIMITED),
            make_session(ui=self.g, ws_id="g"),
        ]
        self.holds: list[tuple[str, str | None]] = []
        for ui, above in ((self.c, self.p), (self.g, self.c)):
            ui.attach(
                above,
                f"task-{ui.ws_id}",
                hold=lambda state, who=ui.ws_id: self.holds.append((who, state)),
                name=f'"task" of {ui.ws_id}\x1b[2K',
            )


@pytest.fixture
def make_terminal(storage_backend: Any) -> Callable[..., _Terminal]:
    return _Terminal


def _call(call_id: str, tool: str = "bash") -> dict[str, Any]:
    return {
        "call_id": call_id,
        "func_name": tool,
        "approval_label": tool,
        "header": f"⚙ {tool}: {call_id}",
        "preview": "",
        "needs_approval": True,
    }


def test_skip_permissions_covers_what_is_below_it(
    make_terminal: Callable[..., _Terminal],
) -> None:
    """Two levels down, also a tool that the conversation lacks."""
    terminal = make_terminal(LIMITED)
    terminal.p.auto_approve = True

    with patch("builtins.input") as prompt:
        assert terminal.g.approve_tools([_call("c1", "read_file"), _call("c2")]) == (True, None)

    prompt.assert_not_called()


def test_an_admins_deny_holds_at_every_level(
    make_terminal: Callable[..., _Terminal], storage_backend: Any
) -> None:
    storage_backend.create_tool_policy("p-1", "no bash", "bash", "deny", 0)
    terminal = make_terminal()
    terminal.p.auto_approve = True
    call = _call("c1")

    with patch("builtins.input") as prompt:
        terminal.g.approve_tools([call])

    prompt.assert_not_called()
    assert (call["denied"], call["_refused_by"]) == (True, "policy")
    assert call["error"] == "Blocked by tool policy ('bash')"


def test_always_covers_every_level(make_terminal: Callable[..., _Terminal]) -> None:
    """The one prompt is the conversation's, so that is where the approval is kept."""
    terminal = make_terminal()

    with patch("builtins.input", return_value="a") as prompt:
        assert terminal.g.approve_tools([_call("c1")]) == (True, None)
        for ui in (terminal.g, terminal.c, terminal.p):
            assert ui.approve_tools([_call("c2")]) == (True, None)

    prompt.assert_called_once()
    assert terminal.p.auto_approve_tools == {"bash"}


def test_two_sub_agents_prompt_one_after_the_other(
    make_terminal: Callable[..., _Terminal], capsys: pytest.CaptureFixture[str]
) -> None:
    terminal = make_terminal()
    open_now, most, answers = [0], [0], iter(["y", "n, not that one"])

    def answer(_prompt: str) -> str:
        open_now[0] += 1
        most[0] = max(most[0], open_now[0])
        time.sleep(0.05)
        open_now[0] -= 1
        return next(answers)

    results: dict[str, tuple[bool, str | None]] = {}

    def ask(name: str, ui: Any) -> None:
        results[name] = ui.approve_tools([_call(name)])

    with patch("builtins.input", side_effect=answer):
        threads = [
            threading.Thread(target=ask, args=(name, ui))
            for name, ui in (("from-c", terminal.c), ("from-g", terminal.g))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(PATIENCE)

    assert most == [1]
    assert sorted(approved for approved, _feedback in results.values()) == [False, True]
    # Each card names its call, as a step's header does today.
    shown = capsys.readouterr().out
    assert "bash: from-c" in shown
    assert "bash: from-g" in shown


def test_a_card_says_which_sub_agent_asks(
    make_terminal: Callable[..., _Terminal], capsys: pytest.CaptureFixture[str]
) -> None:
    """Its call may be one the conversation could never make, or that of another sub-agent."""
    terminal = make_terminal()
    shown = []
    with patch("builtins.input", return_value="y"):
        for ui in (terminal.g, terminal.c, terminal.p):
            ui.approve_tools([_call(f"from {ui.ws_id}")])
            shown.append(capsys.readouterr().out)

    for who, card in zip("gc", shown, strict=False):
        # The words are the model's: they can't leave their quotation marks, and no code of theirs
        # reaches the terminal.
        asked = card.index(f"Asked by a sub-agent: \"'task' of {who}\u241b[2K\"")
        assert asked < card.index(f"bash: from {who}")
        assert card.count("Asked by") == 1
    assert "sub-agent" not in shown[2]


def test_a_step_that_asks_nobody_does_not_wait_behind_an_open_prompt(
    make_terminal: Callable[..., _Terminal], capsys: pytest.CaptureFixture[str]
) -> None:
    """One sub-agent reads on while the person has not answered another."""
    terminal = make_terminal()
    prompt_open, answer_now = threading.Event(), threading.Event()

    def answer(_prompt: str) -> str:
        prompt_open.set()
        hang(answer_now)
        return "y"

    reads = [{**_call(f"r{n}", "read_file"), "needs_approval": False} for n in range(2)]
    with patch("builtins.input", side_effect=answer) as prompt:
        asking = threading.Thread(target=terminal.c.approve_tools, args=([_call("c1")],))
        reading = threading.Thread(target=terminal.g.approve_tools, args=(reads,))
        asking.start()
        assert prompt_open.wait(PATIENCE)
        reading.start()
        reading.join(PATIENCE)
        waited = reading.is_alive()
        answer_now.set()
        for thread in (asking, reading):
            thread.join(PATIENCE)

    assert not waited
    prompt.assert_called_once()
    shown = capsys.readouterr().out
    assert "  - ⚙ read_file: r0" in shown
    assert "  - ⚙ read_file: r1" in shown


def test_one_call_that_needs_approval_makes_the_batch_ask(
    make_terminal: Callable[..., _Terminal],
) -> None:
    """A reading that needs none stands beside a command in the same reply."""
    terminal = make_terminal()
    batch = [{**_call("r1", "read_file"), "needs_approval": False}, _call("c1")]

    with patch("builtins.input", return_value="n") as prompt:
        assert terminal.g.approve_tools(batch) == (False, None)

    prompt.assert_called_once()
    assert "Allow bash?" in prompt.call_args.args[0]


def test_a_stopped_step_does_not_run(make_terminal: Callable[..., _Terminal]) -> None:
    """Whether it would have asked somebody or not."""
    terminal = make_terminal()
    stopped = {"_approval_cancel_witness": SimpleNamespace(aborted=True)}

    for needs_approval in (True, False):
        batch = [{**_call("c1"), **stopped, "needs_approval": needs_approval}]
        assert terminal.g.approve_tools(batch) == (False, "Cancelled by user")


def test_what_goes_wrong_below_shows_in_front(
    make_terminal: Callable[..., _Terminal], capsys: pytest.CaptureFixture[str]
) -> None:
    ui = make_terminal().g

    ui.on_error("Provider timed out.")
    ui.on_tool_result("c1", "bash", "exit status 2", is_error=True)
    ui.on_output_warning("c1", {"risk_level": "high", "flags": ["prompt_injection"]})
    ui.on_intent_verdict({"risk_level": "high", "recommendation": "deny", "tier": "llm"})

    captured = capsys.readouterr()
    assert "Provider timed out." in captured.out
    assert "bash: exit status 2" in captured.err
    assert "OUTPUT WARNING: HIGH" in captured.out
    assert "LLM VERDICT: HIGH" in captured.out


def test_what_a_sub_agent_says_stays_in_its_stored_conversation(
    make_terminal: Callable[..., _Terminal], capsys: pytest.CaptureFixture[str]
) -> None:
    """Two of them can write at once, and the conversation reads their results."""
    ui = make_terminal().c

    ui.on_thinking_start()
    ui.on_reasoning_token("weighing")
    ui.on_content_token("All tests pass.\n")
    ui.on_stream_end()
    ui.on_info("fetched 12 chars")
    ui.on_tool_result("c1", "bash", "fine")
    ui.on_status({"prompt_tokens": 1, "completion_tokens": 1}, 100, "")
    ui.on_thinking_stop()
    ui.on_workstream_closed("task")

    assert capsys.readouterr() == ("", "")
    assert ui.spinner is None


def test_the_conversation_waits_with_its_sub_agent(
    make_terminal: Callable[..., _Terminal],
) -> None:
    terminal = make_terminal()

    for state in ("running", "attention", "running", "idle"):
        terminal.g.on_state_change(state)
    durable: list[Callable[[], None]] = []
    terminal.manager.set_state_deferred.side_effect = lambda *_a, deferred_persistence, **_kw: (
        deferred_persistence.append(lambda: terminal.holds.append(("g's own state", None)))
    )
    terminal.g.on_state_change_deferred(
        "attention", deferred_persistence=durable, owner_valid=lambda: True
    )
    # Under the sub-agent's generation lock nothing has moved above yet.
    assert terminal.holds == [("g", None), ("g", "attention"), ("g", None), ("g", None)]
    for step in durable:
        step()

    assert terminal.holds[4:] == [("g's own state", None), ("g", "attention")]


def test_a_run_that_was_given_up_approves_nothing(make_terminal: Callable[..., _Terminal]) -> None:
    terminal = make_terminal()
    terminal.p.auto_approve = True
    terminal.c.detach()

    with patch("builtins.input") as prompt:
        assert terminal.c.approve_tools([_call("c1")]) == (False, "Cancelled by user")

    prompt.assert_not_called()


def test_a_line_that_cannot_be_shown_above_changes_no_result(
    make_terminal: Callable[..., _Terminal],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    terminal = make_terminal()

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise BrokenPipeError

    monkeypatch.setattr(terminal.p, "_show", broken)
    monkeypatch.setattr(terminal.c, "_hold", broken)

    with caplog.at_level(logging.WARNING):
        terminal.c.on_error("Provider timed out.")
        terminal.c.on_tool_result("c1", "bash", "exit status 2", is_error=True)
        terminal.c.on_state_change("attention")

    failed = [r for r in caplog.records if "sub_agent.repeat_failed" in r.getMessage()]
    assert len(failed) == 3
    assert all(log_has_field(r, "ws_id", "c") for r in failed)
