"""Sub-agents in the terminal, run for real: a manager as the terminal builds it, and typed lines.

The model is a script (``_sub_agent_node.py``).  The terminal's own part, one prompt and one set of
approvals at any depth, is in ``test_cli_sub_agents.py``.
"""

from __future__ import annotations

import contextlib
import io
import os
import signal
import sys
import threading
import time
import tty
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from tests._sub_agent_node import (
    StandInModel,
    by_prompt,
    call,
    hand_on,
    lines,
    wait_for,
    wait_longer,
)
from tests._sub_agents import PATIENCE
from turnstone.cli import TerminalUI, _bring_to_front, _build_cli_manager
from turnstone.core import model_registry, providers
from turnstone.core.judge import JudgeConfig
from turnstone.core.model_registry import ModelConfig, ModelRegistry
from turnstone.core.model_turn import resolve_model_binding
from turnstone.core.personas import PersonaSnapshot
from turnstone.core.session import ChatSession
from turnstone.core.session_manager import SessionManager
from turnstone.core.sub_agents import SubAgentRun

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tests._sub_agent_node import Answer
    from turnstone.core.workstream import Workstream

LIMITED = PersonaSnapshot("limited", "", frozenset({"read_file", "task_agent"}), True, True)


class _Terminal:
    """A terminal whose model is a script.  ``send`` runs a typed line on this thread, as it does."""

    def __init__(
        self,
        storage: Any,
        monkeypatch: pytest.MonkeyPatch,
        *,
        judge: JudgeConfig | None = None,
    ) -> None:
        self.storage = storage
        self.judge = judge or JudgeConfig(enabled=False)
        self.model = StandInModel()
        monkeypatch.setattr(model_registry, "create_client", self.model.client)
        monkeypatch.setattr(providers, "create_client", self.model.client)
        self.registry = ModelRegistry(
            models={
                alias: ModelConfig(
                    alias,
                    "http://model.example/v1",
                    "k",
                    f"{alias}-model",
                    provider="openai-compatible",
                )
                for alias in ("main", "weak", "strict")
            },
            default="main",
        )
        self.manager = _build_cli_manager(self._session, self.registry.has_alias, lambda: "main")

    def _session(
        self,
        ui: Any,
        model_alias: str | None = None,
        ws_id: str | None = None,
        *,
        project_id: str = "",
        client_type: str = "",
        **options: Any,
    ) -> ChatSession:
        binding = resolve_model_binding(self.registry, model_alias or "main")
        return ChatSession(
            client=binding.lane.client,
            model=binding.lane.model,
            ui=ui,
            instructions=None,
            temperature=None,
            max_tokens=1024,
            tool_timeout=120,
            registry=self.registry,
            model_alias=binding.lane.alias,
            model_binding=binding,
            registry_generation=binding.registry_generation,
            ws_id=ws_id,
            judge_config=self.judge,
            **options,
        )

    def open(self, persona: PersonaSnapshot | None = None) -> Workstream:
        stamp = {"persona": persona.name, "persona_snapshot": persona} if persona else {}
        ws = self.manager.create(user_id="", **stamp)
        ws.session._title_generated = True
        ws.ui.auto_approve_tools = {"task_agent"}
        return ws

    def two_levels(self, *lowest: Answer) -> None:
        """Every turn hands on to a C, which hands on to a G, which works through *lowest*."""
        self.model.script = by_prompt(
            {
                "go": [hand_on("C: part"), lambda asked: f"P got: {asked.last_result}"] * 2,
                "C:": [hand_on("G: part"), lambda asked: f"C got: {asked.last_result}"],
                "G:": [*lowest, "G's answer"],
            }
        )

    def last(self, ws: Workstream) -> str:
        return str(self.storage.load_messages(ws.id, repair=False)[-1]["content"])

    def alone(self, *left: Workstream) -> None:
        """Nothing is loaded and nothing runs but the workstreams of *left*."""

        def others() -> list[str]:
            loaded = [
                ws.name for ws in self.manager.list_all(include_sub_agents=True) if ws not in left
            ]
            loaded += self.manager._pending_creates
            return loaded + [t.name for t in threading.enumerate() if "sub-agent" in t.name]

        assert wait_for(lambda: not others()), others()
        assert self.manager.sub_agent_count == 0


@pytest.fixture
def make_terminal(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., _Terminal]]:
    wait_longer(monkeypatch)
    made: list[_Terminal] = []

    def make(**options: Any) -> _Terminal:
        made.append(_Terminal(storage_backend, monkeypatch, **options))
        return made[-1]

    yield make
    for terminal in made:
        terminal.model.over.set()
        for ws in terminal.manager.list_all(include_sub_agents=True):
            terminal.manager.close(ws.id)
        terminal.alone()


def test_a_result_comes_back_through_both_levels(make_terminal: Callable[..., _Terminal]) -> None:
    terminal = make_terminal()
    terminal.two_levels(call("bash", command="echo one"))
    ws = terminal.open()
    ws.ui.auto_approve = True

    ws.session.send("go")

    assert terminal.last(ws) == "P got: C got: G's answer"
    terminal.alone(ws)


@pytest.mark.parametrize(
    ("persona", "skip", "typed", "prompts"),
    [
        pytest.param(LIMITED, True, "y", 0, id="skip-permissions"),
        pytest.param(LIMITED, False, "a", 1, id="always"),
        pytest.param(None, False, "y", 2, id="yes"),
    ],
)
def test_what_the_person_is_asked(
    make_terminal: Callable[..., _Terminal],
    persona: PersonaSnapshot | None,
    skip: bool,
    typed: str,
    prompts: int,
) -> None:
    """Two commands in the lowest sub-agent, whose persona has the tool that a limited
    conversation lacks.  The conversation waits in ``attention`` at each prompt."""
    terminal = make_terminal()
    terminal.storage.create_persona(
        {
            "persona_id": "full",
            "name": "full",
            "base_prompt": "You do it all.",
            "applies_to_kinds": ["interactive"],
        }
    )
    terminal.model.script = by_prompt(
        {
            "go": [hand_on("C: part", persona="full"), "done"],
            "C:": [hand_on("G: part"), "C"],
            "G:": [call("bash", command="echo one"), call("bash", command="echo two"), "G"],
        }
    )
    ws = terminal.open(persona)
    ws.ui.auto_approve = skip
    states: list[str] = []

    def answer(prompt: str) -> str:
        if "task_agent" not in prompt:
            states.append(ws.state.value)
        return typed

    with patch("builtins.input", side_effect=answer):
        ws.session.send("go")

    # A sub-agent's own hand-on is asked for as well where nothing covers it.
    assert terminal.last(ws) == "done"
    assert states == ["attention"] * prompts
    assert ws.state.value == "idle"
    terminal.alone(ws)


@pytest.mark.parametrize(("chosen", "judges"), [("", "main"), ("strict", "strict")])
def test_a_sub_agents_model_doesnt_judge_in_the_terminal_either(
    make_terminal: Callable[..., _Terminal], chosen: str, judges: str
) -> None:
    """The terminal has no settings store.  Its ``--judge-model``, or else the conversation's
    model, judges."""
    terminal = make_terminal(judge=JudgeConfig(enabled=True, model=chosen))
    terminal.model.script = by_prompt(
        {
            "go": [hand_on("C: part", model="weak"), "done"],
            "C:": [call("bash", command="echo one"), "C"],
        }
    )
    ws = terminal.open()

    def answer(_prompt: str) -> str:
        assert wait_for(lambda: terminal.model.judged)
        return "y"

    with patch("builtins.input", side_effect=answer):
        ws.session.send("go")

    assert {asked.model for asked in terminal.model.of("C:")} == {"weak-model"}
    assert {asked.model for asked in terminal.model.judged} == {f"{judges}-model"}
    terminal.alone(ws)


def test_a_conversation_in_the_background_asks_once_it_is_in_front(
    make_terminal: Callable[..., _Terminal],
) -> None:
    terminal = make_terminal()
    terminal.two_levels(call("bash", command="echo one"))
    ws, front = terminal.open(), terminal.open()
    _bring_to_front(terminal.manager, front, ws)
    asked = MagicMock(return_value="y")
    with patch("builtins.input", asked):
        turn = threading.Thread(target=ws.session.send, args=("go",))
        turn.start()
        assert wait_for(lambda: ws.state.value == "attention")
        time.sleep(0.05)
        asked.assert_not_called()
        _bring_to_front(terminal.manager, ws, front)
        turn.join(PATIENCE)

    asked.assert_called_once()
    assert terminal.last(ws) == "P got: C got: G's answer"
    terminal.alone(ws, front)


@contextlib.contextmanager
def _ended_by_ctrl_c(ready: Callable[[], object]) -> Iterator[None]:
    """Press Ctrl-C, which reaches the main thread and ends the block there, as soon as *ready*
    says so.  A block that doesn't get that far is ended all the same, or it would hang."""
    ended = threading.Event()

    def press() -> None:
        wait_for(lambda: ready() or ended.is_set())
        if not ended.is_set():
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)

    presser = threading.Thread(target=press)
    presser.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            yield
    finally:
        ended.set()
        presser.join()


@pytest.mark.parametrize(
    ("parts", "again"), [(1, False), (2, False), (1, True)], ids=["one", "two", "pressed-twice"]
)
def test_ctrl_c_stops_every_level_and_ends_the_turn(
    make_terminal: Callable[..., _Terminal],
    monkeypatch: pytest.MonkeyPatch,
    parts: int,
    again: bool,
) -> None:
    """One sub-agent, for which this thread waits, and two, which a pool runs.  A second Ctrl-C
    while the first one is at work doesn't cost the account of what was done."""
    terminal = make_terminal()
    stop = SubAgentRun.stop

    def pressed_again(run: SubAgentRun) -> Any:
        if threading.current_thread() is threading.main_thread():
            signal.raise_signal(signal.SIGINT)
        return stop(run)

    if again:
        monkeypatch.setattr(SubAgentRun, "stop", pressed_again)
    terminal.model.script = by_prompt(
        {
            "go": [hand_on(*(f"C: {n}" for n in range(parts))), "what now?"],
            "C:": [hand_on("G: part"), "C"],
            "G:": [call("bash", command="echo one"), call("bash", command="sleep 300"), "G"],
        }
    )
    ws = terminal.open()
    ws.ui.auto_approve = True

    commands: set[Any] = set()

    def in_the_long_command() -> bool:
        for loaded in terminal.manager.list_all(include_sub_agents=True):
            commands.update(loaded.session._active_procs)
        waiting = [command for command in commands if command.poll() is None]
        return sum(a.replies == 1 for a in terminal.model.of("G:")) == len(waiting) == parts

    with _ended_by_ctrl_c(in_the_long_command):
        ws.session.send("go")

    rows = terminal.storage.load_messages(ws.id, repair=False)
    results = [row["content"] for row in rows if row["role"] == "tool"]
    assert len(results) == parts
    for text in results:
        assert lines(text, "Completed", "bash")
        assert lines(text, "UNKNOWN", "bash")
    terminal.alone(ws)
    assert commands
    assert wait_for(lambda: all(command.poll() is not None for command in commands))
    ws.session.send("and?")
    assert terminal.last(ws) == "what now?"


def test_ctrl_c_while_one_is_being_made_leaves_none(
    make_terminal: Callable[..., _Terminal], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It waits until there is one to stop, or nobody would know of the one just made."""
    terminal = make_terminal()
    terminal.two_levels()
    ws = terminal.open()
    create = SessionManager.create

    def interrupted(manager: SessionManager, **options: Any) -> Workstream:
        made = create(manager, **options)
        signal.raise_signal(signal.SIGINT)
        return made

    monkeypatch.setattr(SessionManager, "create", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ws.session.send("go")

    result = terminal.storage.load_messages(ws.id, repair=False)[-1]
    assert result["content"].startswith("(task cancelled by user before completion)")
    terminal.alone(ws)


# -- On a real terminal ----------------------------------------------------------------------------
# A sub-agent asks on a thread of its own, where the terminal can't use ``input``.


@pytest.fixture
def keyboard(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """What the person types on.  The other end of it is this process's terminal."""
    keyboard, terminal = os.openpty()
    with os.fdopen(terminal, "r") as stdin:
        monkeypatch.setattr("sys.stdin", stdin)
        yield keyboard
        os.write(keyboard, b"\n")  # for a reader that a failed test left
    os.close(keyboard)


def _type_at(prompt: str, shown: io.StringIO, keyboard: int, text: bytes) -> None:
    """Type *text* once the question is there: a line typed before it is no answer."""

    def type_it() -> None:
        wait_for(lambda: prompt in shown.getvalue())
        os.write(keyboard, text)

    threading.Thread(target=type_it).start()


def test_a_question_shows_and_ends_with_a_ctrl_c(
    make_terminal: Callable[..., _Terminal], keyboard: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The person answers the first question.  The line that they type after a Ctrl-C at the second
    is for the conversation."""
    monkeypatch.setattr("sys.stdout", shown := io.StringIO())
    terminal = make_terminal()
    terminal.model.script = by_prompt(
        {
            "go": [hand_on("C: part"), "done"],
            "C:": [call("bash", command="echo one"), call("bash", command="echo two"), "C"],
        }
    )
    ws = terminal.open()
    _type_at("Allow bash?", shown, keyboard, b"y\n")

    with _ended_by_ctrl_c(lambda: shown.getvalue().count("Allow bash?") == 2):
        ws.session.send("go")

    assert shown.getvalue().count("Allow bash?") == 2
    result = terminal.last(ws)
    assert result.startswith("(task cancelled by user before completion)")
    assert lines(result, "Completed", "bash") and not lines(result, "UNKNOWN")
    terminal.alone(ws)
    os.write(keyboard, b"the next line\n")
    assert sys.stdin.readline() == "the next line\n"


def test_what_was_typed_before_a_sub_agents_question_does_not_answer_it(
    make_terminal: Callable[..., _Terminal], keyboard: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line approved bash for the rest of the conversation."""
    monkeypatch.setattr("sys.stdout", shown := io.StringIO())
    terminal = make_terminal()
    terminal.model.script = by_prompt(
        {
            "go": [hand_on("C: part"), "done"],
            "C:": [call("bash", command="echo one"), lambda asked: asked.last_result],
        }
    )
    ws = terminal.open()
    os.write(keyboard, b"a second thing: the swap\n")
    _type_at("Allow bash?", shown, keyboard, b"n, not now\n")
    ws.session.send("go")

    assert "What you typed before this question was not used." in shown.getvalue()
    [refused] = [asked.last_result for asked in terminal.model.of("C:") if asked.replies]
    assert refused.startswith("Denied by user: not now")
    assert ws.ui.auto_approve_tools == {"task_agent"}


def test_a_line_typed_after_a_ctrl_c_is_left_for_the_conversation(
    make_terminal: Callable[..., _Terminal], keyboard: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when the Ctrl-C comes before the question, which waits until nobody types."""
    monkeypatch.setattr("sys.stdout", shown := io.StringIO())
    terminal = make_terminal()
    terminal.model.script = by_prompt(
        {"go": [hand_on("C: part"), "done"], "C:": [call("bash", command="echo one"), "C"]}
    )
    ws = terminal.open()
    waits = threading.Event()
    setcbreak = tty.setcbreak

    def about_to_ask(*args: Any) -> Any:
        waits.set()
        return setcbreak(*args)

    monkeypatch.setattr("turnstone.cli.tty.setcbreak", about_to_ask)
    with _ended_by_ctrl_c(waits.is_set):
        ws.session.send("go")
    os.write(keyboard, b"the next line\n")

    terminal.alone(ws)
    assert "Allow bash?" not in shown.getvalue()
    assert sys.stdin.readline() == "the next line\n"


@pytest.mark.usefixtures("storage_backend")
@pytest.mark.parametrize(
    ("typed", "refused_by"), [(b"\x04", "no_input"), (b"n\n", None)], ids=["ctrl-d", "a-no"]
)
def test_the_end_of_input_is_nobodys_no(
    keyboard: int, typed: bytes, refused_by: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model isn't told that a person refused the call."""
    monkeypatch.setattr("sys.stdout", shown := io.StringIO())
    batch = [{"call_id": "c1", "func_name": "bash", "needs_approval": True}]
    answers: list[tuple[bool, str | None]] = []
    asking = threading.Thread(target=lambda: answers.append(TerminalUI().approve_tools(batch)))
    asking.start()
    _type_at("Allow bash?", shown, keyboard, typed)
    asking.join(PATIENCE)

    assert answers == [(False, None)]
    assert batch[0].get("_refused_by") == refused_by
