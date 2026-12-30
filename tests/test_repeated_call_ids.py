"""A model server that numbers the tool calls of every reply from the start again (``call_0``).

What is stored and shown about a call goes by its id: its verdict, the output guard's finding, its
result.  Each test holds a conversation with such a server and reads it as a reload of the page does.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from tests._session_helpers import (
    FakeAnthropicBlock,
    fake_anthropic_stream,
    fake_chat_stream,
    make_registered_session,
    replace_session_lane,
)
from turnstone.core.completion_recovery import ModelTurnLocalError
from turnstone.core.history_decoration import (
    decorate_history_messages,
    load_verdict_indexes,
    project_history_messages,
)
from turnstone.core.judge import IntentVerdict, JudgeConfig
from turnstone.core.providers import create_provider
from turnstone.server import WebUI

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from turnstone.core.storage import StorageBackend


class _Judge:
    """Finds a command that names the backups risky, and any other harmless."""

    def arg_budget_chars(self) -> int:
        return 10_000

    def evaluate(self, items: list[dict[str, Any]], *_: Any, **__: Any) -> list[IntentVerdict]:
        return [self._rate(item) for item in items]

    @staticmethod
    def _rate(item: dict[str, Any]) -> IntentVerdict:
        risky = "backups" in item["command"]
        return IntentVerdict(
            verdict_id=uuid.uuid4().hex,
            call_id=item["call_id"],
            func_name=item["func_name"],
            intent_summary="",
            risk_level="high" if risky else "low",
            confidence=0.9,
            recommendation="deny" if risky else "approve",
            reasoning="",
        )


class _Chat:
    """A saved conversation and the model server that it talks to over *lane*."""

    def __init__(self, storage: StorageBackend, lane: str) -> None:
        self.storage = storage
        self.lane = lane
        self.ws_id = uuid.uuid4().hex
        #: What the server answers next: texts, or lists of (tool, arguments).
        self.replies: list[str | list[tuple[str, dict[str, Any]]]] = []
        self.requests: list[list[dict[str, Any]]] = []
        #: The id of a reply's nth call.
        self.id_of: Callable[[int], str] = "call_{}".format
        self.open()

    def open(self) -> None:
        """Load the conversation, as opening it again or a restarted node does."""
        self.ui = WebUI(ws_id=self.ws_id)
        self.ui.auto_approve = True
        self.session = make_registered_session(
            ws_id=self.ws_id, ui=self.ui, judge_config=JudgeConfig(enabled=True)
        )
        self.session._ensure_judge = _Judge  # type: ignore[method-assign,assignment]
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self._chat_completion)),
            messages=SimpleNamespace(stream=self._message),
        )
        replace_session_lane(self.session, provider=create_provider(self.lane), client=client)
        self.session.rehydrate()
        self.session._title_generated = True  # no request besides those of the script

    def _answer(self, request: dict[str, Any]) -> tuple[str, list[tuple[str, str, dict[str, Any]]]]:
        self.requests.append(request["messages"])
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return reply, []
        return "", [(self.id_of(n), name, arguments) for n, (name, arguments) in enumerate(reply)]

    def _chat_completion(self, **request: Any) -> list[Any]:
        text, calls = self._answer(request)
        return fake_chat_stream(
            content=text or None,
            tool_calls=[{"id": i, "name": n, "arguments": json.dumps(a)} for i, n, a in calls],
            finish_reason="tool_calls" if calls else "stop",
        )

    def _message(self, **request: Any) -> Any:
        text, calls = self._answer(request)
        blocks = [FakeAnthropicBlock(type="tool_use", id=i, name=n, input=a) for i, n, a in calls]
        if text:
            blocks.append(FakeAnthropicBlock(type="text", text=text))
        return fake_anthropic_stream(blocks, stop_reason="tool_use" if calls else "end_turn")

    def ask(self, *replies: str | list[tuple[str, dict[str, Any]]]) -> None:
        """Send a message that the server answers with *replies*, one after the other."""
        self.replies = [*replies, "done"]
        self.session.send("go")

    def shown(self, *, waiting: bool = False) -> list[dict[str, Any]]:
        """Each command as a reload shows it, with what stands beside it."""
        rows = self.storage.load_messages(self.ws_id, repair=False, include_compaction=True)
        decorate_history_messages(rows, *load_verdict_indexes(self.ws_id))
        return [
            {
                "command": next(iter(json.loads(call["arguments"]).values())),
                "verdict": call.get("verdict", {}).get("risk_level"),
                "finding": call.get("output_assessment", {}).get("risk_level"),
                "waits": row.get("pending", False),
            }
            for row in project_history_messages(rows, waiting)
            for call in row.get("tool_calls", ())
        ]

    def verdicts(self) -> list[tuple[str, str | None]]:
        return [(call["command"], call["verdict"]) for call in self.shown()]

    def findings(self) -> list[tuple[str, str | None]]:
        return [(call["command"], call["finding"]) for call in self.shown()]

    def sent(self) -> list[tuple[str, str, str]]:
        """Each result in the last request: its call's id, the command, and the first line it printed.

        A result that doesn't stand behind its call has no command.
        """
        found: list[tuple[str, str, str]] = []
        open_calls: dict[str, str] = {}
        for message in self.requests[-1]:
            blocks = message["content"] if isinstance(message.get("content"), list) else []
            if message["role"] == "assistant":
                open_calls = {
                    call["id"]: json.loads(call["function"]["arguments"])["command"]
                    for call in message.get("tool_calls") or ()
                } | {b["id"]: b["input"]["command"] for b in blocks if b["type"] == "tool_use"}
            results = [
                (b["tool_use_id"], b["content"]) for b in blocks if b["type"] == "tool_result"
            ]
            if message["role"] == "tool":
                results = [(message["tool_call_id"], message["content"])]
            for call_id, output in results:
                found.append((call_id, open_calls.pop(call_id, ""), output.split("\n")[0]))
        return found


def bash(*commands: str) -> list[tuple[str, dict[str, Any]]]:
    return [("bash", {"command": command}) for command in commands]


def reads(path: str) -> list[tuple[str, dict[str, Any]]]:
    """A call that nobody has to approve, so it gets no verdict."""
    return [("read_file", {"path": path})]


@pytest.fixture
def chat(storage_backend: StorageBackend) -> _Chat:
    return _Chat(storage_backend, "openai-compatible")


def test_each_command_keeps_its_own_verdict(chat: _Chat) -> None:
    chat.ask(bash("echo delete the backups"), bash("echo list files"))
    assert chat.verdicts() == [("echo delete the backups", "high"), ("echo list files", "low")]


def test_a_finding_of_the_output_guard_stays_with_its_command(chat: _Chat) -> None:
    chat.ask(bash("echo AKIAIOSFODNN7EXAMPLE"), bash("echo harmless"))
    assert chat.findings() == [("echo AKIAIOSFODNN7EXAMPLE", "high"), ("echo harmless", None)]


def test_a_command_that_waits_for_an_answer_is_shown_as_waiting(chat: _Chat) -> None:
    meanwhile: list[list[bool]] = []

    def approve(_items: list[dict[str, Any]], **_: Any) -> tuple[bool, None]:
        meanwhile.append([call["waits"] for call in chat.shown(waiting=True)])
        return True, None

    chat.ui.approve_tools = approve  # type: ignore[method-assign,assignment]
    chat.ask(bash("echo first"), bash("echo second"))
    assert meanwhile == [[True], [False, True]]


def test_two_calls_with_one_id_in_one_reply_both_run(chat: _Chat) -> None:
    chat.id_of = lambda _n: "call_0"
    chat.ask(bash("echo delete the backups", "echo list files"))
    assert chat.verdicts() == [("echo delete the backups", "high"), ("echo list files", "low")]
    assert chat.sent() == [
        ("call_0", "echo delete the backups", "delete the backups"),
        ("call_1", "echo list files", "list files"),
    ]


def reopen(chat: _Chat) -> None:
    chat.open()


def compact_and_reopen(chat: _Chat) -> None:
    chat.replies = ["a summary"]
    assert chat.session.compact_now()
    chat.open()


def clear_and_reopen(chat: _Chat) -> None:
    chat.session.handle_command("/clear")
    chat.open()


@pytest.mark.parametrize("between", [reopen, compact_and_reopen, clear_and_reopen])
def test_older_calls_keep_their_verdicts(chat: _Chat, between: Callable[[_Chat], None]) -> None:
    chat.ask(reads("/dev/null"), bash("echo delete the backups"))
    between(chat)
    chat.ask(bash("echo list files"))
    assert chat.verdicts() == [
        ("/dev/null", None),
        ("echo delete the backups", "high"),
        ("echo list files", "low"),
    ]


def rewind(chat: _Chat) -> None:
    chat.session.rewind(1)


def rewind_and_reopen(chat: _Chat) -> None:
    chat.session.rewind(1)
    chat.open()


def retry(chat: _Chat) -> None:
    assert chat.session.retry() == "go"


@pytest.mark.parametrize("take_back", [rewind, rewind_and_reopen, retry])
def test_calls_taken_back_leave_nothing_behind(
    chat: _Chat, take_back: Callable[[_Chat], None], tmp_path: Path
) -> None:
    (tmp_path / "keys").write_text("AKIAIOSFODNN7EXAMPLE")
    chat.ask(bash("echo delete the backups"), reads(str(tmp_path / "keys")))
    take_back(chat)
    chat.ask(reads("/dev/null"), reads("/dev/null"))
    assert chat.verdicts() == [("/dev/null", None), ("/dev/null", None)]
    assert chat.findings() == [("/dev/null", None), ("/dev/null", None)]


def test_nothing_is_saved_or_run_while_the_older_ids_cannot_be_read(
    chat: _Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.ask(bash("echo delete the backups"))
    chat.open()
    answers = [OSError("the database restarts"), chat.storage.list_tool_call_ids(chat.ws_id)]
    monkeypatch.setattr(chat.storage, "list_tool_call_ids", MagicMock(side_effect=answers))
    with pytest.raises(ModelTurnLocalError):
        chat.ask(bash("echo list files"))
    assert chat.verdicts() == [("echo delete the backups", "high")]
    chat.ask(bash("echo list files"))
    assert chat.verdicts() == [("echo delete the backups", "high"), ("echo list files", "low")]


@pytest.mark.parametrize("lane", ["openai-compatible", "anthropic-compatible", "google"])
def test_the_server_gets_each_result_behind_its_call(
    storage_backend: StorageBackend, lane: str
) -> None:
    """Also once the conversation was opened again, on the lanes that send a stored reply back as
    the server wrote it."""
    _Chat(storage_backend, lane).ask(bash("echo elsewhere"))
    chat = _Chat(storage_backend, lane)
    chat.ask(bash("echo one"), bash("echo two", "echo three"))
    chat.open()
    chat.ask(bash("echo four"))
    assert chat.sent() == [
        ("call_0", "echo one", "one"),
        ("call_1", "echo two", "two"),
        ("call_2", "echo three", "three"),
        ("call_3", "echo four", "four"),
    ]


@pytest.mark.parametrize(
    ("own", "next_ones"),
    [
        ("0", ["1", "2"]),
        ("functions.bash:0", ["functions.bash:1", "functions.bash:2"]),  # its parser wants ":<n>"
        ("000000009", ["000000010", "000000011"]),  # some templates demand nine characters
        ("bmDUMwTJz", ["bmDUMwTJ1", "bmDUMwTJ2"]),
    ],
)
def test_the_new_ids_have_the_form_of_the_servers_own(
    chat: _Chat, own: str, next_ones: list[str]
) -> None:
    chat.id_of = lambda _n: own
    chat.ask(bash("echo one"), bash("echo two"), bash("echo three"))
    assert [call_id for call_id, _, _ in chat.sent()] == [own, *next_ones]
