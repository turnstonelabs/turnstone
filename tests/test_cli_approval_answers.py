"""What counts as an answer to the terminal's question about a tool call."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from turnstone.cli import TerminalUI


def _bash() -> dict[str, Any]:
    return {
        "call_id": "c1",
        "func_name": "bash",
        "header": "bash: rm notes.txt",
        "preview": "",
        "needs_approval": True,
    }


def _answer(line: str) -> tuple[bool, str | None, set[str], str | None]:
    """Answer one question with *line*: (approved, message, allowed from now on, what the model
    reads about a refusal)."""
    ui, item = TerminalUI(), _bash()
    with (
        patch("turnstone.core.storage._registry.get_storage", return_value=None),
        patch("builtins.input", return_value=line),
    ):
        approved, message = ui.approve_tools([item])
    assert approved is not item.get("denied", False)
    return approved, message, ui.auto_approve_tools, item.get("denial_msg")


@pytest.mark.parametrize(
    ("line", "message", "from_now_on"),
    [
        ("y", None, set()),
        ("Yes", None, set()),
        ("y, use the absolute path", "use the absolute path", set()),
        ("a", None, {"bash"}),
        ("always, this folder is yours", "this folder is yours", {"bash"}),
    ],
)
def test_a_clear_yes_approves(line: str, message: str | None, from_now_on: set[str]) -> None:
    assert _answer(line) == (True, message, from_now_on, None)


@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("n", "Denied by user"),
        ("", "Denied by user"),
        ("no, not this disk", "Denied by user: not this disk"),
        ("n not this disk", "Denied by user: not this disk"),
        # The first word counted: the first of these approved the tool for the
        # rest of the conversation, the second this one call.
        ("a different file please", "Denied by user: a different file please"),
        ("yes but not with sudo", "Denied by user: yes but not with sudo"),
        # The model read only what follows the first comma or word.
        ("a different file, please", "Denied by user: a different file, please"),
        ("what does this do?", "Denied by user: what does this do?"),
    ],
)
def test_any_other_line_refuses_and_the_model_reads_it(line: str, read: str) -> None:
    assert _answer(line) == (False, None, set(), read)


# A program at work on a terminal of its own, which then asks.
_AT_WORK = """
import json, time
from tests.test_cli_approval_answers import _bash, patch
from turnstone.cli import TerminalUI
ui, item = TerminalUI(), _bash()
print("at work", flush=True)
time.sleep(0.5)
with patch("turnstone.core.storage._registry.get_storage", return_value=None):
    approved, _ = ui.approve_tools([item])
print("ANSWER", json.dumps([approved, item.get("denial_msg"), sorted(ui.auto_approve_tools)]))
"""


@pytest.mark.parametrize(
    ("early", "on"),
    [("a second thing: the swap\n", ""), ("a sec", ""), ("any ide", "a\n"), ("actuall", "y\n")],
)
def test_what_was_typed_before_the_question_does_not_answer_it(early: str, on: str) -> None:
    """The first two approved bash for the rest of the conversation, the half line together with
    the "n" that the person then typed.  In the others somebody is still typing when the question
    comes, and without its beginning the rest of the line would be an answer."""
    keyboard, terminal = os.openpty()
    child = subprocess.Popen(
        [sys.executable, "-c", _AT_WORK],
        cwd=Path(__file__).parents[1],
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        start_new_session=True,
    )
    os.close(terminal)
    screen = ""

    def until(text: str) -> None:
        nonlocal screen
        end = time.monotonic() + 30
        while text not in screen:
            assert time.monotonic() < end, f"{text!r} never showed: {screen!r}"
            if select.select([keyboard], [], [], 0.1)[0]:
                screen += os.read(keyboard, 65536).decode(errors="replace")

    try:
        until("at work")
        os.write(keyboard, early.encode())
        until("rm notes.txt")
        time.sleep(0.1)
        os.write(keyboard, on.encode())
        until("Allow bash?")
        time.sleep(0.2)
        os.write(keyboard, b"n\n")
        until("ANSWER")
        until("]\r\n")
    finally:
        child.kill()
        child.wait()
        os.close(keyboard)
    answer = screen.rpartition("ANSWER ")[2]
    assert json.loads(answer.splitlines()[0]) == [False, "Denied by user", []]
    assert "What you typed before this question was not used." in screen
