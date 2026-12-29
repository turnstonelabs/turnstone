"""A long run keeps the words of the request that started it.

Each time the work outgrows the window, a summary takes the place of the messages.  The summaries
here leave the request out, as a model's own can, so all that the model still reads of it is what
the compaction quotes.  The real send loop runs over a scripted server, whose requests are read.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx2
import pytest

from tests._session_helpers import UsageRecordingUI, chat_completion_wire, scripted_session
from turnstone.core.compaction import SummaryResult
from turnstone.core.workstream import WorkstreamKind

if TYPE_CHECKING:
    from collections.abc import Iterator

    from turnstone.core.session import ChatSession

ASK = "Port the parser, keep --strict, never touch legacy.txt."
NEXT = "Now write the docs."

# What the model does, and how much of the window's 20,000 tokens the request before it filled.
# Above 16,000 it is asked to pause for a compaction, which waits no longer above 18,000.
Reply = str | tuple[str, int]
FULL = ("tool", 18_500)
ROOMY = ("tool", 100)
DONE = ("answer", 100)
FULL_ANSWER = ("answer", 16_800)

# What the user does about a call of the model's, and how a compaction quotes it.
SAID = [
    (("sends", "Stop, leave the lexer alone."), "Stop, leave the lexer alone."),
    (("approves", "Yes, but in the sandbox."), "Yes, but in the sandbox."),
    (("refuses", "No, not until I say so."), "a refusal of a call: No, not until I say so."),
    (("refuses", ""), "a refusal of a call"),
]


class _Chat(UsageRecordingUI):
    """A chat whose user approves every call, unless *user* says what they do during a reply."""

    def __init__(self, user: dict[int, tuple[str, str]]) -> None:
        super().__init__()
        self.session: ChatSession
        self.user = user
        self.requests: list[dict[str, Any]] = []
        self.compactions = 0

    def now(self) -> tuple[str, str]:
        """What the user does during the model's current reply."""
        return self.user.get(len(self.requests), ("", ""))

    def approve_tools(self, items: list[dict[str, Any]]) -> tuple[bool, str | None]:
        does, words = self.now()
        if does not in ("refuses", "is away"):
            return True, words if does == "approves" else None
        for item in items:  # as the page and the terminal mark them
            item["denied"] = True
            item["denial_msg"] = f"Denied by user: {words}" if words else "Denied by user"
            if does == "is away":
                item["_refused_by"] = "timeout"
        return False, words

    def during(self) -> None:
        """The user acts once while a tool runs, or while the model writes its answer."""
        does, words = self.now()
        if does == "sends":
            del self.user[len(self.requests)]
            self.session.queue_message(words)
        elif does == "stops":
            self.session.cancel()

    def on_content_token(self, text: str) -> None:
        super().on_content_token(text)
        self.during()

    def wake(self) -> None:
        self.session._nudge_queue.enqueue("watch_triggered", "The build ended.", "any")
        self.session.deliver_wake_nudge_from_queue()

    def quotes(self) -> list[str]:
        """What each request gives as the user's last message, without the times, or ""."""
        quotes = []
        for request in self.requests:
            text = "\n".join(str(message.get("content")) for message in request["messages"])
            quote = re.search(
                r"The user's last message(?:, received [^,]+,)? was: (.*)\nContinue assisting",
                text,
                re.DOTALL,
            )
            quotes.append(re.sub(r" \(received [^)]+\):", ":", quote[1]) if quote else "")
        return quotes


@contextmanager
def _chat(*replies: Reply, user: dict[int, tuple[str, str]] | None = None) -> Iterator[_Chat]:
    """A chat over *replies*.  *user* says what the user does during which of them, from 1."""
    chat = _Chat(dict(user or {}))

    def served(reply: Reply) -> str | httpx2.Response:
        if isinstance(reply, str):
            return reply
        shape, used = reply
        stream = httpx2.ByteStream(chat_completion_wire(shape, prompt_tokens=used).encode())
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    def prepare(call: dict[str, Any], _principal: str, **_: Any) -> dict[str, Any]:
        def execute(_item: dict[str, Any]) -> tuple[str, str]:
            chat.during()
            return call["id"], "ok"

        return {
            "call_id": call["id"],
            "func_name": call["function"]["name"],
            "needs_approval": True,
            "execute": execute,
        }

    def summarize(*_args: Any) -> SummaryResult:
        chat.compactions += 1
        return SummaryResult(text="Some of it is done.", producer=None)

    with scripted_session(
        WorkstreamKind.INTERACTIVE,
        [served(reply) for reply in replies],
        ui=chat,
        context_window=20_000,
        max_tokens=200,
    ) as (session, _, requests):
        chat.session, chat.requests = session, requests
        with (
            patch.object(session, "_prepare_tool_for_principal", side_effect=prepare),
            patch.object(session._compaction_engine, "summarize_blocks", side_effect=summarize),
        ):
            yield chat


# -- while the work goes on ----------------------------------------------------


@pytest.mark.parametrize(
    "fill",
    [[FULL], [("tool", 16_500), FULL_ANSWER], [ROOMY, "overflow"]],
    ids=["no-room-for-the-results", "the-model-paused", "the-request-overflowed"],
)
def test_every_compaction_of_a_run_quotes_the_request(tmp_db: str, fill: list[Reply]) -> None:
    with _chat(*fill * 3, DONE) as chat:
        chat.session.send(ASK)
    assert chat.compactions == 3
    assert chat.quotes() == [""] * len(fill) + [ASK] * (2 * len(fill) + 1)
    # "In 20 minutes" means nothing without the time at which it was said.
    assert str(chat.requests[-1]).count("The user's last message, received ") == 1


@pytest.mark.parametrize(("does", "quoted"), SAID)
def test_what_the_user_adds_is_quoted_behind_the_request(
    tmp_db: str, does: tuple[str, str], quoted: str
) -> None:
    """The request quoted alone would ask for what they have just stopped or refused."""
    once = f"{ASK}\nThen the user sent: {quoted}"
    twice = f"{once}\nThen the user sent: {quoted}"
    with _chat(ROOMY, FULL, ROOMY, FULL, FULL, DONE, user={1: does, 3: does}) as chat:
        chat.session.send(ASK)
    assert chat.quotes() == ["", "", once, once, twice, twice]
    # A comment is stored with the time it came, the other two aren't.
    timed = str(chat.requests[-1]).count("Then the user sent (received ")
    assert timed == (2 if does[0] == "approves" else 0)

    # The compaction that makes room for the results of that very call comes before them.
    with _chat(FULL, FULL, FULL, DONE, user={1: does}) as chat:
        chat.session.send(ASK)
    assert chat.quotes() == ["", ASK, once, once]


def test_a_question_that_nobody_answered_is_not_quoted_as_a_refusal(tmp_db: str) -> None:
    with _chat(ROOMY, FULL, FULL, DONE, user={1: ("is away", "Approval timed out")}) as chat:
        chat.session.send(ASK)
    assert chat.quotes() == ["", "", ASK, ASK]


# -- once it is answered or stopped --------------------------------------------


@pytest.mark.parametrize("does", [("", ""), *(does for does, _quoted in SAID)])
@pytest.mark.parametrize("woken", [False, True], ids=["after-a-compaction", "in-the-run-of-a-wake"])
def test_the_answer_settles_what_was_said_during_the_work(
    tmp_db: str, does: tuple[str, str], woken: bool
) -> None:
    """The answer fills the window, and the next wake must not find it quoted as open work."""
    with _chat(DONE if woken else FULL, ROOMY, FULL_ANSWER, DONE, user={2: does}) as chat:
        chat.session.send(ASK)
        if woken:
            chat.wake()
        assert chat.compactions == (1 if woken else 2)
        chat.wake()
    assert len(chat.requests) == 4
    assert chat.quotes()[-1] == ""


def test_after_a_wake_only_what_was_said_since_is_quoted(tmp_db: str) -> None:
    """The request before it was answered.  Quoted, it made models do its work a second time."""
    with _chat(FULL, DONE, ROOMY, FULL, FULL, DONE, user={3: ("approves", "Yes.")}) as chat:
        chat.session.send(ASK)
        chat.wake()
    # The first two requests after the wake still hold the summary of the run before.
    assert chat.quotes() == ["", ASK, ASK, ASK, "Yes.", "Yes."]


@pytest.mark.parametrize("before", ["answered", "stopped"])
def test_the_next_request_takes_the_place_of_the_last_one(tmp_db: str, before: str) -> None:
    stopped = before == "stopped"
    user = {2: ("stops", "")} if stopped else {}
    with _chat(FULL, ROOMY if stopped else DONE, FULL, FULL, DONE, user=user) as chat:
        chat.session.send(ASK)
        chat.session.send(NEXT)
    assert chat.quotes() == ["", ASK, ASK, NEXT, NEXT]


@pytest.mark.parametrize(
    ("run", "quotes"),
    [([FULL, DONE], ["", ASK, ASK]), ([FULL_ANSWER], ["", ASK])],
    ids=["compacted-before-the-answer", "compacted-after-it"],
)
def test_a_message_that_waited_for_the_answer_is_the_next_request(
    tmp_db: str, run: list[Reply], quotes: list[str]
) -> None:
    """Sent while the model wrote its answer, it goes in behind that, within the same ``send``."""
    with _chat(*run, FULL, FULL, DONE, user={len(run): ("sends", NEXT)}) as chat:
        chat.session.send(ASK)
    assert chat.quotes() == [*quotes, NEXT, NEXT]
