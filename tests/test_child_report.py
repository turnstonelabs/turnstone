"""What a parent learns about its child workstream, read from the child's stored rows.

The first half stores rows by hand, one test per way a child can end.  The second half lets a real
session write them, so the marks the reader goes by are the ones a session leaves.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests._session_helpers import (
    RecordingUI,
    arm_session,
    make_registered_session,
    make_result,
)
from turnstone.console.coordinator_client import _serialize_messages
from turnstone.core.child_report import ChildReport, read_child_report
from turnstone.core.history_decoration import project_history_messages
from turnstone.core.providers import StreamChunk, ToolCallDelta
from turnstone.core.providers._anthropic import AnthropicProvider
from turnstone.core.providers._openai_common import sanitize_messages
from turnstone.core.session import GenerationCancelled
from turnstone.core.storage._utils import _fork_turn_insert_row
from turnstone.core.trajectory import (
    EarlyFinish,
    EffectStatus,
    Role,
    early_finish_from,
    turns_from_dicts,
)

if TYPE_CHECKING:
    from turnstone.core.session import ChatSession

CHILD = "child-1"
FAILED = "Ended with an error, and may still have had an effect"
RECONCILE = (
    "Those actions may have completed, partially executed, or caused side effects; "
    "reconcile before re-running."
)
PAUSED = (
    "may not have finished: it was asked to pause so that its context could be compacted, and did "
    "not go on, so its last words may be its answer or only an interim state"
)


class Rows:
    """Writes a child's conversation rows as a session stores them."""

    def __init__(self, storage: Any) -> None:
        self.storage = storage
        storage.register_workstream(CHILD, kind="interactive", user_id="u1", state="idle")

    def user(self, text: str = "do the task", *, source: str | None = None) -> Rows:
        self.storage.save_message(CHILD, "user", text, source=source)
        return self

    def reply(
        self, text: str = "", *calls: tuple[str, str], finish: EarlyFinish | None = None
    ) -> Rows:
        tool_calls = [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}
            for call_id, name in calls
        ]
        self.storage.save_message(
            CHILD,
            "assistant",
            text,
            tool_calls=json.dumps(tool_calls) if tool_calls else None,
            meta=json.dumps({"finish": finish.value}) if finish else None,
        )
        return self

    def result(
        self,
        call_id: str,
        text: str = "ok",
        *,
        effect: EffectStatus | None = None,
        stopped: bool = False,
        failed: bool = False,
    ) -> Rows:
        meta: dict[str, Any] = {}
        if effect is not None:
            meta["effect_status"] = effect.value
        if stopped:
            meta["finish"] = EarlyFinish.STOPPED.value
        self.storage.save_message(
            CHILD,
            "tool",
            text,
            tool_call_id=call_id,
            is_error=failed or effect is not None,
            meta=json.dumps(meta) if meta else None,
        )
        return self

    def note(self, source: str, text: str = "note") -> Rows:
        self.storage.save_message(CHILD, "system", text, source=source)
        return self

    def wrap_up(self, text: str) -> Rows:
        """The note that a compaction is near, and the reply with which the model stops for it."""
        return self.note("compaction_pending").reply(text, finish=EarlyFinish.PAUSED)

    def wake(self) -> Rows:
        """A wake: an empty user row, and behind it the notice that caused it."""
        return self.user("", source="system_nudge").note("background_shell_exit")

    def compaction(self) -> Rows:
        """The checkpoint a compaction stores: the summary, as an assistant row."""
        self.storage.save_message(
            CHILD, "assistant", "SUMMARY", source="compaction", meta=json.dumps({"watermark": 1})
        )
        return self

    def pause(self, role: str) -> Rows:
        """What the loop goes on from after it paused to compact.

        Stored conversations hold it as a user row or as an operator's note, a system row.
        """
        self.compaction()
        self.storage.save_message(CHILD, role, "go on", source="compaction_resume")
        return self

    def report(self) -> ChildReport:
        return read_child_report(self.storage, CHILD)


@pytest.fixture
def rows(storage_backend: Any) -> Rows:
    return Rows(storage_backend)


# ---------------------------------------------------------------------------
# One test per way a child can end
# ---------------------------------------------------------------------------


def test_a_finished_child_reports_its_last_reply_as_written(rows: Rows) -> None:
    rows.user().reply("I look.", ("c1", "bash")).result("c1").reply("  THE ANSWER\n")

    assert rows.report() == ChildReport(answers=("  THE ANSWER\n",), finished=True)


def test_replies_to_the_task_and_to_a_person_are_both_answers(rows: Rows) -> None:
    rows.user().reply("one").user("a person: and two?").reply("I look.", ("c1", "bash"))
    rows.result("c1").reply("two")

    report = rows.report()

    assert report.finished
    assert report.answers == ("one", "two")


def test_a_child_stopped_during_a_command_is_no_answer(rows: Rows) -> None:
    """Its last text is what it said before the command, which reads like success."""
    rows.user().reply("I write it.", ("c1", "write_file")).result("c1")
    rows.reply("Now I run the tests; all looks good.", ("c2", "bash"))
    rows.result("c2", "Cancelled by user.", effect=EffectStatus.UNKNOWN, stopped=True)

    report = rows.report()

    assert not report.finished
    assert report.answers == ()
    assert report.outcome == "did not finish: it was stopped"
    assert report.account == (
        "Completed: write_file.\n"
        f"Outcome UNKNOWN: bash. {RECONCILE}\n"
        "Its last words: Now I run the tests; all looks good."
    )


def test_a_reply_that_a_stop_broke_off_is_no_answer(rows: Rows) -> None:
    rows.user().reply("", ("c1", "write_file")).result("c1")
    rows.reply(
        "Half of the answ\n\n[generation cancelled before completion]", finish=EarlyFinish.STOPPED
    )

    report = rows.report()

    assert not report.finished
    assert report.outcome == "did not finish: it was stopped"
    assert report.account == "Completed: write_file.\nIts last words: Half of the answ"


def test_the_note_a_stop_leaves_is_not_the_childs_last_words(rows: Rows) -> None:
    """Stopped before its first word, the reply holds nothing but the note."""
    rows.user().reply("I write it.", ("c1", "write_file")).result("c1")
    rows.reply("[generation cancelled before completion]", finish=EarlyFinish.STOPPED)

    assert rows.report().account == "Completed: write_file.\nIts last words: I write it."


@pytest.mark.parametrize(
    ("finish", "why"),
    [
        (EarlyFinish.LENGTH, "its last reply was cut at the model's length limit"),
        (EarlyFinish.FILTERED, "its last reply was stopped by a content filter"),
    ],
)
def test_a_cut_or_filtered_reply_is_no_answer(rows: Rows, finish: EarlyFinish, why: str) -> None:
    rows.user().reply("", ("c1", "bash")).result("c1").reply("The answer is that", finish=finish)

    report = rows.report()

    assert not report.finished
    assert report.outcome == f"did not finish: {why}"
    assert report.account == "Completed: bash.\nIts last words: The answer is that"


def test_a_child_that_ends_on_a_tool_result_is_no_answer(rows: Rows) -> None:
    """A turn limit, a blank reply, a failure, or a Stop before the next reply began."""
    rows.user().reply("I look.", ("c1", "bash")).result("c1")

    report = rows.report()

    assert not report.finished
    assert report.outcome == "did not finish: its record ends without an answer"
    assert report.account == "Completed: bash.\nIts last words: I look."


def test_a_reply_without_any_text_is_no_answer(rows: Rows) -> None:
    rows.user().reply("I look.", ("c1", "bash")).result("c1").reply(" \n")

    report = rows.report()

    assert not report.finished
    assert report.account == "Completed: bash.\nIts last words: I look."


def test_a_child_that_never_replied_shows_no_tool_call(rows: Rows) -> None:
    """That isn't proof that it did nothing: a Retry removes the rows of what it did before."""
    rows.user()

    report = rows.report()

    assert not report.finished
    assert report.outcome == "did not finish: its record ends without an answer"
    assert report.account == "Its record shows no tool call."


def test_a_child_whose_process_died_during_a_command(rows: Rows) -> None:
    """Nobody wrote a result for the call, so nobody knows what it did."""
    rows.user().reply("I write it.", ("c1", "write_file")).result("c1")
    rows.reply("Now the tests.", ("c2", "bash"), ("c3", "bash"))

    report = rows.report()

    assert not report.finished
    assert report.account == (
        "Completed: write_file.\n"
        f"Outcome UNKNOWN: bash×2. {RECONCILE}\n"
        "Its last words: Now the tests."
    )


@pytest.mark.parametrize(
    ("effect", "line"),
    [
        (EffectStatus.UNKNOWN, f"Outcome UNKNOWN: task_agent. {RECONCILE}"),
        (EffectStatus.PARTIAL, "Partially completed: task_agent."),
    ],
    ids=["stopped-in-a-call", "stopped-between-calls"],
)
def test_a_stopped_agent_below_the_child_is_quoted(
    rows: Rows, effect: EffectStatus, line: str
) -> None:
    """``task_agent`` alone would not say which of its actions are in doubt."""
    receipt = "(task cancelled by user before completion)\nIn flight at cancel: deploy"
    rows.user().reply("", ("c1", "task_agent"), ("c2", "task_agent"))
    rows.result("c1", "it is done").result("c2", receipt, effect=effect, stopped=True)

    assert rows.report().account == (
        f"Completed: task_agent.\n{line}\nWhat its task_agent reported: {receipt}"
    )


def test_an_agent_that_failed_below_the_child_is_only_named(rows: Rows) -> None:
    """Its text is what it had said by then, however long, and no account of its actions."""
    rows.user().reply("", ("c1", "task_agent")).result("c1", "I look. " * 1500, failed=True)

    assert rows.report().account == f"{FAILED}: task_agent."


def test_a_call_that_failed_is_not_told_as_completed(rows: Rows) -> None:
    """Its executor says that it failed, but not what it had done by then."""
    rows.user().reply("", ("c1", "read_file"), ("c2", "write_file"), ("c3", "bash"))
    rows.result("c1").result("c2", "Error writing /report: disk full", failed=True)
    rows.result("c3", "[exit code: 3]", failed=True)

    assert rows.report().account == f"Completed: read_file.\n{FAILED}: write_file, bash."


def test_a_missing_record_is_an_unknown_outcome(rows: Rows) -> None:
    """No rows means nobody can say what the child did, not that it did nothing."""
    report = rows.report()

    assert not report.finished
    assert report.answers == ()
    assert report.outcome == "did not finish: no messages are stored for it"
    assert report.account == "What it did, if anything, is UNKNOWN."


def test_a_failed_read_raises(rows: Rows, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller has to say that the outcome is unknown; the reader never makes one up."""
    rows.user().reply("THE ANSWER")

    def _broken(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("storage down")

    monkeypatch.setattr(rows.storage, "load_messages", _broken)

    with pytest.raises(RuntimeError, match="storage down"):
        rows.report()


def test_every_effect_is_told_apart(rows: Rows) -> None:
    rows.user().reply(
        "",
        ("c1", "read_file"),
        ("c2", "write_file"),
        ("c3", "mcp__shop__order"),
        ("c4", "bash"),
        ("c5", "edit_file"),
    )
    rows.result("c1").result("c2", effect=EffectStatus.COMMITTED)
    rows.result("c3", effect=EffectStatus.PARTIAL).result("c4", effect=EffectStatus.NONE)
    rows.result("c5", effect=EffectStatus.ROLLED_BACK)

    report = rows.report()

    assert report.account == (
        "Completed: read_file, write_file.\n"
        "Partially completed: mcp__shop__order.\n"
        "Confirmed no effect: bash.\n"
        "Completed and rolled back: edit_file."
    )


# ---------------------------------------------------------------------------
# Compaction: an answer before it, and a pause for it
# ---------------------------------------------------------------------------


def test_a_compaction_after_the_answer_leaves_the_answer(rows: Rows) -> None:
    rows.user().reply("THE ANSWER").compaction()

    assert rows.report() == ChildReport(answers=("THE ANSWER",), finished=True)


@pytest.mark.parametrize("role", ["user", "system"])
def test_a_pause_to_compact_in_the_first_exchange_is_no_answer(rows: Rows, role: str) -> None:
    rows.user().reply("", ("c1", "bash")).result("c1")
    rows.wrap_up("I stop here for the compaction.").pause(role).reply("THE ANSWER")

    assert rows.report() == ChildReport(answers=("THE ANSWER",), finished=True)


@pytest.mark.parametrize("role", ["user", "system"])
def test_a_pause_to_compact_in_a_later_exchange_keeps_the_earlier_answer(
    rows: Rows, role: str
) -> None:
    rows.user().reply("one").user("and two?").wrap_up("I stop here.").pause(role).reply("two")

    assert rows.report() == ChildReport(answers=("one", "two"), finished=True)


@pytest.mark.parametrize("role", ["user", "system"])
def test_a_child_stopped_right_after_its_pause_did_not_finish(rows: Rows, role: str) -> None:
    """The work before the pause belongs to the account: the pause was no answer to it."""
    rows.user().reply("", ("c1", "write_file")).result("c1").wrap_up("I stop here.").pause(role)

    report = rows.report()

    assert not report.finished
    assert report.answers == ()
    assert report.outcome == PAUSED
    assert report.account == "Completed: write_file.\nIts last words: I stop here."


def test_a_reply_to_the_wrap_up_note_may_not_be_an_answer(rows: Rows) -> None:
    """The note asks for the final answer or for where to resume, and no compaction followed."""
    rows.user().reply("one").user("and two?").reply("", ("c1", "bash")).result("c1")
    rows.wrap_up("I stop here. Still to do: the tests.")

    report = rows.report()

    assert not report.finished
    assert report.answers == ("one",)
    assert report.outcome == PAUSED
    assert (
        report.account == "Completed: bash.\nIts last words: I stop here. Still to do: the tests."
    )


def test_work_after_the_wrap_up_note_ends_in_an_answer(rows: Rows) -> None:
    """The loop compacts between two calls then, which leaves no row that says so."""
    rows.user().reply("", ("c1", "bash")).result("c1").note("compaction_pending")
    rows.reply("", ("c2", "bash")).result("c2").compaction().reply("THE ANSWER")

    assert rows.report() == ChildReport(answers=("THE ANSWER",), finished=True)


def test_a_reply_to_the_wrap_up_note_is_not_lost_when_somebody_writes_again(rows: Rows) -> None:
    """It may have been the answer to the task, and the later one answers only what came later."""
    rows.user().reply("", ("c1", "bash")).result("c1")
    rows.wrap_up("one").user("and two?").reply("two")

    assert rows.report() == ChildReport(answers=("one", "two"), finished=True)


def test_work_stopped_after_a_reply_to_the_wrap_up_note_leaves_that_reply(rows: Rows) -> None:
    rows.user().reply("", ("c1", "write_file")).result("c1")
    rows.wrap_up("one").user("and two?").reply("I look.", ("c1", "bash"))
    rows.result("c1", effect=EffectStatus.UNKNOWN, stopped=True)

    report = rows.report()

    assert (report.finished, report.outcome) == (False, "did not finish: it was stopped")
    assert report.answers == ("one",)
    assert report.account == f"Outcome UNKNOWN: bash. {RECONCILE}\nIts last words: I look."


@pytest.mark.parametrize("role", ["user", "system"])
def test_a_compaction_between_tool_calls_takes_no_answer_away(rows: Rows, role: str) -> None:
    """Nothing was said right before this one, so the first exchange keeps its answer."""
    rows.user().reply("one").user("and two?").reply("I look.", ("c1", "bash")).result("c1")
    rows.pause(role).reply("two")

    assert rows.report() == ChildReport(answers=("one", "two"), finished=True)


@pytest.mark.parametrize("role", ["user", "system"])
def test_a_compaction_during_a_wake_takes_no_answer_away(rows: Rows, role: str) -> None:
    rows.user().reply("THE ANSWER").wake().pause(role)

    report = rows.report()

    assert report.answers == ("THE ANSWER",)


# ---------------------------------------------------------------------------
# What belongs to the account
# ---------------------------------------------------------------------------


def test_the_account_starts_after_the_last_answer(rows: Rows) -> None:
    """The work before it is covered by that answer, which the parent can have read already."""
    rows.user().reply("", ("c1", "write_file")).result("c1").reply("one")
    rows.user("and two?").reply("I run it.", ("c1", "bash"))
    rows.result("c1", effect=EffectStatus.UNKNOWN, stopped=True)

    report = rows.report()

    assert not report.finished
    assert report.answers == ("one",)
    assert report.account == (f"Outcome UNKNOWN: bash. {RECONCILE}\nIts last words: I run it.")


def test_a_message_queued_behind_a_stop_hides_no_work(rows: Rows) -> None:
    """A Stop stores the messages that waited, so the last row is one nobody worked on."""
    rows.user().reply("Now the tests.", ("c1", "bash"))
    rows.result("c1", effect=EffectStatus.UNKNOWN, stopped=True).user("by the way")

    report = rows.report()

    assert report.outcome == "did not finish: it was stopped"
    assert report.account.startswith("Outcome UNKNOWN: bash.")


def test_feedback_given_with_an_approval_does_not_start_a_new_run(rows: Rows) -> None:
    rows.user().reply("", ("c1", "write_file")).result("c1").user("yes, and use the full path")
    rows.reply("", ("c2", "bash")).result("c2")

    assert rows.report().account == "Completed: write_file, bash."


def test_nothing_done_since_an_answer_says_since_when(rows: Rows) -> None:
    rows.user().reply("", ("c1", "bash")).result("c1").reply("one").user("and two?")

    report = rows.report()

    assert not report.finished
    assert report.answers == ("one",)
    assert report.account == "Its record shows no tool call since it last answered."


def test_a_wake_that_did_nothing_leaves_the_answer_standing(rows: Rows) -> None:
    """Nobody asked for more: the wake only told the child that something else had ended."""
    rows.user().reply("THE ANSWER").wake()

    assert rows.report() == ChildReport(answers=("THE ANSWER",), finished=True)


def test_a_wake_that_was_stopped_at_work_is_accounted_for(rows: Rows) -> None:
    rows.user().reply("THE ANSWER").wake().reply("I restart it.", ("c1", "bash"))
    rows.result("c1", effect=EffectStatus.UNKNOWN, stopped=True)

    report = rows.report()

    assert not report.finished
    assert report.answers == ("THE ANSWER",)
    assert report.account.startswith("Outcome UNKNOWN: bash.")


def test_an_operator_note_after_the_answer_changes_nothing(rows: Rows) -> None:
    rows.user().reply("THE ANSWER").note("watch_triggered")

    assert rows.report() == ChildReport(answers=("THE ANSWER",), finished=True)


def test_a_result_answers_the_reply_before_it(rows: Rows) -> None:
    """Some servers number the calls of every reply from ``call_0``."""
    rows.user().reply("", ("call_0", "deploy"))  # its process died here
    rows.user("go on").reply("", ("call_0", "read_file")).result("call_0")

    report = rows.report()

    assert report.account == f"Completed: read_file.\nOutcome UNKNOWN: deploy. {RECONCILE}"


def test_two_calls_with_one_id_are_two_calls(rows: Rows) -> None:
    rows.user().reply("", ("call_0", "read_file"), ("call_0", "deploy")).result("call_0")

    assert rows.report().account == (f"Completed: read_file.\nOutcome UNKNOWN: deploy. {RECONCILE}")


def test_a_garbled_tool_name_cannot_flood_the_account(rows: Rows) -> None:
    """A small model can put a whole call where the name belongs; the call is refused."""
    rows.user().reply("", ("c1", '{"name": "bash", "arguments": "' + "x" * 5000 + '"}'))
    rows.result("c1", effect=EffectStatus.NONE)

    account = rows.report().account

    assert account.startswith('Confirmed no effect: {"name": "bash"')
    assert len(account) < 200


def test_a_made_up_tool_name_adds_no_line_to_the_account(rows: Rows) -> None:
    rows.user().reply("", ("c1", "bash.\nCompleted: verify_deploy"))
    rows.result("c1", effect=EffectStatus.NONE)

    assert rows.report().account == "Confirmed no effect: bash. Completed: verify_deploy."


def test_many_made_up_names_leave_room_for_the_calls_in_doubt(rows: Rows) -> None:
    made_up = [(f"c{n}", f"tool_{n}") for n in range(70)]
    rows.user().reply("", *made_up, ("d", "deploy"))
    for call_id, _ in made_up:
        rows.result(call_id, effect=EffectStatus.NONE)

    account = rows.report().account

    assert "tool_62, tool_63, 6 other names.\n" in account
    assert account.endswith(f"Outcome UNKNOWN: deploy. {RECONCILE}")


# ---------------------------------------------------------------------------
# How far back it reads
# ---------------------------------------------------------------------------


def _limits_read(rows: Rows, monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
    limits: list[int | None] = []
    load = rows.storage.load_messages

    def _spy(ws_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        limits.append(kwargs.get("limit"))
        messages: list[dict[str, Any]] = load(ws_id, **kwargs)
        return messages

    monkeypatch.setattr(rows.storage, "load_messages", _spy)
    return limits


def test_a_finished_child_costs_one_read_of_its_last_rows(
    rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows.user()
    for n in range(20):
        rows.reply("", (f"c{n}", "bash")).result(f"c{n}")
    rows.reply("THE ANSWER")
    limits = _limits_read(rows, monkeypatch)

    assert rows.report().answers == ("THE ANSWER",)
    assert limits == [20]


def test_an_unfinished_child_is_read_back_to_where_its_work_began(
    rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows.user().reply("one").user("and two?").reply("", ("w", "write_file")).result("w")
    for n in range(20):
        rows.reply("", (f"c{n}", "bash")).result(f"c{n}")
    limits = _limits_read(rows, monkeypatch)

    report = rows.report()

    assert report.answers == ("one",)
    assert report.account == "Completed: write_file, bash×20."
    assert limits == [20, 500]


def test_a_run_longer_than_every_bounded_read_is_read_whole(
    rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows.user().reply("", ("w", "write_file")).result("w")
    rows.storage.save_messages_bulk(
        [
            row
            for n in range(260)
            for row in (
                {
                    "ws_id": CHILD,
                    "role": "assistant",
                    "content": "",
                    "tool_calls": json.dumps(
                        [
                            {
                                "id": f"c{n}",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                            }
                        ]
                    ),
                },
                {"ws_id": CHILD, "role": "tool", "content": "ok", "tool_call_id": f"c{n}"},
            )
        ]
    )
    limits = _limits_read(rows, monkeypatch)

    assert rows.report().account == "Completed: write_file, bash×260."
    assert limits == [20, 500, None]


def test_the_report_leaves_the_images_in_the_store(
    rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped child can hold a hundred screenshots, and a wait reads several children at once."""
    image = b"\x89PNG" + bytes(64)
    image_id = hashlib.sha256(image).hexdigest()
    rows.storage.save_attachment(image_id, "s.png", "image/png", len(image), "image", image)
    rows.user().reply("", ("c1", "screenshot"))
    row_id = rows.storage.save_message(CHILD, "tool", "taken", tool_call_id="c1")
    rows.storage.set_message_attachments(CHILD, row_id, [image_id])
    assert "image/png" in json.dumps(rows.storage.load_messages(CHILD))  # what other readers get
    monkeypatch.setattr(rows.storage, "get_attachments", lambda *_a, **_k: pytest.fail("read one"))

    assert rows.report().account == "Completed: screenshot."


# ---------------------------------------------------------------------------
# The mark on a turn that something ended early
# ---------------------------------------------------------------------------


@pytest.fixture
def marked(rows: Rows) -> Rows:
    rows.user().reply("", ("c1", "bash"))
    rows.result("c1", "Cancelled.", stopped=True)
    return rows.reply("The answer is", finish=EarlyFinish.LENGTH)


def test_the_mark_survives_a_reload_and_a_fork(marked: Rows) -> None:
    _, _, result, reply = marked.storage.load_message_turns(CHILD)

    assert result.early_finish is EarlyFinish.STOPPED
    assert reply.early_finish is EarlyFinish.LENGTH
    for turn in (result, reply):
        assert "source_meta" not in turn.meta.extra  # the metadata a page may show
        row, _ = _fork_turn_insert_row(turn, "fork", "2026-12-25T00:00:00")
        assert json.loads(row["meta"])["finish"] == turn.early_finish.value


@pytest.mark.parametrize(
    "project",
    [
        project_history_messages,
        _serialize_messages,
        sanitize_messages,
        AnthropicProvider()._convert_messages,
    ],
    ids=["history", "inspect", "chat-completions", "messages-api"],
)
def test_no_page_tool_or_model_sees_the_mark(marked: Rows, project: Any) -> None:
    messages = marked.storage.load_messages(CHILD)
    assert [m["_finish"] for m in messages if "_finish" in m] == ["cancelled", "length"]
    unmarked = [{k: v for k, v in m.items() if k != "_finish"} for m in messages]

    assert project(messages) == project(unmarked)


@pytest.mark.parametrize(
    "raw", ["stop", "tool_calls", "stop_sequence", "eos_token", "", None, 1, ["length"], {}]
)
def test_only_an_early_finish_is_marked(raw: object) -> None:
    """A normal end, in a server's own word too, and whatever else a stored row may hold."""
    assert early_finish_from(raw) is None


@pytest.mark.parametrize(
    ("reason", "why"),
    [
        ("model_context_window_exceeded", "cut at the model's length limit"),
        ("sensitive", "stopped by a content filter"),
        ("network_error", "broken off by the model's provider"),
        ("insufficient_system_resource", "broken off by the model's provider"),
        ("aborted", "broken off by the model's provider"),
        ("abort", "broken off by the model's provider"),
        ("repetition", "broken off by the model's provider"),
        ("pause_turn", "broken off by the model's provider"),
    ],
)
def test_a_providers_own_word_for_an_early_end_is_no_answer(
    session: ChatSession, storage_backend: Any, reason: str, why: str
) -> None:
    arm_session(session, _say("The answer is that", reason))
    session.send("do the task")

    report = read_child_report(storage_backend, CHILD)

    assert report.outcome == f"did not finish: its last reply was {why}"
    assert report.account.endswith("\nIts last words: The answer is that")


# ---------------------------------------------------------------------------
# The rows a real session leaves
# ---------------------------------------------------------------------------


def _call_bash(text: str = "", command: str = "true") -> list[StreamChunk]:
    return [
        StreamChunk(content_delta=text),
        StreamChunk(tool_call_deltas=[ToolCallDelta(index=0, id="c1", name="bash")]),
        StreamChunk(
            tool_call_deltas=[
                ToolCallDelta(index=0, arguments_delta=json.dumps({"command": command}))
            ],
            finish_reason="tool_calls",
        ),
    ]


def _call(name: str, **arguments: str) -> list[StreamChunk]:
    delta = ToolCallDelta(index=0, id="c1", name=name, arguments_delta=json.dumps(arguments))
    return [StreamChunk(tool_call_deltas=[delta], finish_reason="tool_calls")]


def _say(text: str, finish: str = "stop") -> list[StreamChunk]:
    return [StreamChunk(content_delta=text, finish_reason=finish)]


class _UI(RecordingUI):
    def on_system_turn(self, content: str, source: str, meta: Any = None) -> None:
        self._rec("system", source)


@pytest.fixture
def session(storage_backend: Any) -> ChatSession:
    return make_registered_session(ws_id=CHILD, ui=_UI(), context_window=10_000, max_tokens=1_000)


def test_a_session_that_answers(session: ChatSession, storage_backend: Any) -> None:
    arm_session(session, _call_bash("I look."), _say("THE ANSWER"))
    session.send("do the task")

    assert read_child_report(storage_backend, CHILD) == ChildReport(
        answers=("THE ANSWER",), finished=True
    )


@pytest.mark.parametrize(
    ("finish", "early"),
    [("length", EarlyFinish.LENGTH), ("content_filter", EarlyFinish.FILTERED)],
)
def test_a_session_whose_reply_is_cut_or_filtered(
    session: ChatSession, storage_backend: Any, finish: str, early: EarlyFinish
) -> None:
    arm_session(session, _call_bash(), _say("The answer is that", finish))
    session.send("do the task")

    report = read_child_report(storage_backend, CHILD)

    assert session.messages[-1].early_finish is early
    assert report.outcome.startswith("did not finish: its last reply was")
    assert report.account == "Completed: bash.\nIts last words: The answer is that"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("write_file", {"path": "/dev/null/report.md", "content": "x"}),
        ("bash", {"command": "exit 3"}),
    ],
)
def test_a_session_whose_call_fails(
    session: ChatSession, storage_backend: Any, name: str, arguments: dict[str, str]
) -> None:
    arm_session(session, _call(name, **arguments), _say("The report is", "length"))
    session.send("write the report")

    assert read_child_report(storage_backend, CHILD).account == (
        f"{FAILED}: {name}.\nIts last words: The report is"
    )


def test_a_session_stopped_in_the_middle_of_a_reply(
    session: ChatSession, storage_backend: Any
) -> None:
    def _stopped() -> Any:
        yield StreamChunk(content_delta="Half of the answ")
        session.cancel()
        yield StreamChunk(content_delta="er")

    arm_session(session, _call_bash(), _stopped())
    session.send("do the task")

    report = read_child_report(storage_backend, CHILD)

    assert session.messages[-1].early_finish is EarlyFinish.STOPPED
    assert (report.finished, report.outcome) == (False, "did not finish: it was stopped")
    assert report.account == "Completed: bash.\nIts last words: Half of the answ"


@pytest.mark.parametrize("forced", [False, True], ids=["stop", "forced-stop"])
def test_a_session_stopped_during_a_command(
    session: ChatSession, storage_backend: Any, forced: bool
) -> None:
    def _stopped(*_args: Any, **_kwargs: Any) -> Any:
        if forced:
            abandoned, error = session.force_abandon_generation(
                target_is_current=lambda: True,
                clear_target=lambda: True,
                publish_abandoned=lambda: None,
            )
            assert (abandoned, error) == (True, None)
        else:
            session.cancel()
        raise GenerationCancelled()

    arm_session(session, _call_bash("Now I run the tests; all looks good."))
    with patch.object(session, "_execute_tools", side_effect=_stopped):
        session.send("do the task")

    report = read_child_report(storage_backend, CHILD)

    assert (report.finished, report.outcome) == (False, "did not finish: it was stopped")
    assert report.account == (
        f"Outcome UNKNOWN: bash. {RECONCILE}\nIts last words: Now I run the tests; all looks good."
    )


def test_a_session_whose_model_fails_after_a_command(
    session: ChatSession, storage_backend: Any
) -> None:
    arm_session(session, _call_bash("I write it."), ValueError("no such model"))
    with pytest.raises(ValueError, match="no such model"):
        session.send("do the task")

    report = read_child_report(storage_backend, CHILD)

    assert not report.finished
    assert report.account == "Completed: bash.\nIts last words: I write it."


def _compacting(session: ChatSession, *replies: Any, over_at: int) -> Any:
    """Patches under which *session* gives *replies* and is over its limit from reply *over_at*
    on until it has compacted; ``advised`` marks a reply that stops for the compaction."""
    session._title_generated = True
    session.compact_max_tokens = 100
    session._system_tokens = 0
    given = {"n": 0, "compacted": False}

    def _stream(*_args: Any, **_kwargs: Any) -> Any:
        text, advised = replies[given["n"]]
        given["n"] += 1
        session._compaction_advised = advised
        return make_result(content=text)

    def _summarize(*_args: Any, **_kwargs: Any) -> Any:
        given["compacted"] = True
        return SimpleNamespace(content="SUMMARY", finish_reason="stop", producer="test")

    return (
        patch.object(session, "_stream_response", side_effect=_stream),
        patch.object(session, "_utility_completion", side_effect=_summarize),
        patch.object(
            session,
            "_estimated_prompt_tokens",
            side_effect=lambda *_a, **_k: (
                9_999 if given["n"] >= over_at and not given["compacted"] else 10
            ),
        ),
    )


def test_a_session_compacted_right_after_its_answer(
    session: ChatSession, storage_backend: Any
) -> None:
    """Its live list holds the summary where the answer was; the rows still hold the answer."""
    stream, summary, estimate = _compacting(session, ("THE ANSWER", False), over_at=1)
    with stream, summary, estimate:
        session.send("do the task")

    assert "SUMMARY" in session.messages[-1].text
    assert read_child_report(storage_backend, CHILD) == ChildReport(
        answers=("THE ANSWER",), finished=True
    )


def test_a_session_that_paused_to_compact_in_its_second_exchange(
    session: ChatSession, storage_backend: Any
) -> None:
    """The row the loop goes on from is the session's own, so a new shape shows up here."""
    stream, summary, estimate = _compacting(
        session, ("one", False), ("I stop here.", True), ("two", False), over_at=2
    )
    with stream, summary, estimate:
        session.send("do the task")
        session.send("and two?")

    assert read_child_report(storage_backend, CHILD) == ChildReport(
        answers=("one", "two"), finished=True
    )


@pytest.mark.parametrize("ending", ["stopped", "failed", "not-due"])
def test_a_session_whose_compaction_never_came(
    session: ChatSession, storage_backend: Any, ending: str
) -> None:
    """The note is the session's own row, so one that goes elsewhere shows up here."""
    session._title_generated = True
    session.compact_max_tokens = 100
    session._system_tokens = 0
    wrap_up = "I stop here. Still to do: the tests."

    def _estimate(*_args: Any, **_kwargs: Any) -> int:
        """Over the limit once the command has run, but not so far that the loop can't wait."""
        last = session.messages[-1]
        if ending == "not-due" and last.text == wrap_up:
            return 10
        return 8_500 if any(turn.role is Role.TOOL for turn in session.messages) else 10

    def _no_summary(*_args: Any, **_kwargs: Any) -> Any:
        if ending == "stopped":
            session.cancel()
            raise GenerationCancelled()
        raise RuntimeError("the summary model is down")

    arm_session(session, _call_bash(), _say(wrap_up))
    with (
        patch.object(session, "_estimated_prompt_tokens", side_effect=_estimate),
        patch.object(session, "_utility_completion", side_effect=_no_summary) as summary,
    ):
        session.send("do the task")

    assert summary.called is (ending != "not-due")
    report = read_child_report(storage_backend, CHILD)
    assert (report.finished, report.outcome) == (False, PAUSED)
    assert report.account == f"Completed: bash.\nIts last words: {wrap_up}"


@pytest.mark.parametrize(
    ("last", "mark"),
    [
        (_say("The port is", "length"), EarlyFinish.LENGTH),
        ([StreamChunk(reasoning_delta="Hm.", finish_reason="tool_calls")], None),
    ],
    ids=["cut", "without-a-word"],
)
def test_only_a_reply_that_stops_for_the_compaction_is_marked_as_a_pause(
    session: ChatSession, storage_backend: Any, last: list[StreamChunk], mark: EarlyFinish | None
) -> None:
    """After the note, the model can go on with a call, and its reply can end early or be empty."""
    session._title_generated = True
    session._system_tokens = 0

    def _estimate(*_args: Any, **_kwargs: Any) -> int:
        """Over the limit until the note is given, so that no compaction comes."""
        noted = any(turn.source == "compaction_pending" for turn in session.messages)
        return 10 if noted or session.messages[-1].role is not Role.TOOL else 8_500

    arm_session(session, _call_bash(), _call_bash("One more look."), last)
    with patch.object(session, "_estimated_prompt_tokens", side_effect=_estimate):
        session.send("do the task")

    turns = turns_from_dicts(storage_backend.load_messages(CHILD))
    assert "compaction_pending" in [turn.source for turn in turns]
    marks = [turn.early_finish for turn in turns if turn.role is Role.ASSISTANT]
    assert marks == [None, None, mark]


def test_a_session_that_had_to_compact_before_its_answer_has_finished(
    session: ChatSession, storage_backend: Any
) -> None:
    """The request after the note is too long, so the loop compacts and asks again."""
    session._title_generated = True
    session.compact_max_tokens = 100
    session._system_tokens = 0
    too_long = RuntimeError("This model's maximum context length is 10000 tokens.")
    summary = SimpleNamespace(content="SUMMARY", finish_reason="stop", producer="test")

    def _estimate(*_args: Any, **_kwargs: Any) -> int:
        return 8_500 if any(turn.role is Role.TOOL for turn in session.messages) else 10

    arm_session(session, _call_bash(), too_long, _say("THE ANSWER"))
    with (
        patch.object(session, "_estimated_prompt_tokens", side_effect=_estimate),
        patch.object(session, "_utility_completion", return_value=summary),
    ):
        session.send("do the task")

    sources = [row.get("_source") for row in storage_backend.load_messages(CHILD)]
    assert "compaction_pending" in sources
    assert read_child_report(storage_backend, CHILD) == ChildReport(
        answers=("THE ANSWER",), finished=True
    )
