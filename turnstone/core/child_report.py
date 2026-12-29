"""What a child workstream did, read from its stored rows.

The one place that says whether a child answered, and what it did if it didn't.  Only its rows can
tell.  Its state can't: ``idle`` covers a finished child and a stopped one alike.  Its live message
list can't either: a compaction puts a summary where the answer was.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from turnstone.core.trajectory import (
    STOPPED_REPLY_NOTE,
    EarlyFinish,
    EffectStatus,
    Role,
    turns_from_dicts,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from turnstone.core.trajectory import ToolCall, Turn

# How many of the last rows each read loads, until they hold an answer.  A finished child has one
# within the first read; the work of an unfinished one begins after its last answer, however far
# back that is.
_READ_LIMITS: tuple[int | None, ...] = (20, 500, None)

# The source of the row that the loop goes on from after a compaction, whatever that row's role.
_RESUME_SOURCE = "compaction_resume"

# The tool whose result can say more about its own actions than its name does.
_AGENT_TOOL = "task_agent"

# What the report on a sub-agent quotes of its model begins with one of these, and comes last.
_LAST_WORDS = "Its last words: "
EARLIER_ANSWERS = "What it had answered: "
_QUOTED = re.compile(f"\n(?:{_LAST_WORDS}|{EARLIER_ANSWERS}).*", re.DOTALL)

# A model can put a whole call where a tool's name belongs, and make up a new name for every call.
_TOOL_NAME_CAP = 128
_TOOL_NAMES_LISTED = 64

_OUTCOMES = {
    None: "did not finish: its record ends without an answer",
    EarlyFinish.LENGTH: "did not finish: its last reply was cut at the model's length limit",
    EarlyFinish.FILTERED: "did not finish: its last reply was stopped by a content filter",
    EarlyFinish.BROKEN_OFF: "did not finish: its last reply was broken off by the model's provider",
    EarlyFinish.STOPPED: "did not finish: it was stopped",
    # It is asked for its final answer or else for where to resume, so the reply can be either.
    EarlyFinish.PAUSED: (
        "may not have finished: it was asked to pause so that its context could be compacted, and "
        "did not go on, so its last words may be its answer or only an interim state"
    ),
}

# What became of a call, in the order of the account.  ``None`` stands for one that failed and whose
# executor doesn't say what it had done by then.
_EFFECT_LABELS: tuple[tuple[EffectStatus | None, str], ...] = (
    (EffectStatus.COMMITTED, "Completed"),
    (EffectStatus.PARTIAL, "Partially completed"),
    (None, "Ended with an error, and may still have had an effect"),
    (EffectStatus.NONE, "Confirmed no effect"),
    (EffectStatus.ROLLED_BACK, "Completed and rolled back"),
)


@dataclass(frozen=True, slots=True)
class ChildReport:
    """How a child ended and, when that wasn't with an answer, what it did since its last one.

    ``answers`` are the replies that each ended an exchange, as written, oldest first.  There is
    more than one when somebody wrote to the child after it had answered.  They go back as far as
    the rows that were read.  The other fields are empty for a child that ``finished``.

    ``outcome`` says how it ended, as in "it did not finish: it was stopped".  ``account`` says what
    it completed, what failed, what had no effect and what is UNKNOWN, and ends with its last words,
    if any.  ``effects`` is the account without what a model wrote, here or further down.
    ``effect_status`` sums it up for the call that a sub-agent ran for: UNKNOWN if anything is in
    doubt, else PARTIAL if it did anything.
    """

    answers: tuple[str, ...]
    finished: bool
    outcome: str = ""
    account: str = ""
    effects: str = ""
    effect_status: EffectStatus | None = None


# No rows mean that nobody can say what the child did, not that it did nothing.
NO_RECORD = ChildReport(
    (),
    False,
    outcome="did not finish: no messages are stored for it",
    account="What it did, if anything, is UNKNOWN.",
    effects="What it did, if anything, is UNKNOWN.",
    effect_status=EffectStatus.UNKNOWN,
)


class _ConversationRows(Protocol):
    def load_messages(
        self,
        ws_id: str,
        *,
        limit: int | None = None,
        repair: bool = True,
        attachments: bool = True,
    ) -> list[dict[str, Any]]: ...


def read_child_report(storage: _ConversationRows, ws_id: str) -> ChildReport:
    """Read back from *ws_id*'s last row to its last answer and report on it.

    A failed read raises, and the caller has to say that the outcome is unknown: it is neither an
    answer nor "nothing happened".
    """
    for limit in _READ_LIMITS:
        # The repair would drop a last reply whose calls have no results: the very calls nobody
        # knows the outcome of.  The images of a long record would fill the reader's memory.
        rows = storage.load_messages(ws_id, limit=limit, repair=False, attachments=False)
        report = child_report(turns_from_dicts(rows))
        if report.answers:
            break
    return report


def child_report(turns: Sequence[Turn]) -> ChildReport:
    """Report on a child from *turns*, its stored rows, oldest first.

    The rows of the whole conversation give every answer.  Rows that begin after its first one are
    enough to say how it ended, if they hold its last answer.
    """
    if not turns:
        return NO_RECORD
    ends: list[int] = []  # the replies that each ended an exchange
    last = -1  # the last row that isn't an operator's note
    for i, turn in enumerate(turns):
        if turn.source == _RESUME_SOURCE and ends and ends[-1] == last:
            ends.pop()  # It was a pause: the loop compacted and went on from here.
        if turn.role is Role.SYSTEM:
            continue
        if (
            turn.role is Role.ASSISTANT
            and turn.text.strip()
            and not turn.tool_calls
            and turn.early_finish in (None, EarlyFinish.PAUSED)
        ):
            ends.append(i)
        last = i
    # A user row with a source is a wake or a pause, which nobody typed.  It asks for nothing, so an
    # answer stands until the child goes on working.
    finished = bool(ends) and all(
        turn.role is Role.SYSTEM or (turn.role is Role.USER and turn.source)
        for turn in turns[ends[-1] + 1 :]
    )
    if finished and turns[ends[-1]].early_finish is EarlyFinish.PAUSED:
        # Nothing tells an answer from a pause here.  Once somebody has written to the child again,
        # it is one of the replies like any other, so that its text is never lost.
        ends.pop()
        finished = False
    answers = tuple(turns[i].text for i in ends)
    if finished:
        return ChildReport(answers, True)
    return _unfinished(turns[ends[-1] + 1 :] if ends else turns, answers)


def _unfinished(turns: Sequence[Turn], answers: tuple[str, ...]) -> ChildReport:
    """Report on a child that didn't answer, from the *turns* since the last of its *answers*."""
    effects = {effect: collections.Counter[str]() for effect in (*EffectStatus, None)}
    pending: list[ToolCall] = []
    agent_reports: list[str] = []
    outcome = _OUTCOMES[None]
    last_words = ""
    for turn in turns:
        if turn.role is Role.ASSISTANT:
            # A result belongs to the reply right before it: some servers give the calls of every
            # reply the same ids.  A call left without one is of unknown outcome.
            effects[EffectStatus.UNKNOWN].update(map(_tool_name, pending))
            pending = list(turn.tool_calls)
            last_words = turn.text.removesuffix(STOPPED_REPLY_NOTE).strip() or last_words
        elif turn.role is Role.TOOL:
            call = next((call for call in pending if call.id == turn.tool_call_id), None)
            if call is not None:
                pending.remove(call)
            name = _tool_name(call)
            effect = turn.effect_status
            if effect is None and not turn.is_error:
                # The call returned.  That is no proof of success: a command can have exited with 1,
                # or still run in the background.
                effect = EffectStatus.COMMITTED
            effects[effect][name] += 1
            if name == _AGENT_TOOL and effect in (EffectStatus.UNKNOWN, EffectStatus.PARTIAL):
                # A stopped one accounts for its actions.  The text of one that failed doesn't, and
                # can be long.
                agent_reports.append(turn.text)
        else:
            continue
        outcome = _OUTCOMES[turn.early_finish]
    effects[EffectStatus.UNKNOWN].update(map(_tool_name, pending))

    lines = [
        f"{label}: {_tally(effects[effect])}."
        for effect, label in _EFFECT_LABELS
        if effects[effect]
    ]
    if effects[EffectStatus.UNKNOWN]:
        lines.append(
            f"Outcome UNKNOWN: {_tally(effects[EffectStatus.UNKNOWN])}. Those actions may have "
            "completed, partially executed, or caused side effects; reconcile before re-running."
        )
    lines.extend(f"What its {_AGENT_TOOL} reported: {text}" for text in agent_reports)
    if not lines:
        # No proof that it did nothing: a Retry removes the rows of what it did before.
        since = " since it last answered" if answers else ""
        lines.append(f"Its record shows no tool call{since}.")
    account = "\n".join(lines)
    in_doubt = effects[EffectStatus.UNKNOWN] or effects[None]
    # What it did before an answer isn't in the account.
    did_something = answers or effects[EffectStatus.COMMITTED] or effects[EffectStatus.PARTIAL]
    status = EffectStatus.PARTIAL if did_something else EffectStatus.NONE
    return ChildReport(
        answers,
        False,
        outcome=outcome,
        account=f"{account}\n{_LAST_WORDS}{last_words}" if last_words else account,
        effects="\n".join(_QUOTED.sub("", line) for line in lines),
        effect_status=EffectStatus.UNKNOWN if in_doubt else status,
    )


def _tool_name(call: ToolCall | None) -> str:
    # The model made the name up, and a line break in it could pass for a line of the account.
    name = " ".join(call.name.split()) if call is not None else ""
    if len(name) > _TOOL_NAME_CAP:
        name = name[:_TOOL_NAME_CAP] + "…"
    return name or "tool"


def _tally(names: collections.Counter[str]) -> str:
    listed = [f"{name}×{count}" if count > 1 else name for name, count in names.items()]
    if len(listed) > _TOOL_NAMES_LISTED:
        listed[_TOOL_NAMES_LISTED:] = [f"{len(listed) - _TOOL_NAMES_LISTED} other names"]
    return ", ".join(listed)
