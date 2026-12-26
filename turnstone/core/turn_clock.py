"""The conversation's clock: read when something reaches the model, rendered from what was stored.

A model has no clock.  It learns the time from its context, and a time that is read again on every
request changes the prompt prefix each time the clock moves: the prompt cache misses, and models
that bind their thinking to the prefix lose it.  So the clock is read once, when a user message or a
tool result enters the conversation, and the time is stored with that turn
(:class:`~turnstone.core.trajectory.TurnTime`).  The operator note that the loop goes on from after
a compaction is stored with one too, since the summary replaced every time the model had been given,
and the notices of a wake with the wake's, whose own turn has no text for a summary to keep.
Every request renders the stored value, so a turn sends the same bytes for as long as this module
says it the same way: a change to :data:`BREAK` or to the wording below also changes what saved
conversations send, and costs each its cache once.

What a model sees (:func:`turnstone.core.lowering.add_times`):

* a tool result closes with ``[received 2026-12-24T16:41:07-08:00, ran 3.2s]``;
* a user turn, a wake or that note, when it comes :data:`BREAK` or more after the last time the
  model was given, is followed by an operator note: ``Environment update: the current time is now
  ...``;
* the system prompt says that the last of these is the current time.  It holds the time the
  workstream started and the names of the server's time zone, which stay the same when the clocks
  change.

Every time is when the model receives something, so times run forward as long as the server's clock
does.  Each one carries its UTC offset, and a break is measured between instants, so a daylight
saving change needs nothing of its own.

Messages from people get no line of their own.  A line that opened every message would be a header
that a web page could copy, and models then take the page's next words for the user's.  The note
goes through the operator channel, whose markers outside text cannot forge.  Its label is part of
the design too: on its own, "it is now 16:39" straight after "what time is it?" reads like an answer
the model has already given.

The line and the note exist only in requests.  The stored text, the UI, history and exports never
hold them.

A compaction replaces the turns and their times, so the summarizer is shown when each came
(:meth:`turnstone.core.compaction.CompactionEngine.format_message_for_summary`), and the summary
says it for the things whose age can matter later.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from turnstone.core.trajectory import TurnTime

# How old the last time the model was given may be before a message brings a new one.
BREAK = timedelta(minutes=10)


def now_iso(*, timespec: str = "seconds") -> str:
    """The wall-clock time in the server's zone, as ISO 8601 with its numeric offset."""
    return datetime.now().astimezone().isoformat(timespec=timespec)


def read_clock(ran_s: float | None = None) -> TurnTime:
    """Read the clock for a turn entering the conversation now.

    *ran_s* is how long a tool call executed; leave it out for one that did not run, or whose
    run nothing measured.
    """
    return TurnTime(at=now_iso(), ran_ms=None if ran_s is None else max(0, round(ran_s * 1000)))


def zone_names() -> str:
    """The server's time zone by name: ``UTC``, or ``PST/PDT`` where the clocks change.

    An offset alone doesn't say whether they do.  Both names, because the one in force now would
    change the system prompt when it switches.  Python takes the two from January and July, so
    where a zone changed its rules this year they can be out of date; the name in force then
    stands alone.
    """
    names = [name for name in dict.fromkeys(time.tzname) if name]
    now = datetime.now().astimezone().tzname() or "UTC"
    return "/".join(names) if now in names else now


def with_zone(stored: str) -> str:
    """A stored row's time with its zone.  Storage writes UTC and leaves that out."""
    try:
        return stored if datetime.fromisoformat(stored).tzinfo else f"{stored}Z"
    except ValueError:
        return stored


def format_run_time(ran_ms: int) -> str:
    """A run time in the one or two units that matter: ``<0.1s``, ``3.2s``, ``2m05s``, ``1h02m``."""
    if ran_ms < 100:
        return "<0.1s"
    if ran_ms < 59_950:  # rounds to at most 59.9s
        return f"{ran_ms / 1000:.1f}s"
    seconds = round(ran_ms / 1000)
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    minutes = seconds // 60
    return f"{minutes // 60}h{minutes % 60:02d}m"


def received(turn_time: TurnTime) -> str:
    """When a turn came, and for a tool result how long its call ran.

    One word for every outcome: the result itself says when a call was denied, failed or stopped.
    """
    ran = "" if turn_time.ran_ms is None else f", ran {format_run_time(turn_time.ran_ms)}"
    return f"received {turn_time.at}{ran}"


def result_line(turn_time: TurnTime) -> str:
    """The line that closes a tool result."""
    return f"[{received(turn_time)}]"


def time_note(at: str) -> str:
    """The operator note that gives the time after a break."""
    return f"Environment update: the current time is now {at}."


def after_break(at: str, last_given: str) -> bool:
    """Whether a message at *at* needs a note, the model having last been given *last_given*.

    In either direction: a clock that ran ahead and was corrected has to be corrected for the
    model too.
    """
    if not last_given:
        return True
    return abs(datetime.fromisoformat(at) - datetime.fromisoformat(last_given)) >= BREAK
