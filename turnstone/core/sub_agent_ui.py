"""The UI of a running sub-agent, linked to the workstream above it.

A ``task_agent`` call runs as a workstream of its own.  Its session asks for approval in its own
UI, so a tab opened on it shows and answers its questions like any other.  A person who watches a
workstream above must see them too, so :class:`SubAgentUI` repeats them there, in the events that a
sub-agent's calls have always had:

- its **questions**, asked, answered and judged, on every stream above it.  An answer given at any
  of those levels resolves the one question (``SessionUIBase._find_question``), and approvals
  given above cover its calls (``SessionUIBase.standing_grants``);
- its own **steps**, on its parent's stream only.  Those of its own sub-agents stay one level down,
  but for the output guard's warnings: whoever answers a question has to know them.

The conversation at the top also keeps a list of the sub-agents at work below it, which its live row
shows (``SessionUIBase.sub_agent_began``).  Each level passes on that one began, waits or ended.

Its text and its reasoning stay in its own tab.  A repeat is for display: one that fails is logged
and changes no result.

One rule for the locks: a sub-agent may call up while it holds its own.  Nothing calls down while
it holds one (``SessionUIBase._open_questions``), or two threads could wait for each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from turnstone.core.log import get_logger
from turnstone.core.session_ui_base import SessionUIBase, StandingGrants

if TYPE_CHECKING:
    from collections.abc import Callable

log = get_logger(__name__)

# The states in which a workstream waits for somebody's decision.
_WAITS = frozenset({"attention", "evaluation"})
_QUESTION_EVENTS = frozenset({"approve_request", "approval_resolved", "intent_verdict"})
_STEP_EVENTS = frozenset(
    {"tool_pending", "tool_info", "tool_output_chunk", "tool_result", "output_warning"}
)


class SubAgentLink:
    """A running sub-agent's tie to the UI above it, the same for the web and the terminal."""

    ws_id: str
    #: The UI of the workstream above, while the sub-agent runs.
    _above: Any = None
    #: The ``task_agent`` call there that this sub-agent runs for, and its turn's generation.
    _task_call_id = ""
    _generation = 0
    #: The start of its task, which tells a person which sub-agent asks.
    _name = ""
    _hold: Callable[[str | None], object]

    def attach(
        self,
        above: Any,
        call_id: str,
        *,
        hold: Callable[[str | None], object],
        generation: int = 0,
        name: str = "",
    ) -> None:
        """Link this UI below *above*, before the sub-agent's first turn.

        *call_id* is the ``task_agent`` call as *above*'s own stream names it, and *generation*
        the one of the turn that made it.  *hold* makes the workstream above show the state it is
        given, ``attention`` or ``evaluation``, and ``None`` ends that.  It is called on every
        change of this sub-agent's state, and never raises because the turn above is over.
        *name* is that of the sub-agent, which its questions carry.
        """
        self._task_call_id, self._generation, self._hold = call_id, generation, hold
        self._name = name
        self._above = above

    def detach(self) -> None:
        """End the link: the run is over, or was given up.  Its questions are closed by then."""
        self._above = None

    def say_started(self, context_window: int) -> None:
        """Let the stream above name this sub-agent before its first reply does.  A terminal has
        nothing to show for it."""

    def _tell_above(self, what: str, tell: Callable[[Any], object]) -> None:
        """Run *tell* with the UI above; a failure is logged and goes no further."""
        above = self._above
        if above is None:
            return
        try:
            tell(above)
        except Exception:
            log.warning("sub_agent.repeat_failed", ws_id=self.ws_id, what=what, exc_info=True)

    def _show_wait_above(self, state: str) -> None:
        self._tell_above("state", lambda _above: self._hold(state if state in _WAITS else None))


class SubAgentUI(SubAgentLink, SessionUIBase):
    """What a sub-agent's UI does besides the work of an ordinary one; a node mixes it in.

    Nothing goes out on the node's own stream about a sub-agent but its questions and its place in
    the list of those at work, both under the id of the workstream at the top, and a name that
    somebody gives it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The name that each call has on the stream above, from when it first shows there, so
        # that a judge's verdict which comes late still finds its row.
        self._names_above: dict[str, str] = {}
        # Its own calls that show above and have no settled result there yet.
        self._open_calls: set[str] = set()
        # How many batches of calls this sub-agent has made.
        self._step = 0

    def attach(
        self,
        above: SessionUIBase,
        call_id: str,
        *,
        hold: Callable[[str | None], object],
        generation: int = 0,
        name: str = "",
    ) -> None:
        super().attach(above, call_id, hold=hold, generation=generation, name=name)
        above.add_sub_agent(self)

    def detach(self) -> None:
        above = self._above
        # Before the link is cut, or nothing would take it off the list.
        self.sub_agent_ended(self.ws_id)
        super().detach()
        if above is not None:
            above.remove_sub_agent(self)
            above.clear_agent_transients(self._task_call_id, generation=self._generation)

    def say_started(self, context_window: int) -> None:
        reading = {"type": "status", "prompt_tokens": 0, "context_window": context_window}
        self._tell_above("start", lambda above: self._repeat(above, reading))
        self._tell_above(
            "began",
            lambda above: above.sub_agent_began(
                {
                    "ws_id": self.ws_id,
                    "parent_ws_id": above.ws_id,
                    "name": self._name,
                    "state": "running",
                }
            ),
        )

    # -- what the stream above shows -----------------------------------------

    def for_above(self, event: dict[str, Any]) -> dict[str, Any]:
        """*event*, a card or a verdict of this stream, as the stream above shows it.

        Its calls have the names they have there, and stand below the ``task_agent`` call.
        """
        shown = {**event, "agent_ws_id": self.ws_id}
        if "call_id" in shown:
            shown["call_id"] = self._name_above(shown["call_id"])
            shown["parent_call_id"] = self._task_call_id
        if "call_ids" in shown:
            shown["call_ids"] = [self._name_above(call_id) for call_id in shown["call_ids"]]
        if "items" in shown:
            shown["items"] = [self._item_for_above(item) for item in shown["items"]]
            if "cycle_id" in shown:
                # A question.  One from further down names its own sub-agent already.
                shown.setdefault("asked_by", self._name)
        return shown

    def _item_for_above(self, item: dict[str, Any]) -> dict[str, Any]:
        shown = {
            **item,
            "call_id": self._name_above(item["call_id"]),
            "parent_call_id": self._task_call_id,
        }
        if step := item.get("parent_call_id"):
            # A sub-agent of this one asks.  The card above has a row for the call that runs it.
            shown["step_call_id"] = self._name_above(step)
        for key in ("heuristic_verdict", "judge_verdict"):
            if verdict := shown.get(key):
                # A client finds the verdict's place by this id when a later one replaces it.
                shown[key] = {**verdict, "call_id": shown["call_id"]}
        return shown

    def _name_above(self, call_id: str) -> str:
        """The name of one of this stream's calls on the stream above.

        Some servers number the calls of every reply from ``call_0``, so the step is part of it.
        A client tells a sub-agent's call by the ``::``.
        """
        return self._names_above.setdefault(call_id, f"{self.ws_id[:8]}:{self._step}::{call_id}")

    def _enqueue_direct(self, data: dict[str, Any]) -> int:
        event_id = super()._enqueue_direct(data)
        self._tell_above("event", lambda above: self._repeat(above, data))
        return event_id

    def _repeat(self, above: SessionUIBase, event: dict[str, Any]) -> None:
        """Put *event* on the stream above if it belongs there."""
        kind = event["type"]
        # One that a sub-agent of this one put here is marked with that one's id.  So is the
        # result of the call that ran it, which stands below no call here.
        own = "agent_ws_id" not in event or (
            kind == "tool_result" and "parent_call_id" not in event
        )
        if not own and kind == "output_warning":
            # What a sub-agent of this one has read.  That one's next question comes above too, at
            # the call which runs it, so the warning stands there.  The call that read has no row.
            event, own = {**event, "call_id": event["parent_call_id"]}, True
        if own and kind == "tool_pending":
            # The first event of a batch: its ids name new calls from here on.
            self._step += 1
            for item in event["items"]:
                self._names_above.pop(item["call_id"], None)
                self._open_calls.add(item["call_id"])
        if kind == "intent_verdict" and event.get("call_id") not in self._names_above:
            # The stream above has no row for it: a call two levels down that asked nothing.
            return
        if own and kind == "tool_info":
            # Only the calls that the gate decided on.  The others show from ``tool_pending``
            # on, and a client may put a message of its own up for each call named here.
            decided = [i for i in event["items"] if i["needs_approval"] or i.get("auto_approved")]
            if not decided:
                return
            event = {**event, "items": decided}
        if own and kind == "tool_result":
            # The first result of a call and the settled copy, which has its pictures.  A call
            # stopped before it showed above has none, though an earlier call can have its id.
            if event["call_id"] not in self._open_calls:
                return
            if event.get("accepted"):
                self._open_calls.discard(event["call_id"])
        if kind in _QUESTION_EVENTS or (own and kind in _STEP_EVENTS):
            above._enqueue_direct(self.for_above(event))
        elif own and kind == "status":
            above.on_agent_context(
                self._task_call_id,
                event["prompt_tokens"],
                event["context_window"],
                generation=self._generation,
                agent_ws_id=self.ws_id,
            )
        elif own and kind == "compaction":
            self._repeat_compaction(above, event)

    def _repeat_compaction(self, above: SessionUIBase, event: dict[str, Any]) -> None:
        # The summary is this sub-agent's own text.
        payload = {k: v for k, v in event.items() if k not in ("type", "summary")}
        payload["target"] = "task_agent"
        payload["parent_call_id"] = self._task_call_id
        payload["agent_ws_id"] = self.ws_id
        payload["_generation"] = self._generation
        if event.get("reason") == "error" and not event.get("superseded"):
            # Its own tab says so in an error line, which isn't repeated.
            payload["notice"] = True
        above.on_compaction(payload)

    # -- the node's own stream -----------------------------------------------

    def _broadcast_approve_request(self, detail: dict[str, Any]) -> None:
        self._tell_above(
            "approve_request",
            lambda above: above._broadcast_approve_request(self.for_above(detail)),
        )

    def _broadcast_intent_verdict(self, verdict: dict[str, Any]) -> None:
        if verdict.get("call_id") in self._names_above:
            self._tell_above(
                "intent_verdict",
                lambda above: above._broadcast_intent_verdict(self.for_above(verdict)),
            )

    def _broadcast_approval_resolved(
        self,
        approved: bool,
        feedback: str | None = None,
        *,
        always: bool = False,
        cycle_id: str = "",
        call_ids: tuple[str, ...] = (),
    ) -> None:
        self._tell_above(
            "approval_resolved",
            lambda above: above._broadcast_approval_resolved(
                approved,
                feedback,
                always=always,
                cycle_id=cycle_id,
                call_ids=tuple(self._name_above(call_id) for call_id in call_ids),
            ),
        )

    # -- the workstream above shows that this one waits, and what it does ------

    def _broadcast_state(self, state: str) -> None:
        super()._broadcast_state(state)
        self.sub_agent_changed(self.ws_id, state=state if state in _WAITS else "running")
        self._show_wait_above(state)

    def _broadcast_activity(self) -> None:
        # Inside the lock, so that the lines of two threads arrive in the order they were set.
        with self._ws_lock:
            activity, state = self._ws_current_activity, self._ws_activity_state
            self._tell_above(
                "activity",
                lambda above: above.show_sub_agent_activity(self, activity, state),
            )

    # Each of these is passed on, from here and from further down, to the list at the top.

    def sub_agent_began(self, item: dict[str, str]) -> None:
        self._tell_above("began", lambda above: above.sub_agent_began(item))

    def sub_agent_changed(self, ws_id: str, **changed: str) -> None:
        self._tell_above("changed", lambda above: above.sub_agent_changed(ws_id, **changed))

    def sub_agent_ended(self, ws_id: str) -> None:
        self._tell_above("ended", lambda above: above.sub_agent_ended(ws_id))

    # -- approvals given above -----------------------------------------------

    def standing_grants(self, principal_id: str) -> StandingGrants:
        own, above = super().standing_grants(principal_id), self._above
        return own if above is None else own.joined(above.standing_grants(principal_id))

    def _list_auto_approvals(self, entries: list[dict[str, Any]]) -> None:
        """What ran unasked here is listed above too: no dashboard shows a sub-agent."""
        super()._list_auto_approvals(entries)
        # Looked up, not named: a call from further down has no row above, and must not get a name.
        name = self._names_above.get
        renamed = [{**e, "call_id": name(e["call_id"], e["call_id"])} for e in entries]
        self._tell_above("auto_approvals", lambda above: above._list_auto_approvals(renamed))

    def note_client(self) -> None:
        """A person here ends the grant of an unattended watch above as well."""
        super().note_client()
        above = self._above
        if above is not None:
            above.note_client()
