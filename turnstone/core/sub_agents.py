"""Sub-agents: a ``task_agent`` call runs as a workstream of its own, next to its parent.

:class:`SubAgentRunner` starts one on the parent's own ``SessionManager``, so it is an ordinary
interactive workstream on the same node and the same files.  :class:`SubAgentRun` is one at work,
for the call that waits for it.  What it did is read from its stored conversation afterwards
(:mod:`turnstone.core.child_report`), however it ended.

Starting one and waiting for it are kept apart, so that a call which doesn't wait can use the first
half alone.  Each level starts, stops and closes only its own sub-agents, and they do the same.

When it is over: once its worker has saved everything and closed it.  The parent goes on then.  A
forced Stop is the one ending in which the worker slot is given up before the last rows are saved.
The parent closes such a sub-agent first, which waits for them, and reads afterwards.
"""

from __future__ import annotations

import contextlib
import dataclasses
import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from turnstone.core import session_worker
from turnstone.core.audit import record_audit
from turnstone.core.child_report import EARLIER_ANSWERS, NO_RECORD, ChildReport, child_report
from turnstone.core.log import get_logger
from turnstone.core.memory import LAST_ERROR_CONFIG_KEY, sanitize_error_text
from turnstone.core.output_guard import redact_credentials
from turnstone.core.session_manager import SubAgentCapacityError
from turnstone.core.storage import SubAgentParentGoneError
from turnstone.core.storage._registry import get_storage
from turnstone.core.trajectory import EffectStatus, turns_from_dicts

if TYPE_CHECKING:
    from collections.abc import Callable

    from turnstone.core.personas import PersonaSnapshot
    from turnstone.core.ratelimit import TokenBucket
    from turnstone.core.session import ChatSession, _ParallelModelCancelScope
    from turnstone.core.session_manager import SessionManager
    from turnstone.core.workstream import Workstream

log = get_logger(__name__)

# How long a stopped call waits for what its sub-agent saves last.  What is missing then is UNKNOWN.
# Divided by the level: a sub-agent that waits for a hung one of its own is over, with its account
# saved, before the call above gives up on it.
_STOP_WAIT_SECONDS = 0.3
_NAME_CHARS = 60
# Levels of sub-agents below a conversation. Two let its sub-agents hand on parts of their own
# work, and one conversation has at most 4 + 16 at work at once.
_LEVELS = 2
_LOGGED_OUTCOME_CHARS = 200


class SubAgentNotStartedError(RuntimeError):
    """The sub-agent of a call could not be started.  The model that made the call reads why."""


@dataclass(frozen=True, slots=True)
class SubAgentTask:
    """An approved ``task_agent`` call, with all that its sub-agent is given.

    The parent's session fills it in from its live state (``ChatSession._sub_agent_task``).
    """

    parent_ws_id: str
    call_id: str
    #: The turn that made the call.
    generation: int
    prompt: str
    #: The person whose turn made the call.  The sub-agent belongs to them and acts as them.
    principal_id: str
    #: What that person typed with the approval of the call.  The sub-agent reads it as their words.
    comment: str
    client_type: str
    model_alias: str | None
    persona: PersonaSnapshot | None
    #: Saved settings it takes over (``ChatSession.adopt_settings``), with the skill as approved.
    settings: dict[str, str]
    #: The judge picked for the conversation, and the model that judges where no judge is set.  The
    #: calling model picks the sub-agent's model, so that one must not approve its own calls.
    judge_model: str
    judge_fallback: str
    #: The session that made the call.  The judge reads there what the user said, also while the
    #: sub-agent works: a model wrote its task.
    above: ChatSession
    #: The conversation that gets the replies to a message the sub-agent sends.
    reply_ws_id: str
    #: Limits that the conversation shares with everything below it: the notifications of its turn
    #: and the calls of the output guard's model.
    notify_budget: threading.Semaphore
    guard_budget: TokenBucket
    watch_runner: Any


@dataclass(frozen=True, slots=True)
class SubAgentResult:
    """What a ``task_agent`` call returns.  The defaults are those of one that started nothing.

    ``receipt`` is for a call that was stopped.  It says what the sub-agent and those below it did
    and leaves out what they wrote, because a stopped call's row goes round the output guard.
    """

    text: str = ""
    finished: bool = False
    effect_status: EffectStatus | None = EffectStatus.NONE
    receipt: str = "(task cancelled by user before any action — no side effects)"


class SubAgentRunner:
    """Starts the sub-agents of one session.

    A session without one isn't offered ``task_agent``, so the limit on the levels needs no rule
    in the loop: a sub-agent on the last level has none.  *level* is that of the sub-agents that
    this one starts.
    """

    def __init__(self, manager: SessionManager, *, level: int = 1) -> None:
        self._manager = manager
        self._level = level

    def start(
        self,
        task: SubAgentTask,
        scope: _ParallelModelCancelScope,
        hold: Callable[[str | None], object],
    ) -> SubAgentRun:
        """Create the sub-agent of *task* and start its turn.

        *scope* is the call's: a Stop aborts it, and the end of the run wakes it.  *hold* shows the
        waits of the sub-agent in the workstream above (``SubAgentLink.attach``).

        Raises :class:`SubAgentNotStartedError` when there is no room or anything else is in the
        way.  Then nothing runs and nothing holds a place.
        """
        try:
            run = self._start(task, scope, hold)
        except Exception as exc:
            reason = sanitize_error_text(str(exc))
            full = isinstance(exc, SubAgentCapacityError)
            log.warning(
                "sub_agent.not_started",
                parent_ws_id=task.parent_ws_id,
                depth=self._level,
                reason=reason,
                exc_info=not full,
            )
            raise SubAgentNotStartedError(
                reason if full else f"The sub-agent could not be started: {reason}"
            ) from exc
        log.info(
            "sub_agent.started",
            ws_id=run.ws_id,
            parent_ws_id=task.parent_ws_id,
            depth=self._level,
        )
        return run

    def _start(
        self,
        task: SubAgentTask,
        scope: _ParallelModelCancelScope,
        hold: Callable[[str | None], object],
    ) -> SubAgentRun:
        manager, below = self._manager, None
        if self._level < _LEVELS:
            below = SubAgentRunner(manager, level=self._level + 1)
        parent = manager.get(task.parent_ws_id)
        if parent is None:
            raise SubAgentParentGoneError
        row = get_storage().get_workstream(parent.id) or {}
        ws = manager.create(
            user_id=task.principal_id,
            name=" ".join(redact_credentials(task.prompt).split())[:_NAME_CHARS],
            model=task.model_alias,
            client_type=task.client_type,
            parent_ws_id=parent.id,
            parent_call_id=task.call_id,
            project_id=parent.project_id,
            persona=task.persona.name if task.persona else "",
            required_node_id=row.get("required_node_id"),
            skill_id=task.settings.get("applied_skill_id", ""),
            skill_version=int(task.settings.get("applied_skill_version") or 0),
            defer_emit_created=True,
            persona_snapshot=task.persona,
            sub_agents=below,
        )
        run = SubAgentRun(manager, ws, scope, level=self._level)
        try:
            run.session.become_sub_agent(task)
            run.ui.attach(
                parent.ui, task.call_id, hold=hold, generation=task.generation, name=ws.name
            )
            scope.check()
            if not manager.commit_create(ws):
                raise RuntimeError("it was closed or deleted before it could begin")
        except BaseException:
            run.ui.detach()
            manager.rollback_create(ws)
            raise
        try:
            # What a sub-agent leaves in the usage, verdict and audit tables names only itself,
            # and a rewind or a delete takes the row that names its conversation.
            record_audit(
                get_storage(),
                ws.user_id,
                "workstream.sub_agent_started",
                "workstream",
                parent.id,
                {"ws_id": ws.id, "call_id": task.call_id},
            )
            run.ui.say_started(run.session.context_window)
            run.begin(task)
        except BaseException:
            run.wind_up()
            raise
        return run


class SubAgentRun:
    """One sub-agent at work, for the call that started it."""

    def __init__(
        self,
        manager: SessionManager,
        ws: Workstream,
        scope: _ParallelModelCancelScope,
        *,
        level: int,
    ) -> None:
        self.ws_id = ws.id
        # A created workstream has both.
        self.session: Any = ws.session
        self.ui: Any = ws.ui
        self._manager = manager
        self._ws = ws
        self._scope = scope
        self._level = level
        self._started_at = time.monotonic()
        # Set once its turn has saved everything, or a forced Stop has taken the slot.
        self._over = threading.Event()

    def begin(self, task: SubAgentTask) -> None:
        """Start its one turn, on its own worker."""
        # Local import: the session module imports this one.
        from turnstone.core.session import GenerationCancelled

        def work() -> None:
            try:
                # Both raise when a Stop came before its turn began.
                with contextlib.suppress(GenerationCancelled):
                    self._scope.check()
                    self.session.send(task.prompt)
                    # What came after its last look at the queue, as at a worker's exit elsewhere.
                    while not self.session.close_queue():
                        self.session.deliver_wake_nudge_from_queue()
            except Exception as exc:
                self.session.ensure_error_recorded(exc)
            finally:
                # A Stop from here on doesn't wait for the close.
                self._over.set()
                self.session.close_queue()
                # A Stop has ended the judges by now.  Without one, the last verdicts may be on their
                # way.
                self.session.leave_judges_running()
                # Closed before it gives up its slot, or a command left running could wake it for a
                # turn that nobody reads.  After a forced Stop it is closed by now, and what this
                # thread has done since then goes too.
                self.wind_up()

        def refuse() -> None:
            # Somebody else's turn runs in it, and nothing would tell this side about its end.
            raise queue.Full

        if not session_worker.send(
            self._ws,
            enqueue=refuse,
            run=work,
            expected_session=self.session,
            thread_name=f"sub-agent-{self.ws_id[:8]}",
            principal_id=task.principal_id,  # who acts in this turn
            attended=False,
            on_release=self._tell_over,
        ):
            raise RuntimeError("it was closed or written to before it could begin")

    def _tell_over(self) -> None:
        """Wake the call that waits.  After a forced Stop this runs under the workstream's lock."""
        self._over.set()
        self._scope.wake()

    def wait(self) -> SubAgentResult:
        """What it did, once it is over and closed.  Raises when the call is stopped meanwhile."""
        # Somebody can close it by itself while its thread hangs, and that gives up no slot.
        while not self._scope.wait(1.0) and (self._loaded() or self._over.is_set()):
            pass
        if not self._scope.aborted and (self._loaded() or not self._over.is_set()):
            # Its thread hangs, and a forced Stop took the slot from it, or somebody has closed it.
            # Once wound up, nobody can write to it any more, and the last rows of a Stop are there.
            closer = self._close_from_here()
            while closer.is_alive() and not self._scope.aborted:
                closer.join(0.02)
        self._scope.check()
        return self._result()

    def stop(self) -> SubAgentResult:
        """Stop it, for the person who stopped the call, and wait a moment for what it saves last."""
        deadline = time.monotonic() + _STOP_WAIT_SECONDS / self._level
        if not self._over.is_set():
            self._manager.cancel(self.ws_id, principal_id=self._scope.stopped_by)
            if not self._over.wait(deadline - time.monotonic()):
                # Else it would keep its place on the node for as long as its thread hangs.
                self._close_from_here()
        self.ui.detach()
        return self._result()

    def _loaded(self) -> bool:
        return self._manager.get(self.ws_id) is self._ws

    def _close_from_here(self) -> threading.Thread:
        """Close it without its worker, on a thread of its own, because that can take a while."""
        name = f"sub-agent-close-{self.ws_id[:8]}"
        closer = threading.Thread(target=self.wind_up, name=name, daemon=True)
        closer.start()
        return closer

    def wind_up(self) -> None:
        """Show nothing more of it above, close it and end its watches.

        A close that is refused or fails holds nobody up: the manager's pass closes it later.
        """
        try:
            self.ui.detach()
            self._manager.close(self.ws_id)
            if not self._over.is_set() and self._loaded():
                # Refused, because its worker hangs in a call and owes the result.
                self._abandon()
                self._manager.close(self.ws_id)
            get_storage().delete_watches_for_ws(self.ws_id)
        except Exception:
            # A watch that fires then finds it finished, which ends the watch.
            log.warning("sub_agent.close_failed", ws_id=self.ws_id, exc_info=True)

    def _abandon(self) -> None:
        """Take the slot from a worker that hangs, as a forced Stop on its own id does.

        The result that it owes is stored as UNKNOWN.
        """

        def release() -> bool:
            with self._ws._lock:
                if self._over.is_set():
                    return False
                session_worker.release_slot_locked(self._ws)
                return True

        self.session.force_abandon_generation(
            target_is_current=lambda: not self._over.is_set(),
            clear_target=release,
            publish_abandoned=lambda: None,
        )

    def _result(self) -> SubAgentResult:
        """What it did, by what is stored of it now."""
        report = self._report()
        log.info(
            "sub_agent.ended",
            ws_id=self.ws_id,
            parent_ws_id=self._ws.parent_ws_id,
            depth=self._level,
            outcome=(report.outcome or "finished")[:_LOGGED_OUTCOME_CHARS],
            seconds=round(time.monotonic() - self._started_at, 1),
        )
        if report.finished:
            return SubAgentResult(_answers(report.answers), finished=True, effect_status=None)
        since = earlier = ""
        if report.answers:
            since = "What follows is since its last answer. What it did before isn't listed here.\n"
            earlier = f"\n{EARLIER_ANSWERS}{_answers(report.answers)}"
        text = f"The sub-agent {report.outcome.rstrip('.')}.\n{since}{report.account}{earlier}"
        receipt = f"(task cancelled by user before completion)\n{since}{report.effects}"
        return SubAgentResult(text, effect_status=report.effect_status, receipt=receipt)

    def _report(self) -> ChildReport:
        storage = get_storage()
        try:
            # Its whole record: somebody may have written to it, and it then gave more than one
            # answer.
            rows = storage.load_messages(self.ws_id, repair=False, attachments=False)
            error = storage.load_workstream_config(self.ws_id).get(LAST_ERROR_CONFIG_KEY, "")
        except Exception:
            log.warning("sub_agent.record_unreadable", ws_id=self.ws_id, exc_info=True)
            return dataclasses.replace(NO_RECORD, outcome="ended, and its record can't be read")
        report = child_report(turns_from_dicts(rows))
        if not rows and not self.session.messages:
            # Not one row was accepted, so it did nothing.  Without rows alone, a deleted record
            # would look the same.
            nothing = "It did nothing."
            report = ChildReport(
                (), False, "was stopped before it began", nothing, nothing, EffectStatus.NONE
            )
        if error and not report.finished:
            report = dataclasses.replace(report, outcome=f"did not finish: {error}")
        return report


def _answers(answers: tuple[str, ...]) -> str:
    if len(answers) == 1:
        return answers[0]
    replies = "\n\n".join(f"Reply {n}:\n{answer}" for n, answer in enumerate(answers, start=1))
    return f"Somebody wrote to this sub-agent, so it replied {len(answers)} times.\n\n{replies}"
