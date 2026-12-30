"""InteractiveAdapter — SessionManager bridge for interactive workstreams.

Implements both :class:`SessionKindAdapter` (construction + cleanup)
and :class:`SessionEventEmitter` (lifecycle emission). The emission
surface is asymmetric on the interactive side and the asymmetry is
load-bearing — see ``InteractiveAdapter`` docstring.

Uses ``WebUI``'s per-UI listener set for ``cleanup_ui`` — the same
hooks (``resolve_all_approvals`` / ``_fg_event`` + the ``ws_closed``
broadcast) the old ``WorkstreamManager._cleanup_ui`` touched.
"""

from __future__ import annotations

import contextlib
import queue
from typing import TYPE_CHECKING, Any

from turnstone.core.adapters._ui_cleanup import cleanup_session_ui
from turnstone.core.log import get_logger
from turnstone.core.sub_agents import SubAgentRunner
from turnstone.core.workstream import Workstream, WorkstreamKind, WorkstreamState

if TYPE_CHECKING:
    from collections.abc import Callable

    from turnstone.core.session import ChatSession, SessionUI
    from turnstone.core.session_manager import SessionManager

log = get_logger(__name__)


class InteractiveAdapter:
    """Bridges SessionManager to the interactive node's transport.

    Lifecycle emission asymmetry:

    - :meth:`emit_closed` is the **sole** transport path for
      ``ws_closed`` onto the process-wide ``global_queue`` the SSE
      fan-out thread copies to every connected browser tab. Stage 1
      consolidated the old inline emission from the create handler
      (``reason="evicted"``) here so there's exactly one emission point;
      ``name`` powers the frontend's eviction toast.

    - :meth:`emit_created` publishes the prepared ``ws_created`` event
      during :meth:`SessionManager.commit_create`.  This keeps the bounded
      queue publication ordered against manager-owned close/delete while
      attachment validation and other fallible setup remain outside the
      manager lock. :meth:`emit_state` / :meth:`emit_rehydrated` remain
      no-ops: ``WebUI._broadcast_state`` emits the rich state payload and the
      open handler owns the rehydrate event.
    """

    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE

    def __init__(
        self,
        *,
        global_queue: queue.Queue[dict[str, Any]],
        ui_factory: Callable[[Workstream], SessionUI],
        session_factory: Callable[..., ChatSession],
    ) -> None:
        self._global_queue = global_queue
        self._ui_factory = ui_factory
        self._session_factory = session_factory
        # Late-bound via ``attach`` after the SessionManager is built.
        # Mirrors the coord-side pattern: the manager's ctor takes the
        # adapter, so we can't pass the manager to the adapter's
        # ``__init__`` — break the cycle with a setter called from the
        # CLI entry point.
        self._manager: SessionManager | None = None

    def attach(self, manager: SessionManager) -> None:
        """Late-bind the owning :class:`SessionManager`.

        Called once from the CLI entry right after the manager is
        constructed. Enables ``ui_factory`` closures to resolve the
        manager via :attr:`manager` without the ``list``-ref hack.
        """
        self._manager = manager

    @property
    def manager(self) -> SessionManager:
        """The attached manager. Raises if :meth:`attach` hasn't run."""
        mgr = self._manager
        if mgr is None:
            raise RuntimeError(
                "InteractiveAdapter: manager not attached — call attach(mgr) after construction"
            )
        return mgr

    # ------------------------------------------------------------------
    # SessionEventEmitter — see class docstring for the asymmetry
    # ------------------------------------------------------------------

    def emit_created(self, ws: Workstream) -> None:
        """Publish one prepared create while the manager reservation is held.

        Every operation here is bounded and exception-isolated: the manager
        intentionally serializes this callback with terminal lifecycle
        operations so a ``ws_closed`` event cannot overtake ``ws_created``.
        Storage-backed/fallible setup belongs in the create handler's setup
        hook, before ``commit_create``.
        """
        ui = ws.ui
        if ws._create_clear_ui and ui is not None:
            enqueue = getattr(ui, "_enqueue", None)
            if callable(enqueue):
                try:
                    enqueue({"type": "clear_ui"})
                except Exception:
                    log.debug("interactive_adapter.create_clear_ui_failed", exc_info=True)

        session = ws.session
        with contextlib.suppress(queue.Full):
            self._global_queue.put_nowait(
                {
                    "type": "ws_created",
                    "ws_id": ws.id,
                    "name": ws._create_event_name or ws.name,
                    "model": session.model if session else "",
                    "model_alias": session.model_alias if session else "",
                    "kind": ws.kind,
                    "parent_ws_id": ws.parent_ws_id,
                    "user_id": ws.user_id,
                    "project_id": ws.project_id,
                    "persona": ws.persona,
                }
            )
        if ws._create_emit_rename:
            with contextlib.suppress(queue.Full):
                self._global_queue.put_nowait(
                    {"type": "ws_rename", "ws_id": ws.id, "name": ws.name}
                )

        runner = ws._create_watch_runner
        if runner is not None and session is not None:
            try:
                session.set_watch_runner(runner, wake_fn=ws._create_watch_wake_fn)
            except Exception:
                log.warning(
                    "interactive_adapter.create_watch_registration_failed ws=%s",
                    ws.id[:8],
                    exc_info=True,
                )

        # Release request-scoped references after the one-shot publication.
        ws._create_event_name = ""
        ws._create_clear_ui = False
        ws._create_emit_rename = False
        ws._create_watch_runner = None
        ws._create_watch_wake_fn = None

    def emit_state(self, ws: Workstream, state: WorkstreamState) -> None:
        del ws, state  # no-op — ws_state fires from WebUI._broadcast_state

    def emit_rehydrated(self, ws: Workstream) -> None:
        del ws  # no-op — mirrors emit_created (handler-side ws_created)

    def on_lease_retired(self, ws: Workstream) -> None:
        """Announce ``ws_unloaded``: this node let go of a workstream that is no longer its.

        Another process took it over, or maintenance closed it after this
        copy's lease lapsed. Not ``ws_closed``: the workstream may live on
        elsewhere, so this node's dashboard and the console drop it from this
        node only, and panes keep the generic closed signal (they reconnect
        through the router).
        """
        with contextlib.suppress(queue.Full):
            self._global_queue.put_nowait({"type": "ws_unloaded", "ws_id": ws.id})

    def emit_closed(
        self,
        ws_id: str,
        *,
        reason: str = "closed",
        name: str = "",
    ) -> None:
        with contextlib.suppress(queue.Full):
            self._global_queue.put_nowait(
                {
                    "type": "ws_closed",
                    "ws_id": ws_id,
                    "reason": reason,
                    "name": name,
                }
            )

    # ------------------------------------------------------------------
    # UI cleanup — unblock pending events + broadcast ws_closed to listeners
    # ------------------------------------------------------------------

    def cleanup_ui(self, ws: Workstream) -> None:
        """Unblock pending approval / plan / foreground events + close session.

        Ported from the old ``WorkstreamManager._cleanup_ui``. Delegates
        to :func:`cleanup_session_ui` — the coordinator adapter runs
        the identical sequence.
        """
        cleanup_session_ui(ws)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def build_ui(self, ws: Workstream) -> SessionUI:
        return self._ui_factory(ws)

    def build_session(
        self,
        ws: Workstream,
        *,
        skill: str | None = None,
        model: str | None = None,
        client_type: str = "",
        **extra: Any,
    ) -> ChatSession:
        """Delegate to the injected ``session_factory`` closure.

        ``extra`` forwards kind-specific options the interactive
        session_factory understands — ``judge_model`` is the current
        live one; anything the factory doesn't accept raises
        ``TypeError`` at call time, which is the same fail-loud
        behaviour as direct argument mismatch.

        A conversation gets what starts its sub-agents here (``sub_agents``),
        and a sub-agent gets its own from the runner that starts it.
        """
        if not ws.is_sub_agent:
            extra["sub_agents"] = SubAgentRunner(self.manager)
        return self._session_factory(
            ws.ui,
            model,
            ws.id,
            skill=skill,
            client_type=client_type,
            kind=ws.kind,
            parent_ws_id=ws.parent_ws_id,
            project_id=ws.project_id or "",
            **extra,
        )
