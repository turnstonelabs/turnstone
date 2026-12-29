"""Sub-agents in the ``SessionManager``: a room of their own, in no list, not opened twice.

The manager runs over a real backend (``--storage-backend=postgresql`` for the other one), because
the mark of a sub-agent lives in its row. Sessions and transport are the fakes of
``test_session_manager``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from tests._sub_agents import PATIENCE, add_sub_agent, set_row, stored_ids
from tests.test_session_manager import FakeAdapter, FakeSession, _make_manager
from turnstone.core.session_manager import (
    CloseOutcome,
    SessionCapacityError,
    SubAgentCapacityError,
    SubAgentFinishedError,
)
from turnstone.core.storage import SubAgentParentGoneError, WorkstreamLeaseHeldError
from turnstone.core.workstream import WorkstreamState

if TYPE_CHECKING:
    from turnstone.core.session_manager import SessionManager
    from turnstone.core.workstream import Workstream


def _manager(
    storage: Any, *, max_active: int | None = 3, adapter: FakeAdapter | None = None
) -> tuple[SessionManager, FakeAdapter]:
    mgr, adapter, _ = _make_manager(
        adapter, storage=storage, max_active=max_active, node_id="node-a"
    )
    return mgr, adapter


def _sub_agent(mgr: SessionManager, parent: Workstream, call_id: str = "c1") -> Workstream:
    return mgr.create(user_id="u1", parent_ws_id=parent.id, parent_call_id=call_id)


def _ids(workstreams: list[Workstream]) -> list[str]:
    return [ws.id for ws in workstreams]


# -- Create -----------------------------------------------------------------------------------


def test_the_mark_is_there_before_the_ui_is_built(storage_backend: Any) -> None:
    """The host picks the UI class of a sub-agent by its mark."""

    class Adapter(FakeAdapter):
        marks: list[str | None] = []

        def build_ui(self, ws: Workstream) -> Any:
            self.marks.append(ws.parent_call_id)
            return super().build_ui(ws)

    mgr, _ = _manager(storage_backend, adapter=Adapter())
    chat = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, chat, "call-7")

    assert Adapter.marks == [None, "call-7"]
    assert (chat.is_sub_agent, sub.is_sub_agent) == (False, True)
    assert sub.parent_ws_id == chat.id
    assert storage_backend.get_workstream(sub.id)["parent_call_id"] == "call-7"


def test_a_sub_agent_of_a_deleted_conversation_leaves_no_trace(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal ends the create. A plain ``False`` would make it draw ids without end."""
    mgr, adapter = _manager(storage_backend)
    chat = mgr.create(user_id="u1")
    storage_backend.delete_workstream(chat.id, lease=mgr.lease_fence(chat.id))
    tries: list[str] = []
    register = storage_backend.register_workstream

    def count(ws_id: str, **kwargs: Any) -> bool:
        tries.append(ws_id)
        return bool(register(ws_id, **kwargs))

    monkeypatch.setattr(storage_backend, "register_workstream", count)
    with pytest.raises(SubAgentParentGoneError):
        _sub_agent(mgr, chat)

    assert len(tries) == 1
    assert mgr.get(tries[0]) is None
    assert mgr.sub_agent_count == 0
    assert adapter.cleaned_up == tries
    assert stored_ids(storage_backend) == set()


def test_a_call_without_its_conversation_is_refused(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend)
    with pytest.raises(ValueError, match="parent_call_id"):
        mgr.create(user_id="u1", parent_call_id="c1")
    assert (mgr.count, mgr.sub_agent_count) == (0, 0)
    assert stored_ids(storage_backend) == set()


# -- Room -------------------------------------------------------------------------------------


def test_sub_agents_have_a_room_of_their_own(storage_backend: Any) -> None:
    """Two chats fill the room for chats, and two sub-agents still fit. The third is refused at
    once, and no idle chat goes for it."""
    mgr, adapter = _manager(storage_backend, max_active=2)
    chats = [mgr.create(user_id="u1"), mgr.create(user_id="u1")]
    subs = [_sub_agent(mgr, chats[0], f"c{n}") for n in range(2)]

    with pytest.raises(SubAgentCapacityError) as refusal:
        _sub_agent(mgr, chats[0], "c3")
    assert str(refusal.value) == (
        "No room for another sub-agent on this node (2 are running). "
        "Do this part yourself, or try again later."
    )
    # Those that wait for a person keep their places, and no list shows them. Their conversation
    # has the same state, and isn't one of them.
    for ws in (chats[0], subs[0]):
        mgr.set_state(ws.id, WorkstreamState.ATTENTION)
    with pytest.raises(SubAgentCapacityError, match=r"\(2 are running, 1 of them waiting for an"):
        _sub_agent(mgr, chats[0], "c3")

    assert _ids(mgr.list_all(include_sub_agents=True)) == _ids(chats) + _ids(subs)
    assert mgr.eviction_count == 0
    assert adapter.events_of("closed") == []
    assert (mgr.count, mgr.sub_agent_count) == (2, 2)


def test_a_chat_neither_waits_for_sub_agents_nor_evicts_one(storage_backend: Any) -> None:
    """The oldest idle chat makes room for a new chat, not an older idle sub-agent."""
    mgr, adapter = _manager(storage_backend, max_active=2)
    first = mgr.create(user_id="u1")
    subs = [_sub_agent(mgr, first, f"c{n}") for n in range(2)]
    second = mgr.create(user_id="u1")
    assert mgr.eviction_count == 0

    for age, ws in enumerate([second, first, *subs]):
        ws.last_active -= 100 * (age + 1)
    third = mgr.create(user_id="u1")

    assert _ids(mgr.list_all(include_sub_agents=True)) == [*_ids(subs), second.id, third.id]
    assert mgr.eviction_count == 1


def test_a_full_house_of_busy_chats_says_so_whatever_the_sub_agents_do(
    storage_backend: Any,
) -> None:
    mgr, _ = _manager(storage_backend, max_active=1)
    chat = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, chat)
    chat._worker_running = True
    with pytest.raises(SessionCapacityError):
        mgr.create(user_id="u1")
    assert _ids(mgr.list_all(include_sub_agents=True)) == [chat.id, sub.id]


def test_a_closed_sub_agent_gives_its_place_back(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend, max_active=1)
    chat = mgr.create(user_id="u1")
    first = _sub_agent(mgr, chat)
    assert mgr.close(first.id)
    assert _sub_agent(mgr, chat, "c2").id != first.id


def test_a_manager_without_a_limit_has_none_for_sub_agents(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend, max_active=None)
    chat = mgr.create(user_id="u1")
    for n in range(8):
        _sub_agent(mgr, chat, f"c{n}")
    assert mgr.sub_agent_count == 8


def test_a_place_that_comes_free_meanwhile_keeps_the_idle_chat(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create that is about to close an idle chat counts once more, without the sub-agents."""
    mgr, _ = _manager(storage_backend, max_active=2)
    idle, other = mgr.create(user_id="u1"), mgr.create(user_id="u1")
    subs = [_sub_agent(mgr, idle, f"c{n}") for n in range(2)]
    idle.last_active -= 100
    lane = mgr._id_lifecycle

    def close_the_other_first(ws_id: str) -> Any:
        if ws_id == idle.id and mgr.get(other.id) is not None:
            assert mgr.close(other.id)
        return lane(ws_id)

    monkeypatch.setattr(mgr, "_id_lifecycle", close_the_other_first)
    third = mgr.create(user_id="u1")
    assert mgr.eviction_count == 0
    assert _ids(mgr.list_all(include_sub_agents=True)) == [idle.id, *_ids(subs), third.id]


def test_the_last_places_are_given_once(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parallel calls start their sub-agents at the same moment."""
    mgr, _ = _manager(storage_backend, max_active=3)
    chat = mgr.create(user_id="u1")
    count = mgr._count_locked

    def slowly(**kwargs: bool) -> int:
        found = count(**kwargs)
        time.sleep(0.01)  # so that all would have looked before the first takes a place
        return found

    monkeypatch.setattr(mgr, "_count_locked", slowly)
    outcomes: list[str] = []
    start = threading.Barrier(8)

    def create(n: int) -> None:
        start.wait()
        try:
            _sub_agent(mgr, chat, f"c{n}")
            outcomes.append("created")
        except SubAgentCapacityError:
            outcomes.append("refused")

    threads = [threading.Thread(target=create, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(PATIENCE)
    assert sorted(outcomes) == ["created"] * 3 + ["refused"] * 5
    assert mgr.sub_agent_count == 3


# -- Lists and announcements ------------------------------------------------------------------


def test_a_sub_agent_is_in_no_list_a_person_sees(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend)
    first = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, first)
    second = mgr.create(user_id="u1")

    assert _ids(mgr.list_all()) == [first.id, second.id]
    # Shutdown and the lease code still reach every session.
    assert _ids(mgr.list_all(include_sub_agents=True)) == [first.id, sub.id, second.id]
    assert mgr.get(sub.id) is sub
    assert mgr.loaded(sub.id) is sub

    assert [mgr.index_of(ws.id) for ws in (first, sub, second)] == [1, 0, 2]
    assert mgr.switch_by_index(2) is second
    assert mgr.switch_by_index(3) is None
    assert mgr.switch(sub.id) is None
    assert mgr.active_id == second.id


def test_a_pending_create_is_in_no_list_either(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend)
    chat = mgr.create(user_id="u1")
    pending = mgr.create(user_id="u1", defer_emit_created=True)
    assert _ids(mgr.list_all()) == [chat.id]
    assert mgr.commit_create(pending)
    assert _ids(mgr.list_all()) == [chat.id, pending.id]


def test_a_sub_agent_never_comes_to_the_front(storage_backend: Any) -> None:
    """The terminal shows the active workstream. When the front one closes, the next chat takes
    its place, and with no chat left there is none."""
    mgr, _ = _manager(storage_backend)
    first = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, first)
    second = mgr.create(user_id="u1")
    assert mgr.active_id == first.id

    assert mgr.close(first.id)
    assert mgr.active_id == second.id
    assert mgr.close(second.id)
    assert mgr.active_id is None

    assert _sub_agent(mgr, sub, "c2").is_sub_agent
    assert mgr.active_id is None


def _nothing_told_about(adapter: FakeAdapter, ws_id: str) -> bool:
    told = {event.ws_id for event in adapter.events if event.kind != "state"}
    return ws_id not in told | set(adapter.lease_retired)


@pytest.mark.parametrize("end", ["close", "idle", "delete", "delete_persisted", "lease lost"])
def test_nothing_is_announced_about_a_sub_agent(storage_backend: Any, end: str) -> None:
    """Neither its start nor its end, however it ends. The chat beside it is announced."""
    mgr, adapter = _manager(storage_backend)
    chat = mgr.create(user_id="u1")
    sub = mgr.create(
        user_id="u1", parent_ws_id=chat.id, parent_call_id="c1", defer_emit_created=True
    )
    assert mgr.commit_create(sub)

    if end == "close":
        assert mgr.close(sub.id)
    elif end == "idle":
        sub.last_active -= 100
        assert mgr.close_idle(50) == [sub.id]
    elif end == "delete":
        storage_backend.delete_workstream(sub.id, lease=mgr.lease_fence(sub.id))
        assert mgr.delete(sub.id)
    elif end == "delete_persisted":
        assert mgr.delete_persisted(
            sub.id, delete_fn=lambda lease: storage_backend.delete_workstream(sub.id, lease=lease)
        )
    else:
        storage_backend.delete_workstream(sub.id, lease=mgr.lease_fence(sub.id))
        assert mgr.renew_leases_once()

    assert mgr.get(sub.id) is None
    assert _nothing_told_about(adapter, sub.id)
    assert [event.ws_id for event in adapter.events_of("created")] == [chat.id]


def test_closing_a_crashed_sub_agents_row_is_not_announced(storage_backend: Any) -> None:
    """A row that a stopped process left ``running``, closed without loading it."""
    mgr, adapter = _manager(storage_backend)
    chat = mgr.create(user_id="u1")
    add_sub_agent(storage_backend, "crashed", chat.id, "c1", state="running")
    assert mgr.close_persisted_with_outcome("crashed") is CloseOutcome.CLOSED
    assert storage_backend.get_workstream("crashed")["state"] == "closed"
    assert _nothing_told_about(adapter, "crashed")


def test_a_deleted_conversation_takes_its_running_sub_agents_out_of_memory(
    storage_backend: Any,
) -> None:
    """Their rows go with the conversation's. The next renewal of their leases finds that out and
    unloads them, two levels deep."""
    mgr, adapter = _manager(storage_backend)
    chat = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, chat)
    below = _sub_agent(mgr, sub)
    sub._worker_running = True

    assert mgr.delete_persisted(
        chat.id, delete_fn=lambda lease: storage_backend.delete_workstream(chat.id, lease=lease)
    )
    assert stored_ids(storage_backend) == set()
    mgr.renew_leases_once()

    assert mgr.list_all(include_sub_agents=True) == []
    assert mgr.sub_agent_count == 0
    assert all(_nothing_told_about(adapter, ws.id) for ws in (sub, below))
    assert [event.ws_id for event in adapter.events_of("closed")] == [chat.id]


# -- Open -------------------------------------------------------------------------------------


@pytest.mark.parametrize("state", ["closed", "idle", "running", "error"])
def test_a_finished_sub_agent_is_not_opened_again(storage_backend: Any, state: str) -> None:
    """Also when a crash left its row in a state that reads as if it still ran. The refusal comes
    before the lease, so asking changes nothing in the row."""
    mgr, adapter = _manager(storage_backend)
    storage_backend.register_workstream("chat")
    add_sub_agent(storage_backend, "sub", "chat", "c1", state=state)

    with pytest.raises(SubAgentFinishedError) as refusal:
        mgr.open("sub")
    # The terminal shows the text alone: it has no way to read or copy one.
    assert str(refusal.value) == "This sub-agent has finished and can't be opened again."
    assert refusal.value.status_code == 409
    answer = refusal.value.as_dict()
    assert answer["code"] == "sub_agent_finished"
    assert answer["error"].startswith(str(refusal.value))
    assert "go on in a copy" in answer["error"]

    assert (mgr.count, mgr.sub_agent_count) == (0, 0)
    assert adapter.build_session_calls == 0
    assert storage_backend.get_workstream("sub")["state"] == state
    grant = storage_backend.acquire_workstream_lease(
        "sub",
        incarnation_token=storage_backend.get_workstream_reservation_token("sub"),
        holder="other/1",
        node_id="other",
        ttl_seconds=5.0,
    )
    assert grant.fence.epoch == 1


def test_a_running_sub_agent_is_served_while_it_runs(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend)
    sub = _sub_agent(mgr, mgr.create(user_id="u1"))
    assert mgr.open_with_outcome(sub.id) == (sub, False)
    assert mgr.close(sub.id)
    with pytest.raises(SubAgentFinishedError):
        mgr.open(sub.id)


def test_a_sub_agent_at_work_on_another_node_is_not_called_finished(storage_backend: Any) -> None:
    """The refusal names the node that has it, as it does for a chat. A page that hears
    "finished" takes the input away, though the sub-agent may be asking something."""
    mgr, _ = _manager(storage_backend)
    sub = _sub_agent(mgr, mgr.create(user_id="u1"))
    elsewhere, _, _ = _make_manager(storage=storage_backend, node_id="node-b")
    with pytest.raises(WorkstreamLeaseHeldError) as refusal:
        elsewhere.open(sub.id)
    assert refusal.value.holder_node_id == "node-a"

    assert mgr.close(sub.id)
    with pytest.raises(SubAgentFinishedError):
        elsewhere.open(sub.id)


def test_a_sub_agent_that_is_being_created_or_is_gone_reads_as_missing(
    storage_backend: Any,
) -> None:
    mgr, _ = _manager(storage_backend)
    storage_backend.register_workstream("chat")
    add_sub_agent(storage_backend, "sub", "chat", "c1", state="creating")
    assert mgr.open("sub") is None
    storage_backend.delete_workstream("chat")
    assert mgr.open("sub") is None


# -- The once-a-second pass -------------------------------------------------------------------


class _Saving(FakeSession):
    """A session whose last messages may still wait for the database."""

    unsaved = False

    def has_unresolved_conversation_persistence_nowait(self) -> bool:
        return self.unsaved

    def has_unresolved_conversation_persistence(self) -> bool:
        return self.unsaved


def _saving_manager(storage: Any) -> SessionManager:
    adapter = FakeAdapter()
    adapter.build_session_hook = lambda ws, _model: _Saving(ws.id)
    return _manager(storage, max_active=5, adapter=adapter)[0]


def _run_over(ws: Workstream) -> None:
    """What the worker leaves behind: its kind stays, the claim is gone."""
    ws.worker_kind = "turn"
    ws._worker_running = False


def test_the_pass_closes_sub_agents_whose_run_is_over(storage_backend: Any) -> None:
    mgr = _saving_manager(storage_backend)
    chat = mgr.create(user_id="u1")
    _run_over(chat)
    over = _sub_agent(mgr, chat, "over")
    _run_over(over)
    failed = _sub_agent(mgr, chat, "failed")
    _run_over(failed)
    mgr.set_state(failed.id, WorkstreamState.ERROR, "the model failed")
    not_started = _sub_agent(mgr, chat, "not started")
    running = _sub_agent(mgr, chat, "running")
    _run_over(running)
    running._worker_running = True
    pending = mgr.create(
        user_id="u1", parent_ws_id=chat.id, parent_call_id="pending", defer_emit_created=True
    )
    _run_over(pending)

    mgr.reconcile_unresolved_persistence()

    assert _ids(mgr.list_all(include_sub_agents=True)) == [chat.id, not_started.id, running.id]
    assert mgr.commit_create(pending)
    for ws in (over, failed):
        assert storage_backend.get_workstream(ws.id)["state"] == "closed"
        assert mgr.lease_fence(ws.id) is None


def test_the_pass_waits_until_everything_is_saved(
    storage_backend: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """While the database is away a close would be refused, once a second and with a line in the
    log each time. So the pass asks first and closes once the messages are saved."""
    mgr = _saving_manager(storage_backend)
    chat = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, chat)
    _run_over(sub)
    sub.session.unsaved = True

    with caplog.at_level(logging.WARNING, logger="turnstone.core.session_manager"):
        for _ in range(3):
            mgr.reconcile_unresolved_persistence()
    assert mgr.sub_agent_count == 1
    assert not [line for line in caplog.messages if sub.id[:8] in line]

    sub.session.unsaved = False
    mgr.reconcile_unresolved_persistence()
    assert mgr.sub_agent_count == 0


def test_one_sub_agent_that_cannot_close_does_not_stop_the_pass(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _saving_manager(storage_backend)
    chat = mgr.create(user_id="u1")
    stuck, over = _sub_agent(mgr, chat, "c1"), _sub_agent(mgr, chat, "c2")
    _run_over(stuck)
    _run_over(over)
    close = mgr.close

    def fail_for_one(ws_id: str) -> bool:
        if ws_id == stuck.id:
            raise RuntimeError("injected close failure")
        return close(ws_id)

    monkeypatch.setattr(mgr, "close", fail_for_one)
    mgr.reconcile_unresolved_persistence()
    assert _ids(mgr.list_all(include_sub_agents=True)) == [chat.id, stuck.id]
    monkeypatch.undo()
    mgr.reconcile_unresolved_persistence()
    assert _ids(mgr.list_all(include_sub_agents=True)) == [chat.id]


def test_making_room_for_a_chat_closes_no_sub_agent(storage_backend: Any) -> None:
    """A create that finds every chat busy runs the same repair once before it gives up. Closing
    sub-agents there would only make it wait: they take no place of a chat's."""
    adapter = FakeAdapter()
    adapter.build_session_hook = lambda ws, _model: _Saving(ws.id)
    mgr, _ = _manager(storage_backend, max_active=1, adapter=adapter)
    chat = mgr.create(user_id="u1")
    sub = _sub_agent(mgr, chat)
    _run_over(sub)
    chat._worker_running = True
    with pytest.raises(SessionCapacityError):
        mgr.create(user_id="u1")
    assert _ids(mgr.list_all(include_sub_agents=True)) == [chat.id, sub.id]


def test_old_rows_of_crashed_sub_agents_are_closed_with_the_others(storage_backend: Any) -> None:
    mgr, _ = _manager(storage_backend)
    storage_backend.register_workstream("chat", state="running")
    add_sub_agent(storage_backend, "crashed", "chat", "c1", state="running")
    for ws_id in ("chat", "crashed"):
        set_row(storage_backend, ws_id, updated="2020-01-01T00:00:00")
    assert sorted(mgr.close_idle(3600)) == ["chat", "crashed"]
    assert storage_backend.get_workstream("crashed")["state"] == "closed"
