"""A sub-agent's row: marked with its call, in no list, and gone with its conversation.

The shared ``storage_backend`` fixture runs these against SQLite by default and against
PostgreSQL under ``--storage-backend=postgresql``.
"""

from __future__ import annotations

import json
import random
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from tests._storage_fakes import (
    ScriptedPostgresConnection,
    ScriptedPostgresResult,
    acquire_lease,
    make_attachment,
)
from tests._sub_agents import (
    PATIENCE,
    add_sub_agent,
    fill,
    hang,
    rows_left,
    save_call,
    save_result,
    set_message_times,
    set_row,
    stored_ids,
)
from turnstone.core.storage import (
    SubAgentParentGoneError,
    WorkstreamLeaseLostError,
    _postgresql,
    _utils,
)
from turnstone.core.storage._postgresql import PostgreSQLBackend
from turnstone.core.storage._sqlite import SQLiteBackend
from turnstone.core.storage._utils import (
    admit_sub_agent_on_connection,
    lock_sub_agents_on_connection,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_LONG_AGO = "2020-01-01T00:00:00"
_FAMILY = ["chat", "chat-a", "chat-b", "chat-a1", "chat-b1", "chat-a1x"]


def _picture(name: str) -> Any:
    return make_attachment(name * 64, name.encode(), filename=f"{name}.txt")


def _family(backend: Any) -> None:
    """``chat`` with sub-agents a and b, one below each, and a1x below a1; ``other`` with one.

    Picture s is used by both conversations and by a sub-agent, picture p only two levels down.
    """
    backend.register_workstream("chat", fork_reservation_token="tok-chat")
    fill(backend, "chat", "walrus of the chat", [_picture("a")])
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus a", attachments=[_picture("a")])
    add_sub_agent(backend, "chat-b", "chat", "c2", text="walrus b")
    add_sub_agent(backend, "chat-a1", "chat-a", "c1", text="walrus a1", attachments=[_picture("b")])
    add_sub_agent(backend, "chat-b1", "chat-b", "c1", text="walrus b1")
    add_sub_agent(backend, "chat-a1x", "chat-a1", "c1", text="walrus a1x")
    backend.register_workstream("other")
    fill(backend, "other", "walrus elsewhere", [_picture("a")])
    add_sub_agent(backend, "other-a", "other", "c1", text="walrus other a")


# -- The mark ---------------------------------------------------------------------------------


def test_the_mark_is_stored_and_read_back(storage_backend: Any) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "call-7")

    marked = backend.get_workstream("chat-a")
    assert (marked["parent_ws_id"], marked["parent_call_id"]) == ("chat", "call-7")
    assert backend.get_workstream("chat")["parent_call_id"] is None
    # The snapshot that ``open`` and the delete route read carries it too.
    assert backend.ensure_workstream_incarnation_snapshot("chat-a")["parent_call_id"] == "call-7"


@pytest.mark.parametrize(
    ("parent", "call_id"), [(None, "call-1"), ("", "call-1"), ("chat", ""), (None, "")]
)
def test_half_a_mark_is_refused(storage_backend: Any, parent: str | None, call_id: str) -> None:
    """A row that names a call and no conversation, or the reverse, would be listed or never
    deleted, so it doesn't go in."""
    backend = storage_backend
    backend.register_workstream("chat")
    with pytest.raises(ValueError, match="parent_call_id"):
        backend.register_workstream("chat-a", parent_ws_id=parent, parent_call_id=call_id)
    assert stored_ids(backend) == {"chat"}


def test_a_sub_agent_goes_in_only_while_its_parent_exists(storage_backend: Any) -> None:
    backend = storage_backend
    with pytest.raises(SubAgentParentGoneError):
        backend.register_workstream("chat-a", parent_ws_id="chat", parent_call_id="c1")
    assert stored_ids(backend) == set()

    # An ordinary child asks for nothing: a coordinator's row lives in the console's own process.
    assert backend.register_workstream("child", parent_ws_id="chat")
    assert stored_ids(backend) == {"child"}


def test_a_taken_id_is_reported_as_before(storage_backend: Any) -> None:
    """``create`` draws another id on ``False``; the missing parent must not look like that."""
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1")
    assert not backend.register_workstream("chat-a", parent_ws_id="chat", parent_call_id="c2")
    assert backend.get_workstream("chat-a")["parent_call_id"] == "c1"


def test_a_fork_of_a_sub_agent_is_an_ordinary_chat(storage_backend: Any) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus")
    backend.register_workstream("copy", state="creating")

    backend.clone_workstream("chat-a", "copy", principal_id="", trusted_internal=True)
    backend.update_workstream_state("copy", "idle")

    row = backend.get_workstream("copy")
    assert (row["parent_ws_id"], row["parent_call_id"]) == (None, None)
    assert backend.delete_workstream("chat")
    assert stored_ids(backend) == {"copy"}
    assert backend.count_messages("copy") == 1


# -- The lists --------------------------------------------------------------------------------


def _ids(rows: list[Any]) -> list[str]:
    return sorted(str(row._mapping["ws_id"]) for row in rows)


def _saved(backend: Any) -> tuple[int, list[str]]:
    """A search, which is flat: in the list itself even an ordinary child of ``chat`` would
    stand below it. The count of children isn't read, because sub-agents are in it."""
    page = backend.list_saved_workstreams(kinds=["interactive"], viewer=None, search="chat")
    return page.total, sorted(row["ws_id"] for row in page.rows)


_LISTS: dict[str, Callable[[Any], Any]] = {
    "all": lambda b: _ids(b.list_workstreams()),
    "below a parent": lambda b: _ids(b.list_workstreams(parent_ws_id="chat")),
    "of a person": lambda b: _ids(b.list_workstreams(user_id="alice", kind="interactive")),
    "states": lambda b: b.count_workstreams_by_state(),
    "states below a parent": lambda b: b.count_workstreams_by_state(parent_ws_id="chat"),
    "created since": lambda b: b.count_workstreams_since(_LONG_AGO),
    "created since below a parent": lambda b: b.count_workstreams_since(
        _LONG_AGO, parent_ws_id="chat"
    ),
    "with history": lambda b: sorted(row[0] for row in b.list_workstreams_with_history()),
    "saved, searched": _saved,
    "search": lambda b: sorted(row[1] for row in b.search_history("walrus", 50)),
    "search of a person": lambda b: sorted(
        row[1] for row in b.search_history("walrus", 50, user_id="alice")
    ),
    "recent messages": lambda b: sorted(row[1] for row in b.search_history_recent(50)),
    "project": lambda b: sorted(row["ws_id"] for row in b.list_workstreams_for_project("p1")),
    "project files": lambda b: sorted(
        row["attachment_id"][0] for row in b.list_project_attachments("p1")
    ),
    "memory index envelopes": lambda b: sorted(
        row["ws_id"] for row in b.get_memory_index_health_inputs()["workstreams"]
    ),
    "the start of an id": lambda b: b.resolve_workstream("cha"),
}


@pytest.mark.parametrize("name", list(_LISTS))
def test_a_sub_agent_changes_no_list(storage_backend: Any, name: str) -> None:
    """Each list with and without two levels of sub-agents. The same rows without the mark change
    every one of them, so no list passes because the rows couldn't show up in it anyway."""
    backend = storage_backend
    read = _LISTS[name]
    owner = {"user_id": "alice", "project_id": "p1"}
    backend.create_project("p1", "Project", "alice")
    backend.register_workstream("chat", **owner)
    fill(backend, "chat", "walrus of the chat", [_picture("a")])
    before = read(backend)

    add_sub_agent(
        backend, "chat-a", "chat", "c1", text="walrus a", attachments=[_picture("b")], **owner
    )
    add_sub_agent(
        backend, "chat-a1", "chat-a", "c1", text="walrus a1", attachments=[_picture("c")], **owner
    )
    assert read(backend) == before

    set_row(backend, "chat-a", parent_call_id=None)
    assert read(backend) != before


def test_sub_agents_are_listed_for_who_asks_for_them(storage_backend: Any) -> None:
    """The export writes a conversation with everything below it."""
    backend = storage_backend
    backend.register_workstream("coordinator", kind="coordinator")
    backend.register_workstream("child", parent_ws_id="coordinator")
    add_sub_agent(backend, "child-a", "child", "c1")

    assert _ids(backend.list_workstreams(include_sub_agents=True)) == [
        "child",
        "child-a",
        "coordinator",
    ]
    assert _ids(backend.list_workstreams(parent_ws_id="child", include_sub_agents=True)) == [
        "child-a"
    ]


def test_a_whole_id_still_names_a_sub_agent(storage_backend: Any) -> None:
    """So that opening one can say why it's refused, and a copy of it can be made."""
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1")
    assert backend.resolve_workstream("chat-a") == "chat-a"
    assert backend.resolve_workstream("chat-") is None


@pytest.mark.parametrize("user_id", [None, "alice"])
@pytest.mark.parametrize("indexed", [True, False])
def test_only_a_sub_agents_own_search_finds_its_messages(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch, user_id: str | None, indexed: bool
) -> None:
    """After a compaction its older messages are where the details are."""
    backend = storage_backend
    if not indexed:
        if not isinstance(backend, SQLiteBackend):
            pytest.skip("only SQLite has a search without the index")
        monkeypatch.setattr(backend, "_fts5_available", False)
    owner = {"user_id": "alice"}
    backend.register_workstream("chat", **owner)
    backend.save_message("chat", "user", "walrus of the chat")
    add_sub_agent(backend, "chat-a", "chat", "c1", **owner)
    checkpoint = backend.save_message("chat-a", "user", "walrus early")
    backend.save_message("chat-a", "assistant", "walrus late")
    add_sub_agent(backend, "chat-b", "chat", "c2", **owner)
    backend.save_message("chat-b", "user", "walrus of the sibling")

    def found(own: str | None, after: int | None = None) -> list[str]:
        rows = backend.search_history(
            "walrus", 50, user_id=user_id, exclude_ws_id=own, exclude_after=after
        )
        return sorted(row[3] for row in rows)

    assert found("chat-a", checkpoint) == ["walrus early", "walrus of the chat"]
    assert found("chat-a") == ["walrus of the chat"]
    assert found("chat") == []
    assert found(None) == ["walrus of the chat"]


def test_a_search_does_not_even_parse_what_sub_agents_wrote(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Theirs can be the larger part of all text, and PostgreSQL parses what it searches.

    With the cap out of the way it can't parse this one. A search that tried would fall back to
    looking for the exact phrase, and find nothing.
    """
    backend = storage_backend
    monkeypatch.setattr(_postgresql, "_FTS_INPUT_CAP_CHARS", 10_000_000)
    backend.register_workstream("chat")
    backend.save_message("chat", "user", "the walrus has a plan")
    add_sub_agent(backend, "chat-a", "chat", "c1")
    backend.save_message("chat-a", "assistant", " ".join(f"word{n}" for n in range(200_000)))
    assert [row[3] for row in backend.search_history("plan walrus")] == ["the walrus has a plan"]


# -- Delete and prune -------------------------------------------------------------------------


def _delete(backend: Any) -> None:
    assert backend.delete_workstream("chat")


def _delete_by_reservation(backend: Any) -> None:
    assert backend.delete_workstream_if_fork_reserved("chat", "tok-chat")


def _prune(backend: Any) -> None:
    set_row(backend, "chat", updated=_LONG_AGO)
    assert backend.prune_workstreams(retention_days=90) == (0, 1)


@pytest.mark.parametrize("chunk", [1, 500])
@pytest.mark.parametrize("delete", [_delete, _delete_by_reservation, _prune])
def test_a_deleted_conversation_takes_every_level(
    storage_backend: Any,
    monkeypatch: pytest.MonkeyPatch,
    delete: Callable[[Any], None],
    chunk: int,
) -> None:
    """Whatever the size of the chunks that it goes in."""
    backend = storage_backend
    monkeypatch.setattr(_utils, "_PURGE_CHUNK", chunk)
    _family(backend)
    kept = rows_left(backend, "other", "other-a")
    assert backend.get_attachment("a" * 64)["refcount"] == 3
    assert backend.get_attachment("b" * 64)["refcount"] == 1

    delete(backend)

    assert rows_left(backend, *_FAMILY) == {}
    assert rows_left(backend, "other", "other-a") == kept
    # One conversation still shows picture a; nobody shows picture b any more.
    assert backend.get_attachment("a" * 64)["refcount"] == 1
    assert backend.get_attachment("b" * 64) is None


def test_a_delete_is_one_transaction(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A delete that breaks off after the sub-agents' rows leaves all of them."""
    backend = storage_backend
    _family(backend)
    before = rows_left(backend, *_FAMILY)
    module = __import__(type(backend).__module__, fromlist=["release_attachment_refs"])

    def fail(*_args: Any) -> None:
        raise RuntimeError("injected release failure")

    monkeypatch.setattr(module, "release_attachment_refs", fail)
    with pytest.raises(RuntimeError, match="injected release failure"):
        backend.delete_workstream("chat")
    assert rows_left(backend, *_FAMILY) == before


def test_one_deleted_sub_agent_takes_only_what_is_below_it(storage_backend: Any) -> None:
    backend = storage_backend
    _family(backend)
    assert backend.delete_workstream("chat-a")
    assert stored_ids(backend) == {"chat", "chat-b", "chat-b1", "other", "other-a"}


def test_a_coordinators_children_stay_with_their_sub_agents(storage_backend: Any) -> None:
    """A child outlives its coordinator, as before; what the child started is the child's."""
    backend = storage_backend
    backend.register_workstream("coordinator", kind="coordinator")
    backend.register_workstream("child", parent_ws_id="coordinator")
    add_sub_agent(backend, "child-a", "child", "c1", text="walrus")

    assert backend.delete_workstream("coordinator")
    assert backend.get_workstream("child")["parent_ws_id"] is None
    assert backend.get_workstream("child-a")["parent_ws_id"] == "child"

    assert backend.delete_workstream("child")
    assert stored_ids(backend) == set()


def test_a_lease_below_does_not_keep_a_delete_out(storage_backend: Any) -> None:
    """A sub-agent whose thread hangs still holds its lease when the conversation goes. Whatever
    it writes afterwards is refused, so it can't bring a message back."""
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1", fork_reservation_token="tok-chat-a")
    lease = acquire_lease(backend, "chat-a")

    assert backend.delete_workstream("chat")
    with pytest.raises(WorkstreamLeaseLostError):
        backend.save_message("chat-a", "assistant", "late", lease=lease)
    assert rows_left(backend, "chat", "chat-a") == {}


def test_prune_leaves_sub_agents_to_their_conversation(storage_backend: Any) -> None:
    """They have no retention of their own: neither an old one nor one without a message goes
    while the conversation stays."""
    backend = storage_backend
    backend.register_workstream("chat")
    backend.save_message("chat", "user", "hello")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus")
    add_sub_agent(backend, "chat-b", "chat", "c2")
    for ws_id in ("chat-a", "chat-b"):
        set_row(backend, ws_id, updated=_LONG_AGO)

    assert backend.prune_workstreams(retention_days=90) == (0, 0)
    assert stored_ids(backend) == {"chat", "chat-a", "chat-b"}


def test_a_create_that_crashed_halfway_is_cleaned_up_alone(storage_backend: Any) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1", state="creating")
    set_row(backend, "chat-a", updated=_LONG_AGO)

    assert backend.delete_stale_creating_reservations("interactive", "2021-01-01", []) == ["chat-a"]
    assert stored_ids(backend) == {"chat"}


def test_closing_the_rows_of_a_crash_ends_the_watches_of_sub_agents(storage_backend: Any) -> None:
    """A sub-agent isn't opened again, so nothing else would end what it still watches. A chat
    goes on with its own when somebody opens it."""
    backend = storage_backend
    backend.register_workstream("chat", state="running")
    fill(backend, "chat", "hello")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus", state="running")
    for ws_id in ("chat", "chat-a"):
        set_row(backend, ws_id, updated=_LONG_AGO)
    closed = backend.bulk_close_stale_orphans("interactive", "2021-01-01T00:00:00", [])
    assert sorted(closed) == ["chat", "chat-a"]
    assert [len(backend.list_watches_for_ws(ws_id)) for ws_id in ("chat", "chat-a")] == [1, 0]


# -- Rewind and retry -------------------------------------------------------------------------


def _two_exchanges(backend: Any, ws_id: str = "chat") -> None:
    """Two questions: the first hands on once, the second twice. Nine messages."""
    backend.save_message(ws_id, "user", "first")
    save_call(backend, ws_id, "c1")
    save_result(backend, ws_id, "c1")
    backend.save_message(ws_id, "assistant", "ok")
    backend.save_message(ws_id, "user", "second")
    save_call(backend, ws_id, "c2", "c3")
    save_result(backend, ws_id, "c2")
    save_result(backend, ws_id, "c3")
    backend.save_message(ws_id, "assistant", "ok")


def _truncate(backend: Any, ws_id: str, keep: int) -> int:
    return int(backend.truncate_messages_tail(ws_id, backend.count_messages(ws_id) - keep))


def _delete_after(backend: Any, ws_id: str, keep: int) -> int:
    return int(backend.delete_messages_after(ws_id, keep))


_CUTS = pytest.mark.parametrize("cut", [_truncate, _delete_after])


@_CUTS
@pytest.mark.parametrize(
    ("keep", "stay"),
    [
        pytest.param(5, {"chat", "chat-a"}, id="retry the second question"),
        pytest.param(4, {"chat", "chat-a"}, id="rewind the second question"),
        pytest.param(7, {"chat", "chat-a", "chat-b", "chat-b1", "chat-c"}, id="only results"),
        pytest.param(0, {"chat"}, id="everything"),
    ],
)
def test_a_rewind_takes_the_sub_agents_of_the_calls_it_removes(
    storage_backend: Any, cut: Callable[[Any, str, int], int], keep: int, stay: set[str]
) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    _two_exchanges(backend)
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus a")
    add_sub_agent(backend, "chat-b", "chat", "c2", text="walrus b", attachments=[_picture("b")])
    add_sub_agent(backend, "chat-b1", "chat-b", "c1", text="walrus b1")
    add_sub_agent(backend, "chat-c", "chat", "c3", text="walrus c")

    assert cut(backend, "chat", keep) == 9 - keep

    assert stored_ids(backend) == stay
    gone = {"chat-a", "chat-b", "chat-b1", "chat-c"} - stay
    assert rows_left(backend, *gone) == {}
    assert (backend.get_attachment("b" * 64) is None) == ("chat-b" in gone)


@_CUTS
def test_a_rewind_keeps_the_sub_agent_of_an_earlier_call_with_the_same_id(
    storage_backend: Any, cut: Callable[[Any, str, int], int]
) -> None:
    """Some servers number the calls of every reply from ``call_0``."""
    backend = storage_backend
    backend.register_workstream("chat")
    for question in ("first", "second"):
        backend.save_message("chat", "user", question)
        save_call(backend, "chat", "call_0")
        save_result(backend, "chat", "call_0")
    times = [f"2026-01-01T00:00:{second:02d}" for second in (0, 1, 9, 20, 21, 29)]
    set_message_times(backend, "chat", *times)
    add_sub_agent(backend, "chat-1st", "chat", "call_0", text="walrus")
    set_row(backend, "chat-1st", created="2026-01-01T00:00:01")
    add_sub_agent(backend, "chat-2nd", "chat", "call_0", text="walrus")
    set_row(backend, "chat-2nd", created="2026-01-01T00:00:21")

    assert cut(backend, "chat", 4) == 2
    assert stored_ids(backend) == {"chat", "chat-1st"}


@_CUTS
def test_a_rewind_in_a_fork_leaves_the_originals_sub_agents(
    storage_backend: Any, cut: Callable[[Any, str, int], int]
) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    _two_exchanges(backend)
    add_sub_agent(backend, "chat-b", "chat", "c2")
    backend.register_workstream("fork", state="creating")
    backend.clone_workstream("chat", "fork", principal_id="", trusted_internal=True)
    save_call(backend, "fork", "c9")
    add_sub_agent(backend, "fork-a", "fork", "c9")

    assert cut(backend, "fork", 0) == 10
    assert stored_ids(backend) == {"chat", "chat-b", "fork"}


@_CUTS
def test_a_rewind_that_fails_leaves_the_sub_agents(
    storage_backend: Any, monkeypatch: pytest.MonkeyPatch, cut: Callable[[Any, str, int], int]
) -> None:
    from turnstone.core.storage import _utils

    backend = storage_backend
    backend.register_workstream("chat")
    save_call(backend, "chat", "c1")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus")
    before = rows_left(backend, "chat", "chat-a")

    def fail(*_args: Any) -> None:
        raise RuntimeError("injected release failure")

    monkeypatch.setattr(_utils, "release_attachment_refs", fail)
    with pytest.raises(RuntimeError, match="injected release failure"):
        cut(backend, "chat", 0)
    assert rows_left(backend, "chat", "chat-a") == before


@pytest.mark.parametrize("stored", ["not json", json.dumps({"id": "c1"}), json.dumps([{}, "x"])])
def test_a_rewind_over_an_unreadable_call_still_works(storage_backend: Any, stored: str) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    backend.save_message("chat", "assistant", "damaged", tool_calls=stored)
    add_sub_agent(backend, "chat-a", "chat", "c1")
    assert backend.truncate_messages_tail("chat", 1) == 1
    assert stored_ids(backend) == {"chat", "chat-a"}


@pytest.mark.parametrize("how", ["delete", "rewind"])
def test_deleted_words_are_not_found_in_later_messages(storage_backend: Any, how: str) -> None:
    """SQLite gives the numbers of deleted messages to the next ones. What the search index still
    held under such a number would be found in a message that never said it."""
    backend = storage_backend
    backend.register_workstream("other")
    backend.register_workstream("chat")
    save_call(backend, "chat", "c1")  # says "handing on"
    add_sub_agent(backend, "chat-a", "chat", "c1")
    backend.save_message("chat-a", "user", "walrus")
    if how == "delete":
        backend.delete_workstream("chat")
    else:
        backend.truncate_messages_tail("chat", 1)

    for n in range(4):
        backend.save_message("other", "user", f"message {n}")
    for word in ("handing", "walrus"):
        assert backend.search_history(word) == []


@pytest.mark.parametrize("how", ["delete", "rewind"])
def test_deleted_calls_without_text_leave_the_search_index_on(
    storage_backend: Any, how: str
) -> None:
    """A message without text never went into the index. Taken out all the same, it lowered the
    index's own count of its rows until a statement failed, and nobody's messages were indexed
    from then on."""
    backend = storage_backend
    backend.register_workstream("other")
    backend.register_workstream("chat")
    save_call(backend, "chat", "c1")
    add_sub_agent(backend, "chat-a", "chat", "c1")
    for n in range(20):
        backend.save_message("chat-a", "assistant", None, tool_calls=json.dumps([{"id": f"c{n}"}]))
    if how == "delete":
        backend.delete_workstream("chat")
    else:
        backend.truncate_messages_tail("chat", 1)

    backend.save_message("other", "user", "walrus")
    if isinstance(backend, SQLiteBackend):
        assert backend._fts5_available
    assert [row[3] for row in backend.search_history("walrus")] == ["walrus"]


# -- Deletes that race with a create ------------------------------------------------------------


class _Growth:
    """A conversation whose sub-agents keep starting others, three levels deep.

    Every sub-agent is a thread that registers itself, takes its lease, saves a message under it
    and starts its own, as the real ones do. A thread stops at the first refusal.
    """

    def __init__(self, backend: Any, root: str, *, width: int = 3, levels: int = 3) -> None:
        self.backend = backend
        self.root = root
        self.width = width
        self.levels = levels
        self.created = 0
        self.refused = 0
        self.errors: list[BaseException] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._spawn(self.root, self.levels)

    def join(self) -> None:
        done = 0
        while done < len(self._threads):
            self._threads[done].join(PATIENCE)
            assert not self._threads[done].is_alive()
            done += 1

    def _spawn(self, parent: str, levels: int) -> None:
        for n in range(self.width):
            thread = threading.Thread(target=self._run, args=(f"{parent}.{n}", parent, levels))
            with self._lock:
                self._threads.append(thread)
            thread.start()

    def _run(self, ws_id: str, parent: str, levels: int) -> None:
        token = f"tok-{ws_id}"
        try:
            self.backend.register_workstream(
                ws_id, parent_ws_id=parent, parent_call_id="c1", fork_reservation_token=token
            )
            with self._lock:
                self.created += 1
            grant = self.backend.acquire_workstream_lease(
                ws_id, incarnation_token=token, holder="node/1", node_id="node", ttl_seconds=30.0
            )
            if grant is None:
                return
            self.backend.save_message(ws_id, "user", "task", lease=grant.fence)
        except SubAgentParentGoneError:
            with self._lock:
                self.refused += 1
        except WorkstreamLeaseLostError:
            pass
        except BaseException as exc:  # surfaced by the test
            self.errors.append(exc)
        else:
            if levels > 1:
                self._spawn(ws_id, levels - 1)


@pytest.mark.no_cover
def test_a_delete_at_any_moment_leaves_no_row(storage_backend: Any) -> None:
    """Deletes at random moments while three levels of sub-agents start others.

    The times are drawn over the length of one undisturbed run, so most deletes land in the
    middle of it: some creates went in before, some come too late. On a machine that is busy by
    fits and starts none of the first twelve may, so it goes on until one does.
    """
    backend = storage_backend
    whole = _Growth(backend, "whole")
    backend.register_workstream("whole")
    started = time.monotonic()
    whole.start()
    whole.join()
    length = time.monotonic() - started
    assert (whole.errors, whole.created) == ([], 39)
    assert backend.delete_workstream("whole")
    assert stored_ids(backend) == set()

    rng = random.Random(1627)
    rounds = caught_in_the_middle = 0
    while rounds < 12 or (not caught_in_the_middle and rounds < 100):
        rounds += 1
        root = f"chat{rounds}"
        backend.register_workstream(root)
        growth = _Growth(backend, root)
        growth.start()
        time.sleep(rng.uniform(0, length))
        assert backend.delete_workstream(root)
        growth.join()
        assert growth.errors == []
        assert stored_ids(backend) == set()
        assert backend.list_orphan_conversations() == []
        caught_in_the_middle += bool(growth.created and growth.refused)
    assert caught_in_the_middle


class _Pause:
    """Stops one thread right after its first statement that matches, until told to go on."""

    def __init__(self, backend: Any, thread_name: str, matches: Callable[[str], bool]) -> None:
        self.reached = threading.Event()
        self.go_on = threading.Event()
        self._engine = backend._engine
        self._thread_name = thread_name
        self._matches = matches

    def _after(self, _conn: Any, _cur: Any, statement: str, *_rest: Any) -> None:
        if (
            threading.current_thread().name == self._thread_name
            and not self.reached.is_set()
            and self._matches(" ".join(statement.split()))
        ):
            self.reached.set()
            hang(self.go_on)

    def __enter__(self) -> _Pause:
        sa.event.listen(self._engine, "after_cursor_execute", self._after)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.go_on.set()
        sa.event.remove(self._engine, "after_cursor_execute", self._after)


def _in_thread(name: str, call: Callable[[], Any]) -> tuple[threading.Thread, list[Any]]:
    outcome: list[Any] = []

    def run() -> None:
        try:
            outcome.append(call())
        except BaseException as exc:  # the test looks at it
            outcome.append(exc)

    thread = threading.Thread(target=run, name=name)
    thread.start()
    return thread, outcome


@pytest.mark.parametrize("parent", ["chat", "chat-a"])
def test_a_delete_waits_for_a_create_that_came_first(storage_backend: Any, parent: str) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1")

    def create() -> bool:
        return bool(
            backend.register_workstream("chat-new", parent_ws_id=parent, parent_call_id="c2")
        )

    with _Pause(backend, "create", lambda sql: sql.startswith("INSERT")) as pause:
        creating, created = _in_thread("create", create)
        assert pause.reached.wait(PATIENCE)
        deleting, deleted = _in_thread("delete", lambda: backend.delete_workstream("chat"))
        deleting.join(timeout=0.5)
        assert deleting.is_alive(), "the delete went past an open create"
        pause.go_on.set()
        creating.join(PATIENCE)
        deleting.join(PATIENCE)
    assert (created, deleted) == ([True], [True])
    assert stored_ids(backend) == set()


@pytest.mark.parametrize("parent", ["chat", "chat-a"])
def test_a_create_that_comes_after_a_delete_is_refused(storage_backend: Any, parent: str) -> None:
    backend = storage_backend
    backend.register_workstream("chat")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus")

    def create() -> bool:
        return bool(
            backend.register_workstream("chat-new", parent_ws_id=parent, parent_call_id="c2")
        )

    # The first row it deletes comes after every lock it takes.
    with _Pause(backend, "delete", lambda sql: sql.startswith("DELETE")) as pause:
        deleting, deleted = _in_thread("delete", lambda: backend.delete_workstream("chat"))
        assert pause.reached.wait(PATIENCE)
        creating, created = _in_thread("create", create)
        creating.join(timeout=0.5)
        assert creating.is_alive(), "the create went past an open delete"
        pause.go_on.set()
        deleting.join(PATIENCE)
        creating.join(PATIENCE)
    assert deleted == [True]
    assert [type(result) for result in created] == [SubAgentParentGoneError]
    assert stored_ids(backend) == set()


def test_the_locks_that_postgresql_takes() -> None:
    """The locks the tests above rely on, as statements, for a run without PostgreSQL."""

    def rows(*ws_ids: str) -> ScriptedPostgresResult:
        return ScriptedPostgresResult(
            rows=[SimpleNamespace(ws_id=ws_id, parent_call_id="c1") for ws_id in ws_ids]
        )

    def statements(conn: ScriptedPostgresConnection) -> list[str]:
        dialect = postgresql.dialect()
        return [" ".join(str(sql.compile(dialect=dialect)).split()) for sql in conn.statements]

    create = ScriptedPostgresConnection([ScriptedPostgresResult(row=("chat",))])
    admit_sub_agent_on_connection(create, "chat", "c1")
    assert statements(create)[0].endswith("FOR KEY SHARE")

    # Two levels, and a third look that finds nothing.
    delete = ScriptedPostgresConnection([rows("a", "b"), rows("a1"), rows()])
    assert lock_sub_agents_on_connection(delete, "chat") == ["a", "b", "a1"]
    looks = statements(delete)
    assert len(looks) == 3
    assert all(look.startswith("SELECT") and look.endswith("FOR UPDATE") for look in looks)


def test_closing_old_rows_does_not_wait_for_a_delete(storage_backend: Any) -> None:
    """The cleanup that closes the rows of a crashed node takes many at once and in no order. It
    must not wait for a row that a delete holds while the delete waits for one of its rows."""
    backend = storage_backend
    if not isinstance(backend, PostgreSQLBackend):
        pytest.skip("SQLite has one writer at a time, so no two can wait for each other")
    for ws_id in ("chat", "old"):
        backend.register_workstream(ws_id, state="running")
    add_sub_agent(backend, "chat-a", "chat", "c1", text="walrus", state="running")
    for ws_id in ("chat", "chat-a", "old"):
        set_row(backend, ws_id, updated=_LONG_AGO)

    with _Pause(backend, "delete", lambda sql: sql.startswith("DELETE")) as pause:
        deleting, deleted = _in_thread("delete", lambda: backend.delete_workstream("chat"))
        assert pause.reached.wait(PATIENCE)
        closing, closed = _in_thread(
            "close",
            lambda: backend.bulk_close_stale_orphans("interactive", "2021-01-01T00:00:00", []),
        )
        closing.join(PATIENCE)
        assert closed == [["old"]]
        pause.go_on.set()
        deleting.join(PATIENCE)
    assert deleted == [True]
    assert stored_ids(backend) == {"old"}
