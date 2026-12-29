"""Transactions that share pictures take them in one order, so none waits for another in a circle.

A picture is stored once and counted. Two conversations that hold the same two pictures therefore
write the same two rows when they are saved, copied, cut or deleted.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from tests._storage_fakes import make_attachment
from turnstone.core.storage._postgresql import PostgreSQLBackend
from turnstone.core.storage._schema import workstream_attachments, workstreams
from turnstone.core.storage._utils import release_attachment_refs, retain_attachment_refs

if TYPE_CHECKING:
    from collections.abc import Callable

A, M, Z = (letter * 64 for letter in "amz")


def _save(backend: Any, ws_id: str, *pictures: str) -> int:
    attachments = [make_attachment(picture, b"picture") for picture in pictures]
    return int(
        backend.save_user_message_with_attachments(
            ws_id, "look", attachments, commit_key=f"{ws_id}-{'-'.join(pictures)}"
        )
    )


def _counts(backend: Any) -> dict[str, int]:
    with backend._engine.connect() as conn:
        columns = workstream_attachments.c
        return {
            row.attachment_id: row.refcount
            for row in conn.execute(sa.select(columns.attachment_id, columns.refcount))
        }


def _hold(conn: Any, picture: str) -> None:
    """Write the row of *picture*, or add it, without a commit."""
    blob = make_attachment(picture, b"picture")
    values = {name: getattr(blob, name) for name in blob.__dataclass_fields__}
    conn.execute(
        postgresql.insert(workstream_attachments)
        .values(**values, created="2026-01-01T00:00:00")
        .on_conflict_do_update(index_elements=["attachment_id"], set_={"origin": "upload"})
    )


def _meet(
    backend: Any, held: str, first: Callable[[], Any], second: Callable[[], Any]
) -> list[Any]:
    """What *first* and *second* return when both are in the middle of their work at once.

    The picture *held* stops *first*. *second* starts then, and *held* is let go once *second*
    waits as well. If they wait for each other, PostgreSQL ends one of them after a second, and
    its error is in the result.
    """
    outcomes: list[Any] = [None, None]

    def run(n: int, call: Callable[[], Any]) -> None:
        try:
            outcomes[n] = call()
        except Exception as exc:  # the test compares it
            outcomes[n] = exc

    # The sessions that wait for the holder, directly or for one that does. Others may wait for
    # something else at any time.
    waiting = sa.text(
        "WITH RECURSIVE queue(pid) AS (SELECT CAST(:holder AS integer) UNION SELECT a.pid "
        "FROM pg_stat_activity a JOIN queue ON queue.pid = ANY(pg_blocking_pids(a.pid))) "
        "SELECT count(*) - 1 FROM queue"
    )
    threads = [
        threading.Thread(target=run, args=(n, call)) for n, call in enumerate((first, second))
    ]
    with backend._engine.connect() as holder, backend._engine.connect() as watcher:
        _hold(holder, held)
        pid = holder.execute(sa.text("SELECT pg_backend_pid()")).scalar()
        for expected, thread in enumerate(threads, start=1):
            thread.start()
            deadline = time.monotonic() + 20
            while watcher.execute(waiting, {"holder": pid}).scalar() < expected:
                assert thread.is_alive() and time.monotonic() < deadline, outcomes
                watcher.rollback()
                time.sleep(0.01)
        holder.rollback()
        for thread in threads:
            thread.join(timeout=20)
    return outcomes


@pytest.fixture
def pg(storage_backend: Any) -> PostgreSQLBackend:
    if not isinstance(storage_backend, PostgreSQLBackend):
        pytest.skip("SQLite has one writer at a time")
    return storage_backend


def test_two_messages_name_the_same_new_pictures_in_different_orders(
    pg: PostgreSQLBackend,
) -> None:
    for ws_id in ("one", "two"):
        pg.register_workstream(ws_id)

    saved = _meet(pg, M, lambda: _save(pg, "one", A, M, Z), lambda: _save(pg, "two", Z, A))

    assert [type(result) for result in saved] == [int, int], saved
    assert _counts(pg) == {A: 2, M: 1, Z: 2}


def test_the_cleanup_of_half_made_creates_releases_all_their_pictures_at_once(
    pg: PostgreSQLBackend,
) -> None:
    """It deletes many workstreams in one transaction. One picture after the other would be in
    the order of the workstreams."""
    pg.register_workstream("chat")
    _save(pg, "chat", A, Z)
    stale = {"stale-1": Z, "stale-2": M, "stale-3": A}
    for ws_id, picture in stale.items():
        pg.register_workstream(ws_id, state="creating")
        _save(pg, ws_id, picture)
    with pg._engine.begin() as conn:
        for ws_id in stale:  # the last write puts the row last in the table
            old = sa.update(workstreams).where(workstreams.c.ws_id == ws_id)
            conn.execute(old.values(updated="2020-01-01T00:00:00"))
        for picture in (A, M, Z):
            _hold(conn, picture)

    outcome = _meet(
        pg,
        M,
        lambda: pg.delete_stale_creating_reservations("interactive", "2021-01-01", []),
        lambda: pg.delete_workstream("chat"),
    )

    assert outcome == [list(stale), True]
    assert _counts(pg) == {}


def test_a_deleted_coordinator_and_a_child_that_saves_the_same_picture(
    pg: PostgreSQLBackend,
) -> None:
    """The child's save has its own row and wants the picture. The delete wants the child's row,
    to take itself out of it, so it must not have the picture yet."""
    pg.register_workstream("boss", kind="coordinator")
    pg.register_workstream("child", parent_ws_id="boss")
    _save(pg, "boss", Z)

    saved, deleted = _meet(
        pg, A, lambda: _save(pg, "child", A, Z), lambda: pg.delete_workstream("boss")
    )

    assert (type(saved), deleted) == (int, True), saved
    assert _counts(pg) == {A: 1, Z: 1}


def test_an_import_into_a_conversation_that_somebody_registers_meanwhile(
    pg: PostgreSQLBackend,
) -> None:
    """The import found no row to lock at its start. It meets the new one at the end."""
    pg.register_workstream("chat")
    _save(pg, "chat", A, M)
    rows = [{"ws_id": "late", "role": "user", "content": "old", "attachment_ids": [A, M]}]

    def register_and_save() -> int:
        assert pg.register_workstream("late")
        return _save(pg, "late", A)

    imported, saved = _meet(pg, M, lambda: pg.save_messages_bulk(rows), register_and_save)

    assert (imported, type(saved)) == (None, int), (imported, saved)
    assert _counts(pg) == {A: 3, M: 2}


@pytest.mark.parametrize("change", [retain_attachment_refs, release_attachment_refs])
def test_the_rows_of_several_pictures_are_locked_in_the_order_of_their_ids(
    change: Callable[[Any, list[str]], None],
) -> None:
    """As a statement, for a run without PostgreSQL. A plain UPDATE takes them as its plan finds
    them."""
    conn = MagicMock()
    conn.execute.return_value.scalars.return_value = [A, Z]

    change(conn, [Z, A])

    statement = conn.execute.call_args_list[0].args[0]
    update = " ".join(str(statement.compile(dialect=postgresql.dialect())).split())
    assert update.startswith("UPDATE workstream_attachments")
    assert "ORDER BY workstream_attachments.attachment_id FOR UPDATE)" in update
