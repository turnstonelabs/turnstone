"""Rows of conversations and their sub-agents, shared by the suites that need them.

A sub-agent's row carries the id of the call that started it (``parent_call_id``). The helpers
write whole conversations, so a test can say "a chat with two levels of sub-agents" in a line.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa

from turnstone.core.storage._schema import (
    conversations,
    memory_index_snapshots,
    metadata,
    structured_memories,
    workstreams,
)

if TYPE_CHECKING:
    import threading

    from turnstone.core.storage import AttachmentWrite


#: How many seconds a test may wait for what has to happen. A busy disk makes a save fifty times
#: slower, so no test judges by the clock: one that says "nobody waits for this" lets it hang.
PATIENCE = 60.0

#: Records that name a workstream and stay when it is deleted, and a chat channel's own route.
_KEPT = {
    "channel_routes",
    "intent_verdicts",
    "output_assessments",
    "scheduled_task_runs",
    "usage_events",
}


def hang(until: threading.Event) -> None:
    """Hang until *until* is set, for longer than anybody waits here. Not for ever, or a test that
    failed before would never end."""
    until.wait(2 * PATIENCE)


def save_call(backend: Any, ws_id: str, *call_ids: str) -> None:
    """Store an assistant message that starts a sub-agent with each of *call_ids*."""
    calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "task_agent", "arguments": json.dumps({"prompt": "do it"})},
        }
        for call_id in call_ids
    ]
    backend.save_message(ws_id, "assistant", "handing on", tool_calls=json.dumps(calls))


def save_result(backend: Any, ws_id: str, call_id: str, content: str = "done") -> None:
    """Store the tool result of *call_id*."""
    backend.save_message(ws_id, "tool", content, tool_name="task_agent", tool_call_id=call_id)


def add_sub_agent(
    backend: Any,
    ws_id: str,
    parent: str,
    call_id: str,
    *,
    text: str = "",
    attachments: list[AttachmentWrite] | None = None,
    **row: Any,
) -> None:
    """Register *ws_id* as the sub-agent that call *call_id* of *parent* started.

    With *text* or *attachments* it also gets a first message, and one row in every table that
    hangs on a workstream, so that a delete has something to leave behind.
    """
    assert backend.register_workstream(ws_id, parent_ws_id=parent, parent_call_id=call_id, **row)
    if text or attachments:
        fill(backend, ws_id, text, attachments)


def fill(
    backend: Any, ws_id: str, text: str, attachments: list[AttachmentWrite] | None = None
) -> None:
    """Give *ws_id* a message and one row in every table that hangs on a workstream."""
    if attachments:
        backend.save_user_message_with_attachments(
            ws_id, text, attachments, commit_key=f"first-{ws_id}"
        )
    else:
        backend.save_message(ws_id, "user", text)
    backend.save_workstream_config(ws_id, {"model_alias": "fast"})
    backend.set_workstream_override(ws_id, "node-a")
    backend.create_structured_memory(
        f"mem-{ws_id}",
        f"note_{ws_id}".replace("-", "_"),
        "a note",
        "general",
        "workstream",
        ws_id,
        "x",
    )
    backend.create_watch(
        f"watch-{ws_id}", ws_id, "node-a", "w", "true", 60.0, None, 100, "model", "2026-01-01"
    )
    with backend._engine.begin() as conn:
        conn.execute(
            sa.insert(memory_index_snapshots).values(
                ws_id=ws_id,
                visibility_key="k",
                content="index",
                format_version=1,
                entry_count=0,
                char_count=5,
                captured_at="2026-01-01T00:00:00",
            )
        )


def rows_left(backend: Any, *ws_ids: str) -> dict[str, int]:
    """How many rows each table still holds for *ws_ids*; tables with none are left out."""
    counts = {}
    with backend._engine.connect() as conn:
        for table in metadata.sorted_tables:
            column = table.c.scope_id if table is structured_memories else table.c.get("ws_id")
            if column is None or table.name in _KEPT:
                continue
            n = conn.execute(
                sa.select(sa.func.count()).select_from(table).where(column.in_(ws_ids))
            ).scalar_one()
            if n:
                counts[table.name] = n
    return counts


def stored_ids(backend: Any) -> set[str]:
    """Every ``ws_id`` in the ``workstreams`` table, whatever its state or mark."""
    with backend._engine.connect() as conn:
        return {str(row[0]) for row in conn.execute(sa.select(workstreams.c.ws_id))}


def set_row(backend: Any, ws_id: str, **values: Any) -> None:
    """Set columns of one ``workstreams`` row directly (times and leases in the past)."""
    with backend._engine.begin() as conn:
        conn.execute(sa.update(workstreams).where(workstreams.c.ws_id == ws_id).values(**values))


def set_message_times(backend: Any, ws_id: str, *stamps: str) -> None:
    """Set the time of each message of *ws_id*, first to last."""
    with backend._engine.begin() as conn:
        ids = [
            row[0]
            for row in conn.execute(
                sa.select(conversations.c.id)
                .where(conversations.c.ws_id == ws_id)
                .order_by(conversations.c.id)
            )
        ]
        assert len(ids) == len(stamps)
        for row_id, stamp in zip(ids, stamps, strict=True):
            conn.execute(
                sa.update(conversations).where(conversations.c.id == row_id).values(timestamp=stamp)
            )
