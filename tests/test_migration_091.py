"""Migration 091 adds the mark of a sub-agent's row; saved rows stay ordinary workstreams."""

from __future__ import annotations

from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

_READ = sa.text("SELECT ws_id, parent_ws_id, parent_call_id FROM workstreams ORDER BY ws_id")


def _add(conn: sa.Connection, ws_id: str, kind: str, parent: str | None, call_id: str = "") -> None:
    columns, values = "ws_id, kind, parent_ws_id, created, updated", ":ws, :kind, :parent, :at, :at"
    if call_id:
        columns, values = f"{columns}, parent_call_id", f"{values}, :call"
    conn.execute(
        sa.text(f"INSERT INTO workstreams ({columns}) VALUES ({values})"),
        {"ws": ws_id, "kind": kind, "parent": parent, "at": "2026-01-01", "call": call_id},
    )


def _roundtrip(url: str) -> None:
    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[1] / "turnstone/core/storage/migrations"),
    )
    cfg.set_main_option("sqlalchemy.url", str(url).replace("%", "%%"))
    command.upgrade(cfg, "090")
    engine = sa.create_engine(url)
    try:
        with engine.begin() as conn:
            _add(conn, "chat", "interactive", None)
            _add(conn, "coordinator", "coordinator", None)
            _add(conn, "its child", "interactive", "coordinator")
        command.upgrade(cfg, "091")
        saved = [
            ("chat", None, None),
            ("coordinator", None, None),
            # A coordinator's child has a parent and no call.
            ("its child", "coordinator", None),
        ]
        with engine.begin() as conn:
            assert conn.execute(_READ).all() == saved
            _add(conn, "sub-agent", "interactive", "chat", "call-1")
            _add(conn, "sub-agent below", "interactive", "sub-agent", "call-2")
        # The version before can't keep the marks. Without them its sub-agents would be chats.
        command.downgrade(cfg, "090")
        command.upgrade(cfg, "091")
        with engine.connect() as conn:
            assert conn.execute(_READ).all() == [
                *saved,
                ("sub-agent", "chat", "unknown"),
                ("sub-agent below", "sub-agent", "unknown"),
            ]
    finally:
        engine.dispose()


def test_mark_migration_sqlite(tmp_path: Path) -> None:
    _roundtrip(f"sqlite:///{tmp_path / 'mark.db'}")


def test_mark_migration_postgresql(fresh_pg_url: sa.URL) -> None:
    _roundtrip(fresh_pg_url.render_as_string(hide_password=False))
