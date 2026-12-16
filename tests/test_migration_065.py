"""Tests for alembic migration 065 (capture Entra oid/tid on oidc_identities).

Drives ``command.upgrade``/``downgrade`` against an isolated SQLite database per
test (the 060/062/063 harness pattern), then asserts:

* upgrade adds the ``oid``/``tid`` columns and the ``idx_oidc_identities_oid``
  index;
* a pre-065 row keeps its values and gains ``""`` for the new columns;
* downgrade removes the columns + index, returning ``oidc_identities`` to its
  exact pre-065 shape — this pins the **clean-rollback** guarantee (the change
  can be backed out with no orphaned state if the upstream PR is rejected);
* no migration sends ALTER TABLE ADD, DROP or RENAME COLUMN for a column named
  ``rowid``, ``_rowid_`` or ``oid``, which SQLite 3.54 and later refuse.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy import event
from sqlalchemy.engine import Engine

if TYPE_CHECKING:
    from collections.abc import Iterator

_MIGRATIONS_DIR = str(
    Path(__file__).resolve().parent.parent / "turnstone" / "core" / "storage" / "migrations"
)

_ROWID_ALIASES = {"rowid", "_rowid_", "oid"}
_ALTER_COLUMN = re.compile(
    r"ALTER\s+TABLE\s+\S+\s+(?:ADD|DROP|RENAME)\s+(?:COLUMN\s+)?(\S+)(?:\s+TO\s+(\S+))?",
    re.IGNORECASE,
)


def _alembic_cfg(db_path: Path) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", _MIGRATIONS_DIR)
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return cfg


@contextlib.contextmanager
def _refused_by_sqlite_354() -> Iterator[list[str]]:
    """Collect each ALTER TABLE ADD, DROP or RENAME COLUMN statement that names a rowid alias.

    SQLite 3.54 and later refuse those on any table with a rowid; CREATE TABLE still accepts the
    names. Alembic builds its own engine, so the hook listens on every engine.
    """
    refused: list[str] = []

    def check(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        match = _ALTER_COLUMN.match(statement.strip())
        names = {name.strip('"`[]').lower() for name in match.groups() if name} if match else set()
        if names & _ROWID_ALIASES:
            refused.append(" ".join(statement.split()))

    event.listen(Engine, "before_cursor_execute", check)
    try:
        yield refused
    finally:
        event.remove(Engine, "before_cursor_execute", check)


class TestMigration065:
    def test_upgrade_adds_oid_tid_and_index(self, tmp_path: Path) -> None:
        db_path = tmp_path / "065-up.db"
        command.upgrade(_alembic_cfg(db_path), "065")

        engine = sa.create_engine(f"sqlite:///{db_path}")
        try:
            insp = sa.inspect(engine)
            cols = {c["name"] for c in insp.get_columns("oidc_identities")}
            assert {"oid", "tid"} <= cols
            idx = {i["name"] for i in insp.get_indexes("oidc_identities")}
            assert "idx_oidc_identities_oid" in idx
            # On SQLite 065 rebuilds the table, which keeps its index and primary key.
            assert "idx_oidc_identities_user_id" in idx
            pk = insp.get_pk_constraint("oidc_identities")["constrained_columns"]
            assert pk == ["issuer", "subject"]
        finally:
            engine.dispose()

    def test_preexisting_row_migrates_with_empty_default(self, tmp_path: Path) -> None:
        db_path = tmp_path / "065-default.db"
        cfg = _alembic_cfg(db_path)
        # Stop at 064, insert a pre-065 identity, THEN upgrade to 065.
        command.upgrade(cfg, "064")
        engine = sa.create_engine(f"sqlite:///{db_path}")
        try:
            with engine.begin() as conn:
                conn.execute(
                    sa.text(
                        "INSERT INTO oidc_identities "
                        "(issuer, subject, user_id, email, created, last_login) "
                        "VALUES ('iss', 'sub', 'u1', 'a@example.com', "
                        "'2026-01-01T00:00:00', '2026-01-02T00:00:00')"
                    )
                )
            command.upgrade(cfg, "065")
            with engine.connect() as conn:
                rows = conn.execute(
                    sa.text(
                        "SELECT issuer, subject, user_id, email, created, last_login, oid, tid "
                        "FROM oidc_identities"
                    )
                ).fetchall()
            # On SQLite 065 copies the rows into a rebuilt table: every value must survive it.
            assert [tuple(row) for row in rows] == [
                (
                    "iss",
                    "sub",
                    "u1",
                    "a@example.com",
                    "2026-01-01T00:00:00",
                    "2026-01-02T00:00:00",
                    "",
                    "",
                )
            ]
        finally:
            engine.dispose()

    def test_downgrade_removes_oid_tid_and_index(self, tmp_path: Path) -> None:
        db_path = tmp_path / "065-down.db"
        cfg = _alembic_cfg(db_path)
        command.upgrade(cfg, "065")
        command.downgrade(cfg, "064")

        engine = sa.create_engine(f"sqlite:///{db_path}")
        try:
            insp = sa.inspect(engine)
            cols = {c["name"] for c in insp.get_columns("oidc_identities")}
            assert "oid" not in cols and "tid" not in cols
            idx = {i["name"] for i in insp.get_indexes("oidc_identities")}
            assert "idx_oidc_identities_oid" not in idx
        finally:
            engine.dispose()

    def test_downgrade_then_upgrade_round_trip(self, tmp_path: Path) -> None:
        """up -> down -> up must land cleanly (no leftover column/index conflict)."""
        db_path = tmp_path / "065-roundtrip.db"
        cfg = _alembic_cfg(db_path)
        command.upgrade(cfg, "065")
        command.downgrade(cfg, "064")
        command.upgrade(cfg, "065")

        engine = sa.create_engine(f"sqlite:///{db_path}")
        try:
            cols = {c["name"] for c in sa.inspect(engine).get_columns("oidc_identities")}
            assert {"oid", "tid"} <= cols
        finally:
            engine.dispose()

    def test_no_migration_alters_a_rowid_alias_column(self, tmp_path: Path) -> None:
        """No upgrade, and no downgrade back to 064, alters a rowid-alias column (#1657).

        SQLite 3.54 and later refuse ALTER TABLE ADD, DROP or RENAME COLUMN for ``rowid``,
        ``_rowid_`` or ``oid``. Adding ``oid`` that way left new databases at 064 there, so 065
        rebuilds the table on SQLite. The statements are checked because the SQLite under test
        may be older.
        """
        cfg = _alembic_cfg(tmp_path / "065-rowid-alias.db")

        with _refused_by_sqlite_354() as refused:
            command.upgrade(cfg, "head")
            command.downgrade(cfg, "064")

        assert refused == []
