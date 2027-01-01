"""workstreams.view_all: every role gains the exclusive-mode flag on upgrade."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic import command, op
from alembic.config import Config

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "turnstone/core/storage/migrations/versions/092_workstreams_view_all_permission.py"
)


def _load_migration_module():
    """Migration filenames start with a digit — not importable by statement,
    so load the module from its path (the same file alembic loads)."""
    spec = importlib.util.spec_from_file_location("mig092", _MIGRATION_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _config(db_path: Path) -> Config:
    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[1] / "turnstone/core/storage/migrations"),
    )
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return cfg


def _roles(engine: sa.Engine) -> dict[str, set[str]]:
    with engine.connect() as conn:
        return {
            role_id: set(permissions.split(","))
            for role_id, permissions in conn.execute(
                sa.text("SELECT role_id, permissions FROM roles")
            )
        }


def test_view_all_upgrade_grants_every_role_and_round_trips(tmp_path):
    path = tmp_path / "view-all-permission.db"
    cfg = _config(path)
    command.upgrade(cfg, "091")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO roles "
                    "(role_id, name, display_name, permissions, builtin, org_id, created, updated) "
                    "VALUES ('custom', 'custom', 'Custom', 'read,write', 0, '', '', '')"
                )
            )
        before = _roles(engine)
        command.upgrade(cfg, "092")
        after = _roles(engine)
        # EVERY role — builtin and custom alike — gains the flag: the upgrade
        # must not silently strip any pre-existing role of the unfiled rows
        # it could see before.
        assert all("workstreams.view_all" in perms for perms in after.values())
        assert after == {role: perms | {"workstreams.view_all"} for role, perms in before.items()}
        command.downgrade(cfg, "091")
        assert _roles(engine) == before
        command.upgrade(cfg, "092")
        assert _roles(engine) == after
    finally:
        engine.dispose()


def test_view_all_grant_body_never_duplicates_an_existing_hold():
    """The no-duplicate guard in ``_set_permission``: a role that already
    holds the permission is left untouched (no second comma entry), while a
    role without it gains exactly one."""
    mod = _load_migration_module()

    class _Res:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def __init__(self, rows):
            self.rows = rows  # list[(role_id, permissions)]
            self.updated: list[tuple[str, str]] = []

        def execute(self, _stmt, params=None):
            if params is None:
                return _Res(self.rows)
            self.updated.append((params["role_id"], params["permissions"]))
            return None

    conn = _FakeConn(
        [
            ("has-it", "read,workstreams.view_all"),
            ("lacks-it", "read,write"),
        ]
    )
    original = op.get_bind
    try:
        op.get_bind = lambda: conn  # type: ignore[assignment]
        mod._set_permission(granted=True)
    finally:
        op.get_bind = original  # type: ignore[assignment]
    assert conn.updated == [("lacks-it", "read,write,workstreams.view_all")]


def test_view_all_upgrade_preserves_explicit_role_overrides(tmp_path, sqlite_backend_factory):
    path = tmp_path / "view-all-overrides.db"
    cfg = _config(path)
    command.upgrade(cfg, "091")
    storage = sqlite_backend_factory(str(path), create_tables=False)
    # An operator who pre-emptively revoked the flag on a builtin must keep
    # the revoke: overrides stay authoritative over the new baseline (088
    # contract).
    storage.set_role_overrides("builtin-admin", set(), {"workstreams.view_all"})
    before = {
        role: storage.list_role_overrides(role) for role in ("builtin-admin", "builtin-operator")
    }
    command.upgrade(cfg, "092")
    assert {role: storage.list_role_overrides(role) for role in before} == before
    admin = storage.effective_role_permissions("builtin-admin")
    assert "workstreams.view_all" in admin["baseline"]
    assert "workstreams.view_all" not in admin["effective"]
