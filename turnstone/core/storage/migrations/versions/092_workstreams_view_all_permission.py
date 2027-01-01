"""Grant workstreams.view_all to every existing role.

The exclusive-mode visibility flag: without ``workstreams.view_all`` a
principal sees unfiled workstreams (no project link) only on rows it
created itself.  The pre-flag behaviour is the trusted-team default —
everyone sees everyone's unfiled workstreams — so the upgrade adds the
permission to EVERY role already in the table (builtins AND custom),
making the flag opt-out instead of opt-in.  Custom roles are included
deliberately: an upgrade must not silently strip a role of rows it could
see before, and no permission implies another (no backdoor) — the grant
is written into each role's baseline so an admin who revokes it later
gets exactly the exclusive-mode restriction, with nothing else
re-granting it.

Grant/revoke overrides stay authoritative over the new baseline (same
contract as migration 088): an existing explicit revoke of
``workstreams.view_all`` still wins.

The downgrade removes the permission from every role (symmetric, and the
only thing a migration can do — it cannot reconstruct which roles held
it before the upgrade).

Revision ID: 092
Revises: 091
Create Date: 2026-12-30
"""

import sqlalchemy as sa
from alembic import op

revision = "092"
down_revision = "091"
branch_labels = None
depends_on = None


def _set_permission(*, granted: bool) -> None:
    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT role_id, permissions FROM roles")).fetchall()
    for role_id, baseline in rows:
        permissions = [p.strip() for p in baseline.split(",") if p.strip()]
        if granted:
            if "workstreams.view_all" in permissions:
                continue
            permissions.append("workstreams.view_all")
        else:
            permissions = [p for p in permissions if p != "workstreams.view_all"]
        conn.execute(
            sa.text("UPDATE roles SET permissions = :permissions WHERE role_id = :role_id"),
            {"permissions": ",".join(permissions), "role_id": role_id},
        )


def upgrade() -> None:
    _set_permission(granted=True)


def downgrade() -> None:
    _set_permission(granted=False)
