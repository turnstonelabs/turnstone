"""Mark the workstreams that sub-agents work in.

``parent_call_id`` holds the id of the call that started the sub-agent, in the conversation that
``parent_ws_id`` names. Every other workstream has none: a saved row stays what it is, and a
coordinator's children keep a parent without a call.

Revision ID: 091
Revises: 090
Create Date: 2026-12-25
"""

import sqlalchemy as sa
from alembic import op

revision = "091"
down_revision = "090"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("workstreams") as batch_op:
        batch_op.add_column(sa.Column("parent_call_id", sa.Text, nullable=True))
    # A downgrade drops the marks, but a sub-agent can still be told: it alone has a conversation
    # above it. No release has let another workstream have any parent but a coordinator.
    op.execute(
        "UPDATE workstreams SET parent_call_id = 'unknown' WHERE parent_ws_id IN "
        "(SELECT ws_id FROM workstreams WHERE kind = 'interactive')"
    )


def downgrade() -> None:
    with op.batch_alter_table("workstreams") as batch_op:
        batch_op.drop_column("parent_call_id")
