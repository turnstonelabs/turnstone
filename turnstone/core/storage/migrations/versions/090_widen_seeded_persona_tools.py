"""Widen the tool sets of the built-in researcher and executive personas.

A persona's set is what its requests send, and a call to a tool that no request sent is refused,
so a set has to name every tool the persona is meant to work with.

- ``researcher`` is told to produce evidence when it has to (run a snippet to check a
  calculation, reproduce a result), and its set had nothing to run one with. It gains ``bash``,
  with ``bash_output`` and ``kill_shell``, which read and stop a command that ``bash`` leaves
  running in the background.
- ``executive`` gains ``tasks``, ``skills``, ``notify``, ``close_all_children``,
  ``delete_workstream`` and ``recall``. With them its set holds every coordinator tool but
  the two that read MCP resources and prompts, which a persona with MCP off is not sent.

Only a set that still holds exactly the tools migration 063 seeded is changed, however the list
is written. A set an operator has edited, or cleared to unrestricted, is theirs and stays as it
is. Workstreams keep the set stamped on them at creation; new workstreams get the new one.

Revision ID: 090
Revises: 089
Create Date: 2026-12-03
"""

import datetime
import json

import sqlalchemy as sa
from alembic import op

revision = "090"
down_revision = "089"
branch_labels = None
depends_on = None

_RESEARCHER_SEEDED = [
    "read_file",
    "search",
    "web_fetch",
    "web_search",
    "recall",
    "memory",
    "tool_search",
]
# The shell tools sit with the other tools that act on the workspace, ahead of the web ones.
_RESEARCHER_WIDENED = [
    "read_file",
    "search",
    "bash",
    "bash_output",
    "kill_shell",
    "web_fetch",
    "web_search",
    "recall",
    "memory",
    "tool_search",
]

_EXECUTIVE_SEEDED = [
    "spawn_workstream",
    "spawn_batch",
    "send_to_workstream",
    "wait_for_workstream",
    "inspect_workstream",
    "list_workstreams",
    "list_nodes",
    "close_workstream",
    "cancel_workstream",
    "memory",
]
# Closing and deleting sit with the other lifecycle tools; planning, skills, notifying and
# recall follow them, ahead of memory.
_EXECUTIVE_WIDENED = [
    "spawn_workstream",
    "spawn_batch",
    "send_to_workstream",
    "wait_for_workstream",
    "inspect_workstream",
    "list_workstreams",
    "list_nodes",
    "close_workstream",
    "close_all_children",
    "cancel_workstream",
    "delete_workstream",
    "tasks",
    "skills",
    "notify",
    "recall",
    "memory",
]

# (persona_id, the set migration 063 seeded, the set this migration gives it)
_TOOL_SETS = [
    ("builtin-researcher", _RESEARCHER_SEEDED, _RESEARCHER_WIDENED),
    ("builtin-executive", _EXECUTIVE_SEEDED, _EXECUTIVE_WIDENED),
]


# The tools that come with ``bash``. The application reads a set without them, so a persona
# saved from the editor after the upgrade no longer names them. Spelled out here: a migration
# does not import the application.
_COME_WITH_BASH = frozenset({"bash_output", "kill_shell"})


def _replace_tool_set(
    persona_id: str, old: list[str], new: list[str], *, ignoring: frozenset[str] = frozenset()
) -> None:
    """Give the persona *new* when its set still holds exactly the tools of *old*.

    The names in *ignoring* do not count on either side of that comparison.
    """
    conn = op.get_bind()
    stored = conn.execute(
        sa.text("SELECT tool_allowlist FROM personas WHERE persona_id = :pid"),
        {"pid": persona_id},
    ).scalar()
    if stored is None:  # no such row, or a set cleared to unrestricted
        return
    try:
        current = json.loads(stored)
    except (ValueError, RecursionError):
        return
    if not isinstance(current, list) or not all(isinstance(name, str) for name in current):
        return
    if set(current) - ignoring != set(old) - ignoring:
        return
    conn.execute(
        sa.text(
            "UPDATE personas SET tool_allowlist = :tools, updated = :now WHERE persona_id = :pid"
        ),
        {
            "tools": json.dumps(new),
            "now": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S"),
            "pid": persona_id,
        },
    )


def upgrade() -> None:
    for persona_id, seeded, widened in _TOOL_SETS:
        _replace_tool_set(persona_id, seeded, widened)


def downgrade() -> None:
    # A set saved without the tools that come with ``bash`` is still the set the upgrade wrote.
    for persona_id, seeded, widened in _TOOL_SETS:
        _replace_tool_set(persona_id, widened, seeded, ignoring=_COME_WITH_BASH)
