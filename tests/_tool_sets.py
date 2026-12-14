"""Tool sets and a tool-name reader shared by the prompt, persona and migration tests."""

from __future__ import annotations

import re

from turnstone.core.tools import BUILTIN_TOOL_NAMES

# The tool sets of the two seeded personas that narrow one, as a database migrated to head holds
# them (migrations 063 and 090). ``tests/test_migration_090.py`` checks these against one, so a
# migration that changes a set fails there until this copy follows.
RESEARCHER_TOOLS = frozenset(
    {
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
    }
)
EXECUTIVE_TOOLS = frozenset(
    {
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
    }
)
# A narrower coordinator set, of the kind an operator might keep: the tools that spawn, inspect
# and end workstreams, and memory.
SPAWN_AND_INSPECT_TOOLS = frozenset(
    {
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
    }
)

# The tests' own reading of a builtin tool's name used as a word, not the prompt composer's, so a
# composer that misreads a pattern's tools does not also blind the check.
_A_TOOL_NAME = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(sorted(map(re.escape, BUILTIN_TOOL_NAMES), key=len, reverse=True))
    + r")(?![A-Za-z0-9_])"
)
# The same name where it is called: followed by an opening parenthesis.
_A_TOOL_CALL = re.compile(
    r"(?<![A-Za-z0-9_])("
    + "|".join(sorted(map(re.escape, BUILTIN_TOOL_NAMES), key=len, reverse=True))
    + r")\("
)


def named_tools(text: str) -> set[str]:
    """The builtin tools *text* names, each as a word of its own."""
    return set(_A_TOOL_NAME.findall(text))


def called_tools(text: str) -> set[str]:
    """The builtin tools *text* shows a call to."""
    return set(_A_TOOL_CALL.findall(text))
