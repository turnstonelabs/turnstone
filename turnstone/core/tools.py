"""Tool definitions — auto-loaded from turnstone/tools/*.json."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
_META_KEYS = {
    "task_agent",
    "coordinator",
    "interactive",
    "auto_approve",
    "primary_key",
    # Per-kind variant overrides.  Schema:
    #   "kind_variants": {
    #       "<kind>": {
    #           "description": "kind-specific description",
    #           "parameter_overrides": {
    #               "<param-name>": {... partial JSON-Schema overlay ...}
    #           }
    #       }
    #   }
    # ``description`` REPLACES the base description for the kind; each
    # entry in ``parameter_overrides`` is dict-merged onto the matching
    # ``parameters.properties.<param>`` entry so a ``scope`` enum can
    # be narrowed per-kind without re-stating the rest of the param
    # schema.  See ``memory.json`` for the canonical example.
    "kind_variants",
    # Working-directory note templates, rendered into the description at
    # session tool-list build time by ``apply_cwd_context``.  Declared by
    # tools whose semantics depend on the process cwd (shell execution,
    # relative-path resolution).  See ``bash.json`` for the canonical
    # example.
    "cwd_note",
    "workspace_note",
    # Description text that is said only beside another tool: a mapping from that
    # tool's name to the exact text in this tool's description that names it.
    # ``drop_text_for_absent_tools`` removes the text from a tool list that does
    # not hold the named tool, so marked text does not point a session at a tool
    # it is not sent.  See ``bash.json`` for the canonical example.
    "only_with_tool",
}


def _load_tools() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all .json files from the tools directory.

    Returns (tool_defs, metadata) where:
      - tool_defs: list of OpenAI function-calling dicts
      - metadata: dict mapping tool_name -> {task_agent, coordinator,
                  interactive, auto_approve, primary_key, kind_variants}
    """
    tools = []
    meta = {}
    for path in sorted(_TOOLS_DIR.glob("*.json")):
        with open(path) as f:
            raw = json.load(f)
        name = raw["name"]
        # Extract turnstone metadata, leave only OpenAI schema fields
        tool_meta = {k: raw.pop(k) for k in list(raw) if k in _META_KEYS}
        meta[name] = tool_meta
        tools.append({"type": "function", "function": raw})
    return tools, meta


def _apply_kind_variant(tool: dict[str, Any], kind: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Return a kind-specific copy of ``tool`` with description / params overridden.

    Each kind sees only the surface it can actually use — for ``memory``,
    coord sessions get ``coordinator`` plus the attach-dependent ``project``
    scope, while interactive sessions get global/workstream/user plus
    ``project``.  This keeps the LLM contract tight: the model never sees enum
    values it can't use, and never reads description sentences explaining why
    a scope is forbidden.

    No-op (returns the input tool unchanged) when the tool has no
    ``kind_variants`` metadata or no entry for ``kind``.  Otherwise
    deep-copies the tool's function dict so the per-kind list doesn't
    share mutable state with the union ``TOOLS`` list or the other
    kind's list.
    """
    variants = meta.get("kind_variants") or {}
    variant = variants.get(kind)
    if not variant:
        return tool
    new_tool = copy.deepcopy(tool)
    if "description" in variant:
        new_tool["function"]["description"] = variant["description"]
    overrides = variant.get("parameter_overrides") or {}
    if overrides:
        props = new_tool["function"].get("parameters", {}).get("properties", {})
        for param_name, overlay in overrides.items():
            if param_name in props and isinstance(overlay, dict):
                props[param_name].update(overlay)
    return new_tool


TOOLS, _META = _load_tools()

TASK_AGENT_TOOLS = [t for t in TOOLS if _META[t["function"]["name"]].get("task_agent")]
# COORDINATOR_TOOLS apply the ``coordinator`` kind variant (if any) so a
# coord session sees the coord-tailored description + parameter schema.
COORDINATOR_TOOLS = [
    _apply_kind_variant(t, "coordinator", _META[t["function"]["name"]])
    for t in TOOLS
    if _META[t["function"]["name"]].get("coordinator")
]
# Interactive sessions — the default session kind — must NOT see coordinator-only
# tools (``spawn_workstream`` et al.) in their tool set.  Coordinator-only tools
# require a ``coord_client`` that only console-hosted coordinator sessions
# have, and exposing them to interactive sessions also pollutes the
# tool-search threshold count.
#
# A tool can opt INTO both kinds with ``"interactive": true`` alongside
# ``"coordinator": true`` — used for tools whose behaviour makes sense in
# both contexts (e.g. ``memory``).  Dual-kind tools also apply the
# ``interactive`` kind variant when present so the IC-flavored
# description / param schema replaces the union default.  Without the
# explicit opt-in, ``"coordinator": true`` is read as "coord-only" and
# the tool is stripped from interactive sessions.  ``TOOLS`` stays as
# the union for introspection / schema docs / eval catalogs.
INTERACTIVE_TOOLS = [
    _apply_kind_variant(t, "interactive", _META[t["function"]["name"]])
    for t in TOOLS
    if (
        not _META[t["function"]["name"]].get("coordinator")
        or _META[t["function"]["name"]].get("interactive")
    )
]
INTERACTIVE_TOOL_NAMES = frozenset(t["function"]["name"] for t in INTERACTIVE_TOOLS)
TASK_AUTO_TOOLS = {n for n, m in _META.items() if m.get("auto_approve")}
PRIMARY_KEY_MAP = {n: m["primary_key"] for n, m in _META.items() if "primary_key" in m}


# Keys a malformed call's arguments are searched for: primary and identifying
# ones, so the model sees a minimal salvaged call and resubmits with correct
# JSON.  Coordinator keys (ws_id, message, initial_message, parent_ws_id) keep a
# malformed coordinator call from being a dead end.
_SALVAGE_KEYS = (
    "action",
    "command",
    "code",
    "content",
    "initial_message",
    "message",
    "name",
    "page",
    "parent_ws_id",
    "path",
    "pattern",
    "prompt",
    "query",
    "status",
    "task_id",
    "title",
    "uri",
    "url",
    "ws_id",
)


# How deeply a tool call's parsed arguments may nest objects and lists. JSON this deep still parses
# (to about 10,000 levels on Python 3.13), but code that walks it one level per call does not: an
# MCP call's serializer stops at 255 levels, and Python's recursion limit is about 1,000.
MAX_TOOL_ARGUMENT_DEPTH = 100


def nested_deeper_than(value: Any, limit: int) -> bool:
    """Whether *value*, parsed JSON, nests objects and lists more than *limit* levels deep.

    Walked without recursion, so a value too deep for recursive code is measured safely.
    """
    if not isinstance(value, (dict, list)):
        return False
    stack: list[tuple[dict[Any, Any] | list[Any], int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return True
        children = node.values() if isinstance(node, dict) else node
        stack.extend((child, depth + 1) for child in children if isinstance(child, (dict, list)))
    return False


def salvage_tool_arguments(func_name: str, raw_args: str) -> dict[str, Any] | None:
    """Arguments recovered from *raw_args* that are not valid JSON, else ``None``.

    First the string value of a known key (:data:`_SALVAGE_KEYS`), then a bare
    string with no JSON wrapper, taken as the tool's primary key
    (:data:`PRIMARY_KEY_MAP`).
    """
    for key in _SALVAGE_KEYS:
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_args)
        if m:
            try:
                val = json.loads('"' + m.group(1) + '"')
            except (json.JSONDecodeError, Exception):
                val = m.group(1)
            return {key: val}
    if raw_args.strip() and not raw_args.strip().startswith("{"):
        pk = PRIMARY_KEY_MAP.get(func_name)
        if pk:
            return {pk: raw_args}
    return None


BUILTIN_TOOL_NAMES = frozenset(_META)


def apply_cwd_context(
    tools: list[dict[str, Any]], working_dir: str, workspace_dir: str
) -> list[dict[str, Any]]:
    """Append rendered working-dir/workspace notes to tools that declare them.

    Tools opt in via ``cwd_note`` / ``workspace_note`` metadata in their JSON
    (stripped from the wire schema by ``_load_tools``): authored sentences
    carrying ``{working_dir}`` / ``{workspace_dir}`` placeholders, appended
    to the tool's description with the placeholder substituted.  Substitution
    is plain ``str.replace``, NOT ``str.format`` — note prose may contain
    literal braces (``${VAR}``) that format() would choke on.  A note whose
    value is empty is skipped entirely, so callers pass ``""`` to drop a fact
    (unresolvable cwd, absent workspace) without conditional template syntax.

    Returns a NEW list.  Noted tools are deep-copied first: the fs tool dicts
    are SHARED between ``TOOLS`` / ``INTERACTIVE_TOOLS`` / ``TASK_AGENT_TOOLS``
    and aliased through ``merge_mcp_tools`` output, so an in-place append
    would corrupt the module constants for every session.  Tools without
    notes (MCP, coordinator) pass through by reference.  NOT idempotent —
    always call on a pristine base list, never on prior output.
    """
    if not (working_dir or workspace_dir):
        return list(tools)
    out: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") or {}
        meta = _META.get(fn.get("name", "")) or {}
        notes: list[str] = []
        cwd_note = meta.get("cwd_note", "")
        if cwd_note and working_dir:
            notes.append(cwd_note.replace("{working_dir}", working_dir))
        workspace_note = meta.get("workspace_note", "")
        if workspace_note and workspace_dir:
            notes.append(workspace_note.replace("{workspace_dir}", workspace_dir))
        if notes:
            tool = copy.deepcopy(tool)
            fn = tool["function"]
            fn["description"] = " ".join([fn.get("description", "").rstrip(), *notes]).strip()
        out.append(tool)
    return out


def drop_text_for_absent_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove description text that names a tool *tools* does not hold.

    A tool opts in with ``only_with_tool`` metadata in its JSON (stripped from the
    wire schema by ``_load_tools``): the text it maps a tool name to stays in the
    description while that tool is in the same list and is removed otherwise.  The
    text is written in the description itself, so a list that holds every named
    tool is sent the description as authored, and the removal is a plain
    ``str.replace`` of that exact text.

    Call it on the finished list, after every gate that can take a tool out (kind,
    persona, a task agent's persona).  Returns *tools* itself when nothing is
    removed.  Otherwise returns a new list in which each changed tool is a deep
    copy: the tool dicts are shared with the module constants and between
    sessions, so an edit in place would reach every session.
    """
    names = {(tool.get("function") or {}).get("name") for tool in tools}
    out: list[dict[str, Any]] | None = None
    for index, tool in enumerate(tools):
        fn = tool.get("function") or {}
        only_with = (_META.get(fn.get("name", "")) or {}).get("only_with_tool")
        if not only_with:
            continue
        description = fn.get("description", "")
        kept = description
        for needed, text in only_with.items():
            if needed not in names:
                kept = kept.replace(text, "")
        if kept == description:
            continue
        if out is None:
            out = list(tools)
        changed = copy.deepcopy(tool)
        changed["function"]["description"] = kept
        out[index] = changed
    return tools if out is None else out


def merge_mcp_tools(
    builtin: list[dict[str, Any]], mcp_tools: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge built-in tools with MCP tools.

    Built-in tools come first so the LLM sees them with natural priority.
    Returns a new list; neither input is mutated.
    """
    return builtin + mcp_tools
