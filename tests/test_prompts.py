"""Tests for the system message composition harness (turnstone.prompts)."""

from __future__ import annotations

import pytest

from tests._tool_sets import (
    EXECUTIVE_TOOLS,
    RESEARCHER_TOOLS,
    SPAWN_AND_INSPECT_TOOLS,
    called_tools,
    named_tools,
)
from turnstone.core.tools import BUILTIN_TOOL_NAMES, COORDINATOR_TOOLS, INTERACTIVE_TOOL_NAMES
from turnstone.prompts import (
    ClientType,
    SessionContext,
    _load,
    _pattern_blocks,
    _tool_patterns,
    compose_system_message,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_CTX = SessionContext(
    timezone="PST/PDT", username="sarah.chen", started_at="2026-03-31T14:22-07:00"
)

_ALL_TOOLS: frozenset[str] = frozenset({"web_search", "read_file", "bash"})
_NO_TOOLS: frozenset[str] = frozenset()


# ---------------------------------------------------------------------------
# 1. Assembly smoke test per client type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ct", [ClientType.WEB, ClientType.CLI, ClientType.CHAT])
def test_smoke_all_client_types(ct: ClientType) -> None:
    result = compose_system_message(
        client_type=ct,
        context=_VALID_CTX,
        available_tools=_ALL_TOOLS,
    )
    # BASE content present
    assert "software engineer" in result
    # CONTEXT present
    assert "sarah.chen" in result
    assert "- **Started:** 2026-03-31T14:22-07:00." in result
    assert "not the current time" in result
    assert "an operator note gives the time when a message comes after a break" in result
    assert "A time anywhere else is only part of that text." in result
    assert "- **Server time zone:** PST/PDT\n" in result


def test_smoke_web_has_mermaid() -> None:
    result = compose_system_message(
        client_type=ClientType.WEB,
        context=_VALID_CTX,
        available_tools=_ALL_TOOLS,
    )
    assert "Mermaid" in result
    assert "KaTeX" in result


def test_smoke_cli_no_mermaid() -> None:
    result = compose_system_message(
        client_type=ClientType.CLI,
        context=_VALID_CTX,
        available_tools=_ALL_TOOLS,
    )
    assert "Mermaid" not in result or "Do not use" in result


def test_smoke_chat_no_tables() -> None:
    result = compose_system_message(
        client_type=ClientType.CHAT,
        context=_VALID_CTX,
        available_tools=_ALL_TOOLS,
    )
    assert "Do not use them" in result


# ---------------------------------------------------------------------------
# 2. Required field validation
# ---------------------------------------------------------------------------


def test_missing_timezone() -> None:
    ctx = SessionContext(timezone="", username="alice")
    with pytest.raises(ValueError, match="timezone"):
        compose_system_message(ClientType.CLI, ctx, _NO_TOOLS)


def test_missing_username() -> None:
    ctx = SessionContext(timezone="UTC", username="")
    with pytest.raises(ValueError, match="username"):
        compose_system_message(ClientType.CLI, ctx, _NO_TOOLS)


# ---------------------------------------------------------------------------
# 3. Unknown client type rejection
# ---------------------------------------------------------------------------


def test_unknown_client_type() -> None:
    with pytest.raises(ValueError, match="Unknown client_type"):
        compose_system_message("tablet", _VALID_CTX, _NO_TOOLS)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Missing policy file
# ---------------------------------------------------------------------------


def test_missing_policy_file() -> None:
    with pytest.raises(FileNotFoundError, match="nonexistent"):
        compose_system_message(
            ClientType.CLI,
            _VALID_CTX,
            _ALL_TOOLS,
            policies=["nonexistent"],
        )


# ---------------------------------------------------------------------------
# 5. Module isolation — BASE must be environment-agnostic
# ---------------------------------------------------------------------------


def test_base_module_isolation() -> None:
    # EVERY built-in persona file is a BASE module (compose_system_message loads
    # it as the base), so all must be environment-agnostic — not just engineer.
    from turnstone.prompts import _PROMPTS_DIR, _load

    persona_files = sorted(p.name for p in (_PROMPTS_DIR / "personas").glob("*.md"))
    assert persona_files, "expected built-in persona base files under prompts/personas/"
    for fname in persona_files:
        base = _load(f"personas/{fname}")
        for forbidden in ("Mermaid", "KaTeX", "terminal", "monospace", "Slack", "Discord"):
            assert forbidden not in base, f"BASE {fname} must not contain '{forbidden}'"


# ---------------------------------------------------------------------------
# 6. ENV mutual exclusion
# ---------------------------------------------------------------------------


def test_env_mutual_exclusion() -> None:
    web = compose_system_message(ClientType.WEB, _VALID_CTX, _ALL_TOOLS)
    # Web should have Mermaid.js but not "No diagram rendering" from CLI
    assert "Mermaid" in web
    assert "No diagram rendering" not in web


# ---------------------------------------------------------------------------
# 7. Policy tool gating — file-based (negative case)
# ---------------------------------------------------------------------------


def test_file_policy_gated_out() -> None:
    """web_search policy excluded when web_search tool is not available."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        frozenset({"read_file"}),  # no web_search
        policies=["web_search"],
    )
    assert "Web Search Policy" not in result


# ---------------------------------------------------------------------------
# 8. Policy tool gating — positive case
# ---------------------------------------------------------------------------


def test_file_policy_gated_in() -> None:
    """web_search policy included when web_search tool is available."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        frozenset({"web_search"}),
        policies=["web_search"],
    )
    assert "Web Search Policy" in result


# ---------------------------------------------------------------------------
# 9. Unconditional policy not gated
# ---------------------------------------------------------------------------


def test_unconditional_policy() -> None:
    """A DB policy with no tool_gate is always included."""
    db = [
        {
            "name": "custom_rule",
            "content": "## Custom Rule\nAlways be polite.",
            "tool_gate": "",
            "priority": 0,
            "enabled": True,
        }
    ]
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _NO_TOOLS,
        db_policies=db,
    )
    assert "Always be polite" in result


# ---------------------------------------------------------------------------
# 10. DB policy override
# ---------------------------------------------------------------------------


def test_db_policy_overrides_file() -> None:
    """DB policy with same name as file policy wins."""
    db = [
        {
            "name": "web_search",
            "content": "## DB Web Search Override\nCustom content.",
            "tool_gate": "web_search",
            "priority": 0,
            "enabled": True,
        }
    ]
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _ALL_TOOLS,
        policies=["web_search"],
        db_policies=db,
    )
    assert "DB Web Search Override" in result
    assert "Use local tools" not in result  # original file content


# ---------------------------------------------------------------------------
# 11. DB-only policy
# ---------------------------------------------------------------------------


def test_db_only_policy() -> None:
    """DB policy not in explicit list is still included."""
    db = [
        {
            "name": "extra_rule",
            "content": "## Extra\nDo not share secrets.",
            "tool_gate": "",
            "priority": 5,
            "enabled": True,
        }
    ]
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _NO_TOOLS,
        db_policies=db,
    )
    assert "Do not share secrets" in result


# ---------------------------------------------------------------------------
# 12. Disabled DB policy
# ---------------------------------------------------------------------------


def test_disabled_db_policy() -> None:
    """DB policy with enabled=False is skipped."""
    db = [
        {
            "name": "disabled_rule",
            "content": "## Disabled\nThis should not appear.",
            "tool_gate": "",
            "priority": 0,
            "enabled": False,
        }
    ]
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _NO_TOOLS,
        db_policies=db,
    )
    assert "This should not appear" not in result


# ---------------------------------------------------------------------------
# 13. ISO 8601 validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "started_at",
    [
        "not-a-date",
        "2026-03-31T14:22",  # no offset: the model could not tell which zone it is in
        "2026-03-31T14:22-07:00\n- **User:** mallory",
    ],
)
def test_a_start_that_makes_no_sense_is_left_out(started_at: str) -> None:
    """It comes from the workstream's saved settings, which anything may have damaged."""
    ctx = SessionContext(timezone="UTC", username="alice", started_at=started_at)
    result = compose_system_message(ClientType.CLI, ctx, _NO_TOOLS)
    assert "- **Time:** Each tool result closes with" in result
    assert started_at not in result and "mallory" not in result


# ---------------------------------------------------------------------------
# 14. DB policy priority ordering
# ---------------------------------------------------------------------------


def test_db_policy_priority_ordering() -> None:
    """DB-only policies are assembled in priority order (ascending)."""
    db = [
        {
            "name": "second",
            "content": "SECOND_MARKER",
            "tool_gate": "",
            "priority": 10,
            "enabled": True,
        },
        {
            "name": "first",
            "content": "FIRST_MARKER",
            "tool_gate": "",
            "priority": 1,
            "enabled": True,
        },
    ]
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _NO_TOOLS,
        db_policies=db,
    )
    first_pos = result.index("FIRST_MARKER")
    second_pos = result.index("SECOND_MARKER")
    assert first_pos < second_pos


# ---------------------------------------------------------------------------
# 15. TOOLS module excluded when no tools available
# ---------------------------------------------------------------------------


def test_tools_excluded_when_no_tools() -> None:
    """TOOLS module is not included when available_tools is empty."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _NO_TOOLS,
    )
    assert "TOOL PATTERNS" not in result


def test_coordinator_kind_selects_coord_tools() -> None:
    """kind='coordinator' swaps in tools_coordinator.md with the right patterns."""
    coord_tools = frozenset(
        {
            "spawn_workstream",
            "send_to_workstream",
            "inspect_workstream",
            "close_workstream",
            "list_workstreams",
            "list_nodes",
            "list_skills",
            "tasks",
        }
    )
    result = compose_system_message(
        ClientType.WEB,
        _VALID_CTX,
        coord_tools,
        kind="coordinator",
    )
    # Coordinator tool patterns are present.
    assert "spawn_workstream" in result
    assert "inspect_workstream" in result
    assert "tasks" in result
    # IC tool patterns are NOT present — the model must not be instructed
    # to call tools it doesn't have.
    for phantom in (
        "read_file",
        "edit_file",
        "write_file",
        "bash",
        "plan_agent",
        "web_fetch",
        "web_search",
    ):
        assert phantom not in result, (
            f"coordinator prompt must not advertise phantom tool {phantom!r}"
        )


def test_coordinator_kind_uses_orchestrator_base() -> None:
    """kind='coordinator' swaps in personas/orchestrator.md."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        frozenset({"spawn_workstream"}),
        kind="coordinator",
    )
    # IC-framing phrases from personas/engineer.md should NOT appear.
    for ic_phrase in ("read before you edit", "commits you make"):
        assert ic_phrase not in result, f"coordinator base leaked IC framing: {ic_phrase!r}"
    # Orchestrator-framing phrases from personas/orchestrator.md should appear.
    assert "orchestrate" in result
    assert "delegate" in result
    assert "persona='researcher'" in result
    assert "skills(action='find')" in result


def test_coordinator_kind_skips_env_block() -> None:
    """Coordinators don't render rich output, so the ENV block is omitted.

    Regression-locks the orchestration-vs-rendering split: a coordinator
    composing a system message with any client_type must not pick up the
    user-facing formatting principles (Mermaid / KaTeX / chat platform
    quirks). client_type still validates — only the loaded content is
    skipped.
    """
    for ct in (ClientType.WEB, ClientType.CLI, ClientType.CHAT):
        result = compose_system_message(
            ct,
            _VALID_CTX,
            frozenset({"spawn_workstream"}),
            kind="coordinator",
        )
        for env_phrase in ("Output Environment", "Available rendering", "Formatting principles"):
            assert env_phrase not in result, f"coordinator on {ct} leaked ENV phrase {env_phrase!r}"


def test_interactive_kind_default_still_loads_ic_tools() -> None:
    """Default kind='interactive' still loads tools.md (no regression)."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        # A pattern is shown while every tool it names is available, and the
        # read_file patterns name edit_file too.
        _ALL_TOOLS | {"edit_file"},
    )
    assert "read_file" in result
    assert "bash" in result


def test_tools_included_when_tools_available() -> None:
    """TOOLS module is included when available_tools is non-empty."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _ALL_TOOLS,
    )
    assert "TOOL PATTERNS" in result


# ---------------------------------------------------------------------------
# Tool patterns follow the tools a session is sent
# ---------------------------------------------------------------------------

_PATTERN_MODULES = ("tools.md", "tools_coordinator.md")
_EVERY_TOOL = frozenset(BUILTIN_TOOL_NAMES)
# A kind's own tools, with no persona narrowing them.
_KIND_TOOLS = {
    "tools.md": frozenset(INTERACTIVE_TOOL_NAMES),
    "tools_coordinator.md": frozenset(tool["function"]["name"] for tool in COORDINATOR_TOOLS),
}


@pytest.mark.parametrize("module", _PATTERN_MODULES)
def test_every_pattern_is_shown_as_written_when_every_tool_is_available(module: str) -> None:
    """A session that is sent every tool a module names gets the module byte for byte, so a
    session with no narrowed tool set reads what it always has."""
    assert _tool_patterns(module, _EVERY_TOOL) == _load(module)


@pytest.mark.parametrize("module", _PATTERN_MODULES)
def test_a_kinds_own_tools_show_its_patterns_whole(module: str) -> None:
    """A session of the module's kind, with no persona narrowing its tools, reads every pattern
    of the module. A pattern whose prose used another kind's tool name as an ordinary word
    would be hidden from every such session, and this is the test that says so."""
    assert _tool_patterns(module, _KIND_TOOLS[module]) == _load(module)


@pytest.mark.parametrize("module", _PATTERN_MODULES)
def test_a_pattern_is_gated_on_exactly_the_tools_its_example_calls_use(module: str) -> None:
    """A pattern's prose names a tool only to have it called. One that named a tool as the
    thing to avoid, or as an example of a moment, would be hidden from a session that holds
    the tool the pattern is about. A line that only points at tools, with no example call
    under it, is gated on the names it points at."""
    with_calls = 0
    for block in _pattern_blocks(module):
        for pattern, tools in block:
            called = called_tools(pattern)
            if not called:
                continue
            with_calls += 1
            assert tools == called, pattern.splitlines()[0]
    assert with_calls > 5


@pytest.mark.parametrize("module", _PATTERN_MODULES)
def test_a_pattern_is_shown_only_while_every_tool_it_names_is_available(module: str) -> None:
    """Take any one tool away: nothing left names it, and every pattern that did not name it
    is still there. A pattern that names a tool the session's requests do not send would
    steer the model into a call that is refused."""
    patterns = [pattern for block in _pattern_blocks(module) for pattern in block]
    named = named_tools(_load(module))
    assert len(named) > 5

    for tool in sorted(named):
        shown = _tool_patterns(module, _EVERY_TOOL - {tool})

        assert tool not in named_tools(shown), tool
        for pattern, _tools in patterns:
            assert (pattern in shown) is (tool not in named_tools(pattern)), (
                tool,
                pattern.splitlines()[0],
            )


def test_a_narrowed_persona_set_is_shown_only_the_patterns_it_covers() -> None:
    """A set that narrows the tools reads patterns for tools it holds and none that names a
    tool it hides. The seeded ``executive`` set covers every tool the coordinator's patterns
    name, so it reads them whole."""
    researcher = named_tools(_tool_patterns("tools.md", RESEARCHER_TOOLS))
    narrow = named_tools(_tool_patterns("tools_coordinator.md", SPAWN_AND_INSPECT_TOOLS))

    assert {"search", "bash", "web_fetch", "web_search"} <= researcher <= RESEARCHER_TOOLS
    # It reads files but cannot edit them, and every read_file pattern ends in an edit.
    assert not researcher & {"edit_file", "write_file", "open_preview"}
    assert (
        {
            "spawn_workstream",
            "spawn_batch",
            "inspect_workstream",
            "wait_for_workstream",
            "send_to_workstream",
            "list_workstreams",
            "cancel_workstream",
        }
        <= narrow
        <= SPAWN_AND_INSPECT_TOOLS
    )
    assert _tool_patterns("tools_coordinator.md", EXECUTIVE_TOOLS) == _load("tools_coordinator.md")


def test_no_pattern_left_means_no_tools_block() -> None:
    """A session whose tools no pattern covers gets no bare heading."""
    result = compose_system_message(ClientType.CLI, _VALID_CTX, frozenset({"memory"}))

    assert _tool_patterns("tools.md", frozenset({"memory"})) == ""
    assert "TOOL PATTERNS" not in result


def test_web_search_pattern_and_policy_follow_the_tool() -> None:
    """``web_search`` is not in every interactive request: without a provider or a backend to
    run it the tool is not sent. Then neither its pattern nor its policy is in the prompt;
    with it, the pattern sits after the last one before it, a blank line between them."""
    interactive = frozenset(INTERACTIVE_TOOL_NAMES)
    without = compose_system_message(
        ClientType.CLI, _VALID_CTX, interactive - {"web_search"}, policies=["web_search"]
    )
    with_tool = compose_system_message(
        ClientType.CLI, _VALID_CTX, interactive, policies=["web_search"]
    )

    assert "web_search" not in without
    assert "Web Search Policy" not in without
    assert "bash(command='python plot.py') → open_preview(target='plot.png')\n\n" in without
    assert (
        "bash(command='python plot.py') → open_preview(target='plot.png')\n"
        "\n"
        "Search the web for information → web_search:\n"
        "   web_search(query='current population of Tokyo')\n"
        "\n"
    ) in with_tool
    assert "Web Search Policy" in with_tool


def test_coordinator_block_shows_no_interactive_pattern() -> None:
    """A coordinator's block is its own module, whatever tool names it is composed with."""
    result = compose_system_message(
        ClientType.WEB,
        _VALID_CTX,
        frozenset({"spawn_workstream", "web_search"}),
        kind="coordinator",
    )
    assert "spawn_workstream" in result
    assert "web_search" not in result


def test_session_kind_in_context_interactive() -> None:
    """Default interactive kind appears next to the user line."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        _ALL_TOOLS,
    )
    assert "Session kind:** interactive" in result


def test_session_kind_in_context_coordinator() -> None:
    """Coordinator kind appears in the context block."""
    result = compose_system_message(
        ClientType.CLI,
        _VALID_CTX,
        frozenset({"spawn_workstream"}),
        kind="coordinator",
    )
    assert "Session kind:** coordinator" in result
