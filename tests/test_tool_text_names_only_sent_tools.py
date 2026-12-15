"""Tool text that names another tool, and the sessions that are not sent that tool.

Dispatch refuses a call that names a tool its request did not send, so text that points a
session at such a tool steers the model into a refused call. What keeps that from happening:

- ``only_with_tool``: text in a tool's description that is said only beside another tool.
  Covered here: the pure helper (``drop_text_for_absent_tools``), the invariants its
  metadata relies on, and the two places a request's tool list is finished, the session's own
  request and an agent's.
- Every mention of another tool in a tool definition is accounted for: it is marked
  ``only_with_tool``, or it names a tool that is never sent apart from this one, or it is on
  the reviewed list below with its reason. A new mention fails until its author decides.
- No tool definition names a tool that its session kind is never sent.
- The task agent's fixed text names no tool at all: what an agent holds depends on its
  persona.

What this does not cover: a tool whose name is also a plain word (search, memory, tasks) is
read as the tool only where it is written as one, and the coordinator tools still name each
other whatever a persona leaves a coordinator holding.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from tests._session_helpers import arm_session, make_registered_session, make_session
from turnstone.core.personas import PersonaSnapshot, with_companion_tools
from turnstone.core.providers import StreamChunk
from turnstone.core.session import ChatSession
from turnstone.core.tools import (
    _META,
    BUILTIN_TOOL_NAMES,
    COORDINATOR_TOOLS,
    INTERACTIVE_TOOLS,
    TASK_AGENT_TOOLS,
    TOOLS,
    apply_cwd_context,
    drop_text_for_absent_tools,
)
from turnstone.core.trajectory import Turn

_BASH_FILE_SENTENCE = " For file creation use write_file instead."
_EDIT_FILE_SENTENCE = " Prefer this over write_file for partial modifications."
_LISTS = {
    "union": TOOLS,
    "interactive": INTERACTIVE_TOOLS,
    "coordinator": COORDINATOR_TOOLS,
    "task agent": TASK_AGENT_TOOLS,
}


def _names(tools: list[dict[str, Any]]) -> set[str]:
    return {tool["function"]["name"] for tool in tools}


def _desc(tools: list[dict[str, Any]], name: str) -> str:
    for tool in tools:
        if tool["function"]["name"] == name:
            return str(tool["function"]["description"])
    raise AssertionError(f"tool {name!r} not in list")


def _without(tools: list[dict[str, Any]], *names: str) -> list[dict[str, Any]]:
    return [tool for tool in tools if tool["function"]["name"] not in names]


def _persona(*tools: str) -> PersonaSnapshot:
    return PersonaSnapshot(name="narrow", prompt="", tools=frozenset(tools), mcp=False, memory=True)


# ---------------------------------------------------------------------------
# The metadata
# ---------------------------------------------------------------------------


class TestTheMetadata:
    def test_the_two_marked_sentences(self) -> None:
        assert _META["bash"]["only_with_tool"] == {"write_file": _BASH_FILE_SENTENCE}
        assert _META["edit_file"]["only_with_tool"] == {"write_file": _EDIT_FILE_SENTENCE}

    def test_every_marked_text_is_in_its_description_once_and_names_its_tool(self) -> None:
        """The removal is a plain replace of the marked text, so an edit to a description that
        changes the text without its mark would leave the text in place for every session.
        """
        marked = {
            name: meta["only_with_tool"]
            for name, meta in _META.items()
            if meta.get("only_with_tool")
        }
        assert marked, "no tool marks any text: the canonical example is gone"
        for name, only_with in marked.items():
            for needed, text in only_with.items():
                assert needed in BUILTIN_TOOL_NAMES and needed != name
                assert needed in text
                for label, tools in _LISTS.items():
                    if name in _names(tools):
                        assert _desc(tools, name).count(text) == 1, (name, label)


# ---------------------------------------------------------------------------
# drop_text_for_absent_tools (pure)
# ---------------------------------------------------------------------------


class TestDropTextForAbsentTools:
    def test_a_list_that_holds_the_named_tool_is_returned_as_it_is(self) -> None:
        assert drop_text_for_absent_tools(INTERACTIVE_TOOLS) is INTERACTIVE_TOOLS

    def test_a_list_without_a_marked_tool_is_returned_as_it_is(self) -> None:
        tools = _without(INTERACTIVE_TOOLS, "bash", "edit_file", "write_file")
        assert drop_text_for_absent_tools(tools) is tools

    def test_a_list_without_the_named_tool_loses_the_text_and_nothing_else(self) -> None:
        tools = _without(INTERACTIVE_TOOLS, "write_file")
        before = {name: _desc(tools, name) for name in ("bash", "edit_file")}

        out = drop_text_for_absent_tools(tools)

        assert _desc(out, "bash") == before["bash"].replace(_BASH_FILE_SENTENCE, "")
        assert _desc(out, "edit_file") == before["edit_file"].replace(_EDIT_FILE_SENTENCE, "")
        assert "write_file" not in _desc(out, "bash") + _desc(out, "edit_file")
        # Every other tool is the very same object, in the same place.
        assert [tool["function"]["name"] for tool in out] == [
            tool["function"]["name"] for tool in tools
        ]
        assert all(
            new is old
            for new, old in zip(out, tools, strict=True)
            if old["function"]["name"] not in before
        )

    def test_the_shared_tool_is_not_edited(self) -> None:
        """The tool dicts are the module constants, shared by every session."""
        tools = _without(INTERACTIVE_TOOLS, "write_file")

        out = drop_text_for_absent_tools(tools)

        assert out is not tools
        assert _BASH_FILE_SENTENCE in _desc(tools, "bash")
        assert _BASH_FILE_SENTENCE in _desc(INTERACTIVE_TOOLS, "bash")

    def test_the_working_directory_note_stays(self) -> None:
        noted = apply_cwd_context(_without(INTERACTIVE_TOOLS, "write_file"), "/data", "")

        out = drop_text_for_absent_tools(noted)

        description = _desc(out, "bash")
        assert "write_file" not in description
        assert "Commands run in /data" in description


# ---------------------------------------------------------------------------
# A session's own request
# ---------------------------------------------------------------------------


class TestASessionsRequest:
    def test_a_session_that_holds_write_file_is_sent_both_sentences(self) -> None:
        tools = make_session()._get_active_tools()

        assert tools is not None and "write_file" in _names(tools)
        assert _BASH_FILE_SENTENCE in _desc(tools, "bash")
        assert _EDIT_FILE_SENTENCE in _desc(tools, "edit_file")

    @pytest.mark.parametrize(
        "held",
        [("read_file", "search", "bash"), ("read_file", "edit_file")],
        ids=["bash", "edit_file"],
    )
    def test_a_persona_without_write_file_is_not_pointed_at_it(self, held: tuple[str, ...]) -> None:
        session = make_session(persona_snapshot=_persona(*held))

        tools = session._get_active_tools()

        assert tools is not None and "write_file" not in _names(tools)
        assert set(held) <= _names(tools)
        for tool in tools:
            assert "write_file" not in json.dumps(tool), tool["function"]["name"]


# ---------------------------------------------------------------------------
# An agent's request
# ---------------------------------------------------------------------------


def _answer(text: str = "done") -> list[StreamChunk]:
    return [StreamChunk(content_delta=text, finish_reason="stop")]


def _sent_tools(provider: Any) -> list[dict[str, Any]]:
    """The tools the first request the provider saw was handed."""
    return list(provider.create_streaming.call_args_list[0].kwargs["tools"] or [])


def _agent_tools(session: ChatSession, item: dict[str, Any]) -> list[dict[str, Any]]:
    """The tools the first request of a task agent started with *item* was handed."""
    provider = arm_session(session, _answer())
    session._exec_task({"call_id": "task-1", "prompt": "look it up", **item})
    return _sent_tools(provider)


class TestAnAgentsRequest:
    def test_an_agent_that_holds_write_file_is_sent_the_sentence(self, tmp_db) -> None:
        tools = _agent_tools(make_registered_session(), {})

        assert "write_file" in _names(tools)
        assert _BASH_FILE_SENTENCE in _desc(tools, "bash")

    def test_an_agent_of_a_persona_without_write_file_is_not_pointed_at_it(self, tmp_db) -> None:
        session = make_registered_session(persona_snapshot=_persona("read_file", "bash"))

        tools = _agent_tools(session, {})

        assert "bash" in _names(tools) and "write_file" not in _names(tools)
        assert "write_file" not in _desc(tools, "bash")

    def test_an_agent_given_a_narrower_persona_is_not_pointed_at_it(self, tmp_db) -> None:
        """The session holds every tool; the agent was started under a persona that does not.
        The set is built the way a persona's is, with the tools that come with ``bash``."""
        persona_tools = with_companion_tools(frozenset({"read_file", "bash"}))

        tools = _agent_tools(make_registered_session(), {"persona_tools": persona_tools})

        assert "bash" in _names(tools) and "write_file" not in _names(tools)
        assert "write_file" not in _desc(tools, "bash")

    def test_any_list_an_agent_is_run_with_is_held_to_it(self, tmp_db) -> None:
        """The text is removed in the agent loop itself, after its last gate, so a caller that
        hands the loop its own list is covered without doing anything."""
        session = make_registered_session()
        provider = arm_session(session, _answer())
        own_list = [
            tool for tool in TASK_AGENT_TOOLS if tool["function"]["name"] in ("bash", "read_file")
        ]

        session._run_agent(
            [Turn.system("task identity"), Turn.user("look it up")],
            label="task",
            tools=own_list,
            auto_tools={"read_file"},
            parent_call_id="task-parent",
            principal_id="user-a",
        )

        assert _names(_sent_tools(provider)) == {"bash", "read_file"}
        assert "write_file" not in _desc(_sent_tools(provider), "bash")
        assert _BASH_FILE_SENTENCE in _desc(own_list, "bash")


# ---------------------------------------------------------------------------
# Reading a tool's name out of text
# ---------------------------------------------------------------------------

# Tool names that are no ordinary word, so a bare use of one means the tool. The others
# (search, memory, tasks, skills, notify, watch, recall) are read as the tool only where they
# are written as one: as a call or in backticks.
_NEVER_A_PLAIN_WORD = {name for name in BUILTIN_TOOL_NAMES if "_" in name} | {"bash"}
_AS_A_TOOL = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        rf"`{re.escape(name)}`|{re.escape(name)}(?=\()"
        + (rf"|{re.escape(name)}(?!\w)" if name in _NEVER_A_PLAIN_WORD else "")
        for name in sorted(BUILTIN_TOOL_NAMES, key=len, reverse=True)
    )
    + r")"
)


def _texts(schema: Any) -> list[str]:
    """Every description string in a tool definition, nested parameters included.

    A parameter may itself be named ``description``; its schema is a dict under that key and
    is walked like any other, so only a string under ``description`` is taken as text.
    """
    if isinstance(schema, dict):
        own = [schema["description"]] if isinstance(schema.get("description"), str) else []
        return own + [text for value in schema.values() for text in _texts(value)]
    if isinstance(schema, list):
        return [text for value in schema for text in _texts(value)]
    return []


def _tools_named(text: str) -> set[str]:
    return {match.strip("`") for match in _AS_A_TOOL.findall(text)}


class TestReadingAToolsNameOutOfText:
    def test_a_tool_written_as_one_is_found(self) -> None:
        text = "use `spawn_workstream(skill=...)` or task_agent, then bash, or `memory`"
        assert _tools_named(text) == {"spawn_workstream", "task_agent", "bash", "memory"}

    def test_a_plain_word_is_left_alone(self) -> None:
        assert _tools_named("use search, not memory; these are tool-use tasks") == set()

    def test_a_parameter_named_description_is_read(self) -> None:
        schema = {
            "description": "top",
            "parameters": {
                "properties": {
                    "description": {"type": "string", "description": "see task_agent"},
                    "other": {"description": "plain"},
                }
            },
        }
        assert _texts(schema) == ["top", "see task_agent", "plain"]


# ---------------------------------------------------------------------------
# No definition names a tool its kind is never sent
# ---------------------------------------------------------------------------


class TestNoDefinitionNamesAToolItsKindIsNotSent:
    @pytest.mark.parametrize("kind", ["interactive", "coordinator", "task agent"])
    def test_a_kinds_definitions_name_only_tools_of_that_kind(self, kind: str) -> None:
        """A session of one kind is never sent the other kind's tools, so text that points at
        one steers the model into a call that dispatch refuses.  A tool both kinds are sent
        keeps such text out, or carries a variant for each kind.
        """
        tools = _LISTS[kind]
        held = _names(tools)
        strays = {
            (tool["function"]["name"], named)
            for tool in tools
            for text in _texts(tool["function"])
            for named in _tools_named(text)
            if named not in held
        }
        assert not strays


# ---------------------------------------------------------------------------
# Every mention of another tool is accounted for
# ---------------------------------------------------------------------------

# Mentions that stay whatever a list holds, each for the reason beside it. Anything else must
# be marked ``only_with_tool``.
_ALWAYS_SAID: dict[str, set[str]] = {
    # A tool and the tools that come with it are never sent apart (``with_companion_tools``).
    "bash": {"bash_output", "kill_shell"},
    "bash_output": {"bash"},
    "kill_shell": {"bash", "bash_output"},
    # What the tool needs: a file must be read before it is edited, and the guard's own
    # error names read_file.
    "edit_file": {"read_file"},
    # Names the tool to stay away from, never one to call.
    "write_file": {"bash"},
    # Left as it is in this release; its text is revisited with the attachment handle.
    "open_preview": {"bash", "read_file", "web_fetch"},
    # The coordinator tools describe one workflow and name each other throughout. A persona
    # that narrows a coordinator's set can leave one named and not sent: known, and waiting on
    # a measured rewrite of the coordinator block.
    "cancel_workstream": {"close_workstream", "send_to_workstream"},
    "close_workstream": {"delete_workstream", "inspect_workstream"},
    "delete_workstream": {"close_workstream"},
    "inspect_workstream": {
        "list_workstreams",
        "send_to_workstream",
        "spawn_batch",
        "spawn_workstream",
    },
    "list_nodes": {"spawn_batch", "spawn_workstream"},
    "list_workstreams": {"inspect_workstream"},
    "send_to_workstream": {"list_workstreams", "spawn_batch"},
    "spawn_batch": {
        "inspect_workstream",
        "list_nodes",
        "send_to_workstream",
        "spawn_workstream",
        "wait_for_workstream",
    },
    "spawn_workstream": {
        "close_workstream",
        "inspect_workstream",
        "list_nodes",
        "send_to_workstream",
        "wait_for_workstream",
    },
    "tasks": {"list_workstreams"},
    "wait_for_workstream": {
        "inspect_workstream",
        "list_workstreams",
        "send_to_workstream",
        "spawn_batch",
        "spawn_workstream",
    },
}


def _mentions_left_unmarked() -> dict[str, set[str]]:
    """For each tool, the other tools its text still names once its marked text is removed."""
    left: dict[str, set[str]] = {}
    for tools in _LISTS.values():
        for tool in tools:
            function = json.loads(json.dumps(tool["function"]))
            name = function["name"]
            for text in (_META.get(name) or {}).get("only_with_tool", {}).values():
                function["description"] = function["description"].replace(text, "")
            named = {n for text in _texts(function) for n in _tools_named(text)} - {name}
            if named:
                left.setdefault(name, set()).update(named)
    return left


class TestEveryMentionOfAnotherToolIsAccountedFor:
    def test_no_mention_is_left_that_is_neither_marked_nor_listed(self) -> None:
        """A description that newly names another tool fails here. Mark the text
        ``only_with_tool`` so a list without that tool is sent the description without it; or,
        where the mention must stay whatever the list holds, add it to ``_ALWAYS_SAID`` with
        its reason.
        """
        unaccounted = {
            name: sorted(named - _ALWAYS_SAID.get(name, set()))
            for name, named in _mentions_left_unmarked().items()
            if named - _ALWAYS_SAID.get(name, set())
        }
        assert not unaccounted

    def test_the_list_holds_nothing_the_text_no_longer_says(self) -> None:
        """An entry outlives its sentence otherwise, and reads as a decision still in force."""
        left = _mentions_left_unmarked()
        stale = {
            name: sorted(named - left.get(name, set()))
            for name, named in _ALWAYS_SAID.items()
            if named - left.get(name, set())
        }
        assert not stale


# ---------------------------------------------------------------------------
# The task agent's fixed text
# ---------------------------------------------------------------------------

_ANY_TOOL_NAME = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(name) for name in BUILTIN_TOOL_NAMES) + r")(?!\w)"
)


class TestTheTaskAgentsFixedText:
    @pytest.mark.parametrize("text", ["_TASK_DEFAULT_IDENTITY", "_TASK_OPERATING_GUIDANCE"])
    def test_it_names_no_tool(self, text: str) -> None:
        """Every agent reads this text, whatever its persona lets it hold."""
        assert _ANY_TOOL_NAME.findall(getattr(ChatSession, text)) == []
