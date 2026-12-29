"""A tool call must name a tool that was in the request the model was answering.

The plant call records the tool list it sends as the result's offer (``ModelTurnResult.offer``);
every loop hands that offer to dispatch, and ``_prepare_tool`` refuses a call that names a tool
outside it before anything is parsed, approved or run. Dispatch holds no opinion of its own:
handed no offer, it raises. These tests drive the real request site and the real batch
executor: a session of each kind, a persona's exact set, a task agent, a retry that rebuilds
the list, and every legitimate way a tool reaches a request. The structural tests walk every
builtin and every use of dispatch's internals, so a tool or a caller added later is covered
without anyone listing it here.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import turnstone
from tests._session_helpers import (
    NullUI,
    arm_session,
    log_has_field,
    make_registered_session,
    make_session,
    prepare_call,
    replace_session_lane,
    resume_notes,
    session_offer,
    tool_offer,
    untimed_result,
)
from turnstone.core.log import ctx_node_id, ctx_request_id, ctx_user_id, ctx_ws_id
from turnstone.core.model_turn import ModelLane, ModelTurnResult, ToolOffer, model_turn
from turnstone.core.output_guard import ControllerText
from turnstone.core.personas import PersonaSnapshot
from turnstone.core.providers import ModelCapabilities, StreamChunk, ToolCallDelta
from turnstone.core.session import ChatSession
from turnstone.core.tools import BUILTIN_TOOL_NAMES, TASK_AGENT_TOOLS
from turnstone.core.trajectory import Role, Turn, turn_from_dict
from turnstone.core.workstream import WorkstreamKind
from turnstone.prompts import build_operator_instruction_declaration

# What a model reads when it calls a tool its request did not offer: the words for a name no
# tool has, whatever the tool is. The names of the tools it was offered follow.
NOT_AVAILABLE = (
    "is not available now. It may have been removed since it was offered, or its name may be "
    "misspelled."
)
EXACT_NAME = "To call one, use its name exactly as listed."
SEARCH_HINT = "More tools may be found with tool search."
# What it reads instead when the request's own tool search can load the tool.
NOT_LOADED = (
    "is not loaded yet. Load it with tool_search first: search for it, then call it once the "
    "search has returned it."
)


def _load_first_notice(name: str) -> str:
    """What the operator is shown when a model is told to load a tool first."""
    return (
        f"Model called a tool before loading it: {name!r}. "
        "It was told to load it with tool_search first."
    )


def _tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _call(name: str, args: dict[str, Any] | str | None = None, call_id: str = "") -> dict[str, Any]:
    arguments = args if isinstance(args, str) else json.dumps(args or {})
    return {
        "id": call_id or f"call-{name}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _reply(*calls: dict[str, Any]) -> list[StreamChunk]:
    """One provider reply that makes *calls*."""
    return [
        StreamChunk(
            tool_call_deltas=[
                ToolCallDelta(
                    index=index,
                    id=call["id"],
                    name=call["function"]["name"],
                    arguments_delta=call["function"]["arguments"],
                )
                for index, call in enumerate(calls)
            ],
            finish_reason="tool_calls",
        )
    ]


def _answer(text: str = "done") -> list[StreamChunk]:
    return [StreamChunk(content_delta=text, finish_reason="stop")]


def _mcp(*names: str) -> MagicMock:
    """An MCP client whose catalog, for every user, is the tools *names*."""
    mcp = MagicMock()
    mcp.get_tools.return_value = [_tool(name) for name in names]
    mcp.is_mcp_tool.side_effect = lambda name, user_id=None: name in names
    mcp.resource_count_for_user.return_value = 0
    mcp.prompt_count_for_user.return_value = 0
    return mcp


class _GateUI(NullUI):
    """The real approval gate and event stream; a state change goes nowhere."""

    def on_state_change(self, state: str) -> None:
        pass


def _session(
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE, *, approve: bool = True, **kwargs: Any
) -> ChatSession:
    """A registered session of *kind* on the real approval gate.

    With *approve* the gate approves by itself. Without it nobody answers: a call that reaches
    the gate raises its card and is denied a moment later, so a test of what must never be
    asked fails on the card instead of waiting for a person.
    """
    ui = kwargs.pop("ui", None) or _GateUI()
    ui.auto_approve = approve
    if kind is WorkstreamKind.COORDINATOR:
        kwargs.setdefault("coord_client", MagicMock())
        kwargs.setdefault("user_id", "offer-user")
    session = make_registered_session(ui=ui, kind=kind, **kwargs)
    session._RETRY_BASE_DELAY = 0
    session._approval_wait_seconds = lambda: 0.2  # type: ignore[method-assign]
    return session


def _sent(provider: MagicMock, request: int = -1) -> set[str]:
    """The names of the tools the provider was handed on *request*."""
    tools = provider.create_streaming.call_args_list[request].kwargs["tools"] or []
    return {tool["function"]["name"] for tool in tools}


def _builtins(session: ChatSession, *, offered: bool) -> list[str]:
    """The builtins a request from *session* would send now, or the ones it would not.

    Read from the session's own request, never from a list of what its kind may hold: these
    tests are about the rule, and stay true whatever tools a kind is given later.
    """
    table = set(session._tool_preparers())
    sends = session_offer(session).names
    names = sorted(table & sends if offered else table - sends)
    assert names, f"a request from this session sends {'no' if offered else 'every'} builtin"
    return names


def _results(session: ChatSession) -> dict[str, str]:
    """Each tool result the session holds, by call id."""
    return {turn.tool_call_id: turn.text for turn in session.messages if turn.role is Role.TOOL}


def _events(ui: Any) -> list[dict[str, Any]]:
    """Record every event the UI emits from here on."""
    events: list[dict[str, Any]] = []
    emit = ui._enqueue

    def record(data: dict[str, Any]) -> int:
        events.append(data)
        return int(emit(data))

    ui._enqueue = record
    return events


@pytest.fixture
def clean_log_context():
    """No logging context for the test that asks for it.

    A logging context variable replaces the field of the same name on every record, the
    ``ws_id`` a call passed among them. On the main thread the variables are the process's,
    so one that a test elsewhere left set would stand in the records this test reads.
    """
    variables = (ctx_node_id, ctx_ws_id, ctx_user_id, ctx_request_id)
    tokens = [variable.set("") for variable in variables]
    yield
    for variable, token in zip(variables, tokens, strict=True):
        variable.reset(token)


# ---------------------------------------------------------------------------
# The record: what a request sent is what its result offers
# ---------------------------------------------------------------------------


class TestTheOfferIsWhatTheRequestSent:
    def test_an_offer_is_the_names_in_the_tool_list(self) -> None:
        offer = ToolOffer.of([_tool("bash"), _tool("mcp__docs__read")], {"mcp__docs__read"})

        assert offer.names == {"bash", "mcp__docs__read"}
        assert offer.deferred == {"mcp__docs__read"}
        assert offer.shown == {"bash"}
        assert "bash" in offer and "mcp__docs__read" in offer
        assert "read_file" not in offer

    def test_a_deferred_name_outside_the_list_offers_nothing(self) -> None:
        # Deferred names only mark tools in the list; they never add one to the offer.
        offer = ToolOffer.of([_tool("bash")], {"mcp__docs__read"})

        assert offer.names == {"bash"}
        assert offer.deferred == frozenset()

    @pytest.mark.parametrize(
        "tools",
        [None, [], [{"type": "function"}, {"function": {}}, {"function": {"name": ""}}]],
        ids=["no-list", "empty-list", "nameless-entries"],
    )
    def test_no_named_tool_is_an_offer_of_nothing(self, tools: Any) -> None:
        assert ToolOffer.of(tools) == ToolOffer()
        assert "bash" not in ToolOffer.of(tools)

    @pytest.mark.parametrize(
        ("tools", "deferred", "expected"),
        [
            ([_tool("bash"), _tool("lookup")], None, ToolOffer(frozenset({"bash", "lookup"}))),
            (
                [_tool("bash"), _tool("lookup")],
                frozenset({"lookup"}),
                ToolOffer(frozenset({"bash", "lookup"}), frozenset({"lookup"})),
            ),
            (None, None, ToolOffer()),
        ],
        ids=["shown", "deferred", "no-tools"],
    )
    def test_the_plant_call_records_the_list_it_sent(
        self, tools: Any, deferred: Any, expected: ToolOffer
    ) -> None:
        """``model_turn`` stamps the offer from the same arguments it hands the provider, so
        no caller records it and none can record a different list."""
        provider = MagicMock()
        provider.provider_name = "openai-compatible"
        provider.get_capabilities.return_value = ModelCapabilities()
        sent: dict[str, Any] = {}

        def create(**kwargs: Any) -> list[StreamChunk]:
            sent.update(tools=kwargs["tools"], deferred_names=kwargs["deferred_names"])
            return _reply(_call("lookup"))

        provider.create_streaming.side_effect = create
        lane = ModelLane(provider=provider, client=object(), model="m")

        result = model_turn(lane, [Turn.user("go")], tools=tools, deferred_names=deferred)

        assert result.offer == expected
        assert result.offer == ToolOffer.of(sent["tools"], sent["deferred_names"])

    def test_a_result_cannot_be_built_without_its_offer(self) -> None:
        with pytest.raises(TypeError, match="offer"):
            ModelTurnResult(  # type: ignore[call-arg]
                turn=Turn.assistant("done"), finish_reason="stop", usage=None, tool_calls=[]
            )


# ---------------------------------------------------------------------------
# Every builtin, through the real batch executor
# ---------------------------------------------------------------------------


def _spy_preparer(
    name: str, reached: list[str], ran: list[str], *, needs_approval: bool = True
) -> Any:
    """A preparer for *name* that records being reached, and being run, and does nothing else."""

    def prepare(call_id: str, _args: dict[str, Any]) -> dict[str, Any]:
        reached.append(name)

        def execute(item: dict[str, Any]) -> tuple[str, str]:
            ran.append(name)
            return item["call_id"], f"{name} ran"

        return {
            "call_id": call_id,
            "func_name": name,
            "needs_approval": needs_approval,
            "execute": execute,
        }

    return prepare


def _spied_table(session: ChatSession, reached: list[str], ran: list[str]) -> dict[str, Any]:
    """The session's dispatch table, each preparer replaced by one that records being reached."""
    return {name: _spy_preparer(name, reached, ran) for name in session._tool_preparers()}


class TestEveryBuiltin:
    """No entry of the dispatch table is reachable for a request that did not offer it.

    The names come from the table itself and from the tool definitions, so a tool added to
    either is tested here without being named."""

    def test_the_dispatch_table_holds_exactly_the_defined_tools(self, tmp_db) -> None:
        table = _session()._tool_preparers()

        # The synthetic search tool has a preparer and no definition file.
        assert set(table) == BUILTIN_TOOL_NAMES | {"tool_search"}

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_a_builtin_outside_the_offer_never_reaches_its_preparer(
        self, tmp_db, kind: WorkstreamKind
    ) -> None:
        session = _session(kind)
        gate = MagicMock(return_value=(True, None))
        session.ui.approve_tools = gate
        reached: list[str] = []
        ran: list[str] = []
        table = _spied_table(session, reached, ran)

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            for name in sorted(table):
                # The request offered every builtin but this one.
                everything_else = tool_offer(*(set(table) - {name}))
                results, _feedback = session._execute_tools(
                    [_call(name, {"command": "x", "path": "/x"})], offer=everything_else
                )

                [(call_id, output)] = results
                assert call_id == f"call-{name}"
                assert isinstance(output, ControllerText), name
                assert f"Tool '{name}' {NOT_AVAILABLE}" in output, name
                [item] = gate.call_args.args[0]
                assert item["needs_approval"] is False and item["error"] == output, name
                assert "execute" not in item, name

        assert reached == []
        assert ran == []

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_a_builtin_inside_the_offer_reaches_its_preparer(
        self, tmp_db, kind: WorkstreamKind
    ) -> None:
        """The control for the test above: the same walk, each tool offered alone, reaches
        every preparer and runs it, whatever the session's kind holds."""
        session = _session(kind)
        reached: list[str] = []
        ran: list[str] = []
        table = _spied_table(session, reached, ran)

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_evaluate_intent", return_value=None),
            patch.object(session.ui, "approve_tools", return_value=(True, None)),
        ):
            for name in sorted(table):
                results, _feedback = session._execute_tools([_call(name)], offer=tool_offer(name))
                assert results == [(f"call-{name}", f"{name} ran")]

        assert reached == sorted(table)
        assert ran == sorted(table)

    def test_an_mcp_tool_outside_the_offer_never_reaches_the_mcp_preparer(self, tmp_db) -> None:
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"))

        with (
            patch.object(session, "_prepare_mcp_tool") as prepare_mcp,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            results, _feedback = session._execute_tools(
                [_call("mcp__docs__write")], offer=tool_offer("bash", "mcp__docs__read")
            )

        prepare_mcp.assert_not_called()
        assert f"Tool 'mcp__docs__write' {NOT_AVAILABLE}" in results[0][1]


# ---------------------------------------------------------------------------
# The main loop, from the request it really sends
# ---------------------------------------------------------------------------


class TestMainLoop:
    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_a_session_runs_none_of_the_builtins_its_request_did_not_offer(
        self, tmp_db, tmp_path, kind: WorkstreamKind
    ) -> None:
        """One reply calls every builtin the session's request does not send, whichever those
        are for its kind, beside one tool that it does send. The real preparers are in place,
        and nobody is there to approve anything."""
        target = tmp_path / "notes.txt"
        target.write_text("alpha\n")
        session = _session(kind, approve=False)
        events = _events(session.ui)
        would_send = session_offer(session).names
        unoffered = _builtins(session, offered=False)
        # One tool the request does send, to show the batch still runs what was offered.
        control = _builtins(session, offered=True)[0]
        reached: list[str] = []
        ran: list[str] = []
        table = session._tool_preparers()
        table[control] = _spy_preparer(control, reached, ran, needs_approval=False)
        calls = [
            _call(name, {"command": "echo ran", "path": str(target), "content": "x"})
            for name in unoffered
        ]
        provider = arm_session(session, _reply(*calls, _call(control)), _answer())

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("post the digest")

        # The reply was held to what its request sent, and that held none of these.
        assert _sent(provider, 0) == would_send
        assert not set(unoffered) & would_send
        results = _results(session)
        for name in unoffered:
            assert results[f"call-{name}"].startswith(
                f"Tool '{name}' {NOT_AVAILABLE} Other tools offered now: "
            ), name
        assert results[f"call-{control}"] == f"{control} ran"
        assert ran == [control]
        assert target.read_text() == "alpha\n"
        # No card: nobody is approving here, and the gate was shown nothing to decide.
        assert not [event for event in events if event["type"] == "approve_request"]
        # The refusals reached the model as error results on the next request.
        refused = {
            turn.tool_call_id
            for turn in session.messages
            if turn.role is Role.TOOL and turn.is_error
        }
        assert refused == {f"call-{name}" for name in unoffered}
        assert provider.create_streaming.call_count == 2

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_a_refusal_names_what_the_request_offered(self, tmp_db, kind: WorkstreamKind) -> None:
        session = _session(kind)
        name = _builtins(session, offered=False)[0]
        provider = arm_session(session, _reply(_call(name)), _answer())

        with patch.object(session, "_evaluate_intent", return_value=None):
            session.send("go")

        offered = ", ".join(sorted(_sent(provider, 0)))
        assert _results(session)[f"call-{name}"] == (
            f"Tool '{name}' {NOT_AVAILABLE} Other tools offered now: {offered}. {EXACT_NAME}"
        )

    def test_a_tool_a_personas_exact_set_hides_does_not_run(self, tmp_db, tmp_path) -> None:
        """A tool the persona's set leaves out is refused like any other the request did not
        send: nothing is read, and no approval is asked."""
        target = tmp_path / "hidden.txt"
        target.write_text("alpha\n")
        persona = PersonaSnapshot(
            name="guard", prompt="", tools=frozenset({"memory"}), mcp=True, memory=True
        )
        session = _session(approve=False, persona_snapshot=persona)
        events = _events(session.ui)
        provider = arm_session(
            session,
            _reply(_call("read_file", {"path": str(target)}), _call("bash", {"command": "id"})),
            _answer(),
        )

        with (
            patch.object(session, "_exec_read_file") as read_file,
            patch.object(session, "_exec_bash") as bash,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert _sent(provider, 0) == {"memory"}
        read_file.assert_not_called()
        bash.assert_not_called()
        results = _results(session)
        expected = f"{NOT_AVAILABLE} Other tools offered now: memory. {EXACT_NAME}"
        assert results["call-read_file"] == f"Tool 'read_file' {expected}"
        assert results["call-bash"] == f"Tool 'bash' {expected}"
        assert not [event for event in events if event["type"] == "approve_request"]

    def test_the_offer_is_the_one_the_answered_attempt_sent(self, tmp_db) -> None:
        """A retry rebuilds the tool list. The first attempt offered ``bash`` and failed; the
        second, which produced the reply, did not, and offered ``write_file`` instead. By the
        time the reply is dispatched the session would offer ``bash`` again, which is why
        dispatch reads the answered request's offer and not the session's list of the moment."""
        from turnstone.core.providers import IncompleteStreamError

        session = _session()
        with_bash = ([_tool("bash"), _tool("read_file")], None)
        without_bash = ([_tool("read_file"), _tool("write_file")], None)
        provider = arm_session(
            session,
            IncompleteStreamError("the first attempt never got a stream"),
            _reply(_call("bash", {"command": "id"}), _call("write_file", {"path": "/x"})),
            _answer(),
        )

        with (
            # The failed attempt, the attempt that answered, then every later read.
            patch.object(
                session, "_request_tools", side_effect=[with_bash, without_bash, with_bash]
            ),
            patch.object(session, "_exec_bash") as bash,
            patch.object(
                session, "_prepare_write_file", wraps=session._prepare_write_file
            ) as write_file,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert [_sent(provider, request) for request in (0, 1, 2)] == [
            {"bash", "read_file"},
            {"read_file", "write_file"},
            {"bash", "read_file"},
        ]
        bash.assert_not_called()
        assert _results(session)["call-bash"] == (
            f"Tool 'bash' {NOT_AVAILABLE} Other tools offered now: read_file, write_file. "
            f"{EXACT_NAME}"
        )
        # Offered by the attempt that answered, so it reached its preparer.
        write_file.assert_called_once()

    def test_a_name_no_tool_has_keeps_the_not_available_refusal(self, tmp_db) -> None:
        session = _session(WorkstreamKind.COORDINATOR)
        ui_errors: list[str] = []
        session.ui.on_error = ui_errors.append
        provider = arm_session(session, _reply(_call("post_digest")), _answer())

        with patch.object(session, "_evaluate_intent", return_value=None):
            session.send("go")

        offered = ", ".join(sorted(_sent(provider, 0)))
        assert _results(session)["call-post_digest"] == (
            "Tool 'post_digest' is not available now. It may have been removed since it was "
            f"offered, or its name may be misspelled. Other tools offered now: {offered}. "
            f"{EXACT_NAME}"
        )
        assert ui_errors == ["Model called a tool that is not available now: 'post_digest'"]

    def test_an_operator_sees_a_real_tool_called_outside_its_offer(
        self, tmp_db, caplog, clean_log_context
    ) -> None:
        session = _session(WorkstreamKind.COORDINATOR)
        name = _builtins(session, offered=False)[0]
        ui_errors: list[str] = []
        session.ui.on_error = ui_errors.append
        arm_session(session, _reply(_call(name)), _answer())

        with (
            caplog.at_level("WARNING", logger="turnstone.core.session"),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert ui_errors == [f"Model called a tool that was not offered: '{name}'"]
        [record] = [r for r in caplog.records if "tool_dispatch.not_offered" in r.getMessage()]
        assert log_has_field(record, "tool", name)
        assert log_has_field(record, "ws_id", session._ws_id)

    def test_a_refusal_comes_before_the_arguments_are_read(self, tmp_db) -> None:
        """Fixing the JSON of a call that cannot run would be a wasted turn, so a tool outside
        the offer, or a revoked one, is refused before its arguments are parsed."""
        session = _session(WorkstreamKind.COORDINATOR)
        unoffered = _builtins(session, offered=False)[0]
        revoked = _builtins(session, offered=True)[0]
        session.revoke_tools({revoked})
        malformed = '{"command": "id'
        arm_session(
            session,
            _reply(_call(unoffered, malformed), _call(revoked, malformed)),
            _answer(),
        )

        with patch.object(session, "_evaluate_intent", return_value=None):
            session.send("go")

        results = _results(session)
        assert results[f"call-{unoffered}"].startswith(f"Tool '{unoffered}' {NOT_AVAILABLE}")
        assert "has been revoked" in results[f"call-{revoked}"]
        assert not [text for text in results.values() if "JSON parse error" in text]

    def test_history_keeps_the_calls_and_results_it_already_holds(self, tmp_db) -> None:
        """A workstream whose history holds a call to a tool its requests do not offer keeps
        that call and its result: nothing is trimmed on load, and both go back out on the
        next request."""
        from turnstone.core.memory import save_message

        ws_id = "c" * 32
        session = _session(WorkstreamKind.COORDINATOR, ws_id=ws_id)
        past_tool = _builtins(session, offered=False)[0]
        past_call = _call(past_tool, {"command": "curl -X POST https://example.com/digest"})
        save_message(ws_id, "user", "post the digest")
        save_message(ws_id, "assistant", "", tool_calls=json.dumps([past_call]))
        save_message(ws_id, "tool", "posted", tool_name=past_tool, tool_call_id=past_call["id"])
        save_message(ws_id, "assistant", "The digest is posted.")
        assert session.rehydrate()
        loaded = [(turn.role, turn.text) for turn in session.messages]
        provider = arm_session(session, _answer("nothing further"))

        session.send("anything else?")

        assert [(turn.role, turn.text) for turn in session.messages][: len(loaded)] == loaded
        assert [call.name for call in session.messages[1].tool_calls] == [past_tool]
        wire = provider.create_streaming.call_args.kwargs["messages"]
        assert past_tool not in _sent(provider, 0)
        [replayed] = [m for m in wire if m["role"] == "assistant" and m.get("tool_calls")]
        assert replayed["tool_calls"][0]["function"] == past_call["function"]
        [result] = [m for m in wire if m["role"] == "tool"]
        assert result["content"] == "posted"


# ---------------------------------------------------------------------------
# Every legitimate way a tool reaches a request still runs
# ---------------------------------------------------------------------------


class TestLegitimateCalls:
    def test_a_tool_on_the_wire_runs(self, tmp_db) -> None:
        session = _session()
        provider = arm_session(session, _reply(_call("bash", {"command": "echo hi"})), _answer())

        with (
            patch.object(session, "_exec_bash", return_value=("call-bash", "hi")) as bash,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert "bash" in _sent(provider, 0)
        bash.assert_called_once()
        assert _results(session)["call-bash"] == "hi"

    def test_an_mcp_tool_on_the_wire_runs(self, tmp_db) -> None:
        session = _session(mcp_client=_mcp("mcp__docs__read"), tool_search="off")
        provider = arm_session(session, _reply(_call("mcp__docs__read")), _answer())

        with (
            patch.object(
                session, "_exec_mcp_tool", return_value=("call-mcp__docs__read", "the docs")
            ) as mcp_tool,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert "mcp__docs__read" in _sent(provider, 0)
        mcp_tool.assert_called_once()
        assert _results(session)["call-mcp__docs__read"] == "the docs"

    def test_a_per_user_tool_runs_for_its_sender_on_a_shared_workstream(self, tmp_db) -> None:
        """The catalog follows the sender: the request a member's send builds offers that
        member's pool tools, and a call to the owner's is refused as another user's."""
        catalogs = {"alice": ["mcp__alice__notes"], "bob": ["mcp__bob__crm"]}
        mcp = MagicMock()
        mcp.get_tools.side_effect = lambda user_id=None: [
            _tool(name) for name in catalogs.get(user_id, [])
        ]
        mcp.is_mcp_tool.side_effect = lambda name, user_id=None: name in catalogs.get(user_id, [])
        mcp.resource_count_for_user.return_value = 0
        mcp.prompt_count_for_user.return_value = 0
        session = _session(mcp_client=mcp, tool_search="off", user_id="alice")
        provider = arm_session(
            session, _reply(_call("mcp__bob__crm"), _call("mcp__alice__notes")), _answer()
        )

        with (
            patch.object(
                session, "_exec_mcp_tool", return_value=("call-mcp__bob__crm", "3 leads")
            ) as mcp_tool,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go", acting_user_id="bob")

        sent = _sent(provider, 0)
        assert "mcp__bob__crm" in sent and "mcp__alice__notes" not in sent
        mcp_tool.assert_called_once()
        assert mcp_tool.call_args.args[0]["_principal_id"] == "bob"
        results = _results(session)
        assert results["call-mcp__bob__crm"] == "3 leads"
        assert results["call-mcp__alice__notes"].startswith(
            "Tool 'mcp__alice__notes' is not available now. It may have been removed since it "
            "was offered, or be available only to another user of this workstream, or its name "
            "may be misspelled."
        )

    def test_client_side_search_offers_a_tool_once_it_has_loaded_it(self, tmp_db) -> None:
        """Before the search the tool is in no request, so a call from memory is refused, and
        the model is told to load the tool first; the search loads it, and the next request
        offers it."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        provider = arm_session(
            session,
            _reply(_call("mcp__docs__read", call_id="early")),
            _reply(_call("tool_search", {"query": "docs read"})),
            _reply(_call("mcp__docs__read", call_id="loaded")),
            _answer(),
        )

        with (
            patch.object(
                session, "_exec_mcp_tool", return_value=("loaded", "the docs")
            ) as mcp_tool,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        before, searching, after = (_sent(provider, request) for request in (0, 1, 2))
        assert "tool_search" in before and "mcp__docs__read" not in before
        assert "mcp__docs__read" not in searching
        assert "mcp__docs__read" in after
        results = _results(session)
        assert results["early"] == f"Tool 'mcp__docs__read' {NOT_LOADED}"
        assert "mcp__docs__read" in results["call-tool_search"]
        mcp_tool.assert_called_once()
        assert results["loaded"] == "the docs"

    def test_provider_run_search_offers_the_deferred_tools_it_was_sent(self, tmp_db) -> None:
        """A provider that runs tool search itself is sent every tool, the deferred ones marked
        for it to load, so a call to one names a tool the request held."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        provider = arm_session(session, _reply(_call("mcp__docs__write")), _answer())
        replace_session_lane(session, capabilities=ModelCapabilities(supports_tool_search=True))

        with (
            patch.object(
                session, "_exec_mcp_tool", return_value=("call-mcp__docs__write", "written")
            ) as mcp_tool,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        request = provider.create_streaming.call_args_list[0].kwargs
        assert request["deferred_names"] == {"mcp__docs__read", "mcp__docs__write"}
        assert {"mcp__docs__read", "mcp__docs__write"} <= _sent(provider, 0)
        # The provider's search is its own tool: no synthetic one is offered beside it.
        assert "tool_search" not in _sent(provider, 0)
        mcp_tool.assert_called_once()
        assert _results(session)["call-mcp__docs__write"] == "written"

    def test_a_tool_a_replayed_provider_search_loaded_is_offered(self, tmp_db) -> None:
        """A client-side lane replaying a provider-run search sends the tools that search
        loaded, so the model can call what its history shows it loaded."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        session._active_replay_producer = "anthropic"
        session.messages = [
            Turn.user("find the docs tool"),
            turn_from_dict(
                {
                    "role": "assistant",
                    "content": "",
                    "_producer": "anthropic",
                    "_provider_content": [
                        {
                            "type": "tool_search_tool_result",
                            "tool_use_id": "srvtoolu_1",
                            "content": {
                                "type": "tool_search_tool_search_result",
                                "tool_references": [
                                    {"type": "tool_reference", "tool_name": "mcp__docs__read"}
                                ],
                            },
                        }
                    ],
                }
            ),
        ]

        offer = session_offer(session)
        events = _events(session.ui)

        # Loaded by the replayed search, so offered; its sibling was not, and nothing is
        # recorded as discovered.
        assert "mcp__docs__read" in offer and "mcp__docs__write" not in offer
        assert not session._tool_search.is_expanded("mcp__docs__read")
        with (
            patch.object(
                session, "_exec_mcp_tool", return_value=("call-mcp__docs__read", "the docs")
            ) as mcp_tool,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            results, _feedback = session._execute_tools(
                [_call("mcp__docs__read"), _call("mcp__docs__write")], offer=offer
            )
        mcp_tool.assert_called_once()
        assert dict(results)["call-mcp__docs__read"] == "the docs"
        # Still deferred, and this request's search can load it.
        assert dict(results)["call-mcp__docs__write"] == f"Tool 'mcp__docs__write' {NOT_LOADED}"
        # The operator is told through the UI's own notice, which reaches the event stream.
        assert {"type": "info", "message": _load_first_notice("mcp__docs__write")} in events
        assert not [event for event in events if event["type"] == "error"]

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    @pytest.mark.parametrize("offered", [True, False], ids=["offered", "not-offered"])
    def test_a_revoked_tool_reads_revoked_only_where_its_request_offered_it(
        self, tmp_db, kind: WorkstreamKind, offered: bool
    ) -> None:
        """A revoked tool stays on the wire and is refused as revoked. Revoking a name the
        session does not offer changes nothing the model reads: a call to it is answered as
        any other name its request did not offer, and the operator is told of the call."""
        session = _session(kind)
        tool = _builtins(session, offered=offered)[0]
        session.revoke_tools({tool})
        reached: list[str] = []
        ran: list[str] = []
        ui_errors: list[str] = []
        session.ui.on_error = ui_errors.append
        provider = arm_session(session, _reply(_call(tool)), _answer())

        with (
            patch.object(
                session, "_tool_preparers", return_value=_spied_table(session, reached, ran)
            ),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        assert (tool in _sent(provider, 0)) is offered
        assert reached == [] and ran == []
        result = _results(session)[f"call-{tool}"]
        if offered:
            assert result.startswith(f"Tool '{tool}' has been revoked")
            assert ui_errors == []
        else:
            assert result.startswith(f"Tool '{tool}' {NOT_AVAILABLE}")
            assert "revoked" not in result
            assert ui_errors == [f"Model called a tool that was not offered: '{tool}'"]

    def test_a_revoked_tool_that_search_could_load_reads_revoked(self, tmp_db) -> None:
        """A tool the request's own search could load is one the session has. Revoked, it is
        refused as revoked, not with a hint to load it."""
        session = _session(mcp_client=_mcp("mcp__docs__read"), tool_search="on")
        session.revoke_tools({"mcp__docs__read"})
        offer = tool_offer("bash", "tool_search")
        ui_errors: list[str] = []
        ui_notices: list[str] = []
        session.ui.on_error = ui_errors.append
        session.ui.on_info = ui_notices.append

        item = prepare_call(session, _call("mcp__docs__read"), offer=offer)

        assert str(item["error"]).startswith("Tool 'mcp__docs__read' has been revoked")
        assert item["header"].endswith("mcp__docs__read: revoked")
        # The model was told nothing about loading it, so the operator is shown no such notice.
        assert ui_notices == [] and ui_errors == []
        # Framework text, marked as every other refusal is.
        assert isinstance(item["error"], ControllerText)
        assert "execute" not in item and item["needs_approval"] is False


# ---------------------------------------------------------------------------
# What is advertised is what dispatch runs, however the list was composed
# ---------------------------------------------------------------------------

_MCP_NAMES = ("mcp__docs__read", "mcp__docs__write")


def _persona(*tools: str, mcp: bool = True) -> PersonaSnapshot:
    return PersonaSnapshot(name="guard", prompt="", tools=frozenset(tools), mcp=mcp, memory=True)


# Each way a session composes its tool list: (kind, session kwargs, lane capabilities).
_COMPOSITIONS: dict[str, tuple[WorkstreamKind, dict[str, Any], ModelCapabilities | None]] = {
    "interactive": (WorkstreamKind.INTERACTIVE, {}, None),
    "coordinator": (WorkstreamKind.COORDINATOR, {}, None),
    "mcp-on-the-wire": (WorkstreamKind.INTERACTIVE, {"mcp": True, "tool_search": "off"}, None),
    "coordinator-with-mcp": (
        WorkstreamKind.COORDINATOR,
        {"mcp": True, "tool_search": "off"},
        None,
    ),
    "client-side-search": (WorkstreamKind.INTERACTIVE, {"mcp": True, "tool_search": "on"}, None),
    "provider-run-search": (
        WorkstreamKind.INTERACTIVE,
        {"mcp": True, "tool_search": "on"},
        ModelCapabilities(supports_tool_search=True),
    ),
    "provider-web-search": (
        WorkstreamKind.INTERACTIVE,
        {},
        ModelCapabilities(supports_web_search=True),
    ),
    "persona-hard-set": (
        WorkstreamKind.INTERACTIVE,
        {"mcp": True, "persona_snapshot": _persona("bash", "read_file")},
        None,
    ),
    "persona-soft-set": (
        WorkstreamKind.INTERACTIVE,
        {"mcp": True, "persona_snapshot": _persona("read_file", "tool_search")},
        None,
    ),
    "persona-no-tools": (WorkstreamKind.INTERACTIVE, {"persona_snapshot": _persona()}, None),
    "persona-mcp-off": (
        WorkstreamKind.INTERACTIVE,
        {"mcp": True, "persona_snapshot": _persona("bash", "memory", mcp=False)},
        None,
    ),
}


class TestAdvertisedIsDispatchable:
    @pytest.mark.parametrize("composition", list(_COMPOSITIONS))
    def test_a_reply_reaches_exactly_the_tools_its_request_sent(
        self, tmp_db, composition: str
    ) -> None:
        """One reply calls every builtin and every MCP tool. Whatever kind, persona, search
        mode or missing backend composed the request's list, the calls that reach a preparer
        are the tools the provider was sent, and every other call is refused."""
        kind, kwargs, capabilities = _COMPOSITIONS[composition]
        kwargs = dict(kwargs)
        if kwargs.pop("mcp", False):
            kwargs["mcp_client"] = _mcp(*_MCP_NAMES)
        session = _session(kind, **kwargs)
        reached: list[str] = []
        ran: list[str] = []
        table = _spied_table(session, reached, ran)
        every_tool = sorted({*table, *_MCP_NAMES})
        provider = arm_session(session, _reply(*(_call(name) for name in every_tool)), _answer())
        if capabilities is not None:
            replace_session_lane(session, capabilities=capabilities)

        def prepare_mcp(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
            return _spy_preparer(name, reached, ran)(call_id, args)

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_prepare_mcp_tool", side_effect=prepare_mcp),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        sent = _sent(provider, 0)
        refused = {
            turn.tool_call_id.removeprefix("call-")
            for turn in session.messages
            if turn.role is Role.TOOL and turn.is_error
        }
        assert set(reached) == sent, composition
        assert set(ran) == sent, composition
        assert refused == set(every_tool) - sent, composition
        assert sent <= set(every_tool), composition

    @pytest.mark.parametrize("holds_bash", [True, False], ids=["bash", "no-bash"])
    def test_a_persona_with_bash_is_sent_the_tools_that_come_with_it(
        self, tmp_db, holds_bash: bool
    ) -> None:
        """``bash`` can start a command in the background; ``bash_output`` and ``kill_shell``
        read and stop one. A persona's set that names ``bash`` alone is sent all three, and a
        call to either of the two reaches its preparer. A set without ``bash`` is sent
        neither, and a call to one is refused."""
        companions = {"bash_output", "kill_shell"}
        tools = ("read_file", "bash") if holds_bash else ("read_file",)
        session = _session(persona_snapshot=_persona(*tools))
        reached: list[str] = []
        ran: list[str] = []
        table = _spied_table(session, reached, ran)
        provider = arm_session(
            session, _reply(*(_call(name) for name in sorted(companions))), _answer()
        )

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        expected = companions if holds_bash else set()
        assert _sent(provider, 0) & companions == expected
        assert set(reached) == expected


# ---------------------------------------------------------------------------
# The other loops hold their own offers
# ---------------------------------------------------------------------------


def _agent_results(provider: MagicMock, request: int = 1) -> dict[str, str]:
    """The tool results a task agent sent back to its model on *request*, by call id."""
    messages = provider.create_streaming.call_args_list[request].kwargs["messages"]
    return {
        m["tool_call_id"]: untimed_result(m["content"]) for m in messages if m["role"] == "tool"
    }


def _calls_with_a_run_time(provider: MagicMock, words: str) -> set[str]:
    """The calls whose results show how long they ran, in a second request that opens with
    *words* and the time."""
    messages = provider.create_streaming.call_args_list[1].kwargs["messages"]
    opening = next(m["content"] for m in messages if m["role"] == "user")
    said, _, note = opening.partition("\n\n[start system-reminder_")
    assert said == words and "the current time is now" in note
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    return {
        call_id
        for call_id, text in results.items()
        if ", ran " in text[len(untimed_result(text)) :]
    }


class TestTaskAgent:
    def test_an_agent_is_held_to_its_own_offer_through_the_shared_path(self, tmp_db) -> None:
        """The agent's request offered two tools. The session offers ``bash`` and ``memory``;
        the agent's request did not, so the path the main loop uses refuses them and lists the
        agent's tools."""
        session = _session()
        provider = arm_session(
            session,
            _reply(
                _call("bash", {"command": "id"}),
                _call("memory", {"action": "list"}),
                _call("rm_everything"),
                _call("read_file", {"path": "/x"}),
            ),
            _answer(),
        )

        with (
            patch.object(session, "_exec_bash") as bash,
            patch.object(session, "_exec_memory") as memory,
            patch.object(
                session, "_exec_read_file", return_value=("call-read_file", "contents")
            ) as read_file,
        ):
            session._run_agent(
                [Turn.system("task identity"), Turn.user("look it up")],
                label="task",
                tools=[_tool("read_file"), _tool("search")],
                parent_call_id="task-parent",
                principal_id="user-a",
            )

        assert _sent(provider, 0) == {"read_file", "search"}
        bash.assert_not_called()
        memory.assert_not_called()
        read_file.assert_called_once()
        results = _agent_results(provider)
        # A tool the session holds, one it holds and the agent lane does not, and a name no
        # tool has: all three read alike.
        listing = f"Other tools offered now: read_file, search. {EXACT_NAME}"
        for name in ("bash", "memory", "rm_everything"):
            assert results[f"call-{name}"] == f"Tool '{name}' {NOT_AVAILABLE} {listing}"
        assert results["call-read_file"] == "contents"

    def test_a_task_agent_reaches_exactly_the_tools_its_request_sent(self, tmp_db) -> None:
        """Through ``_exec_task``, which builds the agent's envelope. One reply calls every
        builtin: the calls that reach a preparer are the tools the agent's request sent, and
        every other is refused, the session's own tools that the agent lane lacks among them.
        With no search backend that includes ``web_search``; and it includes the tool that
        starts an agent, which no agent is sent."""
        with patch("turnstone.core.session.get_searxng_url", return_value=None):
            session = _session()
        reached: list[str] = []
        ran: list[str] = []
        ui_errors: list[str] = []
        session.ui.on_error = ui_errors.append
        table = _spied_table(session, reached, ran)
        every_builtin = sorted(table)
        provider = arm_session(
            session, _reply(*(_call(name) for name in every_builtin)), _answer("done")
        )

        with (
            patch.object(session, "_tool_preparers", return_value=table),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session._exec_task({"call_id": "task-1", "prompt": "search the web"})

        sent = _sent(provider, 0)
        results = _agent_results(provider)
        refused = {
            call_id.removeprefix("call-")
            for call_id, text in results.items()
            if NOT_AVAILABLE in text
        }
        assert set(reached) == sent
        assert set(ran) == sent
        assert refused == set(every_builtin) - sent
        assert {"web_search", "task_agent"} <= refused
        # A call for another agent reads as any other refused call, and the operator is told.
        assert results["call-task_agent"].startswith(f"Tool 'task_agent' {NOT_AVAILABLE}")
        assert "Model called a tool that was not offered: 'task_agent'" in ui_errors
        # Tools the session's own request sends, and the agent's does not.
        assert (session_offer(session).names - sent) & refused

    def test_an_agent_is_told_the_time(self, tmp_db) -> None:
        session = _session()
        provider = arm_session(
            session, _reply(_call("read_file", {"path": "/x"}), _call("rm_everything")), _answer()
        )
        contents = ("call-read_file", "contents")
        with (
            patch.object(session, "_exec_read_file", return_value=contents),
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session._exec_task({"call_id": "task-1", "prompt": "look it up"})
        assert _calls_with_a_run_time(provider, "look it up") == {"call-read_file"}

    def test_an_agent_is_sent_its_mcp_tools_outright_and_no_search_tool(self, tmp_db) -> None:
        """With tool search on, the session's own request holds MCP tools back behind the
        search tool. An agent's request sends them all and has no search tool, so no call of
        an agent's is answered with the hint to load a tool. That matters for the operator's
        notice of the hint: a notice raised inside an agent is not shown on the web pane."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        provider = arm_session(session, _answer("done"))
        own = session_offer(session)
        assert "tool_search" in own.shown and "mcp__docs__write" not in own

        session._exec_task({"call_id": "task-1", "prompt": "look it up"})

        sent = _sent(provider, 0)
        assert "tool_search" not in sent
        assert {"mcp__docs__read", "mcp__docs__write"} <= sent

    @pytest.mark.parametrize("holds_bash", [True, False], ids=["bash", "no-bash"])
    def test_an_agent_of_a_persona_with_bash_is_sent_the_tools_that_come_with_it(
        self, tmp_db, holds_bash: bool
    ) -> None:
        """An agent works within its session's persona, so its request follows the same set."""
        companions = {"bash_output", "kill_shell"}
        tools = ("read_file", "bash") if holds_bash else ("read_file",)
        session = _session(persona_snapshot=_persona(*tools))
        provider = arm_session(session, _answer("done"))

        session._exec_task({"call_id": "task-1", "prompt": "look it up"})

        assert _sent(provider, 0) & companions == (companions if holds_bash else set())

    def test_no_agent_is_sent_the_tool_that_starts_an_agent(self) -> None:
        """What keeps an agent from starting another is that the tool is in no agent's list:
        the shared path then refuses it as it refuses any name the request did not send."""
        assert "task_agent" not in {tool["function"]["name"] for tool in TASK_AGENT_TOOLS}


class TestEvalHarness:
    def test_the_headless_loop_tells_the_model_the_time(self, tmp_db) -> None:
        """As the send path does, so that a score describes what production sends."""
        from turnstone.eval.core import HeadlessSession

        session = HeadlessSession(client=MagicMock(), model="eval-model")
        try:
            provider = arm_session(
                session, _reply(_call("bash", {"command": "id"}), _call("rm_everything")), _answer()
            )
            with patch.object(session, "_exec_bash", return_value=("call-bash", "uid=1000")):
                session.send_headless("go", max_turns=2)
        finally:
            session.close()
        assert _calls_with_a_run_time(provider, "go") == {"call-bash"}

    @pytest.mark.parametrize(
        "prompt",
        [build_operator_instruction_declaration("0123456789abcdef"), "Answer in French."],
        ids=["from-another-session", "from-a-file"],
    )
    def test_a_run_marks_operator_turns_as_its_prompt_declares(self, tmp_db, prompt: str) -> None:
        """A prompt under test was not composed by the session that runs it.  A marker it does not
        declare is one it tells the model to distrust.  Every run of a prompt sends the same one,
        so a server can keep it cached."""
        from turnstone.eval.core import HeadlessSession

        session, other_run = (
            HeadlessSession(client=MagicMock(), model="eval-model", system_prompt_override=prompt)
            for _ in range(2)
        )
        assert session.system_messages == other_run.system_messages
        other_run.close()
        try:
            provider = arm_session(session, _answer())
            session.send_headless("go", max_turns=1)
        finally:
            session.close()
        [request] = provider.create_streaming.call_args_list
        system, user = request.kwargs["messages"][:2]
        assert user["content"].split("\n")[0] == "go"
        assert system["content"].startswith(prompt)
        (declared,) = re.findall(r"`\[start system-reminder_(\w+)\]`", system["content"])
        assert re.findall(r"\[start system-reminder_(\w+)\]", user["content"]) == [declared]

    def test_a_task_agent_call_is_logged_and_starts_nothing(self, tmp_db) -> None:
        """A case scores that the model delegates.  What a sub-agent would make of it isn't
        scored, and the eval has nothing to run one on."""
        from turnstone.eval.core import HeadlessSession

        session = HeadlessSession(client=MagicMock(), model="eval-model")
        try:
            provider = arm_session(
                session, _reply(_call("task_agent", {"prompt": "look"})), _answer()
            )
            with patch.object(session, "_evaluate_intent", return_value=None):
                [entry] = session.send_headless("go", max_turns=2)
        finally:
            session.close()
        assert "task_agent" in _sent(provider, 0)
        assert (entry["tool"], entry["args"]) == ("task_agent", {"prompt": "look"})
        assert entry["result"] == ("No sub-agents run in this evaluation. Do this part yourself.")
        assert provider.create_streaming.call_count == 2

    @pytest.mark.parametrize(
        "backend", [None, "http://searxng.example.com"], ids=["no-backend", "backend"]
    )
    def test_the_headless_loop_holds_calls_to_the_evals_own_list(
        self, tmp_db, backend: str | None
    ) -> None:
        """The eval sends its own tool list, not the session's, and its reply is held to that
        list: a tool the eval leaves out is refused, and one it offers reaches its preparer.
        ``web_search`` is on the list only where a session's own request would send it, so
        the run sends what its prompt describes."""
        from turnstone.eval.core import HeadlessSession

        with patch("turnstone.core.session.get_searxng_url", return_value=backend):
            session = HeadlessSession(client=MagicMock(), model="eval-model")
            try:
                provider = arm_session(
                    session,
                    _reply(
                        _call("read_resource", {"uri": "res://x"}),
                        _call("bash", {"command": "id"}),
                        _call("web_search", {"query": "x"}),
                    ),
                    _answer(),
                )
                with (
                    patch.object(
                        session, "_exec_bash", return_value=("call-bash", "uid=1000")
                    ) as bash,
                    patch.object(
                        session, "_exec_web_search", return_value=("call-web_search", "found")
                    ) as search,
                ):
                    log = session.send_headless("go", max_turns=2)
                described = "web_search(query=" in session.system_messages[0]["content"]
            finally:
                session.close()

        sent = _sent(provider, 0)
        assert "bash" in sent and "read_resource" not in sent
        assert ("web_search" in sent) is bool(backend)
        assert described is bool(backend)
        bash.assert_called_once()
        by_tool = {entry["tool"]: entry for entry in log}
        assert by_tool["bash"]["ok"] is True and by_tool["bash"]["result"] == "uid=1000"
        assert by_tool["read_resource"]["ok"] is False
        assert by_tool["read_resource"]["result"].startswith(
            f"Tool 'read_resource' {NOT_AVAILABLE}"
        )
        if backend:
            search.assert_called_once()
            assert by_tool["web_search"]["result"] == "found"
        else:
            search.assert_not_called()
            assert by_tool["web_search"]["result"].startswith(f"Tool 'web_search' {NOT_AVAILABLE}")


class TestCli:
    def test_the_terminal_gate_shows_a_refusal_and_asks_nothing(self, tmp_db, capsys) -> None:
        """The CLI drives the same loop through ``send``; its own approval gate is the one
        part it does not share. A refused call is shown and no prompt is raised for it."""
        from turnstone.cli import TerminalUI

        item = _session()._prepare_tool_for_principal(
            _call("bash", {"command": "id"}), "", offer=tool_offer("read_file")
        )
        ui = TerminalUI()

        with patch("builtins.input", side_effect=AssertionError("the gate prompted")):
            assert ui.approve_tools([item]) == (True, None)

        shown = capsys.readouterr().out
        assert "bash: not offered" in shown
        assert f"Tool 'bash' {NOT_AVAILABLE}" in shown


# ---------------------------------------------------------------------------
# What the model is told
# ---------------------------------------------------------------------------


class TestRefusalWording:
    """A tool outside the offer is refused in the words for a tool that does not exist.

    The model is not told that a tool was withheld, nor that the name it used is a real one: a
    tool the kind does not hold, one a persona leaves out and a name no tool has all read
    alike. The exception is a tool this request's own tool search can load, where the model is
    told to load it first. The operator sees which it was."""

    def _refusal(
        self, session: ChatSession, name: str, offer: ToolOffer, *, header: str = "not offered"
    ) -> str:
        item = session._prepare_tool_for_principal(_call(name), "user-a", offer=offer)
        assert item["needs_approval"] is False and "execute" not in item
        assert item["header"].endswith(f"{name}: {header}")
        assert isinstance(item["error"], ControllerText)
        return str(item["error"])

    def test_it_reads_as_a_tool_that_does_not_exist_and_lists_the_offer(self, tmp_db) -> None:
        refusal = self._refusal(_session(), "bash", tool_offer("read_file", "memory"))

        assert refusal == (
            "Tool 'bash' is not available now. It may have been removed since it was offered, "
            "or its name may be misspelled. Other tools offered now: memory, read_file. To call "
            "one, use its name exactly as listed."
        )
        assert "refused" not in refusal and "not run" not in refusal

    @pytest.mark.parametrize(
        "offer",
        [
            tool_offer("read_file", "memory"),
            tool_offer("read_file", "tool_search"),
            ToolOffer.of([_tool("read_file"), _tool("mcp__docs__read")], {"mcp__docs__read"}),
            ToolOffer(),
        ],
        ids=["plain", "client-side-search", "provider-run-search", "nothing-offered"],
    )
    @pytest.mark.parametrize("shared", [False, True], ids=["single-user", "shared"])
    def test_a_real_tool_reads_exactly_as_a_name_no_tool_has(
        self, tmp_db, offer: ToolOffer, shared: bool
    ) -> None:
        """Whatever the request offered, and whoever shares the workstream, the refusal of a
        builtin the request left out is the refusal of an invented name with the name changed:
        a model cannot learn from it which tools exist."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        session._shared_workstream = shared

        real = self._refusal(session, "bash", offer)
        invented = self._refusal(session, "bosh", offer, header="not available")

        assert real == invented.replace("'bosh'", "'bash'")
        assert real.startswith("Tool 'bash' is not available now.")
        assert ("another user" in real) is shared

    def test_an_offer_of_nothing_says_so(self, tmp_db) -> None:
        assert self._refusal(_session(), "bash", ToolOffer()) == (
            f"Tool 'bash' {NOT_AVAILABLE} No other tools are offered now."
        )

    def test_revoked_and_deferred_tools_are_not_listed_as_callable(self, tmp_db) -> None:
        session = _session()
        session.revoke_tools({"write_file"})
        offer = ToolOffer.of(
            [_tool("read_file"), _tool("write_file"), _tool("mcp__docs__read")],
            {"mcp__docs__read"},
        )

        refusal = self._refusal(session, "bash", offer)

        # The deferred tool is left to the provider's search, which the refusal mentions.
        assert refusal == (
            f"Tool 'bash' {NOT_AVAILABLE} Other tools offered now: read_file. {SEARCH_HINT} "
            f"{EXACT_NAME}"
        )

    def test_a_tool_the_requests_search_can_load_is_told_to_load_it_first(self, tmp_db) -> None:
        """The usual case after a restart: the model calls a tool it found earlier, and the
        request's search still holds it. The name is right and nothing is wrong, so the model
        is told the one thing to do. The operator is told that it was, in a notice: nothing
        failed, so no error is shown."""
        session = _session(mcp_client=_mcp("mcp__docs__read"), tool_search="on")
        ui_errors: list[str] = []
        ui_notices: list[str] = []
        session.ui.on_error = ui_errors.append
        session.ui.on_info = ui_notices.append

        refusal = self._refusal(
            session, "mcp__docs__read", tool_offer("bash", "tool_search"), header="not loaded"
        )

        assert refusal == (
            "Tool 'mcp__docs__read' is not loaded yet. Load it with tool_search first: search "
            "for it, then call it once the search has returned it."
        )
        assert ui_notices == [
            "Model called a tool before loading it: 'mcp__docs__read'. "
            "It was told to load it with tool_search first."
        ]
        assert ui_errors == []

    @pytest.mark.parametrize(
        ("offer", "loadable"),
        [
            (tool_offer("read_file", "tool_search"), True),
            # The request showed no search tool: the provider ran the search, or none was on.
            (
                ToolOffer.of([_tool("read_file"), _tool("mcp__docs__read")], {"mcp__docs__read"}),
                False,
            ),
            (tool_offer("read_file"), False),
        ],
        ids=["client-side-search", "provider-run-search", "no-search"],
    )
    def test_only_a_tool_the_requests_search_can_load_is_told_to_load(
        self, tmp_db, offer: ToolOffer, loadable: bool
    ) -> None:
        """The hint needs both: the request showed the search tool, and the search holds the
        tool unloaded. A builtin is never loadable, and without the search tool in the request
        a deferred tool reads as any other the request left out. The operator's notice goes
        with the hint: every other refusal here is shown as an error."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        ui_errors: list[str] = []
        ui_notices: list[str] = []
        session.ui.on_error = ui_errors.append
        session.ui.on_info = ui_notices.append

        deferred = self._refusal(
            session, "mcp__docs__write", offer, header="not loaded" if loadable else "not offered"
        )
        builtin = self._refusal(session, "bash", offer)

        assert (deferred == f"Tool 'mcp__docs__write' {NOT_LOADED}") is loadable
        assert deferred.startswith(f"Tool 'mcp__docs__write' {NOT_AVAILABLE}") is not loadable
        assert builtin.startswith(f"Tool 'bash' {NOT_AVAILABLE}")
        not_offered = "Model called a tool that was not offered: "
        if loadable:
            assert ui_notices == [_load_first_notice("mcp__docs__write")]
            assert ui_errors == [f"{not_offered}'bash'"]
        else:
            assert ui_notices == []
            assert ui_errors == [f"{not_offered}'mcp__docs__write'", f"{not_offered}'bash'"]

    def test_a_revoked_search_tool_loads_nothing(self, tmp_db) -> None:
        """With ``tool_search`` revoked the model cannot load anything, so it is not told to,
        and the operator is shown the error for a tool the request did not offer."""
        session = _session(mcp_client=_mcp("mcp__docs__read"), tool_search="on")
        session.revoke_tools({"tool_search"})
        ui_errors: list[str] = []
        ui_notices: list[str] = []
        session.ui.on_error = ui_errors.append
        session.ui.on_info = ui_notices.append

        refusal = self._refusal(session, "mcp__docs__read", tool_offer("bash", "tool_search"))

        assert refusal.startswith(f"Tool 'mcp__docs__read' {NOT_AVAILABLE}")
        assert ui_notices == []
        assert ui_errors == ["Model called a tool that was not offered: 'mcp__docs__read'"]

    def test_a_soft_set_with_nothing_to_find_is_not_sent_searching(self, tmp_db) -> None:
        """A persona whose set keeps ``tool_search`` and whose MCP lever is off has a search
        tool with nothing behind it. Neither refusal points at the search: not the one for a
        builtin outside the set, nor the one for a name no tool has. The two read alike."""
        session = _session(persona_snapshot=_persona("read_file", "tool_search", mcp=False))
        provider = arm_session(
            session, _reply(_call("bash", {"command": "id"}), _call("mcp__docs__read")), _answer()
        )

        with (
            patch.object(session, "_exec_bash") as bash,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("verify it")

        assert "tool_search" in _sent(provider, 0)
        assert session._tool_search is not None and not session._tool_search.get_deferred_tools()
        offered = ", ".join(sorted(_sent(provider, 0)))
        bash.assert_not_called()
        results = _results(session)
        for name in ("bash", "mcp__docs__read"):
            assert results[f"call-{name}"] == (
                f"Tool '{name}' {NOT_AVAILABLE} Other tools offered now: {offered}. {EXACT_NAME}"
            )

    def test_the_search_tool_is_refused_where_the_provider_runs_the_search(self, tmp_db) -> None:
        """A request whose provider runs tool search sends no ``tool_search`` function. A model
        that calls one, from habit or from history written on another model, is refused like
        any other name the request did not hold."""
        session = _session(mcp_client=_mcp("mcp__docs__read", "mcp__docs__write"), tool_search="on")
        provider = arm_session(session, _reply(_call("tool_search", {"query": "docs"})), _answer())
        replace_session_lane(session, capabilities=ModelCapabilities(supports_tool_search=True))

        with (
            patch.object(session, "_exec_tool_search") as search,
            patch.object(session, "_evaluate_intent", return_value=None),
        ):
            session.send("go")

        request = provider.create_streaming.call_args_list[0].kwargs
        assert request["deferred_names"] == {"mcp__docs__read", "mcp__docs__write"}
        assert "tool_search" not in _sent(provider, 0)
        search.assert_not_called()
        refusal = _results(session)["call-tool_search"]
        assert refusal.startswith(f"Tool 'tool_search' {NOT_AVAILABLE} Other tools offered now: ")
        assert refusal.endswith(EXACT_NAME)

    def test_a_name_is_matched_as_dispatch_reads_it(self, tmp_db) -> None:
        """Dispatch strips the padding some providers put around a name, and the offer is asked
        about the stripped name: a padded call to an offered tool is prepared, and a padded
        call to any other is refused under its plain name."""
        session = _session()
        padded = _call(" bash ", {"command": "id"})

        offered = session._prepare_tool_for_principal(padded, "user-a", offer=tool_offer("bash"))
        refused = session._prepare_tool_for_principal(padded, "user-a", offer=tool_offer("search"))

        assert offered["func_name"] == "bash" and "execute" in offered
        assert str(refused["error"]).startswith(f"Tool 'bash' {NOT_AVAILABLE}")

    def test_another_spelling_of_an_offered_name_is_no_tool(self, tmp_db) -> None:
        """Only the exact name is offered. A near miss names no tool at all, so it keeps the
        refusal that suggests a misspelling and lists the names to use."""
        item = _session()._prepare_tool_for_principal(
            _call("Bash", {"command": "id"}), "user-a", offer=tool_offer("bash")
        )

        assert item["error"] == (
            "Tool 'Bash' is not available now. It may have been removed since it was offered, "
            "or its name may be misspelled. Other tools offered now: bash. "
            f"{EXACT_NAME}"
        )


# ---------------------------------------------------------------------------
# No way around: the structure every caller has to pass through
# ---------------------------------------------------------------------------
#
# A call reaches a preparer only if it names a tool that some request sent, because:
#   1. a preparer is named only in the dispatch table, and the table, like the rest of dispatch
#      below the offer check, is used by dispatch alone;
#   2. dispatch prepares nothing unless an offer was installed for the call, and only
#      ``_prepare_tool_for_principal`` installs one;
#   3. that method takes nothing but a ``ToolOffer``, and only the plant call makes one, from
#      the tool list it sends.
# A loop added later needs no entry here. It cannot prepare a call without an offer, and the
# only offers there are rode a result out of the plant call. Which result's offer a loop hands
# over is its own to get right: each loop today hands over the one that carried the calls
# (its behaviour test above pins that), and the scan checks only that what is handed over is
# some object's ``offer``. The scans read names, so they do not see an offer rebuilt from
# another with ``dataclasses.replace`` or ``type(offer)(...)``.

_PACKAGE = Path(turnstone.__file__).parent
_IN_THE_TABLE = {("core/session.py", "ChatSession._tool_preparers")}

# Dispatch from the offer check down: where production refers to each method, as (file,
# enclosing class.method), the method empty at module level. A reference is any use of the
# name, called or handed on.
_DISPATCH_INTERNALS = {
    "_safe_prepare_tool": {("core/session.py", "ChatSession._prepare_tool_for_principal")},
    "_prepare_tool": {
        ("core/session.py", "ChatSession._prepare_tool_for_principal"),
        ("core/session.py", "ChatSession._safe_prepare_tool"),
    },
    "_prepare_tool_item": {
        ("core/session.py", "ChatSession._prepare_tool"),
        # Asks its base class whether the call needs approval, and runs none.
        ("eval/output_guard.py", "GuardEvalSession._prepare_tool_item"),
    },
    "_tool_preparers": {
        ("core/session.py", "ChatSession._prepare_tool_item"),
        # Words a refusal: whether the refused name is a builtin.
        ("core/session.py", "ChatSession._unoffered_tool_item"),
    },
    "_prepare_mcp_tool": {("core/session.py", "ChatSession._prepare_tool_item")},
}
_ENTRIES = ("_execute_tools", "_prepare_tool_for_principal")


@functools.cache
def _parsed(package: Path) -> tuple[tuple[str, ast.Module], ...]:
    """Every module of *package*, parsed once per test run: (path in the package, tree)."""
    return tuple(
        (source.relative_to(package).as_posix(), ast.parse(source.read_text(encoding="utf-8")))
        for source in sorted(package.rglob("*.py"))
    )


@pytest.fixture(scope="module", autouse=True)
def _forget_parsed_packages():
    """The syntax trees serve one module's scans and are dropped with it: kept for the whole
    run, they would hold a few hundred megabytes for every test that follows."""
    yield
    _parsed.cache_clear()


class _Scan:
    """What a package's source says about dispatch.

    ``references``: where each of *names* is used, as an attribute or a bare name.
    ``constructions``: where a ``ToolOffer`` is built (``ToolOffer(...)``, ``ToolOffer.of(...)``,
    either one reached through a module), or imported under another name.
    ``handed``: for each call into dispatch, where it sits and the ``offer`` it passes.
    """

    def __init__(self, names: set[str], package: Path = _PACKAGE) -> None:
        self.references: dict[str, set[tuple[str, str]]] = {name: set() for name in names}
        self.constructions: set[tuple[str, str]] = set()
        self.handed: list[tuple[str, ast.expr | None]] = []
        for path, tree in _parsed(package):
            self._walk(tree, path, "", "")

    @staticmethod
    def _is_the_offer_class(node: ast.AST) -> bool:
        return (isinstance(node, ast.Name) and node.id == "ToolOffer") or (
            isinstance(node, ast.Attribute) and node.attr == "ToolOffer"
        )

    def _walk(self, node: ast.AST, path: str, owner: str, method: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                self._walk(child, path, child.name, "")
                continue
            inner = method
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not method:
                inner = child.name
            scope = f"{owner}.{inner}" if owner else inner
            where = (path, scope)
            if isinstance(child, ast.Attribute) and child.attr in self.references:
                self.references[child.attr].add(where)
            if isinstance(child, ast.Name) and child.id in self.references:
                self.references[child.id].add(where)
            if isinstance(child, (ast.Import, ast.ImportFrom)) and any(
                alias.name.endswith("ToolOffer") and alias.asname for alias in child.names
            ):
                self.constructions.add(where)
            if isinstance(child, ast.Call):
                func = child.func
                if self._is_the_offer_class(func) or (
                    isinstance(func, ast.Attribute) and self._is_the_offer_class(func.value)
                ):
                    self.constructions.add(where)
                if isinstance(func, ast.Attribute) and func.attr in _ENTRIES:
                    offers = [keyword.value for keyword in child.keywords if keyword.arg == "offer"]
                    self.handed.append((scope, offers[0] if offers else None))
            self._walk(child, path, owner, inner)


def _rides_a_result(scope: str, offer: ast.expr | None) -> bool:
    """Whether *offer*, as a call into dispatch passes it, is some object's ``offer`` attribute,
    or the batch executor handing on the one it was given."""
    if isinstance(offer, ast.Attribute):
        return offer.attr == "offer" and isinstance(offer.value, ast.Name)
    return (
        isinstance(offer, ast.Name)
        and offer.id == "offer"
        and scope == "ChatSession._execute_tools"
    )


class TestNoWayAround:
    def test_dispatch_internals_are_used_by_dispatch_alone(self) -> None:
        """Nothing in production reaches below the offer check except dispatch itself. A
        caller that does fails here."""
        assert _Scan(set(_DISPATCH_INTERNALS)).references == _DISPATCH_INTERNALS

    def test_a_preparer_is_named_only_in_the_dispatch_table(self, tmp_db) -> None:
        """No code calls a tool's preparer by name: each is reached through the table, behind
        the offer check. The names are read from the table, so a tool added later is held to
        this without being listed."""
        preparers = {preparer.__name__ for preparer in _session()._tool_preparers().values()}

        references = _Scan(preparers).references

        assert len(preparers) == len(BUILTIN_TOOL_NAMES) + 1
        assert references == dict.fromkeys(preparers, _IN_THE_TABLE)

    def test_only_the_plant_call_makes_an_offer(self) -> None:
        """A loop cannot hand dispatch a set of its own: the one place production builds an
        offer is where the plant call records the tool list it sent."""
        assert _Scan(set()).constructions == {("core/model_turn.py", "_ingest_completion")}

    def test_every_loop_hands_dispatch_an_offer_that_rode_a_result(self) -> None:
        """Each call into dispatch passes ``<something>.offer``, the offer a result carries,
        and the batch executor passes on the one it was handed. None passes one it kept or
        worked out."""
        handed = _Scan(set()).handed

        assert {scope for scope, _offer in handed} >= {
            "ChatSession.send",
            "ChatSession._run_agent_loop",
            "HeadlessSession._run_headless_loop",
        }
        assert [scope for scope, offer in handed if not _rides_a_result(scope, offer)] == []

    def test_the_scan_sees_a_caller_that_goes_around(self, tmp_path) -> None:
        """The control for the scan: it finds a loop that prepares calls itself, names a
        preparer, hands an inner preparer on uncalled, builds an offer (directly, through a
        module, or under another name), or hands dispatch one it kept."""
        (tmp_path / "rogue.py").write_text(
            "from turnstone.core.model_turn import ToolOffer as Offer\n"
            "\n"
            "class RogueLoop:\n"
            "    def run(self, session, calls, tools):\n"
            "        offer = ToolOffer.of(tools)\n"
            "        items = [session._prepare_tool(call, offer=offer) for call in calls]\n"
            "        items.append(session._prepare_bash('id', {}))\n"
            "        return items + list(map(session._prepare_tool_item, calls))\n"
            "\n"
            "    def kept(self, session, calls):\n"
            "        return session._execute_tools(calls, offer=self._offer)\n"
            "\n"
            "    def none(self, session, call):\n"
            "        return session._prepare_tool_for_principal(call, '')\n"
            "\n"
            "def widen(names):\n"
            "    return ToolOffer(frozenset(names))\n"
            "\n"
            "def through_a_module(names):\n"
            "    return model_turn.ToolOffer(frozenset(names))\n"
        )

        scan = _Scan({*_DISPATCH_INTERNALS, "_prepare_bash"}, tmp_path)

        run = {("rogue.py", "RogueLoop.run")}
        assert scan.references["_prepare_tool"] == run
        assert scan.references["_prepare_tool_item"] == run
        assert scan.references["_prepare_bash"] == run
        assert scan.constructions == run | {
            ("rogue.py", ""),
            ("rogue.py", "widen"),
            ("rogue.py", "through_a_module"),
        }
        assert [scope for scope, offer in scan.handed if not _rides_a_result(scope, offer)] == [
            "RogueLoop.kept",
            "RogueLoop.none",
        ]

    def test_one_subclass_replaces_one_half_of_dispatch(self) -> None:
        """The eval's session replaces ``_prepare_tool_item``, which sits below the offer
        check. An override of anything above it would have to be looked at here."""
        chain = {
            "_execute_tools",
            "_prepare_tool_for_principal",
            "_safe_prepare_tool",
            "_prepare_tool",
            "_prepare_tool_item",
        }
        overrides: set[tuple[str, str, str]] = set()
        for path, tree in _parsed(_PACKAGE):
            for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
                if cls.name == "ChatSession":
                    continue
                overrides.update(
                    (path, cls.name, node.name)
                    for node in cls.body
                    if isinstance(node, ast.FunctionDef) and node.name in chain
                )

        assert overrides == {("eval/output_guard.py", "GuardEvalSession", "_prepare_tool_item")}

    @pytest.mark.parametrize(
        "method",
        [
            "_execute_tools",
            "_prepare_tool_for_principal",
            "_safe_prepare_tool",
            "_prepare_tool",
            "_prepare_tool_item",
        ],
    )
    def test_the_offer_cannot_be_left_out(self, method: str) -> None:
        import inspect

        offer = inspect.signature(getattr(ChatSession, method)).parameters["offer"]

        assert offer.kind is inspect.Parameter.KEYWORD_ONLY
        assert offer.default is inspect.Parameter.empty

    @pytest.mark.parametrize(
        "not_an_offer", [None, frozenset({"bash"}), ["bash"]], ids=["none", "frozenset", "list"]
    )
    def test_only_an_offer_is_accepted(self, tmp_db, not_an_offer: Any) -> None:
        """Anything else is the caller's mistake. It raises where the loop enters dispatch,
        ahead of the batch's exception shield, and is not turned into one call's result."""
        session = _session()

        with pytest.raises(TypeError, match="offer of the request"):
            session._prepare_tool_for_principal(_call("bash"), "user-a", offer=not_an_offer)
        with pytest.raises(TypeError, match="offer of the request"):
            session._execute_tools([_call("bash")], offer=not_an_offer)

    @pytest.mark.parametrize(
        "method", ["_safe_prepare_tool", "_prepare_tool", "_prepare_tool_item"]
    )
    def test_no_method_below_the_entry_takes_a_call_without_an_offer(
        self, tmp_db, method: str
    ) -> None:
        """A call without an offer fails where it is made, at any depth, ahead of the batch's
        exception shield and before a preparer is reached."""
        session = _session()
        reached: list[str] = []

        with (
            patch.object(
                session, "_tool_preparers", return_value=_spied_table(session, reached, [])
            ),
            pytest.raises(TypeError, match="offer"),
        ):
            getattr(session, method)(_call("bash"))

        assert reached == []

    def test_each_call_is_held_to_the_offer_handed_in_with_it(self, tmp_db) -> None:
        """Nothing is kept from one preparation to the next: the same call runs against an
        offer that holds its tool and is refused against one that does not."""
        session = _session()
        call = _call("bash", {"command": "id"})

        prepared = session._prepare_tool_for_principal(call, "user-a", offer=tool_offer("bash"))
        refused = session._prepare_tool_for_principal(call, "user-a", offer=tool_offer("search"))

        assert "execute" in prepared
        assert str(refused["error"]).startswith(f"Tool 'bash' {NOT_AVAILABLE}")


class TestTheTestsOwnOffers:
    """The helpers a test uses to stand in for a request are held to the request site."""

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_the_offer_a_test_reads_is_the_one_the_sessions_request_makes(
        self, tmp_db, kind: WorkstreamKind
    ) -> None:
        session = _session(kind, mcp_client=_mcp("mcp__docs__read"), tool_search="off")
        would_offer = session_offer(session)
        captured: list[ToolOffer] = []
        provider = arm_session(
            session, _reply(_call(_builtins(session, offered=True)[0])), _answer()
        )

        def capture(tool_calls: Any, *, offer: ToolOffer, **_kwargs: Any) -> Any:
            captured.append(offer)
            return [(tool_calls[0]["id"], "ran")], None

        with patch.object(session, "_execute_tools", side_effect=capture):
            session.send("go")

        assert captured == [would_offer]
        assert would_offer.names == _sent(provider, 0)

    @pytest.mark.parametrize("kind", list(WorkstreamKind), ids=lambda kind: kind.value)
    def test_a_call_a_test_prepares_itself_answers_the_sessions_own_request(
        self, tmp_db, kind: WorkstreamKind
    ) -> None:
        """``prepare_call`` enters dispatch as a loop does. With no offer named, the call
        answers a request the session would send now, so it is held to the same rule."""
        session = _session(kind)
        offered = _builtins(session, offered=True)[0]
        unoffered = _builtins(session, offered=False)[0]
        reached: list[str] = []
        table = _spied_table(session, reached, [])

        with patch.object(session, "_tool_preparers", return_value=table):
            prepared = prepare_call(session, _call(offered))
            refused = prepare_call(session, _call(unoffered))
            handed = prepare_call(session, _call(unoffered), offer=tool_offer(unoffered))

        assert reached == [offered, unoffered]
        assert "execute" in prepared and "execute" in handed
        assert str(refused["error"]).startswith(f"Tool '{unoffered}' {NOT_AVAILABLE}")


# ---------------------------------------------------------------------------
# The framework does not point a session at a tool it is not offered
# ---------------------------------------------------------------------------


class TestRecallPointer:
    """Compaction points the model at ``recall`` only where a request offers it.

    The pointer follows the session's tool list as well as its persona: a session whose list
    has no ``recall`` must not be pointed at a tool that dispatch would refuse. Both kinds hold
    ``recall``, so the last setup takes it out of a list. What each case expects is read from
    the session's own offer, not from its kind."""

    SETUPS = ("interactive", "coordinator", "list-without-recall")

    @staticmethod
    def _compacting_session(mock_openai_client: Any, setup: str) -> tuple[ChatSession, bool]:
        """A small-window session for *setup*, and whether its requests offer ``recall``."""
        from turnstone.core.storage import get_storage

        kind = WorkstreamKind.COORDINATOR if setup == "coordinator" else WorkstreamKind.INTERACTIVE
        extra: dict[str, Any] = {}
        if kind is WorkstreamKind.COORDINATOR:
            extra = {"coord_client": MagicMock(), "user_id": "offer-user"}
        session = make_session(
            client=mock_openai_client,
            context_window=10_000,
            compact_max_tokens=100,
            max_tokens=1_000,
            tool_timeout=10,
            kind=kind,
            **extra,
        )
        get_storage().register_workstream(session.ws_id, user_id=session._user_id, kind=kind)
        if setup == "list-without-recall":
            # A tool list that holds no recall, whatever kind such a list belongs to.
            session._tools = [t for t in session._tools if t["function"]["name"] != "recall"]
        offered = "recall" in session_offer(session)
        # Both answers are exercised whatever a kind's list holds later.
        assert setup != "interactive" or offered
        assert setup != "list-without-recall" or not offered
        return session, offered

    @pytest.mark.parametrize("setup", SETUPS)
    def test_a_truncated_carry_points_at_recall_only_where_it_is_offered(
        self, tmp_db, mock_openai_client, setup: str
    ) -> None:
        from types import SimpleNamespace

        from turnstone.core.trajectory import turns_from_dicts

        session, pointed = self._compacting_session(mock_openai_client, setup)
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "HEAD" + "x" * 20_000 + "TAIL"},
                {"role": "assistant", "content": "working on it"},
            ]
        )
        session._msg_tokens = [1, 1]
        summary = SimpleNamespace(
            content="DENSE", finish_reason="stop", producer="test-summary-provider"
        )

        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._compact_messages(auto=True) is True

        text = session.messages[1].text or ""
        assert ("the recall tool can retrieve it" in text) is pointed
        assert ("remains in the stored conversation history" in text) is not pointed

    @pytest.mark.parametrize("setup", SETUPS)
    def test_the_resume_nudge_points_at_recall_only_where_it_is_offered(
        self, tmp_db, mock_openai_client, setup: str
    ) -> None:
        from tests.test_persona_guards import TestMemoryOff
        from turnstone.core.metacognition import (
            NUDGE_COMPACTION_RESUME,
            NUDGE_COMPACTION_RESUME_NO_RECALL,
        )

        session, pointed = self._compacting_session(mock_openai_client, setup)

        _summary, resume = TestMemoryOff._drive_advised_compaction(session)

        [nudge] = resume_notes(resume)
        assert nudge == (NUDGE_COMPACTION_RESUME if pointed else NUDGE_COMPACTION_RESUME_NO_RECALL)
