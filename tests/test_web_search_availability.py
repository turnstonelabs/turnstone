"""``web_search`` is sent, and named in the system prompt, on one answer.

A lane is offered ``web_search`` when its provider runs the search itself, which is a fact of the
model, or when a search backend is configured for the session
(``ChatSession._web_search_available``). Whether a backend is configured is decided once, when
the session's prompt is first composed after the session is created or rehydrated. The session's
tool list, a task agent's tool list, the eval's tool list and the system prompt all read that one
answer, so the prompt never tells a model to use a tool that its requests do not send, and
neither the prompt nor the tool list changes mid-conversation when a backend comes or goes.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from tests._session_helpers import (
    arm_session,
    make_registered_session,
    prepare_call,
    replace_session_lane,
)
from tests.test_tool_offer_dispatch import (
    _answer,
    _call,
    _forget_parsed_packages,  # noqa: F401  (drops the scan's syntax trees with this module)
    _mcp,
    _Scan,
)
from turnstone.core.providers import ModelCapabilities
from turnstone.core.workstream import WorkstreamKind

if TYPE_CHECKING:
    from turnstone.core.session import ChatSession

SEARXNG = "http://searxng.example.com"
NO_BACKEND = "Error: No web search backend available."

# (the provider runs web search itself, a search backend is configured)
CASES = [
    pytest.param(False, False, id="neither"),
    pytest.param(True, False, id="provider-search"),
    pytest.param(False, True, id="backend"),
    pytest.param(True, True, id="provider-search-and-backend"),
]


def _searxng(url: str | None) -> Any:
    """What the settings say about a SearxNG backend, for as long as the patch is on."""
    return patch("turnstone.core.session.get_searxng_url", return_value=url)


def _session(native: bool, backend: bool, **kwargs: Any) -> tuple[ChatSession, MagicMock]:
    """A registered interactive session, created while a backend is, or is not, configured,
    on a lane whose provider does, or does not, search."""
    with _searxng(SEARXNG if backend else None):
        session = make_registered_session(**kwargs)
    session._RETRY_BASE_DELAY = 0
    provider = arm_session(session, _answer("done"))
    replace_session_lane(session, capabilities=ModelCapabilities(supports_web_search=native))
    assert session._init_system_messages()
    return session, provider


def _names(tools: list[dict[str, Any]] | None) -> set[str]:
    return {tool["function"]["name"] for tool in tools or []}


def _sent(session: ChatSession) -> bool:
    return "web_search" in _names(session._get_active_tools(session._get_capabilities()))


def _prompt(session: ChatSession) -> str:
    return "\n".join(str(message["content"]) for message in session.system_messages)


def _described(session: ChatSession) -> bool:
    """Whether the prompt carries the web search pattern and policy: both, or neither."""
    prompt = _prompt(session)
    pattern, policy = "web_search(query=" in prompt, "Web Search Policy" in prompt
    assert pattern is policy
    assert ("web_search" in prompt) is pattern
    return pattern


@pytest.mark.parametrize(("native", "backend"), CASES)
def test_the_prompt_names_web_search_only_while_requests_send_it(
    tmp_db, native: bool, backend: bool
) -> None:
    session, _provider = _session(native, backend)

    available = native or backend
    assert _sent(session) is available
    assert _described(session) is available
    # The patterns of the tools that are always sent stay either way.
    assert "TOOL PATTERNS" in _prompt(session)
    assert "read_file" in _prompt(session)


@pytest.mark.parametrize(("native", "backend"), CASES)
def test_a_task_agents_request_follows_the_same_answer(tmp_db, native: bool, backend: bool) -> None:
    """The agent's tool list is gated where it is built, and its identity prompt is the
    session's, so both follow the answer the session's own request follows."""
    session, provider = _session(native, backend)

    session._exec_task({"call_id": "task-1", "prompt": "look it up"})

    [request] = provider.create_streaming.call_args_list
    available = native or backend
    assert ("web_search" in _names(request.kwargs["tools"])) is available
    assert ("Web Search Policy" in json.dumps(request.kwargs["messages"])) is available


def test_a_backend_configured_later_reaches_the_workstream_when_it_is_rehydrated(tmp_db) -> None:
    """The decision is made when the session is created. A backend configured afterwards
    changes neither the prompt nor the tool list, even where the prompt is composed again for
    another reason, until the workstream is rehydrated."""
    session, _provider = _session(native=False, backend=False)

    with _searxng(SEARXNG):
        assert session._search_backend_configured()
        assert not _sent(session)
        assert session._init_system_messages()
        assert not _described(session)

        session.rehydrate()

        assert _sent(session)
        assert _described(session)


def test_a_backend_that_goes_away_stays_offered_until_the_workstream_is_rehydrated(
    tmp_db,
) -> None:
    """A backend removed afterwards leaves the tool described and sent, so the two still
    agree. A search then reaches the tool, which says there is no backend: the call is not
    refused as a tool the request did not offer, and the operator is shown no error."""
    session, _provider = _session(native=False, backend=True)
    ui_errors: list[str] = []
    session.ui.on_error = ui_errors.append

    with _searxng(None):
        assert not session._search_backend_configured()
        assert _sent(session)
        assert session._init_system_messages()
        assert _described(session)
        item = prepare_call(session, _call("web_search", {"query": "turnstone"}))
        assert str(item["error"]).startswith(NO_BACKEND)
        assert ui_errors == []

        session.rehydrate()

        assert not _sent(session)
        assert not _described(session)


def _mcp_backend(*, connected: bool, auth_type: str | None = None) -> MagicMock:
    """An MCP client for a search server named ``srv`` that is, or is not yet, connected."""
    mcp = _mcp("mcp__srv__search") if connected else _mcp()
    mcp.server_names = ["srv"]
    mcp.server_auth_type.return_value = auth_type
    return mcp


@pytest.mark.parametrize("connected", [True, False], ids=["connected", "still-connecting"])
def test_an_mcp_search_backend_counts_while_its_server_is_still_connecting(
    tmp_db, connected: bool
) -> None:
    """A session created during startup, before the search server has connected, still gets
    the search its operator configured. Until the server is up, a search is answered by the
    tool itself."""
    session, _provider = _session(
        native=False,
        backend=False,
        web_search_backend="mcp:srv:search",
        mcp_client=_mcp_backend(connected=connected),
    )

    assert _sent(session)
    assert _described(session)
    assert bool(session._resolve_search_client()) is connected
    if not connected:
        item = prepare_call(session, _call("web_search", {"query": "turnstone"}))
        assert str(item["error"]).startswith(NO_BACKEND)


@pytest.mark.parametrize("auth_type", ["oauth_user", "oauth_obo"])
def test_an_mcp_server_with_per_user_sessions_is_no_search_backend(tmp_db, auth_type: str) -> None:
    """The node's search client has no user to act as, so such a server cannot serve it."""
    session, _provider = _session(
        native=False,
        backend=False,
        web_search_backend="mcp:srv:search",
        mcp_client=_mcp_backend(connected=False, auth_type=auth_type),
    )

    assert not _sent(session)
    assert not _described(session)


@pytest.mark.parametrize("backend", ["mcp:serch:search", "mcp::search", "mcp:srv:"])
def test_a_backend_name_that_points_at_no_configured_server_is_no_backend(
    tmp_db, backend: str
) -> None:
    """A server that is still connecting is one the node is configured with. A name with a
    typo, or with a part left empty, points at nothing that will ever connect, so the tool is
    not offered on the strength of it."""
    session, _provider = _session(
        native=False,
        backend=False,
        web_search_backend=backend,
        mcp_client=_mcp_backend(connected=False),
    )

    assert not _sent(session)
    assert not _described(session)


def test_a_lane_whose_provider_searches_follows_the_lane_not_the_decision(tmp_db) -> None:
    """Provider search is a fact of the model. A switch to a model that searches offers the
    tool at once, and a switch back withdraws it, with the backend decision unchanged."""
    session, _provider = _session(native=False, backend=False)
    assert not _sent(session) and not _described(session)

    replace_session_lane(session, capabilities=ModelCapabilities(supports_web_search=True))
    assert session._init_system_messages()
    assert _sent(session) and _described(session)

    replace_session_lane(session, capabilities=ModelCapabilities(supports_web_search=False))
    assert session._init_system_messages()
    assert not _sent(session) and not _described(session)
    assert session._search_backend_decided is False


def test_a_session_that_holds_no_web_search_asks_nothing_about_search(tmp_db) -> None:
    """A coordinator's tool list has no ``web_search``, so composing its prompt has nothing to
    gate and does not read the search settings: a session is not made to depend on settings
    for a tool it does not hold."""
    session = make_registered_session(
        kind=WorkstreamKind.COORDINATOR, coord_client=MagicMock(), user_id="search-user"
    )

    with patch.object(session, "_search_backend_settings") as settings:
        assert session._init_system_messages()

    settings.assert_not_called()
    assert session._search_backend_decided is None


def test_session_code_asks_one_place_whether_web_search_is_available() -> None:
    """Every gate reads ``_web_search_available``, and only it reads the provider's capability
    and the backend decision. A second reading added beside it could come to disagree with the
    others, and then the prompt would name a tool the request does not send, or the reverse."""
    scan = _Scan(
        {
            "supports_web_search",
            "_web_search_available",
            "_search_backend_decided",
            "_search_backend_configured",
        }
    )

    def in_session(name: str) -> set[tuple[str, str]]:
        return {where for where in scan.references[name] if where[0] == "core/session.py"}

    assert in_session("supports_web_search") == {
        ("core/session.py", "ChatSession._web_search_available")
    }
    assert scan.references["_web_search_available"] == {
        ("core/session.py", "ChatSession._without_unusable_tools"),
        ("core/session.py", "ChatSession._build_system_prefix_plan"),
        ("core/session.py", "ChatSession._run_agent_loop"),
        ("eval/core.py", "HeadlessSession._run_headless_loop"),
    }
    # The decision is made where the prompt is composed, dropped where a session is rehydrated,
    # and read in the one place.
    assert scan.references["_search_backend_decided"] == {
        ("core/session.py", "ChatSession.__init__"),
        ("core/session.py", "ChatSession._build_system_prefix_plan"),
        ("core/session.py", "ChatSession._resume"),
        ("core/session.py", "ChatSession._web_search_available"),
    }
    assert scan.references["_search_backend_configured"] == {
        ("core/session.py", "ChatSession._build_system_prefix_plan"),
        ("core/session.py", "ChatSession._web_search_available"),
    }
