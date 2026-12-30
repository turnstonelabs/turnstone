"""A node that runs sub-agents, for the suites that need one whole.

The manager, the adapter, the UIs, the sessions, the tools and the routes are the real ones, over
the selected storage backend.  Only the model is a stand-in: a script answers each request.
"""

from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import mcp.types as mcp_types
import sqlalchemy as sa
from starlette.testclient import TestClient

from tests._session_helpers import fake_chat_stream
from tests._sub_agents import PATIENCE
from turnstone import server
from turnstone.core import model_registry, providers, sub_agents
from turnstone.core.adapters.interactive_adapter import InteractiveAdapter
from turnstone.core.auth import JWT_AUD_SERVER, create_jwt
from turnstone.core.config_store import ConfigStore
from turnstone.core.judge import JudgeConfig
from turnstone.core.model_registry import ModelConfig, ModelRegistry
from turnstone.core.model_turn import (
    resolve_effort_setting,
    resolve_model_binding,
    resolve_temperature_setting,
)
from turnstone.core.personas import snapshot_from_persona
from turnstone.core.session import ChatSession
from turnstone.core.session_manager import SessionManager
from turnstone.core.storage._schema import intent_verdicts, usage_events, workstreams
from turnstone.prompts import ClientType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    import pytest

    from turnstone.core.personas import PersonaSnapshot
    from turnstone.core.workstream import Workstream

SECRET = "sub-agent-node-test-secret-of-32-chars!"


def wait_for[T](look: Callable[[], T], timeout: float = PATIENCE) -> T:
    """What *look* returns once that is true, or its last answer after *timeout* seconds."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if seen := look():
            return seen
        time.sleep(0.002)
    return look()


def lines(text: str, *words: str) -> list[str]:
    """The lines of *text* that hold all of *words*.

    For what an account says of a call, whose wording is the child report's.
    """
    return [line for line in text.splitlines() if all(word in line for word in words)]


# -- The stand-in model --------------------------------------------------------------------------


@dataclass(frozen=True)
class Reply:
    """What the stand-in model answers: text, tool calls, or both."""

    text: str = ""
    calls: tuple[tuple[str, dict[str, Any]], ...] = ()
    finish: str = ""
    prompt_tokens: int = 10
    # Numbered from ``call_0`` in every reply, as some servers do.
    ids: tuple[str, ...] = ()


def call(name: str, /, text: str = "", **arguments: Any) -> Reply:
    """A reply that calls one tool."""
    return Reply(text, ((name, arguments),))


def calls(*wanted: tuple[str, dict[str, Any]]) -> Reply:
    """A reply that calls several tools at once."""
    return Reply(calls=wanted)


def hand_on(*prompts: str, **arguments: Any) -> Reply:
    """A reply that starts a sub-agent for each of *prompts*."""
    return Reply(calls=tuple(("task_agent", {"prompt": prompt, **arguments}) for prompt in prompts))


@dataclass(frozen=True)
class Hang:
    """A request that isn't answered before *until* is set.

    Closing its stream ends it, as a Stop does.  A *deaf* one hangs on all the same.
    """

    until: threading.Event
    then: Reply = field(default_factory=lambda: Reply("too late"))
    deaf: bool = False


@dataclass(frozen=True)
class Asked:
    """One request to the stand-in model."""

    model: str
    messages: list[dict[str, Any]]
    tools: tuple[str, ...]
    options: dict[str, Any]

    @staticmethod
    def _text(message: dict[str, Any]) -> str:
        content = message.get("content") or ""
        if isinstance(content, str):
            return content
        return "".join(part.get("text", "") for part in content)

    def _texts(self, *roles: str) -> list[str]:
        return [self._text(m) for m in self.messages if m["role"] in roles]

    @property
    def system(self) -> str:
        return "\n".join(self._texts("system", "developer"))

    @property
    def users(self) -> list[str]:
        return self._texts("user")

    @property
    def prompt(self) -> str:
        """What the conversation began with, after the guidance of a skill if it has one."""
        guidance = "The following is the guidance for your active skill"
        return next((text for text in self.users if not text.startswith(guidance)), "")

    @property
    def results(self) -> list[str]:
        """The tool results it holds, oldest first."""
        return self._texts("tool")

    @property
    def last_result(self) -> str:
        """Its last tool result, without the line that says when it arrived."""
        return self.results[-1].rsplit("\n\n[received ", 1)[0]

    @property
    def replies(self) -> int:
        """How many replies the model has already given in this conversation."""
        return sum(m["role"] == "assistant" for m in self.messages)


#: A judge's answer that leaves the decision to a person.
DOUBTFUL = Reply(
    json.dumps({"recommendation": "review", "risk_level": "medium", "confidence": 0.9})
)

type Answer = Reply | Hang | str | Exception
type Script = Callable[[Asked], Answer]


def by_prompt(
    plans: Mapping[str, Sequence[Answer | Script]], otherwise: Answer | None = None
) -> Script:
    """A script with one plan per conversation, found by a word in its first message.

    A plan is the conversation's replies in order; its last one repeats.
    """

    def answer(asked: Asked) -> Answer:
        for word, plan in plans.items():
            if word in asked.prompt:
                step = plan[min(asked.replies, len(plan) - 1)]
                return step if isinstance(step, (Reply, Hang, str, Exception)) else step(asked)
        if otherwise is None:
            raise AssertionError(f"no plan for a conversation that begins {asked.prompt[:80]!r}")
        return otherwise

    return answer


class _Stream:
    """The chunks of one reply, which a Stop closes like the SDK's own stream."""

    def __init__(self, answer: Reply | Hang, over: threading.Event) -> None:
        self._answer = answer
        self._closed = threading.Event()
        self._over = over

    def close(self) -> None:
        self._closed.set()

    def __iter__(self) -> Iterator[Any]:
        reply = self._answer
        if isinstance(reply, Hang):
            while not reply.until.wait(0.005):
                if self._over.is_set() or (self._closed.is_set() and not reply.deaf):
                    raise RuntimeError("the stream was closed")
            reply = reply.then
        yield from fake_chat_stream(
            content=reply.text or None,
            tool_calls=[
                {
                    "id": reply.ids[n] if reply.ids else f"call_{n}",
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
                for n, (name, arguments) in enumerate(reply.calls)
            ],
            finish_reason=reply.finish or ("tool_calls" if reply.calls else "stop"),
            prompt_tokens=reply.prompt_tokens,
        )


class StandInModel:
    """The one backend behind every alias of the node's registry."""

    def __init__(self) -> None:
        self.script: Script = lambda asked: "ok"
        self.asked: list[Asked] = []
        #: What a judge asked it.  Those requests are answered with *verdict*, not by the script.
        self.judged: list[Asked] = []
        self.verdict: Answer = DOUBTFUL
        #: Ends every request that still hangs.
        self.over = threading.Event()
        self._lock = threading.Lock()

    def create(self, **request: Any) -> _Stream:
        asked = Asked(
            model=request["model"],
            messages=request["messages"],
            tools=tuple(t["function"]["name"] for t in request.get("tools") or ()),
            options={k: v for k, v in request.items() if k not in ("model", "messages", "tools")},
        )
        judge = asked.system.startswith(
            ("You are an intent validation judge", "You are a security evaluator")
        )
        with self._lock:
            (self.judged if judge else self.asked).append(asked)
        answer = self.verdict if judge else self.script(asked)
        if isinstance(answer, Exception):
            raise answer
        return _Stream(Reply(answer) if isinstance(answer, str) else answer, self.over)

    def client(self, *_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)),
            close=lambda: None,
        )

    def of(self, word: str) -> list[Asked]:
        """The requests of the conversation whose first message holds *word*."""
        return [asked for asked in self.asked if word in asked.prompt]


def mcp_client() -> Any:
    """An MCP client with one connected server that offers ``mcp__docs__read``."""
    tool, client = "mcp__docs__read", MagicMock()
    client.get_tools.return_value = [
        {
            "type": "function",
            "function": {
                "name": tool,
                "description": "Read the docs.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    client.get_resources.return_value = []
    client.get_prompts.return_value = []
    client.is_mcp_tool.side_effect = lambda name, *_args, **_kwargs: name == tool
    client.is_mcp_prompt.return_value = False
    client.call_tool_sync.return_value = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="from the docs")]
    )
    return client


# -- The node ------------------------------------------------------------------------------------


def headers(user_id: str = "alice") -> dict[str, str]:
    token = create_jwt(
        user_id=user_id,
        scopes=frozenset({"read", "write", "approve"}),
        permissions=frozenset(
            {
                "tools.approve",
                "workstreams.create",
                "workstreams.close",
                "conversation.modify",
                # Trusted-team harness: the flag is granted explicitly (never
                # implied) so tests exercise the sub-agent rules, not the
                # exclusive-mode unfiled-workstream gate.
                "workstreams.view_all",
            }
        ),
        source="test",
        secret=SECRET,
        audience=JWT_AUD_SERVER,
    )
    return {"Authorization": f"Bearer {token}"}


class _StopWait(float):
    """How long a stopped call waits: divided by its level, *early* on one and long on the others."""

    level, early = 0, 0.0

    def __truediv__(self, level: float) -> float:
        return self.early if level == self.level else PATIENCE


def wait_longer(monkeypatch: pytest.MonkeyPatch, *, but_on: int = 0, only: float = 0.3) -> None:
    """Let a stopped call wait until its sub-agent is over, however slow this machine is.

    A sub-agent that takes longer than the 0.3 seconds it has is accounted for as UNKNOWN.  Where
    one hangs, *but_on* is its level, and the call that runs it gives up after *only* seconds.
    """
    wait = _StopWait()
    wait.level, wait.early = but_on, only
    monkeypatch.setattr(sub_agents, "_STOP_WAIT_SECONDS", wait)


@contextlib.contextmanager
def nodes(storage: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Node]]:
    """What makes a :class:`Node` with the options it is called with, and closes it at the end.

    None of its threads may have died of an exception by then.
    """
    wait_longer(monkeypatch)
    died: list[Any] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: died.append(args.exc_value))
    made: list[Node] = []

    def make(**options: Any) -> Node:
        made.append(Node(storage, monkeypatch, **options))
        return made[-1]

    yield make
    for node in made:
        node.close()
    assert not died


class Node:
    """One node: its manager, its app, and the model that all its sessions talk to."""

    def __init__(
        self,
        storage: Any,
        monkeypatch: pytest.MonkeyPatch,
        *,
        settings: Mapping[str, Any] | None = None,
        max_active: int = 50,
        models: Mapping[str, Mapping[str, Any]] | None = None,
        context_window: int = 131_072,
        mcp_client: Any = None,
        watch_runner: Any = None,
    ) -> None:
        self._threads_before = set(threading.enumerate())
        self._is_down = False
        self.storage = storage
        self.model = StandInModel()
        monkeypatch.setattr(model_registry, "create_client", self.model.client)
        monkeypatch.setattr(providers, "create_client", self.model.client)
        self.settings = ConfigStore(storage)
        for key, value in {"judge.enabled": False, **(settings or {})}.items():
            self.settings.set(key, value, changed_by="test")
        self.registry = ModelRegistry(
            models={
                alias: ModelConfig(
                    **{
                        "alias": alias,
                        "base_url": "http://model.example/v1",
                        "api_key": "k",
                        "model": f"{alias}-model",
                        "provider": "openai-compatible",
                        "context_window": context_window,
                        **options,
                    }
                )
                for alias, options in {"main": {}, **(models or {})}.items()
            },
            default="main",
        )
        self.mcp_client = mcp_client
        self.watch_runner = watch_runner
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.adapter = InteractiveAdapter(
            global_queue=self.events,
            ui_factory=server.workstream_ui,
            session_factory=self._session,
        )
        self.manager = SessionManager(
            self.adapter,
            storage=storage,
            max_active=max_active,
            node_id="node-a",
            event_emitter=self.adapter,
            model_validator=self.registry.has_alias,
            default_alias_reader=lambda: self.registry.effective_default(self.settings),
        )
        self.adapter.attach(self.manager)
        monkeypatch.setattr(server.WebUI, "_workstream_mgr", self.manager)
        monkeypatch.setattr(server.WebUI, "_global_queue", self.events)
        self.app = server.create_app(
            workstreams=self.manager,
            global_queue=self.events,
            global_listeners=[],
            global_listeners_lock=threading.Lock(),
            skip_permissions=False,
            jwt_secret=SECRET,
            auth_storage=storage,
            registry=self.registry,
            config_store=self.settings,
            node_id="node-a",
            watch_runner=watch_runner,
        )
        self.client = TestClient(self.app)

    def _session(
        self,
        ui: Any,
        model_alias: str | None = None,
        ws_id: str | None = None,
        *,
        judge_model: str | None = None,
        client_type: str = "",
        **options: Any,
    ) -> ChatSession:
        """The node's own factory, without what no test here reads."""
        get = self.settings.get
        binding = resolve_model_binding(
            self.registry,
            model_alias or self.registry.effective_default(self.settings),
            config_store=self.settings,
        )
        config = binding.config
        assert config is not None
        return ChatSession(
            client=binding.lane.client,
            model=binding.lane.model,
            ui=ui,
            instructions=get("session.instructions") or None,
            temperature=resolve_temperature_setting(config, self.settings),
            max_tokens=config.max_tokens or get("model.max_tokens"),
            tool_timeout=get("tools.timeout"),
            reasoning_effort=resolve_effort_setting(config, self.settings),
            context_window=config.context_window,
            compact_max_tokens=get("session.compact_max_tokens"),
            auto_compact_pct=get("session.auto_compact_pct"),
            agent_max_turns=get("tools.agent_max_turns"),
            tool_truncation=get("tools.truncation"),
            mcp_client=self.mcp_client,
            registry=self.registry,
            model_alias=binding.lane.alias,
            registry_generation=binding.registry_generation,
            model_binding=binding,
            node_id="node-a",
            ws_id=ws_id,
            judge_config=JudgeConfig(enabled=get("judge.enabled"), model=get("judge.model")),
            workstream_judge_model=judge_model or "",
            user_id=ui._user_id,
            config_store=self.settings,
            client_type=ClientType(client_type or "web"),
            **options,
        )

    # -- what a person does ----------------------------------------------------

    def persona(
        self,
        name: str,
        tools: Iterable[str] | None = None,
        *,
        mcp: bool = True,
        memory: bool = True,
    ) -> PersonaSnapshot:
        """Create a persona, with every tool unless *tools* are named."""
        self.storage.create_persona(
            {
                "persona_id": name,
                "name": name,
                "base_prompt": f"You are the {name}.",
                "tool_allowlist": None if tools is None else list(tools),
                "mcp_enabled": mcp,
                "memory_enabled": memory,
                "applies_to_kinds": ["interactive"],
            }
        )
        return snapshot_from_persona(self.storage.get_persona_by_name(name))

    def chat(
        self,
        name: str = "the chat",
        *,
        user_id: str = "alice",
        persona: PersonaSnapshot | None = None,
        approve: bool | Iterable[str] = (),
        **options: Any,
    ) -> Workstream:
        """A conversation.  *approve* is ``True`` for everything, or the tools it runs unasked."""
        stamp = {"persona": persona.name, "persona_snapshot": persona} if persona else {}
        ws = self.manager.create(user_id=user_id, name=name, **stamp, **options)
        ws.session._title_generated = True  # no request besides those of the script
        if approve is True:
            ws.ui.auto_approve = True
        else:
            ws.ui.auto_approve_tools = {"task_agent", *approve}
        return ws

    def post(
        self, ws: Workstream | str, verb: str, body: Any = None, *, user_id: str = "alice"
    ) -> Any:
        ws_id = ws if isinstance(ws, str) else ws.id
        return self.client.post(
            f"/v1/api/workstreams/{ws_id}/{verb}", json=body or {}, headers=headers(user_id)
        )

    def get(self, ws: Workstream | str, what: str = "", *, user_id: str = "alice") -> Any:
        ws_id = ws if isinstance(ws, str) else ws.id
        path = f"/v1/api/workstreams/{ws_id}" + (f"/{what}" if what else "")
        return self.client.get(path, headers=headers(user_id))

    def send(self, ws: Workstream, message: str = "go", *, user_id: str = "alice") -> None:
        """Send *message* and come back at once."""
        response = self.post(ws, "send", {"message": message}, user_id=user_id)
        assert response.status_code == 200, response.text

    def ask(self, ws: Workstream, message: str = "go") -> str:
        """Send *message*, wait for the turn to end, and return the conversation's last words."""
        self.send(ws, message)
        self.finish(ws)
        return self.last(ws)

    def end(self, ws: Workstream, verb: str) -> None:
        """Close or delete *ws*, which the node refuses while a turn there takes its time to end."""
        assert wait_for(lambda: self.post(ws, verb).status_code == 200)

    def finish(self, ws: Workstream, *, timeout: float = PATIENCE) -> None:
        """Wait until no turn runs in *ws*."""
        worker = ws.worker_thread
        if worker is not None:
            worker.join(timeout)
            assert not worker.is_alive(), f"{ws.name} still works after {timeout} s"

    def approve(self, ws: Workstream, card: dict[str, Any], **body: Any) -> Any:
        """Answer *card* where it shows in *ws*, with "yes" unless *body* says otherwise."""
        return self.post(ws, "approve", {"approved": True, "cycle_id": card["cycle_id"], **body})

    # -- what there is to see --------------------------------------------------

    def cards(self, ws: Workstream) -> list[dict[str, Any]]:
        """The questions that wait in *ws*, once there is one."""
        found: list[dict[str, Any]] = wait_for(ws.ui.pending_approval_cards)
        assert found, f"{ws.name} asks nothing"
        return found

    def dashboard(self) -> list[dict[str, Any]]:
        """The live conversations as the page lists them."""
        response = self.client.get("/v1/api/dashboard", headers=headers())
        listed: list[dict[str, Any]] = response.json()["workstreams"]
        return listed

    def below(self, ws: Workstream | str) -> list[Workstream]:
        """The running sub-agents of *ws*, once there is one."""
        ws_id = ws if isinstance(ws, str) else ws.id

        def running() -> list[Workstream]:
            return [
                w
                for w in self.manager.list_all(include_sub_agents=True)
                if w.is_sub_agent and w.parent_ws_id == ws_id
            ]

        found = wait_for(running)
        assert found, "it has no sub-agent"
        return found

    def sub_agents(self, ws: Workstream | str | None = None) -> list[dict[str, Any]]:
        """The rows of the sub-agents that *ws* has started, or of all, sorted by name."""
        query = (
            sa.select(workstreams)
            .where(workstreams.c.parent_call_id.is_not(None))
            .order_by(workstreams.c.name)
        )
        if ws is not None:
            ws_id = ws if isinstance(ws, str) else ws.id
            query = query.where(workstreams.c.parent_ws_id == ws_id)
        with self.storage._engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(query)]

    def decisions(self, tool: str) -> list[tuple[str, str, str, str]]:
        """What is stored of each call of *tool* that was judged: the workstream, the decision,
        who made it, and for whom the call ran."""
        table = intent_verdicts.c
        # The judging model has a row as well, which can come after the decision.
        query = sa.select(
            table.ws_id,
            table.user_decision,
            table.resolver_principal_id,
            table.execution_principal_id,
        ).where(table.func_name == tool, table.tier == "heuristic")
        with self.storage._engine.connect() as conn:
            return [tuple(row) for row in conn.execute(query)]

    def verdicts(self, tool: str) -> list[tuple[str, str]]:
        """What is stored of the calls of *tool* by who judged them, a rule, the model, or a rule
        in place of the model, and what each said."""
        table = intent_verdicts.c
        query = sa.select(table.tier, table.recommendation).where(table.func_name == tool)
        with self.storage._engine.connect() as conn:
            return sorted((tier, said) for tier, said in conn.execute(query))

    def users(self) -> dict[str, set[str]]:
        """Whom the tokens of each workstream are counted for."""
        found: dict[str, set[str]] = {}
        with self.storage._engine.connect() as conn:
            for ws_id, user in conn.execute(
                sa.select(usage_events.c.ws_id, usage_events.c.user_id)
            ):
                found.setdefault(ws_id, set()).add(user)
        return found

    def rows(self, ws: Workstream | str) -> list[dict[str, Any]]:
        """The stored messages of *ws*."""
        ws_id = ws if isinstance(ws, str) else ws.id
        loaded: list[dict[str, Any]] = self.storage.load_messages(ws_id, repair=False)
        return loaded

    def last(self, ws: Workstream | str) -> str:
        return str(self.rows(ws)[-1]["content"])

    def result(self, ws: Workstream | str) -> dict[str, Any]:
        """The last tool result stored in *ws*."""
        return next(row for row in reversed(self.rows(ws)) if row["role"] == "tool")

    def quiet(self, *left: Workstream) -> None:
        """Nothing runs, stays loaded or holds a place but the workstreams of *left*."""
        ids = {ws.id for ws in left}

        def others() -> list[str]:
            return [
                *(
                    f"loaded: {ws.name}"
                    for ws in self.manager.list_all(include_sub_agents=True)
                    if ws.id not in ids
                ),
                *(f"being made: {ws_id}" for ws_id in self.manager._pending_creates),
                *(
                    f"leased: {lease.ws_id}"
                    for lease in self.manager._lease_keeper.tracked()
                    if lease.ws_id not in ids
                ),
                *(f"thread: {t.name}" for t in threading.enumerate() if "sub-agent" in t.name),
                *(f"watched: {ws_id}" for ws_id in self._watched() if ws_id not in ids),
                # A turn that a forced Stop gave up ends a moment after the Stop.
                *(f"shown in {ws.name}" for ws in left if ws.ui._sub_agents),
                *(
                    f"a call still waits in {ws.name}"
                    for ws in left
                    if ws.session._parallel_model_cancel_scopes
                ),
            ]

        wait_for(lambda: not others())
        assert not (found := others()), found
        assert self.manager.sub_agent_count == 0

    def _watched(self) -> list[str]:
        """The workstreams that the node's watch runner tells what their watches find."""
        return list(self.watch_runner._dispatch_fns) if self.watch_runner else []

    def shut_down(self) -> None:
        """Go down as the node's lifespan does it."""
        loaded = [ws.session for ws in self.manager.list_all(include_sub_agents=True)]
        for session in loaded:
            session._background_shells.signal_all()
        for session in loaded:
            session.close()
        self.manager.release_leases()
        self._is_down = True

    def close(self) -> None:
        """End everything, whatever a failed test left running."""
        if self._is_down:
            return
        for ws in self.manager.list_all(include_sub_agents=True):
            ws.session.cancel()
        self.model.over.set()
        for ws in self.manager.list_all(include_sub_agents=True):
            self.finish(ws)
            wait_for(lambda ws=ws: self.manager.close(ws.id) or self.manager.get(ws.id) is None)
        self.quiet()
        self.client.close()
        # A judge or a title may still be on its way into the database.
        assert wait_for(lambda: set(threading.enumerate()) <= self._threads_before)
