"""``send_and_wait`` of both SDKs, against the node's real app.

Only the model is scripted. The TypeScript client runs from its sources in Node. Made-up events
would prove nothing here: the method once waited for one that this stream never sends.
"""

from __future__ import annotations

import asyncio
import functools
import json
import queue
import shutil
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
import pytest

from tests._session_helpers import fake_chat_stream
from tests._sse_recovery_server import RecoveryServer, bash_toolcall_script, final_text_script
from tests.conftest import _free_port
from turnstone.core.providers import ContextWindowExceededError
from turnstone.core.ratelimit import RateLimiter
from turnstone.core.session_ui_base import _ListenerQueue
from turnstone.sdk import AsyncTurnstoneServer, TurnstoneAPIError, TurnstoneServer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from turnstone.sdk import TurnResult

    Ask = Callable[..., Future[dict[str, Any]]]

_TIMEOUT_S = 15.0
_STREAM_ENDED = "The event stream ended before the turn did; read the answer from the history"
_STOPPED = "The turn stopped early; its answer may be incomplete"


def _answer(
    content: str = "",
    tools: Any = (),
    errors: Any = (),
    timed_out: bool = False,
    reasoning: str = "",
) -> dict[str, Any]:
    """What a client returned, in one shape for both languages."""
    return {
        "content": content,
        "reasoning": reasoning,
        "tools": [list(tool) for tool in tools],
        "errors": list(errors),
        "timed_out": timed_out,
    }


def _of(result: TurnResult) -> dict[str, Any]:
    return _answer(
        result.content, result.tool_results, result.errors, result.timed_out, result.reasoning
    )


def _python(url: str, token: str, ws_id: str, timeout: float) -> dict[str, Any]:
    async def ask() -> TurnResult:
        async with AsyncTurnstoneServer(url, token=token) as client:
            return await client.send_and_wait("hello", ws_id, timeout=timeout)

    return _of(asyncio.run(ask()))


def _python_sync(url: str, token: str, ws_id: str, timeout: float) -> dict[str, Any]:
    with TurnstoneServer(url, token=token) as client:
        return _of(client.send_and_wait("hello", ws_id, timeout=timeout))


# Node strips the types itself, but it looks for "./x.js" as named and can't strip the error class.
_TS_CLIENT = """
import { registerHooks } from "node:module";
registerHooks({
  resolve(name, context, next) {
    const source = context.parentURL?.endsWith(".ts") && name.startsWith("./");
    return next(source ? name.replace(/\\.js$/, ".ts") : name, context);
  },
  load(url, context, next) {
    if (!url.endsWith("/errors.ts")) return next(url, context);
    const source = "export class TurnstoneAPIError extends Error {}";
    return { format: "module", source, shortCircuit: true };
  },
});
const [sdk, baseUrl, token, wsId, timeout] = process.argv.slice(1);
const { TurnstoneServer } = await import(sdk);
const client = new TurnstoneServer({ baseUrl, token });
const r = await client.sendAndWait("hello", wsId, { timeout: Number(timeout) });
const tools = r.toolResults.map((tool) => [tool.name, tool.output]);
const { content, reasoning, errors, timedOut: timed_out } = r;
console.log(JSON.stringify({ content, reasoning, tools, errors, timed_out }));
"""


def _typescript(url: str, token: str, ws_id: str, timeout: float) -> dict[str, Any]:
    sdk = Path(__file__).parent.parent / "sdk" / "typescript" / "src" / "index.ts"
    args = [sdk.resolve().as_uri(), url, token, ws_id, str(timeout * 1000)]
    done = subprocess.run(
        ["node", "--input-type=module", "-e", _TS_CLIENT, *args], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


@functools.cache
def _node_runs_typescript() -> bool:
    if shutil.which("node") is None:
        return False
    probe = ["node", "-p", "process.features.typescript"]
    return subprocess.run(probe, capture_output=True, text=True).stdout.strip() == "strip"


@pytest.fixture
def node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[RecoveryServer]:
    # A stream notices that its client is gone only every 5 s, and the node's stop waits for that.
    def get(self: Any, block: bool = True, timeout: float | None = None) -> Any:
        return queue.Queue.get(self, block, 0.1)

    monkeypatch.setattr(_ListenerQueue, "get", get)
    server = RecoveryServer()
    yield server
    server.stop()


@pytest.fixture
def ask(node: RecoveryServer, request: pytest.FixtureRequest) -> Iterator[Ask]:
    """Starts a client's ``send_and_wait`` beside the case."""
    if request.param is _typescript and not _node_runs_typescript():
        pytest.skip("needs a Node that runs TypeScript")

    def start(ws_id: str, timeout: float = _TIMEOUT_S) -> Future[dict[str, Any]]:
        return pool.submit(request.param, node.base_url, node.token, ws_id, timeout)

    with ThreadPoolExecutor() as pool:
        yield start


both_sdks = pytest.mark.parametrize(
    "ask", [_python, _typescript], ids=["python", "typescript"], indirect=True
)
every_client = pytest.mark.parametrize(
    "ask",
    [_python, _python_sync, _typescript],
    ids=["python", "python-sync", "typescript"],
    indirect=True,
)


def _wait_until(condition: Callable[[], Any]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def _wait_queued(node: RecoveryServer, ws_id: str) -> None:
    _wait_until(lambda: node.get_ws(ws_id).session._queued_messages)


def _text_after(gate: threading.Event, content: str) -> Iterator[Any]:
    gate.wait(_TIMEOUT_S)
    yield from fake_chat_stream(content=content)


def _model_failure(gate: threading.Event | None = None) -> Iterator[Any]:
    if gate is not None:
        gate.wait(_TIMEOUT_S)
    raise RuntimeError("model is down")
    yield


def _breaks(content: str, reasoning: str, error: Exception) -> Iterator[Any]:
    """A model call that ends in the middle. The node asks again and keeps nothing of it."""
    yield from fake_chat_stream(content=content, reasoning_content=reasoning)[:-2]
    raise error


@every_client
def test_returns_the_answer(node: RecoveryServer, ask: Ask) -> None:
    ws_id = node.create_workstream(final_text_script("the answer"))

    assert ask(ws_id).result() == _answer("the answer")


@both_sdks
def test_waits_through_a_tool_call_that_needs_approval(node: RecoveryServer, ask: Ask) -> None:
    ws_id = node.create_workstream(
        bash_toolcall_script("c1", "echo approved"), final_text_script("done")
    )
    node.get_ws(ws_id).ui.auto_approve = False
    waiting = ask(ws_id)
    _wait_until(lambda: node.ws_state(ws_id) == "attention")
    time.sleep(0.3)
    returned_early = waiting.done()

    with TurnstoneServer(node.base_url, token=node.token) as somebody:
        # The remark is a user row of its own, and the turn goes on with it.
        somebody.approve(ws_id=ws_id, feedback="be quick")

    assert not returned_early
    assert waiting.result() == _answer("done", tools=[("bash", "approved")])


@both_sdks
def test_a_failed_turn_returns_its_error(node: RecoveryServer, ask: Ask) -> None:
    ws_id = node.create_workstream(_model_failure())

    assert ask(ws_id).result() == _answer(errors=["RuntimeError: model is down"])


@both_sdks
def test_nothing_from_before_the_message_counts(node: RecoveryServer, ask: Ask) -> None:
    """A connect repeats the last state, here ``error``, and the message that led to it."""
    ws_id = node.create_workstream(_model_failure(), final_text_script("better now"))
    node.send(ws_id, "first")
    node.wait_turn(ws_id)

    assert ask(ws_id).result() == _answer("better now")


@both_sdks
def test_queued_behind_a_running_turn(node: RecoveryServer, ask: Ask) -> None:
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "first"), final_text_script("second"))
    node.send(ws_id, "first")
    waiting = ask(ws_id)
    _wait_queued(node, ws_id)

    gate.set()

    assert waiting.result() == _answer("second")


@both_sdks
def test_taken_up_between_two_steps_of_a_running_turn(
    node: RecoveryServer, ask: Ask, tmp_path: Path
) -> None:
    go = tmp_path / "go"
    ws_id = node.create_workstream(
        bash_toolcall_script("c1", f"until [ -e '{go}' ]; do sleep 0.05; done; echo first"),
        bash_toolcall_script("c2", "echo second"),
        final_text_script("both done"),
    )
    node.send(ws_id, "first")
    waiting = ask(ws_id)
    _wait_queued(node, ws_id)

    go.touch()

    # The first command ran before the agent had the message.
    assert waiting.result() == _answer("both done", tools=[("bash", "second")])


@both_sdks
@pytest.mark.parametrize("fails", [False, True], ids=["answered", "failed"])
def test_somebody_elses_message_waits_behind(node: RecoveryServer, ask: Ask, fails: bool) -> None:
    """The run goes on to it without going idle, and a failure is reported after its row."""
    gate = threading.Event()
    mine = _model_failure(gate) if fails else _text_after(gate, "mine")
    ws_id = node.create_workstream(mine, final_text_script("theirs"))
    waiting = ask(ws_id)
    _wait_until(lambda: node.ws_state(ws_id) == "thinking")
    node.send(ws_id, "from somebody else")

    gate.set()

    failed = _answer(errors=["RuntimeError: model is down"])
    assert waiting.result() == (failed if fails else _answer("mine"))


@both_sdks
def test_a_pause_to_compact_is_not_the_end(node: RecoveryServer, ask: Ask) -> None:
    """The node then adds a user row of its own, and the turn goes on."""
    nearly_full = 27_500  # tokens, of 32768
    ws_id = node.create_workstream(
        {**bash_toolcall_script("c1", "echo one"), "prompt_tokens": nearly_full},
        {**final_text_script("Pausing here. "), "prompt_tokens": nearly_full},
        final_text_script("A summary."),
        final_text_script("Now it is finished."),
    )

    expected = _answer("Pausing here. Now it is finished.", tools=[("bash", "one")])
    assert ask(ws_id).result() == expected


@both_sdks
@pytest.mark.parametrize(
    ("error", "summary"),
    [
        (httpx2.ReadError("connection reset"), []),
        (ContextWindowExceededError("window full"), [final_text_script("A summary.")]),
    ],
    ids=["connection-broken", "window-full"],
)
def test_only_the_last_attempt_at_a_step_counts(
    node: RecoveryServer, ask: Ask, error: Exception, summary: list[Any]
) -> None:
    ws_id = node.create_workstream(
        {**bash_toolcall_script("c1", "echo one"), "content": "I will look. "},
        _breaks("The total is 41, and the rest ", "A wrong idea.", error),
        *summary,
        {**final_text_script("The total is 42."), "reasoning_content": "A better idea."},
    )
    node.get_ws(ws_id).session._RETRY_BASE_DELAY = 0

    expected = _answer(
        "I will look. The total is 42.", tools=[("bash", "one")], reasoning="A better idea."
    )
    assert ask(ws_id).result() == expected


@both_sdks
def test_the_last_attempt_can_be_a_tool_call_without_text(node: RecoveryServer, ask: Ask) -> None:
    lost = httpx2.ReadError("connection reset")
    ws_id = node.create_workstream(
        _breaks("The total is 41, and the rest ", "A wrong idea.", lost),
        bash_toolcall_script("c1", "echo one"),
        final_text_script("The total is 42."),
    )
    node.get_ws(ws_id).session._RETRY_BASE_DELAY = 0

    assert ask(ws_id).result() == _answer("The total is 42.", tools=[("bash", "one")])


@both_sdks
def test_the_stream_is_open_before_the_message_goes_out(
    node: RecoveryServer, ask: Ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow lookup at the connect must not cost the beginning of the turn."""
    ws_id = node.create_workstream(final_text_script("the answer"))
    session = node.get_ws(ws_id).session
    monkeypatch.setattr(session, "project_name_for_principal", lambda _: time.sleep(0.5))

    assert ask(ws_id).result() == _answer("the answer")


@both_sdks
@pytest.mark.parametrize("how", ["workstream-closed", "connection-broken"])
def test_a_stream_that_ends_early_is_an_error(node: RecoveryServer, ask: Ask, how: str) -> None:
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "too late"))
    waiting = ask(ws_id)
    _wait_until(lambda: node.ws_state(ws_id) == "thinking")

    if how == "connection-broken":
        node.stop(hard=True)
    else:
        with TurnstoneServer(node.base_url, token=node.token) as somebody:
            somebody.close_workstream(ws_id)
    answer = waiting.result()
    gate.set()

    assert answer == _answer(errors=[_STREAM_ENDED])


@both_sdks
@pytest.mark.parametrize("another_waits", [False, True])
@pytest.mark.parametrize("while_", ["thinking", "attention"])
def test_a_stopped_turn_is_an_error(
    node: RecoveryServer,
    ask: Ask,
    while_: str,
    another_waits: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the node sends ``cancelled``, it closes the model's stream and stores the judge's
    verdicts. The run can be idle by then, and another message taken into the conversation."""
    gate = threading.Event()
    run = {"thinking": _text_after(gate, "late"), "attention": bash_toolcall_script("c1", "ls")}
    ws_id = node.create_workstream(run[while_])
    ui = node.get_ws(ws_id).ui
    ui.auto_approve = False
    enqueue = ui._enqueue
    idle = threading.Event()

    def enqueue_cancelled_last(event: dict[str, Any]) -> Any:
        if event["type"] == "cancelled":
            idle.wait(_TIMEOUT_S)
        event_id = enqueue(event)
        if event.get("state") == "idle":
            idle.set()
        return event_id

    monkeypatch.setattr(ui, "_enqueue", enqueue_cancelled_last)
    waiting = ask(ws_id)
    _wait_until(lambda: node.ws_state(ws_id) == while_)
    if another_waits:
        node.send(ws_id, "from somebody else")

    threading.Timer(0.2, gate.set).start()
    with TurnstoneServer(node.base_url, token=node.token) as somebody:
        somebody.cancel(ws_id)

    assert waiting.result()["errors"] == [_STOPPED]


@both_sdks
def test_a_message_behind_a_stopped_turn_gets_no_answer(node: RecoveryServer, ask: Ask) -> None:
    """The node takes it into the conversation, and goes idle."""
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "first"), final_text_script("never"))
    node.send(ws_id, "first")
    waiting = ask(ws_id)
    _wait_queued(node, ws_id)

    with TurnstoneServer(node.base_url, token=node.token) as somebody:
        somebody.cancel(ws_id)
    gate.set()

    assert waiting.result() == _answer(errors=[_STOPPED])


@both_sdks
def test_a_forced_stop_of_a_command_is_an_error(
    node: RecoveryServer, ask: Ask, tmp_path: Path
) -> None:
    """The node says nothing about it, but the model didn't have the last word."""
    started = tmp_path / "started"
    ws_id = node.create_workstream(bash_toolcall_script("c1", f"touch '{started}'; sleep 20"))
    waiting = ask(ws_id)
    _wait_until(started.exists)

    with TurnstoneServer(node.base_url, token=node.token) as somebody:
        somebody.cancel(ws_id, force=True)

    assert waiting.result()["errors"] == [_STOPPED]


@both_sdks
def test_a_forced_stop_of_the_model_is_an_error(node: RecoveryServer, ask: Ask) -> None:
    """The node says nothing about this one either, but the model didn't finish."""
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "late"))
    waiting = ask(ws_id)
    _wait_until(lambda: node.model_call_count(ws_id) == 1)

    with TurnstoneServer(node.base_url, token=node.token) as somebody:
        somebody.cancel(ws_id, force=True)
    answer = waiting.result()
    gate.set()

    assert answer == _answer(errors=[_STOPPED])


@both_sdks
def test_a_run_that_goes_idle_from_its_tools_has_no_answer(
    node: RecoveryServer, ask: Ask, tmp_path: Path
) -> None:
    """A limit on the steps of a turn would end it like this."""
    started = tmp_path / "started"
    ws_id = node.create_workstream(bash_toolcall_script("c1", f"touch '{started}'; sleep 20"))
    waiting = ask(ws_id)
    _wait_until(started.exists)

    node.emit_idle_edge(ws_id)

    assert waiting.result()["errors"] == [_STOPPED]


@both_sdks
def test_a_message_the_node_refuses(node: RecoveryServer, ask: Ask) -> None:
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "first"))
    for n in range(11):  # one that runs and ten that wait
        node.send(ws_id, f"message {n}")

    answer = ask(ws_id).result()
    gate.set()

    assert answer == _answer(errors=["The message was not taken: queue_full"])


@both_sdks
def test_says_timed_out_when_it_did(node: RecoveryServer, ask: Ask) -> None:
    gate = threading.Event()
    ws_id = node.create_workstream(_text_after(gate, "too late"))

    answer = ask(ws_id, timeout=1.0).result()
    gate.set()

    assert answer == _answer(timed_out=True)


class _RefusesStreams(RateLimiter):
    """The node's limiter with nothing left, for the event stream alone."""

    def check(self, key: str, path: str) -> tuple[bool, float]:
        return not path.endswith("/events"), 1.0


@both_sdks
def test_nothing_is_sent_if_the_stream_is_refused(node: RecoveryServer, ask: Ask) -> None:
    ws_id = node.create_workstream(final_text_script("the answer"))
    node._app.state.rate_limiter = _RefusesStreams(enabled=True)

    with pytest.raises((TurnstoneAPIError, AssertionError), match="429"):
        ask(ws_id).result()

    # The node sets it before it answers a send.
    assert node.get_ws(ws_id).worker_thread is None


class _EndsStreams(BaseHTTPRequestHandler):
    """A server that ends an event stream before its first event."""

    sent: list[str] = []

    def do_GET(self) -> None:
        self._answer("text/event-stream", b"")

    def do_POST(self) -> None:
        self.sent.append(self.path)
        self._answer("application/json", b'{"status": "ok"}')

    def _answer(self, kind: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.mark.parametrize("client", [_python, _typescript], ids=["python", "typescript"])
def test_nothing_is_sent_if_the_stream_ends_at_once(client: Callable[..., dict[str, Any]]) -> None:
    if client is _typescript and not _node_runs_typescript():
        pytest.skip("needs a Node that runs TypeScript")
    with ThreadingHTTPServer(("127.0.0.1", 0), _EndsStreams) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        answer = client(f"http://127.0.0.1:{server.server_port}", "", "w1", _TIMEOUT_S)
        server.shutdown()

    assert answer == _answer(errors=["The event stream ended before the message was sent"])
    assert _EndsStreams.sent == []


def test_a_node_that_is_down_raises() -> None:
    with pytest.raises(httpx2.ConnectError):
        _python(f"http://127.0.0.1:{_free_port()}", "", "w1", _TIMEOUT_S)


def test_an_unknown_workstream_raises(node: RecoveryServer) -> None:
    with pytest.raises(TurnstoneAPIError, match="Workstream not found"):
        _python(node.base_url, node.token, "f" * 32, _TIMEOUT_S)
