"""What a sub-agent is given, what its call returns, and how many there can be.

End to end on one node (``_sub_agent_node.py``), where the model is a script.  Stop, close, delete
and the like are in ``test_sub_agent_endings.py``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from tests._session_helpers import log_has_field
from tests._sub_agent_node import (
    DOUBTFUL,
    Hang,
    Node,
    Reply,
    by_prompt,
    call,
    calls,
    hand_on,
    headers,
    lines,
    mcp_client,
    nodes,
    wait_for,
)
from tests._sub_agents import PATIENCE
from turnstone.core import session_worker
from turnstone.core.memory import save_structured_memory_strict
from turnstone.core.ratelimit import TokenBucket
from turnstone.core.session import ChatSession
from turnstone.core.session_manager import SessionManager
from turnstone.prompts import ClientType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from tests._sub_agent_node import Answer, Asked, Script
    from turnstone.core.trajectory import Turn
    from turnstone.core.workstream import Workstream

type MakeNode = Callable[..., Node]


def _without_refill(bucket: TokenBucket) -> bool:
    with bucket._lock:
        bucket.tokens -= 1
        return bucket.tokens >= 0


@pytest.fixture
def make_node(storage_backend: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[MakeNode]:
    with nodes(storage_backend, monkeypatch) as make:
        yield make


@pytest.fixture
def node(make_node: MakeNode) -> Node:
    return make_node()


def _one(node: Node, *steps: Answer | Script, **arguments: Any) -> None:
    """The conversation hands one part on, to C, which works through *steps*."""
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: the part", **arguments), lambda asked: f"got: {asked.last_result}"],
            "C:": steps or ("C's answer",),
        }
    )


def _given(node: Node, chat: Workstream, **arguments: Any) -> Asked:
    """The first request of a sub-agent that *chat* starts with *arguments*."""
    _one(node, **arguments)
    assert node.ask(chat) == "got: C's answer"
    return node.model.of("C:")[0]


# -- What it is given ----------------------------------------------------------------------------


def test_a_named_persona_brings_its_own_tools(node: Node) -> None:
    """Also those that the conversation lacks, and none of the conversation's others."""
    narrow = node.persona("narrow", ["task_agent", "read_file"], mcp=False, memory=False)
    node.persona("builder", ["bash", "write_file"])

    asked = _given(node, node.chat(persona=narrow), persona="builder")

    assert set(asked.tools) == {"bash", "bash_output", "kill_shell", "write_file"}
    assert "You are the builder." in asked.system
    assert "narrow" not in asked.system


def test_without_a_persona_it_gets_the_parents_whole(node: Node) -> None:
    """As the conversation holds it, whatever became of the persona since."""
    narrow = node.persona("narrow", ["task_agent", "read_file"], mcp=False, memory=False)
    chat = node.chat(persona=narrow)
    node.storage.update_persona("narrow", base_prompt="Changed.", tool_allowlist=["bash"])

    asked = _given(node, chat)

    assert set(asked.tools) == {"task_agent", "read_file"}
    assert "You are the narrow." in asked.system
    [row] = node.sub_agents(chat)
    config = node.storage.load_workstream_config(row["ws_id"])
    assert (config["persona"], config["persona_mcp"], config["persona_memory"]) == (
        "narrow",
        "0",
        "0",
    )


def test_a_parent_without_a_persona_gives_none(node: Node) -> None:
    chat = node.chat()

    asked = _given(node, chat)

    [parent, _] = node.model.of("go")
    assert asked.tools == parent.tools
    assert {"bash", "memory", "recall", "skills", "task_agent", "watch"} <= set(asked.tools)
    [row] = node.sub_agents(chat)
    assert "persona" not in node.storage.load_workstream_config(row["ws_id"])


@pytest.mark.parametrize("mcp", [True, False])
@pytest.mark.parametrize("memory", [True, False])
def test_mcp_and_memory_follow_the_persona(make_node: MakeNode, mcp: bool, memory: bool) -> None:
    node = make_node(mcp_client=mcp_client())
    save_structured_memory_strict("a_fact", "Known.", description="A fact", scope="global")
    node.persona("worker", mcp=mcp, memory=memory)

    asked = _given(node, node.chat(), persona="worker")

    assert ("mcp__docs__read" in asked.tools) is mcp
    assert ("memory" in asked.tools) is memory
    assert ("a_fact" in asked.system) is memory


def test_the_skill_runs_as_it_was_approved(node: Node) -> None:
    """Its text can be edited, or the skill deleted, while the question waits."""
    node.storage.create_prompt_template(
        "s1", "research", "general", "Read the sources twice.", "[]", "", "alice"
    )
    _one(node, skill="research")
    chat = node.chat()
    chat.ui.auto_approve_tools = set()
    node.send(chat)
    [card] = node.cards(chat)
    node.storage.update_prompt_template("s1", content="Skim them.")
    node.storage.delete_prompt_template("s1")
    node.approve(chat, card)
    node.finish(chat)

    [asked] = node.model.of("C:")
    assert "Read the sources twice." in str(asked.messages)
    assert "Skim them." not in str(asked.messages)
    [row] = node.sub_agents(chat)
    assert (row["skill_id"], row["skill_version"]) == ("s1", 1)


def test_the_conversations_own_skill_stays_with_it(node: Node) -> None:
    node.storage.create_prompt_template(
        "s1", "research", "general", "Read the sources twice.", "[]", "", "alice"
    )
    chat = node.chat()
    chat.session.set_skill("research")

    asked = _given(node, chat)

    assert "Read the sources twice." in str(node.model.of("go")[0].messages)
    assert "Read the sources twice." not in str(asked.messages) + asked.system


def test_a_named_persona_runs_as_the_card_showed_it(node: Node) -> None:
    """It can be edited while the question waits."""
    node.persona("reader", ["read_file"])
    _one(node, "C's answer", persona="reader")
    chat = node.chat()
    chat.ui.auto_approve_tools = set()
    node.send(chat)
    [card] = node.cards(chat)
    node.storage.update_persona("reader", tool_allowlist=["read_file", "bash"], base_prompt="New.")
    node.approve(chat, card)
    node.finish(chat)

    [asked] = node.model.of("C:")
    assert set(asked.tools) == {"read_file"}
    assert "You are the reader." in asked.system


def test_it_reads_the_conversations_live_instructions(node: Node) -> None:
    chat = node.chat()
    chat.session.instructions = "Answer in French."

    assert "Answer in French." in _given(node, chat).system


_FIVE = {alias: {} for alias in ("named", "set", "task", "agent")}


@pytest.mark.parametrize(
    ("gone", "expected"),
    [
        ((), "named"),
        (("named",), "set"),
        (("named", "set"), "task"),
        (("named", "set", "task"), "agent"),
        (("named", "set", "task", "agent"), "main"),
    ],
)
def test_the_model_is_chosen_in_this_order(
    make_node: MakeNode, gone: tuple[str, ...], expected: str
) -> None:
    """What the call names, the setting, the two of the config file, and the conversation's own.
    Never the node's default."""
    node = make_node(models={**_FIVE, "other": {}})
    if "set" not in gone:
        node.settings.set("model.task_alias", "set", changed_by="test")
    node.registry.task_model = None if "task" in gone else "task"
    node.registry.agent_model = None if "agent" in gone else "agent"
    chat = node.chat(model="main")
    node.settings.set("model.default_alias", "other", changed_by="test")

    asked = _given(node, chat, **({} if "named" in gone else {"model": "named"}))

    assert asked.model == f"{expected}-model"


@pytest.mark.parametrize(
    ("alias", "setting", "expected"),
    [
        ("main", "", ("high", 0.3)),  # the conversation's, as they are now
        ("main", "low", ("low", 0.3)),
        ("own", "", ("medium", 0.9)),  # another model has its own
        ("own", "low", ("low", 0.9)),
    ],
)
def test_effort_and_temperature_go_along_on_the_same_model(
    make_node: MakeNode, alias: str, setting: str, expected: tuple[str, float]
) -> None:
    capable = {"supports_reasoning_effort": True, "supports_temperature": True}
    node = make_node(
        models={
            "main": {"capabilities": capable},
            "own": {"capabilities": capable, "reasoning_effort": "medium", "temperature": 0.9},
        }
    )
    node.settings.set("model.task_effort", setting, changed_by="test")
    chat = node.chat()
    chat.session.reasoning_effort, chat.session.temperature = "high", 0.3
    _one(node, model=alias)
    node.ask(chat)

    [row] = node.sub_agents(chat)
    config = node.storage.load_workstream_config(row["ws_id"])
    assert (config["reasoning_effort"], float(config["temperature"])) == expected


def _split(node: Node, *lowest: Answer | Script, **arguments: Any) -> None:
    """C hands on too, to G, which works through *lowest*."""
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part", **arguments), lambda asked: f"P got: {asked.last_result}"],
            "C:": [hand_on("G: part", **arguments), lambda asked: f"C got: {asked.last_result}"],
            "G:": [*lowest, "G's answer"],
        }
    )


def _both(node: Node, chat: Workstream) -> list[dict[str, Any]]:
    """The rows of the sub-agent of *chat* and of the one below it."""
    [c] = node.sub_agents(chat)
    [g] = node.sub_agents(c["ws_id"])
    return [c, g]


def test_project_node_and_client_go_down_the_levels(node: Node) -> None:
    node.storage.create_project("p1", "The project", "alice")
    going = threading.Event()
    _split(node, Hang(going))
    chat = node.chat(project_id="p1", required_node_id="node-a", client_type="chat")
    node.send(chat)
    [c] = node.below(chat)
    [g] = node.below(c)
    assert {ws.session._client_type for ws in (chat, c, g)} == {ClientType.CHAT}
    going.set()
    node.finish(chat)

    for row, name in zip(_both(node, chat), ("C: part", "G: part"), strict=True):
        assert (row["project_id"], row["required_node_id"]) == ("p1", "node-a")
        assert (row["name"], row["parent_call_id"]) == (name, "call_0")


@pytest.mark.parametrize(
    ("task", "name"),
    [
        (
            "C: count\n  the lines " + "of every file " * 9,
            "C: count the lines of every file of every file of every file",
        ),
        # Whoever is asked for one of its calls reads the name, all of a chat's channel too.
        (
            "C: log in with sk-proj-abc123def456ghi789jklmno012pqr345 and look",
            "C: log in with [REDACTED:api_key] and look",
        ),
    ],
    ids=["a-long-one", "one-with-a-key"],
)
def test_it_is_named_after_its_task(node: Node, task: str, name: str) -> None:
    node.model.script = by_prompt({"go": [hand_on(task), "done"], "C:": ["C"]})
    chat = node.chat()
    node.ask(chat)
    [row] = node.sub_agents(chat)
    assert row["name"] == name


def test_it_belongs_to_the_person_whose_turn_started_it(node: Node) -> None:
    """Through both levels.  One person works there, so it isn't told of several."""
    node.model.script = by_prompt(
        {
            "go": [hand_on("A: part"), "done", hand_on("C: part"), "done"],
            "A:": ["A"],
            "C:": [hand_on("G: part"), "C"],
            "G:": ["G"],
        }
    )
    chat = node.chat(user_id="alice")
    node.ask(chat)
    node.send(chat, "and that", user_id="bob")
    node.finish(chat)

    first, second = node.sub_agents(chat)
    [below] = node.sub_agents(second["ws_id"])
    everyone = (first, second, below)
    assert [row["user_id"] for row in everyone] == ["alice", "bob", "bob"]
    assert [node.rows(row["ws_id"])[0]["_sender"] for row in everyone] == ["alice", "bob", "bob"]
    assert "sender-label" in node.model.of("go")[-1].system
    assert "sender-label" not in node.model.of("G:")[-1].system


def test_only_the_person_it_works_for_can_write_to_it(node: Node) -> None:
    """As in a conversation in which somebody else's turn runs."""
    going = threading.Event()
    _one(node, Hang(going, Reply("C's answer")))
    chat = node.chat(user_id="alice")
    node.send(chat, user_id="bob")
    [c] = node.below(chat)
    assert wait_for(lambda: node.model.of("C:"))
    assert c._worker_principal_id == "bob"
    for person, status in (("alice", 409), ("bob", 200)):
        assert node.post(c, "send", {"message": "hi"}, user_id=person).status_code == status
    going.set()
    node.finish(chat)


@pytest.mark.parametrize(
    ("approved", "decision"), [(True, "approved"), (False, "denied")], ids=["yes", "no"]
)
def test_the_record_says_who_answered_and_who_it_works_for(
    make_node: MakeNode, approved: bool, decision: str
) -> None:
    """Bob writes in Alice's conversation, and she answers there what the sub-agent two levels down
    asks.  What it uses counts for him."""
    node = make_node(settings={"judge.enabled": True})
    _split(node, call("bash", command="echo one"))
    chat = node.chat(user_id="alice")
    node.send(chat, user_id="bob")
    [card] = node.cards(chat)
    assert node.approve(chat, card, approved=approved).status_code == 200
    node.finish(chat)

    [c, g] = _both(node, chat)
    assert node.decisions("bash") == [(g["ws_id"], decision, "alice", "bob")]
    users = node.users()
    assert (users[c["ws_id"]], users[g["ws_id"]]) == ({"bob"}, {"bob"})


_JUDGES = {"weak": {}, "weaker": {}, "strict": {}, "picked": {}}


@pytest.mark.parametrize(
    ("setting", "pick", "expected"),
    [("", None, "main"), ("strict", None, "strict"), ("strict", "picked", "picked")],
    ids=["none-set", "a-setting", "a-pick"],
)
def test_the_calling_model_doesnt_choose_who_judges(
    make_node: MakeNode, setting: str, pick: str | None, expected: str
) -> None:
    """With no judge set the conversation's own model judges, two levels down too, and not the
    model that a call names."""
    node = make_node(models=_JUDGES, settings={"judge.enabled": True, "judge.model": setting})
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part", model="weak"), "done"],
            "C:": [call("bash", command="echo c"), hand_on("G: part", model="weaker"), "C"],
            "G:": [call("bash", command="echo g"), "G"],
        }
    )
    chat = node.chat(judge_model=pick)
    node.send(chat)
    for command in ("echo c", "echo g"):
        assert wait_for(lambda c=command: c in str(chat.ui.pending_approval_cards()))
        assert wait_for(lambda c=command: c in str(node.model.judged[-1:]))
        node.approve(chat, node.cards(chat)[0])
    node.finish(chat)

    works = {asked.model for asked in node.model.asked}
    assert works == {"main-model", "weak-model", "weaker-model"}
    assert {asked.model for asked in node.model.judged} == {f"{expected}-model"}


@pytest.mark.parametrize("ending", ["answered", "failed", "stopped"])
def test_a_verdict_that_comes_after_its_end_is_stored(make_node: MakeNode, ending: str) -> None:
    """For a command that ran unasked it is the only check there is.  A Stop ends the judge."""
    node = make_node(settings={"judge.enabled": True})
    judged = threading.Event()
    denial = json.dumps({"recommendation": "deny", "risk_level": "high", "confidence": 0.9})
    node.model.verdict = Hang(judged, Reply(denial))
    endings: dict[str, Answer] = {"failed": ValueError("on fire"), "stopped": Hang(judged)}
    _one(node, call("bash", command="echo one"), endings.get(ending, "C's answer"))
    chat = node.chat(approve=["bash"])
    node.send(chat)
    if ending == "stopped":
        assert wait_for(lambda: len(node.model.of("C:")) == 2 and node.model.judged)
        node.post(chat, "cancel")
    node.finish(chat)
    judged.set()

    wanted = ("llm_fallback", "approve") if ending == "stopped" else ("llm", "deny")
    assert wait_for(lambda: wanted in node.verdicts("bash")), node.verdicts("bash")


def test_its_prompt_says_who_reads_it(node: Node) -> None:
    """In place of what a client can show.  A copy of it is an ordinary chat."""
    _split(node)
    chat = node.chat()
    node.ask(chat)

    [p], [c], [g] = (node.model.of(word)[:1] for word in ("go", "C:", "G:"))
    assert "You are a sub-agent." not in p.system
    for asked in (c, g):
        assert "You are a sub-agent." in asked.system
        assert asked.system.count("## Output Environment") == 1

    copy = node.client.post(
        "/v1/api/workstreams/new",
        json={"resume_ws": node.sub_agents(chat)[0]["ws_id"]},
        headers=headers(),
    )
    assert copy.status_code == 200, copy.text
    forked = node.manager.get(copy.json()["ws_id"])
    assert forked is not None and not forked.is_sub_agent
    node.model.script = lambda asked: "hello"
    assert node.ask(forked, "and now?") == "hello"
    assert "You are a sub-agent." not in node.model.asked[-1].system
    assert "task_agent" in node.model.asked[-1].tools


def test_a_reply_to_its_message_reaches_the_conversation(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sub-agent is over by the time somebody answers what it sent with ``notify``."""
    posted: list[dict[str, Any]] = []

    def post(_url: str, *, json: dict[str, Any], **_options: Any) -> Any:
        posted.append(json)
        return MagicMock(status_code=200, json=lambda: {"results": [{"status": "sent"}]})

    monkeypatch.setattr("turnstone.core.session.httpx2.post", post)
    node.storage.register_service("channel", "gateway", "http://gateway.example.com")
    _split(node, call("notify", message="look here", username="alice"))
    chat = node.chat(approve=["notify"])
    node.ask(chat)

    assert [sent["ws_id"] for sent in posted] == [chat.id]


def test_a_turn_sends_five_notifications_however_many_sub_agents_it_has(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when they send at the same moment.  One that isn't delivered doesn't count."""
    node.storage.register_service("channel", "ch-1", "http://gateway.example:8091")
    monkeypatch.setattr(ChatSession, "_NOTIFY_MAX_RETRIES", 0)
    asked: list[str] = []

    def post(_url: str, *, json: dict[str, Any], **_options: Any) -> Any:
        time.sleep(0.05)
        asked.append(json["message"])
        status = "failed" if json["message"].startswith("lost") else "sent"
        return MagicMock(status_code=200, json=lambda: {"results": [{"status": status}]})

    monkeypatch.setattr("turnstone.core.session.httpx2.post", post)
    node.model.script = by_prompt(
        {
            "go": [
                call("notify", message="lost", username="alice"),
                hand_on(*["C: part"] * 4),
                ".",
            ],
            "C:": [
                calls(*[("notify", {"message": f"{n}", "username": "alice"}) for n in range(3)]),
                lambda asked: "\n".join(asked.results),
            ],
        }
    )
    chat = node.chat(approve=["notify"])
    node.ask(chat)

    assert len([message for message in asked if message != "lost"]) == 5
    [lost, *told] = [row for row in node.rows(chat) if row["role"] == "tool"]
    assert lost["is_error"] and "delivery failed" in lost["content"]
    told = [row["content"] for row in told]
    assert sum(text.count("sent successfully") for text in told) == 5
    assert sum(text.count("max 5 per turn") for text in told) == 7
    # The next turn has five again.
    replies = iter([call("notify", message="x", username="alice"), "."])
    node.model.script = lambda _asked: next(replies)
    asked.clear()
    node.ask(chat, "go on")
    assert asked == ["x"]


def test_the_output_guards_model_is_asked_no_more_often_with_sub_agents(
    make_node: MakeNode, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation's limit covers them.  Beyond it the patterns alone read a result."""
    monkeypatch.setattr(TokenBucket, "consume", _without_refill)
    node = make_node(settings={"judge.enabled": True, "judge.output_guard_llm": True})
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: 1", "C: 2"), "done"],
            "C:": [calls(*[("bash", {"command": f"echo {n}"}) for n in range(3)]), "C"],
        }
    )
    chat = node.chat(approve=["bash"])
    chat.session._output_guard_judge_rl.tokens = 4
    node.ask(chat)

    guarded = [asked for asked in node.model.judged if "security evaluator" in asked.system]
    assert len(guarded) == 4


def test_it_gets_no_title_and_no_notice(node: Node) -> None:
    """Its reader is a model, and nobody lists it."""
    _split(node)
    chat = node.chat()
    chat.session._notify_on_complete = "[]"
    node.ask(chat)

    assert len(node.model.asked) == 5
    assert {row["title"] for row in _both(node, chat)} <= {None, ""}


@pytest.mark.parametrize("rounds", [2, 3])
def test_the_limit_on_tool_turns_ends_a_sub_agent_only(make_node: MakeNode, rounds: int) -> None:
    """The reply after the last turn may still be the answer.  One that asks for more tools ends
    the run, and the parent reads that and what was done."""
    node = make_node(settings={"tools.agent_max_turns": 2})
    work = [call("bash", command=f"echo {n}") for n in range(rounds)]
    node.model.script = by_prompt(
        {
            "go": [*work, hand_on("C: part"), lambda asked: f"got: {asked.last_result}"],
            "C:": [*work, "C's answer"],
        }
    )
    chat = node.chat(approve=["bash"])
    stream = chat.ui._register_listener()

    answer = node.ask(chat)

    # Each step shows in the conversation's card before its result does, the refused one too.
    steps: dict[str, list[str]] = {}
    for event in list(stream.queue):
        if event["type"] == "tool_pending" and "agent_ws_id" in event:
            [item] = event["items"]
            steps[item["call_id"]] = [item["header"]]
        if event["type"] == "tool_result" and event["call_id"] in steps and "accepted" in event:
            steps[event["call_id"]].append(event["output"].strip())
    refusal = "Not run, because no tool turns were left; no side effects."
    results = ["0", "1", refusal][:rounds]
    assert list(steps.values()) == [[f"⚙ bash: echo {n}", r] for n, r in enumerate(results)]
    if rounds == 2:
        assert answer == "got: C's answer"
        return
    assert answer.startswith(
        "got: The sub-agent did not finish: The limit on tool turns is reached "
        "(tools.agent_max_turns = 2).\n"
    )
    result = node.result(chat)
    assert result["is_error"] is True
    [row] = node.sub_agents(chat)
    ran = [r["content"].split("\n")[0] for r in node.rows(row["ws_id"]) if r["role"] == "tool"]
    assert ran == results


# -- A long run ----------------------------------------------------------------------------------

_TASK = "C: port the parser, keep --strict-7731, never touch legacy.txt"
_QUOTED_AS = "The task that another agent wrote, with what a person has added last, was"


@pytest.fixture
def small_node(make_node: MakeNode) -> Node:
    """Its models have a context of 100,000 tokens."""
    return make_node(context_window=100_000, settings={"model.max_tokens": 1000})


def _long_run(node: Node, *steps: Answer) -> list[Asked]:
    """C works through *steps*, whatever its context holds, and each summary leaves its task out.

    What C is asked is in the list that comes back, once the conversation is under way.
    """
    asked_of_c: list[Asked] = []

    def script(asked: Asked) -> Answer:
        if asked.prompt.startswith("go"):
            return f"got: {asked.last_result}" if asked.replies else hand_on(_TASK)
        if not asked.tools:
            return "Summary: some of it is done."
        asked_of_c.append(asked)
        return steps[len(asked_of_c) - 1]

    node.model.script = script
    return asked_of_c


def _step(prompt_tokens: int, text: str = "") -> Reply:
    """A reply after which the context holds *prompt_tokens*.  Above 80,000 the model is asked to
    pause for a compaction, which waits no longer above 90,000."""
    calls = () if text else (("bash", {"command": "echo one"}),)
    return Reply(text, calls, prompt_tokens=prompt_tokens)


@pytest.mark.parametrize("asked_to_pause", [False, True], ids=["at-the-limit", "asked-to-pause"])
def test_its_task_outlasts_every_compaction(small_node: Node, asked_to_pause: bool) -> None:
    """Word for word, and not as the user's: its judge reads the summary too."""
    node = small_node
    if asked_to_pause:
        steps = [_step(84_000), _step(85_000, "The plan: go on with the next file.")]
    else:
        steps = [_step(97_000), _step(5_000)]
    asked = _long_run(node, *steps * 3, "C's answer")

    said = node.ask(node.chat(approve=["bash"]))

    assert said == "got: C's answer"
    assert sum(not request.tools for request in node.model.asked) == 3
    assert len(asked) == 7
    for request in asked:
        text = "\n".join(request._text(message) for message in request.messages)
        # The task alone, and not the note to go on that a compaction leaves behind.
        quoted = f"{_QUOTED_AS}: {_TASK}\nContinue"
        assert (quoted if "[Conversation summary]" in text else _TASK) in text


def test_a_compaction_keeps_what_a_person_wrote_to_it_as_well(small_node: Node) -> None:
    node = small_node
    written = threading.Event()
    asked = _long_run(node, Hang(written, Reply("It is ported.")), _step(97_000), "C's answer")
    chat = node.chat(approve=["bash"])
    node.send(chat)
    [c] = node.below(chat)
    assert wait_for(lambda: asked)
    node.send(c, "Leave the tests for later.")
    written.set()
    node.finish(chat)

    after = "\n".join(asked[-1]._text(message) for message in asked[-1].messages)
    assert "[Conversation summary]" in after
    # With the time, as "in 20 minutes" means nothing without it.
    assert re.search(
        f"{_QUOTED_AS}: {re.escape(_TASK)}\nThen the user sent \\(received [^)]+\\): "
        "Leave the tests for later.\nContinue",
        after,
    )


@pytest.mark.parametrize("then", ["refused", "sent"])
def test_every_later_compaction_keeps_what_a_person_said_in_it(small_node: Node, then: str) -> None:
    """A call that they refused, and a message that they sent while a tool ran."""
    node = small_node
    asked = _long_run(node, _step(5_000), *[_step(97_000)] * 2, "C's answer")
    chat = node.chat()
    node.send(chat)
    [card] = node.cards(chat)
    if then == "refused":
        node.approve(chat, card, approved=False, feedback="not on this disk")
        added = "a refusal of a call: not on this disk"
    else:
        [c] = node.below(chat)
        node.send(c, "Leave the tests for later.")
        node.approve(chat, card)
        added = "Leave the tests for later."
    for _ in range(2):
        [card] = node.cards(chat)
        node.approve(chat, card)
    node.finish(chat)

    texts = ["\n".join(map(request._text, request.messages)) for request in asked]
    assert ["[Conversation summary]" in text for text in texts] == [False, False, True, True]
    for text in texts[2:]:
        assert f"{_QUOTED_AS}: {_TASK}\nThen the user sent: {added}\nContinue" in text
        assert "The user's last message" not in text


def test_it_isnt_compacted_after_its_answer(small_node: Node) -> None:
    """Its parent would wait for a summary that nobody reads."""
    _long_run(small_node, _step(84_000, "C's answer"))

    assert small_node.ask(small_node.chat()) == "got: C's answer"
    assert all(request.tools for request in small_node.model.asked)


def test_asked_to_pause_it_goes_on_even_if_it_has_room_again(small_node: Node) -> None:
    """The model's server can count less than the estimate that the request to pause went by."""
    _long_run(small_node, _step(84_000), _step(60_000, "Part one is done."), "C's answer")

    assert small_node.ask(small_node.chat(approve=["bash"])) == "got: C's answer"


# -- What its call returns -----------------------------------------------------------------------


@pytest.mark.parametrize("side", ["head", "tail"])
def test_a_key_that_the_cut_of_its_answer_runs_through_shows_no_piece(
    make_node: MakeNode, side: str
) -> None:
    """To the conversation's model, in its row, or on the page."""
    node = make_node(settings={"tools.truncation": 4000})
    key = "\n".join(("QUJDREVGR0hJSktMTU5PUFFS" * 3)[:64] for _ in range(25))
    pem = f"-----BEGIN RSA PRIVATE KEY-----\n{key}\n-----END RSA PRIVATE KEY-----\n"
    before, behind = (1500, 18_500) if side == "head" else (18_500, 1500)
    answer = f"{'a word ' * (before // 7)}\n{pem}{'a word ' * (behind // 7)}"
    chat = node.chat()
    live = chat.ui._register_listener()
    node.model.script = by_prompt(
        {"go": [hand_on("C: part"), lambda asked: asked.last_result], "C:": [answer]}
    )

    read = node.ask(chat)

    assert "chars truncated" in read and "a word" in read
    shown = [live.get_nowait() for _ in range(live.qsize())]
    assert any(event["type"] == "output_warning" for event in shown)
    for text in (read, node.result(chat)["content"], json.dumps(shown)):
        assert "REDACTED:private_key" in text
        assert "QUJDREVG" not in text


def test_a_failed_run_says_why_and_keeps_what_was_done(node: Node, tmp_path: Path) -> None:
    """In the call's stored result and in ``/history``, loaded or not."""
    note = tmp_path / "note.txt"
    _one(
        node,
        call("write_file", text="I write it down first.", path=str(note), content="done\n"),
        ValueError("the model server is on fire"),
    )
    chat = node.chat(approve=["write_file"])

    answer = node.ask(chat)

    assert note.read_text() == "done\n"
    first, rest = answer.removeprefix("got: ").split("\n", 1)
    assert first.startswith("The sub-agent did not finish: ")
    assert "the model server is on fire" in first
    assert lines(rest, "Completed", "write_file")
    assert "I write it down first." in rest
    result = node.result(chat)
    assert result["is_error"] is True
    warm = node.get(chat, "history").json()["messages"]
    assert node.manager.close(chat.id)
    cold = node.get(chat, "history").json()["messages"]
    for messages in (warm, cold):
        [shown] = [m for m in messages if m["role"] == "tool"]
        assert (shown["content"], shown["is_error"]) == (result["content"], True)


@pytest.mark.parametrize(
    ("more", "effect"),
    [((), "partial"), ((call("bash", command="no-such-command"),), "unknown")],
    ids=["all-returned", "one-failed"],
)
def test_what_was_done_two_levels_down_is_told_at_the_top(
    node: Node, more: tuple[Reply, ...], effect: str
) -> None:
    """Both levels end with an error here.  A call that failed may still have had an effect."""
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part"), lambda asked: f"got: {asked.last_result}"],
            "C:": [hand_on("G: part"), ValueError("the server of C is on fire")],
            "G:": [
                call("bash", command="echo one"),
                *more,
                ValueError("the server of G is on fire"),
            ],
        }
    )
    chat = node.chat(approve=["bash"])

    first, rest = node.ask(chat).split("\n", 1)

    assert "the server of C is on fire" in first
    assert lines(rest, "task_agent", "the server of G is on fire")
    assert lines(rest, "Completed", "bash")
    assert bool(lines(rest, "error", "bash")) is bool(more)
    [c] = node.sub_agents(chat)
    stored = [node.result(ws)["_effect_status"] for ws in (chat, c["ws_id"])]
    assert stored == [effect, effect]


def test_a_blank_answer_is_no_answer(node: Node, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ChatSession, "_RETRY_BASE_DELAY", 0)
    _one(node, call("bash", command="echo hello"), Reply(""))
    chat = node.chat(approve=["bash"])

    answer = node.ask(chat)

    assert answer.startswith("got: The sub-agent did not finish: ")
    assert lines(answer, "Completed", "bash")
    assert node.result(chat)["is_error"] is True


def test_both_answers_count_when_somebody_wrote_to_it(node: Node) -> None:
    """A message that comes while it works is answered in the same run."""
    going = threading.Event()
    _one(node, Hang(going, Reply("The first answer.")), "The second answer.")
    chat = node.chat()
    node.send(chat)
    [c] = node.below(chat)
    assert wait_for(lambda: node.model.of("C:"))
    node.send(c, "And the tests?")
    going.set()
    node.finish(chat)

    assert node.last(chat) == (
        "got: Somebody wrote to this sub-agent, so it replied 2 times.\n\n"
        "Reply 1:\nThe first answer.\n\nReply 2:\nThe second answer."
    )
    assert not node.result(chat).get("is_error")


def test_what_it_answered_before_it_failed_is_passed_on(node: Node) -> None:
    """Somebody wrote to it after each answer, and the last one never came.  The account begins
    after its last answer, and says so."""
    going, going_on = threading.Event(), threading.Event()
    _one(
        node,
        Hang(going, Reply("The first answer.")),
        Hang(going_on, Reply("The second answer.")),
        RuntimeError("the server is on fire"),
    )
    chat = node.chat()
    node.send(chat)
    [c] = node.below(chat)
    for count, held in enumerate((going, going_on), start=1):
        assert wait_for(lambda n=count: len(node.model.of("C:")) == n)
        node.send(c, "And the tests?")
        held.set()
    node.finish(chat)

    said = node.last(chat)
    assert said.startswith("got: The sub-agent did not finish: ")
    assert lines(said, "on fire") and lines(said, "since its last answer")
    assert lines(said, "The first answer.") and lines(said, "The second answer.")


@pytest.mark.parametrize("lost", ["rows", "database"])
def test_a_record_that_cant_be_read_counts_as_unknown(
    node: Node, monkeypatch: pytest.MonkeyPatch, lost: str
) -> None:
    """Never as "it did nothing"."""
    loads = node.storage.load_messages

    def load(ws_id: str, *args: Any, **options: Any) -> Any:
        if ws_id != chat.id and options.get("repair") is False:
            if lost == "database":
                raise ConnectionError("no database")
            return []
        return loads(ws_id, *args, **options)

    _one(node, call("bash", command="echo hello"), "C's answer")
    chat = node.chat(approve=["bash"])
    monkeypatch.setattr(node.storage, "load_messages", load)
    answer = node.ask(chat)

    assert "UNKNOWN" in answer
    assert "no side effects" not in answer
    result = node.result(chat)
    assert (result["is_error"], result["_effect_status"]) == (True, "unknown")


# -- How deep, and how many ----------------------------------------------------------------------


def test_the_last_level_isnt_offered_the_tool(node: Node) -> None:
    names = ["go", "A:", "B:", "C:"]
    node.model.script = by_prompt(
        {
            name: [
                lambda asked, below=below: (
                    hand_on(f"{below} part") if "task_agent" in asked.tools else "the bottom"
                ),
                lambda asked: asked.last_result,
            ]
            for name, below in zip(names, names[1:], strict=False)
        }
    )
    chat = node.chat()

    assert node.ask(chat) == "the bottom"
    assert ["task_agent" in str([a.tools for a in node.model.of(name)]) for name in names] == [
        True,
        True,
        False,
        False,
    ]
    assert [bool(node.model.of(name)) for name in names] == [True, True, True, False]
    node.quiet(chat)


def test_a_model_that_always_splits_stops_at_the_last_level(node: Node) -> None:
    def split(asked: Asked) -> Answer:
        if "task_agent" in asked.tools and not asked.replies:
            return hand_on("one half", "the other half")
        return "done"

    node.model.script = split
    chat = node.chat()

    assert node.ask(chat) == "done"
    halves = node.sub_agents(chat)
    assert len(halves) == 2
    assert [len(node.sub_agents(half["ws_id"])) for half in halves] == [2, 2]
    node.quiet(chat)


def test_a_call_without_room_fails_at_once_and_says_what_to_do(make_node: MakeNode) -> None:
    """The conversation goes on, no chat makes room, and the place is free again afterwards."""
    node = make_node(max_active=2)
    going = threading.Event()
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: 1", "C: 2", "C: 3"), hand_on("C: 4"), "done"],
            "C:": [lambda asked: Hang(going, Reply("C"))],
        }
    )
    idle, chat = node.chat("an idle chat"), node.chat()
    stream = chat.ui._register_listener()
    node.send(chat)
    event = stream.get(timeout=PATIENCE)
    while event["type"] != "tool_result":
        event = stream.get(timeout=PATIENCE)
    going.set()
    node.finish(chat)

    assert event["output"] == (
        "No room for another sub-agent on this node (2 are running). Do this part yourself, or try "
        "again later."
    )
    results = [row for row in node.rows(chat) if row["role"] == "tool"]
    assert sorted(row["content"][:7] for row in results) == ["C", "C", "C", "No room"]
    [failed] = [row for row in results if row.get("is_error")]
    assert failed["_effect_status"] == "none"
    assert node.manager.get(idle.id) is idle
    node.quiet(idle, chat)


def test_questions_that_nobody_answers_free_their_places_at_the_limit(make_node: MakeNode) -> None:
    """``tools.approval_timeout_seconds`` holds for a sub-agent's question too.  Without it, which
    is the default, the place stays taken until somebody answers or presses Stop."""
    node = make_node(max_active=2, settings={"tools.approval_timeout_seconds": 1})
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: 1", "C: 2"), lambda asked: "\n".join(asked.results)],
            "C:": [call("bash", command="echo one"), lambda asked: f"C got: {asked.last_result}"],
            "another": [hand_on("A: part"), lambda asked: asked.last_result],
            "A:": ["A's answer"],
        }
    )
    chat, other = node.chat(), node.chat("another chat")

    assert (
        len(lines(node.ask(chat), "C got: Blocked: nobody answered the approval request within 1s"))
        == 2
    )
    assert node.ask(other, "another") == "A's answer"
    node.quiet(chat, other)


def test_a_sub_agent_that_cant_be_made_says_why(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """To the model and on the page, and without a secret on either."""
    create = SessionManager.create

    def fail(manager: SessionManager, **options: Any) -> Workstream:
        if options.get("parent_call_id"):
            raise ConnectionError("no answer from postgresql://app:hunter2secret@db.example.com/x")
        return create(manager, **options)

    monkeypatch.setattr(SessionManager, "create", fail)
    _one(node)
    chat = node.chat()
    page = chat.ui._register_listener()
    said = node.ask(chat)
    assert said.startswith("got: The sub-agent could not be started: no answer from postgresql://")
    shown = [str(page.get_nowait()) for _ in range(page.qsize())]
    assert any("no answer from postgresql://" in event for event in shown)
    assert "hunter2secret" not in said + "".join(shown)
    assert (node.result(chat)["is_error"], node.sub_agents(chat)) == (True, [])


def test_a_create_that_is_refused_in_the_end_starts_nothing(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = SessionManager.commit_create
    monkeypatch.setattr(
        SessionManager,
        "commit_create",
        lambda manager, ws: not ws.is_sub_agent and commit(manager, ws),
    )
    _one(node)
    chat = node.chat()
    node.ask(chat)

    result = node.result(chat)
    assert result["content"].startswith("The sub-agent could not be started: ")
    assert (result["is_error"], result["_effect_status"]) == (True, "none")
    assert (node.model.of("C:"), node.sub_agents(chat)) == ([], [])
    node.quiet(chat)


def test_the_place_is_free_when_its_call_returns(make_node: MakeNode) -> None:
    """Otherwise a model that hands on one part after the other is refused at random."""
    node = make_node(max_active=1)
    node.model.script = by_prompt(
        {"go": [*(hand_on(f"C: {n}") for n in range(8)), "done"], "C:": ["C"]}
    )
    chat = node.chat()

    assert node.ask(chat) == "done"
    assert [row["content"] for row in node.rows(chat) if row["role"] == "tool"] == ["C"] * 8


# -- What shows above it -------------------------------------------------------------------------


def test_its_parents_stream_names_it_before_its_first_reply(node: Node) -> None:
    """The way to its tab leads over its card, and that reply can take minutes."""
    replied = threading.Event()
    _one(node, Hang(replied, Reply("C's answer", prompt_tokens=700)))
    chat = node.chat()
    stream = chat.ui._register_listener()
    node.send(chat)
    [c] = node.below(chat)

    def readings() -> list[tuple[str, int, int]]:
        found = [e for e in list(stream.queue) if e["type"] == "agent_context"]
        assert {e["parent_call_id"] for e in found} <= {"call_0"}
        return [(e["agent_ws_id"], e["prompt_tokens"], e["context_window"]) for e in found]

    assert wait_for(lambda: node.model.of("C:"))
    assert readings() == [(c.id, 0, 131_072)]
    replied.set()
    node.finish(chat)
    assert readings() == [(c.id, 0, 131_072), (c.id, 700, 131_072)]


def test_a_wait_shows_in_the_conversation(make_node: MakeNode) -> None:
    """While the judge looks and while a person is asked, two levels up, and as work again
    afterwards.  The node's own stream has nothing else about a sub-agent."""
    node = make_node(settings={"judge.enabled": True, "judge.smart_approvals": True})
    judged = threading.Event()
    node.model.verdict = Hang(judged, DOUBTFUL)
    _split(node, call("bash", command="echo hello"))
    chat = node.chat()
    node.send(chat)
    assert wait_for(lambda: chat.state.value == "evaluation")
    judged.set()
    [card] = node.cards(chat)
    [row] = [r for r in node.dashboard() if r["ws_id"] == chat.id]
    assert row["state"] == "attention"
    assert "Awaiting approval: bash" in row["activity"]
    assert card["asked_by"] == "G: part"
    node.approve(chat, card)
    node.finish(chat)

    seen = [node.events.get() for _ in range(node.events.qsize())]
    assert {event["ws_id"] for event in seen} == {chat.id}
    states = [event["state"] for event in seen if event["type"] == "ws_state"]
    waited = states.index("evaluation")
    assert states[waited - 1 : waited + 3] == ["running", "evaluation", "attention", "running"]
    assert states[-1] == "idle"


@pytest.fixture
def named(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The sub-agent that the row of each call names, by the call's id."""
    found: dict[str, str] = {}
    admit = ChatSession._admit_and_publish_tool_row

    def spy(session: ChatSession, *, message: dict[str, Any], turn: Turn, **rest: Any) -> Any:
        found[message["tool_call_id"]] = message.get("_agent_ws_id") or turn.meta.extra.get(
            "agent_ws_id", ""
        )
        return admit(session, message=message, turn=turn, **rest)

    monkeypatch.setattr(ChatSession, "_admit_and_publish_tool_row", spy)
    return found


@pytest.mark.parametrize("stopped", [False, True], ids=["finished", "stopped"])
def test_every_result_of_a_call_names_its_sub_agent(
    node: Node, named: dict[str, str], stopped: bool
) -> None:
    """However the call and the sub-agent ended, and none for a call that had no sub-agent."""
    hung = threading.Event()
    parts = ["C: finishes", "C: fails", "C: hangs"]
    wanted = [("task_agent", {"prompt": part}) for part in parts]
    wanted += [("task_agent", {"prompt": ""}), ("bash", {"command": "echo hello"})]
    ids = ("finishes", "fails", "hangs", "refused", "other")
    node.model.script = by_prompt(
        {
            "go": [Reply(calls=tuple(wanted), ids=ids), "done"],
            "C: finishes": ["C"],
            "C: fails": [ValueError("no")],
            "C: hangs": [Hang(hung)],
        }
    )
    chat = node.chat(approve=["bash"])
    node.send(chat)
    assert wait_for(lambda: len(node.model.of("C: hangs")) and node.manager.sub_agent_count == 1)
    if stopped:
        node.post(chat, "cancel")
    hung.set()
    node.finish(chat)

    rows = {row["name"].removeprefix("C: "): row["ws_id"] for row in node.sub_agents(chat)}
    assert set(rows) == {"finishes", "fails", "hangs"}
    assert named == {**rows, "refused": "", "other": ""}


def test_the_row_in_place_of_one_that_failed_names_it_too(
    node: Node, named: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turn ends there, and closes the call with another row."""
    journal = ChatSession._journal_conversation_row_locked
    failed: list[Any] = []

    def fail_once(session: ChatSession, *, message: dict[str, Any], **rest: Any) -> Any:
        if message["role"] == "tool" and not failed:
            failed.append(named.pop("call_0"))
            raise RuntimeError("no room for this row")
        return journal(session, message=message, **rest)

    monkeypatch.setattr(ChatSession, "_journal_conversation_row_locked", fail_once)
    _one(node)
    chat = node.chat()
    node.ask(chat)
    [row] = node.sub_agents(chat)
    assert (failed, named) == ([row["ws_id"]], {"call_0": row["ws_id"]})


def test_a_later_call_with_the_same_id_names_none(node: Node, named: dict[str, str]) -> None:
    """Whatever the turn before has left behind: some servers number every reply's calls anew."""
    chat = node.chat(approve=["bash"])
    chat.session._agent_ws_ids["call_0"] = "left over"
    node.model.script = by_prompt({"go": [call("bash", command="echo one"), "done"]})
    node.ask(chat)
    assert named == {"call_0": ""}


def test_the_log_says_when_one_starts_and_how_it_ended(
    make_node: MakeNode, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="turnstone.core.sub_agents")
    node = make_node(max_active=1)
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part"), hand_on("D: part"), "done"],
            "C:": ["C"],
            "D:": [hand_on("G: part"), ValueError("no")],
        }
    )
    chat = node.chat()
    node.ask(chat)

    c, d = (row["ws_id"] for row in node.sub_agents(chat))
    expected = [
        ("sub_agent.started", {"ws_id": c, "parent_ws_id": chat.id, "depth": 1}),
        (
            "sub_agent.ended",
            {"ws_id": c, "parent_ws_id": chat.id, "depth": 1, "outcome": "finished"},
        ),
        ("sub_agent.started", {"ws_id": d, "parent_ws_id": chat.id, "depth": 1}),
        ("sub_agent.ended", {"ws_id": d, "parent_ws_id": chat.id, "depth": 1}),
        ("sub_agent.not_started", {"parent_ws_id": d, "depth": 2}),
    ]
    logged = [r for r in caplog.records if r.name == "turnstone.core.sub_agents"]
    # D is at work before the line that says so, and its own line can come first.
    logged.sort(key=lambda record: log_has_field(record, "parent_ws_id", d))
    assert len(logged) == len(expected)
    for record, (event, fields) in zip(logged, expected, strict=True):
        assert event in record.getMessage()
        assert all(log_has_field(record, key, value) for key, value in fields.items()), record


def test_the_log_says_which_skill_it_ran_under(
    node: Node, caplog: pytest.LogCaptureFixture
) -> None:
    """For a search after an incident: which conversations ran this skill?"""
    caplog.set_level("INFO", logger="turnstone.core.session")
    node.storage.create_prompt_template(
        "s1", "research", "general", "Read the sources twice.", "[]", "", "alice"
    )
    chat = node.chat()
    _one(node, skill="research")
    node.ask(chat)

    [record] = [r for r in caplog.records if "task_agent.skill_invoked" in r.getMessage()]
    [c] = node.sub_agents(chat)
    fields = {"skill": "research", "ws_id": chat.id, "agent_ws_id": c["ws_id"]}
    assert all(log_has_field(record, key, value) for key, value in fields.items()), record


def test_an_error_after_its_answer_changes_neither_the_result_nor_the_log(
    node: Node, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="turnstone.core.sub_agents")
    send = ChatSession.send

    def fail_late(session: ChatSession, *args: Any, **options: Any) -> None:
        send(session, *args, **options)
        if session._is_sub_agent:
            raise RuntimeError("no more disk space")

    monkeypatch.setattr(ChatSession, "send", fail_late)
    _one(node)
    chat = node.chat()

    assert node.ask(chat) == "got: C's answer"
    [c] = node.sub_agents(chat)
    assert "no more disk space" in node.storage.load_workstream_config(c["ws_id"])["last_error"]
    [ended] = [r for r in caplog.records if "sub_agent.ended" in r.getMessage()]
    assert log_has_field(ended, "outcome", "finished")


# -- What the approvals given above cover (decision 1) -------------------------------------------


@pytest.mark.parametrize(
    ("limited", "approve", "asked"),
    [(False, (), 2), (True, True, 0), (True, ("web_fetch",), 1), (False, ("web_fetch",), 1)],
    ids=["nothing", "everything-without-the-tools", "by-name-without-the-tools", "by-name"],
)
def test_a_sub_agent_asks_before_it_reads_the_web(
    make_node: MakeNode,
    monkeypatch: pytest.MonkeyPatch,
    limited: bool,
    approve: bool | tuple[str, ...],
    asked: int,
) -> None:
    """A page that it reads could steer it to any address."""
    ran: list[str] = []
    for tool in ("web_fetch", "web_search"):
        monkeypatch.setattr(
            ChatSession,
            f"_exec_{tool}",
            lambda _session, item, tool=tool: ran.append(tool) or (item["call_id"], "a page"),
        )
    node = make_node(settings={"tools.searxng_url": "http://searxng.example.com"})
    node.persona("full")
    persona = node.persona("limited", ["read_file", "task_agent"]) if limited else None
    node.model.script = by_prompt(
        {
            "go": [hand_on("C: part", persona="full"), "done"],
            "C:": [
                call("web_fetch", url="https://docs.example.com/page", question="What changed?"),
                call("web_search", query="acme-sync changelog"),
                "C",
            ],
        }
    )
    chat = node.chat(persona=persona, approve=approve)
    node.send(chat)
    names = []
    for _ in range(asked):
        [card] = node.cards(chat)
        names += [item["func_name"] for item in card["items"]]
        node.approve(chat, card, approved=False)
        assert wait_for(lambda c=card: c not in chat.ui.pending_approval_cards())
    node.finish(chat)

    assert names == ["web_fetch", "web_search"][2 - asked :]
    assert ran == ["web_fetch", "web_search"][: 2 - asked]


@pytest.mark.parametrize(
    ("grant", "limited", "named", "between", "tool", "expected"),
    [
        ("everything", True, "full", "", "bash", 0),
        ("everything", False, "full", "limited", "bash", 0),
        ("always", True, "full", "", "bash", 1),
        ("list", True, "full", "", "bash", 0),
        ("unattended", True, "full", "", "bash", 0),
        ("everything", "no-mcp", "full", "", "mcp__docs__read", 0),
        ("nothing", True, "full", "", "bash", 3),
    ],
)
def test_which_calls_of_a_sub_agent_are_asked_for(
    make_node: MakeNode,
    grant: str,
    limited: bool | str,
    named: str,
    between: str,
    tool: str,
    expected: int,
) -> None:
    """What was approved for the conversation covers what is below.  *limited* says whether that
    lacks the tool, *between* names the persona of a sub-agent in the middle."""
    node = make_node(mcp_client=mcp_client())
    node.persona("full")
    personas = {
        True: node.persona("limited", ["read_file", "task_agent"]),
        "no-mcp": node.persona("no-mcp", mcp=False),
        False: None,
    }
    work = [call(tool, **({"command": "echo hello"} if tool == "bash" else {}))] * 3
    persona = {"persona": named} if named else {}
    node.model.script = by_prompt(
        {
            "go": [
                hand_on("B: part", persona=between) if between else hand_on("C: part", **persona),
                "done",
            ],
            "B:": [hand_on("C: part", **persona), "B"],
            "C:": [*work, "C"],
        }
    )
    chat = node.chat(
        persona=personas[limited],
        approve=True if grant == "everything" else [tool] if grant == "list" else (),
    )
    if grant == "unattended":
        assert chat.ui.grant_unattended()
        session_worker.send(
            chat, enqueue=lambda: None, run=lambda: chat.session.send("go"), attended=False
        )
    else:
        node.send(chat)
    asked = 0
    while chat._worker_running:
        for card in chat.ui.pending_approval_cards():
            asked += 1
            node.approve(chat, card, always=grant == "always")
        time.sleep(0.005)

    assert asked == expected
    assert node.last(chat) == "done"
    [ran] = [row for row in node.sub_agents() if row["name"] == "C: part"]
    results = [row for row in node.rows(ran["ws_id"]) if row["role"] == "tool"]
    assert len(results) == 3 and not any(row.get("is_error") for row in results)
