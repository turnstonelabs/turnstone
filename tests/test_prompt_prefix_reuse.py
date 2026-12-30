"""New workstreams share the longest possible prompt prefix (#1554).

A server's prefix cache ends at the first difference between two requests, so
text that differs per workstream has to follow everything that they share.
"""

from __future__ import annotations

import dataclasses
from itertools import takewhile
from typing import Any

import pytest

from tests._session_helpers import make_session, replace_session_lane
from turnstone.core.providers._protocol import ModelCapabilities
from turnstone.core.session import is_session_context
from turnstone.prompts import SESSION_CONTEXT_HEADING

FOLD = ModelCapabilities(supports_mid_conversation_system=False)
NATIVE = ModelCapabilities(supports_mid_conversation_system=True)
INDEX = {"content": "<memory-index>\nSHARED MEMORY\n</memory-index>"}


def _session(ws_id: str, caps: ModelCapabilities, *, shared: bool = False) -> Any:
    s = make_session(ws_id=ws_id, instructions="SHARED INSTRUCTIONS")
    # Two workstreams that began at different times.
    s._started_at = f"2026-12-30T0{len(ws_id) % 9}:00:00+00:00"
    s._shared_workstream = shared
    replace_session_lane(s, capabilities=caps)
    s._init_system_messages()
    return s


def _with_index(s: Any) -> list[dict[str, Any]]:
    plan = s._build_system_prefix_plan(
        principal_id=None, composition_epoch=0, bound_memory_index=None
    )
    return s._attach_memory_index_to_plan(plan, INDEX).system_messages


def _common(a: str, b: str) -> str:
    return "".join(x for x, _ in takewhile(lambda p: p[0] == p[1], zip(a, b, strict=False)))


@pytest.mark.parametrize("shared", [False, True])
def test_fold_lane_keeps_one_system_message_with_its_own_text_last(shared: bool) -> None:
    a = _with_index(_session("ws-one", FOLD, shared=shared))
    b = _with_index(_session("ws-three", FOLD, shared=shared))
    # One system message: some templates refuse two user messages in a row.
    assert [m["role"] for m in a] == ["system"]
    common = _common(a[0]["content"], b[0]["content"])
    assert "SHARED INSTRUCTIONS" in common
    assert INDEX["content"] in common
    tail = a[0]["content"][len(common) :]
    assert "ws-one" in tail
    assert "## Operator instructions" in tail
    assert ("## Shared workstream" in tail) is shared


def test_native_lane_sends_the_same_system_message_for_every_workstream() -> None:
    a = _with_index(_session("ws-one", NATIVE))
    b = _with_index(_session("ws-three", NATIVE))
    assert a[0] == b[0]
    assert SESSION_CONTEXT_HEADING not in a[0]["content"]
    assert [m["role"] for m in a] == ["system", "user"]
    assert is_session_context(a[-1])
    assert "ws-one" in a[-1]["content"]


def test_native_lane_puts_the_context_after_the_skill() -> None:
    s = _session("ws-one", NATIVE)
    s._skill_content = "SKILL BODY"
    s._init_system_messages()
    assert [m["role"] for m in s.system_messages] == ["system", "user", "user"]
    assert "SKILL BODY" in s.system_messages[1]["content"]
    assert is_session_context(s.system_messages[2])


def test_fold_fallback_of_a_native_primary_gets_one_system_message() -> None:
    s = _session("ws-one", NATIVE)
    before = [dict(m) for m in s.system_messages]
    wire = s._system_messages_for_lane(FOLD)
    assert [m["role"] for m in wire] == ["system"]
    assert wire[0]["content"].count(SESSION_CONTEXT_HEADING) == 1
    assert "## Operator instructions" in wire[0]["content"]
    # The cached primary prefix is untouched.
    assert s.system_messages == before
    assert s._system_messages_for_lane(NATIVE) == before


@pytest.mark.parametrize("caps", [FOLD, NATIVE])
def test_context_appears_once(caps: ModelCapabilities) -> None:
    s = _session("ws-one", dataclasses.replace(caps))
    text = "\n".join(m["content"] for m in s.system_messages)
    assert text.count(f"{SESSION_CONTEXT_HEADING}\n") == 1
    assert text.count("ws-one") == 1
