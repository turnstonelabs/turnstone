"""A failure inside the overflow recovery settles its owner."""

from __future__ import annotations

import copy
from collections import deque
from typing import Any

import httpx2
import pytest
from openai import APIConnectionError

from tests._session_helpers import (
    NullUI,
    fake_chat_stream,
    make_registered_session,
    replace_session_lane,
)
from turnstone.core.completion_recovery import ModelTurnLocalError
from turnstone.core.judge import JudgeConfig
from turnstone.core.memory import load_last_error
from turnstone.core.providers import ContextWindowExceededError
from turnstone.core.providers._openai_chat import OpenAIChatCompletionsProvider
from turnstone.core.storage import get_storage
from turnstone.core.trajectory import Turn

_SUMMARY = "private summary that must never be committed"
_SUMMARY_TOKENS = 73


class _ObservedUI(NullUI):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.aux_usage: list[dict[str, Any]] = []
        self.summary_fault: Exception | None = None

    def _enqueue(self, data: dict[str, Any]) -> int:
        event_id = super()._enqueue(data)
        self.events.append(copy.deepcopy(data))
        return event_id

    def approve_tools(self, items: list[dict[str, Any]]) -> tuple[bool, str | None]:
        return True, None

    def on_state_change(self, state: str) -> None:
        self._enqueue({"type": "state", "state": state})

    def on_aux_usage(self, usage: dict[str, Any]) -> None:
        self.aux_usage.append(dict(usage))
        if usage["completion_tokens"] == _SUMMARY_TOKENS and self.summary_fault is not None:
            raise self.summary_fault
        super().on_aux_usage(usage)


class _SDKStream:
    def __init__(self, script: dict[str, Any]) -> None:
        self.chunks = iter(fake_chat_stream(**script))
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            # The SDK closes its response when its own iterator is exhausted.
            self.close()
            raise

    def close(self) -> None:
        self.closed = True


class _StrictSDK:
    """Real adapter input, with no repeating response to hide extra requests."""

    def __init__(self, *scripts: dict[str, Any] | Exception) -> None:
        self.remaining = deque(scripts)
        self.calls: list[dict[str, Any]] = []
        self.streams: list[_SDKStream] = []

    def __call__(self, **kwargs: Any) -> _SDKStream:
        self.calls.append(copy.deepcopy(kwargs))
        assert self.remaining, "unexpected provider request after the terminal failure"
        script = self.remaining.popleft()
        if isinstance(script, Exception):
            raise script
        stream = _SDKStream(script)
        self.streams.append(stream)
        return stream

    def assert_finished(self, requests: int) -> None:
        assert not self.remaining
        assert len(self.calls) == requests
        assert all(stream.closed for stream in self.streams)


@pytest.fixture
def session(tmp_db, monkeypatch):
    monkeypatch.setattr("turnstone.core.model_turn._DRAIN_RETRY_BASE_DELAY", 0.0)
    result = make_registered_session(
        user_id="test-user",
        ui=_ObservedUI(),
        context_window=100_000,
        max_tokens=256,
        compact_max_tokens=256,
        judge_config=JudgeConfig(enabled=False, output_guard=True),
    )
    replace_session_lane(result, provider=OpenAIChatCompletionsProvider())
    result._title_generated = True
    result._RETRY_BASE_DELAY = 0
    result.auto_approve = True
    return result


def _install_sdk(session, *scripts: dict[str, Any] | Exception) -> _StrictSDK:
    sdk = _StrictSDK(*scripts)
    session._primary_lane().client.chat.completions.create = sdk
    return sdk


@pytest.fixture(params=["ordinary", "transport", "overflow"])
def observer_fault(request):
    if request.param == "transport":
        return APIConnectionError(request=httpx2.Request("POST", "https://example.invalid/v1"))
    if request.param == "overflow":
        return ContextWindowExceededError("maximum context length exceeded in local observer")
    return RuntimeError("summary usage observer failed")


def _summary_response() -> dict[str, Any]:
    return {"content": _SUMMARY, "completion_tokens": _SUMMARY_TOKENS}


def _assert_failed_compaction(ui) -> None:
    events = [event for event in ui.events if event.get("type") == "compaction"]
    starts = [event for event in events if event["phase"] == "start"]
    ends = [event for event in events if event["phase"] == "end"]
    assert len(starts) == len(ends) == 1
    assert starts[0]["compaction_id"] == ends[0]["compaction_id"]
    assert ends[0]["ok"] is False
    assert ends[0]["reason"] == "error"
    assert sum(usage["completion_tokens"] == _SUMMARY_TOKENS for usage in ui.aux_usage) == 1
    assert _SUMMARY not in str(ui.events)


def test_main_overflow_summary_observer_fault_stops_the_owner(session, observer_fault):
    session.messages = [Turn.user("Earlier request"), Turn.assistant("Earlier answer")]
    session._msg_tokens = [5, 5]
    session._system_tokens = 0
    storage = get_storage()
    storage.save_message(session.ws_id, "user", "Earlier request")
    storage.save_message(session.ws_id, "assistant", "Earlier answer")
    session.ui.summary_fault = observer_fault
    sdk = _install_sdk(
        session,
        ContextWindowExceededError("maximum context length exceeded"),
        _summary_response(),
    )

    with pytest.raises(ModelTurnLocalError) as failure:
        session.send("Continue the earlier request")

    assert failure.value.__cause__ is observer_fault
    sdk.assert_finished(2)
    _assert_failed_compaction(session.ui)
    assert _SUMMARY not in str(session.messages)
    assert _SUMMARY not in str(storage.load_messages(session.ws_id))
    errors = [event for event in session.ui.events if event.get("type") == "error"]
    assert len(errors) == 1
    last_error = load_last_error(session.ws_id)
    assert last_error == str(failure.value)
    assert "Local model-call completion accounting failed" in last_error
    assert "Context window exceeded" not in last_error
