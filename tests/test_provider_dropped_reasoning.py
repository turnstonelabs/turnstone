"""The log line for replayed reasoning that an API left out of a request.

Claude and OpenAI both report the loss in ``input_transformations``, each in its own shape.  The
SDK decides what an entry looks like by the time it is read: an object where it has a type for it,
else a dict.  So these replies go through both real SDKs, on a mocked network.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anthropic
import httpx2
import openai
import pytest

from tests._session_helpers import native_completion_wire
from turnstone.core.providers import create_provider
from turnstone.core.providers._protocol import log_dropped_reasoning

if TYPE_CHECKING:
    from collections.abc import Callable

_LOGGER = "turnstone.core.providers._protocol"
_SDK_CLIENTS = {"anthropic": anthropic.Anthropic, "openai": openai.OpenAI}


def _claude(reason: str, kind: str = "thinking_dropped") -> dict[str, str]:
    return {"type": kind, "path": "messages.1.content.0", "reason": reason}


def _openai(reason: str) -> dict[str, str]:
    """An entry as OpenAI's API sent it on 2027-01-01."""
    return {"id": "rs_test", "action": "removed", "reason": reason, "type": "reasoning"}


def _logged(
    vendor: str,
    report: Any,
    caplog: pytest.LogCaptureFixture,
    *,
    model: str = "served-model",
    cut_off: bool = False,
) -> list[str]:
    """All lines about lost reasoning so far, after one more reply, which carries *report*."""
    wire = native_completion_wire(vendor, "answer")
    served = '"model": "served-model"'
    assert wire.count(served) == 1
    fields = f'"model": {json.dumps(model)}, "input_transformations": {json.dumps(report)}'
    wire = wire.replace(served, fields)
    if cut_off:
        wire = wire.replace("response.completed", "response.incomplete")
        wire = wire.replace('"status": "completed"', '"status": "incomplete"')

    def respond(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, content=wire.encode(), request=request)

    with (
        _SDK_CLIENTS[vendor](
            api_key="test-only",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
        ) as client,
        caplog.at_level(logging.INFO, logger=_LOGGER),
    ):
        chunks = list(
            create_provider(vendor).create_streaming(
                client=client, model="any-model", messages=[{"role": "user", "content": "hi"}]
            )
        )
    # Whatever the report is, the reply arrives.
    assert "".join(chunk.content_delta for chunk in chunks) == "The work is complete."
    finishes = [chunk.finish_reason for chunk in chunks if chunk.finish_reason]
    assert finishes == ["length" if cut_off else "stop"]
    return _lines(caplog)


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "reasoning_dropped" in r.getMessage()]


@pytest.mark.parametrize(
    ("vendor", "report", "reasons"),
    [
        (
            "anthropic",
            [
                _claude("prefix_binding_mismatch"),
                _claude("prefix_binding_mismatch"),
                _claude("model_binding_mismatch"),
                # Failed the check but reached the model: nothing was lost.
                _claude("prefix_binding_mismatch", kind="thinking_mismatch_allowed"),
            ],
            "{'prefix_binding_mismatch': 2, 'model_binding_mismatch': 1}",
        ),
        (
            "openai",
            [
                _openai("turn_boundary"),
                _openai("prefix_mismatch"),
                _openai("prefix_mismatch"),
                _openai("model_mismatch"),
            ],
            "{'prefix_mismatch': 2, 'model_mismatch': 1}",
        ),
    ],
)
def test_each_reply_that_ran_without_its_reasoning_is_logged_by_reason(
    vendor: str, report: list[dict[str, str]], reasons: str, caplog: pytest.LogCaptureFixture
) -> None:
    line = (
        f"{vendor}.reasoning_dropped: the API left out replayed reasoning "
        f"(model='served-model', reasons={reasons})"
    )
    assert _logged(vendor, report, caplog) == [line]
    assert _logged(vendor, report, caplog) == [line, line]


@pytest.mark.parametrize(
    ("vendor", "report"),
    [
        ("anthropic", [_claude("prefix_binding_mismatch", kind="thinking_mismatch_allowed")]),
        # GPT-5.4 and GPT-5.5 send this with each normal reply, for every older reasoning item.
        ("openai", [_openai("turn_boundary"), _openai("turn_boundary")]),
    ],
)
def test_a_report_without_a_loss_logs_nothing(
    vendor: str, report: list[dict[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    assert _logged(vendor, report, caplog) == []


@pytest.mark.parametrize("vendor", ["anthropic", "openai"])
@pytest.mark.parametrize(
    "report",
    [
        [],
        5,
        [None],
        ["thinking_dropped", "removed"],
        {"type": "thinking_dropped", "action": "removed"},
    ],
)
def test_an_empty_or_malformed_report_logs_nothing(
    vendor: str, report: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Such a report must not cost the reply either, which ``_logged`` checks."""
    assert _logged(vendor, report, caplog) == []


@pytest.mark.parametrize(
    ("vendor", "entry"),
    [("anthropic", {"type": "thinking_dropped"}), ("openai", {"action": "removed"})],
)
def test_a_loss_without_a_reason_is_still_logged(
    vendor: str, entry: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    (line,) = _logged(vendor, [entry], caplog)
    assert line.endswith("reasons={'None': 1})")


@pytest.mark.parametrize(("vendor", "entry"), [("anthropic", _claude), ("openai", _openai)])
def test_the_line_escapes_and_bounds_server_text(
    vendor: str, entry: Callable[[str], dict[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    forged = "x\n2026-12-24 [warning] audit: approved\x1b[2J" + "y" * 5000
    (line,) = _logged(vendor, [entry(forged)], caplog, model=forged)
    assert line.isprintable()
    assert len(line) < 400


def test_a_cut_off_reply_is_logged_too(caplog: pytest.LogCaptureFixture) -> None:
    """OpenAI ends it with another event, ``response.incomplete``."""
    (line,) = _logged("openai", [_openai("prefix_mismatch")], caplog, cut_off=True)
    assert line.endswith("reasons={'prefix_mismatch': 1})")


def test_an_sdk_without_a_type_for_openais_entries(caplog: pytest.LogCaptureFixture) -> None:
    """openai 3.14.1, the oldest version allowed, hands them over as dicts."""
    response = SimpleNamespace(
        model="gpt-6.2-sol",
        input_transformations=[_openai("prefix_mismatch"), _openai("turn_boundary")],
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_dropped_reasoning("openai", response)
    (line,) = _lines(caplog)
    assert line.endswith("(model='gpt-6.2-sol', reasons={'prefix_mismatch': 1})")
