"""Regression tests for finite main-workstream tool-turn limits.

Uses the real production ChatSession.send loop with a deterministic fake model
and fake tool executor. No model inference or real tool execution occurs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from turnstone.core.model_turn import ModelTurnResult, ToolOffer
from turnstone.core.session import ChatSession
from turnstone.core.settings_registry import validate_value
from turnstone.core.storage import get_storage, init_storage, reset_storage
from turnstone.core.trajectory import ToolCall, Turn
from turnstone.eval.core import NullUI


class RecordingUI(NullUI):
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.states: list[str] = []

    def on_info(self, message: str) -> None:
        self.infos.append(message)

    def on_state_change(self, state: str) -> None:
        self.states.append(state)


_UNSET = object()


def run_session(
    limit: object = _UNSET,
    *,
    queue_during_tools: bool = False,
    queue_after_fold: bool = False,
    second_send: bool = False,
    queue_on_text_response: bool = False,
    batch_size: int = 1,
    mutate_to: object = _UNSET,
    queue_before_fold_commit: bool = False,
    private_mutate_to: object = _UNSET,
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        reset_storage()
        init_storage("sqlite", path=str(Path(td) / "cap-test.db"), run_migrations=False)
        get_storage().register_workstream("cap-test", name="cap-test", state="idle")
        ui = RecordingUI()
        kwargs = {}
        if limit is not _UNSET:
            kwargs["main_max_turns"] = limit
        session = ChatSession(
            client=object(),
            model="fake",
            ui=ui,
            instructions=None,
            temperature=None,
            max_tokens=1024,
            tool_timeout=1,
            context_window=65536,
            ws_id="cap-test",
            **kwargs,
        )
        session._title_generated = True
        if mutate_to is not _UNSET:
            before_mutation = list(session.messages)
            try:
                session.main_max_turns = mutate_to
            except ValueError:
                assert session.main_max_turns == 1
                assert session.messages == before_mutation
                raise
        if private_mutate_to is not _UNSET:
            session._main_max_turns = private_mutate_to
        model_calls = 0
        tool_batches = 0
        individual_calls = 0

        def fake_stream(_generation=0):
            nonlocal model_calls
            model_calls += 1
            if model_calls <= (4 if queue_on_text_response else 3):
                if queue_on_text_response and model_calls == 2:
                    session.queue_message("queued-normal-text-response")
                    return ModelTurnResult(
                        turn=Turn.assistant("text-only"),
                        finish_reason="stop",
                        usage=None,
                        tool_calls=[],
                        offer=ToolOffer(names=frozenset({"read_file"})),
                        wire_msgs=[],
                    )
                canonical_calls = tuple(
                    ToolCall(
                        f"call-{model_calls}-{index}",
                        "read_file",
                        json.dumps({"path": "unused"}),
                    )
                    for index in range(batch_size)
                )
                raw_calls = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in canonical_calls
                ]
                return ModelTurnResult(
                    turn=Turn.assistant(tool_calls=canonical_calls),
                    finish_reason="tool_calls",
                    usage=None,
                    tool_calls=raw_calls,
                    offer=ToolOffer(names=frozenset({"read_file"})),
                    wire_msgs=[],
                )
            return ModelTurnResult(
                turn=Turn.assistant("done"),
                finish_reason="stop",
                usage=None,
                tool_calls=[],
                offer=ToolOffer(names=frozenset({"read_file"})),
                wire_msgs=[],
            )

        def fake_tools(calls, **_kwargs):
            nonlocal tool_batches, individual_calls
            tool_batches += 1
            individual_calls += len(calls)
            if queue_during_tools and tool_batches == 1:
                session.queue_message("queued-during-tools")
            return [(call["id"], "synthetic-ok") for call in calls], ""

        session._stream_response = fake_stream
        session._execute_tools = fake_tools
        if queue_before_fold_commit:
            queued = False
            original_commit = session._commit_for_generation

            def fake_commit(generation, callback, **kwargs):
                nonlocal queued
                target = getattr(callback, "func", callback)
                if getattr(target, "__name__", "") == "_fold_tool_batch" and not queued:
                    queued = True
                    session.queue_message("queued-before-fold-commit")
                return original_commit(generation, callback, **kwargs)

            session._commit_for_generation = fake_commit
        if queue_after_fold:
            queued = False
            original_check = session._check_cancelled

            def fake_check(generation=0):
                nonlocal queued
                if tool_batches >= 1 and not queued:
                    queued = True
                    session.queue_message("queued-after-fold")
                return original_check(generation)

            session._check_cancelled = fake_check
        if private_mutate_to is not _UNSET:
            before_send = list(session.messages)
            try:
                session.send("must not persist after private mutation")
            except ValueError:
                assert session.messages == before_send
                raise
        else:
            session.send("exercise the main loop")
        if second_send:
            session.send("exercise a subsequent send")
        result = {
            "model_calls": model_calls,
            "tool_batches": tool_batches,
            "individual_calls": individual_calls,
            "assistant_call_ids": [
                call.id for message in session.messages for call in message.tool_calls
            ],
            "tool_result_ids": [
                message.tool_call_id
                for message in session.messages
                if message.tool_call_id is not None
            ],
            "infos": ui.infos,
            "states": ui.states,
            "final_text": session.messages[-1].text,
            "history_text": "\n".join(message.text for message in session.messages),
        }
        reset_storage()
        return result


class MainToolTurnCapTest(unittest.TestCase):
    def tearDown(self) -> None:
        reset_storage()

    def test_default_remains_unlimited(self) -> None:
        result = run_session()
        self.assertEqual(result["model_calls"], 4)
        self.assertEqual(result["tool_batches"], 3)
        self.assertEqual(result["final_text"], "done")
        self.assertEqual(result["states"][-1], "idle")
        self.assertEqual(result["assistant_call_ids"], result["tool_result_ids"])

    def test_cap_one_stops_before_second_model_turn(self) -> None:
        result = run_session(1)
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(result["tool_batches"], 1)
        self.assertEqual(result["states"][-1], "idle")
        self.assertIn("Main tool turn limit reached (1)", result["infos"][0])

    def test_cap_two_stops_before_third_model_turn(self) -> None:
        result = run_session(2)
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["tool_batches"], 2)
        self.assertEqual(result["states"][-1], "idle")
        self.assertIn("Main tool turn limit reached (2)", result["infos"][0])
        self.assertEqual(result["assistant_call_ids"], result["tool_result_ids"])

    def test_multi_call_batch_counts_as_one_turn(self) -> None:
        result = run_session(1, batch_size=2)
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(result["tool_batches"], 1)
        self.assertEqual(result["individual_calls"], 2)
        self.assertEqual(result["assistant_call_ids"], result["tool_result_ids"])

    def test_setting_validation(self) -> None:
        self.assertEqual(validate_value("tools.main_max_turns", -1), -1)
        self.assertEqual(validate_value("tools.main_max_turns", 25), 25)
        self.assertEqual(validate_value("tools.main_max_turns", "25"), 25)
        self.assertEqual(validate_value("tools.main_max_turns", 201, clamp_range=True), 200)
        for invalid in (-2, 0):
            with self.subTest(clamped_invalid=invalid), self.assertRaises(ValueError):
                validate_value("tools.main_max_turns", invalid, clamp_range=True)
        for invalid in (0, -2, 201, False, True, None, "2.5", 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_value("tools.main_max_turns", invalid)

    def test_constructor_validation(self) -> None:
        for invalid in (0, -2, 201, False, True, None, "2", 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run_session(invalid)

    def test_queued_input_during_tool_fold_gets_fresh_budget(self) -> None:
        result = run_session(1, queue_during_tools=True)
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["tool_batches"], 2)
        self.assertIn("queued-during-tools", result["history_text"])

    def test_queued_input_at_cap_boundary_gets_fresh_budget(self) -> None:
        result = run_session(1, queue_after_fold=True)
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["tool_batches"], 2)
        self.assertIn("queued-after-fold", result["history_text"])
        self.assertEqual(len(result["infos"]), 1)
        self.assertIn("Main tool turn limit reached (1)", result["infos"][0])

    def test_normal_text_response_queue_gets_fresh_budget(self) -> None:
        result = run_session(2, queue_on_text_response=True)
        self.assertEqual(result["model_calls"], 4)
        self.assertEqual(result["tool_batches"], 3)
        self.assertIn("queued-normal-text-response", result["history_text"])
        self.assertEqual(result["assistant_call_ids"], result["tool_result_ids"])

    def test_race_before_fold_commit_gets_fresh_budget(self) -> None:
        result = run_session(1, queue_before_fold_commit=True)
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["tool_batches"], 2)
        self.assertIn("queued-before-fold-commit", result["history_text"])
        self.assertEqual(result["assistant_call_ids"], result["tool_result_ids"])

    def test_post_construction_mutation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_session(1, mutate_to=0)

    def test_private_mutation_fails_before_user_persistence(self) -> None:
        with self.assertRaises(ValueError):
            run_session(1, private_mutate_to=0)

    def test_cli_argument_parsing(self) -> None:
        env = dict(os.environ)
        for valid in ("-1", "1", "200"):
            with self.subTest(valid=valid):
                completed = subprocess.run(
                    [sys.executable, "-m", "turnstone.cli", "--main-max-turns", valid, "--help"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
        for invalid in ("0", "-2", "201", "2.5", "abc"):
            with self.subTest(invalid=invalid):
                completed = subprocess.run(
                    [sys.executable, "-m", "turnstone.cli", "--main-max-turns", invalid, "--help"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(completed.returncode, 2, completed.stderr)

    def test_subsequent_send_works_after_cap(self) -> None:
        result = run_session(2, second_send=True)
        self.assertEqual(result["model_calls"], 4)
        self.assertEqual(result["tool_batches"], 3)
        self.assertEqual(result["final_text"], "done")
        self.assertEqual(result["states"][-1], "idle")


if __name__ == "__main__":
    unittest.main()
