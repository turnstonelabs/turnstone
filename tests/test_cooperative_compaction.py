"""Tests for provider-anchored context fullness and cooperative compaction.

Covers the pieces that make compaction agree with tool-output truncation about
how full the context is, and that let the model reach a stopping point before
the harness collapses the transcript:

- ``_estimated_prompt_tokens`` — the single fullness measure (provider
  ``prompt_tokens`` + post-calibration delta, with a local fallback).
- ``_maybe_compact_midturn`` / ``_do_auto_compact`` — the soft-advise /
  hard-compact escalation and the shared compaction action.
- the ``_compaction_advised`` latch lifecycle and the ``compaction_pending``
  advisory plumbing.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests._session_helpers import make_result, make_session
from turnstone.core.compaction import (
    CompactionIrreducibleError,
    CompactionPolicy,
    SummaryResult,
    SummaryRuntime,
)
from turnstone.core.completion_recovery import is_context_overflow
from turnstone.core.session import (
    COMPACTION_SOURCE,
    COMPACTION_SUMMARY_LABEL,
    GenerationCancelled,
)
from turnstone.core.storage import get_storage
from turnstone.core.trajectory import dicts_from_turns, turns_from_dicts


@pytest.fixture
def session(tmp_db, mock_openai_client):
    """ChatSession with a small window so thresholds are easy to reason about.

    context_window=10_000, auto_compact_pct default 0.8 → soft=8000,
    hard=min(0.95, 0.9)*10_000=9000.  Built via the shared ``make_session``
    factory so the session shape stays in lockstep with the sibling
    truncation/compaction suites that read the same fullness measure.
    """
    s = make_session(
        client=mock_openai_client,
        context_window=10_000,
        max_tokens=1_000,
        tool_timeout=10,
    )
    get_storage().register_workstream(
        s.ws_id,
        user_id=s._user_id,
        kind=s._kind,
        parent_ws_id=s._parent_ws_id,
    )
    return s


def _summary_runtime(
    session,
    *,
    my_generation: int = 0,
) -> SummaryRuntime:
    """Build the foreground adapter while engine tests target its real owner."""

    return session._build_summary_runtime(
        session._primary_lane(),
        my_generation=my_generation,
    )


def _summarize_blocks(session, blocks, *, my_generation: int = 0):
    return session._compaction_engine.summarize_blocks(
        blocks,
        _summary_runtime(session, my_generation=my_generation),
    )


def _summarize_once(session, system_prompt, body, *, my_generation: int = 0):
    return session._compaction_engine.summarize_once(
        system_prompt,
        body,
        _summary_runtime(session, my_generation=my_generation),
    )


def _mock_policy(*, owed=False, over_soft=False, over_hard=False):
    """Return a policy-shaped mock for lifecycle wiring tests."""

    policy = MagicMock(spec=CompactionPolicy)
    policy.owed.side_effect = owed if callable(owed) else None
    policy.owed.return_value = owed if not callable(owed) else False
    policy.over_soft.return_value = over_soft
    policy.over_hard.return_value = over_hard
    return policy


# ---------------------------------------------------------------------------
# _estimated_prompt_tokens — the shared fullness measure
# ---------------------------------------------------------------------------


class TestEstimatedPromptTokens:
    def test_falls_back_to_local_without_usage(self, session):
        """Before the first API call there is no provider anchor.

        Tools cleared so the fallback is the pure system + message sum; the
        tool-def augmentation of the same fallback is pinned separately by
        ``TestProactiveToolDefFallback``.
        """
        session._tools = []
        session._last_usage = None
        session._system_tokens = 500
        session._msg_tokens = [100, 200]
        assert session._estimated_prompt_tokens() == 800

    def test_anchors_to_provider_usage_plus_delta(self, session):
        """Provider prompt_tokens is ground truth; only post-calibration
        messages are estimated on top (system + tool-def + cached prefix are
        all already inside prompt_tokens)."""
        session._last_usage = {"prompt_tokens": 8000}
        session._calibrated_msg_count = 2
        session._msg_tokens = [1, 1, 300, 50]  # delta = msgs after index 2
        assert session._estimated_prompt_tokens() == 8000 + 350

    def test_clamps_stale_calibrated_count(self, session):
        """A stale calibration index (post-compaction / mutation) must not
        over-slice into a negative/garbage delta."""
        session._last_usage = {"prompt_tokens": 5000}
        session._calibrated_msg_count = 99  # > len(_msg_tokens)
        session._msg_tokens = [10, 20]
        assert session._estimated_prompt_tokens() == 5000


# ---------------------------------------------------------------------------
# _maybe_compact_midturn — soft-advise / hard-compact escalation
# ---------------------------------------------------------------------------


class TestMidturnCompactionPolicy:
    def test_below_soft_threshold_is_noop(self, session):
        with (
            patch.object(session, "_estimated_prompt_tokens", return_value=7_000),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_append_system_turn") as advise,
        ):
            session._maybe_compact_midturn()
        compact.assert_not_called()
        advise.assert_not_called()
        assert session._compaction_advised is False

    def test_first_crossing_advises_not_compacts(self, session):
        """Regression for the dead-zone bug: the provider reported ~85% while
        the old naive estimate (system + msgs) was far under the 80% soft
        threshold, so mid-turn compaction never fired and the model flailed on
        truncated output.  Now the provider-anchored estimate crosses soft and
        the model is advised to wrap up first."""
        # Naive estimate is ~10% of the window...
        session._system_tokens = 1_000
        session._msg_tokens = [1, 1]
        session._calibrated_msg_count = 2
        assert session._system_tokens + sum(session._msg_tokens) < 8_000
        # ...but the provider counted 8_500 (tool defs + history) = 85%.
        session._last_usage = {"prompt_tokens": 8_500}
        session._compaction_advised = False

        with (
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_append_system_turn") as advise,
        ):
            session._maybe_compact_midturn()

        compact.assert_not_called()
        advise.assert_called_once()
        assert advise.call_args.args[0] == "compaction_pending"
        assert session._compaction_advised is True

    def test_continue_after_advisory_compacts(self, session):
        """Already advised + still over soft → the model kept working, compact."""
        session._generation = 7
        session._compaction_advised = True
        with (
            patch.object(session, "_estimated_prompt_tokens", return_value=8_500),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_append_system_turn") as advise,
        ):
            session._maybe_compact_midturn(my_generation=7)
        # my_generation threads through so the compaction swap stays generation-guarded.
        compact.assert_called_once_with("mid-turn", my_generation=7)
        advise.assert_not_called()

    def test_hard_ceiling_compacts_without_advisory(self, session):
        """Over the hard ceiling → no turn to spare, compact even if never
        advised."""
        session._generation = 7
        session._compaction_advised = False
        with (
            patch.object(session, "_estimated_prompt_tokens", return_value=9_500),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_append_system_turn") as advise,
        ):
            session._maybe_compact_midturn(my_generation=7)
        compact.assert_called_once_with("mid-turn", my_generation=7)
        advise.assert_not_called()

    def test_cancel_before_midturn_advisory_refuses_publication(self, session):
        """A Stop after the tool fold must not append a stale compaction nudge."""
        session._generation = 7
        session._cancel_event.set()
        with (
            patch.object(session, "_estimated_prompt_tokens", return_value=8_500),
            patch.object(session, "_append_system_turn") as advise,
            pytest.raises(GenerationCancelled),
        ):
            session._maybe_compact_midturn(my_generation=7)
        advise.assert_not_called()
        assert session._compaction_advised is False

    def test_do_auto_compact_rounds_percentage(self, session):
        """The start event's pct uses round(), not int() — 0.58 must render 58,
        not the float-truncated 57.  The auto notice rides the on_compaction
        start payload now (where/pct), not an on_info string."""
        session.auto_compact_pct = 0.58
        with (
            patch.object(session, "_compact_messages_impl", return_value=True) as impl,
            patch.object(session, "_print_status_line"),
            patch.object(session.ui, "on_compaction") as on_compaction,
        ):
            session._do_auto_compact("mid-turn")
        impl.assert_called_once_with(True, 0, 0, False, compaction_id=1)
        start = on_compaction.call_args_list[0].args[0]
        assert start["phase"] == "start"
        assert start["trigger"] == "auto"
        assert start["pct"] == 58
        assert start["where"] == "mid-turn"

    def test_overflow_auto_compact_start_carries_no_pct(self, session):
        """The context-overflow retry path compacts with auto=True but never
        evaluated the percentage threshold — its start event must not claim
        one (the CLI would print a fabricated 'prompt exceeds N%' notice
        contradicting the overflow notice above it)."""
        session._generation = 3
        with (
            patch.object(session, "_compact_messages_impl", return_value=True),
            patch.object(session.ui, "on_compaction") as on_compaction,
        ):
            session._compact_messages(auto=True, my_generation=3)
        start = on_compaction.call_args_list[0].args[0]
        assert start["phase"] == "start"
        assert start["trigger"] == "auto"
        assert "pct" not in start

    def test_cancel_before_compaction_start_emits_no_lifecycle_event(self, session):
        session._generation = 3
        session._cancel_event.set()
        with (
            patch.object(session.ui, "on_compaction") as on_compaction,
            patch.object(session, "_compact_messages_impl") as impl,
            pytest.raises(GenerationCancelled),
        ):
            session._compact_messages(auto=True, my_generation=3)
        on_compaction.assert_not_called()
        impl.assert_not_called()


# ---------------------------------------------------------------------------
# Latch lifecycle + advisory plumbing
# ---------------------------------------------------------------------------


class TestCompactionLatch:
    def test_stale_latch_cleared_on_send(self, session):
        """A latch left True by a prior abnormal exit (cancel / error /
        superseded / resume) must not survive into the next send and trigger an
        advisory-skipping compaction.  send() entry clears it."""
        session.messages = turns_from_dicts([{"role": "user", "content": "hi"}])
        session._msg_tokens = [1]
        session._title_generated = True  # don't spawn the auto-title daemon
        session._compaction_advised = True  # stale latch from a prior turn

        with (
            patch.object(session, "_stream_response", return_value=make_result("done")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch.object(session, "_compact_messages"),
            patch("turnstone.core.session.save_message"),
        ):
            session.send("hello")

        assert session._compaction_advised is False

    def test_compact_messages_clears_latch_even_when_it_bails(self, session):
        """_compact_messages must clear the latch on every attempt — including
        its early-return guards — so a bailed forced compaction falls back to
        the advisory grace state instead of retry-storming."""
        session._compaction_advised = True
        # One message → hits the "Not enough messages to compact" early return.
        session.messages = turns_from_dicts([{"role": "user", "content": "hi"}])
        session._compact_messages(auto=True)
        assert session._compaction_advised is False


class TestEndOfTurnAutoResume:
    """End-of-turn: a cooperative stop (model wound down so we could compact)
    resumes after compaction; a natural finish goes idle."""

    def test_advised_stop_resumes_after_compaction(self, session):
        """Latch True at the stop → after compaction a user turn re-prompts the
        model to continue (the loop does not break to idle)."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True

        # send() entry resets the latch, so simulate the mid-turn advisory
        # firing *during* the first stream (latch True), then the model stops.
        calls = {"n": 0}

        def stream(*_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                session._compaction_advised = True  # advisory fired this turn
                return make_result("paused; plan recorded")
            return make_result("done")

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch.object(session, "_estimated_prompt_tokens", return_value=9_999),
            patch.object(session, "_do_auto_compact"),
            patch.object(session, "_append_user_turn") as resume,
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        # send() also appends the user input ("go") via _append_user_turn, so
        # filter for the resume turn specifically (tagged source=compaction_resume).
        resume_calls = [
            c for c in resume.call_args_list if c.kwargs.get("source") == "compaction_resume"
        ]
        assert len(resume_calls) == 1

    def test_natural_finish_idles_without_resume(self, session):
        """Latch False at the stop (task genuinely done) → compact, then idle;
        no auto-resume."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        session._compaction_advised = False

        with (
            patch.object(session, "_stream_response", return_value=make_result("done")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state") as emit_state,
            # Over soft (8000) but UNDER hard (9000): isolates the end-of-turn
            # trigger this test targets.  A value over hard would ALSO trip the
            # proactive pre-send compaction (covered by TestProactivePreSend),
            # double-counting the mocked compactor.
            patch.object(session, "_estimated_prompt_tokens", return_value=8_500),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_append_user_turn") as resume,
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        compact.assert_called_once()
        # No resume turn (only the user input "go" was appended).
        assert not [
            c for c in resume.call_args_list if c.kwargs.get("source") == "compaction_resume"
        ]
        assert any(call.args == ("idle",) for call in emit_state.call_args_list)

    def test_no_resume_when_compaction_bails(self, session):
        """q-1 regression: if compaction bails (returns False — summary error /
        too-large / too-few), the resume must NOT fire — there's no summary to
        continue from."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        calls = {"n": 0}

        def stream(*_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                session._compaction_advised = True  # advised stop
                return make_result("paused")
            return make_result("done")

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch.object(session, "_estimated_prompt_tokens", return_value=9_999),
            patch.object(session, "_do_auto_compact", return_value=False),  # bailed
            patch.object(session, "_append_user_turn") as resume,
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        assert not [
            c for c in resume.call_args_list if c.kwargs.get("source") == "compaction_resume"
        ]

    @pytest.mark.parametrize("terminal", ["successor", "stop"])
    def test_terminal_after_compaction_refuses_resume_turn_and_save(self, session, terminal):
        """A completed compaction does not authorize a stale synthetic turn.

        The terminal edge lands as ``_do_auto_compact`` returns — after the
        successful end-of-turn compaction, before the raw
        ``compaction_resume`` publication.  A force successor and Stop must
        both refuse the in-memory append and its matching persistence write;
        otherwise the abandoned frame can inject a user turn into the next
        generation (or resurrect work the operator stopped).
        """
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True

        def stream(*_args, **_kwargs):
            session._compaction_advised = True
            return make_result("paused; plan recorded")

        def compact_then_terminal(*_args, **_kwargs):
            if terminal == "successor":
                session._claim_generation()
            else:
                session.cancel()
            return True

        append_user_turn = session._append_user_turn
        with (
            patch.object(session, "_stream_response", side_effect=stream) as stream_response,
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            # Over soft, under hard: the only compaction is the end-of-turn
            # cooperative one whose resume tail this test targets.
            patch.object(session, "_estimated_prompt_tokens", return_value=8_500),
            patch.object(session, "_do_auto_compact", side_effect=compact_then_terminal) as compact,
            patch.object(session, "_append_user_turn", wraps=append_user_turn) as append,
            patch("turnstone.core.session.save_message") as save,
        ):
            session.send("go")

        stream_response.assert_called_once()
        compact.assert_called_once()
        assert compact.call_args.kwargs["carry_spill"] is True
        assert not [
            call
            for call in append.call_args_list
            if call.kwargs.get("source") == "compaction_resume"
        ]
        assert not [
            call for call in save.call_args_list if call.kwargs.get("source") == "compaction_resume"
        ]

    def test_resume_preserves_alternation(self, session):
        """The auto-resume must not produce two consecutive user turns — some
        providers require strict user/assistant alternation.  Compaction leaves
        a trailing assistant (summary) turn, and the resume user turn follows
        it.  Drives the real compaction + resume end to end."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "do the task"},
                {"role": "assistant", "content": "on it"},
            ]
        )
        session._msg_tokens = [5, 5]
        session._title_generated = True
        session.compact_max_tokens = 100  # positive summary budget at ctx=10k
        session._system_tokens = 0

        summary = SimpleNamespace(
            content="## Open tasks\nfinish it",
            finish_reason="stop",
            producer="summary-producer",
        )
        n = {"i": 0}

        def stream(*_a, **_k):
            n["i"] += 1
            if n["i"] == 1:
                session._compaction_advised = True  # advisory fired this turn
                return make_result("pausing to compact")
            return make_result("all done")

        def est(*_a, **_k):
            return 9_999 if n["i"] <= 1 else 10  # over threshold only on the stop turn

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch.object(session, "_estimated_prompt_tokens", side_effect=est),
            patch.object(session, "_utility_completion", return_value=summary),
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        roles = [m["role"] for m in dicts_from_turns(session.messages)]
        assert not any(roles[i] == roles[i + 1] == "user" for i in range(len(roles) - 1)), (
            f"consecutive user turns: {roles}"
        )
        # The resume genuinely happened: a user turn sits after the summary.
        assert "assistant" in roles and roles[-1] != "user"


class TestCompactBeforeTruncate:
    """#2: tail-preserving compaction keeps the in-flight tool-call turn so the
    fresh tool results aren't orphaned, gated by the shared _compaction_owed."""

    def test_preserve_tail_keeps_in_flight_tool_call(self, session):
        """compact(preserve_tail=1) summarizes the older history but keeps the
        last (assistant tool-call) turn verbatim — so a tool result appended
        after it still has its matching tool_use."""
        session.compact_max_tokens = 100  # positive summary budget at ctx=10k
        session._system_tokens = 0
        tc = {"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "do it"},
                {"role": "assistant", "content": "older reply"},
                {"role": "user", "content": "more"},
                {"role": "assistant", "content": "", "tool_calls": [tc]},  # in-flight
            ]
        )
        session._msg_tokens = [5, 5, 5, 5]
        summary = SimpleNamespace(
            content="dense summary", finish_reason="stop", producer="summary-producer"
        )

        with patch.object(session, "_utility_completion", return_value=summary):
            session._compact_messages(auto=True, preserve_tail=1)

        wire = dicts_from_turns(session.messages)
        # [summary_user, summary_asst, preserved assistant-tool-call]
        assert wire[0]["role"] == "user" and "[Conversation summary]" in wire[0]["content"]
        assert wire[1]["role"] == "assistant"
        assert wire[-1]["role"] == "assistant" and wire[-1].get("tool_calls")
        # The tool_call survived, so a tool result for call_1 won't orphan.
        ids = [t["id"] for m in wire if m.get("tool_calls") for t in m["tool_calls"]]
        assert "call_1" in ids

    def test_compaction_owed_predicate(self, session):
        policy = session._compaction_policy()
        # over hard ceiling (>9000) → owed regardless of the latch
        assert policy.owed(9_500, advised=False) is True
        # over soft (>8000) → owed only when advised
        assert policy.owed(8_500, advised=True) is True
        assert policy.owed(8_500, advised=False) is False
        # under soft → never owed
        assert policy.owed(7_000, advised=True) is False

    def test_owed_compaction_runs_before_truncation_in_tool_path(self, session):
        """Wiring: in the tool path, an owed compaction fires with preserve_tail=1
        before the truncation budget is sized."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        tc = {"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        n = {"i": 0}

        def stream(*_a, **_k):
            n["i"] += 1
            if n["i"] == 1:
                return make_result("", tool_calls=[tc])
            return make_result("done")

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_execute_tools", return_value=([("call_1", "out")], "")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            # Owed on the tool turn (pre-truncation); _estimated_prompt_tokens stays
            # small so the end-of-turn path doesn't also compact.
            patch.object(
                session,
                "_compaction_policy",
                return_value=_mock_policy(owed=lambda *_a, **_k: n["i"] == 1),
            ),
            patch.object(session, "_maybe_compact_midturn"),  # isolate the pre-truncation call
            patch.object(session, "_do_auto_compact") as compact,
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        assert any(
            c.args == ("mid-turn",) and c.kwargs.get("preserve_tail") == 1
            for c in compact.call_args_list
        ), compact.call_args_list

    def test_pre_attempt_suppresses_second_midturn_compaction(self, session):
        """q-2: when an owed compaction already fired pre-truncation
        (``pre_attempted_compact=True``), the post-truncation
        ``_maybe_compact_midturn`` is skipped — re-running would double the
        summary work (and could retry-storm a failed summary)."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        tc = {"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        n = {"i": 0}

        def stream(*_a, **_k):
            n["i"] += 1
            if n["i"] == 1:
                return make_result("", tool_calls=[tc])
            return make_result("done")

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_execute_tools", return_value=([("call_1", "out")], "")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            # Owed on the tool turn → the pre-truncation compaction fires.
            patch.object(
                session,
                "_compaction_policy",
                return_value=_mock_policy(owed=lambda *_a, **_k: n["i"] == 1),
            ),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_maybe_compact_midturn") as midturn,
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        # The pre-truncation compaction actually fired (preserve_tail=1)...
        assert any(
            c.args == ("mid-turn",) and c.kwargs.get("preserve_tail") == 1
            for c in compact.call_args_list
        ), compact.call_args_list
        # ...so the post-truncation mid-turn compaction is suppressed.
        midturn.assert_not_called()

    def test_no_pre_attempt_runs_midturn_compaction(self, session):
        """q-2 sibling: with nothing owed pre-truncation
        (``pre_attempted_compact=False``), the post-truncation
        ``_maybe_compact_midturn`` runs once for the tool turn."""
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        tc = {"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        n = {"i": 0}

        def stream(*_a, **_k):
            n["i"] += 1
            if n["i"] == 1:
                return make_result("", tool_calls=[tc])
            return make_result("done")

        with (
            patch.object(session, "_stream_response", side_effect=stream),
            patch.object(session, "_execute_tools", return_value=([("call_1", "out")], "")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            # Never owed → no pre-truncation compaction this iteration.
            patch.object(
                session,
                "_compaction_policy",
                return_value=_mock_policy(owed=False),
            ),
            patch.object(session, "_do_auto_compact") as compact,
            patch.object(session, "_maybe_compact_midturn") as midturn,
            # Room for the tool result whatever the base prompt's size (the
            # file tools' descriptions name the checkout path), so the
            # zero-budget backstop stays out of this test.
            patch.object(session, "_remaining_token_budget", return_value=1_000),
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        # No pre-truncation (preserve_tail) compaction happened...
        assert not any(c.kwargs.get("preserve_tail") == 1 for c in compact.call_args_list), (
            compact.call_args_list
        )
        # ...so the post-truncation mid-turn compaction runs once for the tool turn.
        midturn.assert_called_once()

    @pytest.mark.parametrize("terminal", ["successor", "close"])
    def test_zero_budget_raw_status_tail_refuses_stale_continuation(self, session, terminal):
        """The zero-budget branch owns its own post-compact status publish.

        Unlike the regular paths it calls ``_compact_messages`` directly, then
        refreshes status at the raw call site.  Retire the generation as that
        successful compaction returns: the refresh must be suppressed and the
        old frame must stop before truncating/folding the tool result or issuing
        another model request.
        """
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "x", "arguments": "{}"},
        }

        def compact_then_terminal(*_args, **_kwargs):
            if terminal == "successor":
                abandoned, persistence_error = session.force_abandon_generation(
                    target_is_current=lambda: True,
                    clear_target=lambda: True,
                    publish_abandoned=lambda: None,
                )
                assert abandoned is True
                assert persistence_error is None
            else:
                session.close()
            return True

        with (
            patch.object(
                session,
                "_stream_response",
                return_value=make_result("", tool_calls=[tool_call]),
            ) as stream_response,
            patch.object(session, "_execute_tools", return_value=([("call_1", "output")], "")),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_emit_state"),
            patch.object(session, "_estimated_prompt_tokens", return_value=0),
            patch.object(
                session,
                "_compaction_policy",
                return_value=_mock_policy(owed=False),
            ),
            patch.object(session, "_remaining_token_budget", return_value=0),
            patch.object(
                session, "_compact_messages", side_effect=compact_then_terminal
            ) as compact,
            patch.object(session, "_print_status_line") as status,
            patch.object(session, "_truncate_output") as truncate,
            patch.object(session, "_maybe_compact_midturn") as midturn,
            patch("turnstone.core.session.save_message") as save,
        ):
            session.send("go")

        stream_response.assert_called_once()
        compact.assert_called_once()
        assert compact.call_args.kwargs["where"] == "mid-turn, tool-result budget exhausted"
        # One status update belongs to the completed provider response.  The
        # raw post-compaction refresh is the forbidden second call.
        assert status.call_count == 1
        truncate.assert_not_called()
        midturn.assert_not_called()
        tool_saves = [call for call in save.call_args_list if call.args[1] == "tool"]
        if terminal == "successor":
            # A force successor may retire an accepted assistant tool block
            # only after synthesizing its matching TOOL receipt.  The old raw
            # generation claim represented a structurally invalid state that
            # production now correctly refuses.
            assert len(tool_saves) == 1
            assert "Force-cancelled" in tool_saves[0].args[2]
        else:
            assert not tool_saves


# ---------------------------------------------------------------------------
# Chunked / hierarchical summary compaction
# ---------------------------------------------------------------------------


class TestPackBlocks:
    """``_pack_blocks`` greedily packs formatted blocks into batches that each
    fit the budget, in order, with no drops and no reordering."""

    def test_preserves_all_blocks_and_order(self, session):
        blocks = [f"block-{i}-{'x' * 50}" for i in range(10)]
        batches = session._compaction_engine.pack_blocks(blocks, budget_chars=200)
        flat = [b for batch in batches for b in batch]
        assert flat == blocks  # every block present, order preserved
        assert all(batch for batch in batches)  # never an empty batch

    def test_each_batch_within_budget(self, session):
        budget = 200
        blocks = ["a" * 80 for _ in range(12)]
        batches = session._compaction_engine.pack_blocks(blocks, budget_chars=budget)
        for batch in batches:
            assert len("\n\n".join(batch)) <= budget

    def test_boundary_block_exactly_at_budget(self, session):
        budget = 100
        exact = "y" * budget  # len == budget: fits a batch, not oversized
        blocks = ["short", exact, "tail"]
        batches = session._compaction_engine.pack_blocks(blocks, budget_chars=budget)
        flat = [b for batch in batches for b in batch]
        assert flat == blocks  # order + presence
        assert exact in flat  # untouched, not truncated
        for batch in batches:
            assert len("\n\n".join(batch)) <= budget

    def test_oversized_lone_block_truncated_in_own_batch(self, session):
        budget = 100
        huge = "z" * 500  # > budget → its own truncated batch
        blocks = ["before", huge, "after"]
        batches = session._compaction_engine.pack_blocks(blocks, budget_chars=budget)
        flat = [b for batch in batches for b in batch]
        assert flat[0] == "before" and flat[-1] == "after"  # neighbours survive
        truncated = [b for b in flat if "[truncated" in b]
        assert len(truncated) == 1
        assert len(truncated[0]) <= budget
        assert truncated[0].startswith("z")  # head preserved
        for batch in batches:
            assert len("\n\n".join(batch)) <= budget


class TestSummaryInputBudget:
    """``_summary_input_budget_chars`` derives the per-call input budget from the
    context window, reserving the output and prompt overhead."""

    def test_scales_with_context_window(self, session):
        session.compact_max_tokens = 100
        session.context_window = 20_000
        smaller = session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))
        session.context_window = 40_000
        larger = session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))
        assert larger > smaller

    def test_subtracts_output_reserve(self, session):
        session.context_window = 50_000
        session.compact_max_tokens = 100
        small_reserve = session._compaction_engine.summary_input_budget_chars(
            _summary_runtime(session)
        )
        session.compact_max_tokens = 20_000  # larger output reserve
        large_reserve = session._compaction_engine.summary_input_budget_chars(
            _summary_runtime(session)
        )
        assert large_reserve < small_reserve  # less room left for input

    def test_budget_never_exceeds_true_input_capacity(self, session):
        """Review (Copilot): the _MIN_SUMMARY_BUDGET_CHARS floor must not push the
        budget above what actually fits — output reserve + budgeted input + prompt
        must stay within context_window, or the summary call overflows on a tiny
        window instead of bailing.  Without the cap the floor (2000 chars) exceeds
        capacity here and the call would overflow."""
        session.context_window = 1200
        session.compact_max_tokens = 1200
        session._system_tokens = 0
        budget_chars = session._compaction_engine.summary_input_budget_chars(
            _summary_runtime(session)
        )
        prompt_tokens = int(
            (
                len(session._compaction_engine.COMPACTOR_SYSTEM_PROMPT)
                + len(session._compaction_engine.COMPACT_USER_PREFIX)
            )
            / session._chars_per_token
        )
        # The full summary call (output reserve + budgeted input + prompt) fits.
        total = (
            session._compaction_engine.summary_output_tokens(_summary_runtime(session))
            + budget_chars / session._chars_per_token
            + prompt_tokens
        )
        assert total <= session.context_window


class TestChunkedCompaction:
    """The chunked driver: one call when it all fits, recursion when it doesn't,
    and atomicity on a mid-chunk failure."""

    def test_single_batch_is_exactly_one_completion_call(self, session):
        """When everything fits one batch, compaction is a single model call —
        preserving today's behavior (and the existing tests that assume it)."""
        session.compact_max_tokens = 100
        session._system_tokens = 0
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "did the thing"},
            ]
        )
        session._msg_tokens = [5, 5]
        summary = SimpleNamespace(
            content="## Decisions\ndense",
            finish_reason="stop",
            producer="summary-producer",
        )

        with patch.object(session, "_utility_completion", return_value=summary) as uc:
            assert session._compact_messages(auto=True) is True

        assert uc.call_count == 1
        assert len(session.messages) == 2  # summary_user + summary_asst

    def test_multi_batch_recurses_terminates_and_stays_within_budget(self, session):
        """Core regression: many messages with a tiny per-message token estimate
        (the OLD prefix budget would pass them all in one shot) but a formatted
        size that needs several batches.  Every summary call's body must fit
        ``_summary_input_budget_chars`` — the overflow the chunking fixes — and
        the recursion must terminate with a real, shrunk summary."""
        session.context_window = 5_000
        session.compact_max_tokens = 4_000  # squeezes the input budget to the floor
        session._system_tokens = 0
        budget = session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))

        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"msg-{i:02d} " + "c" * 200,
                }
                for i in range(30)
            ]
        )
        session._msg_tokens = [1] * 30  # tiny token estimate; OLD code selects all

        recorded: list[int] = []

        def fake_uc(messages, **_kwargs):
            body = messages[1].text
            prefix = session._compaction_engine.COMPACT_USER_PREFIX
            if body.startswith(prefix):
                body = body[len(prefix) :]
            recorded.append(len(body))
            return SimpleNamespace(
                content="PARTIAL", finish_reason="stop", producer="summary-producer"
            )

        with patch.object(session, "_utility_completion", side_effect=fake_uc):
            result = session._compact_messages(auto=True)

        assert result is True
        assert len(session.messages) < 30  # genuinely shrank
        assert len(recorded) > 1  # multi-batch: recursion happened
        assert all(n <= budget for n in recorded)  # never overflow the summary call

    def test_recursive_compaction_pins_one_exact_lane(self, session):
        """Leaf summaries and the recursive merge share the transaction's lane."""
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"message-{i}: " + "x" * 200,
                }
                for i in range(6)
            ]
        )
        session._msg_tokens = [1] * len(session.messages)
        pinned_lane = session._primary_lane()
        seen_runtimes: list[SummaryRuntime] = []
        prompts: list[str] = []

        def fake_once(system_prompt, _body, runtime):
            # Ancillary post-fold accounting may resolve capabilities again, but
            # recursive summarization itself must not re-resolve its lane.
            assert primary_lane.call_count == 1
            seen_runtimes.append(runtime)
            prompts.append(system_prompt)
            return SummaryResult(text="fold", producer="summary-producer")

        with (
            patch.object(session, "_primary_lane", return_value=pinned_lane) as primary_lane,
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=450
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            assert session._compact_messages(auto=False) is True

        assert prompts.count(session._compaction_engine.COMPACTOR_SYSTEM_PROMPT) >= 2
        assert prompts[-1] == session._compaction_engine.COMPACTOR_MERGE_SYSTEM_PROMPT
        assert seen_runtimes and all(runtime is seen_runtimes[0] for runtime in seen_runtimes)

    def test_recursion_depth_ceiling_bails_to_false(self, session):
        """q-3: the ``depth >= _MAX_SUMMARY_DEPTH`` recursion backstop bails to
        False (the "too large" path) without fabricating a summary.

        depth 0 packs into several batches and recurses; depth 1 still has >1
        batch, and ``depth >= 1`` fires the bail.  That the depth-0 calls ran
        first is proven by ``_utility_completion`` being called (≥1) despite the
        False return.
        """
        session.context_window = 5_000
        session.compact_max_tokens = 4_000  # squeezes the input budget
        session._system_tokens = 0
        session._compaction_engine.MAX_SUMMARY_DEPTH = (
            1  # positive, so depth 0 runs before the bail
        )
        budget = session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))

        # ~30 messages, each block bigger than 1/6 of the budget → depth 0 packs
        # into several batches and recurses (depth 0 < MAX).
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"msg-{i:02d} " + "c" * 900,
                }
                for i in range(30)
            ]
        )
        session._msg_tokens = [1] * 30
        before = list(session.messages)

        # Each depth-0 partial is 0.4*budget chars: two pack per batch but not
        # three, so depth 1 still has >1 batch and the depth ceiling bails.
        partial = "P" * ((budget * 2) // 5)
        summary = SimpleNamespace(
            content=partial, finish_reason="stop", producer="summary-producer"
        )

        with patch.object(session, "_utility_completion", return_value=summary) as uc:
            result = session._compact_messages(auto=True)

        assert result is False
        assert session.messages == before  # untouched on the bail
        assert uc.call_count >= 1  # depth-0 ran before the depth-ceiling bail

    def test_irreducible_input_bails_to_false(self, session):
        """A genuinely irreducible case — where even a floor-truncated lone block
        still overflows the window — bails to False (the "too large" path) rather
        than fabricate a summary, leaving the history untouched.

        With per-block splitting the chunker no longer bails on packing alone; it
        bails only when a block truncated to ``_MIN_SUMMARY_BUDGET_CHARS`` STILL
        overflows the model — i.e. no body is small enough to summarize.
        """
        session.context_window = 900
        session.compact_max_tokens = 900
        session._system_tokens = 0
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "u " + "x" * 5000},
                {"role": "assistant", "content": "a " + "y" * 5000},
            ]
        )
        session._msg_tokens = [1, 1]
        before = list(session.messages)

        # Every summary call overflows — even a floor-truncated lone block — so no
        # body is ever small enough to summarize: bail irreducible, history intact.
        def always_overflow(*_a, **_k):
            raise RuntimeError("maximum context length is 900 tokens")

        with patch.object(session, "_utility_completion", side_effect=always_overflow):
            result = session._compact_messages(auto=True)

        assert result is False
        assert session.messages == before  # untouched

    def test_default_config_summary_call_fits_window(self, session):
        """Regression for the keystone bug: at the shipped defaults
        (context_window == compact_max_tokens == 32768, max_output_tokens 64000)
        the old ``min(compact_max_tokens, max_output_tokens)`` reserve ate the
        whole window — the input budget floored to 2000 and the summary call
        requested 32768 output tokens on a 32768 window, overflowing.  Fix 1
        bounds the reserve to half the window, so compaction actually runs.
        """
        session.context_window = 32768
        session.compact_max_tokens = 32768
        # Pin the default-collision scenario regardless of how the fixture's
        # model happens to resolve caps.
        from turnstone.core.providers._protocol import ModelCapabilities

        caps = ModelCapabilities(context_window=32768, max_output_tokens=64000)
        with patch.object(session, "_get_capabilities", return_value=caps):
            assert session._get_capabilities().max_output_tokens == 64000
            # Output reserve never claims more than half the window...
            assert (
                session._compaction_engine.summary_output_tokens(_summary_runtime(session))
                <= session.context_window // 2
            )
            # ...so the input budget is healthy, not floored to 2000.
            assert (
                session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))
                > 10_000
            )

            session._system_tokens = 0
            session.messages = turns_from_dicts(
                [
                    {
                        "role": "user" if i % 2 == 0 else "assistant",
                        "content": f"turn-{i:02d}: " + "word " * 40,
                    }
                    for i in range(8)
                ]
            )
            session._msg_tokens = [1] * 8

            recorded: list[int] = []

            def fake_uc(messages, *, max_tokens, **_kwargs):
                recorded.append(max_tokens)
                return SimpleNamespace(
                    content="## Decisions\ndense",
                    finish_reason="stop",
                    producer="summary-producer",
                )

            with patch.object(session, "_utility_completion", side_effect=fake_uc):
                assert session._compact_messages(auto=True) is True

        # The summary call's output reserve stayed within half the window, and a
        # representative input rides comfortably under the full window alongside it.
        assert recorded  # at least one summary call happened
        out_tokens = recorded[0]
        assert out_tokens <= session.context_window // 2
        rep_input_tokens = (
            session._compaction_engine.summary_input_budget_chars(_summary_runtime(session))
            / session._chars_per_token
        )
        assert out_tokens + rep_input_tokens < session.context_window

    def test_empty_summary_keeps_history(self, session):
        """If the summary model returns empty/reasoning-only content, compaction
        must keep the conversation rather than swap in an empty summary and
        silently discard everything (returning True)."""
        session.compact_max_tokens = 100  # positive summary budget at ctx=10k
        session._system_tokens = 0
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "working on it"},
                {"role": "user", "content": "and the next thing"},
            ]
        )
        session._msg_tokens = [5, 5, 5]
        before = list(session.messages)
        empty = SimpleNamespace(content="", finish_reason="stop", producer="summary-producer")

        with patch.object(session, "_utility_completion", return_value=empty):
            result = session._compact_messages(auto=True)

        assert result is False
        assert session.messages == before  # no swap, no data loss

    def test_post_compaction_anchor_includes_tool_defs(self, session):
        """#4/#9: the synthetic ``_last_usage`` written after a successful
        compaction must fold in tool-def tokens — the same thing the provider
        counts in ``prompt_tokens`` — so the next ``_remaining_token_budget``
        doesn't over-state free space by the whole tool-def count."""
        # A small but non-empty tool set so _tool_def_tokens() > 0 makes the
        # assertion meaningful.
        session._tool_search = None
        session._tools = [
            {
                "type": "function",
                "function": {"name": "noop", "description": "does nothing", "parameters": {}},
            }
        ]
        assert session._tool_def_tokens() > 0  # sanity: tools contribute tokens

        session.compact_max_tokens = 100  # positive summary budget at ctx=10k
        session._system_tokens = 7
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "do the thing"},
                {"role": "assistant", "content": "did the thing"},
            ]
        )
        session._msg_tokens = [5, 5]
        session._last_usage = {"prompt_tokens": 9_000, "total_tokens": 9_000}
        summary = SimpleNamespace(
            content="## Decisions\ndense",
            finish_reason="stop",
            producer="summary-producer",
        )

        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._compact_messages(auto=True) is True

        expected = session._system_tokens + sum(session._msg_tokens) + session._tool_def_tokens()
        assert session._last_usage["prompt_tokens"] == expected

    def test_mid_chunk_failure_leaves_messages_untouched(self, session):
        """Atomicity: batch 1 summarizes, batch 2's call raises non-retryably →
        no partial swap, returns False, ``self.messages`` / ``_msg_tokens`` intact."""
        session.context_window = 5_000
        session.compact_max_tokens = 4_000
        session._system_tokens = 0
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"m{i:02d} " + "c" * 200,
                }
                for i in range(30)
            ]
        )
        session._msg_tokens = [1] * 30
        before = list(session.messages)
        before_toks = list(session._msg_tokens)

        calls = {"n": 0}

        def fake_uc(_messages, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(
                    content="PARTIAL", finish_reason="stop", producer="summary-producer"
                )
            raise RuntimeError("summary backend exploded")  # non-retryable

        with patch.object(session, "_utility_completion", side_effect=fake_uc):
            result = session._compact_messages(auto=True)

        assert result is False
        assert calls["n"] >= 2  # failed part-way through the batches
        assert session.messages == before  # no partial swap
        assert session._msg_tokens == before_toks


class TestProactiveToolDefFallback:
    """The ``_last_usage``-less fallback in ``_estimated_prompt_tokens`` must add a
    tool-def estimate (tools are resent every request) — otherwise a just-resumed
    session undercounts and skips proactive compaction."""

    def test_fallback_includes_tool_defs_when_active(self, session):
        session._last_usage = None
        session._system_tokens = 100
        session._msg_tokens = [10, 20]
        bare = session._system_tokens + sum(session._msg_tokens)
        assert session._get_active_tools()  # sanity: the default tool set is present
        assert session._estimated_prompt_tokens() > bare

    def test_fallback_equals_bare_sum_without_tools(self, session):
        session._tools = []
        session._last_usage = None
        session._system_tokens = 100
        session._msg_tokens = [10, 20]
        assert session._estimated_prompt_tokens() == 130


def test_compaction_advisory_is_registered():
    """The advisory source and template must be wired across both modules so
    ``_append_system_turn('compaction_pending', ...)`` cannot raise."""
    from turnstone.core.metacognition import format_nudge
    from turnstone.core.tool_advisory import SYSTEM_TURN_SOURCES, make_system_turn

    assert "compaction_pending" in SYSTEM_TURN_SOURCES
    text = format_nudge("compaction_pending")
    assert text and "compact" in text.lower()
    turn = make_system_turn("compaction_pending", text)
    assert turn["role"] == "system"
    assert turn["_source"] == "compaction_pending"


# ---------------------------------------------------------------------------
# Context-overflow handling: detection, proactive pre-send compaction (Layer A),
# and the closed-loop adaptive chunker — the resume-rehydration overflow fix.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message,expected",
    [
        # Real overflow messages (vLLM / OpenAI / Anthropic) — must match.
        ("This model's maximum context length is 524288 tokens", True),
        (
            "maximum context length is 524288 tokens ... your prompt contains at "
            "least 523777 input tokens",
            True,
        ),
        ("prompt is too long: 200000 > 100000", True),
        ("the input is too long for this model", True),
        ("Please reduce the length of the input prompt", True),
        ("request exceeds the context window", True),
        # Anthropic (input + max_tokens) and Google/Gemini wordings — match NONE of
        # the old phrase set; regression guard for the centralized detector.
        (
            "input length and max_tokens exceed context limit: 9000 + 4000 > 8000, "
            "decrease input length or max_tokens and try again",
            True,
        ),
        (
            "The input token count (29000) exceeds the maximum number of tokens allowed (28000)",
            True,
        ),
        # Retryable / unrelated — must NOT match (esp. token-quota 429s, which a
        # bare "input tokens" substring would false-match into a hard failure).
        ("rate limit exceeded: 40000 input tokens per minute", False),
        ("This request would exceed your organization's rate limit", False),
        ("Connection refused", False),
        ("invalid api key", False),
    ],
)
def test_is_ctx_overflow_detection(message, expected):
    """Overflow is detected by text, not exception class: vLLM returns the same
    condition as a 400 ``BadRequestError`` on /v1/chat/completions but a 500
    ``InternalServerError`` on /v1/messages."""
    assert is_context_overflow(RuntimeError(message)) is expected


def test_is_ctx_overflow_excludes_recognized_rate_limit_class():
    """A 429 RateLimitError whose token-quota text contains an overflow phrase must
    NOT be classified as overflow.  _stop_retrying calls is_context_overflow with no
    class gate of its own, so without this a retryable rate-limit ("… maximum number
    of tokens allowed per minute …") would be made non-retryable.  The SAME text in
    an unrecognized class is still overflow — proving it's the class gate at work."""

    class RateLimitError(Exception):  # name is in BACKEND_RATE_LIMIT_EXC_NAMES
        pass

    msg = "exceeds the maximum number of tokens allowed per minute"
    assert is_context_overflow(RateLimitError(msg)) is False  # retryable, not overflow
    assert is_context_overflow(RuntimeError(msg)) is True  # unknown class → text decides


def test_format_backend_error_renders_overflow(session):
    """The text-first overflow branch in _format_backend_error renders a clear
    "Context window exceeded" message (with a raw tail) for an exception class
    OUTSIDE BACKEND_KNOWN_EXC_NAMES — the anthropic-compat 500 case — and a
    non-overflow unknown class still falls through to None."""

    class InternalServerError(Exception):  # not in BACKEND_KNOWN_EXC_NAMES
        pass

    msg = session._format_backend_error(
        InternalServerError("This model's maximum context length is 524288 tokens")
    )
    assert msg is not None
    assert "Context window exceeded" in msg
    assert "raw=" in msg
    assert session._format_backend_error(InternalServerError("boom")) is None


def test_generate_title_skips_synthetic_summary_label(session):
    """After a compaction the first 'user' turn is the synthetic [Conversation
    summary] label; _generate_title must not title from it — with no real user
    message it skips regeneration and rebroadcasts the current title, instead of
    issuing a model call that titles the conversation '[Conversation summary]'."""
    session.messages = turns_from_dicts(
        [
            {
                "role": "user",
                "content": COMPACTION_SUMMARY_LABEL,
                "_source": COMPACTION_SOURCE,
            },
            {"role": "assistant", "content": "the dense summary"},
        ]
    )
    with (
        patch.object(session, "_utility_completion") as uc,
        patch.object(session, "ui", new=MagicMock()) as ui_mock,
    ):
        session._generate_title("Existing Title")

    uc.assert_not_called()  # no real user message → no title model call
    ui_mock.on_rename.assert_called_once_with("Existing Title")  # current title rebroadcast


class TestProactivePreSend:
    """Layer A: a send whose history already exceeds the window (e.g. a
    rehydrated resume) compacts BEFORE the first stream call, so an over-window
    payload is never put on the wire."""

    def test_proactive_pre_send_compaction_runs_before_stream(self, session):
        session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
        session._msg_tokens = [1]
        session._title_generated = True
        session._compaction_advised = False
        order: list[str] = []
        forwarded: dict[str, object] = {}

        def fake_compact(*args, **kwargs):
            where = args[0] if args else ""
            order.append(f"compact:{where}")
            if where == "pre-send":  # capture only the Layer-A call, not end-of-turn
                forwarded["preserve_tail"] = kwargs.get("preserve_tail")
            return True

        def fake_stream_response(*_args, **_kwargs):
            order.append("stream")
            return make_result("done")

        with (
            # 9999 > hard (9000) → compaction is owed at send time.
            patch.object(session, "_estimated_prompt_tokens", return_value=9_999),
            patch.object(session, "_plan_metacognitive_nudge", return_value=None),
            patch.object(session, "_do_auto_compact", side_effect=fake_compact),
            patch.object(session, "_stream_response", side_effect=fake_stream_response),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        assert order[0] == "compact:pre-send", order
        assert "stream" in order
        # End-to-end through send(): the pre-existing "task" turn + the just-sent
        # "go" turn, last USER boundary at index 1 → preserve exactly the trailing
        # "go" turn (no nudge fired), pinning len(messages) - boundaries[-1].
        assert forwarded["preserve_tail"] == 1

    def test_pre_send_preserves_user_turn_past_trailing_nudge(self, session):
        """The just-sent user message survives compaction verbatim even when a
        system nudge was appended after it — pre-send preserves from the last USER
        boundary, not messages[-1]."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "old answer"},
                {"role": "user", "content": "THE ACTUAL QUESTION"},
                {"role": "system", "_source": "output_guard", "content": "a trailing nudge"},
            ]
        )
        session._msg_tokens = [1, 1, 1, 1]
        summary = SimpleNamespace(
            content="SUMMARY", finish_reason="stop", producer="summary-producer"
        )

        # The real pre-send preserve computation, then the real _compact_messages.
        boundaries = session._find_turn_boundaries()
        preserve = len(session.messages) - boundaries[-1]
        # Pin the formula: last USER turn at index 2 → preserve the user msg AND the
        # trailing nudge (indices 2,3), i.e. exactly 2 — not 1 (which would drop the
        # user turn under the nudge) and not the whole history.
        assert preserve == 2
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._do_auto_compact("pre-send", preserve_tail=preserve) is True

        texts = [m.text or "" for m in session.messages]
        assert any("THE ACTUAL QUESTION" in t for t in texts)  # user msg verbatim
        assert any("a trailing nudge" in t for t in texts)  # trailing nudge kept too
        assert not any("old answer" in t for t in texts)  # older turns summarized away

    def test_continuation_hint_references_last_summarized_user_message(self, session):
        """When the last user turn is summarized away (reactive, preserve_tail=0),
        the summary carries a ``## Continue`` hint quoting that message so the model
        knows where to resume."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "FIRST question"},
                {"role": "assistant", "content": "first reply"},
                {"role": "user", "content": "LASTQ the recent ask"},
                {"role": "assistant", "content": "second reply"},
            ]
        )
        session._msg_tokens = [1, 1, 1, 1]
        summary = SimpleNamespace(
            content="DENSE SUMMARY", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._do_auto_compact("reactive", preserve_tail=0) is True

        summ = session.messages[1].text or ""  # the summary_asst turn
        assert "## Continue" in summ
        assert "LASTQ the recent ask" in summ

    def test_continuation_hint_skipped_when_last_user_preserved(self, session):
        """When preserve_tail keeps the last user turn verbatim (the pre-send path),
        NO continuation hint is added — the preserved tail already carries the
        message, so a hint would duplicate it and reframe a fresh ask as 'continue
        where we left off'."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "FIRST question"},
                {"role": "assistant", "content": "first reply"},
                {"role": "user", "content": "LASTQ the recent ask"},
            ]
        )
        session._msg_tokens = [1, 1, 1]
        preserve = len(session.messages) - session._find_turn_boundaries()[-1]  # == 1
        summary = SimpleNamespace(
            content="DENSE SUMMARY", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._do_auto_compact("pre-send", preserve_tail=preserve) is True

        summ = session.messages[1].text or ""  # the summary_asst turn
        assert "## Continue" not in summ  # last user turn preserved, not summarized
        # The preserved tail carries the message — exactly once across the transcript.
        texts = [m.text or "" for m in session.messages]
        assert sum("LASTQ the recent ask" in t for t in texts) == 1

    def test_continuation_hint_skips_synthetic_summary_label(self, session):
        """Re-compacting an already-bare [Conversation summary] history must not quote
        the synthetic label as 'the user's last message' — it's a compaction artifact,
        not a real turn, so _find_turn_boundaries excludes it and no hint is added."""
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user",
                    "content": COMPACTION_SUMMARY_LABEL,
                    "_source": COMPACTION_SOURCE,
                },
                {"role": "assistant", "content": "prior dense summary"},
            ]
        )
        session._msg_tokens = [1, 1]
        summary = SimpleNamespace(
            content="NEW SUMMARY", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._do_auto_compact("reactive", preserve_tail=0) is True

        summ = session.messages[1].text or ""  # the new summary_asst turn
        assert summ == "NEW SUMMARY"  # bare summary, no hint quoting the label
        assert "## Continue" not in summ


class TestChunkerOverflowSplit:
    """The chunker recovers from a char-budget under-estimate by splitting an
    over-window batch into per-block summaries — chunking, not truncation, and
    without re-summarizing completed siblings.  These drive the real
    _summarize_blocks / _summarize_batch / _pack_blocks path (only the leaf
    _summarize_once model call is mocked, by body size)."""

    def test_overflowing_batch_subdivides_then_merges(self, session):
        # All blocks pack into one batch (huge char budget), but the combined body
        # overflows the *token* window while smaller sub-batches fit.
        blocks = ["A" * 4000, "B" * 4000, "C" * 4000]
        bodies: list[int] = []

        def fake_once(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            bodies.append(len(body))
            if len(body) > 6_000:  # a multi-block body overflows the token window
                raise RuntimeError("maximum context length is 524288 tokens")
            return SummaryResult(text="S", producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=100_000
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            result = _summarize_blocks(session, blocks)

        assert result.text == "S"  # produced a summary, never raised _CompactionIrreducible
        assert any(n > 6_000 for n in bodies)  # the combined batch overflowed…
        # …then it was halved until the pieces fit and merged (no whole-list re-run).
        assert sum(1 for n in bodies if n <= 6_000) >= 3

    def test_overflow_subdivides_not_per_block(self, session):
        """An over-window batch is halved (binary subdivision), NOT summarized one
        call per block — so a wide batch costs ~log2(N) calls, not N.  Regression
        guard for the per-block grind (a ~1000-block batch becoming ~1000 serial
        summary calls stuck in 'part 1/2')."""
        # 8 blocks packed into one batch; the model overflows only when a body holds
        # 5+ blocks, so the 8-block batch must subdivide but 4-block halves fit.
        blocks = [f"b{i:02d} " + "z" * 500 for i in range(8)]
        calls: list[str] = []

        def fake_once(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            calls.append(body)
            if body.count("\n\n") >= 4:  # a body of 5+ blocks overflows the window
                raise RuntimeError("maximum context length is 524288 tokens")
            return SummaryResult(text="S", producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=1_000_000
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            result = _summarize_blocks(session, blocks)

        assert result.text == "S"
        # Binary subdivision: [8] → two [4] halves that both fit — a handful of calls,
        # nowhere near 8 (per-block split would be ≥8 leaf calls).
        assert len(calls) <= 5, len(calls)
        # It never descended to single blocks (every summarized body is multi-block);
        # per-block split would have produced 8 single-block bodies.
        assert all("\n\n" in body for body in calls)

    def test_lone_oversized_block_floored_then_succeeds(self, session):
        # A single block that overflows even by itself is head/tail-truncated to
        # the floor and retried once — not bailed.
        floor = session._compaction_engine.MIN_SUMMARY_BUDGET_CHARS
        calls: list[int] = []

        def fake_once(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            calls.append(len(body))
            if len(body) > floor:
                raise RuntimeError("maximum context length is 524288 tokens")
            return SummaryResult(text="S", producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=50_000
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            result = _summarize_blocks(session, ["Z" * 20_000])

        assert result.text == "S"  # floored block summarized, not bailed
        assert any(n > floor for n in calls)  # the over-floor call overflowed…
        assert any(n <= floor for n in calls)  # …then the floored retry fit

    def test_lone_block_shrinks_progressively_not_straight_to_floor(self, session):
        """A lone over-window block is shrunk by halving (keeping as much as fits),
        NOT slammed straight to the 2 000-char floor — so when a mid-size truncation
        already fits the window, far more of the message survives than a floor jump
        would keep (the single-block analogue of the multi-block binary subdivision)."""
        floor = session._compaction_engine.MIN_SUMMARY_BUDGET_CHARS
        calls: list[int] = []

        def fake_once(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            calls.append(len(body))
            if len(body) > 9_000:  # only bodies well above the floor overflow
                raise RuntimeError("maximum context length is 524288 tokens")
            return SummaryResult(text="S", producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=50_000
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            result = _summarize_blocks(session, ["Z" * 16_000])

        assert result.text == "S"
        # First shrink budget is len//2 == 8 000 (< the 9 000 overflow line), so it
        # fits on the FIRST halving — the surviving body stays far above the floor,
        # which a straight-to-floor jump (~2 000) would have discarded.
        fitted = [n for n in calls if n <= 9_000]
        assert fitted and min(fitted) > 2 * floor

    def test_non_shrinking_merge_bails_at_depth_not_recursionerror(self, session):
        """If per-block summaries never compress (the merge keeps overflowing),
        recursion is bounded by the depth ceiling and bails to
        CompactionIrreducibleError — NOT an unbounded recurse into RecursionError.
        Regression for the depth-check-only-on-the-multi-batch-path bug."""

        def no_shrink(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            if "\n\n" in body:  # any multi-block body overflows the window
                raise RuntimeError("maximum context length is 524288 tokens")
            # A single-block 'summary' is the block itself — no shrink.
            return SummaryResult(text=body, producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=100_000
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=no_shrink),
            pytest.raises(CompactionIrreducibleError),
        ):
            _summarize_blocks(session, ["A" * 4000, "B" * 4000, "C" * 4000])

    def test_later_batch_overflow_keeps_completed_siblings(self, session):
        """A later batch overflowing and splitting does NOT re-summarize earlier
        completed batches — siblings are retained in the accumulator."""
        # budget ~4500 packs the 4 blocks into two 2-block batches; only the batch
        # holding 'C' overflows-and-splits, so the first batch's summary stands.
        blocks = ["A" * 2000, "B" * 2000, "C" * 2000, "D" * 2000]
        bodies: list[str] = []

        def fake_once(_system_prompt, body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            bodies.append(body)
            if "CC" in body and "\n\n" in body:  # the multi-block batch holding C
                raise RuntimeError("maximum context length is 524288 tokens")
            return SummaryResult(text="S", producer="summary-producer")

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=4_500
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
        ):
            result = _summarize_blocks(session, blocks)

        assert result.text == "S"
        # The first batch (A+B) was summarized exactly once, never recomputed after
        # the later (C+D) batch overflowed and split.
        assert sum(1 for b in bodies if "AAA" in b and "BBB" in b) == 1

    def test_cancel_mid_compaction_aborts_and_leaves_history(self, session):
        """A cancel observed during compaction raises GenerationCancelled (a
        BaseException) out of _summarize_batch before the message-swap, so the
        history is left untouched and the cancel propagates (not swallowed)."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "u " + "x" * 3000},
                {"role": "assistant", "content": "a " + "y" * 3000},
                {"role": "user", "content": "u2 " + "z" * 3000},
            ]
        )
        session._msg_tokens = [1, 1, 1]
        before = list(session.messages)

        def cancel_then_summarize(*_a, **_k):
            # The owner cancels after the first summary call lands.
            session._cancel_event.set()
            return SimpleNamespace(
                content="SUMMARY", finish_reason="stop", producer="summary-producer"
            )

        try:
            with (
                patch.object(
                    session._compaction_engine, "summary_input_budget_chars", return_value=3_500
                ),
                patch.object(session, "_utility_completion", side_effect=cancel_then_summarize),
                pytest.raises(GenerationCancelled),
            ):
                session._compact_messages(auto=True)
            assert session.messages == before  # history untouched
        finally:
            session._cancel_event.clear()

    def test_cancel_during_single_summary_call_aborts_before_swap(self, session):
        """A cancel that lands DURING the one-and-only summary call is honored by
        the pre-swap cancel-check — the per-batch check ran before the call, so it
        could not see it.  Regression guard for a single-batch compaction swapping
        despite a mid-call cancel."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "small u"},
                {"role": "assistant", "content": "small a"},
                {"role": "user", "content": "small u2"},
            ]
        )
        session._msg_tokens = [1, 1, 1]
        before = list(session.messages)

        def cancel_during_call(*_a, **_k):
            session._cancel_event.set()  # cancel lands while the single call runs
            return SimpleNamespace(
                content="SUMMARY", finish_reason="stop", producer="summary-producer"
            )

        try:
            with (
                # Huge budget → all blocks pack into ONE batch → exactly one call.
                patch.object(
                    session._compaction_engine, "summary_input_budget_chars", return_value=100_000
                ),
                patch.object(session, "_utility_completion", side_effect=cancel_during_call),
                pytest.raises(GenerationCancelled),
            ):
                session._compact_messages(auto=True)
            assert session.messages == before  # swap skipped, history intact
        finally:
            session._cancel_event.clear()

    def test_manual_compact_does_not_disarm_concurrent_cancel(self, session):
        """A manual /compact must NOT reset _cancel_event.  If a cancel is already in
        flight for a concurrent send worker (the /command handler runs on a separate
        thread with no worker gate), resetting it would silently disarm the cancel —
        the worker would never see it and run to completion.  Instead /compact
        observes the set event and aborts itself, leaving the cancel intact."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "u one"},
                {"role": "assistant", "content": "a one"},
                {"role": "user", "content": "u two"},
            ]
        )
        session._msg_tokens = [1, 1, 1]
        session._cancel_event.set()  # a concurrent send is mid-cancel
        before = list(session.messages)
        try:
            with (
                patch.object(
                    session._compaction_engine, "summary_input_budget_chars", return_value=100_000
                ),
                patch.object(session, "_utility_completion") as uc,
                pytest.raises(GenerationCancelled),
            ):
                session._compact_messages(auto=False)
            assert session._cancel_event.is_set()  # cancel left INTACT, not disarmed
            assert session.messages == before  # no swap
            uc.assert_not_called()  # bailed before issuing a summary call
        finally:
            session._cancel_event.clear()

    def test_send_clears_its_cancel_event_on_exit(self, session):
        """send() consumes its own generation's cancel signal in its finally, so a
        cancel that targeted a now-finished send can't later block an unrelated idle
        manual /compact.  A cancel is raised mid-stream here; after send() returns the
        event is clear."""
        session.messages = turns_from_dicts([{"role": "user", "content": "hi"}])
        session._msg_tokens = [1]
        session._title_generated = True

        def cancel_midstream(*_a, **_k):
            session._cancel_event.set()
            raise GenerationCancelled()

        with (
            patch.object(session, "_estimated_prompt_tokens", return_value=10),  # under hard
            patch.object(session, "_plan_metacognitive_nudge", return_value=None),
            patch.object(session, "_stream_response", side_effect=cancel_midstream),
            patch.object(session, "_full_messages", return_value=[]),
            patch.object(session, "_update_token_table"),
            patch.object(session, "_print_status_line"),
            patch.object(session, "_emit_state"),
            patch("turnstone.core.session.save_message"),
        ):
            session.send("go")

        assert not session._cancel_event.is_set()  # finally consumed this gen's cancel

    def test_compaction_aborts_swap_when_generation_superseded(self, session):
        """A stale send thread (a newer generation already started during the slow
        summary call) must NOT swap history — the pre-swap _check_cancelled(
        my_generation) raises so self.messages is left intact for the live
        generation.  Guards the history-corruption hole the pre-send layer opened by
        sitting ahead of the loop-top generation check."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "u one"},
                {"role": "assistant", "content": "a one"},
                {"role": "user", "content": "u two"},
            ]
        )
        session._msg_tokens = [1, 1, 1]
        session._generation = 5  # a newer send is the live generation
        before = list(session.messages)
        summary = SimpleNamespace(
            content="SUMMARY", finish_reason="stop", producer="summary-producer"
        )
        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=100_000
            ),
            patch.object(session, "_utility_completion", return_value=summary),
            pytest.raises(GenerationCancelled),
        ):
            # This thread belongs to the OLD generation 3 (superseded by 5).
            session._compact_messages(auto=True, my_generation=3)
        assert session.messages == before  # swap skipped — history intact for gen 5

    def test_successor_claim_at_final_commit_refuses_complete_compaction(self, session):
        """The final ownership check and history/checkpoint publication are one
        transaction, not a check followed by an exposed swap window."""
        session.messages = turns_from_dicts(
            [
                {"role": "user", "content": "old user"},
                {"role": "assistant", "content": "old assistant"},
            ]
        )
        session._msg_tokens = [1, 1]
        session._generation = 1
        before = list(session.messages)
        commit_ready = threading.Event()
        release = threading.Event()
        outcomes: list[BaseException | bool] = []

        def block_before_commit(lane):
            commit_ready.set()
            if not release.wait(2):
                raise RuntimeError("test release timed out")
            return lane.capabilities

        def run() -> None:
            try:
                outcomes.append(session._compact_messages(auto=True, my_generation=1))
            except BaseException as exc:
                outcomes.append(exc)

        with (
            patch.object(
                session._compaction_engine,
                "summarize_blocks",
                return_value=SummaryResult(text="stale summary", producer="stale-producer"),
            ),
            patch(
                "turnstone.core.session.require_lane_capabilities", side_effect=block_before_commit
            ),
            patch("turnstone.core.session.save_message") as save,
        ):
            worker = threading.Thread(target=run)
            worker.start()
            try:
                assert commit_ready.wait(2)
                assert session._claim_generation() == 2
            finally:
                release.set()
                worker.join(2)

        assert not worker.is_alive()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], GenerationCancelled)
        assert session.messages == before
        save.assert_not_called()


class TestRetryRewindSkipSummary:
    """retry()/rewind() must treat the synthetic ``[Conversation summary]`` user
    turn as a non-target: it is a compaction artifact, not a real turn, so
    targeting it would re-send the bare label and regenerate over the summary."""

    def test_retry_on_bare_summary_is_noop(self, session):
        # Reactive compaction left only [summary_user, summary_asst] — no real turn.
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user",
                    "content": COMPACTION_SUMMARY_LABEL,
                    "_source": COMPACTION_SOURCE,
                },
                {"role": "assistant", "content": "the dense summary"},
            ]
        )
        session._msg_tokens = [1, 1]
        before = list(session.messages)
        assert session.retry() is None  # nothing real to retry
        assert session.messages == before  # summary left intact

    def test_rewind_on_bare_summary_is_noop(self, session):
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user",
                    "content": COMPACTION_SUMMARY_LABEL,
                    "_source": COMPACTION_SOURCE,
                },
                {"role": "assistant", "content": "the dense summary"},
            ]
        )
        session._msg_tokens = [1, 1]
        before = list(session.messages)
        assert session.rewind(1) == 0
        assert session.messages == before  # summary left intact

    def test_retry_targets_real_turn_and_keeps_summary(self, session):
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user",
                    "content": COMPACTION_SUMMARY_LABEL,
                    "_source": COMPACTION_SOURCE,
                },
                {"role": "assistant", "content": "the dense summary"},
                {"role": "user", "content": "a real follow-up"},
                {"role": "assistant", "content": "the answer"},
            ]
        )
        session._msg_tokens = [1, 1, 1, 1]
        assert session.retry() == "a real follow-up"
        # Dropped from the real user turn onward; the summary prefix survives.
        assert [m.text for m in session.messages] == [
            COMPACTION_SUMMARY_LABEL,
            "the dense summary",
        ]

    def test_rewind_stops_at_summary_boundary(self, session):
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user",
                    "content": COMPACTION_SUMMARY_LABEL,
                    "_source": COMPACTION_SOURCE,
                },
                {"role": "assistant", "content": "the dense summary"},
                {"role": "user", "content": "a real follow-up"},
                {"role": "assistant", "content": "the answer"},
            ]
        )
        session._msg_tokens = [1, 1, 1, 1]
        # Even an over-deep rewind can't cross into the summary.
        removed = session.rewind(5)
        assert removed == 2  # only the one real turn (user + assistant)
        assert [m.text for m in session.messages] == [
            COMPACTION_SUMMARY_LABEL,
            "the dense summary",
        ]


# ---------------------------------------------------------------------------
# Compaction lifecycle events (the on_compaction start/progress/end contract)
# ---------------------------------------------------------------------------


def _compaction_events(on_compaction):
    """The payload list an on_compaction mock saw."""
    return [c.args[0] for c in on_compaction.call_args_list]


def _seed_two_messages(session):
    """Minimal compactable history — the shared two-turn seed."""
    session.messages = turns_from_dicts(
        [
            {"role": "user", "content": "do the thing"},
            {"role": "assistant", "content": "did the thing"},
        ]
    )
    session._msg_tokens = [5, 5]
    session._system_tokens = 0


class _ObservedRLock:
    """RLock double exposing one outer acquisition as a stable cycle id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._owner: int | None = None
        self._depth = 0
        self._cycle = 0

    def __enter__(self):
        self._lock.acquire()
        owner = threading.get_ident()
        if self._owner == owner:
            self._depth += 1
        else:
            assert self._owner is None
            self._owner = owner
            self._depth = 1
            self._cycle += 1
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
        self._lock.release()

    @property
    def current_cycle(self) -> int | None:
        if self._owner != threading.get_ident():
            return None
        return self._cycle


class TestCompactionPublicationFence:
    def test_repeated_workstream_compactions_use_distinct_attempt_ids(self, session):
        _seed_two_messages(session)
        summary = SimpleNamespace(
            content="dense summary",
            finish_reason="stop",
            producer="summary-producer",
        )
        with (
            patch.object(session, "_utility_completion", return_value=summary),
            patch.object(session.ui, "on_compaction") as on_compaction,
            patch("turnstone.core.session.save_message"),
        ):
            assert session._compact_messages() is True
            assert session._compact_messages() is True

        events = _compaction_events(on_compaction)
        assert [event["phase"] for event in events] == ["start", "end", "start", "end"]
        assert [event["compaction_id"] for event in events] == [1, 1, 2, 2]
        assert {event["target"] for event in events} == {"workstream"}

    @pytest.mark.parametrize("phase", ["start", "progress"])
    @pytest.mark.parametrize("terminal", ["superseded", "cancelled", "closed"])
    def test_non_end_event_is_not_emitted_after_terminal_boundary(
        self,
        session,
        phase,
        terminal,
    ):
        """Only END may retire an old card after Stop/force; close emits nothing."""
        session._generation = 4
        my_generation = 4
        if terminal == "superseded":
            session._generation = 5
        elif terminal == "cancelled":
            session._cancel_event.set()
        else:
            session._publication_shutdown = True
        payload = (
            {"phase": "start", "trigger": "manual"}
            if phase == "start"
            else {"phase": "progress", "part": 2, "total": 3, "depth": 0}
        )

        with patch.object(session.ui, "on_compaction") as on_compaction:
            assert session._compaction_event(my_generation, payload) is None

        on_compaction.assert_not_called()

    def test_classification_and_emit_share_one_generation_lock_cycle(self, session):
        """A successor cannot claim between the stale check and live emission."""
        session._generation = 4
        observed_lock = _ObservedRLock()
        session._generation_lock = observed_lock
        cycles: list[tuple[str, int | None]] = []

        def classify(_session, _generation):
            cycles.append(("classify", observed_lock.current_cycle))
            return False

        def emit(_payload):
            cycles.append(("emit", observed_lock.current_cycle))
            return 41

        with (
            patch("turnstone.core.session._generation_superseded", side_effect=classify),
            patch.object(session.ui, "on_compaction", side_effect=emit),
        ):
            assert (
                session._compaction_event(
                    4,
                    {"phase": "progress", "part": 1, "total": 2, "depth": 0},
                )
                == 41
            )

        assert cycles == [("classify", 1), ("emit", 1)]

    def test_superseded_manual_error_only_emits_retirement_end(self, session):
        session._generation = 9
        with (
            patch.object(session.ui, "on_error") as on_error,
            patch.object(session.ui, "on_compaction") as on_compaction,
        ):
            assert (
                session._compaction_bailed(
                    "error",
                    "Compaction failed: stale backend",
                    trigger="manual",
                    my_generation=8,
                )
                is False
            )

        on_error.assert_not_called()
        events = _compaction_events(on_compaction)
        assert len(events) == 1
        assert events[0]["phase"] == "end"
        assert events[0]["reason"] == "error"
        assert events[0]["superseded"] is True


class TestCompactionLifecycleEvents:
    """Every _compact_messages exit emits exactly one start and one end —
    a UI that paints an in-progress card on start must never be left with a
    stuck progress bar."""

    def test_manual_success_emits_start_then_ok_end(self, session):
        _seed_two_messages(session)
        summary = SimpleNamespace(
            content="## Decisions\ndense",
            finish_reason="stop",
            producer="summary-producer",
        )
        with (
            patch.object(session, "_utility_completion", return_value=summary),
            patch.object(session.ui, "on_compaction", return_value=41) as oc,
        ):
            assert session._compact_messages() is True
        events = _compaction_events(oc)
        assert events[0]["phase"] == "start"
        assert events[0]["trigger"] == "manual"
        assert "pct" not in events[0]  # manual start carries no auto notice
        end = events[-1]
        assert end["phase"] == "end" and end["ok"] is True
        assert end["summary"] == "## Decisions\ndense"
        assert end["before_tokens"] > 0 and end["after_tokens"] > 0
        # Exactly one start and one end.
        phases = [e["phase"] for e in events]
        assert phases.count("start") == 1 and phases.count("end") == 1

    def test_bail_too_few_messages_emits_failed_end(self, session):
        session.messages = turns_from_dicts([{"role": "user", "content": "hi"}])
        session._msg_tokens = [1]
        with patch.object(session.ui, "on_compaction") as oc:
            assert session._compact_messages() is False
        events = _compaction_events(oc)
        assert [e["phase"] for e in events] == ["start", "end"]
        assert events[1]["ok"] is False
        assert events[1]["reason"] == "not_enough_messages"
        assert events[1]["message"] == "Not enough messages to compact."

    def test_summary_error_emits_failed_end_and_returns_false(self, session):
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine, "summarize_blocks", side_effect=RuntimeError("boom")
            ),
            patch.object(session.ui, "on_compaction") as oc,
        ):
            assert session._compact_messages() is False
        end = _compaction_events(oc)[-1]
        assert end["phase"] == "end" and end["ok"] is False
        assert end["reason"] == "error"
        assert "boom" in end["message"]

    def test_raising_thinking_stop_after_handled_bail_emits_one_end(self, session):
        """A presentation teardown failure cannot re-enter the END backstop."""
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine,
                "summarize_blocks",
                side_effect=RuntimeError("summary boom"),
            ),
            patch.object(session.ui, "on_thinking_stop", side_effect=RuntimeError("ui boom")),
            patch.object(session.ui, "on_compaction") as on_compaction,
        ):
            assert session._compact_messages() is False

        events = _compaction_events(on_compaction)
        assert [event["phase"] for event in events] == ["start", "end"]
        assert events[-1]["reason"] == "error"
        assert "summary boom" in events[-1]["message"]

    def test_close_during_summary_suppresses_late_thinking_stop(self, session):
        """Close is terminal even when the summary worker unwinds afterward."""
        _seed_two_messages(session)
        session._generation = 3
        summary_started = threading.Event()
        release_summary = threading.Event()
        outcomes: list[BaseException | bool] = []

        def summarize(*_args, **_kwargs):
            summary_started.set()
            if not release_summary.wait(2):
                raise RuntimeError("test release timed out")
            return SummaryResult(text="late summary", producer="summary-producer")

        def run_compaction() -> None:
            try:
                outcomes.append(session._compact_messages(my_generation=3))
            except BaseException as exc:
                outcomes.append(exc)

        with (
            patch.object(session._compaction_engine, "summarize_blocks", side_effect=summarize),
            patch.object(session.ui, "on_thinking_stop") as thinking_stop,
        ):
            worker = threading.Thread(target=run_compaction)
            worker.start()
            try:
                assert summary_started.wait(2)
                session.close()
            finally:
                release_summary.set()
                worker.join(2)

        assert not worker.is_alive()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], GenerationCancelled)
        thinking_stop.assert_not_called()

    def test_irreducible_emits_failed_end(self, session):
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine,
                "summarize_blocks",
                side_effect=CompactionIrreducibleError(),
            ),
            patch.object(session.ui, "on_compaction") as oc,
        ):
            assert session._compact_messages() is False
        end = _compaction_events(oc)[-1]
        assert end["reason"] == "irreducible"

    def test_empty_summary_emits_failed_end(self, session):
        _seed_two_messages(session)
        blank = SimpleNamespace(content="   ", finish_reason="stop", producer="summary-producer")
        with (
            patch.object(session, "_utility_completion", return_value=blank),
            patch.object(session.ui, "on_compaction") as oc,
        ):
            assert session._compact_messages() is False
        end = _compaction_events(oc)[-1]
        assert end["reason"] == "empty_summary"

    def test_cancel_mid_summary_emits_cancelled_end_and_reraises(self, session):
        """GenerationCancelled must still propagate (history untouched) AND
        retire the in-progress card via a cancelled end event."""
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine, "summarize_blocks", side_effect=GenerationCancelled()
            ),
            patch.object(session.ui, "on_compaction") as oc,
            pytest.raises(GenerationCancelled),
        ):
            session._compact_messages()
        events = _compaction_events(oc)
        assert [e["phase"] for e in events] == ["start", "end"]
        assert events[1]["ok"] is False
        assert events[1]["reason"] == "cancelled"
        assert events[1]["trigger"] == "manual"  # failure ends carry trigger

    def test_keyboard_interrupt_ends_cancelled_not_error(self, session):
        """Ctrl-C during a CLI compaction is a deliberate abort — the
        backstop must retire the card as cancelled, never fire the typed
        error channel with an empty-detail 'Compaction failed: ' line
        (str(KeyboardInterrupt()) is '')."""
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine, "summarize_blocks", side_effect=KeyboardInterrupt()
            ),
            patch.object(session.ui, "on_error") as on_error,
            patch.object(session.ui, "on_compaction") as oc,
            pytest.raises(KeyboardInterrupt),
        ):
            session._compact_messages()
        on_error.assert_not_called()
        end = _compaction_events(oc)[-1]
        assert end["phase"] == "end" and end["ok"] is False
        assert end["reason"] == "cancelled"

    def test_multi_batch_emits_part_progress(self, session):
        """Chunked summarization reports part k/N via progress events (the
        web card's determinate bar), replacing the old on_info lines."""
        session.context_window = 5_000
        session.compact_max_tokens = 4_000
        session._system_tokens = 0
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"msg-{i:02d} " + "c" * 200,
                }
                for i in range(30)
            ]
        )
        session._msg_tokens = [1] * 30

        def fake_uc(messages, **_kwargs):
            return SimpleNamespace(
                content="PARTIAL", finish_reason="stop", producer="summary-producer"
            )

        with (
            patch.object(session, "_utility_completion", side_effect=fake_uc),
            patch.object(session.ui, "on_compaction", return_value=7) as oc,
        ):
            assert session._compact_messages(auto=True) is True
        progress = [e for e in _compaction_events(oc) if e["phase"] == "progress"]
        assert progress, "multi-batch compaction must emit part progress"
        first = progress[0]
        assert first["part"] == 1
        assert first["total"] >= 2
        assert first["depth"] == 0

    def test_marker_row_carries_token_meta_and_end_event_id(self, session):
        """The persisted checkpoint marker's meta gains the display fields the
        /history compaction card renders, and the row is stamped with the end
        event's id so repaint and replay dedup against each other."""
        _seed_two_messages(session)
        session._ws_id = "ws-compact-meta"
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        saved: dict = {}

        def fake_save(ws_id, role, content, **kwargs):
            saved.update({"ws_id": ws_id, "role": role, "content": content, **kwargs})
            return 1

        with (
            patch.object(session, "_utility_completion", return_value=summary),
            patch.object(session.ui, "on_compaction", return_value=99) as oc,
            patch.object(get_storage(), "get_compaction_watermark", return_value=17),
            patch("turnstone.core.session.save_message", side_effect=fake_save),
        ):
            assert session._compact_messages() is True

        import json as _json

        assert saved["source"] == COMPACTION_SOURCE
        assert saved["event_id"] == 99  # the ok end event's id
        meta = _json.loads(saved["meta"])
        assert meta["watermark"] == 17
        assert meta["trigger"] == "manual"
        end = _compaction_events(oc)[-1]
        assert meta["before_tokens"] == end["before_tokens"]
        assert meta["after_tokens"] == end["after_tokens"]

    def test_checkpoint_persists_final_merge_producer(self, session):
        """A recursive fold attributes the checkpoint to its final merge call."""
        session.messages = turns_from_dicts(
            [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"message-{i}: " + "x" * 200,
                }
                for i in range(6)
            ]
        )
        session._msg_tokens = [1] * len(session.messages)
        session._ws_id = "ws-final-merge-producer"
        saved: dict = {}
        producers: list[str] = []

        def fake_once(system_prompt, _body, runtime):
            assert isinstance(runtime, SummaryRuntime)
            is_merge = system_prompt == session._compaction_engine.COMPACTOR_MERGE_SYSTEM_PROMPT
            producer = "final-merge-producer" if is_merge else "leaf-producer"
            producers.append(producer)
            return SummaryResult(text="FINAL" if is_merge else "partial", producer=producer)

        def fake_save(ws_id, role, content, **kwargs):
            saved.update({"ws_id": ws_id, "role": role, "content": content, **kwargs})
            return 1

        with (
            patch.object(
                session._compaction_engine, "summary_input_budget_chars", return_value=450
            ),
            patch.object(session._compaction_engine, "summarize_once", side_effect=fake_once),
            patch.object(get_storage(), "get_compaction_watermark", return_value=17),
            patch("turnstone.core.session.save_message", side_effect=fake_save),
        ):
            assert session._compact_messages(auto=False) is True

        assert producers.count("leaf-producer") >= 2
        assert producers[-1] == "final-merge-producer"
        assert saved["content"] == "FINAL"
        assert saved["producer"] == "final-merge-producer"


# ---------------------------------------------------------------------------
# compact_now — the manual path's generation discipline (review fix round)
# ---------------------------------------------------------------------------


class TestCompactNow:
    def test_request_principal_is_pinned_for_the_summary_and_released(self, session):
        _seed_two_messages(session)
        session._acting_user_id = "previous-user"
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        principals: list[str | None] = []

        def summarize(*_args, **kwargs):
            principals.append(kwargs.get("principal_id"))
            return summary

        with patch.object(session, "_utility_completion", side_effect=summarize):
            assert session.compact_now(principal_id="request-user") is True

        assert principals and set(principals) == {"request-user"}
        assert session._generation_principals == {}

    def test_stale_preset_cancel_event_does_not_brick(self, session):
        """A Stop click on an idle session leaves _cancel_event set; the next
        /compact must install a fresh event (send()'s entry discipline) and
        run real work instead of instantly aborting as 'cancelled'."""
        _seed_two_messages(session)
        session._cancel_event.set()  # idle-cancel residue
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session.compact_now() is True

    def test_cancel_during_compaction_is_consumed(self, session):
        """A cancel aimed at THIS compaction must not leak: the exit clears
        the event (while still the active generation), so an immediate retry
        does real work — previously every retry insta-aborted until the next
        send."""
        _seed_two_messages(session)

        def cancel_mid_summary(*_a, **_kw):
            session._cancel_event.set()
            raise GenerationCancelled()

        with (
            patch.object(
                session._compaction_engine, "summarize_blocks", side_effect=cancel_mid_summary
            ),
            pytest.raises(GenerationCancelled),
        ):
            session.compact_now()
        assert not session._cancel_event.is_set()

        # Retry succeeds without any external reset.
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session.compact_now() is True

    def test_superseded_compaction_never_swaps_history(self, session):
        """The force-cancel race: a successor turn claims the next generation
        while the abandoned compaction is mid-summary — the pre-swap check
        must abort the swap (send() prevents the identical race the same
        way).  my_generation=0 used to skip this guard entirely."""
        _seed_two_messages(session)
        before = list(session.messages)

        def supersede(*_a, **_kw):
            # A successor send claims the next generation + fresh event
            # while this compaction is inside its summarize call.
            session._generation += 1
            session._cancel_event = threading.Event()
            return SummaryResult(text="stale summary", producer="stale-producer")

        with (
            patch.object(session._compaction_engine, "summarize_blocks", side_effect=supersede),
            pytest.raises(GenerationCancelled),
        ):
            session.compact_now()
        assert session.messages == before  # history untouched

    def test_success_refreshes_status_line(self, session):
        _seed_two_messages(session)
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        with (
            patch.object(session, "_utility_completion", return_value=summary),
            patch.object(session, "_print_status_line") as status,
        ):
            assert session.compact_now() is True
        status.assert_called_once()

    @pytest.mark.parametrize("entrypoint", ["auto", "manual"])
    @pytest.mark.parametrize("terminal", ["successor", "close"])
    def test_terminal_boundary_suppresses_post_compaction_status(
        self,
        session,
        entrypoint,
        terminal,
    ):
        """A committed compaction's old frame cannot update a new/closed UI."""
        origin_generation = session._claim_generation() if entrypoint == "auto" else 0

        def complete_then_retire(*_args, **_kwargs):
            if terminal == "successor":
                session._claim_generation()
            else:
                session.close()
            return True

        with (
            patch.object(session, "_compact_messages", side_effect=complete_then_retire),
            patch.object(session, "_print_status_line") as status,
        ):
            if entrypoint == "auto":
                with pytest.raises(GenerationCancelled):
                    session._do_auto_compact(my_generation=origin_generation)
            elif terminal == "close":
                with pytest.raises(GenerationCancelled):
                    session.compact_now()
            else:
                assert session.compact_now() is True

        status.assert_not_called()

    def test_stop_landing_in_completion_tail_still_raises(self, session):
        """A Stop that lands AFTER the impl's last cancel check (the swap /
        marker-persist / status-line tail) completes the compaction but must
        still be honored: compact_now consumes the event and re-raises, so
        the web worker's exit seam flushes queued messages instead of
        auto-running an answering turn the user just tried to stop."""
        _seed_two_messages(session)

        def complete_then_cancel(*_a, **_kw):
            # The cancel arrives after every check inside the impl.
            session._cancel_event.set()
            return True

        with (
            patch.object(session, "_compact_messages", side_effect=complete_then_cancel),
            patch.object(session, "_print_status_line") as status,
            pytest.raises(GenerationCancelled),
        ):
            session.compact_now()
        assert not session._cancel_event.is_set()  # consumed, not leaked
        # The compaction genuinely happened — the pill must reflect the
        # freed window even though the tail Stop is honored: a stale pill
        # next to a "context compacted" card claims two contradictory
        # states at once.
        status.assert_called_once()


class TestPreHookUICompat:
    def test_ui_without_on_compaction_still_compacts(self, session):
        """A duck-typed SessionUI predating the compaction hook gets no
        lifecycle events but must not crash — an unguarded emit would
        AttributeError inside send()'s auto-compaction and permanently
        wedge every long session on such a UI.  (This one has no on_info
        either — the fallback below is getattr-guarded the same way, so
        the never-crash floor holds even for a hookless minimal UI.)"""
        _seed_two_messages(session)
        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
        )
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session._compact_messages() is True

    def _duck_ui_with_info(self):
        infos: list[str] = []
        ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
            on_info=infos.append,
        )
        return ui, infos

    def test_pre_hook_ui_gets_classic_info_lines(self, session):
        """A duck-typed UI WITH on_info but WITHOUT on_compaction gets the
        pre-1.8 lines back through the shared renderer — an auto-compaction
        must never swap history with zero announcement for embedders that
        predate the hook (the old lines reached them unconditionally)."""
        session.ui, infos = self._duck_ui_with_info()
        session._compaction_event(
            0, {"phase": "start", "trigger": "auto", "where": "mid-turn", "pct": 80}
        )
        session._compaction_event(0, {"phase": "progress", "part": 1, "total": 2, "depth": 0})
        session._compaction_event(0, {"phase": "progress", "warning": "summary_truncated"})
        session._compaction_event(
            0,
            {
                "phase": "end",
                "ok": True,
                "trigger": "auto",
                "before_tokens": 900,
                "after_tokens": 100,
                "summary": "dense",
            },
        )
        assert any("Auto-compacting mid-turn" in m and "80%" in m for m in infos)
        assert any("compacting part 1/2" in m for m in infos)
        assert "[Warning: compaction summary was truncated]" in infos
        assert any("compacted: ~900 -> ~100 tokens" in m for m in infos)
        assert any("dense" in m for m in infos)

    @pytest.mark.parametrize(
        "fields",
        [{}, {"part": 1}, {"total": 2}, {"part": None, "total": 2}, {"part": 1, "total": None}],
    )
    def test_pre_hook_ui_ignores_progress_without_complete_part_counts(self, session, fields):
        session.ui, infos = self._duck_ui_with_info()
        session._compaction_event(0, {"phase": "progress", **fields})
        assert infos == []

    def test_pre_hook_fallback_consumes_notice_not_policy(self, session):
        """Failed-end display rides the emitter's ``notice`` stamp: a
        manual cancelled end prints its message; an error-reason end (the
        red row already came through on_error) and a cancelled AUTO end
        stay silent — the fallback never re-derives the policy."""
        session.ui, infos = self._duck_ui_with_info()
        session._compaction_event(
            0,
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "Compaction cancelled.",
                "trigger": "manual",
            },
        )
        assert infos == ["Compaction cancelled."]
        infos.clear()
        session._compaction_event(
            0,
            {
                "phase": "end",
                "ok": False,
                "reason": "error",
                "message": "boom",
                "trigger": "manual",
            },
        )
        session._compaction_event(
            0,
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "Compaction cancelled.",
                "trigger": "auto",
            },
        )
        assert infos == []

    def test_superseded_ok_end_still_renders_via_fallback(self, session):
        """A superseded OK end announces a history swap that REALLY
        committed — suppressing it re-creates the silent-swap failure for
        duck-typed embedders (the web reducer renders the result card for
        superseded OK ends for the same reason).  A superseded FAILED end
        stays silent via the notice stamp."""
        session.ui, infos = self._duck_ui_with_info()
        session._generation = 7  # the emitting generation 3 is stale
        session._compaction_event(
            3,
            {
                "phase": "end",
                "ok": True,
                "trigger": "manual",
                "before_tokens": 500,
                "after_tokens": 50,
                "summary": "kept",
            },
        )
        assert any("compacted: ~500 -> ~50 tokens" in m for m in infos)
        infos.clear()
        session._compaction_event(
            3,
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "Compaction cancelled.",
                "trigger": "manual",
            },
        )
        assert infos == []

    def test_explicit_protocol_subclass_inherits_classic_lines(self, session):
        """An explicit ``class MyUI(SessionUI)`` never lands in the getattr
        fallback — it INHERITS the protocol member as a real method — so
        the protocol default body itself must be the pre-1.8 rendering.
        With a bare ``...`` stub, exactly these embedders (the ones the
        fallback was built for) silently swallowed every lifecycle event."""
        from turnstone.core.session import SessionUI

        infos: list[str] = []

        class _ExplicitUI(SessionUI):
            def on_info(self, message: str) -> None:
                infos.append(message)

        session.ui = _ExplicitUI()
        result = session._compaction_event(
            0,
            {
                "phase": "end",
                "ok": True,
                "trigger": "auto",
                "before_tokens": 900,
                "after_tokens": 100,
                "summary": "dense",
            },
        )
        assert result is None  # inherited default returns None, not a stub echo
        # Rendered exactly once — via the inherited default, with no second
        # pass through the duck-type fallback (emit is not None here).
        assert sum("compacted: ~900 -> ~100 tokens" in m for m in infos) == 1
        assert any("dense" in m for m in infos)

    def test_explicit_subclass_override_suppresses_default_lines(self, session):
        """A subclass that implements the hook owns the rendering: no
        classic info lines from the default body, and its return value
        reaches the marker stamp."""
        from turnstone.core.session import SessionUI

        infos: list[str] = []
        seen: list[dict] = []

        class _HookedUI(SessionUI):
            def on_info(self, message: str) -> None:
                infos.append(message)

            def on_compaction(self, payload: dict) -> int | None:
                seen.append(payload)
                return 42

        session.ui = _HookedUI()
        result = session._compaction_event(
            0, {"phase": "end", "ok": True, "trigger": "auto", "summary": "s"}
        )
        assert result == 42
        assert len(seen) == 1
        assert infos == []

    def test_duck_hook_bool_return_never_reaches_marker_stamp(self, session):
        """A duck-typed on_compaction returning ``True`` (bool ⊂ int) must
        coerce to ``None`` — a boolean stamped into the persisted marker's
        event_id fails the PG INSERT after the history swap committed and
        mis-keys the SQLite dedupe (same guard as parse_checkpoint_watermark,
        via _coerce_event_id)."""
        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
            on_compaction=lambda _payload: True,
        )
        result = session._compaction_event(
            0, {"phase": "end", "ok": True, "trigger": "auto", "summary": "s"}
        )
        assert result is None

    def test_coerce_event_id_rejects_bools(self):
        """The shared coercion helper: ints pass, bools and non-ints don't."""
        from turnstone.core.session import _coerce_event_id

        assert _coerce_event_id(46) == 46
        assert _coerce_event_id(0) == 0
        assert _coerce_event_id(True) is None
        assert _coerce_event_id(False) is None
        assert _coerce_event_id(None) is None
        assert _coerce_event_id("46") is None

    def test_raising_on_error_still_emits_exactly_one_failed_end(self, session):
        """A raising on_error (bounded listener queue.Full — the duck-typed
        embedder class) must not void the exactly-one-end contract: the
        guard in _compaction_bailed lets the end emit run, so no pane is
        left holding a frozen progress bar."""
        ends: list[dict] = []

        def _boom(_msg: str) -> None:
            raise RuntimeError("listener queue full")

        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=_boom,
            on_compaction=lambda payload: (
                ends.append(payload) if payload.get("phase") == "end" else None
            ),
        )
        result = session._compaction_bailed(
            "error", "summarizer exploded", trigger="manual", my_generation=0
        )
        assert result is False  # handled bail, no propagation
        assert len(ends) == 1
        assert ends[0]["ok"] is False and ends[0]["reason"] == "error"

    def test_raising_lifecycle_hook_never_propagates(self, session):
        """_compaction_event is the single raise-proofing site for every
        lifecycle emission: a raising on_compaction degrades to a lost
        render (marker id None), never to a propagating exception — a
        raising failed-END re-created the frozen-bar hole one call deeper,
        and a raising SUCCESS end after the committed swap made the
        wrapper backstop fabricate a failed end for a compaction that
        succeeded."""

        def _boom(_payload: dict) -> int:
            raise RuntimeError("hook broken")

        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
            on_compaction=_boom,
        )
        # Success end: swallowed, marker id lost, nothing fabricated.
        assert (
            session._compaction_event(
                0, {"phase": "end", "ok": True, "trigger": "manual", "summary": "s"}
            )
            is None
        )
        # Failed end via the bail path: still returns False, no propagation
        # (pre-guard, the raise re-entered _compaction_bailed through the
        # wrapper backstop and no end was ever emitted on either pass).
        assert (
            session._compaction_bailed("error", "boom", trigger="manual", my_generation=0) is False
        )
        # The duck-type fallback route is guarded by the same try: a
        # raising on_info must not escape either.
        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
            on_info=_boom,
        )
        assert (
            session._compaction_event(
                0, {"phase": "end", "ok": True, "trigger": "manual", "summary": "s"}
            )
            is None
        )


class TestClaimGenerationHookGuard:
    """_claim_generation's on_generation_claimed emission sits on send()'s
    PRE-turn path — before the user turn is appended, before
    _record_fatal_error's coverage — so a raising override must degrade
    to a lost latch-break, never to a silently dropped user message."""

    def test_raising_claim_hook_does_not_abort_the_claim(self, session):
        calls: list[int] = []

        def _boom(gen: int) -> None:
            calls.append(gen)
            raise RuntimeError("broadcast backend down")

        session.ui = SimpleNamespace(
            on_thinking_start=lambda: None,
            on_thinking_stop=lambda: None,
            on_error=lambda _m: None,
            on_generation_claimed=_boom,
        )
        before = session._generation
        claimed = session._claim_generation()
        assert claimed == before + 1  # claim-state writes stayed infallible
        assert session._generation == claimed
        assert calls == [claimed]  # the hook WAS attempted, then contained
        # And again — every claim survives, not just the first.
        assert session._claim_generation() == claimed + 1


class TestCompactionNoticeStamp:
    """_compaction_event is the single display-policy site: failed ends
    carry ``notice`` — renderers show the message iff it is true, instead
    of each re-deriving suppression from reason/trigger/superseded (the
    cross-runtime drift trap the old hand-synced cli.py/conversation.js
    clauses documented)."""

    def _emit(self, session, payload, my_generation=0):
        seen: dict = {}
        with patch.object(session.ui, "on_compaction", side_effect=lambda p: seen.update(p)):
            session._compaction_event(my_generation, payload)
        return seen

    def test_manual_cancelled_end_notice_true(self, session):
        seen = self._emit(
            session,
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "x",
                "trigger": "manual",
            },
        )
        assert seen["notice"] is True

    def test_error_reason_end_notice_false(self, session):
        """reason=error already fired the one red on_error row — the end
        event is card-teardown, never a second line."""
        seen = self._emit(
            session,
            {
                "phase": "end",
                "ok": False,
                "reason": "error",
                "message": "boom",
                "trigger": "manual",
            },
        )
        assert seen["notice"] is False

    def test_cancelled_auto_end_notice_false(self, session):
        """A cancelled AUTO compaction is part of cancelling the turn —
        the send loop prints its own '[Generation cancelled]'."""
        seen = self._emit(
            session,
            {"phase": "end", "ok": False, "reason": "cancelled", "message": "x", "trigger": "auto"},
        )
        assert seen["notice"] is False

    def test_stale_generation_end_notice_false(self, session):
        """A superseded end is one nobody is waiting on — its notice
        mid-turn reads as the LIVE work being cancelled."""
        session._generation = 9
        seen = self._emit(
            session,
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "x",
                "trigger": "manual",
            },
            my_generation=4,
        )
        assert seen["superseded"] is True
        assert seen["notice"] is False

    def test_ok_end_and_start_carry_no_notice(self, session):
        seen = self._emit(
            session,
            {"phase": "end", "ok": True, "trigger": "manual", "summary": "s"},
        )
        assert "notice" not in seen
        seen = self._emit(session, {"phase": "start", "trigger": "manual"})
        assert "notice" not in seen


class TestOrphanedCompactionRetirement:
    """A force-abandoned compaction must retire at its next checkpoint once
    a successor claims the generation — the checkpoint's event arm alone
    can't see it (the successor installed a fresh, clear cancel event)."""

    def test_summarize_batch_raises_when_generation_superseded(self, session):
        session._generation = 5
        with (
            patch.object(session, "_utility_completion") as uc,
            pytest.raises(GenerationCancelled),
        ):
            _summarize_blocks(session, ["block-a"], my_generation=4)
        uc.assert_not_called()  # retired BEFORE spending another model call

    def test_cancel_before_or_during_the_summary_call_aborts_without_retrying(self, session):
        """The summarizer checks the owner's cancel event before dispatching
        and again when the call fails, so a Stop never spends another model
        call, and a transport closed by Stop is reported as cancellation
        rather than as a summary failure."""
        session._cancel_event.set()
        with (
            patch.object(
                session, "_utility_completion", side_effect=RuntimeError("transient")
            ) as uc,
            pytest.raises(GenerationCancelled),
        ):
            _summarize_once(session, "sys", "body")
        uc.assert_not_called()

        session._cancel_event.clear()

        def cancel_mid_call(*_args, **_kwargs):
            session._cancel_event.set()
            raise RuntimeError("stream closed by Stop")

        with (
            patch.object(session, "_utility_completion", side_effect=cancel_mid_call) as uc,
            pytest.raises(GenerationCancelled),
        ):
            _summarize_once(session, "sys", "body")
        uc.assert_called_once()

    def test_summary_call_registers_abortable_stream(self, session):
        """Each summary attempt passes a fresh _CancelRef so cancel() can
        close the in-flight summary HTTP stream — Stop during compaction
        aborts the blocked read instead of waiting out a model call.

        Freshness is pinned per CALL rather than against a session-wide
        register: #832 retired the shared ``_cancel_ref`` slot outright, so
        "not the shared ref" is no longer a statement anything can violate —
        "every call mints its own, and no session-wide slot exists" is."""
        from turnstone.core.session import _CancelRef

        seen: list[object] = []

        def fake_uc(_turns, *, cancel_ref=None, **_kw):
            seen.append(cancel_ref)
            stream = SimpleNamespace(closed=False, close=lambda: None)
            cancel_ref.append(stream)
            assert session._cancel_stream is stream  # eager registration
            return SimpleNamespace(
                content="dense", finish_reason="stop", producer="summary-producer"
            )

        with patch.object(session, "_utility_completion", side_effect=fake_uc):
            assert _summarize_once(session, "sys", "body").text == "dense"
            assert _summarize_once(session, "sys", "body").text == "dense"
        assert len(seen) == 2
        assert all(isinstance(ref, _CancelRef) for ref in seen)
        assert seen[0] is not seen[1]  # scoped to its call, never reused
        assert not hasattr(session, "_cancel_ref")  # and no shared register

    def test_cancel_ref_aborted_property_tracks_event(self, session):
        """model_turn consults cancel_ref.aborted to suppress drain retries
        — a stream our own Stop closed must not be resurrected."""
        from turnstone.core.session import _CancelRef

        ref = _CancelRef(session)
        assert ref.aborted is False
        session._cancel_event.set()
        assert ref.aborted is True
        # Close-on-arrival: a stream appended after the Stop is closed
        # immediately to unblock the waiting read.
        closed: list[bool] = []
        ref.append(SimpleNamespace(close=lambda: closed.append(True)))
        assert closed == [True]

    def test_superseded_ref_does_not_hijack_cancel_stream(self, session):
        """A zombie summary stream arriving AFTER a successor generation
        registered its live stream must neither overwrite _cancel_stream
        (Stop would close the zombie and hang on the live read) nor stay
        open burning tokens — it is closed on arrival."""
        from turnstone.core.session import _CancelRef

        session._generation = 5
        live = SimpleNamespace(close=lambda: None)
        session._cancel_stream = live
        ref = _CancelRef(session, my_generation=4)  # abandoned compaction's ref
        closed: list[bool] = []
        ref.append(SimpleNamespace(close=lambda: closed.append(True)))
        assert session._cancel_stream is live  # not hijacked
        assert closed == [True]  # zombie closed on arrival
        assert ref.aborted is True  # drain retries suppressed

    def test_current_generation_ref_still_registers(self, session):
        from turnstone.core.session import _CancelRef

        session._generation = 3
        ref = _CancelRef(session, my_generation=3)
        closed: list[bool] = []
        stream = SimpleNamespace(close=lambda: closed.append(True))
        ref.append(stream)
        assert session._cancel_stream is stream
        assert closed == []
        assert ref.aborted is False

    def test_summarize_once_scopes_ref_to_its_generation(self, session):
        """The wiring, not just the mechanism: the ref _summarize_once
        constructs must carry the compaction's my_generation, or the
        zombie gate above never engages."""
        from turnstone.core.session import _CancelRef

        session._generation = 3
        seen: list[object] = []

        def fake_uc(_turns, *, cancel_ref=None, **_kw):
            seen.append(cancel_ref)
            return SimpleNamespace(
                content="dense", finish_reason="stop", producer="summary-producer"
            )

        with patch.object(session, "_utility_completion", side_effect=fake_uc):
            _summarize_once(session, "sys", "body", my_generation=3)
        assert isinstance(seen[0], _CancelRef)
        assert seen[0]._my_generation == 3

    def test_summarize_once_uses_the_generation_principal(self, session):
        session._generation = 3
        session._generation_principals[3] = "user-a"
        seen: list[str | None] = []

        def fake_uc(_turns, **kwargs):
            seen.append(kwargs.get("principal_id"))
            return SimpleNamespace(
                content="dense", finish_reason="stop", producer="summary-producer"
            )

        with patch.object(session, "_utility_completion", side_effect=fake_uc):
            _summarize_once(session, "sys", "body", my_generation=3)

        assert seen == ["user-a"]

    def test_stream_closed_by_cancel_maps_to_cancelled_not_error(self, session):
        """A provider error induced by our own stream close (Stop) must end
        the compaction as CANCELLED — checked before the retry policy, so
        even a final-attempt failure never renders 'Compaction failed'."""

        def fake_uc(_turns, **_kw):
            session._cancel_event.set()  # the Stop lands mid-call
            raise RuntimeError("connection closed")

        with (
            patch.object(session, "_utility_completion", side_effect=fake_uc),
            pytest.raises(GenerationCancelled),
        ):
            _summarize_once(session, "sys", "body")


# ---------------------------------------------------------------------------
# Error channel + activity pill (review fix round)
# ---------------------------------------------------------------------------


class TestCompactionErrorChannel:
    def test_handled_error_bail_fires_on_error(self, session):
        """reason='error' bails feed the typed error event (red row +
        Prometheus counter via WebUI.on_error) — the surface compaction
        failures fed before the lifecycle events replaced on_error here."""
        _seed_two_messages(session)
        with (
            patch.object(
                session._compaction_engine, "summarize_blocks", side_effect=RuntimeError("boom")
            ),
            patch.object(session.ui, "on_error") as on_error,
            patch.object(session.ui, "on_compaction") as oc,
        ):
            assert session._compact_messages() is False
        on_error.assert_called_once()
        assert "boom" in on_error.call_args.args[0]
        end = [c.args[0] for c in oc.call_args_list][-1]
        assert end["reason"] == "error"

    def test_non_error_bail_does_not_fire_on_error(self, session):
        session.messages = turns_from_dicts([{"role": "user", "content": "a"}])
        session._msg_tokens = [1]
        with (
            patch.object(session.ui, "on_error") as on_error,
            patch.object(session.ui, "on_compaction"),
        ):
            assert session._compact_messages() is False
        on_error.assert_not_called()

    def test_auto_raising_exit_defers_error_to_send_handler(self, session):
        """An AUTO raising exit propagates into send()'s fatal handler,
        which owns the single on_error — the wrapper emitting a second one
        doubled every pane's red rows and the node's error metric."""
        _seed_two_messages(session)
        session._generation = 1
        with (
            patch.object(session, "_compact_messages_impl", side_effect=RuntimeError("boom")),
            patch.object(session.ui, "on_error") as on_error,
            pytest.raises(RuntimeError),
        ):
            session._compact_messages(auto=True, my_generation=1)
        on_error.assert_not_called()

    def test_manual_raising_exit_emits_exactly_one_error(self, session):
        """MANUAL raising exits have no downstream emitter (the web compact
        worker's runner only logs; the CLI suppresses) — the wrapper's red
        row is the one notification."""
        _seed_two_messages(session)
        with (
            patch.object(session, "_compact_messages_impl", side_effect=RuntimeError("boom")),
            patch.object(session.ui, "on_error") as on_error,
            pytest.raises(RuntimeError),
        ):
            session._compact_messages()
        on_error.assert_called_once()

    def test_cli_compact_error_does_not_crash_repl(self, session):
        """The CLI REPL calls handle_command with no try/except — a raising
        manual compaction error must be swallowed there (after the
        wrapper's red row), not crash the whole REPL."""
        with patch.object(session, "compact_now", side_effect=RuntimeError("boom")):
            assert not session.handle_command("/compact")

    def test_truncated_summary_warns_via_progress_event(self, session):
        _seed_two_messages(session)
        clipped = SimpleNamespace(
            content="partial", finish_reason="length", producer="summary-producer"
        )
        with (
            patch.object(session, "_utility_completion", return_value=clipped),
            patch.object(session.ui, "on_compaction", return_value=5) as oc,
        ):
            assert session._compact_messages() is True
        warnings = [
            c.args[0]
            for c in oc.call_args_list
            if c.args[0].get("phase") == "progress" and c.args[0].get("warning")
        ]
        assert len(warnings) == 1
        assert warnings[0]["warning"] == "summary_truncated"


class TestCompactionActivityPill:
    def test_pill_survives_thinking_start_and_restores_on_end(self, session):
        """on_compaction(start) owns the pill for the whole window — the
        impl's own on_thinking_start must not clobber it — and the end
        restores the pre-compaction pair so a bail can't strand
        'Compacting context…' on an idle workstream."""
        ui = session.ui  # NullUI(SessionUIBase) — the real base machinery
        ui.on_compaction({"phase": "start", "trigger": "manual"})
        assert ui._ws_current_activity == "Compacting context…"
        ui.on_thinking_start()
        assert ui._ws_current_activity == "Compacting context…"  # not clobbered
        ui.on_compaction({"phase": "end", "ok": False, "reason": "not_enough_messages"})
        assert ui._ws_current_activity == ""  # idle pair restored
        assert ui._ws_activity_state == ""
        # Outside a compaction window, thinking writes normally again.
        ui.on_thinking_start()
        assert ui._ws_current_activity == "Reasoning…"

    def test_stale_end_leaves_successor_latch_alone(self, session):
        """A force-abandoned compaction's late end must not unlatch — or
        restore a stale pill pair over — a successor compaction that has
        since taken the latch over (owner = compaction_id)."""
        ui = session.ui
        ui._ws_current_activity = "Running tool: bash"
        ui._ws_activity_state = "tool"
        ui.on_compaction({"phase": "start", "trigger": "manual", "compaction_id": 1})
        # Successor compaction takes the latch over; the ORIGINAL saved
        # pair must survive (not the orphan's "Compacting context…").
        ui.on_compaction({"phase": "start", "trigger": "auto", "compaction_id": 2})
        # The orphan retires late — superseded, no longer the owner.
        ui.on_compaction(
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "Compaction cancelled.",
                "trigger": "manual",
                "compaction_id": 1,
                "superseded": True,
            }
        )
        assert ui._compaction_activity_live  # successor still latched
        assert ui._ws_current_activity == "Compacting context…"
        # The successor's own end restores the ORIGINAL pre-compaction pair.
        ui.on_compaction(
            {
                "phase": "end",
                "ok": False,
                "reason": "irreducible",
                "message": "x",
                "trigger": "auto",
                "compaction_id": 2,
            }
        )
        assert not ui._compaction_activity_live
        assert ui._ws_current_activity == "Running tool: bash"
        assert ui._ws_activity_state == "tool"

    def test_superseded_end_unlatches_without_restoring(self, session):
        """When the orphan's end arrives with no successor compaction, the
        latch must clear (so the live turn's thinking writes resume) but its
        stale saved pair must NOT overwrite the live turn's pill."""
        ui = session.ui
        ui.on_compaction({"phase": "start", "trigger": "manual", "compaction_id": 3})
        ui.on_compaction(
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "Compaction cancelled.",
                "trigger": "manual",
                "compaction_id": 3,
                "superseded": True,
            }
        )
        assert not ui._compaction_activity_live
        assert ui._ws_current_activity == "Compacting context…"  # no stale restore
        ui.on_thinking_start()  # the live turn recovers the pill
        assert ui._ws_current_activity == "Reasoning…"

    def test_superseded_progress_is_swallowed(self, session):
        """An abandoned compaction's progress chatter is dropped at the base
        (returns None, nothing enqueued) — panes must not re-create a card
        for a dead compaction via their defensive-create — while its END
        still flows so the pane can retire the card it painted live."""
        ui = session.ui
        live = ui.on_compaction(
            {"phase": "progress", "part": 1, "total": 2, "depth": 0, "compaction_id": 4}
        )
        assert isinstance(live, int)
        stale = ui.on_compaction(
            {
                "phase": "progress",
                "part": 2,
                "total": 2,
                "depth": 0,
                "compaction_id": 4,
                "superseded": True,
            }
        )
        assert stale is None
        end = ui.on_compaction(
            {
                "phase": "end",
                "ok": False,
                "reason": "cancelled",
                "message": "x",
                "trigger": "manual",
                "compaction_id": 4,
                "superseded": True,
            }
        )
        assert isinstance(end, int)

    def test_superseded_split_on_the_wire(self, session):
        """Ends carry ``superseded`` on the wire (typed in both SDKs — a
        pane must skip failure notices for a force-abandoned compaction's
        late end); start/progress never carry it: live ones are by
        definition not superseded and stale ones are swallowed whole."""
        ui = session.ui
        with patch.object(ui, "_enqueue", return_value=9) as enq:
            ui.on_compaction({"phase": "start", "trigger": "manual", "compaction_id": 5})
        assert "superseded" not in enq.call_args.args[0]
        assert enq.call_args.args[0]["compaction_id"] == 5
        with patch.object(ui, "_enqueue", return_value=10) as enq:
            ui.on_compaction(
                {
                    "phase": "end",
                    "ok": True,
                    "trigger": "manual",
                    "compaction_id": 5,
                    "summary": "s",
                }
            )
        assert enq.call_args.args[0]["superseded"] is False
        with patch.object(ui, "_enqueue", return_value=11) as enq:
            ui.on_compaction(
                {
                    "phase": "end",
                    "ok": False,
                    "reason": "cancelled",
                    "message": "x",
                    "trigger": "manual",
                    "compaction_id": 5,
                    "superseded": True,
                }
            )
        assert enq.call_args.args[0]["superseded"] is True

    def test_generation_claim_breaks_stale_latch_and_restores(self, session):
        """A new generation claim is the moment any live latch is provably
        stale (the worker slot serializes turns) — the claim unlatches AND
        restores the saved pill pair, so the successor turn's thinking
        writes resume immediately and a follow-up /compact's start saves a
        correct pre-pair instead of the orphan's 'Compacting context…'."""
        ui = session.ui
        ui._ws_current_activity = "Running tool: bash"
        ui._ws_activity_state = "tool"
        ui.on_compaction({"phase": "start", "trigger": "manual", "compaction_id": 7})
        assert ui._compaction_activity_live
        # Successor claims (send() or compact_now() entry) — the orphan's
        # latch breaks and the pre-compaction pair is restored.
        session._claim_generation()
        assert not ui._compaction_activity_live
        assert ui._ws_current_activity == "Running tool: bash"
        assert ui._ws_activity_state == "tool"
        # And thinking writes work again for the live turn.
        ui.on_thinking_start()
        assert ui._ws_current_activity == "Reasoning…"
        # No live latch: a claim is a no-op (no restore of stale pairs).
        ui._ws_current_activity = "Custom"
        session._claim_generation()
        assert ui._ws_current_activity == "Custom"

    def test_force_stop_then_second_compact_restores_pill(self, session):
        """End-to-end pill lifecycle across an orphaned compaction: force
        stop → a second /compact runs and completes → the pill must settle
        on the PRE-ORPHAN pair, not a stranded 'Compacting context…'."""
        _seed_two_messages(session)
        ui = session.ui
        ui._ws_current_activity = ""
        ui._ws_activity_state = ""
        # First /compact latches, then is force-abandoned (no end event
        # reaches the UI before the successor starts).
        ui.on_compaction({"phase": "start", "trigger": "manual", "compaction_id": 1})
        assert ui._ws_current_activity == "Compacting context…"
        # Second /compact: compact_now claims (breaking the stale latch,
        # restoring the idle pair), then runs a real compaction.
        summary = SimpleNamespace(
            content="dense", finish_reason="stop", producer="summary-producer"
        )
        with patch.object(session, "_utility_completion", return_value=summary):
            assert session.compact_now() is True
        assert not ui._compaction_activity_live
        assert ui._ws_current_activity == ""  # idle pair, not the orphan's text
        assert ui._ws_activity_state == ""


@pytest.mark.parametrize("compactions", [1, 2])
def test_final_answer_survives_end_of_turn_compaction(session, compactions):
    """The completion notice reads the answer, not the summary (#1686)."""
    session.messages = turns_from_dicts([{"role": "user", "content": "task"}])
    session._msg_tokens = [1]
    session._title_generated = True
    summary = SummaryResult(text="## Decisions\n- Cleaned up.", producer="test")

    with (
        patch.object(session, "_stream_response", return_value=make_result("42 files cleaned")),
        patch.object(session, "_full_messages", return_value=[]),
        patch.object(session, "_update_token_table"),
        patch.object(session, "_print_status_line"),
        patch.object(session, "_emit_state"),
        patch.object(session, "_estimated_prompt_tokens", return_value=8_500),
        patch.object(session._compaction_engine, "summarize_once", return_value=summary),
        patch.object(session._compaction_engine, "summarize_blocks", return_value=summary),
        patch("turnstone.core.session.save_message"),
    ):
        session.send("go")
        if compactions == 2:
            session._compact_messages(auto=True)

    assert session.messages[-1].source == COMPACTION_SOURCE
    assert session.final_answer_text() == "42 files cleaned"
