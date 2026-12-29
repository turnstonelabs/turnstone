"""Operator-context helpers — first-class system turns.

Operator-level context injected mid-session (output-guard findings, user
interjections, metacognitive nudges, skill hints) lives in the conversation
trajectory as first-class ``{"role": "system", "_source": <kind>, "content":
...}`` turns (see :func:`make_system_turn`).  At the wire boundary each turn is
either kept inline (native mid-conversation system messages, on any model whose
capability row sets ``supports_mid_conversation_system``) or folded into the
preceding turn as a nonce-delimited ``[start system-reminder_{nonce}]`` fence
for every other model.  The fence mechanism (mint / neutralise / wrap) lives in
:mod:`turnstone.core.fence`, shared with the output-guard judge so the two trust
boundaries cannot drift; ``lowering.fold_system_turns`` applies it.

This module also hosts :func:`parse_priority` (the ``!!!`` priority prefix on
queued user messages) and :func:`render_user_interjection` (the user-authored
framing for a drained queued message).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Final

from turnstone.core.output_guard import surviving_line_ranges

if TYPE_CHECKING:
    from turnstone.core.output_guard import OutputAssessment

# Priority constants
PRIORITY_IMPORTANT: Final = "important"
PRIORITY_NOTICE: Final = "notice"
# A comment typed when approving the start of a sub-agent.  No prefix gives it.
PRIORITY_APPROVAL: Final = "approval"


def parse_priority(text: str) -> tuple[str, str]:
    """Extract priority prefix from user message text.

    Returns ``(cleaned_text, priority)`` where *priority* is
    ``"important"`` if the message starts with ``!!!`` or ``"notice"``
    otherwise.
    """
    if text.startswith("!!!"):
        return text[3:].lstrip(), PRIORITY_IMPORTANT
    return text, PRIORITY_NOTICE


# User-interjection framing.  A queued user message that drains mid-turn becomes
# a ``user_interjection`` system turn; this preamble keeps it framed as the
# *user's* words, not an operator directive.  That matters most on the native
# mid-conversation-system path, where the turn enters as a real ``role=system``
# message: without the "the user sent…" framing the user's text would inherit
# system/operator authority (an authority inversion).  The priority controls
# urgency wording; the body marker separates the framing from the verbatim body.
_USER_INTERJECTION_NOTICE_PREAMBLE: Final = (
    "The user sent additional context while you were working. "
    "Incorporate if relevant, otherwise continue."
)
_USER_INTERJECTION_IMPORTANT_PREAMBLE: Final = (
    "The user sent a message while you were working. You MUST address this before continuing."
)
# A condition holds for all of the work.  "Address this" could end it with a text reply.
_USER_INTERJECTION_APPROVAL_PREAMBLE: Final = (
    "The user approved this task with a comment. Keep to it while you work."
)
_USER_INTERJECTION_PREAMBLES: Final = {
    PRIORITY_NOTICE: _USER_INTERJECTION_NOTICE_PREAMBLE,
    PRIORITY_IMPORTANT: _USER_INTERJECTION_IMPORTANT_PREAMBLE,
    PRIORITY_APPROVAL: _USER_INTERJECTION_APPROVAL_PREAMBLE,
}
_USER_INTERJECTION_BODY_MARKER: Final = "\n\nUser message: "


def render_output_guard_text(meta: dict[str, Any]) -> str:
    """Render an ``output_guard`` system turn's text from its structured *meta*.

    *meta* carries ``{flags, risk_level, annotations, redacted}``, and
    ``result`` when the finding is about one of several results.  Returns the
    operator/model-facing prose — the flag list + risk level, one indented line
    per annotation, and (when credentials were redacted) the do-not-reconstruct
    notice.  This is the text projection of the structured guard finding: the
    producer (:func:`output_guard_advisory`) builds *meta* and derives the turn
    ``content`` from it via this function, so the wire text and the FE
    guard-finding card cannot drift (both read the same *meta*).
    """
    flags = meta.get("flags") or []
    risk_level = str(meta.get("risk_level") or "none")
    result = meta.get("result")
    where = ""
    if isinstance(result, dict):
        tool = f", {result['tool']}" if result.get("tool") else ""
        where = f" (result {result['index']} of {result['count']}{tool})"
    lines = [f"Output guard{where}: {', '.join(flags)} ({risk_level.upper()})"]
    for ann in meta.get("annotations") or []:
        lines.append(f"  {ann}")
    if meta.get("redacted"):
        lines.append(
            "Credentials have been redacted. Do not attempt to reconstruct redacted values."
        )
    return "\n".join(lines)


# What a label may print as a tool's name: the characters registered names
# use.  The advisory reaches the model with operator authority, so a name with
# anything else (a newline in an MCP server's tool name, say) is left out, and
# the label names the result by position alone.  The summarizer's blocks do the
# same: their first line says which tool a result came from.
LABEL_TOOL_NAME: Final = re.compile(r"[A-Za-z0-9_.-]{1,128}")

# Added to an output_guard advisory when the result was cut after the guard read
# it: the task-agent guard reads past the clip so it can redact a credential
# that straddles it, and the main loop cuts again a result that redaction made
# longer than its share.  Either way a finding can concern text the model never
# receives.
OUTPUT_GUARD_CUT_NOTICE: Final = (
    "Part of this result was cut before you received it; the finding may concern that part."
)


def render_line_spans(ranges: tuple[tuple[int, int], ...]) -> str:
    """Line ranges as the advisory names them: ``12-14, 40``."""
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in ranges)


def render_cited_lines(ranges: tuple[tuple[int, int], ...]) -> str:
    """Name the judge's cited line ranges, never their content.

    Tool output can print numbers of its own (``read_file`` numbers file lines
    from its offset; search and shell output cite ``path:line``), so the
    sentence says what its numbers count.  The judge picked the lines after
    reading the output, which can steer it, and at most
    :data:`~turnstone.core.output_guard.MAX_CITED_RANGES` ranges survive, so the
    sentence points without bounding where the model looks.
    """
    return (
        "Flagged lines, counted from the first line of this result and not by any line "
        f"numbers printed in it: {render_line_spans(ranges)}. Other lines may matter too; "
        "treat the whole result with the same caution."
    )


def output_guard_advisory(
    assessment: OutputAssessment,
    *,
    received: str | list[Any] | None = None,
    index: int = 1,
    count: int = 1,
    tool: str = "",
) -> tuple[str, dict[str, Any]]:
    """Return an ``output_guard`` system turn's text and its structured *meta*.

    Both loops build their advisory here, so one assessment reads the same in
    either.  The meta is the source of truth: the text derives from it through
    :func:`render_output_guard_text`, and the FE guard-finding card renders the
    same meta, so the two cannot drift.  Cited lines (:func:`render_cited_lines`)
    and :data:`OUTPUT_GUARD_CUT_NOTICE` follow the annotations.

    *received* is the result as the model receives it.  Checked here, once,
    against the text the guard returned (``assessment.returned_text``): a
    result cut since then keeps only the citations that still name the same
    lines (:func:`~turnstone.core.output_guard.surviving_line_ranges`) and gets
    the cut notice, and a list result gets no citations, since its parts' line
    numbers are ambiguous once the parts reach the model as one result.

    Every advisory of a step follows the step's last tool result, since a turn's
    results must stay together on the wire.  When the step returned several,
    the advisory names its own by position among them (*index* of *count*, from
    1) and by *tool*, the registered name of the tool that produced it, when it
    is plain letters, digits, ``_``, ``.`` and ``-``; one result needs no label.
    """
    cited = assessment.cited_lines
    returned = assessment.returned_text
    cut = False
    if isinstance(received, list):
        cited = ()
    elif isinstance(received, str) and returned is not None:
        cut = received != returned
        if cut:
            cited = surviving_line_ranges(cited, returned, received)
    annotations = list(assessment.annotations)
    if cited:
        annotations.append(render_cited_lines(cited))
    if cut:
        annotations.append(OUTPUT_GUARD_CUT_NOTICE)
    meta: dict[str, Any] = {
        "flags": list(assessment.flags),
        "risk_level": assessment.risk_level,
        "annotations": annotations,
        "redacted": assessment.sanitized is not None,
    }
    if count > 1:
        label_tool = tool if LABEL_TOOL_NAME.fullmatch(tool) else ""
        meta["result"] = {"index": index, "count": count, "tool": label_tool}
    return render_output_guard_text(meta), meta


def render_user_interjection(message: str, priority: str) -> str:
    """Frame a queued user *message* as user-authored operator context.

    Returns ``"{preamble}\\n\\nUser message: {message}"`` — the preamble varies
    by *priority* (``important`` → must-address; ``approval`` → keep to it;
    otherwise → incorporate-if-relevant).  Used by ``ChatSession._collect_advisories`` when turning a
    drained queued message into a ``user_interjection`` system turn.
    """
    preamble = _USER_INTERJECTION_PREAMBLES.get(priority, _USER_INTERJECTION_NOTICE_PREAMBLE)
    return f"{preamble}{_USER_INTERJECTION_BODY_MARKER}{message}"


# -- First-class system turns -------------------------------------------------
# Operator-context (output-guard findings, user interjections, metacognitive
# nudges) lives in the conversation trajectory as real
# ``{"role": "system", "_source": <kind>, "content": ...}`` messages rather
# than spliced into a neighbouring turn's ``content``.  At the wire boundary a
# system turn is either kept inline (native mid-conversation system messages —
# any model whose capability row sets supports_mid_conversation_system) or
# folded into the preceding turn as a
# ``[start system-reminder]`` block (every other model).  ``_source`` classifies the turn for UI rendering
# and replay; it rides the persisted ``_source`` column and is stripped before
# the LLM wire by ``sanitize_messages``.  See ``ChatSession`` for the producers
# and the fold-or-keep pass.

# Canonical ``_source`` values.  ``output_guard`` / ``user_interjection`` /
# ``skill_hint`` come from the advisory producers above (skill_hint via
# ``ChatSession._skill_hint`` queuing onto the tool channel); the rest mirror the
# metacognition nudge types (``turnstone.core.metacognition._NUDGE_MAP``) — kept
# in sync by ``tests/test_tool_advisory.py::TestMakeSystemTurn``.
SYSTEM_TURN_SOURCES: Final = frozenset(
    {
        "output_guard",
        "user_interjection",
        "skill_hint",
        "correction",
        "denial",
        "completion",
        "compaction_pending",
        "compaction_resume",
        "idle_children",
        "idle_tasks",
        "watch_triggered",
        # Background-shell exit notice (#817) — rides the same external-event
        # rail as ``watch_triggered``; carries ``shell_id`` / ``command`` /
        # ``exit_code`` / ``unread_lines`` metadata.
        "background_shell_exit",
        "participant_joined",
        "memory_pointer",
    }
)


def make_system_turn(source: str, content: str, **meta: Any) -> dict[str, Any]:
    """Build a first-class operator-context system turn for ``self.messages``.

    Returns ``{"role": "system", "_source": source, "content": content}``, plus a
    ``_source_meta`` dict of the *meta* keyword fields when any are supplied.
    *source* must be one of :data:`SYSTEM_TURN_SOURCES`.

    The *meta* fields are the turn's structured per-kind data (e.g.
    ``watch_triggered``'s ``watch_name`` / ``command`` / ``poll_count`` /
    ``max_polls`` / ``is_final``; ``user_interjection``'s ``priority``).  They
    ride as ONE ``_source_meta`` dict — a single carrier that maps cleanly to the
    one ``conversations.meta`` storage column, the one ``Turn.meta.extra
    ["source_meta"]`` field (via :func:`turnstone.core.trajectory.turn_from_dict`),
    and the one ``meta`` field the live ``on_system_turn`` SSE event / the
    ``/history`` projection hand the frontend so it can rebuild per-kind rendering
    (the ``watch_triggered`` card).  Being a ``_``-prefixed key, ``_source_meta``
    is stripped before the LLM wire by ``sanitize_messages`` (and the Anthropic
    native mid-conversation path copies only ``role`` + ``content``), so no
    request holds the structured fields.  Only a compaction reads one for the
    model: its summary quotes a ``user_interjection``'s ``message``.

    ``content`` is stored and — on the native mid-conversation-system path
    (any row with supports_mid_conversation_system) — sent verbatim, so
    fence-escaping is NOT
    done here.  It belongs to the fallback fold step, which wraps the content
    in a nonce-delimited ``[start system-reminder_{nonce}]`` fence via
    :func:`turnstone.core.fence.wrap` (applied in
    ``lowering.fold_system_turns``).  Escaping in this builder would corrupt
    the native path, where there is no fence to break out of.
    """
    if source not in SYSTEM_TURN_SOURCES:
        raise ValueError(f"unknown system-turn source: {source!r}")
    turn: dict[str, Any] = {"role": "system", "_source": source, "content": content}
    if meta:
        turn["_source_meta"] = dict(meta)
    return turn
