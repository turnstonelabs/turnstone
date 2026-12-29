"""Lifecycle-agnostic policy, sizing, and recursive summarization.

The lifecycle of a compaction (its durability, UI events and generation commits)
is in :mod:`turnstone.core.session`.  This module contains only the mechanics.
It deliberately knows nothing about ``ChatSession``, storage backends, UI protocols, or
which trajectory will receive the resulting summary.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from turnstone.core.completion_recovery import EmptyCompletionError, is_context_overflow
from turnstone.core.model_turn import ModelTurnResult
from turnstone.core.storage._utils import COMPACTION_SOURCE
from turnstone.core.tool_advisory import LABEL_TOOL_NAME
from turnstone.core.trajectory import Turn, TurnProvenance, TurnTime
from turnstone.core.truncation import truncate_text
from turnstone.core.turn_clock import received

if TYPE_CHECKING:
    from turnstone.core.providers._protocol import UsageInfo


def _compaction_marker(_omitted: int, original: int, _limit: int) -> str:
    """Size marker for compaction projections: the total is what a summary needs."""

    return f"\n…[truncated — {original:,} chars total]…\n"


class CompactionIrreducibleError(Exception):
    """The recursive summarizer could not shrink an over-window input."""


@dataclass(frozen=True, slots=True)
class SummaryResult:
    """Compacted text plus the identity of its final model turn."""

    text: str
    producer: str | None
    provenance: TurnProvenance = field(default_factory=TurnProvenance)


@dataclass(frozen=True, slots=True)
class CompactionPolicy:
    """Pure soft/hard compaction threshold policy.

    ``owed`` is the cooperative mid-turn decision: compact immediately above
    the hard ceiling, or above the soft threshold after the model has already
    received its one wind-down advisory.  End-of-turn callers intentionally use
    ``over_soft`` directly because there is no further cooperative turn to wait
    for.
    """

    context_window: int
    auto_compact_pct: float

    def over_soft(self, used: int) -> bool:
        return used > self.context_window * self.auto_compact_pct

    def over_hard(self, used: int) -> bool:
        return used > self.context_window * min(0.95, self.auto_compact_pct + 0.10)

    def owed(self, used: int, *, advised: bool) -> bool:
        return self.over_hard(used) or (self.over_soft(used) and advised)


# One message's ``(text_chars, fixed_tokens, document_chars)``: the characters the
# chars-per-token ratio converts, the tokens already known exactly that the ratio
# must neither learn from nor re-estimate (the fixed image charge, the provider's
# own count of a replayed native lane), and the document characters that budget
# without teaching the text ratio.
MessageMeasure = Callable[[dict[str, Any] | Turn], tuple[int, int, int]]

# A message's replayed native-lane cost toward one provider, 0 for any other message: the part
# of the measure's fixed bucket that is a provider's reported figure rather than this process's
# own exact count.
LaneMeasure = Callable[[dict[str, Any] | Turn], int]


class BoundMeasure(NamedTuple):
    """A measure and its lane reader bound to one replay producer in one expression."""

    measure: MessageMeasure
    lane: LaneMeasure


def calibrated_chars_per_token(
    *,
    prompt_tokens: int,
    messages: Sequence[dict[str, Any] | Turn],
    tool_def_chars: int,
    measure: MessageMeasure,
    fallback: float,
    lane_tokens: int = 0,
) -> float:
    """Return a provider-anchored text chars/token ratio.

    Fixed token charges (an image's exact figure) are subtracted from the provider's
    count before dividing, and documents contribute to budgeting without polluting
    the text ratio, matching the session estimator's established accounting.  If
    the provider count cannot yield a positive text denominator, retain ``fallback``.
    ``lane_tokens`` is the part of the fixed charges that is a provider's reported
    figure (the replayed lanes' counts, summed over ``messages``): a request that
    carries one is not a calibration sample and returns ``fallback`` unchanged.  The
    count is not this process's, and under reasoning replay off it holds thinking the
    request never carried, so subtracting it as exact would leave too small a text
    remainder and send the ratio, and every later estimate, far off.  The ratio keeps
    its value, which is the default when nothing had calibrated it yet (a reopened or
    forked workstream whose live history holds a search turn, a sub-agent whose first
    reply is one), until compaction removes the lane from the history or a request is
    served by another replay family.
    """

    if lane_tokens:
        return fallback
    text_chars = tool_def_chars
    fixed_tokens = 0
    for message in messages:
        message_text, message_fixed, _document_chars = measure(message)
        text_chars += message_text
        fixed_tokens += message_fixed
    text_prompt_tokens = prompt_tokens - fixed_tokens
    if text_prompt_tokens <= 0 or text_chars <= 0:
        return fallback
    return text_chars / text_prompt_tokens


@dataclass(frozen=True, slots=True)
class ContextUsage:
    """The two context figures one completed call yields.

    ``anchor`` is what this request carried: the prefix count the estimators anchor on before
    the assistant turn is appended.  ``served`` is the same figure when the provider reported
    it, the denominator for the chars-per-token calibration, or ``None`` when the provider gave
    no single-pass figure and the caller's own estimate stood in, which teaches the ratio
    nothing.  What the provider appended inside the response is not a context figure of the
    request: it is the assistant turn's own cost, recorded on that turn by the completion
    builder (:data:`turnstone.core.trajectory.NATIVE_TOKENS_META_KEY`), so the next request's
    context is the anchor plus the accepted turn's charge.
    """

    anchor: int
    served: int | None


def accepted_turn_tokens(
    turn: dict[str, Any] | Turn,
    *,
    completion_tokens: int | None,
    measure: MessageMeasure,
    chars_per_token: float,
) -> int:
    """The tokens one accepted assistant turn adds to the next request.

    The provider's completion count covers the turn's text and its thinking under either replay
    posture.  The measure's fixed bucket is the lane: the provider's own count of what it
    appended inside the response, charged toward the provider that replays it and 0 toward any
    other.  The charge is their sum.  The pre-search output the provider fed back into its own
    next pass sits in both counts, so such a turn is over-charged by that share, bounded by the
    completion count.  A missing or zero completion count (no usage, or a gateway that reports
    none) charges from the measure instead: the text from characters plus the fixed tokens.
    """
    text_chars, fixed_tokens, document_chars = measure(turn)
    if not completion_tokens:
        return measured_tokens(
            text_chars, fixed_tokens, document_chars, chars_per_token=chars_per_token
        )
    return max(1, completion_tokens) + fixed_tokens


def measured_tokens(
    text_chars: int, fixed_tokens: int, document_chars: int, *, chars_per_token: float
) -> int:
    """One message's token estimate from its measure: the characters at the ratio, plus the
    fixed tokens as they are, never below one.  The arithmetic :func:`accepted_turn_tokens` applies
    to a turn with no completion count.  The session's own per-message re-estimate converts fixed
    tokens to characters at the ratio and divides them back out, which can land one token under
    this figure at ratios other than the default.
    """
    return max(1, int((text_chars + document_chars) / chars_per_token) + fixed_tokens)


def resolve_context_usage(
    usage: UsageInfo, *, local_request_estimate: Callable[[], int]
) -> ContextUsage:
    """Turn one call's reported usage into the anchor and the calibration denominator.

    A plain response reports one sampling pass, so ``prompt_tokens`` is both the anchor and the
    denominator. Hosted tools can include transient search input or sum input across passes
    (``prompt_tokens_cumulative``); the request's own size is then the provider's single-pass
    figure when it gave one (``served_prompt_tokens``), else the caller's local estimate of what
    it sent. What the provider appended that the next request replays (``appended_prompt_tokens``)
    is never folded into the anchor: it is the assistant turn's cost, recorded on the turn by the
    completion builder. Charging it there keeps the anchored estimate and the re-estimate from
    characters equal. ``local_request_estimate`` is called only when the provider left the
    request's size unknown, so callers pay for the estimate, and touch the state it reads, only
    then.
    """

    if not usage.prompt_tokens_cumulative:
        return ContextUsage(
            anchor=usage.prompt_tokens,
            served=usage.served_prompt_tokens or usage.prompt_tokens,
        )
    if usage.served_prompt_tokens > 0:
        served = usage.served_prompt_tokens
        return ContextUsage(anchor=served, served=served)
    return ContextUsage(anchor=max(0, local_request_estimate()), served=None)


SummaryCompletion = Callable[[str, str, int], ModelTurnResult]


def _ignore_progress(_payload: dict[str, Any]) -> None:
    return None


@dataclass(frozen=True, slots=True)
class SummaryRuntime:
    """All mutable-world dependencies required by one summary transaction.

    The scalars are the owner's sizing; the callables are the owner's
    behavior: how a summary is sampled, how the owner reports cancellation,
    and where progress goes. Overflow classification does not vary by owner;
    the engine consults the shared classifier directly.
    """

    context_window: int
    chars_per_token: float
    compact_max_tokens: int
    lane_max_output_tokens: int | None
    continuation_overhead_tokens: int
    complete: SummaryCompletion
    check_cancelled: Callable[[], None]
    on_progress: Callable[[dict[str, Any]], None] = _ignore_progress


class CompactionEngine:
    """Stateless recursive conversation summarizer."""

    SUMMARY_SAFETY_MARGIN = 0.05
    SUMMARY_BUDGET_FRACTION = 0.75
    MAX_SUMMARY_DEPTH = 5
    MIN_SUMMARY_BUDGET_CHARS = 2000
    MIN_SUMMARY_OUTPUT_TOKENS = 512
    MIN_CARRY_BUDGET_CHARS = 2000

    COMPACT_OUTPUT_FORMAT = (
        "1. **Output format** — use these exact sections, omit any that are empty:\n"
        "   - **## Decisions**: Choices made (architecture, libraries, approaches).\n"
        "   - **## Files**: Files read, created, or modified, with brief notes.\n"
        "   - **## Key code**: Exact function names, class names, variable names, "
        "and short code snippets the assistant will need. "
        "Preserve identifiers verbatim — do NOT paraphrase.\n"
        "   - **## Tool results**: Important tool outputs (errors, search matches, "
        "file contents) that inform ongoing work.\n"
        "   - **## Timeline**: When things happened whose age can matter later: "
        "a token or lease with a lifetime, a check that can go stale, a long run, "
        "a break in the work. One line each, oldest first, starting with its time "
        "as given. Of the same kind keep only the latest. Ordinary reads, edits "
        "and messages don't belong here.\n"
        "   - **## Open tasks**: What the user asked for that is not yet done, "
        "with enough context to continue.\n"
        "   - **## User preferences**: Workflow preferences, constraints, or "
        "instructions the user stated.\n"
        "   - **## Memories to save**: Corrections, preferences, or learnings "
        "the user expressed that should be persisted across sessions. "
        "Format each as: `name: description — content`. "
        "Only include items the user explicitly stated, not inferences.\n\n"
    )
    COMPACTOR_SYSTEM_PROMPT = (
        "# Conversation Compactor\n\n"
        "Your output REPLACES the conversation history — the assistant "
        "will continue from your summary with no access to the original messages.\n\n"
        + COMPACT_OUTPUT_FORMAT
        + "2. **Density rules:**\n"
        "   - Every token should carry information.\n"
        "   - Preserve exact paths, identifiers, and numbers — never paraphrase these.\n"
        "   - Omit pleasantries, acknowledgments, and reasoning that led to dead ends.\n"
        "   - If a tool call's result was an error that was later resolved, "
        "keep only the resolution.\n"
        "   - A block starts at the left margin with who or which tool it came from "
        "and, where that is known, when it was received. The lines indented under it "
        "are its text, and a time in there is only part of that text.\n\n"
        "3. **Common mistakes to avoid:**\n"
        "   - Paraphrasing file paths, function names, or variable names\n"
        "   - Including dead-end explorations or superseded decisions\n"
        "   - Omitting the open tasks section when work remains\n"
        "   - Being verbose — this is a summary, not a transcript"
    )
    COMPACTOR_MERGE_SYSTEM_PROMPT = (
        "# Summary Merger\n\n"
        "You are given several partial summaries of ONE conversation, produced by "
        "compacting consecutive slices in order. Merge these partial summaries into a "
        "single summary that REPLACES the conversation history — the assistant will "
        "continue from your merged summary with no access to the originals.\n\n"
        + COMPACT_OUTPUT_FORMAT
        + "2. **Merge rules:**\n"
        "   - Preserve every distinct decision, file, identifier, and open task across "
        "all partials; later partials reflect more recent state, so on conflict prefer "
        "the later one.\n"
        "   - Deduplicate: fold repeated items into one, keeping the most specific.\n"
        "   - Preserve exact paths, identifiers, and numbers — never paraphrase these.\n"
        "   - Be dense; this is a summary, not a transcript."
    )
    COMPACT_USER_PREFIX = "Compact the following conversation:\n\n"

    @staticmethod
    def summary_tool_names(messages: Sequence[dict[str, Any]]) -> dict[str, str]:
        """Map tool-call IDs over the full selection, not one packed batch."""

        names: dict[str, str] = {}
        for message in messages:
            for tool_call in message.get("tool_calls", []):
                call_id = tool_call.get("id", "")
                name = tool_call.get("function", {}).get("name", "unknown")
                if call_id:
                    names[call_id] = name
        return names

    @staticmethod
    def format_message_for_summary(
        message: dict[str, Any], tool_names: dict[str, str]
    ) -> str | None:
        """One message as a block: who it came from, when, and its text.

        A message is cut to 2,000 characters, except an earlier compaction's summary with what
        was added to it: that is all there is left of what came before it, so it is cut only
        where it would take more than half of a request.  A message without text is a block only
        for its time, like the result of a call that said nothing; a wake is none, since its
        notices have the time.
        """
        role = message["role"].upper()
        content = message.get("content") or ""
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if part.get("type") == "text":
                    text_parts.append(part["text"])
                elif part.get("type") in ("image_url", "image"):
                    text_parts.append("[image]")
            content = " ".join(text_parts)
        if message.get("tool_calls"):
            calls = []
            for tool_call in message["tool_calls"]:
                name = tool_call.get("function", {}).get("name", "?")
                arguments = tool_call.get("function", {}).get("arguments", "")
                calls.append(f"{name}({arguments})")
            content += "\n[Called: " + ", ".join(calls) + "]"
        if role == "TOOL":
            tool = tool_names.get(message.get("tool_call_id", ""), "")
            role = f"TOOL[{tool if LABEL_TOOL_NAME.fullmatch(tool) else 'tool'}]"
        turn_time = TurnTime.from_meta(message.get("_time"))
        if not content and (turn_time is None or role == "USER"):
            return None

        if message.get("_source") != COMPACTION_SOURCE:
            content = truncate_text(
                content,
                2000,
                mode="head_tail",
                head_fraction=2 / 3,
                marker_factory=_compaction_marker,
            ).text
        came = f" [{received(turn_time)}]" if turn_time is not None else ""
        return f"{role}{came}: {content}"

    def summary_blocks(self, messages: Sequence[dict[str, Any]]) -> list[str]:
        tool_names = self.summary_tool_names(messages)
        return [
            line
            for message in messages
            if (line := self.format_message_for_summary(message, tool_names)) is not None
        ]

    def format_messages_for_summary(self, messages: Sequence[dict[str, Any]]) -> str:
        return "\n\n".join(self.summary_blocks(messages))

    def summary_output_tokens(self, runtime: SummaryRuntime) -> int:
        """Reserve summary output while leaving at least half the window for input.

        ``compact_max_tokens`` may itself equal a small model's entire window.
        Applying only that setting and the lane output cap would leave no room
        for the history being summarized.
        """

        hard_cap = (
            min(runtime.compact_max_tokens, runtime.lane_max_output_tokens)
            if runtime.lane_max_output_tokens
            else runtime.compact_max_tokens
        )
        window_cap = max(self.MIN_SUMMARY_OUTPUT_TOKENS, runtime.context_window // 2)
        return min(hard_cap, window_cap)

    def carry_budget_chars(self, runtime: SummaryRuntime, carries: int = 1) -> int:
        """Return one verbatim carry's budget after accounting for its siblings.

        Foreground compaction can carry a wind-down, the last user request, and
        coordinator handles at once; task compaction may carry its wind-down.
        Dividing the common spare prevents independently sized carries from
        stacking past the post-compaction window. The floor deliberately wins
        on pathological tiny windows so some exact state survives and the
        provider-overflow backstop can make the final ruling.
        """

        reserve = self.summary_output_tokens(runtime)
        margin = int(runtime.context_window * self.SUMMARY_SAFETY_MARGIN)
        spare = max(
            0,
            runtime.context_window - reserve - margin - runtime.continuation_overhead_tokens,
        )
        budget_tokens = min(runtime.context_window // 4, spare // max(1, carries))
        return max(self.MIN_CARRY_BUDGET_CHARS, int(budget_tokens * runtime.chars_per_token))

    def summary_input_budget_chars(self, runtime: SummaryRuntime) -> int:
        """Bound one summary call's formatted input in calibrated characters.

        Reserve output, the fixed compactor prompt, and a safety margin, then
        derate the remainder because a reactive path may still have the default
        optimistic chars/token ratio. The ordinary minimum is capped at the
        true remaining capacity; flooring beyond it would manufacture the very
        summary-call overflow this budget prevents.
        """

        output_reserve = self.summary_output_tokens(runtime)
        prompt_chars = len(self.COMPACTOR_SYSTEM_PROMPT) + len(self.COMPACT_USER_PREFIX)
        prompt_tokens = int(prompt_chars / runtime.chars_per_token)
        safety = int(runtime.context_window * self.SUMMARY_SAFETY_MARGIN)
        input_tokens = runtime.context_window - output_reserve - prompt_tokens - safety
        budget_tokens = max(0, int(input_tokens * self.SUMMARY_BUDGET_FRACTION))
        budget_chars = max(
            self.MIN_SUMMARY_BUDGET_CHARS,
            int(budget_tokens * runtime.chars_per_token),
        )
        return min(budget_chars, max(0, int(input_tokens * runtime.chars_per_token)))

    @staticmethod
    def truncate_block(block: str, budget: int) -> str:
        """Fit one oversized block head+tail around an honest size marker."""

        return truncate_text(
            block,
            budget,
            mode="head_tail",
            head_fraction=2 / 3,
            marker_factory=_compaction_marker,
        ).text

    def pack_blocks(self, blocks: Sequence[str], budget_chars: int) -> list[list[str]]:
        """Greedily pack ordered blocks without drops or oversized batches.

        ``current_len`` exactly tracks the joined size including separators,
        before :meth:`request_body` indents the blocks.
        A block over half the budget is the sole lossy case and is truncated
        explicitly.  So every batch but the last holds two blocks or more, and
        each merge has fewer summaries than the one before: summaries that fill
        a request each would be merged one by one, until the recursion gives up.
        """

        budget = max(1, budget_chars)
        separator_len = len("\n\n")
        most = max(1, (budget - separator_len) // 2)
        batches: list[list[str]] = []
        current: list[str] = []
        current_len = 0
        for block in blocks:
            if len(block) > most:
                block = self.truncate_block(block, most)
            added = len(block) + (separator_len if current else 0)
            if current and current_len + added > budget:
                batches.append(current)
                current = [block]
                current_len = len(block)
            else:
                current.append(block)
                current_len += added
        if current:
            batches.append(current)
        return batches

    def summarize_once(
        self,
        system_prompt: str,
        body: str,
        runtime: SummaryRuntime,
    ) -> SummaryResult:
        """Sample once through the common completion recovery operation.

        Cancellation retains the lifecycle owner's vocabulary. Genuine context
        overflow escapes for subdivision by ``summarize_batch``. A model that
        produced no summary even after shared empty-completion recovery yields
        an empty result: the lifecycle owner reports that as ``empty_summary``
        and keeps its history, never as a compaction error.
        """
        runtime.check_cancelled()
        try:
            result = runtime.complete(
                system_prompt,
                self.COMPACT_USER_PREFIX + body,
                self.summary_output_tokens(runtime),
            )
        except EmptyCompletionError as error:
            runtime.check_cancelled()
            result = error.result
        except Exception:
            runtime.check_cancelled()
            raise
        summary = (result.content or "").strip()
        if result.finish_reason == "length":
            runtime.on_progress({"phase": "progress", "warning": "summary_truncated"})
        return SummaryResult(
            text=summary,
            producer=result.producer,
            provenance=getattr(result, "provenance", TurnProvenance()),
        )

    def summarize_blocks(
        self,
        blocks: Sequence[str],
        runtime: SummaryRuntime,
        *,
        depth: int = 0,
    ) -> SummaryResult:
        """Summarize ordered blocks through packed leaves and recursive merges.

        The recursion ceiling is checked before the single-batch base case so
        it also bounds overflow-driven split/merge recursion. A block-count
        progress guard would be incorrect: binary subdivision can legitimately
        leave one summary per input block before the next merge shrinks them.
        """

        system_prompt = (
            self.COMPACTOR_SYSTEM_PROMPT if depth == 0 else self.COMPACTOR_MERGE_SYSTEM_PROMPT
        )
        if depth >= self.MAX_SUMMARY_DEPTH:
            raise CompactionIrreducibleError
        batches = self.pack_blocks(blocks, self.summary_input_budget_chars(runtime))
        if len(batches) == 1:
            return self.summarize_batch(system_prompt, batches[0], depth, runtime)
        total = len(batches)
        summaries: list[str] = []
        for part, batch in enumerate(batches, start=1):
            runtime.on_progress(
                {
                    "phase": "progress",
                    "part": part,
                    "total": total,
                    "depth": depth,
                }
            )
            partial = self.summarize_batch(system_prompt, batch, depth, runtime)
            if not partial.text:
                # Merged without it, the summary would miss what this request read.  The
                # lifecycle owner keeps its history instead.
                return partial
            summaries.append(partial.text)
        return self.summarize_blocks(summaries, runtime, depth=depth + 1)

    @staticmethod
    def request_body(batch: Sequence[str], depth: int) -> str:
        """The text that one request summarizes.

        Partial summaries go in as they are.  Of a message's block every line but the first is
        indented, so that a line at the margin starts a block.  Nothing changes a block after
        that: cleaning or cutting it could put its text at the margin.  The packing doesn't
        count these spaces: about a tenth of a block of code, a third of indented JSON.  A request
        that they push over the window is split like any other.
        """
        if depth == 0:
            batch = ["\n    ".join(block.splitlines()) for block in batch]
        return "\n\n".join(batch)

    def summarize_batch(
        self,
        system_prompt: str,
        batch: Sequence[str],
        depth: int,
        runtime: SummaryRuntime,
    ) -> SummaryResult:
        """Summarize one batch, recursively recovering from real overflows.

        A multi-block overflow splits in half, summarizes both halves, and
        merges them. A lone block progressively halves its head+tail input down
        to the configured floor; if even that does not fit, the operation is
        irreducible rather than silently dropping the block or fabricating a
        summary.
        """

        runtime.check_cancelled()
        try:
            return self.summarize_once(system_prompt, self.request_body(batch, depth), runtime)
        except Exception as error:
            if not is_context_overflow(error):
                raise
            if len(batch) > 1:
                midpoint = len(batch) // 2
                left = self.summarize_batch(system_prompt, batch[:midpoint], depth, runtime)
                if not left.text:
                    return left
                right = self.summarize_batch(system_prompt, batch[midpoint:], depth, runtime)
                if not right.text:
                    return right
                return self.summarize_blocks(
                    [left.text, right.text],
                    runtime,
                    depth=depth + 1,
                )
            budget = max(self.MIN_SUMMARY_BUDGET_CHARS, len(batch[0]) // 2)
            while True:
                try:
                    return self.summarize_once(
                        system_prompt,
                        self.request_body([self.truncate_block(batch[0], budget)], depth),
                        runtime,
                    )
                except Exception as retry_error:
                    if not is_context_overflow(retry_error):
                        raise
                    if budget <= self.MIN_SUMMARY_BUDGET_CHARS:
                        raise CompactionIrreducibleError from retry_error
                    budget = max(self.MIN_SUMMARY_BUDGET_CHARS, budget // 2)
