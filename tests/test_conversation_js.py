"""Guards for the shared conversational-pane module
(``turnstone/shared_static/conversation.js``).

Born in step 5e.1: the deduplicated substrate BOTH the interactive pane
(shared_static/interactive.js) and the coordinator pane
(console/static/coordinator/coordinator.js) import.  These pin the exports plus
the load-bearing invariants (operator-context marker, null-safe ANSI strip, no
innerHTML) so a regression in the shared module fails loudly here rather than
silently in one pane.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests._js_harness_helpers import BROWSER_FOCUS, FAKE_DOM, node_skip
from turnstone.core.watch import build_watch_reminder

_CONVERSATION_JS = (
    Path(__file__).resolve().parent.parent / "turnstone/shared_static/conversation.js"
)


def _body() -> str:
    return _CONVERSATION_JS.read_text(encoding="utf-8")


def test_exports_the_shared_helpers() -> None:
    """The three helpers both panes import must be exported — drop one and the
    importing pane module fails to load entirely."""
    body = _body()
    for name in (
        "stripAnsi",
        "buildWatchResultCard",
        "buildSystemNudgeMarker",
        "buildConvBatchDisclosure",
        "clearConvVerdictPending",
        "convBatchSummaryText",
        "isConvBatchCompactEligible",
        "isConvVerdictCompactBlocker",
        "markConvRowResultSettled",
        "createReasoningActivity",
        "setConvBatchExpanded",
        "setToolOutputReviewState",
    ):
        assert f"export function {name}" in body, f"{name} must be exported"


def test_strip_ansi_is_null_safe() -> None:
    """Unified on the coordinator's null-safe variant: a non-string argument
    coerces to "" rather than throwing (interactive's old copy did not guard,
    so this is a strict-superset behaviour for its call sites)."""
    body = _body()
    assert 'String(s == null ? "" : s).replace(' in body, (
        "stripAnsi must coerce its argument before .replace"
    )


def test_watch_card_carries_operator_context_marker() -> None:
    """The watch-result card keeps the shared ``operator-context`` marker (the
    retry-walk in both panes skips rows carrying it) and stays textContent-only."""
    body = _body()
    assert '"msg watch-result operator-context"' in body
    assert 'setAttribute("data-ts-role", "watch")' in body
    for part in (
        "msg-watch-header",
        "msg-watch-cmd",
        "msg-watch-body",
        "msg-watch-footer",
    ):
        assert part in body, f"watch card missing {part}"


@node_skip
@pytest.mark.parametrize("output", ["external <script>command output</script>", ""])
def test_watch_card_renders_output_from_metadata_without_inline_output(output: str) -> None:
    reminder = build_watch_reminder(
        watch_id="a" * 32,
        name="checks",
        command="echo poll",
        output=output,
        poll_count=2,
        max_polls=100,
        elapsed_secs=20,
        stop_on=None,
        is_final=True,
        reason="output changed",
    )
    script = (
        FAKE_DOM
        + f"""
const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});
const reminder = {json.dumps(reminder)};
const card = conv.buildWatchResultCard(reminder, reminder.text);
const body = card.querySelector(".msg-watch-body");
if (body.textContent !== reminder.output) throw new Error("card lost output metadata");
if (body.children.length) throw new Error("command output was parsed as markup");
if (!card.querySelector(".msg-watch-footer").textContent.includes("poll 2/100"))
  throw new Error("card lost poll count");
"""
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_nudge_marker_shape() -> None:
    body = _body()
    assert '"msg user system-nudge"' in body
    assert 'setAttribute("data-source", "system_nudge")' in body


def test_no_inner_html() -> None:
    """House style: programmatic DOM only — no innerHTML *usage* in the shared
    module (the header comment names it; guard the access pattern)."""
    assert ".innerHTML" not in _body()


def test_agent_card_exposes_hidden_context_badge() -> None:
    body = _body()
    assert "export function formatAgentContextTokens(value)" in body
    assert "export function agentContextIsWarning(promptTokens, contextWindow)" in body
    assert 'context.className = "conv-agent-context";' in body
    assert "context.hidden = true;" in body
    assert 'context.setAttribute("aria-hidden", "true");' in body
    assert 'issue.className = "conv-agent-step-issue";' in body
    assert "issue.hidden = true;" in body
    assert "return { wrap, body, label, context, issue, toggle, open };" in body


@node_skip
def test_agent_card_folds_from_its_end() -> None:
    """An open task-agent card repeats its collapse after the last step, so a
    long step list closes without scrolling back up to the header.  Folding
    keeps the card's bottom edge where it was on screen, so what follows the
    card doesn't move.  The control is for the pointer only: nothing can focus
    it, it is out of the accessibility tree, and a press leaves focus where it
    was."""
    script = (
        FAKE_DOM
        + BROWSER_FOCUS
        + f"""
const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});
const assert = (condition, message) => {{ if (!condition) throw new Error(message); }};
const scroller = new FakeElement("div");
html.appendChild(scroller);
globalThis.getComputedStyle = (el) => ({{ overflowY: el === scroller ? "auto" : "visible" }});
const card = conv.buildAgentCardBody();
scroller.appendChild(card.wrap);
const foot = card.wrap.children.at(-1);
assert(foot.className === "conv-agent-foot", "the card ends with its fold control");
assert(foot.tagName === "DIV" && !foot.hasAttribute("tabindex"),
  "not a button and no tabindex, so nothing can focus it");
assert(foot.getAttribute("aria-hidden") === "true", "out of the accessibility tree");
let pressKeptFocus = false;
foot._listeners.get("mousedown").forEach((row) =>
  row.fn({{ target: foot, preventDefault: () => {{ pressKeptFocus = true; }} }}));
assert(pressKeptFocus, "a press takes no focus");
const words = foot.children.at(-1);
assert(words.textContent === "hide steps", "it says what it hides: " + words.textContent);

card.toggle.click();
assert(card.wrap.dataset.collapsed === "false", "the header opens the card");
assert(card.toggle.getAttribute("aria-expanded") === "true", "and says so");
// Open, the card ends 700px down the screen; folding takes 3,972px of steps
// out of it, and its top doesn't move.
scroller.scrollTop = 5000;
card.wrap.getBoundingClientRect = () => ({{
  top: -3300,
  bottom: card.wrap.dataset.collapsed === "true" ? -3272 : 700,
}});
const composer = new FakeElement("textarea");
html.appendChild(composer);
composer.focus();
foot.click();
assert(card.wrap.dataset.collapsed === "true", "the control at the end folds the card");
assert(card.toggle.getAttribute("aria-expanded") === "false", "the header says it is shut");
assert(scroller.scrollTop === 1028, "the card's bottom stays put: " + scroller.scrollTop);
assert(document.activeElement === composer, "focus stays where it was");
card.toggle.click();
assert(card.wrap.dataset.collapsed === "false", "the header still opens the card");
card.toggle.click();
assert(card.wrap.dataset.collapsed === "true", "and shuts it");

// The fold parks the header under the pointer, where the second click of a
// double-click on "hide steps" lands: that click must not reopen the card.
const clickWith = (el, detail) =>
  el._listeners.get("click").forEach((row) => row.fn({{ target: el, detail }}));
clickWith(card.toggle, 1);
foot.click();
clickWith(card.toggle, 2);
assert(card.wrap.dataset.collapsed === "true", "a double-click on hide steps folds once");
clickWith(card.toggle, 3);
assert(card.wrap.dataset.collapsed === "true", "and so does a triple-click");
clickWith(card.toggle, 1);
assert(card.wrap.dataset.collapsed === "false", "a click after it reopens the card");
clickWith(card.toggle, 2);
assert(card.wrap.dataset.collapsed === "true",
  "a double-click's second click on the header alone toggles");
for (const detail of [1, 0]) {{
  clickWith(card.toggle, 1);
  foot.click();
  clickWith(card.toggle, detail);
  assert(card.wrap.dataset.collapsed === "false",
    "a single click or a key on the header reopens a card folded from its end: " + detail);
}}
"""
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@node_skip
def test_reasoning_activity_clock_handoff_and_cleanup() -> None:
    script = (
        FAKE_DOM
        + f"""
const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});
const assert = (condition, message) => {{ if (!condition) throw new Error(message); }};
let now = 0;
let nextTimer = 0;
const timers = new Map();
Object.defineProperty(globalThis, "performance", {{ value: {{ now: () => now }} }});
globalThis.setInterval = (callback, delay) => {{
  assert(delay === 1000, "clock polls more than once per second");
  timers.set(++nextTimer, callback);
  return nextTimer;
}};
globalThis.clearInterval = (id) => timers.delete(id);
const advance = (ms) => {{ now += ms; [...timers.values()].forEach((tick) => tick()); }};
const container = new FakeElement("div");
html.appendChild(container);
const activity = conv.createReasoningActivity();
activity.start(container);
const status = container.querySelector(".reasoning-activity-status");
const label = status.querySelector(".reasoning-activity-label");
const elapsed = status.querySelector(".reasoning-activity-elapsed");
assert(label.textContent === "Reasoning", "waiting label differs from reasoning");
assert(label.getAttribute("role") === "status", "announcement role missing");
assert(label.getAttribute("aria-live") === "polite", "announcement is not polite");
assert(label.getAttribute("aria-atomic") === "true", "announcement is not atomic");
assert(label.getAttribute("aria-label") === "Model reasoning in progress", "announcement missing");
assert(status.getAttribute("aria-live") === null, "clock is inside a live region");
assert(elapsed.getAttribute("role") === "timer", "clock is not accessible as a timer");
assert(elapsed.getAttribute("aria-live") === "off", "clock ticks would be announced");
assert(elapsed.textContent === "0s", "initial time is not zero");
advance(2500);
activity.start(container);
assert(elapsed.textContent === "2s", "duplicate start reset the clock");
assert(timers.size === 1, "duplicate start allocated another timer");

// thinking_stop arrives before the first reasoning token. It removes the
// waiting affordance but must preserve the same clock for the handoff.
activity.hideWaiting();
assert(status.parentNode === null && timers.size === 0, "waiting timer survived stop");
advance(1500);
const reasoning = new FakeElement("div");
reasoning.setAttribute("role", "article");
reasoning.setAttribute("aria-label", "reasoning");
const trace = new FakeElement("div");
trace.className = "msg-body";
trace.setAttribute("aria-hidden", "false");
reasoning.appendChild(trace);
container.appendChild(reasoning);
activity.attach(reasoning);
assert(reasoning.querySelector(".reasoning-activity-status") === status, "handoff replaced status");
assert(elapsed.textContent === "4s", "handoff lost pre-token time");
assert(reasoning.dataset.reasoningActive === "true", "active marker missing");
assert(reasoning.getAttribute("role") === "article", "row role changed");
assert(reasoning.getAttribute("aria-label") === "reasoning", "row label changed");
assert(trace.getAttribute("aria-hidden") === "true", "streamed trace is exposed to AT");
assert(reasoning.children[0] === status, "indicator is below the streamed trace");
trace.textContent = "first token";
activity.attach(reasoning);
activity.hideWaiting();
assert(timers.size === 1 && status.parentNode === reasoning, "token stopped live reasoning");
document.documentElement.setAttribute("data-transcript-presentation", "compact");
advance(2000);
document.documentElement.removeAttribute("data-transcript-presentation");
assert(elapsed.textContent === "6s", "mode switch or token reset elapsed time");
assert(label.textContent === "Reasoning", "clock mutated the live announcement");

// Every pane owns its clock. Finishing one must not cancel its neighbor.
const other = conv.createReasoningActivity();
other.start(container);
const secondStatus = container.querySelectorAll(".reasoning-activity-status")[1];
assert(timers.size === 2, "second pane did not get an independent clock");
activity.finish();
activity.finish();
assert(timers.size === 1, "finish affected the other pane");
assert(!Object.hasOwn(reasoning.dataset, "reasoningActive"), "active marker survived finish");
assert(trace.getAttribute("aria-hidden") === "false", "trace visibility was not restored");
assert(!reasoning.querySelector(".reasoning-activity-status"), "finished clock survived");
advance(62000);
assert(secondStatus.querySelector(".reasoning-activity-elapsed").textContent === "62s", "long duration wrong");
other.finish();
assert(timers.size === 0, "finish leaked a timer");

// A snapshot with no observed start begins at zero. Replacing/removing its
// row must release the old trace and never retain a detached ticking pane.
const snapshot = new FakeElement("div");
snapshot.textContent = "snapshot reasoning";
container.appendChild(snapshot);
activity.attach(snapshot);
assert(snapshot.querySelector(".reasoning-activity-elapsed").textContent === "0s", "snapshot invented prior time");
assert(snapshot.querySelector(".msg-body").textContent === "snapshot reasoning", "legacy text lost");
advance(1000);
activity.attach(reasoning);
assert(snapshot.querySelector(".msg-body").getAttribute("aria-hidden") === null, "old row stayed hidden");
assert(reasoning.querySelector(".reasoning-activity-elapsed").textContent === "1s", "row replacement reset clock");
container.remove();
advance(1000);
assert(timers.size === 0, "detached pane leaked a clock");
assert(trace.getAttribute("aria-hidden") === "false", "detached trace was not restored");
"""
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


@node_skip
def test_compact_batch_settlement_disclosure_and_fail_open_behavior() -> None:
    script = (
        FAKE_DOM
        + f"""
const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});
const assert = (condition, message) => {{ if (!condition) throw new Error(message); }};

for (const [verdict, expected] of [
  [{{ risk_level: "low", recommendation: "approve" }}, false],
  [{{ risk_level: "medium", recommendation: "approve" }}, false],
  [{{ risk_level: "high", recommendation: "approve" }}, true],
  [{{ risk_level: "critical", recommendation: "approve" }}, true],
  [{{ risk_level: "low", recommendation: "deny" }}, true],
  [{{ risk_level: "low", recommendation: "review" }}, true],
  [{{ risk_level: "low", recommendation: "future-value" }}, true],
  [{{ risk_level: "low" }}, true],
]) {{
  assert(
    conv.isConvVerdictCompactBlocker(verdict) === expected,
    "verdict blocker classification drifted",
  );
}}

function batchWithRows(count, state = "conv-batch--approved") {{
  const batch = conv.buildConvBatchShell({{
    parallel: count > 1,
    kickerText: "Tool",
    summaryText: count > 1 ? "bash + " + (count - 1) + " more" : "bash",
  }});
  batch.classList.add(state);
  const rows = [];
  for (let i = 0; i < count; i += 1) {{
    const row = new FakeElement("div");
    row.className = "conv-row";
    batch.appendChild(row);
    rows.push(row);
  }}
  html.appendChild(batch);
  return {{ batch, rows, disclosure: batch.querySelector(".conv-batch-disclosure") }};
}}

let item = batchWithRows(2);
let first = conv.markConvRowResultSettled(item.rows[0]);
assert(!first.becameSettled, "partial batch settled early");
assert(!Object.hasOwn(item.batch.dataset, "resultsSettled"), "partial marker leaked");
let final = conv.markConvRowResultSettled(item.rows[1]);
assert(final.becameSettled && final.autoFolded, "routine batch did not auto-fold");
assert(item.batch.dataset.compactFolded === "true", "explicit fold marker missing");
assert(item.disclosure.getAttribute("aria-expanded") === "false", "fold ARIA drifted");
assert(item.disclosure.textContent === "Completed · Show details", "fold label drifted");
const duplicate = conv.markConvRowResultSettled(item.rows[1]);
assert(!duplicate.becameSettled && !duplicate.autoFolded, "duplicate result transitioned");
item.disclosure.click();
assert(!Object.hasOwn(item.batch.dataset, "compactFolded"), "manual expand failed");
assert(item.disclosure.getAttribute("aria-expanded") === "true", "expand ARIA drifted");
item.disclosure.click();
assert(item.batch.dataset.compactFolded === "true", "manual re-fold failed");

const addedA = new FakeElement("div");
addedA.className = "conv-row";
const addedB = new FakeElement("div");
addedB.className = "conv-row";
item.batch.append(addedA, addedB);
conv.markConvRowResultSettled(addedA);
assert(!Object.hasOwn(item.batch.dataset, "resultsSettled"), "unresolved upgrade stayed settled");
assert(!Object.hasOwn(item.batch.dataset, "compactFolded"), "unresolved upgrade stayed folded");

const emptyBatch = conv.buildConvBatchShell({{ kickerText: "Tool" }});
emptyBatch.classList.add("conv-batch--approved");
emptyBatch.dataset.resultsSettled = "true";
assert(!conv.isConvBatchCompactEligible(emptyBatch), "zero-row batch became eligible");

item = batchWithRows(1);
const agent = new FakeElement("div");
agent.className = "conv-agent";
const nestedRow = new FakeElement("div");
nestedRow.className = "conv-row";
agent.appendChild(nestedRow);
item.rows[0].appendChild(agent);
const nested = conv.markConvRowResultSettled(nestedRow);
assert(!nested.becameSettled, "nested row settled the parent batch");
assert(!Object.hasOwn(nestedRow.dataset, "resultSettled"), "nested row was stamped");
final = conv.markConvRowResultSettled(item.rows[0]);
assert(final.becameSettled, "nested row blocked direct-row settlement");
assert(final.autoFolded, "routine nested agent did not fold");

const stampedTaskRow = conv.buildConvRow({{ func_name: "task_agent" }});
assert(stampedTaskRow.dataset.toolName === "task_agent", "task agent identity was not stamped");
for (const recallRetained of [false, true]) {{
  item = batchWithRows(1);
  item.rows[0].dataset.toolName = "task_agent";
  if (recallRetained) {{
    const recalledAgent = new FakeElement("div");
    recalledAgent.className = "conv-agent";
    recalledAgent.dataset.state = "done";
    item.rows[0].appendChild(recalledAgent);
  }}
  final = conv.markConvRowResultSettled(item.rows[0]);
  const scenario = recallRetained ? "retained" : "unknown";
  assert(final.becameSettled && !final.autoFolded, scenario + " task agent folded");
  assert(!conv.isConvBatchCompactEligible(item.batch), scenario + " task agent was eligible");
}}

item = batchWithRows(1);
const exceptionalAgent = new FakeElement("div");
exceptionalAgent.className = "conv-agent";
exceptionalAgent.dataset.state = "done";
exceptionalAgent.dataset.agentStepExceptional = "true";
item.rows[0].appendChild(exceptionalAgent);
final = conv.markConvRowResultSettled(item.rows[0]);
assert(final.becameSettled && !final.autoFolded, "exceptional child agent folded");
assert(!conv.isConvBatchCompactEligible(item.batch), "exceptional child agent was eligible");

for (const effect of ["none", "unknown", "partial", "rolled_back", "future-value"]) {{
  item = batchWithRows(1);
  item.rows[0].dataset.effectStatus = effect;
  final = conv.markConvRowResultSettled(item.rows[0]);
  assert(final.becameSettled && !final.autoFolded, effect + " effect folded");
  assert(!conv.isConvBatchCompactEligible(item.batch), effect + " effect eligible");
}}
for (const effect of [null, "committed"]) {{
  item = batchWithRows(1);
  if (effect) item.rows[0].dataset.effectStatus = effect;
  final = conv.markConvRowResultSettled(item.rows[0]);
  assert(final.autoFolded, String(effect) + " routine effect did not fold");
}}

item = batchWithRows(1);
item.rows[0].dataset.effectStatus = "committed";
assert(
  conv.setToolOutputReviewState(
    item.rows[0],
    "Tool result was observed before cancellation. Effect status: committed. " +
      "Output review did not complete, so result content was omitted.",
  ),
  "unreviewed cancellation receipt was not classified",
);
final = conv.markConvRowResultSettled(item.rows[0]);
assert(final.becameSettled && !final.autoFolded, "unreviewed receipt folded");
assert(!conv.isConvBatchCompactEligible(item.batch), "unreviewed receipt was eligible");
assert(
  !conv.setToolOutputReviewState(item.rows[0], "ordinary accepted output"),
  "ordinary output was classified as unreviewed",
);
assert(
  !Object.hasOwn(item.rows[0].dataset, "outputReviewIncomplete"),
  "replacement output retained stale review state",
);

for (const state of [
  "conv-batch--pending",
  "conv-batch--running",
  "conv-batch--denied",
  "conv-batch--error",
]) {{
  item = batchWithRows(1);
  item.batch.classList.add(state);
  final = conv.markConvRowResultSettled(item.rows[0]);
  assert(!final.autoFolded, state + " batch folded");
}}

for (const blocker of [
  {{ className: "conv-actions" }},
  {{ className: "conv-warning" }},
  {{ className: "conv-row error" }},
  {{ className: "conv-row-result--error" }},
  {{ className: "conv-row-status--error" }},
  {{ className: "conv-status--error" }},
  {{ className: "conv-batch--pending" }},
  {{ className: "conv-batch--running" }},
  {{ className: "conv-agent", state: "running" }},
  {{ className: "conv-agent", agentExceptional: true }},
  {{ className: "compaction-running" }},
  {{ className: "conv-agent-compaction-notice" }},
  {{ className: "conv-verdict--high" }},
  {{ className: "conv-verdict--critical" }},
  {{ className: "conv-verdict-rec--deny" }},
  {{ className: "conv-verdict-rec--review" }},
  {{ ariaBusy: true }},
]) {{
  item = batchWithRows(1);
  const node = new FakeElement("div");
  node.className = blocker.className || "";
  if (blocker.state) node.dataset.state = blocker.state;
  if (blocker.agentExceptional) node.dataset.agentStepExceptional = "true";
  if (blocker.ariaBusy) node.setAttribute("aria-busy", "true");
  item.rows[0].appendChild(node);
  final = conv.markConvRowResultSettled(item.rows[0]);
  assert(!final.autoFolded, (blocker.className || "aria-busy") + " folded");
}}

item = batchWithRows(1);
const spinner = new FakeElement("span");
spinner.className = "conv-verdict-spinner";
item.rows[0].appendChild(spinner);
final = conv.markConvRowResultSettled(item.rows[0]);
assert(final.becameSettled && !final.autoFolded, "judging batch folded");
spinner.remove();
assert(conv.isConvBatchCompactEligible(item.batch), "settled batch did not become eligible");
assert(!Object.hasOwn(item.batch.dataset, "compactFolded"), "spinner removal collapsed batch");

item = batchWithRows(1);
const pendingBadge = new FakeElement("div");
pendingBadge.className = "conv-verdict";
const pendingSpinner = new FakeElement("span");
pendingSpinner.className = "conv-verdict-spinner";
pendingBadge.appendChild(pendingSpinner);
item.rows[0].appendChild(pendingBadge);
assert(conv.clearConvVerdictPending(item.rows[0]), "terminal result did not clear judge spinner");
assert(!item.rows[0].querySelector(".conv-verdict"), "empty pending badge survived");
final = conv.markConvRowResultSettled(item.rows[0]);
assert(final.autoFolded, "stale live judge spinner prevented terminal fold");

item = batchWithRows(1);
const siblingBadge = new FakeElement("div");
siblingBadge.className = "conv-verdict conv-verdict--low";
const siblingLabel = new FakeElement("span");
siblingLabel.className = "conv-verdict-risk";
const siblingSpinner = new FakeElement("span");
siblingSpinner.className = "conv-verdict-spinner";
siblingBadge.append(siblingLabel, siblingSpinner);
const provisionalOutput = new FakeElement("pre");
provisionalOutput.className = "tool-output";
item.batch.append(provisionalOutput, siblingBadge);
assert(conv.clearConvVerdictPending(item.rows[0]), "batch-level judge spinner survived");
assert(siblingBadge.parentNode === item.batch, "landed batch verdict was removed");
assert(!siblingBadge.querySelector(".conv-verdict-spinner"), "batch spinner survived");

item = batchWithRows(2);
const laterBadge = new FakeElement("div");
laterBadge.className = "conv-verdict";
const laterSpinner = new FakeElement("span");
laterSpinner.className = "conv-verdict-spinner";
laterBadge.appendChild(laterSpinner);
item.batch.appendChild(laterBadge);
assert(!conv.clearConvVerdictPending(item.rows[0]), "cleanup crossed into the next row");
assert(laterSpinner.parentNode === laterBadge, "later row's judge spinner was removed");

item = batchWithRows(1);
const childAgent = new FakeElement("div");
childAgent.className = "conv-agent";
const childBadge = new FakeElement("div");
childBadge.className = "conv-verdict";
const childSpinner = new FakeElement("span");
childSpinner.className = "conv-verdict-spinner";
childBadge.appendChild(childSpinner);
childAgent.appendChild(childBadge);
item.rows[0].appendChild(childAgent);
assert(!conv.clearConvVerdictPending(item.rows[0]), "parent consumed nested judge spinner");
assert(childSpinner.parentNode === childBadge, "nested judge spinner was removed");

item = batchWithRows(1);
const detail = new FakeElement("button");
item.rows[0].appendChild(detail);
detail.focus();
final = conv.markConvRowResultSettled(item.rows[0]);
assert(!final.autoFolded, "focused detail folded");

item = batchWithRows(1);
const media = new FakeElement("audio");
media.paused = false;
media.pause = () => {{ media.paused = true; }};
item.rows[0].appendChild(media);
document.activeElement = null;
final = conv.markConvRowResultSettled(item.rows[0]);
assert(!final.autoFolded, "playing media auto-folded");
item.disclosure.click();
assert(media.paused, "manual fold did not pause media");
assert(item.batch.dataset.compactFolded === "true", "manual media fold failed");

item.disclosure.focus();
conv.setConvBatchExpanded(item.batch, true, {{ blocker: true }});
const head = item.batch.children[0];
assert(document.activeElement === head, "late blocker stranded disclosure focus");
const actions = new FakeElement("div");
actions.className = "conv-actions";
item.batch.appendChild(actions);
assert(!conv.isConvBatchCompactEligible(item.batch), "late actions remained eligible");
actions.remove();
assert(!Object.hasOwn(item.batch.dataset, "compactFolded"), "blocker removal re-folded");

const orphan = new FakeElement("div");
orphan.className = "conv-row";
const orphanResult = conv.markConvRowResultSettled(orphan);
assert(orphanResult.batch === null && !orphanResult.becameSettled, "orphan did not fail open");
"""
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr


@node_skip
def test_agent_context_token_formatter_is_compact_and_deterministic() -> None:
    script = f"""
import {{
  formatAgentContextTokens,
  agentContextIsWarning,
}} from {json.dumps(_CONVERSATION_JS.as_uri())};
const cases = [
  [999, "999"],
  [1000, "1k"],
  [1280, "1.3k"],
  [41000, "41k"],
  [128000, "128k"],
  [999499, "999k"],
  [999500, "1m"],
  [999999, "1m"],
  [1000000, "1m"],
  [-1, ""],
];
for (const [value, expected] of cases) {{
  const actual = formatAgentContextTokens(value);
  if (actual !== expected) throw new Error(`${{value}}: ${{actual}} !== ${{expected}}`);
}}
if (agentContextIsWarning(79, 100)) throw new Error("79% warned early");
if (!agentContextIsWarning(80, 100)) throw new Error("80% did not warn");
if (!agentContextIsWarning(81, 100)) throw new Error("81% did not warn");
if (agentContextIsWarning(1, 0)) throw new Error("zero window warned");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


@node_skip
def test_task_agent_compaction_reducer_is_nested_transient_and_id_safe() -> None:
    """Task compaction reuses the shared lifecycle without leaking a result."""
    script = f"""
class Element {{
  constructor(tag) {{
    this.tagName = tag;
    this.children = [];
    this.parentNode = null;
    this.className = "";
    this.style = {{}};
    this.textContent = "";
    this.attributes = {{}};
    this.classList = {{
      remove: (...names) => {{
        const drop = new Set(names);
        this.className = this.className
          .split(/\\s+/)
          .filter((name) => name && !drop.has(name))
          .join(" ");
      }},
      contains: (name) => this.className.split(/\\s+/).includes(name),
    }};
  }}
  setAttribute(name, value) {{ this.attributes[name] = String(value); }}
  appendChild(child) {{
    if (child.parentNode) child.remove();
    this.children.push(child);
    child.parentNode = this;
    return child;
  }}
  querySelector(selector) {{
    const cls = selector.startsWith(".") ? selector.slice(1) : "";
    for (const child of this.children) {{
      if (cls && child.className.split(/\\s+/).includes(cls)) return child;
      const nested = child.querySelector(selector);
      if (nested) return nested;
    }}
    return null;
  }}
  remove() {{
    if (!this.parentNode) return;
    const i = this.parentNode.children.indexOf(this);
    if (i >= 0) this.parentNode.children.splice(i, 1);
    this.parentNode = null;
  }}
}}
globalThis.document = {{ createElement: (tag) => new Element(tag) }};
const {{ applyCompactionEvent }} = await import({json.dumps(_CONVERSATION_JS.as_uri())});

const container = new Element("div");
const nested = new Element("div");
const holder = {{ card: null, cid: null }};
let notices = 0;
let scrolls = 0;
const hooks = {{
  container,
  renderedIds: new Set(),
  renderResult: false,
  append: (node) => nested.appendChild(node),
  onNotice: () => {{ notices += 1; }},
  scroll: () => {{ scrolls += 1; }},
}};
applyCompactionEvent(holder, {{
  phase: "start", target: "task_agent", trigger: "auto", compaction_id: 12,
}}, hooks);
if (!holder.card || holder.cid !== "12") throw new Error("start was not retained");
if (nested.children.length !== 1 || container.children.length !== 0)
  throw new Error("task progress escaped its nested placement");
const header = holder.card.querySelector(".msg-compaction-header");
if (!header || header.textContent !== "compacting task context… · auto")
  throw new Error("task-specific progress copy was not rendered");

applyCompactionEvent(holder, {{
  phase: "progress", target: "task_agent", compaction_id: 12,
  part: 2, total: 4, depth: 0,
}}, hooks);
const fill = holder.card.querySelector(".msg-compaction-bar-fill");
if (fill.style.width !== "25%") throw new Error("progress did not advance");

applyCompactionEvent(holder, {{
  phase: "end", target: "task_agent", compaction_id: 11, ok: true,
  summary: "must stay private",
}}, hooks);
if (!holder.card || nested.children.length !== 1)
  throw new Error("stale end retired the live task compaction");
if (container.children.length !== 0) throw new Error("task summary leaked to transcript");

applyCompactionEvent(holder, {{
  phase: "end", target: "task_agent", compaction_id: 12, ok: true,
  summary: "must stay private",
}}, hooks);
if (holder.card || holder.cid != null || nested.children.length !== 0)
  throw new Error("owning end did not retire progress");
if (container.children.length !== 0 || notices !== 0)
  throw new Error("task end rendered a durable result or notice");
if (scrolls !== 2) throw new Error("unexpected lifecycle scroll count: " + scrolls);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


def test_normalize_risk_level_unknown_to_medium() -> None:
    """Unified canonical fallback (step 5e.1b): an unknown / unrecognized risk
    normalizes to "medium" (the user's decision; the coordinator's old rank used
    "high").  The crit/med abbreviations alias to critical/medium so a 'crit'
    verdict no longer renders as medium (the latent interactive bug)."""
    body = _body()
    assert 'return RISK_LEVELS.indexOf(s) >= 0 ? s : "medium";' in body
    assert 'crit: "critical"' in body and 'med: "medium"' in body


def test_risk_rank_and_max_severity_exported() -> None:
    """riskRank + maxSeverityItem (lifted from the coordinator's _riskRank /
    _maxSeverityItem) are exported and build on the canonical normalize, so the
    rank and the display can't disagree on the fallback.  An item with no verdict
    ranks below low so it never wins the max-severity pick."""
    body = _body()
    assert "export function riskRank(" in body
    assert "export function maxSeverityItem(" in body
    assert "? riskRank(v.risk_level) : -1;" in body


# --- step 5e.2b: the shared approval-card builders ---------------------------


def test_card_builders_exported() -> None:
    """The leaf DOM builders both panes' orchestration calls (5e.2c).  Drop one
    and the calling pane fails to construct its half of the converged card."""
    body = _body()
    for name in (
        "buildConvBatchShell",
        "buildConvRow",
        "buildConvCmd",
        "buildConvVerdict",
        "buildConvWarning",
        "buildConvButton",
        "buildConvActions",
        "buildConvStatus",
        "buildConvResult",
    ):
        assert f"export function {name}(" in body, f"{name} must be exported"


def test_builders_emit_conv_vocabulary() -> None:
    """The builders speak ONLY the neutral .conv-* vocabulary (conversation.css)
    — no leaked .coord-tool-* / .ts-approval-* / .verdict-* class strings."""
    body = _body()
    for cls in (
        '"conv-batch"',
        '"conv-row"',
        '"conv-row-call"',
        '"conv-verdict"',
        '"conv-warning conv-warning--"',
        '"conv-actions"',
        '"conv-btn conv-btn--"',
        '"conv-status"',
        '"conv-row-result"',
    ):
        assert cls in body, f"builders missing {cls}"
    for stale in ("coord-tool-", "ts-approval-", "verdict-badge"):
        assert stale not in body, f"builders leaked stale vocab: {stale}"


@node_skip
def test_warning_names_one_of_several_results() -> None:
    """An output-guard card names its result as the model's advisory does
    (``result 2 of 3, web_fetch``): rendered from the advisory's own meta, the
    chip's text holds the label the advisory text gives, as plain text."""
    from turnstone.core.output_guard import OutputAssessment
    from turnstone.core.tool_advisory import output_guard_advisory

    assessment = OutputAssessment(flags=["pii"], risk_level="low")
    text, meta = output_guard_advisory(assessment, index=2, count=3, tool="web_fetch")
    assert "result 2 of 3, web_fetch" in text
    script = (
        FAKE_DOM
        + f"""
document.createTextNode = text => Object.assign(new FakeElement('text'), {{textContent: text}});
const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});
const chip = conv.buildConvWarning({json.dumps(meta)});
const read = el => el.textContent + el.children.map(read).join("");
const shown = read(chip);
if (!shown.includes("result 2 of 3, web_fetch")) throw new Error("label missing: " + shown);
if (!shown.includes("LOW")) throw new Error("risk missing: " + shown);
"""
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    body = _body()
    start = body.index("export function buildConvWarning(")
    builder = body[start : body.index("\nexport function ", start + 1)]
    assert "innerHTML" not in builder


def test_approve_all_label_unified() -> None:
    """Button language (BRIEFING): the persistent action reads 'Approve all'
    (a dashed --ok ghost), NOT the coordinator's old 'Always'.  The trio is
    Approve / Deny / Approve all on the .conv-btn--{role} vocabulary."""
    body = _body()
    assert '"Approve all"' in body  # unified persistent-action label
    assert '"Always"' not in body  # the coordinator's old label is gone
    assert 'buildConvButton("approve", "Approve"' in body
    assert 'buildConvButton("deny", "Deny"' in body
    assert "conv-btn conv-btn--" in body


def test_warning_and_verdict_normalize_risk() -> None:
    """Both risk-bearing builders route risk through normalizeRiskLevel, so the
    per-site `|| "medium"` fallbacks collapse onto the canonical unknown->medium
    fold (5e.1b) and 'crit' aliases to 'critical'."""
    body = _body()
    assert "normalizeRiskLevel(verdict.risk_level)" in body, "verdict must normalize"
    assert "normalizeRiskLevel(a.risk_level)" in body, "warning must normalize"
    assert '"conv-warning conv-warning--" + risk' in body
    assert 'badge.classList.add("conv-verdict--" + risk)' in body


def test_unbounded_render_inputs_are_capped() -> None:
    """Perf-audit P0: the two builders that used to render unbounded input.
    The diff preview caps rendered lines and appends incrementally — the old
    single ``diff.append(...nodes)`` spread threw RangeError past engine
    spread-arity limits, killing the tool card (and the approval gate) for
    the batch.  The raw result body clamps at RAW_CAP so one multi-MB tool
    output can't become a multi-MB pre-wrap text node rebuilt on every
    re-render."""
    body = _body()
    assert "MAX_PREVIEW_LINES" in body
    assert "diff.append(...nodes)" not in body, (
        "preview nodes must append incrementally, not via one spread call"
    )
    assert "more preview lines not shown" in body
    assert "RAW_CAP" in body
    assert "truncated for display" in body
