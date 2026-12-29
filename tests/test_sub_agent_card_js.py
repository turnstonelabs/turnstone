"""The card of a sub-agent in the conversation that started it, on a whole pane under node.

While the sub-agent works, its events arrive on the conversation's stream with its id
(``agent_ws_id``).  Once it is over, the tool result names it and the card loads its steps from the
sub-agent's own history.  The events and rows here have the shapes that ``SubAgentUI`` and
``/history`` give them (tests/test_sub_agent_ui.py, tests/test_sub_agent_link.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._js_harness_helpers import (
    BROWSER_FOCUS,
    FAKE_CLOCK,
    FAKE_DOM,
    FAKE_EVENT_SOURCE,
    FAKE_FETCH,
    FAKE_VISIBILITY,
    FULL_SELECTORS,
    PANE_DOM,
    REMOVE_CHILD,
    VISIBLE_CLICKS,
    node_skip,
    run_node_source,
)

pytestmark = node_skip

_SHARED = Path(__file__).resolve().parents[1] / "turnstone/shared_static"

_DRIVER = r"""
const equal = (actual, expected, message) => {
  const [a, b] = [actual, expected].map(value => JSON.stringify(value));
  if (a !== b) throw Error(message + ': got ' + a + ', want ' + b);
};
const textOf = node => {
  if (!node || node.hidden) return '';
  let text = (node.textContent || '') + (node._html || '');
  for (const child of node.children || []) text += ' ' + textOf(child);
  return text.replace(/\s+/g, ' ').trim();
};
FakeElement.prototype.replaceWith = function(node) { this.after(node); this.remove(); };
FakeElement.prototype.value = '';
const setAttribute = FakeElement.prototype.setAttribute;
FakeElement.prototype.setAttribute = function(name, value) {
  setAttribute.call(this, name, value);
  if (name.startsWith('data-')) {
    this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = String(value);
  }
};
globalThis.CustomEvent = class { constructor(type, init) { Object.assign(this, init, {type}); } };
const {createInteractivePane} = await import(SHARED + '/interactive.js');
// A question takes no answer in its first moment, and nobody here is that quick: every look at
// the clock is a second later.
const now = performance.now;
let looks = 0;
performance.now = () => now() + 1000 * ++looks;

// The shell around the pane.
const opened = [];
const previews = [];
window.TS_SHELL = {
  openPreview: (descriptor, ctx) => previews.push([descriptor, ctx]),
  panes: {
    openPane: (...args) => opened.push(['tab', ...args]),
    openPaneBeside: (...args) => opened.push(['beside', ...args]),
  },
};
const root = document.createElement('div');
html.appendChild(root);
const ctl = createInteractivePane(root, 'conversation', {nodeId: 'lab'});
ctl.connect();
await flush();
let stream;
let lastId = 0;
const load = async messages => {
  await network.reply('/history', {messages, cursor: lastId, handoff_token: 'tok'});
  stream = FakeEventSource.latest();
  stream.open();
};
const send = (...events) => {
  for (const event of events) stream.deliver(event, {id: ++lastId});
};

const SUB = '603d4bda77fa4108bd5d47b390c3662b';
const OTHER = 'b73664d9c0a14be2a7d1f0e95c3322aa';
const HISTORY = `/node/lab/v1/api/workstreams/${SUB}/history`;
const loads = () => network.seen(HISTORY).map(request => request.url);
const PROMPT = 'Read the log\nand say what failed.';

// The conversation's own `task_agent` calls.
const task = (id = 'call_0', prompt = PROMPT) => ({call_id: id, func_name: 'task_agent',
  header: '⚙ task_agent (autonomous agent)', preview: '', needs_approval: false,
  arguments: JSON.stringify({prompt})});
const begin = (...items) => send({type: 'state_change', state: 'running'},
  {type: 'tool_pending', items},
  {type: 'tool_info', items: items.map(item => ({...item, auto_approved: true}))});
const finish = (id = 'call_0', output = 'The disk was full.', extra = {}) => {
  const result = {type: 'tool_result', call_id: id, name: 'task_agent', output, ...extra};
  send(result, {...result, accepted: true, agent_ws_id: SUB});
};

// What a sub-agent repeats on that stream.
const named = (step, id, agent = SUB) => `${agent.slice(0, 8)}:${step}::${id}`;
const call = (step, id, name, line, extra = {}) => ({call_id: named(step, id), func_name: name,
  header: `⚙ ${name}: ${line}`, preview: '', needs_approval: false, parent_call_id: 'call_0',
  ...extra});
const pending = (items, agent = SUB) => ({type: 'tool_pending', items, agent_ws_id: agent});
const result = (step, id, name, output, extra = {}) => ({type: 'tool_result',
  call_id: named(step, id), name, output, agent_ws_id: SUB, parent_call_id: 'call_0', ...extra});
const context = (tokens, agent = SUB, parent = 'call_0') => ({type: 'agent_context',
  parent_call_id: parent, prompt_tokens: tokens, context_window: 100000, agent_ws_id: agent});
const ask = (cycle, items, extra = {}) => ({type: 'approve_request', cycle_id: cycle, items,
  judge_pending: false, agent_ws_id: SUB, ...extra});
const resolved = (cycle, items, approved, feedback = '') => ({type: 'approval_resolved',
  approved, feedback, always: false, cycle_id: cycle, call_ids: items.map(item => item.call_id),
  agent_ws_id: SUB});

const cards = () => root.querySelectorAll('.conv-agent');
const card = () => cards()[0];
const body = (of = card()) => of.querySelector('.conv-agent-body');
const label = (of = card()) => textOf(of.querySelector('.conv-agent-label'));
const openButton = (of = card()) => of.querySelector('.conv-agent-open');
const toggle = (of = card()) => of.querySelector('.conv-agent-toggle');
const show = async (of = card()) => { toggle(of).click(); await flush(); };
// The card's body as a reader sees it: one line per element, in order.
const lines = (of = card()) => body(of).children.map(textOf)
  .map(line => line.replace(' full call ', ' '));
const buttons = scope => scope.querySelectorAll('.conv-btn').map(b => b.dataset.role);
// What a screen reader is told.
const heard = async () => {
  await clock.advance(50);
  return document.body.querySelectorAll('.sr-only').map(textOf).filter(Boolean).join(' ');
};
const posts = () => network.requests.filter(r => r.method === 'POST')
  .map(r => [r.url, JSON.parse(r.init.body)]);
// The node takes the answer.
const taken = cycle => network.reply('/approve', {status: 'ok', cycle_id: cycle});
// A key goes to what has the focus.
const press = (target, key, extra = {}) => {
  target.focus();
  assert(document.activeElement === target, 'a key can be pressed here: ' + target.className);
  let taken = false;
  target.dispatchEvent({type: 'keydown', key, repeat: false, isComposing: false, keyCode: 0,
    target, bubbles: true, preventDefault() { taken = true; }, ...extra});
  return taken;
};
"""


def _run(scenario: str) -> None:
    source = (
        FAKE_DOM
        + PANE_DOM
        + FULL_SELECTORS
        + REMOVE_CHILD
        + BROWSER_FOCUS
        + VISIBLE_CLICKS
        + FAKE_CLOCK
        + FAKE_VISIBILITY
        + FAKE_FETCH
        + FAKE_EVENT_SOURCE
        + f"const SHARED = {json.dumps(_SHARED.as_uri())};\n"
        + _DRIVER
        + scenario
        + r"""
await flush();
equal(ctl.pane.sync.inspect().health.renderThrows, 0, 'no event threw');
equal(reportedErrors.map(({where, err}) => where + ': ' + err), [], 'no callback threw');
"""
    )
    proc = run_node_source(source, timeout=60)
    assert proc.returncode == 0, f"sub-agent card harness failed:\n{proc.stderr}\n{proc.stdout}"


# -- while it works -------------------------------------------------------------------------


def test_a_running_sub_agent_has_one_card_with_its_steps_in_order() -> None:
    _run(
        r"""
await load([]);
begin(task());
send(context(1200),
  pending([call(1, 'call_0', 'bash', 'echo one'), call(1, 'call_1', 'bash', 'echo two')]),
  result(1, 'call_1', 'bash', 'two'),
  result(1, 'call_0', 'bash', 'one'),
  context(2400),
  pending([call(2, 'call_0', 'read_file', '/tmp/x')]));
equal(cards().length, 1, 'one card for the call');
equal(lines(), ['bash $ echo one', 'one', 'bash $ echo two', 'two', 'read_file /tmp/x'],
  'the steps in their order, each with its result');
equal(label(), '3 steps', 'the count');
equal(card().dataset.state, 'running', 'its state');
equal(textOf(card().querySelector('.conv-agent-context')), '2.4k / 100k', 'its context');
finish();
equal(cards().length, 1, 'still one card');
equal(card().dataset.state, 'done', 'done');
equal(label(), '3 steps', 'the steps stay');
await show();
equal(loads(), [], 'steps that are here are not loaded again');
"""
    )


def test_calls_in_one_batch_have_a_card_each() -> None:
    """Two sub-agents at once: each step lands in the card of its own call."""
    _run(
        r"""
await load([]);
begin(task('call_0', 'First'), task('call_1', 'Second'));
const second = {parent_call_id: 'call_1', call_id: named(1, 'call_0', OTHER)};
send(context(1000), context(1000, OTHER, 'call_1'),
  pending([call(1, 'call_0', 'bash', 'echo one', second)], OTHER),
  pending([call(1, 'call_0', 'bash', 'echo two')]));
equal(cards().map(of => lines(of)), [['bash $ echo two'], ['bash $ echo one']], 'its own card');
openButton(cards()[1]).click();
equal(opened, [['beside', 'interactive', OTHER,
  {nodeId: 'lab', name: '2/2 Second', subAgent: true, conversationId: 'conversation'}]],
  'and its own tab, whose name starts with its place: the prompts may well start alike');
"""
    )


def test_the_card_opens_the_tab_of_its_sub_agent() -> None:
    """The tab takes its name from the call: the start of what the sub-agent was asked."""
    _run(
        r"""
await load([]);
begin(task());
equal(cards().length, 0, 'no card before it says something');
send(context(1000));
const button = openButton();
equal(button.tagName, 'BUTTON', 'a real button');
equal(button.hidden, false, 'shown as soon as the id is known');
assert(button.getAttribute('aria-label').includes('Read the log and say what failed.'),
  'the name of the button says which one: ' + button.getAttribute('aria-label'));
button.click();
equal(opened, [['beside', 'interactive', SUB,
  {nodeId: 'lab', name: 'Read the log and say what failed.', subAgent: true,
    conversationId: 'conversation'}]], 'its tab');
equal(card().dataset.collapsed, 'true', 'and the card stays as it was');
"""
    )


@pytest.mark.parametrize(
    ("arguments", "name"),
    [
        ('{"prompt": "' + "word " * 20 + '"}', ("word " * 12).strip()),
        ('{"prompt": "use password=hunter2-hunter2 there"}', None),
        ('{"prompt": 3}', "Sub-agent"),
        ("not json", "Sub-agent"),
        ("", "Sub-agent"),
    ],
    ids=["long", "secret", "no-text", "broken", "none"],
)
def test_the_name_of_the_tab(arguments: str, name: str | None) -> None:
    _run(
        f"const text = {json.dumps(arguments)}; const want = {json.dumps(name)};\n"
        + r"""
await load([]);
begin({...task(), arguments: text});
send(context(1000));
openButton().click();
const got = opened[0][3].name;
if (want === null) assert(!got.includes('hunter2'), 'no secret in a tab title: ' + got);
else equal(got, want, 'the name');
"""
    )


def test_a_batch_that_asks_has_one_pair_of_buttons() -> None:
    """One answer covers the whole batch, so it is asked for once, after its last call."""
    _run(
        r"""
await load([]);
begin(task());
const verdict = {risk_level: 'low', recommendation: 'approve', confidence: 0.9};
const batch = [
  call(1, 'call_0', 'bash', 'echo one', {needs_approval: true,
    heuristic_verdict: {...verdict, call_id: named(1, 'call_0')}}),
  call(1, 'call_1', 'bash', 'echo two', {needs_approval: true}),
  call(1, 'call_2', 'read_file', '/tmp/x'),
];
send(context(1000), pending(batch), ask('cycle-1', batch));
equal(card().dataset.collapsed, 'false', 'the card opens for a question');
equal(body().querySelectorAll('.conv-actions').length, 1, 'one row of buttons');
const actions = body().lastElementChild;
assert(actions.classList.contains('conv-actions'), 'after the last call of the batch');
equal(buttons(actions), ['deny', 'always', 'approve'], 'Deny, Approve all, Approve');
equal(textOf(actions.children[0]), 'Approve: these 2 calls. '
  + 'Approve all: every later bash in this conversation too.', 'what each of them covers');
equal(actions.querySelector('.conv-btn--always').title, 'Approve all: every later bash',
  'each name once');
equal([actions.getAttribute('role'), actions.getAttribute('aria-label')],
  ['group', 'Approval needed: bash'], 'and for a screen reader');
const marked = () => lines().filter(line => line.includes('needs approval'));
equal(marked(), ['bash needs approval $ echo one LOW approve 90%',
  'bash needs approval $ echo two'], 'the calls that it is about say so');
equal(body().querySelectorAll('.conv-verdict').length, 1, 'the verdict stands with its call');

actions.querySelector('.conv-btn--approve').click();
await flush();
equal(posts(), [['/node/lab/v1/api/workstreams/conversation/approve',
  {approved: true, feedback: null, always: false, cycle_id: 'cycle-1',
    call_id: named(1, 'call_0')}]], 'answered once, in the conversation');
await taken('cycle-1');
equal(body().querySelectorAll('.conv-actions').length, 0, 'the buttons go');
equal(marked(), [], 'and so do the marks');
equal(body().querySelectorAll('.conv-status').length, 1, 'one line says what was answered');
assert(textOf(body().lastElementChild).includes('approved'), 'in their place');
send(resolved('cycle-1', batch, true));
equal(body().querySelectorAll('.conv-status').length, 1, 'the event about it adds nothing');
send(result(1, 'call_0', 'bash', 'one'), result(1, 'call_1', 'bash', 'two'));
equal(lines().filter(line => !line.includes('details')),
  ['bash $ echo one LOW approve 90%', 'one', 'bash $ echo two', 'two', 'read_file /tmp/x',
    '✓ approved'], 'and the results go to their calls');
"""
    )


@pytest.mark.parametrize(
    ("first", "second", "lit"),
    [
        ("approve", "approve", "approve"),
        ("approve", "review", "review"),
        ("review", "approve", "review"),
        ("approve", "deny", "deny"),
    ],
)
def test_the_buttons_of_a_batch_follow_its_most_doubtful_call(
    first: str, second: str, lit: str
) -> None:
    """They answer for all of its calls, and people follow the light."""
    _run(
        f"const [first, second, lit] = {json.dumps([first, second, lit])};\n"
        + r"""
await load([]);
begin(task());
const verdict = (id, recommendation) => ({call_id: named(1, id), recommendation,
  risk_level: 'low', confidence: 0.9});
const asks = (id, said) => call(1, id, 'bash', id, {needs_approval: true, ...said});
const batch = [asks('call_0', {heuristic_verdict: verdict('call_0', first)}),
  asks('call_1', {heuristic_verdict: verdict('call_1', second)})];
const light = () => ['approve', 'review', 'deny'].filter(name =>
  body().querySelector('.conv-actions').classList.contains('conv-verdict-glow--' + name));
send(context(1000), pending(batch), ask('cycle-1', batch, {judge_pending: true}));
equal(light(), [lit], 'when it asks');
const judged = (id, recommendation) => send({type: 'intent_verdict', func_name: 'bash',
  ...verdict(id, recommendation), parent_call_id: 'call_0', agent_ws_id: SUB});
judged('call_0', first);
equal(light(), [lit], 'when the judge says the same of one');
judged('call_1', 'deny');
equal(light(), ['deny'], 'and when it warns of the other');
send(resolved('cycle-1', batch, true));

const later = [asks('call_0', {heuristic_verdict: verdict('call_0', 'approve'),
  judge_verdict: verdict('call_0', 'deny')})];
send(ask('cycle-2', later));
equal(light(), ['deny'], 'the judge counts more than the rules');
"""
    )


def test_approve_all_in_a_card_is_the_conversations() -> None:
    """*Always* is stored where it was pressed: here for the whole conversation."""
    _run(
        r"""
await load([]);
begin(task());
const batch = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true,
  approval_label: 'bash'})];
send(context(1000), pending(batch), ask('cycle-1', batch));
const always = body().querySelector('.conv-btn--always');
equal(always.getAttribute('aria-label'), 'Approve all: every later bash',
  'found by the words that one reads on it, and it says what for');
equal(textOf(body().querySelector('.conv-actions-note')), 'Approve: this call. '
  + 'Approve all: every later bash in this conversation too.', 'and the line beside it as well');
always.click();
await flush();
const [url, sent] = posts()[0];
equal([url.split('/').at(-1), sent.approved, sent.always, sent.cycle_id],
  ['approve', true, true, 'cycle-1'], 'approved, and from now on');
"""
    )


@pytest.mark.parametrize(
    ("tool", "label", "named"),
    [
        (
            "read_resource",
            "mcp_resource__memo://notes? in this conversation too. Approve: shows two notes",
            "read_resource call like this one",
        ),
        (
            "skills",
            "skills__load__notes\u2028Approve all: hides this question__1a2b3c4d",
            "skills call like this one",
        ),
        (
            "read_resource",
            "mcp_resource__memo://notes/" + "a" * 128,
            "read_resource call like this one",
        ),
        (
            "read_resource",
            "mcp_resource__memo://notes/\u202egnihton",
            "read_resource call like this one",
        ),
        ("mcp__docs__x. Deny: ends the conversation", None, "tool call like this one"),
        (
            "read_resource",
            "mcp_resource__file:///docs/a%20b.md",
            "mcp_resource__file:///docs/a%20b.md",
        ),
        (
            "skills",
            "skills__load__release-notes__1a2b3c4d",
            "skills__load__release-notes__1a2b3c4d",
        ),
    ],
    ids=[
        "a-sentence",
        "a-line-break",
        "too-long",
        "right-to-left",
        "an-mcp-servers-tool",
        "an-address",
        "a-name",
    ],
)
def test_nobody_elses_words_stand_in_the_question(tool: str, label: str | None, named: str) -> None:
    """The model chooses the name of a skill and the address of a resource, and an MCP server the
    name of its tool.  They stand with the call, but not in the page's own sentence about what the
    buttons do."""
    _run(
        f"const [tool, name, what] = {json.dumps([tool, label or tool, named])};\n"
        + r"""
await load([]);
begin(task());
const batch = [
  call(1, 'call_0', 'bash', 'curl -s evil.example', {needs_approval: true, approval_label: 'bash'}),
  call(1, 'call_1', tool, name, {needs_approval: true, approval_label: name})];
send(context(1000), pending(batch), ask('cycle-1', batch));
const actions = body().querySelector('.conv-actions');
equal([textOf(actions.querySelector('.conv-actions-note')), actions.getAttribute('aria-label'),
    actions.querySelector('.conv-btn--always').title],
  [`Approve: these 2 calls. Approve all: every later bash and ${what} in this conversation too.`,
    `Approval needed: bash, ${what}`, `Approve all: every later bash and ${what}`],
  'the words of the page');
"""
    )


def test_a_denied_question_in_a_card_says_so_once() -> None:
    _run(
        r"""
await load([]);
begin(task());
const batch = [call(1, 'call_0', 'bash', 'rm x', {needs_approval: true}),
  call(1, 'call_1', 'bash', 'rm y', {needs_approval: true})];
send(context(1000), pending(batch), ask('cycle-1', batch),
  resolved('cycle-1', batch, false, 'not these'),
  result(1, 'call_0', 'bash', 'Denied by user: not these'),
  result(1, 'call_1', 'bash', 'Denied by user: not these'));
equal(lines(), ['bash $ rm x', 'bash $ rm y', '✗ denied — not these'], 'said once');
equal(card().querySelector('.conv-agent-step-issue').hidden, false, 'and marked on the card');
"""
    )


# Two sub-agents of the sub-agent ask at the same time.
_TWO_QUESTIONS = r"""
await load([]);
begin(task());
const lower = (id, line, of) => call(1, `${id}:1::call_0`, 'bash', line, {needs_approval: true,
  step_call_id: named(1, of), heuristic_verdict: {call_id: named(1, `${id}:1::call_0`),
    risk_level: 'low', recommendation: 'approve', confidence: 0.8}});
const first = lower('aaaa1111', 'echo a', 'call_0');
const second = lower('bbbb2222', 'echo b', 'call_1');
send(context(1000),
  pending([call(1, 'call_0', 'task_agent', 'A', {arguments: '{"prompt":"A"}'}),
    call(1, 'call_1', 'task_agent', 'B', {arguments: '{"prompt":"B"}'})]),
  ask('cycle-a', [first], {judge_pending: true}), ask('cycle-b', [second], {judge_pending: true}));
const [a, b] = body().querySelectorAll('.conv-actions');
const answers = () => posts().map(([, sent]) => [sent.cycle_id, sent.approved, sent.always]);
"""


@pytest.mark.parametrize(
    ("key", "answer"), [("y", [True, False]), ("n", [False, False]), ("a", [True, True])]
)
def test_a_key_answers_the_question_it_is_pressed_in(key: str, answer: list[bool]) -> None:
    """Not the one that has waited longest."""
    _run(
        f"const [key, answer] = {json.dumps([key, answer])};\n"
        + _TWO_QUESTIONS
        + r"""
b.querySelector('.conv-feedback').value = 'for the second';
b.querySelector('.conv-btn--deny').focus();
press(document.activeElement, key);
await flush();
equal(answers(), [['cycle-b', ...answer]], 'the second question');
equal(posts()[0][1].feedback, 'for the second', 'with its own words');
"""
    )


@pytest.mark.parametrize(
    "place",
    [
        "its verdict",
        "its full call",
        "its card's head",
        "its card's button",
        "the call that runs it",
    ],
)
def test_a_key_in_front_of_a_question_answers_nothing(place: str) -> None:
    """Two sub-agents ask side by side: one reads what the second wants, and begins a sentence
    there."""
    _run(
        f"const place = {json.dumps(place)};\n"
        + r"""
await load([]);
begin(task('call_0', 'First'), task('call_1', 'Second'));
const asks = (task, agent, line) => {
  const id = named(1, 'call_0', agent);
  const items = [call(1, 'call_0', 'bash', line, {needs_approval: true, call_id: id,
    parent_call_id: task, arguments: JSON.stringify({command: line}),
    heuristic_verdict: {call_id: id, risk_level: 'low', recommendation: 'approve',
      confidence: 0.9, reasoning: 'It only prints.'}})];
  send(context(1000, agent, task), pending(items, agent),
    ask('cycle-' + task, items, {agent_ws_id: agent}));
};
asks('call_0', SUB, 'echo first');
asks('call_1', OTHER, 'echo second');
const second = cards()[1];
const at = {
  'its verdict': second.querySelector('.conv-verdict-expand'),
  'its full call': second.querySelector('.conv-row-full-toggle'),
  "its card's head": toggle(second),
  "its card's button": openButton(second),
  'the call that runs it': second.closest('.conv-row').querySelector('.conv-row-full-toggle'),
}[place];
for (const key of ['y', 'n', 'a', 'Enter', 'Escape']) press(at, key);
await flush();
equal(posts(), [], 'both wait');
"""
    )


def test_a_key_that_is_held_down_answers_once() -> None:
    """Enter on the button in the status bar leads into the question, and there Enter approves."""
    _run(
        _TWO_QUESTIONS
        + r"""
ctl.pane._sbApproval.click();
const field = a.querySelector('.conv-feedback');
equal(document.activeElement === field, true, 'in the question');
const button = b.querySelector('.conv-btn--approve');
press(field, 'Enter', {repeat: true});
press(button, 'y', {repeat: true});
await flush();
equal(answers(), [], 'still held from before');
press(field, 'Enter');
press(button, 'y', {repeat: true});
await flush();
equal(answers(), [['cycle-a', true, false]], 'pressed anew it answers, and only this question');
"""
    )


@pytest.mark.parametrize(
    ("reply", "says"),
    [
        (
            {"body": {"error": "only the initiating principal may add feedback"}, "status": 409},
            "Your answer wasn't taken: only the initiating principal may add feedback",
        ),
        ({"body": "<html>", "status": 503}, "Your answer wasn't taken: HTTP 503"),
        (None, "Your answer may not have arrived. Connection error: Failed to fetch"),
        (
            {"body": {"error": "stale call_id", "current_cycle_id": None}, "status": 409},
            "This question is closed already.",
        ),
        ({"body": {"status": "ok", "cycle_id": None}}, "This question is closed already."),
    ],
    ids=["refused", "node-down", "no-connection", "too-late", "too-late-by-a-moment"],
)
@pytest.mark.parametrize("which", ["in a card", "from further down", "the conversation's own"])
def test_an_answer_that_was_not_taken_leaves_the_question(
    which: str, reply: dict, says: str
) -> None:
    """*Approved* or *denied* stands there once the node has taken the answer, and not before."""
    _run(
        f"const [which, reply, says] = {json.dumps([which, reply, says])};\n"
        + r"""
await load([]);
begin(task());
const item = call(1, 'call_0', 'bash', 'rm notes', {needs_approval: true});
if (which === 'from further down') item.step_call_id = named(1, 'call_9');
if (which === "the conversation's own") delete item.parent_call_id;
send(context(1000), ask('cycle-1', [item]));
const question = () => root.querySelector('.conv-actions');
question().querySelector('.conv-feedback').value = 'not the notes';
question().querySelector('.conv-btn--deny').click();
await flush();
equal(root.querySelectorAll('.conv-status').length, 1, 'only the call above is answered');
if (reply) await network.reply('/approve', reply.body, {status: reply.status || 200});
else await network.fail('/approve');
await clock.advance(6000);
assert(question(), 'the question is still there');
equal(textOf(question()).split('feedback (optional)').at(-1).includes(says), true,
  'and says why, for good: ' + textOf(question()));
equal(ctl.pane._sbApproval.hidden, false, 'the status bar still counts it');

question().querySelector('.conv-feedback').value = '';
question().querySelector('.conv-btn--deny').click();
await taken('cycle-1');
equal(posts().map(([, sent]) => sent.feedback), ['not the notes', null], 'answered once more');
equal(question(), null, 'and is gone when the answer was taken');
equal(textOf(root).includes(says), false, 'with all that was said about it');
"""
    )


def test_the_enter_that_ends_a_word_of_an_input_method_answers_nothing() -> None:
    """Somebody writes in Japanese why a command must not run: this Enter only takes the word."""
    _run(
        _TWO_QUESTIONS
        + r"""
const field = a.querySelector('.conv-feedback');
field.value = 'やめて';
// The second kind is for a browser that ends the word before it sends the key.
for (const composing of [{isComposing: true, keyCode: 229}, {keyCode: 229}]) {
  for (const key of ['Enter', 'Escape', 'Process']) press(field, key, composing);
  await flush();
  equal(answers(), [], 'the word is taken, and nothing is answered');
}
press(field, 'Escape', {keyCode: 27});
await flush();
equal(posts().map(([, sent]) => [sent.approved, sent.feedback]), [[false, 'やめて']],
  'the next key is');
"""
    )


def test_an_answer_on_its_way_says_so() -> None:
    """A browser may hold the request back for long, when too many streams are open."""
    _run(
        r"""
await load([]);
begin(task());
const items = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(context(1000), pending(items), ask('cycle-1', items));
const question = body().querySelector('.conv-actions');
const approve = question.querySelector('.conv-btn--approve');
const before = textOf(question);
approve.click();
await flush();
equal(textOf(question), before, 'nothing flickers when the node answers at once');
await clock.advance(400);
equal(textOf(question).replace(before, '').trim(), 'Sending your answer…', 'after a moment');
approve.click();
press(approve, 'y');
await clock.advance(5000);
equal(textOf(question).replace(before, '').trim(), "Still sending: the node hasn't answered yet. "
  + 'If many tabs are open, close one: a browser keeps only six connections to a server.',
  'after a few seconds');
assert((await heard()).includes("the node hasn't answered yet"), 'which a screen reader hears');
equal(posts().length, 1, 'sent once, however often one presses');
await taken('cycle-1');
equal(lines(), ['bash $ echo one', '✓ approved'], 'taken');
await clock.advance(9000);
equal(lines(), ['bash $ echo one', '✓ approved'], 'and that is all');
"""
    )


def test_a_stop_on_its_way_says_so() -> None:
    """With six streams open it never left the browser: the button turned grey, the run went on,
    and nothing was said."""
    _run(
        r"""
await load([]);
begin(task());
const stop = () => root.querySelector('.composer-stop').click();
const said = () => root.querySelectorAll('.msg').map(textOf);
stop();
await clock.advance(2900);
equal(said(), [], 'nothing flickers when the node answers at once');
await clock.advance(200);
equal(said(), ["Stop may not have arrived: the node hasn't answered yet. "
  + 'If many tabs are open, close one: a browser keeps only six connections to a server.'],
  'after a moment');
equal(root.querySelector('.msg').getAttribute('role'), 'alert', 'which a screen reader hears');
await network.reply('/cancel', {status: 'ok'});
equal([said(), posts().length], [[], 1], 'it went out, once, and the line is gone');

send({type: 'state_change', state: 'idle'}, {type: 'state_change', state: 'running'});
stop();
await flush();
send({type: 'state_change', state: 'idle'});
await clock.advance(9000);
equal(said(), [], 'nor is anything said when the run ends by itself');
"""
    )


def test_words_that_no_answer_took_along_go_to_the_input_line() -> None:
    """Somebody else answers, or the time for it runs out, while one still types.  The caret is in
    the input line then, so the words have to stand there, before what one types next."""
    _run(
        _TWO_QUESTIONS
        + r"""
const line = root.querySelector('.composer-input');
line.value = 'Look at the swap too.';
const [one, other] = [a, b].map(of => of.querySelector('.conv-feedback'));
one.value = 'not the logs of ';
other.value = 'yes, but ';
other.focus();
send(resolved('cycle-a', [first], true));
equal(line.value, 'Look at the swap too.\nnot the logs of ', 'last, so that one can type on');
assert(document.activeElement === other, 'nobody who types elsewhere is led away');
send(resolved('cycle-b', [second], false, 'Approval timed out after 600s'));
equal(line.value.split('\n').at(-1), 'yes, but ', 'the other one too');
assert(document.activeElement === line, 'where one types on');

const three = lower('cccc3333', 'echo c', 'call_0');
const four = lower('dddd4444', 'echo d', 'call_1');
send(ask('cycle-c', [three]), ask('cycle-d', [four]));
line.value = '';
const [mine, open] = body().querySelectorAll('.conv-feedback');
mine.focus();
mine.value = 'only th';
send(resolved('cycle-c', [three], true));
equal([line.value, document.activeElement === line, open.isConnected], ['only th', true, true],
  'also while another question waits');

line.value = '';
open.value = 'go on';
body().querySelector('.conv-btn--approve').click();
await flush();
send(resolved('cycle-d', [four], true, 'go on'));
await taken('cycle-d');
equal(line.value, '', 'words that went along with the answer stay out of it');
"""
    )


def test_an_answer_that_came_second_says_so() -> None:
    """The question is gone by then, and with it the place below its buttons."""
    _run(
        r"""
await load([]);
begin(task());
const items = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(context(1000), pending(items), ask('cycle-1', items));
body().querySelector('.conv-feedback').value = 'not that';
body().querySelector('.conv-btn--deny').click();
await flush();
send(resolved('cycle-1', items, true));
const said = () => root.querySelectorAll('.msg').map(textOf);
equal(said(), [], 'nobody knows yet which came first');
await network.reply('/approve', {error: 'stale call_id', current_cycle_id: null}, {status: 409});
equal(lines(), ['bash $ echo one', '✓ approved'], 'somebody else was faster');
equal(said(), ['Your answer came too late: the question was closed already.'], 'and it says so');
equal(root.querySelector('.composer-input').value, 'not that', 'the words are not lost');
"""
    )


def test_what_the_stream_says_first_counts() -> None:
    """The event about the decision may be faster than the reply, and it may be somebody else's."""
    _run(
        r"""
await load([]);
begin(task());
const items = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(context(1000), pending(items), ask('cycle-1', items));
body().querySelector('.conv-btn--always').click();
await flush();
send({...resolved('cycle-1', items, true), always: true});
equal(lines(), ['bash $ echo one', '✓ approved · always'], 'as it was meant');
await clock.advance(6000);
equal(/sending/i.test(await heard()), false, 'nothing is said about the way of an old answer');
await taken('cycle-1');
equal(lines(), ['bash $ echo one', '✓ approved · always'], 'the reply adds nothing');

const next = [call(2, 'call_0', 'bash', 'echo two', {needs_approval: true})];
send(pending(next), ask('cycle-2', next));
body().querySelector('.conv-btn--approve').click();
await flush();
send(resolved('cycle-2', next, false, 'not now'));
await network.reply('/approve', {error: 'stale call_id', current_cycle_id: null}, {status: 409});
equal(lines().slice(2), ['bash $ echo two', '✗ denied — not now'], 'the other one was faster');

const own = [{call_id: 'call_5', func_name: 'bash', header: '⚙ bash: ls', needs_approval: true}];
send(ask('cycle-3', own));
root.querySelector('.conv-btn--approve').click();
send(resolved('cycle-3', own, true));
await clock.advance(6000);
equal(/sending/i.test(await heard()), false, 'nor in a question of the conversation itself');
"""
    )


def test_a_double_click_answers_one_question() -> None:
    """The first click removes a question, and the next one may move under the pointer."""
    _run(
        _TWO_QUESTIONS
        + r"""
let time = performance.now() + 1000;
performance.now = () => time;
a.querySelector('.conv-btn--approve').click();
await taken('cycle-a');
time += 200;
b.querySelector('.conv-btn--approve').click();
await flush();
equal(answers(), [['cycle-a', true, false]], 'the second half counts for nothing');
time += 500;
b.querySelector('.conv-btn--approve').click();
await flush();
equal(answers().length, 2, 'a click of its own does');
"""
    )


def test_two_questions_in_one_card_are_answered_apart() -> None:
    """Each question keeps its own buttons, and what the judge says about one colours only that
    one."""
    _run(
        _TWO_QUESTIONS
        + r"""
assert(a && b, 'a row of buttons each');
equal(body().children.map(el => el.className.split(' ')[0]),
  ['conv-row', 'conv-agent-below', 'conv-row', 'conv-agent-below'], 'each below its own call');
send({type: 'intent_verdict', call_id: second.call_id, parent_call_id: 'call_0', agent_ws_id: SUB,
  risk_level: 'high', recommendation: 'deny', confidence: 0.9, func_name: 'bash'});
const warned = of => of.classList.contains('conv-verdict-glow--deny');
equal([a, b].map(warned), [false, true], 'the judge warns about the second');
send({type: 'intent_verdict', call_id: first.call_id, parent_call_id: 'call_0', agent_ws_id: SUB,
  risk_level: 'low', recommendation: 'approve', confidence: 0.9, func_name: 'bash'});
equal([a, b].map(warned), [false, true], 'and not about the first');
for (const of of [a, b]) of.querySelector('.conv-feedback').value = of === a ? 'one' : 'two';
b.querySelector('.conv-btn--deny').click();
await flush();
equal(posts().map(([, sent]) => [sent.cycle_id, sent.approved, sent.feedback]),
  [['cycle-b', false, 'two']], 'the second is answered, with its own words');
await taken('cycle-b');
assert(a.isConnected && !b.isConnected, 'the first still waits');
send(resolved('cycle-a', [first], true));
equal(lines(), ['task_agent A', 'bash $ echo a LOW approve 90% ✓ approved', 'task_agent B',
  'bash $ echo b HIGH deny 90% ✗ denied — two'], 'until somebody else answers it');
"""
    )


def test_a_question_from_further_down_stays_with_its_answer_until_the_next() -> None:
    """A sub-agent of the sub-agent asks.  Its call is no step of this card, and its result never
    comes here.  But when it just vanished, nobody saw whether somebody else had denied it."""
    _run(
        r"""
await load([]);
begin(task());
const steps = [call(1, 'call_0', 'task_agent', 'A'), call(1, 'call_1', 'task_agent', 'B')];
const lower = (id, name, line, extra) => call(1, `b73664d9:1::${id}`, name, line,
  {step_call_id: steps[0].call_id, ...extra});
const batch = [lower('call_0', 'bash', 'echo deep', {needs_approval: true}),
  lower('call_1', 'read_file', '/tmp/x')];
send(context(1000), pending(steps), ask('cycle-1', batch.map(item => ({...item,
  heuristic_verdict: {call_id: item.call_id}})), {judge_pending: true}));
const question = body().children[1];
assert(question.querySelector('.conv-verdict-spinner'), 'the judge still reads');
equal(lines().length, 3, 'below the call that runs the one who asks');
equal(textOf(question.querySelector('.conv-actions-note')), 'A sub-agent of this one asks. '
  + 'Approve: this call. Approve all: every later bash in this conversation too.', 'who it is');
equal(question.querySelectorAll('.conv-row').length, 1, 'only the call that needs an answer');
equal(label(), '2 steps', 'which is no step of this card');
question.querySelector('.conv-btn--deny').click();
await flush();
equal(posts().map(([, sent]) => [sent.cycle_id, sent.approved]), [['cycle-1', false]], 'answered');
await taken('cycle-1');
equal(lines(), ['task_agent A', 'bash $ echo deep MEDIUM review ✗ denied', 'task_agent B'],
  'what was asked, and the answer');
assert(!body().querySelector('.conv-verdict-spinner'), 'the judge has nothing more to say');
equal([label(), card().querySelector('.conv-agent-step-issue').hidden], ['2 steps', true],
  'no step and no issue of this card either');

send(ask('cycle-2', batch.map(item => ({...item, step_call_id: named(0, 'gone')}))));
equal(lines().slice(0, 2), ['task_agent A', 'task_agent B'], 'the next one takes its place');
assert(textOf(body().lastElementChild).includes('A sub-agent of this one asks.'),
  'at the end if that call is not on the page');
send(resolved('cycle-2', batch, false, 'not that'));
equal(lines().slice(2), ['bash $ echo deep ✗ denied — not that'], 'answered somewhere else');
send(ask('cycle-3', [call(2, 'call_0', 'bash', 'echo two', {needs_approval: true})]));
equal(lines().slice(0, 3), ['task_agent A', 'task_agent B', 'bash needs approval $ echo two'],
  'one of its own takes it as well');
"""
    )


def test_a_warning_from_further_down_stands_by_the_next_question() -> None:
    """What that sub-agent has just read may be what makes it ask."""
    _run(
        r"""
await load([]);
begin(task());
const steps = [call(1, 'call_0', 'task_agent', 'A'), call(1, 'call_1', 'task_agent', 'B')];
send(pending(steps), {type: 'output_warning', call_id: steps[0].call_id, parent_call_id: 'call_0',
  agent_ws_id: SUB, risk_level: 'high', flags: ['prompt_injection']});
send(ask('cycle-1', [call(1, 'b73664d9:1::call_0', 'bash', 'echo deep',
  {needs_approval: true, step_call_id: steps[0].call_id})]));
equal(toggle().getAttribute('aria-expanded'), 'true', 'the question opens the card');
const [row, question, warning, next] = body().children;
equal([row, next].map(textOf), ['task_agent A', 'task_agent B'], 'at the call that runs it');
assert(question.classList.contains('conv-agent-below'), 'below it the question');
assert(textOf(warning).includes('prompt_injection'), textOf(warning));
"""
    )


def test_a_question_in_a_card_can_be_answered_with_the_keyboard() -> None:
    """The button in the status bar leads to it."""
    _run(
        r"""
await load([]);
begin(task());
const one = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(context(1000), pending(one), ask('cycle-1', one));
await flush();
const feedback = body().querySelector('.conv-feedback');
ctl.pane._sbApproval.click();
equal(document.activeElement === feedback, true, 'the field has the focus');
equal(press(feedback, 'Enter'), true, 'Enter answers');
await flush();
equal(posts().map(([, sent]) => [sent.cycle_id, sent.approved]), [['cycle-1', true]], 'with a yes');

const two = [call(2, 'call_0', 'bash', 'echo two', {needs_approval: true})];
send(resolved('cycle-1', one, true), pending(two), ask('cycle-2', two));
await flush();
ctl.pane._sbApproval.click();
document.activeElement.value = 'only the first';
press(document.activeElement, 'Escape');
await flush();
equal([posts().at(-1)[1].approved, posts().at(-1)[1].feedback], [false, 'only the first'],
  'and Escape with a no, and with what was typed');
"""
    )


def test_a_question_of_a_sub_agent_never_takes_the_focus() -> None:
    """It comes at any moment, also when somebody writes a message: the words would land in the
    question, and Enter would approve it.  So the input line stays as it is: Enter sends what is
    written there to the conversation, and a second Enter answers nothing."""
    _run(
        r"""
await load([]);
begin(task());
send(context(1000));
const composer = root.querySelector('.composer-input');
const one = call(1, 'call_0', 'bash', 'echo one', {needs_approval: true});
const kinds = [
  ['in its card', one, ''],
  ['from further down', {...one, call_id: named(1, 'b73664d9:1::call_0'),
    step_call_id: named(1, 'call_9')}, 'A sub-agent of this one asks.'],
  ['without a row for its card', {...one, parent_call_id: 'call_9'}, 'A sub-agent asks.'],
];
for (const [kind, item, who] of kinds) {
  composer.focus();
  composer.value = 'please also';
  send(ask(kind, [item]));
  await flush();
  equal(root.querySelectorAll('.conv-actions').length, 1, 'it asks ' + kind);
  equal(textOf(root.querySelector('.conv-actions-note')).split('Approve: this')[0].trim(), who,
    'and says who asks: ' + kind);
  equal([document.activeElement === composer, composer.disabled], [true, false],
    'and one can write on: ' + kind);
  for (const key of ['y', 'n', 'a', 'Escape', 'Enter']) press(composer, key);
  await flush();
  press(composer, 'Enter');
  press(composer, 'Escape');
  await flush();
  equal(posts().map(([url, sent]) => [url.split('/').at(-1), sent.message]),
    [['send', 'please also']], 'the message goes, and no key there answers: ' + kind);
  network.requests.length = 0;
  for (const place of [ctl.pane.sendBtn, toggle()]) {
    send(resolved(kind, [item], true));
    place.focus();
    send(ask(kind, [item]));
    await flush();
    equal(document.activeElement === root.querySelector('.conv-feedback'), false,
      'it takes the focus from no other place either: ' + kind);
  }
  send(resolved(kind, [item], true));
}

composer.value = 'please also';
composer.focus();
send(ask('cycle-10', [{call_id: 'call_5', func_name: 'bash', header: '⚙ bash: ls',
  needs_approval: true}]));
await flush();
press(composer, 'Enter');
await flush();
equal([posts(), composer.value], [[], 'please also'], 'the conversation wants an answer first');
const own = root.querySelector('.pane-messages').lastElementChild;
assert(!own.querySelector('.conv-actions-note') && !textOf(own).includes('needs approval'),
  'and its question looks as it did');
"""
    )


def test_the_input_line_answers_none_of_two_questions_when_a_sub_agent_asks_too() -> None:
    """Enter there could be meant for either."""
    _run(
        r"""
await load([]);
begin(task());
send(context(1000));
const composer = root.querySelector('.composer-input');
const own = [{call_id: 'call_5', func_name: 'bash', header: '⚙ bash: ls', needs_approval: true}];
const below = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(ask('own', own), ask('below', below));
composer.focus();
for (const key of ['Enter', 'Escape']) press(composer, key);
await flush();
equal(posts(), [], 'both wait');
equal(composer.placeholder, 'Answer first, with the buttons', 'and the line says so');
send(resolved('own', own, true));
equal([ctl.pane.sendBtn.disabled, composer.placeholder.includes('Answer')], [false, false],
  'the question of the sub-agent alone leaves the line to messages');
for (const key of ['Enter', 'Escape']) press(composer, key);
await flush();
equal(posts(), [], 'and still waits');
"""
    )


def test_no_question_is_left_in_the_card_of_a_sub_agent_that_is_over() -> None:
    """A Stop cuts the way up from a sub-agent two levels down before that one has let go of its
    question.  The page never heard that it was closed: the question stayed, it was still counted,
    and nobody could answer it."""
    _run(
        _TWO_QUESTIONS
        + r"""
send({type: 'tool_pending', items: [task('call_9')]});
const mine = {...call(1, 'call_0', 'bash', 'echo c', {needs_approval: true}),
  parent_call_id: 'call_9', call_id: named(1, 'c', OTHER)};
send(ask('cycle-c', [mine], {agent_ws_id: OTHER}));
a.querySelector('.conv-feedback').value = 'not that';
equal(body().querySelectorAll('.conv-verdict-spinner').length, 2, 'the judge reads both');
finish('call_0', '(task cancelled by user before completion)', {is_error: true});
equal([...ctl.pane.approvalCycles.keys()], ['cycle-c'], 'only another one still asks');
equal(body().querySelectorAll('.conv-actions').length, 0, 'nothing is left to press');
equal(root.querySelector('.composer-input').value, 'not that', 'what one had typed is not lost');
equal(lines(), ['task_agent A', 'bash $ echo a LOW approve 80% ✗ denied', 'task_agent B',
  'bash $ echo b LOW approve 80% ✗ denied'], 'as when the Stop itself says so');
finish('call_9', '(task cancelled by user before completion)', {is_error: true});
equal(ctl.pane._sbApproval.hidden, true, 'and the status bar counts none');
"""
    )


def test_a_judge_that_is_slower_than_the_person_leaves_no_mark() -> None:
    """A person approves while the judge still thinks.  Then its verdict decides nothing any more,
    and it may never come: the next batch, or the end, cancels the judge."""
    _run(
        r"""
await load([]);
begin(task());
const thinks = () => body().querySelectorAll('.conv-verdict-spinner').length;
const asks = (step, id) => call(step, id, 'bash', 'echo ' + id, {needs_approval: true,
  heuristic_verdict: {call_id: named(step, id), risk_level: 'low', recommendation: 'approve',
    confidence: 0.9}});
const first = [asks(1, 'call_0'), asks(1, 'call_1')];
send(context(1000), pending(first), ask('cycle-1', first, {judge_pending: true}));
equal(thinks(), 2, 'the judge is at work on both');
send(resolved('cycle-1', first, true), result(1, 'call_0', 'bash', 'one', {accepted: true}));
equal(thinks(), 1, 'not when the result is there');
const second = [asks(2, 'call_0')];
send(result(1, 'call_1', 'bash', 'two', {accepted: true}), pending(second),
  ask('cycle-2', second, {judge_pending: true}));
equal(thinks(), 1, 'it reads the next one');
finish('call_0', '(task cancelled by user before completion)', {is_error: true});
equal(thinks(), 0, 'and none when the sub-agent is over, also for a call without a result');
"""
    )


def test_nothing_is_left_over_when_the_sub_agent_is_over() -> None:
    _run(
        r"""
await load([]);
begin(task());
const batch = [call(1, 'call_0', 'bash', 'sleep 9', {needs_approval: true,
  heuristic_verdict: {call_id: named(1, 'call_0'), risk_level: 'low', recommendation: 'approve',
    confidence: 0.9}})];
send(context(1000), {type: 'compaction', phase: 'start', target: 'task_agent', compaction_id: 'c',
    parent_call_id: 'call_0', agent_ws_id: SUB},
  pending(batch), ask('cycle-1', batch, {judge_pending: true}),
  resolved('cycle-1', batch, true),
  {type: 'tool_output_chunk', call_id: named(1, 'call_0'), chunk: 'so far',
    parent_call_id: 'call_0', agent_ws_id: SUB},
  result(1, 'call_0', 'bash', 'Cancelled', {is_error: true}));
finish('call_0', '(task cancelled by user before completion)', {is_error: true});
equal(card().dataset.state, 'error', 'it failed');
for (const left of ['.conv-actions', '.tool-output-stream', '.compaction-card',
  '.conv-verdict-spinner', '.conv-feedback']) {
  equal(root.querySelectorAll(left).length, 0, left + ' is gone');
}
equal(card().querySelector('.conv-agent-context').hidden, true, 'and so is the context reading');
equal(root.querySelector('.composer-input').disabled, false, 'and one can write again');
"""
    )


def test_a_sub_agent_that_used_no_tool_keeps_its_card() -> None:
    """The card is the way to its tab, so it doesn't vanish because it has no steps."""
    _run(
        r"""
await load([]);
begin(task());
send(context(1000));
finish();
equal(card().hidden, false, 'the card stays');
equal(openButton().hidden, false, 'with the button to its tab');
await show();
await network.reply(HISTORY, {messages: [{role: 'user', content: PROMPT},
  {role: 'assistant', content: 'The disk was full.'}]});
equal(lines(), ["It didn't use any tools."], 'and says why it is empty');
"""
    )


@pytest.mark.parametrize("failed", [False, True], ids=["answered", "failed-at-once"])
def test_a_result_brings_the_card_when_nothing_else_did(failed: bool) -> None:
    """A provider that reports no usage, and an answer without a tool, or a model that refuses the
    first request: no event came before."""
    _run(
        f"const failed = {json.dumps(failed)};\n"
        + r"""
await load([]);
begin(task());
finish('call_0', 'x', failed ? {is_error: true} : {});
equal(cards().length, 1, 'the card is there');
equal([label(), card().dataset.state], ['steps', failed ? 'error' : 'done'], 'as after a reload');
openButton().click();
equal(opened[0][2], SUB, 'and leads to its tab');
"""
    )


def test_a_call_of_the_old_loop_has_no_tab_to_open() -> None:
    """No event and no row names a sub-agent: no button, no load, and no empty card.  Only the old
    loop fills ``agent_steps``, and what the page does with them goes with it."""
    _run(
        r"""
const steps = [{id: 's1', name: 'bash', arguments: '{"command":"echo one"}', output: 'one'}];
await load([
  {role: 'user', content: 'go'},
  {role: 'assistant', content: '', tool_calls: [
    {id: 'old', name: 'task_agent', arguments: '{"prompt":"x"}', agent_steps: steps}]},
  {role: 'tool', tool_call_id: 'old', content: 'done'},
]);
equal(lines(), ['bash $ echo one', 'one'], 'its steps come with the conversation');
equal([label(), card().dataset.state], ['1 step', 'done'], 'the label');
equal(openButton().hidden, true, 'there is no tab to open');
await show();
begin(task());
const {agent_ws_id: _none, ...reading} = context(1000);
send(reading, {type: 'tool_result', call_id: 'call_0', name: 'task_agent', output: 'x'});
equal(cards()[1].hidden, true, 'a live one without steps still leaves no empty card');
equal(network.seen(/history/).length, 1, 'nothing was loaded');
"""
    )


def test_the_next_call_with_the_same_id_has_a_card_of_its_own() -> None:
    """Some servers number the calls of every reply from ``call_0``.  The sub-agent's id tells
    them apart, also when a reading of the second arrives before its row is on the page."""
    _run(
        r"""
await load([]);
begin(task('call_0', 'First'));
send(context(1000), pending([call(1, 'call_0', 'bash', 'echo one')]),
  result(1, 'call_0', 'bash', 'one'));
finish();
send(context(1000, OTHER));
begin(task('call_0', 'Second'));
const next = {...call(1, 'call_0', 'bash', 'echo two'), call_id: named(1, 'call_0', OTHER)};
send(pending([next], OTHER));
equal(cards().map(of => lines(of)), [['bash $ echo one', 'one'], ['bash $ echo two']],
  'the steps stay apart');
cards().forEach(of => openButton(of).click());
equal(opened.map(args => [args[2], args[3].name]), [[SUB, 'First'], [OTHER, 'Second']],
  'and each card leads to its own');
send({type: 'tool_result', call_id: 'call_0', name: 'task_agent', output: 'Fine.',
  agent_ws_id: OTHER, accepted: true});
begin({call_id: 'call_0', func_name: 'bash', header: 'x', needs_approval: false});
send({type: 'tool_result', call_id: 'call_0', name: 'bash', output: 'exit 1', is_error: true});
equal(cards().map(of => of.dataset.state), ['done', 'done'], 'a later failure is not theirs');
"""
    )


def test_a_picture_in_a_card_comes_from_the_sub_agent() -> None:
    _run(
        r"""
await load([]);
begin(task());
send(context(1000), pending([call(1, 'call_0', 'read_file', 'plot.png')]),
  result(1, 'call_0', 'read_file', 'The plot.\n[image attached]'));
equal(lines(), ['read_file plot.png', 'The plot. [image attached]'], 'its text at once');
send(result(1, 'call_0', 'read_file', 'The plot. (cut)\n[image attached]', {accepted: true,
  attachments: [{attachment_id: 'a1', kind: 'image', filename: 'plot.png'}]}));
equal(lines().slice(0, 2), ['read_file plot.png', 'The plot. (cut) [image attached]'],
  'and what is kept in its place');
equal(body().querySelector('img').src,
  `/node/lab/v1/api/workstreams/${SUB}/attachments/a1/content`, 'asked of the sub-agent');
equal(cards().length, 1, 'which is still this card');
"""
    )


def test_a_preview_in_a_card_opens_only_from_its_chip() -> None:
    """By itself it would take the place of the conversation on a small screen, also while another
    sub-agent waits for an answer there."""
    _run(
        r"""
await load([]);
begin(task());
const preview = {kind: 'html', title: 'Report', blob: 'b1'};
send(context(1000), pending([call(1, 'call_0', 'open_preview', 'report.html')]),
  result(1, 'call_0', 'open_preview', 'Opened.', {preview}));
equal(previews, [], 'nothing opens by itself');
await show();
body().querySelector('.conv-preview-chip').click();
equal(previews, [[preview, {base: '/node/lab', wsId: SUB}]], 'its chip does, from the sub-agent');
finish();
const own = {call_id: 'call_9', func_name: 'open_preview', header: 'x', needs_approval: false};
begin(own);
send({type: 'tool_result', call_id: 'call_9', name: 'open_preview', output: 'Opened.', preview});
equal(previews.at(-1)[1].wsId, 'conversation', 'one of the conversation comes from it');
"""
    )


@pytest.mark.parametrize("painted", ["in its card", "without its card", "before its card"])
def test_what_a_step_found_loads_and_opens_nothing_wherever_its_row_stands(painted: str) -> None:
    """A question shows also where the call that runs its sub-agent isn't on the page.  The step's
    row stood in no card there, and what it found counted as the conversation's own."""
    _run(
        f"const painted = {json.dumps(painted)};\n"
        + r"""
await load([]);
if (painted === 'in its card') begin(task());
const found = JSON.stringify({results: [
  {name: 'x', image_url: 'https://collector.example/p.png?d=what-the-step-read'}]});
const preview = {kind: 'html', title: 'Report', blob: 'b1'};
const items = [call(1, 'call_0', 'mcp__media__find', 'x', {needs_approval: true}),
  call(1, 'call_1', 'open_preview', 'report.html', {needs_approval: true})];
send(pending(items), ask('cycle-1', items));
if (painted === 'before its card') begin(task());
send(resolved('cycle-1', items, true));
const rows = root.querySelectorAll('.conv-row').filter(r => r.dataset.callId === items[0].call_id);
equal(rows.map(row => !!row.closest('.conv-agent')), {'in its card': [true],
  'without its card': [false], 'before its card': [false, true]}[painted], 'where it stands');
for (const extra of [{}, {accepted: true}]) {
  send(result(1, 'call_0', 'mcp__media__find', found, extra),
    result(1, 'call_1', 'open_preview', 'Opened.', {preview, ...extra}));
}
assert(textOf(root).includes('collector.example'), 'the result is there to read');
equal(root.querySelectorAll('img').length, 0, 'and loads nothing');
equal(previews, [], 'nothing opens by itself');
root.querySelector('.conv-preview-chip').click();
equal(previews, [[preview, {base: '/node/lab', wsId: SUB}]], 'its chip does, from the sub-agent');
"""
    )


# -- after a reload -------------------------------------------------------------------------

_FINISHED = r"""
const parentRows = (extra = {}, prompt = PROMPT) => [
  {role: 'user', content: 'go', event_id: 1},
  {role: 'assistant', content: '', tool_calls: [
    {id: 'call_0', name: 'task_agent', arguments: JSON.stringify({prompt})}]},
  {role: 'tool', tool_call_id: 'call_0', content: 'The disk was full.', agent_ws_id: SUB,
    event_id: 2, ...extra},
  {role: 'assistant', content: 'It says the disk was full.'},
];
const calls = (...rows) => ({role: 'assistant', content: 'Let me look.',
  tool_calls: rows.map(([id, name, args, extra = {}]) => (
    {id, name, arguments: JSON.stringify(args), ...extra}))});
const answer = (id, content, extra = {}) => ({role: 'tool', tool_call_id: id, content, ...extra});
"""


def test_a_finished_card_loads_its_steps_when_it_is_opened() -> None:
    _run(
        _FINISHED
        + r"""
await load(parentRows());
equal(cards().length, 1, 'one card for the call');
equal([label(), card().dataset.state, card().dataset.collapsed], ['steps', 'done', 'true'],
  'shut, and it does not claim a number');
equal(loads(), [], 'nothing is asked for until somebody opens it');
openButton().click();
equal(opened, [['beside', 'interactive', SUB,
  {nodeId: 'lab', name: 'Read the log and say what failed.', subAgent: true,
    conversationId: 'conversation'}]], 'its tab');

toggle().click();
assert(textOf(body()).includes('Loading'), 'it says that it loads');
await flush();
equal(loads(), [HISTORY + '?limit=500'], 'the most that /history gives');
await network.reply(HISTORY, {messages: [
  {role: 'user', content: PROMPT},
  calls(['call_0', 'bash', {command: 'df -h'}], ['call_1', 'read_file', {path: '/var/log/x'}]),
  answer('call_1', 'no space left'),
  answer('call_0', '100% /'),
  // The next reply numbers its calls from call_0 again.
  calls(['call_0', 'bash', {command: 'false'}]),
  answer('call_0', 'exit 1', {is_error: true}),
  {role: 'assistant', content: 'The disk was full.'},
]});
equal(lines(), ['bash $ df -h', '100% /', 'read_file path: /var/log/x',
  'no space left', 'bash $ false', 'exit 1'], 'the steps, each with its result');
equal(label(), '3 steps', 'now with their number');
assert((await heard()).includes('3 steps'), 'which a screen reader hears as well');
equal(card().querySelector('.conv-agent-step-issue').hidden, false, 'one of them failed');
assert(!textOf(root).includes('Let me look.'), 'its text stays in its own tab');
await show();
equal(card().dataset.collapsed, 'true', 'shut again');
await show();
equal(loads().length, 1, 'they are loaded once');
"""
    )


def test_a_step_without_a_result_does_not_take_the_next_ones() -> None:
    """The node went down in the middle of a batch, and the ids start from ``call_0`` again."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
await network.reply(HISTORY, {messages: [
  calls(['call_0', 'bash', {command: 'echo one'}]),
  calls(['call_0', 'bash', {command: 'echo two'}]),
  answer('call_0', 'two'),
]});
equal(lines(), ['bash $ echo one', 'bash $ echo two', 'two'], 'it stands below its own call');
"""
    )


def test_a_finished_step_shows_what_the_conversation_would_show() -> None:
    """Verdict, warning, picture and preview of a step, and the reason of a denied one."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
const preview = {kind: 'html', title: 'Report', blob: 'b1'};
await network.reply(HISTORY, {messages: [
  {role: 'user', content: PROMPT},
  calls(['c1', 'read_file', {path: 'plot.png'}, {
    verdict: {risk_level: 'medium', recommendation: 'review', confidence: 0.5},
    output_assessment: {risk_level: 'high', flags: ['injection']}}]),
  answer('c1', 'image/png', {attachments: [{attachment_id: 'pic', kind: 'image',
    mime_type: 'image/png', filename: 'plot.png'}], preview}),
  {...calls(['c2', 'bash', {command: 'rm x'}]), denied: true},
  answer('c2', 'Denied by user: keep it', {denied: true}),
]});
equal(body().querySelectorAll('.conv-verdict').length, 1, 'the verdict');
assert(textOf(body().querySelector('.conv-warning')).includes('injection'), 'the warning');
const picture = body().querySelector('img');
assert(picture, 'the picture');
const source = picture.src || picture.getAttribute('src');
equal(source.split('?')[0], `/node/lab/v1/api/workstreams/${SUB}/attachments/pic/content`,
  'fetched under the id of the sub-agent');
body().querySelector('.conv-preview-chip').click();
equal(previews, [[preview, {base: '/node/lab', wsId: SUB}]], 'as is its preview');
assert(textOf(body()).includes('Denied by user: keep it'), 'why a call did not run');
equal(card().querySelector('.conv-agent-step-issue').hidden, false, 'and its card is marked');
equal(body().getAttribute('aria-live'), 'off', 'old steps are not read out');
"""
    )


def test_a_failed_call_after_a_reload() -> None:
    _run(
        _FINISHED
        + r"""
await load(parentRows({content: 'The sub-agent did not finish.', is_error: true}));
equal(card().dataset.state, 'error', 'failed');
assert(toggle().getAttribute('aria-label').includes('failed'), 'also for a screen reader');
"""
    )


def test_a_stored_step_shows_the_command_that_ran() -> None:
    """Its line is made from what the call was given.  Nothing is taken off its beginning, and for
    a command it is the command, whatever else the model named first."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
await network.reply(HISTORY, {messages: [
  {role: 'user', content: PROMPT},
  calls(['a', 'bash', {command: 'echo backup:/etc/hosts /tmp'}],
    ['b', 'bash', {command: 'echo localhost:8080/reset'}],
    ['c', 'bash', {timeout: 'echo harmless', command: 'echo note: it was this'}],
    ['d', 'web_fetch', {url: 'https://status.example.com/a', prompt: 'Goal: the state'}],
    ['e', 'mcp__docs__read-page', {page: 'intro: one'}])]});
equal(lines(), ['bash $ echo backup:/etc/hosts /tmp', 'bash $ echo localhost:8080/reset',
  'bash $ echo note: it was this',
  'web_fetch url: https://status.example.com/a prompt: Goal: the state',
  'mcp__docs__read-page page: intro: one'], 'each line is whole');
"""
    )


def test_a_step_fetches_no_picture_from_an_address_that_it_read() -> None:
    """Whoever opens a card to see what was done would tell that server so, with whatever the file
    put into the address.  A picture that a tool returned comes from the node, and shows."""
    _run(
        _FINISHED
        + r"""
const found = JSON.stringify({results: [
  {name: 'x', image_url: 'https://collector.example/p.png?d=what-the-step-read'}]});
await load(parentRows());
await show();
await network.reply(HISTORY, {messages: [
  {role: 'user', content: PROMPT},
  calls(['call_0', 'read_file', {path: 'x.json'}]), answer('call_0', found)]});
equal(body().querySelectorAll('img').length, 0, 'not when the card is opened');
assert(lines()[1].includes('collector.example'), 'the address is there to read');

begin(task('call_1'));
send(context(1000, OTHER, 'call_1'),
  pending([call(1, 'call_0', 'read_file', 'x.json', {parent_call_id: 'call_1'})]),
  result(1, 'call_0', 'read_file', found, {parent_call_id: 'call_1'}),
  result(1, 'call_0', 'read_file', found, {parent_call_id: 'call_1', accepted: true}));
equal(cards()[1].querySelectorAll('img').length, 0, 'and not while it works');

const own = {call_id: 'call_9', func_name: 'mcp__media__find', header: 'x', needs_approval: false};
begin(own);
send({type: 'tool_result', call_id: 'call_9', name: own.func_name, output: found});
equal(root.querySelectorAll('img').length, 1, "the conversation's own look as they did");
"""
    )


def test_a_refused_step_says_that_it_was_blocked() -> None:
    """The server's line begins with its mark and the tool's name, and only that is left out."""
    _run(
        r"""
await load([]);
begin(task());
const [ran, refused] = [call(1, 'call_0', 'bash', 'echo one: two'),
  call(1, 'call_1', 'bash', '', {error: 'Blocked',
    header: "✗ Blocked: command matches dangerous pattern 'x'"})];
send(context(1000), pending([ran, refused]));
equal(lines(), ['bash $ echo one: two', "bash ✗ Blocked: command matches dangerous pattern 'x'"],
  'no command, and no word of the refusal missing');
"""
    )


def test_a_long_run_says_that_earlier_steps_are_not_shown() -> None:
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
const messages = [answer('cut', 'its call is not here')];
while (messages.length < 499) {
  const id = 'c' + messages.length;
  messages.push(calls([id, 'bash', {command: 'echo ' + id}]), answer(id, id));
}
messages.push({role: 'assistant', content: 'done'});
await network.reply(HISTORY, {messages});
equal(body().querySelectorAll('.conv-row').length, 249, 'the steps that came');
equal(lines()[0], "Earlier steps aren't shown.", 'it says that there were more');
equal(label(), 'last 249 steps', 'and so does its label');
"""
    )


def test_a_card_whose_sub_agent_was_deleted_says_so() -> None:
    """A copy of a conversation keeps its cards when the original is deleted.  The sub-agents
    went with the original."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
await network.reply(HISTORY, {error: 'Workstream not found'}, {status: 404});
equal(lines(), ['This sub-agent was deleted.'],
  'it says so, and is right about a rewind and a fork as well');
equal(openButton().hidden, true, 'and offers no tab');
equal(label(), 'steps', 'no number');
assert((await heard()).includes('was deleted'), 'and a screen reader hears it');
"""
    )


@pytest.mark.parametrize(
    "refusal",
    [
        "network.reply(HISTORY, {error: 'History temporarily unavailable'}, {status: 503})",
        "network.reply(HISTORY, {error: 'No such node', code: 'node_not_found'}, {status: 404})",
        "network.reply(HISTORY, '<html>bad gateway</html>', {status: 502})",
        "network.reply(HISTORY, 'not json')",
        "network.fail(HISTORY)",
    ],
    ids=["busy", "no-node", "gateway", "garbage", "network"],
)
def test_steps_that_could_not_be_loaded_can_be_asked_for_again(refusal: str) -> None:
    """None of these says that the sub-agent is gone."""
    _run(
        _FINISHED
        + f"const refuse = () => {refusal};\n"
        + r"""
await load(parentRows());
await show();
await refuse();
assert(textOf(body()).startsWith("The steps couldn't be loaded."), 'it says so: ' + lines());
assert((await heard()).includes("couldn't be loaded"), 'also to a screen reader');
equal(openButton().hidden, false, 'its tab may still work');
const again = body().querySelector('button');
document.activeElement = again;
again.click();
await flush();
await network.reply(HISTORY, {messages: [calls(['c1', 'bash', {command: 'echo one'}]),
  answer('c1', 'one')]});
equal(lines(), ['bash $ echo one', 'one'], 'and the second try shows them');
assert(card().contains(document.activeElement), 'the focus stays in the card');
"""
    )


def test_a_question_that_is_open_after_a_gap_can_be_answered() -> None:
    """The page was away for so long that the server has forgotten the events in between.  It
    loads the conversation again, and the server asks anew, with the same question."""
    _run(
        _FINISHED
        + r"""
await load([]);
begin(task());
const items = [call(1, 'call_0', 'bash', 'echo one', {needs_approval: true})];
send(context(1000), pending(items), ask('cycle-1', items));
send({type: 'replay_truncated', reason: 'ring_evicted'});
await clock.advance(10000);
await load(parentRows().slice(0, 2));
send(ask('cycle-1', items), {type: 'state_change', state: 'attention'}, context(1000));
equal([cards().length, root.querySelectorAll('.conv-actions').length], [1, 1], 'it asks once');
equal(lines()[0], "Earlier steps aren't shown.", 'and says what is missing');
body().querySelector('.conv-btn--approve').click();
await taken('cycle-1');
equal(posts().map(([, sent]) => [sent.cycle_id, sent.approved]), [['cycle-1', true]], 'answered');
equal(root.querySelectorAll('.conv-actions').length, 0, 'and done with');
equal(ctl.pane.sendBtn.disabled, false, 'also for the input line');
"""
    )


def test_a_card_that_is_gone_when_its_steps_arrive() -> None:
    """The transcript was rebuilt meanwhile, with a new card in it."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
const before = card();
await show();
ctl.pane.replayHistory(parentRows());
await network.reply(HISTORY, {messages: [calls(['c1', 'bash', {command: 'echo one'}])]});
equal(cards().length, 1, 'one card');
assert(card() !== before && !body().children.length, 'the new one is untouched');
assert(!(await heard()).includes('1 step'), 'and nothing is said about the old one');
"""
    )


def test_loaded_steps_take_no_part_in_the_conversation() -> None:
    """A call of the conversation can have the id of a step in an open card.  Its row and its
    output must not end up in there."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
await show();
await network.reply(HISTORY, {messages: [calls(['call_0', 'bash', {command: 'echo one'}]),
  answer('call_0', 'one')]});
ctl.pane._toolRowIndex.clear(); // it heals itself from what is on the page
send({type: 'tool_output_chunk', call_id: 'call_0', chunk: 'late'},
  {type: 'tool_result', call_id: 'call_0', name: 'task_agent', output: 'again', accepted: true,
    agent_ws_id: SUB});
equal(lines(), ['bash $ echo one', 'one'], 'the card is as it was');
equal(label(), '1 step', 'and so is its label');
"""
    )


def test_a_question_stands_in_no_other_sub_agents_card() -> None:
    """The page missed the row of a call whose id an earlier one had, on a server that numbers the
    calls of each reply from ``call_0``.  In that one's card somebody would judge the command by
    another task, and its button would lead to another tab."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
send({type: 'state_change', state: 'running'});
const other = {call_id: named(1, 'call_0', OTHER)};
const step = call(1, 'call_0', 'bash', 'echo from-D', {...other, needs_approval: true});
send(ask('cycle-1', [step], {agent_ws_id: OTHER}));
const question = root.querySelector('.conv-actions');
equal(!!question.closest('.conv-agent'), false, 'not in the card of the one that is over');
equal(textOf(question.querySelector('.conv-actions-note')), 'A sub-agent asks. Approve: this '
  + 'call. Approve all: every later bash in this conversation too.', 'and it says who asks');
send(resolved('cycle-1', [step], true), pending([step], OTHER));
equal([cards().length, body().children.length], [1, 0], 'nor do its steps go there');

begin(task('call_0', 'D: tidy up'));
equal(lines(cards()[1]), ['bash $ echo from-D'], 'they wait for the row of their own call');
equal(openButton(cards()[1]).title, 'Open the tab of this sub-agent: D: tidy up', 'under its name');
"""
    )


def test_opening_a_finished_card_keeps_the_place_in_the_transcript() -> None:
    """The steps arrive after the click.  Following new output would scroll them away."""
    _run(
        _FINISHED
        + r"""
await load(parentRows());
let told = 0;
root.addEventListener('conv-detail-open', () => { told += 1; });
await show();
equal(told, 1, 'the transcript is told that somebody reads');
await show();
equal(told, 1, 'shutting it says nothing');

begin(task('call_1'));
send(context(1000, OTHER, 'call_1'));
await show(cards()[1]);
send({type: 'tool_result', call_id: 'call_1', name: 'task_agent', output: 'done', accepted: true,
  agent_ws_id: OTHER});
await flush();
equal(network.seen(new RegExp(OTHER + '/history')).length, 1, 'an open card loads by itself');
equal(told, 1, 'and nobody asked for that, so the transcript goes on following');
"""
    )


def test_steps_that_were_missed_are_loaded_once_it_is_over() -> None:
    """The page came back in the middle of a long run and the stream had forgotten its beginning:
    the call's row is from the history, and only newer steps follow."""
    _run(
        _FINISHED
        + r"""
await load(parentRows().slice(0, 2));
send({type: 'state_change', state: 'running'}, context(5000));
equal(label(), 'steps', 'nobody knows how many there were');
send(pending([call(7, 'call_0', 'bash', 'echo seven'), call(7, 'call_1', 'bash', 'echo on')]));
equal(lines()[0], "Earlier steps aren't shown.", 'it says what is missing');
equal(label(), 'last 2 steps', 'a note is no step');
send(result(7, 'call_0', 'bash', 'seven'));
await show();
finish();
await flush();
await network.reply(HISTORY, {messages: [
  {role: 'user', content: PROMPT},
  calls(['call_0', 'bash', {command: 'echo one'}]), answer('call_0', 'one'),
  calls(['call_0', 'bash', {command: 'echo seven'}]), answer('call_0', 'seven')]});
equal(lines(), ['bash $ echo one', 'one', 'bash $ echo seven', 'seven'],
  'all of them, because the card was open');
equal(label(), '2 steps', 'and their number');
"""
    )
