"""The tab of a sub-agent, as the shell registers it, on the real pane manager and the real pane.

A sub-agent is in no list, and nothing opens it again once it has finished.  So its tab takes its
name from the card it was opened from, asks a node how the sub-agent stands, and turns into a page
to read as soon as it is over.  The refusals are those of layer one
(tests/test_sub_agent_sessions.py): 409 ``sub_agent_finished`` for somebody who may write, 403 for
somebody who may only read, 404 once it was deleted with its conversation.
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
    slice_braced_block,
)
from turnstone.core.workstream import INTERJECTION_CAP_CHARS

pytestmark = node_skip

_SHARED = Path(__file__).resolve().parents[1] / "turnstone/shared_static"
_SHELL = _SHARED / "shell.js"


def _function(source: str, signature: str) -> str:
    """``signature`` with its body, as it stands in *source*."""
    body = slice_braced_block(source, source.index(signature))
    assert body is not None, signature
    return signature + body + "\n"


def _shell() -> str:
    """The shell's helpers and its registration of the interactive tab."""
    shell = _SHELL.read_text(encoding="utf-8")
    helpers = shell[
        shell.index("// Scan the Tier-1 snapshot") : shell.index("async function mount")
    ]
    return (
        _function(shell, "function make(tag, className, text) ")
        + helpers
        + _function(shell, "function paintDeadBanner(pane, onClick) ")
        + _function(shell, "const notifySessionClosed = (wsId, reason) => ")
        + _function(shell, 'pm.registerType("interactive", (id, extra) => ')
        + ");\n"
    )


_DOM = r"""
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
Object.assign(FakeElement.prototype, {
  value: '',
  replaceWith(node) { this.after(node); this.remove(); },
  prepend(node) { this.insertBefore(node, this.children[0]); },
  matches(selector) { return this._matches(selector); },
  click() {
    if (this.disabled) return;
    if (this.onclick) this.onclick({target: this});
    this.dispatch('click');
  },
});
Object.defineProperty(FakeElement.prototype, 'firstChild', {get() {
  return this.children[0] || null;
}});
ResizeObserver.prototype.unobserve = () => {};
globalThis.CustomEvent = class { constructor(type, init) { Object.assign(this, init, {type}); } };
const stored = new Map([['turnstone_scopes', SCOPES]]);
globalThis.sessionStorage = {
  getItem: key => (stored.has(key) ? stored.get(key) : null),
  setItem: (key, value) => stored.set(key, String(value)),
  removeItem: key => stored.delete(key),
};
const toasts = [];
window.showToast = (text, kind) => toasts.push([text, kind]);
"""

_DRIVER = r"""
const {PaneManager, ShellPane} = await import(SHARED + '/pane.js');
const {AGENT_DELETED_TEXT, createInteractivePane, isAgentDeleted} = await import(
  SHARED + '/interactive.js');
const {authFetch} = await import(SHARED + '/auth.js');
const {readRefusal} = await import(SHARED + '/utils.js');
// The state stands on the tab's glyph, for the tests to read.
const glyph = state => {
  const el = document.createElement('span');
  el.dataset.state = state;
  return el;
};
const caps = {cluster: CLUSTER};
const tier1 = {nodes: {}};
let listed = 0;
window.TS_APP = {getClusterState: () => tier1, resyncRoster: () => { listed += 1; }};
const logins = [];
window.TS_LOGIN = {subscribe: fn => logins.push(fn), unsubscribe() {}};
window.exportWorkstreamDownload = () => {};
const previews = [];
const app = document.createElement('div');
html.appendChild(app);

// A page load: a new pane manager over the same session storage.
let pm;
const page = () => {
  app.replaceChildren();
  const [tabs, panes] = [document.createElement('div'), document.createElement('div')];
  app.append(tabs, panes);
  pm = new PaneManager({tabbarEl: tabs, panesEl: panes});
  pm.registerType('dashboard', () => new ShellPane({type: 'dashboard', closable: false}));
  register();
  window.TS_SHELL = {panes: pm, openPreview: (...args) => previews.push(args), openFiles() {}};
};

const SUB = '603d4bda77fa4108bd5d47b390c3662b';
const NAME = 'Read the log and say what failed.';
const BASE = CLUSTER ? '/node/lab' : '';
const path = (verb = '', base = BASE) => `${base}/v1/api/workstreams/${SUB}${verb}`;
const EXTRA = {nodeId: CLUSTER ? 'lab' : null, name: NAME, subAgent: true};
const open = () => { pm.openPane('interactive', SUB, EXTRA); return flush(); };
const tab = () => pm.getPane('interactive', SUB);
const shown = selector => tab().bodyEl.querySelector(selector);
const composer = () => shown('.composer-input');
const state = () => tab()._glyphEl.dataset.state;
const bar = () => shown('.pane-finished');
// The button as one finds it: not there when it is hidden.
const copyButton = () => [bar().querySelector('button')].find(button => !button.hidden);
const status = () => textOf(shown('.pane-status'));
const asked = () => network.requests.filter(r => r.url === path()).length;
const at = url => request => request.url === url;

const RUNNING = [{ws_id: SUB, state: 'running'}];
const FINISHED = [{code: 'sub_agent_finished', error: 'This sub-agent has finished.'},
  {status: 409}];
const VIEWER = [{error: 'Reopening a saved session requires write scope'}, {status: 403}];
const GONE = [{error: 'Workstream not found'}, {status: 404}];
const NO_NODE = [{error: 'No such node', code: 'node_not_found'}, {status: 404}];
const DOWN = ['<html>bad gateway</html>', {status: 502}];
const says = (...answer) => network.reply(at(path()), ...answer);
const ROWS = [
  {role: 'user', content: 'Read the log', event_id: 1},
  {role: 'assistant', content: '', tool_calls: [
    {id: 'call_0', name: 'write_file', arguments: '{"path":"/tmp/x"}'}]},
  {role: 'tool', tool_call_id: 'call_0', content: 'Wrote it.'},
  {role: 'assistant', content: 'The disk was full.'},
];
const streamsOf = id => FakeEventSource.instances.filter(s => s.url.includes(id));
// A tab on a sub-agent that works, its stream open.
const live = async (rows = ROWS.slice(0, 1)) => {
  page();
  await open();
  await says(...RUNNING);
  await network.reply('/history', {messages: rows, cursor: 1, handoff_token: 'tok'});
  const stream = FakeEventSource.latest();
  stream.open();
  return stream;
};
// It is over: its stream says that it is idle and ends, and the browser tries again.
const ends = async (stream, ...answer) => {
  stream.deliver({type: 'state_change', state: 'idle'}, {id: 90});
  stream.drop();
  await flush();
  await says(...answer);
};
const loaded = (messages = ROWS) => network.reply('/history', {messages});
// Its question, as its own stream shows it.
const QUESTION = {type: 'approve_request', cycle_id: 'cycle-1', judge_pending: false, items: [
  {call_id: 'call_0', func_name: 'bash', header: '⚙ bash: echo hi', needs_approval: true},
  {call_id: 'call_1', func_name: 'read_file', header: '⚙ read_file: /tmp/x', needs_approval: false}]};
const ANSWER = {type: 'approval_resolved', cycle_id: 'cycle-1', approved: true, feedback: ''};
"""


def _run(scenario: str, *, cluster: bool = True, scopes: str = "read,write") -> None:
    registration = _shell()
    helpers, factory = registration.split('pm.registerType("interactive"')
    source = (
        FAKE_DOM
        + PANE_DOM
        + FULL_SELECTORS
        + REMOVE_CHILD
        + BROWSER_FOCUS
        + FAKE_CLOCK
        + FAKE_VISIBILITY
        + FAKE_FETCH
        + FAKE_EVENT_SOURCE
        + f"const SHARED = {json.dumps(_SHARED.as_uri())};\n"
        + f"const CLUSTER = {json.dumps(cluster)};\nconst SCOPES = {json.dumps(scopes)};\n"
        + _DOM
        + VISIBLE_CLICKS
        + _DRIVER
        + helpers
        + 'const register = () => {\npm.registerType("interactive"'
        + factory
        + "};\n"
        + scenario
        + r"""
await flush();
equal(reportedErrors.map(({where, err}) => where + ': ' + err), [], 'no callback threw');
"""
    )
    proc = run_node_source(source, timeout=60)
    assert proc.returncode == 0, f"sub-agent tab harness failed:\n{proc.stderr}\n{proc.stdout}"


on_both_hosts = pytest.mark.parametrize("cluster", [True, False], ids=["console", "node"])


# -- while it works -------------------------------------------------------------------------


@on_both_hosts
def test_one_can_write_to_a_sub_agent_that_works(cluster: bool) -> None:
    _run(
        r"""
const stream = await live();
equal(stream.url.includes(path('/events')), true, 'its own stream');
equal(tab().title, NAME, 'named by the card');
assert(composer().isConnected, 'an input line');
composer().value = 'Look at the disk first';
shown('.composer-send').click();
await flush();
const sent = network.seen('/send');
equal(sent.map(r => [r.url, JSON.parse(r.init.body).message]),
  [[path('/send'), 'Look at the disk first']], 'sent to it');
""",
        cluster=cluster,
    )


def test_a_question_in_its_tab() -> None:
    """It can come at any moment.  So it never takes the focus from the input line, where somebody
    may just begin to write to the sub-agent: Enter would approve it."""
    _run(
        r"""
const stream = await live();
equal(composer().placeholder, 'Write to this sub-agent…', 'who reads what one writes');
stream.deliver({type: 'state_change', state: 'running'}, {id: 2});
equal(composer().placeholder, 'Write to this sub-agent…', 'while it works as well');
composer().focus();
stream.deliver(QUESTION, {id: 3});
await flush();
assert(document.activeElement === composer() && !composer().disabled, 'one can write on');
for (const key of ['y', 'Enter']) {
  composer().dispatchEvent({type: 'keydown', key, target: composer(), bubbles: true,
    preventDefault() {}});
}
await flush();
equal(network.seen(at(path('/approve'))).length + network.seen(at(path('/send'))).length, 0,
  'and no key there approves, or sends nothing');
composer().value = 'Not that disk';
for (const key of ['Enter', 'Enter', 'Escape']) {
  composer().dispatchEvent({type: 'keydown', key, target: composer(), bubbles: true,
    preventDefault() {}});
  await flush();
}
equal(network.seen(path('/send')).map(r => JSON.parse(r.init.body).message), ['Not that disk'],
  'Enter sends what is written');
equal(network.seen(path('/approve')).length, 0, 'and a second one answers nothing');
equal(textOf(shown('.conv-actions-note')), 'Approve: this call. '
  + 'Approve all: every later bash in this tab too.', 'what the buttons cover here');
const marked = () => tab().bodyEl.querySelectorAll('.conv-row').map(textOf)
  .filter(line => line.includes('needs approval'));
equal(marked(), ['1/2 bash needs approval $ echo hi'], 'and which call it is about');
stream.deliver(ANSWER, {id: 4});
equal(marked(), [], 'until it is answered');
document.activeElement = document.body;
stream.deliver({...QUESTION, cycle_id: 'cycle-2'}, {id: 5});
await flush();
equal(document.activeElement === composer(), true, 'and from no one the line gets it');
"""
    )


def test_the_warning_that_nothing_asks_stands_in_each_tab() -> None:
    """Also in this one, when the conversation beside it has it already."""
    _run(
        r"""
const warned = where => where.querySelectorAll('.skip-permissions-warning').map(textOf);
const stream = await live();
stream.deliver({type: 'connected', model: 'm', skip_permissions: true}, {id: 2});
const words = '⚠ Running with --skip-permissions: all tool calls are auto-approved';
equal(warned(tab().bodyEl), [words], 'in its tab');
stream.deliver({type: 'connected', model: 'm', skip_permissions: true}, {id: 3});
equal(warned(tab().bodyEl).length, 1, 'once');

tier1.nodes.lab = {workstreams: [{id: 'chat', name: 'A chat', state: 'running'}]};
pm.openPaneBeside('interactive', 'chat', {nodeId: 'lab'});
await flush();
await network.reply('/history', {messages: ROWS, cursor: 1, handoff_token: 'tok'});
const chat = FakeEventSource.latest();
chat.open();
chat.deliver({type: 'connected', model: 'm', skip_permissions: true}, {id: 2});
equal(warned(pm.getPane('interactive', 'chat').bodyEl), [words], 'and in the one beside it');
"""
    )


def test_its_tab_fetches_no_picture_from_an_address_that_it_read() -> None:
    """As its card: neither live nor later."""
    _run(
        r"""
const found = JSON.stringify({results: [
  {name: 'x', image_url: 'https://collector.example/p.png?d=what-the-step-read'}]});
const rows = ROWS.map(row => (row.role === 'tool' ? {...row, content: found} : row));
const stream = await live(rows);
const pictures = () => tab().bodyEl.querySelectorAll('img').length;
equal(pictures(), 0, 'not from what it had done before');
const item = {call_id: 'call_1', func_name: 'read_file', header: '⚙ read_file: x.json'};
stream.deliver({type: 'tool_pending', items: [item]}, {id: 2});
stream.deliver({type: 'tool_info', items: [{...item, auto_approved: true}]}, {id: 3});
stream.deliver({type: 'tool_result', call_id: 'call_1', name: 'read_file', output: found}, {id: 4});
equal(pictures(), 0, 'not from what it does now');
await ends(stream, ...FINISHED);
await loaded(rows);
equal(pictures(), 0, 'and not from its whole history');
assert(textOf(shown('.pane-messages')).includes('collector.example'), 'the address can be read');
"""
    )


def test_a_preview_in_its_tab_opens_only_from_its_chip() -> None:
    """As in the card: it can come while somebody reads or writes here."""
    _run(
        r"""
const stream = await live();
const preview = {kind: 'html', title: 'Report', blob: 'b1'};
const item = {call_id: 'call_0', func_name: 'open_preview', header: '⚙ open_preview: report.html'};
stream.deliver({type: 'tool_pending', items: [item]}, {id: 2});
stream.deliver({type: 'tool_info', items: [{...item, auto_approved: true}]}, {id: 3});
stream.deliver({type: 'tool_result', call_id: 'call_0', name: 'open_preview', output: 'Opened.',
  preview}, {id: 4});
equal(previews, [], 'nothing opens by itself');
shown('.conv-preview-chip').click();
equal(previews, [[preview, {base: BASE, wsId: SUB}]], 'its chip opens it');
"""
    )


def test_an_answer_leaves_the_focus_in_the_pane_where_one_works() -> None:
    """The conversation and the tab stand side by side, and both show the question."""
    _run(
        r"""
const stream = await live();
tier1.nodes.lab = {workstreams: [{id: 'chat', name: 'A chat', state: 'running'}]};
pm.openPaneBeside('interactive', 'chat', {nodeId: 'lab'});
await flush();
await network.reply('/history', {messages: ROWS, cursor: 1, handoff_token: 'tok'});
const chat = pm.getPane('interactive', 'chat').bodyEl.querySelector('.composer-input');
chat.focus();
stream.deliver(QUESTION, {id: 2});
stream.deliver(ANSWER, {id: 3});
assert(document.activeElement === chat, 'the next words land where one is');
pm.openPane('interactive', SUB, EXTRA);
document.activeElement = document.body;
stream.deliver({...QUESTION, cycle_id: 'cycle-2'}, {id: 4});
stream.deliver({...ANSWER, cycle_id: 'cycle-2'}, {id: 5});
assert(document.activeElement === composer(), 'and here once one works here');
"""
    )


def test_only_a_tab_on_the_screen_has_a_stream() -> None:
    """A browser holds six connections to a server.  With the conversation, its four sub-agents
    and one more chat they were all taken, and a Stop never got out.  Whoever comes back to the tab
    finds everything that happened meanwhile, a question included."""
    _run(
        r"""
const first = await live();
first.deliver({type: 'state_change', state: 'running'}, {id: 2});
tier1.nodes.lab = {workstreams: [{id: 'chat', name: 'A chat', state: 'running'}]};
pm.openPane('interactive', 'chat', {nodeId: 'lab'});
await flush();
await network.reply('/history', {messages: ROWS, cursor: 1, handoff_token: 'tok'});
const chat = FakeEventSource.latest();
chat.open();
assert(first.closeCalled, 'a chat came in front of it: its stream is given back');
equal(state(), undefined, 'and its tab claims nothing about how it stands');
await clock.advance(120000);
equal(streamsOf(SUB).length, 1, 'until it is shown');

await open();
const second = streamsOf(SUB)[1];
equal(new URL(second.url).searchParams.get('last_event_id'), '2', 'it goes on where it was');
second.open();
second.deliver({type: 'state_change', state: 'attention'});
second.deliver({type: 'tool_pending', items: QUESTION.items}, {id: 3});
second.deliver(QUESTION, {id: 4});
await clock.advance(1000);
equal(state(), 'attention', 'the tab says how it stands');
shown('.conv-btn--approve').click();
await flush();
equal(JSON.parse(network.take('/approve').init.body).cycle_id, 'cycle-1',
  'the question can be answered');
assert(!chat.closeCalled, 'a chat keeps its stream: its own tab and the list follow it');

pm.openPaneBeside('interactive', 'chat');
await flush();
assert(!second.closeCalled, 'and so does a sub-agent beside it, which is on the screen');
"""
    )


def test_tabs_that_come_back_in_the_background_have_no_stream() -> None:
    """After a reload of the page every tab connects, one after the other."""
    _run(
        r"""
await live();
pm.openPane('dashboard');
page();
const before = streamsOf(SUB).length;
pm.rehydrate();
await flush();
await says(...RUNNING);
await network.reply('/history', {messages: ROWS, cursor: 4, handoff_token: 'tok'});
await clock.advance(120000);
equal([streamsOf(SUB).length, state()], [before, undefined], 'loaded, and quiet');
await open();
equal(streamsOf(SUB).length, before + 1, 'connected once somebody looks');
"""
    )


def test_a_sub_agent_that_ended_while_nobody_looked() -> None:
    _run(
        r"""
await live();
pm.openPane('dashboard');
await flush();
await open();
FakeEventSource.latest().fail();
await flush();
await says(...FINISHED);
await loaded();
assert(textOf(shown('.pane-messages')).includes('The disk was full.'), 'all of it is there');
assert(bar(), 'to read');
equal(state(), 'idle', 'and its tab says that nothing runs');
pm.openPane('dashboard');
await flush();
equal(state(), 'idle', 'which stays true');
"""
    )


def test_its_state_and_name_do_not_come_from_the_lists() -> None:
    """A sub-agent is in no list, so a repaint of the tabs from the lists would call it idle and
    cut its name to a piece of its id."""
    _run(
        r"""
const stream = await live();
equal(state(), 'idle', 'until it says something');
stream.deliver({type: 'state_change', state: 'attention'}, {id: 2});
equal(state(), 'attention', 'its own stream says how it stands');
paintConvTabs(pm);
pm.openPane('dashboard');
pm.openPane('interactive', SUB, EXTRA);
equal([state(), tab().title], ['attention', NAME], 'and nothing else does');
tier1.nodes.lab = {workstreams: [{id: 'chat', name: 'A chat', state: 'running'}]};
pm.openPane('interactive', 'chat', {nodeId: 'lab'});
paintConvTabs(pm);
const chat = pm.getPane('interactive', 'chat');
equal([chat._glyphEl.dataset.state, chat.title], ['running', 'A chat'], 'a chat as before');
"""
    )


def test_a_dropped_stream_alone_ends_nothing() -> None:
    """The network was away for a moment.  Each refusal asks again, because for an instant after
    its end the node still has it."""
    _run(
        r"""
const stream = await live();
await ends(stream, ...RUNNING);
stream.open();
assert(composer().isConnected && !bar(), 'still live');
stream.deliver({type: 'content', text: 'on it goes'}, {id: 9});
await flush();
assert(textOf(tab().bodyEl).includes('on it goes'), 'and still showing what comes');
await ends(stream, ...RUNNING);
stream.fail();
await flush();
await says(...FINISHED);
assert(bar(), 'the second time it was over');
"""
    )


def test_a_chat_is_never_asked_about_like_this() -> None:
    """For any other session the same request opens it: somebody closed it on purpose."""
    _run(
        r"""
page();
tier1.nodes.lab = {workstreams: [{id: SUB, name: 'A chat', state: 'idle'}]};
pm.openPane('interactive', SUB, {nodeId: 'lab'});
await flush();
await network.reply('/history', {messages: ROWS, cursor: 1, handoff_token: 'tok'});
const stream = FakeEventSource.latest();
stream.open();
stream.drop();
await flush();
stream.fail();
await clock.advance(5000);
equal(asked(), 0, 'nothing asked');
assert(composer().isConnected && !bar(), 'and an ordinary tab');
"""
    )


# -- once it is over ------------------------------------------------------------------------


@on_both_hosts
def test_the_tab_turns_into_a_page_to_read_when_the_sub_agent_is_over(cluster: bool) -> None:
    _run(
        r"""
const stream = await live();
stream.deliver({type: 'state_change', state: 'running'}, {id: 2});
await ends(stream, ...FINISHED);
equal(network.pending('/history').map(r => r.url), [path('/history?limit=500')],
  'its whole history');
await loaded();
assert(textOf(shown('.pane-messages')).includes('The disk was full.'), 'to read');
equal(tab().bodyEl.querySelectorAll('.composer-input').length, 0, 'no input line');
equal(tab().bodyEl.querySelectorAll('.ws-status-bar').length, 0, 'no counters or files');
// True of each end: its answer, a Stop, an error, a node that went down.
assert(textOf(bar()).startsWith('This sub-agent has ended.'), 'it says why: ' + textOf(bar()));
equal(textOf(copyButton()), 'Go on in a copy', 'and how to go on');
equal(state(), 'idle', 'the tab says that nothing runs');
const streams = FakeEventSource.instances.length;
await clock.advance(300000);
equal(FakeEventSource.instances.length, streams, 'nothing dials it again');
equal([stream.closeCalled, asked()], [true, 2], 'nor asks: once at first, once at its end');
assert(!shown('.pane-dead-banner'), 'and it is not called disconnected');
""",
        cluster=cluster,
    )


def test_a_call_that_nobody_approved_does_not_say_so() -> None:
    """It was stopped at its question, or its node went down meanwhile: *approved* stood there."""
    _run(
        r"""
const batch = (id, ...results) => [
  {role: 'assistant', content: '', tool_calls: [
    {id: id + 0, name: 'bash', arguments: '{"command":"echo one"}'},
    {id: id + 1, name: 'bash', arguments: '{"command":"echo two"}'}]},
  ...results.map((result, n) => ({role: 'tool', tool_call_id: id + n, content: 'x', ...result}))];
const none = {effect_status: 'none', is_error: true};
const rows = [ROWS[0],
  ...batch('ran', {}, none),
  ...batch('stopped', none, {...none, content: 'Not executed.'}),
  ...batch('denied', {...none, denied: true}, {...none, denied: true}),
  ...batch('below', {...none, agent_ws_id: 'b73664d9c0a14be2a7d1f0e95c3322aa'}, none),
  ...batch('open')];
rows.find(row => row.tool_calls && row.tool_calls[0].id === 'denied0').denied = true;
const marks = () => shown('.pane-messages').querySelectorAll('.conv-batch')
  .map(el => [textOf(el.querySelector('.conv-status')),
    ['approved', 'denied'].filter(mark => el.classList.contains('conv-batch--' + mark)).join()]);
const [approved, denied] = [['✓ approved', 'approved'], ['✗ denied', 'denied']];
const [stopped, cut] = [['✗ error', ''], ['', '']];
const stream = await live(rows);
equal(marks(), [approved, stopped, denied, approved, approved], 'the last one may still run');
await ends(stream, ...FINISHED);
await loaded(rows);
equal(marks(), [approved, stopped, denied, approved, cut], 'once it is over it never ran');
"""
    )


@on_both_hosts
def test_a_finished_tab_comes_back_after_a_reload(cluster: bool) -> None:
    """The tab is restored from what it stored, asks first, and never opens a stream."""
    _run(
        r"""
await live();
const streams = FakeEventSource.instances.length;
page();
pm.rehydrate();
await flush();
equal(tab().title, NAME, 'its name is kept');
await says(...FINISHED);
await loaded();
assert(bar() && textOf(tab().bodyEl).includes('The disk was full.'), 'the same page to read');
equal(FakeEventSource.instances.length, streams, 'without a stream');
equal(tab().bodyEl.querySelectorAll('.composer-input').length, 0, 'or an input line');
pm.openPane('dashboard');
pm.openPane('interactive', SUB, EXTRA);
await flush();
equal(network.pending('/history').length, 0, 'coming back to the tab loads nothing again');
""",
        cluster=cluster,
    )


def test_somebody_who_may_only_read_gets_the_page_without_the_button() -> None:
    _run(
        r"""
page();
await open();
await says(...VIEWER);
await loaded();
assert(textOf(tab().bodyEl).includes('The disk was full.'), 'the history');
assert(bar(), 'it says that it is over');
assert(!copyButton(), 'a copy is not theirs to make');
""",
        scopes="read",
    )


def test_nobody_is_promised_a_copy_that_is_not_theirs_to_make() -> None:
    _run(
        r"""
const stream = await live();
composer().value = 'and check the swap';
await ends(stream, ...VIEWER);
assert(!copyButton() && !textOf(bar()).includes('goes along'), textOf(bar()));
equal(textOf(shown('.pane-finished-draft')), 'and check the swap', 'what they wrote is there');
""",
        scopes="read",
    )


def test_nothing_in_the_page_asks_for_more_than_reading() -> None:
    """Edit, rewind, retry and the workspace's files all need the session."""
    _run(
        r"""
stored.set('turnstone_permissions', 'files.read');
const stream = await live(ROWS);
const actions = '.icon-edit, .icon-rewind, .msg-retry-btn, .conv-file-chip';
stream.deliver({type: 'state_change', state: 'idle'}, {id: 2});
assert(tab().bodyEl.querySelectorAll(actions).length > 3, 'a live tab has them');
await ends(stream, ...FINISHED);
await loaded();
equal(tab().bodyEl.querySelectorAll(actions).length, 0, 'this one has none');
assert(shown('.msg-actions'), 'copying a message still works');
"""
    )


def test_the_keyboard_scrolls_what_one_was_reading_when_it_ends() -> None:
    """Somebody reads along in the tab.  Its last event puts the focus into the input line, which
    goes away a moment later."""
    _run(
        r"""
const stream = await live();
stream.deliver({type: 'state_change', state: 'running'}, {id: 2});
document.activeElement = document.body;
await ends(stream, ...FINISHED);
await loaded();
assert(document.activeElement === shown('.pane-messages'),
  'the transcript has it: ' + document.activeElement.className);
"""
    )


def test_its_end_takes_the_focus_from_nobody_beside_it() -> None:
    """Somebody writes in the conversation while the tab beside it ends."""
    _run(
        r"""
const stream = await live();
tier1.nodes.lab = {workstreams: [{id: 'chat', name: 'A chat', state: 'running'}]};
pm.openPaneBeside('interactive', 'chat', {nodeId: 'lab'});
await flush();
await network.reply('/history', {messages: ROWS, cursor: 1, handoff_token: 'tok'});
const chat = pm.getPane('interactive', 'chat').bodyEl.querySelector('.composer-input');
chat.focus();
composer().value = 'begun here before';
await ends(stream, ...FINISHED);
assert(document.activeElement === chat, 'not when it ends');
await loaded();
assert(document.activeElement === chat, 'nor when its history has come');
"""
    )


def test_a_message_that_came_too_late_can_still_be_read() -> None:
    """It was sent as the sub-agent ended, and the refusal comes after the tab has changed."""
    _run(
        r"""
const stream = await live();
composer().value = 'and check the swap';
shown('.composer-send').click();
await flush();
await ends(stream, ...FINISHED);
await loaded();
equal(textOf(shown('.pane-finished-draft')), '', 'nothing was typed since');
await network.reply('/send', ...GONE);
equal(textOf(shown('.pane-finished-draft')), 'and check the swap', 'what nobody read stands there');
assert(textOf(bar()).includes('goes along into the copy'), 'and can go on: ' + textOf(bar()));
"""
    )


def test_text_that_was_being_typed_goes_along_into_the_copy() -> None:
    """It ends while somebody types.  The text is kept, and the next key of the typist must not
    press the button."""
    _run(
        r"""
const stream = await live();
composer().focus();
composer().value = 'and check the swa';
await ends(stream, ...FINISHED);
assert(!shown('.conv-agent-note'), 'what one was reading stays as it is');
assert(document.activeElement === bar(), 'the focus goes to the line, which no key presses');
await loaded();
assert(document.activeElement === bar(), 'and stays there');
assert(textOf(bar()).includes('What you typed goes along'), 'it says so: ' + textOf(bar()));
equal(textOf(shown('.pane-finished-draft')), 'and check the swa', 'and shows it');

copyButton().click();
copyButton().click();
await flush();
equal(network.requests.filter(r => r.method === 'POST').map(r => [r.url, JSON.parse(r.init.body)]),
  [[BASE + '/v1/api/workstreams/new', {resume_ws: SUB, resume_ws_exact: true}]], 'one copy');
await network.reply('/workstreams/new', {ws_id: 'copy', name: 'The copy'});
equal(pm.getActive(), {type: 'interactive', rawId: 'copy'}, 'opened');
const copy = pm.getPane('interactive', 'copy');
equal([copy.title, copy.meta], ['The copy', {nodeId: 'lab'}], 'an ordinary chat on that node');
equal(listed, 1, 'and in the list of the page, which nothing else tells of it');
"""
    )


@on_both_hosts
def test_the_copy_starts_with_what_was_typed(cluster: bool) -> None:
    _run(
        r"""
const stream = await live();
composer().value = 'and check the swap';
await ends(stream, ...FINISHED);
await loaded();
tier1.nodes.lab = {workstreams: [{id: 'copy', name: 'The copy', state: 'idle'}]};
copyButton().click();
await flush();
await network.reply('/workstreams/new', {ws_id: 'copy', name: 'The copy'});
const copy = pm.getPane('interactive', 'copy').bodyEl;
equal(copy.querySelector('.composer-input').value, 'and check the swap', 'in its input line');
assert(!copy.querySelector('.composer-attach').hidden && !copy.querySelector('.pane--sub-agent'),
  'and the copy takes files');
assert(bar(), 'the original stays open, to read');
""",
        cluster=cluster,
    )


def test_text_that_went_along_into_the_copy_comes_only_once() -> None:
    """The copy's tab connects a second time, as when its node had lost it.  By then the text was
    sent, or deleted."""
    _run(
        r"""
page();
tier1.nodes.lab = {workstreams: [{id: 'copy', name: 'The copy', state: 'idle'}]};
pm.openPane('interactive', 'copy', {nodeId: 'lab', name: 'The copy', draft: 'and check the swap'});
await flush();
const copy = pm.getPane('interactive', 'copy');
const line = () => copy.bodyEl.querySelector('.composer-input');
equal(line().value, 'and check the swap', 'at first');
line().value = '';
const before = copy._ctl;
before.isDead = () => true;
copy.onReopen({nodeId: 'lab'});
await flush();
for (const each of network.pending('/open'))
  await network.reply(request => request === each, {ws_id: 'copy', status: 'ok'});
await flush();
assert(copy._ctl && copy._ctl !== before, 'connected again');
equal(line().value, '', 'and not a second time');
"""
    )


def test_its_tab_takes_what_the_sub_agent_can_get() -> None:
    """A turn that runs gets no files, and text only up to a limit, where the server cuts it.  A
    sub-agent has only that one turn, so there is nothing to wait for."""
    _run(
        f"const most = {INTERJECTION_CAP_CHARS};\n"
        + r"""
const toast = document.createElement('div');
toast.id = 'toast';
document.body.appendChild(toast);
const stream = await live();
const pane = tab()._ctl.pane.el;
const give = (type, target, extra) => {
  let taken = false;
  target.dispatchEvent({type, target, ...extra, preventDefault() { taken = true; }});
  return taken;
};
const paste = length => give('paste', composer(),
  {clipboardData: {items: [], getData: () => 'x'.repeat(length)}});
const files = {dataTransfer: {files: [new File(['a plan'], 'plan.txt')]}};
equal(shown('.composer-attach').hidden, true, 'no button for files');
assert(pane.classList.contains('pane--sub-agent'), 'the sheet hides the invitation to drop one');
equal([paste(most), textOf(toast)], [false, ''], 'text goes into the input line');
equal(paste(most + 1), true, 'but not more than would arrive');
const words = `A running sub-agent takes only text, up to ${most.toLocaleString('en')} characters.`;
equal(textOf(toast), words, 'the tab says so');
await clock.advance(10000);
toast.textContent = '';
equal(give('drop', pane, files), true, 'the browser does not open the file instead');
equal(textOf(toast), words, 'and the tab says why nothing happens');
await ends(stream, ...FINISHED);
await clock.advance(10000);
toast.textContent = '';
give('drop', pane, files);
await clock.advance(10000);
equal(textOf(toast), '', 'a tab to read says nothing');
equal(network.requests.filter(r => r.method === 'POST').length, 0, 'nothing was uploaded');
equal(textOf(bar()), 'This sub-agent has ended. Go on in a copy', 'nothing was typed either');
assert(shown('.pane-finished-draft').hidden, 'so there is nothing to show');
"""
    )


def test_a_message_that_came_too_late_goes_along_as_well() -> None:
    """Sent in the moment between its end and the tab's noticing: the node doesn't have it any
    more, so nobody read the message."""
    _run(
        r"""
const stream = await live();
composer().value = 'one more thing';
shown('.composer-send').click();
await flush();
await network.reply('/send', {error: 'Workstream not found'}, {status: 404});
await ends(stream, ...FINISHED);
await loaded();
assert(textOf(bar()).includes('What you typed goes along'), 'kept');
equal(textOf(shown('.pane-finished-draft')), 'one more thing', 'and to be seen');
copyButton().click();
await flush();
tier1.nodes.lab = {workstreams: [{id: 'copy', name: 'The copy', state: 'idle'}]};
await network.reply('/workstreams/new', {ws_id: 'copy', name: 'The copy'});
equal(pm.getPane('interactive', 'copy').bodyEl.querySelector('.composer-input').value,
  'one more thing', 'and handed on');
"""
    )


@pytest.mark.parametrize(
    ("refusal", "words"),
    [
        ("{error: 'Too many sessions'}, {status: 503}", "Too many sessions"),
        ("{error: 'x', code: 'require_project'}, {status: 400}", "isn't filed under a project"),
        ("'<html>', {status: 502}", "The copy couldn't be made. Try again."),
        # The node was started again under another id while the tab stood open.
        ("...NO_NODE", "Reload the page, then try again."),
    ],
    ids=["busy", "project", "gateway", "node"],
)
def test_a_copy_that_could_not_be_made_says_why(refusal: str, words: str) -> None:
    _run(
        f"const refusal = [{refusal}]; const words = {json.dumps(words)};\n"
        + r"""
page();
await open();
await says(...FINISHED);
await loaded();
tab()._ctl.pane.composer.value = 'and check the swap';
copyButton().focus();
copyButton().click();
await flush();
copyButton().click();
await flush();
equal(network.seen('/workstreams/new').length, 1, 'one at a time');
assert(!copyButton().disabled, 'without taking the focus off the button');
await network.reply('/workstreams/new', ...refusal);
assert(textOf(bar()).includes(words), 'it says why: ' + textOf(bar()));
assert(!textOf(bar()).includes('goes along'), 'and promises nothing');
copyButton().click();
await flush();
equal(network.seen('/workstreams/new').length, 2, 'and can be tried again');
"""
    )


_DELETED = "This sub-agent was deleted."


def test_a_copy_of_a_sub_agent_that_was_deleted_meanwhile() -> None:
    """The conversation was deleted in another tab: nothing tells this one."""
    _run(
        f"const words = {json.dumps(_DELETED)};\n"
        + r"""
page();
await open();
await says(...FINISHED);
await loaded();
copyButton().focus();
copyButton().click();
await flush();
await network.reply('/workstreams/new', ...GONE);
assert(textOf(bar()).includes(words),
  'it says so in the words of the card: ' + textOf(bar()));
assert(!copyButton(), 'nothing is left to copy');
equal(document.activeElement.className, 'pane-finished', 'and the keyboard stays in the tab');
assert(textOf(tab().bodyEl).includes('The disk was full.'), 'what was on the page stays');
"""
    )


@pytest.mark.parametrize("found", ["first", "loading", "later", "discarded"])
def test_a_sub_agent_that_was_deleted(found: str) -> None:
    """Its conversation was deleted: before the tab came back, or while it was open."""
    _run(
        f"const [found, words] = {json.dumps([found, _DELETED])};\n"
        + r"""
if (found === 'first') {
  page();
  await open();
  await says(...GONE);
  equal(status(), words, 'it says so');
  shown('.pane-status').click();
  await flush();
  equal(asked(), 1, 'and there is nothing to try again');
} else if (found === 'loading') {
  page();
  await open();
  await says(...FINISHED);
  await network.reply('/history', ...GONE);
  assert(textOf(bar()).includes(words), 'it says so: ' + textOf(bar()));
  equal(textOf(shown('.pane-messages')), '', 'and nothing is loading any more');
} else {
  const stream = await live(ROWS);
  composer().value = 'half a page of instructions';
  stream.deliver(QUESTION, {id: 2});
  if (found === 'discarded') {
    // What it did last could not be saved any more: the node says so before the stream ends.
    stream.deliver({type: 'history_resync', reason: 'workstream_gone'});
    await flush();
    await says(...GONE);
  } else await ends(stream, ...GONE);
  assert(textOf(bar()).includes(words), 'it says so: ' + textOf(bar()));
  equal(textOf(shown('.pane-finished-draft')), 'half a page of instructions',
    'what was typed can be taken somewhere else');
  equal(textOf(shown('.conv-status--denied') || shown('.conv-actions')), '✗ denied',
    'nobody can answer its question any more');
  equal(network.requests.filter(r => r.method === 'POST').length, 0, 'and nobody is told');
  assert(!copyButton(), 'nothing is left to copy');
  assert(textOf(tab().bodyEl).includes('The disk was full.'), 'what was on the page stays');
  equal(network.pending('/history').length, 0, 'and is not asked for again');
}
"""
    )


@on_both_hosts
def test_the_tabs_of_a_deleted_conversation_go_with_it(cluster: bool) -> None:
    """They show what it was deleted for, and their titles say what was asked.  A conversation that
    is only closed can be opened again, and what its sub-agents did can still be read."""
    _run(
        r"""
const DEEP = 'b73664d9c0a14be2a7d1f0e95c3322aa';
const OTHERS = 'c1d2e3f4c0a14be2a7d1f0e95c3322aa';
page();
const lead = {nodeId: CLUSTER ? 'lab' : null};
for (const id of ['chat', 'other']) pm.openPane('interactive', id, lead);
await flush();
// As their cards open them: one of the conversation, one of that one, and another conversation's.
const opens = (from, id) => pm.getPane('interactive', from)._ctl.pane._host.onOpenAgent(id, NAME);
opens('chat', SUB);
opens('other', OTHERS);
await flush();
await says(...RUNNING);
opens(SUB, DEEP);
const tabs = () => pm.statefulTabs().map(t => t.rawId);
notifySessionClosed('chat', 'closed');
equal(tabs(), ['other', SUB, OTHERS, DEEP], 'closed: only its own tab goes');

page();
pm.rehydrate();
await flush();
equal(tabs(), ['other', SUB, OTHERS, DEEP], 'they come back after a reload');
notifySessionClosed('chat', 'deleted');
equal(tabs(), ['other', OTHERS], 'deleted: all of them go, and no other');
assert(!stored.get('ts.shell.panes').includes(SUB), 'and nothing of them is kept here');
""",
        cluster=cluster,
    )


def test_a_tab_whose_node_is_gone_finds_another() -> None:
    """A node gets a new id with every start unless one is configured, so a restored tab may name
    one that the console doesn't know.  Any node can serve a finished sub-agent."""
    _run(
        r"""
page();
await open();
await says(...NO_NODE);
await network.reply('/v1/api/route', {node_id: 'new', node_url: 'http://new'});
await network.reply(at(path('', '/node/new')), ...FINISHED);
equal(network.pending('/history').map(r => r.url), [path('/history?limit=500', '/node/new')],
  'read from there');
await loaded();
assert(bar(), 'as ever');
equal(tab().meta, {nodeId: 'new', name: NAME, subAgent: true}, 'and remembered for the next time');
"""
    )


def test_a_tab_without_a_node_asks_where_the_sub_agent_is() -> None:
    """One made in the terminal has no node.  The console doesn't know sub-agents itself, and its
    404 would pass for a deletion."""
    _run(
        r"""
page();
pm.openPane('interactive', SUB, {...EXTRA, nodeId: null});
await flush();
equal(network.requests.filter(r => r.url === path('', '')).length, 0, 'not the console itself');
await network.reply('/v1/api/route', {node_id: 'lab', node_url: 'http://lab'});
await says(...FINISHED);
await loaded();
assert(bar(), 'there to read');
equal(tab().meta.nodeId, 'lab', 'and remembered for the next time');
"""
    )


@on_both_hosts
def test_a_sub_agent_that_nobody_can_say_anything_about(cluster: bool) -> None:
    """The node is down: that is not the end of the sub-agent, and one can ask again."""
    _run(
        r"""
page();
await open();
await says(...DOWN);
if (CLUSTER) await network.reply('/v1/api/route', {error: 'No node'}, {status: 503});
assert(status().includes("couldn't be reached"), 'it says so: ' + status());
shown('.pane-status').click();
await flush();
await says(...FINISHED);
await loaded();
assert(bar(), 'the second try finds it');
""",
        cluster=cluster,
    )


def test_a_running_tab_whose_node_went_away_can_be_revived() -> None:
    """The node restarts in the middle of the run.  The stream gives up after a minute, as any
    does, and the click that brings an ordinary tab back finds that this one is over."""
    _run(
        r"""
const stream = await live();
stream.drop();
await flush();
await says(...DOWN);
for (let n = 0; n < 40 && !shown('.pane-dead-banner'); n += 1) {
  const last = FakeEventSource.latest();
  if (last.readyState === 0) last.fail();
  await flush();
  for (const request of network.pending(at(path()))) request.reply(...DOWN);
  await clock.advance(5000);
}
assert(shown('.pane-dead-banner'), 'given up');
shown('.pane-dead-banner').click();
await flush();
await says(...FINISHED);
await loaded();
assert(bar() && !shown('.pane-dead-banner'), 'over, and to read');
"""
    )


def test_a_long_history_says_that_it_is_cut() -> None:
    _run(
        r"""
page();
await open();
await says(...FINISHED);
const rows = [];
while (rows.length < 500) rows.push({role: 'assistant', content: 'line ' + rows.length});
await loaded(rows);
const first = shown('.pane-messages').children[0];
equal(textOf(first), "Earlier messages aren't shown.", 'the first thing one reads');
"""
    )


@pytest.mark.parametrize("again", ["button", "login"])
def test_a_history_that_could_not_be_loaded_can_be_asked_for_again(again: str) -> None:
    _run(
        f"const again = {json.dumps(again)};\n"
        + r"""
page();
await open();
await says(...FINISHED);
const said = () => tab().bodyEl.querySelectorAll('.pane-messages .conv-agent-note').map(textOf);
equal(said(), ['Loading its history…'], 'the page is not just empty');
await network.reply('/history', {error: 'History temporarily unavailable'}, {status: 503});
equal(said(), ["The history couldn't be loaded. Try again"], 'it says so');
const button = shown('.pane-messages .conv-agent-note').querySelector('button');
button.focus();
if (again === 'button') button.click();
else logins.forEach(login => login());
await flush();
equal(said(), ['Loading its history…'], 'something happens');
assert(document.activeElement === shown('.pane-messages'), 'and the keyboard stays in the tab');
await loaded();
assert(textOf(tab().bodyEl).includes('The disk was full.'), 'and comes on the second try');
assert(!textOf(tab().bodyEl).includes("couldn't be loaded"), 'the note is gone');
logins.forEach(login => login());
await flush();
equal(network.pending('/history').length, 0, 'once is enough');
"""
    )


def test_a_sub_agent_that_did_nothing() -> None:
    """Stopped before it began: an empty history is not an invitation to write."""
    _run(
        r"""
page();
await open();
await says(...FINISHED);
await loaded([]);
equal(textOf(shown('.pane-messages')), 'It did nothing.', 'said in its place');
"""
    )


@on_both_hosts
def test_the_menu_offers_what_a_sub_agent_has(cluster: bool) -> None:
    """No title, no delete, no close: they belong to the conversation."""
    _run(
        r"""
await live();
equal(tab().tabMenu().filter(item => !item.separator).map(item => item.label),
  ['Export conversation', 'Close pane'], 'while it works');
tab().tabMenu().at(-1).action();
equal(pm.hasPane('interactive', SUB), false, 'the tab can be closed');
""",
        cluster=cluster,
    )


def test_closing_the_tab_while_it_is_asked_about() -> None:
    _run(
        r"""
page();
await open();
const before = network.take(at(path()));
pm.close('interactive:' + SUB);
before.reply(...FINISHED);
await flush();
equal(network.seen('/history').length, 0, 'nothing is loaded for a tab that is gone');

const stream = await live();
stream.drop();
await flush();
pm.close('interactive:' + SUB);
await says(...FINISHED);
equal(network.pending('/history').length, 0, 'nor for one that was live');
"""
    )


def test_a_sub_agents_tab_closes_with_the_others_when_another_user_signs_in() -> None:
    """The shell closes every tab that shows a conversation then (``onUserChange``)."""
    _run(
        r"""
await live();
equal(pm.statefulTabs().map(t => t.rawId), [SUB], 'it is one of them');
"""
    )
