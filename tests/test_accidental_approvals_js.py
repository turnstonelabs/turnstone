"""A question about a command is answered only by a key or a click that was meant for it.

Whole panes run under node, the conversation's and the coordinator's, and somebody types, holds
keys and clicks as a browser reports it: a letter goes into the text field that has the focus,
Enter presses a focused button, a key that stays down comes again and again.  The tests look at
what the node is told and at what stands in the input line, never into a pane.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    coordinator_module_for_node,
    node_skip,
    run_node_source,
)

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = node_skip

_SHARED = Path(__file__).resolve().parents[1] / "turnstone/shared_static"

_DRIVER = r"""
const equal = (actual, expected, message) => {
  const [a, b] = [actual, expected].map(value => JSON.stringify(value));
  if (a !== b) throw Error(message + ': got ' + a + ', want ' + b);
};
FakeElement.prototype.value = '';
FakeElement.prototype.replaceWith = function(node) { this.after(node); this.remove(); };
FakeElement.prototype.matches = function(selector) { return this._matches(selector); };
FakeElement.prototype.blur = function() {
  if (document.activeElement === this) document.activeElement = document.body;
};
globalThis.CustomEvent = class { constructor(type, init) { Object.assign(this, init, {type}); } };
// Where things stand: the window on the transcript, and the buttons of a question in it.
let outOfView = false;
FakeElement.prototype.getBoundingClientRect = function() {
  if (this.classList.contains('pane-messages')) return {top: 50, bottom: 650, height: 600};
  if (this.closest('[data-collapsed="true"]')) return {top: 0, bottom: 0, height: 0};
  const top = outOfView ? 630 : 560;
  return {top, bottom: top + 40, height: 40};
};

// The section that the shell puts around a pane: a click on plain text focuses it.
window.matchMedia = query => ({matches: TOUCH && query.includes('coarse'), addEventListener() {}});
const section = document.createElement('section');
section.tabIndex = 0;
html.appendChild(section);
const root = document.createElement('div');
section.appendChild(root);
if (CLIENT === 'interactive') {
  // The node takes an answer at once.  Where it is slow, the scene says so.
  const request = globalThis.fetch;
  globalThis.fetch = (url, init) => {
    const response = request(url, init);
    if (String(url).endsWith('/approve')) network.reply('/approve', {status: 'ok'});
    return response;
  };
  const {createInteractivePane} = await import(SHARED + '/interactive.js');
  createInteractivePane(root, 'ws-1', {nodeId: 'lab'}).connect();
  await flush();
} else {
  for (const name of ['utils', 'toast', 'auth', 'composer', 'composer_attachments',
    'composer_queue', 'renderer', 'status_bar']) {
    Object.assign(globalThis, await import(SHARED + '/' + name + '.js'));
  }
  const {createCoordinatorPane} = await import(COORDINATOR);
  createCoordinatorPane(root, 'ws-1', {}).connect();
  await flush();
  await network.reply('/ws-1', {ws_id: 'ws-1', name: 'coordinator', state: 'idle'});
}
await network.reply('/history', {messages: []});
const stream = FakeEventSource.latest();
stream.open();
let lastId = 0;
const receive = async (...events) => {
  for (const event of events) stream.deliver(event, {id: ++lastId});
  await flush();
};
const call = (id, command, extra = {}) => ({call_id: id, func_name: 'bash',
  header: 'bash: ' + command, preview: '', needs_approval: true, approval_label: 'bash',
  arguments: JSON.stringify({command}), ...extra});
const ask = (id, extra) => receive({type: 'approve_request', cycle_id: id, judge_pending: false,
  items: [call('call-' + id, 'make ' + id, extra)]});

const line = () => root.querySelector('.composer-input');
const question = (n = 0) => root.querySelectorAll('.conv-actions')[n];
const button = (role, n = 0) => question(n).querySelector('.conv-btn--' + role);
const sent = path => network.seen(path).map(request => JSON.parse(request.init.body));
const answers = () => sent('/approve').map(a =>
  [a.cycle_id, a.always ? 'always' : a.approved, ...(a.feedback ? [a.feedback] : [])]);
const messages = () => sent('/send').map(body => body.message);

// Somebody at the keyboard and the mouse.
const focused = () => document.activeElement || document.body;
const down = (key, extra = {}) => {
  let taken = false;
  const target = focused();
  target.dispatchEvent({type: 'keydown', key, keyCode: 0, target, bubbles: true, repeat: false,
    isComposing: false, shiftKey: key.length === 1 && key !== key.toLowerCase(), ctrlKey: false,
    metaKey: false, altKey: false, preventDefault() { taken = true; }, stopPropagation() {},
    ...extra});
  if (taken || extra.isComposing) return;
  // What the browser does with a key that nobody took, where the focus is now.
  const at = focused();
  if (at.tagName === 'BUTTON' && ['Enter', ' '].includes(key)) press(at, 0);
  if (at.tagName === 'TEXTAREA' && key === 'Enter') at.value += '\n';
  if (['TEXTAREA', 'INPUT'].includes(at.tagName) && key.length === 1) at.value += key;
};
const press = (target, detail) => {
  if (target.disabled) return;
  target.dispatchEvent({type: 'click', detail, target, bubbles: true, preventDefault() {},
    stopPropagation() {}});
};
const type = async text => {
  for (const letter of text) {
    down(letter);
    await clock.advance(120);
  }
};
const hold = async (key, ms) => {
  down(key);
  for (let at = 400; at < ms; at += 40) {
    await clock.advance(at === 400 ? 400 : 40);
    down(key, {repeat: true});
  }
  await clock.advance(40);
};
const click = async (target, nth = 1) => {
  if (!target || !target.isConnected) throw Error('nobody can click this');
  let taken = false;
  target.dispatchEvent({type: 'mousedown', detail: nth, target, bubbles: true,
    preventDefault() { taken = true; }});
  if (!taken) {
    let at = target;
    while (at && (at.focus(), focused() !== at)) at = at.parentNode;
    if (!at) document.activeElement = document.body;
  }
  press(target, nth);
  await flush();
};
const read = () => clock.advance(1500);  // long enough to have read what is there
"""


@pytest.fixture
def at_the_page(tmp_path: Path) -> Callable[..., None]:
    """Run a scene in front of one pane."""
    coordinator = coordinator_module_for_node(tmp_path)

    def run(scene: str, *, client: str = "interactive", **values: Any) -> None:
        names = {
            "CLIENT": client,
            "SHARED": _SHARED.as_uri(),
            "COORDINATOR": coordinator.as_uri(),
            "TOUCH": False,
            **values,
        }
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
            + "".join(f"const {name} = {json.dumps(value)};\n" for name, value in names.items())
            + _DRIVER
            + scene
            + "\nequal(reportedErrors.map(({where, err}) => where + ': ' + err), [], 'errors');\n"
        )
        proc = run_node_source(source, timeout=60)
        assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"

    return run


@pytest.mark.parametrize("begun", ["any rea", "", None], ids=["before", "as-it-comes", "later"])
def test_what_somebody_types_goes_into_the_message(
    at_the_page: Callable[..., None], begun: str | None
) -> None:
    """The question took the cursor out of an empty input line, and Enter approved it with the
    message as its comment.  A line with a word in it was shut, and the rest of the word lost."""
    at_the_page(
        r"""
const message = 'any reason for this?';
await click(line());
await type(BEGUN || '');
await ask('q1');
if (BEGUN === null) await read();
await type(message.slice((BEGUN || '').length));
down('Enter');
await read();
down('Enter');
await read();
equal(answers(), [], 'nothing is approved');
equal(line().value, message, 'the message stands in the line, whole');
equal(messages(), [], 'and waits for the answer to the question');
await click(button('deny'));
equal(answers(), [['q1', false]], 'the mouse answers');
down('Enter');
await flush();
equal(messages(), [message], 'and then the message goes');
""",
        BEGUN=begun,
    )


@pytest.mark.parametrize(
    "place", ["the input line", "the send button", "the transcript", "nothing"]
)
@pytest.mark.parametrize(("key", "approved"), [("Enter", True), ("Escape", False)])
def test_the_keyboard_alone_answers_with_one_key(
    at_the_page: Callable[..., None], place: str, key: str, approved: bool
) -> None:
    """Somebody sends a message and leaves the hands on the keyboard."""
    at_the_page(
        r"""
await click(line());
await type('build it');
if (PLACE === 'the send button') await click(root.querySelector('.composer-send'));
else down('Enter');
await flush();
await receive({type: 'state_change', state: 'running'});
if (PLACE === 'the transcript') await click(root.querySelector('.msg.user'));
if (PLACE === 'nothing') document.activeElement = document.body;
await ask('q1');
await clock.advance(500);
down(KEY);
await flush();
equal(answers(), [['q1', APPROVED]], 'answered');
equal([messages(), line().value], [['build it'], ''], 'and nothing else happened');
""",
        PLACE=place,
        KEY=key,
        APPROVED=approved,
    )


@pytest.mark.parametrize(
    "why", ["it is out of view", "its card is shut", "there are two", "a file is attached"]
)
def test_the_input_line_answers_only_what_can_be_meant(
    at_the_page: Callable[..., None], why: str
) -> None:
    at_the_page(
        r"""
await click(line());
if (WHY === 'a file is attached') {
  const picker = root.querySelector('.composer-attach').parentNode.querySelector('input');
  picker.files = [new File(['a picture'], 'plot.png', {type: 'image/png'})];
  picker.dispatch('change');
  await flush();
}
if (WHY === 'its card is shut') {
  await receive({type: 'tool_info', items: [call('task-a', '', {func_name: 'task_agent',
    header: 'task_agent', needs_approval: false})]});
}
await ask('q1', WHY === 'its card is shut' ? {parent_call_id: 'task-a'} : {});
if (WHY === 'its card is shut') await click(root.querySelector('.conv-agent-toggle'));
if (WHY === 'there are two') await ask('q2');
outOfView = WHY === 'it is out of view';
line().focus();
await read();
down('Enter');
down('Escape');
await flush();
equal(answers(), [], 'nothing is answered');
equal(focused() === line(), true, 'and the cursor stays');
""",
        WHY=why,
    )


@pytest.mark.parametrize("client", ["interactive", "coordinator"])
def test_a_question_takes_no_answer_in_its_first_moment(
    at_the_page: Callable[..., None], client: str
) -> None:
    """The click was meant for what stood there before, and so was a second Enter."""
    at_the_page(
        r"""
await click(line());
await ask('q1');
await clock.advance(300);
if (CLIENT === 'interactive') down('Enter');
await flush();
equal(answers(), [], 'the key comes too early');
await click(button('approve'));
equal(answers(), [], 'and so does the click');
await clock.advance(200);
await click(button('approve'));
equal(answers(), [['q1', true]], 'half a second after it came, it can be answered');
""",
        client=client,
    )


@pytest.mark.parametrize("client", ["interactive", "coordinator", "a child"])
def test_a_new_question_holds_the_answers_to_the_others_back(
    at_the_page: Callable[..., None], client: str
) -> None:
    """It moves the chat, and the click on one question's Approve approved another."""
    at_the_page(
        r"""
const comes = id => !CHILD ? ask(id) : receive({
  type: 'child_ws_approve_request', child_ws_id: 'c'.repeat(32),
  detail: {cycle_id: id, call_id: 'call-' + id, items: [call('call-' + id, 'make ' + id)]}});
const approve = () =>
  CHILD ? root.querySelector('.approval-actions').children[1] : button('approve');
await comes('a');
await read();
await comes('b');
await clock.advance(100);
await click(approve());
equal(answers(), [], 'the click comes too early');
await clock.advance(400);
await click(approve());
equal(answers(), [['a', true]], 'half a second later it counts');
""",
        client="interactive" if client == "interactive" else "coordinator",
        CHILD=client == "a child",
    )


def test_a_childs_question_that_a_refresh_brings_takes_no_answer_at_once(
    at_the_page: Callable[..., None],
) -> None:
    """Nothing announces it: the page finds it, or finds it gone, when it asks for the children's
    state.  A refresh that changes no question holds no click back."""
    at_the_page(
        r"""
const child = 'c'.repeat(32);
const refresh = async (...ids) => {
  await clock.advance(6000);
  await receive({type: 'child_ws_state', child_ws_id: child, state: 'attention'});
  await clock.advance(250);
  await network.reply('/ws/live', {results: {[child]: {pending_approval: true,
    pending_approval_details: ids.map(id => ({cycle_id: id, call_id: 'call-' + id,
      items: [call('call-' + id, 'make ' + id)]}))}}});
  equal(root.querySelectorAll('.approval-actions').length, ids.length, 'the questions there');
  await clock.advance(100);
};
const approve = () => root.querySelector('.approval-actions').children[1];
await receive({type: 'child_ws_state', child_ws_id: child, state: 'attention'});
await refresh('a');
await click(approve());
equal(answers(), [], 'it has just come');
await refresh('a', 'b');
await click(approve());
equal(answers(), [], 'another one has');
await refresh('b');
await click(approve());
equal(answers(), [], 'the first has gone, and the next one stands in its place');
await refresh('b');
await click(approve());
equal(answers(), [['b', true]], 'nothing has changed, and the click counts');
""",
        client="coordinator",
    )


def test_the_cursor_stays_in_the_chat_beside_it(at_the_page: Callable[..., None]) -> None:
    """Somebody else answered the question here, and the cursor jumped into this input line.  The
    Enter that was to send the message over there approved the next question here."""
    at_the_page(
        r"""
const beside = document.createElement('textarea');
html.appendChild(beside);
await ask('q1');
await read();
await click(beside);
await receive({type: 'approval_resolved', approved: true, cycle_id: 'q1', call_ids: []});
await ask('q2');
await read();
equal(focused() === beside, true, 'the cursor stays');
down('Enter');
await flush();
equal(answers(), [], 'nothing is approved');
"""
    )


def test_return_on_a_touch_screen_is_a_new_line(at_the_page: Callable[..., None]) -> None:
    """It doesn't send there, so it doesn't approve either."""
    at_the_page(
        r"""
await click(line());
await ask('q1');
await read();
equal(line().placeholder, 'Answer first, with the buttons', 'the line promises nothing');
down('Enter');
await flush();
equal([answers(), line().value], [[], '\n'], 'a new line, and no answer');
await click(button('approve'));
equal(answers(), [['q1', true]], 'the button answers');
""",
        TOUCH=True,
    )


def test_enter_says_yes_only_from_an_empty_comment_field(at_the_page: Callable[..., None]) -> None:
    """Enter ran the command, although "no, not this disk" stood there."""
    at_the_page(
        r"""
const field = () => question().querySelector('.conv-feedback');
const words = 'no, not this disk';
for (const [id, way] of [['q1', 'the button'], ['q2', 'Escape'], ['q3', 'no words']]) {
  await ask(id);
  await read();
  await click(root.querySelector('.ws-sb-approval'));
  equal(focused() === field(), true, 'the way to the field by the status bar');
  if (way !== 'no words') {
    await type(words);
    down('Enter');
    down('Enter');
    await flush();
    equal([answers().filter(([cycle]) => cycle === id), field().value], [[], words], 'not yet');
  }
  if (way === 'the button') await click(button('approve'));
  else down(way === 'Escape' ? 'Escape' : 'Enter');
  await flush();
}
equal(answers(), [['q1', true, words], ['q2', false, words], ['q3', true]], 'the answers');
"""
    )


def test_a_key_on_a_shut_card_leaves_the_question_in_it_alone(
    at_the_page: Callable[..., None],
) -> None:
    """A sub-agent's card shuts over its question, and `y` on its head approved it unseen."""
    at_the_page(
        r"""
await receive({type: 'tool_info', items: [call('task-a', '', {func_name: 'task_agent',
  header: 'task_agent', needs_approval: false})]});
await ask('q1', {parent_call_id: 'task-a'});
await read();
const head = root.querySelector('.conv-agent-toggle');
head.focus();
down('Enter');
equal(head.closest('.conv-agent').dataset.collapsed, 'true', 'the card is shut');
for (const key of ['y', 'a', 'n', 'Escape']) down(key);
await flush();
equal(answers(), [], 'nothing is answered');
"""
    )


# The judge's word on the coordinator's question, or none.
_VERDICT = r"""
const judge = (id, recommendation) => receive({type: 'intent_verdict', call_id: 'call-' + id,
  recommendation, risk_level: 'low', confidence: 0.9, reasoning: 'routine', tier: 'llm'});
const gone = (id, approved) => receive({type: 'approval_resolved', approved, cycle_id: id,
  call_ids: ['call-' + id]});
"""


@pytest.mark.parametrize("verdict", ["approve", "review", None])
@pytest.mark.parametrize(("key", "approved"), [("Enter", True), ("Escape", False), ("d", False)])
def test_the_keyboard_alone_answers_the_coordinators_questions(
    at_the_page: Callable[..., None], key: str, approved: bool, verdict: str | None
) -> None:
    """One key for each, one after the other, while nobody has the cursor."""
    at_the_page(
        _VERDICT
        + r"""
const expected = [];
for (const id of ['a', 'b']) {
  await ask(id);
  if (VERDICT) await judge(id, VERDICT);
  await clock.advance(500);
  down(KEY);
  await flush();
  expected.push([id, APPROVED]);
  equal(answers(), expected, 'answered');
  await gone(id, APPROVED);
}
""",
        client="coordinator",
        KEY=key,
        APPROVED=approved,
        VERDICT=verdict,
    )


def test_the_coordinators_judge_turns_enter_into_a_no(at_the_page: Callable[..., None]) -> None:
    at_the_page(
        _VERDICT
        + r"""
await ask('a');
await judge('a', 'deny');
await read();
down('Enter');
await flush();
equal(answers(), [['a', false]], 'denied');
""",
        client="coordinator",
    )


@pytest.mark.parametrize("verdict", ["approve", "deny", None])
@pytest.mark.parametrize("way", ["the chip in the status bar", "a click on the transcript"])
def test_what_somebody_types_at_the_coordinators_question_goes_into_the_message(
    at_the_page: Callable[..., None], way: str, verdict: str | None
) -> None:
    """They look at the question and begin to write, without a click into the input line.  Shift+A
    approved all, and Enter at the end the call."""
    at_the_page(
        _VERDICT
        + r"""
const message = 'Any reason for this?';
if (WAY === 'a click on the transcript') section.focus();
await ask('a');
if (WAY !== 'a click on the transcript') await click(root.querySelector('#coord-sb-approval'));
if (VERDICT) await judge('a', VERDICT);
await read();
await type(message);
equal(line().value, message, 'the message stands in the line');
down('Enter');
await flush();
equal([answers(), messages()], [[], [message]], 'it goes, and nothing is answered');
""",
        client="coordinator",
        WAY=way,
        VERDICT=verdict,
    )


def test_a_space_bar_that_scrolls_does_not_approve(at_the_page: Callable[..., None]) -> None:
    """The judge's verdict put the focus on Approve."""
    at_the_page(
        _VERDICT
        + r"""
section.focus();
await ask('a');
await judge('a', 'approve');
await read();
down(' ');
await flush();
equal(answers(), [], 'nothing is approved');
""",
        client="coordinator",
    )


# Two sub-agents ask at the same time.
_TWO_ASK = r"""
const tasks = ['task-a', 'task-b'].map(id => call(id, '', {func_name: 'task_agent',
  header: 'task_agent', needs_approval: false}));
await receive({type: 'tool_pending', items: tasks}, {type: 'tool_info', items: tasks});
await ask('a', {call_id: 'task-a::1', parent_call_id: 'task-a'});
await ask('b', {call_id: 'task-b::1', parent_call_id: 'task-b'});
await read();
"""


def test_a_second_click_does_not_answer_the_next_question(
    at_the_page: Callable[..., None],
) -> None:
    """The first question goes, and the next one moves under the pointer."""
    at_the_page(
        _TWO_ASK
        + r"""
await click(button('approve'));
await clock.advance(150);
await click(button('approve'), 2);
equal(answers(), [['a', true]], 'only the first is answered');
await read();
await click(button('approve'));
equal(answers(), [['a', true], ['b', true]], 'a click of its own answers the second');
"""
    )


def test_a_second_click_does_not_answer_the_coordinators_next_question(
    at_the_page: Callable[..., None],
) -> None:
    """The node is slow here: the first question goes a while after the click."""
    at_the_page(
        r"""
await ask('a');
await ask('b');
await read();
await click(button('approve'));
await clock.advance(900);
await receive({type: 'approval_resolved', approved: true, cycle_id: 'a', call_ids: ['call-a']});
await clock.advance(100);
await click(button('approve'));
equal(answers(), [['a', true]], 'only the first is answered');
await read();
await click(button('approve'));
equal(answers(), [['a', true], ['b', true]], 'a click of its own answers the second');
""",
        client="coordinator",
    )


def test_a_second_click_does_not_answer_a_childs_next_question(
    at_the_page: Callable[..., None],
) -> None:
    """In the coordinator's tree of children."""
    at_the_page(
        r"""
const child = 'c'.repeat(32);
for (const id of ['a', 'b']) {
  await receive({type: 'child_ws_approve_request', child_ws_id: child,
    detail: {cycle_id: id, call_id: 'call-' + id, items: [call('call-' + id, 'make ' + id)]}});
}
await read();
const approve = () => root.querySelectorAll('.approval-actions')[0].children[1];
await click(approve());
await clock.advance(600);
await network.reply('/approve', {status: 'ok', cycle_id: 'a'});
await clock.advance(100);
equal(root.querySelectorAll('.approval-actions').length, 1, 'the first is gone');
await click(approve());
equal(answers(), [['a', true]], 'only the first is answered');
await read();
await click(approve());
equal(answers(), [['a', true], ['b', true]], 'a click of its own answers the second');
""",
        client="coordinator",
    )


@pytest.mark.parametrize("client", ["interactive", "coordinator"])
def test_a_letter_answers_only_on_the_buttons_of_a_question(
    at_the_page: Callable[..., None], client: str
) -> None:
    """Somebody opens the full call to read it, and then begins a sentence."""
    at_the_page(
        r"""
const letters = CLIENT === 'interactive' ? {y: true, n: false, a: 'always'} : {d: false, A: 'always'};
const expected = [];
for (const [letter, answer] of Object.entries(letters)) {
  const id = 'q' + letter;
  await ask(id);
  await read();
  await click(root.querySelectorAll('.conv-row-full-toggle').at(-1));
  await type('Any doubts? And why do you ask now?');
  await type('any doubts? and why do you ask now?');
  for (const key of ['Escape', 'Enter', 'Escape']) down(key);
  await flush();
  equal(answers(), expected, 'a sentence answers nothing');
  button(answer ? 'approve' : 'deny').focus();
  down(letter);
  await flush();
  expected.push([id, answer]);
  equal(answers(), expected, letter + ' on a button does');
  await receive({type: 'approval_resolved', approved: answer !== false, cycle_id: id,
    call_ids: ['call-' + id]});
}
await ask('last');
await read();
button('deny').focus();
down('Enter');
await flush();
equal(answers().at(-1), ['last', false], 'Enter on Deny denies');
""",
        client=client,
    )


@pytest.mark.parametrize("place", ["its comment field", "Approve", "the empty input line"])
def test_a_key_that_is_held_down_does_one_thing(
    at_the_page: Callable[..., None], place: str
) -> None:
    """The first question is approved, the cursor goes back to the line, and the key is still
    down: it sent half a message, or approved the next question."""
    at_the_page(
        ("await ask('a');\nawait read();" if place == "the empty input line" else _TWO_ASK)
        + r"""
if (PLACE === 'the empty input line') line().focus();
else {
  line().value = 'please also';
  (PLACE === 'Approve' ? button('approve') : question().querySelector('.conv-feedback')).focus();
}
await hold('Enter', 1500);
equal(answers(), [['a', true]], 'one press, one answer');
if (PLACE !== 'the empty input line') {
  await receive({type: 'approval_resolved', approved: true, cycle_id: 'b', call_ids: []});
  equal(focused() === line(), true, 'the cursor is in the line');
}
const text = line().value;
for (let i = 0; i < 20; i += 1) down('Enter', {repeat: true});
await flush();
equal([messages(), line().value], [[], text], 'the message stays as it is');
down('Enter');
await flush();
equal(messages(), text ? [text] : [], 'a press of its own sends it');
""",
        PLACE=place,
    )


def test_enter_held_after_sending_answers_nothing(at_the_page: Callable[..., None]) -> None:
    at_the_page(
        r"""
await click(line());
await type('build it');
down('Enter');
await ask('q1');
await hold('Enter', 0);
for (let i = 0; i < 40; i += 1) {
  await clock.advance(40);
  down('Enter', {repeat: true});
}
await flush();
equal([messages(), answers()], [['build it'], []], 'the message went, and nothing is approved');
"""
    )


def test_enter_held_on_the_coordinators_approve_answers_once(
    at_the_page: Callable[..., None],
) -> None:
    """The next question gets the cursor while the key is still down."""
    at_the_page(
        _VERDICT
        + r"""
await ask('a');
await read();
button('approve').focus();
down('Enter');
await gone('a', true);
await ask('b');
await judge('b', 'approve');
for (let i = 0; i < 40; i += 1) {
  await clock.advance(40);
  down('Enter', {repeat: true});
}
equal(answers(), [['a', true]], 'the key that is still down answers nothing');
down('Enter');
await flush();
equal(answers(), [['a', true], ['b', true]], 'pressed anew it does');
""",
        client="coordinator",
    )


@pytest.mark.parametrize("place", ["the comment field", "the input line"])
@pytest.mark.parametrize(
    "report", [{"isComposing": True, "keyCode": 229}, {"keyCode": 229}], ids=["open", "just-ended"]
)
def test_the_enter_that_ends_a_word_answers_nothing(
    at_the_page: Callable[..., None], place: str, report: dict[str, Any]
) -> None:
    """Somebody writes in Japanese why a command must not run.  An input method takes this Enter;
    some browsers end the word just before they report the key."""
    at_the_page(
        r"""
await ask('q1');
await read();
const field = PLACE === 'the comment field' ? question().querySelector('.conv-feedback') : line();
await click(field);
if (PLACE === 'the comment field') field.value = 'やめて';
for (const key of ['Enter', 'Escape']) down(key, REPORT);
await flush();
equal([answers(), messages()], [[], []], 'the word is taken, and nothing is answered');
down('Escape');
await flush();
equal(answers(), [['q1', false, ...(field.value ? ['やめて'] : [])]], 'the next key denies');
""",
        PLACE=place,
        REPORT=report,
    )


def test_the_input_line_says_what_its_keys_do(at_the_page: Callable[..., None]) -> None:
    """It is open while a question waits, and can't send."""
    at_the_page(
        r"""
const says = () => line().placeholder;
await receive({type: 'state_change', state: 'running'});
const before = says();
await ask('q1');
await receive({type: 'state_change', state: 'attention'});
equal(says(), 'Answer first: Enter approves, Esc denies', 'one question');
await ask('q2');
equal(says(), 'Answer first, with the buttons', 'two, and Enter would not know which');
await receive({type: 'approval_resolved', approved: true, cycle_id: 'q1', call_ids: []});
equal(says(), 'Answer first: Enter approves, Esc denies', 'one again');
const picker = root.querySelector('.composer-attach').parentNode.querySelector('input');
picker.files = [new File(['a picture'], 'plot.png', {type: 'image/png'})];
picker.dispatch('change');
equal(says(), 'Answer first, with the buttons', 'a file is attached, and Enter does nothing');
await click(root.querySelector('.composer-chip-remove'));
equal(says(), 'Answer first: Enter approves, Esc denies', 'and removed');
const toast = document.createElement('div');
toast.id = 'toast';
html.appendChild(toast);
line().focus();
await type('why?');
down('Enter');
equal(toast.textContent, 'Answer the question first, then send your message', 'a message waits');
await receive({type: 'approval_resolved', approved: true, cycle_id: 'q2', call_ids: []});
equal(says(), before, 'none');
"""
    )


_KEY = "API_KEY=x;rm${IFS}-r${IFS}/srv"


@pytest.mark.parametrize("client", ["interactive", "coordinator"])
@pytest.mark.parametrize(
    ("call", "hidden"),
    [
        ({"header": f"bash: {_KEY} make"}, True),
        (
            {
                "func_name": "write_file",
                "header": "write_file: .env",
                "preview": f"{_KEY}",
            },
            True,
        ),
        (
            {
                "func_name": "mcp__ops__run",
                "header": "mcp__ops__run",
                "arguments": '{"password": "x; rm -r /srv"}',
            },
            True,
        ),
        ({"header": "bash: make"}, False),
        # Refused already: Approve doesn't run it.
        (
            {"header": f"bash: {_KEY}", "needs_approval": False, "error": "blocked"},
            False,
        ),
    ],
    ids=["a command", "a file", "an MCP value", "nothing", "a refused call"],
)
def test_a_question_warns_when_part_of_a_call_is_hidden(
    at_the_page: Callable[..., None], client: str, call: dict[str, Any], hidden: bool
) -> None:
    """Redaction takes more than a secret: here a command that runs behind a key."""
    at_the_page(
        r"""
await receive({type: 'approve_request', cycle_id: 'q1', judge_pending: false,
  items: [call('c1', 'make'), call('c2', 'make', CALL)]});
const warnings = question().querySelectorAll('.conv-hidden-warning').map(el => el.textContent);
equal(warnings, HIDDEN
  ? ['Approve runs the unredacted call.'] : [], 'the warning');
if (HIDDEN && !CALL.func_name) equal(root.querySelectorAll('.conv-redaction-note').map(note =>
  note.closest('.conv-row').dataset.callId), ['c2'], 'and the call says that it is this one');
await read();
await click(button('approve'));
equal(sent('/approve').map(answer => answer.approved), [true], 'and Approve still approves');
""",
        client=client,
        CALL=call,
        HIDDEN=hidden,
    )
