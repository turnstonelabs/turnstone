"""Drive the server-paged saved-session table (``shared_static/cards.js``) under Node.

The table holds the query (page, search, sort) and fetches each page itself; the
server pages, searches and sorts (#1268). These tests answer its requests by
hand to pin the query each control asks for, that one request is out at a time,
that an answer for an abandoned query is dropped, that a page emptied by
deletions steps back, that delete mode holds every fetch until it ends, and what
the user sees and hears while a page loads: the pending rows, where keyboard
focus lands, and the screen-reader text. The second half covers the rows that
fold under their parent (#1727): what unfolding asks for, when fetched children
are dropped, and that the fold button never opens the conversation.
"""

import json
import re
from pathlib import Path

from tests._js_harness_helpers import (
    FAKE_DOM,
    demodulize,
    extract_braced,
    node_skip,
    run_node_source,
)
from turnstone.core.workstream import (
    SAVED_PAGE_MAX_LIMIT,
    SAVED_SEARCH_MAX_CHARS,
    SAVED_WORKSTREAM_SORT_KEYS,
)

pytestmark = node_skip
_ROOT = Path(__file__).resolve().parents[1] / "turnstone"
_SETUP = r"""
import assert from 'node:assert/strict';
globalThis.window = {};
const elements = new Map();
document.getElementById = id => elements.get(id) || null;
document.addEventListener = document.removeEventListener = () => {};
document.body = new FakeElement('body');
document.createTextNode = text => Object.assign(new FakeElement('text'), {textContent: text});
globalThis.Node = FakeElement;
Object.defineProperty(FakeElement.prototype, 'style', {get() {
  return this._style ||= {setProperty(name, value) { this[name] = value; }};
}});
FakeElement.prototype.insertBefore = function(child, before) {
  this.appendChild(child);
  const at = this.children.indexOf(before);
  if (at >= 0) this.children.splice(at, 0, this.children.pop());
  return child;
};
let timers = [];
globalThis.setTimeout = fn => { timers.push(fn); return timers.length; };
globalThis.clearTimeout = () => {};
const flushTimers = () => { const due = timers; timers = []; due.forEach(fn => fn()); };
function showToast() {}
function formatRelativeTime() { return ''; }
// utils.js escapes the quote and backslash a focus key could carry; so does this.
const cssEscape = value => JSON.stringify(String(value)).slice(1, -1);
// The saved-list requests the table makes, answered by each test; deletes
// succeed at once.
const requests = [];
// The ones for the children of a row.
const childRequests = [];
function authFetch(url) {
  if (!url.startsWith('/v1/api/workstreams/saved')) {
    return Promise.resolve({ok: true, status: 200, headers: {get: () => ''}});
  }
  const list = new URL(url, 'http://page').searchParams.has('parent') ? childRequests : requests;
  return new Promise(resolve => list.push({url, resolve}));
}
// What the table draws on the next frame is drawn when the answers have settled.
let frames = [];
globalThis.requestAnimationFrame = fn => frames.push(fn);
const arrive = async () => { for (let i = 0; i < 10; i++) await new Promise(setImmediate); };
const settle = async () => {
  await arrive();
  const due = frames; frames = []; due.forEach(fn => fn());
};
async function answer(page, total, request = requests.shift()) {
  request.resolve({ok: true, status: 200, json: async () => ({workstreams: page, total})});
  await settle();
}
async function fail(status, request = requests.shift()) {
  request.resolve({ok: false, status, json: async () => ({})});
  await settle();
}
const asked = ({offset = 0, q = '', sort = 'updated', order = 'desc'} = {}) =>
  savedListUrl({limit: 20, offset, q, sort, order});
function element(id, tag = 'div') {
  const el = new FakeElement(tag); elements.set(id, el); return el;
}
// As in a browser, only a control or something with a tabindex takes the focus.
const takeFocus = FakeElement.prototype.focus;
FakeElement.prototype.focus = function() {
  const control = ['BUTTON', 'INPUT'].includes(this.tagName) && !this.disabled;
  if (control || this.hasAttribute('tabindex')) takeFocus.call(this);
};
const rows = (from, count) =>
  Array.from({length: count}, (_, i) => ({ws_id: 'ws-' + (from + i), name: 'n' + (from + i)}));
let mayDelete = true;
let mayOpen = true;
const opened = [];
const table = createSavedTable({
  headerEl: element('headers'), bodyEl: element('body'), footerEl: element('footer'),
  paginationEl: element('pager'), filterEl: element('filter', 'input'),
  errorEl: element('error'), errorTextEl: element('error-text'),
  columns: [SavedColumns.name(), SavedColumns.last()], noun: 'session',
  canDeleteAny: () => mayDelete,
  canActivate: () => mayOpen,
  onActivate: s => opened.push(s.ws_id),
  delete: {idPrefix: 'del', buttonId: 'del-button', buildDeleteRequest: () => ({url: '/x'})},
});
// The markup's error block starts hidden, with its Retry button inside.
const retryButton = Object.assign(new FakeElement('button'), {textContent: 'Retry'});
elements.get('error').hidden = true;
elements.get('error').appendChild(retryButton);
const pager = elements.get('pager');
const body = elements.get('body');
const footer = elements.get('footer');
const pageLabel = () => pager.children[1].textContent;
const next = () => pager.children[2].onclick();
const pending = () => body.classList.contains('is-pending') && body.getAttribute('aria-busy') === 'true';
async function open(page, total) { table.load(); await answer(page, total); }
"""


def _run(body: str) -> None:
    source = FAKE_DOM + _SETUP.replace(
        "let mayDelete", demodulize(_ROOT / "shared_static/cards.js") + "\nlet mayDelete", 1
    )
    result = run_node_source(source + "\n" + body)
    assert result.returncode == 0, result.stderr


def test_pager_asks_for_the_next_page():
    _run(r"""
table.load();
assert.equal(body.children[0].textContent, 'Loading…');
assert.equal(footer.textContent, '');
assert.equal(requests[0].url, '/v1/api/workstreams/saved?limit=20&sort=updated&order=desc');
await answer(rows(0, 20), 45);
assert.equal(body.children.length, 20);
assert.equal(footer.textContent, 'Showing 1–20 of 45 sessions');
assert.equal(pageLabel(), '1 / 3');

next();
assert.equal(requests[0].url, '/v1/api/workstreams/saved?limit=20&offset=20&sort=updated&order=desc');
// Until the new page arrives the pager still describes the rows on screen.
assert.equal(pageLabel(), '1 / 3');
await answer(rows(20, 20), 45);
assert.equal(pageLabel(), '2 / 3');
assert.equal(footer.textContent, 'Showing 21–40 of 45 sessions');
assert.equal(body.children[0].dataset.wsId, 'ws-20');
""")


def test_one_request_is_out_at_a_time():
    """Refreshes coalesce into one more request; a click waits for the one
    out, and an answer for a query the user left is dropped."""
    _run(r"""
await open(rows(0, 20), 45);
table.load(); table.load(); table.load();
assert.equal(requests.length, 1);
await answer(rows(0, 20), 45);
assert.equal(requests.length, 1, 'one more after it, however many calls came');
await answer(rows(0, 20), 45);
assert.equal(requests.length, 0);

// The user pages while a refresh is out: the click waits for it.
table.load();
const refresh = requests.shift();
next();
assert.equal(requests.length, 0);
// A repeat of the click asks for nothing more.
next();
await answer([{ws_id: 'stale'}], 45, refresh);
assert.equal(body.children[0].dataset.wsId, 'ws-0', 'the refresh was for the page left');
assert.equal(requests.length, 1);
assert.equal(requests[0].url, asked({offset: 20}));
await answer(rows(20, 20), 45);
assert.equal(pageLabel(), '2 / 3');
assert.equal(requests.length, 0);
""")


def test_search_and_sort_start_from_the_first_page():
    _run(r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);

const filter = elements.get('filter');
filter.value = '  notes ';
filter.dispatch('input'); flushTimers();
assert.equal(requests[0].url, '/v1/api/workstreams/saved?limit=20&q=notes&sort=updated&order=desc');
await answer([], 0);
assert.equal(body.children[0].textContent, 'No sessions match “notes”');
// The live footer says so to screen readers only.
assert.equal(footer.textContent, '');
assert.equal(footer.children.at(-1).className, 'sr-only');
assert.equal(footer.children.at(-1).textContent, 'No sessions match “notes”');
// The same settled text is not a new search.
filter.dispatch('input'); flushTimers();
assert.equal(requests.length, 0);

table.load();
await answer(rows(0, 3), 3);
assert.equal(footer.textContent, '3 sessions match “notes”');
elements.get('headers').children[0].onclick();  // NAME: text sorts A→Z first
assert.equal(requests[0].url, asked({q: 'notes', sort: 'name', order: 'asc'}));
// A button does not expose aria-sort, so the name carries the order.
const name = elements.get('headers').children[0];
assert.equal(name.getAttribute('aria-sort'), null);
assert.equal(name.getAttribute('aria-label'), 'Sort by NAME, sorted ascending');
assert.equal(elements.get('headers').children[1].getAttribute('aria-label'), 'Sort by LAST');
""")


def test_a_page_emptied_by_deletion_steps_back():
    _run(r"""
await open(rows(0, 20), 41);
next(); await answer(rows(20, 20), 41);
next(); await answer(rows(40, 1), 41);
assert.equal(pageLabel(), '3 / 3');
// Its only row was deleted elsewhere: the third page no longer exists.
table.load();
await answer([], 40);
assert.equal(requests[0].url, asked({offset: 20}));
await answer(rows(20, 20), 40);
assert.equal(pageLabel(), '2 / 2');
""")


def test_an_emptied_list_steps_straight_back_to_the_first_page():
    _run(r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);
next(); await answer(rows(40, 5), 45);
// Everything was deleted elsewhere: one request, straight to the first page.
table.load();
await answer([], 0);
assert.equal(requests.length, 1);
assert.equal(requests[0].url, asked());
await answer([], 0);
assert.equal(requests.length, 0);
assert.equal(body.children[0].textContent, 'No saved items');
""")


def test_an_empty_page_the_count_still_covers_is_not_refetched():
    """Rows can vanish between the count and the page query; show the empty
    page rather than asking for the same page again and again."""
    _run(r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);
next();
// The count still reaches this last page, but its rows are gone.
await answer([], 45);
assert.equal(requests.length, 0);
assert.equal(footer.textContent, '45 sessions');
// Not "no saved sessions": the list goes on, only not on this page.
assert.equal(body.children[0].textContent, 'No sessions on this page');
""")


def test_a_short_total_never_hides_rows_on_screen():
    _run(r"""
await open(rows(0, 3), undefined);
assert.equal(body.children.length, 3);
assert.equal(footer.textContent, '3 sessions');
""")


def test_a_failed_load_shows_the_error_and_drops_the_rows():
    _run(r"""
await open(rows(0, 20), 45);
next();
await fail(503);
assert.equal(elements.get('error').hidden, false);
assert.equal(elements.get('error-text').textContent, 'Could not load saved sessions (503).');
assert.equal(body.style.display, 'none');
assert.equal(footer.style.display, 'none');
// A re-render behind the error (names arriving) shows no old rows.
table.render();
assert.equal(body.children[0].dataset.wsId, undefined);
// Retry asks for the page that failed, says so while it is out, and clears
// the error once the page lands.
table.load();
assert.equal(requests[0].url, asked({offset: 20}));
assert.equal(retryButton.textContent, 'Retrying…');
assert.equal(elements.get('error').getAttribute('aria-busy'), 'true');
await fail(503);
assert.equal(retryButton.textContent, 'Retry', 'a second failure says Retry again');
assert.equal(elements.get('error').getAttribute('aria-busy'), null);
table.load();
await answer(rows(20, 20), 45);
assert.equal(elements.get('error').hidden, true);
assert.equal(retryButton.textContent, 'Retry');
// A refresh with no error showing leaves the hidden button alone.
table.load();
assert.equal(retryButton.textContent, 'Retry');
await answer(rows(20, 20), 45);
assert.equal(body.style.display, '');
assert.equal(body.children[0].dataset.wsId, 'ws-20');
""")


def test_a_rejection_without_a_reason_still_shows_the_error():
    _run(r"""
table.load(Promise.reject());
await settle();
assert.equal(elements.get('error').hidden, false);
assert.equal(elements.get('error-text').textContent, 'Could not load saved sessions.');
""")


def test_delete_mode_holds_every_fetch_until_it_ends():
    _run(r"""
element('del-button');
await open(rows(0, 20), 45);
table.controller.start();
assert.equal(elements.get('filter').disabled, true);
assert.equal(pager.style.display, 'none');
const header = elements.get('headers').children[0];
assert.equal(header.getAttribute('aria-disabled'), 'true');
// Both say why they stopped responding.
const hint = 'Search and sort pause while you select rows to delete';
assert.equal(elements.get('filter').title, hint);
assert.equal(header.title, hint);
header.onclick();
// A refresh (a session closed elsewhere) waits as well.
table.load();
assert.equal(requests.length, 0);
table.controller.cancel();
assert.equal(elements.get('filter').disabled, false);
assert.equal(elements.get('filter').title, '');
assert.equal(elements.get('headers').children[0].getAttribute('aria-disabled'), null);
assert.equal(elements.get('headers').children[0].title, '');
assert.equal(requests.length, 1, 'one fetch once delete mode ends');
assert.equal(requests[0].url, asked(), 'the sort did not change');
table.render();
assert.equal(requests.length, 1);

// An answer that lands after delete mode began waits for it too.
await answer(rows(0, 20), 45);
table.load();
const inFlight = requests.shift();
table.controller.start(); table.controller.toggleAll();
await answer([{ws_id: 'other'}], 1, inFlight);
assert.equal(table.controller.isSelected('ws-0'), true, 'the selection survives');
assert.equal(body.children.length, 20);
assert.equal(requests.length, 0);
table.controller.cancel();
assert.equal(requests.length, 1);
// So does a failure.
table.controller.start();
await fail(503);
assert.equal(elements.get('error').hidden, true);
assert.equal(body.children.length, 20);
table.controller.cancel();
assert.equal(requests.length, 1, 'asked again once delete mode ends');
""")


def test_a_refresh_held_by_delete_mode_follows_a_request_still_out():
    """The request out was sent before the change the refresh was for, so its
    answer does not stand in for the refresh."""
    _run(r"""
element('del-button');
await open(rows(0, 20), 45);
table.load();
const old = requests.shift();
table.controller.start();
table.load();  // a session closed elsewhere while rows are selected
table.controller.cancel();
assert.equal(requests.length, 0, 'one request is out at a time');
await answer(rows(0, 20), 45, old);
assert.equal(requests.length, 1, 'the refresh follows it');
assert.equal(requests[0].url, asked());
await answer(rows(1, 20), 44);
assert.equal(body.children[0].dataset.wsId, 'ws-1');
assert.equal(requests.length, 0);
""")


def test_a_search_settling_in_delete_mode_waits_for_it_to_end():
    _run(r"""
element('del-button');
await open(rows(0, 20), 45);
const filter = elements.get('filter');
filter.value = 'notes'; filter.dispatch('input');
table.controller.start();
flushTimers();  // the search settles after rows were selected
assert.equal(requests.length, 0);
table.controller.cancel();
assert.equal(requests.length, 1, 'one fetch once delete mode ends');
assert.equal(requests[0].url, asked({q: 'notes'}));
""")


def test_reset_forgets_the_search_page_and_answers_still_out():
    _run(r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);
const filter = elements.get('filter');
filter.value = 'notes'; filter.dispatch('input'); flushTimers();
await answer(rows(0, 3), 3);
table.reset();
assert.equal(filter.value, '');
assert.equal(body.children[0].textContent, 'Loading…');
table.load();
assert.equal(requests[0].url, asked(), 'the search and page are gone');
await answer(rows(0, 20), 45);

// A refresh is out when the identity changes again.  Its answer, though for
// the very query the table asks for next, changes nothing and asks for nothing.
table.load();
const old = requests.shift();
table.reset();
table.load();
await answer([{ws_id: 'stale'}], 1, old);
assert.equal(body.children[0].textContent, 'Loading…');
assert.equal(requests.length, 1);
await answer([{ws_id: 'current'}], 1);
assert.equal(body.children[0].dataset.wsId, 'current');
assert.equal(requests.length, 0);
""")


def test_load_waits_for_what_the_first_page_needs():
    _run(r"""
let names;
table.load(new Promise(resolve => { names = resolve; }));
await answer(rows(0, 3), 3);
assert.equal(body.children[0].textContent, 'Loading…');
names(); await settle();
assert.equal(body.children.length, 3);
""")


def test_rows_are_pending_until_their_page_arrives():
    _run(r"""
await open(rows(0, 20), 45);
assert.equal(pending(), false);
// A refresh leaves the rows on screen as they are.
table.load();
assert.equal(pending(), false);
await answer(rows(0, 20), 45);
next();
assert.equal(pending(), true, 'the rows on screen are about to be replaced');
await answer(rows(20, 20), 45);
assert.equal(pending(), false);
assert.equal(body.getAttribute('aria-busy'), null);

// A failed fetch drops them along with the rows.
next();
await fail(503);
assert.equal(pending(), false);

// Rows selected for deletion never look pending; their fetch waits.
element('del-button');
table.load(); await answer(rows(40, 5), 45);
pager.children[0].onclick();
assert.equal(pending(), true);
table.controller.start();
assert.equal(pending(), false);
""")


def test_prev_and_next_step_from_the_page_on_screen():
    """A request still out must not move where they lead."""
    _run(r"""
await open(rows(0, 20), 80);
next(); await answer(rows(20, 20), 80);
assert.equal(pageLabel(), '2 / 4');
next();
assert.equal(requests[0].url, asked({offset: 40}));
next();
assert.equal(requests.length, 1, 'Next again asks for the page already out');
pager.children[0].onclick();
// The page out is one the user has left; Prev led back from the page on screen.
await answer(rows(40, 20), 80);
assert.equal(requests[0].url, asked());
await answer(rows(0, 20), 80);
assert.equal(pageLabel(), '1 / 4');
""")


def test_focus_moves_to_the_rebuilt_control():
    _run(r"""
await open(rows(0, 20), 45);
pager.children[2].focus();
next();
await answer(rows(20, 20), 45);
assert.equal(document.activeElement, pager.children[2], 'focus stays on Next');
next();
await answer(rows(40, 5), 45);
assert.equal(pager.children[2].disabled, true);
assert.equal(document.activeElement, pager.children[0], 'the last page hands focus to Prev');

// Sorting from the keyboard keeps focus on the header.
const headers = elements.get('headers');
headers.children[0].focus();
headers.children[0].onkeydown({key: 'Enter', preventDefault() {}});
assert.equal(document.activeElement, headers.children[0]);
assert.equal(document.activeElement.getAttribute('aria-label'), 'Sort by NAME, sorted ascending');
await answer(rows(0, 20), 45);
assert.equal(document.activeElement, headers.children[0]);

// A refresh that reorders the rows keeps focus on the same row.
body.children[3].focus();
table.load();
await answer(rows(0, 20).reverse(), 45);
assert.equal(document.activeElement, body.children[16]);
assert.equal(document.activeElement.dataset.wsId, 'ws-3');

// Focus outside the table is left alone.
const filter = elements.get('filter');
filter.focus();
table.render();
assert.equal(document.activeElement, filter);
""")


def test_the_delete_button_follows_the_list_not_the_page():
    """Its place in the toolbar depends only on the viewer, so the search box
    never moves; whether it shows depends on the list, not the page."""
    _run(r"""
const button = element('del-button');
const shown = () => button.style.display === '' && button.style.visibility === '';
await open(rows(0, 20), 45);
assert.equal(shown(), true);
// A search that matches nothing keeps it.
const filter = elements.get('filter');
filter.value = 'zzz'; filter.dispatch('input'); flushTimers();
await answer([], 0);
assert.equal(shown(), true);
// An empty list hides it but keeps its place; so does a failed load.
filter.value = ''; filter.dispatch('input'); flushTimers();
await answer([], 0);
assert.equal(button.style.display, '');
assert.equal(button.style.visibility, 'hidden');
table.load(); await answer(rows(0, 20), 45);
table.load(); await fail(503);
assert.equal(button.style.display, '');
assert.equal(button.style.visibility, 'hidden');
// A viewer who may not delete gets no button, and no place for one.
mayDelete = false; table.render();
assert.equal(button.style.display, 'none');
""")


def test_search_waits_for_an_input_method_to_commit():
    _run(r"""
await open(rows(0, 20), 45);
const filter = elements.get('filter');
const onInput = filter._listeners.get('input')[0].fn;
filter.value = 'nih';
onInput({isComposing: true}); flushTimers();
assert.equal(requests.length, 0, 'text still being composed is not a search');
filter.value = 'nihon';
filter.dispatch('compositionend'); flushTimers();
assert.equal(requests.length, 1);
assert.equal(requests[0].url, asked({q: 'nihon'}));
""")


_DELETE_DIALOG = r"""
element('del-button'); element('del-dialog');
['bar', 'bar-count', 'bar-delete', 'bar-select-all', 'error', 'count', 'list', 'meta',
 'confirm-btn'].forEach(id => element('del-' + id));
let closeResults = null;
window.TurnstoneHatch = {
  openDialog(dialog, options) { closeResults = options.onClose; },
  setBusy() {},
};
const click = row => row.onclick({target: null, stopPropagation() {}});
const deleteSelected = async () => {
  table.controller.confirmSelection();
  table.controller.confirm();
  for (let i = 0; i < 20; i++) await Promise.resolve();
  assert.equal(requests.length, 0, 'nothing is fetched while the results are open');
  closeResults();
};
"""


def test_the_delete_dialog_says_that_sub_agents_go_too():
    """It says so of conversations.  A coordinator has children instead, and they stay, so
    a dialog that names only coordinators says nothing."""
    _run(
        _DELETE_DIALOG
        + r"""
const kinds = ['interactive', 'interactive', 'coordinator', 'coordinator'];
await open(rows(0, 4).map((row, i) => ({...row, kind: kinds[i]})), 4);
table.controller.start();
const dialog = elements.get('del-dialog');
const list = elements.get('del-list');
const says = (...picked) => {
  picked.forEach(i => click(body.children[i]));
  table.controller.confirmSelection();
  picked.forEach(i => click(body.children[i]));
  const note = list.querySelector('.ws-delete-note');
  // Heard as the dialog opens, like the line above the names.
  assert.equal(dialog.getAttribute('aria-describedby'),
    note ? 'del-count ' + note.id : 'del-count');
  assert.equal(list.children.length, picked.length + (note ? 1 : 0));
  return note && note.textContent;
};
assert.equal(says(0, 1), 'Their sub-agents are deleted with them.');
assert.equal(says(0), 'Its sub-agents are deleted with it.');
assert.equal(says(2), null);
assert.equal(says(2, 3), null);
assert.equal(says(0, 2), 'Their sub-agents are deleted with them.');
// The results name what happened, and no more.
click(body.children[0]);
await deleteSelected();
assert.equal(list.querySelector('.ws-delete-note'), null);
"""
    )


def test_closing_the_delete_results_drops_the_rows_and_fetches_once():
    _run(
        _DELETE_DIALOG
        + r"""
await open(rows(0, 20), 45);
table.controller.start();
table.load();  // a session closed elsewhere while rows are selected
click(body.children[0]); click(body.children[1]);
await deleteSelected();
assert.equal(table.controller.inMode(), false);
assert.equal(requests.length, 1, 'one fetch covers the waiting refresh and the deletions');
assert.equal(body.children.length, 18);
assert.equal(body.children[0].dataset.wsId, 'ws-2');
assert.equal(footer.textContent, 'Showing 1–18 of 43 sessions');
assert.equal(pending(), true, 'the rest wait for the fresh page');
"""
    )


def test_deleting_saved_sessions_says_so_to_the_open_tabs():
    """They have no tab of their own, but the tabs of their sub-agents may be open."""
    _run(
        _DELETE_DIALOG
        + r"""
const told = [];
window.TS_SHELL = {notifySessionClosed: (...args) => told.push(args)};
await open(rows(0, 20), 45);
table.controller.start();
click(body.children[0]); click(body.children[1]);
await deleteSelected();
assert.deepEqual(told, [['ws-0', 'deleted'], ['ws-1', 'deleted']]);
"""
    )


def test_closing_the_delete_results_fetches_even_with_nothing_waiting():
    _run(
        _DELETE_DIALOG
        + r"""
await open(rows(0, 20), 45);
table.controller.start();
click(body.children[0]);
await deleteSelected();
assert.equal(requests.length, 1, 'the deletion alone asks for the page again');
"""
    )


def test_an_answer_from_before_a_deletion_never_brings_the_rows_back():
    """A refresh was out when the rows were deleted and is still out when the
    results close: the page is asked for again, and the old answer is dropped
    whether it lands before the new one or after."""
    _run(
        _DELETE_DIALOG
        + r"""
const names = () => body.children.map(row => row.dataset.wsId);
for (const oldLandsFirst of [true, false]) {
  await open(rows(0, 20), 45);
  table.load();
  const old = requests.shift();
  table.controller.start();
  click(body.children[0]);
  await deleteSelected();
  assert.equal(requests.length, 1, 'the deletion asks again at once');
  assert.equal(requests[0].url, asked());
  if (oldLandsFirst) {
    await answer(rows(0, 20), 45, old);
    assert.equal(names().includes('ws-0'), false, 'the deleted row stays gone');
    assert.equal(pending(), true, 'the fresh page is still on its way');
  }
  await answer(rows(1, 20), 44);
  if (!oldLandsFirst) await answer(rows(0, 20), 45, old);
  assert.deepEqual(names(), rows(1, 20).map(row => row.ws_id));
  assert.equal(footer.textContent, 'Showing 1–20 of 44 sessions');
  assert.equal(pending(), false);
  assert.equal(requests.length, 0);
}
"""
    )


def test_deleting_a_whole_last_page_asks_for_the_page_before_it():
    _run(
        _DELETE_DIALOG
        + r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);
next(); await answer(rows(40, 5), 45);
table.controller.start(); table.controller.toggleAll();
await deleteSelected();
assert.equal(requests.length, 1, 'one fetch');
assert.equal(requests[0].url, asked({offset: 20}), 'for the last page that still exists');
assert.equal(pageLabel(), '2 / 2');
assert.equal(body.children[0].textContent, 'Loading…');
assert.equal(footer.textContent, '40 sessions');
"""
    )


def test_deleting_a_page_left_by_a_click_names_no_page_past_the_end():
    """Prev was clicked but its page had not landed: the rows deleted are the
    last page's, and the pager must not name a page that no longer exists."""
    _run(
        _DELETE_DIALOG
        + r"""
await open(rows(0, 20), 45);
next(); await answer(rows(20, 20), 45);
next(); await answer(rows(40, 5), 45);
pager.children[0].onclick();
const prev = requests.shift();
table.controller.start(); table.controller.toggleAll();
await answer(rows(20, 20), 45, prev);
await deleteSelected();
assert.equal(pageLabel(), '2 / 2');
assert.equal(requests[0].url, asked({offset: 20}));
"""
    )


def test_columns_drop_by_the_table_width_not_the_window():
    """A side rail or split pane narrows the table as much as a phone does.
    Columns drop one at a time, lowest rank first, until NAME has room for a
    long name and a skill chip; ID goes early, and the sorted column goes
    last."""
    _run(r"""
let resized = null;
globalThis.ResizeObserver = class {
  constructor(callback) { resized = callback; }
  observe() {}
};
globalThis.requestAnimationFrame = fn => { fn(); return 1; };
const wide = createSavedTable({
  headerEl: element('w-headers'), bodyEl: element('w-body'), footerEl: element('w-footer'),
  columns: [
    SavedColumns.name(), SavedColumns.persona(), SavedColumns.project(), SavedColumns.model(),
    SavedColumns.count('message_count', 'MSGS'), SavedColumns.ctx(), SavedColumns.last(),
    SavedColumns.id(),
  ],
  noun: 'session', canDeleteAny: () => true,
  delete: {idPrefix: 'w-del', buttonId: 'w-del-button', buildDeleteRequest: () => ({url: '/x'})},
});
const wheaders = elements.get('w-headers');
const headers = () => wheaders.children.map(h => h.dataset.focusKey.slice(5));
const header = key => wheaders.children.find(h => h.dataset.focusKey === 'sort:' + key);
const wbody = elements.get('w-body');
// An empty table shows no columns, so a resize leaves it alone.
resized([{contentRect: {width: 300}}]);
assert.equal(wbody.children.length, 0);
resized([{contentRect: {width: 1200}}]);
wide.load(); await answer(rows(0, 3), 3);
const all = ['name', 'persona', 'project', 'model', 'message_count', 'context_ratio', 'updated',
  'ws_id'];
assert.deepEqual(headers(), all);
// 646px of fixed columns, 53px of row overhead (padding, border and the
// delete-mode gutter): ID stays while NAME keeps 280px, the rest while it
// keeps 200px.
const at = width => { wbody.clientWidth = width; wide.render(); return headers(); };
const without = (...gone) => all.filter(key => !gone.includes(key));
assert.deepEqual(at(979), all);
assert.deepEqual(at(978), without('ws_id'));
assert.deepEqual(at(823), without('ws_id'));
assert.deepEqual(at(822), without('ws_id', 'message_count'));
assert.deepEqual(at(751), without('ws_id', 'message_count'));
assert.deepEqual(at(750), without('ws_id', 'message_count', 'persona'));
assert.deepEqual(at(641), without('ws_id', 'message_count', 'persona'));
assert.deepEqual(at(640), without('ws_id', 'message_count', 'persona', 'project'));
assert.deepEqual(at(521), without('ws_id', 'message_count', 'persona', 'project'));
assert.deepEqual(at(520), ['name', 'context_ratio', 'updated']);
// NAME, CTX and LAST never go.
assert.deepEqual(at(120), ['name', 'context_ratio', 'updated']);

// A sort that keeps the columns redraws only the headers until its page lands.
at(1200);
const firstRow = wbody.children[0];
header('name').onclick();
assert.equal(wbody.children[0], firstRow);
await answer(rows(0, 3), 3);
// The sorted column goes last: PROJECT leaves before PERSONA now.
header('persona').onclick();
await answer(rows(0, 3), 3);
const wfooter = elements.get('w-footer');
assert.deepEqual(at(700), without('ws_id', 'message_count', 'project'));
assert.equal(wfooter.textContent, '3 sessions');
assert.deepEqual(at(400), ['name', 'context_ratio', 'updated']);
// Once it is gone too, the footer says what order the rows are in.
assert.equal(wfooter.textContent, '3 sessions · sorted by persona, ascending');
// Sorting by another column lets it go, and the rows redraw with the headers.
at(700);
header('updated').onclick();
assert.deepEqual(headers(), without('ws_id', 'message_count', 'persona'));
assert.equal(wbody.style['--saved-grid'], wheaders.style.gridTemplateColumns);
assert.equal(wbody.children[0].dataset.wsId, 'ws-0');
await answer(rows(0, 3), 3);

// Resizing alone re-renders when the columns that fit change.
wbody.clientWidth = 0;
resized([{contentRect: {width: 1200}}]);
assert.deepEqual(headers(), all);
resized([{contentRect: {width: 300}}]);
assert.equal(headers().length, 3);
resized([{contentRect: {width: 0}}]);  // hidden: keeps its last width
wide.render();
assert.equal(headers().length, 3);
""")


def test_a_skill_chip_names_its_skill():
    _run(r"""
await open([{ws_id: 'ws-1', title: 'A long title', launch_skill: 'code-review'}], 1);
const chip = body.querySelector('.skill-chip');
assert.equal(chip.title, 'code-review');
assert.equal(chip.querySelector('.skill-chip-label').textContent, 'code-review');
// A screen reader hears the skill with the row's name, and with its checkbox
// while rows are selected for deletion.
assert.equal(body.children[0].getAttribute('aria-label'), 'Resume: A long title (skill: code-review)');
element('del-button');
table.controller.start();
assert.equal(
  body.querySelector('.ws-card-check').getAttribute('aria-label'),
  'Select A long title (skill: code-review) for deletion',
);
""")


def test_dashboards_ask_only_for_what_the_server_accepts():
    """Every column either dashboard sorts by is a server sort key, and both
    search boxes stop at the server's search limit, so no click or search
    can draw a 400."""
    node_app = (_ROOT / "ui/static/app.js").read_text()
    console_app = (_ROOT / "console/static/app.js").read_text()
    source = (
        FAKE_DOM
        + "globalThis.window = {};\ndocument.getElementById = () => null;\n"
        + "function formatRelativeTime() { return ''; }\n"
        + demodulize(_ROOT / "shared_static/cards.js")
        + extract_braced(node_app, "function _initSavedWsTable() {")
        + extract_braced(console_app, "function _initSavedCoordTable() {")
        + r"""
let _wsTable = null, _coordTable = null;
function onAuthChange() {}
function _canActOnSavedSession() { return true; }
const keys = new Set();
createSavedTable = opts => {
  opts.columns.forEach(column => keys.add(column.key));
  return {render() {}, reset() {}, controller: {}};
};
_initSavedWsTable(); _initSavedCoordTable();
console.log(JSON.stringify([...keys]));
"""
    )
    result = run_node_source(source)
    assert result.returncode == 0, result.stderr
    keys = set(json.loads(result.stdout))
    assert "kind" in keys and "message_count" in keys and "child_count" in keys
    assert keys <= SAVED_WORKSTREAM_SORT_KEYS

    for page in ("ui/static/index.html", "console/static/index.html"):
        assert f'maxlength="{SAVED_SEARCH_MAX_CHARS}"' in (_ROOT / page).read_text(), page


def test_row_overhead_is_what_the_row_css_adds():
    """The column fitting reserves the row's padding, its left border and the
    delete-mode checkbox gutter; those live in CSS, so a change there must
    change ROW_OVERHEAD too."""
    cards_css = (_ROOT / "shared_static/cards.css").read_text()
    base_css = (_ROOT / "shared_static/base.css").read_text()
    cards_js = (_ROOT / "shared_static/cards.js").read_text()

    def rule(css: str, selector: str) -> str:
        match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
        assert match, selector
        return match.group(1)

    padding = re.search(r"padding:\s*\d+px\s+(\d+)px", rule(cards_css, ".saved-row .dash-row-main"))
    border = re.search(r"border-left:\s*(\d+)px", rule(base_css, ".dash-row "))
    gutter = re.search(
        r"padding-left:\s*(\d+)px", rule(cards_css, ".dash-row.ws-delete-mode .dash-row-main")
    )
    overhead = re.search(r"var ROW_OVERHEAD = (\d+);", cards_js)
    assert padding and border and gutter and overhead
    side = int(padding.group(1))
    assert int(overhead.group(1)) == 2 * side + int(border.group(1)) + int(gutter.group(1)) - side

    # The fold button has the gutter that the checkbox has, so the columns fit with it too, and
    # a name stays where it is when delete mode starts.
    folds = ".dash-table.has-folds "
    assert "padding-left: 0;" in rule(cards_css, folds + ".saved-row .dash-row-main")
    for selector in (
        folds + ".scell-name",
        ".dash-colheaders.has-folds",
        ".saved-children-line",
    ):
        assert gutter.group(1) + "px" in rule(cards_css, selector), selector


# --- Children under their parent (#1727) ------------------------------------

_CHILDREN = r"""
const row = id => body.children.find(el => el.dataset.wsId === id);
const shown = () => body.children.map(el => el.dataset.wsId || el.textContent || el.children.map(c => c.textContent).join(' '));
const fold = id => row(id).querySelector('.saved-fold');
const nameButton = id => row(id).querySelector('.scell-nm-btn');
const handlers = (el, name) => [
  el['on' + name], ...(el._listeners.get(name) || []).map(entry => entry.fn),
].filter(Boolean);
// As a browser does: the target's handlers, then each parent's.
function click(target) {
  let stopped = false;
  const event = {target, preventDefault() {}, stopPropagation() { stopped = true; }};
  for (let el = target; el && !stopped; el = el.parentNode) {
    handlers(el, 'click').forEach(fn => fn.call(el, event));
  }
}
const parentRow = (id, child_count, extra) => ({ws_id: id, name: id, child_count, ...extra});
const agent = (id, parent_ws_id, extra) => ({ws_id: id, name: id, parent_ws_id, sub_agent: true, child_count: 0, ...extra});
const child = (id, parent_ws_id, extra) => ({...agent(id, parent_ws_id, extra), sub_agent: false});
const agents = (from, count, parent) =>
  Array.from({length: count}, (_, i) => agent('a-' + (from + i), parent));
const askedChildren = (parent, offset = 0, limit = 50) =>
  savedListUrl({limit, offset, parent, sort: 'updated', order: 'desc'});
const answerChildren = (page, total = page.length, request = childRequests.shift()) => answer(page, total, request);
const failChildren = (status = 503, request = childRequests.shift()) => fail(status, request);
const search = async text => {
  const filter = elements.get('filter');
  filter.value = text; filter.dispatch('input'); flushTimers();
};
"""


def _run_children(body: str) -> None:
    _run(_CHILDREN + body)


def test_a_key_press_on_the_fold_button_opens_nothing():
    """The fake page passes no event up to the parents, so every key handler
    between the button and the table is called with the button as target: a row
    that answered to Enter or Space would open the conversation."""
    _run_children(r"""
await open([parentRow('p', 2), parentRow('q', 0)], 2);
assert.equal(fold('p').tagName, 'BUTTON');
assert.equal(row('p').getAttribute('role'), 'group', 'no button inside a button');
for (const key of ['Enter', ' ']) {
  let calls = 0;
  const event = {key, target: fold('p'), stopPropagation() {},
    preventDefault() { throw new Error('the button never gets its click'); }};
  for (let el = fold('p'); el; el = el.parentNode) {
    for (const name of ['keydown', 'keyup', 'keypress']) {
      handlers(el, name).forEach(fn => { calls++; fn.call(el, event); });
    }
  }
  assert.deepEqual(opened, [], JSON.stringify(key) + ' opened it, ' + calls + ' handlers');
}
// A row without children is one button, as ever.
row('q').onkeydown({key: 'Enter', target: row('q'), preventDefault() {}});
assert.deepEqual(opened, ['q']);
""")


def test_a_click_on_the_fold_button_stays_off_the_row():
    _run_children(r"""
await open([parentRow('p', 2)], 1);
click(fold('p'));
assert.deepEqual(opened, []);
// The name opens it once, though the row around it listens too; so does a
// click anywhere else.
click(nameButton('p'));
assert.deepEqual(opened, ['p']);
click(row('p').querySelector('.scell-r'));
assert.deepEqual(opened, ['p', 'p']);
// Somebody who may not open it can still unfold it.
mayOpen = false; table.render();
assert.equal(nameButton('p'), null);
assert.equal(fold('p').getAttribute('aria-expanded'), 'true');
click(row('p'));
assert.equal(opened.length, 2);
""")


def test_unfolding_shows_the_children_and_leaves_the_page_alone():
    _run_children(r"""
await open([parentRow('p', 2), ...rows(0, 19)], 45);
const page = () => [footer.textContent, pageLabel()];
const before = page();
assert.equal(fold('p').getAttribute('aria-expanded'), 'false');
assert.equal(fold('p').getAttribute('aria-label'), 'Show 2 sub-agents and children of p');
assert.equal(fold('p').children.at(-1).textContent, '2');
click(fold('p'));
assert.deepEqual(childRequests.map(r => r.url),
  ['/v1/api/workstreams/saved?limit=50&parent=p&sort=updated&order=desc']);
assert.equal(fold('p').getAttribute('aria-expanded'), 'true');
assert.deepEqual(shown().slice(0, 3), ['p', 'Loading…', 'ws-0']);
await answerChildren([agent('a', 'p'), child('c', 'p', {child_count: 1})]);
assert.deepEqual(shown().slice(0, 4), ['p', 'a', 'c', 'ws-0']);
assert.deepEqual(page(), before);
// Folded and unfolded again: the same rows, without asking.
click(fold('p'));
assert.deepEqual(shown().slice(0, 2), ['p', 'ws-0']);
click(fold('p'));
assert.deepEqual(shown().slice(0, 4), ['p', 'a', 'c', 'ws-0']);
assert.equal(childRequests.length, 0);

// The next level, and no deeper than three steps to the right.
let parent = 'c';
for (const id of ['d', 'e', 'f']) {
  click(fold(parent));
  assert.equal(childRequests[0].url, askedChildren(parent));
  await answerChildren([child(id, parent, {child_count: 1})]);
  parent = id;
}
assert.deepEqual(shown().slice(0, 7), ['p', 'a', 'c', 'd', 'e', 'f', 'ws-0']);
assert.deepEqual(['p', 'c', 'd', 'e', 'f'].map(id => row(id).style['--saved-depth']),
  [undefined, 1, 2, 3, 3]);
assert.deepEqual(page(), before);
// Folding the top hides every level; unfolding brings them all back.
click(fold('p'));
assert.deepEqual(shown().slice(0, 2), ['p', 'ws-0']);
click(fold('p'));
assert.deepEqual(shown().slice(0, 7), ['p', 'a', 'c', 'd', 'e', 'f', 'ws-0']);
assert.equal(requests.length, 0);
""")


def test_only_the_spoken_label_says_what_a_child_is():
    """On screen the indent does, and the room is for the name and its skill."""
    _run_children(r"""
await open([parentRow('p', 1, {launch_skill: 'triage'}), child('c', 'elsewhere'), parentRow('q', 0)], 3);
click(fold('p'));
await answerChildren([agent('a', 'p')]);
const cell = id => row(id).querySelector('.scell-name').children.map(el => el.className);
assert.deepEqual(cell('p'), ['saved-slot', 'scell-nm scell-nm-btn', 'skill-chip']);
assert.deepEqual(['a', 'c', 'q'].map(cell), [['scell-nm'], ['scell-nm'], ['scell-nm']]);
assert.equal(row('c').getAttribute('aria-label'), 'Resume: c (child)');
assert.equal(row('a').getAttribute('aria-label'), 'Open: a (sub-agent)');
assert.equal(nameButton('p').getAttribute('aria-label'), 'Resume: p (skill: triage, 1 sub-agent or child)');
assert.equal(row('q').querySelector('.saved-count'), null);
""")


def test_the_fold_button_stands_left_of_the_name():
    """Where the checkbox is in delete mode, so only the spoken label has the count there.  In a
    search the number alone takes the button's place."""
    _run_children(r"""
element('del-button');
const cell = id => row(id).querySelector('.scell-name').children.map(el => el.className.split(' ')[0]);
const slot = id => row(id).querySelector('.saved-slot').children[0];
const text = el => el.children.at(-1).textContent;
await open([parentRow('p', 62, {launch_skill: 'triage'}), parentRow('q', 1250)], 2);
assert.deepEqual(cell('p'), ['saved-slot', 'scell-nm', 'skill-chip']);
assert.equal(slot('p'), fold('p'));
assert.equal(text(fold('p')), '62');
// The slot is as wide as three digits; the label has the number.
assert.equal(text(fold('q')), '1k+');
assert.equal(fold('q').getAttribute('aria-label'), 'Show 1250 sub-agents and children of q');
// On the button too, where the number is cut short.
assert.equal(fold('q').title, '1250 sub-agents and children');
assert.equal(fold('p').title, '');
table.controller.start();
assert.deepEqual(cell('p'), ['scell-nm', 'skill-chip']);
assert.equal(row('p').querySelector('.ws-card-check').getAttribute('aria-label'),
  'Select p (skill: triage, 62 sub-agents and children) for deletion');
table.controller.cancel();
await search('p'); await answer([parentRow('p', 62)], 1);
assert.deepEqual(cell('p'), ['saved-slot', 'scell-nm']);
assert.equal(slot('p').tagName, 'SPAN');
assert.equal(text(slot('p')), '62');
""")


def test_names_start_at_one_place_once_a_row_folds():
    """A list without such rows gives the button no room.  One that had a row keeps the room,
    so the names stay where they are in the next page, a search and delete mode."""
    _run_children(r"""
element('del-button');
const gutter = () => {
  const on = body.classList.contains('has-folds');
  assert.equal(elements.get('headers').classList.contains('has-folds'), on, 'the headers too');
  return on;
};
await open(rows(0, 20), 45);
assert.equal(gutter(), false);
next(); await answer([parentRow('p', 1), ...rows(20, 19)], 45);
assert.equal(gutter(), true);
next(); await answer(rows(40, 5), 45);
assert.equal(gutter(), true);
await search('n4'); await answer(rows(40, 5), 5);
assert.equal(gutter(), true);
table.controller.start();
assert.equal(gutter(), true);
table.controller.cancel();
// The next person's list starts over.
table.reset(); await open(rows(0, 3), 3);
assert.equal(gutter(), false);
""")


def test_show_more_adds_the_rest_once():
    _run_children(r"""
await open([parentRow('p', 62)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 62);
const more = () => body.querySelector('.saved-more');
assert.equal(more().textContent, 'Show more (50 of 62)');
assert.equal(more().getAttribute('aria-label'), 'Show more (50 of 62) of p');
more().focus();
click(more());
assert.equal(more().textContent, 'Loading…');
assert.equal(document.activeElement, more());
click(more());
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p', 50)], 'asked once');
// One more child arrived meanwhile, so the last one shown comes again.
await answerChildren(agents(49, 13, 'p'), 62);
assert.equal(more(), null);
const ids = shown().slice(1);
assert.equal(ids.length, 62);
assert.equal(new Set(ids).size, 62);
assert.equal(document.activeElement, row('a-50'), 'on to the first new row');

// A refresh asks for as many steps of 50 as are shown, in one request.
table.load(); await answer([parentRow('p', 62)], 1);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p', 0, 100)]);
assert.equal(shown()[1], 'a-0', 'the old ones stay until the answer');
await answerChildren(agents(100, 62, 'p'), 62);
assert.equal(shown()[1], 'a-100');
assert.equal(shown().length, 63);
assert.equal(childRequests.length, 0);
""")


def test_a_refresh_asks_for_no_more_than_the_server_gives():
    """The server answers with 200 rows at most; the rest are behind "Show more" again."""
    cards_js = (_ROOT / "shared_static/cards.js").read_text()
    most = re.search(r"var CHILDREN_MAX = (\d+);", cards_js)
    assert most and int(most.group(1)) == SAVED_PAGE_MAX_LIMIT
    _run_children(r"""
await open([parentRow('p', 260)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 260);
for (let from = 50; from < 250; from += 50) {
  click(body.querySelector('.saved-more'));
  await answerChildren(agents(from, 50, 'p'), 260);
}
assert.equal(shown().length, 252);
table.load(); await answer([parentRow('p', 260)], 1);
assert.equal(childRequests[0].url, askedChildren('p', 0, 200));
await answerChildren(agents(0, 200, 'p'), 260);
assert.equal(body.querySelector('.saved-more').textContent, 'Show more (200 of 260)');
""")


def test_a_refresh_waits_for_show_more():
    """The page lands while the next children are out: they are added, the focus goes to the
    first of them, and only then is the whole family asked for again."""
    _run_children(r"""
await open([parentRow('p', 62)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 62);
body.querySelector('.saved-more').focus();
click(body.querySelector('.saved-more'));
table.load(); await answer([parentRow('p', 62)], 1);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p', 50)]);
await answerChildren(agents(50, 12, 'p'), 62);
assert.equal(document.activeElement, row('a-50'));
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p', 0, 100)]);
await answerChildren(agents(0, 62, 'p'), 62);
assert.equal(shown().length, 63);
assert.equal(document.activeElement, row('a-50'));

// The same when both answers are there before anything is drawn.
table.reset(); table.load(); await answer([parentRow('p', 62)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 62);
body.querySelector('.saved-more').focus();
click(body.querySelector('.saved-more'));
table.load(); await answer([parentRow('p', 62)], 1);
for (const page of [agents(50, 12, 'p'), agents(0, 62, 'p')]) {
  childRequests.shift().resolve(
    {ok: true, status: 200, json: async () => ({workstreams: page, total: 62})});
  await arrive();
}
await settle();
assert.equal(document.activeElement, row('a-50'));
""")


def test_show_more_starts_over_when_the_list_moved_under_it():
    _run_children(r"""
await open([parentRow('p', 51)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 51);
click(body.querySelector('.saved-more'));
// The offset skips a child: nothing new, though the count names one more.
await answerChildren([agent('a-49', 'p')], 51);
assert.equal(childRequests[0].url, askedChildren('p'));
await answerChildren(agents(1, 50, 'p'), 51);
assert.equal(childRequests.length, 0, 'once, and not for ever');
// The one that was missed is a click away.
assert.equal(body.querySelector('.saved-more').textContent, 'Show more (50 of 51)');
click(body.querySelector('.saved-more'));
await answerChildren([agent('a-51', 'p')], 51);
assert.equal(shown().length, 52);
""")


def test_children_that_fail_to_load_can_be_asked_for_again():
    _run_children(r"""
await open([parentRow('p', 60), parentRow('q', 0)], 2);
click(fold('p'));
await failChildren(503);
const line = () => body.querySelector('.saved-children-line');
const retry = () => body.querySelector('.saved-more');
assert.equal(line().children[0].textContent, 'Could not load the sub-agents and children.');
assert.equal(line().getAttribute('role'), 'alert');
assert.equal(retry().textContent, 'Retry');
retry().focus();
click(retry());
// The button stays while it tries again, and keeps the focus if that fails too.
assert.equal(retry().textContent, 'Loading…');
assert.equal(retry().getAttribute('aria-disabled'), 'true');
assert.equal(document.activeElement, retry());
click(retry());
assert.equal(childRequests.length, 1, 'asked once');
await failChildren(503);
assert.equal(document.activeElement, retry());
assert.equal(retry().getAttribute('aria-label'), 'Retry loading the children of p');
click(retry());
assert.equal(childRequests[0].url, askedChildren('p'));
await answerChildren(agents(0, 50, 'p'), 60);
assert.equal(shown().length, 53);
// "Show more" failing keeps what it was to add to.
click(retry());
await failChildren(503);
assert.equal(shown().length, 53);
assert.equal(line().children[0].textContent, 'Could not load more.');
click(retry());
assert.equal(childRequests[0].url, askedChildren('p', 50));
await answerChildren(agents(50, 10, 'p'), 60);
assert.equal(shown().length, 62);
// A refresh that fails does not: an old answer must not pass for a new one.
table.load(); await answer([parentRow('p', 60), parentRow('q', 0)], 2);
await failChildren(404);
assert.deepEqual(shown().map(text => text.slice(0, 14)), ['p', 'Could not load', 'q']);
// Folding forgets the failure.
click(fold('p')); click(fold('p'));
assert.equal(childRequests.length, 1);
""")


def test_an_answer_newer_than_the_page_corrects_the_count():
    _run_children(r"""
await open([parentRow('p', 3)], 1);
fold('p').focus();
click(fold('p'));
await answerChildren([agent('a', 'p')]);
assert.equal(fold('p').children.at(-1).textContent, '1');
// Nothing left to fold: the row is a button again and takes the focus.
table.load(); await answer([parentRow('p', 1)], 1);
await answerChildren([]);
assert.deepEqual(shown(), ['p']);
assert.equal(fold('p'), null);
assert.equal(document.activeElement, row('p'));
""")


def test_nothing_folds_in_a_search():
    _run_children(r"""
await open([parentRow('p', 1)], 1);
click(fold('p'));
await answerChildren([child('c', 'p')]);
await search('c');
await answer([child('c', 'p'), parentRow('p', 1)], 2);
assert.deepEqual(shown(), ['c', 'p'], 'a child comes once, as a match');
assert.equal(body.querySelector('.saved-fold'), null);
assert.equal(row('p').querySelector('.saved-count').textContent
  || row('p').querySelector('.saved-count').children[0].textContent, '1');
assert.equal(row('p').getAttribute('role'), 'button');
assert.equal(childRequests.length, 0);
// The search cleared, the row is still unfolded and asks anew.
await search('');
await answer([parentRow('p', 1)], 1);
assert.deepEqual(shown(), ['p', 'Loading…']);
await answerChildren([child('c', 'p')]);
assert.deepEqual(shown(), ['p', 'c']);
""")


def test_a_page_that_lands_asks_again_for_what_is_unfolded():
    _run_children(r"""
const first = [parentRow('p', 1), parentRow('q', 1), ...rows(0, 18)];
await open(first, 45);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 1})]);
click(fold('c'));
await answerChildren([agent('a', 'c')]);
click(fold('q'));
await answerChildren([agent('b', 'q')]);
click(fold('q'));  // folded: nothing to refresh
table.load(); await answer([parentRow('p', 1), parentRow('q', 1), ...rows(0, 18)], 45);
assert.deepEqual(shown().slice(0, 4), ['p', 'c', 'a', 'q'], 'the old ones stay');
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
// The answer for one level asks for the next.
await answerChildren([child('c', 'p', {child_count: 1}), agent('new', 'p')], 2);
assert.deepEqual(shown().slice(0, 5), ['p', 'c', 'a', 'new', 'q']);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('c')]);
await answerChildren([agent('a2', 'c')]);
assert.deepEqual(shown().slice(0, 5), ['p', 'c', 'a2', 'new', 'q']);
// What was folded came before this page, so it is asked for anew.
click(fold('q'));
assert.equal(childRequests[0].url, askedChildren('q'));
await answerChildren([agent('b', 'q')]);

// Another page drops them; the row that comes back is still unfolded.
next(); await answer(rows(20, 20), 45);
assert.equal(childRequests.length, 0);
pager.children[0].onclick(); await answer([parentRow('p', 1), ...rows(0, 19)], 45);
assert.deepEqual(shown().slice(0, 3), ['p', 'Loading…', 'ws-0'], 'no old children');
assert.equal(childRequests[0].url, askedChildren('p'));
""")


def test_one_request_is_out_for_the_children_of_a_row():
    """Pages that land meanwhile ask once more after it.  The older answer is shown until then:
    under steady events a row would else say "Loading…" for ever."""
    _run_children(r"""
await open([parentRow('p', 1)], 1);
click(fold('p'));
for (let i = 0; i < 3; i++) { table.load(); await answer([parentRow('p', 1)], 1); }
assert.equal(childRequests.length, 1);
await answerChildren([agent('old', 'p')]);
assert.deepEqual(shown(), ['p', 'old']);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
await answerChildren([agent('new', 'p')]);
assert.deepEqual(shown(), ['p', 'new']);
assert.equal(childRequests.length, 0);

// One that fails with another to follow says nothing, and takes nothing away.
table.load(); await answer([parentRow('p', 1)], 1);
table.load(); await answer([parentRow('p', 1)], 1);
await failChildren(503);
assert.deepEqual(shown(), ['p', 'new']);
await answerChildren([agent('newer', 'p')]);
assert.deepEqual(shown(), ['p', 'newer']);
""")


def test_a_page_that_another_follows_asks_only_for_what_is_missing():
    _run_children(r"""
const page = () => [parentRow('p', 2), parentRow('q', 1)];
await open(page(), 2);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 1}), agent('a', 'p')]);
click(fold('c'));
await answerChildren([agent('b', 'c')]);
// Ten sessions close, one after the other, and every page is late for the next.
table.load();
for (let i = 0; i < 9; i++) { table.load(); await answer(page(), 2); }
assert.equal(childRequests.length, 0);
assert.deepEqual(shown(), ['p', 'c', 'b', 'a', 'q'], 'the children stay as they are');
await answer(page(), 2);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
await answerChildren([child('c', 'p', {child_count: 1}), agent('a', 'p')]);
await answerChildren([agent('b', 'c')]);
// A row that comes back unfolded has no children to show, and doesn't wait.
table.load(); await answer([parentRow('q', 1)], 1);
table.load(); table.load(); await answer(page(), 2);
assert.equal(requests.length, 1);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
""")


def test_answers_of_one_frame_are_drawn_once():
    _run_children(r"""
await open([parentRow('p', 1), parentRow('q', 1)], 2);
click(fold('p')); click(fold('q'));
let draws = 0;
const replace = body.replaceChildren;
body.replaceChildren = function (...args) { draws++; return replace.apply(this, args); };
const [first, second] = childRequests.splice(0);
const give = (request, page) =>
  request.resolve({ok: true, status: 200, json: async () => ({workstreams: page, total: 1})});
give(first, [agent('a', 'p')]); give(second, [agent('b', 'q')]);
await settle();
assert.equal(draws, 1);
assert.deepEqual(shown(), ['p', 'a', 'q', 'b']);
// Nor again when something else drew them first.
table.load(); await answer([parentRow('p', 1), parentRow('q', 1)], 2);
draws = 0;
give(childRequests.shift(), [agent('a2', 'p')]);
await arrive();
table.render();
await settle();
assert.equal(draws, 1);
""")


def test_a_failure_is_announced_once():
    _run_children(r"""
await open([parentRow('p', 1), parentRow('q', 1)], 2);
click(fold('p'));
await failChildren(503);
const line = () => body.querySelector('.saved-children-line');
assert.equal(line().getAttribute('role'), 'alert');
click(fold('q'));
assert.equal(line().children[0].textContent, 'Could not load the sub-agents and children.');
assert.equal(line().getAttribute('role'), null, 'the line is new, the failure is not');
await answerChildren([agent('a', 'q')]);
click(line().querySelector('.saved-more'));
await failChildren(503);
assert.equal(line().getAttribute('role'), 'alert', 'the next one is');
""")


def test_focus_on_a_row_that_goes_moves_to_the_one_above():
    _run_children(r"""
const page = () => [parentRow('p', 1)];
const unfold = async () => {
  await answerChildren([child('c', 'p', {child_count: 2})]);
  await answerChildren([agent('a', 'c', {child_count: 1}), agent('b', 'c')]);
};
await open(page(), 1);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 2})]);
click(fold('c'));
await answerChildren([agent('a', 'c', {child_count: 1}), agent('b', 'c')]);
// The row itself goes, and its fold button: to its parent.
for (const control of [() => nameButton('a'), () => fold('a')]) {
  control().focus();
  table.load(); await answer(page(), 1);
  await answerChildren([child('c', 'p', {child_count: 2})]);
  await answerChildren([agent('b', 'c')]);
  assert.equal(document.activeElement, fold('c'));
  table.load(); await answer(page(), 1); await unfold();
}
// Its parent goes with it, as the refresh of both fails: one further up.
row('b').focus();
table.load(); await answer(page(), 1);
await failChildren(503);
assert.equal(document.activeElement, fold('p'));
""")


def test_a_page_that_fails_drops_the_children_too():
    _run_children(r"""
await open([parentRow('p', 1)], 1);
click(fold('p'));
await answerChildren([agent('a', 'p')]);
table.load(); await fail(503);
table.render();
assert.equal(row('a'), undefined);
table.load(); await answer([parentRow('p', 1)], 1);
assert.deepEqual(shown(), ['p', 'Loading…']);
""")


def test_reset_leaves_nothing_of_the_earlier_person():
    _run_children(r"""
await open([parentRow('p', 1), parentRow('q', 1)], 2);
click(fold('p'));
await answerChildren([agent('a', 'p', {name: 'a secret'})]);
click(fold('q'));
const out = childRequests.shift();
table.reset();
assert.deepEqual(shown(), ['Loading…']);
await answerChildren([agent('b', 'q', {name: 'a secret'})], 1, out);
assert.deepEqual(shown(), ['Loading…']);
// The next person sees the same rows, folded.
table.load(); await answer([parentRow('p', 1), parentRow('q', 1)], 2);
await answerChildren([agent('b', 'q')], 1, out);
assert.deepEqual(shown(), ['p', 'q']);
assert.equal(childRequests.length, 0);
assert.equal(fold('p').getAttribute('aria-expanded'), 'false');
""")


def test_folding_a_row_ignores_the_answer_still_out():
    _run_children(r"""
await open([parentRow('p', 1)], 1);
click(fold('p'));
const old = childRequests.shift();
click(fold('p'));
await answerChildren([agent('old', 'p')], 1, old);
assert.deepEqual(shown(), ['p']);
click(fold('p'));
assert.deepEqual(shown(), ['p', 'Loading…']);
await answerChildren([agent('new', 'p')]);
assert.deepEqual(shown(), ['p', 'new']);
""")


def test_delete_mode_holds_the_children_as_they_are():
    _run_children(r"""
element('del-button');
await open([parentRow('p', 60), parentRow('q', 1)], 2);
click(fold('p'));
await answerChildren([child('c', 'p'), ...agents(0, 49, 'p')], 60);
click(body.querySelector('.saved-more'));
const out = childRequests.shift();
table.controller.start();
assert.equal(body.querySelector('.saved-fold'), null, 'nothing folds');
assert.equal(body.querySelector('.saved-more'), null);
assert.equal(body.querySelector('.saved-children-line').children[0].textContent, '50 of 60 shown');
// The children that are conversations can be ticked; a sub-agent goes with
// its own, and has no box.
assert.equal(row('c').querySelector('.ws-card-check').getAttribute('aria-label'),
  'Select c (child) for deletion');
assert.equal(row('a-0').querySelector('.ws-card-check'), null);
assert.equal(row('a-0').getAttribute('role'), 'group');
table.controller.toggleAll();
assert.deepEqual(['p', 'q', 'c', 'a-0'].map(id => table.controller.isSelected(id)),
  [true, true, true, false]);
// An answer that lands now waits for the page that follows the mode.
await answerChildren(agents(49, 10, 'p'), 60, out);
assert.equal(row('a-50'), undefined);
table.controller.cancel();
assert.equal(requests.length, 1);
await answer([parentRow('p', 60), parentRow('q', 1)], 2);
assert.equal(childRequests[0].url, askedChildren('p'));
await answerChildren([child('c', 'p'), ...agents(0, 49, 'p')], 60);
assert.equal(childRequests.length, 0);
// The click whose answer was dropped has to be made again.
assert.equal(body.querySelector('.saved-more').textContent, 'Show more (50 of 60)');
""")


def test_a_sub_agent_shows_that_it_is_deleted_with_its_conversation():
    _run_children(r"""
element('del-button');
await open([parentRow('p', 2)], 1);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 1}), agent('a', 'p', {child_count: 1})]);
click(fold('c')); await answerChildren([agent('b', 'c')]);
click(fold('a')); await answerChildren([agent('d', 'a')]);
const marked = () => ['p', 'c', 'b', 'a', 'd'].filter(id => row(id).classList.contains('ws-selected'));
assert.equal(row('a').title, '');
table.controller.start();
assert.equal(row('a').title, 'Deleted with its conversation');
assert.deepEqual(marked(), []);
// At every level, but not a child, which has a box of its own, nor its own.
click(row('p'));
assert.deepEqual(marked(), ['p', 'a', 'd']);
click(row('c'));
assert.deepEqual(marked(), ['p', 'c', 'b', 'a', 'd']);
click(row('p'));
assert.deepEqual(marked(), ['c', 'b']);
// The same in a redraw.
table.render();
assert.deepEqual(marked(), ['c', 'b']);
table.controller.toggleAll();
assert.deepEqual(marked(), ['p', 'c', 'b', 'a', 'd']);
table.controller.cancel();
assert.deepEqual(marked(), []);
""")


def test_deleting_a_child_leaves_the_total_of_the_page():
    _run(
        _CHILDREN.replace("function click(", "function clickOn(")
        + _DELETE_DIALOG
        + r"""
await open([parentRow('p', 3), ...rows(0, 19)], 45);
clickOn(fold('p'));
await answerChildren([child('c', 'p'), child('d', 'p'), agent('a', 'p')]);
table.load();
await answer([parentRow('p', 3), ...rows(0, 19)], 45);
const out = childRequests.shift();
table.controller.start();
click(row('c'));
await deleteSelected();
assert.deepEqual(shown().slice(0, 4), ['p', 'd', 'a', 'ws-0'], 'it leaves at once');
assert.equal(footer.textContent, 'Showing 1–20 of 45 sessions');
assert.equal(fold('p').children.at(-1).textContent, '2');
// An answer from before the deletion doesn't bring it back.
await answerChildren([child('c', 'p'), child('d', 'p'), agent('a', 'p')], 3, out);
assert.equal(row('c'), undefined);
assert.equal(requests.length, 1);
await answer([parentRow('p', 2), ...rows(0, 19)], 45);
await answerChildren([child('d', 'p'), agent('a', 'p')]);
assert.deepEqual(shown().slice(0, 4), ['p', 'd', 'a', 'ws-0']);
"""
    )


_CLOSING = r"""
element('del-button');
// Sessions keep closing: every page that lands is followed by another.
const closing = async page => { table.load(); table.load(); await answer(page(), page().length); };
"""


def test_children_dropped_in_delete_mode_are_asked_for_while_sessions_keep_closing():
    """The row has nothing to show but "Loading…", so it can't wait for the last page."""
    _run_children(
        _CLOSING
        + r"""
const page = () => [parentRow('p', 1)];
await open(page(), 1);
click(fold('p'));
table.controller.start();
await answerChildren([agent('a', 'p')]);
table.controller.cancel();
await closing(page);
assert.equal(requests.length, 1, 'another page follows');
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
await answerChildren([agent('a', 'p')]);
assert.deepEqual(shown(), ['p', 'a']);
"""
    )


def test_a_refresh_dropped_in_delete_mode_is_asked_for_while_sessions_keep_closing():
    """There are children on screen, but their "Show more" would stay an idle "Loading…"."""
    _run_children(
        _CLOSING
        + r"""
const page = () => [parentRow('p', 62)];
await open(page(), 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 62);
table.load(); await answer(page(), 1);
table.controller.start();
await answerChildren(agents(0, 50, 'p'), 62);
table.controller.cancel();
await closing(page);
assert.equal(requests.length, 1, 'another page follows');
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
await answerChildren(agents(0, 50, 'p'), 62);
const more = () => body.querySelector('.saved-more');
assert.equal(more().textContent, 'Show more (50 of 62)');
// Settled, it waits for the last page again.
await answer(page(), 1);
await answerChildren(agents(0, 50, 'p'), 62);
await closing(page);
assert.equal(childRequests.length, 0);
"""
    )


def test_a_nested_row_dropped_in_delete_mode_is_asked_for_while_sessions_keep_closing():
    """Its parent is settled and waits for the last page, so no answer of the parent's comes to
    ask for it."""
    _run_children(
        _CLOSING
        + r"""
const page = () => [parentRow('p', 1)];
await open(page(), 1);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 1})]);
click(fold('c'));
table.controller.start();
await answerChildren([agent('a', 'c')]);
table.controller.cancel();
await closing(page);
assert.equal(requests.length, 1, 'another page follows');
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('c')]);
// Not again while it is out, nor once it is there.
await closing(page);
assert.equal(childRequests.length, 1);
await answerChildren([agent('a', 'c')]);
assert.deepEqual(shown(), ['p', 'c', 'a']);
assert.equal(childRequests.length, 0);
await closing(page);
assert.equal(childRequests.length, 0);
"""
    )


def test_a_row_left_without_children_asks_while_sessions_keep_closing():
    """All the children on screen were deleted, and there are more."""
    _run(
        _CHILDREN.replace("function click(", "function clickOn(")
        + _DELETE_DIALOG
        + _CLOSING
        + r"""
await open([parentRow('p', 52)], 1);
clickOn(fold('p'));
const family = Array.from({length: 50}, (_, i) => child('c-' + i, 'p'));
await answerChildren(family, 52);
table.controller.start();
family.forEach(({ws_id}) => click(row(ws_id)));
await deleteSelected();
await closing(() => [parentRow('p', 2)]);
assert.equal(requests.length, 1, 'another page follows');
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
"""
    )


def test_a_failure_waits_for_the_last_page_while_sessions_keep_closing():
    """It says so and has its Retry; asking with every page would only press a server that fails."""
    _run_children(
        _CLOSING
        + r"""
const page = () => [parentRow('p', 1)];
await open(page(), 1);
click(fold('p'));
await failChildren(503);
await closing(page);
assert.equal(childRequests.length, 0);
assert.equal(body.querySelector('.saved-more').textContent, 'Retry');
await answer(page(), 1);
assert.deepEqual(childRequests.map(r => r.url), [askedChildren('p')]);
"""
    )


def test_a_deletion_abandons_the_page_and_asks_anew_for_the_children():
    """A page and the children of both rows are out when a child is deleted.  No old answer
    brings it back, and none that was dropped leaves a row loading."""
    _run(
        _CHILDREN.replace("function click(", "function clickOn(")
        + _DELETE_DIALOG
        + r"""
const page = count => [parentRow('p', count), parentRow('q', 1)];
for (const order of ['old answers first', 'page first']) {
  table.reset();
  await open(page(2), 2);
  clickOn(fold('p'));
  await answerChildren([child('c', 'p'), child('d', 'p')]);
  table.load(); await answer(page(2), 2);  // the children of p are out again
  clickOn(fold('q'));
  const [ofP, ofQ] = childRequests.splice(0);
  table.load();
  const old = requests.shift();
  table.controller.start();
  click(row('c'));
  await deleteSelected();
  const oldAnswers = async () => {
    await answer(page(2), 2, old);
    await answerChildren([child('c', 'p'), child('d', 'p')], 2, ofP);
    await answerChildren([agent('a', 'q')], 1, ofQ);
    assert.equal(row('c'), undefined, order);
  };
  const newChildren = async () => {
    while (childRequests.length) {
      const request = childRequests.shift();
      const ofRow = new URL(request.url, 'http://page').searchParams.get('parent');
      await answerChildren(ofRow === 'p' ? [child('d', 'p')] : [agent('a', 'q')], 1, request);
      assert.equal(row('c'), undefined, order);
    }
  };
  assert.equal(requests.length, 1, 'the deletion asks again at once');
  if (order === 'old answers first') { await oldAnswers(); await newChildren(); }
  await answer(page(1), 2);
  if (order === 'page first') await oldAnswers();
  await newChildren();
  assert.deepEqual(shown(), ['p', 'd', 'q', 'a'], order);
  assert.equal(pending(), false);
  assert.equal(requests.length + childRequests.length, 0);
}
"""
    )


def test_a_deletion_corrects_the_count_that_is_on_screen():
    """The last page brought new rows, and asked for no children since another followed it."""
    _run(
        _CHILDREN.replace("function click(", "function clickOn(")
        + _DELETE_DIALOG
        + r"""
await open([parentRow('p', 2)], 1);
clickOn(fold('p'));
await answerChildren([child('c', 'p'), child('d', 'p')]);
table.load(); table.load();
await answer([parentRow('p', 2)], 1);
assert.equal(childRequests.length, 0);
table.controller.start();
await answer([parentRow('p', 2)], 1);
click(row('c'));
await deleteSelected();
assert.deepEqual(shown(), ['p', 'd']);
assert.equal(fold('p').children.at(-1).textContent, '1');

// A row deleted while its children are asked for is not asked about again.
await answer([parentRow('p', 1)], 1);
table.controller.start();
click(row('p'));
await deleteSelected();
await answerChildren([child('d', 'p')]);
assert.equal(childRequests.length, 0);
"""
    )


def test_focus_passes_over_a_row_that_cannot_take_it():
    """To somebody who may not open it, a row without children is no control."""
    _run_children(r"""
mayOpen = false;
await open([parentRow('p', 1)], 1);
click(fold('p'));
await answerChildren([child('c', 'p', {child_count: 1})]);
fold('c').focus();
assert.equal(document.activeElement, fold('c'));
// Its last child is gone, and its fold button with it.
table.load(); await answer([parentRow('p', 1)], 1);
await answerChildren([child('c', 'p')]);
assert.equal(row('c').getAttribute('role'), 'group');
assert.equal(document.activeElement, fold('p'));
""")


def test_focus_goes_to_the_first_new_row_only_right_after_show_more():
    _run_children(r"""
await open([parentRow('p', 120)], 1);
click(fold('p'));
await answerChildren(agents(0, 50, 'p'), 120);
const more = () => body.querySelector('.saved-more');
more().focus();
click(more());
await answerChildren(agents(50, 50, 'p'), 120);
assert.equal(document.activeElement, more(), 'there are still more');
// A refresh finds fewer, and the button goes: not back to a row of the last batch.
table.load(); await answer([parentRow('p', 90)], 1);
await answerChildren(agents(0, 90, 'p'), 90);
assert.equal(more(), null);
assert.equal(document.activeElement, fold('p'));
""")


def test_focus_stays_on_the_same_button_of_the_row():
    _run_children(r"""
await open([parentRow('p', 1)], 1);
fold('p').focus();
click(fold('p'));
assert.equal(document.activeElement, fold('p'));
await answerChildren([agent('a', 'p')]);
assert.equal(document.activeElement, fold('p'));
nameButton('p').focus();
table.render();
assert.equal(document.activeElement, nameButton('p'));
""")


def _run_on_both_pages(body: str) -> None:
    """Run ``body`` on the real table of each page, set up by its own app.js.  The fake shell
    writes the panes down, and so do the page's own ways to open a conversation."""
    _run_children(
        extract_braced((_ROOT / "ui/static/app.js").read_text(), "function _initSavedWsTable() {")
        + extract_braced(
            (_ROOT / "console/static/app.js").read_text(), "function _initSavedCoordTable() {"
        )
        + r"""
let _wsTable = null, _coordTable = null;
let mayWrite = true;
function onAuthChange() {}
function hasScope(scope) { return scope === 'read' || mayWrite; }
function _canActOnSavedSession() { return mayWrite; }
const panes = [];
window.TS_SHELL = {panes: {openPane: (...args) => panes.push(args)}};
function dashboardResumeSession(id) { panes.push(['resume', id]); }
for (const [page, init, get, id] of [
  ['node', _initSavedWsTable, () => _wsTable, 'dashboard-saved-cards'],
  ['console', _initSavedCoordTable, () => _coordTable, 'saved-coord-cards'],
]) {
  const list = element(id);
  init();
  const row = id => list.children.find(el => el.dataset.wsId === id);
  const fold = id => row(id).querySelector('.saved-fold');
  const press = id => (row(id).querySelector('.scell-nm-btn') || row(id));
  panes.length = 0;
  mayWrite = true;
"""
        + body
        + "}\n"
    )


def test_a_sub_agent_opens_to_be_read() -> None:
    _run_on_both_pages(r"""
  get().load();
  await answer([parentRow('chat', 1, {node_id: 'lab', kind: 'interactive'})], 1);
  click(fold('chat'));
  await answerChildren([agent('a', 'chat', {node_id: 'lab', child_count: 1, title: 'Read the log'})]);
  click(fold('a'));
  await answerChildren([agent('b', 'a', {node_id: ''})]);
  const tab = (name, nodeId) => ({nodeId, name, subAgent: true, conversationId: 'chat'});
  // On the node's own page there is no other node to ask.
  const lab = page === 'console' ? 'lab' : null;
  const expected = [
    ['interactive', 'a', tab('Read the log', lab)],
    // One level down it is still the conversation's; and it may have no node.
    ['interactive', 'b', tab('b', null)],
  ];
  click(press('a')); click(press('b'));
  assert.deepEqual(panes, expected, page);
  // To read it takes no more than that.
  mayWrite = false; get().render(); panes.length = 0;
  click(press('a')); click(press('b')); click(row('chat'));
  assert.deepEqual(panes, expected, page + ', as a reader');
  row('b').onkeydown({key: 'Enter', preventDefault() {}});
  assert.equal(panes.length, 3);
""")


def test_a_child_of_a_coordinator_opens_as_any_conversation() -> None:
    """Its sub-agents are its own, not the coordinator's."""
    _run_on_both_pages(r"""
  get().load();
  await answer([parentRow('coord', 1, {kind: 'coordinator'})], 1);
  click(fold('coord'));
  await answerChildren([child('c', 'coord', {node_id: 'lab', kind: 'interactive', child_count: 1})]);
  click(fold('c'));
  await answerChildren([agent('a', 'c', {node_id: 'lab'})]);
  click(press('c'));
  assert.deepEqual(panes.shift(),
    page === 'console' ? ['interactive', 'c', {nodeId: 'lab'}] : ['resume', 'c']);
  click(press('a'));
  assert.equal(panes[0][2].conversationId, 'c');
  mayWrite = false; get().render(); panes.length = 0;
  click(row('c'));
  assert.deepEqual(panes, [], 'a reader opens only the sub-agent');
""")
