"""Run the rail (``shared_static/rail.js``) on the live state of each page.

The page around it is the real one: its event handler, its live state and the
``window.TS_APP`` seam are cut out of its ``app.js``, so an event goes in where
the stream hands it over and the test reads the rows a person would see.
"""

import json
from pathlib import Path

import pytest

from tests._js_harness_helpers import (
    BROWSER_FOCUS,
    FAKE_DOM,
    FULL_SELECTORS,
    PANE_DOM,
    QUEUED_FRAMES,
    demodulize,
    extract_braced,
    node_skip,
    run_node_source,
)

pytestmark = node_skip
_ROOT = Path(__file__).resolve().parents[1] / "turnstone"
_PAGES = pytest.mark.parametrize("page", ["console", "node"])

_SETUP = r"""
import {deepEqual, equal} from 'node:assert/strict';
// What rail.js imports.
const PROJECTS = {p1: 'Shop'};
const projectName = id => PROJECTS[id] || '';
const personaLabel = name => name;
const refreshProjects = () => {};
const refreshPersonas = () => {};
const onProjectsChange = () => {};
const onPersonasChange = () => {};
let signInAsSomebodyElse = null;
const onUserChange = fn => { signInAsSomebodyElse = fn; };
const showToast = () => {};
"""

_CONSOLE = r"""
let clusterState = null;
let currentView = 'home';
const currentFilter = {};
let tablesDrawn = 0;
const renderWsTable = () => { tablesDrawn += 1; };
const renderPagination = () => {};
const loadSavedCoordinators = () => {};
const send = data => { handleClusterEvent(structuredClone(data)); flushFrames(); };
// Every row stands on the node that `on` names, n1 if none does.
const snapshot = (...rows) => {
  const nodes = {};
  for (const {on = 'n1', ...row} of rows) {
    nodes[on] ||= {node_id: on, workstreams: []};
    nodes[on].workstreams.push({kind: 'interactive', state: 'running', node: on, ...row});
  }
  send({type: 'snapshot', nodes: Object.values(nodes)});
};
const stateEvent = (ws_id, state) => send({type: 'cluster_state', node_id: 'n1', ws_id, state});
const caps = {cluster: true};
const NODE = 'n1';
"""

_NODE = r"""
const workstreams = {};
let globalEvtSource = null;
let globalLastEventId = null;
let globalRetryDelay = 0;
globalThis.EventSource = class { close() {} };
let restRows = [];
let openAnswer = null;
const authFetch = async url =>
  ({ok: true, json: async () => url.endsWith('/open') ? openAnswer : {workstreams: restRows}});
const switchTab = () => fireRender();
const hideDashboard = () => {};
const showDashboard = () => {};
const send = data => {
  globalEvtSource.onmessage({data: JSON.stringify(data), lastEventId: ''});
  flushFrames();
};
const snapshot = (...rows) => send({
  type: 'node_snapshot', workstreams: rows.map(row => ({state: 'running', ...row})),
});
const stateEvent = (ws_id, state) => send({type: 'ws_state', ws_id, state});
const caps = {cluster: false};
const NODE = null;
"""

_MOUNT = r"""
const opened = [];
let active = null;
let activated = null;
const paneManager = {
  openPane: (...args) => opened.push(args),
  getActive: () => active,
  onActiveChange: fn => { activated = fn; },
};
window.TS_SHELL = {notifySessionClosed() {}};
FakeElement.prototype.blur = function() {
  if (document.activeElement === this) document.activeElement = document.body;
};
// As in a browser, the press gives the focus unless a listener prevents it.
const press = el => {
  let prevented = false;
  el.dispatchEvent({type: 'mousedown', bubbles: true, preventDefault() { prevented = true; }});
  if (!prevented) el.focus();
};
const sections = {workspaces: document.createElement('div'), paneManager};
if (caps.cluster) sections.cluster = document.createElement('div');
const elsewhere = document.createElement('button');
html.append(...[sections.cluster, sections.workspaces, elsewhere].filter(Boolean));
mountRail(sections, caps);

// An item and the event as the contract has them; `ws_id` is the conversation.
const item = (ws_id, parent_ws_id, name, state = 'running') =>
  ({ws_id, parent_ws_id, name, state});
const subAgents = (ws_id, ...running_sub_agents) => send({
  type: 'ws_sub_agents', ws_id, running_sub_agents,
  ...(NODE && {node_id: NODE, project_id: 'p9', user_id: 'u1'}),
});
const byKey = key => html.querySelector(`[data-focus-key="${key}"]`);
// A node's own page names no node, and a coordinator is on the console's.
const row = (id, node = NODE || '') => byKey(`row:${node}/${id}`);
const fold = (id, node = NODE || '') => byKey(`fold:${node}/${id}`);
const shown = el => { for (let at = el; at; at = at.parentNode) if (at.hidden) return false; return true; };
const nameOf = el => el.querySelector('.nm').textContent;
// The rows a person sees, each indented by its level.
const tree = (root = sections.workspaces) => root.querySelectorAll('.row').filter(shown).map(el => {
  let level = 0;
  for (let at = el; at !== root; at = at.parentNode) if (at.classList.contains('children')) level += 1;
  return '  '.repeat(level) + nameOf(el);
}).slice(root === sections.workspaces ? 1 : 0);
"""


def _functions(source: str, *names: str) -> str:
    return "\n".join(
        extract_braced(source, f"function {name}{args} {{")
        for name, args in (entry.split(" ", 1) for entry in names)
    )


def _slice(source: str, start: str, end: str) -> str:
    at = source.index(start)
    return source[at : source.index(end, at)]


def _page_source(page: str) -> str:
    """The live state of one page, from the event to the seam that the rail reads."""
    if page == "console":
        app = (_ROOT / "console/static/app.js").read_text(encoding="utf-8")
        return "\n".join(
            [
                _CONSOLE,
                _slice(app, "const STATE_DISPLAY =", "\n};") + "\n};",
                _functions(
                    app,
                    "applySnapshot (data)",
                    "patchClusterState (data)",
                    "scheduleRender ()",
                    "scheduleRailRender ()",
                    "zeroStateCounts ()",
                    "recomputeOverview ()",
                    "buildNodeInfoFromSnapshot (node)",
                    "renderFromState ()",
                    "_fireRenderSubs ()",
                    "handleClusterEvent (data)",
                    "_bucketByParent (wsList)",
                ),
                "let _renderTimer = null;",
                "let _railRenderTimer = null;",
                _slice(app, "window.TS_APP = window.TS_APP || {};", "// Resolve the cluster node"),
            ]
        )
    app = (_ROOT / "ui/static/app.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            _NODE,
            _functions(
                app,
                "connectGlobalSSE ()",
                "dashboardResumeSession (wsId)",
                "applyRosterSnapshot (list, opts)",
                "resyncRoster ()",
                "fireRender ()",
                "closeSessionPane (wsId, reason)",
                "renderTabBar ()",
                "updateTabIndicator (wsId, state, extra)",
                "getClusterState ()",
                "bucketByParent (list)",
            ),
            "let _rosterResyncInflight = null;",
            "const _renderSubs = [];",
            "let _renderScheduled = false;",
            _slice(app, "window.TS_APP = window.TS_APP || {};", "window.TS_APP.boot ="),
            "connectGlobalSSE();",
        ]
    )


def _run(page: str, steps: str) -> None:
    source = "\n".join(
        [
            FAKE_DOM,
            PANE_DOM,
            FULL_SELECTORS,
            BROWSER_FOCUS,
            QUEUED_FRAMES,
            _SETUP,
            _page_source(page),
            demodulize(_ROOT / "shared_static/rail.js"),
            _MOUNT,
            steps,
        ]
    )
    result = run_node_source(source)
    assert result.returncode == 0, result.stderr


# The conversation of most tests: two sub-agents, the first with one of its own.
_TWO_LEVELS = r"""
snapshot({id: 'c1', name: 'Fix the login page'}, {id: 'c2', name: 'Other'});
subAgents('c1', item('s1', 'c1', 'Read the log'), item('t1', 's1', 'Unpack it'),
  item('s2', 'c1', 'Try the form'));
"""


# -- Keyboard focus ------------------------------------------------------------------------------


@_PAGES
def test_the_focus_survives_a_redraw(page: str) -> None:
    """The rail is rebuilt on every state event, so a key press would else land nowhere."""
    _run(
        page,
        _TWO_LEVELS
        + r"""
snapshot({id: 'c1', name: 'Fix the login page', running_sub_agents: [item('s1', 'c1', 'Read the log')]},
  {id: 'c2', name: 'Other'}, {id: 'c3', name: 'Shoes', project_id: 'p1'});
const keys = ['dashboard', 'project:p1', row('c2').dataset.focusKey, fold('c1').dataset.focusKey];
if (NODE) keys.push('nodes', 'node:n1', 'state:running');
for (const key of keys) {
  const before = byKey(key);
  before.focus();
  equal(document.activeElement, before, key);
  stateEvent('c2', 'thinking');
  assert(!before.isConnected, 'the rail was not redrawn');
  equal(document.activeElement, byKey(key), key);
}
elsewhere.focus();
stateEvent('c2', 'running');
equal(document.activeElement, elsewhere);
""",
    )


@_PAGES
def test_what_had_the_focus_is_gone_so_the_row_above_takes_it(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
fold('c1').click();
fold('s1').click();
row('t1').focus();
// What it stands below ended: both rows go at once.
subAgents('c1', item('s2', 'c1', 'Try the form'));
equal(document.activeElement, row('c1'));
// A fold button goes with the last sub-agent, and its own row stays.
fold('c1').focus();
stateEvent('c1', 'idle');
equal(document.activeElement, row('c1'));
// Above c2 stands a folded sub-agent, which nobody sees.
subAgents('c1', item('s2', 'c1', 'Try the form'));
fold('c1').click();
assert(row('s2') && !shown(row('s2')));
row('c2').focus();
send({type: 'ws_closed', ws_id: 'c2', ...(NODE && {node_id: NODE})});
equal(document.activeElement, row('c1'));
""",
    )


@_PAGES
def test_a_mouse_click_leaves_no_focus_in_the_rail(page: str) -> None:
    """An approval question takes the cursor only where nobody has it."""
    _run(
        page,
        _TWO_LEVELS
        + r"""
snapshot({id: 'c1', name: 'Fix the login page', running_sub_agents: [item('s1', 'c1', 'Read the log')]},
  {id: 'c2', name: 'Other', project_id: 'p1'});
for (const el of [() => row('c2'), () => fold('c1'), () => byKey('project:p1')]) {
  // Also when the cursor was in an input line, or the keyboard had been here.
  for (const before of [elsewhere, row('c1')]) {
    before.focus();
    press(el());
    equal(document.activeElement, document.body);
    // A redraw before the button is released: no click will come.
    stateEvent('c2', 'thinking');
    equal(document.activeElement, document.body);
    el().click();
    stateEvent('c2', 'running');
    equal(document.activeElement, document.body);
  }
}
""",
    )


@_PAGES
def test_opening_a_pane_gives_the_focus_up_and_folding_keeps_it(page: str) -> None:
    """Also with Enter, so that a question in the pane can take it."""
    _run(
        page,
        _TWO_LEVELS
        + r"""
fold('c1').focus();
fold('c1').click();
stateEvent('c2', 'thinking');
equal(document.activeElement, fold('c1'));
// The page's pane manager tells the rail as soon as the pane is there.
paneManager.openPane = () => activated();
for (const id of ['c2', 's1']) {
  row(id).focus();
  row(id).click();
  equal(document.activeElement, document.body);
  stateEvent('c2', 'running');
  equal(document.activeElement, document.body);
}
""",
    )


def test_a_list_leaves_the_consoles_table_alone() -> None:
    """The table shows nothing of sub-agents, and a redraw would drop the focus in it."""
    _run(
        "console",
        _TWO_LEVELS
        + r"""
document.getElementById = () => document.createElement('div');
currentView = 'filtered';
subAgents('c1', item('s1', 'c1', 'Read the log'));
equal(fold('c1').children[1].textContent, '1');
equal(tablesDrawn, 0);
stateEvent('c1', 'attention');
equal(tablesDrawn, 1);
""",
    )


# -- The rows ------------------------------------------------------------------------------------


@_PAGES
def test_the_event_shows_the_sub_agents_at_work_on_every_level(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
deepEqual(tree(), ['Fix the login page', 'Other']);
equal(fold('c1').getAttribute('aria-expanded'), 'false');
equal(fold('c1').getAttribute('aria-label'), 'Show 2 sub-agents of Fix the login page');
equal(fold('c1').children[1].textContent, '2');
fold('c1').click();
equal(fold('c1').getAttribute('aria-expanded'), 'true');
deepEqual(tree(), ['Fix the login page', '  Read the log', '  Try the form', 'Other']);
equal(fold('s1').getAttribute('aria-label'), 'Show 1 sub-agent of Read the log');
fold('s1').click();
const open = ['Fix the login page', '  Read the log', '    Unpack it', '  Try the form', 'Other'];
deepEqual(tree(), open);
// The next event replaces the list, and what is unfolded stays so.
subAgents('c1', item('s1', 'c1', 'Read the log', 'attention'),
  item('t1', 's1', 'Unpack it', 'attention'), item('s2', 'c1', 'Try the form'));
deepEqual(tree(), open);
equal(row('t1').getAttribute('aria-label'), 'Unpack it, attention, sub-agent');
// A screen reader and the tab order meet the button first, beside the row and not in it.
equal(fold('c1').nextElementSibling, row('c1'));
fold('c1').click();
deepEqual(tree(), ['Fix the login page', 'Other']);
deepEqual(opened, [], 'folding opened something');
""",
    )


@_PAGES
def test_a_list_for_a_row_that_is_not_there_makes_none(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
send({type: 'ws_closed', ws_id: 'c1', ...(NODE && {node_id: NODE})});
subAgents('c1', item('s1', 'c1', 'Read the log'));
deepEqual(tree(), ['Other']);
""",
    )


@_PAGES
@pytest.mark.parametrize("state", ["idle", "error"])
def test_the_end_of_the_turn_empties_the_list(page: str, state: str) -> None:
    """Also when the event that said so was lost."""
    _run(
        page,
        _TWO_LEVELS
        + f"const state = {json.dumps(state)};"
        + r"""
stateEvent('c1', 'attention');
assert(fold('c1'), 'a turn that waits keeps its sub-agents');
stateEvent('c1', state);
equal(fold('c1'), null);
stateEvent('c1', 'running');
equal(fold('c1'), null);
""",
    )


@_PAGES
def test_a_snapshot_brings_the_list_and_an_absent_one_is_empty(page: str) -> None:
    _run(
        page,
        r"""
const c1 = {id: 'c1', name: 'Fix the login page'};
snapshot({...c1, running_sub_agents: [item('s1', 'c1', 'Read the log'), item('x1', 'gone', 'Lost')]});
fold('c1').click();
deepEqual(tree(), ['Fix the login page', '  Read the log'], 'one without its parent is left out');
for (const none of [{}, {running_sub_agents: []}]) {
  snapshot({...c1, running_sub_agents: [item('s1', 'c1', 'Read the log')]});
  assert(fold('c1'));
  snapshot({...c1, ...none});
  deepEqual(tree(), ['Fix the login page']);
  equal(fold('c1'), null);
}
""",
    )


def test_the_node_pages_refetch_says_nothing_about_sub_agents() -> None:
    """``GET /v1/api/workstreams`` has no such field, so what the stream said stays."""
    _run(
        "node",
        _TWO_LEVELS
        + r"""
restRows = [{ws_id: 'c1', name: 'Renamed', state: 'running'}];
await resyncRoster();
flushFrames();
deepEqual(tree(), ['Renamed', 'Other']);
assert(fold('c1'));
// But no sub-agent works once the turn is over, also if the event was lost.
for (const state of ['idle', 'error']) {
  restRows = [{ws_id: 'c1', name: 'Renamed', state}];
  subAgents('c1', item('s1', 'c1', 'Read the log'));
  assert(fold('c1'));
  await resyncRoster();
  flushFrames();
  equal(fold('c1'), null);
}
""",
    )


def test_opening_a_loaded_conversation_from_the_saved_list_keeps_its_row() -> None:
    """The saved list can be out of date, and the conversation at work."""
    _run(
        "node",
        _TWO_LEVELS
        + r"""
for (const ws_id of ['c1', 'new1']) {
  openAnswer = {ws_id, name: 'From the saved list'};
  dashboardResumeSession(ws_id);
  await new Promise(setImmediate);
  flushFrames();
}
deepEqual(tree(), ['Fix the login page', 'Other', 'From the saved list']);
assert(fold('c1'));
equal(row('c1').getAttribute('aria-label'), 'Fix the login page, running, interactive');
""",
    )


@_PAGES
def test_the_rail_changes_nothing_in_the_live_state(page: str) -> None:
    """Counts, tabs and tables read the same rows, and a sub-agent is none of them."""
    _run(
        page,
        _TWO_LEVELS
        + r"""
const state = window.TS_APP.getClusterState();
const before = JSON.stringify(state);
activated();
equal(JSON.stringify(state), before);
deepEqual(Object.values(state.nodes).flatMap(n => n.workstreams).map(ws => ws.id), ['c1', 'c2']);
""",
    )


def test_a_coordinator_is_always_open_and_its_child_folds() -> None:
    _run(
        "console",
        r"""
snapshot(
  {on: 'console', id: 'k1', name: 'Nightly triage', kind: 'coordinator', state: 'idle'},
  {id: 'b1', name: 'Import', parent_ws_id: 'k1'},
  {id: 'b2', name: 'Backups', parent_ws_id: 'k1', running_sub_agents: [
    item('s1', 'b2', 'Read the log'), item('t1', 's1', 'Unpack it')]},
  {id: 'b3', name: 'Of another list', parent_ws_id: 'gone', running_sub_agents: [
    item('s3', 'b3', 'Alone')]},
);
equal(fold('k1', 'console'), null);
equal(row('k1', 'console').querySelector('.rcount').textContent, '2');
deepEqual(tree(), ['Nightly triage', '  Import', '  Backups', 'Of another list']);
for (const id of ['b2', 's1', 'b3']) fold(id).click();
deepEqual(tree(), ['Nightly triage', '  Import', '  Backups', '    Read the log',
  '      Unpack it', 'Of another list', '  Alone']);
// Only a row at the left edge says its kind: the others need the room for their names.
const tags = ['k1', 'b1', 'b2', 's1', 't1', 'b3', 's3'].map(id =>
  row(id, id === 'k1' ? 'console' : 'n1').querySelector('.tag')?.textContent);
deepEqual(tags, ['COORD', undefined, undefined, undefined, undefined, 'INT', undefined]);
deepEqual(html.querySelectorAll('.rcount').length, 1);
""",
    )


@_PAGES
def test_a_project_counts_conversations_and_holds_their_sub_agents(page: str) -> None:
    _run(
        page,
        r"""
snapshot({id: 'c1', name: 'Fix the login page', project_id: 'p1', running_sub_agents: [
  item('s1', 'c1', 'One'), item('s2', 'c1', 'Two'), item('s3', 'c1', 'Three')]});
const group = sections.workspaces.querySelector('.proj-grp');
equal(group.querySelector('.gcount').textContent, '1');
fold('c1').click();
deepEqual(tree(group), ['Fix the login page', '  One', '  Two', '  Three']);
deepEqual(tree(), tree(group), 'a sub-agent fell out of its project');
""",
    )


def test_a_conversation_that_two_nodes_list_shows_each_ones_own_sub_agents() -> None:
    _run(
        "console",
        r"""
snapshot(
  {on: 'n1', id: 'c1', name: 'Here', running_sub_agents: [
    item('s1', 'c1', 'Read the log'), item('t1', 's1', 'Unpack it')]},
  {on: 'n2', id: 'c1', name: 'There', running_sub_agents: [item('s1', 'c1', 'Read the log')]},
);
fold('c1', 'n1').click();
activated();
deepEqual(tree(), ['Here', '  Read the log', 'There', '  Read the log']);
equal(fold('s1', 'n2'), null);
const ids = html.querySelectorAll('.children').map(el => el.id);
equal(new Set(ids).size, ids.length);
for (const node of ['n1', 'n2']) {
  fold('c1', node).focus();
  stateEvent('c1', 'attention');
  equal(document.activeElement, fold('c1', node));
}
""",
    )


# -- Opening one ---------------------------------------------------------------------------------


@_PAGES
def test_a_sub_agent_opens_as_from_its_card(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
fold('c1').click();
fold('s1').click();
for (const id of ['s1', 't1', 'c1']) row(id).click();
deepEqual(opened, [
  ['interactive', 's1', {nodeId: NODE, subAgent: true, name: 'Read the log', conversationId: 'c1'}],
  ['interactive', 't1', {nodeId: NODE, subAgent: true, name: 'Unpack it', conversationId: 'c1'}],
  ['interactive', 'c1', {nodeId: NODE ?? undefined}],
]);
active = {type: 'interactive', rawId: 't1'};
activated();
deepEqual(html.querySelectorAll('.open').filter(el => el.classList.contains('row')).map(nameOf),
  ['Unpack it']);
""",
    )


def test_below_a_coordinator_a_sub_agent_belongs_to_the_child_that_started_it() -> None:
    _run(
        "console",
        r"""
snapshot(
  {on: 'console', id: 'k1', name: 'Nightly triage', kind: 'coordinator'},
  {on: 'n2', id: 'b1', name: 'Backups', parent_ws_id: 'k1', running_sub_agents: [
    item('s1', 'b1', 'Read the log'), item('t1', 's1', 'Unpack it')]},
);
fold('b1', 'n2').click();
fold('s1', 'n2').click();
for (const id of ['t1', 'b1']) row(id, 'n2').click();
row('k1', 'console').click();
deepEqual(opened, [
  ['interactive', 't1', {nodeId: 'n2', subAgent: true, name: 'Unpack it', conversationId: 'b1'}],
  ['interactive', 'b1', {nodeId: 'n2'}],
  ['coordinator', 'k1'],
]);
""",
    )


@_PAGES
def test_somebody_elses_sign_in_folds_everything(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
fold('c1').click();
signInAsSomebodyElse();
stateEvent('c2', 'thinking');
deepEqual(tree(), ['Fix the login page', 'Other']);
""",
    )
