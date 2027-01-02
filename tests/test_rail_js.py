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
const sections = {workspaces: document.createElement('div'), paneManager};
if (caps.cluster) sections.cluster = document.createElement('div');
html.append(...[sections.cluster, sections.workspaces].filter(Boolean));
mountRail(sections, caps);

// An item and the event as the contract has them; `ws_id` is the conversation.
const item = (ws_id, parent_ws_id, name, state = 'running') =>
  ({ws_id, parent_ws_id, name, state});
const subAgents = (ws_id, ...running_sub_agents) => send({
  type: 'ws_sub_agents', ws_id, running_sub_agents,
  ...(NODE && {node_id: NODE, project_id: 'p9', user_id: 'u1'}),
});
const nameOf = el => el.querySelector('.nm').textContent;
const row = name => sections.workspaces.querySelectorAll('.row').find(el => nameOf(el) === name);
// The rows, each indented by its level.
const tree = (root = sections.workspaces) => root.querySelectorAll('.row').map(el => {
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


# -- Redraws -------------------------------------------------------------------------------------


@_PAGES
def test_a_redraw_leaves_the_focus_to_nobody(page: str) -> None:
    """An approval question in the pane takes the cursor only where nobody has it."""
    _run(
        page,
        r"""
snapshot({id: 'c1', name: 'Fix the login page', running_sub_agents: [item('s1', 'c1', 'Read the log')]},
  {id: 'c2', name: 'Other', project_id: 'p1'});
const head = () => sections.workspaces.querySelector('.grp-head');
for (const control of [() => row('Other'), () => row('Read the log'), head]) {
  control().focus();
  equal(document.activeElement, control());
  stateEvent('c1', 'attention');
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
deepEqual(tree(), ['Fix the login page', '  Read the log', 'Other']);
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
const all = ['Fix the login page', '  Read the log', '    Unpack it', '  Try the form', 'Other'];
deepEqual(tree(), all);
equal(html.querySelectorAll('.rcount').length, 0);
// The next event replaces the list.
subAgents('c1', item('s1', 'c1', 'Read the log', 'attention'),
  item('t1', 's1', 'Unpack it', 'attention'), item('s2', 'c1', 'Try the form'));
deepEqual(tree(), all);
equal(row('Unpack it').getAttribute('aria-label'), 'Unpack it, attention, sub-agent');
equal(row('Unpack it').children[0].className, 'ui-glyph ui-glyph-attention');
subAgents('c1', item('s2', 'c1', 'Try the form'));
deepEqual(tree(), ['Fix the login page', '  Try the form', 'Other']);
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
assert(row('Read the log'), 'a turn that waits keeps its sub-agents');
stateEvent('c1', state);
deepEqual(tree(), ['Fix the login page', 'Other']);
stateEvent('c1', 'running');
deepEqual(tree(), ['Fix the login page', 'Other']);
""",
    )


@_PAGES
def test_a_snapshot_brings_the_list_and_an_absent_one_is_empty(page: str) -> None:
    _run(
        page,
        r"""
const c1 = {id: 'c1', name: 'Fix the login page'};
snapshot({...c1, running_sub_agents: [item('s1', 'c1', 'Read the log'), item('x1', 'gone', 'Lost')]});
deepEqual(tree(), ['Fix the login page', '  Read the log'], 'one without its parent is left out');
for (const none of [{}, {running_sub_agents: []}]) {
  snapshot({...c1, running_sub_agents: [item('s1', 'c1', 'Read the log')]});
  assert(row('Read the log'));
  snapshot({...c1, ...none});
  deepEqual(tree(), ['Fix the login page']);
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
deepEqual(tree(), ['Renamed', '  Read the log', '    Unpack it', '  Try the form', 'Other']);
// But no sub-agent works once the turn is over, also if the event was lost.
for (const state of ['idle', 'error']) {
  restRows = [{ws_id: 'c1', name: 'Renamed', state}];
  subAgents('c1', item('s1', 'c1', 'Read the log'));
  assert(row('Read the log'));
  await resyncRoster();
  flushFrames();
  deepEqual(tree(), ['Renamed', 'Other']);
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
deepEqual(tree(), ['Fix the login page', '  Read the log', '    Unpack it', '  Try the form',
  'Other', 'From the saved list']);
equal(row('Fix the login page').getAttribute('aria-label'), 'Fix the login page, running, interactive');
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


def test_sub_agents_stand_below_a_coordinators_child() -> None:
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
deepEqual(tree(), ['Nightly triage', '  Import', '  Backups', '    Read the log',
  '      Unpack it', 'Of another list', '  Alone']);
// Only a row at the left edge says its kind: the others need the room for their names.
const tags = sections.workspaces.querySelectorAll('.row').slice(1)
  .map(el => el.querySelector('.tag')?.textContent);
deepEqual(tags, ['COORD', undefined, undefined, undefined, undefined, 'INT', undefined]);
// And only a coordinator has a number.
equal(row('Nightly triage').querySelector('.rcount').textContent, '2');
equal(html.querySelectorAll('.rcount').length, 1);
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
deepEqual(tree(), ['Here', '  Read the log', '    Unpack it', 'There', '  Read the log']);
""",
    )


# -- Opening one ---------------------------------------------------------------------------------


@_PAGES
def test_a_sub_agent_opens_as_from_its_card(page: str) -> None:
    _run(
        page,
        _TWO_LEVELS
        + r"""
for (const name of ['Read the log', 'Unpack it', 'Fix the login page']) row(name).click();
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
for (const name of ['Unpack it', 'Backups', 'Nightly triage']) row(name).click();
deepEqual(opened, [
  ['interactive', 't1', {nodeId: 'n2', subAgent: true, name: 'Unpack it', conversationId: 'b1'}],
  ['interactive', 'b1', {nodeId: 'n2'}],
  ['coordinator', 'k1'],
]);
""",
    )
