"""Open console pages follow each node's health, reachability and version (#1667).

Runs the page's real cluster-event handlers, and the rail's real glyph derivation, under node:
the glyph a person sees on the node's row is what the tests assert.
"""

from __future__ import annotations

from pathlib import Path

from tests._js_harness_helpers import extract_braced, node_skip, run_node_source

pytestmark = node_skip

_ROOT = Path(__file__).resolve().parent.parent
_APP = _ROOT / "turnstone/console/static/app.js"
_RAIL = _ROOT / "turnstone/shared_static/rail.js"


def _page() -> str:
    app = _APP.read_text()
    rail = _RAIL.read_text()
    return "\n".join(
        [
            "import assert from 'node:assert/strict';",
            "let renders = 0;",
            "const window = {};",
            "const scheduleRender = () => { renders++; };",
            "const renderFromState = () => {};",
            "const showToast = () => {};",
            "let clusterState = null;",
            extract_braced(app, "const STATE_DISPLAY = {") + ";",
            extract_braced(app, "function zeroStateCounts() {"),
            extract_braced(app, "function recomputeOverview() {"),
            extract_braced(app, "function buildNodeInfoFromSnapshot(node) {"),
            extract_braced(app, "function applySnapshot(data) {"),
            extract_braced(app, "function patchClusterState(data) {"),
            extract_braced(app, "function handleClusterEvent(data) {"),
            extract_braced(rail, "function nodeState(info) {"),
            "const glyph = (id) => nodeState(buildNodeInfoFromSnapshot(clusterState.nodes[id]));",
            "const entry = (id, over = {}) => ({",
            "  node_id: id, server_url: 'http://' + id, max_ws: 10, reachable: true,",
            "  reachable_reason: '', version: '1.9.5',",
            "  health: { status: 'ok', version: '1.9.5' }, aggregate: {}, ...over,",
            "});",
        ]
    )


def _run(script: str) -> None:
    result = run_node_source(_page() + "\n" + script)
    assert result.returncode == 0, result.stderr


def test_a_node_record_changes_the_rows_glyph_and_keeps_its_workstreams():
    _run(
        """
// A fresh install: no default model, so the node reports degraded.
handleClusterEvent({ type: 'snapshot', overview: {}, nodes: [
  { ...entry('node-1', { health: { status: 'degraded', version: '1.9.5' } }),
    workstreams: [{ id: 'w1', state: 'idle' }] },
] });
assert.equal(glyph('node-1'), 'attention');

// Sync to Nodes loads the model, and the node's record arrives.
renders = 0;
handleClusterEvent({ type: 'node_updated', ...entry('node-1') });
assert.equal(glyph('node-1'), 'idle');
assert.equal(renders, 1);
assert.deepEqual(clusterState.nodes['node-1'].workstreams, [{ id: 'w1', state: 'idle' }]);
assert.equal('type' in clusterState.nodes['node-1'], false);

// The console loses the node, then it comes back on a new version.
handleClusterEvent({ type: 'node_updated',
  ...entry('node-1', { reachable: false, reachable_reason: 'ConnectError' }) });
assert.equal(glyph('node-1'), 'error');
handleClusterEvent({ type: 'node_updated',
  ...entry('node-1', { version: '1.9.6', health: { status: 'ok', version: '1.9.6' } }) });
recomputeOverview();
assert.equal(glyph('node-1'), 'idle');
assert.deepEqual(clusterState.overview.versions, ['1.9.6']);
"""
    )


def test_a_rename_sets_the_title_of_a_conversation():
    # One created while the page is open has no title yet.  A coordinator's row never has one, in
    # the console's snapshot too.
    _run(
        """
handleClusterEvent({ type: 'snapshot', overview: {}, nodes: [
  { ...entry('node-1'), workstreams: [
    { id: 'loaded', name: 'old', title: 'old', kind: 'interactive' },
    { id: 'coordinator', name: 'old', title: '', kind: 'coordinator' },
    { id: 'other', name: 'other', title: 'other', kind: 'interactive' }] },
] });
handleClusterEvent({ type: 'ws_created', ws_id: 'created', node_id: 'node-1', name: 'old' });
for (const ws_id of ['loaded', 'coordinator', 'created'])
  handleClusterEvent({ type: 'ws_rename', ws_id, name: 'new' });
assert.deepEqual(
  clusterState.nodes['node-1'].workstreams.map((ws) => [ws.id, ws.name, ws.title]),
  [['loaded', 'new', 'new'], ['coordinator', 'new', ''], ['other', 'other', 'other'],
   ['created', 'new', 'new']]);
"""
    )


def test_a_node_discovered_after_load_is_filled_in_by_its_first_record():
    _run(
        """
handleClusterEvent({ type: 'snapshot', overview: {}, nodes: [] });
handleClusterEvent({ type: 'node_joined', node_id: 'node-2' });
assert.equal(clusterState.nodes['node-2'].version, '');
handleClusterEvent({ type: 'node_updated',
  ...entry('node-2', { version: '1.9.6', health: { status: 'degraded', version: '1.9.6' } }) });
assert.equal(glyph('node-2'), 'attention');
assert.equal(clusterState.nodes['node-2'].version, '1.9.6');
"""
    )


def test_a_record_for_a_node_the_page_lacks_is_dropped():
    # node_lost can overtake its node's last record; ids that name Object.prototype members are
    # ordinary ids, not a way past the check.
    _run(
        """
handleClusterEvent({ type: 'snapshot', overview: {}, nodes: [
  { ...entry('node-1'), workstreams: [] },
  { ...entry('node-2'), workstreams: [] },
] });
handleClusterEvent({ type: 'node_lost', node_id: 'node-2' });
renders = 0;
for (const id of ['node-2', 'constructor', 'toString', '__proto__']) {
  handleClusterEvent({ type: 'node_updated', ...entry(id) });
}
assert.deepEqual(Object.keys(clusterState.nodes), ['node-1']);
assert.equal(renders, 0);

handleClusterEvent({ type: 'node_joined', node_id: 'constructor' });
handleClusterEvent({ type: 'node_updated',
  ...entry('constructor', { health: { status: 'degraded' } }) });
assert.equal(glyph('constructor'), 'attention');
assert.deepEqual(Object.keys(clusterState.nodes), ['node-1', 'constructor']);
"""
    )
