"""governance.js: the role editor's coordinator-visibility confirm.

Revoking workstreams.view_all from a role that keeps admin.coordinator is a
visibility trade, not a capability one: the role still drives coordinators
(admin.coordinator never implies the flag — no backdoor) but switches to
exclusive mode on unfiled workstreams it did not create.  The editor confirms
before saving that exact trade; every other edit saves straight away.
"""

from __future__ import annotations

from pathlib import Path

from tests._js_harness_helpers import extract_braced, node_skip, run_node_source

pytestmark = node_skip

_GOV = Path(__file__).resolve().parents[1] / "turnstone" / "console" / "static" / "governance.js"

_HARNESS = """
import assert from 'node:assert/strict';
// Capture the confirm modal instead of opening it; the test drives its callback.
const modals = [];
function showConfirmModal(title, message, actionLabel, callback) {
  modals.push({title, message, actionLabel, callback});
}
// Record the saves instead of performing them.
const saves = [];
function _submitRoleShelfNow(url, fetchOpts) {
  saves.push({url, fetchOpts});
}
let _govRoles = [];
__FUNCTIONS__
"""

_SIGNATURE = "function _confirmCoordinatorVisibilityTrade(\n  revoked,\n  before,\n  url,\n  fetchOpts,\n  after,\n) {"


def _run(body: str) -> None:
    fn = extract_braced(_GOV.read_text(), _SIGNATURE)
    result = run_node_source(_HARNESS.replace("__FUNCTIONS__", fn) + "\n" + body)
    assert result.returncode == 0, result.stderr


def test_revoking_the_flag_from_a_coordinator_role_confirms_first() -> None:
    _run(
        """
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all"],
  {"admin.coordinator": true, "workstreams.view_all": true},
  "/v1/api/admin/roles/builtin-operator/overrides",
  {method: "PUT", body: JSON.stringify({grant: [], revoke: ["workstreams.view_all"]})},
);
assert.equal(shown, true, "the trade must confirm");
assert.equal(modals.length, 1, "one modal");
assert.equal(modals[0].title, "Restrict unfiled-workstream visibility");
assert.equal(
  modals[0].message,
  "This role can still drive coordinators (admin.coordinator \\u2611), " +
    "but will only see unfiled workstreams it created itself " +
    "(workstreams.view_all \\u2612). Continue?",
);
assert.equal(saves.length, 0, "nothing saved before the operator confirms");
modals[0].callback();
assert.equal(saves.length, 1, "confirming saves");
assert.equal(saves[0].url, "/v1/api/admin/roles/builtin-operator/overrides");
"""
    )


def test_revoking_the_flag_from_a_role_without_coordinator_saves_silently() -> None:
    _run(
        """
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all"],
  {"read": true, "workstreams.view_all": true},
  "/v1/api/admin/roles/builtin-viewer/overrides",
  {method: "PUT"},
);
assert.equal(shown, false, "no coordinator authority in play");
assert.equal(modals.length, 0);
"""
    )


def test_an_edit_that_also_drops_coordinator_does_not_confirm() -> None:
    """Custom-role path: the operator may remove admin.coordinator in the
    same edit — then the flag is moot and the warning would be noise."""
    _run(
        """
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all", "admin.coordinator"],
  null,
  "/v1/api/admin/roles/custom/roles",
  {method: "PUT"},
  ["read"],
);
assert.equal(shown, false, "coordinator is gone in the same edit");
assert.equal(modals.length, 0);
"""
    )


def test_a_custom_role_keeping_both_flag_and_coordinator_confirms() -> None:
    _run(
        """
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all"],
  null,
  "/v1/api/admin/roles/custom/roles",
  {method: "PUT"},
  ["read", "admin.coordinator"],
);
assert.equal(shown, true, "the trade applies to custom roles too");
assert.equal(modals.length, 1);
"""
    )


def test_edits_that_do_not_revoke_the_flag_never_confirm() -> None:
    _run(
        """
// Flag untouched: nothing to warn about.
assert.equal(
  _confirmCoordinatorVisibilityTrade(
    ["conversation.modify"],
    {"admin.coordinator": true},
    "/u",
    {},
  ),
  false,
);
// Empty diff (opened the editor, changed nothing): no save, no modal.
assert.equal(_confirmCoordinatorVisibilityTrade([], {"admin.coordinator": true}, "/u", {}), false);
assert.equal(modals.length, 0);
assert.equal(saves.length, 0);
"""
    )
