"""governance.js: the role editor's coordinator-visibility confirm.

Revoking workstreams.view_all from a role that keeps admin.coordinator is a
visibility trade, not a capability one: the role still drives coordinators
(admin.coordinator never implies the flag — no backdoor) but switches to
exclusive mode on unfiled workstreams it did not create.  The editor confirms
before saving that exact trade; every other edit saves straight away.
"""

from __future__ import annotations

import re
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


# --- The builtin call site -------------------------------------------------
#
# The guard above is correct on its own; the defect it once masked was in the
# BUILTIN branch of _submitRoleShelf, which answered "does admin.coordinator
# survive?" from the role's shipped `permissions` column.  A builtin whose
# override layer GRANTS admin.coordinator keeps that column untouched, so the
# column reads "no coordinator" for a role that plainly has one and the
# confirm never fired — seen live on builtin-operator.  The custom-role branch
# was already correct, which is why a custom role reproduced the modal and the
# builtin did not.  These tests pin the call site, not just the guard.

_BUILTIN_SIGNATURE = "const isBuiltin = shelf.dataset.builtin === \"1\";"

# The rendered selection is what the role WILL hold; the shipped column is not.
_BUILTIN_CALL = re.compile(
    r"_confirmCoordinatorVisibilityTrade\(\s*revoke,\s*null,\s*url,\s*fetchOpts,\s*selected,\s*\)",
)


def test_builtin_call_site_answers_from_the_post_edit_selection() -> None:
    """The builtin branch must pass its toggle selection as ``after``.

    Passing ``baselineSet`` (or nothing) as the coordinator answer is the
    regression: overrides that grant admin.coordinator never touch the
    shipped column, so the baseline cannot see them.
    """
    src = _GOV.read_text()
    assert _BUILTIN_SIGNATURE in src, "the builtin branch moved — update this pin"
    assert _BUILTIN_CALL.search(src), (
        "the builtin confirm must be called as "
        "_confirmCoordinatorVisibilityTrade(revoke, null, url, fetchOpts, selected) "
        "— answering from baselineSet re-introduces the bug where a builtin "
        "that GRANTS admin.coordinator via overrides never confirms"
    )
    # The baseline set may still drive the grant/revoke DIFF (it must — the
    # server takes overrides, not a whole set).  It just may not answer the
    # coordinator question.
    assert "_confirmCoordinatorVisibilityTrade(revoke, baselineSet" not in src, (
        "baselineSet must not be passed as the coordinator answer"
    )


def test_builtin_with_granted_coordinator_confirms_the_trade() -> None:
    """phobos's exact scenario, driven through the guard the way the builtin
    branch now calls it.

    builtin-operator: shipped column has no admin.coordinator; the override
    layer grants it, so the editor shows it checked.  Revoking the flag must
    still confirm, because the role really does keep coordinator.
    """
    _run(
        """
// Shipped column (what dataset.baseline holds) — no coordinator anywhere.
const baselineSet = {read: true, write: true, "conversation.modify": true,
  "workstreams.view_all": true};
// Editor state after the operator un-ticks the flag: coordinator is still on.
const selected = ["read", "write", "conversation.modify", "admin.coordinator"];
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all"],
  null,
  "/v1/api/admin/roles/builtin-operator/overrides",
  {method: "PUT"},
  selected,
);
assert.equal(shown, true, "a granted coordinator survives, so the trade confirms");
assert.equal(modals.length, 1);
assert.equal(saves.length, 0, "the save waits for the operator");

// And the pre-fix answer, for the record: reading baselineSet here says "no
// coordinator", which is why this scenario used to save silently.
assert.equal(!baselineSet["admin.coordinator"], true,
  "the shipped column genuinely lacks coordinator — that is the whole bug");
assert.equal(
  _confirmCoordinatorVisibilityTrade(
    ["workstreams.view_all"], baselineSet, "/u", {},
  ),
  false,
  "the baseline-derived answer would have skipped the warning",
);
"""
    )


def test_builtin_dropping_coordinator_in_the_same_edit_does_not_confirm() -> None:
    """An operator removing coordinator AND the flag in one edit needs no
    warning — the flag is moot once coordinator is gone."""
    _run(
        """
const selected = ["read", "write"];  // neither coordinator nor the flag
const shown = _confirmCoordinatorVisibilityTrade(
  ["workstreams.view_all", "admin.coordinator"],
  null,
  "/v1/api/admin/roles/builtin-operator/overrides",
  {method: "PUT"},
  selected,
);
assert.equal(shown, false);
assert.equal(modals.length, 0);
"""
    )
