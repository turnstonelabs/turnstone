"""The session instructions editor accepts multiline text and escapes markup."""

from pathlib import Path

from tests._js_harness_helpers import extract_braced, node_skip, run_node_source

pytestmark = node_skip


def test_instruction_editor() -> None:
    script = Path(__file__).parents[1] / "turnstone" / "console" / "static" / "admin.js"
    render = extract_braced(script.read_text(), "function _renderSettingRow(item) {")
    result = run_node_source(
        render
        + r"""
import assert from "node:assert/strict";
function escapeHtml(s) { return s.replaceAll("<", "&lt;").replaceAll(">", "&gt;"); }
const item = {key: "session.instructions", description: "Instructions",
              type: "str", value: "\nFirst\n\n</textarea>"};
const html = _renderSettingRow(item);
assert.match(html, /<textarea [^>]*data-setting-key="session.instructions"/);
// The HTML parser consumes the first newline immediately after <textarea>.
assert.ok(html.includes(">\n\nFirst\n\n&lt;/textarea&gt;</textarea>"));
assert.match(_renderSettingRow({...item, key: "other.instructions"}), /<input type="text"/);
"""
    )
    assert result.returncode == 0, result.stderr
