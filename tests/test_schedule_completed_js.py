"""admin.js: a disabled one-shot reads "completed" only when it ran at or after its instant."""

from __future__ import annotations

from pathlib import Path

from tests._js_harness_helpers import extract_braced, node_skip, run_node_source

pytestmark = node_skip

_ADMIN = Path(__file__).resolve().parents[1] / "turnstone" / "console" / "static" / "admin.js"


def test_completed_compares_at_the_schedulers_whole_second() -> None:
    """last_run is stored to the whole second (TS_FMT) while at_time keeps
    what was submitted, so a run in the same UTC second as a fractional
    at_time still counts as completed, whatever offset at_time carries."""
    completed = extract_braced(_ADMIN.read_text(), "function _schCompleted(s) {")
    result = run_node_source(
        "import assert from 'node:assert/strict';\n"
        + completed
        + """
const done = (last_run, at_time) => _schCompleted({last_run, at_time});
// Ran in the same UTC second as a fractional at_time.
assert.equal(done("2030-01-01T03:30:00", "2030-01-01T09:00:00.500+05:30"), true);
assert.equal(done("2030-01-01T03:30:00", "2030-01-01T03:30:00.500Z"), true);
assert.equal(done("2030-01-01T03:30:00", "2030-01-01T03:30:00.999-00:00"), true);
// Whole-second schedules are unchanged.
assert.equal(done("2030-01-01T03:30:00", "2030-01-01T09:00:00+05:30"), true);
assert.equal(done("2030-01-01T03:30:01", "2030-01-01T03:30:00.500Z"), true);
assert.equal(done("2030-01-01T03:29:59", "2030-01-01T03:30:00Z"), false);
// Re-armed later, or converted from a cron that had run, then given up.
assert.equal(done("2030-01-01T03:29:59", "2030-01-01T03:30:00.500Z"), false);
assert.equal(done("2029-12-31T03:30:00", "2030-01-01T09:00:00.500+05:30"), false);
// Never ran, or an unreadable time.
assert.equal(done(null, "2030-01-01T03:30:00Z"), false);
assert.equal(done("2030-01-01T03:30:00", null), false);
assert.equal(done("2030-01-01T03:30:00", "not a time"), false);
"""
    )
    assert result.returncode == 0, result.stderr
