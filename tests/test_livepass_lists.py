"""Regression guards for the lists livepass page."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts/livepass.py"


def _load_livepass() -> Any:
    spec = importlib.util.spec_from_file_location("livepass_lists_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _page(tmp_path: Path) -> tuple[Any, str]:
    livepass = _load_livepass()
    livepass.build(tmp_path)
    return livepass, (tmp_path / "lists/livepass.html").read_text(encoding="utf-8")


def test_the_page_holds_both_tables_and_a_scene_for_each_state_that_it_documents(
    tmp_path: Path,
) -> None:
    livepass, page = _page(tmp_path)

    assert (tmp_path / "lists/shared").resolve() == _ROOT / "turnstone/shared_static"
    for found in (
        'id="dashboard-saved-ws"',
        'id="saved-coordinators"',
        "function _initSavedWsTable()",
        "function _initSavedCoordTable()",
        'id="ws-delete-dialog"',
        'id="coord-delete-dialog"',
    ):
        assert page.count(found) == 1, found
    documented = livepass.__doc__.split("Lists harness")[1].split("Sub-agent harness")[0]
    states = re.findall(r"(?:state=|\u00b7 )(\w+)\s+\(", documented)
    assert states == ["folded", "unfolded", "failed", "more", "search", "delete", "ticked"]
    assert re.findall(r"^        (\w+): \{ want:", page, re.M) == states


def test_its_scripts_are_valid_javascript(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node binary not available on PATH")
    _, page = _page(tmp_path)
    scripts = re.findall(r"<script( type=\"module\")?>\s*(.*?)\s*</script[^>]*>", page, re.S | re.I)
    assert [bool(kind) for kind, _ in scripts] == [False, False, False, True]
    for n, (kind, source) in enumerate(scripts):
        script = tmp_path / f"lists_livepass_{n}.{'mjs' if kind else 'cjs'}"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run(
            ["node", "--check", str(script)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr
