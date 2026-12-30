"""Regression guards for the sub-agent livepass page."""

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
    spec = importlib.util.spec_from_file_location("livepass_subagent_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_page_has_a_scene_with_a_check_for_each_state_that_it_documents(
    tmp_path: Path,
) -> None:
    livepass = _load_livepass()
    livepass.build(tmp_path)
    page = (tmp_path / "subagent/livepass.html").read_text(encoding="utf-8")

    assert (tmp_path / "subagent/shared").resolve() == _ROOT / "turnstone/shared_static"
    assert 'import { createInteractivePane } from "./shared/interactive.js";' in page
    documented = livepass.__doc__.split("Sub-agent harness")[1].split("Copy harness")[0]
    states = re.findall(r"(?:state=|\u00b7 )(\w+)\s+\(", documented)
    assert states == ["running", "nested", "finished", "shut", "notes", "tab", "typing"]
    assert re.findall(r"^        (\w+): \{ (?:rows|id):", page, re.M) == states
    assert len(re.findall(r"\bwant: \{", page)) == len(states)


def test_its_module_is_valid_javascript(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node binary not available on PATH")
    livepass = _load_livepass()
    livepass.build(tmp_path)
    page = (tmp_path / "subagent/livepass.html").read_text(encoding="utf-8")
    match = re.search(r'<script type="module">\s*(.*?)\s*</script>', page, re.S)
    assert match is not None
    module = tmp_path / "subagent_livepass.mjs"
    module.write_text(match.group(1), encoding="utf-8")

    result = subprocess.run(
        ["node", "--check", str(module)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
