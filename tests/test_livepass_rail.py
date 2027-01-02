"""Regression guards for the rail livepass page."""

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


def _page(tmp_path: Path) -> tuple[Any, str]:
    spec = importlib.util.spec_from_file_location("livepass_rail_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    livepass = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(livepass)
    livepass.build(tmp_path)
    return livepass, (tmp_path / "rail/livepass.html").read_text(encoding="utf-8")


def test_the_page_has_the_real_nesting_and_every_state_that_it_documents(tmp_path: Path) -> None:
    livepass, page = _page(tmp_path)

    assert (tmp_path / "rail/shared").resolve() == _ROOT / "turnstone/shared_static"
    assert page.count("function _bucketByParent(wsList)") == 1
    documented = livepass.__doc__.split("Rail harness")[1].split("Lists harness")[0]
    states = re.findall(r"(?:state=|\u00b7 )(\w+)\s+\(", documented)
    assert states == ["folded", "unfolded"]
    scenes = re.search(r"const SCENES = \{(.*)\};", page)
    assert scenes is not None
    assert re.findall(r"(\w+): \[", scenes.group(1)) == states


def test_its_scripts_are_valid_javascript(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node binary not available on PATH")
    _, page = _page(tmp_path)
    scripts = re.findall(r"<script( type=\"module\")?>\s*(.*?)\s*</script>", page, re.S)
    assert [bool(kind) for kind, _ in scripts] == [False, False, False, True]
    for n, (kind, source) in enumerate(scripts):
        script = tmp_path / f"rail_livepass_{n}.{'mjs' if kind else 'cjs'}"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run(
            ["node", "--check", str(script)], capture_output=True, text=True, timeout=15
        )
        assert result.returncode == 0, result.stderr
