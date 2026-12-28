import json
from pathlib import Path

from turnstone.core.bash_readonly import _is_sensitive_path, is_safe_read_only_bash
from turnstone.core.completion_recovery import MAX_COMPLETION_REISSUES
from turnstone.core.session import ChatSession


def test_upstream_completion_retry_budget_is_preserved() -> None:
    assert ChatSession._MID_STREAM_RETRIES == MAX_COMPLETION_REISSUES


def test_read_only_bash_and_sensitive_path_boundaries_survive_sync() -> None:
    assert is_safe_read_only_bash("git status")
    assert not is_safe_read_only_bash("git -c credential.helper=!evil status")
    assert _is_sensitive_path(".git/config")
    assert _is_sensitive_path("production.kubeconfig")


def test_task_agent_web_tools_are_not_fork_auto_approved() -> None:
    root = Path(__file__).parents[1]
    for name in ("web_fetch", "web_search"):
        schema = json.loads((root / "turnstone" / "tools" / f"{name}.json").read_text())
        assert schema.get("auto_approve") is None
