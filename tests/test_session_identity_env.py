"""Session identity variables injected into bash and watch subprocesses."""

from __future__ import annotations

import time

from tests._session_helpers import make_session
from turnstone.core.storage import get_storage
from turnstone.core.watch import WatchRunner

_PRINT_IDENTITY = 'printf %s "${TURNSTONE_USER_ID-}:${TURNSTONE_USERNAME-}:${TURNSTONE_WS_ID-}"'


class TestBashIdentityEnv:
    def test_foreground_bash_sees_owner_identity(self, tmp_db):
        storage = get_storage()
        storage.create_user("user-1", "alice", "Alice", "hash")
        session = make_session(user_id="user-1", username="alice", ws_id="ws-owner")
        try:
            _call_id, output = session._exec_bash({"call_id": "c1", "command": _PRINT_IDENTITY})
            assert output == "user-1:alice:ws-owner"
        finally:
            session.close()

    def test_cli_session_omits_user_fields(self, tmp_db):
        session = make_session(ws_id="ws-cli")
        try:
            _call_id, output = session._exec_bash({"call_id": "c1", "command": _PRINT_IDENTITY})
            assert output == "::ws-cli"
        finally:
            session.close()

    def test_background_bash_sees_identity(self, tmp_db):
        storage = get_storage()
        storage.create_user("user-1", "alice", "Alice", "hash")
        session = make_session(user_id="user-1", username="alice", ws_id="ws-bg")
        try:
            prepared = session._prepare_bash(
                "bg1",
                {"command": _PRINT_IDENTITY, "run_in_background": True},
            )
            assert "error" not in prepared, prepared.get("error")
            prepared["execute"](prepared)
            shells = session._background_shells.shells()
            assert len(shells) == 1
            shell = shells[0]
            deadline = time.monotonic() + 5
            text = ""
            while time.monotonic() < deadline:
                _cid, text = session._exec_bash_output(
                    {"call_id": "c2", "shell_id": shell.shell_id}
                )
                if "user-1:alice:ws-bg" in text:
                    break
                time.sleep(0.05)
            assert "user-1:alice:ws-bg" in text
        finally:
            session.close()

    def test_shared_workstream_uses_acting_user(self, tmp_db):
        storage = get_storage()
        storage.create_user("user-1", "alice", "Alice", "hash")
        storage.create_user("user-2", "bob", "Bob", "hash")
        session = make_session(user_id="user-1", username="alice", ws_id="ws-shared")
        try:
            session.bind_acting_user("user-2")
            _call_id, output = session._exec_bash({"call_id": "c1", "command": _PRINT_IDENTITY})
            assert output == "user-2:bob:ws-shared"
        finally:
            session.close()


class TestWatchIdentityEnv:
    def test_poll_sees_workstream_owner(self, tmp_db):
        storage = get_storage()
        storage.create_user("user-1", "alice", "Alice", "hash")
        storage.register_workstream("ws-watch", user_id="user-1")
        runner = WatchRunner(storage=storage, node_id="test-node", tool_timeout=5)
        extra = runner._watch_identity_env("ws-watch")
        assert extra == {
            "TURNSTONE_USER_ID": "user-1",
            "TURNSTONE_USERNAME": "alice",
            "TURNSTONE_WS_ID": "ws-watch",
        }
        output, code = runner._run_command(_PRINT_IDENTITY, extra_env=extra)
        assert code == 0
        assert output.strip() == "user-1:alice:ws-watch"

        storage.create_watch(
            watch_id="w-identity",
            ws_id="ws-watch",
            node_id="test-node",
            name="identity",
            command=_PRINT_IDENTITY,
            interval_secs=10.0,
            stop_on=None,
            max_polls=100,
            created_by="model",
            next_poll="1970-01-01T00:00:00",
        )
        due = storage.list_due_watches("2099-01-01T00:00:00")
        matching = [row for row in due if row["watch_id"] == "w-identity"]
        assert len(matching) == 1
        runner._poll_watch(matching[0])
        stored = storage.get_watch("w-identity")
        assert stored is not None
        assert stored["last_output"] == "user-1:alice:ws-watch"

    def test_unowned_workstream_exports_only_ws_id(self, tmp_db):
        storage = get_storage()
        storage.register_workstream("ws-unowned")
        runner = WatchRunner(storage=storage, node_id="test-node", tool_timeout=5)
        extra = runner._watch_identity_env("ws-unowned")
        assert extra == {"TURNSTONE_WS_ID": "ws-unowned"}
        output, code = runner._run_command(_PRINT_IDENTITY, extra_env=extra)
        assert code == 0
        assert output.strip() == "::ws-unowned"
