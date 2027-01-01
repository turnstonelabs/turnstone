"""Tests for the turnstone-doctor diagnostic tool."""

from __future__ import annotations

import json
import shlex
import socket
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from turnstone import __version__
from turnstone.doctor import (
    SYSTEM_PROMPT,
    TOOLS,
    BackendVerdict,
    CaddyConfigCheck,
    ConfigFileInfo,
    InstallProfile,
    VersionReport,
    _compose_image_tag,
    _config_notes,
    _derive_health_urls,
    _discover_config_files,
    _DoctorLLM,
    _fetch_upstream_versions,
    _find_compose_files,
    _find_repo_root,
    _FinishError,
    _http_get_json,
    _mask_secrets,
    _parse_config_sections,
    _primary_kind,
    _redact_url_credentials,
    _relevant_env,
    _resolve_db_config,
    _run_conversation,
    _run_docker,
    _scrub_tool_output,
    _select_provider,
    _tool_check_docker,
    _tool_check_port,
    _tool_compose_logs,
    _tool_compose_status,
    _tool_finish,
    _tool_journal_tail,
    _tool_node_health,
    _tool_read_file,
    _tool_systemd_status,
    _version_behind,
    check_caddy_config,
    check_versions,
    detect_install_profile,
    execute_tool,
    family_of,
    open_storage,
    render_caddy_check,
    render_full_report,
    render_profile_report,
    render_version_report,
    resolve_doctor_brain,
)

MUTATING_TOKENS = frozenset(
    {"up", "down", "restart", "stop", "start", "rm", "exec", "create", "delete", "kill", "build"}
)


def _make_profile(tmp_path: Path, **overrides: object) -> InstallProfile:
    """Build an InstallProfile with sane defaults for tests."""
    base: dict[str, object] = {
        "project_dir": tmp_path,
        "kinds": [],
        "primary_kind": "unknown",
        "install_source": "unknown",
        "repo_root": None,
        "docker_available": False,
        "compose_files": [],
        "compose_ps": "",
        "systemd_units": [],
        "config_files": [],
        "env_present": {},
        "db_config": {"backend": "sqlite", "url": "", "path": ""},
        "health_urls": [],
    }
    base.update(overrides)
    return InstallProfile(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Secret masking
# ---------------------------------------------------------------------------


class TestMaskSecrets:
    def test_masks_env_api_key(self) -> None:
        out = _mask_secrets("OPENAI_API_KEY=sk-1234567890abcdef")
        assert "sk-1" in out and "cdef" in out
        assert "1234567890abcde" not in out

    def test_masks_toml_api_key(self) -> None:
        out = _mask_secrets('api_key = "sk-1234567890abcdef"')
        assert "sk-1234567890abcdef" not in out
        assert "****" in out

    def test_masks_toml_jwt_secret(self) -> None:
        out = _mask_secrets('jwt_secret = "deadbeefdeadbeefdeadbeef"')
        assert "deadbeefdeadbeefdeadbeef" not in out

    def test_redacts_db_url_password(self) -> None:
        line = 'url = "postgresql+psycopg://turnstone:supersecret@db:5432/turnstone"'
        out = _mask_secrets(line)
        assert "supersecret" not in out
        assert "turnstone:****@db" in out
        # host and db name stay visible for diagnosis
        assert "db:5432/turnstone" in out

    def test_base_url_not_masked(self) -> None:
        out = _mask_secrets("LLM_BASE_URL=http://localhost:8000/v1")
        assert "http://localhost:8000/v1" in out

    def test_commented_secret_still_masked(self) -> None:
        # A commented-out assignment can still hold a real secret, so its value is
        # masked even in a comment — the '#' marker and key stay for readability.
        out = _mask_secrets("# OPENAI_API_KEY=sk-1234567890abcdef")
        assert out.startswith("# OPENAI_API_KEY=")
        assert "sk-1234567890abcdef" not in out
        assert "1234567890abcde" not in out

    def test_prose_comment_preserved(self) -> None:
        # A prose comment has no KEY=value shape, so it passes through untouched.
        text = "# Set your API key in the environment before starting."
        assert _mask_secrets(text) == text

    def test_non_secret_preserved(self) -> None:
        assert _mask_secrets("MODEL=gpt-5.4") == "MODEL=gpt-5.4"

    def test_redact_url_credentials_direct(self) -> None:
        out = _redact_url_credentials("postgresql://u:p@h/db")
        assert out == "postgresql://u:****@h/db"

    def test_hash_in_secret_value_not_leaked(self) -> None:
        # '#' must NOT be treated as a comment inside a value (bug-2).
        out = _mask_secrets('password = "p#ssw0rd1234"')
        assert "p#ssw0rd1234" not in out
        assert "ssw0rd" not in out

    def test_hash_in_db_url_password_not_leaked(self) -> None:
        out = _mask_secrets('url = "postgresql://turnstone:p#ss@h:5432/db"')
        assert "p#ss" not in out
        assert "turnstone:****@h" in out

    def test_yaml_style_secret_masked(self) -> None:
        out = _mask_secrets("POSTGRES_PASSWORD: hunter2s=long")
        assert "hunter2s=long" not in out

    def test_timestamp_line_untouched(self) -> None:
        # A log line with ':' but no config key must pass through verbatim.
        line = "2026-06-25 22:42:53 [warning] something happened"
        assert _mask_secrets(line) == line


class TestScrubToolOutput:
    def test_redacts_dsn_in_log(self) -> None:
        # A DSN in a connection-failure log line (no assignment key) is redacted.
        out = _scrub_tool_output("FATAL: connect to postgresql://u:hunter2pw@h/db failed")
        assert "hunter2pw" not in out
        assert "u:****@h" in out

    def test_drops_pem_block(self) -> None:
        text = "before\n-----BEGIN PRIVATE KEY-----\nSEKRIT\n-----END PRIVATE KEY-----\nafter"
        out = _scrub_tool_output(text)
        assert "SEKRIT" not in out
        assert "before" in out and "after" in out

    def test_masks_env_echo(self) -> None:
        # Env echo prints one VAR=value per line — the secret line is masked.
        out = _scrub_tool_output("startup env:\nTURNSTONE_JWT_SECRET=deadbeefdeadbeef\nready")
        assert "deadbeefdeadbeef" not in out


# ---------------------------------------------------------------------------
# read_file (scoped + masked)
# ---------------------------------------------------------------------------


class TestReadFile:
    def test_existing_file(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello")
        assert _tool_read_file(tmp_path, {"path": "a.txt"}) == "hello"

    def test_missing_file(self, tmp_path: Path) -> None:
        assert "file not found" in _tool_read_file(tmp_path, {"path": "nope.txt"})

    def test_traversal_blocked(self, tmp_path: Path) -> None:
        assert "escapes install directory" in _tool_read_file(
            tmp_path, {"path": "../../etc/passwd"}
        )

    def test_absolute_blocked(self, tmp_path: Path) -> None:
        assert "escapes install directory" in _tool_read_file(tmp_path, {"path": "/etc/passwd"})

    def test_secrets_masked_via_execute_tool(self, tmp_path: Path) -> None:
        # Masking is centralized at the execute_tool chokepoint.
        (tmp_path / ".env").write_text("TURNSTONE_JWT_SECRET=abcdef0123456789\n")
        out = execute_tool("read_file", {"path": ".env"}, tmp_path)
        assert "abcdef0123456789" not in out

    def test_refuses_key_file(self, tmp_path: Path) -> None:
        (tmp_path / "ca.key").write_text(
            "-----BEGIN PRIVATE KEY-----\nx\n-----END PRIVATE KEY-----\n"
        )
        out = _tool_read_file(tmp_path, {"path": "ca.key"})
        assert "Refused" in out and "x" not in out

    def test_refuses_pem_content(self, tmp_path: Path) -> None:
        (tmp_path / "creds.txt").write_text(
            "-----BEGIN RSA PRIVATE KEY-----\nSEKRIT\n-----END RSA PRIVATE KEY-----\n"
        )
        out = _tool_read_file(tmp_path, {"path": "creds.txt"})
        assert "SEKRIT" not in out

    def test_caps_large_read(self, tmp_path: Path) -> None:
        (tmp_path / "big.log").write_text("A" * 200_000)
        out = _tool_read_file(tmp_path, {"path": "big.log"})
        assert "truncated" in out and len(out) < 100_000


# ---------------------------------------------------------------------------
# check_port / check_docker
# ---------------------------------------------------------------------------


class TestCheckPort:
    def test_in_use(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            assert "IN USE" in _tool_check_port({"port": port})

    def test_free(self) -> None:
        result = _tool_check_port({"port": 59321})
        assert "FREE" in result or "IN USE" in result

    def test_invalid(self) -> None:
        assert "Error" in _tool_check_port({"port": -1})


class TestCheckDocker:
    def test_installed(self) -> None:
        d = MagicMock(returncode=0, stdout="24.0.7")
        c = MagicMock(returncode=0, stdout="2.24.5")
        with patch("subprocess.run", side_effect=[d, c]):
            out = _tool_check_docker({})
        assert "Docker: installed" in out and "Docker Compose: installed" in out

    def test_not_installed(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert "NOT installed" in _tool_check_docker({})

    def test_daemon_down(self) -> None:
        d = MagicMock(returncode=1, stderr="Cannot connect to the Docker daemon")
        c = MagicMock(returncode=1)
        with patch("subprocess.run", side_effect=[d, c]):
            assert "NOT running" in _tool_check_docker({})


# ---------------------------------------------------------------------------
# Diagnostic tools build READ-ONLY command lines (no mutating verbs)
# ---------------------------------------------------------------------------


class TestDiagnosticToolsReadOnly:
    def _capture(self, fn, *call_args) -> list[str]:
        captured: dict[str, list[str]] = {}

        def fake_run(cmd, *a, **k):  # noqa: ANN001
            captured["cmd"] = cmd
            return MagicMock(returncode=0, stdout="ok", stderr="")

        with patch("turnstone.doctor.subprocess.run", side_effect=fake_run):
            fn(*call_args)
        return captured["cmd"]

    def test_compose_status_readonly(self, tmp_path: Path) -> None:
        cmd = self._capture(_tool_compose_status, tmp_path, {})
        assert cmd[:2] == ["docker", "compose"]
        assert "ps" in cmd
        assert not (set(cmd) & MUTATING_TOKENS)

    def test_compose_logs_readonly(self, tmp_path: Path) -> None:
        cmd = self._capture(_tool_compose_logs, tmp_path, {"service": "node-1", "tail": 50})
        assert "logs" in cmd and "node-1" in cmd
        assert not (set(cmd) & MUTATING_TOKENS)

    def test_systemd_status_readonly(self) -> None:
        cmd = self._capture(_tool_systemd_status, {"unit": "turnstone-server.service"})
        assert cmd[0] == "systemctl" and "status" in cmd
        assert not (set(cmd) & MUTATING_TOKENS)

    def test_journal_tail_readonly(self) -> None:
        cmd = self._capture(_tool_journal_tail, {"unit": "turnstone-server.service", "lines": 10})
        assert cmd[0] == "journalctl"
        assert not (set(cmd) & MUTATING_TOKENS)

    def test_compose_logs_clamps_tail(self, tmp_path: Path) -> None:
        cmd = self._capture(_tool_compose_logs, tmp_path, {"tail": 999999})
        # absurd tail falls back to the default of 100
        assert "100" in cmd

    def test_systemd_status_rejects_option_injection(self) -> None:
        # A model-supplied unit that looks like a systemctl global option is refused.
        out = _tool_systemd_status({"unit": "-Hattacker.example"})
        assert "invalid unit" in out.lower()

    def test_systemd_status_uses_option_terminator(self, tmp_path: Path) -> None:
        cmd = self._capture(_tool_systemd_status, {"unit": "turnstone-server.service"})
        # '--' must precede the unit so it can't be parsed as an option.
        assert "--" in cmd
        assert cmd.index("--") < cmd.index("turnstone-server.service")

    def test_compose_logs_rejects_dashed_service(self, tmp_path: Path) -> None:
        out = _tool_compose_logs(tmp_path, {"service": "--privileged"})
        assert "invalid service" in out.lower()


def _clear_proxy_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    # The doctor's fetch refuses to send through a proxy, and these tests script its connections.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


class TestHttpGetJsonSafety:
    @pytest.mark.parametrize("host", ["straße.example", "ς.example"])
    def test_fetch_uses_the_screened_hostname(self, monkeypatch, host):
        import httpx2

        from tests.test_web_transport import _Network, _response

        _clear_proxy_variables(monkeypatch)
        url = f"http://{host}/health"
        dialed_host = httpx2.URL(url).raw_host.decode("ascii")
        net = _Network(
            monkeypatch,
            {dialed_host: [["93.184.216.34"]]},
            [[_response(body=b'{"ok": true}')]],
        )
        assert _http_get_json(url) == {"ok": True}
        assert net.lookups == [dialed_host, dialed_host]
        assert [attempt[1] for attempt in net.attempts] == ["93.184.216.34"]

    def test_rejects_file_scheme(self) -> None:
        with pytest.raises(ValueError, match="non-http"):
            _http_get_json("file:///etc/passwd")

    def test_rejects_link_local_metadata(self) -> None:
        with pytest.raises(ValueError, match="link-local|metadata"):
            _http_get_json("http://169.254.169.254/latest/meta-data/")

    def test_a_redirect_is_screened_before_it_is_followed(self, monkeypatch) -> None:
        from tests.test_web_transport import _Network, _response
        from turnstone.core.web import UrlBlockedError

        _clear_proxy_variables(monkeypatch)
        net = _Network(
            monkeypatch,
            {"node.example": [["10.0.0.5"]]},
            [[_response(302, [("Location", "http://169.254.169.254/latest/meta-data/")])]],
        )
        with pytest.raises(UrlBlockedError) as refused:
            _http_get_json("http://node.example/health")
        assert refused.value.hop == 1
        assert [attempt[1] for attempt in net.attempts] == ["10.0.0.5"]

    def test_allows_loopback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # loopback must stay allowed (probing localhost /health is the job)
        from tests.test_web_transport import _Network, _response

        _clear_proxy_variables(monkeypatch)
        _Network(monkeypatch, {"localhost": [["127.0.0.1"]]}, [[_response(body=b'{"ok": true}')]])
        assert _http_get_json("http://localhost:8080/health") == {"ok": True}


class TestJsonBody:
    def test_a_body_nested_too_deeply_is_a_value_error(self) -> None:
        from turnstone.doctor import _json_body

        class _DeeplyNested:
            def json(self) -> object:
                raise RecursionError("maximum recursion depth exceeded")

        with pytest.raises(ValueError, match="nested too deeply"):
            _json_body(_DeeplyNested())  # type: ignore[arg-type]


class TestHttpHealthTool:
    def test_ok(self) -> None:
        from turnstone.doctor import _tool_http_health

        with patch(
            "turnstone.doctor._http_get_json", return_value={"status": "ok", "version": "1.7.0a2"}
        ):
            out = _tool_http_health({"url": "http://localhost:8080"})
        assert "ok" in out and "1.7.0a2" in out

    def test_unreachable(self) -> None:
        import httpx2

        from turnstone.doctor import _tool_http_health

        with patch("turnstone.doctor._http_get_json", side_effect=httpx2.ConnectError("refused")):
            out = _tool_http_health({"url": "http://localhost:8080"})
        assert "unreachable" in out

    def test_the_reply_is_shown_compact(self) -> None:
        from turnstone.doctor import _tool_http_health

        with patch("turnstone.doctor._http_get_json", return_value={"a": {"b": [1, 2]}}):
            out = _tool_http_health({"url": "http://localhost:8080"})
        assert out == '{"a": {"b": [1, 2]}}'

    def test_an_error_status_is_reported(self, monkeypatch) -> None:
        from tests.test_web_transport import _Network, _response
        from turnstone.doctor import _tool_http_health

        _clear_proxy_variables(monkeypatch)
        _Network(monkeypatch, {"localhost": [["127.0.0.1"]]}, [[_response(503)]])
        out = _tool_http_health({"url": "http://localhost:8080"})
        assert "HTTP 503" in out


class TestCheckLlmBackendTool:
    def test_probe_summarized(self) -> None:
        from turnstone.doctor import _tool_check_llm_backend

        fake = {"reachable": True, "available_models": ["m"], "error": None}
        with patch("turnstone.core.model_registry.probe_model_endpoint", return_value=fake):
            # A resolvable host: the guard screens the RESOLVED address, and an
            # unresolvable name is refused before the probe runs.
            out = _tool_check_llm_backend({"provider": "openai", "base_url": "http://127.0.0.1/v1"})
        assert "reachable" in out

    def test_rejects_metadata_base_url(self) -> None:
        # base_url is model-supplied, so it gets the same guard as http_health:
        # the cloud metadata endpoint is refused before any probe is attempted.
        from turnstone.doctor import _tool_check_llm_backend

        with patch("turnstone.core.model_registry.probe_model_endpoint") as probe:
            out = _tool_check_llm_backend(
                {"provider": "openai", "base_url": "http://169.254.169.254/v1"}
            )
        assert "Refused" in out
        probe.assert_not_called()

    def test_rejects_metadata_reached_indirectly(self) -> None:
        """The guard RESOLVES, so a name or a wrapper cannot launder the address.

        The previous ``host.startswith("169.254.")`` string test only ever saw
        the literal, so any DNS name pointing at the metadata service — or any
        IPv6 transition address wrapping it — walked straight through and the
        response body came back to the model.
        """
        import socket

        from turnstone.doctor import _tool_check_llm_backend

        literals = ["http://[::ffff:169.254.169.254]/v1", "http://[64:ff9b::a9fe:a9fe]/v1"]
        for base_url in literals:
            with patch("turnstone.core.model_registry.probe_model_endpoint") as probe:
                out = _tool_check_llm_backend({"provider": "openai", "base_url": base_url})
            assert "Refused" in out, base_url
            probe.assert_not_called()

        # A perfectly ordinary hostname whose DNS answer is the metadata address.
        infos = [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("169.254.169.254", 0))
        ]
        with (
            patch("socket.getaddrinfo", return_value=infos),
            patch("turnstone.core.model_registry.probe_model_endpoint") as probe,
        ):
            out = _tool_check_llm_backend(
                {"provider": "openai", "base_url": "http://imds.attacker.example/v1"}
            )
        assert "Refused" in out
        probe.assert_not_called()

    def test_rejects_non_http_base_url(self) -> None:
        from turnstone.doctor import _tool_check_llm_backend

        with patch("turnstone.core.model_registry.probe_model_endpoint") as probe:
            out = _tool_check_llm_backend({"provider": "openai", "base_url": "file:///etc/passwd"})
        assert "Refused" in out
        probe.assert_not_called()

    def test_sends_the_placeholder_rather_than_the_operators_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model chooses the host, so a probe without a key never falls back to the provider
        SDK's own variable. The real client is built (which sends nothing) and its headers read."""
        import turnstone.core.providers as providers
        from turnstone.doctor import _tool_check_llm_backend

        monkeypatch.setenv("OPENAI_API_KEY", "sk-operator")
        real_create_client = providers.create_client
        sent: list[dict[str, str]] = []

        def headers_then_stop(*args: Any, **kwargs: Any) -> Any:
            sent.append(dict(real_create_client(*args, **kwargs).auth_headers))
            raise RuntimeError("stopped before any request")

        # probe_model_endpoint imports create_client when it runs.
        monkeypatch.setattr(providers, "create_client", headers_then_stop)
        out = _tool_check_llm_backend({"provider": "openai", "base_url": "http://127.0.0.1/v1"})
        _tool_check_llm_backend(
            {"provider": "openai", "base_url": "http://127.0.0.1/v1", "api_key": "sk-given"}
        )
        assert sent == [
            {"Authorization": f"Bearer {providers.LOCAL_PLACEHOLDER_API_KEY}"},
            {"Authorization": "Bearer sk-given"},
        ]
        # The model learns that an authentication error there says nothing about the real key.
        assert "a placeholder key was sent" in out


class TestNodeHealth:
    def _capture_cmd(self, tmp_path: Path, kind: str, args: dict[str, object]) -> list[str]:
        captured: dict[str, list[str]] = {}

        def fake_run(cmd, *a, **k):  # noqa: ANN001
            captured["cmd"] = cmd
            return MagicMock(returncode=0, stdout='{"status": "ok"}', stderr="")

        with patch("turnstone.doctor.subprocess.run", side_effect=fake_run):
            _tool_node_health(tmp_path, kind, args)
        return captured["cmd"]

    def test_compose_execs_fixed_readonly_snippet(self, tmp_path: Path) -> None:
        cmd = self._capture_cmd(tmp_path, "docker-compose", {"node": "node-1"})
        assert cmd[:2] == ["docker", "compose"]
        assert "exec" in cmd and "-T" in cmd and "node-1" in cmd
        # the executed command is the fixed read-only health fetch — not arbitrary
        assert cmd[-3] == "python" and cmd[-2] == "-c"
        snippet = cmd[-1]
        assert "urlopen" in snippet and "/health" in snippet
        assert "system" not in snippet and "Popen" not in snippet

    def test_install_type_override_uses_http(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, str] = {}

        def fake_get(url: str, timeout: float = 5.0) -> dict[str, str]:
            captured["url"] = url
            return {"status": "ok", "version": "1.7.0a2"}

        monkeypatch.setattr("turnstone.doctor._http_get_json", fake_get)
        # primary_kind is compose, but the per-node override forces the http path
        out = _tool_node_health(
            tmp_path, "docker-compose", {"node": "10.0.0.5", "install_type": "systemd"}
        )
        assert "10.0.0.5:8080/health" in captured["url"]
        assert "1.7.0a2" in out

    def test_host_with_explicit_port_not_double_suffixed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A host:port from the model must not get the default port appended again
        # (regression: "10.0.0.5:8081" → "http://10.0.0.5:8081:8080").
        captured: dict[str, str] = {}

        def fake_get(url: str, timeout: float = 5.0) -> dict[str, str]:
            captured["url"] = url
            return {"status": "ok"}

        monkeypatch.setattr("turnstone.doctor._http_get_json", fake_get)
        _tool_node_health(tmp_path, "systemd", {"node": "10.0.0.5:8081"})
        assert "10.0.0.5:8081/health" in captured["url"]
        assert ":8080" not in captured["url"]

    def test_rejects_option_node(self, tmp_path: Path) -> None:
        assert "Error" in _tool_node_health(tmp_path, "docker-compose", {"node": "--rm"})

    def test_execute_tool_threads_primary_kind(self, tmp_path: Path) -> None:
        captured: dict[str, list[str]] = {}

        def fake_run(cmd, *a, **k):  # noqa: ANN001
            captured["cmd"] = cmd
            return MagicMock(returncode=0, stdout="{}", stderr="")

        with patch("turnstone.doctor.subprocess.run", side_effect=fake_run):
            execute_tool("node_health", {"node": "node-2"}, tmp_path, primary_kind="docker-compose")
        assert "exec" in captured["cmd"] and "node-2" in captured["cmd"]


class TestConsoleReframe:
    def test_healthy_nodes_not_called_down(self) -> None:
        vr = VersionReport(
            installed=__version__,
            image_tag="",
            node_versions={},
            cluster_versions=["1.7.0a2"],
            unreachable_nodes=["node-1", "node-2"],
            drift=False,
            upstream_stable="",
            upstream_experimental="",
            upstream_error="skipped",
            behind_stable=False,
            behind_experimental=False,
            console_reachable=True,
            console_nodes=10,
        )
        out = render_version_report(vr)
        assert "10 node(s) live" in out
        assert "node_health" in out
        assert "down" not in out.lower()  # never frame healthy-per-console nodes as down


# ---------------------------------------------------------------------------
# finish + execute_tool dispatch
# ---------------------------------------------------------------------------


class TestFinishAndDispatch:
    def test_finish_raises(self) -> None:
        with pytest.raises(_FinishError, match="All done"):
            _tool_finish({"summary": "All done"})

    def test_finish_default_summary(self) -> None:
        with pytest.raises(_FinishError) as exc:
            _tool_finish({})
        assert exc.value.summary == "Diagnosis complete."

    def test_unknown_tool(self, tmp_path: Path) -> None:
        assert "unknown tool" in execute_tool("nonexistent", {}, tmp_path)

    def test_dispatch_read_file(self, tmp_path: Path) -> None:
        (tmp_path / "x.txt").write_text("hi")
        assert execute_tool("read_file", {"path": "x.txt"}, tmp_path) == "hi"

    def test_finish_propagates_through_execute(self, tmp_path: Path) -> None:
        with pytest.raises(_FinishError):
            execute_tool("finish", {"summary": "x"}, tmp_path)


# ---------------------------------------------------------------------------
# family_of
# ---------------------------------------------------------------------------


class TestFamilyOf:
    @pytest.mark.parametrize(
        ("provider", "expected"),
        [
            ("openai", "openai"),
            ("openai-compatible", "openai"),
            ("xai", "openai"),
            ("mistral", "openai"),
            ("anthropic", "anthropic"),
            ("anthropic-compatible", "anthropic"),
            ("Anthropic", "anthropic"),
            ("google", None),
            ("", None),
        ],
    )
    def test_mapping(self, provider: str, expected: str | None) -> None:
        assert family_of(provider) == expected


# ---------------------------------------------------------------------------
# Preflight helpers
# ---------------------------------------------------------------------------


class TestPreflightHelpers:
    def test_find_repo_root(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "turnstone"\n')
        sub = tmp_path / "turnstone" / "core"
        sub.mkdir(parents=True)
        assert _find_repo_root(sub) == tmp_path

    def test_find_repo_root_none(self, tmp_path: Path) -> None:
        assert _find_repo_root(tmp_path) is None

    def test_find_compose_files(self, tmp_path: Path) -> None:
        (tmp_path / "compose.yaml").write_text("services: {}\n")
        found = _find_compose_files(tmp_path, {"TURNSTONE_DIR": str(tmp_path / "none")}, None)
        assert (tmp_path / "compose.yaml").resolve() in found

    def test_parse_config_sections(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.toml"
        cfg.write_text(
            '[auth]\njwt_secret = "x"\n'
            '[database]\nbackend = "postgresql"\n'
            'url = "postgresql://u:p@h/db"\n'
            '[api]\nbase_url = "http://localhost:8000/v1"\napi_key = "sk-test"\n'
        )
        sections, db = _parse_config_sections(cfg)
        assert "auth" in sections and "database" in sections and "api" in sections
        assert db["backend"] == "postgresql"
        assert db["url"] == "postgresql://u:p@h/db"

    def test_discover_config_files(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "fakehome")
        cfg = tmp_path / "config.toml"
        cfg.write_text('[database]\nbackend = "sqlite"\n')
        found = _discover_config_files(tmp_path, {})
        assert any(cf.path == cfg.resolve() for cf in found)

    def test_a_named_config_the_loader_refuses_is_noted(self, tmp_path: Path) -> None:
        """Every service refuses such a path, so the profile must say so plainly."""
        missing = tmp_path / "missing.toml"
        (note,) = _config_notes({"TURNSTONE_CONFIG": str(missing)})
        assert str(missing) in note and "stops at startup" in note
        assert "is not a readable file here" in note
        (directory_note,) = _config_notes({"TURNSTONE_CONFIG": str(tmp_path)})
        assert "is not a readable file here" in directory_note
        broken = tmp_path / "broken.toml"
        broken.write_text("[models\n")
        (broken_note,) = _config_notes({"TURNSTONE_CONFIG": str(broken)})
        assert str(broken) in broken_note and "cannot be read or parsed" in broken_note
        present = tmp_path / "config.toml"
        present.write_text("")
        assert _config_notes({"TURNSTONE_CONFIG": str(present)}) == []
        assert _config_notes({}) == []
        report = render_profile_report(_make_profile(tmp_path, notes=[note]))
        assert f"- Note: {note}" in report

    def test_resolve_db_config_config_wins_over_env(self) -> None:
        cf = ConfigFileInfo(
            path=Path("/x"), sections=["database"], db={"backend": "postgresql", "url": "u"}
        )
        out = _resolve_db_config([cf], {"TURNSTONE_DB_BACKEND": "sqlite"})
        assert out["backend"] == "postgresql"

    def test_resolve_db_config_env_fallback(self) -> None:
        out = _resolve_db_config(
            [], {"TURNSTONE_DB_BACKEND": "postgresql", "TURNSTONE_DB_URL": "u"}
        )
        assert out["backend"] == "postgresql" and out["url"] == "u"

    def test_parse_config_extracts_db_ssl(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.toml"
        cfg.write_text(
            '[database]\nbackend = "postgresql"\nsslmode = "verify-full"\n'
            'sslrootcert = "/c/ca.crt"\nsslcert = "/c/client.crt"\nsslkey = "/c/client.key"\n'
        )
        _sections, db = _parse_config_sections(cfg)
        assert db["sslmode"] == "verify-full"
        assert db["sslrootcert"] == "/c/ca.crt"

    def test_resolve_db_config_carries_ssl(self) -> None:
        cf = ConfigFileInfo(
            path=Path("/x"),
            sections=["database"],
            db={"backend": "postgresql", "url": "u", "sslmode": "verify-full"},
        )
        out = _resolve_db_config([cf], {"TURNSTONE_DB_SSLCERT": "/env/client.crt"})
        assert out["sslmode"] == "verify-full"  # config
        assert out["sslcert"] == "/env/client.crt"  # env fallback

    def test_relevant_env_redacts_secrets(self) -> None:
        out = _relevant_env(
            {
                "TURNSTONE_JWT_SECRET": "supersecret",
                "TURNSTONE_HOST_IP": "10.0.0.1",
                "TURNSTONE_ACME_EXTERNAL_URL": "http://ca.internal:8090/acme",
            }
        )
        assert out["TURNSTONE_JWT_SECRET"] == "set (hidden)"
        assert out["TURNSTONE_HOST_IP"] == "10.0.0.1"
        assert out["TURNSTONE_ACME_EXTERNAL_URL"] == "http://ca.internal:8090/acme"

    def test_relevant_env_redacts_db_url_creds(self) -> None:
        out = _relevant_env({"TURNSTONE_DB_URL": "postgresql://u:pw@h/db"})
        # TURNSTONE_DB_URL is in the explicit scrub set → fully hidden
        assert out["TURNSTONE_DB_URL"] == "set (hidden)"

    def test_primary_kind_prefers_running_compose(self) -> None:
        kinds = ["git-source", "docker-compose"]
        assert _primary_kind(kinds, "node-1  running") == "docker-compose"

    def test_primary_kind_systemd_when_not_running_compose(self) -> None:
        kinds = ["docker-compose", "systemd"]
        assert _primary_kind(kinds, "") == "systemd"

    def test_derive_health_urls(self) -> None:
        urls = _derive_health_urls({})
        assert "http://localhost:8080/health" in urls
        assert "http://localhost:8090/health" in urls

    def test_detect_install_profile_classifies_compose(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Direct classification: a compose file present, nothing else probing true.
        (tmp_path / "compose.yaml").write_text("services: {}\n")
        monkeypatch.setattr("turnstone.doctor._docker_available", lambda: False)
        monkeypatch.setattr("turnstone.doctor._systemd_units", lambda: [])
        monkeypatch.setattr("turnstone.doctor._find_repo_root", lambda p: None)
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
        profile = detect_install_profile(tmp_path, {})
        assert "docker-compose" in profile.kinds
        assert isinstance(profile, InstallProfile)


# ---------------------------------------------------------------------------
# Reports never leak secrets
# ---------------------------------------------------------------------------


class TestReportNoSecretLeak:
    def test_profile_report_masks_db_password(self, tmp_path: Path) -> None:
        profile = _make_profile(
            tmp_path,
            db_config={"backend": "postgresql", "url": "postgresql://u:TOPSECRET@h/db", "path": ""},
            env_present={"TURNSTONE_JWT_SECRET": "set (hidden)"},
        )
        report = render_profile_report(profile)
        assert "TOPSECRET" not in report
        assert "u:****@h" in report

    def test_full_report_has_three_sections(self, tmp_path: Path) -> None:
        profile = _make_profile(tmp_path)
        vr = VersionReport(__version__, "", {}, [], [], False, "", "", "skipped", False, False)
        verdict = BackendVerdict(False, "no db")
        report = render_full_report(profile, vr, verdict)
        assert "## Install profile" in report
        assert "## Versions" in report
        assert "## LLM backend" in report


# ---------------------------------------------------------------------------
# open_storage (read-only; never creates a SQLite file)
# ---------------------------------------------------------------------------


class TestOpenStorage:
    def test_missing_sqlite_returns_error(self, tmp_path: Path) -> None:
        profile = _make_profile(
            tmp_path, db_config={"backend": "sqlite", "url": "", "path": str(tmp_path / "nope.db")}
        )
        storage, err = open_storage(profile)
        assert storage is None
        assert "no SQLite database file" in err
        # the message names the actual paths searched (not a hard-coded default)
        assert "nope.db" in err
        # crucially, it did not create the file
        assert not (tmp_path / "nope.db").exists()

    def test_read_only_no_migrations_no_create_tables(self, tmp_path: Path) -> None:
        # Diagnose-only: must neither migrate NOR create_all() against the live DB.
        profile = _make_profile(
            tmp_path,
            db_config={"backend": "postgresql", "url": "postgresql://u:p@h/db", "path": ""},
        )
        fake_init = MagicMock(return_value=MagicMock())
        with patch("turnstone.core.storage.init_storage", fake_init):
            open_storage(profile)
        assert fake_init.call_args.kwargs["run_migrations"] is False
        assert fake_init.call_args.kwargs["create_tables"] is False

    def test_forwards_db_ssl_params(self, tmp_path: Path) -> None:
        # An SSL/mTLS-required Postgres needs the [database] ssl* params forwarded.
        profile = _make_profile(
            tmp_path,
            db_config={
                "backend": "postgresql",
                "url": "postgresql://u:p@h/db",
                "path": "",
                "sslmode": "verify-full",
                "sslrootcert": "/c/ca.crt",
                "sslcert": "/c/client.crt",
                "sslkey": "/c/client.key",
            },
        )
        fake_init = MagicMock(return_value=MagicMock())
        with patch("turnstone.core.storage.init_storage", fake_init):
            open_storage(profile)
        kwargs = fake_init.call_args.kwargs
        assert kwargs["sslmode"] == "verify-full"
        assert kwargs["sslrootcert"] == "/c/ca.crt"
        assert kwargs["sslcert"] == "/c/client.crt"
        assert kwargs["sslkey"] == "/c/client.key"


# ---------------------------------------------------------------------------
# Self-configuring brain (§3)
# ---------------------------------------------------------------------------


class TestResolveDoctorBrain:
    def test_storage_none_falls_back(self, tmp_path: Path) -> None:
        brain, verdict = resolve_doctor_brain(_make_profile(tmp_path), None, "boom")
        assert brain is None
        assert verdict.ok is False
        assert "boom" in verdict.detail

    def _patch_resolution(
        self, monkeypatch: pytest.MonkeyPatch, provider: str, max_tokens: int | None = None
    ) -> None:
        from turnstone.core.model_registry import ModelConfig

        cfg = ModelConfig(
            alias="default",
            base_url="http://localhost:9/v1",
            api_key="dummy",
            model="test-model",
            context_window=8192,
            provider=provider,
            max_tokens=max_tokens,
        )
        from turnstone.core.providers import create_provider

        registry = MagicMock()
        registry.resolve_binding.return_value = (
            MagicMock(),
            "test-model",
            cfg,
            create_provider(provider),
            0,
        )
        monkeypatch.setattr(
            "turnstone.core.config_store.ConfigStore",
            lambda **kw: MagicMock(get=lambda *a, **k: ""),
        )
        monkeypatch.setattr(
            "turnstone.core.model_registry.load_model_registry", lambda **kw: registry
        )

    def test_success(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_resolution(monkeypatch, "openai-compatible")
        monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
        brain, verdict = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is not None
        assert brain.model == "test-model"
        assert verdict.ok is True

    @pytest.mark.parametrize(("alias_limit", "expected"), [(None, 12_345), (9_000, 9_000)])
    def test_the_brains_reply_limit_is_the_models_own(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        alias_limit: int | None,
        expected: int,
    ) -> None:
        """The alias's ``max_tokens``, else the ``model.max_tokens`` setting, as for every call
        that the framework makes."""
        self._patch_resolution(monkeypatch, "anthropic", alias_limit)
        monkeypatch.setattr(
            "turnstone.core.config_store.ConfigStore",
            lambda **kw: MagicMock(get=lambda key, *a: 12_345 if key == "model.max_tokens" else ""),
        )
        checked: list[int | None] = []
        monkeypatch.setattr(
            "turnstone.doctor._validate_connection",
            lambda llm: (checked.append(llm.max_tokens), (True, ""))[1],
        )
        brain, _ = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is not None and brain.max_tokens == expected and checked == [expected]

    def test_a_brain_of_the_other_family_carries_no_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the Anthropic API takes the field: the other path sends none, so none is kept."""
        self._patch_resolution(monkeypatch, "openai-compatible", 9_000)
        monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
        brain, _ = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is not None and brain.max_tokens is None

    def test_google_provider_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_resolution(monkeypatch, "google")
        brain, verdict = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is None
        assert verdict.ok is False
        assert "google" in verdict.detail.lower()

    def test_connection_failure_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_resolution(monkeypatch, "openai")
        monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (False, "refused"))
        brain, verdict = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is None
        assert "refused" in verdict.detail

    def test_no_model_configured_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "turnstone.core.config_store.ConfigStore",
            lambda **kw: MagicMock(get=lambda *a, **k: ""),
        )

        def boom(**kw: object) -> object:
            raise RuntimeError("no models")

        monkeypatch.setattr("turnstone.core.model_registry.load_model_registry", boom)
        brain, verdict = resolve_doctor_brain(_make_profile(tmp_path), MagicMock(), "")
        assert brain is None
        assert "no usable model" in verdict.detail


class TestResolveBrainIntegration:
    """End-to-end against an ephemeral SQLite DB seeded with one model."""

    def test_reads_models_from_the_discovered_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A node's config.toml can live where the loader does not look on
        its own (/etc/turnstone); doctor must read [models.*] from the file
        its discovery pass found, exactly as that node does."""
        import turnstone.core.config as config_mod
        from turnstone.core.storage import init_storage, reset_storage

        cfg = tmp_path / "etc-config.toml"
        cfg.write_text(
            """[models.local]
base_url = "http://localhost:9/v1"
model = "cfg-model"
context_window = 8192
"""
        )
        monkeypatch.setattr(config_mod, "_config_path", None)
        monkeypatch.setattr(config_mod, "_cache", None)
        # The ambient config (never this machine's ~/.config file) defines
        # no models — only the CLI's [api] — so the discovered node file is
        # the one consulted for [models.*].
        ambient = tmp_path / "ambient.toml"
        ambient.write_text(
            """[api]
base_url = "http://laptop:8000/v1"
"""
        )
        monkeypatch.setenv("TURNSTONE_CONFIG", str(ambient))
        db_path = str(tmp_path / "doctor-cfg.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
            profile = _make_profile(
                tmp_path,
                config_files=[ConfigFileInfo(path=cfg, sections=["models"], db={})],
                db_config={"backend": "sqlite", "url": "", "path": db_path},
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is not None, verdict.detail
            assert brain.model == "cfg-model"
        finally:
            reset_storage()

    @pytest.mark.parametrize("problem", ["missing", "unparseable"])
    def test_falls_back_to_the_discovered_config_when_the_named_one_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
    ) -> None:
        """TURNSTONE_CONFIG naming a file that is not there, or one the loader refuses,
        stops every service; doctor must still run and read [models.*] from the file its
        discovery pass found (the profile note says what it skipped)."""
        import turnstone.core.config as config_mod
        from turnstone.core.storage import init_storage, reset_storage

        cfg = tmp_path / "etc-config.toml"
        cfg.write_text(
            """[models.local]
base_url = "http://localhost:9/v1"
model = "cfg-model"
context_window = 8192
"""
        )
        monkeypatch.setattr(config_mod, "_config_path", None)
        monkeypatch.setattr(config_mod, "_cache", None)
        ambient = tmp_path / f"{problem}.toml"
        if problem == "unparseable":
            ambient.write_text("[models\n")
        monkeypatch.setenv("TURNSTONE_CONFIG", str(ambient))
        db_path = str(tmp_path / "doctor-refused.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
            profile = _make_profile(
                tmp_path,
                config_files=[ConfigFileInfo(path=cfg, sections=["models"], db={})],
                db_config={"backend": "sqlite", "url": "", "path": db_path},
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is not None, verdict.detail
            assert brain.model == "cfg-model"
        finally:
            reset_storage()

    def test_resolves_seeded_model(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from turnstone.core.storage import init_storage, reset_storage

        db_path = str(tmp_path / "doctor.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            st.create_model_definition(
                "def1",
                "default",
                "test-model",
                provider="openai-compatible",
                base_url="http://localhost:9/v1",
                api_key="dummy",
                context_window=8192,
                enabled=True,
            )
            monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
            profile = _make_profile(
                tmp_path, db_config={"backend": "sqlite", "url": "", "path": db_path}
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is not None
            assert brain.model == "test-model"
            assert verdict.ok is True
        finally:
            reset_storage()

    def test_reports_settings_that_cannot_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Settings that didn't load would leave doctor on a default model the
        cluster may not use; it reports the failure instead (#1406)."""
        from turnstone.core.storage import init_storage, reset_storage

        db_path = str(tmp_path / "doctor.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            st.create_model_definition(
                "def1",
                "default",
                "test-model",
                provider="openai-compatible",
                base_url="http://localhost:9/v1",
                api_key="dummy",
                context_window=8192,
                enabled=True,
            )

            def unreadable(node_id: str = "") -> dict[str, str]:
                raise RuntimeError("database went away")

            monkeypatch.setattr(st, "get_system_settings_bulk", unreadable)
            monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
            profile = _make_profile(
                tmp_path, db_config={"backend": "sqlite", "url": "", "path": db_path}
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is None
            assert verdict.ok is False
            assert "database went away" in verdict.detail
        finally:
            reset_storage()

    def test_names_a_skipped_definition_when_nothing_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from turnstone.core.storage import init_storage, reset_storage

        monkeypatch.setattr("turnstone.core.config.load_config", lambda section=None: {})
        monkeypatch.setattr("turnstone.core.model_registry.load_config", lambda section=None: {})
        db_path = str(tmp_path / "doctor.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            st.create_model_definition(
                "def1",
                "default",
                "test-model",
                provider="openai-compatible",
                base_url="http://localhost:9/v1",
                api_key="${TS_DOCTOR_KEY}",
                context_window=8192,
                enabled=True,
            )
            profile = _make_profile(
                tmp_path, db_config={"backend": "sqlite", "url": "", "path": db_path}
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is None
            assert verdict.detail.startswith(
                "no usable model configured: the default model 'default' isn't loaded; "
                "skipped: default: api_key contains ${TS_DOCTOR_KEY}"
            )
        finally:
            reset_storage()

    def test_an_unconfigured_default_left_out_is_not_replaced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With nothing configured the default is the first defined model; one
        a load leaves out fails doctor instead of handing it the next (#1359)."""
        from turnstone.core.storage import init_storage, reset_storage

        monkeypatch.setattr("turnstone.core.config.load_config", lambda section=None: {})
        monkeypatch.setattr("turnstone.core.model_registry.load_config", lambda section=None: {})
        monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
        db_path = str(tmp_path / "doctor.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            for definition_id, alias, api_key in (
                ("def1", "alpha", "${TS_DOCTOR_KEY}"),
                ("def2", "beta", "dummy"),
            ):
                st.create_model_definition(
                    definition_id,
                    alias,
                    "test-model",
                    provider="openai-compatible",
                    base_url="http://localhost:9/v1",
                    api_key=api_key,
                    context_window=8192,
                    enabled=True,
                )
            profile = _make_profile(
                tmp_path, db_config={"backend": "sqlite", "url": "", "path": db_path}
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is None
            assert "the default model 'alpha' isn't loaded" in verdict.detail
        finally:
            reset_storage()

    def test_names_a_skipped_default_while_other_models_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The case doctor keeps its own skip summary for: the loader raises no
        error when the configured default is skipped and another alias loads,
        and doctor fails on that default rather than using the other (#1359)."""
        from turnstone.core.config_store import ConfigStore
        from turnstone.core.storage import init_storage, reset_storage

        monkeypatch.setattr("turnstone.core.config.load_config", lambda section=None: {})
        monkeypatch.setattr("turnstone.core.model_registry.load_config", lambda section=None: {})
        monkeypatch.setattr("turnstone.doctor._validate_connection", lambda llm: (True, ""))
        db_path = str(tmp_path / "doctor.db")
        reset_storage()
        st = init_storage("sqlite", path=db_path, run_migrations=True)
        try:
            for definition_id, alias, api_key in (
                ("def1", "older", "${TS_DOCTOR_KEY}"),
                ("def2", "ok", "dummy"),
            ):
                st.create_model_definition(
                    definition_id,
                    alias,
                    "test-model",
                    provider="openai-compatible",
                    base_url="http://localhost:9/v1",
                    api_key=api_key,
                    context_window=8192,
                    enabled=True,
                )
            ConfigStore(storage=st, node_id="").set("model.default_alias", "older")
            profile = _make_profile(
                tmp_path, db_config={"backend": "sqlite", "url": "", "path": db_path}
            )
            brain, verdict = resolve_doctor_brain(profile, st, "")
            assert brain is None
            assert (
                "the default model 'older' isn't loaded; "
                "skipped: older: api_key contains ${TS_DOCTOR_KEY}" in verdict.detail
            )
        finally:
            reset_storage()


# ---------------------------------------------------------------------------
# Version check (§4)
# ---------------------------------------------------------------------------


class TestCheckVersions:
    def test_offline_skips_upstream(self, tmp_path: Path) -> None:
        vr = check_versions(_make_profile(tmp_path), None, offline=True)
        assert vr.upstream_error == "skipped (--offline)"
        assert vr.installed == __version__

    def test_drift_detected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "n1", "url": "http://a"}, {"service_id": "n2", "url": "http://b"}]
            if t == "server"
            else []
        )
        versions = {"http://a": "1.6.9", "http://b": "1.7.0a2"}
        monkeypatch.setattr(
            "turnstone.doctor._fetch_health_version", lambda url: versions.get(url, "")
        )
        vr = check_versions(_make_profile(tmp_path), storage, offline=True)
        assert vr.drift is True
        assert set(vr.node_versions.values()) == {"1.6.9", "1.7.0a2"}

    def test_no_drift_when_uniform(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "n1", "url": "http://a"}] if t == "server" else []
        )
        monkeypatch.setattr("turnstone.doctor._fetch_health_version", lambda url: "1.7.0a2")
        vr = check_versions(_make_profile(tmp_path), storage, offline=True)
        assert vr.drift is False

    def test_unreachable_node_flagged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "down", "url": "http://x"}] if t == "server" else []
        )
        monkeypatch.setattr("turnstone.doctor._fetch_health_version", lambda url: "")
        monkeypatch.setattr("turnstone.doctor._tls_cert_dir_present", lambda: False)
        vr = check_versions(_make_profile(tmp_path), storage, offline=True)
        assert "down" in vr.unreachable_nodes
        assert vr.mtls is False

    def test_mtls_detected_from_https_urls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # https advertise URLs ⇒ the node mesh runs mTLS; per-node probes can't auth.
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "node-1", "url": "https://node-1:8080"}] if t == "server" else []
        )
        monkeypatch.setattr("turnstone.doctor._fetch_health_version", lambda url: "")
        monkeypatch.setattr("turnstone.doctor._tls_cert_dir_present", lambda: False)
        vr = check_versions(_make_profile(tmp_path), storage, offline=True)
        assert vr.mtls is True
        assert "node-1" in vr.unreachable_nodes
        # the report reframes "unreachable" as an mTLS limitation, not "down"
        rendered = render_version_report(vr)
        assert "mTLS" in rendered

    def test_cert_dir_only_signals_mtls_when_storage_down(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A stray cert dir must NOT false-positive when storage is reachable + http.
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "n1", "url": "http://a"}] if t == "server" else []
        )
        monkeypatch.setattr("turnstone.doctor._fetch_health_version", lambda url: "1.7.0a2")
        monkeypatch.setattr("turnstone.doctor._tls_cert_dir_present", lambda: True)
        vr = check_versions(_make_profile(tmp_path), storage, offline=True)
        assert vr.mtls is False  # http URLs are authoritative; cert dir ignored
        # but with storage unreachable, the cert dir is the fallback signal
        vr2 = check_versions(_make_profile(tmp_path), None, offline=True)
        assert vr2.mtls is True

    def test_drift_via_console_health(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Nodes are registered but unreachable (container-internal URLs); the
        # console /health reports cluster-wide versions + drift.
        storage = MagicMock()
        storage.list_services.side_effect = lambda t, **k: (
            [{"service_id": "node-1", "url": "http://internal:8080"}] if t == "server" else []
        )
        monkeypatch.setattr("turnstone.doctor._fetch_health_version", lambda url: "")
        monkeypatch.setattr(
            "turnstone.doctor._probe_health",
            lambda url: {"versions": ["1.6.9", "1.7.0a2"], "version_drift": True},
        )
        profile = _make_profile(tmp_path, health_urls=["http://localhost:8090"])
        vr = check_versions(profile, storage, offline=True)
        assert vr.drift is True
        assert vr.cluster_versions == ["1.6.9", "1.7.0a2"]
        assert "node-1" in vr.unreachable_nodes

    def test_upstream_parse(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tags = [{"name": "v1.6.8"}, {"name": "v1.7.0a2"}, {"name": "v1.6.9"}]
        monkeypatch.setattr("turnstone.doctor._upstream_tags", lambda timeout: tags)
        vr = check_versions(_make_profile(tmp_path), None, offline=False)
        assert vr.upstream_stable == "1.6.9"
        assert vr.upstream_experimental == "1.7.0a2"

    def test_upstream_unreachable_degrades(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx2

        def boom(timeout: float) -> object:
            raise httpx2.ConnectError("no net")

        monkeypatch.setattr("turnstone.doctor._upstream_tags", boom)
        vr = check_versions(_make_profile(tmp_path), None, offline=False)
        assert vr.upstream_error  # non-empty, but no exception raised


class TestComposeImageTag:
    def test_from_env_present(self, tmp_path: Path) -> None:
        profile = _make_profile(tmp_path, env_present={"TURNSTONE_IMAGE_TAG": "v1.7.0a2"})
        assert _compose_image_tag(profile) == "v1.7.0a2"

    def test_falls_back_to_dotenv_file(self, tmp_path: Path) -> None:
        # No env_present override → read TURNSTONE_IMAGE_TAG from the .env next to
        # the compose file.
        (tmp_path / "compose.yaml").write_text("services: {}\n")
        (tmp_path / ".env").write_text("TURNSTONE_IMAGE_TAG=v1.6.9\n")
        profile = _make_profile(tmp_path, compose_files=[tmp_path / "compose.yaml"])
        assert _compose_image_tag(profile) == "v1.6.9"


class TestRenderVersionReport:
    def _vr(self, **overrides: object) -> VersionReport:
        base: dict[str, object] = {
            "installed": __version__,
            "image_tag": "",
            "node_versions": {},
            "cluster_versions": [],
            "unreachable_nodes": [],
            "drift": False,
            "upstream_stable": "",
            "upstream_experimental": "",
            "upstream_error": "skipped",
            "behind_stable": False,
            "behind_experimental": False,
        }
        base.update(overrides)
        return VersionReport(**base)  # type: ignore[arg-type]

    def test_renders_per_node_versions(self) -> None:
        vr = self._vr(
            node_versions={"n1": "1.6.9", "n2": "1.7.0a2"},
            cluster_versions=["1.6.9", "1.7.0a2"],
            drift=True,
        )
        out = render_version_report(vr)
        assert "Per-node versions:" in out
        assert "n1=1.6.9" in out and "n2=1.7.0a2" in out

    def test_omits_per_node_line_when_empty(self) -> None:
        out = render_version_report(self._vr())
        assert "Per-node versions:" not in out


class TestCaddyConfigCheck:
    """check_caddy_config compares Caddy's loaded JSON with the adapted host Caddyfile."""

    LOADED = '{"apps": {"tls": {"lifetime": 1}}}'
    CONTENT = b":443 {\n}\n"
    CID = "abc123"
    # The only commands doctor may run inside the caddy container: both only read.
    ALLOWED_IN_CONTAINER = (
        ["wget", "-T", "5", "-qO-", "http://127.0.0.1:2019/config/"],
        ["caddy", "adapt", "--config", "/dev/stdin", "--adapter", "caddyfile"],
    )

    def _fake_docker(
        self, calls: list[tuple[list[str], str | None]], **results: tuple[int, str, str] | None
    ) -> object:
        def fake(
            cmd: list[str], *, cwd: Path | None = None, input_text: str | None = None
        ) -> MagicMock | None:
            calls.append((cmd, input_text))
            if "ps" in cmd:
                key = "ps"
            elif "inspect" in cmd:
                key = "inspect"
            elif "wget" in cmd:
                key = "loaded"
            else:
                key = "adapted"
            result = results.get(key, (0, "", ""))
            if result is None:  # the command could not run at all
                return None
            rc, out, err = result
            return MagicMock(returncode=rc, stdout=out, stderr=err)

        return fake

    def _run(
        self,
        install_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        adapted: tuple[int, str, str] | None = (0, LOADED, ""),
        loaded: tuple[int, str, str] = (0, LOADED, ""),
        content: bytes | None = CONTENT,
        inspect: tuple[int, str, str] | None = None,
    ) -> tuple[CaddyConfigCheck | None, list[tuple[list[str], str | None]]]:
        install_dir.mkdir(exist_ok=True)
        caddyfile = install_dir / "Caddyfile"
        if content is not None:
            caddyfile.write_bytes(content)
        calls: list[tuple[list[str], str | None]] = []
        monkeypatch.setattr(
            "turnstone.doctor._run_docker",
            self._fake_docker(
                calls,
                ps=(0, f"{self.CID}\n", ""),
                inspect=inspect or (0, f"{caddyfile}\n", ""),
                loaded=loaded,
                adapted=adapted,
            ),
        )
        profile = _make_profile(
            install_dir, docker_available=True, compose_files=[install_dir / "compose.yaml"]
        )
        return check_caddy_config(profile), calls

    def test_in_sync_when_loaded_config_matches_adapted_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        check, calls = self._run(tmp_path, monkeypatch)
        assert check is not None and check.in_sync is True
        assert "Running the Caddyfile on disk" in render_caddy_check(check)
        # The host's copy is adapted, never the container's possibly stale mount.
        assert calls[-1][1] == self.CONTENT.decode()
        for cmd, _ in calls:
            if "exec" in cmd:
                assert cmd[cmd.index(self.CID) + 1 :] in self.ALLOWED_IN_CONTAINER
            else:
                assert not set(cmd) & MUTATING_TOKENS

    def test_stale_names_the_restart_with_a_quoted_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install = tmp_path / "my install"
        check, _ = self._run(install, monkeypatch, adapted=(0, '{"apps": {}}', ""))
        assert check is not None and check.in_sync is False
        out = render_caddy_check(check)
        assert "STALE" in out
        assert f"cd {shlex.quote(str(install))} && docker compose restart caddy" in out

    def test_unreadable_admin_api_is_inconclusive(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        check, _ = self._run(tmp_path, monkeypatch, loaded=(1, "", "refused"))
        assert check is not None and check.in_sync is None
        assert "admin API" in render_caddy_check(check)

    def test_parse_error_names_the_line_not_caddys_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Caddy quotes the offending token, and here that token is a secret.
        err = (
            '{"level":"error","msg":"parsing caddyfile tokens for \'basic_auth\': '
            'unrecognized hash algorithm: sk-live-SECRET123, at /dev/stdin:7"}'
        )
        check, _ = self._run(tmp_path, monkeypatch, adapted=(1, "", err))
        assert check is not None and check.in_sync is None
        assert "line 7" in check.detail
        assert "caddy adapt --config /dev/stdin" in check.detail
        assert "sk-live" not in check.detail

    @pytest.mark.parametrize(
        "rc, err",
        [
            (0, "WARN No files matching import glob pattern: sites/*.caddy"),
            (1, "File to import not found: sites/a.caddy, at /dev/stdin:1"),
        ],
    )
    def test_relative_imports_are_inconclusive_not_stale(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rc: int, err: str
    ) -> None:
        # From /dev/stdin Caddy resolves imports beside /dev; a missing glob still exits 0.
        check, _ = self._run(tmp_path, monkeypatch, adapted=(rc, "{}", err))
        assert check is not None and check.in_sync is None
        assert "relative path" in check.detail

    @pytest.mark.parametrize(
        "overrides, expected",
        [
            ({"content": None}, "cannot read"),
            ({"content": b"\xff\xfe not utf-8"}, "cannot read"),
            ({"adapted": None}, "did not run"),
            ({"loaded": (0, "not json", "")}, "not JSON"),
        ],
    )
    def test_other_failures_are_inconclusive(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        overrides: dict[str, Any],
        expected: str,
    ) -> None:
        check, _ = self._run(tmp_path, monkeypatch, **overrides)
        assert check is not None and check.in_sync is None
        assert expected in check.detail

    def test_unmounted_caddyfile_skips_the_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        check, _ = self._run(tmp_path, monkeypatch, inspect=(0, "\n", ""))
        assert check is None

    def test_docker_output_is_read_as_utf8(self) -> None:
        with patch("turnstone.doctor.subprocess.run") as run:
            _run_docker(["docker", "ps"])
        assert run.call_args.kwargs["encoding"] == "utf-8"

    def test_no_running_caddy_skips_the_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[list[str], str | None]] = []
        monkeypatch.setattr(
            "turnstone.doctor._run_docker", self._fake_docker(calls, ps=(0, "", ""))
        )
        profile = _make_profile(
            tmp_path, docker_available=True, compose_files=[tmp_path / "compose.yaml"]
        )
        assert check_caddy_config(profile) is None
        assert check_caddy_config(_make_profile(tmp_path)) is None
        assert len(calls) == 1

    def test_full_report_includes_section_only_when_checked(self, tmp_path: Path) -> None:
        profile = _make_profile(tmp_path)
        vr = VersionReport(__version__, "", {}, [], [], False, "", "", "skipped", False, False)
        verdict = BackendVerdict(False, "no db")
        assert "## Caddy" not in render_full_report(profile, vr, verdict)
        check = CaddyConfigCheck("/x/Caddyfile", "/x", True)
        assert "## Caddy" in render_full_report(profile, vr, verdict, check)


class TestVersionBehind:
    def test_behind(self) -> None:
        assert _version_behind("1.6.5", "1.6.9") is True

    def test_not_behind(self) -> None:
        assert _version_behind("1.7.0a2", "1.6.9") is False

    def test_missing_inputs(self) -> None:
        assert _version_behind("", "1.6.9") is False
        assert _version_behind("1.6.9", "") is False

    def test_unparseable(self) -> None:
        assert _version_behind("not-a-version", "1.6.9") is False


class TestUpstreamFetchParsing:
    def test_classifies_stable_vs_prerelease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tags = [{"name": "v1.5.18"}, {"name": "v1.6.9"}, {"name": "v1.7.0a1"}, {"name": "v1.7.0a2"}]
        monkeypatch.setattr("turnstone.doctor._upstream_tags", lambda timeout: tags)
        stable, experimental, err = _fetch_upstream_versions()
        assert stable == "1.6.9"
        assert experimental == "1.7.0a2"
        assert err == ""

    def test_an_error_status_reads_as_one_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx2

        def forbidden(timeout: float) -> object:
            request = httpx2.Request("GET", "https://tags.example/tags")
            response = httpx2.Response(403, request=request)
            raise httpx2.HTTPStatusError("forbidden", request=request, response=response)

        monkeypatch.setattr("turnstone.doctor._upstream_tags", forbidden)
        assert _fetch_upstream_versions() == ("", "", "HTTP 403 Forbidden")

    def test_a_socks_proxy_the_client_cannot_use_degrades(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Without the socksio package, building a client for a socks proxy raises ImportError;
        # nothing is dialed.
        monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:1")
        monkeypatch.setattr("turnstone.doctor.GITHUB_TAGS_URL", "http://127.0.0.1:1/tags")
        stable, experimental, err = _fetch_upstream_versions(timeout=1)
        assert (stable, experimental) == ("", "")
        assert err


# ---------------------------------------------------------------------------
# _DoctorLLM provider conversion
# ---------------------------------------------------------------------------


class TestDoctorLLMOpenAI:
    def test_text_response(self) -> None:
        llm = _DoctorLLM("openai", MagicMock(), "gpt-5.4")
        choice = MagicMock()
        choice.message.content = "Hello!"
        choice.message.tool_calls = None
        choice.finish_reason = "stop"
        llm.client.chat.completions.create.return_value = MagicMock(choices=[choice])
        content, tool_calls, reason = llm.complete([{"role": "user", "content": "hi"}], TOOLS)
        assert content == "Hello!" and tool_calls is None and reason == "stop"

    def test_tool_call_response(self) -> None:
        llm = _DoctorLLM("openai", MagicMock(), "gpt-5.4")
        tc = MagicMock()
        tc.id = "call_123"
        tc.function.name = "check_docker"
        tc.function.arguments = "{}"
        choice = MagicMock()
        choice.message.content = ""
        choice.message.tool_calls = [tc]
        choice.finish_reason = "tool_calls"
        llm.client.chat.completions.create.return_value = MagicMock(choices=[choice])
        _content, tool_calls, _reason = llm.complete([{"role": "user", "content": "x"}], TOOLS)
        assert tool_calls is not None and tool_calls[0]["function"]["name"] == "check_docker"

    def test_null_response_raises(self) -> None:
        llm = _DoctorLLM("openai", MagicMock(), "gpt-5.4")
        llm.client.chat.completions.create.return_value = None
        with pytest.raises(RuntimeError):
            llm.complete([{"role": "user", "content": "x"}], [])


def _streams(client: MagicMock, resp: MagicMock) -> None:
    """Make a stubbed Anthropic client answer its streamed call with *resp*."""
    client.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = resp


class TestDoctorLLMAnthropic:
    def _make(self) -> _DoctorLLM:
        return _DoctorLLM("anthropic", MagicMock(), "claude-sonnet-4-6")

    def test_system_extracted(self) -> None:
        llm = self._make()
        resp = MagicMock()
        resp.content = [MagicMock(type="text", text="ok")]
        resp.stop_reason = "end_turn"
        _streams(llm.client, resp)
        llm.complete([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], [])
        kwargs = llm.client.messages.stream.call_args[1]
        assert kwargs["system"] == "sys"
        assert all(m["role"] != "system" for m in kwargs["messages"])

    def test_the_reply_limit_is_the_one_it_was_given(self) -> None:
        """This API requires the field.  The doctor has no figure of its own, which would cut a
        thinking model off: the caller resolves the model's own limit."""
        llm = _DoctorLLM("anthropic", MagicMock(), "claude-sonnet-4-6", 9_000)
        resp = MagicMock(stop_reason="end_turn")
        resp.content = [MagicMock(type="text", text="ok")]
        _streams(llm.client, resp)
        llm.complete([{"role": "user", "content": "hi"}], [])
        assert llm.client.messages.stream.call_args[1]["max_tokens"] == 9_000

    def test_the_connection_check_carries_the_models_own_limit(self) -> None:
        """A server that refuses the limit must fail the check, not every diagnosis call after
        it."""
        from turnstone.doctor import _validate_connection

        llm = _DoctorLLM("anthropic", MagicMock(), "claude-sonnet-4-6", 9_000)
        bounded = llm.client.with_options.return_value
        resp = MagicMock(stop_reason="end_turn")
        resp.content = [MagicMock(type="text", text="ok")]
        _streams(bounded, resp)
        assert _validate_connection(llm) == (True, "")
        assert bounded.messages.stream.call_args[1]["max_tokens"] == 9_000
        bounded.messages.stream.side_effect = RuntimeError("400: max_tokens 9000 > 8192")
        assert _validate_connection(llm) == (False, "400: max_tokens 9000 > 8192")
        # The other family sends no limit, in the check as in a diagnosis.
        other = _DoctorLLM("openai", MagicMock(), "m")
        other.client.with_options.return_value.chat.completions.create.return_value = None
        _validate_connection(other)
        sent = other.client.with_options.return_value.chat.completions.create.call_args[1]
        assert "max_tokens" not in sent and "max_completion_tokens" not in sent

    def test_a_reply_that_ends_early_is_no_reply(self) -> None:
        """A proxy can end the event stream cleanly in the middle of a reply.  The streaming
        client then hands back what it had, with no stop reason: a tool call with half of its
        arguments must not be run."""
        llm = self._make()
        cut = MagicMock(stop_reason=None)
        cut.content = [MagicMock(type="tool_use", id="t", input={}, name="read_file")]
        _streams(llm.client, cut)
        with pytest.raises(RuntimeError, match="ended before it was complete"):
            llm.complete([{"role": "user", "content": "hi"}], [])

    def test_the_connection_check_has_ten_seconds_in_all(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A streamed reply restarts the client's read timeout with every event, so a slow or
        hung backend that keeps sending would pass for reachable."""
        import time

        from turnstone import doctor
        from turnstone.doctor import _validate_connection

        monkeypatch.setattr(doctor, "_CHECK_SECONDS", 0.05)
        llm = _DoctorLLM("anthropic", MagicMock(), "claude-sonnet-4-6", 9_000)
        bounded = llm.client.with_options.return_value
        resp = MagicMock(stop_reason="end_turn")
        resp.content = [MagicMock(type="text", text="ok")]
        stream = bounded.messages.stream.return_value.__enter__.return_value
        stream.get_final_message.side_effect = lambda: time.sleep(0.2) or resp
        ok, why = _validate_connection(llm)
        assert not ok and why
        assert llm.client.with_options.call_args.kwargs == {"timeout": 0.05, "max_retries": 0}

    @pytest.mark.parametrize(
        ("content_type", "body"),
        [
            ("text/html", b"<html>Sign in</html>"),
            ("application/json", b'{"error": "no"}'),
            ("text/event-stream", b""),
        ],
        ids=["a web page", "an error object", "an empty stream"],
    )
    def test_a_reply_that_is_no_model_reply_fails_the_connection_check(
        self, content_type: str, body: bytes
    ) -> None:
        """A gateway's login page answers 200 too.  The real client, with only its transport
        replaced: the check must fail, and say something."""
        import httpx2

        from turnstone.core.providers import create_client
        from turnstone.doctor import _validate_connection

        def answer(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, headers={"content-type": content_type}, content=body)

        client = create_client("anthropic", base_url="", api_key="sk-test-not-a-key")
        client._client._transport = httpx2.MockTransport(answer)
        for mount in list(client._client._mounts):
            client._client._mounts[mount] = httpx2.MockTransport(answer)
        client.with_options = lambda **_: client  # type: ignore[method-assign]
        ok, why = _validate_connection(_DoctorLLM("anthropic", client, "claude-sonnet-4-6", 9_000))
        assert not ok and why

    @pytest.mark.parametrize(("ceiling", "expected"), [(128_000, 32_768), (8_000, 8_000)])
    def test_without_an_alias_it_is_the_settings_default(
        self, monkeypatch: pytest.MonkeyPatch, ceiling: int, expected: int
    ) -> None:
        """Interactive selection has no alias and no settings store: the rule of every framework
        call then gives the setting's default, and the model's maximum output bounds it."""
        from turnstone.core.providers import create_provider
        from turnstone.core.providers._protocol import ModelCapabilities

        monkeypatch.setattr(
            create_provider("anthropic"),
            "get_capabilities",
            lambda model: ModelCapabilities(max_output_tokens=ceiling),
        )
        assert _DoctorLLM("anthropic", MagicMock(), "some-model").max_tokens == expected
        assert _DoctorLLM("openai", MagicMock(), "some-model").max_tokens is None  # no field sent

    @pytest.mark.parametrize("limit", [9_000, 32_768, 128_000])
    def test_a_real_client_sends_a_large_limit(self, limit: int) -> None:
        """The client refuses a request that doesn't stream when its limit allows a reply of
        more than ten minutes, before anything is sent.  A stubbed client can't show that, so
        this one is real and only its transport is replaced."""
        import httpx2

        from turnstone.core.providers import create_client

        events = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
        stream = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        sent: list[dict[str, Any]] = []

        def answer(request: httpx2.Request) -> httpx2.Response:
            sent.append(json.loads(request.content))
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=stream.encode()
            )

        client = create_client("anthropic", base_url="", api_key="sk-test-not-a-key")
        client._client._transport = httpx2.MockTransport(answer)
        for mount in list(client._client._mounts):
            client._client._mounts[mount] = httpx2.MockTransport(answer)
        llm = _DoctorLLM("anthropic", client, "claude-sonnet-4-6", limit)
        assert llm.complete([{"role": "user", "content": "hi"}], []) == ("ok", None, "end_turn")
        assert [(body["max_tokens"], body["stream"]) for body in sent] == [(limit, True)]

    def test_tool_result_converted(self) -> None:
        llm = self._make()
        resp = MagicMock()
        resp.content = [MagicMock(type="text", text="done")]
        resp.stop_reason = "end_turn"
        _streams(llm.client, resp)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "check_docker", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "Docker: installed"},
        ]
        llm.complete(messages, TOOLS)
        api_messages = llm.client.messages.stream.call_args[1]["messages"]
        found = any(
            isinstance(m.get("content"), list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
            for m in api_messages
        )
        assert found

    def test_tool_format_conversion(self) -> None:
        llm = self._make()
        resp = MagicMock()
        resp.content = [MagicMock(type="text", text="ok")]
        resp.stop_reason = "end_turn"
        _streams(llm.client, resp)
        llm.complete(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], TOOLS[:1]
        )
        api_tools = llm.client.messages.stream.call_args[1]["tools"]
        assert api_tools[0]["name"] == "read_file" and "input_schema" in api_tools[0]


# ---------------------------------------------------------------------------
# Conversation loop
# ---------------------------------------------------------------------------


class TestConversationLoop:
    def test_quit_exits(self) -> None:
        llm = MagicMock(spec=_DoctorLLM)
        llm.complete.return_value = ("What's wrong?", None, "stop")
        with patch("builtins.input", return_value="quit"):
            _run_conversation(llm, Path("/tmp"), "ctx")

    def test_tool_calls_executed(self, tmp_path: Path) -> None:
        llm = MagicMock(spec=_DoctorLLM)
        llm.complete.side_effect = [
            (
                "",
                [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "check_port", "arguments": '{"port": 8080}'},
                    }
                ],
                "tool_calls",
            ),
            ("Looks fine.", None, "stop"),
        ]
        with patch("builtins.input", return_value="quit"):
            _run_conversation(llm, tmp_path, "ctx")
        assert llm.complete.call_count == 2
        second = llm.complete.call_args_list[1][0][0]
        tool_msgs = [m for m in second if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "tc1"

    def test_finish_exits(self, tmp_path: Path) -> None:
        llm = MagicMock(spec=_DoctorLLM)
        llm.complete.return_value = (
            "",
            [
                {
                    "id": "f",
                    "type": "function",
                    "function": {"name": "finish", "arguments": '{"summary": "done"}'},
                }
            ],
            "tool_calls",
        )
        _run_conversation(llm, tmp_path, "ctx")
        assert llm.complete.call_count == 1

    def test_empty_input_skipped(self) -> None:
        llm = MagicMock(spec=_DoctorLLM)
        llm.complete.return_value = ("Ask me.", None, "stop")
        calls = {"n": 0}

        def fake_input(prompt: str = "") -> str:
            calls["n"] += 1
            return "" if calls["n"] <= 2 else "quit"

        with patch("builtins.input", side_effect=fake_input):
            _run_conversation(llm, Path("/tmp"), "ctx")


# ---------------------------------------------------------------------------
# Interactive provider selection (fallback)
# ---------------------------------------------------------------------------


class TestSelectProvider:
    def test_openai(self) -> None:
        with (
            patch("builtins.input", side_effect=["1", ""]),
            patch("getpass.getpass", return_value="sk-test"),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            provider, _client, model = _select_provider()
        assert provider == "openai" and model == "gpt-5.4"

    def test_local(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with (
            patch("builtins.input", side_effect=["3", "http://localhost:8000/v1", "my-model"]),
            patch("getpass.getpass", return_value="none"),
            patch("openai.OpenAI", return_value=MagicMock()),
        ):
            provider, _client, model = _select_provider()
        assert provider == "openai" and model == "my-model"

    def test_an_env_key_is_offered_without_its_line_break(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A variable filled from a file keeps the file's line break, which is not part of the key.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-file" + chr(10))
        with (
            patch("builtins.input", side_effect=["1", "", ""]),
            patch("openai.OpenAI", return_value=MagicMock()) as openai_cls,
        ):
            _select_provider()
        assert openai_cls.call_args.kwargs["api_key"] == "sk-from-file"

    def test_an_env_key_a_header_cannot_carry_is_not_offered(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk" + chr(1) + "keymarker")
        with (
            patch("builtins.input", side_effect=["3", "http://localhost:8000/v1", "my-model"]),
            patch("getpass.getpass", return_value="none") as prompt,
            patch("openai.OpenAI", return_value=MagicMock()) as openai_cls,
        ):
            _select_provider()
        prompt.assert_called_once()
        assert openai_cls.call_args.kwargs["api_key"] == "none"
        out = capsys.readouterr().out
        assert "$OPENAI_API_KEY is a value an HTTP header cannot carry" in out
        assert "keymarker" not in out


# ---------------------------------------------------------------------------
# CLI report smoke
# ---------------------------------------------------------------------------


class TestReportCLI:
    def test_report_prints_sections(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from turnstone import doctor

        # Keep the smoke hermetic: no DB, no docker/systemd probing.
        monkeypatch.setattr(doctor, "open_storage", lambda profile: (None, "no db (test)"))
        monkeypatch.setattr(doctor, "_docker_available", lambda: False)
        monkeypatch.setattr(doctor, "_systemd_units", lambda: [])
        monkeypatch.setattr(
            sys, "argv", ["turnstone-doctor", "--report", "--offline", "--dir", str(tmp_path)]
        )
        doctor.main()
        out = capsys.readouterr().out
        assert "## Install profile" in out
        assert "## Versions" in out
        assert "## LLM backend" in out


# ---------------------------------------------------------------------------
# Constants / tool sanity
# ---------------------------------------------------------------------------


class TestConstants:
    def test_system_prompt_is_diagnose_only(self) -> None:
        assert "DIAGNOSE-ONLY" in SYSTEM_PROMPT
        assert "Turnstone" in SYSTEM_PROMPT
        assert len(SYSTEM_PROMPT) > 500

    def test_all_tools_well_formed(self) -> None:
        for tool in TOOLS:
            assert tool["type"] == "function"
            fn = tool["function"]
            assert "name" in fn and "description" in fn
            assert fn["parameters"]["type"] == "object"

    def test_all_tools_have_implementations(self) -> None:
        from turnstone.doctor import TOOL_FUNCTIONS

        for tool in TOOLS:
            assert tool["function"]["name"] in TOOL_FUNCTIONS

    def test_expected_diagnostic_tools_present(self) -> None:
        names = {t["function"]["name"] for t in TOOLS}
        assert {
            "read_file",
            "compose_status",
            "compose_logs",
            "http_health",
            "check_llm_backend",
            "finish",
        } <= names
        # setup-only tools must be gone
        assert (
            "write_file" not in names
            and "write_compose" not in names
            and "generate_secret" not in names
        )
