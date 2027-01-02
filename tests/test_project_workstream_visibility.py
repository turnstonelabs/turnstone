"""Private-project workstream visibility enforcement.

Covers the tenancy predicate (:class:`WorkstreamProjectVisibility`), the
create-time attach gate (:func:`ensure_project_attachable`), the row-access
gate in :func:`resolve_workstream_owner`, and the saved-list filter applied
by ``list_saved_workstreams`` — the choke points that keep workstreams
attached to a private project out of non-members' listings and 403 their
direct access.
"""

from __future__ import annotations

import queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests._coord_test_helpers import MockStorage
from tests._storage_fakes import stamp_updated_newest_first
from tests._sub_agent_console import console_of
from tests._sub_agent_node import by_prompt, call, hand_on, nodes, wait_for
from turnstone.console.collector import ClusterCollector, NodeSnapshot
from turnstone.console.server import _ClusterTenancyFilter
from turnstone.core.auth import (
    WorkstreamProjectVisibility,
    ensure_project_attachable,
)

pytestmark = pytest.mark.anyio


def _fake_storage(
    *,
    visibility: str = "private",
    owner: str = "alice",
    members: tuple[str, ...] = (),
    permissions: tuple[str, ...] = (),
    state: str = "active",
    missing: bool = False,
) -> MagicMock:
    storage = MagicMock()
    if missing:
        storage.get_project.return_value = None
    else:
        storage.get_project.return_value = {
            "project_id": "p1",
            "name": "P1",
            "owner_id": owner,
            "visibility": visibility,
            "state": state,
        }
    storage.is_project_member.side_effect = lambda pid, uid: uid in members
    storage.get_user_permissions.return_value = set(permissions)
    return storage


class _FakeAuth:
    def __init__(
        self,
        user_id: str,
        scopes: tuple[str, ...] = (),
        permissions: tuple[str, ...] = (),
    ) -> None:
        self.user_id = user_id
        self._scopes = set(scopes)
        self._permissions = set(permissions)

    def has_scope(self, scope: str) -> bool:
        return scope in self._scopes

    def has_permission(self, permission: str) -> bool:
        return permission in self._permissions


def _request_for(
    uid: str,
    scopes: tuple[str, ...] = (),
    permissions: tuple[str, ...] = (),
    *,
    storage: Any = None,
) -> Any:
    return SimpleNamespace(
        state=SimpleNamespace(auth_result=_FakeAuth(uid, scopes, permissions)),
        app=SimpleNamespace(state=SimpleNamespace(auth_storage=storage)),
        query_params={},
    )


class TestWsVisiblePredicate:
    def test_no_project_always_visible(self) -> None:
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage())
        assert vis.ws_visible(None)
        assert vis.ws_visible("")

    def test_dangling_project_visible(self) -> None:
        # Project deletion leaves ws links behind — no row, no privacy.
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage(missing=True))
        assert vis.ws_visible("p1")

    def test_public_project_visible_to_anyone(self) -> None:
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage(visibility="public"))
        assert vis.ws_visible("p1")

    def test_private_hidden_from_non_member(self) -> None:
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage())
        assert not vis.ws_visible("p1")

    def test_private_visible_to_project_owner(self) -> None:
        vis = WorkstreamProjectVisibility("alice", storage=_fake_storage())
        assert vis.ws_visible("p1")

    def test_private_visible_to_member(self) -> None:
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage(members=("bob",)))
        assert vis.ws_visible("p1")

    def test_private_visible_to_ws_creator(self) -> None:
        # A workstream's own creator never loses sight of it, even after
        # a membership revoke leaves a legacy private-project link.
        vis = WorkstreamProjectVisibility("bob", storage=_fake_storage())
        assert vis.ws_visible("p1", ws_owner="bob")

    def test_private_hidden_from_anonymous(self) -> None:
        vis = WorkstreamProjectVisibility("", storage=_fake_storage())
        assert not vis.ws_visible("p1")

    def test_bypass_sees_everything(self) -> None:
        vis = WorkstreamProjectVisibility("bob", bypass=True, storage=_fake_storage())
        assert vis.ws_visible("p1")

    def test_storage_error_fails_closed(self) -> None:
        storage = MagicMock()
        storage.get_project.side_effect = RuntimeError("db down")
        vis = WorkstreamProjectVisibility("bob", storage=storage)
        assert not vis.ws_visible("p1")

    def test_project_rows_memoized(self) -> None:
        storage = _fake_storage(visibility="public")
        vis = WorkstreamProjectVisibility("bob", storage=storage)
        assert vis.ws_visible("p1")
        assert vis.ws_visible("p1")
        assert storage.get_project.call_count == 1

    def test_for_request_bypass_rules(self) -> None:
        # Only service scope bypasses (node→console machine plumbing,
        # re-filtered per-user at the console edge).
        assert WorkstreamProjectVisibility.for_request(
            _request_for("bob", scopes=("service",))
        )._bypass
        # admin.cluster.inspect gates the inspect *surfaces* but does NOT
        # bypass private-project tenancy — the admin filters as themselves.
        assert not WorkstreamProjectVisibility.for_request(
            _request_for("bob", permissions=("admin.cluster.inspect",))
        )._bypass
        assert not WorkstreamProjectVisibility.for_request(_request_for("bob"))._bypass


class TestEnsureProjectAttachable:
    def test_no_project_allowed(self) -> None:
        assert ensure_project_attachable("bob", "", storage=_fake_storage()) is None

    def test_unknown_project_is_400(self) -> None:
        denied = ensure_project_attachable("bob", "p1", storage=_fake_storage(missing=True))
        assert denied == (400, "unknown project_id")

    @pytest.mark.parametrize(
        ("scenario", "user_id", "storage", "allowed"),
        [
            ("owner-no-role", "alice", _fake_storage(), True),
            (
                "private-member-read",
                "bob",
                _fake_storage(members=("bob",), permissions=("project.read",)),
                True,
            ),
            (
                "private-member-no-read",
                "bob",
                _fake_storage(members=("bob",)),
                False,
            ),
            (
                "private-member-read-revoked",
                "bob",
                _fake_storage(members=("bob",), permissions=()),
                False,
            ),
            (
                "private-member-write-only",
                "bob",
                _fake_storage(members=("bob",), permissions=("project.write",)),
                False,
            ),
            (
                "public-nonmember-read",
                "bob",
                _fake_storage(visibility="public", permissions=("project.read",)),
                True,
            ),
            (
                "public-nonmember-no-read",
                "bob",
                _fake_storage(visibility="public"),
                False,
            ),
            (
                "public-nonmember-write-only",
                "bob",
                _fake_storage(visibility="public", permissions=("project.write",)),
                False,
            ),
            (
                "private-nonmember-read",
                "bob",
                _fake_storage(permissions=("project.read",)),
                False,
            ),
            (
                "archived-owner",
                "alice",
                _fake_storage(state="archived"),
                False,
            ),
            (
                "archived-public-reader",
                "bob",
                _fake_storage(
                    visibility="public",
                    state="archived",
                    permissions=("project.read",),
                ),
                False,
            ),
            (
                "empty-principal-public",
                "",
                _fake_storage(visibility="public", permissions=("project.read",)),
                False,
            ),
        ],
    )
    def test_active_project_read_matrix(
        self,
        scenario: str,
        user_id: str,
        storage: MagicMock,
        allowed: bool,
    ) -> None:
        del scenario
        result = ensure_project_attachable(user_id, "p1", storage=storage)
        assert (result is None) is allowed
        if not allowed:
            assert result == (403, "project is not available for workstream attachment")

    @pytest.mark.parametrize(
        "failed_operation",
        ["get_project", "is_project_member", "get_user_permissions"],
    )
    def test_storage_error_fails_closed(self, failed_operation: str) -> None:
        storage = _fake_storage(
            visibility="public",
            permissions=("project.read",),
        )
        getattr(storage, failed_operation).side_effect = RuntimeError("db down")

        assert ensure_project_attachable("bob", "p1", storage=storage) == (
            403,
            "project is not available for workstream attachment",
        )

    def test_existing_project_is_fetched_once(self) -> None:
        storage = _fake_storage(members=("bob",), permissions=("project.read",))

        assert ensure_project_attachable("bob", "p1", storage=storage) is None
        storage.get_project.assert_called_once_with("p1")
        storage.is_project_member.assert_called_once_with("p1", "bob")
        storage.get_user_permissions.assert_called_once_with("bob")

    def test_effective_project_read_revocation_denies_attach(self, tmp_db: str) -> None:
        from turnstone.core.storage import get_storage

        storage = get_storage()
        storage.create_user("bob", "bob", "Bob", "hash")
        storage.create_project("p1", "P1", "alice")
        storage.add_project_member("p1", "bob")
        storage.create_role("reader", "reader", "Reader", "project.read", True)
        storage.assign_role("bob", "reader")

        assert ensure_project_attachable("bob", "p1", storage=storage) is None
        storage.set_role_overrides("reader", set(), {"project.read"})
        assert ensure_project_attachable("bob", "p1", storage=storage) == (
            403,
            "project is not available for workstream attachment",
        )


class TestResolveWorkstreamOwnerProjectGate:
    """Integration against the real (ephemeral) storage: the row-access
    gate every interactive ws-scoped verb inherits via tenant_check."""

    def _seed(self, *, member: bool) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage

        storage = get_storage()
        storage.create_project("p1", "Secret", "alice")
        if member:
            storage.add_project_member("p1", "bob")
        register_workstream("ws-priv", user_id="alice", project_id="p1")

    def test_non_member_gets_403(self, tmp_db: str) -> None:
        from turnstone.core.web_helpers import resolve_workstream_owner

        self._seed(member=False)
        owner, err = resolve_workstream_owner(_request_for("bob"), "ws-priv")
        assert err is not None and err.status_code == 403

    def test_member_resolves_owner(self, tmp_db: str) -> None:
        from turnstone.core.web_helpers import resolve_workstream_owner

        self._seed(member=True)
        owner, err = resolve_workstream_owner(_request_for("bob"), "ws-priv")
        assert err is None
        assert owner == "alice"

    def test_ws_creator_bypasses(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage
        from turnstone.core.web_helpers import resolve_workstream_owner

        storage = get_storage()
        storage.create_project("p1", "Secret", "alice")
        # bob created a ws in alice's private project, then lost access —
        # bob still reaches his own workstream.
        register_workstream("ws-bob", user_id="bob", project_id="p1")
        owner, err = resolve_workstream_owner(_request_for("bob"), "ws-bob")
        assert err is None
        assert owner == "bob"

    def test_admin_inspect_does_not_bypass(self, tmp_db: str) -> None:
        # A permitted admin (admin.cluster.inspect) who isn't the owner /
        # creator / member of a private project is still 403'd at the row
        # gate — the permission gates the inspect surface, not the tenancy.
        from turnstone.core.web_helpers import resolve_workstream_owner

        self._seed(member=False)
        owner, err = resolve_workstream_owner(
            _request_for("bob", permissions=("admin.cluster.inspect",)), "ws-priv"
        )
        assert err is not None and err.status_code == 403

    def test_missing_ws_still_404s(self, tmp_db: str) -> None:
        from turnstone.core.web_helpers import resolve_workstream_owner

        owner, err = resolve_workstream_owner(_request_for("bob"), "nope")
        assert err is not None and err.status_code == 404

    def test_unreadable_ws_503s(self, tmp_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage
        from turnstone.core.web_helpers import resolve_workstream_owner

        register_workstream("ws-pub", user_id="alice")

        def _broken(_ws_id: str) -> None:
            raise RuntimeError("db down")

        monkeypatch.setattr(get_storage(), "get_workstream", _broken)
        owner, err = resolve_workstream_owner(_request_for("bob"), "ws-pub")
        assert err is not None and err.status_code == 503

    def test_public_project_ws_resolves(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage
        from turnstone.core.web_helpers import resolve_workstream_owner

        storage = get_storage()
        storage.create_project("p1", "Open", "alice")
        storage.update_project("p1", visibility="public")
        register_workstream("ws-pub", user_id="alice", project_id="p1")
        owner, err = resolve_workstream_owner(_request_for("bob"), "ws-pub")
        assert err is None
        assert owner == "alice"


class TestSavedListFilter:
    """The saved-sessions list drops private-project rows server-side and
    carries project_id on surviving rows (real ephemeral DB)."""

    async def test_saved_rows_filtered_and_carry_project_id(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream, save_message
        from turnstone.core.storage import get_storage

        storage = get_storage()
        storage.create_project("p1", "Secret", "alice")
        storage.create_project("p2", "Open", "alice")
        storage.update_project("p2", visibility="public")

        register_workstream("ws-plain", user_id="alice")
        register_workstream("ws-priv", user_id="alice", project_id="p1")
        register_workstream("ws-pub", user_id="alice", project_id="p2")
        register_workstream("ws-own", user_id="bob", project_id="p1")
        for wid in ("ws-plain", "ws-priv", "ws-pub", "ws-own"):
            save_message(wid, "user", "hello")

        body = await _saved_body(_request_for("bob", storage=storage))
        ids = {r["ws_id"] for r in body["workstreams"]}
        # bob: no membership in p1 — alice's private ws is dropped; the
        # public-project ws, the project-less ws, and bob's own
        # private-project ws all survive.
        assert ids == {"ws-plain", "ws-pub", "ws-own"}
        assert body["total"] == 3
        by_id = {r["ws_id"]: r for r in body["workstreams"]}
        assert by_id["ws-pub"]["project_id"] == "p2"
        assert by_id["ws-plain"]["project_id"] is None

        body_alice = await _saved_body(_request_for("alice", storage=storage))
        assert {r["ws_id"] for r in body_alice["workstreams"]} == {
            "ws-plain",
            "ws-priv",
            "ws-pub",
            "ws-own",
        }


async def _saved_body(request: Any) -> dict[str, Any]:
    import json

    from turnstone.core.session_routes import SessionEndpointConfig, make_saved_handler
    from turnstone.core.workstream import WorkstreamKind

    cfg = SessionEndpointConfig(
        permission_gate=None,
        manager_lookup=lambda request: (None, None),
        tenant_check=None,
        not_found_label="Workstream not found",
        audit_action_prefix="workstream",
        list_kind=WorkstreamKind.INTERACTIVE,
    )
    response = await make_saved_handler(cfg)(request)
    assert response.status_code == 200
    body: dict[str, Any] = json.loads(bytes(response.body))
    return body


class TestTriStateVisibility:
    def test_undetermined_on_storage_error(self) -> None:
        storage = MagicMock()
        storage.get_project.side_effect = RuntimeError("db down")
        vis = WorkstreamProjectVisibility("bob", storage=storage)
        assert vis.ws_visibility("p1") is None
        # The boolean form stays fail-closed.
        assert vis.ws_visible("p1") is False

    def test_definitive_verdicts(self) -> None:
        assert (
            WorkstreamProjectVisibility(
                "bob", storage=_fake_storage(visibility="public")
            ).ws_visibility("p1")
            is True
        )
        assert (
            WorkstreamProjectVisibility("bob", storage=_fake_storage()).ws_visibility("p1") is False
        )


class _ScriptedVis:
    """ws_visibility stub: per-pid verdict, or a list consumed per call."""

    def __init__(self, verdicts: dict, bypass: bool = False) -> None:
        self.verdicts = dict(verdicts)
        self.bypass = bypass
        self.calls = 0

    def ws_visibility(self, pid, ws_owner=""):
        self.calls += 1
        v = self.verdicts.get(pid or "", True)
        if isinstance(v, list):
            return v.pop(0) if len(v) > 1 else v[0]
        return v


class TestClusterTenancyFilter:
    def _snap(self):
        return {
            "nodes": [
                {
                    "node_id": "node-a",
                    "workstreams": [
                        {"ws_id": "w-vis", "state": "running", "project_id": "", "user_id": "a"},
                        {"ws_id": "w-priv", "state": "running", "project_id": "ph", "user_id": "a"},
                    ],
                }
            ],
            "overview": {
                "nodes": 1,
                "workstreams": 2,
                "states": {"running": 2, "thinking": 0, "idle": 0},
            },
        }

    def test_snapshot_filters_rows_and_rederives_overview(self) -> None:
        from turnstone.console.server import _ClusterTenancyFilter

        filt = _ClusterTenancyFilter(_ScriptedVis({"ph": False}))
        snap = filt.filter_snapshot(self._snap())
        assert [w["ws_id"] for w in snap["nodes"][0]["workstreams"]] == ["w-vis"]
        # Overview no longer leaks the hidden row's existence or state.
        assert snap["overview"]["workstreams"] == 1
        assert snap["overview"]["states"] == {"running": 1, "thinking": 0, "idle": 0}
        # Later sparse events for the hidden ws are suppressed.
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w-priv"}) is False
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w-vis"}) is True

    def test_a_node_record_passes_without_a_storage_lookup(self) -> None:
        # node_updated (#1667) carries node-level fields only, which every user who can open the
        # stream already sees in the snapshot.
        from turnstone.console.server import _ClusterTenancyFilter

        vis = _ScriptedVis({"ph": False})
        filt = _ClusterTenancyFilter(vis)
        filt.filter_snapshot(self._snap())
        calls_before = vis.calls
        event = {
            "type": "node_updated",
            "node_id": "node-a",
            "reachable": True,
            "health": {"status": "ok"},
        }
        assert filt.event_touches_storage(event) is False
        assert filt.event_visible(event) is True
        assert vis.calls == calls_before

    def test_bypass_leaves_snapshot_untouched(self) -> None:
        from turnstone.console.server import _ClusterTenancyFilter

        filt = _ClusterTenancyFilter(_ScriptedVis({"ph": False}, bypass=True))
        snap = filt.filter_snapshot(self._snap())
        assert len(snap["nodes"][0]["workstreams"]) == 2
        assert snap["overview"]["workstreams"] == 2  # collector aggregate preserved
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w-priv"}) is True
        assert filt.event_touches_storage({"type": "ws_created", "ws_id": "x"}) is False

    def test_ws_unloaded_is_judged_even_after_a_close_cleared_the_id(self) -> None:
        """A stale holder's unload after the new owner's close must not reveal a hidden row."""
        from turnstone.console.server import _ClusterTenancyFilter

        filt = _ClusterTenancyFilter(_ScriptedVis({"ph": False}))
        filt.filter_snapshot(self._snap())  # w-priv judged hidden
        assert filt.event_visible({"type": "ws_closed", "ws_id": "w-priv"}) is False
        unloaded = {
            "type": "ws_unloaded",
            "ws_id": "w-priv",
            "node_id": "node-a",
            "project_id": "ph",
            "user_id": "a",
        }
        assert filt.event_touches_storage(unloaded) is True
        assert filt.event_visible(unloaded) is False
        assert filt.event_visible({**unloaded, "ws_id": "w-vis", "project_id": ""}) is True

    def test_ws_created_judged_and_closed_cleans_up(self) -> None:
        from turnstone.console.server import _ClusterTenancyFilter

        filt = _ClusterTenancyFilter(_ScriptedVis({"ph": False}))
        created = {"type": "ws_created", "ws_id": "w1", "project_id": "ph", "user_id": "b"}
        assert filt.event_visible(created) is False
        assert filt.event_visible({"type": "ws_rename", "ws_id": "w1"}) is False
        # The close of a never-shown workstream is itself suppressed…
        assert filt.event_visible({"type": "ws_closed", "ws_id": "w1"}) is False
        # …and the state is cleaned, so an unrelated later event passes.
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w1"}) is True

    def test_undetermined_suppresses_then_retries(self) -> None:
        from turnstone.console.server import _ClusterTenancyFilter

        vis = _ScriptedVis({"pu": [None, True]})
        filt = _ClusterTenancyFilter(vis)
        created = {"type": "ws_created", "ws_id": "w1", "project_id": "pu", "user_id": "b"}
        # Storage blip: suppressed but NOT pinned hidden.
        assert filt.event_visible(created) is False
        assert "w1" in filt._unresolved
        # Within the retry interval later events stay suppressed without
        # re-hitting storage.
        calls_before = vis.calls
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w1"}) is False
        assert vis.calls == calls_before
        # Past the interval the row is re-judged and recovers.
        filt._RETRY_INTERVAL_S = 0.0
        filt._retry_after["w1"] = 0.0
        assert filt.event_touches_storage({"type": "cluster_state", "ws_id": "w1"}) is True
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w1"}) is True
        assert "w1" not in filt._unresolved

    def test_denied_verdict_pins_hidden(self) -> None:
        from turnstone.console.server import _ClusterTenancyFilter

        vis = _ScriptedVis({"pu": [None, False]})
        filt = _ClusterTenancyFilter(vis)
        filt._RETRY_INTERVAL_S = 0.0
        assert (
            filt.event_visible(
                {"type": "ws_created", "ws_id": "w1", "project_id": "pu", "user_id": "b"}
            )
            is False
        )
        filt._retry_after["w1"] = 0.0
        assert filt.event_visible({"type": "cluster_state", "ws_id": "w1"}) is False
        assert "w1" in filt._hidden and "w1" not in filt._unresolved


class TestSubAgentsOfAPrivateConversation:
    def test_nothing_of_them_follows_a_delete(
        self, storage_backend: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A list that comes behind the close reaches nobody."""
        storage_backend.create_project("secret", "Secret", "alice", "private")
        with nodes(storage_backend, monkeypatch) as make_node:
            node = make_node()
            node.model.script = by_prompt(
                {
                    "go": [hand_on("C: one", "C: two"), "done"],
                    "C:": [hand_on("G: low"), "C"],
                    "G:": [call("bash", command="sleep 300"), "G"],
                }
            )
            chat = node.chat(approve=True, project_id="secret")
            with console_of(node) as console:
                member, outsider = console.open("alice"), console.open("eve")
                node.send(chat)
                assert wait_for(lambda: len(chat.ui._running_sub_agents) == 4)
                console.follow()
                before = member.told(chat.id)[-1]
                late = console.open("eve")

                node.end(chat, "delete")
                node.quiet()
                # One that surely comes behind the close, whatever the order was above.
                node.events.put(
                    {
                        "type": "ws_sub_agents",
                        "ws_id": chat.id,
                        "running_sub_agents": before["running_sub_agents"],
                    }
                )
                console.follow()

        for page in (outsider, late):
            assert (page.rows(), page.events) == ([], [])
        assert [item["name"][:2] for item in before["running_sub_agents"]].count("G:") == 2
        assert member.told(chat.id)[-1] == {
            "type": "ws_closed",
            "ws_id": chat.id,
            "reason": "deleted",
        }

    def test_a_list_is_judged_by_the_project_and_owner_it_carries(self) -> None:
        """Whatever the filter of a page has recorded about the conversation."""
        collector = ClusterCollector(storage=MockStorage(), discovery_interval=999)
        row = {"id": "w1", "state": "running", "project_id": "p1", "user_id": "alice"}
        collector._nodes["node-a"] = NodeSnapshot(
            node_id="node-a", server_url="http://node-a.example", workstreams={"w1": row}
        )
        page: queue.Queue[dict[str, Any]] = queue.Queue()
        collector.register_listener(page)
        item = {"ws_id": "s1", "parent_ws_id": "w1", "name": "the task", "state": "running"}
        collector._apply_delta(
            "node-a", {"type": "ws_sub_agents", "ws_id": "w1", "running_sub_agents": [item]}
        )
        event = page.get_nowait()

        storage = _fake_storage(owner="carol", members=("bob",))
        for user_id, sees in (("alice", True), ("bob", True), ("carol", True), ("eve", False)):
            filt = _ClusterTenancyFilter(WorkstreamProjectVisibility(user_id, storage=storage))
            # Judging can ask the storage, which the event loop must not wait for.
            assert filt.event_touches_storage(event) is True
            assert filt.event_visible(event) is sees, user_id


class TestCreateValidatorProjectGate:
    """The interactive create validator's attach gate: explicit ids are
    strict, inherited ids need active read access, and tolerate a deleted
    project (real ephemeral DB)."""

    async def test_inherited_dangling_project_is_stripped(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.server import _interactive_create_validate_request

        register_workstream("coord-1", user_id="alice", kind="coordinator", project_id="p-gone")
        body: dict = {"kind": "interactive", "parent_ws_id": "coord-1"}
        err = await _interactive_create_validate_request(MagicMock(), body, "alice", [])
        assert err is None
        assert (body.get("project_id") or "") == ""

    async def test_explicit_unknown_project_still_400s(self, tmp_db: str) -> None:
        from turnstone.server import _interactive_create_validate_request

        body: dict = {"kind": "interactive", "project_id": "nope"}
        err = await _interactive_create_validate_request(MagicMock(), body, "alice", [])
        assert err is not None and err.status_code == 400

    @pytest.mark.parametrize("project_id", [None, "   ", 123])
    async def test_empty_or_non_string_project_remains_projectless(
        self,
        tmp_db: str,
        project_id: Any,
    ) -> None:
        from turnstone.server import _interactive_create_validate_request

        body: dict[str, Any] = {"kind": "interactive", "project_id": project_id}
        err = await _interactive_create_validate_request(MagicMock(), body, "alice", [])

        assert err is None
        assert body["project_id"] == ""

    async def test_inherited_private_revoked_membership_403s(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage
        from turnstone.server import _interactive_create_validate_request

        get_storage().create_project("p-priv", "P", "zed")
        register_workstream("coord-2", user_id="alice", kind="coordinator", project_id="p-priv")
        body: dict = {"kind": "interactive", "parent_ws_id": "coord-2"}
        err = await _interactive_create_validate_request(MagicMock(), body, "alice", [])
        assert err is not None and err.status_code == 403

    async def test_inherited_accessible_project_passes(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage
        from turnstone.server import _interactive_create_validate_request

        storage = get_storage()
        storage.create_user("alice", "alice", "Alice", "hash")
        storage.create_project("p-ok", "P", "zed")
        storage.add_project_member("p-ok", "alice")
        storage.create_role("project-reader", "project-reader", "Reader", "project.read", False)
        storage.assign_role("alice", "project-reader")
        register_workstream("coord-3", user_id="alice", kind="coordinator", project_id="p-ok")
        body: dict = {"kind": "interactive", "parent_ws_id": "coord-3"}
        err = await _interactive_create_validate_request(MagicMock(), body, "alice", [])
        assert err is None
        assert body["project_id"] == "p-ok"


class TestSavedListPagination:
    """Rows the caller cannot see never occupy a page or count toward the
    total, however many of them sort ahead of the visible ones."""

    async def test_pages_and_total_cover_only_visible_rows(self, tmp_db: str) -> None:
        from turnstone.core.memory import register_workstream
        from turnstone.core.storage import get_storage

        storage = get_storage()
        storage.create_project("p-priv", "Secret", "alice")
        rows = []
        # Newest first: 60 private rows bob cannot see, then 70 he can.
        for i in range(130):
            wid = f"ws-{i:03d}"
            register_workstream(wid, user_id="alice", project_id="p-priv" if i < 60 else None)
            rows.append({"ws_id": wid, "role": "user", "content": "hi"})
        storage.save_messages_bulk(rows)
        stamp_updated_newest_first(storage, [f"ws-{i:03d}" for i in range(130)])

        request = _request_for("bob", storage=storage)
        first = await _saved_body(request)
        assert first["total"] == 70
        assert [r["ws_id"] for r in first["workstreams"]] == [f"ws-{i:03d}" for i in range(60, 110)]

        request.query_params = {"offset": "50"}
        second = await _saved_body(request)
        assert second["total"] == 70
        assert [r["ws_id"] for r in second["workstreams"]] == [
            f"ws-{i:03d}" for i in range(110, 130)
        ]
