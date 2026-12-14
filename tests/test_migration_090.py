"""The built-in researcher and executive personas gain tools, unless their sets were edited."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from tests._tool_sets import EXECUTIVE_TOOLS, RESEARCHER_TOOLS

# name -> (the set migration 063 seeded, the set migration 090 gives it)
TOOL_SETS: dict[str, tuple[list[str], list[str]]] = {
    "researcher": (
        ["read_file", "search", "web_fetch", "web_search", "recall", "memory", "tool_search"],
        [
            "read_file",
            "search",
            "bash",
            "bash_output",
            "kill_shell",
            "web_fetch",
            "web_search",
            "recall",
            "memory",
            "tool_search",
        ],
    ),
    "executive": (
        [
            "spawn_workstream",
            "spawn_batch",
            "send_to_workstream",
            "wait_for_workstream",
            "inspect_workstream",
            "list_workstreams",
            "list_nodes",
            "close_workstream",
            "cancel_workstream",
            "memory",
        ],
        [
            "spawn_workstream",
            "spawn_batch",
            "send_to_workstream",
            "wait_for_workstream",
            "inspect_workstream",
            "list_workstreams",
            "list_nodes",
            "close_workstream",
            "close_all_children",
            "cancel_workstream",
            "delete_workstream",
            "tasks",
            "skills",
            "notify",
            "recall",
            "memory",
        ],
    ),
}
PERSONAS = sorted(TOOL_SETS)


def _other(persona: str) -> str:
    (other,) = set(TOOL_SETS) - {persona}
    return other


def _config(db_path: Path) -> Config:
    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[1] / "turnstone/core/storage/migrations"),
    )
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return cfg


def _tool_sets(engine: sa.Engine) -> dict[str, str | None]:
    """Each persona's stored tool set, as the text the row holds."""
    with engine.connect() as conn:
        return dict(conn.execute(sa.text("SELECT name, tool_allowlist FROM personas")).all())


LONG_AGO = "2000-01-01T00:00:00"


def _age(engine: sa.Engine) -> None:
    """Date every persona row long ago, so a row the migration writes shows."""
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE personas SET updated = :then"), {"then": LONG_AGO})


def _written(engine: sa.Engine) -> set[str]:
    """The personas whose rows have been written since ``_age``."""
    with engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT name, updated FROM personas")).all()
    return {name for name, updated in rows if updated != LONG_AGO}


def _store(engine: sa.Engine, persona: str, tools: str | None) -> None:
    with engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE personas SET tool_allowlist = :tools WHERE persona_id = :pid"),
            {"tools": tools, "pid": f"builtin-{persona}"},
        )


def test_both_personas_gain_their_tools_and_round_trip(tmp_path):
    path = tmp_path / "seeded.db"
    cfg = _config(path)
    command.upgrade(cfg, "089")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        before = _tool_sets(engine)
        for persona, (seeded, _widened) in TOOL_SETS.items():
            assert json.loads(before[persona]) == seeded
        _age(engine)

        command.upgrade(cfg, "090")
        after = _tool_sets(engine)

        for persona, (_seeded, widened) in TOOL_SETS.items():
            assert json.loads(after[persona]) == widened
        # A row it changes is dated as changed; no other row is touched.
        assert _written(engine) == set(TOOL_SETS)
        # No other persona's set moves.
        assert {name: tools for name, tools in after.items() if name not in TOOL_SETS} == {
            name: tools for name, tools in before.items() if name not in TOOL_SETS
        }
        command.downgrade(cfg, "089")
        assert _tool_sets(engine) == before
        command.upgrade(cfg, "090")
        assert _tool_sets(engine) == after
    finally:
        engine.dispose()


def test_the_sets_other_tests_read_are_the_ones_a_database_at_head_holds(tmp_path):
    """``tests/_tool_sets.py`` is the copy the prompt and persona tests read. A later migration
    that changes a seeded set fails here until that copy follows."""
    path = tmp_path / "head.db"
    command.upgrade(_config(path), "head")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        stored = _tool_sets(engine)
    finally:
        engine.dispose()

    assert set(json.loads(stored["researcher"])) == RESEARCHER_TOOLS
    assert set(json.loads(stored["executive"])) == EXECUTIVE_TOOLS


def test_the_new_tools_are_the_ones_named():
    """What each persona gains, spelled out, so a change to either list is a change here."""
    gained = {
        persona: sorted(set(widened) - set(seeded))
        for persona, (seeded, widened) in TOOL_SETS.items()
    }
    lost = {
        persona: sorted(set(seeded) - set(widened))
        for persona, (seeded, widened) in TOOL_SETS.items()
    }

    assert gained == {
        "researcher": ["bash", "bash_output", "kill_shell"],
        "executive": [
            "close_all_children",
            "delete_workstream",
            "notify",
            "recall",
            "skills",
            "tasks",
        ],
    }
    assert lost == {"researcher": [], "executive": []}


@pytest.mark.parametrize("persona", PERSONAS)
@pytest.mark.parametrize("rewrite", ["another-order", "another-spacing", "a-name-twice"])
def test_the_seeded_set_is_recognised_however_it_is_written(tmp_path, persona, rewrite):
    """The same tools saved back in another order or spacing, or with a name repeated, are
    still the seeded set."""
    seeded, widened = TOOL_SETS[persona]
    stored = {
        "another-order": json.dumps(list(reversed(seeded))),
        "another-spacing": json.dumps(seeded, separators=(",", ":")),
        "a-name-twice": json.dumps([*seeded, seeded[0]]),
    }[rewrite]
    path = tmp_path / "rewritten.db"
    cfg = _config(path)
    command.upgrade(cfg, "089")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        _store(engine, persona, stored)
        command.upgrade(cfg, "090")
        assert json.loads(_tool_sets(engine)[persona]) == widened
    finally:
        engine.dispose()


def _edited(seeded: list[str]) -> dict[str, str | None]:
    """Stored values that are not the seeded set, by what was done to it."""
    return {
        "unrestricted": None,
        "no-tools": "[]",
        "one-removed": json.dumps(seeded[:-1]),
        "one-added": json.dumps([*seeded, "watch"]),
        "one-swapped-for-a-repeat": json.dumps([*seeded[:-1], seeded[0]]),
        "an-object-of-the-names": json.dumps(dict.fromkeys(seeded, True)),
        "a-number": "7",
        "json-null": "null",
        "not-a-name": json.dumps([*seeded[:-1], 7]),
        "a-nested-list": json.dumps([*seeded, ["bash"]]),
        "not-json": "not json",
    }


@pytest.mark.parametrize("persona", PERSONAS)
@pytest.mark.parametrize("edit", sorted(_edited([""])))
def test_an_edited_set_is_left_alone_in_both_directions(tmp_path, persona, edit):
    """A set an operator changed is theirs: it gains nothing on the way up, and nothing is
    taken from it on the way down. The other persona's set still moves."""
    stored = _edited(TOOL_SETS[persona][0])[edit]
    other = _other(persona)
    path = tmp_path / "edited.db"
    cfg = _config(path)
    command.upgrade(cfg, "089")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        _store(engine, persona, stored)
        _age(engine)

        command.upgrade(cfg, "090")
        up = _tool_sets(engine)
        assert up[persona] == stored
        assert json.loads(up[other]) == TOOL_SETS[other][1]
        assert _written(engine) == {other}

        command.downgrade(cfg, "089")
        down = _tool_sets(engine)
        assert down[persona] == stored
        assert json.loads(down[other]) == TOOL_SETS[other][0]
    finally:
        engine.dispose()


COME_WITH_BASH = {"bash_output", "kill_shell"}


@pytest.mark.parametrize("left_out", [COME_WITH_BASH, {"kill_shell"}], ids=["both", "one"])
def test_a_set_saved_without_the_tools_that_come_with_bash_is_still_the_upgrades(
    tmp_path, left_out
):
    """The application reads a set without ``bash_output`` and ``kill_shell``, which come with
    ``bash``, so a persona saved from the editor after the upgrade no longer names them. It is
    still the set the upgrade wrote, and the downgrade takes its tools back."""
    persona = "researcher"
    seeded, widened = TOOL_SETS[persona]
    assert set(widened) >= COME_WITH_BASH
    path = tmp_path / "saved-from-the-editor.db"
    cfg = _config(path)
    command.upgrade(cfg, "090")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        _store(engine, persona, json.dumps([name for name in widened if name not in left_out]))
        command.downgrade(cfg, "089")
        assert json.loads(_tool_sets(engine)[persona]) == seeded
    finally:
        engine.dispose()


@pytest.mark.parametrize("named", [["kill_shell"], ["bash_output", "kill_shell"]])
def test_a_seeded_set_that_names_one_of_them_was_changed_and_is_left_alone(tmp_path, named):
    """Only the downgrade overlooks those names. Before the upgrade nothing writes them, so a
    seeded set that names one was edited, and the upgrade leaves an edited set as it is."""
    persona = "researcher"
    seeded, _widened = TOOL_SETS[persona]
    path = tmp_path / "named-before.db"
    cfg = _config(path)
    command.upgrade(cfg, "089")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        edited = json.dumps([*seeded, *named])
        _store(engine, persona, edited)
        command.upgrade(cfg, "090")
        assert _tool_sets(engine)[persona] == edited
    finally:
        engine.dispose()


@pytest.mark.parametrize("persona", PERSONAS)
def test_a_set_changed_after_the_upgrade_keeps_its_tools_on_the_way_down(tmp_path, persona):
    """The downgrade takes tools back only from the set the upgrade wrote."""
    path = tmp_path / "later-edit.db"
    cfg = _config(path)
    command.upgrade(cfg, "090")
    engine = sa.create_engine(f"sqlite:///{path}")
    try:
        edited = json.dumps([*TOOL_SETS[persona][1], "watch"])
        _store(engine, persona, edited)
        command.downgrade(cfg, "089")
        assert _tool_sets(engine)[persona] == edited
    finally:
        engine.dispose()
