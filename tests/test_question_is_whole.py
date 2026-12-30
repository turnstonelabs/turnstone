"""A question shows commands, values and tasks whole, and a header says how much it leaves out.

A person answers for all of a call.  Every line of a watch's command, every value that a server is
sent, the whole of a search and of a task stand in the card's text, which the terminal and the
coordinator's list of its workstreams show and nothing else.  A line break within a value starts
no line of the card's own: what belongs to a value stands further in.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from tests._session_helpers import make_registered_session, prepare_call, tool_offer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from turnstone.core.session import ChatSession

    Ask = Callable[..., dict[str, Any]]

LONG = "0123456789" * 40


@pytest.fixture
def session(tmp_db: str) -> Iterator[ChatSession]:
    session = make_registered_session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def ask(session: ChatSession) -> Iterator[Ask]:
    """Prepares a call to a tool with these arguments, as dispatch does for a model's reply."""

    def _ask(tool: str, **args: Any) -> dict[str, Any]:
        call = {"id": "c1", "function": {"name": tool, "arguments": json.dumps(args)}}
        item = prepare_call(session, call, offer=tool_offer(tool))
        assert item["needs_approval"], item
        return item

    def _is_a_servers(name: str) -> bool:
        return name.startswith("mcp__")

    with (
        patch.object(session, "_mcp_client", MagicMock()),
        patch.object(session, "_is_mcp_tool_for_principal", _is_a_servers),
        patch.object(session, "_resolve_search_client", return_value=object()),
    ):
        yield _ask


def test_a_watch_shows_every_line_of_its_command(ask: Ask) -> None:
    item = ask("watch", action="create", command="cd repo\ngit fetch\ngit status -sb", name="w")

    assert item["preview"].split("\n") == [
        "    cd repo",
        "    git fetch",
        "    git status -sb",
        "    (on change)",
    ]


def test_a_watch_of_one_line_looks_as_before(ask: Ask) -> None:
    item = ask("watch", action="create", command="gh pr view 1", name="w", stop_on="changed")

    assert item["header"].startswith('⏱ watch: "w" every ')
    assert item["preview"] == "    gh pr view 1, stop_on=changed"


def test_a_servers_tool_shows_every_value_whole(ask: Ask) -> None:
    item = ask("mcp__db__query", sql=LONG, limit=5)

    assert item["preview"].split("\n") == [f"    sql: {LONG}", "    limit: 5"]


def test_searches_fetches_and_tasks_show_their_text_whole(ask: Ask) -> None:
    url = f"https://example.com/{LONG}"

    assert ask("web_search", query=LONG)["preview"] == f"    {LONG}"
    assert ask("web_fetch", url=url, question=LONG)["preview"] == f"    {url}\n    Q: {LONG}"
    assert ask("task_agent", prompt=LONG)["preview"] == f"    {LONG}"


def test_a_header_that_leaves_something_out_says_how_much(ask: Ask) -> None:
    """The coordinator's own page shows a call's header alone, over the full call."""
    url = "https://example.com/" + "a" * 100
    cut = f"{url[:80]}…[40 of 120 chars omitted]"

    assert ask("web_fetch", url=url, question="q")["header"] == f"⚙ web_fetch: {cut}"
    assert ask("open_preview", target=url)["header"] == f"⚙ open_preview: {cut}"
    assert (
        ask("web_search", query="b" * 120)["header"]
        == f"⚙ web_search: {'b' * 80}…[40 of 120 chars omitted]"
    )


def test_a_line_break_in_a_value_starts_no_line_of_the_card(ask: Ask) -> None:
    forged = "a\n    limit: 5"

    assert ask("mcp__db__query", sql=forged)["preview"] == "    sql: a\n            limit: 5"
    assert ask("read_resource", uri=forged)["preview"] == "    uri: a\n            limit: 5"
    fetch = ask("web_fetch", url="https://example.com/", question=forged)
    assert fetch["preview"] == "    https://example.com/\n    Q: a\n            limit: 5"
    watch = ask("watch", action="create", command="true", stop_on="(changed\n    or True)")
    assert watch["preview"] == "    true, stop_on=(changed\n            or True)"
    skill = ask("skills", action="load", name="deploy", arguments=forged)
    assert skill["preview"] == "    arguments: a\n            limit: 5"
    # A server chooses the name of its prompt.
    assert ask("use_prompt", name=forged)["preview"] == "    name: a\n            limit: 5"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search", {"query": "a\n    limit: 5"}),
        ("search", {"query": "x", "path": "a\n    limit: 5"}),
        ("tool_search", {"query": "a\n    limit: 5"}),
        ("notify", {"username": "u", "message": "a\n    limit: 5"}),
        ("web_fetch", {"url": "a\n    limit: 5", "question": "q"}),
        ("web_fetch", {"url": "http://a\n    limit: 5", "question": "q"}),
        ("open_preview", {"target": "http://a\n    limit: 5"}),
        ("bash", "{a\n    limit: 5"),
    ],
)
def test_nor_does_one_in_a_call_beside_it(
    session: ChatSession, tool: str, args: dict[str, str] | str
) -> None:
    """The terminal lists every call of a reply on one card, also those that run without a
    question or were refused."""
    arguments = args if isinstance(args, str) else json.dumps(args)
    call = {"id": "c1", "function": {"name": tool, "arguments": arguments}}
    with patch.object(session, "_tool_search", MagicMock()):
        item = prepare_call(session, call, offer=tool_offer(tool))

    assert not item["needs_approval"]
    _first, second = item["preview"].split("\n")
    assert second.startswith("        ") and second.lstrip().startswith("limit: 5")


def test_a_header_is_one_line(ask: Ask, tmp_path: Path) -> None:
    header = ask("write_file", path=f"{tmp_path}/a\n⚙ bash: ls", content="x")["header"]

    assert header.startswith("⚙ write_file")
    assert f"{tmp_path}/a␊⚙ bash: ls" in header
    assert "\n" not in header


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\x0b", "\x0c", "\x1c", "\x85", "\r"])
def test_an_edit_breaks_a_line_only_at_a_line_feed(
    session: ChatSession, ask: Ask, tmp_path: Path, mark: str
) -> None:
    """The other characters that Python's ``splitlines`` breaks at stay in their line, and the
    clients spell them out there: what follows one can still belong to a comment."""
    file = tmp_path / "f.py"
    file.write_text(f"a{mark}b\nc\n", newline="")
    session._read_files.add(str(file.resolve()))
    # Reading the file as text makes a line feed of a carriage return.
    old = "a\nb\n" if mark == "\r" else f"a{mark}b\n"

    item = ask("edit_file", path=str(file), old_string=old, new_string=f"d  # e{mark}f\n\ng\n")

    removed = [f"    - {line}" for line in old.removesuffix("\n").split("\n")]
    added = [f"    + d  # e{mark}f", "    + ", "    + g"]
    assert item["preview"].split("\n") == removed + added


@pytest.mark.parametrize(
    ("old", "new", "said", "after"),
    [
        ("# note\n", "# note", "removes", "# noteverify()\n"),
        ("# note", "# note\n", "adds", "# note\n\nverify()\n"),
    ],
)
def test_an_edit_says_when_it_changes_the_last_line_break(
    session: ChatSession, ask: Ask, tmp_path: Path, old: str, new: str, said: str, after: str
) -> None:
    """The removed and the added line look alike, but the next line can become part of a comment."""
    file = tmp_path / "f.py"
    file.write_text("# note\nverify()\n")
    session._read_files.add(str(file.resolve()))

    item = ask("edit_file", path=str(file), old_string=old, new_string=new)
    assert item["preview"].split("\n") == [
        "    - # note",
        "    + # note",
        f"    ({said} a line break at the end)",
    ]
    item["execute"](item)
    assert file.read_text() == after


def _file_with_three_places(session: ChatSession, tmp_path: Path) -> Path:
    file = tmp_path / "f.txt"
    file.write_text("\n".join("same" if n in (2, 10, 20) else f"line {n}" for n in range(1, 25)))
    session._read_files.add(str(file.resolve()))
    return file


def test_an_edit_says_which_place_it_changes(
    session: ChatSession, ask: Ask, tmp_path: Path
) -> None:
    file = _file_with_three_places(session, tmp_path)

    item = ask("edit_file", path=str(file), old_string="same", new_string="new", near_line=13)
    assert item["preview"].split("\n") == [
        "    (at line 10, the nearest to line 13)",
        "    - same",
        "    + new",
    ]
    item["execute"](item)
    assert file.read_text().split("\n")[9] == "new"


def test_each_edit_of_several_says_its_place_when_there_is_a_choice(
    session: ChatSession, ask: Ask, tmp_path: Path
) -> None:
    file = _file_with_three_places(session, tmp_path)
    edits = [
        {"old_string": "same", "new_string": "a", "near_line": 1},
        {"old_string": "line 5", "new_string": "b", "near_line": 9},
        {"old_string": "same", "new_string": "c", "near_line": 24},
    ]

    assert ask("edit_file", path=str(file), edits=edits)["preview"].split("\n") == [
        "    --- edit 1/3 ---",
        "    (at line 2, the nearest to line 1)",
        "    - same",
        "    + a",
        "    --- edit 2/3 ---",
        "    - line 5",
        "    + b",
        "    --- edit 3/3 ---",
        "    (at line 20, the nearest to line 24)",
        "    - same",
        "    + c",
    ]


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
def test_the_target_of_a_link_starts_no_line_of_the_card(
    session: ChatSession, ask: Ask, tmp_path: Path, tool: str
) -> None:
    target = tmp_path / "a\n    + b"
    target.write_text("old")
    link = tmp_path / "link"
    link.symlink_to(target)
    session._read_files.add(str(target.resolve()))
    given = {"content": "x"} if tool == "write_file" else {"old_string": "old", "new_string": "x"}

    lines = ask(tool, path=str(link), **given)["preview"].split("\n")

    assert lines[0].startswith("    Warning: symlink — actual target: ")
    assert lines[1] == "            + b"
