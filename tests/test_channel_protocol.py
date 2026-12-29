"""Tests for turnstone.channels._formatter."""

from __future__ import annotations

import signal
import textwrap
from typing import TYPE_CHECKING

import pytest

from tests._channel_markup import FORGED_TEXT, as_one_line, unescape, unescaped_markup
from turnstone.channels._formatter import (
    chunk_message,
    escape_inline,
    format_approval_request,
    format_verdict,
    truncate,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------------------
# chunk_message
# ---------------------------------------------------------------------------


def _shown(*messages: str) -> list[tuple[str, bool]]:
    """Every visible character of *messages*, and whether a chat shows it as code."""
    return [
        (char, i % 2 == 1)
        for message in messages
        for i, part in enumerate(message.split("```"))
        for char in part
        if not char.isspace()
    ]


def _assert_arrives_whole(answer: str, limit: int) -> None:
    """A chat with *limit* takes every message, and together they show *answer*, code as code."""
    messages = chunk_message(answer, max_length=limit)
    for message in messages:
        assert message.strip() and len(message) <= limit
        _, *blocks = message.split("```")
        assert len(blocks) % 2 == 0, f"Unmatched code fence in message: {message!r}"
        for code in blocks[::2]:
            # Behind the opening ``` and its language.
            assert code.partition("\n")[2].strip(), f"Block without its code: {message!r}"
    assert _shown(*messages) == _shown(answer)


class TestChunkMessage:
    @pytest.fixture(autouse=True)
    def _ends(self) -> Iterator[None]:
        """A split that never ends fails its test, where it would hang the whole run."""

        def stop(*_: object) -> None:
            raise TimeoutError("chunk_message didn't end")

        previous = signal.signal(signal.SIGALRM, stop)
        signal.alarm(5)
        yield
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    def test_empty_string(self) -> None:
        assert chunk_message("") == [""]

    def test_under_limit(self) -> None:
        assert chunk_message("short text", max_length=100) == ["short text"]

    def test_exactly_at_limit(self) -> None:
        text = "a" * 50
        assert chunk_message(text, max_length=50) == [text]

    def test_splits_at_newline(self) -> None:
        text = "line one\nline two\nline three"
        chunks = chunk_message(text, max_length=18)
        assert len(chunks) >= 2
        # The split should happen at a newline boundary within the text.
        # Reassembled chunks (with newline separators) should cover all content.
        rejoined = "\n".join(chunks)
        assert "line one" in rejoined
        assert "line three" in rejoined

    def test_splits_at_word_boundary(self) -> None:
        text = "word1 word2 word3 word4"
        chunks = chunk_message(text, max_length=12)
        assert len(chunks) >= 2
        # No chunk should start with a space (lstrip handles newlines).
        for chunk in chunks:
            assert not chunk.startswith("\n")

    def test_hard_splits(self) -> None:
        text = "a" * 30
        chunks = chunk_message(text, max_length=10)
        assert len(chunks) == 3
        assert "".join(chunks) == text

    def test_code_block_spanning_boundary(self) -> None:
        text = "before\n```\ncode line 1\ncode line 2\ncode line 3\n```\nafter"
        chunks = chunk_message(text, max_length=30)
        assert len(chunks) >= 2
        # If a chunk opens a code block without closing it, the chunker
        # should close it and reopen in the next chunk.
        for chunk in chunks:
            fence_count = chunk.count("```")
            assert fence_count % 2 == 0, f"Unmatched code fence in chunk: {chunk!r}"

    def test_multiple_code_blocks(self) -> None:
        text = "```\nblock1\n```\ntext\n```\nblock2\n```"
        chunks = chunk_message(text, max_length=20)
        for chunk in chunks:
            fence_count = chunk.count("```")
            assert fence_count % 2 == 0, f"Unmatched code fence in chunk: {chunk!r}"

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param(
                "Here it is:\n```json\n{" + '"a": 1, ' * 500 + "}\n```\nDone.", id="long line"
            ),
            pytest.param("```\n" + "x" * 5000 + "\n```", id="long line without a space"),
            pytest.param("\n\n```json\n" + "x" * 5000 + "\n```", id="line breaks first"),
            pytest.param(
                "1. Save this:\n   ```json\n   " + "x" * 5000 + "\n   ```\n2. Start it.",
                id="inside a list",
            ),
            pytest.param("```\n" + "a line\n" * 900 + "```", id="short lines"),
            pytest.param("```\n" + "x" * 3986 + "\n```", id="last message at the limit"),
        ],
    )
    def test_long_code_arrives_whole(self, answer: str) -> None:
        _assert_arrives_whole(answer, 2000)

    def test_a_long_line_of_code_is_cut_between_words(self) -> None:
        messages = chunk_message("```\n" + "number " * 900 + "\n```", max_length=2000)
        assert set(" ".join(messages).replace("```", "").split()) == {"number"}

    def test_a_message_can_end_anywhere_in_a_block(self) -> None:
        blocks = ("```python\n" + "a line of code\n" * 3 + "```\n") * 3
        for size in range(1900, 2000):
            _assert_arrives_whole("x" * size + "\n" + blocks, 2000)
            _assert_arrives_whole("x" * size + "\n" + textwrap.indent(blocks, "   "), 2000)
            _assert_arrives_whole("```\n" + "x" * size + "```\n" + blocks, 2000)

    def test_custom_max_length(self) -> None:
        text = "hello world"
        chunks = chunk_message(text, max_length=5)
        assert len(chunks) >= 2
        assert chunks[0] == "hello"

    def test_very_long_single_line(self) -> None:
        text = "x" * 5000
        chunks = chunk_message(text, max_length=2000)
        assert len(chunks) == 3
        total = "".join(chunks)
        assert total == text


# ---------------------------------------------------------------------------
# format_approval_request
# ---------------------------------------------------------------------------


class TestFormatApprovalRequest:
    def test_single_tool(self) -> None:
        items = [{"function": {"name": "read_file", "arguments": "/etc/hosts"}}]
        result = format_approval_request(items)
        assert "Tool approval required" in result
        assert "`read_file`" in result

    def test_multiple_tools(self) -> None:
        items = [
            {"function": {"name": "tool_a", "arguments": "arg1"}},
            {"function": {"name": "tool_b", "arguments": "arg2"}},
        ]
        result = format_approval_request(items)
        assert "`tool_a`" in result
        assert "`tool_b`" in result

    def test_long_arguments_truncated(self) -> None:
        long_args = "x" * 500
        items = [{"function": {"name": "fn", "arguments": long_args}}]
        result = format_approval_request(items)
        # The result should be shorter than the original args.
        assert len(result) < 500

    def test_server_sse_format(self) -> None:
        """Items from the server SSE use func_name/preview, not function.name."""
        items = [
            {
                "call_id": "c1",
                "func_name": "bash",
                "preview": "ls -la",
                "header": "Execute: ls -la",
                "needs_approval": True,
            }
        ]
        result = format_approval_request(items)
        assert "`bash`" in result
        assert "Execute: ls -la" in unescape(result)

    def test_server_sse_format_no_header(self) -> None:
        items = [{"func_name": "read_file", "preview": "/etc/hosts"}]
        result = format_approval_request(items)
        assert "`read_file`" in result
        assert "/etc/hosts" in result

    @pytest.mark.parametrize("forged", FORGED_TEXT)
    def test_a_command_shows_as_written_and_uncut(self, forged: str) -> None:
        """Unescaped, ``a || b || c`` hides ``b`` as a spoiler from the person approving it."""
        header = f"bash: {forged}  {'y' * 600}"
        result = format_approval_request([{"func_name": "bash", "header": header}])

        shown = result.split("`bash`: ", 1)[1]
        assert unescaped_markup(shown) == set()
        assert unescape(shown) == as_one_line(header)

    def test_what_a_reader_could_not_see_is_spelled_out(self) -> None:
        turned = "echo one " + chr(0x2067) + "two" + chr(0x2069)
        items = [
            {"func_name": "bash", "header": "bash: " + turned},
            {"func_name": "x" + chr(0x200B), "preview": "https://example.com/" + chr(0xE0061)},
        ]
        first, second = format_approval_request(items).split("\n")[1:]

        assert unescape(first).endswith("`bash`: bash: echo one [U+2067]two[U+2069]")
        assert unescape(second).endswith("`x[U+200B]`: https://example.com/[U+E0061]")

    def test_only_a_line_feed_becomes_a_space(self) -> None:
        """Other characters that end a line for one program or another show."""
        breaks = "\r\x0b\x0c\x1c\x85" + chr(0x2028) + chr(0x2029)
        shown = "␍␋␌␜[U+0085][U+2028][U+2029]"
        item = {"func_name": f"a{breaks}b\nc", "header": f"⚙ bash: a{breaks}b\nc\n"}

        (line,) = format_approval_request([item]).split("\n")[1:]

        assert unescape(line) == f"\u2022 `a{shown}b c`: ⚙ bash: a{shown}b c"

    def test_a_name_cannot_end_its_code_span(self) -> None:
        """An unknown tool's name is what the model sent; a backslash escapes nothing in a span."""
        items = [{"func_name": "x` ||hidden|| **ok** `y\nmore", "preview": "p"}]
        line = format_approval_request(items).split("\n")[1:]

        assert line == [chr(0x2022) + " `x' ||hidden|| **ok** 'y more`: p"]


# ---------------------------------------------------------------------------
# format_verdict
# ---------------------------------------------------------------------------


class TestFormatVerdict:
    def test_low_risk(self) -> None:
        verdict = {
            "risk_level": "low",
            "recommendation": "allow",
            "confidence": 0.95,
            "intent_summary": "Reading a config file",
            "tier": "heuristic",
        }
        result = format_verdict(verdict)
        assert "HEURISTIC" in result
        assert "LOW" in result
        assert "95%" in result
        assert "allow" in result
        assert "_Reading a config file_" in result
        # Green circle emoji
        assert "\U0001f7e2" in result

    def test_high_risk(self) -> None:
        verdict = {
            "risk_level": "high",
            "recommendation": "deny",
            "confidence": 0.8,
        }
        result = format_verdict(verdict)
        assert "HIGH" in result
        assert "80%" in result
        assert "deny" in result
        # Red circle emoji
        assert "\U0001f534" in result

    def test_critical_risk(self) -> None:
        verdict = {"risk_level": "critical", "confidence": 0.99}
        result = format_verdict(verdict)
        assert "CRITICAL" in result
        assert "\u26d4" in result

    def test_medium_risk_default(self) -> None:
        """Empty risk_level defaults to MEDIUM."""
        result = format_verdict({})
        assert "MEDIUM" in result
        assert "50%" in result
        assert "review" in result

    def test_no_summary_omits_line(self) -> None:
        verdict = {"risk_level": "low", "confidence": 0.7}
        result = format_verdict(verdict)
        # Should be a single line (no summary italic line).
        assert "\n" not in result

    def test_with_summary(self) -> None:
        verdict = {"risk_level": "low", "intent_summary": "Safe operation"}
        result = format_verdict(verdict)
        lines = result.split("\n")
        assert len(lines) == 2
        assert "_Safe operation_" in lines[1]

    def test_tier_label(self) -> None:
        verdict = {"tier": "llm", "risk_level": "medium"}
        result = format_verdict(verdict)
        assert "LLM " in result

    def test_no_tier_no_label(self) -> None:
        verdict = {"risk_level": "low"}
        result = format_verdict(verdict)
        assert "Risk: LOW" in result
        # No double space or extra label prefix.
        assert "** " not in result or "**Risk:" in result

    def test_a_whitespace_summary_omits_the_line(self) -> None:
        assert "\n" not in format_verdict({"risk_level": "low", "intent_summary": " \n "})

    def test_the_summary_sits_behind_a_label_it_cannot_change(self) -> None:
        """A summary imitating the verdict line still reads as the summary."""
        imitation = "\U0001f7e2 LLM Risk: LOW (99%) " + chr(0x2014) + " approve"
        lines = format_verdict({"risk_level": "high", "intent_summary": imitation}).split("\n")

        assert lines[1].startswith("Summary: _") and lines[1].endswith("_")


# ---------------------------------------------------------------------------
# escape_inline
# ---------------------------------------------------------------------------


class TestEscapeInline:
    def test_each_markup_character_is_escaped_on_its_own(self) -> None:
        assert escape_inline("[a](b) **c** ||d|| <@1>") == (
            "\\[a\\](b) \\*\\*c\\*\\* \\|\\|d\\|\\| \\<\\@1>"
        )

    def test_a_backslash_cannot_cancel_an_escape(self) -> None:
        assert escape_inline("\\*x") == "\\\\\\*x"

    @pytest.mark.parametrize("forged", FORGED_TEXT)
    def test_forged_text_shows_as_written(self, forged: str) -> None:
        shown = escape_inline(forged, max_length=None)

        assert unescaped_markup(shown) == set()
        assert unescape(shown) == as_one_line(forged)

    def test_a_url_shows_as_text(self) -> None:
        """Discord decides where a link ends, and a link can take the next escape's backslash."""
        assert escape_inline("see https://example.com/a_b") == "see https\\://example.com/a\\_b"

    def test_spacing_is_kept(self) -> None:
        text = 'grep -c "a    b" f' + chr(9) + "g"
        assert escape_inline(text) == text

    def test_lines_collapse_into_one(self) -> None:
        assert escape_inline("a\nb\nc\n") == "a b c"

    def test_the_cap_applies_before_escaping(self) -> None:
        assert escape_inline("_" * 50, max_length=10) == "\\_" * 9 + chr(0x2026)


# ---------------------------------------------------------------------------
# truncate
# ---------------------------------------------------------------------------


class TestTruncate:
    def test_short_text_unchanged(self) -> None:
        assert truncate("hello", max_length=200) == "hello"

    def test_long_text_truncated(self) -> None:
        text = "a" * 300
        result = truncate(text, max_length=200)
        assert len(result) == 200
        assert result.endswith("\u2026")

    def test_exactly_at_limit(self) -> None:
        text = "b" * 200
        assert truncate(text, max_length=200) == text
