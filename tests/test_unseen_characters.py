"""A question about a call spells out the characters that its reader couldn't see.

Some characters turn the order in which a text is read, and some are drawn as nothing or as a gap.
The page, the terminal and the chats show each as its code point, by one list.  Ordinary writing in
any language looks as it is written: the joiners in Persian, Hindi and emoji stay as they are, and
so do the direction marks in a Hebrew or Arabic task or message.  Anywhere else, such as in a
command, an address or a file change, each of those marks shows: a single one changes the order in
which numbers and signs around it are drawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._js_harness_helpers import FAKE_DOM, PANE_DOM, node_skip, run_node_source
from turnstone.ui.colors import PROSE_PREVIEWS, visible

_CONVERSATION_JS = Path(__file__).resolve().parents[1] / "turnstone/shared_static/conversation.js"

# As people and models write them.  The characters that can't be seen are escapes here.
ORDINARY = [
    # Commands and addresses.
    "find . -name '*.py' -print0 | xargs -0 grep -n \"foo  bar\"\n\tmake test",
    "https://example.com/search?q=a+b&page=2#top",
    "https://he.example.org/wiki/ירושלים",
    "https://example.jp/検索?q=東京　駅",
    # Accents, written as one character and as two.
    "déjà vu à la crème\u00a0: 12\u202f000\u00a0€",
    "cafe\u0301 man\u0303ana Vie\u0323\u0302t",
    # Hebrew and Arabic.
    'git commit -m "שלום, עולם!"',
    "rm تقرير.txt # الملف القديم",
    # What joins letters or keeps them apart: Persian, Hindi, Kannada, Sinhala, Khmer, Korean.
    "می\u200cخواهم این خانه\u200cها را ببینم",
    "स्क्\u200dरीन और स्\u200dपष्\u200dट",
    "ಬುಕ್\u200cಮಾರ್ಕ್",
    "ශ්\u200dරී ලංකා",
    "ភាសា\u200bខ្មែរ\u200bពិរោះ",
    "더 알\u2060아\u2060보\u2060기",
    # A form of a Chinese character that a Japanese name asks for.
    "葛\U000e0100飾区の辻\U000e0100さん",
    # Emoji: families, skin and hair, flags, keycaps, text and picture styles.
    "👩\u200d👩\u200d👧\u200d👦 👩🏽\u200d💻 🧑🏻\u200d🤝\u200d🧑🏿 👨\u200d🦰",
    "🏳\ufe0f\u200d🌈 ❤\ufe0f\u200d🔥 🇫🇷 👁\ufe0f\u200d🗨\ufe0f",
    "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f 1:0",
    "1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3 ⚠\ufe0f ✈\ufe0e ™\ufe0f ©\ufe0f ℹ\ufe0f ‼\ufe0f 〰\ufe0f",
]


# Hebrew and Arabic as people and models write them, where a mark holds punctuation, a foreign word
# or a number in its place.
PROSE = [
    "שלום, עולם!\u200f",
    "אני לומד C++\u200e\nשפת C#\u200e, וגם (Java)\u200e כל יום",
    "\u200f\u200e--force   מוחק בלי לשאול",
    "الموعد ٢٥\u200f/١٢\u200f/٢٠٢٦ الساعة ٣",
    "درجة الحرارة \u061c-5\u061c اليوم",
]


def _tags(text: str) -> str:
    """*text* in tag characters, which nothing draws."""
    return "".join(chr(0xE0000 + ord(c)) for c in text)


# (as written, as shown)
UNSEEN = [
    # The reading order turned.
    ("echo one \u202eowt\u202c three", "echo one [U+202E]owt[U+202C] three"),
    ("echo \u2067one \u2066two\u2069\u2069", "echo [U+2067]one [U+2066]two[U+2069][U+2069]"),
    ("a\u202ab\u202bc\u202d \u2068", "a[U+202A]b[U+202B]c[U+202D] [U+2068]"),
    # Drawn as nothing, after an address or within a word.
    ("https://example.com/a.png" + _tags("ab"), "https://example.com/a.png[U+E0061][U+E0062]"),
    ("https://exam\u00adple.com/\u200b\u2060", "https://exam[U+00AD]ple.com/[U+200B][U+2060]"),
    ("git push\u200d origin ma\u200cin", "git push[U+200D] origin ma[U+200C]in"),
    ("rm a\u200f.txt \u200eb", "rm a[U+200F].txt [U+200E]b"),
    ("echo \u200f1 2 # א\u200f", "echo [U+200F]1 2 # א[U+200F]"),
    ("\ufeffls\ufe0f 1\ufe0f", "[U+FEFF]ls[U+FE0F] 1[U+FE0F]"),
    ("one\u2028two\u2029three", "one[U+2028]two[U+2029]three"),
    # Letters that are blank.
    ("a\u3164b\uffa0c\u115fd\u2800e", "a[U+3164]b[U+FFA0]c[U+115F]d[U+2800]e"),
    # An emoji keeps the one that belongs to it and no more, and a flag is a flag of a country.
    ("👍\ufe0f\ufe01\ufe02\U000e0101", "👍\ufe0f[U+FE01][U+FE02][U+E0101]"),
    ("🏴" + _tags("key") + "\U000e007f", "🏴[U+E006B][U+E0065][U+E0079][U+E007F]"),
    # The forms of a Chinese character belong to no other.
    ("👍\U000e0100 ب\U000e0101 →\U000e01ef", "👍[U+E0100] ب[U+E0101] →[U+E01EF]"),
    # A control character shows as its symbol, and one that has none as its code point.
    ("ls\x1b[2K\r\x9b1A\x7f\n\tend", "ls␛[2K␍[U+009B]1A␡\n\tend"),
]


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_writing_looks_as_it_is_written(text: str) -> None:
    assert visible(text) == text
    assert visible(text, prose=True) == text


@pytest.mark.parametrize("text", PROSE)
def test_prose_keeps_the_direction_marks_near_its_letters(text: str) -> None:
    assert visible(text, prose=True) == text


@pytest.mark.parametrize(("text", "shown"), UNSEEN)
def test_what_a_reader_could_not_see_shows_as_its_code_point(text: str, shown: str) -> None:
    assert visible(text) == shown


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        # A mark that no Hebrew or Arabic letter is near, and one that turns the order outright.
        ("one\u200f two\u200e \u202ethree", "one[U+200F] two[U+200E] [U+202E]three"),
        # Two marks in a place, before a word or after it, and no row of them.
        ("a\u200f\u200e\u200f\u200eא", "a[U+200F][U+200E]\u200f\u200eא"),
        ("א\u200f\u200e\u200f\u200e b", "א\u200f\u200e[U+200F][U+200E] b"),
    ],
)
def test_prose_keeps_no_other_direction_mark(text: str, shown: str) -> None:
    assert visible(text, prose=True) == shown


def _on_the_page(script: str, given: object) -> list[str]:
    """What *script* returns on the page, given ``conv`` (conversation.js) and *given*."""
    proc = run_node_source(
        FAKE_DOM
        + PANE_DOM
        + f"const conv = await import({json.dumps(_CONVERSATION_JS.as_uri())});\n"
        + f"const given = JSON.parse({json.dumps(json.dumps(given))});\n"
        + f"console.log(JSON.stringify(({script})(conv, given)));\n"
    )
    assert proc.returncode == 0, proc.stderr
    shown: list[str] = json.loads(proc.stdout)
    return shown


@node_skip
@pytest.mark.parametrize("prose", [False, True])
def test_the_page_shows_what_the_terminal_and_the_chats_show(prose: bool) -> None:
    # Every character of the first plane, and the others that some program draws as nothing, each
    # alone, in a word, after an emoji and beside a Hebrew letter.
    points = [*range(0xD800), *range(0xE000, 0x10000), *range(0x1BC90, 0x1BCB0)]
    points += [*range(0x1D150, 0x1D190), *range(0xDFFF0, 0xE1010)]
    texts = [
        *ORDINARY,
        *PROSE,
        *(text for text, _ in UNSEEN),
        *("\n".join(form.format(chr(p)) for p in points) for form in ("{}", "a{}b", "👍{}", "א{}")),
    ]
    page = _on_the_page(
        "(conv, given) => given[0].map((text) => conv.convShownText(text, given[1]).text)",
        [texts, prose],
    )
    for text, on_page in zip(texts, page, strict=True):
        elsewhere = visible(text, prose=prose)
        for page_line, line in zip(on_page.split("\n"), elsewhere.split("\n"), strict=True):
            assert page_line == line


@node_skip
def test_the_page_takes_the_same_previews_for_prose() -> None:
    """A preview that holds a task or a message, and no line of another kind."""
    tools = [*sorted(PROSE_PREVIEWS), "write_file", "edit_file", "spawn_batch", "bash", "mcp__a__b"]
    text = "שלום!\u200f"

    shown = _on_the_page(
        "(conv, given) => given[0].map((tool) => conv.buildConvApprovalPreview("
        "{func_name: tool, preview: given[1]}).querySelector('.approval-preview').textContent)",
        [tools, text],
    )

    assert shown == [visible(text, prose=tool in PROSE_PREVIEWS) for tool in tools]
    assert shown[-1] == "שלום![U+200F]"


@node_skip
def test_nothing_that_unicode_lets_a_program_leave_undrawn_is_missing_from_the_list() -> None:
    proc = run_node_source(
        "const out = [];\n"
        "for (let p = 0; p <= 0x10ffff; p++) {\n"
        "  if (/\\p{Default_Ignorable_Code_Point}/u.test(String.fromCodePoint(p))) out.push(p);\n"
        "}\n"
        "console.log(JSON.stringify(out));\n"
    )
    assert proc.returncode == 0, proc.stderr
    points = json.loads(proc.stdout)
    assert len(points) > 4000
    assert [hex(p) for p in points if visible(f"a{chr(p)}b") != f"a[U+{p:04X}]b"] == []
