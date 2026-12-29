"""ANSI color constants and helper functions.

Respects the NO_COLOR convention (https://no-color.org/) and suppresses
color when stdout is not a terminal (piped output).  ``show_controls`` makes
the control characters in text the client didn't write visible, whether or not
color is on, and ``visible`` everything else that a reader couldn't see.
"""

import os
import re
import sys

_use_color = "NO_COLOR" not in os.environ and sys.stdout.isatty()

RESET = "\033[0m" if _use_color else ""
BOLD = "\033[1m" if _use_color else ""
DIM = "\033[2m" if _use_color else ""
ITALIC = "\033[3m" if _use_color else ""
RED = "\033[31m" if _use_color else ""
GREEN = "\033[32m" if _use_color else ""
YELLOW = "\033[33m" if _use_color else ""
BLUE = "\033[34m" if _use_color else ""
MAGENTA = "\033[35m" if _use_color else ""
CYAN = "\033[36m" if _use_color else ""
GRAY = "\033[90m" if _use_color else ""


def red(s: str) -> str:
    return f"{RED}{s}{RESET}"


def yellow(s: str) -> str:
    return f"{YELLOW}{s}{RESET}"


def dim(s: str) -> str:
    return f"{DIM}{s}{RESET}"


def bold(s: str) -> str:
    return f"{BOLD}{s}{RESET}"


def cyan(s: str) -> str:
    return f"{CYAN}{s}{RESET}"


def green(s: str) -> str:
    return f"{GREEN}{s}{RESET}"


# What a terminal acts on: C0 controls except tab and line feed, DEL, and the
# C1 controls U+0080-U+009F, which some terminals act on in UTF-8 too (U+009B
# starts a control sequence there, as ESC "[" does).  Lone surrogates as well,
# which a JSON escape can carry: under a C, POSIX or C.UTF-8 locale, or in
# Python's UTF-8 mode, stdout writes U+DC80-U+DCFF as raw bytes, so U+DCC2
# U+DC9B arrives as U+009B, and anywhere else, or for any other surrogate, the
# write fails.
_CONTROLS = re.compile("[" + r"\x00-\x08\x0b-\x1f\x7f-\x9f" + chr(0xD800) + "-" + chr(0xDFFF) + "]")


def _control_picture(match: re.Match[str]) -> str:
    code = ord(match.group())
    if code < 0x20:
        return chr(0x2400 + code)
    if code == 0x7F:
        return chr(0x2421)
    if code >= 0xD800:
        # Half of a character, never a whole one: the replacement character.
        return chr(0xFFFD)
    # A C1 control has no picture: the escape's, then the character that follows
    # an escape in its 7-bit form.
    return chr(0x241B) + chr(code - 0x40)


def show_controls(text: object) -> str:
    """*text*, as an f-string would print it, with its control characters shown as symbols.

    For model-written and outside text the terminal client prints.  A carriage
    return, a backspace or an escape sequence in it could rewrite what the
    operator reads, such as an approval card's command, or leave the terminal in
    a mode that hides what is printed next.  Each C0 control shows as its
    Control Pictures symbol (an escape as U+241B), as on the web tool cards, and
    DEL as U+2421; line feed and tab stay.  A C1 control shows as the escape's
    symbol and its 7-bit form, so U+009B shows as U+241B "[", and a lone
    surrogate as U+FFFD.  Apply it to the value before the client adds its own
    color, so only the client's codes act.
    """
    return _CONTROLS.sub(_control_picture, str(text))


# What a reader can't see: the characters that turn the reading order, and those that are drawn as
# nothing or as a gap.  These are Unicode's Default_Ignorable_Code_Point, and what browsers draw no
# better: the C1 controls, the line and paragraph separators, the empty braille cell, the annotation
# marks and the object replacement character.  The page has the same list and exceptions, in
# conversation.js.
_UNSEEN = (
    "\u0080-\u009f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u2028-\u202e"
    "\u2060-\u206f\u2800\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffc\U0001bca0-\U0001bca3"
    "\U0001d173-\U0001d17a\U000e0000-\U000e0fff"
)
_RIGHT_TO_LEFT = "\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefc\U00010800-\U00010fff\U0001e800-\U0001efff"
_NEAR = f"[^{_RIGHT_TO_LEFT}{_UNSEEN}\n]{{0,40}}"
_MARK = "[\u061c\u200e\u200f]"
# Where ordinary writing has them, and they stay as they are.  Each is bound to a character that is
# seen, so no row of them passes.
_ORDINARY = (
    # A keycap, and the flags of England, Scotland and Wales.
    "[#*0-9]\ufe0f\u20e3",
    "\U0001f3f4\U000e0067\U000e0062(?:\U000e0065\U000e006e\U000e0067"
    "|\U000e0073\U000e0063\U000e0074|\U000e0077\U000e006c\U000e0073)\U000e007f",
    # After an emoji, or a letter of Asia or Africa: what joins it to the next one, keeps the two
    # apart, or picks its form.
    f"(?![{_UNSEEN}\\s])[\u00a9\u00ae\u0590-\u1dff\u203c\u2049\u2122\u2139\u2190-\U0010ffff]"
    "(?:\ufe0f\u200d|[\u034f\u180b-\u180f\u200b-\u200d\u2060\ufe00-\ufe0f])",
    # After a Chinese character: the forms of it that Japanese names ask for.
    "[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff][\U000e0100-\U000e01ef]",
)
# Near a letter of a script that runs from right to left, the marks that hold punctuation, numbers
# and foreign words in their places.  One of them changes the order in which numbers and signs are
# drawn, so only prose keeps them.
_MARKS_OF_PROSE = (
    f"[{_RIGHT_TO_LEFT}](?:{_NEAR}{_MARK}){{1,2}}",
    f"{_MARK}(?={_NEAR}(?:{_MARK}{_NEAR})?[{_RIGHT_TO_LEFT}])",
)
_ANY_UNSEEN = re.compile(f"[{_UNSEEN}]")
_ORDINARY_OR_UNSEEN = re.compile(f"{'|'.join(_ORDINARY)}|([{_UNSEEN}])")
_PROSE_OR_UNSEEN = re.compile(f"{'|'.join(_ORDINARY + _MARKS_OF_PROSE)}|([{_UNSEEN}])")

# The tools whose preview is a task or a message and nothing else.  Any other preview can hold a
# line that decides: a command, an address, or where a file that is a link leads.
PROSE_PREVIEWS = frozenset({"task_agent", "spawn_workstream", "send_to_workstream", "notify"})


def visible(text: object, *, prose: bool = False) -> str:
    """*text* with everything shown that its reader couldn't see: for what somebody decides on.

    A character that turns the reading order, or that is drawn as nothing or as a gap, shows as its
    code point, ``[U+2067]``, and a control character that has a symbol as that (``show_controls``).
    The scripts of India, Persian, emoji and the like keep those that their writing needs, and
    Hebrew and Arabic *prose* its direction marks.
    """
    shown = str(text)
    if _ANY_UNSEEN.search(shown):
        rule = _PROSE_OR_UNSEEN if prose else _ORDINARY_OR_UNSEEN
        shown = rule.sub(lambda m: f"[U+{ord(m[1]):04X}]" if m[1] else m[0], shown)
    return show_controls(shown)
