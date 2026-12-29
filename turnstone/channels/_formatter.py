"""Message formatting utilities for channel adapters.

Handles chunking long messages for platforms with character limits, formatting
tool-approval requests and rich media embeds for platforms that support them
(e.g. Discord).
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from turnstone.core.output_guard import redact_credentials
from turnstone.ui.colors import PROSE_PREVIEWS, visible

if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx2


def _has_text(chunk: str) -> bool:
    """Whether *chunk* isn't blank and, if it ends inside a code block, holds some of the code."""
    if chunk.count("```") % 2 != 0:
        chunk = chunk.rpartition("```")[2].partition("\n")[2]
    return bool(chunk.strip())


def chunk_message(text: str, max_length: int = 2000) -> list[str]:
    """Split *text* into chunks that fit within *max_length*.

    Respects code-block boundaries: if a fenced code block (````` ```) spans a chunk boundary the
    current chunk is closed with ````` ``` `` and the next chunk reopens it.  Prefers splitting at
    newline boundaries, then word boundaries, then hard-splits.  Drops the line breaks at a split.
    """
    if len(text) <= max_length:
        return [text]

    # Fast path: plain text with no code fences.  Skips per-iteration
    # fence bookkeeping for the common streaming-response case.
    if "```" not in text:
        chunks: list[str] = []
        remaining = text
        while remaining:
            if len(remaining) <= max_length:
                chunks.append(remaining)
                break
            candidate = remaining[:max_length]
            split_idx = candidate.rfind("\n")
            if split_idx <= 0:
                split_idx = candidate.rfind(" ")
            if split_idx <= 0:
                split_idx = max_length
            chunks.append(remaining[:split_idx])
            remaining = remaining[split_idx:].lstrip("\n")
        return chunks

    chunks = []
    remaining = text
    # What reopens a code block in the next chunk.  Not a part of *remaining*, so that each round
    # takes at least one character off it.
    reopen = ""

    while remaining:
        if len(reopen) + len(remaining) <= max_length:
            chunks.append(reopen + remaining)
            break

        # Reserve space for a closing ``` in case the split falls inside a code block.
        limit = max(max_length - len(reopen) - 4, 1)
        candidate = remaining[:limit]

        # Prefer a newline boundary, then a word boundary, but not one that leaves the chunk blank,
        # which a chat refuses, or that parts an opening ``` from its code.
        for boundary in ("\n", " "):
            split_idx = candidate.rfind(boundary)
            while split_idx > 0 and not _has_text(reopen + candidate[:split_idx]):
                split_idx = candidate[:split_idx].rstrip().rfind(boundary)
            if split_idx > 0:
                break
        else:
            # Hard split, but not inside a ```.
            split_idx = len(candidate.rstrip("`")) or limit

        chunk = reopen + remaining[:split_idx]
        remaining = remaining[split_idx:].lstrip("\n")
        reopen = ""

        # If we end inside a code block, close it in this chunk and
        # reopen in the next, unless the block ends here anyway.
        if chunk.count("```") % 2 != 0:
            chunk += "\n```"
            if remaining.lstrip().startswith("```"):
                remaining = remaining.lstrip()[3:].lstrip("\n")
            else:
                reopen = "```\n"

        chunks.append(chunk)

    return chunks


# Each backtick that follows two others gets a zero-width space before it, so no run of
# backticks, however long, holds a fence delimiter.  Splicing each disjoint triple instead left
# one in a run of five.
_FENCE_RUN = re.compile(r"(?<=``)`")


def break_fences(text: str) -> str:
    """*text* with nothing left in it that could end the code block around it."""
    return _FENCE_RUN.sub("\u200b`", text)


def fenced(text: str) -> str:
    """*text* as a Discord code block, where nothing in it renders."""
    return f"```\n{break_fences(text)}\n```"


def cut_to_fit(text: str, length: int, shown: Callable[[str], str]) -> str:
    """*text* as *shown* puts it, in at most *length* characters, saying how many are missing."""
    result, end = shown(text), len(text)
    while len(result) > length and end:
        end = min(end - 1, end * max(length - 50, 0) // len(result))
        missing = f" \u2026 {len(text) - end:,} more characters in the web UI"
        result = shown(text[:end]) + missing
    return result


# Beside the name of a call that ``redacted`` changed.
REDACTION_NOTE = " (redacted)"
# At the top of a question about such a call.  A rule can hide more than a secret, such as all of a
# quoted value, and the call runs as it was written.
REDACTION_WARNING = "\U0001f7e0 Approve runs the unredacted call."


def asks(item: dict[str, Any]) -> bool:
    """Whether a person decides about *item*: it waits for an approval and wasn't refused."""
    return bool(item.get("needs_approval") and not item.get("error"))


def redacted(item: dict[str, Any]) -> dict[str, Any]:
    """*item* without the credentials in its texts: a chat's servers and its other members read a
    question too."""
    texts = {key: item[key] for key in ("approval_label", "header", "preview") if item.get(key)}
    shown = {key: redact_credentials(str(text)) for key, text in texts.items()}
    # A header is "tool: text", and a "password: ..." in the text counts from the text's start on.
    tool, colon, text = shown.get("header", "").partition(": ")
    if colon:
        shown["header"] = tool + colon + redact_credentials(text)
    return {**item, **shown}


# A Discord embed's text takes 4,096 characters, and one Approve runs every call of a question.
_QUESTION_LENGTH = 4000


def format_approval_request(items: list[dict[str, Any]], asked_by: str = "") -> str:
    """Format tool-approval *items* into a human-readable message.

    Items use the server's SSE format: ``func_name``, ``preview``,
    ``approval_label``, ``header``.  Falls back to the nested
    ``function.name`` format for compatibility.  *asked_by* is the start of the
    task of the sub-agent that asks, if one does.
    """
    shown = [redacted(item) for item in items]
    notes = [REDACTION_NOTE if new != old else "" for new, old in zip(shown, items, strict=True)]
    head = ["**Tool approval required:**"]
    length = _QUESTION_LENGTH
    if any(note and asks(item) for note, item in zip(notes, items, strict=True)):
        head.insert(0, REDACTION_WARNING)
        length -= len(REDACTION_WARNING)
    if asked_by:
        head.append(f"Asked by a sub-agent: `{_code_span_name(asked_by)}`")
        length -= len(head[-1])
    entries = [_question_entry(*call, length) for call in zip(shown, notes, strict=True)]
    if len("\n".join(entries)) > length:
        share = max(length // len(items) - 1, 100)
        entries = [_question_entry(*call, share) for call in zip(shown, notes, strict=True)]
    left_out = 0
    while len("\n".join(entries)) > length:
        left_out += 1
        entries[len(items) - left_out :] = [f"\u2026and {left_out} more, in the web UI"]
    return "\n".join([*head, *entries])


def _code_span_name(raw: str) -> str:
    """*raw* for a code span: a backslash escapes nothing there, so no backtick of its own may end
    the span early (an unknown tool's name is whatever the model sent)."""
    return truncate(" ".join(visible(raw).splitlines()).replace("`", "'"), 100)


def _question_entry(item: dict[str, Any], note: str, length: int) -> str:
    """One call of a question, in about *length* characters: its name, and what decides about it."""
    # Server SSE format: top-level func_name / preview
    name = item.get("func_name") or item.get("approval_label", "")
    if not name:
        # Fallback: nested function.name (SDK / older format)
        func = item.get("function", {})
        name = func.get("name", "unknown")
    preview = item.get("preview", "")
    if not preview:
        args = item.get("function", {}).get("arguments", "")
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        preview = redact_credentials(str(args))
    header = str(item.get("header") or "")
    name = _code_span_name(name)
    entry = f"\u2022 `{name}`{note}"
    if not header:
        return f"{entry}: {escape_inline(preview, max_length=200)}" if preview else entry
    below = visible(preview, prose=name in PROSE_PREVIEWS) if asks(item) else ""
    # The command shows as written: Discord would hide ``b`` in ``a || b || c`` as a spoiler.
    room = (length - len(entry)) // (2 if below else 1)
    entry += ": " + cut_to_fit(header, room, lambda text: escape_inline(text, max_length=None))
    if below:
        entry += "\n" + cut_to_fit(below, length - len(entry) - 1, fenced)
    return entry


def format_verdict(verdict: dict[str, Any]) -> str:
    """Format an intent verdict for display in a channel message.

    Accepts either a raw heuristic verdict dict (from ``_heuristic_verdict``
    in approval items) or an :class:`IntentVerdictEvent`-like dict with the
    same field names.  Returns Markdown text suitable for a Discord embed
    field.
    """
    risk = (verdict.get("risk_level") or "medium").upper()
    rec = verdict.get("recommendation", "review")
    raw_conf = verdict.get("confidence")
    conf = int((raw_conf if raw_conf is not None else 0.5) * 100)
    # The summary is model-authored: the judge's own words, or a heuristic template quoting
    # the call's arguments.  One escaped line behind a label it can't change, it can't add a
    # line, markup or a link to the card an approver acts on, or pass for the verdict line.
    summary = escape_inline(redact_credentials(str(verdict.get("intent_summary") or "")))
    tier = verdict.get("tier", "")

    emoji_map = {
        "LOW": "\U0001f7e2",
        "MEDIUM": "\U0001f7e1",
        "HIGH": "\U0001f534",
        "CRITICAL": "\u26d4",
    }
    emoji = emoji_map.get(risk, "\u2753")

    label = f"{tier.upper()} " if tier else ""
    parts = [f"{emoji} **{label}Risk: {risk}** ({conf}%) \u2014 {rec}"]
    if summary:
        parts.append(f"Summary: _{summary}_")
    return "\n".join(parts)


def format_tool_result(output: str) -> str:
    """Format a tool result into a compact code-block summary.

    Truncates to the first 10 lines (plus an ellipsis line if trimmed) or
    500 characters, whichever is shorter.
    """
    # Truncate to 10 lines.
    lines = output.split("\n", 10)
    if len(lines) > 10:
        lines = lines[:10]
        lines.append("\u2026")
    trimmed = "\n".join(lines)
    # Escape triple backticks to prevent code-block breakout.
    trimmed = trimmed.replace("```", "` ` `")
    # Truncate to 500 chars (after escaping, which can expand the string).
    if len(trimmed) > 500:
        trimmed = trimmed[:497] + "\u2026"
    return f"```\n{trimmed}\n```"


def truncate(text: str, max_length: int = 200) -> str:
    """Truncate *text* to *max_length*, appending an ellipsis if trimmed."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 1] + "\u2026"


# Every character Discord could read as markup gets a backslash of its own, ``@`` included so
# ``@everyone`` stays plain, and ``:`` too, so no text becomes a link: Discord decides where a link
# ends, and one can take the backslash meant for the character after it.
# ``discord.utils.escape_markdown`` passes a whole ``[...](...)`` span through untouched, so one
# ``[`` early in the text left the rest raw.
_INLINE_MARKUP = re.compile(r"[\\*_~`|<\[\]:@]")


def escape_inline(text: str, max_length: int | None = 400) -> str:
    """*text* as one line of literal Discord text, cut to *max_length* characters before escaping.

    What a reader couldn't see is spelled out (``visible``), then line feeds become spaces and the
    ends are trimmed; nothing else changes, so a command keeps its spacing, and a URL shows as text
    rather than a link.  The cut comes first, so no escape is cut in half; twice the default still
    fits a 1024-character embed field with room for the verdict line.  ``None`` keeps the whole
    text.  Line starts need no escaping: the text never begins one.
    """
    flat = " ".join(visible(text).splitlines()).strip()
    if max_length is not None:
        flat = truncate(flat, max_length)
    return _INLINE_MARKUP.sub(lambda m: "\\" + m.group(0), flat)


# ---------------------------------------------------------------------------
# Rich media embed helpers (Discord)
# ---------------------------------------------------------------------------


def try_parse_media(output: str) -> dict[str, Any] | None:
    """Attempt to parse tool output as a media result.

    Returns the parsed dict when the output looks like structured media
    (single item, search results, or session list), otherwise ``None``.
    """
    try:
        data = json.loads(output)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    # Single item with stream URL or detailed metadata.
    if "stream_url" in data or ("name" in data and "type" in data and "id" in data):
        return data
    # Search results.
    if "results" in data and isinstance(data["results"], list) and data["results"]:
        return data
    # Active sessions.
    if "sessions" in data and isinstance(data["sessions"], list):
        return data
    return None


_BLOCKED_HOSTNAMES = frozenset({"localhost", "metadata.google.internal"})


async def _is_safe_image_url(url: str) -> bool:
    """Validate that *url* uses http(s), has no embedded credentials, and does
    not target loopback or anything in the never-allowed lane — even after
    DNS resolution.

    Resolves the hostname and checks every returned address so a DNS
    rebinding attack cannot swap a safe-looking public IP for an
    internal one between validation and fetch.  Private/LAN IPs are
    still allowed (media servers typically live on the local network);
    what is rejected is loopback — the bot's own host is not a media
    server — plus the shared never-allowed lane, which covers link-local
    (including cloud metadata at 169.254.169.254), multicast, unspecified,
    reserved, and known vendor metadata prefixes such as AWS Nitro IMDS
    over IPv6.  That lane lives in :mod:`turnstone.core.ip_classify` so
    this guard cannot drift from the OAuth and fetch-tool guards again.

    Note the classifier judges a transition address by the IPv4 it
    REACHES, replacing the wrapper rather than adding to it, so
    ``::ffff:192.168.0.6`` is the LAN address it routes to (allowed here)
    rather than the reserved wrapper it looks like.

    NOTE: there is a residual TOCTOU gap because httpx2 resolves the hostname again when it actually
    issues the GET.  A 0-TTL rebinding resolver could still slip an internal IP in between
    validation and fetch.  Fully closing the gap requires pinning the validated IP on the connection
    (a custom httpx2 transport) — out of scope for this backfill pass.

    The host resolved is the one the fetch dials: the IDNA 2008 ASCII name httpx2 parses from the
    URL. urllib keeps a Unicode name, which the resolver would encode with IDNA 2003, and for some
    names the two are different hosts.
    """
    import asyncio
    from urllib.parse import urlparse

    import httpx2

    from turnstone.core.ip_classify import (
        AddressLane,
        ResolutionError,
        effective_addresses,
        resolve_and_classify,
    )

    try:
        parsed = urlparse(url)
    except Exception:  # noqa: BLE001
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username or parsed.password:
        return False
    try:
        hostname = httpx2.URL(url).raw_host.decode("ascii").lower()
    except (httpx2.InvalidURL, UnicodeError):
        # A host the fetch can't send: not IDNA 2008, or a non-ASCII IPv6 zone id.
        return False
    if not hostname:
        return False
    if hostname in _BLOCKED_HOSTNAMES:
        return False

    # Collect candidate IPs: either an IP literal in the URL, or every
    # A/AAAA record the resolver returns for a hostname.
    try:
        classified = await asyncio.to_thread(resolve_and_classify, hostname)
    except ResolutionError:
        return False

    for lane, ip in classified:
        # A transition address is judged by the IPv4 it routes to *instead of*
        # by the wrapper — the classifier REPLACES the wrapper, it does not add
        # to it. 2002:a9fe:a9fe:: is ordinary global unicast to ``ipaddress``
        # but reaches 169.254.169.254 through a 6to4 relay.
        if lane is AddressLane.NEVER:
            return False
        # Loopback is the one class this guard refuses that the shared NEVER
        # lane does not: PRIVATE is allowed here (media servers live on the
        # LAN), but the bot's own host is not a media server.
        if any(item.is_loopback for item in effective_addresses(ip)):
            return False
    return True


async def _fetch_thumbnail(
    http: httpx2.AsyncClient,
    url: str,
    *,
    timeout: float = 5.0,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[bytes, str] | None:
    """Fetch a thumbnail image, returning ``(bytes, filename)`` or ``None``.

    Never raises — a failed image fetch must not break tool result
    rendering.  Private/LAN URLs are intentionally allowed (media servers
    are typically on the local network), but scheme is restricted to
    http(s) and userinfo is rejected.
    """
    if not await _is_safe_image_url(url):
        return None
    try:
        async with http.stream("GET", url, timeout=timeout) as resp:
            if resp.status_code != 200:
                return None
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None
            content_type = resp.headers.get("content-type", "image/jpeg").lower()
            if not content_type.startswith("image/"):
                return None
            ext = "jpg"
            if "png" in content_type:
                ext = "png"
            elif "webp" in content_type:
                ext = "webp"
            data = bytearray()
            async for chunk in resp.aiter_bytes():
                data.extend(chunk)
                if len(data) > max_bytes:
                    return None
            return bytes(data), f"poster.{ext}"
    except Exception:  # noqa: BLE001
        return None


async def try_build_media_embed(
    tool_name: str,
    output: str,
    *,
    http: httpx2.AsyncClient,
) -> tuple[Any, Any | None] | None:
    """Attempt to build a rich Discord embed from media tool output.

    Returns ``(embed, optional_file)`` if the output is parseable as media,
    or ``None`` to fall through to the default code-block formatter.

    The ``discord`` library is imported lazily since this module is shared
    across adapters and ``discord.py`` is an optional dependency.
    """
    data = try_parse_media(output)
    if data is None:
        return None

    import io

    import discord

    # Dispatch on result shape.
    if "results" in data and isinstance(data["results"], list):
        embed = _build_search_results_embed(data)
    elif "sessions" in data and isinstance(data["sessions"], list):
        embed = _build_sessions_embed(data)
    else:
        embed = _build_single_media_embed(data, tool_name)

    # Proxy thumbnail image.
    thumbnail_url = data.get("thumbnail_url") or data.get("image_url")
    if not thumbnail_url and data.get("results"):
        first = data["results"][0]
        thumbnail_url = first.get("thumbnail_url") or first.get("image_url")

    file: discord.File | None = None
    if thumbnail_url:
        fetched = await _fetch_thumbnail(http, thumbnail_url)
        if fetched:
            image_bytes, filename = fetched
            file = discord.File(io.BytesIO(image_bytes), filename=filename)
            embed.set_thumbnail(url=f"attachment://{filename}")

    return embed, file


# -- Private embed builders ------------------------------------------------


def _build_single_media_embed(data: dict[str, Any], tool_name: str) -> Any:
    """Build a Discord embed for a single media item."""
    import discord

    title = data.get("name", "Unknown")
    if data.get("year"):
        title += f" ({data['year']})"

    embed = discord.Embed(
        title=title,
        url=data.get("web_url"),  # safe link — NOT stream_url
        description=truncate(data.get("overview", ""), 200),
        color=discord.Color.teal(),
    )

    # Metadata fields (inline).
    meta_parts: list[str] = []
    if data.get("type"):
        meta_parts.append(data["type"])
    if data.get("official_rating"):
        meta_parts.append(data["official_rating"])
    if data.get("runtime_minutes"):
        hours = int(data["runtime_minutes"] // 60)
        mins = int(data["runtime_minutes"] % 60)
        meta_parts.append(f"{hours}h {mins}m" if hours else f"{mins}m")
    if meta_parts:
        embed.add_field(name="Info", value=" \u00b7 ".join(meta_parts), inline=True)

    if data.get("genres"):
        embed.add_field(name="Genres", value=", ".join(data["genres"][:5]), inline=True)

    if data.get("community_rating"):
        embed.add_field(
            name="Rating",
            value=f"{data['community_rating']:.1f}/10",
            inline=True,
        )

    # Extract server name from tool_name (mcp__servername__toolname).
    parts = tool_name.split("__")
    if len(parts) >= 3:
        embed.set_footer(text=parts[1])

    return embed


def _build_search_results_embed(data: dict[str, Any]) -> Any:
    """Build a Discord embed for a list of search results."""
    import discord

    results = data.get("results", [])
    total = data.get("total_count", len(results))

    lines: list[str] = []
    char_count = 0
    for i, r in enumerate(results[:10], 1):
        line = f"**{i}.** {r.get('name', '?')}"
        if r.get("year"):
            line += f" ({r['year']})"
        meta: list[str] = []
        if r.get("type"):
            meta.append(r["type"])
        if r.get("series_name"):
            meta.append(r["series_name"])
            if r.get("season_number") is not None and r.get("episode_number") is not None:
                meta.append(f"S{int(r['season_number']):02d}E{int(r['episode_number']):02d}")
        if r.get("runtime_minutes"):
            mins = r["runtime_minutes"]
            meta.append(f"{int(mins // 60)}h {int(mins % 60)}m" if mins >= 60 else f"{int(mins)}m")
        if meta:
            line += "  \u00b7  " + " \u00b7 ".join(meta)
        if char_count + len(line) + 1 > 4000:
            break
        lines.append(line)
        char_count += len(line) + 1

    embed = discord.Embed(
        title="Search results",
        description="\n".join(lines),
        color=discord.Color.teal(),
    )
    embed.set_footer(text=f"showing {len(lines)} of {total}")
    return embed


def _build_sessions_embed(data: dict[str, Any]) -> Any:
    """Build a Discord embed for active playback sessions."""
    import discord

    sessions = data.get("sessions", [])
    if not sessions:
        embed = discord.Embed(
            title="Now Playing",
            description="No active sessions.",
            color=discord.Color.light_grey(),
        )
        return embed

    lines: list[str] = []
    has_active = False
    for s in sessions:
        np = s.get("now_playing")
        device = s.get("device_name", "Unknown device")
        user = s.get("user_name", "")
        if np:
            has_active = True
            title = np.get("name", "Unknown")
            if np.get("year"):
                title += f" ({np['year']})"
            ps = s.get("play_state", {}) or {}
            pos = ps.get("position_seconds")
            runtime_min = np.get("runtime_minutes")
            time_str = ""
            if pos is not None and runtime_min:
                total_sec = int(runtime_min * 60)
                pos_i = int(pos)
                time_str = (
                    f" {pos_i // 3600}:{pos_i % 3600 // 60:02d}:{pos_i % 60:02d}"
                    f" / {total_sec // 3600}:{total_sec % 3600 // 60:02d}:{total_sec % 60:02d}"
                )
            paused = ps.get("is_paused", False)
            icon = "\u23f8" if paused else "\u25b6"
            line = f"**{title}** on {device}\n{icon}{time_str}"
            if user:
                line += f" \u00b7 {user}"
            lines.append(line)
        else:
            line = f"*{device}* \u2014 idle"
            if user:
                line += f" ({user})"
            lines.append(line)

    embed = discord.Embed(
        title="Now Playing",
        description="\n\n".join(lines),
        color=discord.Color.green() if has_active else discord.Color.light_grey(),
    )
    return embed
