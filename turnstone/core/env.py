"""Subprocess environment scrubbing.

Builds a sanitized copy of ``os.environ`` that strips secrets
(API keys, tokens, passwords) while preserving variables needed
for normal tool operation (PATH, HOME, locale, etc.).
"""

from __future__ import annotations

import os

# Env var names that are always preserved regardless of pattern matching.
_SAFE_NAMES: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "SHELL",
        "LANG",
        "TERM",
        "TMPDIR",
        "TMP",
        "TEMP",
        "EDITOR",
        "VISUAL",
        "COLORTERM",
        "COLUMNS",
        "LINES",
        "PWD",
        "OLDPWD",
        "HOSTNAME",
        "LOGNAME",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "SSH_AUTH_SOCK",
        "GPG_AGENT_INFO",
        "SHLVL",
        "MANWIDTH",
        "MAN_KEEP_FORMATTING",
        "LESS",
        "LESSOPEN",
        "LESSCLOSE",
        "LESSPIPE",
        "LESSCHARSET",
    }
)

# Prefixes that are always preserved (locale, XDG, etc.).
_SAFE_PREFIXES: tuple[str, ...] = ("LC_", "XDG_")

# Suffixes that cause a variable to be scrubbed (e.g. *_KEY, *_TOKEN).
# Suffix matching avoids false positives on MONKEYTYPE, KEYBOARD_LAYOUT, etc.
_SECRET_SUFFIXES: tuple[str, ...] = (
    "_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASSWORD",
    "_CREDENTIAL",
    "_CREDENTIALS",
)

# Exact names that are always scrubbed (even if they don't match patterns).
_EXPLICIT_SCRUB: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TURNSTONE_JWT_SECRET",
        "TURNSTONE_DISCORD_TOKEN",
        "TURNSTONE_GITHUB_TOKEN",
        "TURNSTONE_OIDC_CLIENT_SECRET",
        "AWS_SECRET_ACCESS_KEY",
        "AZURE_CLIENT_SECRET",
        "GCP_SERVICE_ACCOUNT_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "DATABASE_URL",  # conventional name (Heroku, Railway, etc.) — kept for defence-in-depth
        "TURNSTONE_DB_URL",
        # Tool-config env vars whose target files can directly load
        # executable directives (preprocessor commands, pagers, etc.).
        # Defence-in-depth alongside the on-CLI ``--no-config`` we pass
        # to ripgrep — if a future caller forgets that flag, an attacker
        # who can set one of these can plant a config that runs commands.
        "RIPGREP_CONFIG_PATH",
        "GIT_CONFIG",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
    }
)


def _is_secret(name: str) -> bool:
    """Return True if *name* looks like a secret variable."""
    if name in _EXPLICIT_SCRUB:
        return True
    upper = name.upper()
    return any(upper.endswith(sfx) for sfx in _SECRET_SUFFIXES)


def _is_safe(name: str) -> bool:
    """Return True if *name* should always be preserved."""
    if name in _SAFE_NAMES:
        return True
    return any(name.startswith(pfx) for pfx in _SAFE_PREFIXES)


def session_identity_env(
    *,
    user_id: str = "",
    username: str = "",
    ws_id: str = "",
) -> dict[str, str]:
    """Build per-spawn identity variables for bash and watch subprocesses.

    These labels are not secrets. They are injected only into the child
    environment so concurrent workstreams on one node cannot see each
    other's values. Empty user fields are omitted (CLI / eval sessions
    have no authenticated principal). ``TURNSTONE_WS_ID`` is included
    whenever *ws_id* is non-empty. ``TURNSTONE_USERNAME`` is omitted
    unless a user id is also present.
    """
    env: dict[str, str] = {}
    uid = (user_id or "").strip()
    uname = (username or "").strip()
    wid = (ws_id or "").strip()
    if uid:
        env["TURNSTONE_USER_ID"] = uid
        if uname:
            env["TURNSTONE_USERNAME"] = uname
    if wid:
        env["TURNSTONE_WS_ID"] = wid
    return env


def scrubbed_env(
    extra: dict[str, str] | None = None,
    passthrough: list[str] | None = None,
) -> dict[str, str]:
    """Return a copy of ``os.environ`` with secrets removed.

    Args:
        extra: Additional variables to merge on top (e.g. ``MANWIDTH``).
        passthrough: Explicit variable names to preserve even if they
            match secret patterns (operator override).
    """
    passthrough_set = frozenset(passthrough) if passthrough else frozenset()
    env: dict[str, str] = {}
    for name, value in os.environ.items():
        if name in passthrough_set or _is_safe(name):
            env[name] = value
        elif _is_secret(name):
            continue
        else:
            env[name] = value
    if extra:
        env.update(extra)
    return env
