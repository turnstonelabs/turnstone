"""Fail-closed deterministic validator for read-only bash commands."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    text: str
    quoted: str  # "", "'", '"'
    is_op: bool = False


# Configurable via env (comma-separated) so fork code stays cluster-portable.
_DEFAULT_KUBECONFIGS = (
    "/run/turnstone-kubeconfigs/prod.yaml",
    "/run/turnstone-kubeconfigs/prod-van3.yaml",
    "/run/turnstone-kubeconfigs/preprod.yaml",
    "/run/turnstone-kubeconfigs/preprod-van3.yaml",
)


def _allowed_kubeconfigs() -> frozenset[str]:
    raw = os.environ.get("TURNSTONE_RO_ALLOWED_KUBECONFIGS", "").strip()
    if raw:
        return frozenset(p.strip() for p in raw.split(",") if p.strip())
    return frozenset(_DEFAULT_KUBECONFIGS)


_SENSITIVE_PATH_FRAGMENTS = (
    "turnstone-secrets",
    "turnstone-kubeconfigs",
    "turnstone-loki-auth",
    "serviceaccount",
    "/run/secrets",
    "/var/run/secrets",
    "/proc/",
    "/sys/",
    "/etc/",
    "/root/",
    "/dev/",
    "/.ssh",
    "/.gnupg",
    "/.aws",
    "/.kube",
    "/.git",
    ".env",
)
_SENSITIVE_PREFIXES = ("proc/", "sys/", "etc/", "root/", "dev/", "run/", "var/run/")
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kubeconfig")
_SAFE_STDERR_REDIRECTS = frozenset({"2>&1", "2>/dev/null"})
_MAX_CMD_LEN = 4096
_MAX_SEGMENTS = 12


def tokenize_strict_posix(cmd: str) -> list[Token] | None:
    """Fail-closed lexer for a metacharacter-free POSIX subset.

    Accepts only bare words, single quotes, expansion-free double quotes,
    operators |, &&, ||, ; and standalone 2>&1 / 2>/dev/null.
    Returns None on ANY unsupported or ambiguous shell syntax.
    """
    if not cmd or len(cmd) > _MAX_CMD_LEN:
        return None
    if any(ch in cmd for ch in ("\n", "\r", "\x00")):
        return None

    tokens: list[Token] = []
    i, n = 0, len(cmd)

    while i < n:
        if cmd[i] in (" ", "\t"):
            i += 1
            continue
        if cmd.startswith("&&", i) or cmd.startswith("||", i):
            tokens.append(Token(cmd[i : i + 2], "", is_op=True))
            i += 2
            continue
        if cmd[i] in ("|", ";"):
            tokens.append(Token(cmd[i], "", is_op=True))
            i += 1
            continue

        matched_redir = False
        for redir in _SAFE_STDERR_REDIRECTS:
            if cmd.startswith(redir, i):
                end = i + len(redir)
                if end == n or cmd[end] in (" ", "\t", "|", "&", ";"):
                    tokens.append(Token(redir, "", is_op=False))
                    i = end
                    matched_redir = True
                    break
        if matched_redir:
            continue

        buf: list[str] = []
        seen_single = seen_double = seen_unquoted = False
        while i < n and cmd[i] not in (" ", "\t", "|", ";"):
            if cmd.startswith("&&", i) or cmd.startswith("||", i):
                break
            ch = cmd[i]
            if ch == "'":
                seen_single = True
                j = cmd.find("'", i + 1)
                if j == -1:
                    return None
                buf.append(cmd[i + 1 : j])
                i = j + 1
            elif ch == '"':
                seen_double = True
                j = i + 1
                while j < n and cmd[j] != '"':
                    if cmd[j] in ("$", "`", "\\", "!"):
                        return None
                    j += 1
                if j >= n:
                    return None
                buf.append(cmd[i + 1 : j])
                i = j + 1
            else:
                if ch in ("$", "`", "(", ")", "{", "}", "<", ">", "&", "\\", "#"):
                    return None
                # Block tilde expansion (~ at start or after =/:) while allowing git HEAD~3
                if ch == "~" and (not buf or buf[-1] in ("=", ":")):
                    return None
                seen_unquoted = True
                buf.append(ch)
                i += 1

        if not buf and not seen_single and not seen_double:
            return None
        q = (
            "'"
            if (seen_single and not seen_double and not seen_unquoted)
            else ('"' if (seen_double and not seen_single and not seen_unquoted) else "")
        )
        tokens.append(Token("".join(buf), q, is_op=False))

    return tokens


def _is_sensitive_path(arg: str) -> bool:
    parts = arg.split("/")
    if ".." in parts or ".git" in parts or arg == "..":
        return True
    low = arg.lower()
    if low in ("/proc", "/sys", "/etc", "/root", "/run", "/var/run", "/dev", ".env", ".git"):
        return True
    if low.startswith(_SENSITIVE_PREFIXES):
        return True
    if any(frag in low for frag in _SENSITIVE_PATH_FRAGMENTS):
        return True
    if low.endswith(_SENSITIVE_SUFFIXES):
        return True
    return low.startswith(".env.") or "/.env" in low


def _is_safe_workspace_dir(path: str) -> bool:
    if not path or _is_sensitive_path(path):
        return False
    if any(c in path for c in ("*", "?", "[")):
        return False
    return path == "/workspace" or path.startswith("/workspace/")


def _is_allowed_read_path(tok: Token) -> bool:
    """Restrict filesystem path arguments to /workspace or relative paths inside it.

    Blocks absolute paths outside /workspace (preventing glob smuggling such as
    /r*n/turnstone-s*/*), dot-segment globs (.g*t, .e*), .., .git, and secrets.
    """
    arg = tok.text
    if not arg or _is_sensitive_path(arg):
        return False
    if arg.startswith("/") and not (arg == "/workspace" or arg.startswith("/workspace/")):
        return False
    return not (
        tok.quoted == ""
        and any(c in arg for c in ("*", "?", "["))
        and (
            not arg.startswith("/workspace/") or any(seg.startswith(".") for seg in arg.split("/"))
        )
    )


def _is_safe_kubectl_output(val: str) -> bool:
    if val in ("json", "yaml", "wide", "name", "kyaml"):
        return True
    # Explicitly excludes *-file formats (go-template-file, custom-columns-file, jsonpath-file)
    if val.startswith(("custom-columns=", "jsonpath=", "go-template=")):
        return not _is_sensitive_path(val)
    return False


def _validate_kubectl(args: list[Token]) -> bool:
    if not args:
        return False
    allowed_subcmds = {
        "get",
        "describe",
        "logs",
        "top",
        "events",
        "explain",
        "api-resources",
        "api-versions",
        "version",
    }
    allowed_val_flags = {
        "--kubeconfig",
        "-n",
        "--namespace",
        "-l",
        "--selector",
        "-o",
        "--output",
        "--field-selector",
        "--sort-by",
        "--tail",
        "--since",
        "--since-time",
        "--limit-bytes",
        "-c",
        "--container",
        "--request-timeout",
        "--chunk-size",
        "--for",
        "--types",
    }
    allowed_bool_flags = {
        "-A",
        "--all-namespaces",
        "--no-headers",
        "--show-labels",
        "--show-kind",
        "--previous",
        "-p",
        "--timestamps",
        "--prefix",
        "--all-containers",
        "--ignore-not-found",
        "--short",
        "--client",
        "--namespaced",
        "--containers",
        "--use-protocol-buffers",
    }
    allowed_kcs = _allowed_kubeconfigs()
    subcmd: str | None = None
    positionals: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i].text
        if tok == "--":
            return False
        if tok.startswith("-"):
            if "=" in tok:
                flag, val = tok.split("=", 1)
                if flag not in allowed_val_flags:
                    return False
                if flag == "--kubeconfig":
                    if val not in allowed_kcs:
                        return False
                elif flag in ("-o", "--output"):
                    if not _is_safe_kubectl_output(val):
                        return False
                elif _is_sensitive_path(val):
                    return False
                i += 1
                continue
            if tok in allowed_bool_flags:
                i += 1
                continue
            if tok in allowed_val_flags:
                if i + 1 >= len(args):
                    return False
                val = args[i + 1].text
                if tok == "--kubeconfig":
                    if val not in allowed_kcs:
                        return False
                elif tok in ("-o", "--output"):
                    if not _is_safe_kubectl_output(val):
                        return False
                elif _is_sensitive_path(val):
                    return False
                i += 2
                continue
            # Rejects --raw, -v/--v (Bearer token leak), -f/--follow, -w/--watch, --server, --token
            return False
        else:
            if subcmd is None:
                if tok not in allowed_subcmds:
                    return False
                subcmd = tok
            else:
                if _is_sensitive_path(tok):
                    return False
                positionals.append(tok)
            i += 1

    if subcmd is None:
        return False
    if subcmd in ("get", "describe"):
        for pos in positionals:
            base = pos.split("/")[0].lower()
            if any(
                p in ("secret", "secrets", "v1.secret") or p.startswith(("secret.", "secrets."))
                for p in base.split(",")
            ):
                return False
    return True


def _validate_git(args: list[Token]) -> bool:
    if not args:
        return False
    i = 0
    while i < len(args) and args[i].text.startswith("-"):
        flag = args[i].text
        if flag == "--no-pager":
            i += 1
        elif flag == "-C":
            if i + 1 >= len(args) or not _is_safe_workspace_dir(args[i + 1].text):
                return False
            i += 2
        else:
            # Blocks -c, --config-env, --git-dir, --work-tree, --exec-path
            return False
    if i >= len(args):
        return False

    subcmd = args[i].text
    rest = args[i + 1 :]

    if subcmd == "status":
        ok_flags = {
            "-s",
            "--short",
            "-b",
            "--branch",
            "--porcelain",
            "-u",
            "--untracked-files",
            "--ignored",
        }
        for tok in rest:
            a = tok.text
            if a.startswith("-"):
                if a not in ok_flags and not a.startswith(
                    ("--porcelain=", "-u", "--untracked-files=")
                ):
                    return False
            elif not _is_allowed_read_path(tok):
                return False
        return True

    if subcmd in ("diff", "log", "show"):
        ok_bool = {
            "--stat",
            "--numstat",
            "--shortstat",
            "--name-only",
            "--name-status",
            "--cached",
            "--staged",
            "--oneline",
            "--graph",
            "--decorate",
            "--all",
            "--no-patch",
            "-s",
            "-p",
            "--patch",
            "--no-ext-diff",
            "--no-textconv",
            "--summary",
            "--compact-summary",
            "--color=never",
            "--reverse",
            "--first-parent",
            "--merges",
            "--no-merges",
        }
        ok_val = {
            "-n",
            "--max-count",
            "--since",
            "--until",
            "--author",
            "--grep",
            "-U",
            "--unified",
            "--format",
            "--pretty",
            "-S",
            "-G",
        }
        j = 0
        after_dd = False
        while j < len(rest):
            tok = rest[j]
            a = tok.text
            if a == "--":
                after_dd = True
                j += 1
                continue
            if not after_dd and a.startswith("-"):
                if a in ok_bool or re.fullmatch(r"-\d+", a):
                    j += 1
                    continue
                if "=" in a:
                    fl, val = a.split("=", 1)
                    if fl not in ok_val or _is_sensitive_path(val):
                        return False
                    j += 1
                    continue
                if a in ok_val:
                    if j + 1 >= len(rest) or _is_sensitive_path(rest[j + 1].text):
                        return False
                    j += 2
                    continue
                # Blocks --output, --out*, --no-index, --ext-diff, --textconv
                return False
            else:
                if after_dd:
                    if not _is_allowed_read_path(tok):
                        return False
                elif _is_sensitive_path(a):
                    return False
                j += 1
        return True

    if subcmd == "branch":
        ok_flags = {
            "-a",
            "--all",
            "-r",
            "--remotes",
            "-v",
            "-vv",
            "--list",
            "--show-current",
            "--merged",
            "--no-merged",
        }
        return all(t.text in ok_flags for t in rest)
    if subcmd == "rev-parse":
        ok_flags = {
            "--abbrev-ref",
            "--short",
            "--show-toplevel",
            "--is-inside-work-tree",
            "--verify",
            "HEAD",
        }
        return all(
            (t.text in ok_flags) or (not t.text.startswith("-") and not _is_sensitive_path(t.text))
            for t in rest
        )
    if subcmd == "ls-files":
        ok_flags = {"-m", "--modified", "-o", "--others", "--exclude-standard", "-c", "--cached"}
        return all(
            (t.text in ok_flags) or (not t.text.startswith("-") and _is_allowed_read_path(t))
            for t in rest
        )
    if subcmd == "remote":
        return [t.text for t in rest] in ([], ["-v"], ["--verbose"])
    if subcmd == "tag":
        return [t.text for t in rest] in ([], ["-l"], ["--list"])
    return False


def _validate_jq(args: list[Token]) -> bool:
    ok_bool = {
        "-r",
        "--raw-output",
        "-c",
        "--compact-output",
        "-e",
        "--exit-status",
        "-s",
        "--slurp",
        "-S",
        "--sort-keys",
        "-M",
        "--monochrome-output",
        "-n",
        "--null-input",
        "-R",
        "--raw-input",
        "--tab",
        "-j",
        "--join-output",
    }
    ok_val2 = {"--arg", "--argjson"}
    i = 0
    seen_filter = False
    while i < len(args):
        tok = args[i]
        a = tok.text
        if not seen_filter and a.startswith("-"):
            if a in ok_bool:
                i += 1
            elif a in ok_val2:
                if i + 2 >= len(args):
                    return False
                i += 3
            else:
                # Blocks -f, --from-file, --rawfile, --slurpfile, --argfile, -L
                return False
        else:
            if not seen_filter:
                seen_filter = True
            elif not _is_allowed_read_path(tok):
                return False
            i += 1
    return seen_filter


def _validate_find(args: list[Token]) -> bool:
    ok_bool = {"-print", "-print0", "-not", "!", "-a", "-and", "-o", "-or"}
    ok_val = {"-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth"}
    i = 0
    while i < len(args):
        tok = args[i]
        a = tok.text
        if a.startswith("-"):
            if a in ok_bool:
                i += 1
            elif a in ok_val:
                if i + 1 >= len(args) or _is_sensitive_path(args[i + 1].text):
                    return False
                i += 2
            else:
                # Blocks -exec, -execdir, -ok, -okdir, -delete, -fprintf, -fprint, -fls
                return False
        else:
            if not _is_allowed_read_path(tok):
                return False
            i += 1
    return True


def _validate_sort(args: list[Token]) -> bool:
    ok_bool = {
        "-r",
        "-n",
        "-u",
        "-h",
        "-V",
        "-f",
        "-b",
        "-i",
        "-s",
        "-g",
        "-M",
        "--reverse",
        "--numeric-sort",
        "--unique",
        "--human-numeric-sort",
        "--version-sort",
    }
    ok_val = {"-k", "-t", "--key", "--field-separator"}
    i = 0
    while i < len(args):
        tok = args[i]
        a = tok.text
        if a.startswith("-"):
            if a in ok_bool or re.fullmatch(r"-[rnuhVfbisgM]+", a):
                i += 1
            elif a in ok_val:
                if i + 1 >= len(args):
                    return False
                i += 2
            else:
                # Blocks -o, --output, --compress-program, --files0-from, -S
                return False
        else:
            if not _is_allowed_read_path(tok):
                return False
            i += 1
    return True


def _validate_rg_or_grep(cmd_name: str, args: list[Token]) -> bool:
    if cmd_name == "rg":
        ok_bool = {
            "-i",
            "--ignore-case",
            "-n",
            "--line-number",
            "-l",
            "--files-with-matches",
            "-c",
            "--count",
            "-v",
            "--invert-match",
            "-F",
            "--fixed-strings",
            "-w",
            "--word-regexp",
            "-S",
            "--smart-case",
            "--files",
            "--hidden",
            "--no-heading",
            "--color=never",
            "-H",
            "--with-filename",
            "-o",
            "--only-matching",
        }
        ok_val = {
            "-g",
            "--glob",
            "-t",
            "--type",
            "-A",
            "-B",
            "-C",
            "-m",
            "--max-count",
            "-e",
            "--regexp",
            "--max-depth",
        }
    else:
        ok_bool = {
            "-i",
            "-n",
            "-l",
            "-c",
            "-v",
            "-F",
            "-E",
            "-w",
            "-r",
            "-R",
            "-q",
            "-s",
            "-h",
            "-H",
            "-o",
            "--ignore-case",
            "--line-number",
            "--extended-regexp",
            "--fixed-strings",
            "--invert-match",
            "--color=never",
        }
        ok_val = {"-A", "-B", "-C", "-m", "-e", "--include", "--exclude", "--exclude-dir"}

    i = 0
    after_dd = False
    explicit_pattern = False
    seen_positional_pattern = False
    while i < len(args):
        tok = args[i]
        a = tok.text
        if a == "--":
            after_dd = True
            i += 1
            continue
        if not after_dd and a.startswith("-"):
            if a in ok_bool or (cmd_name == "grep" and re.fullmatch(r"-[inlcFvEwrRqshHo]+", a)):
                i += 1
            elif "=" in a:
                fl, val = a.split("=", 1)
                if fl not in ok_val or _is_sensitive_path(val):
                    return False
                if fl in ("-e", "--regexp"):
                    explicit_pattern = True
                i += 1
            elif a in ok_val:
                if i + 1 >= len(args) or _is_sensitive_path(args[i + 1].text):
                    return False
                if a in ("-e", "--regexp"):
                    explicit_pattern = True
                i += 2
            else:
                # Blocks rg --pre, --hostname-bin, grep -f
                return False
        else:
            if not explicit_pattern and not seen_positional_pattern:
                if _is_sensitive_path(a):
                    return False
                seen_positional_pattern = True
            elif not _is_allowed_read_path(tok):
                return False
            i += 1
    return True


def _validate_sed(args: list[Token]) -> bool:
    """Allow ONLY `sed -n '<N>[,<M>]p' [file]` (strict line-range print; no e/w/i/f)."""
    if len(args) not in (2, 3) or args[0].text != "-n":
        return False
    if not re.fullmatch(r"\d+(,\d+)?p", args[1].text):
        return False
    return not (len(args) == 3 and not _is_allowed_read_path(args[2]))


_SIMPLE_READ_CMDS: dict[str, tuple[set[str], set[str]]] = {
    "ls": (
        {
            "-l",
            "-a",
            "-la",
            "-al",
            "-lah",
            "-lh",
            "-1",
            "-R",
            "-t",
            "-r",
            "-d",
            "-h",
            "--all",
            "--color=never",
        },
        set(),
    ),
    "cat": ({"-n", "-b", "-A", "-E", "-T", "-s"}, set()),
    "head": ({"-q", "-v"}, {"-n", "-c"}),
    "tail": ({"-q", "-v"}, {"-n", "-c"}),  # no -f / --follow
    "wc": ({"-l", "-w", "-c", "-m", "-L"}, set()),
    "file": ({"-b", "-i", "--brief", "--mime-type"}, set()),
    "stat": (set(), {"-c", "--format"}),
    "uniq": ({"-c", "-d", "-u", "-i"}, set()),
    "cut": ({"-s"}, {"-d", "-f", "-c", "-b"}),
    "tr": ({"-d", "-s", "-c"}, set()),
    "diff": ({"-u", "-q", "-r", "-w", "-b", "-B", "--brief", "--unified"}, {"-U"}),
    "tree": ({"-a", "-d", "-f", "--noreport"}, {"-L", "-I"}),
    "du": ({"-s", "-h", "-sh", "-k", "-m", "-c"}, {"-d", "--max-depth"}),
    "df": ({"-h", "-T", "-P"}, set()),
    "basename": (set(), set()),
    "dirname": (set(), set()),
}


def _validate_simple_read(name: str, args: list[Token]) -> bool:
    ok_bool, ok_val = _SIMPLE_READ_CMDS[name]
    i = 0
    while i < len(args):
        tok = args[i]
        a = tok.text
        if a.startswith("-"):
            if (
                a in ok_bool
                or name in ("head", "tail")
                and re.fullmatch(r"-\d+", a)
                or name == "ls"
                and re.fullmatch(r"-[lahtrRd1S]+", a)
                or name == "wc"
                and re.fullmatch(r"-[lwcmL]+", a)
                or name == "uniq"
                and re.fullmatch(r"-[cdui]+", a)
            ):
                i += 1
            elif a in ok_val:
                if i + 1 >= len(args) or _is_sensitive_path(args[i + 1].text):
                    return False
                i += 2
            elif name in ("cut", "head", "tail") and len(a) > 2 and a[:2] in ok_val:
                i += 1
            else:
                return False
        else:
            if name not in ("tr", "basename", "dirname") and not _is_allowed_read_path(tok):
                return False
            if _is_sensitive_path(a):
                return False
            i += 1
    return True


def _validate_segment(seg: list[Token]) -> bool:
    if not seg:
        return False
    while len(seg) > 1 and seg[-1].text in _SAFE_STDERR_REDIRECTS and seg[-1].quoted == "":
        seg = seg[:-1]
    if any(t.text in _SAFE_STDERR_REDIRECTS and t.quoted == "" for t in seg):
        return False

    cmd_tok = seg[0]
    if cmd_tok.quoted != "" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", cmd_tok.text):
        return False

    name, args = cmd_tok.text, seg[1:]
    if name == "cd":
        return len(args) == 1 and _is_safe_workspace_dir(args[0].text)
    if name in ("pwd", "whoami", "true"):
        return len(args) == 0
    if name == "date":
        return all(
            (a.text in ("-u", "--utc", "-I", "--iso-8601") or a.text.startswith("+")) for a in args
        )
    if name == "which":
        return len(args) >= 1 and all(re.fullmatch(r"[A-Za-z0-9._-]+", a.text) for a in args)
    if name == "echo":
        return all(not _is_sensitive_path(a.text) for a in args)
    if name == "kubectl":
        return _validate_kubectl(args)
    if name == "git":
        return _validate_git(args)
    if name == "jq":
        return _validate_jq(args)
    if name == "find":
        return _validate_find(args)
    if name == "sort":
        return _validate_sort(args)
    if name in ("rg", "grep"):
        return _validate_rg_or_grep(name, args)
    if name == "sed":
        return _validate_sed(args)
    if name in _SIMPLE_READ_CMDS:
        return _validate_simple_read(name, args)
    # prom-query and loki-query are intentionally omitted until their wrapper
    # scripts in the container image are audited; prefer mcp__prometheus-* and mcp__loki__*.
    return False


def is_safe_read_only_bash(command: str) -> bool:
    """Return True iff `command` stays strictly within the allowlisted read-only POSIX subset."""
    tokens = tokenize_strict_posix(command)
    if not tokens:
        return False
    segments: list[list[Token]] = []
    cur: list[Token] = []
    for tok in tokens:
        if tok.is_op:
            if not cur:
                return False
            segments.append(cur)
            cur = []
        else:
            cur.append(tok)
    if not cur or len(segments) + 1 > _MAX_SEGMENTS:
        return False
    segments.append(cur)
    return all(_validate_segment(seg) for seg in segments)
