# Upstream sync 2026-12-29 — what landed, and what is left

Fork `main` (`e78d5fbb`) merged `turnstonelabs/turnstone:main`
(`a59920be`) with `--no-ff`. 36 upstream commits, 81 files, ~6.1k insertions
(the fork's merge-base with upstream is `3f3adc8c`, so the window is
`3f3adc8c..a59920be`; the 81 files / ~6.1k lines are the merge diff
`e78d5fbb..ec1926ef` minus the two `fpm/` files this PR adds).
This branch is `turnstone/sync-upstream-2026-12-29`.

## What the merge brought in

Upstream's window is the credential-redaction and approval-question hardening
series, plus the conversation-turn semantics work:

| Area | Upstream commits | Effect |
| --- | --- | --- |
| Output guard / redaction | `5e8b88e2`, `95d21a58`, `80294f29`, `1bf1992a`, `71fcf006`, `a59920be` | A credential split by a result cut is redacted; a stored error keeps its reason; a value that is a credential by name is redacted; a user pattern no longer undoes other redactions |
| Approval questions | `93e0ff63`, `1da0b693`, `3d152598`, `2bcbab88`, `9b4bd096`, `32dbda37`, `bd72ae2f`, `534dc43e`, `0b465b39` | A question shows commands/values/tasks whole and warns when redaction hides part of a call; Slack and Discord show header **and** text; only a clear yes at the question approves; an unanswered question is not a "no" |
| Session / compaction | `3940b1a3`, `0369bb49`, `4fbabd46`, `0daed24f` | A long run keeps the user's request word for word across compactions; a summary keeps the times that matter; a compaction mid-turn goes on without speaking for the user; the user's messages stay in the order they were sent |
| Turn time | `8e7f636b`, `turnstone/core/turn_clock.py`, `TurnTime` in `turnstone/core/trajectory.py` | The prompt holds the workstream's start time (not the hour it was composed), so the prompt cache survives; a turn carries when it arrived; requests render the stored text |
| Tool-call ids | `ce36d9f0` | A server-repeated tool call id counts on |
| Model limits | `3cdb4689`, `729ec8f1`, `55c7ebb9` | Framework calls take the model's reply limit; capability rows for Opus 5.6 / Sonnet 5.6 / Fable 5.2 / Mythos 5.x; TLS failures in Add Model |
| Guarded web fetch | `e8e934db`, `8cca5196` | The guarded fetch refuses a redirect to another scheme (only http/https reach the transport) and asks httpcore2 which port it will dial |
| Task agents | `3ef9fb20` | A task agent asks before it fetches or searches the web, as the main loop does |
| Approval judge | `ba8524c8`, `7984828e` | The judge reads from the user's message, not from the last notice; a reload shows the judge's verdict, also from a quick judge |
| Channels | `72ebcf83` | Long answers with code arrive whole in Discord and Slack (the closing/reopening fences count toward the length) |
| Coordinator | `aa51412b`, `d5c07e14` | Stop and Close act at once on a waiting coordinator; a child that did not finish is said so |
| SDK | `f86147b4` | `send_and_wait` returns when its turn is over |
| Tests | `968315cd` | Side effects lifted out of asserts |
| Docs | `aca0131d` | Stable branches are historical artifacts, changed only as funded work |
| CI | `3834b9c5` | `pillow>=13.0` floor, `CVE-2026-137940` audit ignore replacing the retired `PYSEC-2025-183` suppression |

That is all 36 commits in the window (`3f3adc8c..a59920be`). Note that
`3834b9c5`'s `ci.yml`/`pyproject.toml`/`uv.lock` content was already
identical in fork `main` (brought in by the previous sync `ed412e78`), so it
adds no net diff here even though the commit object is new to the fork's
ancestry; likewise `968315cd` and `8cca5196` add no content the fork main did
not already have.

No schema migration was added (only comments changed in `_schema.py`), no
settings key was added, and the package version is still `1.9.5` — so the ops
image tag still resolves to the upstream base image.

## Conflicts resolved (6 files)

All resolved by taking upstream's side, because each conflict was upstream
rewriting fork-identical text:

- `turnstone/core/trajectory.py` — `TurnMeta` docstring.
- `turnstone/core/session.py` — 3 hunks in the compaction "what the user
  said" carry block; upstream `3940b1a3` rewrote it (quotes the summary's
  own recollection, honours comments and refusals).
- `tests/test_compaction_resume.py`, `tests/test_compaction_timeline.py` —
  upstream's matching test updates for that commit.
- `docs/architecture.md`, `CHANGELOG.md` — upstream's newer text and the new
  `[2026-12-28]` release section.

One silent auto-merge loss was found and fixed by hand:
`import re` was dropped from `turnstone/channels/slack/bot.py` (both sides had
it; the surrounding import block changed on both). `ruff check` caught it
(`F821 Undefined name re`). The fork's Slack code and upstream's new preview
helper both need it.

Fork divergence verified intact after the merge (see `fpm/DIVERGENCE.md`):
`bash:read_only` / `write_file:sensitive` labels and `bash_readonly.py`, LiteLLM
model discovery + context windows, Slack auto-link/alert channels, the `fpm/`
ops layer, `searxng/limiter.toml` in the wheel, and `.github/CODEOWNERS`.

## Verification done in this branch (pod, not CI)

- `pytest tests/test_compaction_resume.py tests/test_compaction_timeline.py
  tests/test_compaction_request.py tests/test_trajectory.py` → 146 passed
- `pytest tests/test_bash_readonly.py tests/test_bash_readonly_wiring.py
  tests/test_fpm_security_invariants.py tests/test_judge.py
  tests/test_output_guard_judge.py` → 388 passed
- `pytest tests/test_output_guard.py tests/test_perception.py
  tests/test_session.py tests/test_providers.py
  tests/test_model_registry.py tests/test_model_probe.py` → 1995 passed
- `pytest tests/test_channel_slack.py` → 125 passed **only with the pod's
  Kubernetes service-link env vars unset** (see next section)
- `ruff check turnstone tests` → clean; `ruff format --check` → clean
- `mypy turnstone` → no issues in 319 source files
- `python -m compileall turnstone tests` → clean
- `uv lock --check` → resolved, exit 0

The **full suite did not complete in this pod** — it was running past 26 %
when the session stopped it. Run it in CI.

## What still needs to be done

1. **CI is the gate, and all 9 checks passed on `ec1926ef` (2026-12-29
   14:58 PST)**: `test (3.13)`, `test (3.14)`, `test-postgres`, `typecheck`,
   `lint`, `wheel-completeness`, `lock-check`, `security`, `security-ts` —
   PR `mergeable_state: clean`. The pod cannot substitute for them; if a
   re-run fails, treat that as a real signal.
2. **Known pod-only failures, not merge defects.** `tests/test_channel_slack.py`
   `TestChannelCLI` fails here because the pod has Kubernetes service-link env
   vars (`TURNSTONE_CHANNEL_PORT=tcp://10.48.51.180:8091`) and
   `turnstone/channels/cli.py` reads it with
   `int(os.environ.get("TURNSTONE_CHANNEL_PORT", "8091"))`.
   Clean upstream fails the same tests in this pod, and all 125 fork tests
   pass once those vars are unset (verified: 4 failed / 121 passed with the var
   set, 125 passed without). If CI ever shows this, it is runners'
   environment, not the merge.
3. **`[2026-12-28]` CHANGELOG section came from upstream** — confirm no fork
   entry was lost. The fork had no CHANGELOG edits in this window (HEAD side of
   the conflict was empty), so nothing was dropped (`git diff e78d5fbb
   ec1926ef -- CHANGELOG.md` removes zero lines).
4. **`turnstone/model-metadata-probe` (`79b96034`) is on `origin` and draft
   PR #4 was closed on 2026-12-29** — nothing is left to do for this sync. It
   is a separate PR candidate against upstream (based on upstream `72ebcf83`,
   not on the fork's `main`).
5. **Two upstream behavior changes that touch fork policy — both reviewed
   and cleared (2026-12-29):**
   - `32dbda37` — only a clear "yes" typed *at the question* approves a tool
     call (`cli.py` now parses with `partition(",")` and accepts exactly
     `y`/`yes`/`a`/`always`, plus a 0.5 s tty drain). The fork's
     `bash:read_only` auto-approval path never asks, so it is untouched;
     the lmg-labs01 `tool-policies.json` has no dependency on the old
     first-word parse.
   - `CVE-2026-137940` audit ignore — correctly scoped: the only ImageMath
     expression (`turnstone/core/avatars.py::_to_8_bit_grey`) is
     `(a["i"] != key) * 255`, no `/` or `%`, so the INT32_MIN divisibility
     crash does not apply; pillow is locked at 13.0.0.
   - `fpm/bin/loki-query` still passes `--password` on the command line (the
     open security item from the previous handoff). Unchanged by this sync;
     fix in a separate PR.
6. **Stale remote branches** `turnstone/merge-upstream-2026-12-28` and
   `turnstone/sync-upstream-2026-12-28` are superseded by this branch — delete
   them deliberately, do not merge.
7. **After merge:** the ops image publishes from `main` CI
   (`fpm-turnstone-ops.yml`), then deploy the new image digest.

## How to reproduce the checks in this pod

```sh
cd /workspace/turnstone
env -u TURNSTONE_CHANNEL_PORT \
    -u TURNSTONE_CHANNEL_PORT_8091_TCP -u TURNSTONE_CHANNEL_PORT_8091_TCP_PORT \
    -u TURNSTONE_CHANNEL_PORT_8091_TCP_PROTO -u TURNSTONE_CHANNEL_PORT_8091_TCP_ADDR \
    /workspace/upstream-turnstone/.venv/bin/python -m pytest tests/ \
      -m "not live and not e2e_recovery" -q
```