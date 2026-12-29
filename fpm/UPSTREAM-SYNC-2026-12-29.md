# Upstream sync 2026-12-29 — what landed, and what is left

Fork `main` (`e78d5fbb`) merged `turnstonelabs/turnstone:main`
(`a59920be`) with `--no-ff`. 18 upstream commits, 81 files, ~6.1k insertions.
This branch is `turnstone/sync-upstream-2026-12-29`.

## What the merge brought in

Upstream's window is the credential-redaction and approval-question hardening
series, plus the conversation-turn semantics work:

| Area | Upstream commits | Effect |
| --- | --- | --- |
| Output guard / redaction | `5e8b88e2`, `95d21a58`, `80294f29`, `1bf1992a`, `71fcf006`, `a59920be` | A credential split by a result cut is redacted; a stored error keeps its reason; a value that is a credential by name is redacted; a user pattern no longer undoes other redactions |
| Approval questions | `93e0ff63`, `1da0b693`, `3d152598`, `2bcbab88`, `9b4bd096`, `32dbda37`, `bd72ae2f`, `534dc43e`, `0b465b39`, `7984828e` | A question shows commands/values/tasks whole and warns when redaction hides part of a call; Slack and Discord show header **and** text; only a clear yes at the question approves; an unanswered question is not a "no" |
| Session / compaction | `3940b1a3` | A long run keeps the user's request word for word across compactions |
| Turn time | `turnstone/core/turn_clock.py`, `TurnTime` | A turn carries when it arrived; requests render the stored text |
| Tool-call ids | `ce36d9f0` | A server-repeated tool call id counts on |
| Model limits | `3cdb4689`, `729ec8f1`, `55c7ebb9` | Framework calls take the model's reply limit; capability rows; TLS failures in Add Model |
| CI | `ci.yml` | `pillow>=13.0` floor, `CVE-2026-137940` audit ignore replacing the retired `PYSEC-2025-183` suppression |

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

1. **Let CI run.** The PR's checks are the gate: `test (3.13)`, `test (3.14)`,
   `typecheck`, `lint`, `test-postgres`, `wheel-completeness`, `lock-check`,
   `security`, `security-ts`. The pod cannot substitute for them.
2. **Known pod-only failures, not merge defects.** `tests/test_channel_slack.py`
   `TestChannelCLI` fails here because the pod has Kubernetes service-link env
   vars (`TURNSTONE_CHANNEL_PORT=tcp://10.48.51.180:8091`) and
   `turnstone/channels/cli.py` does `int(os.environ["TURNSTONE_CHANNEL_PORT"])`.
   Clean upstream fails the same two tests in this pod, and all 125 fork tests
   pass once those vars are unset. If CI ever shows this, it is runners'
   environment, not the merge.
3. **`[2026-12-28]` CHANGELOG section came from upstream** — confirm no fork
   entry was lost. The fork had no CHANGELOG edits in this window (HEAD side of
   the conflict was empty), so nothing was dropped.
4. **The model-metadata branch in `/workspace/upstream-turnstone` is still
   unpushed** (`turnstone/model-metadata-probe`, `79b96034`). It is a separate
   PR against upstream, unrelated to this sync.
5. **Review the two upstream behavior changes that touch fork policy.**
   - `32dbda37` — only a clear "yes" typed *at the question* approves a tool
     call. The fork's `bash:read_only` auto-approval path is untouched
     (it never asks), but confirm the deploy config's approval policy still
     means what you want.
   - `fpm/bin/loki-query` still passes `--password` on the command line (the
     open security item from the previous handoff). Unchanged by this sync.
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