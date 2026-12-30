# Turnstone fork divergence

This is the authoritative inventory of intentional differences between
`fpm-git/turnstone:main` and `turnstonelabs/turnstone:main`. Update this file in
the same PR as any change to a listed item.

| Area | Files | Purpose | Exit strategy |
| --- | --- | --- | --- |
| Read-only Bash policy | `turnstone/core/bash_readonly.py`, `turnstone/core/judge.py`, `turnstone/core/session.py` | Deterministic fail-closed command and path allowlist with `bash:read_only` approval labels | Upstream the parser; retain only deployment policy afterward |
| Sensitive writes | `turnstone/core/session.py` | Emit `write_file:sensitive` for paths requiring explicit approval | Upstream or retain as a thin hook |
| LiteLLM discovery | `turnstone/core/model_registry.py` | Discover wildcard model IDs and context-window metadata from a LiteLLM gateway | Upstream the provider behavior |
| Slack operations | `turnstone/channels/slack/` | Auto-link users and create workstreams for configured alert channels | Convert to supported configuration or upstream |
| Ops image | `fpm/`, `.github/workflows/fpm-turnstone-ops.yml` | Add operational CLIs (stock `gh`/`git`, no GitHub token wrappers - see Retired), the `prom-query`/`loki-query` wrappers, and publish the derivative image | Permanent deployment layer |
| Upstream synchronization | Manual `turnstone/` PR | Keep fork updates reviewable without granting a bot workflow-write access | Reconsider automation only when a dedicated maintained identity is available |

## Retired fork workarounds

Do not reintroduce these during an upstream merge:

- custom `auto_approve: false` entries for `web_fetch` and `web_search`;
- the `_PinnedBackend(equivalent_port=...)` port workaround;
- the additional Unicode lookalike range in `fence.py`;
- `_MID_STREAM_RETRIES = 1`;
- the PyJWT `PYSEC-2025-183` audit suppression;
- the `fpm/bin/gh` / `fpm/bin/git` GitHub token wrappers (gh-bin rename +
  `/run/turnstone-github/token` PAT read + `gh auth git-credential` helper
  injection), removed 2026-12-30: GitHub access is the typed `github` MCP
  (`mcp__github__*`) and the workload's `credential.helper` env; the image
  ships stock `gh`/`git`.

## Merge procedure

1. Start from current fork `main` on a `turnstone/` branch and merge upstream
   `main` with `--no-ff`.
2. Resolve each conflict by preserving the active item above or adopting a
   verified upstream replacement, never by selecting an entire file blindly.
3. Run the focused tests for the affected divergence plus the complete CI
   matrix.
4. Update this inventory and `fpm/README.md`.
5. Merge with a merge commit so upstream ancestry remains available to future
   synchronizations.

## Sync log

| Fork PR branch | Upstream `main` merged | Notes |
| --- | --- | --- |
| `turnstone/sync-upstream-2026-12-29` | `a59920be` | Approval-question + redaction hardening; `import re` restored in `slack/bot.py`; see `fpm/UPSTREAM-SYNC-2026-12-29.md` |
