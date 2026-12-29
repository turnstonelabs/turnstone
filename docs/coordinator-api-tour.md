# Coordinator API tour

Turnstone's **coordinator workstream** is a session hosted on the
console whose job is to orchestrate other workstreams.  It runs an LLM
that can spawn child workstreams on any node, watch their progress,
wait for them to finish, steer them mid-flight, and tear them down.
This doc walks the full lifecycle — one request, one response, and the
relevant SSE events at each step.

Aimed at integrators driving a coordinator from a custom UI or SDK
without reverse-engineering the built-in console page.  The shapes
here match the live OpenAPI spec served at `/openapi.json` and
rendered at `/docs` on every `turnstone-console` process.  Every
step references the operation id from that spec so doc updates track
schema changes.

> **Auth throughout.**  Every endpoint below sits behind bearer-token
> auth and the `admin.coordinator` permission.  A session-scoped JWT
> is minted per login (see [docs/oidc.md](oidc.md) / [docs/security.md](security.md));
> a service token may call the read paths but destructive governance
> paths (`/restrict`, `/close_all_children`) require
> the explicit `admin.coordinator` grant — a service-token owner
> match isn't enough.

---

## The 9 steps

> **URL convergence (1.5.0).** Pre-1.5 coord-only endpoints lived
> under `/v1/api/coordinator/...`. The Stage 2 verb-shape lift
> consolidated coord and interactive onto the unified
> `/v1/api/workstreams/{ws_id}/<verb>` tree; coord still distinguishes
> itself via the `kind=coordinator` row classifier rather than a
> separate URL space. The endpoints below reflect the post-lift
> surface served by `turnstone-console`.

| # | Action                       | Operation                                                   |
|---|------------------------------|-------------------------------------------------------------|
| 1 | Create                       | `POST /v1/api/workstreams/new`                              |
| 2 | Bootstrap history + subscribe | `GET .../history`, then `GET .../events` (SSE)             |
| 3 | Send a user message          | `POST /v1/api/workstreams/{ws_id}/send`                     |
| 4 | Inspect children             | `GET /v1/api/workstreams/{ws_id}/children`                  |
| 5 | Inspect one workstream       | `GET /v1/api/cluster/ws/{ws_id}/detail`                     |
| 6 | Wait for fan-out             | model-side tool `wait_for_workstream`                       |
| 7 | Govern                       | `POST /v1/api/workstreams/{ws_id}/trust`                    |
|   |                              | `POST /v1/api/workstreams/{ws_id}/restrict`                 |
|   |                              | `POST /v1/api/workstreams/{ws_id}/close_all_children`       |
| 8 | Approve / cancel             | `POST /v1/api/workstreams/{ws_id}/approve`                  |
|   |                              | `POST /v1/api/workstreams/{ws_id}/cancel`                   |
| 9 | Close                        | `POST /v1/api/workstreams/{ws_id}/close`                    |

Refer to `/openapi.json` (Swagger UI at `/docs`) on any
`turnstone-console` process for the authoritative operation ids and
schemas. Coordinator-only verbs (`/children`, `/trust`, `/restrict`,
`/close_all_children`) 404 against `kind=interactive`
rows; the shared verbs (`/send`, `/approve`, `/cancel`, `/events`,
`/history`, `/open`, `/close`, etc.) work on both kinds.

---

## 1. Create a coordinator

```http
POST /v1/api/workstreams/new
Content-Type: application/json
Authorization: Bearer <token>

{
  "name": "release-coord",
  "skill": "engineer-orchestrator",
  "initial_message": "audit /auth for CSRF handling across all active routes"
}
```

```http
HTTP/1.1 201 Created
Content-Type: application/json

{"ws_id": "a1b2c3d4e5f6...", "name": "release-coord"}
```

All three body fields are optional — an empty body still creates a
coordinator with an auto-generated name and no initial message.
Returns **503** with `"code": "model_not_loaded"` when the coordinator's
model isn't loaded: `coordinator.model_alias`, else `model.default_alias`,
else the console's `[model].default`. No other model is used; see
[`coordinator.model_alias`](settings.md) to set one.

**SSE implication:** the `ws_created` event fires on the cluster-wide
stream (`/v1/api/cluster/events`) once the row is committed.  Per-ws
subscribers (step 2) see the session warm up as token traffic starts.

---

## 2. Bootstrap history, then subscribe to the event stream

Read and render history before opening the initial stream:

```http
GET /v1/api/workstreams/{ws_id}/history?limit=100 HTTP/1.1
Authorization: Bearer <token>
```

For a loaded coordinator, `messages` is the requested tail of one total
accepted conversation-row prefix: user, assistant, tool, and system rows,
including projected compaction checkpoints and cancellation-generated markers.
The response's optional `cursor` and `handoff_token` belong to that exact
render. Pass both once on the initial stream URL:

```http
GET /v1/api/workstreams/{ws_id}/events?last_event_id={cursor}&history_token={handoff_token}&user_turn=1&tool_turn=1 HTTP/1.1
Accept: text/event-stream
Authorization: Bearer <token>
```

Omit either query parameter when its history field is `null`. A handoff token
is opaque and process-local: do not parse, persist, or reuse it. Admission of a
later conversation row changes the token; durable acknowledgement does not. If
history returns `503 {"error":"History temporarily unavailable"}`, the response
is not authoritative: retain the current transcript, do not open a tokenless
replacement stream, and retry the read.

One persistent SSE connection per browser tab / SDK caller — the
console fans each event out to every listener queue (cap 500 events
per queue, put_nowait drop on overflow).  Events come in flat JSON
with a `type` field.  The recurring shapes a UI has to handle:

| `type`              | Emitted when                                                                               | Payload highlights |
|---------------------|--------------------------------------------------------------------------------------------|--------------------|
| `thinking_start` / `thinking_stop` | Model has entered / exited a reasoning block                                | — |
| `reasoning`         | Reasoning-token stream chunk (when the model exposes it)                                   | `text` |
| `content`           | Assistant-content stream chunk                                                             | `text` |
| `stream_end`        | End of a single provider stream                                                            | — |
| `tool_result`       | A tool call completed; capable panes also receive the accepted-history replacement          | `call_id`, `name`, `output`, `is_error?`, `accepted?`, `_event_id?`, `preview?`, `effect_status?` |
| `tool_output_chunk` | Streaming tool output (e.g. long bash command)                                             | `call_id`, `chunk` |
| `approve_request`   | One approval cycle needs operator action; several cycles may coexist                       | `cycle_id`, `items: [{call_id, header, preview, func_name, approval_label, needs_approval, arguments}]` |
| `approval_resolved` | One identified approval cycle was answered                                                 | `cycle_id`, `call_ids`, `approved`, `feedback`, `always` |
| `state_change`      | Worker-thread state transition (also re-emitted with the current state on every fresh subscribe so refresh-mid-stream restores composer mode) | `state` ∈ `running`, `thinking`, `attention`, `evaluation`, `idle`, `error` |
| `in_progress_snapshot` | One-shot replay of the in-progress turn's content + reasoning when this client connects mid-stream                              | `content`, `reasoning` |
| `status`            | Token usage + context-window snapshot (fires on every streaming tick)                      | `prompt_tokens`, `completion_tokens`, `total_tokens`, `context_window`, `pct`, `effort`, `cache_creation_tokens`, `cache_read_tokens` |
| `rename`            | Session's display name changed                                                             | `name` |
| `intent_verdict`    | Intent judge produced a verdict on a pending tool call                                     | `risk_level`, `recommendation`, `reasons` |
| `output_warning`    | Output guard flagged a tool result                                                         | `call_id`, `risk_level`, `flags` |
| `child_ws_created`  | A direct child of this coord was just created (fan-out from the cluster bus)              | `child_ws_id`, `node_id`, `name`, `parent_ws_id` (`ws_id` in the envelope is always the coord's own id) |
| `child_ws_state`    | A direct child transitioned state                                                          | `child_ws_id`, `state` |
| `child_ws_closed`   | A direct child closed                                                                      | `child_ws_id` |
| `child_ws_rename`   | A direct child's name changed                                                              | `child_ws_id`, `name` |
| `wait_started` / `wait_progress` / `wait_ended` | `wait_for_workstream` tool lifecycle (see §6)                  | `call_id`, `ws_ids`, `elapsed`, `results`, `complete`, `interrupted`, `changed` |
| `batch_started` / `batch_ended` | `spawn_batch` / `close_all_children` tool lifecycle                            | `call_id`, `op`, `total`/`succeeded`/`denied`/`closed`/`failed`/`skipped` |
| `info` / `error`    | Operational messages                                                                       | `message` |
| `history_resync`    | The rendered history token no longer names the accepted row prefix                         | `ws_id`, `reason` |

**Reconnection contract:** a freshly-opened SSE connection receives
one `approve_request` snapshot for every unresolved approval cycle, keyed by
the same stable `cycle_id`, plus any in-flight `wait_*` / `batch_*`
indicator, the worker's current `state_change`, and an
`in_progress_snapshot` carrying any partial content / reasoning the
model has produced for the in-progress turn. A tab refresh mid-approval,
mid-tool-execution, or mid-stream therefore restores the composer mode and
partial assistant text without waiting for the response to complete.

A writer's `/events` on a coordinator that is not loaded but was live when
its console stopped resumes it first (it takes the owner lease and
announces the coordinator to dashboards), so a stream that dials back
after a console restart gets its session back. A closed coordinator, or a
caller with read scope only, gets 404; a refused resume answers 409 (lease
held elsewhere), 503 (history, settings or model unavailable) or 500 with
a correlation id.

`history_resync` is stronger than a numeric replay gap. The server closes that
stream; fetch and render `/history` again, then open a new stream with its new
cursor/token pair. The API and SDK expose these primitives but deliberately do
not choose a reconnect policy for callers.

---

## 3. Send the first user message

```http
POST /v1/api/workstreams/{ws_id}/send
Content-Type: application/json

{"message": "audit /auth for CSRF handling across all active routes"}
```

```http
HTTP/1.1 200 OK
{"status": "ok"}
```

The message is queued for the worker thread at its next tool-result
seam (so you can send follow-ups mid-conversation without corrupting
the in-progress turn).  On the SSE stream you'll see `state_change`
→ `thinking_start` → streaming `reasoning` / `content` / `tool_result`
events, finishing with `state_change → idle` or an
`approve_request` when the model invokes a gated tool.

---

## 4. Inspect direct children

```http
GET /v1/api/workstreams/{ws_id}/children HTTP/1.1
```

```json
{
  "items": [
    {"ws_id": "d4e5f6...", "name": "csrf-audit", "state": "running", "node_id": "gpu-3"},
    {"ws_id": "e1f2a3...", "name": "xss-audit",  "state": "idle",    "node_id": "gpu-1"}
  ],
  "truncated": false
}
```

The response key is `items`, not `children` — the endpoint shape
follows the cluster-wide workstream-list idiom rather than the
coordinator `list_workstreams` tool's (which uses `children`).
Rows include every state stored for the parent (`running`, `idle`,
`closed`, ...); the endpoint does not accept a state query param,
so clients should inspect each row's `state` field and filter
locally if they want to hide closed/deleted children.  Nested
coordinator rows are dropped server-side so only interactive
descendants appear.

---

## 5. Inspect one workstream (storage + live block + tail)

```http
GET /v1/api/cluster/ws/{ws_id}/detail?message_limit=20 HTTP/1.1
```

```json
{
  "persisted": { "ws_id": "...", "state": "running", "parent_ws_id": "...", "kind": "interactive", ... },
  "live":      { "state": "thinking", "tokens": 12843, "activity": "...", "pending_approval": null },
  "tail":      [ {"role": "assistant", "content": "...", "tokens": 128}, ... ]
}
```

Works for any workstream the caller has `admin.cluster.inspect` on,
not just children of a single coordinator — useful for a cluster
admin panel watching multiple coordinators at once.  `live` is
`null` when the owning node is unreachable or has dropped the row
from its dashboard cache; callers should degrade gracefully, not
treat it as an error.

For fan-out views, prefer
[`GET /v1/api/cluster/ws/live?ids=a,b,c`](bulk-endpoints.md) — it
collapses N per-row round-trips into one, returning the live block
for every id in a `{results, denied, truncated}` envelope.

---

## 6. Wait for fan-out (`wait_for_workstream`)

`wait_for_workstream` is a **model-side tool**, not an HTTP endpoint
— the coordinator's LLM invokes it with a list of child ws_ids, the
session's worker thread blocks inside the tool, and a sequence of
`wait_started` / `wait_progress` / `wait_ended` SSE events, each
carrying the call's `call_id`, lets an SSE listener follow the wait.
No console page renders them; the coordinator page shows the tool
row's summary line.

![wait_for_workstream sequence](diagrams/png/27-coordinator-wait-for-workstream.png)

Key properties:

- **Caps** — up to 32 ws_ids per call, up to 600 seconds per call.
  A coordinator that needs to wait on more children re-invokes the
  tool with a fresh timeout.
- **Modes** — `mode="any"` returns as soon as one child reaches a
  real terminal state (`idle` / `error` / `closed` / `deleted`);
  `mode="all"` waits for every polled child to reach a real
  terminal state.
- **Progress throttling** — the wait loop wakes on each child state
  change, each queued user message and a Stop or close, and at least
  every 2 s, but the SSE emission is diff-on-state-change plus a
  5-second heartbeat.  A quiet 600 s wait ticks about 300 times and
  emits about 100 progress events.
- **Unresolvable ids** — ws_ids are validated up front (exactly
  32 hex chars; copy them verbatim): a malformed id fails the call
  immediately with did-you-mean suggestions and a roster of the
  coord's children.  An id the caller doesn't own, a missing row, or
  a child hard-deleted mid-wait is reported as `state="not_found"`
  and aborts the wait on the tick that observes it (top-level
  `error` / `not_found` fields, the `children` roster when it can be
  read, `complete=false`) — the LLM should fix the id and re-issue,
  not conclude the child died.  Foreign and missing collapse into one
  shape, so the wait can't be used as an existence oracle.
- **Dispatched messages that haven't started** — a child just spawned
  with an initial message, or an idle child sent a message that started
  a fresh turn, stays `idle` in storage until the turn reports
  `thinking`, a few seconds later.  Until the child's stored state or
  token count changes, the wait reports it as `state="starting"`, which
  isn't terminal; after 120 s it reports `stalled`, and after 600 s it
  reads its stored state again.  Both carry `dispatch_age_s`, the whole
  seconds since the coordinator dispatched the message.  A batch that
  holds a `wait_for_workstream` runs its calls one at a time in order,
  so a send listed before the wait is recorded when the wait starts, and
  a read taken before the send read the child (an inspect beside it)
  can't end the report.  The first wait that sees a child stalled
  returns early with `complete=false` and lists it in a top-level
  `stalled` field; later waits neither end early on it nor list it.  A
  `since` entry compares such a child by its stored state and token
  count, so entering `starting` or `stalled` isn't a change.
  `inspect_workstream` reports the same states.  Neither is written to
  storage or the child's state events; the `wait_progress` /
  `wait_ended` events carry them only as part of the wait's results.
  The console's coordinator client keeps the record in memory, so a
  console restart drops it, and a send from elsewhere, a send the node
  defers behind a slash command, or a send to a child in `error` shows
  no `starting`.  The 600 s lapse bounds a report storage never shows
  ending: a turn that reports no token usage and whose `thinking` no
  wait reads, or a message cancelled from elsewhere before it started.
  A pre-send compaction (a resumed child already over its context
  window) runs after the message lands in the child's history but before
  its turn shows, so a long one can read `stalled`, and the tokens its
  summary spends can end `starting` a moment before the turn's
  `thinking` is stored.
- **Messages come with a completed wait** — `message` carries each
  finished child's answer only when the wait completes (or aborts on
  `not_found`).  A wait that times out or is interrupted returns states
  only, with `message` null for every child, so a coordinator that
  waits again never receives the same output twice.  A child that
  closed before the completing wait shows only the `closed` sentinel
  there; `inspect_workstream` still reads what it produced.
- **`idle` doesn't always mean finished** — a child that was stopped, or
  whose reply was cut at the model's length limit, by a content filter
  or by the model's provider, goes `idle` as well.  Beside its
  `message`, its entry then has an `outcome`: `did not finish`, or `may
  not have finished` when the child was asked to wrap up for a
  compaction and didn't go on, because its last words can be its answer
  or only an interim state.  No `outcome` means that nothing on record
  says it was stopped or cut off: read in the `message` whether the work
  is done.  With an `outcome`, `message` starts with `(this workstream
  did not finish: <why>)` and says whether the child had answered
  before, what it completed since then, which calls ended with an error,
  what had no effect and which outcomes are UNKNOWN, then its last
  words.  Some endings leave no trace, such as a Stop between two model
  requests, a reply that a content filter refused outright, or one that
  was cut inside a call before its first word, and the `<why>` is then
  only that the record ends without an answer.  The `message` of a child
  in `error` starts with its stored error and goes on the same way.
  `inspect_workstream` gives the `outcome` together with its `<why>`, or
  without it beside a `last_error`, which is the reason then.  When a
  child's record can't be read, the wait's `outcome` is `UNKNOWN`, and
  `inspect_workstream` returns an error.
- **Messages fit the room one tool result has** — a message comes
  whole when the result has room for it: the coordinator session fits
  the result when it adds it to the coordinator's context, against the
  room it grants then (after any compaction, and after the results
  before it in the same batch).  When the finished children's messages
  don't all fit, as many as fit stay whole, status texts first and then
  the smallest, so the fewest are cut, and the rest share what is left,
  each cut from the end and marked `truncated: true` with
  `message_chars`, the whole message's length.  Only messages are cut,
  so every child's entry and state survive whenever the result has
  room for them with every message cut to nothing (about 160 to 210
  characters a child, and up to 34 more for one that didn't finish).  A
  wait wider than that goes out in its shortest form, with the messages
  that take less room whole than cut kept whole and the rest emptied,
  and the session's generic cut decides what of it survives.  The
  `wait_ended` event carries each child's `state`, `tokens`, `updated`
  and `name`, without the message: the tool result carries the text.
- **`since` adds a trigger, not a completion** — given an earlier
  result's `results` as `since`, the wait also returns as soon as a
  listed child differs from its snapshot, naming those children in
  `changed` (`[]` when something else ended the wait; absent without
  `since`).  `complete` stays false unless the mode condition held,
  and a return the change alone caused carries `message` only for the
  changed children that finished.  An unchanged child already in a
  real terminal state still meets the mode condition.  `wait_ended`
  carries the same `changed` field.  While a child's own sub-agents work,
  its `tokens` and `updated` stand still, so the wait doesn't return for
  them.
- **A user message ends the wait** — when the user sends the
  coordinator a message while it waits, the wait returns at once with
  `complete=false`, `interrupted="user_message"` and states only, and
  the message reaches the LLM right after the tool result unless the
  user withdrew it first (`wait_ended` carries the same `interrupted`
  field).  The LLM re-issues the wait if it still needs one.  A
  message that can't join a running turn still waits for the turn to
  end: `/send` refuses one with attachments (`attachments_busy`) or
  from a second signed-in user (409 `cross_user_interjection`), and
  the sender resends once the coordinator is idle.

Prefer `wait_for_workstream` over polling `inspect_workstream` in a
loop — a wait consumes one assistant turn regardless of how long the
children take, whereas each `inspect_workstream` poll costs a full
turn (plus judge, plus tokens).  On a fan-out of 3+ children this
rounds to a 10× token-efficiency win.

---

## 7. Governance — trust, restrict, close_all_children

These three endpoints let an operator steer a live coordinator session
mid-flight.  All three emit an audit event tagged
`coordinator.<action>` via the dedicated audit executor so a cascade
burst can't starve audit writes.  `/trust` needs a token with `approve`
scope, since it waives approvals; `/restrict` and
`/close_all_children` need `write`.

### `POST /trust` — auto-approve own-subtree sends

```http
POST /v1/api/workstreams/{ws_id}/trust
{"send": true}
```

Flips `trust_send=true` on the live session.  Subsequent
`send_to_workstream` calls that target a ws_id in the coordinator's
own subtree skip the approval prompt; foreign ws_ids and other tool
calls still go through the normal flow.  Requires both
`admin.coordinator` AND `coordinator.trust.send` permissions (the
second grants a service token the opt-in it otherwise wouldn't get).

### `POST /restrict` — revoke or restore tool access

```http
POST /v1/api/workstreams/{ws_id}/restrict
{"revoke": ["spawn_workstream", "delete_workstream"]}
```

Unions the names into the coordinator's revoked-tools set.  Additive and
idempotent — calling twice with overlapping lists converges to the
union.  The set is saved with the workstream and re-applied whenever the
coordinator is loaded again: after a console restart (including the
unattended resume an open pane triggers), and after a close and reopen.
`{"restore": [...]}` lifts names from the set; a body carries exactly one
of the two.  Names are trimmed; a name with whitespace inside, or one
that differs only in case from a tool the coordinator knows, is a 400; a
name no tool matches (a typo, or a tool of an MCP server not connected
yet) is applied and listed back in `unknown_tools`.  A restore takes any
name that is in the set as it is, so every entry can be lifted.  Cap 256
tool names per list, 128 chars each.

Each change takes effect in the safe direction first.  A revoke applies
to the running session at once and is then saved; if the save fails the
answer is 503 with `revoked_tools` still listing it, and the restriction
holds for the running session but will not survive a rebuild (retry to
save it).  A restore is saved first and only then lifted; if the save
fails the answer is 503 and nothing is lifted.  Every call writes one
`coordinator.restricted` audit row with the requested names, the full
post-state and whether the change was saved.  A restriction belongs to
the coordinator it was placed on: a fork leaves it out.  `/trust` is the
opposite kind of setting (it relaxes approvals), so it stays per
session: a rebuild drops it.

### `POST /close_all_children` — soft-close the direct fan-out

```http
POST /v1/api/workstreams/{ws_id}/close_all_children
{"reason": "audit round complete"}
```

Response:

```json
{"status": "ok", "closed": ["c-1", "c-2"], "failed": [], "skipped": []}
```

Soft-close cascade bounded by a concurrency semaphore.  The `reason`
(up to 512 chars) propagates into each closed child's audit +
`workstream_config` for postmortem.  The model-facing tool that
pairs with this endpoint asks for a bounded teardown of the
coordinator's own fan-out.  This *soft-closes*; to *cancel* the
fan-out instead, cancel the coordinator (§8) — a coordinator cancel
auto-cascades to its direct children.

Discovery combines registered children with all published children stored under the same
coordinator and owner, including children whose creation events have not arrived. A failed
discovery returns 503 before any child is closed. Discovery does not update UI membership or repair
a failed reopen seed. Missing children whose creation events have already passed require a
successful reopen to restore live event routing. Children published after discovery are outside
this close-all operation.

See [bulk-endpoints.md](bulk-endpoints.md) for why `close_all_children`
uses the cascade-mutation shape and how it differs from the
`spawn_batch` / `cluster/ws/live` shape.

---

## 8. Approve / cancel

The `approve` endpoint is what resolves an `approve_request` SSE
event.  The coordinator's worker thread is blocked inside
`ui.approve_tools` waiting for this POST. Parallel task agents can leave
several approval cycles live at once, so current clients echo the event's
`cycle_id` (or a member `call_id`). A selector-less request resolves the oldest
cycle for compatibility.

```http
POST /v1/api/workstreams/{ws_id}/approve
{"approved": true, "feedback": null, "always": false, "cycle_id": "cycle_789"}
{"approved": false, "feedback": "spawn count looks too high — try 3 not 10"}
{"approved": true, "feedback": null, "always": true}    // remember this cycle's tool names
```

Success returns `{"status": "ok", "cycle_id": "cycle_789"}`. A stale selector
returns `409` with the currently oldest cycle/call IDs. `always` remembers only
the tool names in the cycle that actually resolved; it does not enable blanket
approval.

`cancel` requests cooperative cancellation of the coordinator's in-flight generation and
auto-cascades to its direct children. Discovery combines children in the console's registry with
published children stored under the same coordinator and owner. The HTTP acknowledgement waits
for discovery, then child cancellation requests are dispatched through the routing proxy; it
does not wait for those requests or for workers to unwind. Pass `{"force": true}` only to release
a wedged worker slot immediately. The coordinator itself remains open for a fresh `send`:

```http
POST /v1/api/workstreams/{ws_id}/cancel
{}
{"status": "ok", "dropped": {}}
```

---

## 9. Close

```http
POST /v1/api/workstreams/{ws_id}/close
{}
```

Soft-closes the session — state persists, children keep running
(wind them down first with `close_all_children`, or by cancelling
the coordinator, which cascades the cancel to its direct children),
the worker thread exits, SSE streams send a final `stream_end` and
disconnect.  The row is reopenable via
`POST /v1/api/workstreams/{ws_id}/open` so long as it hasn't been
deleted.

If any accepted live conversation row still requires persistence
reconciliation, close returns `409 {"error":"workstream has unresolved
persistence"}`. The coordinator remains loaded, its journal is retained, and
no history is discarded; retry after storage recovers.

A coordinator that is not loaded here but whose row is still live (its
console stopped) is closed without loading it: `closed` is written under
the owner lease, so an open pane's next redial cannot bring it back. A
closed or missing coordinator answers 404; another console holding it
answers `409` with `code: workstream_lease_held`; a close that could not
be recorded answers 503, and retrying is safe.

---

## Further reading

- [coordinator-skills.md](coordinator-skills.md) — writing a skill
  that runs on a coordinator session (orchestrator framing,
  workflow patterns, `SkillKind` classifier).
- [bulk-endpoints.md](bulk-endpoints.md) — the two bulk-shape
  idioms (`{results, denied, truncated}` vs
  `{<bucket>, failed, skipped}`) used by `cluster/ws/live`,
  `spawn_batch`, and `close_all_children`.
- [architecture.md](architecture.md) — cluster-wide architecture
  including how coordinator sessions fit next to node-hosted
  interactive workstreams.
- The live OpenAPI spec (`/openapi.json` on any console process)
  and Swagger UI (`/docs`) — authoritative schemas for every
  endpoint above.
