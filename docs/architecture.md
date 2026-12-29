# Turnstone Architecture

Turnstone is an AI orchestration platform with tool use, parallel workstreams, and persistent
memory. It connects to any OpenAI-compatible API (local vLLM, OpenAI, etc.) or
Anthropic's native Messages API via pluggable provider adapters, and gives the
model role-specific built-in tools plus external tools via MCP (Model Context
Protocol) for reading, writing, searching, and executing code.

The core design principle is a **UI-agnostic engine with pluggable frontends**.
The engine (`ChatSession`) drives the conversation loop -- streaming, tool
dispatch, retry, compaction -- while every user-facing interaction is delegated
through the `SessionUI` protocol. Any frontend implements that protocol and
plugs in.

## Entry Points

| Command | Module | Frontend | Purpose |
|---------|--------|----------|---------|
| `turnstone` | `turnstone.cli` | `TerminalUI` | Interactive terminal REPL |
| `turnstone-server` | `turnstone.server` | `WebUI` | Browser-based chat (HTTP + SSE) |
| `turnstone-console` | `turnstone.console.server` | ClusterCollector | Cluster dashboard (aggregates all nodes) |
| `turnstone-eval` | `turnstone.eval.cli` | `NullUI` | Headless measurement (scores tool-use against expected actions) |
| `turnstone-optimizer` | `turnstone.optimizer` | `NullUI` | Prompt/tool optimization (UCB self-modify loop over the eval substrate) |
| `turnstone-channel` | `turnstone.channels.cli` | ChannelAdapter | Channel gateway (Discord, Slack, etc.) |
| `turnstone-admin` | `turnstone.admin` | — | Offline user and API token management |
| `turnstone-doctor` | `turnstone.doctor` | — | LLM-backed cluster diagnostics |

---

## Module Map

```
turnstone/
  cli.py              Terminal frontend (TerminalUI, WorkstreamTerminalUI, REPL)
  server.py           Web frontend (WebUI, HTTP handler, static-file serving)
  eval.py             Evaluation harness (HeadlessSession, scoring, prompt optimization)
  core/
    session.py        ChatSession engine, generation ownership, tool dispatch
    session_manager.py Workstream lifecycle, deferred create, state publication
    session_ui_base.py Shared SSE state, concurrent approval cycles, verdict bookkeeping
    trajectory.py     Canonical provider-neutral Turn trajectory and effect metadata
    child_report.py   What a child workstream answered or did, read from its stored rows
    sub_agents.py     Runs a task_agent call as a workstream of its own, and waits for it
    sub_agent_ui.py   Shows a sub-agent's steps and questions in the workstream above it
    model_turn.py     ModelLane binding + the single lower/sample/re-ingest boundary
    model_backend_auth.py Per-call static/dynamic model-backend credential policy
    model_oauth.py    Model token mints, alias cache keys, memoization, and refusal causes
    oauth/            OAuth runtime/context, grants, HTTP, OIDC, SSRF, locks, and token helpers
    token_store/      Generic encrypted token/credential storage and deployment keyring
    oidc.py           OIDC account provisioning and role mapping
    state_writer.py   Incarnation-fenced write-behind workstream state persistence
    providers/        LLM provider adapters (pluggable backend layer)
      _protocol.py    LLMProvider protocol, ModelCapabilities, StreamChunk, CompletionResult
      _openai.py      OpenAIProvider facade (re-exports Chat/Responses providers)
      _openai_chat.py       OpenAIChatCompletionsProvider — vLLM, llama.cpp, local compatible APIs
      _openai_responses.py  OpenAIResponsesProvider — commercial OpenAI Responses API
      _openai_common.py     Shared ModelCapabilities table + helpers
      _anthropic.py   AnthropicProvider — Anthropic Messages API, native streaming, thinking
      _google.py      GoogleProvider — Google Gemini via OpenAI-compat endpoint
      __init__.py     create_provider() + create_client() factory functions
    workstream.py     Workstream runtime state and worker ownership (WorkstreamState, Workstream)
    tools.py          Tool schema loader (JSON -> OpenAI function-calling format)
    mcp_client.py     MCPClientManager — MCP server connections, tool discovery, dynamic refresh
    mcp_oauth.py      MCP discovery, consent, classified token lookup, and OAuth routes
    mcp_crypto.py     MCP client secrets, decrypt-failure audit subjects, and host keyring setup
    tool_search.py    Dynamic tool search — BM25 index, session-scoped tool visibility
    watch.py          WatchRunner daemon — periodic command polling, condition DSL, result dispatch
    judge.py          Intent validation — heuristic rules + LLM judge, advisory verdicts
    model_registry.py ModelRegistry — immutable configs, atomic binding snapshots, routing aliases
    memory.py         Persistence facade + structured memory API (delegates to storage backend)
    config.py         Config file loader (config.toml), apply_config(), warn_migrated_settings()
    config_store.py   ConfigStore — database-backed settings with in-memory cache, thread-safe get/set
    settings_registry.py  SettingDef catalog, validation, type coercion, serialization
    storage/          Pluggable storage, atomic fork/create lifecycle, SQLite + PostgreSQL
    metrics.py        Prometheus-compatible metrics collector (MetricsCollector)
    healthcheck.py    BackendHealthMonitor — periodic probe + circuit breaker
    ratelimit.py      Per-user token-bucket rate limiter (RateLimiter, TokenBucket)
    edit.py           File edit utilities (find_occurrences, pick_nearest)
    safety.py         Command safety validation (blocked patterns, sanitization)
    web.py            Web utilities (HTML to text, SSRF prevention)
  api/
    schemas.py        Shared Pydantic v2 models (auth, errors, WorkstreamState)
    server_schemas.py Server endpoint request/response models
    console_schemas.py Console endpoint request/response models
    openapi.py        OpenAPI 3.1 spec builder
    server_spec.py    Server endpoint catalog → build_server_spec()
    console_spec.py   Console endpoint catalog → build_console_spec()
    docs.py           /openapi.json + /docs (Swagger UI) handler factories
  sdk/
    server.py         AsyncTurnstoneServer + TurnstoneServer (HTTP client)
    console.py        AsyncTurnstoneConsole + TurnstoneConsole (HTTP client)
    events.py         SSE event dataclasses with type registry
    _base.py          Shared httpx2 async client, auth, error handling
    _sync.py          Background event loop for sync wrappers
    _types.py         TurnResult + TurnstoneAPIError
  console/
    collector.py      ClusterCollector — aggregates state from all nodes via SSE
    scheduler.py      TaskScheduler — background cron/at scheduler, dispatches via HTTP
    server.py         Cluster dashboard HTTP server + SSE + CLI entry point
    static/           Cluster dashboard web UI (page-specific HTML, CSS, JS)
  channels/
    cli.py            Unified channel gateway entry point (turnstone-channel)
    _protocol.py      ChannelAdapter protocol
    _routing.py       ChannelRouter — channel/thread ↔ workstream mapping via HTTP
    _config.py        Base ChannelConfig dataclass
    discord/          Discord adapter (bot, cog, views, streaming, config)
    slack/            Slack adapter (Socket Mode bot, DM routing, approval buttons)
  shared_static/      Shared design system (base.css, auth.js, theme.js, toast.js, utils.js, kb.js)
    katex-0.19.1/    Vendored KaTeX math rendering library (MIT, woff2 fonts)
    inter-4.001.1/   Vendored UI typeface (SIL OFL 1.1, upright/italic woff2 subsets)
    jetbrains-mono-2.304/  Vendored monospace typeface (SIL OFL 1.1, upright/italic woff2 subsets)
    dejavu-sans-2.37/  Vendored UI symbol fallback (font license, woff2 subset)
  ui/
    colors.py         ANSI color constants with NO_COLOR support
    markdown.py       Streaming terminal markdown renderer (line-buffered)
    spinner.py        Braille character spinner (daemon thread)
    static/
      index.html      Single-page app shell (links to CSS and JS)
      style.css       Page-specific UI styles (dashboard, approval blocks)
      renderer.js     Markdown + LaTeX renderer (tables, nested lists, blockquotes, KaTeX math)
      app.js          Split-pane UI (Pane class, binary layout tree, SSE, tool approval)
  tools/
    *.json            Role-specific tool schemas and synthetic tool surfaces
```

Both UIs share a common design system extracted into `turnstone/shared_static/`: design tokens, login overlay, toast notifications, theme toggle, keyboard shortcuts, and utility functions. Each UI imports `base.css` and the shared JS modules at `/shared/`, then adds only page-specific code at `/static/`. Each server serves its own file at `/static/style.css`, so a rule there reaches that server's page only: styles for anything the shared JS draws on more than one page (messages, rendered markdown, tool cards) belong in `shared_static/`. `tests/test_rendered_markdown_css.py` and `tests/test_shared_pane_css.py` enforce this for rendered markdown and for the workstream pane's message bubbles, drop overlay and attachment chips.

---

## Core Loop

> See also: [Conversation Turn diagram](diagrams/png/04-conversation-turn.png)

A user message flows through the system as follows:

```
 User input
     |
     v
 ChatSession.send(user_input)
     |
     v
 _claim_generation()  ---------->  monotonic owner + fresh cancel event
     |                              initiating principal pinned to the owner
     v
 _refresh_model_from_registry() -> atomically replace ResolvedModelBinding
     |                              when the registry generation changed
     v
 _initialize_send_generation() --> append the canonical USER Turn and stage
     |                              ordered durable writes as one generation commit
     v
 _full_messages()  ------------>  system messages + canonical Turn trajectory
     |
     v
 _emit_state("thinking")
     |
     v
 _stream_response()  ------------->  model_turn(ModelLane, turns, on_chunk=...)
     |                                  the session's own lane; creation retry ladder
     v
 the on_chunk consumer  ----------->  generation-fenced display projection:
     |                                  on_reasoning_token() / on_content_token()
     |                                  tool-call deltas just flush the splitter
     |                                    (assembly lives in drain_stream, inside
     |                                    model_turn — the consumer never accumulates)
     |                                  track finish_reason (citations-footer gate)
     |                                  reject cancelled or superseded publication
     v
 ModelTurnResult.turn  ------------>  canonical ASSISTANT Turn, serving-lane
     |                                  provenance, usage, and wire facts
     v
 finish_reason check:
     +--- "length"  --> warn, discard partial tool_calls
     +--- "content_filter" --> warn
     v
 tool_calls present?
     |
     +--- No ---> commit assistant/status/idle for this generation -> return
     |
     +--- Yes --> _emit_state("running")
                    |
                    v
                  _execute_tools(tool_calls, offer=result.offer)
                    |                       <--- four-phase pipeline (see below)
                    v
                  append tool results to self.messages
                    |
                    v
                  loop back to _full_messages()
```

Every mutable publication from a worker-owned turn carries its originating
generation. `_publish_for_generation()` admits short live/UI changes only
while that generation still owns the session. `_commit_for_generation()`
atomically changes bounded in-memory state and stages immutable persistence
closures; those closures run outside the generation lock but through a FIFO
ticket lane. The caller still waits for durability, while Stop, close, and a
force successor remain responsive and a newer accepted row cannot overtake an
older one.

### Tool Execution Pipeline

> See also: [Tool Pipeline diagram](diagrams/png/05-tool-pipeline.png)

Tool execution is a four-phase process:

```
Phase 1: PREPARE (serial)
  For each tool_call:
    _prepare_tool(tc)
      -> refuse a tool the request did not offer, or one an operator revoked
         (the offer is the tool list that request sent: ModelTurnResult.offer)
      -> parse JSON arguments (with regex fallback for malformed JSON)
      -> dispatch to _prepare_{tool_name}(call_id, args)
      -> validate inputs, build preview text
      -> return item dict with: header, preview, needs_approval, execute fn

Phase 2: APPROVE (blocking per batch; reentrant across agents)
  ui.approve_tools(items)
    -> apply policy and explicit auto-approval (the state stays "running"
       for what they settle)
    -> every gate, through publish_gate_state (the session's fenced
       publisher): "evaluation" before a Smart Approvals wait, "attention"
       where it waits on a person (a card, the CLI's prompt, or a
       background CLI workstream's hold)
    -> Smart Approvals wait
    -> register one ApprovalCycle with its own cycle_id/event/result
    -> publish one complete approve_request card
    -> resolve by cycle_id/call_id (legacy clients select the oldest cycle)
    -> return this cycle's (approved, feedback)
  _emit_state("running")

Phase 3: EXECUTE (parallel)
  _check_cancelled(generation)  <-- checkpoint before execution starts
  if len(items) == 1:
    run_one(items[0])
  else:
    ThreadPoolExecutor(max_workers=4).map(run_one, items)
  Bash tool streams stdout line-by-line via ui.on_tool_output_chunk(call_id, line)
    (cancel_event also checked per line — kills process group on cancel)
  Final output (stdout + stderr) delivered via ui.on_tool_result(call_id, name, output)

Phase 4: GUARD + ATOMIC FOLD
  compact/truncate results against the shared output budget
  run heuristic + optional LLM output guard
  re-check exact generation ownership after guard work
  the complete result batch + advisories + queued feedback folds under one
    generation commit; durable tool rows retain typed effect metadata
```

Several sub-agents can wait for an approval at the same time, each at the gate of
its own session, and a workstream shows what the ones below it ask.
`SessionUIBase` therefore stores an insertion-ordered registry of
`ApprovalCycle` objects rather than one global pending event. A targeted click
can resolve only its cycle. Each prepared batch also carries one frozen Smart
Approval settings snapshot (enabled flag, confidence threshold, and verdict
wait), so concurrent gates cannot combine fields from different hot-reload
generations; a partially or inconsistently stamped batch fails closed to human
review. Workstream-wide Stop/close paths run an admission barrier, deny every
cycle owned by the cancelled operation, and leave a newly claimed successor's
cycles alone. Late judge verdicts are matched by both call ID and
judge-generation identity; stale verdicts remain audit-only and cannot
smart-approve a reused call ID.

A sub-agent that waits shows in the state of the workstreams above it, as a
counted hold: each holds `evaluation` or `attention` there while it waits, the
workstream shows the strongest open hold (`attention` over `evaluation`), and it
returns to `running` when the last one closes, so one answer never clears a
sibling's. Holds belong to the tool batch running the sub-agents and exist only
while it executes, and every change commits under the generation lock, fenced to
the batch's generation.

### State Transitions

The engine emits state changes via `_emit_state()` which calls
`ui.on_state_change(state)`. Frontends use these to update indicators
(spinner, tab badges, status line).

```
  send() called
      |
      v
  "thinking"  --->  streaming response
      |
      v
  "running"   --->  tool execution
      |
      v
  "attention"  --->  waiting for user approval
      |                (or "evaluation" first: waiting for the intent judge,
      |                 which may approve the batch with no person)
      v
  "running"   --->  executing approved tools
      |
      v
  "idle"       --->  no more tool calls, turn complete
      |
  (or "error"  --->  exception or KeyboardInterrupt)

  cancel() may be called from any state. Cooperative Stop sets the current
  generation's event, closes registered model streams, wakes retry backoff and
  a blocked wait_for_workstream, aborts child model scopes, and denies that
  operation's approval cycles.

  Force Stop also releases the wedged worker slot so a successor can claim a
  new generation. The abandoned daemon thread may still unwind. Generation and
  stream-registration fences prevent abandoned send/model generations from
  publishing into the successor; quick slash-command workers remain a
  best-effort operator escape hatch and may finish an in-place mutation because
  they do not yet carry generation checkpoints.

  A cancelled partial assistant response is persisted with an explicit marker.
  Every unanswered tool call receives a synthetic TOOL Turn: effect_status is
  "unknown" when its outcome was not observed, "none" when it definitely never
  started, or a stronger staged receipt when the executor reported one.
```

---

## SessionUI Protocol

> See also: [Core Engine Classes diagram](diagrams/png/03-core-engine-classes.png)

Defined in `turnstone.core.session.SessionUI` as a `typing.Protocol`. Its
callbacks separate turn/stream lifecycle, tool interaction,
durable operator-context events, and governance results:

```python
class SessionUI(Protocol):
    def on_turn_start(self) -> None: ...
    def on_turn_committed(self) -> None: ...
    def on_stream_discarded(self) -> None: ...
    def on_thinking_start(self) -> None: ...
    def on_thinking_stop(self) -> None: ...
    def on_reasoning_token(self, text: str) -> None: ...
    def on_content_token(self, text: str) -> None: ...
    def on_stream_end(self) -> None: ...
    def approve_tools(self, items: list[dict]) -> tuple[bool, str | None]: ...
    def on_tool_result(
        self,
        call_id: str,
        name: str,
        output: str,
        *,
        is_error: bool = False,
        preview: dict | None = None,
    ) -> None: ...
    def on_tool_output_chunk(self, call_id: str, chunk: str) -> None: ...
    def on_status(self, usage: dict, context_window: int, effort: str) -> None: ...
    def on_info(self, message: str) -> None: ...
    def on_error(self, message: str) -> None: ...
    def on_system_turn(self, content: str, source: str, meta: dict | None = None) -> int | None: ...
    def on_compaction(self, payload: dict) -> int | None: ...
    def on_state_change(self, state: str) -> None: ...
    def on_rename(self, name: str) -> None: ...
    def on_intent_verdict(self, verdict: dict, judge_event: object | None = None) -> None: ...
    def on_output_warning(self, call_id: str, assessment: dict) -> None: ...
    def record_output_assessment(self, call_id: str, assessment: dict, **facts) -> None: ...
```

`on_turn_start` fires at the top of each iteration of the send-loop;
`on_turn_committed` fires immediately after `messages.append(assistant_msg)`.
`SessionUIBase` uses both to reset the per-turn inflight buffers
(`_ws_inflight_content` / `_ws_inflight_reasoning`, and the
`_ws_inflight_overflow_from` marks for the text past their cap)
that fuel the SSE refresh-resume `in_progress_snapshot` event — see
the per-workstream events stream in
[`docs/api-reference.md`](api-reference.md#get-v1apiworkstreamsws_idevents).

For web-backed sessions, every accepted live conversation row enters one
ordered history handoff journal before durability. This includes user,
assistant, tool, and system rows, compaction checkpoints, partial-assistant
cancellation markers, and synthesized cancellation tool receipts. Admission
shares the short handoff lock with the row's live UI transition or a
`history_resync` repair event, so a row either changes the history token before
listener registration or reaches the listener registered under the old token.
Each journal entry has a stable per-workstream `commit_key`; the storage
backends insert it idempotently, so an acknowledgement lost after commit can be
resolved without duplicating the row. Attachment-bearing user and tool rows
commit their conversation row, content-addressed blobs, reference counts, and
ordered attachment list in one transaction.

`/history` loads the durable prefix and overlays unacknowledged journal entries
under a separate visibility lane. Its `messages` is the requested tail
projection of one total accepted row prefix; an opaque token names that exact
prefix. The initial SSE connection validates the token while registering its
listener. A changed revision or session epoch emits `history_resync`, closes the
stream, and requires another history read rather than assuming numeric
event-ring coverage can reconstruct a complete row. A durable-history load
failure returns 503 and supplies no usable token, so clients retain their
current transcript and keep the repair latch closed.

Storage acknowledgement removes the journal representation without advancing
the accepted revision: durable and pending forms are the same logical row. An
unresolved save fail-stops every later conversation-row suffix, remains visible
through the live journal, and prevents soft close, idle eviction, or capacity
eviction from discarding that recovery state. Soft close returns 409 and leaves
the workstream loaded; hard delete remains the explicit discard boundary.

`on_stream_discarded` removes a failed attempt's partial projection before a
mid-stream retry. `on_system_turn` and workstream-targeted `on_compaction`
return the assigned SSE event ID when the frontend has one; persistence stamps
the corresponding row with that cursor so reconnect replay and `/history`
agree. Task-targeted compaction also receives an SSE ID for stream ordering but
has no durable row. The `judge_event` argument is the intent-judge generation
identity used to reject stale verdicts from a prior approval round.

`on_rename` is called by the `/name` command (on success) and by auto-titling: with the new title once it is stored, or with the current name when a title refresh produces nothing it could store. `WebUI.on_rename` broadcasts a `ws_rename` event on the global SSE channel and updates the in-memory `Workstream.name`; `TerminalUI.on_rename` is a no-op.

### Implementations

| Class | Module | Notes |
|-------|--------|-------|
| `TerminalUI` | `turnstone.cli` | ANSI colors, `MarkdownRenderer`, `Spinner`, readline-based `input()` for approval |
| `WebUI` | `turnstone.server` | SSE event queue per workstream + global broadcast, `threading.Event` for blocking on approval. `on_state_change` sends to both per-workstream and global SSE (the browser UI uses per-workstream `state_change` events to manage busy/idle transitions; `stream_end` only finalizes markdown rendering). |
| `ConsoleCoordinatorUI` | `turnstone.console.coordinator_ui` | Reuses `SessionUIBase`; mirrors lifecycle, approval, and verdict events onto the coordinator tree stream. |
| `NullUI` | `turnstone.eval.core` | Discards all output; `approve_tools` always returns `(True, None)` |

### WorkstreamTerminalUI

`WorkstreamTerminalUI` (in `turnstone.cli`) extends `TerminalUI` with workstream
awareness:

- **Output buffering**: When in background (`is_foreground` is False),
  everything `TerminalUI` writes through `_show()` (the rendered reply,
  reasoning, info and error lines, a settled tool batch's card, tool errors,
  judge verdicts, output warnings, task-agent steps, operator turns) is
  appended to `_output_buffer` instead of written to the terminal. `_show()`
  decides under `_buffer_lock`, so a write that races a switch lands in the
  replay or on the terminal. When the user switches to this workstream,
  `flush_buffer()` replays the buffer, each write on the stream it was meant
  for (stderr for tool errors, stdout for the rest). A workstream that leaves
  the CLI without coming forward (a close, a lost lease, an eviction, `/exit`)
  shows its buffer as it goes (`on_workstream_closed()`).

- **Approval blocking**: `approve_tools()` runs tool policies and auto-approve
  first. A batch they settle runs at once, in the background too. When a batch
  still needs a person, the gate publishes `attention` and, in background,
  `_wait_for_foreground()` blocks on `_fg_event` until the workstream is
  foregrounded, and the gate then paints the batch's card on the terminal with
  its prompt. If a Stop retires the batch while the prompt waits, the gate does
  not use the answer typed next.

- **Foreground/background toggle**: `is_foreground` is
  `manager.active_id == ws_id`, and it alone decides whether a write is
  buffered. `set_foreground(bool)` sets or clears `_fg_event` (a
  `threading.Event`), which gates only the approval wait; `_bring_to_front()`
  calls it whenever the front moves (a `/ws` command, `/resume`, `/new`, or a
  close).

---

## Workstream Architecture

Workstreams are parallel, independent chat sessions. Each has its own
`ChatSession`, `SessionUI`, canonical trajectory, worker slot, and durable
lifecycle. Interactive and coordinator workstreams use the same
`SessionManager`; kind-specific construction, cleanup, and event fan-out live
behind adapters.

### WorkstreamState

> See also: [Workstream States diagram](diagrams/png/09-workstream-states.png)

Defined in `turnstone.core.workstream.WorkstreamState`:

```
IDLE        waiting for user input
THINKING    LLM is streaming a response
RUNNING     tools are executing
ATTENTION   blocked on user approval or plan review
EVALUATION  a Smart Approvals wait: the intent judge may still approve the batch
ERROR       last operation failed
```

### Data Model

```python
@dataclass
class Workstream:
    id: str  # full UUID hex identity
    name: str  # user-visible label
    kind: WorkstreamKind
    user_id: str
    parent_ws_id: str | None
    project_id: str | None
    state: WorkstreamState  # current state
    session: ChatSession | None  # the conversation engine
    ui: SessionUI | None  # frontend adapter
    worker_thread: threading.Thread | None
    worker_kind: str
    error_message: str
    last_active: float  # time.monotonic() timestamp, updated on every state change
    _fork_reservation_token: str  # private durable incarnation fence
    _state_revision: int
    _state_incarnation: int
    _lock: threading.Lock  # short per-workstream state/worker mutations
    _lifecycle_lock: threading.RLock  # birth versus terminal serialization
    _state_tail_lock: threading.Lock  # durable state/observer ordering
```

The durable reservation token and lifecycle fields are internal and never
appear in public workstream/config projections. `workstreams.ws_id` is the
authoritative live-ID reservation: a concurrent or caller-selected collision is
rejected while the row exists, and successful hard deletion releases the ID
after removing its owned state. The token identifies the exact retryable
reservation and is installed atomically for legacy rows during rehydration,
delete, or fork preflight. It prevents an old provisional create, buffered
lifecycle-state write, stale delete authorization, or fork operation from
targeting a replacement row that reused the same ID.

### SessionManager

```python
class SessionManager:
    def create(self, *, user_id: str, defer_emit_created: bool = False, ...) -> Workstream: ...
    def commit_create(self, ws: Workstream) -> bool: ...
    def discard(self, ws_id: str, *, expected: Workstream | None = None, ...) -> bool: ...
    def open(self, ws_id: str) -> Workstream | None: ...
    def close(self, ws_id: str) -> bool: ...
    def delete_persisted(self, ws_id: str, *, delete_fn: ExactDeleteFn, ...) -> bool: ...
    def close_idle(
        self, max_age_seconds: float
    ) -> list[str]: ...  # auto-close stale IDLE workstreams
    def reap_stale_creating_reservations(
        self, max_age_seconds: float = 2 * 60 * 60
    ) -> list[str]: ...  # hard-delete crash-abandoned hidden reservations
    def get(self, ws_id: str) -> Workstream | None: ...
    def list_all(self, *, include_sub_agents: bool = False) -> list[Workstream]: ...
    def switch(self, ws_id: str) -> Workstream | None: ...
    def switch_by_index(self, index: int) -> Workstream | None: ...
    def set_state(self, ws_id, state, error_msg=""): ...
    def set_state_deferred(self, ws_id, state, *, deferred_persistence, ...): ...
    def lease_fence(self, ws_id: str) -> LeaseFence | None: ...  # owner-lease fence held here
    def start_lease_keeper(self) -> None: ...  # hosts: renew leases in the background
    def release_leases(self) -> None: ...  # hosts: stop renewing, release every lease
```

`SessionKindAdapter` decouples kind-specific UI/session construction from lifecycle
policy. The manager owns exact-object admission, capacity, hidden creates,
open/close/delete ordering, state durability, and lifecycle events; adapters
own how an interactive or coordinator session is built and cleaned up.

### Atomic Create and Fork Lifecycle

Every manager create begins as a hidden durable reservation:

```
reserve exact Workstream object under the per-ID lane
    -> INSERT workstreams(state="creating") + private token atomically
    -> build UI and ChatSession outside the manager lock
    -> token-guard initial workstream configuration
    -> validate uploads and other fallible prepublication setup
    -> optional storage.clone_workstream(...) transaction
    -> prepare remaining alias/UI publication data against the same token
    -> CAS creating -> idle
    -> emit ws_created
    -> expose through get/list/open and allow worker dispatch
```

The HTTP create handler always uses `defer_emit_created=True`. Normal failure or
request cancellation before publication immediately calls `discard()` and
conditionally deletes only the row carrying the returned token; it cannot
delete a same-ID replacement. A `creating` row is excluded from ordinary
open/list surfaces, so other nodes cannot observe a half-built session.

Forking is a storage transaction, not a sequence of message copies. The
transaction reauthorizes the source, validates its current persona/project
envelope against the destination session's immutable
`ForkCloneExpectation`, compares the source token captured during canonical
preflight, verifies the destination token and emptiness, copies
the checkpoint-bounded canonical Turns and configuration, retains attachment
blob references, and binds the effective project. Any source drift, corrupt
attachment reference, or destination race aborts the whole transaction. Only
after the committed snapshot is adopted in memory does the normal
`creating -> idle -> ws_created` publication run.

For a compacted source, the transaction also copies the latest delivered watch
snapshot for each watch omitted from the active transcript. These rows precede
the destination checkpoint, keeping model context bounded while preserving
inherited results for the watch read action. Each fork owns its copied snapshots.

Rehydration binds the private token before constructing the session: the
owner lease is acquired for the snapshot's incarnation token, so a snapshot of a
replaced incarnation is refused and the open retries from a fresh snapshot
before anything is built. The token is rechecked after configuration and
history are loaded as a defensive witness; a mismatch retires the candidate and
retries the same way.
Loaded hard-delete similarly compares the endpoint's authorized token with
both the local and current durable incarnations before making any terminal
mutation. It closes generation publication, drains every already-admitted
`_commit_for_generation` durability ticket and the state tail, then performs
the token-conditional delete. A stale request leaves a current successor
untouched; a stale local object or failed delete is retired without publishing
a false `ws_closed` event.

That drain covers manager-owned session durability admitted through the ticket
lane. The reservation token guarantees exact create/fork/delete target
selection during provisional lifecycle races; the primary key separately
prevents reuse while the durable row exists. Across processes, every
session-owned write is additionally fenced by the owner lease described below.

#### Crash-Abandoned Create Recovery

`creating` is an internal storage lifecycle value, not a live
`WorkstreamState`. Server and console lifecycle maintenance run a recovery pass
at boot and then on an independent five-minute cadence, even when ordinary idle
eviction is disabled; the CLI runs the boot pass once per launch. A pass only
considers rows still in `state='creating'` whose `updated` timestamp is more than
two hours old, and excludes every ID in the manager's loaded snapshot, including
pending creates.

A creator leases its reservation as soon as it registers it, so a reservation
whose creator is alive anywhere holds a live owner lease and is never eligible.
A crashed creator stops renewing; its lease expires and the row becomes
reclaimable whatever node ID the restarted process carries. The manager
snapshot and two-hour grace protect the current process's own work.

For each eligible row, the storage backend atomically locks and rechecks state,
age, lease, and the private incarnation token before using the complete
hard-delete path. Conversations, configuration, overrides, and attachment
references and refcounts are cleaned in the same transaction. An eligible legacy
or corrupt reservation without a token is still recoverable: the locked durable
row is its incarnation fence, and the backend logs a warning. Storage
uncertainty rolls the attempt back and is reported as no reaped IDs. The
recovery path emits no lifecycle event and never converts an unpublished
reservation into a closed, reopenable workstream.

### Workstream Owner Lease

Every loaded workstream incarnation has exactly one live writer. The
`workstreams` row carries an owner lease (migration 078): `lease_holder` (one
ID per `SessionManager` instance and process boot, `{node_id}/{random}`, so two
processes configured with the same node ID still conflict), `lease_node_id`
(the holder's node, a routing hint), `lease_epoch` (advanced by every
acquisition and every offline fence-out; it only grows within one incarnation
and restarts at 0 when an ID is registered again, which is why a fence also
carries the incarnation token) and `lease_expires_ms` (milliseconds on the
database clock, against which expiry is always judged).

- **Acquire.** `create` leases its hidden reservation right after registering
  it, before the session is built. `open` leases the snapshot's incarnation
  before reserving a slot, so a workstream another process owns raises
  `WorkstreamLeaseHeldError` (HTTP 409 `workstream_lease_held`) without
  evicting anyone, and history loads only after the grant. Acquisition is
  bound to the private incarnation token and grants a new epoch when the row
  is unheld, expired, or already held by the same manager. Every slot exit
  releases its handle, so a manager tracks at most one per workstream (a test
  guard checks that every tracked handle belongs to a slot). PostgreSQL refuses
  a live lease of another holder,
  so a crashed holder's workstreams reopen elsewhere after at most the 30 s
  TTL. SQLite serves one process and takes a live lease over instead, so a
  restart never waits to open a workstream; until a crashed process's leases
  expire (up to 30 s), unfenced deletes, renames and imports of its rows are
  refused.
- **Fence.** Every session-owned write presents the `LeaseFence` (workstream ID,
  holder, epoch, incarnation token) it snapshotted at admission, the same way it
  snapshots the workstream ID: conversation rows and attachments, truncation,
  configuration and `last_error`, state, title, alias, name, create
  finalize/publish, and hard delete. Storage checks it under the parent row's
  lock (PostgreSQL row lock, SQLite `BEGIN IMMEDIATE`). A fence that no longer
  matches raises `WorkstreamLeaseLostError` (a title write that is refused or
  fails keeps the pane's current name). An unfenced write is offline
  maintenance: it is refused
  with `WorkstreamLeaseHeldError` while a lease is live, and on an expired lease
  it clears the holder and advances the epoch in the same transaction, so a
  paused former holder can never write after it. Usage, intent verdicts, output
  assessments, audit, watches, structured memories, the memory-index snapshot,
  channel routes and overrides are not session-owned and stay unfenced, except
  that the new holder ends another node's watches with a fenced write
  (`end_foreign_node_watches`, below).
- **Renew and release.** Each manager's `LeaseKeeper` renews all of its leases
  every 10 s (TTL 30 s), in batches of 450 leases, each one UPDATE in its own
  transaction (plus a read of skipped rows on PostgreSQL). A renewal that no
  longer matches (taken over, released, fenced out, deleted) reports the lease
  lost; a storage error does not. On PostgreSQL a renewal skips a row another
  transaction holds instead of waiting behind it; that lease stays owned and is
  extended on a later tick once the lock is gone. The bound this accepts: a row
  lock held past the lease's remaining TTL (as little as about 20 s, when the
  lock starts just before a renewal tick) lets the lease lapse, and another
  process may then take the workstream over; the former holder's writes are
  refused. A fork locks its source row, so a user who can fork a workstream can
  hold that lock by forking it repeatedly; that is accepted within the same
  bound. Renewal shares the storage connection pool with requests, so a pool
  kept exhausted for that long has the same effect. Close, idle close, eviction,
  delete and host shutdown release the lease after the last durable write. A
  hard delete whose outcome is ambiguous while the session still holds
  unresolved rows keeps it, with the workstream's routing to this node, in the
  retained tombstone until the delete is retried or the tombstone retires; other
  failed deletes release it. Discard releases just before its caller's unfenced
  delete of the unpublished `creating` row, which no other holder can lease. At
  shutdown every hosted session first stops admitting durable writes, then each
  drains those already admitted (one bounded wait); a session that does not
  drain keeps its lease, which expires, and the first storage failure stops the
  release. A release clears the holder and node and sets the expiry to the
  release time, so the row still says when it was last held (see Idle
  Workstream Lifecycle below).
- **Loss.** A lost lease retires the local copy. The session latches
  publication shutdown and cancels its generation, discards rows it can no
  longer write, and tells live viewers why, before the manager unloads it
  (so the CLI prints the notice while the workstream is still the one in
  front; the CLI then brings the next workstream forward, or says none is
  open, and drops input typed for the closed one). Losses found together stop
  every copy before any is torn down. The manager unloads it without writing
  state or announcing a close, because the workstream lives on elsewhere: the
  node announces `ws_unloaded` instead, its own dashboard drops the row, and
  the console drops it from that node's list only; a console still closes a
  coordinator's row on its own pseudo-node, which nothing else would remove.
  Close, idle close and eviction that find the row no longer theirs (taken
  over, or closed and fenced out by a maintenance pass after the lease lapsed)
  announce the same. Open panes receive the per-workstream closed sentinel and
  reconnect through the router. When a holder's `ws_created` reaches the
  console first, the console drops the row from every other node, and the
  same goes for a node snapshot that no longer lists a workstream another
  node holds.
- **Routing.** The console router prefers the node holding the workstream's
  lease, after any durable node requirement. Row reads report that node only
  while the lease is live by the database clock, so a crashed holder stops
  attracting requests once its lease expires and the usual placement picks a
  node that can take it over. A node asked to open or delete a workstream
  another node owns answers 409 `workstream_lease_held`: the console follows
  a refused open to the holder and its delete proxy re-routes once, while the
  node UI and the standalone shell say which node holds the workstream. Verbs
  on a loaded workstream answer 404 on any other node and keep their existing
  re-route. The console deletes coordinators itself, through its coordinator
  manager, because it holds their leases.
- **One workstream per session.** A session's workstream ID never changes after
  construction, and a slot holds one lease handle, for its own row, from its
  create or open to its terminal release. Every load goes through the manager:
  `open` builds a session for the saved workstream under the lease it took and
  loads that workstream's history into it (`ChatSession.rehydrate`), and
  `create` builds one for a fresh row. Panes, `--resume`, watch restore and the
  CLI's `/resume` all open; the CLI's `/new` creates. A session built under
  another persona than the stored one is refused. Loading reads the history
  with a call that raises on a storage error, so a workstream whose history
  cannot be read is refused (HTTP 503, retry later) rather than served empty,
  while one that has no turns opens with its saved settings (a configuration
  that cannot be read is refused the same way as a history). Every `open` ends
  that workstream's watches bound to another node, in one write admitted under
  the new lease, and tells the model, once per watch on a best-effort basis: a
  watch runs only on the node that created it, and only the owner may write the
  conversation. A workstream with no turns ends them untold, so it stays empty
  for a watch restore to treat as such. A copy whose lease lapsed while it
  loaded ends nothing and is refused (HTTP 409, so the console follows the
  holder), unless the workstream was deleted or registered again meanwhile:
  the incarnation check runs first, and the open then answers 404 or opens the
  new incarnation. A host without a node (the CLI) ends none. Watch reads skip
  these notices, which are not results.
- **Watch restore.** A watch fire for a workstream that is not loaded opens it
  like a pane does, after the persona and owner checks; a workstream another
  process has open, or that cannot be opened now, is retried within the watch's
  delivery and poll budget (a few minutes), so a fire can lapse while another
  process such as the CLI holds it; a missing row or one with no turns ends the
  watch. A workstream the restore loaded itself runs unattended: its UI approves
  tool batches without prompting (audited as `unattended_watch`, apart from
  skip-permissions) until the first client reaches it, except calls an admin
  `ask` policy matches, which take the normal flow as in an attended session:
  the smart-approval judge, when on, judges the whole batch, and otherwise they
  wait for a person (`deny` still blocks, and a policy read that fails refuses
  the batch's calls needing approval, as in every session). Opening or viewing it,
  approving in it, sending to it, stopping it or attaching to its event stream
  ends that approval for good, and a client that got there before the restore
  finished leaves it ungranted; the wake that delivers queued notices is not a
  client. A workstream already loaded keeps its own approval state.
- **Observability.** `turnstone_workstream_lease_events_total{event}` counts
  `acquired`, `takeover`, `conflict`, `renewed`, `renew_failed`, `lost` and
  `released`. Takeovers, losses and retirements log at warning,
  and a renewal outage logs once when it starts and once when it ends.

### Idle Workstream Lifecycle

The web server's background lifecycle-maintenance thread calls
`SessionManager.close_idle()` when ordinary idle eviction is enabled (every
`timeout / 4`, max 5 min). Any loaded IDLE workstream whose `last_active` is
older than the configured timeout is closed; non-IDLE loaded workstreams are
not. A second storage pass closes unloaded rows left by dead process
incarnations whose conversation has not changed for the timeout. A workstream
any live process has loaded renews its owner lease, so the pass skips rows
with a live lease and fences out expired ones in the same statement; the row's
`node_id` grants no protection of its own. It also leaves a row that was last
held less than the timeout ago. A lease that expired then may belong to a
holder whose renewals are failing and who still has the row open. A lease
released then belongs to a process that stopped cleanly: a release keeps the
release time as the expiry, so a restarted process finds its workstreams as
it left them, however old their conversations. On close, a `ws_closed` event
is broadcast so browser clients remove the tab. `--workstream-idle-timeout`
controls this path (default: 120 minutes, 0 = disable); the separate
stale-create recovery above keeps running when it is 0.

**Workstream eviction at capacity:** When `SessionManager.create()` would
exceed `max_workstreams` (configurable via `[server].max_workstreams`, default
50), the oldest IDLE, worker-free workstream is considered for eviction. The
candidate is only a hint: the manager takes its per-ID and object lifecycle
lanes, rechecks IDLE/worker ownership and `send_barrier_active()` under the
workstream lock, installs a terminal tombstone, and only then swaps the
capacity slot. A command, queued send, claimed send drain, or turn admitted
before that claim makes the candidate ineligible. The
`turnstone_workstreams_evicted_total` counter increments only after a successful
claim; if no safe candidate remains, creation fails at capacity.

**Room for sub-agents:** A sub-agent is a workstream whose row names the call that
started it (`parent_call_id`). Sub-agents count apart from all others, up to
`max_workstreams` of them. One evicts nobody and is never evicted: when no place
is free, the call that asks for it fails at once. They are in no list or count,
and only their own `recall` finds their messages. They are deleted with their
conversation, and can't be opened again once they have finished. `/health` and
`/metrics` show how many run.

### CLI Workstreams

- `/ws list` -- show all workstreams with state indicators
- `/ws new [name]` -- create a new workstream and switch to it
- `/ws <N>` -- switch to workstream by 1-based index
- `/ws close [N]` -- close a workstream
- `/ws rename <name>` -- rename the active workstream

Background notifications: when a background workstream enters `ATTENTION`
state, `_bg_attention_notify` writes an ANSI escape sequence to stderr
(overwrites the line above the prompt) with the workstream name.

Status line: `_print_ws_status_line()` shows a compact status of all
non-idle background workstreams above the input prompt.

### Web Workstreams

- **Tab bar**: Each workstream renders as a tab with a colored state indicator
  (CSS `@keyframes pulse` animation per state). Clicking a tab switches the
  focused pane's workstream (or focuses an existing pane showing that ws).
- **Split panes**: The UI supports tiling multiple workstreams side-by-side or
  stacked via a binary layout tree. Each `Pane` instance encapsulates its own
  SSE connection, message area, input, and state (busy, approval, streaming).
  Split via right-click context menu, pane header buttons, or keyboard
  (`Ctrl+\`, `Ctrl+Shift+\`). Max 6 panes; no duplicate workstreams across panes.
  Layout persisted to `localStorage`.
- **Per-pane SSE**: each interactive pane's sync core (`WorkstreamSync` in
  `shared_static/workstream_sync.js`) owns that pane's `/v1/api/workstreams/{ws_id}/events`
  stream and its `/history` loads: first paint, reconnects at the last event id, overflow and
  truncation recovery, and closing on a hidden tab. The pane renders the events it dispatches.
- **Global SSE**: `connectGlobalSSE()` opens `/v1/api/events/global` which
  receives `ws_state` broadcasts from all workstreams, used to update tab
  indicators and pane headers without switching.
- **New tab / close**: POST `/v1/api/workstreams/new`, POST `/v1/api/workstreams/{ws_id}/close`.

### Thread Safety

- `SessionManager._lock`: guards registries, visible order, pending creates,
  capacity accounting, and short manager admission only; storage and callbacks
  run outside it.
- `Workstream._lock`: guards one workstream's worker pair and short state
  mutations.
- The per-ID lifecycle lane orders create/open/close/hard-delete, including a
  rolled-back hidden reservation followed by its retry;
  `Workstream._lifecycle_lock` orders one object's birth against its terminal
  paths.
- `Workstream._state_tail_lock` orders accepted state persistence and observer
  events. `_state_revision` rejects superseded tails, while
  `_state_incarnation` and `StateWriter` prevent close/reopen ABA writes.
- `ChatSession._generation_lock` fences one turn's live mutations;
  `_durability_cond` tickets its deferred storage batches in admission order.
- `ChatSession._history_handoff_lock` owns the total accepted conversation-row
  journal, revision, and initial listener registration. The separate
  `_history_visibility_lock` linearizes a storage history load with keyed row
  save/ack; neither is held across generation admission or model/tool work.
- `SessionUIBase._ws_lock` protects concurrent approval cycles, verdict caches,
  and SSE projection state; approval admission uses a separate condition so
  Stop never waits on database I/O.
- `TerminalUI._print_lock`: one per workstream UI; held while that
  workstream's tool-batch card and prompt are up and while `flush_buffer()`
  replays its buffered output, so those two never interleave. The replay as a
  workstream closes (`on_workstream_closed()`) never takes it: the close can
  run on a lease keeper's thread while a prompt holds it.
- `WorkstreamTerminalUI._buffer_lock`: guards `_output_buffer`. It is held only
  to append or take the buffer, never across I/O, so a write from a thread that
  holds session locks never waits behind an open prompt.
- `WorkstreamTerminalUI._fg_event`: `threading.Event` that blocks a background
  batch that needs a person until the workstream is foregrounded.

---

## Tool System

### Schema Format

Each tool is a JSON file in `turnstone/tools/`. The file contains an OpenAI
function-calling schema (`name`, `description`, `parameters`) plus optional
turnstone metadata keys:

| Metadata Key | Type | Meaning |
|-------------|------|---------|
| `interactive` | `bool` | Explicitly include a shared tool on the interactive surface |
| `coordinator` | `bool` | Include the tool on the coordinator surface; without `interactive`, exclude it from interactive sessions |
| `task_agent` | `bool` | Include this tool in the set that the output-guard eval gives its agent. A sub-agent has its persona's tools |
| `primary_key` | `str` | Fallback argument name for bare-string JSON recovery |
| `kind_variants` | `object` | Override descriptions or parameter schemas for a workstream kind |
| `cwd_note` / `workspace_note` | `str` | Append a session-specific path note without mutating the shared schema constants |
| `only_with_tool` | `object` | Remove description text that names another tool from a request that does not send that tool |

Example (`read_file.json`):

```json
{
  "name": "read_file",
  "description": "Read the contents of a file. ...",
  "parameters": {
    "type": "object",
    "properties": {
      "path": { "type": "string", "description": "..." },
      "offset": { "type": "integer", "description": "..." },
      "limit": { "type": "integer", "description": "..." }
    },
    "required": ["path"]
  },
  "task_agent": true,
  "primary_key": "path"
}
```

At import time, `turnstone.core.tools._load_tools()` strips the metadata keys
from each schema and builds:

- `TOOLS` -- list of `{"type": "function", "function": {...}}` dicts for the API
- `INTERACTIVE_TOOLS` / `COORDINATOR_TOOLS` -- kind-filtered schemas with
  applicable variants already overlaid
- `TASK_AGENT_TOOLS` -- subset with `task_agent: true`
- `PRIMARY_KEY_MAP` -- `{name: primary_key}` for JSON fallback recovery
- `merge_mcp_tools(builtin, mcp_tools)` -- merges built-in + MCP tools at session init

### Role-Specific Tool Surfaces

`TOOLS` is the union catalog used for introspection and schema documentation;
it is not handed wholesale to every model. The loader derives narrower,
immutable bases:

- `INTERACTIVE_TOOLS` combines local file/shell/search, web, memory, skills,
  watch/notification, preview, prompt, and delegated-agent capabilities.
- `COORDINATOR_TOOLS` focuses on spawning, inspecting, messaging, waiting for,
  cancelling, and closing workstreams, plus cluster visibility and the shared
  memory/skills surfaces.
- `TASK_AGENT_TOOLS` is the metadata-selected subset that the output-guard eval
  gives its agent. Sub-agents have their persona's tools.

Kind variants narrow descriptions and enums before a session sees them. MCP
tools are then appended to the applicable session/task-agent base, and dynamic
tool search may expose only the relevant subset to the model. Approval is
decided from the prepared action, not merely its verb: for example, `skills`
has read, activation, and write actions with different policy gates. A
sub-agent's calls are decided the same way. The JSON schemas in `turnstone/tools/`
are the authoritative catalog.

The tool name uses the `_agent` suffix — bare `task` collides with
chat-template channels on some local models.

### Prepare / Execute Pattern

Every tool has a `_prepare_{name}` method and a corresponding `_exec_{name}`
method on `ChatSession`:

```
_prepare_bash(call_id, args)   -> item dict with execute=self._exec_bash
_prepare_read_file(call_id, args) -> item dict with execute=self._exec_read_file
...
```

The prepare method validates inputs and builds the preview. The item dict
carries the validated data and a reference to the execute function. This
separation allows the UI to show previews before any side effects occur.

### Sub-agents

A `task_agent` call starts an interactive workstream on the parent's own
`SessionManager` and waits for it (`core/sub_agents.py`). The steps, on the
thread of the call:

1. `_prepare_task` freezes what is approved: the persona's snapshot, and the
   skill's id, version and text.
2. `_exec_sub_agent` registers for Stop, so a Stop, a close and a Ctrl-C reach
   the call from here on.
3. `SubAgentRunner.start` creates the workstream, hands over what
   `_sub_agent_task` collected (`become_sub_agent`), links its UI to the parent's
   (`core/sub_agent_ui.py`), and starts its one turn on a worker of its own.
4. The call waits (`SubAgentRun.wait`) for one event, which the end of the run
   and Stop both set.
5. It reads what the sub-agent did from its stored rows
   (`core/child_report.py`), however it ended.

The sub-agent's worker closes its workstream before it gives up its slot, so a
command left running can't wake it for a turn that nobody reads. By then
everything is saved, and it has answered what somebody wrote to it. A message
after that is refused like one to a closed workstream
(`ChatSession.close_queue`). A forced Stop is the exception: it gives up the
slot first and saves the last rows afterwards. The waiting side then closes the
sub-agent, which waits for those rows, and reads them after that. It waits until
that close is over or somebody presses Stop, and for what a stopped sub-agent
saves last at most 0.3 seconds, less on deeper levels. A row that is missing
then counts as UNKNOWN. Somebody can also close a sub-agent by itself while its
thread hangs. The waiting side looks for that once a second.

Each level starts, stops and closes only its own sub-agents, and they do the
same. A conversation gets its runner from the host's `InteractiveAdapter`, and a
sub-agent from the one that starts it. There are two levels: a session on the
last one has no runner, and so isn't offered `task_agent`. The general eval hands
in a stub that starts none.

### The Output-Guard Eval's Agent Loop

`turnstone-eval --output-guard subagent` measures `_run_agent()`, which runs a
multi-turn loop with a subset of tools and its own system prompt inside one
session, then returns the final content.

- **Tools**: `self._task_tools` (`TASK_AGENT_TOOLS` + MCP tools)
- **Turn limit**: controlled by `agent_max_turns` (default: `-1`, unlimited).
  When a limit is set and reached, the agent is forced to synthesize a final
  response without tools. When unlimited, the loop only exits when the model
  stops calling tools or hits `finish_reason: "length"`.
- **Retry**: each API call in the agent loop uses the same retry+backoff logic
  as the main loop's per-lane ladder (`_model_turn_with_retry`).
- **Context compaction**: the task lane resolves its own context window and
  applies the same soft warning, hard ceiling, recursive summarizer, and
  compact-and-retry overflow backstop as the foreground. The immutable
  system/skill/delegation prefix is reattached verbatim; only the autonomous
  suffix is summarized. The replaceable model context is separate from a
  purpose-built execution journal: it keeps the exact unresolved call batch,
  aggregate effect dispositions across a bounded tool-name set, and the latest
  100 clipped recall steps with bounded, digest-disambiguated identifiers.
  Resolved raw provider blocks and large tool payloads can therefore be released
  after compaction without erasing cancellation evidence. Successful replacement
  clears that task's file-read set and adds a resume nudge requiring exact files
  to be read again.
- **Finish reason handling**: `finish_reason: "length"` stops the agent early
  and returns whatever content was generated. `finish_reason: "content_filter"`
  returns a placeholder.

### MCP Tool Integration

`MCPClientManager` (`turnstone/core/mcp_client.py`) connects to external MCP servers
and exposes their tools alongside built-in tools. The MCP SDK is fully async; turnstone
bridges this with a background asyncio event loop in a daemon thread.

**Configuration sources:** MCP servers can be defined in config files (TOML/JSON)
or in the database via the admin UI. Database-backed definitions are managed
through the console admin panel's MCP Servers tab and stored in the
`mcp_servers` table. On startup, `load_mcp_config(storage=)` uses
first-match-wins priority: DB rows (if any enabled) take precedence over
config files. The console can trigger a cluster-wide reload (`POST
/_internal/mcp-reload`) that causes each node to call `reconcile_sync()`,
which diffs the running MCP connections against the current DB state and
adds, removes, or reconnects servers as needed.

**Lifecycle:**
1. `create_mcp_client()` reads server configs from TOML/JSON and database
2. `MCPClientManager.start()` launches the background event loop thread
3. `_connect_all()` connects to each server (stdio subprocess or HTTP) and negotiates the
   protocol revision: a `server/discover` probe adopts 2026-07-28 when the server offers it,
   and a server that refuses the probe gets the `initialize()` handshake, as in the SDK's own
   negotiation. It then lists the tools, converts schemas to OpenAI format, and detects
   `tools.listChanged` for push notifications
4. `ChatSession.__init__` receives the manager, builds `self._tools` (built-in + MCP),
   and registers a listener callback for tool-change notifications
5. `_prepare_tool()` routes MCP tools to `_prepare_mcp_tool()` / `_exec_mcp_tool()`
6. `_exec_mcp_tool()` calls `call_tool_sync()`, which submits the call to the async loop
   through `_submit_root()`, whose work shutdown drains before it stops the loop

**Tool refresh:** Two mechanisms keep tools up-to-date without restart:
- **Push:** Servers declaring `tools.listChanged` send `ToolListChangedNotification`;
  the registered `message_handler` triggers immediate single-server refresh. On a 2026-07-28
  connection the notifications arrive on a `subscriptions/listen` stream that the owner task
  holds open and reopens when the server ends it; a reopen after the server ended it refreshes
  the catalogs, since a notification may have been missed in between.
- **Manual:** `/mcp refresh [server]` calls `refresh_sync()` for on-demand refresh
  (also attempts reconnection for disconnected servers).

When tools change, `_rebuild_tools()` creates new `_tools`/`_tool_map` objects
(copy-on-write for thread safety) and notifies listener callbacks. Each `ChatSession`
rebuilds its `_tools` and `_task_tools` lists and reconstructs `ToolSearchManager`
(preserving expanded tools).

**Tool naming:** `mcp__{server}__{tool}` — double underscore delimiter, validated
at connection time (server names with `__` are rejected).

**Resilience:** Each MCP server has an independent circuit breaker that opens
after 3 consecutive transport failures (timeouts, broken pipes, connection
resets). Cooldown uses capped exponential backoff (30 s base, 5 min max) with
per-server jitter to avoid thundering herd. Protocol-level errors (`MCPError`)
from a healthy connection do not trip the breaker, and neither does a result
that does not match the protocol's schema or that the client refuses (a 2026-07-28
request for input). One malformed entry fails its whole
catalog list, so the connect publishes nothing and the server's status names
the entry and the field. The SDK stops checking each list or map at its first
malformed item, the catalog list and those inside an entry alike, so the status
counts only the errors reported for that entry and the page's own fields, and a
fix can reveal another error in the same entry or the next malformed entry. A
static server also withdraws the tools, resources
and prompts kept from its last good connect (syncing its prompt templates), and
is retried every 5 min rather than on the health loop's reconnect backoff. When
the cooldown expires (half-open), the next operation attempt triggers automatic
reconnection. Manual `/mcp refresh` also clears the circuit on success. All
sync bridge methods (`call_tool_sync`, `read_resource_sync`, `get_prompt_sync`,
`refresh_sync`) cancel orphaned futures on timeout to prevent coroutine
accumulation on the background event loop. Push notification refreshes are
debounced (5 s per server) to protect against notification storms. Operators
can force a catalog refresh or full reconnect from the admin panel; reconnects
clear the circuit breaker and run a fresh handshake. Transport stream
references are pre-closed before stack teardown to work around the MCP SDK's
anyio cancel-scope CPU busy-loop (SDK #2147).

**Error isolation:** Per-server connection/refresh failures are caught and logged; other servers
are unaffected. Tool execution errors return error strings to the LLM rather than crashing the
session. `classify_connect_failure` words a failed connect for the server's status and logs: it
digs the failure out of the SDK's task groups, puts a cause ahead of the teardown's side effects
(a closed stream, a closed connection), and names the HTTP status recorded off the wire (so the
wording does not depend on how the SDK reports it, and a status that ended the transport under a
later request or notification still shows), the TLS failure, the timeout or the invalid catalog
entry. It tells a dropped session from a URL with no MCP endpoint, and never quotes a header
httpx2 refused to send. Every connect's HTTP client fails an initialize answered with something
other than an MCP message (a web page, a proxy's sign-in page, a REST API's JSON) at once,
saying what came back (for a JSON-RPC error the SDK cannot read, the server's own error), where
the SDK would wait out the connect timeout; both checks also see a request redirected within its
origin. A `server/discover` probe answered that way fails the same, except that an error the SDK
cannot read is matched to the probe, so the connect falls back to `initialize`. A server whose
connect fails when a reload adds it stays registered with that error; the
health loop retries it as it does a server that failed at startup. With the health check turned
off, every reload starts a retry of the DB's servers that are not connected, without waiting for
it; removing or editing such a server cancels its retry first.

**Connection test:** `probe_http_server` (behind `POST /v1/api/admin/mcp-servers/test`) connects
once to a Streamable HTTP server with unsaved values, the way a static connect would: the same
TCP pre-flight, HTTP client, connect timeout and catalog discovery, run on a thread and event
loop of its own so an SDK fault cannot reach the console's loop, two at a time. A wall-clock
bound on that loop ends a test that a server holds past the connect timeout, such as by
trickling its answer to the request that ends the session. It records and publishes nothing. The
console checks a test's name, URL and headers as it checks a saved server's, at every write
(create, update, import, registry install).

**2026-07-28 connections:** Besides the negotiation and the listen stream above, the liveness
check sends `server/discover` in place of `ping`, which the revision drops. A shared server's
catalogs refresh when a list result's cache hint (`ttlMs`, at least 5 s) runs out, and resource
reads are cached for as long as their hint allows (see [Tools: Caching](tools.md#caching)). The
cache's store (`_ResponseCacheStore`) records which cache wrote each entry, so a purge picks one
server's or one user's entries without reading the SDK's cache keys, which the SDK keeps opaque
to stores. A tool call rejected for mismatched headers relists the tools and retries once, and
server log messages at or above `log_level` go to turnstone's log, capped at `WARNING`.

**Private SDK names:** turnstone uses an SDK internal only where the public API cannot do the
job, and so that a change fails loudly: `_within_origin`, the redirect rule the response hooks
apply (an import, so a rename fails at startup); httpx2's `Response._content`, to rewrite an
error answer the SDK could not match to its request (each use checks the rewrite took); and the
stdio spawn hook (#1226). `test_private_names_still_behave_as_relied_on` and
`test_spawn_hook_records_the_server_pid` fail on the dependency update that changes them.

**Registry discovery:** The console admin panel provides a registry discovery
surface backed by the official MCP Registry (registry.modelcontextprotocol.io).
`MCPRegistryClient` (`turnstone/core/mcp_registry.py`) is a standalone httpx2
async client that queries the registry's v0.1 API for server discovery. Search
results are annotated with installed status by cross-referencing the
`mcp_servers` table. Installation creates a DB row with `registry_name`,
`registry_version`, and `registry_meta` columns (migration 019), then triggers
cluster-wide node reload via `_notify_nodes_mcp_reload()`. The registry URL is
configurable via the `mcp.registry_url` setting for enterprise/private
registries.

### Provider Adapter Layer

> See also: [Core Engine Classes diagram](diagrams/png/03-core-engine-classes.png)

`ChatSession` is provider-agnostic and no longer owns mutable raw
provider/client/model handles. Its model state is one immutable
`ResolvedModelBinding`; all LLM communication passes through `model_turn()` and
the `LLMProvider` protocol (`turnstone/core/providers/_protocol.py`). The
in-memory history is canonical `Turn` IR. An OpenAI-like dict shape exists only
as a transient lowering bridge before each provider translates at the API
boundary.

```
ChatSession
    +-- ResolvedModelBinding
    |       +-- ModelLane (provider, client, model, capabilities, params)
    |       +-- immutable ModelConfig snapshot
    |       +-- registry generation
    |       |
    |       v
    |   model_turn(ModelLane, list[Turn])
    |       +-- lowering.py: Turn IR -> repaired provider-neutral wire dicts
    |       +-- LLMProvider.create_streaming() (single model transport call site)
    |               +--- OpenAIProvider --- OpenAI/vLLM/llama.cpp
    |               +--- AnthropicProvider --- Anthropic Messages API
    |               +--- GoogleProvider --- Gemini via /v1beta/openai/
    |
    +-- RerankLane (runtime, alias admission, registry/config witnesses)
            |
            v
        rerank(RerankLane, query, documents) --> Cohere/Jina-compatible endpoint
```

**Protocol methods:**

| Method | Purpose |
|--------|---------|
| `create_streaming()` | The one transport: streaming request, yields normalized `StreamChunk` objects (single-shot callers accumulate via `drain_stream()` into a `CompletionResult`) |
| `get_capabilities()` | Per-model flags (`ModelCapabilities`) |
| `convert_tools()` | Translate OpenAI tool schemas to provider format |
| `retryable_error_names` | Exception class names that trigger retry |
| `extract_reasoning_text()` | Walk stored `provider_blocks`, return concatenated reasoning text for UI rehydration (per-provider block-type knowledge: Anthropic `thinking`, OpenAI Responses `reasoning`, OpenAI Chat synthetic `reasoning_text`) |

**Normalized data types:**

| Type | Fields |
|------|--------|
| `StreamChunk` | `content_delta`, `reasoning_delta`, `tool_call_deltas`, `info_delta`, `usage`, `finish_reason`, `provider_blocks` |
| `CompletionResult` | `content`, `tool_calls`, `finish_reason`, `usage`, `provider_blocks` |
| `ModelLane` | Frozen per-loop provider/client/model binding, capabilities, sampling knobs, registry reference, and backend-auth seam |
| `RerankLane` | Frozen per-batch binding to a registry-owned rerank runtime, stable alias admission gate, and registry/config version witnesses |
| `ResolvedModelBinding` | A `ModelLane`, its immutable `ModelConfig`, and the registry generation read in the same snapshot |
| `ModelTurnResult` | Canonical assistant `Turn`, tool-call dispatch mirror, the offer (`ToolOffer`: the tool list the request sent, which is all its reply may call), serving-lane provenance, usage, and exact lowered wire facts |
| `ModelCapabilities` | `context_window`, `max_output_tokens`, `supports_temperature`, `token_param`, `thinking_mode`, `supports_effort`, `supports_web_search`, `supports_tool_search`, `supports_vision`, `supports_reasoning_replay`, `supports_verbosity`, `verbosity`, `supports_pro_mode`, `reasoning_mode` |
| `UsageInfo` | `prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_creation_tokens`, `cache_read_tokens` |

`ModelLane` is frozen: a model switch or registry reload produces a replacement
lane rather than mutating one in place. A holder of an old lane (for example, an
in-flight compaction or sub-agent) therefore completes against one coherent
backend binding or is cancelled; it never observes a mixture of old
endpoint/client state and new capabilities/configuration. Per-call operator
toggles that are intentionally live, such as reasoning replay, are re-read by
`model_turn()` through the lane's registry reference.

`RerankLane` is a deliberately narrow sibling rather than a subtype of
`ModelLane`: endpoint reranking does not construct an LLM provider or SDK
client. `ModelRegistry` owns the active rerank runtime, whose HTTP pool,
per-endpoint circuit breaker, and active-call retirement state are shared by
all sessions. Each retrieval batch resolves the Reranker alias and instruction
from one ConfigStore snapshot and binds the matching registry generation.
Relevant configuration changes retire the old runtime, reject new work on its
stale lanes, and close its transport after active calls drain; cap-only reloads
resize the stable alias admission gate without discarding the pool. Calibration
remains an isolated one-shot client and always closes it after the probe.

**OpenAIResponsesProvider** (`_openai_responses.py`): the commercial `openai` lane always uses
`/v1/responses`, translating the neutral message projection into Responses input items. The
capability table covers GPT-5.4 through GPT-5.6, GPT-6 models, search models, and audio roles.
Captured reasoning items can be replayed when the operator enables reasoning replay. Native search
replaces a visible client `web_search` tool on search-capable models; citations from `url_citation`
annotations are formatted as footnotes. Pre-5.6 GPT-5 models request extended prompt-cache retention
(`prompt_cache_retention: "24h"`); GPT-5.6 and the GPT-6 family, point releases included, use
`prompt_cache_options.ttl: "30m"`. Cache reads and writes are extracted from `cached_tokens` and
`cache_write_tokens`. Unknown models get generic defaults with `supports_vision=False` and use
client-side web search.

Responses replay preserves native assistant message boundaries, `commentary` / `final_answer`
phases, and their order among tool calls. Phase preservation does not depend on reasoning replay;
when reasoning replay is enabled, those items retain their native positions too. Hosted web search
and tool search items keep their native positions whatever the reasoning setting, for a model whose
capability row runs that tool; compatible endpoints and xAI leave them out. They go back without
their ids, which the API rejects when another endpoint minted them, and an item the API cannot
take back is left out and logged. A call to a tool that an earlier tool search loaded carries the
tool's namespace, which the API requires once the load is in the input. The provider matches
stored message text and call IDs against the lowered canonical history before restoring that
layout; repaired call arguments come from canonical fields. Generated citation footers remain
attached once to the last message. If edits make the layout ambiguous, replay uses current text
without guessing a phase. Explicitly foreign producer metadata is excluded; legacy untagged blocks
remain readable. See the [Responses input schema][responses-input-schema].

[responses-input-schema]: https://developers.openai.com/api/reference/python/resources/responses/methods/create

Per-model contracts (limits, effort levels, temperature handling) live in the capability rows and
their comments, not in this document. When a row sets `supports_mid_conversation_system`, leading
system/developer messages become `instructions`, while later ones keep their role and position in
`input`; the canonical Turn IR is unchanged. Rows without the flag join all system text into
`instructions`, and operator turns use the fold path.

The `openai-compatible` lane never consults the commercial table on either API surface. Chat
Completions uses `OpenAIChatCompletionsProvider`; the Responses pin uses
`OpenAIResponsesProvider(compat=True)`. A local server serves whatever the operator named it, so a
prefix collision with a cloud model ID must not inherit its sampling/effort contract. Every local
model gets plain defaults, commercial prompt-cache controls are not injected by model-name prefix,
and additional capabilities come from the model definition (`capabilities` JSON + `server_compat`),
matching the `anthropic-compatible` lane.
Native mid-conversation system messages remain disabled by default for compatible servers: a
server's chat template may require system messages at the beginning even when it exposes the
Responses API. These lanes keep using the existing folded operator reminders.

**AnthropicProvider** (`_anthropic.py`): translates the lowered provider-neutral wire dicts into
Anthropic content blocks. Leading `system`/`developer` messages go to the `system` parameter; on
rows with `supports_mid_conversation_system`, later operator turns stay inline as `system` messages
placed where the API accepts them (what the user sent while tools ran becomes a user turn if their
next message follows it), while other rows have already had them folded. Consecutive
`tool` results are grouped into user-role content blocks (`image_url` parts become Anthropic
`image` sources), and function-calling tool schemas become `input_schema`. The capability row
picks manual or adaptive thinking; on rows with `supports_effort`, the requested effort is sent as
`output_config.effort`, snapped to the row's `effort_levels`. Replaces the `web_search` function
tool with Anthropic's native `web_search_20250305` server-side tool — Claude decides when to
search, the API executes it, and results stream back as `server_tool_use` /
`web_search_tool_result` content blocks (emitted as `info_delta` for UI display). Automatic prompt
caching is enabled via top-level `cache_control: {"type": "ephemeral"}` — the API places the cache
breakpoint on the last cacheable block and advances it as conversations grow (90% input cost
reduction on cache hits, 1.25x write on first turn). Cache metrics (`cache_creation_input_tokens`,
`cache_read_input_tokens`) are extracted from the stream's usage events. The `anthropic` SDK is a
core dependency — the Anthropic provider is first-class alongside OpenAI.

The Anthropic provider requires SDK v2 at 2.17 or later (`anthropic>=2.17,<3`),
which sends API version `2026-10-21`. Its default client runs on HTTPX2, and a
mid-body connection death escapes `messages.stream()` as `APIConnectionError`
(or its `APITimeoutError` subclass) chained from the `httpx2` transport error,
the same shape the OpenAI v3 lanes raise; `transport_guarded` normalizes both
into the retryable `IncompleteStreamError`. Anything handed to the client
(`http_client`, timeouts, transports) must be an `httpx2` object.
API version `2026-10-21` refuses `temperature`, `top_p` and `top_k` on every
model, even at their defaults, so the `anthropic` lane never sends a
temperature, whatever a definition's capabilities claim. The
`anthropic-compatible` lane sends its capability-gated temperature in the
request's `extra_body` (None still omits the field), and an operator
`server_compat.extra_body` pin of the same key wins over the session value.
SDK v2 sends an API key as `Authorization: Bearer`; `create_client` installs
an HTTP-client `auth` hook on every Anthropic client holding an API key that
moves it back to `X-Api-Key`, the header SDK v1 used and the one Microsoft
Foundry reads keys from, and that client follows no redirects, because the
HTTP client strips only `Authorization` on a cross-host hop. A client built
with an auth token keeps the bearer. Credentials never ride `extra_headers`
on any lane: both SDKs merge caller headers over their own credential header,
so every adapter refuses `x-api-key` / `Authorization` entries at request
assembly, and a delegated credential rides `client.with_options(api_key=...)`.

**GoogleProvider** (`_google.py`): extends `OpenAIChatCompletionsProvider` for
the Gemini `/v1beta/openai/` endpoint. Uses a single default
`ModelCapabilities` (2M context window, 65K max output tokens,
`token_param=max_tokens`) since Google updates models frequently. No static
per-model capability table. Google's endpoint is wire-compatible with the
OpenAI SDK, so no extra dependency is needed.

**Factory functions** (`__init__.py`): `create_provider(name)` returns a
singleton provider instance (thread-safe). `create_client(name, base_url,
api_key)` creates the appropriate SDK client.

### Multi-Model Registry

`ModelRegistry` (`turnstone/core/model_registry.py`) manages named model
configurations so workstreams can use different LLM backends.

**Config format:**
```toml
[models.local]
base_url = "http://localhost:8000/v1"
model = "qwen3-32b"
max_concurrency = 1
# provider defaults to "openai"

[models.claude]
provider = "anthropic"
api_key = "sk-ant-..."
model = "claude-opus-4-6"
context_window = 200000

[models.openai]
base_url = "https://api.openai.com/v1"
api_key = "sk-..."
model = "gpt-5"
context_window = 400000

[models.gemini]
provider = "google"
model = "gemini-2.5-pro"

[model]
default = "local"
agent_model = "claude"
```

Each `[models.*]` entry produces a `ModelConfig` with a `provider` field
(default: `"openai"`). Supported values: `"openai"`, `"anthropic"`, `"google"`,
`"openai-compatible"`, and `"anthropic-compatible"`.

**Atomic bindings and reloads:** `ModelConfig` is frozen. Registry
`resolve_binding()` acquires the registry lock once and returns the client,
model ID, config, provider, and monotonic registry generation from the same
snapshot. `resolve_model_binding()` turns those values into one frozen
`ResolvedModelBinding` for `ChatSession`. A completed `reload()` increments the
registry generation; each new send compares by equality and replaces the whole
binding on mismatch. Failed reload validation changes neither maps nor
generation. If only non-transport fields changed, compatible client pools can
remain warm, but the session still receives a new coherent config/lane.

**Per-alias admission:** Each registry alias owns a stable, hot-resizable
`ModelAdmission`. `max_concurrency = 0` is unlimited; a positive value limits
simultaneous generations for that alias in one process. Every registry-backed
role carries the same gate on its `ModelLane`, so main turns, judges, task
agents, perception, compaction, and background generation coordinate through
one FIFO. Endpoint reranking carries the same gate on its `RerankLane`, so a
reranker alias cannot exceed that cap or bypass capacity shared with another
role. Speech-to-text and speech synthesis call the client directly
(`turnstone/core/audio.py`) and take the lane's gate themselves, after the
transcode; a streamed transcript holds its slot until the stream closes. A
voice request waits only as long as its browser caller allows (`acquire`'s
`timeout`: 15 seconds for dictation, counted from the request's arrival, and 0
for read-aloud, refused at once), then gets 429. Dictation waits for its
slot on four threads of its own per node, so those waits never hold the shared
workers the heartbeat and access checks use; a streamed transcript is still read
on them. Both HTTP dictation routes pass an absolute 25-second budget through
transcoding, admission, and credential minting. The backend client makes one
attempt; the provider transport recalculates the remaining time before each
network operation and shuts down active I/O when the deadline expires. Upload
and response reads share the same budget, including a streamed transcript's full
lifetime. DNS and all connection attempts share the smaller of the connect
timeout and that remaining budget. System DNS cannot be cancelled, so at most
four unfinished lookups may remain on daemon threads; expired lookups cannot
open a connection. A numeric address takes no lookup slot, so stuck lookups
never delay it. In-turn transcription keeps the model client's timeout and
retries. Two aliases never share a gate implicitly, even when their URLs are
identical. For calls with context-first request admission, `model_turn()`
admits the request before materializing attachment fallbacks; an oversized
refusal therefore invokes neither attachment resolution nor nested
perception/audio. Ordinary calls preserve their lowering cadence. Both paths
finish attachment materialization before acquiring model capacity, then hold
one lease across eager stream creation and the complete drain, releasing before
retry backoff. Capacity wait is credited out of deadline accounting, preventing
queued judges from spending their request budget before dispatch. The gate
survives cap-only reloads in place; the field is excluded from semantic
`ModelConfig` equality so a capacity edit does not reset judges or output-guard
state.

Primary loops, recursive compaction, judges, title generation, audio, and task
agents all consume `ModelLane` rather than inspecting provider/client handles.
A rebind is a lane change, so retry classification and result provenance come
from the lane that actually served the call. A recursive compaction pins one
lane for all leaf summaries and the merge; a hot reload never splices two model
definitions into one summary transaction.

Every accepted model turn carries an immutable provenance envelope captured
from that successful serving attempt: model alias, backend model ID, registry
generation, and the generation-pinned acting principal. It is stamped before
the result leaves `model_turn()` and persisted in the assistant row's existing
`meta` JSON, so a later hot reload, user rebind, or ambiguous storage
acknowledgement cannot relabel the output at commit time. The principal-bearing
envelope is internal audit metadata: ordinary history/SSE, coordinator
inspection, exports, and provider lowering do not expose it.

For browser-driven turns the principal is the authenticated initiator pinned to
the generation. Headless session-backed turns (CLI, eval, scheduled, and
internal work) stamp the effective owner credential principal they actually use;
only a truly ownerless direct model call records an empty principal. This fourth
axis remains private even where the three serving-kernel axes are logged for
retry and completion diagnostics.

**Model-backend authentication:** A model definition's `auth_mode` is one of
`static`, `entra_obo`, `entra_app`, or `rfc8693_obo`. Dynamic modes keep only
authorization parameters (`obo_audience`, and RFC 8693 `obo_scopes`) in the
immutable `ModelConfig`; access tokens are never stored on the registry client
or lane. `model_backend_auth.resolve_model_backend_auth_token()` joins that
pinned config with the initiating generation's principal and the process-owned
mint client immediately before dispatch. `model_turn()` checks cancellation
before and after the potentially blocking mint, then installs the credential
on a per-call `client.with_options(api_key=...)` clone that reuses the cached
transport.

Delegated modes fail closed without an initiating user. App identity does not
require one. A keyless dynamic alias always fails if minting is unavailable;
an alias with an explicit static key may fall back only when the operator has
not enabled `model.auth_fail_closed`. Registry install/reload refuses dynamic
auth when the process lacks the protected token store, and grant-profile
mismatches are surfaced at the swap boundary. The default `static` path does
not invoke any OIDC/OBO machinery. See
[Settings](settings.md#model-backend-authentication) and
[OIDC](oidc.md#model-gateway-credentials) for operator configuration.

**Per-model sampling overrides:** Each model can specify `temperature`,
`max_tokens`, and `reasoning_effort` to override the global defaults from
ConfigStore. When unset (`NULL`), the global default is used.

**Per-model reasoning persistence:** Two booleans on `model_definitions`
(migration 052) control how reasoning text round-trips:

* `surface_persisted_reasoning` (default `True`) — gates whether stored
  reasoning text is surfaced on `/history` payloads for UI rehydration.
  **Storage of reasoning bytes happens regardless of this flag** — they
  ride in `provider_data` independently. Phase-1 admin UI label "Surface
  persisted reasoning."
* `replay_reasoning_to_model` (default `False`) — gates whether stored
  reasoning blocks are sent back to the provider on subsequent turns.
  Capability-gated: `ModelCapabilities.supports_reasoning_replay` must
  also be `True` for the wire path to actually replay (canonical OpenAI
  gpt-5*/o-series, Grok and Anthropic Claude entries set it, as do the
  default rows of `anthropic`, for any id with no row, and of
  `anthropic-compatible`; models on `google` or `openai-compatible`,
  and unknown ones on `openai` or `xai`, default to `False`).

Three reasoning paths are recognised:

| Path | Provider | Capture | Persist | Replay |
|------|----------|---------|---------|--------|
| 1 | Anthropic Messages API | `thinking_delta` | `provider_blocks` (`type="thinking"`) | Verbatim via `_provider_content` |
| 2 | OpenAI Responses (GPT-5+, o-series) | `response.reasoning_text.delta` events | `provider_blocks` (`type="reasoning"`) — only when `include=["reasoning.encrypted_content"]` | `ResponseReasoningItemParam` input items |
| 3 | OpenAI Chat Completions (vLLM, llama.cpp, Gemini-compat) | `delta.reasoning_content` Pydantic extras | Synthetic `{type: "reasoning_text", text, source}` block stamped at end-of-stream | None — no API surface for replay on Chat Completions |

Cross-provider safety is enforced by `ANTHROPIC_VALID_BLOCK_TYPES` (a
shape filter in `_anthropic.py:_convert_messages`): foreign blocks
(OpenAI `reasoning`, synthetic `reasoning_text`) fall through to the
text+tool_calls rebuild path rather than reaching Anthropic's input
boundary as malformed content.

```toml
[models.local]
base_url = "http://localhost:8000/v1"
model = "qwen3-32b"
temperature = 0.7
max_tokens = 8192

[models.o3]
base_url = "https://api.openai.com/v1"
api_key = "sk-..."
model = "o3"
reasoning_effort = "high"
# temperature omitted — uses global default
```

An optional `[models.*.capabilities]` sub-table overrides per-model
`ModelCapabilities` flags (useful for local models whose capabilities
cannot be detected programmatically):

```toml
[models.qwen-vl]
base_url = "http://localhost:8000/v1"
model = "qwen-3.5-vl"

[models.qwen-vl.capabilities]
supports_vision = true
```

**Anthropic-compatible local servers (vLLM `/v1/messages`):** the
`"anthropic-compatible"` provider drives local servers that expose
Anthropic's Messages API for arbitrary checkpoints — vLLM's
`/v1/messages` endpoint, which requires a release with thinking-block
support in the Anthropic endpoint (post-2026-02-28; verified against
v0.22.1rc1). The lane reuses `AnthropicProvider` in compat mode: same
wire translation as the real Anthropic lane, but every model resolves to
the `_ANTHROPIC_COMPAT_DEFAULT` capabilities (200K context, 64K output,
`token_param=max_tokens`, `thinking_mode=none`, no native
web_search/tool_search, no vision) — the static Claude table never
applies to local checkpoints. `base_url` is required — the server root
WITHOUT `/v1` (the Anthropic SDK appends `/v1/messages`); a trailing
`/v1` pasted out of openai-compatible habit is stripped automatically,
and an empty value fails at client construction rather than falling
back to the commercial endpoint. Set a
placeholder `api_key` (e.g. `"dummy"`) for unauthenticated servers. Tool calling
needs the server started with `--enable-auto-tool-choice
--tool-call-parser <family>` plus the matching reasoning parser.
Per-model capability overrides opt in to what the checkpoint actually
supports:

```toml
[models.vllm-claude]
provider = "anthropic-compatible"
base_url = "http://localhost:8000"   # no /v1 — the SDK appends /v1/messages
api_key = "dummy"
model = "deepseek-ai/DeepSeek-V4-Flash"
context_window = 131072              # or 0 to ask the server at startup

[models.vllm-claude.capabilities]
supports_vision = true                    # multimodal checkpoints only
supports_mid_conversation_system = true   # template-dependent
thinking_mode = "manual"                  # session effort knob drives the template toggle
thinking_param = "enable_thinking"        # Qwen/Gemma key; "thinking" for Granite/DeepSeek
```

Reasoning control does NOT use Anthropic's `thinking` request param —
the levers live in the chat template, reached through
`chat_template_kwargs` in the request body. Two channels, dynamic first:

* **Session effort knob (dynamic).** Set the model's thinking mode to
  "Effort-knob controlled" in the admin Models form (or
  `thinking_mode = "manual"` + `thinking_param` under
  `[models.*.capabilities]`) and the provider maps the session's
  reasoning-effort knob onto the template toggle per-request: effort
  `none` sends `{<thinking_param>: false}`, any other level sends
  `true` — the same contract as the real lane's manual mode. ("Always
  on" / `thinking_mode = "adaptive"` instead always sends `true`: the
  model self-regulates, so the knob never force-disables — mirroring
  the native adaptive branch.) The graded effort value always rides
  alongside the toggle: under `effort_param` when the operator names
  the template's key, else under the conventional fallback key
  (`reasoning_effort`) on the anthropic-compatible lane — the user's
  effort setting always reaches the wire, and a template that doesn't
  reference the kwarg ignores it. On the openai-compatible lane the
  undeclared-key case rides the flat top-level `reasoning_effort`
  param instead (the documented compat field), forwarded verbatim.
  Optional `reasoning_effort_values` / `default_reasoning_effort`
  validate the knob before it reaches the server; without declared
  values the knob is forwarded as-is. The knob is ordinal, and validation
  respects that: an off-list knob value rounds UP onto the declared
  list and a value above the ceiling rides the ceiling
  (`snap_reasoning_effort`) — asking for more effort than the model
  declares never falls back to a lower default tier.  The knob's
  `none` position is forwarded verbatim when the model declares an
  explicit `none` level (gpt-5.1+, grok-4.3) — omitting it there would
  leave a reasoning-on server default (e.g. gpt-5.5's `medium`) in
  charge of a knob that promises off — and omitted otherwise; `none`
  is never a snap target for other positions.
  `default_reasoning_effort` only catches values the ordinal snap
  cannot rank (custom strings). Declare values that match the
  template's documented vocabulary: for DeepSeek-V4, which officially
  accepts `high`/`max` (Think High is the default thinking tier;
  `low`/`medium` alias to `high`, `xhigh` to `max`), a
  `("high", "max")` values list reproduces the official aliasing
  exactly — `low`/`medium` round up to `high`, `xhigh` to `max` —
  and freeform passthrough matches it too. To map an undocumented
  template, probe with per-request `chat_template_kwargs` and compare
  `input_tokens`. Setting `effort_param` also suppresses the
  flat top-level `reasoning_effort` request param on the
  openai-compatible lane — the template channel replaces it, never
  doubles it. With the default `thinking_mode = "none"` nothing is
  injected and the server's template default decides.

  Upgrade note: before 1.7.0a7 the openai-compatible lane sent the
  toggle unconditionally `true` whenever thinking mode was enabled. A
  stored per-model `reasoning_effort = "none"` now disables thinking
  on such models — pick any real level (or clear the override) to keep
  it on. Also since 1.7.0a7 the effort level itself always reaches the
  wire on the local lanes (previously dropped unless
  `reasoning_effort_values` was declared): flat `reasoning_effort` on
  openai-compatible, the `effort_param`-or-fallback template key on
  anthropic-compatible when reasoning control is engaged.
* **Operator pin (static).** Entries under `{"chat_template_kwargs":
  ...}` in the admin Models extra-body field ride the SDK's
  `extra_body` unconditionally and win over the knob mapping on key
  collision — e.g. pin `{"enable_thinking": true}` to keep thinking on
  regardless of the session knob. (Server type and API surface remain
  openai-compatible-only knobs and stay hidden for this provider.)

The same knob mapping drives the `openai-compatible` lane's Chat
Completions requests — `merge_reasoning_template_kwargs` is shared by
both local-server lanes, so `thinking_mode`/`thinking_param`/
`effort_param` mean the same thing whichever endpoint serves the model.
Only the Responses API surface (native reasoning) ignores it.

The console surfaces this projection as an *effective effort ladder*:
the admin model form's per-model effort select annotates each position
with what the request will carry, in plain words — a position whose
delivered level matches its name stays plain ("Max"), a snapped
position says so ("Low — sends high"), the none position warns
"thinking stays on" on a local adaptive lane and says "model sets
effort" on the native Anthropic one, and budget detail lives in the
tooltip. A position is never labeled after a sibling that shares its
wire (that rendered "Max (= minimal)", implying a downgrade the wire
doesn't contain). Computed server-side by `providers/effort_ladder.py`
from the same mapping functions the providers use at request time and
served by `POST /v1/api/admin/models/effort-ladder`. The ladder
describes what Turnstone sends — a server-side template may alias
further (DeepSeek-V4 folds `low`/`medium` into its default `high`
tier).

The `anthropic-compatible` lane never sends Anthropic's native
`thinking`/`output_config` params — they are not in vLLM's request
schema. The real `anthropic` provider is unaffected: official Claude
models keep native thinking, budget mapping, and `output_config`
effort. A gateway fronting *real* Claude on a Messages-shaped URL
(e.g. a LiteLLM `anthropic/` route to the Claude API) should use
`provider = "anthropic"` with a custom `base_url`, which keeps the
native thinking params; any other model behind a Messages-shaped API
belongs on `anthropic-compatible`. The capability row comes from the
model name the definition sends, so a gateway name that no row
matches gets the default row, which thinks adaptively: a model that
takes a thinking budget needs a name its own row matches, such as
its Anthropic id, or `thinking_mode` set to `manual` in the
definition's capabilities, plus `supports_effort` set to `false`
unless the model accepts `output_config` effort. When the models
load, the registry logs one warning per name that has no row of its
own, including a newer release that runs on an older model's row.

Verified quirks of vLLM's Anthropic endpoint:

* The `thinking` request param is silently dropped — use
  `chat_template_kwargs` (above) to control reasoning.
* `stop_sequences` cut the raw stream wherever the text appears —
  including inside thinking — and report `end_turn` with
  `stop_sequence=None`. Turnstone does not send stop sequences from
  this provider.
* No cache telemetry: `usage` carries input/output token counts only
  (no `cache_creation_input_tokens` / `cache_read_input_tokens`).
* Images require a multimodal checkpoint — text-only models return a
  500 on image blocks, so `supports_vision` stays opt-in per model.
* Mid-conversation `role: "system"` turns are template-dependent —
  opt in per model via `supports_mid_conversation_system`.

**Database model definitions:** On server entry points, models can also be
defined in the `model_definitions` table (admin Models tab). DB models support
the same per-model sampling overrides and per-alias `max_concurrency`.
Config.toml models override DB models with the same alias in-memory (the DB
rows are never modified).

**Lifecycle:**
1. `load_model_registry()` loads DB model definitions (if storage available),
   then overlays `[models.*]` from config.toml. The CLI additionally builds a
   `"default"` entry from its `--base-url`/`--model`/`--api-key` args when
   nothing else defines a model; the server has no bootstrap endpoint. A
   definition whose `context_window` is `0` is auto-detected per definition:
   from the provider's capability table, or by asking the definition's own
   endpoint (vLLM `max_model_len`, llama.cpp `n_ctx_train`, a gateway's
   `context_length`), with `32768` and
   a startup warning as the last resort
2. The registry is passed to the session factory closure in both `cli.py` and
   `server.py`; each workstream resolves its model on creation
3. `ModelRegistry.get_client()` lazily creates SDK client instances via
   `create_client()` — `OpenAI` for the openai provider, `Anthropic` for
   the anthropic provider (thread-safe via `_client_lock`)
4. `ModelRegistry.get_provider()` lazily creates `LLMProvider` instances via
   `create_provider()` (also cached and thread-safe)
5. `/model` command shows available models; `/model <alias>` switches the
   active workstream's client, model, context window, and per-model sampling
   parameters
6. `_primary_model_turn()` runs each turn on the session's own lane; a model
   that fails is never retried on another (`[model].fallback` was removed in
   #1359)
7. A sub-agent runs on the model that its call names, else on the task model
   (the `model.task_alias` setting, else `[model].task_model`, else
   `[model].agent_model`), which can be a cheaper one, else on its caller's

**Per-workstream selection:** `POST /v1/api/workstreams/new` accepts an optional
`"model"` field; without one the workstream runs on the default alias. A
`skill` never selects the model or its sampling settings.

**Routing never substitutes a model.** The default is the `model.default_alias`
setting, else `[model].default`, else the model named `default`, else the first
chat model defined (`serves_chat`: not a reranker or speech model), whether or
not it loaded; adding or enabling the first chat model in the Models tab stores
it as the setting when none is stored (nothing else does, so a reset stays
reset), and nodes read it with their model definitions (at a Sync, or at the
secret-store refresh, which reloads changed settings too), so a cluster's
default is uniform. The registry holds only the loader's values, and the
settings apply where they are read (`ModelRegistry.effective_default`,
`resolve_agent_alias`, `resolve_agent_effort`), so a changed or cleared setting
takes effect at once. When a routing alias (the default, the task model, the
coordinator model, the channel model) isn't loaded, a create that relies on it
fails with a 503 whose body carries `"code": "model_not_loaded"`, and no other
model is used. The console refuses to delete, disable or rename a model one of
those settings names, unless it is the last enabled model.

### Tool Output Truncation

`turnstone.core.truncation` provides the policy-free truncation primitive used
across tool results, judge projections, compaction blocks, task-agent/recall
clips, skill guidance, web extraction/search snippets, reasoning display, and
watch output. It returns both the bounded text and explicit source-coverage
metadata (`original_chars`, `retained_chars`, `omitted_chars`); callers never
infer loss by comparing rendered string lengths. Every positive cap includes
the omission marker itself, and even a one-character cap emits an ellipsis
instead of failing open through a `[-0:]` tail slice.

The main tool-result path uses a head-and-tail projection bounded by
`tool_truncation`:

```
... [N chars truncated — output exceeded LIMIT char limit] ...
```

When the limit could have held the output but its producer retained less than
the whole, the marker says `M of O chars retained` instead of blaming a limit
that was never exceeded.

In automatic mode every tool result uses at most 20% of the result batch's
remaining model-input allowance: a batch of results must leave room for its
siblings and for the model's own turn, and a result also travels the event
stream as one server-sent event whose consumers bound event size. A tool whose
formatter owns a degradation ladder (`search`, `inspect_workstream`) is handed
an estimate of that cap up front, so the ladder degrades to a tier the fold
admits whole instead of the fold head/tail-clipping what the formatter kept on
purpose. The estimate is made before siblings in the batch and a mid-turn
compaction can move the cap, so it sizes what an executor produces and never
replaces the fold's own decision; inside a task agent it is the agent's own
clip, and an estimate too small to carry a counted marker predicts compaction,
so a ladder keeps its own budget there. A `bash_output` read is bounded the
same way: it returns whole lines up to the estimate and leaves the rest unread
for the next call, so a delta the fold has to cut, consuming its elided middle,
is the exception rather than the rule, and an exhausted estimate reads at most
one line. A filtered read scans a bounded span of the delta, at most eight
times what it can return, so each call is bounded and still advances the
cursor. A `bash_output` result the fold must admit at an exhausted allowance
takes the guaranteed floor rather than the drop notice, because its delta was
consumed in producing it and could never be re-read. When a `bash_output`
delta is cut nonetheless, by the fold or by a task agent's clip, its marker
also says that the consumed output cannot be re-read, unless the cap is too
tight to carry both the notice and some source text. The allowance is measured
after the existing prompt, response reserve, and safety margin; parallel
siblings share one snapshot, then the running aggregate budget is debited after
each result. An allowance too small to carry a counted marker (128 characters)
takes the zero-budget doors instead of rendering a bare fragment that reads as
complete: small results pass verbatim through the per-batch grace pool and the
rest get the drop notice. A positive
`--tool-truncation <chars>` override replaces the percentage default with one
fixed cap, while the running remaining-context budget remains authoritative.
Every automatic cap is also bounded by the session ceiling of 20% of the
context window, and every cap, automatic or manual, by the `tools.truncation`
maximum (16 Mi characters).

The fold is the only place a main-session result is cut. Executors hand it
their complete result, so the marker's omitted count is the producer's real
size rather than the size of an earlier projection. The one exception is a
`wait_for_workstream` result: admission fits its children's messages inside the
JSON to the cap the fold applies, each cut message marked with its whole length,
and the fold cuts only a result still too wide for the room with every message
cut to nothing. The provisional copy an executor passes to `on_tool_result` is
capped separately for display and never becomes model context.

Executor streaming and `on_tool_result` are provisional display channels, not
model context. The result fold applies context sizing and output guarding once,
then uses one final scalar for the in-memory TOOL turn, the accepted live event,
and the durable TOOL `content` column. Resume reconstructs that stored scalar
without re-truncating it, so a model never receives a longer live bash result
and a shorter impersonation of the same result after rehydration. A later
compaction may replace the whole turn with an explicitly labeled summary; that
is a different evidence transformation, not replay of the TOOL row.

Streaming producers do not allocate their complete output before applying this
policy. Foreground `bash` and `diff_file` retain half the session cap at each
edge, and never less than a task agent's guard window, in a bounded
prefix/suffix buffer, so the fold still cuts once at every size: below the
retention the executor hands over the complete output, and above it the retained
edges together with the true character count, from which the fold renders once,
so its marker reports omission against the real output rather than against an
earlier rendering. The buffer holds a margin more at each edge, where the fold
finds the rest of a credential that its cut runs through. The
shell drains read both pipes in 64K-character chunks. Foreground bash captures
stdout and stderr separately and presents stdout followed by the stderr lines,
each prefixed once with `[stderr]`, joining the two captures as edges rather
than as rendered text; one arrival-ordered capture would let a stderr record
land inside an unfinished stdout line. A background shell bounds each logical
line at half its buffer with a single-line marker, so a record stays one line
for the cursor, the filter, and the `[stderr]` prefix and survives the lines
that follow it; the fold's marker then counts against that bounded record. The
truncation marker is visible to the
model, so omitted content cannot impersonate complete evidence.

A cut can run through a credential, and no rule of the output guard matches the
piece that is left. So the fold looks at each cut with the guard's own rules and
puts the redaction marker in place of such a piece (`redact_at_cuts`). The guard
and its judge then read exactly what the model gets, and the text carries the
finding to them (`CutText`). Some rules take all text up to a quote, a space, an
`@` or a key's END line, however far away that is. At a cut, narrower ones stand
in for them (`_RULES_AT_A_CUT`), so that ordinary text stays. A child's message
inside a `wait_for_workstream` result ends with the marker, without the name in
front of the credential and with a space behind it (`redact_at_end`): the guard
reads that JSON as text, where a value on a message's last line would run on
into the next child's.

Two more rules keep the cap honest end to end. Secret redaction can lengthen a
cut result past its cap, so such a result is cut again at the drain's limit
before folding: the guarded rendering is split at the drain's marker and its
two edges re-render as edges, so the second cut never runs into the first
marker, no redaction marker is cut in two, and the omitted count still includes
the middle the drain removed. A
`wait_for_workstream` result the drain fitted and admitted whole is fitted again
at the drain's limit, so its messages absorb what redaction added; one whose
guarded JSON no longer parses is cut at that limit like any result. A result
the guard left alone, any other one the drain admitted whole, or one whose text
no longer locates the marker exactly once passes as the guard left it: what the
guard produced is what the model sees, and the pre-send hard-compaction guard
remains the backstop for a batch that grew past its allowance. The drain keeps
only its renderings across the guard, so an executor's complete result is
released once rendered rather than held across the guard's judge round trips.

A sub-agent's results pass here like any conversation's. The agent loop of the
output-guard eval, on which no sub-agent runs, cuts them its own way: the guard
scans a bounded window of a result that reaches past that loop's clip, so a
credential straddling the clip boundary is seen whole and redacted while a tool
server never controls how much text the guard scans; a capture's window is
rendered from its source in the head mode the clip uses, so the text the agent
receives is a prefix of the text the guard scanned. The window is itself clipped
with the result's true size before the guard runs, so a redaction that shrinks
it below the clip still leaves the result marked as cut, and the recall
projection of the step carries that same size. Because the guard reads past the
clip, a finding on a result the clip then cuts may concern text the agent never
receives, and the agent's advisory says so.

Provider tool names are normalized before any of these policies are looked up.

#### Surface-specific policies

The renderer is shared where the operation is syntactic; the selection policy
is not forced into one shape where doing so would discard semantics:

| Surface | Policy | Why |
|---|---|---|
| tool results, including `bash`, `bash_output`, and `diff_file` | shared exact-cap head + tail; 20% of the batch's remaining input allowance in automatic mode | preserves setup and terminal disposition without letting one result crowd out its siblings or the model's turn; a result also rides the event stream as one bounded server-sent event |
| eval-agent/recall clips, skill guidance, watch/reasoning display | shared exact-cap head; the eval agent's cut `bash_output` delta carries the consumed notice | these consumers operate on an ordered prefix and need an honest cutoff; watch polls compare by their head at the cap, so consecutive polls with the same head compare equal whatever the marker says |
| judge argument fields | head of the budget plus a counted note that is extra to the budget | one budget is divided across many fields, so budgets smaller than the note are routine, and a field shown empty would read to the judge as an edit that replaces nothing |
| judge conversation | shared exact-cap head + tail: the user's messages share their room, one tool result or notice has a fixed share of the judge's budget, a call of the assistant's is cut only without room | the judge rules on what the user said, so a cut there holds its approval, while a large result must not push out the turn |
| compaction blocks | shared exact-cap 2/3 head + 1/3 tail; an earlier compaction's summary is read whole, with what was added to it, up to half of what one request of the summarizer holds | preserves more opening context while retaining the conclusion; an earlier summary is all there is left of what came before it |
| `search`, `inspect_workstream` | bespoke degradation ladder sized to the fold's cap, then the fold's cut as a backstop | generic head/tail would silently drop middle files or middle messages the formatter deliberately kept |
| `wait_for_workstream` | the executor returns the result whole and admission fits it to the cap the fold applies, after any mid-turn compaction, the batch's earlier results and the structural floor: as many children's messages as fit stay whole, status texts first and then the smallest, and the rest share what is left, each cut from the end and marked `truncated` with `message_chars`; fitted again after redaction lengthens it, with the fold's cut the backstop for a result too wide even with every message cut to nothing | a head/tail cut of the JSON would drop children's entries (their ids and states) along with their text, an estimate made when the wait returns can't see the compaction or the siblings that move the cap, and keeping the smallest whole cuts the fewest messages, so the fewest need a follow-up read |
| `web_search` snippets and `web_fetch` text | shared exact-cap head within surface-specific result/document budgets | search snippets and top-heavy pages are ordered prefixes; the web document share still scales with the pinned lane |
| PDF extraction | context/capability document budget plus byte/page/worker limits; the isolated worker reports the true size and hands over its bounded prefix, and the parent renders the marker with the shared primitive (a zero allowance still returns the marker as a receipt of what was dropped) | the worker runs under `-E -P` with a deliberately minimal import path, so rendering in the parent keeps one copy of the primitive instead of a worker-side twin |
| provider/transport streams | protocol token/byte/timeout limits | byte and token boundaries cannot be represented honestly as a character-slice policy |

Thus “standardized truncation” means one exact-cap rendering and metadata
contract, not one content-selection algorithm for unrelated evidence types.

During the send loop the limit is additionally capped by the remaining
context budget, and three guarantees apply when that budget reaches zero
(#883):

- **Structural floor** — orchestration handles (`spawn_workstream`,
  `spawn_batch`, `wait_for_workstream`, `tasks`) and error results are
  always admitted up to a guaranteed floor (2048 chars, head+tail beyond
  it), because a lost `ws_id` or a masked failure wedges the session; at
  an exhausted allowance a `bash_output` delta takes the same floor because
  it was consumed in producing it and could never be re-read.
- **Small-result pass** — results at or under the floor pass verbatim,
  funded from a bounded per-batch grace pool (2× the floor) so a wide
  batch of small results cannot collectively bypass budget accounting;
  past the pool they get the drop notice instead.
- **Honest drop notice** — a bulky non-structural result is replaced by an
  explicit `Error: tool result dropped — context budget exhausted…` notice
  stating the call ran but its output could not be admitted (never a
  successful-looking trim).

A zero budget also triggers one mid-turn auto-compaction before results are
sized. With `max_tokens ≥ context_window/4` the response reserve zeroes the
budget near 70% fullness — below the default 80% auto-compact threshold —
and without this trigger a session could idle in that band indefinitely
with every tool result floored or dropped. The trigger keys on the
exhausted budget itself, not on any threshold, so it composes with any
operator-set `auto_compact_pct`: with thresholds below the zero point the
ordinary owed-compaction paths fire first and this trigger degrades to a
backstop for the cases where they bailed or freed too little.

---

## Persistence

### Canonical Trajectory

The durable and in-memory conversation shape is the provider-neutral `Turn`
from `turnstone.core.trajectory`. It is flat and role-discriminated: portable
text and content-addressed `AttachmentRef` values form `content`; assistant
turns may carry byte-exact `ToolCall` arguments; tool turns link back by call
ID; and provenance, SSE cursors, effect records, and display-only facts live in
wire-invisible `TurnMeta`. Lowering tells the model two of its facts in words:
who sent a message in a shared workstream, and the time.

**Time.** The clock is read once, when a user message or a tool result enters
the conversation, and the time is stored with that turn. A message sent while
tools run goes in with their results as an operator turn, which stores none; the
operator turn that the loop goes on from after a compaction stores one, and the
notices that woke the agent store the time of the wake.
Lowering (`add_times`) renders it: a tool result closes with when it was
received and how long the call ran, and the first message, or one that comes ten
minutes or more after the last time the model was given, is followed by an
operator turn with the current time. A turn's rendering depends only on the
turns before it, so nothing already sent changes. The system prompt holds the
time the workstream started and the names of the server's time zone, never the
current time, which would change the cached prefix.
`turnstone/core/turn_clock.py` has the wording.

`ProviderNative` is the one opaque lane for reasoning and server-side tool
blocks that cannot be normalized safely. It replays only to its producing
provider; another provider rebuilds the request from neutral fields. Signed,
encrypted, and structured blocks remain opaque. Only assistant turns carry the
lane, and trust-boundary lowering never edits it: it replays as the provider
returned it, which on a hosted-search turn includes the search results and
citations (page titles, quoted text, encrypted page content), text from outside
that no text pass reaches; the operator declaration says a block inside the
model's own turns, these included, is never the operator's. Attachment bytes
never ride in a `Turn`; each output boundary resolves its ordered references
from the blob store.

Storage rehydrates canonical Turns, and `model_turn()` is the sole lowering and
re-ingest boundary. OpenAI-like dict adapters remain a compatibility bridge for
legacy consumers, not a second source of trajectory truth.

### Storage Architecture

Persistence is managed by the `turnstone.core.storage` package — a pluggable
backend behind a `StorageBackend` protocol. The `memory.py` facade provides
backward-compatible module-level functions that delegate to the active backend.

```
ChatSession / SessionManager / HTTP lifecycle
        |
        +-- generation FIFO durability / StateWriter incarnation fence
        v
    memory.py + storage._registry
        ↓
  ┌─────────────┐    ┌──────────────────┐
  │ SQLiteBackend │    │ PostgreSQLBackend │
  │ (FTS5 search) │    │ (tsvector/ILIKE)  │
  └─────────────┘    └──────────────────┘
        ↓                     ↓
    storage._schema  (current metadata / create-all SQLAlchemy tables)
        ↓
    storage._migrate  (parallel, manually maintained Alembic history)
```

**SQLite** is the default (zero-config, single file at `.turnstone.db`).
**PostgreSQL** is the production backend (connection pooling, `tsvector`
full-text search). Select via `[database]` in `config.toml`, CLI flags, or
environment variables (`TURNSTONE_DB_BACKEND`, `TURNSTONE_DB_URL`).

Schema migrations are managed by Alembic and run automatically on startup;
a migration that fails stops the start, on SQLite as on PostgreSQL.
Existing SQLite databases created before the migration system are auto-stamped
at the baseline revision.

### Tables

The complete schema includes governance, identity, project, attachment, model,
and operations tables. The lifecycle/trajectory core is:

```sql
structured_memories
  memory_id, name, type, scope, scope_id, content, timestamps, access counters

workstreams
  ws_id       TEXT PRIMARY KEY        -- logical workstream identity
  node_id     TEXT                    -- node that created the row
  user_id     TEXT                    -- owner
  alias       TEXT UNIQUE
  title       TEXT
  name        TEXT NOT NULL
  state       TEXT NOT NULL           -- creating | live states | closed/deleted
  kind        TEXT NOT NULL           -- interactive | coordinator
  parent_ws_id, project_id, persona, skill_id, skill_version
  parent_call_id    TEXT              -- the parent's call that started this sub-agent
  created, updated
  lease_holder      TEXT              -- owner-lease holder (manager instance + boot)
  lease_node_id     TEXT              -- holder's node; routing hint
  lease_epoch       BIGINT NOT NULL   -- fencing epoch, grows within one incarnation
  lease_expires_ms  BIGINT            -- expiry on the database clock

conversations
  id            INTEGER PRIMARY KEY AUTOINCREMENT
  ws_id         TEXT NOT NULL
  timestamp     TEXT NOT NULL
  role          TEXT NOT NULL        -- user | assistant | tool | system
  content       TEXT
  tool_name     TEXT
  tool_call_id  TEXT                 -- links TOOL Turn to assistant call
  tool_calls    TEXT                 -- assistant ToolCall tuple as JSON
  provider_data TEXT                 -- opaque producer-native block lane
  _source       TEXT                 -- operator/compaction provenance
  event_id      BIGINT               -- per-workstream SSE resume cursor
  is_error      BOOLEAN
  attachments   TEXT                 -- ordered content-addressed refs
  meta          TEXT                 -- source/effect/preview/time/early finish/model provenance
  commit_key    TEXT                 -- nullable idempotent live-row identity

  UNIQUE (ws_id, commit_key) WHERE commit_key IS NOT NULL

workstream_config
  ws_id       TEXT NOT NULL          -- composite PK with key
  key         TEXT NOT NULL
  value       TEXT
  -- private durable incarnation token also lives here but is filtered from
  -- every ordinary config read/snapshot

memory_index_snapshots
  ws_id                     TEXT PRIMARY KEY -- one binding per durable workstream row
  principal_id, project_id, project_name     -- first-admission witnesses
  visibility_key, content, format_version
  entry_count, char_count, invalid_description_count, captured_at

conversations_fts                    -- SQLite FTS5 virtual table (optional)
  content     (content=conversations, content_rowid=id)
```

Current metadata and create-all definitions live in `storage/_schema.py`
(SQLAlchemy Core `Table` objects). Alembic revisions are a parallel, manually
maintained history rather than generated from that module; schema-parity tests
keep the two definitions aligned.

### StorageBackend Protocol

| Method | Purpose |
|--------|---------|
| `register_workstream(..., fork_reservation_token=...)` | Atomically reserve a live ID and insert its row plus private reservation token; report current-row collisions |
| `ensure_workstream_incarnation_snapshot(ws_id)` | Lock and return one exact row plus its private token, installing a token atomically for legacy rows |
| `finalize_deferred_create(...)` | Apply alias/config/node writes only if row and token still match |
| `publish_deferred_create(ws_id, token)` | Compare-and-swap the exact reservation from `creating` to `idle` |
| `delete_workstream_if_fork_reserved(ws_id, token)` | Hard-delete only the exact durable incarnation that owns the token |
| `delete_stale_creating_reservations(...)` | Atomically reap eligible crash-abandoned reservations (no live lease) with complete dependent and attachment-refcount cleanup |
| `acquire_workstream_lease(ws_id, *, incarnation_token, holder, ...)` | Grant one exact incarnation's owner lease at a new epoch, or refuse a live lease another holder owns (PostgreSQL) |
| `renew_workstream_leases(holder, fences, *, ttl_seconds)` | Extend every listed lease the holder still owns (in batches of 450, each in its own transaction, skipping rows another transaction holds on PostgreSQL); return the IDs it still owns |
| `release_workstream_lease(fence)` | Clear one exact acquisition, keeping its epoch |
| `save_message(ws_id, role, content, ...)` | Persist one canonical-turn row and its side channels |
| `load_message_turns(ws_id, checkpointed=True)` | Rehydrate canonical `Turn` objects, bounded by the latest valid compaction checkpoint |
| `load_messages(ws_id, include_compaction=...)` | Materialized display/export projection; optionally surface compaction cards |
| `clone_workstream(source, destination, ..., expected_session=...)` | Transactionally compare source and destination incarnations, authorize, and copy canonical history/config/project/attachment ownership |
| `get_memory_index_snapshot(ws_id)` | Load the immutable memory-index binding without creating it |
| `acquire_memory_index_snapshot(ws_id, principal_id, commit_context=...)` | Transactionally resolve first-admission visibility, capture or load one immutable index, and let the caller validate before commit |
| `get_compaction_watermark/floor/checkpoint(...)` | Maintain resume checkpoints without deleting audit history |
| `update_workstream_state(...)` | Persist a lifecycle state after manager/state-writer fencing |
| `resolve_workstream(alias_or_id)` | Resolve alias, exact ID, or ID prefix |
| `search_history(...)` | Full-text search (FTS5 on SQLite, tsvector on PostgreSQL) |
| `close()` | Release resources (connection pool, engine) |

Every session-owned write also accepts `lease: LeaseFence | None`; see
[Workstream Owner Lease](#workstream-owner-lease) for the admission rule.
`clone_workstream` is guarded by the destination's reservation token
instead: the fork's row is provisional and leased by its creator.

### Database Configuration

```toml
[database]
backend = "sqlite"                  # "sqlite" | "postgresql"
path = ".turnstone.db"              # SQLite file path
url = ""                            # PostgreSQL connection URL
pool_size = 2                       # PostgreSQL connection pool size (per process)
```

Environment variables: `TURNSTONE_DB_BACKEND`, `TURNSTONE_DB_URL`, `TURNSTONE_DB_PATH`,
`TURNSTONE_DB_POOL_SIZE`.

The default pool is intentionally small (2 base + 3 overflow = 5 per process)
because most database operations are short-burst queries. Atomic workstream
forks are the deliberate exception: their serializable history/configuration/
attachment clone can hold a connection for longer. For clusters with many nodes
sharing PostgreSQL, use [PgBouncer](pgbouncer.md) in transaction pooling mode
and size its server pool for expected concurrent fork traffic.

### Persistence and Resume

`ws_id` is the persistent conversation/lifecycle identity. There is no
separate `session_id`: `workstreams` holds lifecycle, owner, kind, hierarchy,
project, and display metadata, while `conversations` stores the append-only
trajectory. `node_id` records creation origin and remains a maintenance hint.
The nullable `required_node_id` column independently records execution
eligibility. Console routing checks that requirement before cached placement
overrides or rendezvous; manager create/open and core resume enforce it at the
executor. The requirement survives residency changes and close. Ordinary
operations cannot alter it in place; an explicitly targeted fork creates a new
identity with its own requirement. Legacy rows remain unbound.

Affinity does not establish exclusive live ownership; the
[owner lease](#workstream-owner-lease) does. A future same-ID live migration
would still need a handoff that asks the current holder to release. The router
reads requirements from storage on every resolution, so future authorized
changes need no permanent policy-cache invalidation. A handoff must report
temporary unavailability to channel recovery, rather than a clean
absent-workstream result that starts a new fork.

`ChatSession.messages` is `list[Turn]`. Persistence serializes the neutral
fields, opaque provider-native lane, attachment references, SSE cursor, and
side metadata independently. Provider lowering is never stored as canonical
history. TOOL Turns may carry a wire-invisible typed `EffectStatus` in `meta`:
`committed`, `none`, `unknown`, `partial`, or `rolled_back`. Ordinary completed
results can leave the field unset; cancellation/compensation paths use it when
deterministic consumers must distinguish “definitely did nothing” from “may
have acted.” The prose result remains what the model sees.

**Auto-titling:** After the first complete exchange, auxiliary model work
generates a bounded title and stores it in `workstreams.title`. It runs through
the same immutable lane/`model_turn()` seam as other model-backed roles and is
cancelled or discarded if the session's generation ends or its publication
shuts down first.

**Load flow:** `SessionManager.open` builds the session for a saved workstream,
and `ChatSession.rehydrate()` (or `adopt_fork_snapshot()` for a committed fork)
calls `load_message_turns(checkpointed=True)` and adopts canonical Turns:

- Current `user`, `assistant`, `tool`, and `system` rows map directly; legacy
  split tool-call/result rows are normalized by the reconstruction boundary.
- Tool results retain error, effect, preview, and attachment metadata; opaque
  provider-native blocks replay only to their producing provider.
- **Interrupted conversation repair:** If the last assistant message has
  `tool_calls` but fewer tool results than expected (conversation was
  interrupted mid-execution), the incomplete turn is stripped so the
  model can regenerate cleanly. Live cancellation normally prevents this shape
  by synthesizing explicit results for unanswered calls.
- **Compaction checkpoint:** the latest valid marker reconstructs as a
  provenance-tagged `[USER summary label, ASSISTANT summary] + [rows after
  watermark]` view. A missing or
  corrupt watermark fails safe to the full transcript. Export/audit callers
  request `checkpointed=False`, so compaction never erases source history.

**Config persistence:** LLM-affecting parameters (`temperature`,
`reasoning_effort`, `max_tokens`, `instructions`, and the persona
snapshot — see `docs/personas.md`) are persisted to the
`workstream_config` table on creation and whenever changed via slash
commands. `rehydrate()` restores these values, with or without stored turns, so
reopened workstreams behave identically to the original. The time the workstream
started (`started_at`) is saved with them, and a fork keeps its source's. An
import has none, nor has one saved before starts were recorded, and its prompt
leaves it out.

**A model that isn't loaded holds the session (#1359):** a reopened workstream
whose saved model isn't loaded is built on the default as a stand-in, and its
binding's client is swapped for one that refuses every call, so the session is
held exactly while its binding carries that client. It reports and saves its own
model, and each turn records the message and then raises `ModelNotLoadedError`
(a `ModelTurnLocalError`) before anything is dialed; `model_turn()` itself
refuses a lane carrying that client before its admission slot or credential, so
a call no check stopped never reaches the stand-in. The message names the model
and a remedy for whoever reads it: `/model <alias>` on the web (coordinators
too) and in the CLI, which reads its models from config.toml once; an admin for
a coordinator's child (whose errors the coordinator's model reads, so they never
name another model) and a scheduled run; and the channels' own advice in a chat
conversation (`turnstone/core/model_remedies.py`), which says the message is
kept, since chat has no `/retry`. `/model` prints the same message. The next
send after the registry lists the model again rebinds it, and `/retry` re-sends
a refused text message. A live session whose model a reload removes is held the
same way: the binding is refreshed at the start of every send, every model round
and every creation retry, so a model removed mid-send holds at its next round
and a model rebuilt mid-send continues on its new client. A live session whose
reloaded model's client can't be built is held too, naming the cause, and the
build is retried once per registry change: a fix outside the registry (a
restored CA bundle) waits for a model edit or a restart, since a Sync of
unchanged definitions reloads nothing. A row saved before model aliases were
recorded, which names only a backend model id, is held on that id with no alias:
nothing is matched to it, not even an alias named like the id, so only a
`/model` switch ends that hold, and saves keep the row's shape. A fork restores
as a reopen does, then, when it is held and its request names a model
(`switch_to`), switches to that model as `/model` would, with that model's own
sampling settings, recorded in the create's reservation-checked write; a source
model that is out only for now (its secret store didn't answer) keeps the fork
held instead. The chat channels' recovery forks name no model (a Slack DM names
the channel model when `channels.default_model_alias` is set), so a chat
conversation whose model was removed waits for it. When the default isn't loaded
either, the reopen fails with a 503 `model_not_loaded`; a saved model that is
loaded but whose client can't be built fails it too, unless a reload breaks it
while the reopen runs, which holds the session as well.

**`/clear` vs `/new`:** `/clear` wipes in-memory context but preserves
messages in the database for future resume. `/new` starts a fresh workstream
(new `_ws_id`), leaving the old workstream resumable.

**Resolution:** `resolve_workstream()` accepts aliases, exact workstream IDs,
or ID prefixes, enabling `turnstone --resume refactor` or `/resume abc12`.

**Workstream listing:** `list_workstreams_with_history()` only returns
workstreams that have at least one saved message (`WHERE EXISTS` on
`conversations`). Workstreams registered but never used (e.g., from process
startup) are invisible until a message is sent.

**Workstream pruning:** `prune_workstreams(retention_days, log_fn)` runs once
at startup (CLI and server). It deliberately excludes internal `creating`
reservations, which belong to the crash-recovery path above. It removes:

- Unnamed workstreams with no messages (orphaned registrations) whose
  `updated` timestamp is older than a two-hour grace — a just-created
  workstream is a user mid-first-turn (its first rows may still be held in a
  serving node's in-memory commit journal, invisible to other nodes), never
  housekeeping debris
- Unnamed workstreams (`alias IS NULL`) whose conversation last changed more than
  `retention_days` days ago (default 90)

A sub-agent is in neither category: it goes when its conversation does.
Named (aliased) workstreams are never pruned by either category, nor is a row
with a live owner lease or one last held within the category's window (the
grace, or `retention_days`), whether its lease expired then (a holder whose
renewals are failing may still have it open) or was released then. Configure
with `--retention-days N` (0 = disable age pruning; the orphan sweep still
runs, grace-gated).

---

## Error Handling and Retry

### API Retry

Every model call streams (#831). Product callers opt into one completion recovery policy through
`model_turn(product_recovery=True)`; `ModelLane` retains provider configuration and request posture.

- **Shared response recovery** — conversations, task agents, summaries, utilities, both judges,
  and perception share at most two reissues per logical model call. Ordinary empty stops,
  including reasoning-only output, share this allowance with transient stream deaths and, for
  every product caller except the conversation loop, with transient HTTP-200 JSON error bodies
  (those the provider's `retryable_error_names` recognizes; an unclassified body is terminal on
  its first attempt): those arrive after SDK creation succeeds, so the SDK's retries do not cover
  them, and because no generation ran they carry no replay hazard. Each reissue resends the
  context and can repeat
  latency and cost; the allowance bounds attempts, not elapsed time. Refusals, output limits,
  native activity, and continuation signals are excluded from empty-result recovery.
- **Replay safety and compaction** — an accepted response permits automatic reissue only when
  the adapter reports that the final request disables provider-managed tools. Unknown posture
  also stops recovery. Compaction is not a replay: an accepted overflow, like a request-time
  context rejection, compacts and retries at any tool posture, because the next request is a
  different, smaller one. One overflow classifier serves every shrink site. Empty summary
  exhaustion fails compaction while preserving the existing context.
- **Retry ownership** — SDK creation retries remain unchanged. The main conversation retains
  its creation retry ladder, which also owns an HTTP-200 JSON error body: it is a rejected
  request, retried on the primary lane's ladder and recorded as a health failure like any
  other creation failure. Armed failures remain with the visible-stream owner, which
  finalizes display and applies the shared controller. Other product callers recover within
  `model_turn`, with 0.5-second exponential backoff and ±50% jitter; task and summary
  wrappers add no retry ladder. Raw callers, including direct eval/optimizer sampling, retain
  their existing empty-result behavior and drain retries. Product tools invoked from eval
  inherit product behavior.
- **Accounting and lifecycle** — completed attempts reach their existing usage owner before
  rejection, including empty attempts. Main recovery respects generation ownership; discarded
  reasoning never enters saved history. Judges retain their original deadline and fallback
  policy, and each output-judge reissue charges its captured rate limiter. Local publication,
  ingestion, and accounting failures do not drive provider retries or compaction; diagnostics
  identify the stage and exception type without exposing local exception text. A failed task
  reports failure, with any earlier partial work guarded and explicitly labelled incomplete.
  Empty title exhaustion preserves the existing title and scheduling latch, so later sends do
  not repeatedly relaunch automatic titling.
- **Optional perception** — a failed child description uses the existing parent placeholder.
  Useful results are cached by principal, model binding, and content. A model that produces no
  description after recovery memoizes that empty result for the same binding generation, so
  later sends neither rebuild parts nor re-perceive; backend and local failures instead
  receive a 60-second cooldown in the same bounded cache, during which later sends skip
  attachment preparation and inference. Cooldown expiry permits recovery without a registry
  reload. Cancellation propagates and is never memoized.
- **Error classification** — transient errors use the provider's `retryable_error_names`,
  including `IncompleteStreamError` for a stream without a terminal signal and
  `ResponsesStreamFailedError` for transient Responses failures. Servers that intentionally
  omit finish signals must declare `finish_reason_optional` in their model capabilities.

### Finish Reason Handling

`_stream_response()` tracks `finish_reason` from the final streaming chunk:

- **`"length"`**: warns via `ui.on_error()` that the response was truncated.
  Any partial tool calls are discarded (their JSON would be malformed),
  causing the `send()` loop to exit cleanly.
- **`"content_filter"`**: warns via `ui.on_error()` that the response was
  blocked. Both intent and output-guard judges reject filtered or truncated
  responses before parsing a verdict, so JSON quoted in refusal text cannot
  become an approval. Non-empty Chat refusal text converts an ordinary `stop`
  to this finish reason. An empty nullable Chat refusal field alone does not;
  explicit filter finishes and Responses refusal events retain their meaning.

A sub-agent whose last reply ended in one of these two ways hasn't finished: the
`task_agent` call reports an error and quotes the text.

`CompactionEngine.summarize_once()` also checks the summary call's
`finish_reason`; on `"length"` it emits a `summary_truncated` warning through
the owner's compaction-progress callback for both foreground and task-agent
compaction.

### State Emission on Errors

- `send()` catches `KeyboardInterrupt` and generic `Exception`, finalizes the
  generation under `_commit_for_generation()`, then re-raises.
  `_record_fatal_error()` surfaces the sanitized error, persists it, and emits
  `state=error`; a superseded generation's finalize is dropped so it cannot
  paint an error over its live successor.
- Nothing is popped from history: tool calls without results get synthesized
  cancelled results so every call keeps a matching result, and queued messages
  are flushed before the error is recorded.

### Web UI Resilience

- **SSE reconnect**: both `connectContentSSE()` and `connectGlobalSSE()` use
  exponential backoff on `onerror` -- starting at 1 second, doubling on each
  failure, capped at 30 seconds. On successful message, delay resets to 1s.
- **Conversation history handoff**: a pane renders REST `/history`, then opens
  its initial per-workstream SSE with that response's cursor and one-shot
  handoff token. The token is present exactly when the session is live on the
  serving node; a rendered token-less 200 is the cold storage-only read and
  downgrades the pane to the token-less bootstrap (the server converges it
  via `clear_ui`). `history_resync` closes the transport and latches a fresh
  history read; a 503 retains the stale-but-real transcript and cannot fall
  through to a cursorless stream.
- **Disconnection indicator**: `#status-bar.disconnected` class turns the
  status text red and shows "Reconnecting..."
- **Fetch error handling**: all `fetch()` calls use `.catch()` to prevent
  unhandled promise rejections
- **Pending approval across tab switches**: `WebUI._pending_approval` stores
  the `approve_request` event payload while the session is blocked waiting
  for user response. On tab switch / reconnect the pane reloads history via
  REST `GET /history` and then reconnects SSE; the live approval event is
  re-injected. The server-side `project_history_messages` projection marks
  the trailing orphan tool-call turn `"pending": true` so `replayHistory`
  skips the false `✓ approved` badge; the live approval UI is rendered by
  the re-injected event instead.
- **Browser history integration**: `history.pushState` is called in
  `switchTab()` with `{turnstone: 'workstream', wsId}`. The initial state is
  seeded with `history.replaceState({turnstone: 'dashboard'})` on load. The
  `popstate` listener restores the correct tab or shows the dashboard,
  guarded by `_historyNavigation = true` to prevent re-entrant pushState.
- **Pane focus**: `mousedown` and `focusin` events on pane containers update
  `focusedPaneId`. Approval shortcuts (y/n/a) work on the buttons of a
  question; Enter and Escape answer it from an empty input line too, unless a
  sub-agent asks.
  `Ctrl+Alt+Arrow` cycles focus between panes.

### Eval Resilience

`_run_single_test()`: wraps `session.send_headless()` in a retry loop (3
attempts) to avoid transient API errors from poisoning evaluation scores.

### Backend Health Tracking

`BackendHealthTracker` (`turnstone/core/healthcheck.py`) records LLM backend
health passively from real request outcomes — there is no probe thread and no
circuit breaker, and requests are never blocked. Two states:

```
healthy  ──(failure_threshold consecutive failures)──>  degraded
degraded ──(any success)───────────────────────────>  healthy
```

- `record_success()` fires at stream admission: the streaming consumer's
  `on_stream_armed` hook, driven by the eager `cancel_ref` append after the adapter accepts
  a streaming response.
- `record_failure()` fires on the lane's exhausted creation ladder, in
  `ChatSession._primary_model_turn`; an HTTP-200 JSON error body is one of those creation
  failures. A mid-stream death records neither: the stream already armed, and its visible
  owner controls recovery. `BackendAuthUnavailableError`, `WirePreparationError`, and local
  consumer faults record nothing because they say nothing about backend health.
- The degraded state is advisory, not admission: the primary lane is always dialed.
- `HealthTrackerRegistry` keys trackers by `(provider, base_url)` so aliases
  sharing a backend share one tracker. The `/health` endpoint projects the
  default model's tracker: `"status": "ok"` when that backend is healthy and
  the default model is loaded, `"degraded"` otherwise (`default_model` says
  which alias and whether it loaded). One summary (`_health_summary`) feeds
  `/health`, the global snapshot, every `health_changed` event and the
  `turnstone_backend_up` metric. A backend transition sends the event; a
  reload, or the 10-second aggregate tick, sends it when the summary changed,
  so a path that changes it without saying so reaches the console within a
  tick. The console stores the node's verdict instead of deriving its own,
  and sends open pages the node's record as a `node_updated` event when its
  health, reachability or version changes.

### Rate Limiting

`RateLimiter` (`turnstone/core/ratelimit.py`) limits each signed-in user's
requests to a node, and each client address's requests to public paths, using
a token-bucket algorithm. Each key gets a `TokenBucket` with
`requests_per_second` (refill rate) and `burst` (bucket capacity) from the
`ratelimit.*` settings. The table holds at most `MAX_BUCKETS` keys; a new key
past that evicts the least recently used bucket rather than being refused, so
many addresses on public paths can't lock signed-in users out.

- Applied via `RateLimitMiddleware` after authentication but before route
  dispatch, so `bucket_key` keys a signed-in request on its user id. A user
  keeps one bucket per node whether the request comes direct or through the
  console, which forwards each caller's own identity; a coordinator's requests
  carry its creator's. The console's service identities (`console-proxy` for
  the scheduler, `console-collector`) and the channel gateway's get a bucket
  each the same way.
- A request to a public path (login, the auth status, setup and OIDC paths)
  carries no user, even from a signed-in caller, and is keyed on its client
  address.
- `/health` and `/metrics` are exempt (monitoring must always be reachable), as
  are `/openapi.json`, `/docs`, the page (`/`) and its static files (`/static/`,
  `/shared/`): one page load fetches more than 60 files, each revalidated on
  every load, and a refused script or stylesheet isn't retried. So is a cancel
  (`/v1/api/workstreams/{ws_id}/cancel`, `/v1/api/watches/{watch_id}/cancel`):
  it stops work, and a Stop has to land however drained its caller's bucket is.
- **X-Forwarded-For support** for address keys: when `trusted_proxies` is
  configured (comma-separated CIDRs), the middleware parses the
  `X-Forwarded-For` header using the rightmost-untrusted approach. IPv4-mapped
  IPv6 addresses are normalized. The direct client IP must be in the trusted
  set before XFF is considered.
- On limit exceeded: HTTP 429 with `Retry-After` header and JSON body
  `{"error": "Rate limit exceeded", "retry_after": N}`. The limiter answers
  before any handler runs, so a coordinator's `CoordinatorClient` sends a
  refused create once more after that wait (when it's 5 seconds or less),
  unless the coordinator is stopped first, which cuts the wait short. The
  browser's `authFetch` retries a refused API call after that wait too, up to
  twice.
- The `turnstone_ratelimit_rejected_total` counter is incremented on each
  rejection.

---

## User Identity and Authentication

Turnstone supports three authentication mechanisms, unified behind an
`AuthResult` dataclass that carries `user_id`, `scopes`, and `token_source`:

1. **API tokens** — database-backed, prefixed `ts_`, stored as SHA-256 hashes
   in the `api_tokens` table. Can be exchanged for JWTs via
   `POST /v1/api/auth/login`.
2. **JWTs** — short-lived HMAC-SHA256 session tokens (default 24h) issued after
   successful credential validation. Contain `sub` (user_id), `scopes`, and
   `src` (origin) in claims.

### Shared OAuth Token Storage

Outbound MCP and model authentication share `core/token_store/`. `TokenStore`
encrypts access/refresh tokens and captured OIDC credentials; `crypto.py`
supplies the cipher and deployment keyring loader. `core/oauth/` owns grant, HTTP, OIDC protocol,
cache, and coordination primitives. Model mint policy stays in `model_oauth.py`,
while MCP consent, server-secret integration, and audit presentation stay in
`mcp_oauth.py` / `mcp_crypto.py`.

Each host owns one `OAuthRuntime` with a dedicated event loop and HTTP client.
`OAuthContext` holds the shared token store and current immutable OIDC configuration;
browser rediscovery updates that same holder. Model callers use the independent
`ModelTokenClient` interface, including model-only hosts and MCP-disabled personas.
Registry reloads preserve the runtime and its memo and coordination state.
Browser discovery and runtime refresh share the same metadata cache, so consent
warms the first refresh; each loop still uses its own HTTP client.

MCP retains per-server admission locks, backoff, pools and consent presentation on
its own loop. A bounded async bridge submits protected refresh and mint operations
to the OAuth runtime. Model alias locks and the shared per-user issuer lock live on
the runtime loop; custodial MCP refreshes also take a runtime-local server lock.
Local locks precede PostgreSQL advisory locks. SQLite relies on these runtime-local
locks to serialize durable work across both consumers.

The async bridge has a 60-second caller deadline, allowing for PostgreSQL's
30-second advisory-lock wait followed by discovery and token requests. The
synchronous model bridge retains its 20-second deadline. These bounds return a
transient/unavailable outcome on expiry; they do not classify an IdP rejection.

Cancellation releases the caller while started token/credential writes finish under
their runtime and advisory locks. The runtime retains operation tasks and executor
futures, including advisory acquire/release workers. Shutdown stops sessions, managers
and registries before draining OAuth within explicit budgets and closing its HTTP
client, then releases the token store and OIDC state. Budget exhaustion is logged;
process teardown handles any remaining work. Browser OAuth/JWKS clients stay on the
host loop. The CLI's background sweep of web-user grants remains disabled.

`oauth_tokens` has a composite `(user_id, token_key)` primary key. The key is an
opaque identity: MCP uses server names; models use reserved synthetic keys based
on the owning alias. Audience/scopes remain freshness checks, independent of
identity. `oidc_user_credentials` holds the shared per-user, per-issuer refresh
credential. Both SQLite and PostgreSQL expose the same ciphertext-only storage
API; metadata list queries omit the token columns at the SQL boundary.

Model lifecycle uses token-only deletion by key. MCP's composed purge deletes
tokens and `mcp_oauth_pending` browser authorization states in one transaction,
leaving `mcp_pending_consent` untouched. The connections handler projects
internal `token_key` back to the public `server_name` field and filters mint
caches from the user's revocable connections.

See [Shared OAuth storage](oauth-storage.md) for operator configuration and
[OAuth storage diagram](diagrams/png/28-oauth-storage-architecture.png) for the
consumer/storage boundary. Migration 077 renames the existing table and column
without rewriting ciphertext or changing token identities.

### Scope Model

Three hierarchical scopes control endpoint access:

| Scope | Grants | Endpoints |
|-------|--------|-----------|
| `read` | SSE streams, workstream listing, history | GET endpoints |
| `write` | `read` + send, command, workstream create/close | POST to `/api/workstreams/{ws_id}/send`, `/api/command`, etc. |
| `approve` | `write` + tool approval, admin operations | POST to `/api/workstreams/{ws_id}/approve`, `/api/admin/*` |

### Middleware Flow

`AuthMiddleware` (ASGI) intercepts every request:

1. **Public path check** — `/`, `/static/*`, `/shared/*`, `/health`,
   `/metrics`, `/openapi.json`, `/docs`, `/api/auth/*`, and `/api/auth/setup`
   are always allowed.
2. **Token extraction** — `Authorization: Bearer <token>` header first, then
   surface-scoped auth cookie (`turnstone_auth_server` on the node server,
   `turnstone_auth_console` on the console) as fallback.
3. **Token type detection** — dots in the token indicate JWT; `ts_` prefix
   indicates API token.
4. **Validation** — JWT signature check or API token hash lookup in storage.
5. **Scope check** — `required_scope(method, path)` determines the minimum
   scope; the request is rejected with 403 if the token lacks it.
6. **Context propagation** — on success, `ctx_user_id` is set so structured
   logging includes the authenticated identity on every log event.

### Architecture Split

- **Console** is the auth management hub — it hosts the admin endpoints for
  creating users, issuing API tokens, and managing channel mappings. User
  records and token hashes live in the shared storage backend. The console
  dashboard includes an **admin panel** for managing
  credentials, governance, MCP servers, models, node metadata, and runtime
  settings through the browser.
- **Server** is a JWT validator only — it validates tokens on each request but
  never creates users or tokens. Both processes share the same `jwt_secret`
  (via `TURNSTONE_JWT_SECRET` env var or `[auth].jwt_secret` config).
- **First-time setup** — both server and console expose
  `POST /v1/api/auth/setup`, a public endpoint that creates the initial admin
  user when no users exist. This avoids the chicken-and-egg problem of needing
  `approve` scope to create the first user via `/api/admin/users`.

### Auth Storage Tables

Three tables in `storage/_schema.py` support identity:

```sql
users
  user_id        TEXT PRIMARY KEY
  username       TEXT NOT NULL UNIQUE
  display_name   TEXT NOT NULL
  password_hash  TEXT NOT NULL       -- bcrypt
  created        TEXT NOT NULL

api_tokens
  token_id       TEXT PRIMARY KEY
  token_hash     TEXT NOT NULL UNIQUE  -- SHA-256 of raw token
  token_prefix   TEXT NOT NULL         -- first 8 chars for display
  user_id        TEXT NOT NULL
  name           TEXT NOT NULL         -- human-readable label
  scopes         TEXT NOT NULL         -- comma-separated
  created        TEXT NOT NULL
  expires        TEXT                  -- optional expiry timestamp

channel_users
  channel_type      TEXT NOT NULL      -- e.g. "slack", "discord"
  channel_user_id   TEXT NOT NULL      -- platform-specific user ID
  user_id           TEXT NOT NULL      -- FK to users
  PRIMARY KEY (channel_type, channel_user_id)
```

See [docs/security.md](security.md) for full security details including token
lifecycle, password hashing, and deployment hardening.

---

## Threading Model

### CLI

```
Main thread          Spinner thread (daemon)       ThreadPoolExecutor
+--------------+     +------------------+          +-----------------+
| REPL loop    |     | Braille animation|          | Tool execution  |
| input() ->   |     | 80ms tick to     |          | max_workers=4   |
|   send() ->  |     | stderr           |          | parallel tools  |
|   stream  -> |     | started/stopped  |          | run concurrently|
|   tools   -> |     | by TerminalUI    |          |                 |
+--------------+     +------------------+          +-----------------+
       |                    ^                              ^
       +-- on_thinking_start/stop -------------------------+
       +-- _execute_tools ---------------------------------+
```

Key constraint: `input()` blocks the main thread. The spinner writes to
stderr so it does not interfere with readline. Tool execution may use a
`ThreadPoolExecutor` with up to 4 workers for parallel tool calls.

### Server

```
Starlette ASGI app (served by uvicorn)
  |
  +-- Async request handlers (all under /v1/ prefix)
  |     POST /v1/api/workstreams/{ws_id}/send    -> starts worker thread per workstream
  |     POST /v1/api/workstreams/{ws_id}/approve -> resolves one ApprovalCycle
  |     POST /v1/api/workstreams/new             -> hidden create/commit, then optional worker
  |     GET  /v1/api/workstreams/{ws_id}/events  -> SSE via EventSourceResponse (per workstream)
  |     GET  /v1/api/events/global               -> SSE via EventSourceResponse (fan-out)
  |
  +-- ASGI middleware stack
  |     MetricsMiddleware -> CORSMiddleware -> AuthMiddleware -> RateLimitMiddleware
  |
  +-- Worker thread per workstream (daemon)
  |     Runs session.send() synchronously -- ChatSession is fully blocking
  |     Blocks on the addressed ApprovalCycle.event when human input is needed
  |     A force-cancel can abandon the slot; generation fences retire late output
  |
  +-- Background daemon threads
        Global SSE fan-out: reads global_queue, copies to per-client queues
        Idle cleanup: closes stale workstreams, cleans rate limiter buckets
```

Starlette handles all HTTP routing, CORS, and middleware. uvicorn runs
the ASGI application with async request handling. All API endpoints live
under the `/v1/` prefix via a Starlette `Mount`. An OpenAPI 3.1 spec is
generated from Pydantic v2 models and served at `/openapi.json`; Swagger
UI is available at `/docs`. SSE endpoints use `EventSourceResponse` from
`sse-starlette` with async generators that bridge sync `queue.Queue` via
`asyncio.get_running_loop().run_in_executor()`.

`ChatSession.send()` remains synchronous, running in daemon worker threads.
`SessionUIBase` keeps per-cycle `threading.Event` objects and per-listener
`queue.Queue` primitives. Several task-agent approval cycles may be live while
the workstream still has one main worker slot. The `_global_fanout_thread` and
`_idle_cleanup_thread` remain daemon threads because they interact with sync
primitives. A lifespan context manager handles startup/shutdown (health
monitor, MCP client, registry).

Each workstream's `WebUI` has:
- `_listeners` (per-client SSE queues, fan-out on `_enqueue()`)
- `_approval_cycles` (ordered `cycle_id -> ApprovalCycle`; each owns its event)
- `_global_queue` (class variable, shared, for state broadcasts)

The SSE handlers bridge these sync queues to async via
`run_in_executor()`, polling `queue.Queue.get(timeout=1)` while
`sse-starlette` handles keepalive pings automatically.

### Workstream Threading (CLI)

```
Main thread                     Other threads, background workstream
+------------------------+      +--------------------------------------+
| REPL input()           |      | judge daemon: a verdict landing      |
| /ws commands           |      |   after the turn                     |
| send() inline: the     |      |     -> _output_buffer                |
|   workstream in front  |      +--------------------------------------+
+------------------------+                          |
       |                                            |
       +-- /ws <N> switch                           |
           manager.switch_by_index(N)               |
             (moves active_id)                      |
           old.set_foreground(False)                |
           new.set_foreground(True)                 |
           new.flush_buffer() <---------------------+
             (replays the buffer)
```

The REPL runs each turn inline on the main thread, so the workstream in front is
the one running a turn, beside its sub-agents, which have threads of their own;
the CLI starts none in a background workstream (it wires no wake or watch
runner). Other threads can still reach a background workstream's
`WorkstreamTerminalUI`: the judge's daemon finishes its batch after the approval
resolves, so a verdict can land after the user has switched away, and it waits
in `_output_buffer` until the user switches back.

A parallel batch's calls run on a thread pool, and Ctrl-C reaches only the main
thread, which waits on that pool. Leaving the pool waits for every call still
running, so on the first Ctrl-C `_execute_tools` stops the batch as Stop does
(`cancel()`): commands are killed, sub-agents stop, a web fetch's model step
aborts, every intent judge still running in the workstream stops, and the calls
the pool never started are recorded as not run. A call that cannot stop
part-way (an MCP call, a web search, a page still downloading) runs until it
returns or times out, which is why a second Ctrl-C can end the pool's wait
early; a call of the stopped batch that starts or registers after that is
refused, since the batch's approval witness reads aborted for good. A sub-agent
asks on its own thread. A prompt that is open there when the Ctrl-C comes ends,
and leaves the next line to the prompt that follows.

No CLI flow makes a gate wait in the background today. A gate reached there
still runs tool policies and auto-approve first: a call they settle runs at
once, and one that still needs a person publishes `attention` and blocks on
`_fg_event` until the user switches to that workstream.

### Cluster Console

```
Monitoring (2 daemon threads)        Control + Proxy (async Starlette)
+------------------+                 +----------------------------+
| Node discovery   |                 | POST /v1/api/cluster/      |
| Service registry |                 |   workstreams/new          |
| every 60 seconds |                 |   → POST to target server  |
+------------------+                 +----------------------------+
| SSE manager      |                 | GET /node/{node_id}/       |
| asyncio loop     |                 |   → httpx2.AsyncClient     |
| 1 task per node  |                 |     proxy to server_url    |
| /events/global   |                 | GET /node/{id}/v1/api/workstreams/{ws_id}/events |
| snapshot+deltas  |                 |   → SSE stream proxy                              |
+------------------+                 | POST /node/{id}/v1/api/workstreams/{ws_id}/send   |
                                     |   → forwarded to server                           |
                                     +----------------------------+
```

The console HTTP layer is a Starlette/ASGI app served by uvicorn. The SSE
endpoint uses `EventSourceResponse` with the same listener queue pattern as
the main server. `ClusterCollector` runs two daemon threads: a discovery loop
that queries the service registry every 60 seconds, and an SSE manager that
runs a single asyncio event loop multiplexing persistent SSE connections to
all nodes via `GET /v1/api/events/global`. Each node delivers a full snapshot
on connect followed by real-time delta events — state changes, health
transitions, and aggregate metrics arrive sub-second instead of on a 15-second
poll cycle.

The console has two write-path capabilities:

1. **Workstream creation** — sends HTTP requests to target server nodes to
   create workstreams. Auto-selects the node with the most available capacity
   if no target is specified. When a `skill` field is present, the server
   resolves the skill BEFORE `mgr.create()` and passes its name to it, so the
   new session starts with the skill's content as its own message. AFTER
   creation it snapshot-applies the skill's auto-approve, allowed tools and
   completion notifications (used when the request names no `notify_targets`)
   and records the applied skill's id, version and content. The model is the
   request's `model`, else the default alias; temperature, reasoning effort and
   max tokens come from that alias, else the global model settings, and the
   task-agent turn cap from `tools.agent_max_turns`. A skill sets none of
   these.

2. **Reverse proxy** — serves each node's server UI through the console port at
   `/node/{node_id}/`. Uses `httpx2.AsyncClient` to proxy HTTP and SSE traffic.
   A JS shim is injected into the server's `app.js` to override `fetch()` and
   `EventSource()`, routing root-relative URLs through the proxy prefix. This
   eliminates the need for direct network access to individual server nodes.

The console also performs **version drift detection** — flagging when nodes
report different versions via the `/health` endpoint. The overview API includes
`version_drift` and `versions` fields; the dashboard shows a yellow warning
indicator when versions diverge.

Clicking a workstream row in the console opens the proxied server UI at
`/node/{node_id}/?ws_id=<id>` — the server's JS parses this on load and
auto-selects the workstream. See [docs/console.md](console.md) for the full
API reference.

---

## Conversation Compaction

When the prompt exceeds `auto_compact_pct` of the context window (default:
80%, configurable via `--auto-compact-pct`), `ChatSession` auto-compacts by
summarizing the selected trajectory into a structured summary. Manual
`/compact` claims a normal generation; automatic compaction remains owned by
the send generation that triggered it. Both use the same cancellation,
publication, and FIFO durability fences as a model turn.

Foreground and task-agent compaction share the lifecycle-agnostic policy,
provider-calibrated estimator, input packing, retry, and recursive summarizer in
`turnstone/core/compaction.py`; their lifecycle owners remain separate.
Foreground owns a durable conversation swap and checkpoint. So does a sub-agent
in its own conversation, and each compaction of its run quotes its task, as what
another agent wrote, and what a person has said to it. The agent of the
output-guard eval owns only its private replaceable model context beside the
bounded execution journal described above.

Each compaction pins one `ModelLane` for the complete operation. Blocks are
packed to an estimated window budget; a real provider overflow recursively
subdivides the batch and merges partial summaries rather than silently dropping
the newest messages. A block takes at most half of a request, so that each merge
has fewer summaries than the one before. A longer one, in practice an earlier or
a partial summary, keeps its head and tail. When one of several requests comes
back empty, the compaction ends without a summary and the history stays. The
summary preserves:

- Decisions made (architecture, libraries, approaches)
- Files read, created, or modified
- Exact identifiers, paths, and code snippets
- Important tool results
- When things happened whose age can matter later
- Open tasks
- User preferences

The compaction replaces the turns that hold the times. So the summarizer reads
each message as a block that opens with who it came from and, where a time is
stored, when it came. The block's further lines are indented under that one. A
notice that woke the agent has the time of the wake.

Tool-call tails needed by an in-flight batch can be preserved verbatim. Auto
compaction can also carry the user's last message with the time it came, what
they added to it while the model worked (messages sent while tools ran, comments
typed with approvals, refused calls), and a bounded verbatim wind-down. The
summary's turn holds what it quotes, in memory only, so every compaction of a run
quotes all of it again. The model's answer settles it: a compaction right behind
the answer quotes nothing, unless the message that was answered is still in the
history. Coordinator compaction appends exact task/child handle mappings from
storage instead of asking the summarizer to transcribe opaque IDs.

The final swap is one generation commit:

```
full in-memory trajectory
    -> [USER summary label, ASSISTANT summary, preserved tail]
       (both synthetic Turns carry source="compaction")
    -> successful compaction end event
    -> ordered durable checkpoint marker {watermark, token counts, trigger}
```

The marker does not replace or delete source rows. Its watermark says which
prefix the summary covers. Resume loads the latest valid summary plus rows
after that boundary; `/history`, export, search, and audit retain the full
transcript and omit or explicitly project checkpoint markers as appropriate.
A malformed checkpoint falls back to full reconstruction rather than risking
message loss.

In three places the loop goes on by itself after a compaction that preserved
nothing: the model had stopped to let it run, a batch of tool results filled the
context, or the request overflowed. The next request would then end on the
summary, an assistant turn, which newer Claude models refuse, and hold no
current time. So a stored operator turn (`source="compaction_resume"`) with the
time follows. It says what happened and orders nothing: an order to carry on
would still be in force when the user has stopped the work. A message that waits
in the queue goes behind it like one sent while tools ran. The note is not a
user turn: the intent judge, retry, rewind, titles and the next summary never
take it for the user's words. History search leaves it out, as it does the
notice before a compaction and the marker.

Cancellation or generation supersession before the final commit leaves both
the live trajectory and checkpoint untouched. Typed `compaction` lifecycle
events (`start`, `progress`, exactly one `end`) carry a session-local
`compaction_id` and a `target`. Workstream events own the durable transcript
card; task-agent events carry `parent_call_id`, render transiently under that
task card, and never expose or persist their private summary. The independent
attempt ID lets clients retire one run even when task agents compact in
parallel, a generation compacts repeatedly, or a force-abandoned predecessor
finishes after its successor. After a successful swap, the relevant file-read
set is cleared so edits require fresh file reads against content no longer
present in the bounded model context.

---

## Client SDK

> See also: [SDK Architecture diagram](diagrams/png/13-sdk-architecture.png) | [SDK Documentation](sdk.md)

The `turnstone/sdk/` package provides typed HTTP clients for programmatic access
to both the server and console APIs. It wraps REST endpoints with methods that
return Pydantic models, and SSE endpoints with async/sync iterators that yield
typed event dataclasses.

**Two client pairs** (sync + async):

- `TurnstoneServer` / `AsyncTurnstoneServer` — server API (workstreams, chat, streaming)
- `TurnstoneConsole` / `AsyncTurnstoneConsole` — console API (cluster overview, nodes, workstreams)

**Design**: async-first with thin sync wrappers. `_BaseClient` provides httpx2
setup, auth headers, `_request()` (REST) and `_stream_sse()` (SSE). Sync
clients delegate through `_SyncRunner` which maintains a persistent background
event loop on a daemon thread.

**Event types**: standalone dataclasses in `events.py` with a type-registry
dispatch (`from_json()` on each event). Events are decoupled from server
internals — the SDK parses SSE frames directly from the `/v1/api/events`
streams.

**TypeScript SDK**: `sdk/typescript/` — separate npm package with the same API
surface. Zero browser dependencies, SSE via `fetch` + `ReadableStream` parsing.

```python
# Python quick start
from turnstone.sdk import TurnstoneServer

with TurnstoneServer("http://localhost:8080", token="tok_xxx") as client:
    ws = client.create_workstream(name="demo")
    result = client.send_and_wait("Hello!", ws.ws_id)
    print(result.content)
```

---

## Channel Integrations

> See also: [Channel Integrations guide](channels.md)

The `turnstone-channel` gateway connects external messaging platforms
(Discord and Slack today, with an adapter protocol for future platforms) to
the turnstone cluster via HTTP. Each
platform adapter implements the `ChannelAdapter` protocol and translates
between platform-native events and turnstone server API calls.

The `ChannelRouter` manages bidirectional routing: it maps platform
channel/thread IDs to turnstone workstream IDs, handles workstream
creation and stale-route recovery, and resolves platform users to
turnstone identities via the `channel_users` table. A persisted route is usable
only when its source still resolves in storage **and** is loaded in the owning
manager: direct mode checks the server's manager-authoritative active list,
while console mode uses the routed read-only live probe. Probe, routing, and
authorization uncertainty propagates instead of being treated as a stale miss.

When a saved source is not live, the router passes its ID as `resume_ws` on a
new workstream request. Despite that compatibility name, the server atomically
forks the source's saved conversation into a distinct destination ID; the
source remains unchanged. The old mapping stays durable until the replacement
and any initial message succeed, then moves to the fork. A fresh create is
attempted once only when the fork returns the exact source-not-found response
and a second authoritative storage lookup confirms that the source is gone;
ACL, conflict, routing, and storage failures leave the old route intact. The
clone and publication happen in one create lifecycle, eliminating the old
resume-then-send ordering gap.

Discord and Slack adapters ship today. See [channels.md](channels.md) for
setup instructions, configuration reference, and the adapter development
guide.

### Notification Subsystem

The `notify` tool enables the LLM to send notifications to users or
channels directly. The server calls the channel gateway
directly over HTTP for lower latency: `_exec_notify()` queries the
`services` database table for healthy channel gateways (heartbeat within
120 seconds), authenticates with a service JWT (`aud: turnstone-channel`),
and POSTs to `POST /v1/api/notify` on the first healthy gateway. The
payload includes the originating `ws_id` for reply routing. The gateway
validates the JWT, resolves the target (username lookup via
`channel_users` or direct `channel_type`+`channel_id`), and delegates to
`ChannelAdapter.send_notification()` which sends the message and tracks
the outgoing message ID → `(ws_id, target_user_id)` mapping. Delivery
retries up to 3 times with backoff, re-querying the service registry on
each attempt. See [Notification Flow diagram](diagrams/png/17-notify-flow.png).

**Bidirectional replies:** When a user replies to a notification DM, the
channel adapter (Discord or Slack) looks up the originating `ws_id` from the
tracked message ID, verifies the replying user matches the notification
recipient, and routes the reply to the workstream via `router.send_message()`.
The workstream's response is forwarded back to the DM via a temporary entry
in `_notify_reply_channels`. On `TurnCompleteEvent`, the response message is
itself tracked for further replies, enabling multi-turn DM conversations
without requiring the user to open the web UI. Tracking entries are capped
at 100 (FIFO eviction) and cleaned up on workstream close.

---

## Governance

> See also: [Governance documentation](governance.md) | [Governance Architecture diagram](diagrams/19-governance-architecture.puml)

Turnstone governance extends the Phase 1 auth system with role-based access
control (RBAC), tool execution policies, skills, usage tracking,
and audit logging. The permission model has two layers: legacy scopes
(`read`, `write`, `approve`) checked by `AuthMiddleware`, and granular
permissions checked per-endpoint by `require_permission()`. Three built-in
roles (admin, operator, viewer) are seeded by migration 008; custom roles
can be created with any permission subset. JWTs carry both `scopes` and
`permissions` claims for backward compatibility.

Tool policies use glob pattern matching (`fnmatch`) with priority-ordered
first-match-wins evaluation to control tool execution (allow/deny/ask).
Skills provide reusable guidance, delivered as its own message after the system
message, with `{{variable}}` substitution plus session configuration
(auto-approve, allowed tools, completion notifications); the model and its
sampling settings come from the workstream's alias. Usage events are recorded
per-LLM-request for token accounting. An append-only audit log captures all
admin mutations.

A workstream created with a skill through a node's create API keeps the text its
skill had at creation: a reopen, fork or copy renders that saved copy even after
the skill is edited, renamed, disabled or deleted, and the skill's row, as long as
it exists, supplies argument names and bundled files. Coordinators created from
the console and CLI `--skill` sessions look their skill up by name on each reopen.
The `prompt_templates` table (which stores skills) supports
auto-versioning, and workstreams record which skill and version spawned them.

The console admin panel exposes these capabilities through permission-gated
administration surfaces rather than treating navigation visibility as
authorization.
Both Python and TypeScript SDKs expose governance methods on the console
client.

## Intent Validation

> See also: [Intent Validation guide](judge.md) | [Judge Architecture diagram](diagrams/png/22-judge-architecture.png)

Intent validation provides advisory risk assessments for tool calls that
require human approval. The system runs a two-tier evaluation pipeline
implemented in `turnstone/core/judge.py`:

1. **Heuristic tier** (synchronous, sub-millisecond) -- A priority-ordered
   rule table using fnmatch tool patterns and regex argument patterns. Four
   severity levels: critical (deny), high (review), medium (review), low
   (approve). First match wins. The heuristic verdict is attached to the
   `approve_request` SSE event immediately.

2. **LLM judge tier** (asynchronous daemon coordinator) -- A bounded worker
   set evaluates independent calls from the batch. Each evaluation receives
   conversation context and tool-call details, may use `read_file` /
   `list_directory` to gather evidence (with security-hardened path blocking),
   and produces a structured JSON verdict. `judge.parallel_evaluations`
   controls the per-batch width from 1 through 16; the judge alias's model
   admission gate remains the process-wide ceiling. If an LLM verdict has
   higher confidence than the heuristic, it replaces it via an
   `intent_verdict` SSE event.

The main judge is session-scoped (`IntentJudge`) and lazy-initialized on first
approval; each evaluation carries its own cancellation/generation identity. A
sub-agent's calls are judged in its own session, so parallel siblings do not
supersede each other's judge work. Each human-gated batch is joined to its own
`ApprovalCycle`, and a late verdict must match that cycle's call ID and judge
identity before it can reach Smart Approvals. Superseded verdicts remain durable
audit facts but are withheld from live decision caches. Server and console
behavior comes from the database-backed `judge.*` settings; the interactive CLI
reads its flags and `config.toml` `[judge]` values. Self-consistency,
cross-model, and cross-provider bindings all use the same `ModelLane` /
backend-auth seam.
Verdicts persist in `intent_verdicts` with the exact user or automatic
decision, enabling calibration.
The console exposes `GET /v1/api/admin/verdicts` for audit queries
(requires `admin.judge` permission).
