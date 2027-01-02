# Cluster Dashboard (turnstone-console)

`turnstone-console` is a cluster management service that provides cluster-wide visibility and control across all turnstone nodes. It discovers nodes via the `services` database table and subscribes to each node's SSE event stream for real-time workstream, health, and metric updates.

The console also supports **workstream creation** (dispatched via HTTP proxy to target nodes) and a **reverse proxy** that serves each node's server UI through the console port — so users only need network access to the console, not to individual server nodes.

## Architecture

> See also: [Console Data Flow diagram](diagrams/png/11-console-data-flow.png)

```
                        ┌── services table ──  turnstone-server
                        │   (node registry)      (per node)
turnstone-console ──────┤
   (one instance)       │
                        └── turnstone-server (direct HTTP proxy)
        │
        ▼
     Browser
```

Data flows in two directions:

- **Inbound (monitoring):** The console discovers nodes via the `services` database table (nodes register on startup and send periodic heartbeats). It opens a persistent SSE connection to each node's `GET /v1/api/events/global` endpoint, receiving a full snapshot on connect followed by real-time delta events (state changes, health transitions, aggregate metrics).
- **Outbound (control):** The console proxies workstream creation requests to target nodes via HTTP.
- **Proxy (pass-through):** The console reverse-proxies each node's server UI at `/node/{node_id}/`, forwarding HTTP and SSE traffic so the browser never contacts server nodes directly.

### Data Sources

| Source | Method | Direction | Data |
|--------|--------|-----------|------|
| `services` table | Database query | Read | Node discovery (node_id, server_url, started) |
| Node SSE | `GET {server_url}/v1/api/events/global` | Stream | Snapshot on connect, then real-time delta events (state, health, aggregate) |
| Node HTTP API | `POST {server_url}/v1/api/workstreams/new` | Write | Workstream creation |
| Node HTTP API | `GET/POST {server_url}/*` | Proxy | Server UI, API requests, SSE streams |

---

## ClusterCollector

The collector (`turnstone/console/collector.py`) maintains an in-memory snapshot of all nodes and workstreams. Two daemon threads handle data acquisition:

1. **Node discovery** — queries the `services` database table every 60 seconds. Adds newly discovered nodes, removes expired ones (stale heartbeats), emits `node_joined` / `node_lost` events to SSE listeners, and spawns/cancels SSE tasks for new/lost nodes.

2. **SSE manager** — a single asyncio event loop on one thread multiplexes persistent SSE connections to all discovered nodes via `GET /v1/api/events/global`. Each connection receives a `node_snapshot` on connect (workstreams, health, aggregate) followed by real-time delta events (`ws_state`, `ws_created`, `ws_closed`, `ws_rename`, `ws_sub_agents`, `health_changed`, `aggregate`). On disconnect, the node is marked unreachable and the connection is retried with exponential backoff (1s–30s). An `?expected_node_id=` query parameter provides identity verification against IP reuse (server returns 409 on mismatch).

   A conversation's row carries the sub-agents at work below it (`running_sub_agents`), and `ws_sub_agents` replaces that list. The collector stores and passes on the event only while it holds the row. The event carries the row's `project_id` and `user_id`, and the privacy filter of each open page judges it by them every time. A state of `idle` or `error` empties the list, which also repairs a lost event, and after a reconnect the collector sends the list of every row where it changed.

   When a node's health, reachability or version changes (a `health_changed` that changes its verdict, a failed connection that marks it unreachable or changes the reason, a reconnect's `node_snapshot`), the collector sends browsers a `node_updated` event carrying the node's snapshot entry without its workstream list, so open pages show the change without a reload. `aggregate` ticks and discovery's updates to `server_url` and `max_ws` are not forwarded, so those fields are as of the last `node_updated`. A `node_snapshot` whose `health` or `aggregate` is not an object is refused: the node is marked unreachable (`MalformedSnapshotError`) and the connection retried. A stream that ends without an error is retried after the same pause as a failed one.

A `get_snapshot()` method builds the full cluster state under a single lock acquisition — overview aggregates and per-node workstream lists in one atomic read. This is served both as a REST endpoint and as the initial SSE event on client connect.

### Thread Safety

All reads and writes to the node/workstream map are protected by a single `threading.Lock`. Query methods acquire the lock, copy data, and release before returning.

### Scale Considerations

- **50,000 workstreams** (1,000 nodes × 50 per node) at ~500 bytes each = ~25 MB in memory
- **1,000 nodes** connected via persistent SSE — a single asyncio event loop multiplexes all connections with negligible overhead. Ensure `ulimit -n` >= 4096 for fd headroom
- **Filtering and pagination** run in-memory on the full workstream list — sub-millisecond at this scale
- **SSE fan-out** uses per-client queues (2,000 events) — backed-up clients get events dropped, not blocking
- **Database** — for clusters sharing PostgreSQL, use [PgBouncer](pgbouncer.md) in transaction pooling mode

---

## HTTP API

### `GET /v1/api/cluster/overview`

Cluster-wide state counts and aggregate metrics.

```json
{
  "nodes": 847,
  "workstreams": 4219,
  "states": {"running": 1847, "thinking": 312, "attention": 89, "evaluation": 4, "idle": 1940, "error": 31},
  "aggregate": {"total_tokens": 12400000, "total_tool_calls": 34200},
  "version_drift": true,
  "versions": ["0.3.0", "0.3.1"]
}
```

`version_drift` is `true` when nodes report different versions. `versions` lists all unique version strings sorted alphabetically.

### `GET /v1/api/cluster/nodes?sort=activity&limit=100&offset=0`

Paginated node list. Sort options: `activity` (default, by running+attention+evaluation count), `tokens`, `name`.

```json
{
  "nodes": [
    {
      "node_id": "db-west-04",
      "server_url": "http://10.0.3.4:8080",
      "ws_total": 6, "ws_running": 4, "ws_thinking": 0, "ws_attention": 1, "ws_evaluation": 0, "ws_idle": 1, "ws_error": 0,
      "total_tokens": 48200,
      "started": 1709294400.0,
      "reachable": true,
      "reachable_reason": "",
      "health": {"status": "ok", "version": "0.3.0"},
      "version": "0.3.0"
    }
  ],
  "total": 847
}
```

### `GET /v1/api/cluster/workstreams?state=running&node=db-west-04&search=perf&page=1&per_page=50`

Filtered, paginated workstream list. All query parameters are optional. `per_page` is capped at 200.

```json
{
  "workstreams": [
    {
      "id": "a1b2c3d4", "name": "perf-db-west", "state": "running", "node": "db-west-04",
      "title": "Query latency analysis", "tokens": 24100, "context_ratio": 0.18,
      "activity": "bash: EXPLAIN ANALYZE...", "activity_state": "tool", "tool_calls": 42
    }
  ],
  "total": 1847, "page": 1, "per_page": 50, "pages": 37
}
```

### `GET /v1/api/cluster/node/{node_id}`

Single node detail with all its workstreams.

```json
{
  "node_id": "db-west-04",
  "server_url": "http://10.0.3.4:8080",
  "health": {"status": "ok", "version": "0.2.0", "model": "kappa_20b_131k"},
  "workstreams": [...],
  "aggregate": {"total_tokens": 48200, "total_tool_calls": 156},
  "reachable": true,
  "reachable_reason": ""
}
```

### `GET /v1/api/cluster/snapshot`

Full cluster state in a single response — all nodes with their workstreams plus overview aggregates. Built under a single lock for internal consistency. Used by the browser on initial load and SSE reconnect.

```json
{
  "nodes": [
    {
      "node_id": "db-west-04",
      "server_url": "http://10.0.3.4:8080",
      "max_ws": 10,
      "reachable": true,
      "reachable_reason": "",
      "version": "0.3.0",
      "health": {"status": "ok", "version": "0.3.0"},
      "aggregate": {"total_tokens": 48200, "total_tool_calls": 156},
      "workstreams": [
        {"id": "a1b2c3d4", "name": "perf-db-west", "state": "running", ...}
      ]
    }
  ],
  "overview": {
    "nodes": 847,
    "workstreams": 4219,
    "states": {"running": 1847, "thinking": 312, "attention": 89, "evaluation": 4, "idle": 1940, "error": 31},
    "aggregate": {"total_tokens": 12400000, "total_tool_calls": 34200},
    "version_drift": false,
    "versions": ["0.3.0"]
  },
  "timestamp": 1709294400.0
}
```

### `POST /v1/api/cluster/workstreams/new`

Create a new workstream on a target node. The console proxies the creation request to the target node's HTTP API. Requires `write` scope.

Request:

```json
{
  "node_id": "db-west-04",
  "name": "perf-analysis",
  "model": "gpt-5",
  "project_id": "proj_analytics",
  "initial_message": "Profile the slow query"
}
```

All fields are optional:
- `node_id` — targeting mode:
  - **omitted or `"auto"`** — console picks the reachable node with the most available capacity (max_ws - ws_total) and proxies the request to it.
  - **`"pool"`** — compatibility alias for automatic placement on the reachable node with the most headroom.
  - **specific node ID** — requires execution on that node, including after restart or close.
- `name` — workstream display name. Auto-generated if omitted.
- `model` — model alias from the target node's registry. Uses the node's default model if omitted. When that model isn't loaded on the node, the create fails with 503 and `"code": "model_not_loaded"`; no other model is used.
- `judge_model` — optional judge-model alias for this workstream. One that can't be used is never replaced by another model: no LLM judges its tool calls until it can be.
- `initial_message` — first message dispatched after the workstream is published.
- `skill` — enabled profile/skill to snapshot onto a fresh workstream.
- `persona` — enabled persona slug; empty uses the interactive default.
- `project_id` — project to attach, subject to the target node's membership gate.
- `resume_ws` — source ID to **fork** atomically into a new workstream. The
  source remains unchanged; its checkpoint-bounded history, configuration,
  persona, project, and attachment references are copied transactionally.
  Omission of a destination node inherits the source's execution requirement;
  an explicit destination pins the new conversation there.
- `resume_ws_exact` — require the exact source ID without alias resolution.
- `required_node_id` — optional explicit execution requirement; must agree with
  a specific `node_id` when both are supplied.

The endpoint also accepts the same multipart create shape as a node: one
JSON-encoded `meta` field plus up to ten `file` parts, at most 64 MiB in
total. Files require an `initial_message` in the dashboard launcher. Files
cannot be combined with `resume_ws`; fork first and upload on the new
workstream.

Response:

```json
{
  "status": "ok",
  "correlation_id": "a1b2c3d4e5f6",
  "target_node": "db-west-04"
}
```

The response is returned only after the target node has durably published the
workstream. Its hidden `creating` reservation has already crossed to `idle`,
and the node emitted `ws_created` before any initial-message state event. The
cluster SSE event may therefore arrive before or after the HTTP response;
clients should reconcile both by the returned `correlation_id`/workstream ID
rather than treating them as two creates.

For safety, the console masks most target-node failures as the opaque `502`
shape `{"error":"Dispatch to node <node_id> failed"}` instead of reflecting
arbitrary node text or retry-triggering 401/429 responses. Coded
`server.require_project` (`400`) and wrong-execution-node (`409`) refusals retain
their actionable wording. Consult the target node's logs for the underlying create
correlation when a reachable node returns a masked 502. When the create may have
reached the node but no reply was read, a create that outlasts the console's
30-second wait say, the `502` instead has `code: "upstream_no_reply"` and says
the request may have been processed: the workstream may exist, so check before
creating it again.

### `GET /v1/api/cluster/events`

Server-Sent Events stream for real-time cluster updates. The first event is always a `snapshot` containing the full cluster state (same shape as `GET /v1/api/cluster/snapshot` with an added `type: "snapshot"` field), followed by incremental events. `node_updated` carries a node's snapshot entry without its `workstreams`, sent when its health, its reachability or the reason for it, or its version changes; its `aggregate`, `server_url` and `max_ws` are as of that moment. Apply it by replacing the node's fields and keeping its workstream list:

```
data: {"type":"cluster_state","ws_id":"a1b2","node_id":"db-west-04","state":"running"}
data: {"type":"ws_created","ws_id":"e5f6","node_id":"api-east-01","name":"new-task"}
data: {"type":"ws_closed","ws_id":"a1b2"}
data: {"type":"ws_sub_agents","ws_id":"e5f6","node_id":"api-east-01","running_sub_agents":[{"ws_id":"c3d4","parent_ws_id":"e5f6","name":"Read last night's log","state":"running"}],"project_id":"proj_analytics","user_id":"u1"}
data: {"type":"node_joined","node_id":"db-west-05"}
data: {"type":"node_lost","node_id":"db-west-03"}
data: {"type":"node_updated","node_id":"db-west-04","server_url":"http://10.0.3.4:8080","max_ws":10,"reachable":true,"reachable_reason":"","version":"0.3.0","health":{"status":"ok","version":"0.3.0"},"aggregate":{"total_tokens":48200,"total_tool_calls":156}}
```

`ws_sub_agents` has the whole list of the sub-agents at work below a workstream, which replaces the one you have. Ignore it for a workstream you don't have. A `cluster_state` with `idle` or `error` empties the list too. Each workstream of the snapshot, of `GET /v1/api/cluster/workstreams` and of `GET /v1/api/cluster/node/{node_id}` carries the same list as `running_sub_agents`. The [API reference](api-reference.md#get-v1apieventsglobal) describes its items.

The `ws_closed` of a workstream that was deleted, and not only closed, has `"reason":"deleted"`.

Keepalive comments (`: keepalive\n\n`) are sent every 5 seconds. Clients should reconnect on error with exponential backoff.

### `GET /health`

```json
{
  "status": "ok",
  "service": "turnstone-console",
  "nodes": 847,
  "workstreams": 4219,
  "version_drift": false,
  "versions": ["0.3.0"]
}
```

### Admin API

User and token management endpoints. All admin endpoints require `approve` scope, except for the setup endpoint which is public.

#### `POST /v1/api/auth/setup`

Creates the first admin user when no users exist. Public endpoint (no auth required). Returns a JWT and sets a session cookie. Returns `409` if users already exist. See [Security: First-time setup](security.md#first-time-setup) for full details.

#### `POST /v1/api/admin/users`

Create a new user.

```json
{
  "username": "alice",
  "password": "s3cret",
  "scopes": ["read", "write"]
}
```

#### `GET /v1/api/admin/users`

List all users.

```json
{
  "users": [
    {"user_id": "u_abc123", "username": "alice", "scopes": ["read", "write"], "created": "2026-03-01T12:00:00Z"}
  ]
}
```

#### `DELETE /v1/api/admin/users/{user_id}`

Delete a user and revoke all their tokens.

#### `POST /v1/api/admin/users/{user_id}/tokens`

Create an API token for the given user. Returns a `ts_`-prefixed token string that can be used for Bearer auth or passed to `client.login(token="ts_xxx")`. `scopes` is a comma-separated string (default `"read,write,approve"`), and `expires_days` an optional whole number of days, at least 1.

```json
{
  "name": "CI pipeline",
  "scopes": "read,write"
}
```

#### `GET /v1/api/admin/users/{user_id}/tokens`

List active tokens for a user (token strings are not returned, only metadata).

#### `DELETE /v1/api/admin/tokens/{token_id}`

Revoke a specific API token.

### Channel links

| Method | Path | Description |
|--------|------|-------------|
| GET | `/v1/api/admin/users/{user_id}/channels` | List channel links for a user |
| POST | `/v1/api/admin/users/{user_id}/channels` | Link a channel account (channel_type, channel_user_id) |
| DELETE | `/v1/api/admin/channels/{channel_type}/{channel_user_id}` | Unlink a channel account |

These endpoints manage the `channel_users` table mappings that connect external platform identities (e.g. Discord user IDs) to turnstone users. See [Channel Integrations](channels.md) for details on the linking flow.

#### `GET /v1/api/auth/status`

Public endpoint for login UI state detection. Returns auth configuration, not
current-user identity.

```json
{
  "auth_enabled": true,
  "has_users": true,
  "setup_required": false
}
```

### Auth Scopes

The auth system uses three scopes instead of the earlier read/full role model:

| Scope | Grants |
|-------|--------|
| `read` | Read-only access: dashboards, workstream lists, SSE streams, health |
| `write` | Non-approval mutations: send, create/open/close/delete, cancel, attachments, rewind, and retry |
| `approve` | Tool-approval and admin HTTP surfaces (with their additional RBAC permission checks) |

Scopes are cumulative — a user with `approve` scope can also perform `write` and `read` operations.

---

## Reverse Proxy

The console reverse-proxies each node's server UI at `/node/{node_id}/`. This allows users to interact with any node's workstreams through the console port alone — individual server ports do not need to be exposed to the office network.

### Proxy Routes

| Route | Behavior |
|-------|----------|
| `GET /node/{node_id}/` | Fetches the server's `index.html`, rewrites static and shared asset paths, injects a console-return banner and an inline JS proxy shim |
| `GET /node/{node_id}/static/{path}` | Proxies page-specific static files |
| `GET /node/{node_id}/shared/{path}` | Proxies shared static files (`base.css`, `auth.js`, etc.) |
| `GET /node/{node_id}/v1/api/{path}` | Proxies GET API requests; detects SSE endpoints and streams them |
| `POST /node/{node_id}/v1/api/{path}` | Proxies POST API requests with body forwarding |
| `GET /node/{node_id}/{path}` | Proxies non-API endpoints (health, metrics) |

### URL Rewriting

The server UI uses root-relative URLs (`/v1/api/workstreams/{ws_id}/send`, `/static/app.js`, `/shared/base.css`, etc.). Since `<base>` tags cannot rewrite root-relative URLs, the console uses a JS shim approach:

1. **HTML rewriting** — when serving `index.html`, replaces `href=` and `src=` references to both `/static/` and `/shared/` with the proxy prefix (`/node/{node_id}/static/` and `/node/{node_id}/shared/` respectively).

2. **Inline JS shim** — injects an inline `<script>` block into the proxied HTML (after the console-return banner, before any external scripts) that overrides `window.fetch()` and `window.EventSource()` to prepend the proxy prefix to any root-relative URL. Running the shim inline ensures it executes before any external scripts load, so all API calls and SSE connections are intercepted transparently.

3. **Console-return banner** — injects a thin inline-styled `<div>` after `<body>` with a "← Console" link and the node ID, providing navigation back to the dashboard.

### SSE Proxy

SSE streams (`/v1/api/workstreams/{ws_id}/events`, `/v1/api/events/global`) are proxied as raw byte passthrough — the console opens an `httpx2.AsyncClient.stream()` to the upstream server (with `read=None` and `pool=None` timeouts since SSE connections are long-lived) and relays every byte via `StreamingResponse`. This preserves server-side ping comments, event framing, and keepalives verbatim without parsing or re-encoding.

### Authentication

The proxy mints a short-lived (5-minute) JWT per request carrying the real user's `user_id`, `scopes`, and `permissions` with `aud: turnstone-server`.  The user's console JWT (`aud: turnstone-console`) cannot be forwarded directly — it would be rejected by the server's audience validation — so the console re-signs a new server-audience JWT from the validated `AuthResult`.  This preserves audit attribution (the upstream server sees the real user, not a service identity) and enforces scope narrowing as defense in depth (a read-only console user's proxied request carries only `read` scope). Ordinary users are re-minted with `src="console-proxy"`; coordinator tokens retain `src="coordinator"` plus `coord_ws_id`, and only the validated console service identity with `service` scope retains `src="console"` for trusted owner forwarding. When no user context is available, the proxy falls back to a `ServiceTokenManager` identity `console-proxy` carrying `src="console"` and `{read, write, approve, service}` scopes.  The static `--auth-token` / `proxy_auth_token` is used as a final fallback.

---

## Browser Dashboard

The console uses an L-shaped application shell: a collapsible navigation rail,
a tab bar, and a pane host. On mobile the rail becomes an off-canvas drawer.
The rail is fed by the cluster SSE snapshot and shows:

- state/count filters and the live compute-node list, including version drift;
- active coordinator and interactive workstreams, nested under their
  coordinator parent and grouped by project when project metadata is visible;
- the sub-agents at work, below the conversation or sub-agent that started them.
  They are folded at first, behind a button with their number, and leave the rail
  when they end;
- permission-filtered Manage groups that open the singleton Admin pane.

Coordinator and interactive conversations open as tabs inside the same shell. Interactive panes use
the owning node's console proxy, so users do not need direct network access to compute-node ports.
Split-right and split-down actions can display several panes at once. The active tab's accent
underline matches its pane's solid accent border; other visible tabs have a neutral frame. Each tab
has a leading dismiss button: `−` hides a regular split pane while keeping its tab open; `×` closes a
background tab, single pane, or preview. Hiding a pane immediately changes its tab's button to `×`.
Hovering or focusing the button outlines its visible pane with a dashed line, distinct from the active
pane's solid accent. The Dashboard can be hidden from a split but cannot be closed. A trailing chevron
button opens the pane's action menu; Enter, Space, or ArrowDown opens it from the keyboard. The tab
label also supports right-click and Shift+F10. Closing a pane removes only that tab; use the menu's
explicit close or delete action to change the workstream lifecycle. When tabs overflow, their strip
scrolls horizontally; activating a tab or moving keyboard focus to one of its controls reveals the
complete tab. When the strip or tab widths change, the tab with keyboard focus stays visible;
otherwise, the active tab stays visible.

Both conversation views follow new output while you are at the bottom. Scrolling up pauses
autoscroll, including during tool updates and when a response finishes. Scroll down to within 48
pixels of the bottom, or select **Jump to latest**, to resume following. Sending or queuing a message
also brings your new message into view. Each pane keeps its own follow state when you switch tabs.

### Files pane

Select **Files** in the status bar above an interactive conversation's composer to browse
the workspace on that conversation's node. Files requires `files.read` permission and
write access. The built-in admin and operator roles include this permission; role
overrides can revoke it. The Files pane opens beside the conversation
and works in both the standalone server UI and the cluster console. Opening Files from a
different conversation switches to that conversation's node and workspace.

Successful `write_file` and `edit_file` cards include a blue file link. Select it to open
the file's folder and preview in Files. These links also work in saved conversations and
nested task-agent cards. They read the current file on the originating node; they are not
snapshots of earlier contents. `open_preview` cards use the same link styling to reopen
their stored previews.

Choose **Workspace**, **/data**, or **/tmp**, navigate folders, use the breadcrumbs to go back up, and select **Refresh** after tools
create or change files. Select a file to preview HTML, images, PDFs, Markdown, tables, or
text. **Copy** copies text source; **Download** saves the original file. Unsupported
binary files can be downloaded without a preview. HTML follows the existing preview
sandbox: scripts are disabled and remote images/styles require an explicit opt-in.
Folder icons, type labels, and a breadcrumb address bar identify the current location
and its contents. In the cluster console the address bar starts with the conversation's
node ID, such as `node-5:`, because each node has its own locations. Recognized source
files use the shared syntax highlighter; text over 100,000 characters skips highlighting.
Text and Markdown previews start with up to 256 KiB of source. **Load more** expands
the visible prefix in 256 KiB steps, up to 2 MiB. Partial Markdown is shown as plain
source. The pane states when a preview is partial, and **Copy shown text** copies only
that visible portion. **Download** saves the complete original file within the download
limit.

Select **Upload** to choose files, or drag files onto the directory browser, to upload
them to the displayed directory. Uploads require `files.write` in addition to browsing
access; the built-in admin and operator roles include both permissions, and role
overrides can revoke them separately. The destination stays fixed for the upload batch
even if you browse elsewhere. Files upload one at a time, with each result shown in the
pane. Existing names are reported as conflicts and are never overwritten. Uploads are
limited to 100 files per batch and 64 MiB per file; empty files are allowed. The console
streams upload bytes to private staging on the node, and the file appears after the
upload completes. Folder uploads are not supported.

**Workspace** is the node's configured `[tools] workspace_dir` (or `TURNSTONE_WORKSPACE`,
normally `/workspace` in Docker), falling back to the server's working directory when
neither is set. **/data** and **/tmp** browse those directories on the same node. These
locations are shared by workstreams; they are not private per-conversation filesystems.
Browsing stays inside the selected root and does not follow symlinks. An unavailable
location is reported as an error. Listings examine at most 1,000 entries and downloads
are limited to 64 MiB. Text and Markdown previews show at most the first 2 MiB; files
within the download limit can be downloaded in full. Larger text files can still be
previewed, with the download limit explained and Download disabled. Complete previews
are limited to 2 MiB for tables,
4 MiB for HTML/images, and 32 MiB for PDFs; files above those limits remain downloadable
within the download limit.

The pane is opened by the user. Uploads create files; the pane does not edit or delete files,
automatically open generated files, or launch from coordinator conversations.
Closing the Files pane leaves the conversation and files intact.

### Dashboard pane

The home view is coordinator-first. It contains the persistent workstream
launcher plus the saved-sessions list. Selecting a state count opens the
filtered workstream table inside the same Dashboard pane; selecting a compute
node opens its proxied node surface. Cluster SSE updates keep rail state,
workstream rows, and tab state glyphs synchronized.

### Workstream launcher

The landing-page composer starts a workstream with an optional initial task and
attachments. A Coordinator / Interactive / Scheduled toggle selects the target
kind; each option appears only when the caller holds its permission
(`admin.coordinator`, `workstreams.create`, `admin.schedules`), and the toggle
is hidden when only one kind is available. Its options include:

- **Node placement** — "Least loaded" picks the reachable node with the most
  headroom, or "Specific node" pins the create to a node from the live list.
- **Persona** — optional dropdown listing the enabled personas for the workstream kind. Sets the system-message composition and capability envelope at creation, snapshotted server-side; empty uses the kind's default. Picking one requires no `persona.*` permission.
- **Skill** — optional dropdown listing enabled skills. For an interactive workstream, applies the skill's auto-approve policy, allowed tools and completion targets at creation and keeps the skill's text as it was then; a coordinator takes only the skill's text, looked up by name on each reopen (#1320). The model comes from the **Model** selector.
- **Project** — optional project filing. Private projects require owner/member access. A coordinator child inherits its parent's project unless explicitly routed to another attachable project.
- **Name** — optional text input. Auto-generated if left empty.
- **Model** — optional selector populated from the target model registry.
- **Judge Model** — optional selector for the judge alias (overrides the default
  judge model for this workstream).

Interactive launches additionally expose node strategy / node selection.
Submitting uses `POST /v1/api/cluster/workstreams/new`; coordinator launches use
the console's coordinator create surface. A toast confirms the committed
create, while SSE updates the dashboard and opens the resulting pane.

**Scheduled** launches store a schedule instead of starting anything: the
scheduler later dispatches the task as an interactive workstream (see
[Scheduled Tasks](#scheduled-tasks)). The kind carries the interactive field
set, including node placement, and reveals a **When** builder between the
kind toggle and the composer with Daily / Weekly / Monthly / Interval / Once /
Cron modes and a live "next runs" read-out. Recurring times are entered in the
browser's time zone, which is stored with the schedule and is the zone the
scheduler evaluates the cron in, so a wall-clock time keeps its meaning across
daylight-saving changes; the time inputs are labelled with the zone. A one-shot
takes local time. The read-out and the confirmation show each run in the
browser's local zone. The task text becomes the schedule's initial message and
is required; the Name option, when empty, is derived from the task's first
line. Judge model and attachments do not apply, so the kind hides them.
Submitting uses `POST /v1/api/admin/schedules`; a confirmation beneath the
composer names the first run, and the schedule is then managed under Admin ›
Schedules.

Files require a non-empty initial task so the first turn consumes the staged
attachments. The console shell does not currently expose a fork action; use the
node's standalone workstream UI or the create API's `resume_ws` field.

### Large pasted text

Browser composers turn plain text longer than 2,000 Unicode code points into a
`text/plain` attachment named `pasted-text.txt`. A paste exactly at the
threshold stays inline. This applies to the interactive and coordinator send
boxes, the console home launcher, and the node dashboard and new-workstream
composers.

Clipboard files take priority over clipboard text. Text larger than the 512 KiB
attachment ceiling also stays inline, so the browser does not discard it before
a rejected upload. Attachments require a companion message and cannot be sent
as live-turn interjections; a busy composer preserves its message and chips for
an idle retry.

### Saved and filtered sessions

Saved coordinator and interactive sessions share one list with kind and persona
labels, search by name, project or ID, sorting, pagination, and multi-select
deletion. A session is saved when it has history and no process has it loaded,
so a coordinator a crashed console left behind appears once its owner lease
expires. The server searches, sorts and pages the whole list, so every stored
session is reachable; sorting and searching pause while rows are selected for
deletion. Opening a saved coordinator rehydrates it in the console; opening a
saved interactive session resolves its node, calls `open`, and then connects the
node-proxied pane.

Console-hosted coordinator sessions have no count limit. The
`server.workstream_idle_timeout` setting still controls their idle cleanup; at
`0`, a loaded coordinator stays loaded until it is closed.

The filtered live table carries STATE, NAME, MODEL, NODE, TASK, TOKENS, and CTX
columns. The browser maintains a local `clusterState` initialized from the
cluster snapshot and updated incrementally by SSE; the filtered view normally
renders from that state without another API round trip.

### Admin pane

Accessed via the "admin" button in the header (visible when authenticated
with `approve` scope). Provides user, API token, channel link, MCP server,
and skill management with tabs that include Users, API Tokens, Channels,
Schedules, Watches, Personas, Roles, Policies, Prompts, Judge, Skills,
MCP Servers, Usage, Audit, Memories, Models, Nodes, Settings, and TLS.  See also
[Governance](governance.md) for the Roles, Policies, Skills, Usage, and
Audit tabs, and [Settings](settings.md) for the database-backed
configuration editor.

The **Channels** tab links users to either a Discord or Slack account
via a per-row channel-type selector. The **Models** tab is a CRUD
editor for `model_definitions`, including static and dynamic backend-auth
modes and a per-process **Max concurrent generations** limit for each alias
(`0` means unlimited). The limit is shared by every model-backed role using
that alias and a streaming generation holds its slot through the full decode.
Model edits rebind existing workstreams at their next send while
in-flight requests keep their original definition snapshot; see
[Settings](settings.md#model-definition-reloads) for the full contract. The **Nodes** tab edits per-node
metadata, and the **TLS** tab manages CA and leaf certificates for the
internal mTLS fabric.  The **Settings** tab edits ConfigStore values
live; edits apply without restart.

**Users tab:**

- Grid table listing all users (username, display name, role, creation date)
- "Create User" button opens a modal with fields for username, display name,
  and password (validated: username 1-64 ASCII, password min 8 characters)
- Delete button on each row opens a styled confirmation modal before
  removing the user and cascading to revoke all their tokens

**Tokens tab:**

- User selector dropdown to pick which user's tokens to manage
- Grid table listing tokens for the selected user (name, prefix, scopes,
  creation date)
- Scope badges rendered as colored pills for visual clarity
- "Create Token" button opens a modal with fields for token name and scope
  checkboxes
- On creation, a "Token Created" modal displays the raw `ts_`-prefixed
  token with a copy button. The token is shown once and cannot be retrieved
  again.
- Revoke button on each row opens a styled confirmation modal before
  deleting the token

**Channels tab:**

- User selector dropdown to pick which user's channel links to manage
- Grid table listing linked channel accounts for the selected user
  (channel type, channel user ID, creation date)
- "Link Channel" button opens a modal with fields for channel type
  (e.g. `discord`) and the platform user ID
- Unlink button on each row opens a styled confirmation modal before
  removing the channel mapping
- Admins can force-link users who have not self-linked via `/link` in
  Discord

**MCP Servers tab:**

Choose authentication using the [MCP authentication guide](mcp-oauth.md), which
covers shared tokens, per-user consent, org sign-in, and remote Docker setup.

The tab has two views toggled via a pill control: **Servers** and
**Registry**.

- **Servers view** -- lists all installed MCP servers with source badges
  (CONFIG, MANUAL, REGISTRY), transport badges, tool/resource/prompt
  counts, per-node connection status, and CRUD actions for DB-managed
  servers. A server that fails to connect shows **error**, and its row
  details give the reason on each node (the console's own connection for
  coordinator sessions included). A saved server whose connect fails stays
  in the list and is retried until it connects, as at startup: by the
  [health check](tools.md#health-checks-and-keepalive), or, with the
  health check turned off, by every reload, including the one each save
  starts. Disable or delete it to stop the retries. Saving refuses a
  Streamable HTTP URL that cannot be parsed and a header that no request
  could carry (a stray space at either end of a value, a character outside
  ASCII), whether the server comes from the form, an import or the
  registry. A connected server that lists a tool whose input schema is not
  valid JSON Schema, or whose name a question about a call couldn't show,
  shows a **tools skipped** badge: models are not offered that tool, and
  the server's details name each tool left out and what is wrong with its
  schema or name. Its other tools work as usual
- **Test connection** -- the add and edit forms test a Streamable HTTP
  server with no authorization or static headers before you save it. The
  console connects once with the form's values, the way a save would, and
  shows the server's tools and its resource and prompt counts, or why the
  connection failed: the HTTP status, a TLS failure, a timeout, a URL that
  serves a web page or other non-MCP content, or the catalog entry that
  fails validation. It also lists the tools a save would leave out because
  of their input schema or name. Nothing is saved. The test runs from the
  console's network position; nodes connect from their own,
  so a host that only nodes can reach fails the test but works once saved.
  OAuth servers need a sign-in first and stdio servers run on each node, so
  neither can be tested. The console runs two tests at a time and turns
  away a third until one ends. Each test is audited (`mcp_server.test`,
  with the scheme, host, port and outcome, and whether certificate
  verification was skipped)
- **Skip certificate verification** -- the form offers it for a Streamable
  HTTP server with no authorization or static headers. It is off by
  default, and the form explains the risk: the console and every node
  then accept any certificate the server presents, so anyone who can
  intercept the connection can pose as the server. Meant for a device on
  your own network whose self-signed certificate cannot be added to the
  trust store; see [Servers with self-signed
  certificates](tools.md#servers-with-self-signed-certificates). The list
  marks every saved server that skips verification **NO CERT CHECK**
- **Registry view** -- search the official MCP Registry to discover and
  install servers. Results show server name, description, version, source
  type badges (remote/npm/pypi), and Install/Installed/Update buttons.
  Remote servers without required configuration are installed with one
  click; servers needing env vars, headers, or URL variables open an
  install modal for configuration

**Accessibility:**

- Full keyboard navigation: focus traps in modals, Escape to close, arrow
  keys for tab switching
- Responsive layout with column hiding at 700px breakpoint

**First-time setup:**

The console also exposes `POST /v1/api/auth/setup` for first-time
bootstrap. When no users exist, the setup wizard calls this public endpoint
to create the initial admin user and receive a JWT in one step. See
[Security: First-time setup](security.md#first-time-setup) for details.

---

## Scheduled Tasks

The console includes a background **TaskScheduler** daemon that creates workstreams on a timed basis via HTTP proxy to target nodes. It supports cron-based recurring schedules and one-shot `at` schedules.

Schedules are created and managed under Admin › Schedules, and can also be
created from the dashboard launcher's Scheduled kind (see
[Workstream launcher](#workstream-launcher)). Both surfaces share one timing
builder, which labels the recurring-time inputs with the zone they are read in:
the browser's for a new schedule, the saved zone when editing (an edit never
re-zones a schedule to the editor's browser). The admin shelf additionally
offers a description, auto-approve, notification targets and the pool / all
target modes; its list names a schedule's zone beside the cron when it is not
UTC.

### Architecture

The scheduler runs as a daemon thread inside the console process. Every `check_interval` seconds (default 15) it:

1. Acquires a distributed lock via the `system_settings` table (prevents duplicate dispatch in multi-console deployments)
2. Queries the storage backend for tasks whose `next_run <= now` and `enabled = true`
3. Dispatches each due task as one or more workstream creation requests via HTTP proxy
4. Updates `last_run` and computes the next `next_run` (or disables one-shot `at` tasks). A recurring schedule whose zone the host can no longer resolve, or whose expression has no future firing, is disabled with the reason recorded in its run history; re-enabling it re-validates the stored timing. A firing on which no node created the workstream is held when that is certain (no reachable node, a connection that never opened, a node's 4xx answer): its `next_run` stays at the due time and the firing is attempted again about once a minute (`retry_interval`) for five minutes after its first failed attempt (`retry_window`), then given up. When the answer does not say whether the workstream was created (a lost reply, a connection dropped mid-request, a 5xx) the firing is not retried, since another attempt could create a second workstream; its `failed` row says so. A given-up or unretried firing advances the schedule from the clock with `last_run` untouched; a one-shot is disabled with the reason in its run history and needs a new time to run again. Held firings are kept in a `system_settings` row beside the scheduler lock, so every console paces them alike and a restart does not restart the window.
5. Releases the lock

Run history is automatically pruned (runs older than 90 days) approximately once per hour.

### Schedule Types

| Type | Field | Behavior |
|------|-------|----------|
| `cron` | `cron_expr`, `timezone` | Recurring schedule using standard 5-field cron syntax, evaluated in `timezone` (an IANA name such as `America/New_York`; default `UTC`). Requires `croniter`. |
| `at` | `at_time` | One-shot: fires once at the given ISO 8601 timestamp (must include timezone), then auto-disables. |

A cron's fields are wall-clock in its `timezone`: `30 2 * * *` in
`America/New_York` fires at 02:30 local on either side of a daylight-saving
change, and a weekly day is the local day. A time the spring-forward gap
removes fires at the first instant after it. On the fall-back day an
expression that names times of day (literal minute and hour fields or
ranges without a step, such as `0 1-2 * * *`, or a shorthand such as
`@daily`) fires each of them once, while a cadence (a step or wildcard in
either field) keeps firing through the repeated hour, which is real time.
`next_run` and `last_run` are always stored in UTC, whatever the zone; for a
one-shot the offset in `at_time` is folded into `next_run` while `at_time`
itself is kept as submitted. Schedules created before the zone was stored
carry `UTC`, the zone they were always evaluated in.

### Target Modes

| Mode | Behavior |
|------|----------|
| `auto` | Picks the reachable node with the most available capacity |
| `pool` | Compatibility alias for the reachable node with the most headroom |
| `all` | Fan-out to all reachable nodes (capped at `max_fan_out`, default 20) |
| `<node_id>` | Targets a specific node by ID |

### Approvals in a scheduled run

Nobody is there to answer a scheduled run's questions. A call that needs
approval waits until somebody answers it in the console, by default without end.
Its sub-agents ask as well: a run whose sub-agent fetches a page or searches the
web stops there, even if `task_agent` itself was approved beforehand.

A waiting run keeps its place on the node until somebody answers or closes it,
and the schedule starts the next run all the same. An hourly schedule takes all
the places of a node (`server.max_workstreams`, 50 by default) in about two
days, and the node then refuses new conversations. If you set a limit in
`tools.approval_timeout_seconds` (see [Approval Wait
Timeout](settings.md#approval-wait-timeout)), a call that nobody answers in time
is refused and the run goes on without it. The limit holds for every
conversation.

Approve what the run needs before it starts:

- `auto_approve_tools` on the schedule (API and SDK) names the tools that run
  without a question, for this schedule only. A run whose sub-agents read the web
  needs `["task_agent", "web_fetch", "web_search"]`.
- An `allow` [tool policy](governance.md#tool-policies) does the same for every
  conversation of every user.
- **Auto-approve tool calls** in the schedule form (`auto_approve`) approves
  every call, shell commands included, and those of its sub-agents. A narrow
  persona that has `task_agent` doesn't limit such a run (see
  [Sub-agents](personas.md#choosing-a-persona)).

With `tools.allow_private_network` on, approving `web_fetch` beforehand also
covers addresses inside your network. A `deny` policy refuses a call that the
schedule approves.

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `check_interval` | `15.0` | Seconds between scheduler ticks |
| `lock_ttl` | `60` | Distributed lock TTL in seconds |
| `max_fan_out` | `20` | Maximum nodes for `all` target mode |
| `retry_window` | `300.0` | Seconds after a firing's first failed attempt during which it is retried |
| `retry_interval` | `60.0` | Seconds between attempts of a held firing |

Dependency: `croniter` (installed with turnstone).

### Schedule API

All schedule endpoints require `approve` scope. Maximum 200 schedules.

#### `GET /v1/api/admin/schedules`

List all scheduled tasks.

```json
{
  "schedules": [
    {
      "task_id": "a1b2c3d4",
      "name": "nightly-checks",
      "description": "Run nightly health checks",
      "schedule_type": "cron",
      "cron_expr": "0 2 * * *",
      "at_time": "",
      "timezone": "America/New_York",
      "target_mode": "auto",
      "model": "",
      "initial_message": "Run the nightly health check suite.",
      "auto_approve": false,
      "auto_approve_tools": [],
      "enabled": true,
      "created_by": "u_admin",
      "last_run": "2026-03-05T02:00:00Z",
      "next_run": "2026-03-06T02:00:00Z",
      "created": "2026-03-01T12:00:00Z",
      "updated": "2026-03-05T02:00:01Z"
    }
  ]
}
```

#### `POST /v1/api/admin/schedules`

Create a scheduled task.

Request:

```json
{
  "name": "nightly-checks",
  "description": "Run nightly health checks",
  "schedule_type": "cron",
  "cron_expr": "0 2 * * *",
  "timezone": "America/New_York",
  "target_mode": "auto",
  "initial_message": "Run the nightly health check suite.",
  "auto_approve": false,
  "enabled": true
}
```

Required fields: `name`, `schedule_type`, `initial_message`. For `cron` schedules provide `cron_expr` and, optionally, `timezone` (an IANA zone name; absent or blank means `UTC`); for `at` schedules provide `at_time` (ISO 8601 with timezone, must be in the future). A field sent as `null` is rejected with `400` naming the field.

Response: `ScheduleInfo` (same shape as list items above). Returns `400` for invalid cron syntax, a cron that never matches a real calendar date, an unknown `timezone`, naive timestamps, or past `at_time`. Returns `409` if the 200-schedule cap is reached.

#### `GET /v1/api/admin/schedules/{task_id}`

Get a single scheduled task. Returns `ScheduleInfo` or `404`.

#### `PUT /v1/api/admin/schedules/{task_id}`

Partial update — only include fields to change; a field sent as `null` is rejected with `400` naming the field, as is a blank `timezone` (name a zone to change it). A timing field resent with its stored value is not a change. If `schedule_type`, `cron_expr`, `at_time`, or `timezone` change, `next_run` is recomputed automatically.

```json
{
  "enabled": false
}
```

Response: updated `ScheduleInfo`. Returns `400` for validation errors, `404` if not found.

#### `DELETE /v1/api/admin/schedules/{task_id}`

Delete a scheduled task and all its run history. Returns `{"status": "ok"}` or `404`.

#### `GET /v1/api/admin/schedules/{task_id}/runs?limit=50`

List execution history for a task (most recent first). `limit` defaults to 50, max 200.

```json
{
  "runs": [
    {
      "run_id": "r_abc123",
      "task_id": "a1b2c3d4",
      "node_id": "db-west-04",
      "ws_id": "ws_xyz",
      "correlation_id": "corr_789",
      "started": "2026-03-05T02:00:00Z",
      "status": "dispatched",
      "error": ""
    }
  ]
}
```

Status is `dispatched` on success, `failed` with an `error` message (e.g. no reachable nodes) for each attempt that created no workstream, or `disabled` when the schedule was disabled at dispatch, with the reason in `error`: no next firing could be computed, or a one-shot's firing was given up. When a failed firing is retried, and when it is not, is described under the scheduler's architecture above.

---

## CLI Commands

The `/cluster` command in the turnstone CLI queries the console's HTTP API. Requires `--console-url` or `[console] url` in config.toml.

| Command | Description |
|---------|-------------|
| `/cluster status` | Cluster overview — node/workstream counts, state breakdown, aggregate stats |
| `/cluster nodes` | Node table — WS, RUN, ATTN, TOKENS per node |
| `/cluster workstreams [state] [node=X]` | Filtered workstream list with state, name, node, tokens, context |
| `/cluster node <id>` | Single node's workstreams with activity details |

---

## Configuration

CLI flags for `turnstone-console`:

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Bind host |
| `--port` | `8090` | HTTP port |
| `--log-level` | `INFO` | Log level |

Config file (`~/.config/turnstone/config.toml`):

```toml
[console]
host = "0.0.0.0"
port = 8090
url = "http://localhost:8090"   # used by CLI /cluster commands
```

---

## Deployment

```bash
# Start turnstone servers (one per node)
turnstone-server --port 8080

# Start cluster console (one instance)
turnstone-console --port 8090
```

Open `http://localhost:8090` for the cluster dashboard. Create workstreams from
the persistent Dashboard launcher. Selecting a workstream opens a coordinator
or node-proxied interactive pane in the console shell — no direct access to
server ports is required.
