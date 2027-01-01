"""Pydantic v2 models for turnstone-server API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# Pydantic evaluates this annotation while building the schema, so the symbol
# must remain available at runtime rather than behind TYPE_CHECKING.
from pydantic.json_schema import SkipJsonSchema  # noqa: TC002

from turnstone.core.workstream import ConversationPersistenceState, WorkstreamKind

# ---------------------------------------------------------------------------
# Workstream management
# ---------------------------------------------------------------------------


class SendRequest(BaseModel):
    message: str = Field(description="User message text")
    client_send_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Opaque browser correlation token echoed in the accepted `user_turn` "
            "event and history row. It is not an idempotency key; repeated sends "
            "with the same value remain distinct turns."
        ),
    )
    attachment_ids: list[str] | None = Field(
        default=None,
        description=(
            "Explicit list of attachment ids to inject into this turn. "
            "When omitted, any pending attachments for the caller on "
            "this workstream are auto-consumed. An empty list disables "
            "auto-consumption for this send."
        ),
    )


class DequeueRequest(BaseModel):
    """Body for ``DELETE /v1/api/workstreams/{ws_id}/send``.

    Removes a previously-queued message from the workstream's pending
    queue. ``msg_id`` is the id returned in a prior ``send`` response
    when the workstream was busy and the message was queued.
    """

    msg_id: str = Field(description="Id of the queued message to remove")


class SendResponse(BaseModel):
    status: str = Field(
        description=(
            "'ok' (fresh turn dispatched), 'queued' (folded into the live "
            "turn's interjection queue, or — when `deferred` is true — "
            "parked for dispatch after the current command window), "
            "'queue_full', 'attachments_busy' (attachments can't ride a "
            "queued turn; retry when idle), or 'cross_user_interjection' "
            "(another participant's turn is in flight; carried on the 409 "
            "body)."
        ),
        examples=["ok", "queued", "queue_full", "attachments_busy", "cross_user_interjection"],
    )
    deferred: bool = Field(
        default=False,
        description=(
            "Set on `queued` responses: the message is parked on the "
            "workstream's deferred-send list (a slash-command window holds "
            "the worker slot, or earlier deferred sends are still pending) "
            "and dispatches as an ordinary full-fidelity send afterwards — "
            "it is NOT in a live turn's interjection queue. `DELETE .../send` "
            "retracts it until dispatch. Node-local and in-memory: a node "
            "restart before dispatch drops it (at-most-once intake)."
        ),
    )
    attached_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Attachment ids actually attached to this turn. Subset of "
            "the request's `attachment_ids` (or the auto-consumed pending "
            "set). Empty when the send carries no attachments."
        ),
    )
    dropped_attachment_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Attachment ids the caller requested that the server could "
            "not reserve (lost a race, already consumed, or cross-scope). "
            "The request still proceeds with whatever was reserved; the "
            "client can retry uploads or surface a partial-attach warning."
        ),
    )
    priority: str | None = Field(
        default=None,
        description="Set on `queued` responses: relative priority of the queued message.",
    )
    msg_id: str | None = Field(
        default=None,
        description="Set on `queued` responses: id used to dequeue the message.",
    )


class AttachmentInfo(BaseModel):
    attachment_id: str = Field(description="Opaque id for this attachment")
    filename: str = Field(description="Original upload filename")
    mime_type: str = Field(description="Canonicalized MIME type")
    size_bytes: int = Field(description="Payload size in bytes")
    kind: str = Field(
        description="'image', 'text', 'pdf', or 'audio'",
        examples=["image", "text", "pdf", "audio"],
    )


class UploadAttachmentResponse(AttachmentInfo):
    """Returned after a successful upload."""


class ListAttachmentsResponse(BaseModel):
    attachments: list[AttachmentInfo] = Field(
        description="Pending (unconsumed) attachments for caller+workstream"
    )


class SpeechToTextResponse(BaseModel):
    """Transcript returned for the browser to place into the composer."""

    status: str = Field(default="ok", description="Request outcome")
    transcript: str = Field(description="Transcribed text")
    model_alias: str = Field(default="", description="STT role alias used")


class TextToSpeechRequest(BaseModel):
    text: str = Field(description="Text to synthesize")
    voice: str = Field(
        default="", description="Optional voice override (else audio.tts_voice setting)"
    )


class ApproveRequest(BaseModel):
    approved: bool = Field(description="True to approve, false to deny")
    feedback: str | None = Field(
        default=None,
        description=(
            "Optional feedback forwarded under the initiating execution principal; "
            "authorized peer resolvers must omit it."
        ),
    )
    always: bool = Field(
        default=False,
        description=(
            "For a same-principal approval, auto-approve these tools for future "
            "calls executing as that principal. Authorized peers cannot set this."
        ),
    )
    cycle_id: str | None = Field(
        default=None,
        description="Resolve this exact approval cycle",
    )
    call_id: str | None = Field(
        default=None,
        description="Resolve the approval cycle containing this tool call",
    )


class ApproveResponse(BaseModel):
    status: str = Field(default="ok", description="Request outcome")
    cycle_id: str | None = Field(
        default=None,
        description="Approval cycle that was resolved, or null when none was pending",
    )


class CommandRequest(BaseModel):
    command: str = Field(
        description=(
            "Workstream-local slash command (for example /clear or /instructions). "
            "Lifecycle commands such as /new and /resume are local-CLI-only; "
            "remote clients use the dedicated workstream endpoints."
        )
    )
    ws_id: str = Field(description="Target workstream ID")


class CancelRequest(BaseModel):
    force: bool = Field(
        default=False,
        description="Force cancel: abandon the stuck worker thread immediately. "
        "Use when cooperative cancel has not resolved within a few seconds.",
    )


class CancelResponse(BaseModel):
    status: str = Field(default="ok", description="Request outcome")
    dropped: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Best-effort, credential-redacted snapshot of pending work affected "
            "by cancellation; keys are omitted when not observable"
        ),
    )


class RewindRequest(BaseModel):
    turns: int = Field(
        description="Number of conversation turns (user message + its responses) "
        "to drop from the end. Clamped to the available turn count.",
        ge=1,
    )


class CreateWorkstreamRequest(BaseModel):
    required_node_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description=(
            "Required execution node. Omission permits automatic placement for a fresh "
            "workstream and inherits the source requirement for a fork. An explicit "
            "destination applies only to the new workstream ID."
        ),
    )
    name: str = Field(default="", description="Workstream display name (auto-generated if empty)")
    model: str = Field(default="", description="Model alias from registry")
    judge_model: str = Field(
        default="",
        description=(
            "Optional judge model alias for this workstream. Empty uses the "
            "server's configured judge model. The output guard's LLM stage "
            "runs on it too unless judge.output_guard_model is set. An alias "
            "that can't be used is never replaced by another model: no LLM "
            "judges the workstream's tool calls until it can be."
        ),
    )
    auto_approve: bool = Field(default=False, description="Auto-approve all tool calls")
    auto_approve_tools: str | list[str] = Field(
        default="",
        description=(
            "Tool names to auto-approve even when auto_approve is false, accepted "
            "as either a comma-separated string or an array of strings."
        ),
    )
    user_id: str = Field(
        default="",
        description=(
            "Optional workstream owner override. Honored only for trusted service "
            "identities (currently the console); ordinary callers remain bound to "
            "their authenticated user id."
        ),
    )
    resume_ws: str = Field(
        default="",
        description=(
            "Source workstream ID or alias to fork atomically into the new "
            "workstream (empty = fresh start)"
        ),
    )
    resume_ws_exact: bool = Field(
        default=False,
        description="Require an exact source ID in resume_ws; disable alias and prefix resolution",
    )
    skill: str = Field(default="", description="Skill name")
    persona: str = Field(
        default="",
        description=(
            "Persona name (slug) to create the workstream with. Resolved and "
            "snapshotted at creation — later persona edits never affect this "
            "workstream. Empty selects the kind's default persona; on a "
            "database with no personas seeded the workstream is created "
            "with legacy (unrestricted) behavior."
        ),
    )
    notify_targets: str | list[dict[str, str]] = Field(
        default="[]",
        description=(
            "Notification targets, accepted as either a JSON string or a structured "
            "array of objects containing channel_type + channel_id/user_id"
        ),
    )
    client_type: str = Field(
        default="",
        description=(
            "Client surface type (web, cli, chat, scheduled). "
            "Defaults to web for server-created sessions."
        ),
    )
    initial_message: str = Field(
        default="",
        description=(
            "Optional first user message dispatched as a background turn after "
            "the workstream is created. When attachments are also provided "
            "(via the multipart variant), they are attached to this turn."
        ),
    )
    ws_id: str = Field(
        default="",
        description=(
            "Optional caller-supplied workstream id (32-hex). Required when "
            "creating with attachments via the cluster routing layer so the "
            "console can hash to the owning node before the multipart body "
            "lands. Auto-generated when omitted."
        ),
    )
    kind: WorkstreamKind = Field(
        default=WorkstreamKind.INTERACTIVE,
        description=(
            "Workstream kind — 'interactive' (default) or 'coordinator'. "
            "Coordinator workstreams are created by the console's own "
            "/v1/api/workstreams/new endpoint; clients hitting "
            "/v1/api/workstreams/new should leave this at the default."
        ),
    )
    parent_ws_id: str | None = Field(
        default=None,
        description=(
            "Optional parent workstream id. Populated on children spawned "
            "by a coordinator so the parent/child relationship survives "
            "restart and appears in audit / list views."
        ),
    )
    project_id: str | None = Field(
        default=None,
        description=(
            "Optional project to attach this workstream to. Drives the shared "
            "'project' memory scope; coordinator children inherit the parent's "
            "project."
        ),
    )


class CreateWorkstreamResponse(BaseModel):
    ws_id: str = Field(description="Unique ID of the new workstream")
    name: str = Field(description="Assigned workstream name")
    resumed: bool = Field(
        default=False,
        description="Whether the requested source was successfully forked",
    )
    message_count: int = Field(
        default=0,
        description="Number of messages cloned into the new workstream",
    )
    attachment_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of attachments saved by this request (multipart variant only). "
            "Already attached to the initial_message turn when one was provided; "
            "otherwise left pending for a follow-up POST "
            "/v1/api/workstreams/{ws_id}/send."
        ),
    )
    initial_message_status: Literal["queue_full", "refused_closed"] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description=(
            "Present ONLY when the workstream was created but its "
            "initial_message could not be delivered: 'queue_full' (a raced "
            "live worker's interjection queue was at capacity — resend via "
            "/send; any uploads stay staged) or 'refused_closed' (the "
            "workstream was closed mid-create). Absent whenever the message "
            "was dispatched."
        ),
    )


class CloseWorkstreamRequest(BaseModel):
    """Body for ``POST /v1/api/workstreams/{ws_id}/close``.

    The body must be valid JSON; send ``{}`` when omitting all
    fields. Pre-1.5 the model also carried a body-keyed ``ws_id``;
    1.5 moved that to the path so the body shrinks to the optional
    ``reason``. Coord ignores the body entirely (its close handler
    is wired ``supports_close_reason=False``).
    """

    reason: str | None = Field(
        default=None,
        description=(
            "Optional close reason persisted to ``workstream_config`` "
            "for postmortem. Capped at 512 UTF-8 bytes server-side; "
            "credential-redaction is applied via the output guard."
        ),
    )


# ---------------------------------------------------------------------------
# List / dashboard
# ---------------------------------------------------------------------------


class WorkstreamInfo(BaseModel):
    """Active-list row shape, shared across both kinds.

    Renamed ``id`` → ``ws_id`` and added ``user_id`` in the Stage 2
    ``list``/``saved`` verb lift so the active-list response shape
    matches the rest of the v1 surface (every other shared verb's
    payload uses ``ws_id``). ``user_id`` was previously coord-only;
    interactive now populates it too. SDK consumers reading
    ``row.id`` should swap to ``row.ws_id``.
    """

    ws_id: str
    name: str
    state: str
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE
    parent_ws_id: str | None = None
    user_id: str = ""
    project_id: str | None = None
    persistence_state: ConversationPersistenceState = Field(
        default="healthy",
        description=(
            "Sanitized durable-history status for the loaded workstream: "
            "healthy, pending its first save, retrying automatically, or blocked "
            "by a permanent commit conflict. Older servers and unloaded rows "
            "default to healthy."
        ),
    )


class ListWorkstreamsResponse(BaseModel):
    """Response body for ``GET /v1/api/workstreams`` on either kind.

    Top-level key is ``workstreams`` regardless of the kind serving
    the request — pre-lift coord returned ``{"coordinators": [...]}``;
    convergence lifted both kinds onto the same shape. Coord SDK /
    frontend consumers branching on ``data.coordinators`` swap to
    ``data.workstreams``.
    """

    workstreams: list[WorkstreamInfo]


class PendingApprovalItem(BaseModel):
    """One pending tool-call inside a ``PendingApprovalDetail`` envelope.

    Mirrors the dict ``SessionUIBase.serialize_pending_approval_details``
    emits per item inside each cycle entry. ``heuristic_verdict`` / ``judge_verdict`` are kept
    loosely-typed because the underlying verdict shape varies by tier;
    consumers that want the full structure can decode against
    :class:`turnstone.sdk.events.IntentVerdictEvent`.
    """

    call_id: str = ""
    parent_call_id: str = Field(
        default="",
        description="The ``task_agent`` call of this workstream whose sub-agent asks, if one does.",
    )
    step_call_id: str = Field(
        default="",
        description=(
            "For a sub-agent further down: the call, as this workstream names it, that runs the "
            "one who asks."
        ),
    )
    header: str = ""
    preview: str = ""
    func_name: str = ""
    approval_label: str = ""
    needs_approval: bool = False
    error: str | None = None
    file_path: str | None = None
    heuristic_verdict: dict[str, Any] | None = None
    judge_verdict: dict[str, Any] | None = None


class RecentAutoApproval(BaseModel):
    """One ring-buffer entry for ``DashboardWorkstream.recent_auto_approvals``.

    Records a tool call that bypassed the operator approval gate
    (admin tool policy / skill ``allowed_tools`` allowlist / blanket
    ``auto_approve`` / "Approve + Always" memory).  The coord-tree
    pill reads this list to surface "auto-approved by skill X" so
    the operator can see WHICH calls bypassed and WHY.
    """

    call_id: str = ""
    func_name: str = ""
    approval_label: str = ""
    auto_approve_reason: str = Field(
        default="",
        description=(
            "Source that fired the bypass.  ``skill`` (skill template's "
            "``allowed_tools``), ``always`` (user 'Approve + Always' "
            "click), ``policy`` (admin tool-policy ``allow`` rule), "
            "``blanket`` (workstream-level ``auto_approve=True``), "
            "``smart_approval`` (Smart Approvals: high-confidence LLM "
            "judge ``approve`` verdict), ``unattended_watch`` (a watch "
            "restore loaded the workstream and no client had reached it "
            "yet), or ``auto_approve_tools`` (legacy / unknown writer)."
        ),
    )
    ts: float = Field(
        default=0.0,
        description="Unix epoch seconds when the auto-approve fired.",
    )


class PendingApprovalDetail(BaseModel):
    """Inline approval payload merged into ``DashboardWorkstream``.

    One entry per live approval CYCLE — a gate thread parked in
    ``approve_tools`` awaiting the operator.  Parallel task agents run
    concurrent gates, so a workstream can have several of these at
    once (``pending_approval_details``, oldest first).  Cross-tenant
    exposure here follows the same trusted-team posture as
    ``activity`` / ``tokens`` — see ``server.py``'s ``dashboard``
    handler comment.
    """

    cycle_id: str = Field(
        default="",
        description=(
            "Identity of this approval cycle.  Echo it back on "
            "``POST /v1/api/workstreams/{ws_id}/approve`` to resolve "
            "exactly this round — required for correctness when "
            "several cycles are live (parallel task agents)."
        ),
    )
    call_id: str = Field(
        default="",
        description=(
            "Primary call_id — first non-empty call_id in items list "
            "order. Matches the 409 ``current_call_id`` response from "
            "``POST /v1/api/workstreams/{ws_id}/approve`` so the UI "
            "can render the same identifier the server reports as "
            "current."
        ),
    )
    judge_pending: bool = Field(
        default=False,
        description="LLM judge tier still running; heuristic verdicts may already be present on items.",
    )
    agent_ws_id: str = Field(
        default="",
        description=(
            "The sub-agent right below this workstream that asks, or through which one further "
            "down does. Empty for the workstream's own question. A sub-agent can ask for a tool "
            "that the workstream doesn't have."
        ),
    )
    parent_call_id: str = Field(
        default="",
        description="The ``task_agent`` call that this sub-agent runs for.",
    )
    asked_by: str = Field(
        default="",
        description=(
            "The start of its task, if a sub-agent asks, at whichever level below. "
            "Empty when the workstream itself does."
        ),
    )
    items: list[PendingApprovalItem] = Field(default_factory=list)


class DashboardWorkstream(BaseModel):
    """Dashboard row shape for ``GET /v1/api/dashboard``.

    Renamed ``id`` → ``ws_id`` for v1 row-shape consistency with
    the rest of the workstream surface (active list, saved list,
    history, detail, etc.). Frontend consumers reading
    ``dashboard.workstreams[].id`` swap to ``.ws_id``.
    """

    ws_id: str
    name: str
    state: str
    title: str = ""
    tokens: int = 0
    context_ratio: float = 0.0
    activity: str = ""
    activity_state: str = ""
    tool_calls: int = 0
    node: str = ""
    model: str = ""
    model_alias: str = ""
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE
    parent_ws_id: str | None = None
    user_id: str = ""
    project_id: str | None = None
    persistence_state: ConversationPersistenceState = Field(
        default="healthy",
        description=(
            "Sanitized durable-history status for this live row. Contains no "
            "storage error, commit key, retry count, or conversation content."
        ),
    )
    pending_approval_details: list[PendingApprovalDetail] = Field(
        default_factory=list,
        description=(
            "Inline approval payload for the coordinator children-tree "
            "UI: EVERY live approval cycle, oldest first — parallel "
            "task agents gate concurrently, so a workstream can hold "
            "several prompts at once.  Each entry carries the cycle's "
            "items + per-call_id LLM verdict cache so a coord can "
            "render approve/deny buttons + judge pill without a "
            "separate per-child round-trip; resolve each with its "
            "``cycle_id``.  Empty when no approval is pending.  Also "
            "surfaced (verbatim) on ``GET /v1/api/cluster/ws/live`` "
            "via the ``_CLUSTER_WS_LIVE_KEYS`` projection.  Replaces "
            "1.6's ``pending_approval_detail`` single-object field "
            "(breaking, 1.7)."
        ),
    )
    recent_auto_approvals: list[RecentAutoApproval] = Field(
        default_factory=list,
        description=(
            "Per-ws ring buffer (cap 10) of recent tool calls that "
            "bypassed the operator approval gate. Surfaces "
            "``WebUI._recent_auto_approvals`` so the coord-tree row "
            "can render an 'auto-approved by ...' pill when the "
            "child's skill / blanket / admin-policy rules silently "
            "let a tool through. Also projected onto "
            "``GET /v1/api/cluster/ws/live`` via "
            "``_CLUSTER_WS_LIVE_KEYS``."
        ),
    )


class DashboardAggregate(BaseModel):
    total_tokens: int = 0
    total_tool_calls: int = 0
    active_count: int = 0
    total_count: int = 0
    uptime_seconds: int = 0
    node: str = "local"


class DashboardResponse(BaseModel):
    workstreams: list[DashboardWorkstream]
    aggregate: DashboardAggregate


# ---------------------------------------------------------------------------
# Saved workstreams
# ---------------------------------------------------------------------------


class SavedWorkstreamInfo(BaseModel):
    ws_id: str
    alias: str | None = None
    title: str | None = None
    name: str = ""
    created: str
    updated: str
    message_count: int
    # Enriched fields — all already persisted, no migration. Defaults keep a
    # newer SDK tolerant of an older server that predates these fields.
    state: str = "idle"
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE
    node_id: str = ""
    model_alias: str | None = None
    launch_skill: str | None = None
    #: The total that ``parent=<this row>`` gives the same caller, sub-agents included.
    child_count: int = 0
    context_tokens: int = 0
    context_ratio: float = 0.0
    project_id: str | None = None
    persona: str | None = None
    parent_ws_id: str | None = None
    #: A call of the parent started it; otherwise a row with a parent is a coordinator's child.
    sub_agent: bool = False


class ListSavedWorkstreamsResponse(BaseModel):
    """One page of saved workstreams.

    ``total`` counts every row matching the request, across all pages: the
    top-level rows, the matches of a search, or the children of ``parent``.
    ``limit`` and ``offset`` echo the page the server applied. A server older
    than paging sends only ``workstreams``; the defaults keep a newer SDK
    reading it.
    """

    workstreams: list[SavedWorkstreamInfo]
    total: int = 0
    limit: int = 0
    offset: int = 0


# ---------------------------------------------------------------------------
# Detail / history (Stage 2 verb lift — both kinds expose these)
# ---------------------------------------------------------------------------


class WorkstreamDetailResponse(BaseModel):
    """Response body for ``GET /v1/api/workstreams/{ws_id}``.

    Renamed and relocated from ``CoordinatorDetailResponse`` in the
    Stage 2 history/detail verb lift. Both kinds populate every field;
    SDK consumers don't branch on kind to read them. The lift adds the
    endpoint to interactive as a feature gain (pre-lift only coord
    exposed it).
    """

    ws_id: str
    name: str
    state: str
    user_id: str
    kind: WorkstreamKind = WorkstreamKind.INTERACTIVE
    persistence_state: ConversationPersistenceState = Field(
        default="healthy",
        description=(
            "Sanitized durable-history status: healthy, pending its first save, "
            "retrying automatically, or blocked by a permanent commit conflict."
        ),
    )
    pending_approval: bool = Field(
        default=False,
        description=(
            "True when at least one approval cycle is live (a gate "
            "thread parked awaiting an operator approve/deny).  Mirrors "
            "the same field on ``DashboardWorkstream`` / cluster live "
            "projections so a freshly-loaded chat tab can render the "
            "inline approval gate from the detail snapshot before SSE "
            "replay arrives."
        ),
    )
    pending_approval_details: list[PendingApprovalDetail] = Field(
        default_factory=list,
        description=(
            "Inline approval payloads, one per live cycle, oldest "
            "first — same shape as ``DashboardWorkstream"
            ".pending_approval_details``.  Empty when no approval is "
            "pending.  Lets a reload paint every action row + judge "
            "verdicts immediately instead of relying on the SSE "
            "approve_request replay timing window.  Replaces 1.6's "
            "``pending_approval_detail`` single-object field "
            "(breaking, 1.7)."
        ),
    )


class WorkstreamHistoryResponse(BaseModel):
    """Response body for ``GET /v1/api/workstreams/{ws_id}/history``.

    Renamed and relocated from ``CoordinatorHistoryResponse`` in the
    Stage 2 history/detail verb lift. Same projected render shape on
    both kinds; the lift adds the endpoint to interactive as a feature
    gain (pre-lift interactive only exposed history through the SSE
    replay on ``/events``).
    """

    ws_id: str
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Requested limit-bounded tail of one authoritative total accepted "
            "conversation-row prefix, projected to the canonical render shape. "
            "Roles include "
            "``user``, ``assistant``, ``tool``, and ``system``; compaction "
            "checkpoints project as ``role=system, source=compaction`` and "
            "cancellation-generated assistant/tool markers appear when present. "
            "The projection also carries flat tool_calls with verdict / "
            "output_assessment; top-level source / attachments / reasoning; and "
            "derived denied / is_error / pending. Bounded by the ``limit`` query "
            "parameter (default 100, max 500)."
        ),
    )
    cursor: int | None = Field(
        default=None,
        description=(
            "SSE resume cursor (a ``Last-Event-ID`` value). Non-null only "
            "when the trailing turn is an executing in-flight tool batch "
            "that the live ring buffer can replay: ``messages`` then omits "
            "that turn and the client opens its initial SSE with this "
            "cursor so the existing delta replay fast-forwards the "
            "in-flight turn (tool calls, results, prompts) instead of the "
            "lossy synthetic snapshot. Null on every other read — the "
            "client connects fresh."
        ),
    )
    handoff_token: str | None = Field(
        default=None,
        description=(
            "Opaque token naming the exact accepted conversation-row prefix used "
            "for this render. Present only while the workstream is loaded. A "
            "client that renders this response passes the token once as the "
            "initial event stream's ``history_token`` query parameter; the server "
            "atomically validates it while registering the listener. Admission of "
            "a later row changes the token; durable acknowledgement does not. "
            "Clients must not inspect, persist, or reuse it for later reconnects."
        ),
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class BackendStatus(BaseModel):
    status: str = Field(examples=["up", "down"])


class DefaultModelStatus(BaseModel):
    alias: str = Field(
        default="", description="The model alias a workstream that names none runs on"
    )
    loaded: bool = Field(
        default=False,
        description="Whether this node loaded it; when false, creates that rely on it fail "
        "and status is degraded",
    )


class WorkstreamCounts(BaseModel):
    total: int = 0
    idle: int = 0
    thinking: int = 0
    running: int = 0
    attention: int = 0
    evaluation: int = 0
    error: int = 0


class SubAgentLoad(BaseModel):
    running: int = Field(description="Sub-agents running on this node")
    max: int = Field(description="Sub-agents this node runs at most")


class McpStatus(BaseModel):
    servers: int = 0
    resources: int = 0
    prompts: int = 0


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok", "degraded"])
    version: str = ""
    node_id: str = ""
    uptime_seconds: float = 0.0
    model: str = ""
    max_ws: int = Field(default=10, description="Maximum concurrent workstreams")
    workstreams: WorkstreamCounts = WorkstreamCounts()
    sub_agents: SubAgentLoad | None = Field(
        default=None, description="The load of sub-agents, which workstreams doesn't count"
    )
    backend: BackendStatus | None = None
    default_model: DefaultModelStatus | None = None
    mcp: McpStatus | None = None


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------

MemoryType = Literal["user", "general", "feedback", "reference"]
MemoryScope = Literal["global", "workstream", "user"]
MEMORY_NAME_INPUT_DESCRIPTION = (
    "Memory identifier. Raw aliases may contain supported Latin letters that fold to "
    "ASCII, ASCII digits, Unicode space separators, Unicode hyphens, and single "
    "underscores. The server normalizes them to a lowercase ASCII snake_case key of "
    "at most 256 characters. Other characters and leading, trailing, or repeated "
    "underscores are rejected."
)


class SaveMemoryRequest(BaseModel):
    name: str = Field(
        description=MEMORY_NAME_INPUT_DESCRIPTION,
        min_length=1,
    )
    content: str = Field(description="Memory content", min_length=1, max_length=65536)
    description: str = Field(
        description="Required authored one-line memory-index hook",
        min_length=1,
        max_length=512,
    )
    type: MemoryType | None = Field(
        default=None,
        description="Memory type; omission preserves it on update and defaults on insert",
    )
    scope: MemoryScope = Field(default="global", description="Memory scope")
    scope_id: str = Field(
        default="",
        description="Scope identifier (ws_id for workstream, user_id for user scope)",
    )

    @field_validator("name", mode="before")
    @classmethod
    def _normalize_name(cls, value: object) -> str:
        from turnstone.core.memory import normalize_memory_name

        return normalize_memory_name(value)

    @field_validator("description", mode="before")
    @classmethod
    def _normalize_description(cls, value: object) -> str:
        from turnstone.core.memory_index import normalize_memory_description

        return normalize_memory_description(value)

    @model_validator(mode="after")
    def _validate_scope_scope_id(self) -> SaveMemoryRequest:
        scope_id = self.scope_id.strip()
        if self.scope == "global" and scope_id:
            raise ValueError("scope_id is not allowed with global scope")
        if self.scope == "workstream" and not scope_id:
            raise ValueError("scope_id is required for workstream scope")
        return self


class MemorySummary(BaseModel):
    memory_id: str
    name: str
    description: str = ""
    type: MemoryType
    scope: MemoryScope
    scope_id: str = ""
    created: str
    updated: str
    last_accessed: str = ""
    access_count: int = 0


class MemoryInfo(MemorySummary):
    content: str


class ListMemoriesResponse(BaseModel):
    memories: list[MemorySummary]
    total: int = 0


MemoryTypeFilter = Literal["", "user", "general", "feedback", "reference"]
MemoryScopeFilter = Literal["", "global", "workstream", "user"]


class SearchMemoriesRequest(BaseModel):
    query: str = Field(description="Search query text", min_length=1)
    type: MemoryTypeFilter = Field(default="", description="Filter by memory type")
    scope: MemoryScopeFilter = Field(default="", description="Filter by scope")
    scope_id: str = Field(default="", description="Filter by scope_id")
    limit: int = Field(default=20, description="Max results (1-50)", ge=1, le=50)

    @model_validator(mode="after")
    def _validate_scope_scope_id(self) -> SearchMemoriesRequest:
        scope_id = self.scope_id.strip()
        if self.scope == "global" and scope_id:
            raise ValueError("scope_id is not allowed with global scope")
        if scope_id and not self.scope:
            raise ValueError("scope is required when scope_id is provided")
        if self.scope == "workstream" and not scope_id:
            raise ValueError("scope_id is required for workstream scope")
        return self


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


class SkillSummary(BaseModel):
    name: str = Field(description="Skill name")
    category: str = Field(default="", description="Skill category")
    description: str = Field(default="", description="Skill description for discovery")
    tags: list[str] = Field(default_factory=list, description="Semantic tags")
    origin: str = Field(default="manual", description="Source: manual, mcp, skills.sh, github")
    author: str = Field(default="", description="Skill author")
    version: str = Field(default="1.0.0", description="Skill version")


class ListSkillSummaryResponse(BaseModel):
    skills: list[SkillSummary]


class PersonaChoice(BaseModel):
    """Display fields for the creation picker — the persona's levers
    (prompt / tool set / toggles) deliberately stay server-side."""

    name: str = Field(
        description="Persona slug, the value to pass as CreateWorkstreamRequest.persona"
    )
    display_name: str = Field(default="", description="Human-readable name")
    description: str = Field(default="", description="What this persona is for")
    applies_to_kinds: list[str] = Field(
        default_factory=list,
        description="Workstream kinds this persona can be attached to",
    )
    is_default: bool = Field(
        default=False, description="Whether an empty persona field resolves to this one"
    )


class ListPersonaChoicesResponse(BaseModel):
    personas: list[PersonaChoice] = Field(default_factory=list)
    total: int = 0


class FilesystemEntry(BaseModel):
    name: str
    path: str = Field(description="Path relative to the selected node filesystem root")
    kind: Literal["directory", "file"]
    modified: float = Field(description="Modification time as Unix seconds")
    size: int | None = Field(default=None, description="File size in bytes")
    preview_kind: str | None = Field(default=None, description="Preview kind, or binary")
    content_type: str | None = None


class ListFilesystemResponse(BaseModel):
    root: str = Field(description="Absolute selected node-shared filesystem root")
    root_id: Literal["workspace", "data", "tmp"]
    path: str = Field(description="Current directory relative to root; empty for root")
    parent: str | None
    entries: list[FilesystemEntry]
    truncated: bool = Field(description="Only the first 1000 directory entries were examined")


class ResolveFilesystemResponse(ListFilesystemResponse):
    selected: str = Field(
        description=(
            "Selected file path relative to root; included in entries even when the "
            "directory listing is truncated"
        )
    )


class UploadFilesystemResponse(BaseModel):
    root_id: Literal["workspace", "data", "tmp"]
    path: str = Field(description="Created file path relative to the selected root")
    name: str = Field(description="Original uploaded filename")
    size: int = Field(ge=0, le=64 * 1024 * 1024, description="Uploaded file size in bytes")


class AvailableModelInfo(BaseModel):
    alias: str
    model: str
    provider: str
    capabilities: dict[str, Any] = Field(
        default_factory=dict,
        description="Operator-set capability flags for this alias (e.g. supports_transcription)",
    )


class ListAvailableModelsResponse(BaseModel):
    models: list[AvailableModelInfo] = Field(default_factory=list)
    default_alias: str = ""
    channel_default_alias: str = ""
    judge_default_alias: str = ""
    stt_default_alias: str = Field(
        default="",
        description="Effective speech-to-text role alias (blank = voice input disabled)",
    )
    tts_default_alias: str = Field(
        default="",
        description="Effective text-to-speech role alias (blank = voice output disabled)",
    )
