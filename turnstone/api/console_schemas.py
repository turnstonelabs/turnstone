"""Pydantic v2 models for turnstone-console API endpoints."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

# TC002 suppressed deliberately: pydantic resolves the stringified annotation
# at class-build time, so SkipJsonSchema must exist at runtime — under
# TYPE_CHECKING the import vanishes and model creation fails.
from pydantic.json_schema import SkipJsonSchema  # noqa: TC002

from turnstone.api.server_schemas import CreateWorkstreamRequest, CreateWorkstreamResponse
from turnstone.core.mcp_utils import ConnectFailureKind  # noqa: TC001
from turnstone.core.model_registry import MAX_MODEL_CONCURRENCY
from turnstone.core.skill_kind import SkillKind
from turnstone.core.skill_parser import MAX_SKILL_DESCRIPTION_LEN

# Pydantic resolves this annotation while constructing the model schema.
from turnstone.core.workstream import ConversationPersistenceState  # noqa: TC001

# ---------------------------------------------------------------------------
# Cluster overview
# ---------------------------------------------------------------------------


class StateCounts(BaseModel):
    running: int = 0
    thinking: int = 0
    attention: int = 0
    evaluation: int = 0
    idle: int = 0
    error: int = 0


class ClusterAggregate(BaseModel):
    total_tokens: int = 0
    total_tool_calls: int = 0


class ClusterOverviewResponse(BaseModel):
    nodes: int = 0
    workstreams: int = 0
    states: StateCounts = StateCounts()
    aggregate: ClusterAggregate = ClusterAggregate()
    version_drift: bool = False
    versions: list[str] = []


# ---------------------------------------------------------------------------
# Node list
# ---------------------------------------------------------------------------


class ClusterNodeInfo(BaseModel):
    node_id: str
    server_url: str = ""
    ws_total: int = 0
    ws_running: int = 0
    ws_thinking: int = 0
    ws_attention: int = 0
    ws_evaluation: int = 0
    ws_idle: int = 0
    ws_error: int = 0
    total_tokens: int = 0
    started: float = 0.0
    reachable: bool = True
    reachable_reason: str = ""
    health: dict[str, Any] = Field(default_factory=dict)
    version: str = ""


class ClusterNodesResponse(BaseModel):
    nodes: list[ClusterNodeInfo]
    total: int = 0


# ---------------------------------------------------------------------------
# Workstream list
# ---------------------------------------------------------------------------


class RunningSubAgentInfo(BaseModel):
    """A sub-agent at work below a live conversation."""

    ws_id: str
    parent_ws_id: str = Field(
        description="What started it: the conversation, or another sub-agent in the same list."
    )
    name: str = Field(default="", description="What to show: the start of its task.")
    state: Literal["running", "attention", "evaluation"] = Field(
        default="running",
        description="`attention` or `evaluation` while it waits for a decision.",
    )


class ClusterWorkstreamInfo(BaseModel):
    id: str
    name: str = ""
    state: str = ""
    node: str = ""
    title: str = ""
    tokens: int = 0
    context_ratio: float = 0.0
    activity: str = ""
    activity_state: str = ""
    tool_calls: int = 0
    persistence_state: ConversationPersistenceState = Field(
        default="healthy",
        description=(
            "Sanitized durable-history status for a live row. Older nodes and "
            "unloaded persisted-only rows default to healthy."
        ),
    )
    running_sub_agents: list[RunningSubAgentInfo] = Field(
        default_factory=list,
        description=(
            "The sub-agents at work below this conversation, at every level, in the order they "
            "began. They are no rows of their own and no count includes them. Absent means none."
        ),
    )


class ClusterWorkstreamsResponse(BaseModel):
    workstreams: list[ClusterWorkstreamInfo]
    total: int = 0
    page: int = 1
    per_page: int = 50
    pages: int = 1


# ---------------------------------------------------------------------------
# Node detail
# ---------------------------------------------------------------------------


class NodeMetadataEntry(BaseModel):
    key: str
    value: Any
    source: str = "user"


class NodeDetailResponse(BaseModel):
    node_id: str
    server_url: str = ""
    health: dict[str, Any] = Field(default_factory=dict)
    workstreams: list[ClusterWorkstreamInfo] = []
    aggregate: dict[str, int] = Field(default_factory=dict)
    reachable: bool = True
    reachable_reason: str = ""
    metadata: list[NodeMetadataEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Cluster snapshot
# ---------------------------------------------------------------------------


class ClusterSnapshotNode(BaseModel):
    node_id: str
    server_url: str = ""
    max_ws: int = 10
    reachable: bool = True
    reachable_reason: str = ""
    version: str = ""
    health: dict[str, Any] = Field(default_factory=dict)
    aggregate: dict[str, int] = Field(default_factory=dict)
    workstreams: list[ClusterWorkstreamInfo] = []


class ClusterSnapshotResponse(BaseModel):
    nodes: list[ClusterSnapshotNode]
    overview: ClusterOverviewResponse
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
# Workstream creation
# ---------------------------------------------------------------------------


class ConsoleCreateWsRequest(BaseModel):
    node_id: str = Field(
        default="",
        description="Required node: a specific ID pins execution; 'auto', 'pool', or empty select initial placement only",
    )
    name: str = Field(default="", description="Workstream name (auto-generated if empty)")
    model: str = Field(default="", description="Model alias from node registry")
    initial_message: str = Field(
        default="", description="Optional first message sent after creation"
    )
    skill: str = Field(default="", description="Skill name")
    persona: str = Field(
        default="",
        description="Persona slug; resolved and snapshotted at creation, empty = kind default",
    )
    project_id: str = Field(
        default="",
        description="Project to attach the workstream to (validated against membership, empty = none)",
    )
    resume_ws: str = Field(
        default="",
        description=("Source workstream ID or alias to fork atomically into the new workstream"),
    )
    resume_ws_exact: bool = Field(default=False, description="Require an exact fork source ID")
    required_node_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="Durable execution requirement; omission inherits the fork source requirement",
    )
    judge_model: str = Field(
        default="",
        description=(
            "Override judge model alias for this workstream; the output guard's LLM "
            "stage runs on it too unless judge.output_guard_model is set. An alias that "
            "can't be used is never replaced by another model: no LLM judges the "
            "workstream's tool calls until it can be"
        ),
    )


class ConsoleCreateWsResponse(BaseModel):
    status: str = "ok"
    correlation_id: str = ""
    target_node: str = ""


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class ConsoleHealthResponse(BaseModel):
    status: str = Field(default="ok", examples=["ok"])
    service: str = "turnstone-console"
    nodes: int = 0
    workstreams: int = 0
    version_drift: bool = False
    versions: list[str] = []


# ---------------------------------------------------------------------------
# Governance: Roles
# ---------------------------------------------------------------------------


class RoleInfo(BaseModel):
    role_id: str
    name: str
    display_name: str
    permissions: str
    builtin: bool
    org_id: str
    created: str
    updated: str
    # Overlay fields (populated by list/get endpoints for builtin roles;
    # ``effective`` always reflects the post-overlay set, ``grants``/
    # ``revokes`` are the user-applied deltas — both empty for custom roles
    # since overrides apply only to builtins).
    effective: list[str] = []
    grants: list[str] = []
    revokes: list[str] = []


class CreateRoleRequest(BaseModel):
    name: str
    display_name: str = ""
    permissions: str = "read"


class UpdateRoleRequest(BaseModel):
    display_name: str | None = None
    permissions: str | None = None


class ListRolesResponse(BaseModel):
    roles: list[RoleInfo]


class RoleOverridesRequest(BaseModel):
    grant: list[str] = []
    revoke: list[str] = []


class RoleEffectiveResponse(BaseModel):
    baseline: list[str]
    grants: list[str]
    revokes: list[str]
    effective: list[str]


class AssignRoleRequest(BaseModel):
    role_id: str


class UserRoleInfo(BaseModel):
    role_id: str
    name: str
    display_name: str
    permissions: str
    builtin: bool
    org_id: str
    created: str
    updated: str
    assigned_by: str
    assignment_created: str


class ListUserRolesResponse(BaseModel):
    roles: list[UserRoleInfo]


# ---------------------------------------------------------------------------
# Governance: Orgs
# ---------------------------------------------------------------------------


class OrgInfo(BaseModel):
    org_id: str
    name: str
    display_name: str
    settings: str
    created: str
    updated: str


class UpdateOrgRequest(BaseModel):
    display_name: str | None = None
    settings: str | None = None


class ListOrgsResponse(BaseModel):
    orgs: list[OrgInfo]


# ---------------------------------------------------------------------------
# Governance: Tool Policies
# ---------------------------------------------------------------------------


class ToolPolicyInfo(BaseModel):
    policy_id: str
    name: str
    tool_pattern: str
    action: str
    priority: int
    org_id: str
    enabled: bool
    created_by: str
    created: str
    updated: str


class CreateToolPolicyRequest(BaseModel):
    name: str
    tool_pattern: str
    action: str  # allow, deny, ask
    priority: int = 0
    org_id: str = ""
    enabled: bool = True


class UpdateToolPolicyRequest(BaseModel):
    name: str | None = None
    tool_pattern: str | None = None
    action: str | None = None
    priority: int | None = None
    enabled: bool | None = None


class ListToolPoliciesResponse(BaseModel):
    policies: list[ToolPolicyInfo]


# ---------------------------------------------------------------------------
# Governance: Skills
# ---------------------------------------------------------------------------


class SkillInfo(BaseModel):
    template_id: str = Field(description="Skill ID")
    name: str
    category: str
    content: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    variables: str = "[]"
    org_id: str
    created_by: str
    origin: str = "manual"
    mcp_server: str = ""
    readonly: bool = False
    source_url: str = ""
    version: str = "1.0.0"
    author: str = ""
    token_estimate: int = 0
    auto_approve: bool = False
    notify_on_complete: str = "[]"
    enabled: bool = True
    priority: int = 0
    allowed_tools: str = "[]"
    license: str = ""
    compatibility: str = ""
    kind: SkillKind = SkillKind.ANY
    risk_level: str = ""
    scan_report: str = "{}"
    scan_version: str = ""
    # SKILL.md spec uplift (migration 056).  JSON-array strings on
    # the wire to match the shape of ``allowed_tools`` /
    # ``notify_on_complete``; admin UI parses client-side.  Consumer
    # PRs (#569 filter, #571 menu hide, #572 substitution) will wire
    # each of these to runtime behaviour.
    paths: str = "[]"
    hidden_from_menu: bool = False
    arguments: str = "[]"
    argument_hint: str = ""
    resource_count: int = 0
    created: str
    updated: str


class CreateSkillRequest(BaseModel):
    name: str
    content: str
    category: str = "general"
    description: str = Field(
        min_length=1,
        max_length=MAX_SKILL_DESCRIPTION_LEN,
        description=(
            "Human-readable description surfaced by the ``skills`` "
            "find/get tool and the admin UI.  Must be non-empty — "
            "catches skills registered without thinking about "
            "discoverability before they reach a model's tool-selection "
            "prompt."
        ),
    )
    tags: str = "[]"
    variables: str = "[]"
    org_id: str = ""
    author: str = ""
    version: str = "1.0.0"
    auto_approve: bool = False
    notify_on_complete: str = "[]"
    enabled: bool = True
    priority: int = 0
    allowed_tools: str = "[]"
    license: str = ""
    compatibility: str = ""
    # SKILL.md spec ``paths:`` — glob patterns gating autoload.
    # Accepts either a JSON-array string or a list; the admin handler
    # canonicalizes via ``_canonicalize_skill_string_list``.  The
    # filter consumer lands in a follow-up PR (#569).
    paths: str | list[str] = "[]"
    # SKILL.md spec ``user-invocable: false`` lands here as
    # ``hidden_from_menu=true`` (#571).  Hides the skill from the
    # user-facing picker (``/v1/api/skills``) while keeping it
    # available to the model.
    hidden_from_menu: bool = False
    # SKILL.md spec ``arguments:`` + ``argument-hint:`` — named
    # positional slots for ``$<name>`` substitution + autocomplete
    # display.  Consumer is ``session._substitute_skill_args`` at skill
    # render time (#572).  ``arguments`` uses the same wire shape as
    # ``paths`` — list, JSON-array string, or CSV.
    arguments: str | list[str] = "[]"
    argument_hint: str = ""
    kind: SkillKind = Field(
        default=SkillKind.ANY,
        description=(
            "Authored audience metadata — passive marker for "
            "sorting/grouping and discoverability narrowing.  "
            "``interactive`` marks the skill as authored for "
            "interactive sessions; ``coordinator`` marks it for "
            "coordinator delegation; ``any`` (default) signals no "
            "preferred audience.  Not a runtime visibility gate after "
            "the SkillKind enforcement flatten (#557) — every session "
            "kind can find, get, and load every skill regardless of "
            "this field; real access control remains "
            "``allowed_tools`` + ``auto_approve``."
        ),
    )


class UpdateSkillRequest(BaseModel):
    name: str | None = None
    content: str | None = None
    category: str | None = None
    description: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SKILL_DESCRIPTION_LEN,
        description=(
            "When present, replaces the skill description.  Must be "
            "non-empty — the admin endpoint rejects a blanking update."
        ),
    )
    tags: str | None = None
    variables: str | None = None
    author: str | None = None
    version: str | None = None
    # These three grant or withhold tool authority, and the handler refuses an explicit JSON null
    # for them, so null stays out of the advertised union.
    auto_approve: bool | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    notify_on_complete: str | None = None
    enabled: bool | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    priority: int | None = None
    allowed_tools: str | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    license: str | None = None
    compatibility: str | None = None
    # SKILL.md spec ``paths:`` (#569 — filter consumer pending),
    # ``user-invocable: false`` mapped to ``hidden_from_menu=true``
    # (#571), and ``arguments:`` / ``argument-hint:`` (#572 —
    # substitution consumer).
    paths: str | list[str] | None = None
    hidden_from_menu: bool | None = None
    arguments: str | list[str] | None = None
    argument_hint: str | None = None
    kind: SkillKind | None = Field(
        default=None,
        description=(
            "When present, updates the skill's classifier.  Same "
            "accepted values as ``CreateSkillRequest.kind``."
        ),
    )


class ListSkillsResponse(BaseModel):
    skills: list[SkillInfo]


# ---------------------------------------------------------------------------
# Governance: Skill Versions
# ---------------------------------------------------------------------------


class SkillVersionInfo(BaseModel):
    id: int
    skill_id: str
    version: int
    snapshot: str
    changed_by: str
    created: str


class ListSkillVersionsResponse(BaseModel):
    versions: list[SkillVersionInfo]


# ---------------------------------------------------------------------------
# Governance: Skill Resources
# ---------------------------------------------------------------------------


class SkillResourceInfo(BaseModel):
    resource_id: str
    skill_id: str
    path: str
    content: str = ""
    content_type: str = "text/plain"
    size: int = 0
    created: str


class ListSkillResourcesResponse(BaseModel):
    resources: list[SkillResourceInfo]


class CreateSkillResourceRequest(BaseModel):
    path: str
    content: str
    content_type: str = "text/plain"


# ---------------------------------------------------------------------------
# Governance: Usage
# ---------------------------------------------------------------------------


class UsageBreakdownItem(BaseModel):
    key: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls_count: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0


class UsageResponse(BaseModel):
    summary: list[UsageBreakdownItem]
    breakdown: list[UsageBreakdownItem]


# ---------------------------------------------------------------------------
# Governance: Audit
# ---------------------------------------------------------------------------


class AuditEventInfo(BaseModel):
    event_id: str
    timestamp: str
    user_id: str
    action: str
    resource_type: str
    resource_id: str
    detail: str
    ip_address: str
    created: str


class ListAuditEventsResponse(BaseModel):
    events: list[AuditEventInfo]


# ---------------------------------------------------------------------------
# Governance: Intent Verdicts
# ---------------------------------------------------------------------------


class VerdictInfo(BaseModel):
    """Intent validation verdict."""

    verdict_id: str
    ws_id: str
    call_id: str
    func_name: str
    func_args: str = ""
    intent_summary: str
    risk_level: str
    confidence: float
    recommendation: str
    reasoning: str
    evidence: str = "[]"
    tier: str
    judge_model: str = ""
    user_decision: str = ""
    resolver_principal_id: str = ""
    execution_principal_id: str = ""
    latency_ms: int = 0
    created: str


class ListVerdictsResponse(BaseModel):
    """Response for verdict listing."""

    verdicts: list[VerdictInfo]
    total: int


class OutputAssessmentInfo(BaseModel):
    """Output guard assessment (one row per ``(call_id, tier)``).

    ``tier`` is one of ``"heuristic"`` (regex stage), ``"llm"`` (the judge's
    own successful verdict), or ``"llm_error"`` (the judge ran but failed —
    audit-only; ``reasoning`` carries the error). ``reasoning`` /
    ``judge_model`` / ``latency_ms`` / ``confidence`` are populated on the
    LLM tiers (migration 057) and carry their defaults on heuristic rows.
    The inline UI chip MERGES the heuristic + ``llm`` rows; this list
    endpoint exposes the raw rows for audit/calibration.
    """

    assessment_id: str
    ws_id: str
    call_id: str
    func_name: str
    flags: str = "[]"
    risk_level: str = "none"
    annotations: str = "[]"
    output_length: int = 0
    redacted: int = 0
    tier: str = "heuristic"
    reasoning: str = ""
    judge_model: str = ""
    latency_ms: int = 0
    confidence: float = 0.0
    created: str


class ListOutputAssessmentsResponse(BaseModel):
    """Response for output assessment listing."""

    assessments: list[OutputAssessmentInfo]
    total: int


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------


class ChannelUserInfo(BaseModel):
    channel_type: str
    channel_user_id: str
    user_id: str
    created: str


class ListChannelUsersResponse(BaseModel):
    channels: list[ChannelUserInfo]


class CreateChannelUserRequest(BaseModel):
    channel_type: str = Field(..., description="Channel type (e.g. discord, slack)")
    channel_user_id: str = Field(..., description="External channel user identifier")


# ---------------------------------------------------------------------------
# Admin: Memories
# ---------------------------------------------------------------------------


class AdminMemorySummary(BaseModel):
    memory_id: str
    name: str
    description: str = ""
    type: str
    scope: str
    scope_id: str = ""
    scope_label: str = ""
    created: str
    updated: str
    last_accessed: str = ""
    access_count: int = 0


class AdminMemoryInfo(AdminMemorySummary):
    content: str


class ListAdminMemoriesResponse(BaseModel):
    memories: list[AdminMemorySummary]
    total: int = 0


class UpdateMemoryDescriptionRequest(BaseModel):
    description: str = Field(min_length=1, max_length=512)

    @field_validator("description", mode="before")
    @classmethod
    def _normalize_description(cls, value: object) -> str:
        from turnstone.core.memory_index import normalize_memory_description

        return normalize_memory_description(value)


class MemoryIndexHealthResponse(BaseModel):
    budget_chars: int
    over_budget: bool
    max_char_count: int
    max_entry_count: int
    over_by_chars: int
    invalid_description_count: int
    envelope_count: int


# ---------------------------------------------------------------------------
# Admin: System Settings
# ---------------------------------------------------------------------------


class SettingInfo(BaseModel):
    key: str
    value: Any = None
    source: str = "default"  # "storage" | "default"
    type: str = "str"
    description: str = ""
    section: str = ""
    is_secret: bool = False
    node_id: str = ""
    changed_by: str = ""
    updated: str = ""
    restart_required: bool = False


class ListSettingsResponse(BaseModel):
    settings: list[SettingInfo]


class SettingSchemaInfo(BaseModel):
    key: str
    type: str
    default: Any = None
    description: str = ""
    section: str = ""
    is_secret: bool = False
    min_value: float | None = None
    max_value: float | None = None
    choices: list[str] | None = None
    restart_required: bool = False


class ListSettingSchemaResponse(BaseModel):
    settings_schema: list[SettingSchemaInfo] = Field(alias="schema")


class UpdateSettingRequest(BaseModel):
    value: Any
    node_id: str = ""


# ---------------------------------------------------------------------------
# Admin: MCP Servers
# ---------------------------------------------------------------------------


class McpServerInfo(BaseModel):
    server_id: str
    name: str
    transport: str
    command: str = ""
    args: str = "[]"
    url: str = ""
    headers: str = "{}"
    env: str = "{}"
    auto_approve: bool = False
    enabled: bool = True
    # True accepts any certificate the server presents (streamable-http only).
    tls_skip_verify: bool = False
    created_by: str = ""
    registry_name: str | None = None
    registry_version: str = ""
    registry_meta: str = "{}"
    auth_type: str = "static"
    oauth_client_id: str | None = None
    oauth_scopes: str | None = None
    oauth_audience: str | None = None
    oauth_registration_mode: str | None = None
    oauth_authorization_server_url: str | None = None
    oauth_as_issuer_cached: str | None = None
    # Fernet ciphertext; never decrypted on the read path.  Responses
    # carry the masked ``"***"`` sentinel via ``_mask_mcp_secrets``.
    oauth_client_secret_ct: str | None = None
    created: str
    updated: str


class McpSkippedTool(BaseModel):
    """A tool a server lists that its catalog leaves out.

    ``reason`` names the field of the input schema that is not valid JSON Schema and what is wrong
    with it, or says why a question about a call couldn't show the tool's name.
    """

    name: str
    reason: str


class McpServerStatus(BaseModel):
    connected: bool = False
    tools: int = 0
    # Left out of a read-scoped status read, as the error text is.
    skipped_tools: list[McpSkippedTool] = Field(default_factory=list)
    resources: int = 0
    prompts: int = 0
    error: str = ""
    has_error: bool = False
    transport: str = ""
    command: str = ""
    url: str = ""


class McpServerDetail(McpServerInfo):
    status: dict[str, McpServerStatus] = Field(default_factory=dict)
    source: str = ""  # "config" for config-file servers, empty for DB-managed


class CreateMcpServerRequest(BaseModel):
    name: str
    transport: str  # "stdio" | "streamable-http"
    command: str = ""
    args: list[str] = []
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    auto_approve: bool = False
    enabled: bool = True
    # Streamable HTTP with auth 'none' or 'static' only: accept any certificate the server
    # presents, checking neither its issuer nor its host name.
    tls_skip_verify: bool = False
    # OAuth-MCP: one of 'none' | 'static' | 'oauth_user'.
    # ``oauth_client_secret`` is plaintext input; never persisted,
    # redacted in audit log.
    auth_type: str = "static"
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = None
    oauth_scopes: str | None = None
    oauth_audience: str | None = None
    oauth_registration_mode: str | None = None
    oauth_authorization_server_url: str | None = None


class UpdateMcpServerRequest(BaseModel):
    name: str | None = None
    transport: str | None = None
    command: str | None = None
    args: list[str] | None = None
    url: str | None = None
    headers: dict[str, str] | None = None
    env: dict[str, str] | None = None
    # These three grant or withhold authority, and the handler refuses an explicit JSON null for
    # them, so null stays out of the advertised union.
    auto_approve: bool | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    enabled: bool | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    tls_skip_verify: bool | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Omit to leave the stored value unchanged; JSON null is refused (400).",
    )
    auth_type: str | None = None
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = None
    oauth_scopes: str | None = None
    oauth_audience: str | None = None
    oauth_registration_mode: str | None = None
    oauth_authorization_server_url: str | None = None


class ListMcpServersResponse(BaseModel):
    servers: list[McpServerDetail]


class ImportMcpConfigRequest(BaseModel):
    config: dict[str, Any] = Field(..., description="JSON config object with mcpServers key")


class ImportMcpConfigResponse(BaseModel):
    imported: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []


class McpReloadResponse(BaseModel):
    status: str = "ok"
    results: dict[str, Any] = Field(default_factory=dict)


class McpConnectionTestRequest(BaseModel):
    # Unsaved values. Only Streamable HTTP servers with auth "none" or "static" can be tested.
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    auth_type: str = "static"
    transport: str = "streamable-http"
    # Labels the server in error messages; the URL's host stands in when empty.
    name: str = ""
    # Accept any certificate the server presents, as a saved server with this setting does.
    tls_skip_verify: bool = False


class McpConnectionTestResponse(BaseModel):
    ok: bool = False
    # The names of the tools a save would publish, and how many resources and prompts the server
    # lists.
    tools: list[str] = Field(default_factory=list)
    # The tools a save would leave out.
    skipped_tools: list[McpSkippedTool] = Field(default_factory=list)
    resources: int = 0
    prompts: int = 0
    error: str | None = None
    kind: ConnectFailureKind | None = None
    # The HTTP status the server answered with, for kind "http".
    status: int | None = None


# ---------------------------------------------------------------------------
# Admin: MCP Registry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Admin: Skill Discovery
# ---------------------------------------------------------------------------


class SkillDiscoverListing(BaseModel):
    id: str
    name: str
    description: str = ""
    author: str = ""
    source: str = ""
    source_url: str = ""
    install_count: int = 0
    tags: list[str] = Field(default_factory=list)
    installed: bool = False
    risk_level: str = ""
    template_id: str = ""


class SkillDiscoverResponse(BaseModel):
    skills: list[SkillDiscoverListing]


class ParseSkillRequest(BaseModel):
    raw: str = Field(
        min_length=1,
        max_length=32_768,
        description=(
            "Raw SKILL.md text — YAML frontmatter delimited by ``---`` "
            "followed by the markdown body.  Capped at 32 KiB to match "
            "``admin_create_skill``'s ``content`` ceiling and to bound "
            "the synchronous YAML parser's worst-case CPU cost.  The "
            "handler reuses the Python parser at "
            "``turnstone.core.skill_parser`` so admin UIs and external "
            "import paths agree on field extraction."
        ),
    )


class ParseSkillResponse(BaseModel):
    name: str
    description: str
    content: str
    tags: list[str] = Field(default_factory=list)
    author: str = ""
    version: str = "1.0.0"
    allowed_tools: list[str] = Field(default_factory=list)
    license: str = ""
    compatibility: str = ""
    paths: list[str] = Field(default_factory=list)
    # SKILL.md spec extras (#570).  ``when_to_use`` is already
    # concatenated into ``description``; surfaced separately so the
    # admin parse-preview UI can show what the source SKILL.md
    # provided in each field.
    when_to_use: str = ""
    # Invocation-control axes (#571).  The install handler derives ``hidden_from_menu`` from
    # ``user_invocable`` at the storage boundary, and the admin UI reads ``user_invocable`` to
    # pre-fill its create modal; ``disable_model_invocation`` is only echoed.
    disable_model_invocation: bool = False
    user_invocable: bool = True
    # SKILL.md spec ``arguments:`` + ``argument-hint:`` (#572).
    # Named positional slots + autocomplete display string; surfaced
    # so the admin parse-preview UI can echo what came from the source
    # SKILL.md.
    arguments: list[str] = Field(default_factory=list)
    argument_hint: str = ""


class SkillInstallRequest(BaseModel):
    source: str  # "skills.sh" or "github"
    skill_id: str = ""  # for skills.sh
    url: str = ""  # for github


class SkillInstallSkipped(BaseModel):
    name: str
    reason: str


class SkillInstallResponse(BaseModel):
    installed: list[SkillInfo]
    skipped: list[SkillInstallSkipped] = []
    total: int = 0


# ---------------------------------------------------------------------------
# Admin: MCP Registry
# ---------------------------------------------------------------------------


class RegistryRemoteInfo(BaseModel):
    type: str = "streamable-http"
    url: str = ""
    headers: list[dict[str, Any]] = Field(default_factory=list)
    variables: dict[str, dict[str, Any]] = Field(default_factory=dict)


class RegistryPackageInfo(BaseModel):
    registry_type: str = ""
    identifier: str = ""
    version: str = ""
    transport_type: str = "stdio"
    environment_variables: list[dict[str, Any]] = Field(default_factory=list)


class RegistryServerInfo(BaseModel):
    name: str
    description: str = ""
    title: str = ""
    version: str = ""
    website_url: str = ""
    repository: dict[str, str] = Field(default_factory=dict)
    icons: list[dict[str, str]] = Field(default_factory=list)
    remotes: list[RegistryRemoteInfo] = Field(default_factory=list)
    packages: list[RegistryPackageInfo] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    installed: bool = False
    installed_server_id: str = ""
    installed_version: str = ""
    update_available: bool = False


class RegistrySearchResponse(BaseModel):
    servers: list[RegistryServerInfo]
    total: int = 0
    next_cursor: str | None = None


class RegistryInstallRequest(BaseModel):
    registry_name: str
    source: str  # "remote" | "package"
    index: int = 0
    name: str = ""
    variables: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Admin: Model Definitions
# ---------------------------------------------------------------------------

type ModelMaxConcurrency = Annotated[
    int,
    Field(
        strict=True,
        ge=0,
        le=MAX_MODEL_CONCURRENCY,
        description=(
            "Maximum concurrent model generations for this alias in one process; zero means unlimited."
        ),
    ),
]


class ModelDefinitionInfo(BaseModel):
    definition_id: str
    alias: str
    model: str
    provider: str = "openai"
    base_url: str = ""
    api_key: str = ""
    context_window: int = 32768
    max_concurrency: ModelMaxConcurrency = 0
    capabilities: str = "{}"
    enabled: bool = True
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    surface_persisted_reasoning: bool = True
    replay_reasoning_to_model: bool = False
    # "static" (send api_key), "entra_obo" / "rfc8693_obo" (delegated-user
    # token), or "entra_app" (shared app token) for obo_audience at call
    # time; obo_scopes is the rfc8693 exchange-leg scope request.
    auth_mode: str = "static"
    obo_audience: str = ""
    obo_scopes: str = ""
    source: str = ""
    created_by: str = ""
    created: str = ""
    updated: str = ""


class ModelDefinitionWriteResponse(ModelDefinitionInfo):
    """Create/update response: the stored row plus an optional caveat.

    ``registry_warning`` is present when the DB write succeeded but THIS console's live coordinator
    registry refused to adopt it (keyless host with dynamic-auth rows): the row is saved, yet
    running sessions keep the previous config until the deployment fault is remedied. It is also
    present while the console's last load skipped stored definitions, and then names each one with
    the reason, unless a refused swap's text takes precedence. Clients should surface it as a
    warning beside the success, never as a failure. Absent on a clean save (SkipJsonSchema: the
    server omits the key rather than sending null).
    """

    registry_warning: str | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Set when the save landed but this console's live registry refused "
            "the swap (e.g. dynamic auth configured without the startup "
            "encryption key), or while its last load skipped stored definitions; "
            "carries the operator-facing remediation text, naming each skipped "
            "definition with the reason unless a refused swap's text takes "
            "precedence."
        ),
    )


class CreateModelDefinitionRequest(BaseModel):
    alias: str
    model: str
    provider: str = "openai"
    base_url: str = Field(
        default="",
        description=(
            "A ${NAME} placeholder is refused (400): definitions saved here do not "
            "expand environment variables."
        ),
    )
    api_key: str = Field(
        default="",
        description=(
            "A literal key or a secret:// reference. A ${NAME} placeholder outside a "
            "reference is refused (400)."
        ),
    )
    context_window: int = 32768
    max_concurrency: ModelMaxConcurrency = 0
    capabilities: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    surface_persisted_reasoning: bool = True
    replay_reasoning_to_model: bool = False
    auth_mode: str = "static"
    obo_audience: str = ""
    obo_scopes: str = ""


class UpdateModelDefinitionRequest(BaseModel):
    alias: str | None = None
    model: str | None = None
    provider: str | None = None
    # Presence-keyed like max_concurrency below: the handler refuses an explicit
    # JSON null for these two, so null stays out of the advertised union.
    base_url: str | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description=(
            "Omit to leave the stored value unchanged. A ${NAME} placeholder or JSON "
            "null is refused (400)."
        ),
    )
    api_key: str | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description=(
            "Omit, or send '' or '***', to keep the stored key. A ${NAME} placeholder "
            "outside a secret:// reference, or JSON null, is refused (400)."
        ),
    )
    context_window: int | None = None
    # The runtime update handler is presence-keyed.  Keep null out of the
    # advertised union because explicit JSON null is refused; clients clear a
    # limit by sending the canonical unlimited value, zero.
    max_concurrency: ModelMaxConcurrency | SkipJsonSchema[None] = Field(
        default_factory=lambda: None
    )
    # SkipJsonSchema drops the null member from the ADVERTISED union while the
    # Python type still tolerates None: the presence-keyed update handler
    # refuses an explicit JSON null, so advertising null would let generated
    # clients legally produce a request the server rejects.
    capabilities: dict[str, Any] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Full replacement capabilities object. Omit to leave the stored "
            "value unchanged; JSON null is refused (400)."
        ),
    )
    enabled: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    surface_persisted_reasoning: bool | None = None
    replay_reasoning_to_model: bool | None = None
    auth_mode: str | None = None
    obo_audience: str | None = None
    obo_scopes: str | None = None


class ListModelDefinitionsResponse(BaseModel):
    models: list[ModelDefinitionInfo]
    # No default: the server always sends it, and a default would make the key
    # optional in the generated OpenAPI, forcing every consumer to write a
    # ``?? ""`` branch the server never produces.
    default_alias: str = Field(
        description="Effective default alias after the config/enabled-list fallbacks",
    )
    auto_sync_seconds: float | None = Field(
        description=(
            "While a secret store is configured, how often nodes and the console reload "
            "model definitions on their own; null when only Sync to Nodes does"
        ),
    )


class ModelAuthConstraintsResponse(BaseModel):
    """Affordance data for the model shelf's Backend-auth section.

    Suggestions and labels only — never a gate. The write validator is the
    authority; a client that fails to fetch this must degrade to free-text
    input with server-side validation, not to a refusal.
    """

    # No defaults: both keys are always present, so absence is a protocol
    # error rather than an empty answer.
    auth_audience_allowlist: list[str] = Field(
        description=(
            "Exact gateway audiences a definition may use with entra_obo / "
            "entra_app, rendered as input suggestions. Empty means none are "
            "registered yet; writes are refused until an operator populates "
            "model.auth_audience_allowlist."
        ),
    )
    auth_grant_profile: str = Field(
        description=(
            "Deployment [oidc] obo_grant_profile, or empty when single sign-on "
            "is not configured. Each dynamic auth_mode pairs with exactly one "
            "profile (see auth_mode_profiles); the write validator refuses a "
            "new pairing that contradicts it. A transient discovery outage "
            "reports the configured profile, not empty."
        ),
    )
    dynamic_auth_modes: list[str] = Field(
        description=(
            "auth_mode values that mint per-call backend credentials, derived "
            "server-side from the registry's mode classification so the "
            "shelf's affordances (audience enable/require, section "
            "visibility) track it by data. Clients keep a hand-listed "
            "fallback only for a missing or failed constraints fetch."
        ),
    )
    scopes_auth_modes: list[str] = Field(
        description=(
            "auth_mode values whose mint reads obo_scopes (the token-exchange "
            "scope request), same server-derived contract as "
            "dynamic_auth_modes; drives the scopes input's visibility."
        ),
    )
    app_identity_auth_modes: list[str] = Field(
        description=(
            "auth_mode values that mint a shared app/deployment identity "
            "rather than a per-user one, same server-derived contract as "
            "dynamic_auth_modes; drives the model list's auth badge wording."
        ),
    )
    auth_mode_profiles: dict[str, str] = Field(
        description=(
            "Required [oidc] obo_grant_profile per dynamic auth_mode. "
            "Affordance for greying options that cannot validate under this "
            "deployment's profile; the write validator remains the authority."
        ),
    )


class PersonaInfo(BaseModel):
    """Full persona row — the authoring shape (contrast PersonaChoice, the
    picker's display-only projection on the server surface)."""

    persona_id: str
    name: str
    display_name: str = ""
    description: str = ""
    base_prompt: str | None = Field(
        default=None, description="BASE-module override; null = the kind's stock base"
    )
    tool_allowlist: list[str] | None = Field(
        default=None,
        description=(
            "Tool visibility set: null = unrestricted, [] = no tools, [names] = "
            "the tools listed (include 'tool_search' to keep the set soft/expandable). "
            "'bash' brings 'bash_output' and 'kill_shell': they are not chosen "
            "separately, and a list that names them is returned without them"
        ),
    )
    mcp_enabled: bool = True
    memory_enabled: bool = True
    applies_to_kinds: list[str] = Field(default_factory=lambda: ["interactive"])
    is_default: bool = False
    enabled: bool = Field(default=True, description="false = archived")
    org_id: str = ""
    created_by: str = ""
    created: str = ""
    updated: str = ""


class CreatePersonaRequest(BaseModel):
    name: str = Field(description="Immutable slug (lowercase: a-z, 0-9, '-', '_')")
    display_name: str = ""
    description: str = ""
    base_prompt: str | None = Field(
        default=None,
        description=(
            "Inline BASE override — required. Every persona must name a prompt "
            "source; built-in file-backed personas are seeded by migration, not "
            "created here, so an operator-created persona must supply base_prompt."
        ),
    )
    tool_allowlist: list[str] | None = None
    mcp_enabled: bool = True
    memory_enabled: bool = True
    applies_to_kinds: list[str] = Field(default_factory=lambda: ["interactive"])
    is_default: bool = False
    enabled: bool = True
    org_id: str = Field(default="", description="Owning org (informational; capped at 64)")


class UpdatePersonaRequest(BaseModel):
    """PATCH body — absent fields are left unchanged.

    Explicit ``null`` resets ``tool_allowlist`` to unrestricted, and — on a
    BUILT-IN persona only — clears ``base_prompt`` (the operator override),
    reverting to that persona's file-backed prompt.  An OPERATOR persona has no
    fallback source, so ``base_prompt: null`` on one is rejected: every persona
    must name a prompt source.  ``null`` on the boolean flags or
    ``applies_to_kinds`` is ignored (treated as absent), so a client serializing
    unset optionals as null cannot archive a persona or flip levers by accident.

    Archive = ``{"enabled": false}``; default flip = ``{"is_default": true}``
    on the successor (storage demotes the incumbent atomically).  ``name``
    is immutable; existing workstreams are never affected by edits.
    """

    display_name: str | None = None
    description: str | None = None
    base_prompt: str | None = None
    tool_allowlist: list[str] | None = None
    mcp_enabled: bool | None = None
    memory_enabled: bool | None = None
    applies_to_kinds: list[str] | None = None
    is_default: bool | None = None
    enabled: bool | None = None


class ListPersonasResponse(BaseModel):
    personas: list[PersonaInfo]
    tool_inventory: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Per-kind builtin tool names (plus the synthetic 'tool_search') "
            "for the visibility checklist — derived server-side so clients "
            "never hand-mirror the inventory. A tool that only comes with "
            "another is not listed ('bash_output' and 'kill_shell' come with 'bash')"
        ),
    )


class ModelReloadResponse(BaseModel):
    status: str = "ok"
    results: dict[str, Any] = Field(default_factory=dict)
    # Same refused-swap caveat as ModelDefinitionWriteResponse; this route's
    # purpose is DB→live sync, so a refused swap must not read as success.
    registry_warning: str | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Set when the node fan-out ran but THIS console's live registry "
            "refused the swap (e.g. dynamic auth configured without the "
            "startup encryption key), or while its last load skipped stored "
            "definitions; carries the operator-facing remediation text, naming "
            "each skipped definition with the reason unless a refused swap's "
            "text takes precedence."
        ),
    )


class DeleteModelDefinitionResponse(BaseModel):
    """Delete response: the removed row id plus an optional caveat.

    ``registry_warning`` mirrors ModelDefinitionWriteResponse: the DB row is gone, but a keyless
    console's live registry refused the swap and keeps SERVING the deleted alias to running and new
    coordinator sessions until the deployment fault is remedied. It also names the stored
    definitions the console's last load skipped, unless a refused swap's text takes precedence.
    """

    status: str = "ok"
    definition_id: str
    registry_warning: str | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Set when the delete landed but this console's live registry "
            "refused the swap and keeps serving the deleted alias, or while its "
            "last load skipped stored definitions; carries the operator-facing "
            "remediation text."
        ),
    )


class DetectModelRequest(BaseModel):
    provider: str = "openai"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    definition_id: str = ""
    # When the model being edited is a reranker, the UI sets this so detect also
    # runs calibrate-on-detect against the /rerank endpoint and returns the
    # calibration fields under ``capabilities``.
    supports_rerank: bool = False
    # Anthropic-protocol providers only: the workspace an organization-level key
    # acts in, sent as the ``anthropic-workspace-id`` header on the probe. Falls
    # back to the definition's stored scope when ``definition_id`` is given.
    anthropic_workspace_id: str = ""


class DetectModelResponse(BaseModel):
    reachable: bool = False
    model_found: bool | None = None
    available_models: list[str] = Field(default_factory=list)
    context_window: int | None = None
    server_type: str | None = None
    error: str | None = None
    # Present only for calibrate-on-detect of a reranker: the merged calibration
    # fields (rerank_threshold/rerank_scale/rerank_separated) the client
    # autopopulates, and a non-fatal note when calibration could not run.
    capabilities: dict[str, Any] = Field(default_factory=dict)
    rerank_calibration_note: str | None = None


class CalibrateModelResponse(BaseModel):
    separated: bool = False
    suggested_threshold: float | None = None
    raw_scale: str = ""
    relevant: list[float] = Field(default_factory=list)
    irrelevant: list[float] = Field(default_factory=list)
    applied: bool = False
    error: str = ""
    # Same refused-swap caveat as ModelDefinitionWriteResponse, for the
    # calibrate persist (a capabilities write like the twins').
    registry_warning: str | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Set when the calibration was stored but this console's live "
            "registry refused the swap, or while its last load skipped stored "
            "definitions; carries the operator-facing remediation text."
        ),
    )


class ModelCapabilitiesResponse(BaseModel):
    model: str
    provider: str
    known: bool = False
    capabilities: dict[str, Any] = Field(default_factory=dict)
    defaults: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Set when `known` is false on a commercial provider (not the "
            "local-server lanes): the provider's default row, which requests "
            "for the model run with."
        ),
    )


class KnownModelsResponse(BaseModel):
    provider: str
    models: list[str] = Field(default_factory=list)


class AvailableModelInfo(BaseModel):
    alias: str
    model: str
    provider: str


class ListAvailableModelsResponse(BaseModel):
    models: list[AvailableModelInfo] = Field(default_factory=list)
    default_alias: str = ""
    channel_default_alias: str = ""
    coordinator_default_alias: str = ""
    judge_default_alias: str = ""


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


class RouteResponse(BaseModel):
    """Route lookup result — which node owns a workstream."""

    node_url: str
    node_id: str


class RouteLiveResponse(BaseModel):
    """Non-mutating live-session probe for one routed workstream."""

    ws_id: str
    live: bool


class RouteCreateRequest(CreateWorkstreamRequest):
    """JSON workstream creation through the routing proxy."""

    target_node: str = Field(
        default="",
        description=(
            "Optional required execution node. Applies even with a supplied destination ID "
            "or fork source. Must match required_node_id when both are supplied."
        ),
    )


class RouteCreateResponse(CreateWorkstreamResponse):
    """Workstream creation via the routing proxy."""

    node_url: str
    node_id: str
    routing_strategy: Literal["rendezvous", "target_node", "resume"] = Field(
        description=(
            "Placement reason: rendezvous for a destination id, target_node for "
            "an explicit execution requirement, or resume when an atomic fork inherits "
            "its source requirement or placement"
        ),
    )


# ---------------------------------------------------------------------------
# Node metadata
# ---------------------------------------------------------------------------


class NodeMetadataResponse(BaseModel):
    node_id: str
    metadata: list[NodeMetadataEntry] = Field(default_factory=list)


class SetNodeMetadataValueRequest(BaseModel):
    """Request body for PUT /admin/nodes/{node_id}/metadata/{key}."""

    value: Any


class SetNodeMetadataRequest(BaseModel):
    """Single entry in a bulk metadata set."""

    key: str
    value: Any


class BulkSetNodeMetadataRequest(BaseModel):
    entries: list[SetNodeMetadataRequest] = Field(default_factory=list)


class CoordinatorOpenResponse(BaseModel):
    """Response body for POST /v1/api/workstreams/{ws_id}/open."""

    ws_id: str
    name: str
    already_loaded: bool | None = Field(
        default=None,
        description="True when the coordinator was already in memory; absent after a fresh rehydrate.",
    )


class CoordinatorCreateRequest(BaseModel):
    """Body for POST /v1/api/workstreams/new."""

    name: str = Field(default="", description="Optional display name; auto-generated when empty.")
    skill: str | None = Field(
        default=None,
        description="Optional skill name to apply to the coordinator session.",
    )
    persona: str = Field(
        default="",
        description="Persona slug; resolved and snapshotted at creation, empty = kind default",
    )
    initial_message: str = Field(
        default="",
        description="Optional first user message dispatched to the new coordinator session.",
    )


class CoordinatorCreateResponse(BaseModel):
    """Response body for POST /v1/api/workstreams/new (200)."""

    ws_id: str
    name: str
    # Always-include parity fields from the Stage 2 ``create`` verb
    # lift. Coord doesn't populate ``resumed`` or ``message_count``
    # today (no resume-on-create surface yet), so they default to
    # ``False`` / ``0``. ``attachment_ids`` carries the saved-but-
    # pending attachment ids when the request was multipart.
    resumed: bool = False
    message_count: int = 0
    attachment_ids: list[str] = Field(default_factory=list)


class CoordinatorSendRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/send."""

    message: str = Field(description="User message to queue onto the coordinator's worker.")
    client_send_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Opaque browser correlation token echoed in the accepted `user_turn` "
            "event and history row. It is not an idempotency key."
        ),
    )
    attachment_ids: list[str] | None = Field(
        default=None,
        description=(
            "Explicit list of attachment ids to inject into this turn. "
            "When omitted, any pending attachments for the caller on "
            "this coordinator are auto-consumed. An empty list disables "
            "auto-consumption for this send."
        ),
    )


class CoordinatorSendResponse(BaseModel):
    """Response shape for POST /v1/api/workstreams/{ws_id}/send (coord)."""

    status: str = Field(
        description="'ok' (fresh worker spawned), 'queued' (live worker reuse), or 'queue_full'.",
        examples=["ok", "queued", "queue_full"],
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
            "The request still proceeds with whatever was reserved."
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


class CoordinatorApproveRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/approve."""

    approved: bool = Field(description="True approves the pending tool call(s); False denies.")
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
            "For a same-principal approval, adds the pending tool name(s) to that "
            "execution principal's auto-approve set. Authorized peers cannot set it."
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


class CoordinatorCommandRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/command."""

    command: str = Field(
        description=(
            "Slash command with its argument, for example ``/model fast``. "
            "Coordinators run ``/model`` only."
        )
    )


class CoordinatorChildInfo(BaseModel):
    """Per-row shape in the coordinator children listing."""

    ws_id: str
    node_id: str | None = None
    name: str | None = None
    state: str | None = None
    created: str | None = None
    updated: str | None = None
    kind: str | None = None
    parent_ws_id: str | None = None
    skill_id: str | None = None
    skill_version: int | None = None


class CoordinatorChildrenResponse(BaseModel):
    """Response body for GET /v1/api/workstreams/{ws_id}/children."""

    items: list[CoordinatorChildInfo] = Field(default_factory=list)
    truncated: bool = Field(
        default=False,
        description="True when the storage page filled the cap; more rows may exist.",
    )


class CoordinatorTaskInfo(BaseModel):
    """Per-task row in the coordinator's task envelope."""

    id: str
    title: str
    status: str = Field(
        description=(
            "One of: pending / in_progress / done / blocked / needs_user.  "
            "``blocked`` is waiting on a dependency the coordinator may clear "
            "itself; ``needs_user`` is waiting on a decision only the "
            "operator can make."
        )
    )
    child_ws_id: str = Field(default="")
    note: str = Field(
        default="",
        description=(
            "Optional one-sentence note, typically what the coordinator needs "
            "from the operator on a ``needs_user`` task.  Absent from the "
            "stored record when unset (there is no backfill for rows written "
            "before the field existed), so it defaults to the empty string here."
        ),
    )
    created: str
    updated: str


class CoordinatorTasksResponse(BaseModel):
    """Response body for GET /v1/api/workstreams/{ws_id}/tasks.

    Mirrors the envelope the ``tasks(action='list')`` model tool returns.
    """

    version: int = Field(default=1)
    tasks: list[CoordinatorTaskInfo] = Field(default_factory=list)


class CoordinatorTrustRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/trust."""

    send: bool = Field(
        description=(
            "When true, ``send_to_workstream`` calls that target a ws_id "
            "in the coordinator's own subtree skip the approval prompt.  "
            "Foreign ws_ids continue to require approval — trust only "
            "relaxes the guard for work the orchestrator itself spawned."
        ),
    )


class CoordinatorTrustResponse(BaseModel):
    """Response body for POST /v1/api/workstreams/{ws_id}/trust."""

    status: str = Field(default="ok")
    trust_send: bool = Field(description="Post-toggle value of the flag.")


class CoordinatorRestrictRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/restrict: ``revoke`` or ``restore``, not both."""

    revoke: list[str] | None = Field(
        default=None,
        description=(
            "Tool names to add to the coordinator's revoked set.  The "
            "coordinator cannot invoke them on subsequent turns, and the set "
            "is saved with the workstream, so a rebuild (a console restart, a "
            "close and reopen) keeps withholding them."
        ),
    )
    restore: list[str] | None = Field(
        default=None,
        description=(
            "Tool names to lift from the revoked set.  The lift is saved before it takes effect."
        ),
    )


class CoordinatorRestrictResponse(BaseModel):
    """Response body for POST /v1/api/workstreams/{ws_id}/restrict."""

    status: str = Field(default="ok")
    revoked_tools: list[str] = Field(description="Full post-change set of revoked tool names.")
    unknown_tools: list[str] = Field(
        description=(
            "Requested names no tool of the session matches (a typo, or a tool of "
            "an MCP server not connected yet).  They are applied all the same."
        ),
    )


class CoordinatorCloseAllChildrenRequest(BaseModel):
    """Body for POST /v1/api/workstreams/{ws_id}/close_all_children."""

    reason: str = Field(
        default="",
        max_length=512,
        description=(
            "Optional human-readable reason — propagated to every closed "
            "child's audit + workstream_config for postmortem.  Capped at "
            "512 chars; the handler returns 400 on overflow."
        ),
    )


class CoordinatorCloseAllChildrenResponse(BaseModel):
    """Response body for POST /v1/api/workstreams/{ws_id}/close_all_children."""

    status: str = Field(default="ok")
    closed: list[str] = Field(
        default_factory=list,
        description="Child ws_ids that accepted the close dispatch.",
    )
    failed: list[str] = Field(
        default_factory=list,
        description=(
            "Child ws_ids whose close dispatch returned an error other "
            "than an already-gone 404 — the cascade continues on per-"
            "child failure so a single unreachable node doesn't abort "
            "the whole batch."
        ),
    )
    skipped: list[str] = Field(
        default_factory=list,
        description=(
            "Child ws_ids that returned 404 on close (already gone).  "
            "Reported separately from ``failed`` so operators can "
            "distinguish already-done from dispatch-broken."
        ),
    )


class ClusterWsDetailResponse(BaseModel):
    """Response body for GET /v1/api/cluster/ws/{ws_id}/detail.

    Aggregates the persisted workstream row with a best-effort live block
    fetched from the owning node (or the in-process coordinator manager
    for ``kind="coordinator"`` rows).  ``live`` is ``null`` when the
    owning node is unreachable, returns 5xx, or doesn't have the row in
    its in-memory dashboard cache — callers degrade gracefully without
    treating it as an error.
    """

    persisted: dict[str, Any] = Field(
        description="Full storage row for the workstream (state, kind, parent_ws_id, etc.)."
    )
    live: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Live in-flight counters and sanitized durable-history status "
            "(state, tokens, activity, pending_approval, persistence_state) when "
            "the owning node returns them; null on degrade."
        ),
    )
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Tail of the workstream's reconstructed message history.",
    )
