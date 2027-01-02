"""Console endpoint catalog for OpenAPI spec generation."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic import BaseModel

from turnstone.api.console_schemas import (
    AdminMemoryInfo,
    AdminMemorySummary,
    AssignRoleRequest,
    AuditEventInfo,
    AvailableModelInfo,
    BulkSetNodeMetadataRequest,
    CalibrateModelResponse,
    ChannelUserInfo,
    ClusterNodesResponse,
    ClusterOverviewResponse,
    ClusterSnapshotResponse,
    ClusterWorkstreamsResponse,
    ClusterWsDetailResponse,
    ConsoleCreateWsRequest,
    ConsoleCreateWsResponse,
    ConsoleHealthResponse,
    CoordinatorApproveRequest,
    CoordinatorChildInfo,
    CoordinatorChildrenResponse,
    CoordinatorCloseAllChildrenRequest,
    CoordinatorCloseAllChildrenResponse,
    CoordinatorCommandRequest,
    CoordinatorCreateRequest,
    CoordinatorCreateResponse,
    CoordinatorOpenResponse,
    CoordinatorRestrictRequest,
    CoordinatorRestrictResponse,
    CoordinatorSendRequest,
    CoordinatorSendResponse,
    CoordinatorTaskInfo,
    CoordinatorTasksResponse,
    CoordinatorTrustRequest,
    CoordinatorTrustResponse,
    CreateChannelUserRequest,
    CreateMcpServerRequest,
    CreateModelDefinitionRequest,
    CreatePersonaRequest,
    CreateRoleRequest,
    CreateSkillRequest,
    CreateSkillResourceRequest,
    CreateToolPolicyRequest,
    DeleteModelDefinitionResponse,
    DetectModelRequest,
    DetectModelResponse,
    ImportMcpConfigRequest,
    ImportMcpConfigResponse,
    KnownModelsResponse,
    ListAdminMemoriesResponse,
    ListAuditEventsResponse,
    ListAvailableModelsResponse,
    ListChannelUsersResponse,
    ListMcpServersResponse,
    ListModelDefinitionsResponse,
    ListOrgsResponse,
    ListOutputAssessmentsResponse,
    ListPersonasResponse,
    ListRolesResponse,
    ListSettingSchemaResponse,
    ListSettingsResponse,
    ListSkillResourcesResponse,
    ListSkillsResponse,
    ListSkillVersionsResponse,
    ListToolPoliciesResponse,
    ListUserRolesResponse,
    ListVerdictsResponse,
    McpConnectionTestRequest,
    McpConnectionTestResponse,
    McpReloadResponse,
    McpServerDetail,
    MemoryIndexHealthResponse,
    ModelAuthConstraintsResponse,
    ModelCapabilitiesResponse,
    ModelDefinitionInfo,
    ModelDefinitionWriteResponse,
    ModelReloadResponse,
    NodeDetailResponse,
    NodeMetadataResponse,
    OrgInfo,
    OutputAssessmentInfo,
    ParseSkillRequest,
    ParseSkillResponse,
    PersonaInfo,
    RegistryInstallRequest,
    RegistrySearchResponse,
    RoleEffectiveResponse,
    RoleInfo,
    RoleOverridesRequest,
    RouteCreateRequest,
    RouteCreateResponse,
    RouteLiveResponse,
    RouteResponse,
    SetNodeMetadataValueRequest,
    SettingInfo,
    SettingSchemaInfo,
    SkillDiscoverResponse,
    SkillInfo,
    SkillInstallRequest,
    SkillInstallResponse,
    SkillResourceInfo,
    SkillVersionInfo,
    ToolPolicyInfo,
    UpdateMcpServerRequest,
    UpdateMemoryDescriptionRequest,
    UpdateModelDefinitionRequest,
    UpdateOrgRequest,
    UpdatePersonaRequest,
    UpdateRoleRequest,
    UpdateSettingRequest,
    UpdateSkillRequest,
    UpdateToolPolicyRequest,
    UsageBreakdownItem,
    UsageResponse,
    UserRoleInfo,
    VerdictInfo,
)
from turnstone.api.openapi import EndpointSpec, QueryParam, build_openapi
from turnstone.api.schemas import (
    AuthLoginRequest,
    AuthLoginResponse,
    AuthRefreshResponse,
    AuthSetupRequest,
    AuthSetupResponse,
    AuthStatusResponse,
    AuthWhoamiResponse,
    CreateScheduleRequest,
    CreateTokenRequest,
    CreateTokenResponse,
    CreateUserRequest,
    DeleteSettingResponse,
    ErrorResponse,
    ListScheduleRunsResponse,
    ListSchedulesResponse,
    ListTokensResponse,
    ListUsersResponse,
    OIDCUnlinkResponse,
    ScheduleInfo,
    StatusResponse,
    UpdateScheduleRequest,
    UserAvatarResponse,
    UserDeleteResponse,
    UserInfo,
    WorkstreamDeleteRequest,
    WorkstreamDeleteResponse,
)
from turnstone.api.server_schemas import (
    ApproveRequest,
    ApproveResponse,
    CancelRequest,
    CancelResponse,
    CloseWorkstreamRequest,
    CommandRequest,
    DequeueRequest,
    ListAttachmentsResponse,
    ListSavedWorkstreamsResponse,
    ListSkillSummaryResponse,
    ListWorkstreamsResponse,
    RewindRequest,
    SendRequest,
    SendResponse,
    SkillSummary,
    UploadAttachmentResponse,
    WorkstreamDetailResponse,
    WorkstreamHistoryResponse,
)
from turnstone.api.server_spec import (
    FILES_UPLOAD_ENDPOINT,
    SAVED_WORKSTREAMS_QUERY_PARAMS,
    USER_AVATAR_ENDPOINTS,
)

CONSOLE_ENDPOINTS: list[EndpointSpec] = [
    replace(FILES_UPLOAD_ENDPOINT, path="/node/{node_id}" + FILES_UPLOAD_ENDPOINT.path),
    # --- Cluster ---
    EndpointSpec(
        "/v1/api/cluster/overview",
        "GET",
        "Cluster state summary",
        response_model=ClusterOverviewResponse,
        tags=["Cluster"],
    ),
    EndpointSpec(
        "/v1/api/cluster/nodes",
        "GET",
        "Paginated node list",
        response_model=ClusterNodesResponse,
        query_params=[
            QueryParam(
                "sort", "Sort field", default="activity", enum=["activity", "tokens", "name"]
            ),
            QueryParam("limit", "Page size", schema_type="integer", default=100),
            QueryParam("offset", "Pagination offset", schema_type="integer", default=0),
        ],
        tags=["Cluster"],
    ),
    EndpointSpec(
        "/v1/api/cluster/workstreams",
        "GET",
        "Filtered workstream list",
        response_model=ClusterWorkstreamsResponse,
        query_params=[
            QueryParam(
                "state",
                "Filter by state",
                enum=["running", "thinking", "attention", "evaluation", "idle", "error"],
            ),
            QueryParam("node", "Filter by node_id"),
            QueryParam("search", "Search in name/title/node"),
            QueryParam("sort", "Sort field", default="state", enum=["state", "tokens", "name"]),
            QueryParam("page", "Page number", schema_type="integer", default=1),
            QueryParam("per_page", "Items per page (max 200)", schema_type="integer", default=50),
        ],
        tags=["Cluster"],
    ),
    EndpointSpec(
        "/v1/api/cluster/node/{node_id}",
        "GET",
        "Single node detail",
        response_model=NodeDetailResponse,
        error_codes=[404, 503],
        tags=["Cluster"],
    ),
    EndpointSpec(
        "/v1/api/cluster/workstreams/new",
        "POST",
        "Create workstream via HTTP dispatch",
        request_model=ConsoleCreateWsRequest,
        response_model=ConsoleCreateWsResponse,
        error_codes=[400, 404, 503],
        tags=["Cluster"],
    ),
    EndpointSpec(
        "/v1/api/cluster/snapshot",
        "GET",
        "Full cluster state snapshot",
        description="Returns the complete cluster state: all nodes with their workstreams "
        "and overview aggregates. Used for initial load and reconnection.",
        response_model=ClusterSnapshotResponse,
        tags=["Cluster"],
    ),
    # --- Streaming ---
    EndpointSpec(
        "/v1/api/cluster/events",
        "GET",
        "Cluster SSE event stream",
        description="Server-Sent Events stream for real-time cluster updates. "
        "First event is a 'snapshot' with full cluster state, followed by "
        "incremental events including node_joined, node_lost, node_updated (a node's "
        "snapshot entry without its workstreams, sent when its health, reachability or "
        "version changes; its aggregate, server_url and max_ws are as of that moment), "
        "cluster_state, ws_created, ws_closed, ws_unloaded, ws_rename and ws_sub_agents (the "
        "whole list of the sub-agents at work below a workstream; a cluster_state with idle or "
        "error also empties that list).",
        tags=["Streaming"],
    ),
    # --- Auth ---
    EndpointSpec(
        "/v1/api/auth/login",
        "POST",
        "Authenticate with a password or raw stored API token",
        request_model=AuthLoginRequest,
        response_model=AuthLoginResponse,
        error_codes=[400, 401, 403, 429, 503],
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/setup",
        "POST",
        "Create first admin user",
        request_model=AuthSetupRequest,
        response_model=AuthSetupResponse,
        error_codes=[400, 409, 503],
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/status",
        "GET",
        "Return auth state",
        response_model=AuthStatusResponse,
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/logout",
        "POST",
        "Clear auth cookie",
        response_model=StatusResponse,
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/oidc/authorize",
        "GET",
        "Redirect to OIDC provider for SSO login",
        response_code=302,
        error_codes=[404, 503],
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/oidc/callback",
        "GET",
        "OIDC callback — validates code, provisions user, sets JWT cookie, redirects to app",
        response_code=302,
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/refresh",
        "POST",
        "Renew a password/OIDC session from current role permissions",
        response_model=AuthRefreshResponse,
        error_codes=[401, 403, 503],
        tags=["Auth"],
    ),
    EndpointSpec(
        "/v1/api/auth/whoami",
        "GET",
        "Return authenticated user info and permissions",
        response_model=AuthWhoamiResponse,
        error_codes=[401],
        tags=["Auth"],
    ),
    *USER_AVATAR_ENDPOINTS,
    # --- Admin ---
    EndpointSpec(
        "/v1/api/admin/users",
        "GET",
        "List all users",
        response_model=ListUsersResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users",
        "POST",
        "Create a user",
        request_model=CreateUserRequest,
        response_model=UserInfo,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}",
        "DELETE",
        "Delete a user and their tokens",
        response_model=UserDeleteResponse,
        error_codes=[400, 404, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/avatar/picture",
        "DELETE",
        "Remove a user's avatar picture; their initial and colour show again",
        response_model=UserAvatarResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/tokens",
        "GET",
        "List tokens for a user",
        response_model=ListTokensResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/tokens",
        "POST",
        "Create an API token (raw token shown once)",
        request_model=CreateTokenRequest,
        response_model=CreateTokenResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/tokens/{token_id}",
        "DELETE",
        "Revoke an API token",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Channels ---
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/channels",
        "GET",
        "List channel links for a user",
        response_model=ListChannelUsersResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/channels",
        "POST",
        "Link a channel account to a user",
        request_model=CreateChannelUserRequest,
        response_model=ChannelUserInfo,
        error_codes=[400, 404, 409],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/channels/{channel_type}/{channel_user_id}",
        "DELETE",
        "Unlink a channel account",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- OIDC Identities ---
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/oidc-identities",
        "GET",
        "List OIDC identities linked to a user",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/oidc-identities",
        "DELETE",
        "Unlink an OIDC identity (issuer + subject as query params)",
        response_model=OIDCUnlinkResponse,
        error_codes=[400, 404, 503],
        tags=["Admin"],
    ),
    # --- Schedules ---
    EndpointSpec(
        "/v1/api/admin/schedules",
        "GET",
        "List all scheduled tasks",
        response_model=ListSchedulesResponse,
        tags=["Schedules"],
    ),
    EndpointSpec(
        "/v1/api/admin/schedules",
        "POST",
        "Create a scheduled task",
        request_model=CreateScheduleRequest,
        response_model=ScheduleInfo,
        error_codes=[400],
        tags=["Schedules"],
    ),
    EndpointSpec(
        "/v1/api/admin/schedules/{task_id}",
        "GET",
        "Get a scheduled task",
        response_model=ScheduleInfo,
        error_codes=[404],
        tags=["Schedules"],
    ),
    EndpointSpec(
        "/v1/api/admin/schedules/{task_id}",
        "PUT",
        "Update a scheduled task",
        request_model=UpdateScheduleRequest,
        response_model=ScheduleInfo,
        error_codes=[400, 404],
        tags=["Schedules"],
    ),
    EndpointSpec(
        "/v1/api/admin/schedules/{task_id}",
        "DELETE",
        "Delete a scheduled task",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Schedules"],
    ),
    EndpointSpec(
        "/v1/api/admin/schedules/{task_id}/runs",
        "GET",
        "List run history for a scheduled task",
        response_model=ListScheduleRunsResponse,
        query_params=[
            QueryParam(
                "limit", "Max results (default 50, max 200)", schema_type="integer", default=50
            ),
        ],
        error_codes=[404],
        tags=["Schedules"],
    ),
    # --- Governance: Roles ---
    EndpointSpec(
        "/v1/api/admin/roles",
        "GET",
        "List all roles",
        response_model=ListRolesResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/roles",
        "POST",
        "Create a custom role",
        request_model=CreateRoleRequest,
        response_model=RoleInfo,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/roles/{role_id}",
        "PUT",
        "Update a role",
        request_model=UpdateRoleRequest,
        response_model=RoleInfo,
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/roles/{role_id}",
        "DELETE",
        "Delete a custom role",
        response_model=StatusResponse,
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/roles/{role_id}/effective",
        "GET",
        "Get effective permissions for a role (baseline + overrides)",
        response_model=RoleEffectiveResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/roles/{role_id}/overrides",
        "PUT",
        "Replace the grant/revoke override set for a builtin role",
        request_model=RoleOverridesRequest,
        response_model=RoleEffectiveResponse,
        error_codes=[400, 404, 409],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/roles",
        "GET",
        "List roles assigned to a user",
        response_model=ListUserRolesResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/roles",
        "POST",
        "Assign a role to a user",
        request_model=AssignRoleRequest,
        response_model=StatusResponse,
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/users/{user_id}/roles/{role_id}",
        "DELETE",
        "Unassign a role from a user",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Governance: Orgs ---
    EndpointSpec(
        "/v1/api/admin/orgs",
        "GET",
        "List organizations",
        response_model=ListOrgsResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/orgs/{org_id}",
        "GET",
        "Get organization details",
        response_model=OrgInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/orgs/{org_id}",
        "PUT",
        "Update organization settings",
        request_model=UpdateOrgRequest,
        response_model=OrgInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Governance: Tool Policies ---
    EndpointSpec(
        "/v1/api/admin/policies",
        "GET",
        "List tool policies",
        response_model=ListToolPoliciesResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/policies",
        "POST",
        "Create a tool policy",
        request_model=CreateToolPolicyRequest,
        response_model=ToolPolicyInfo,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/policies/{policy_id}",
        "PUT",
        "Update a tool policy",
        request_model=UpdateToolPolicyRequest,
        response_model=ToolPolicyInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/policies/{policy_id}",
        "DELETE",
        "Delete a tool policy",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Governance: Skill Discovery ---
    EndpointSpec(
        "/v1/api/admin/skills/discover",
        "GET",
        "Search external skill registries for available skills",
        response_model=SkillDiscoverResponse,
        query_params=[
            QueryParam("q", "Search query"),
            QueryParam("limit", "Max results (default 20, max 100)", schema_type="integer"),
        ],
        error_codes=[502],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/install",
        "POST",
        "Install skill(s) from an external source",
        request_model=SkillInstallRequest,
        response_model=SkillInstallResponse,
        error_codes=[400, 404, 409, 502],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/parse",
        "POST",
        "Parse a SKILL.md document and return its frontmatter fields and body",
        request_model=ParseSkillRequest,
        response_model=ParseSkillResponse,
        error_codes=[400, 413],
        tags=["Admin"],
    ),
    # --- Governance: Skills ---
    EndpointSpec(
        "/v1/api/admin/skills",
        "GET",
        "List skills",
        response_model=ListSkillsResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills",
        "POST",
        "Create a skill",
        request_model=CreateSkillRequest,
        response_model=SkillInfo,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}",
        "GET",
        "Get a skill by ID",
        response_model=SkillInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}",
        "PUT",
        "Update a skill",
        request_model=UpdateSkillRequest,
        response_model=SkillInfo,
        error_codes=[400, 404, 409],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}",
        "DELETE",
        "Delete a skill",
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/versions",
        "GET",
        "List version history for a skill",
        response_model=ListSkillVersionsResponse,
        tags=["Admin"],
    ),
    # --- Models ---
    EndpointSpec(
        "/v1/api/models",
        "GET",
        "List enabled model aliases for workstream creation",
        response_model=ListAvailableModelsResponse,
        tags=["Models"],
    ),
    # --- Skills ---
    EndpointSpec(
        "/v1/api/skills",
        "GET",
        "List available skills (summary)",
        response_model=ListSkillSummaryResponse,
        tags=["Skills"],
    ),
    # --- Governance: Usage & Audit ---
    EndpointSpec(
        "/v1/api/admin/usage",
        "GET",
        "Aggregated usage data",
        response_model=UsageResponse,
        query_params=[
            QueryParam("since", "Start timestamp (ISO8601, defaults to last 7 days)"),
            QueryParam("until", "End timestamp (ISO8601)"),
            QueryParam("user_id", "Filter by user"),
            QueryParam("model", "Filter by model"),
            QueryParam(
                "group_by",
                "Group results",
                enum=["day", "hour", "model", "user"],
            ),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/audit",
        "GET",
        "Paginated audit events",
        response_model=ListAuditEventsResponse,
        query_params=[
            QueryParam("action", "Filter by action type"),
            QueryParam("user_id", "Filter by user"),
            QueryParam("since", "Start timestamp (ISO8601)"),
            QueryParam("until", "End timestamp (ISO8601)"),
            QueryParam("limit", "Page size", schema_type="integer", default=50),
            QueryParam("offset", "Pagination offset", schema_type="integer", default=0),
        ],
        tags=["Admin"],
    ),
    # --- Governance: Intent Verdicts ---
    EndpointSpec(
        "/v1/api/admin/verdicts",
        "GET",
        "Paginated intent verdicts",
        response_model=ListVerdictsResponse,
        query_params=[
            QueryParam("ws_id", "Filter by workstream"),
            QueryParam("since", "Start timestamp (ISO8601)"),
            QueryParam("until", "End timestamp (ISO8601)"),
            QueryParam(
                "risk_level",
                "Filter by risk level",
                enum=["low", "medium", "high", "critical"],
            ),
            QueryParam("limit", "Page size (max 500)", schema_type="integer", default=100),
            QueryParam("offset", "Pagination offset", schema_type="integer", default=0),
        ],
        tags=["Admin"],
    ),
    # --- Admin: Output Guard ---
    EndpointSpec(
        "/v1/api/admin/output-assessments",
        "GET",
        "Paginated output guard assessments",
        response_model=ListOutputAssessmentsResponse,
        query_params=[
            QueryParam("ws_id", "Filter by workstream"),
            QueryParam("risk_level", "Filter by risk level", enum=["low", "medium", "high"]),
            QueryParam("since", "Start timestamp (ISO8601)"),
            QueryParam("until", "End timestamp (ISO8601)"),
            QueryParam("limit", "Page size (max 500)", schema_type="integer", default=100),
            QueryParam("offset", "Pagination offset", schema_type="integer", default=0),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/rescan",
        "POST",
        "Re-scan a skill for security signals",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/unlock",
        "POST",
        "Unlock a readonly (installed) skill so spec fields and resources can be edited",
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    # --- Governance: Skill Resources ---
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/resources",
        "GET",
        "List resource files for a skill",
        response_model=ListSkillResourcesResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/resources",
        "POST",
        "Upload a resource file to a skill",
        request_model=CreateSkillResourceRequest,
        response_model=SkillResourceInfo,
        response_code=201,
        error_codes=[400, 404, 409],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/resources/{path}",
        "GET",
        "Get a single skill resource by path",
        response_model=SkillResourceInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/skills/{skill_id}/resources/{path}",
        "DELETE",
        "Delete a skill resource by path",
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Admin: Memories ---
    EndpointSpec(
        "/v1/api/admin/memories",
        "GET",
        "List structured memories",
        response_model=ListAdminMemoriesResponse,
        query_params=[
            QueryParam("type", "Filter by memory type"),
            QueryParam("scope", "Filter by scope"),
            QueryParam("scope_id", "Filter by scope identifier"),
            QueryParam("limit", "Page size (max 200)", schema_type="integer", default=100),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/memories/search",
        "GET",
        "Search memories by query",
        response_model=ListAdminMemoriesResponse,
        query_params=[
            QueryParam("q", "Search query", required=True),
            QueryParam("type", "Filter by memory type"),
            QueryParam("scope", "Filter by scope"),
            QueryParam("scope_id", "Filter by scope identifier"),
            QueryParam("limit", "Max results", schema_type="integer", default=20),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/memories/{memory_id}",
        "GET",
        "Get a single memory by ID",
        response_model=AdminMemoryInfo,
        error_codes=[404, 500, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/memories/{memory_id}",
        "PATCH",
        "Update a memory's authored index description",
        request_model=UpdateMemoryDescriptionRequest,
        response_model=AdminMemorySummary,
        error_codes=[400, 404, 500, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/memories/{memory_id}",
        "DELETE",
        "Delete a memory by ID",
        response_model=StatusResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/memories/index-health",
        "GET",
        "Get derived live memory-index budget and legacy-hook health",
        response_model=MemoryIndexHealthResponse,
        error_codes=[500, 503],
        tags=["Admin"],
    ),
    # --- Admin: System Settings ---
    EndpointSpec(
        "/v1/api/admin/settings",
        "GET",
        "List all settings with effective values",
        response_model=ListSettingsResponse,
        query_params=[
            QueryParam("reveal", "Show secret values in plaintext", schema_type="boolean"),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/settings/schema",
        "GET",
        "Return the full settings registry schema",
        response_model=ListSettingSchemaResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/settings/{key}",
        "PUT",
        "Set a configuration setting value",
        request_model=UpdateSettingRequest,
        response_model=SettingInfo,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/settings/{key}",
        "DELETE",
        "Reset a setting to its default value",
        response_model=DeleteSettingResponse,
        query_params=[
            QueryParam("node_id", "Node ID for node-scoped settings"),
        ],
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    # --- Admin: MCP Registry ---
    EndpointSpec(
        "/v1/api/admin/mcp-registry/search",
        "GET",
        "Search the MCP Registry for available servers",
        response_model=RegistrySearchResponse,
        query_params=[
            QueryParam("search", "Search query"),
            QueryParam("limit", "Max results (default 20, max 100)", schema_type="integer"),
            QueryParam("cursor", "Pagination cursor for next page"),
        ],
        error_codes=[502],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-registry/install",
        "POST",
        "Install an MCP server from the registry",
        request_model=RegistryInstallRequest,
        response_model=McpServerDetail,
        error_codes=[400, 404, 409, 502],
        tags=["Admin"],
    ),
    # --- Admin: MCP Servers ---
    EndpointSpec(
        "/v1/api/admin/mcp-servers",
        "GET",
        "List MCP server definitions with live status",
        response_model=ListMcpServersResponse,
        query_params=[
            QueryParam("reveal", "Show secret env/header values", schema_type="boolean"),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers",
        "POST",
        "Create an MCP server definition",
        request_model=CreateMcpServerRequest,
        response_model=McpServerDetail,
        error_codes=[400, 409, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/{server_id}",
        "GET",
        "Get a single MCP server with status",
        response_model=McpServerDetail,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/{server_id}",
        "PUT",
        "Update an MCP server definition",
        request_model=UpdateMcpServerRequest,
        response_model=McpServerDetail,
        error_codes=[400, 404, 409, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/{server_id}",
        "DELETE",
        "Delete an MCP server definition",
        response_model=StatusResponse,
        error_codes=[404, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/reload",
        "POST",
        "Tell all nodes to re-read MCP server config from DB and reconcile",
        response_model=McpReloadResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/import",
        "POST",
        "Import MCP servers from a JSON config file",
        request_model=ImportMcpConfigRequest,
        response_model=ImportMcpConfigResponse,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/mcp-servers/test",
        "POST",
        "Test a Streamable HTTP server's connection from the console with unsaved values, "
        "listing its tools; nothing is saved",
        request_model=McpConnectionTestRequest,
        response_model=McpConnectionTestResponse,
        error_codes=[400, 429],
        tags=["Admin"],
    ),
    # --- Admin: Model Definitions ---
    EndpointSpec(
        "/v1/api/admin/model-definitions",
        "GET",
        "List model definitions with live status from cluster nodes",
        response_model=ListModelDefinitionsResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/auth-constraints",
        "GET",
        "Dynamic-auth affordance data for the model editor (requires admin.mcp)",
        response_model=ModelAuthConstraintsResponse,
        error_codes=[403],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions",
        "POST",
        "Create a model definition",
        request_model=CreateModelDefinitionRequest,
        response_model=ModelDefinitionWriteResponse,
        # 403: dynamic-auth writes escalate to admin.mcp (no service bypass),
        # same as the auth-constraints sibling above.
        error_codes=[400, 403, 409, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/reload",
        "POST",
        "Tell all nodes to re-read model definitions from DB and rebuild registry",
        response_model=ModelReloadResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/{definition_id}",
        "GET",
        "Get a single model definition",
        response_model=ModelDefinitionInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/{definition_id}",
        "PUT",
        "Update a model definition",
        request_model=UpdateModelDefinitionRequest,
        response_model=ModelDefinitionWriteResponse,
        # 403: auth-relevant edits escalate to admin.mcp (no service bypass),
        # same as the auth-constraints sibling above.
        error_codes=[400, 403, 404, 409, 503],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/{definition_id}",
        "DELETE",
        "Delete a model definition",
        response_model=DeleteModelDefinitionResponse,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/detect",
        "POST",
        "Probe a model endpoint: verify reachability, list models, detect context window and server type",
        request_model=DetectModelRequest,
        response_model=DetectModelResponse,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-definitions/{definition_id}/calibrate",
        "POST",
        "Calibrate a reranker model definition and persist its per-model floor",
        response_model=CalibrateModelResponse,
        # 409: the conditional persist yielded to sustained concurrent
        # capabilities writes (bounded retries exhausted).
        # 500: the calibration merge is verified against its confinement
        # contract before the write; a violation refuses the persist.
        error_codes=[404, 409, 500],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-capabilities",
        "GET",
        "Look up a model's static capabilities, or the provider's default row",
        response_model=ModelCapabilitiesResponse,
        query_params=[
            QueryParam(name="provider", description="Provider name", required=True),
            QueryParam(name="model", description="Model ID to look up", required=True),
        ],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/model-capabilities/known",
        "GET",
        "List known model name prefixes for a provider",
        response_model=KnownModelsResponse,
        query_params=[
            QueryParam(name="provider", description="Provider name", required=True),
        ],
        tags=["Admin"],
    ),
    # --- Admin: Prompt Policies ---
    EndpointSpec(
        "/v1/api/admin/prompt-policies",
        "GET",
        "List all prompt policies for system message composition",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/prompt-policies",
        "POST",
        "Create a prompt policy",
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/prompt-policies/{policy_id}",
        "GET",
        "Get a single prompt policy",
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/prompt-policies/{policy_id}",
        "PUT",
        "Update a prompt policy",
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/prompt-policies/{policy_id}",
        "DELETE",
        "Delete a prompt policy",
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Admin: Personas (no DELETE — archive via PATCH enabled=false) ---
    EndpointSpec(
        "/v1/api/admin/personas",
        "GET",
        "List all personas, archived included",
        response_model=ListPersonasResponse,
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/personas",
        "POST",
        "Create a persona",
        request_model=CreatePersonaRequest,
        response_model=PersonaInfo,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/personas/{persona_id}",
        "GET",
        "Get a single persona",
        response_model=PersonaInfo,
        error_codes=[404],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/personas/{persona_id}",
        "PATCH",
        "Update a persona (edit levers, archive/unarchive, flip default)",
        request_model=UpdatePersonaRequest,
        response_model=PersonaInfo,
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    # --- Admin: Node metadata ---
    EndpointSpec(
        "/v1/api/admin/node-metadata",
        "GET",
        "Get metadata for all nodes (bulk)",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/nodes/{node_id}/metadata",
        "GET",
        "Get all metadata for a node",
        response_model=NodeMetadataResponse,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/nodes/{node_id}/metadata",
        "PUT",
        "Bulk set user metadata for a node",
        request_model=BulkSetNodeMetadataRequest,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/nodes/{node_id}/metadata/{key}",
        "PUT",
        "Set a single metadata key for a node",
        request_model=SetNodeMetadataValueRequest,
        error_codes=[400],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/nodes/{node_id}/metadata/{key}",
        "DELETE",
        "Delete a single metadata key for a node",
        error_codes=[400, 404],
        tags=["Admin"],
    ),
    # --- Admin: TLS / ACME ---
    EndpointSpec(
        "/v1/api/admin/tls/ca",
        "GET",
        "CA status: initialization state, CN, cert count, cert inventory",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/tls/ca.pem",
        "GET",
        "Download CA root certificate (PEM format)",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/tls/certs",
        "GET",
        "List all managed TLS certificates",
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/tls/certs/{domain}/renew",
        "POST",
        "Force-renew a certificate by domain",
        error_codes=[404, 500],
        tags=["Admin"],
    ),
    EndpointSpec(
        "/v1/api/admin/tls/certs/{domain}",
        "DELETE",
        "Delete a certificate by domain",
        error_codes=[404],
        tags=["Admin"],
    ),
    # --- Routing ---
    EndpointSpec(
        "/v1/api/route/workstreams/new",
        "POST",
        "Create workstream via console routing proxy",
        description=(
            "The documented JSON form accepts RouteCreateRequest. The endpoint also "
            "accepts multipart/form-data with a JSON `meta` field and file parts; "
            "multipart callers must supply `ws_id` as a query parameter; the console "
            "requires `meta.ws_id` to match before forwarding the original upload "
            "body. A JSON body may instead carry an explicit destination `ws_id`. "
            "Explicit or inherited node requirements take precedence over rendezvous "
            "placement while preserving the destination ID. `resume_ws` accepts an "
            "id or saved alias and is authorized and resolved to its canonical source "
            "before routing an atomic fork. A fork inherits the source requirement "
            "unless an explicit destination node is selected for the new ID. "
            "Metadata-only multipart forks use the same JSON fork path; uploads "
            "cannot be combined with a fork."
        ),
        request_model=RouteCreateRequest,
        response_model=RouteCreateResponse,
        error_codes=[400, 403, 404, 409, 413, 429, 500, 502, 503],
        query_params=[
            QueryParam(
                "ws_id",
                (
                    "32-hex destination ID required for multipart creates. JSON "
                    "callers put an optional destination ws_id in the request body."
                ),
            )
        ],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/live",
        "GET",
        "Probe whether a routed workstream is loaded without rehydrating it",
        description=(
            "Resolves the workstream's required node or flexible placement and checks its "
            "manager-authoritative active list. The response does not expose "
            "workstream metadata; missing, unloaded, creating, and "
            "caller-invisible rows all report ``live=false``. Routing and "
            "upstream uncertainty, including an unavailable required node, fail "
            "with an error rather than reporting a false miss."
        ),
        response_model=RouteLiveResponse,
        error_codes=[400, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/send",
        "POST",
        "Proxy send to routed node",
        request_model=SendRequest,
        response_model=SendResponse,
        error_codes=[400, 404, 409, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/send",
        "DELETE",
        "Proxy queued-message cancellation to routed node",
        request_model=DequeueRequest,
        response_model=StatusResponse,
        error_codes=[400, 404, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/approve",
        "POST",
        "Proxy approve to routed node",
        request_model=ApproveRequest,
        response_model=ApproveResponse,
        error_codes=[400, 403, 404, 409, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/cancel",
        "POST",
        "Proxy cancel to routed node",
        request_model=CancelRequest,
        response_model=CancelResponse,
        error_codes=[400, 404, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/command",
        "POST",
        "Proxy command to routed node",
        request_model=CommandRequest,
        response_model=StatusResponse,
        error_codes=[400, 404, 409, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/close",
        "POST",
        "Proxy workstream close to routed node",
        request_model=CloseWorkstreamRequest,
        response_model=StatusResponse,
        error_codes=[400, 403, 404, 409, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/rewind",
        "POST",
        "Proxy conversation rewind to routed node",
        request_model=RewindRequest,
        response_model=StatusResponse,
        error_codes=[400, 404, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/{ws_id}/retry",
        "POST",
        "Proxy last-turn retry to routed node",
        response_model=StatusResponse,
        error_codes=[400, 404, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route/workstreams/delete",
        "POST",
        "Permanently delete a workstream through the console",
        description=(
            'Body ``{"ws_id": "..."}``.  A coordinator is deleted on this '
            "console, which holds its lease; any other workstream is forwarded to "
            "the node that owns it, and retried once at the holder when that node "
            "answers ``409`` ``workstream_lease_held``."
        ),
        request_model=WorkstreamDeleteRequest,
        response_model=WorkstreamDeleteResponse,
        error_codes=[400, 403, 404, 409, 500, 502, 503],
        tags=["Routing"],
    ),
    EndpointSpec(
        "/v1/api/route",
        "GET",
        "Look up which node owns a workstream",
        response_model=RouteResponse,
        query_params=[
            QueryParam("ws_id", "Workstream ID to look up", required=True),
        ],
        error_codes=[400, 503],
        tags=["Routing"],
    ),
    # --- Coordinator workstream API ---
    # All require the ``admin.coordinator`` permission.  Ownership is
    # enforced per-row (callers without ``admin.system`` see only their
    # own coordinators); cross-tenant misses 404-mask.
    EndpointSpec(
        "/v1/api/workstreams/new",
        "POST",
        "Create a new coordinator workstream",
        description=(
            'Allocates a console-hosted ``kind="coordinator"`` ChatSession.  '
            "Returns 200 on create. Coordinator sessions have no capacity limit."
        ),
        request_model=CoordinatorCreateRequest,
        response_model=CoordinatorCreateResponse,
        response_code=200,
        error_codes=[400, 401, 403, 409, 413, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams",
        "GET",
        "List coordinator workstreams visible to the caller",
        description=(
            "Returns coordinators owned by the caller.  Callers with "
            "``admin.system`` see every coordinator across tenants."
        ),
        response_model=ListWorkstreamsResponse,
        error_codes=[403, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}",
        "GET",
        "Get coordinator detail (rehydrates lazily on miss)",
        description=(
            "Returns the persisted coordinator's display fields.  If the "
            "session isn't currently in memory, write scope is additionally "
            "required before the manager rehydrates it "
            "before responding; ``500`` on rehydrate failure carries a "
            "correlation id matching the server log line; ``409`` "
            "``workstream_lease_held`` when another console holds it."
        ),
        response_model=WorkstreamDetailResponse,
        error_codes=[400, 403, 404, 409, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/saved",
        "GET",
        "List saved sessions visible to the caller",
        description=(
            "One page of sessions with history that no process has loaded, "
            "interactive and coordinator rows sorted and paged as one list. Requires "
            "read scope. Interactive rows use creator/project visibility; coordinator "
            "rows additionally require admin.coordinator. A caller without that "
            "permission receives only interactive rows. A coordinator's child is left "
            "out where the same list has its coordinator, and is then listed with "
            "parent; sub-agents are listed only with parent, and a search (q) is flat. "
            "total counts every matching row across pages. A malformed parameter "
            "returns 400; a parent that doesn't exist, isn't visible or is a "
            "coordinator the caller may not list returns 404."
        ),
        response_model=ListSavedWorkstreamsResponse,
        query_params=SAVED_WORKSTREAMS_QUERY_PARAMS,
        error_codes=[400, 404, 503],
        tags=["Workstreams"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/open",
        "POST",
        "Open (rehydrate) a coordinator workstream by ws_id",
        description=(
            "Parity with ``POST /v1/api/workstreams/{ws_id}/open`` — gives "
            "SDK callers and operators a way to warm a coordinator without "
            "browsing to it.  Idempotent: ``already_loaded=true`` when the "
            "session was already in memory.  ``409`` ``workstream_lease_held`` "
            "when another console holds the coordinator."
        ),
        response_model=CoordinatorOpenResponse,
        error_codes=[400, 403, 404, 409, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/title",
        "POST",
        "Set a coordinator workstream's title",
        description=(
            'Body ``{"title": "..."}``.  ``409`` when another workstream already '
            "uses the name, or with code ``workstream_lease_held`` when "
            "another console holds the coordinator. ``503`` when the console "
            "runs no coordinator subsystem."
        ),
        error_codes=[400, 403, 404, 409, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/send",
        "DELETE",
        "Cancel a queued coordinator message",
        description=(
            "Removes a previously-queued message identified by ``msg_id`` "
            "from the coordinator session's pending queue. Returns "
            "``status: removed`` when the queue had the entry, "
            "``status: not_found`` otherwise. Reservations attached to "
            "the dequeued message are released so the attachments can be "
            "reused — parity with the interactive surface."
        ),
        request_model=DequeueRequest,
        response_model=StatusResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/send",
        "POST",
        "Queue a user message onto the coordinator session",
        description=(
            "Worker thread picks up the message via the session's queue. "
            "Optional ``attachment_ids`` select staged uploads to attach to "
            "the message (parity with the interactive surface). "
            "Response carries ``attached_ids`` / ``dropped_attachment_ids`` "
            "so callers can detect partial attaches and ``priority`` / "
            "``msg_id`` on the queued path. "
            "``status: queue_full`` when the worker queue is full — caller "
            "should back off."
        ),
        request_model=CoordinatorSendRequest,
        response_model=CoordinatorSendResponse,
        error_codes=[400, 403, 404, 409, 500, 503],
        tags=["Coordinator"],
    ),
    # --- Coordinator attachments (P1.5: parity with interactive) ---
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/attachments",
        "POST",
        "Upload a file attachment to a coordinator workstream",
        description=(
            "Multipart upload (field ``file``). Same validation rules as "
            "the interactive surface: magic-byte image sniff, UTF-8 text "
            "decode, per-kind size cap, per-(ws,user) pending cap. "
            "Attachments stay pending until a subsequent ``/send`` "
            "attaches them to a message."
        ),
        response_model=UploadAttachmentResponse,
        error_codes=[400, 403, 404, 409, 413, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/attachments",
        "GET",
        "List the caller's pending coordinator attachments",
        response_model=ListAttachmentsResponse,
        error_codes=[403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/attachments/{attachment_id}/content",
        "GET",
        "Return raw bytes of a coordinator attachment",
        description=(
            "Same byte-stream + headers as the interactive surface. Text "
            "kinds are forced to ``text/plain`` so an HTML-shaped text "
            "upload can't render same-origin."
        ),
        error_codes=[403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/attachments/{attachment_id}",
        "DELETE",
        "Remove a pending coordinator attachment",
        description="Consumed attachments return 404.",
        response_model=StatusResponse,
        error_codes=[403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/approve",
        "POST",
        "Resolve a pending tool approval on the coordinator session",
        description=(
            "Approves or denies the pending tool call(s). An authorized peer may "
            "make a binary decision, but only the initiating execution principal "
            "may add feedback or set ``always``. Always grants are scoped to that "
            "execution principal and tool."
        ),
        request_model=CoordinatorApproveRequest,
        response_model=ApproveResponse,
        error_codes=[400, 403, 404, 409, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/cancel",
        "POST",
        "Cancel in-flight generation on the coordinator session",
        description=(
            "Cooperatively stops the active generation and resolves every "
            "pending approval cycle. Set ``force=true`` to retire a stuck "
            "worker immediately. The response includes a redacted snapshot "
            "of work dropped by the cancellation."
        ),
        request_model=CancelRequest,
        request_required=False,
        response_model=CancelResponse,
        error_codes=[403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/rewind",
        "POST",
        "Drop the last N conversation turns on the coordinator (emits clear_ui)",
        description=(
            "Claims the coordinator mutation slot, durably truncates N turns, "
            "and emits ``clear_ui`` so the dashboard re-fetches the truncated "
            "history. Concurrent sends are ordered after the cut; storage failure "
            "returns 503 without changing live history. Gated on ``admin.coordinator``."
        ),
        request_model=RewindRequest,
        response_model=StatusResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/retry",
        "POST",
        "Re-send the last user message on the coordinator for a fresh response",
        description=(
            "Uses one shared worker claim to drop the last response and start the "
            "replacement generation, emitting ``clear_ui``. Another send cannot "
            "enter between those operations. Gated on ``admin.coordinator``."
        ),
        response_model=StatusResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/command",
        "POST",
        "Run a slash command on the coordinator session",
        description=(
            "Runs ``/model`` on the coordinator's worker slot, as ``POST /v1/api/command`` "
            "does on a node; any other command returns 400. A busy session returns 409, "
            "and a command still running after 25 seconds answers ``running``. Gated on "
            "``admin.coordinator``."
        ),
        request_model=CoordinatorCommandRequest,
        response_model=StatusResponse,
        error_codes=[400, 403, 404, 409, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/close",
        "POST",
        "Soft-close the coordinator (unload from memory; storage preserved)",
        description=(
            "Releases the worker thread + UI listeners and marks the row "
            "``state=closed`` in storage.  The row remains queryable (audit "
            "/ history) but cannot be reopened — a closed coordinator is "
            "terminal from the manager's perspective. Returns 409 while an "
            "accepted live conversation row still requires persistence reconciliation; "
            "the coordinator remains loaded and its history journal is retained. "
            "Returns 503 when cancellation cleanup has not yet finished; retrying "
            "close is safe. A coordinator that is not loaded here but whose row is "
            "still live is closed without loading it: ``closed`` is written under the "
            "owner lease, so an open pane's next redial cannot bring it back. A closed or "
            "missing one answers 404, 409 ``workstream_lease_held`` while another console "
            "holds it, and 503 when the close could not be recorded (retrying is safe)."
        ),
        response_model=StatusResponse,
        error_codes=[403, 404, 409, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/events",
        "GET",
        "Subscribe to the coordinator's SSE event stream",
        description=(
            "Server-Sent Events stream carrying ``status``, ``message``, "
            "``tool_call``, ``tool_result``, ``approval``, ``error``, and "
            "the phase-3 ``child_ws_*`` fan-out events. After rendering REST history, "
            "pass its opaque handoff_token once as ?history_token=; it names the exact "
            "accepted conversation-row prefix used for that render. history_resync "
            "closes this stream and requires a fresh history read; numeric replay is "
            "not a substitute. Native Last-Event-ID reconnects take priority. "
            "Pass ?user_turn=1 to receive typed accepted-user events; without it, "
            "those rows use the backward-compatible strong-repair projection. "
            "Pass ?tool_turn=1 to receive final accepted tool rows as typed "
            "tool_result events with accepted=true; without it, accepted tool rows "
            "use the same pre-row strong-repair projection. "
            "A writer's subscription to a coordinator that is not loaded but was live "
            "when its console stopped resumes it first (it takes the owner lease and "
            "announces it to dashboards); a closed coordinator, or a caller with read "
            "scope only, gets 404. A refused resume answers 409 (lease held elsewhere, "
            "wrong node), 503 (history, settings or model unavailable) or 500 with a "
            "correlation id. "
            "Pings every 5s.  "
            "Body is text/event-stream — the response schema is omitted "
            "from the catalog because OpenAPI 3.1 has no first-class SSE "
            "type."
        ),
        query_params=[
            QueryParam(
                "last_event_id",
                "Numeric per-workstream event cursor for manual reconnects.",
                schema_type="integer",
            ),
            QueryParam(
                "history_token",
                "Opaque one-shot token naming the accepted prefix rendered from REST history.",
            ),
            QueryParam(
                "user_turn",
                "Set to 1 to receive typed user_turn events instead of history-repair frames.",
                schema_type="integer",
            ),
            QueryParam(
                "tool_turn",
                "Set to 1 to receive final accepted tool_result projections.",
                schema_type="integer",
            ),
        ],
        error_codes=[403, 404, 409, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/history",
        "GET",
        "Read the coordinator's reconstructed message history",
        description=(
            "Returns the tail of the conversation in OpenAI-like message "
            "format.  Used by the page-load handshake; SSE handles updates "
            "after that. Cold coordinators are rehydrated before history is served, "
            "so every successful response participates in the REST-to-SSE handoff. "
            "Messages are the requested tail "
            "of one authoritative total accepted conversation-row prefix: user, "
            "assistant, tool, and system rows, including projected compaction "
            "checkpoints and "
            "cancellation markers. The opaque handoff_token names the exact prefix "
            "used for the render and is passed once on initial SSE registration. "
            "Admission of a later row changes the token; durable acknowledgement does "
            "not. If the durable prefix cannot be loaded, the endpoint returns 503 "
            "with `History temporarily unavailable`; that response is not authoritative "
            "and supplies no usable handoff token. Bounded by the ``limit`` query "
            "parameter."
        ),
        response_model=WorkstreamHistoryResponse,
        query_params=[
            QueryParam(
                "limit",
                "Max conversation rows to fetch from storage (default 100, max 500).",
                schema_type="integer",
                default=100,
            ),
        ],
        error_codes=[400, 403, 404, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/export",
        "GET",
        "Export the coordinator's conversation as OpenAI messages JSON",
        description=(
            "Returns the coordinator's own conversation as an "
            '``{"messages": [...]}`` OpenAI Chat Completions envelope, '
            "served as a ``<ws_id>.json`` file download. Conversation-only "
            "(children are not bundled over HTTP). Gated on "
            "``admin.coordinator``."
        ),
        error_codes=[400, 403, 404, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/children",
        "GET",
        "List the coordinator's spawned child workstreams",
        description=(
            "Returns interactive child workstreams whose ``parent_ws_id`` "
            "is this coordinator.  Same row shape as the model-facing "
            "``list_workstreams`` tool so the tree UI and the tool agree."
        ),
        response_model=CoordinatorChildrenResponse,
        error_codes=[400, 403, 404, 500, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/tasks",
        "GET",
        "Read the coordinator's task list envelope",
        description=(
            "Returns the ``{version, tasks}`` envelope persisted via the "
            "``tasks`` model tool.  Corrupt envelopes return an empty "
            "list (the tool itself surfaces corruption errors on mutation); "
            "a storage read that fails answers 503."
        ),
        response_model=CoordinatorTasksResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/trust",
        "POST",
        "Toggle trusted-session mode for send_to_workstream",
        description=(
            "When enabled, ``send_to_workstream`` calls that target a "
            "ws_id in the coordinator's own subtree skip the approval "
            "prompt.  Foreign ws_ids continue to require approval — "
            "trust only relaxes the guard for work the orchestrator "
            "itself spawned.  Every auto-approved send still emits a "
            "``coordinator.send.auto_approved`` audit row so the trail "
            "isn't lost.  Gated on both ``admin.coordinator`` AND "
            "``coordinator.trust.send`` so the trust feature is an "
            "explicit opt-in capability separate from ordinary "
            "coordinator administration."
        ),
        request_model=CoordinatorTrustRequest,
        response_model=CoordinatorTrustResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/restrict",
        "POST",
        "Revoke or restore tool access on a live coordinator session",
        description=(
            "``revoke`` adds the named tools to the coordinator's revoked set "
            "without closing the session: the model can keep working on "
            "whatever is already in flight but cannot invoke them again. "
            "``restore`` lifts names from the set.  A body carries exactly "
            "one of the two; idempotent, and revocations union.  Names are "
            "trimmed; a name with whitespace inside, or a case variant of a "
            "tool the session knows, is a 400; a name no tool matches is "
            "applied and listed back in ``unknown_tools``.  A ``restore`` "
            "takes any name that is in the set as it is.  The set is saved "
            "with the workstream and re-applied "
            "whenever the coordinator is loaded again (a console restart, a "
            "close and reopen, a resume).  A revoke takes effect first and is "
            "then saved: if the save fails the answer is 503, the restriction "
            "is active for the running session but will not survive a "
            "rebuild, and ``revoked_tools`` still lists it.  A restore is "
            "saved first: if the save fails the answer is 503 and nothing is "
            "lifted.  Writes ``coordinator.restricted`` with the requested "
            "names, the full post-state and whether the change was saved."
        ),
        request_model=CoordinatorRestrictRequest,
        response_model=CoordinatorRestrictResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/workstreams/{ws_id}/close_all_children",
        "POST",
        "Soft-close every direct child of the coordinator",
        description=(
            "Combines the in-memory child registry with all published children stored under "
            "the same coordinator and owner, without a listing cap. Creating reservations "
            "are excluded. Discovery leaves registry membership unchanged and returns 503 "
            "before any close is sent if the child set cannot be read. Dispatches "
            "``close_workstream`` via the routing proxy for each child under a bounded "
            "(16-concurrency) semaphore. Soft-close only — it does not touch grandchildren. "
            "Returns ``{closed, failed, skipped}`` where ``skipped`` distinguishes already-gone "
            "(404) from dispatch-broken (``failed``). The optional ``reason`` propagates to "
            "every closed child's audit + workstream_config. Writes "
            "``coordinator.closed_all_children`` at the coord level."
        ),
        request_model=CoordinatorCloseAllChildrenRequest,
        response_model=CoordinatorCloseAllChildrenResponse,
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    EndpointSpec(
        "/v1/api/cluster/ws/{ws_id}/detail",
        "GET",
        "Cluster-wide live workstream detail (storage + live block + tail)",
        description=(
            "Aggregates the persisted row, a best-effort live block from "
            "the owning node (or the in-process coordinator manager for "
            '``kind="coordinator"`` rows), and the tail of the message '
            "history.  Gated on the ``admin.cluster.inspect`` permission "
            "(granted to ``builtin-admin`` via migration 040; revoke or "
            "reassign to a custom role for tighter control).  A workstream "
            "attached to a *private* project stays confidential to its "
            "members: a permitted caller who isn't its owner / creator / "
            "project member gets a 404 (same masking as an unknown id).  "
            "``live`` is null on node unreachability / 5xx so callers can "
            "degrade gracefully."
        ),
        response_model=ClusterWsDetailResponse,
        query_params=[
            QueryParam(
                "message_limit",
                "Max conversation rows in the tail (default 20, clamped to 200).",
                schema_type="integer",
                default=20,
            ),
        ],
        error_codes=[400, 403, 404, 503],
        tags=["Coordinator"],
    ),
    # --- Observability ---
    EndpointSpec(
        "/health",
        "GET",
        "Console health check",
        response_model=ConsoleHealthResponse,
        tags=["Observability"],
    ),
]

_ALL_MODELS: list[type[BaseModel]] = [
    ErrorResponse,
    StatusResponse,
    DeleteSettingResponse,
    AuthLoginRequest,
    AuthLoginResponse,
    AuthRefreshResponse,
    AuthSetupRequest,
    AuthSetupResponse,
    AuthStatusResponse,
    CreateUserRequest,
    UserInfo,
    ListUsersResponse,
    CreateTokenRequest,
    CreateTokenResponse,
    ListTokensResponse,
    ChannelUserInfo,
    CreateChannelUserRequest,
    ListChannelUsersResponse,
    ClusterOverviewResponse,
    ClusterNodesResponse,
    ClusterWorkstreamsResponse,
    NodeDetailResponse,
    ClusterSnapshotResponse,
    ClusterWsDetailResponse,
    ConsoleCreateWsRequest,
    ConsoleCreateWsResponse,
    ConsoleHealthResponse,
    CoordinatorApproveRequest,
    CoordinatorCommandRequest,
    ApproveRequest,
    ApproveResponse,
    CancelRequest,
    CancelResponse,
    CloseWorkstreamRequest,
    CommandRequest,
    DequeueRequest,
    SendRequest,
    SendResponse,
    CoordinatorChildInfo,
    CoordinatorChildrenResponse,
    CoordinatorCloseAllChildrenRequest,
    CoordinatorCloseAllChildrenResponse,
    CoordinatorCreateRequest,
    CoordinatorCreateResponse,
    CoordinatorOpenResponse,
    CoordinatorRestrictRequest,
    CoordinatorRestrictResponse,
    CoordinatorSendRequest,
    CoordinatorSendResponse,
    CoordinatorTaskInfo,
    CoordinatorTasksResponse,
    CoordinatorTrustRequest,
    CoordinatorTrustResponse,
    CreateScheduleRequest,
    UpdateScheduleRequest,
    ScheduleInfo,
    ListSchedulesResponse,
    ListScheduleRunsResponse,
    RoleInfo,
    CreateRoleRequest,
    UpdateRoleRequest,
    ListRolesResponse,
    AssignRoleRequest,
    UserRoleInfo,
    ListUserRolesResponse,
    OrgInfo,
    UpdateOrgRequest,
    ListOrgsResponse,
    ToolPolicyInfo,
    CreateToolPolicyRequest,
    UpdateToolPolicyRequest,
    ListToolPoliciesResponse,
    UsageBreakdownItem,
    UsageResponse,
    AuditEventInfo,
    ListAuditEventsResponse,
    VerdictInfo,
    ListVerdictsResponse,
    OutputAssessmentInfo,
    ListOutputAssessmentsResponse,
    AdminMemoryInfo,
    ListAdminMemoriesResponse,
    SettingInfo,
    ListSettingsResponse,
    SettingSchemaInfo,
    ListSettingSchemaResponse,
    UpdateSettingRequest,
    McpServerDetail,
    CreateMcpServerRequest,
    UpdateMcpServerRequest,
    ListMcpServersResponse,
    ImportMcpConfigRequest,
    ImportMcpConfigResponse,
    McpReloadResponse,
    McpConnectionTestRequest,
    McpConnectionTestResponse,
    ModelDefinitionInfo,
    ModelDefinitionWriteResponse,
    CreateModelDefinitionRequest,
    UpdateModelDefinitionRequest,
    ListModelDefinitionsResponse,
    ModelAuthConstraintsResponse,
    PersonaInfo,
    CreatePersonaRequest,
    UpdatePersonaRequest,
    ListPersonasResponse,
    ModelReloadResponse,
    DeleteModelDefinitionResponse,
    DetectModelRequest,
    DetectModelResponse,
    CalibrateModelResponse,
    ModelCapabilitiesResponse,
    KnownModelsResponse,
    AvailableModelInfo,
    ListAvailableModelsResponse,
    RegistrySearchResponse,
    RegistryInstallRequest,
    SkillDiscoverResponse,
    SkillInstallRequest,
    SkillInstallResponse,
    SkillInfo,
    SkillVersionInfo,
    ParseSkillRequest,
    ParseSkillResponse,
    CreateSkillRequest,
    UpdateSkillRequest,
    ListSkillsResponse,
    ListSkillVersionsResponse,
    SkillResourceInfo,
    CreateSkillResourceRequest,
    ListSkillResourcesResponse,
    RouteResponse,
    RouteLiveResponse,
    RouteCreateRequest,
    RouteCreateResponse,
    SkillSummary,
    ListSkillSummaryResponse,
    WorkstreamDetailResponse,
    WorkstreamHistoryResponse,
]


def build_console_spec() -> dict[str, Any]:
    """Build the OpenAPI spec for the turnstone console."""
    return build_openapi(
        title="turnstone Console API",
        description="Cluster-wide visibility and control across all turnstone nodes.",
        endpoints=CONSOLE_ENDPOINTS,
        models=_ALL_MODELS,
    )
