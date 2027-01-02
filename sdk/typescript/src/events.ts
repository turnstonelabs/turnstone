import type {
  ClusterOverviewResponse,
  ClusterSnapshotNode,
  ConversationPersistenceState,
  RunningSubAgentInfo,
} from "./types.js";

// ---------------------------------------------------------------------------
// Server SSE events
// ---------------------------------------------------------------------------

export interface ConnectedEvent {
  type: "connected";
  model: string;
  model_alias: string;
  skip_permissions: boolean;
}

export interface HistoryEvent {
  type: "history";
  /**
   * Per-message dicts the frontend consumes directly. Notable optional keys:
   * - `role`: "user" | "assistant" | "tool" | "system"
   * - `content`: string for text turns, list for image/document parts
   * - `tool_calls`: assistant turns — list of `{id, name, arguments, verdict?, output_assessment?}`
   * - `tool_call_id`: tool turns — id of the originating call
   * - `source`: the operator-context kind on a `system` turn (`output_guard` /
   *   `user_interjection` / `tool_error` / ...), or `system_nudge` on a
   *   wake-driven empty user turn
   * - `meta`: structured per-kind fields on an operator-context `system` turn
   *   (e.g. `watch_triggered`'s `{watch_name, command, poll_count, max_polls,
   *   is_final}`) so the renderer can rebuild per-kind UI (the watch-result
   *   card); absent for kinds with no structured data
   * - `attachments`: per-attachment metadata `{kind, filename, mime_type}`
   * - `reasoning`: concatenated reasoning text for assistant turns that
   *   round-tripped a thinking-block lane (Anthropic-with-thinking today;
   *   OpenAI Responses + Gemini in later phases). Present only when the
   *   active model's `surface_persisted_reasoning` flag is true.
   */
  messages: Array<Record<string, unknown>>;
}

/**
 * The REST history rendered by the caller no longer names the live accepted
 * row prefix. Stop this stream, refetch and render history, then open a new
 * stream with its cursor and one-shot token. The SDK does not do this
 * automatically.
 */
export interface HistoryResyncEvent {
  type: "history_resync";
  /** Present on registration-time handoff mismatches; implied by a scoped stream. */
  ws_id?: string;
  reason: string;
}

/** One accepted user row, projected live to every workstream consumer. */
export interface UserTurnEvent {
  type: "user_turn";
  ws_id?: string;
  content: string;
  attachments?: Array<{
    attachment_id: string;
    kind: string;
    filename: string;
    mime_type: string;
  }>;
  sender?: string;
  source?: string;
  /** Optimistic-browser correlation only; not delivery idempotency. */
  client_send_ids: string[];
  _event_id?: number;
}

export interface ThinkingStartEvent {
  type: "thinking_start";
}

export interface ThinkingStopEvent {
  type: "thinking_stop";
}

export interface ContentEvent {
  type: "content";
  text: string;
}

export interface ReasoningEvent {
  type: "reasoning";
  text: string;
}

export interface StreamEndEvent {
  type: "stream_end";
}

/** One-shot replay of the in-progress turn's content + reasoning emitted
 *  by the events SSE handler when a fresh subscriber connects mid-stream. */
export interface InProgressSnapshotEvent {
  type: "in_progress_snapshot";
  content: string;
  reasoning: string;
}

/** Latest prompt usage for one running task agent. Fresh/truncated streams
 *  replay one reading per active parent through this same event shape. A
 *  ToolResultEvent with a matching call_id is the terminal signal. */
export interface AgentContextEvent {
  type: "agent_context";
  ws_id?: string;
  parent_call_id: string;
  prompt_tokens: number;
  context_window: number;
  /** The sub-agent right below this workstream that the event comes from; absent on its own. */
  agent_ws_id?: string;
}

export interface StateChangeEvent {
  type: "state_change";
  state: "idle" | "thinking" | "running" | "attention" | "evaluation" | "error";
}

export interface ToolInfoEvent {
  type: "tool_info";
  items: Array<Record<string, unknown>>;
  /** The sub-agent right below this workstream that the event comes from; absent on its own. */
  agent_ws_id?: string;
}

/** One approval CYCLE awaiting the operator.  Several can be outstanding
 *  at once (parallel task agents each gate their own tool calls) — key
 *  prompt UI by `cycle_id` and echo it back on the approve POST.
 *
 *  `cycle_id` is optional because it was added in 1.7: a pre-1.7 server
 *  omits it on the wire, so a current SDK talking to an older node sees
 *  `undefined`.  Resolve those the legacy way (no selector → oldest
 *  cycle). A current server always sends it. */
export interface ApproveRequestEvent {
  type: "approve_request";
  cycle_id?: string;
  items: Array<Record<string, unknown>>;
  judge_pending?: boolean;
  /** The sub-agent right below this workstream that asks, or through which one further down
   *  does.  Each item then has a `step_call_id`, the call that runs the one who asks. */
  agent_ws_id?: string;
  /** The start of its task, if a sub-agent asks, even one further down
   *  than `agent_ws_id`. */
  asked_by?: string;
}

/** A specific approval cycle resolved; `cycle_id`/`call_ids` identify
 *  which prompt to dismiss.
 *
 *  Both are optional for the same reason as `ApproveRequestEvent.cycle_id`
 *  — a pre-1.7 server emits neither, so a bare "something resolved"
 *  dismisses the sole tracked prompt (the legacy fallback the UI and
 *  channel adapters keep). A current server always sends both. */
export interface ApprovalResolvedEvent {
  type: "approval_resolved";
  approved: boolean;
  feedback: string;
  always?: boolean;
  cycle_id?: string;
  call_ids?: string[];
  /** The sub-agent right below this workstream that the event comes from; absent on its own. */
  agent_ws_id?: string;
}

export interface ToolResultEvent {
  type: "tool_result";
  call_id: string;
  name: string;
  output: string;
  is_error?: boolean;
  preview?: Record<string, unknown>;
  /** True only for the final guarded row accepted into conversation history. */
  accepted?: boolean;
  effect_status?: string;
  /** Monotonic accepted-row identity; present for projection-capable clients. */
  _event_id?: number;
  /** The sub-agent whose step this is, or, on the accepted row of the call that
   *  ran one, that sub-agent. */
  agent_ws_id?: string;
}

export interface ToolOutputChunkEvent {
  type: "tool_output_chunk";
  call_id: string;
  chunk: string;
  /** The sub-agent right below this workstream that the event comes from; absent on its own. */
  agent_ws_id?: string;
}

export interface StatusEvent {
  type: "status";
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  context_window: number;
  pct: number;
  effort: string;
  cache_creation_tokens?: number;
  cache_read_tokens?: number;
  tool_calls_this_turn?: number;
  turn_count?: number;
}

export interface InfoEvent {
  type: "info";
  message: string;
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export interface BusyErrorEvent {
  type: "busy_error";
  message: string;
}

export interface ClearUiEvent {
  type: "clear_ui";
}

export interface CancelledEvent {
  type: "cancelled";
}

/**
 * Context-compaction lifecycle. `start` carries `trigger` ("manual"/"auto";
 * auto adds `where` + `pct`); `progress` carries chunked-summarization
 * `part`/`total`/`depth` or `warning: "summary_truncated"`; `end`
 * carries `ok` plus either `before_tokens`/`after_tokens`/`summary` or the
 * failure `reason`/`message`. `target: "workstream"` owns the transcript and
 * durable marker. `target: "task_agent"` carries `parent_call_id`, is
 * transient nested progress, and omits its private `summary` on success.
 * Events without a target are workstream events because that was the only
 * compaction scope before targeted events existed.
 */
export interface CompactionEvent {
  type: "compaction";
  phase: "start" | "progress" | "end";
  target?: "workstream" | "task_agent";
  /** Present when target is `task_agent`; keys the nested task card. */
  parent_call_id?: string;
  /** The sub-agent right below this workstream that the event comes from; absent on its own. */
  agent_ws_id?: string;
  /** Correlates every event of one compaction attempt. */
  compaction_id?: number;
  /**
   * End events only: true marks a force-abandoned compaction retiring
   * after a successor generation took over — skip failure notices for
   * those (an OK end's result still stands; the history swap happened).
   */
  superseded?: boolean;
  /**
   * Failed ends only: the emitter-computed display verdict — show
   * `message` only when true. Workstream errors use their paired typed error;
   * task-agent errors use this targeted notice instead.
   */
  notice?: boolean;
  /** Present on start and on every end (ok or failed). */
  trigger?: "manual" | "auto";
  where?: string;
  pct?: number;
  part?: number;
  total?: number;
  depth?: number;
  /** Legacy field; current progress events do not emit it. */
  retry_in?: number;
  /** Legacy field; current progress events do not emit it. */
  error?: string;
  warning?: string;
  ok?: boolean;
  reason?: string;
  message?: string;
  before_tokens?: number;
  after_tokens?: number;
  summary?: string;
}

// Global events

export interface WsStateEvent {
  type: "ws_state";
  ws_id: string;
  state: string;
  tokens: number;
  context_ratio: number;
  activity: string;
  activity_state: string;
  /** Defaults to `healthy` when omitted by an older node. */
  persistence_state?: ConversationPersistenceState;
  /** Full assistant response text — populated on idle transitions only. */
  content?: string;
}

export interface WsActivityEvent {
  type: "ws_activity";
  ws_id: string;
  activity: string;
  activity_state: string;
}

export interface WsRenameEvent {
  type: "ws_rename";
  ws_id: string;
  name: string;
}

export interface WsClosedEvent {
  type: "ws_closed";
  ws_id: string;
  name?: string;
}

/** This node let go of the workstream (taken over, or its lease lapsed): drop it here only. */
export interface WsUnloadedEvent {
  type: "ws_unloaded";
  ws_id: string;
}

/**
 * The sub-agents at work below a conversation changed: the whole list. A `ws_state` with `idle`
 * or `error` empties it too.
 */
export interface WsSubAgentsEvent {
  type: "ws_sub_agents";
  ws_id: string;
  running_sub_agents: RunningSubAgentInfo[];
}

/** Discriminated union of all server SSE event types. */
export type ServerEvent =
  | ConnectedEvent
  | HistoryEvent
  | HistoryResyncEvent
  | UserTurnEvent
  | ThinkingStartEvent
  | ThinkingStopEvent
  | ContentEvent
  | ReasoningEvent
  | StreamEndEvent
  | InProgressSnapshotEvent
  | AgentContextEvent
  | StateChangeEvent
  | ToolInfoEvent
  | ApproveRequestEvent
  | ApprovalResolvedEvent
  | ToolResultEvent
  | ToolOutputChunkEvent
  | StatusEvent
  | InfoEvent
  | ErrorEvent
  | BusyErrorEvent
  | ClearUiEvent
  | CancelledEvent
  | CompactionEvent
  | WsStateEvent
  | WsActivityEvent
  | WsRenameEvent
  | WsClosedEvent
  | WsUnloadedEvent
  | WsSubAgentsEvent;

// ---------------------------------------------------------------------------
// Console cluster SSE events
// ---------------------------------------------------------------------------

export interface NodeJoinedEvent {
  type: "node_joined";
  node_id: string;
}

export interface NodeLostEvent {
  type: "node_lost";
  node_id: string;
}

/** A node's health, reachability or version changed: its snapshot entry, minus workstreams. */
export type NodeUpdatedEvent = Omit<ClusterSnapshotNode, "workstreams"> & {
  type: "node_updated";
};

export interface ClusterStateEvent {
  type: "cluster_state";
  ws_id: string;
  node_id: string;
  state: string;
  tokens: number;
  context_ratio: number;
  activity: string;
  activity_state: string;
  /** Defaults to `healthy` when omitted by an older node. */
  persistence_state?: ConversationPersistenceState;
}

export interface ClusterWsCreatedEvent {
  type: "ws_created";
  ws_id: string;
  node_id: string;
  name: string;
  /** Defaults to `healthy` when omitted by an older node. */
  persistence_state?: ConversationPersistenceState;
}

export interface ClusterWsClosedEvent {
  type: "ws_closed";
  ws_id: string;
}

/** A node let go of the workstream (taken over, or its lease lapsed): drop it there only. */
export interface ClusterWsUnloadedEvent {
  type: "ws_unloaded";
  ws_id: string;
  node_id: string;
}

export interface ClusterWsRenameEvent {
  type: "ws_rename";
  ws_id: string;
  name: string;
}

/**
 * The sub-agents at work below a conversation changed: the whole list. A `cluster_state` with
 * `idle` or `error` empties it too.
 */
export interface ClusterWsSubAgentsEvent {
  type: "ws_sub_agents";
  ws_id: string;
  node_id: string;
  running_sub_agents: RunningSubAgentInfo[];
}

export interface ClusterSnapshotEvent {
  type: "snapshot";
  nodes: ClusterSnapshotNode[];
  overview: ClusterOverviewResponse;
  timestamp: number;
}

/** Discriminated union of all console cluster SSE event types. */
export type ClusterEvent =
  | NodeJoinedEvent
  | NodeLostEvent
  | NodeUpdatedEvent
  | ClusterStateEvent
  | ClusterWsCreatedEvent
  | ClusterWsClosedEvent
  | ClusterWsUnloadedEvent
  | ClusterWsRenameEvent
  | ClusterWsSubAgentsEvent
  | ClusterSnapshotEvent;

// ---------------------------------------------------------------------------
// Type guards
// ---------------------------------------------------------------------------

export function isContentEvent(e: ServerEvent): e is ContentEvent {
  return e.type === "content";
}

export function isReasoningEvent(e: ServerEvent): e is ReasoningEvent {
  return e.type === "reasoning";
}

export function isErrorEvent(e: ServerEvent): e is ErrorEvent {
  return e.type === "error";
}

export function isStreamEndEvent(e: ServerEvent): e is StreamEndEvent {
  return e.type === "stream_end";
}

export function isInProgressSnapshotEvent(
  e: ServerEvent,
): e is InProgressSnapshotEvent {
  return e.type === "in_progress_snapshot";
}

export function isAgentContextEvent(e: ServerEvent): e is AgentContextEvent {
  return e.type === "agent_context";
}

export function isStateChangeEvent(e: ServerEvent): e is StateChangeEvent {
  return e.type === "state_change";
}

export function isToolResultEvent(e: ServerEvent): e is ToolResultEvent {
  return e.type === "tool_result";
}

export function isWsStateEvent(e: ServerEvent): e is WsStateEvent {
  return e.type === "ws_state";
}

export function isApproveRequestEvent(
  e: ServerEvent,
): e is ApproveRequestEvent {
  return e.type === "approve_request";
}

export function isApprovalResolvedEvent(
  e: ServerEvent,
): e is ApprovalResolvedEvent {
  return e.type === "approval_resolved";
}

export function isCancelledEvent(e: ServerEvent): e is CancelledEvent {
  return e.type === "cancelled";
}

export function isHistoryResyncEvent(
  e: ServerEvent,
): e is HistoryResyncEvent {
  return e.type === "history_resync";
}

export function isUserTurnEvent(e: ServerEvent): e is UserTurnEvent {
  return e.type === "user_turn";
}
