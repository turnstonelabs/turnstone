import { BaseClient, type ClientOptions } from "./base.js";
import type { ServerEvent } from "./events.js";
import { normalizeMemoryDescription } from "./memory_description.js";
import type {
  AttachmentContent,
  AttachmentUpload,
  ApproveResponse,
  AuthLoginResponse,
  AuthSetupResponse,
  AuthStatusResponse,
  CancelResponse,
  CreateWorkstreamRequest,
  CreateWorkstreamResponse,
  DashboardResponse,
  DeleteMemoryOptions,
  GetMemoryOptions,
  HealthResponse,
  ListAttachmentsResponse,
  ListMemoriesOptions,
  ListMemoriesResponse,
  ListSavedWorkstreamsOptions,
  ListSavedWorkstreamsResponse,
  ListWorkstreamsResponse,
  MemoryInfo,
  MemorySummary,
  SaveMemoryRequest,
  SearchMemoriesRequest,
  SendAndWaitOptions,
  SendResponse,
  SkillSummary,
  StatusResponse,
  StreamEventsOptions,
  TurnResult,
  UploadAttachmentResponse,
  WorkstreamHistoryResponse,
} from "./types.js";

function generateWsId(): string {
  // 16 bytes => 32 hex chars; matches `secrets.token_hex(16)` server-side.
  const buf = new Uint8Array(16);
  crypto.getRandomValues(buf);
  return Array.from(buf, (b) => b.toString(16).padStart(2, "0")).join("");
}

function attachmentToBlob(att: AttachmentUpload): Blob {
  if (att.data instanceof Blob) {
    return att.mimeType
      ? new Blob([att.data], { type: att.mimeType })
      : att.data;
  }
  // Copy bytes into a fresh ArrayBuffer-backed Uint8Array. The Blob
  // BlobPart type rejects ArrayBufferLike views (could be backed by
  // SharedArrayBuffer); a freshly allocated buffer is plainly ArrayBuffer.
  const src = att.data;
  const fresh = new Uint8Array(new ArrayBuffer(src.byteLength));
  fresh.set(src);
  return new Blob([fresh], {
    type: att.mimeType ?? "application/octet-stream",
  });
}

/** Async client for the turnstone server API. */
export class TurnstoneServer extends BaseClient {
  constructor(options: ClientOptions) {
    super(options);
  }

  // -- Workstream management ------------------------------------------------

  async listWorkstreams(): Promise<ListWorkstreamsResponse> {
    return this.request("GET", "/v1/api/workstreams");
  }

  async dashboard(): Promise<DashboardResponse> {
    return this.request("GET", "/v1/api/dashboard");
  }

  async createWorkstream(
    opts?: CreateWorkstreamRequest,
  ): Promise<CreateWorkstreamResponse> {
    const attachments = opts?.attachments;
    if (attachments && attachments.length > 0) {
      // Multipart variant: pre-generate ws_id so cluster routers can
      // hash to the owning node before this body lands. Server accepts
      // either a server-generated id (when meta.ws_id is empty) or the
      // caller-supplied one.
      const meta: Record<string, unknown> = { ...opts };
      delete (meta as { attachments?: unknown }).attachments;
      if (!meta.ws_id) {
        meta.ws_id = generateWsId();
      }
      const form = new FormData();
      form.append("meta", JSON.stringify(meta));
      for (const att of attachments) {
        form.append("file", attachmentToBlob(att), att.filename);
      }
      return this.request("POST", "/v1/api/workstreams/new", { form });
    }
    return this.request("POST", "/v1/api/workstreams/new", {
      json: opts ?? {},
    });
  }

  async closeWorkstream(
    wsId: string,
    opts?: { reason?: string },
  ): Promise<StatusResponse> {
    const body: Record<string, unknown> = {};
    if (opts?.reason !== undefined) body.reason = opts.reason;
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/close`,
      { json: body },
    );
  }

  // -- Chat interaction -----------------------------------------------------

  async send(
    message: string,
    wsId: string,
    opts?: { attachmentIds?: string[]; clientSendId?: string },
  ): Promise<SendResponse> {
    const body: Record<string, unknown> = { message };
    if (opts?.attachmentIds !== undefined) {
      body.attachment_ids = opts.attachmentIds;
    }
    if (opts?.clientSendId !== undefined) {
      body.client_send_id = opts.clientSendId;
    }
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/send`,
      { json: body },
    );
  }

  // -- Attachments ----------------------------------------------------------

  async uploadAttachment(
    wsId: string,
    file: AttachmentUpload,
  ): Promise<UploadAttachmentResponse> {
    const form = new FormData();
    form.append("file", attachmentToBlob(file), file.filename);
    return this.request("POST", `/v1/api/workstreams/${wsId}/attachments`, {
      form,
    });
  }

  async listAttachments(wsId: string): Promise<ListAttachmentsResponse> {
    return this.request("GET", `/v1/api/workstreams/${wsId}/attachments`);
  }

  async getAttachmentContent(
    wsId: string,
    attachmentId: string,
  ): Promise<AttachmentContent> {
    return this.requestBytes(
      "GET",
      `/v1/api/workstreams/${wsId}/attachments/${attachmentId}/content`,
    );
  }

  async deleteAttachment(
    wsId: string,
    attachmentId: string,
  ): Promise<StatusResponse> {
    return this.request(
      "DELETE",
      `/v1/api/workstreams/${wsId}/attachments/${attachmentId}`,
    );
  }

  async approve(opts: {
    wsId: string;
    approved?: boolean;
    feedback?: string | null;
    always?: boolean;
    /** Resolve exactly this approval cycle (from ApproveRequestEvent.cycle_id).
     *  Omitting it resolves the OLDEST live cycle — ambiguous when parallel
     *  task agents have several prompts outstanding, so pass it whenever the
     *  triggering event is known. */
    cycleId?: string;
    /** Alternative selector: any call_id inside the target cycle. */
    callId?: string;
  }): Promise<ApproveResponse> {
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(opts.wsId)}/approve`,
      {
        json: {
          approved: opts.approved ?? true,
          feedback: opts.feedback,
          always: opts.always,
          cycle_id: opts.cycleId,
          call_id: opts.callId,
        },
      },
    );
  }

  async command(opts: {
    wsId: string;
    command: string;
  }): Promise<StatusResponse> {
    return this.request("POST", "/v1/api/command", {
      json: { ws_id: opts.wsId, command: opts.command },
    });
  }

  async cancel(
    wsId: string,
    opts?: { force?: boolean },
  ): Promise<CancelResponse> {
    const body: Record<string, unknown> = {};
    if (opts?.force) body.force = true;
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/cancel`,
      { json: body },
    );
  }

  /** Drop the last `turns` conversation turns. Emits a `clear_ui` event. */
  async rewind(wsId: string, turns: number): Promise<StatusResponse> {
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/rewind`,
      { json: { turns } },
    );
  }

  /** Drop the last response and re-send the last user message. */
  async retry(wsId: string): Promise<StatusResponse> {
    return this.request(
      "POST",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/retry`,
      { json: {} },
    );
  }

  // -- History ---------------------------------------------------------------

  /**
   * Return the requested tail of the authoritative total accepted row prefix.
   * A 503 is non-authoritative and must not replace an existing transcript.
   */
  async getHistory(
    wsId: string,
    opts?: { limit?: number },
  ): Promise<WorkstreamHistoryResponse> {
    return this.request(
      "GET",
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/history`,
      { params: { limit: opts?.limit ?? 100 } },
    );
  }

  // -- Streaming ------------------------------------------------------------

  /**
   * Open one caller-managed event stream. Pass history hints only after fully
   * rendering the corresponding `getHistory()` response. On `history_resync`,
   * stop this iterator, refetch and render history, then open a new stream with
   * the new hints. No automatic reconnect or transcript repair is performed.
   */
  async *streamEvents(
    wsId: string,
    opts?: StreamEventsOptions,
  ): AsyncIterableIterator<ServerEvent> {
    const params: Record<string, string | number> = { user_turn: 1 };
    if (opts?.lastEventId !== undefined) {
      params.last_event_id = opts.lastEventId;
    }
    if (opts?.historyToken) {
      params.history_token = opts.historyToken;
    }
    yield* this.streamSSE<ServerEvent>(
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/events`,
      params,
    );
  }

  async *streamGlobalEvents(): AsyncIterableIterator<ServerEvent> {
    yield* this.streamSSE<ServerEvent>("/v1/api/events/global");
  }

  // -- High-level convenience -----------------------------------------------

  /**
   * Send a message and wait until its turn is over: from the event that brings
   * the message into the conversation until the workstream next goes idle, fails
   * or goes on to another message, or the timeout expires. If the turn is
   * stopped or the event stream ends first, `errors` says so.
   */
  async sendAndWait(
    message: string,
    wsId: string,
    opts?: SendAndWaitOptions,
  ): Promise<TurnResult> {
    const result: TurnResult = {
      wsId,
      contentParts: [],
      reasoningParts: [],
      toolResults: [],
      errors: [],
      timedOut: false,
      get content() {
        return this.contentParts.join("");
      },
      get reasoning() {
        return this.reasoningParts.join("");
      },
      get ok() {
        return !this.timedOut && this.errors.length === 0;
      },
    };

    const timeoutMs = opts?.timeout ?? 600_000;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const clientSendId = generateWsId();
    let sent = false;
    let begun = false;
    let overtaken = false;
    let stopped = false;
    let answered = false;
    let over = false;
    let kept = [0, 0];
    let state = "";

    const stream = this.streamSSE<ServerEvent>(
      `/v1/api/workstreams/${encodeURIComponent(wsId)}/events`,
      { user_turn: 1 },
      controller.signal,
    );
    async function* events() {
      try {
        yield* stream;
      } catch (err) {
        // A connection that breaks later ends the events like a closed one.
        if (!sent || controller.signal.aborted) throw err;
      }
    }

    try {
      for await (const event of events()) {
        opts?.onEvent?.(event);

        if (!sent) {
          // The stream is open, so nothing of the turn can be missed.
          const { status } = await this.send(message, wsId, { clientSendId });
          sent = true;
          if (status !== "ok" && status !== "queued") {
            result.errors.push(`The message was not taken: ${status}`);
            return result;
          }
        }
        if (!begun) {
          // The message enters as a user turn, or between two steps of a
          // running one.
          const { client_send_ids: ids, meta } = event as {
            client_send_ids?: string[];
            meta?: { client_send_id?: string } | null;
          };
          begun =
            ids?.includes(clientSendId) || meta?.client_send_id === clientSendId;
          continue;
        }

        if (["content", "reasoning", "stream_end"].includes(event.type)) {
          if (over) {
            // The node asked again, and only the last attempt at a step counts.
            result.contentParts.length = kept[0];
            result.reasoningParts.length = kept[1];
          }
          over = event.type === "stream_end";
        }

        switch (event.type) {
          case "content":
            result.contentParts.push(event.text);
            break;
          case "reasoning":
            result.reasoningParts.push(event.text);
            break;
          case "tool_result":
            result.toolResults.push({
              name: event.name,
              output: event.output,
            });
            break;
          case "error":
            result.errors.push(event.message);
            break;
          case "info":
            // Precedes a stopped turn's idle state. "cancelled" can come after
            // it.
            stopped ||= event.message === "[Generation cancelled]";
            break;
          case "user_turn":
            // No tool ran since the model began, so the answer was complete and
            // the run goes on to a message that waited. The next state says how
            // the turn ended.
            overtaken = state === "thinking" && !event.source;
            break;
          case "stream_end":
          case "thinking_stop":
            // A model call that finishes sends both, one stopped by force only
            // the first.
            answered = event.type === "thinking_stop";
            break;
          case "state_change":
            // The answer is complete only if the model finished and had the
            // last word.
            stopped ||=
              event.state === "idle" && !(answered && state === "thinking");
            state = event.state;
            kept = [result.contentParts.length, result.reasoningParts.length];
            if (overtaken || state === "idle" || state === "error") {
              if (stopped) {
                result.errors.push(
                  "The turn stopped early; its answer may be incomplete",
                );
              }
              return result;
            }
            break;
        }
      }
      result.errors.push(
        sent
          ? "The event stream ended before the turn did; read the answer from the history"
          : "The event stream ended before the message was sent",
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        result.timedOut = true;
      } else {
        throw err;
      }
    } finally {
      clearTimeout(timer);
      controller.abort();
    }

    return result;
  }

  // -- Saved workstreams ----------------------------------------------------

  async listSavedWorkstreams(
    opts?: ListSavedWorkstreamsOptions,
  ): Promise<ListSavedWorkstreamsResponse> {
    const params: Record<string, string | number> = {};
    if (opts?.limit !== undefined) params.limit = opts.limit;
    if (opts?.offset) params.offset = opts.offset;
    if (opts?.search) params.q = opts.search;
    if (opts?.sort) params.sort = opts.sort;
    if (opts?.order) params.order = opts.order;
    if (opts?.parent !== undefined) params.parent = opts.parent;
    return this.request("GET", "/v1/api/workstreams/saved", { params });
  }

  // -- Skills -----------------------------------------------------------------

  async listSkills(): Promise<SkillSummary[]> {
    const resp = await this.request<{ skills: SkillSummary[] }>(
      "GET",
      "/v1/api/skills",
    );
    return resp.skills;
  }

  // -- Memories -------------------------------------------------------------

  async listMemories(
    opts?: ListMemoriesOptions,
  ): Promise<ListMemoriesResponse> {
    const params: Record<string, string | number> = {};
    if (opts?.type) params.type = opts.type;
    if (opts?.scope) params.scope = opts.scope;
    if (opts?.scope_id) params.scope_id = opts.scope_id;
    if (opts?.limit !== undefined) params.limit = opts.limit;
    return this.request("GET", "/v1/api/memories", { params });
  }

  async saveMemory(opts: SaveMemoryRequest): Promise<MemorySummary> {
    const description = normalizeMemoryDescription(opts.description);
    return this.request("POST", "/v1/api/memories", {
      json: { ...opts, description },
    });
  }

  async searchMemories(
    opts: SearchMemoriesRequest,
  ): Promise<ListMemoriesResponse> {
    return this.request("POST", "/v1/api/memories/search", { json: opts });
  }

  async getMemory(
    name: string,
    opts?: GetMemoryOptions,
  ): Promise<MemoryInfo> {
    const params: Record<string, string> = {};
    if (opts?.scope) params.scope = opts.scope;
    if (opts?.scope_id) params.scope_id = opts.scope_id;
    return this.request("GET", `/v1/api/memories/${encodeURIComponent(name)}`, { params });
  }

  async deleteMemory(
    name: string,
    opts?: DeleteMemoryOptions,
  ): Promise<StatusResponse> {
    const params: Record<string, string> = {};
    if (opts?.scope) params.scope = opts.scope;
    if (opts?.scope_id) params.scope_id = opts.scope_id;
    return this.request("DELETE", `/v1/api/memories/${encodeURIComponent(name)}`, { params });
  }

  // -- Auth -----------------------------------------------------------------

  async login(opts: {
    token?: string;
    username?: string;
    password?: string;
  }): Promise<AuthLoginResponse> {
    const body =
      opts.username && opts.password
        ? { username: opts.username, password: opts.password }
        : { token: opts.token ?? "" };
    return this.request("POST", "/v1/api/auth/login", { json: body });
  }

  async authStatus(): Promise<AuthStatusResponse> {
    return this.request("GET", "/v1/api/auth/status");
  }

  async setup(opts: {
    username: string;
    displayName: string;
    password: string;
  }): Promise<AuthSetupResponse> {
    return this.request("POST", "/v1/api/auth/setup", {
      json: {
        username: opts.username,
        display_name: opts.displayName,
        password: opts.password,
      },
    });
  }

  async logout(): Promise<StatusResponse> {
    return this.request("POST", "/v1/api/auth/logout");
  }

  // -- Health ---------------------------------------------------------------

  async health(): Promise<HealthResponse> {
    return this.request("GET", "/health");
  }
}
