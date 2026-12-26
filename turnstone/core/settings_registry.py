"""Settings registry — code-defined catalog of database-storable configuration settings.

Every setting that can be stored in the ``system_settings`` table must
have an entry here.  Unknown keys are rejected at the API boundary.
Bootstrap settings (database, auth, server/console bind) are
excluded — they are needed before storage is available.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SettingDef:
    """Definition of a single configuration setting."""

    key: str  # dotted path: "memory.relevance_k"
    type: str  # "int" | "float" | "str" | "bool"
    default: Any
    description: str
    section: str  # TOML section name
    is_secret: bool = False
    min_value: float | None = None
    max_value: float | None = None
    choices: list[str] | None = field(default=None, hash=False)
    restart_required: bool = False
    help: str = ""  # plain-English explanation for non-experts
    reference_url: str = ""  # link to arXiv, docs, or provider reference
    strict_int: bool = False  # reject bool/float/non-canonical strings before int coercion


# Default auto-compaction trigger as a fraction of the context window.  Shared
# with the ChatSession constructor (default + sub-0.1 coercion fallback) so the
# "invalid → default" behavior cannot drift between the registry and the engine.
DEFAULT_AUTO_COMPACT_PCT = 0.8

# A human approval is an operator-owned wait, not an execution deadline. Zero
# disables passive timeout denial; cancel/close still wakes every pending gate.
# Shared with ChatSession so the registry default and the value stamped onto
# approval batches cannot drift.
DEFAULT_APPROVAL_TIMEOUT_SECONDS = 0

# The largest tool-result cap any surface may request. ``turnstone.core.session``
# sizes its streaming executors' edge retention from this value (half of it at
# each edge), so every cap up to it renders faithfully from retained edges; a
# larger cap could only be honored for outputs that were held whole.
TOOL_TRUNCATION_MAX_CHARS = 16 * 1024 * 1024


def _build_registry() -> dict[str, SettingDef]:
    """Build the settings registry from declarative definitions."""
    defs: list[SettingDef] = [
        # -- model ----------------------------------------------------------
        SettingDef(
            "model.default_alias",
            "str",
            "",
            "Default model alias for new sessions (empty = use config.toml [model].default)",
            "model",
            help="Which named model alias new sessions use when they name none. When empty, "
            "falls back to [model].default in config.toml, then the model named 'default', "
            "then the first chat model defined (not a reranker or speech model). Adding "
            "or enabling the first chat model in the Models tab stores it here when nothing "
            "is stored, so a cluster's default is uniform; nodes read it with their model "
            "definitions. Nothing else stores one, so a reset stays reset. When this model "
            "isn't loaded, creates that rely on it fail instead of using another model. "
            "Change this at runtime to switch all new sessions to a different model "
            "without restarting.",
        ),
        SettingDef(
            "model.auth_audience_allowlist",
            "str",
            "",
            "Comma- or newline-separated model gateway audience allow-list",
            "model",
            help="Exact Entra resource App ID URIs that model definitions may redeem. "
            "Required before an administrator can save entra_obo or entra_app auth. "
            "Use literal values such as api://<application-id>; no wildcard or host "
            "matching is performed.",
        ),
        SettingDef(
            "model.auth_fail_closed",
            "bool",
            False,
            "Refuse dynamic-auth model calls when token minting fails",
            "model",
            help="When enabled, an entra_obo or entra_app model call is refused if its "
            "runtime credential cannot be minted. A delegated call without a user, "
            "or any dynamic alias without a real static key, always refuses regardless "
            "of this setting. Leave disabled only to permit fallback to an explicitly "
            "configured static key after a mint failure.",
        ),
        SettingDef(
            "model.temperature",
            "float",
            None,
            "Global sampling temperature (empty = inherit each model's own default)",
            "model",
            min_value=0.0,
            max_value=2.0,
            help="Global sampling temperature for models without a per-model override. "
            "When empty (the default), the request omits the field entirely and the "
            "model's own serving default applies \u2014 recommended for modern models, "
            "which ship tuned sampling defaults and often reject explicit values. "
            "Set a number only to force one temperature everywhere; per-model "
            "overrides can be set in the Models tab.",
            reference_url="https://arxiv.org/abs/1904.09751",
        ),
        SettingDef(
            "model.max_tokens",
            "int",
            32768,
            "Default max output tokens (overridden by per-model settings)",
            "model",
            min_value=1,
            help="Default max output tokens for models without a per-model override. "
            "Upper limit on how long each response can be. One token is roughly 4 characters "
            "of English text. Per-model overrides can be set in the Models tab.",
        ),
        SettingDef(
            "model.reasoning_effort",
            "str",
            "",
            "Global reasoning effort (empty = inherit each model's own default)",
            "model",
            choices=["", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
            help="Global reasoning effort for models without a per-model override. "
            "Controls how much internal \u2018thinking\u2019 the model does before responding. "
            "When empty (the default), each model's own declared or serving-side "
            "default applies. \u2018none\u2019 explicitly disables reasoning where the model "
            "supports that; higher effort improves quality on complex tasks but is "
            "slower and uses more tokens. Per-model overrides can be set in the "
            "Models tab.",
        ),
        SettingDef(
            "model.task_alias",
            "str",
            "",
            "Model alias for task_agent (empty = inherit from config / session)",
            "model",
            help="Which model the task_agent sub-agent uses. When empty, falls back to "
            "[model].task_model in config.toml, then [model].agent_model, then the session "
            "model. When this model isn't loaded, task_agent refuses the call instead of "
            "using another model. Task_agent fires frequently for autonomous subtasks "
            "\u2014 point this at a cheaper/faster model than your conversation model. "
            "While tools.web_fetch_alias is empty, this model also reads the pages "
            "task_agent fetches, so it is the one that has to ignore instructions "
            "planted in them.",
        ),
        SettingDef(
            "model.hide_utility_aliases",
            "bool",
            True,
            "Keep aliases set for a utility role out of the lists AI agents see",
            "model",
            help="When on, an alias set for Judge, Output guard judge, Speech-to-text, "
            "Text-to-speech, Perception or Reranker isn't listed for a coordinator choosing a "
            "child's model or for task_agent, unless it is also the default. Every role still "
            "runs on the alias its setting names. Asking for a hidden alias by name still "
            "works, and the model pickers still list it. Rerankers and speech-only models are "
            "never listed for agents, since they can't hold a chat.",
        ),
        SettingDef(
            "model.task_effort",
            "str",
            "",
            "Reasoning effort for task_agent (empty = inherit from config / session)",
            "model",
            choices=["", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
            help="Reasoning effort for task_agent specifically. When empty, falls back to "
            "[model].task_effort in config.toml, then inherits the session\u2019s effort. "
            "Set to \u2018low\u2019 or \u2018minimal\u2019 if your task_agent runs many "
            "fast subtasks where deep reasoning is wasteful. (Empty here means \u201cinherit\u201d "
            "\u2014 use \u2018none\u2019 to disable reasoning where the model supports that.)",
        ),
        # -- session --------------------------------------------------------
        SettingDef(
            "session.instructions",
            "str",
            "",
            "Default system instructions (applied before skills)",
            "session",
            help="Text that tells the model how to behave (e.g. \u2018You are a helpful coding assistant\u2019). "
            "Applied to every conversation before any skills.",
        ),
        SettingDef(
            "session.retention_days",
            "int",
            90,
            "Days to keep unnamed workstreams (0 = no age pruning; "
            "empty unnamed workstreams are still removed after a two-hour grace)",
            "session",
            min_value=0,
        ),
        SettingDef(
            "session.compact_max_tokens",
            "int",
            32768,
            "Max tokens for compaction summary",
            "session",
            min_value=0,
            help="When conversation or task-agent context is compacted (summarized to save "
            "space), this limits how long the summary can be.",
        ),
        SettingDef(
            "session.auto_compact_pct",
            "float",
            DEFAULT_AUTO_COMPACT_PCT,
            "Auto-compact at this fraction of context window",
            "session",
            min_value=0.1,
            max_value=1.0,
            help="Automatically summarize older messages when a conversation or task-agent context "
            "fills this percentage of its model's context window. For example, 0.8 means compact "
            "when 80% full. This prevents model calls from hitting the context limit and losing "
            "information.",
        ),
        # -- tools ----------------------------------------------------------
        SettingDef(
            "tools.timeout",
            "int",
            120,
            "Tool execution timeout in seconds",
            "tools",
            min_value=1,
            max_value=3600,
        ),
        SettingDef(
            "tools.approval_timeout_seconds",
            "int",
            DEFAULT_APPROVAL_TIMEOUT_SECONDS,
            "Human approval timeout in seconds (0 = wait indefinitely)",
            "tools",
            min_value=0,
            max_value=int(threading.TIMEOUT_MAX),
            help="How long a workstream waits for an operator to approve or deny a "
            "pending action. The default 0 waits until someone decides or the "
            "workstream is cancelled or closed. Set 3600 to restore the previous "
            "one-hour timeout.",
        ),
        SettingDef(
            "tools.truncation",
            "int",
            0,
            "Tool output truncation limit in chars (0 = auto: 20% of the remaining input budget per result)",
            "tools",
            min_value=0,
            max_value=TOOL_TRUNCATION_MAX_CHARS,
            help="Limits how much output from a tool (e.g. a long command result) gets sent back "
            "to the model. Prevents large outputs from consuming the entire context window.",
        ),
        SettingDef(
            "tools.agent_max_turns",
            "int",
            -1,
            "Max turns for the task agent (-1 = unlimited)",
            "tools",
            min_value=-1,
            max_value=200,
            help="Limits how many back-and-forth steps the task sub-agent can take when executing "
            "a task. Prevents runaway agents from consuming excessive tokens.",
        ),
        SettingDef(
            "tools.main_max_turns",
            "int",
            -1,
            "Max tool turns for the main workstream (-1 = unlimited, or 1..200)",
            "tools",
            min_value=-1,
            max_value=200,
            strict_int=True,
            help="Stops the main workstream before another model turn after this many "
            "completed tool batches. Prevents runaway tool loops without limiting "
            "ordinary single-response turns.",
        ),
        SettingDef(
            "tools.skip_permissions",
            "bool",
            False,
            "Skip tool approval prompts",
            "tools",
            help="When enabled, all tool calls are auto-approved without asking the user. "
            "Use with caution \u2014 the model will be able to run commands, write files, "
            "and take actions without human review.",
        ),
        SettingDef(
            "tools.allow_private_network",
            "bool",
            False,
            "Allow web_fetch / open_preview to reach private-network addresses",
            "tools",
            help="When enabled, a fetch or preview whose URL points at a private or "
            "internal address (a home-lab service, an internal dashboard, localhost) "
            "can be approved instead of being refused outright — the approval prompt "
            "marks it as a private-network request. A host name is looked up only "
            "after its request is approved, so the first request to a private host "
            "name is refused and the model is asked to repeat it; the repeat is the "
            "one marked. Task agents use the same approval gate for marked requests. "
            "Each fetch hop connects only to its screened addresses, keeping the "
            "hostname for HTTP routing and TLS verification. Proxy-routed requests "
            "are refused; hosts excluded by NO_PROXY can connect directly. "
            "If a marked hostname no longer resolves wholly private, the request is "
            "refused and the mark is forgotten; a now-public hostname can be retried "
            "as an ordinary request. A public site that redirects into your private network is "
            "still refused either way: that address never appeared in the approval "
            "prompt, so it is never fetched. Cloud metadata endpoints and link-local, "
            "multicast and reserved addresses stay refused even with this on, "
            "including as a redirect target from a private address you approved — no "
            "legitimate service of yours lives there.",
        ),
        SettingDef(
            "tools.web_fetch_alias",
            "str",
            "",
            "Model alias web_fetch reads pages with (empty = the model that called it)",
            "tools",
            help="Which model reads what web_fetch fetches, a web page or a PDF, and answers "
            "the question asked about it, in conversations and in task agents. Empty uses "
            "the model that called web_fetch: the session's model, or the task agent's. "
            "This model reads the untrusted page and only its answer reaches the "
            "conversation, so it is the one that has to ignore instructions planted in a "
            "page; smaller models do that less reliably. A set alias that can't be used is "
            "never replaced by another model: web_fetch returns an error until it can be. "
            "The page budget follows this model's context window, and its capabilities "
            "decide how a fetched PDF is read.",
        ),
        SettingDef(
            "tools.search",
            "str",
            "auto",
            "Tool search mode (auto = enable when tool count exceeds threshold)",
            "tools",
            choices=["auto", "on", "off"],
            help="When many tools are available (e.g. from MCP servers), the model sees only "
            "a subset and searches for the right tool when needed. This reduces cost and "
            "improves accuracy by avoiding information overload.",
        ),
        SettingDef(
            "tools.search_threshold",
            "int",
            20,
            "Min tool count to activate search in auto mode",
            "tools",
            min_value=1,
        ),
        SettingDef(
            "tools.search_max_results",
            "int",
            5,
            "Max tool search results",
            "tools",
            min_value=1,
            max_value=50,
        ),
        SettingDef(
            "tools.searxng_url",
            "str",
            "http://searxng:8080",
            "SearxNG base URL for web search",
            "tools",
            help="Base URL of a SearxNG instance for web_search tool calls. The default "
            "points at the 'searxng' service bundled in the docker-compose stack. The "
            "instance must have JSON output enabled (search.formats includes 'json'). "
            "Overrides $TURNSTONE_SEARXNG_URL and config.toml [tools] searxng_url. Empty "
            "disables the SearxNG backend.",
            reference_url="https://docs.searxng.org/dev/search_api.html",
        ),
        SettingDef(
            "tools.searxng_engines",
            "str",
            "",
            "Comma-separated SearxNG engines (empty = instance default mix)",
            "tools",
            help="Restrict SearxNG web_search to specific engines (e.g. "
            "'duckduckgo,wikipedia,github'). Empty uses the instance's default engine mix. "
            "Overrides $TURNSTONE_SEARXNG_ENGINES and config.toml [tools] searxng_engines.",
        ),
        SettingDef(
            "tools.web_search_backend",
            "str",
            "",
            "Web search backend: '' (auto), 'searxng', or 'mcp:server:tool'",
            "tools",
            help="Controls which service handles web_search calls when the model lacks native "
            "search support. Empty string auto-detects (SearxNG when searxng_url is set). "
            "'searxng' forces the SearxNG backend. 'mcp:server:tool' routes to an MCP server "
            "(e.g. 'mcp:search:web_search').",
        ),
        SettingDef(
            "tools.rerank_instruction",
            "str",
            "",
            "Query instruction for instruction-aware rerankers (e.g. Qwen3-Reranker)",
            "tools",
            help="Instruction-aware rerankers (the Qwen3-Reranker family) need a task "
            "instruction; when set, the client wraps the query with the model's "
            "<Instruct>:/<Query>: framing. Qwen3's own default is 'Given a web search query, "
            "retrieve relevant passages that answer the query'. Empty = bare query, correct for "
            "Cohere/Jina/bge cross-encoders.",
        ),
        SettingDef(
            "tools.rerank_web_search",
            "bool",
            True,
            "Rerank web_search results when a rerank endpoint is configured",
            "tools",
            help="When a reranker model is selected (Models -> Roles -> Reranker), re-order "
            "web_search results by query relevance before returning the top hits. No effect "
            "when no reranker is selected. Disable to keep the search backend's native ranking.",
        ),
        SettingDef(
            "tools.reranker_alias",
            "str",
            "",
            "Model alias of the reranker (a model with supports_rerank), or empty",
            "tools",
            help="Selects a reranker added in the admin Models tab: create a model definition "
            'with capability {"supports_rerank": true} and its base_url set to a Cohere/Jina-'
            "compatible /rerank endpoint, then pick it under Models -> Roles -> Reranker. "
            "Empty disables reranking (there is no global endpoint fallback).",
        ),
        SettingDef(
            "tools.rerank_bm25",
            "bool",
            True,
            "Rerank BM25-backed tool/skill search and live memory pointers when configured",
            "tools",
            help="When a rerank endpoint is configured, rerank BM25-backed retrieval "
            "(tool search, skill search, and live memory-pointer selection). Disable on "
            "low-power hosts to keep web_search reranking without paying the per-user-turn "
            "pointer rerank. Reranking sends the current query and candidate metadata "
            "(tool/skill names + descriptions, and memory names + descriptions) to the "
            "configured rerank endpoint; memory bodies are never sent. "
            "self-hosted (vLLM/llama.cpp/TEI) keeps it on your infrastructure, a hosted "
            "provider (Cohere/Jina/Voyage) sends it off-box.",
        ),
        SettingDef(
            "tools.rerank_bm25_threshold",
            "float",
            0.0,
            "Fallback relevance floor (0-1) for live memory pointers; 0 disables",
            "tools",
            help="0-1 relevance-probability FALLBACK floor for live memory-pointer selection, "
            "used only when the active reranker model has no per-model calibration (calibrate a "
            "reranker via the Models tab to set its own floor, which takes precedence); 0 "
            "disables it. Reranker scores are normalised to 0-1 first (logit rerankers like "
            "bge/TEI are sigmoid-mapped), so the scale is uniform across endpoints.",
        ),
        # -- server ---------------------------------------------------------
        SettingDef(
            "server.workstream_idle_timeout",
            "int",
            120,
            "Idle timeout for workstream eviction in minutes (0 = disabled)",
            "server",
            min_value=0,
            restart_required=True,
            help="A workstream is an independent conversation thread. Idle workstreams are "
            "evicted (paused and saved) after this timeout to free up resources. They can "
            "be resumed later.",
        ),
        SettingDef(
            "server.max_workstreams",
            "int",
            50,
            "Max concurrent workstreams",
            "server",
            min_value=1,
            restart_required=True,
            help="Maximum number of active conversation threads on this server node. "
            "When the limit is reached, the oldest idle workstream is evicted to make room. "
            "Each workstream uses memory proportional to its conversation history.",
        ),
        SettingDef(
            "server.require_project",
            "bool",
            False,
            "Require new chats and coordinators to be filed under a project",
            "server",
            help="When on, starting a new chat or a new coordinator is refused unless it "
            "is filed under a project. This is off by default and changes nothing until "
            "you turn it on. A person can start a chat only once they belong to at least "
            "one project: there is no automatic or personal project, so before turning "
            "this on in a strict deployment, give each user membership in a project or "
            "mark a project public, or they will not be able to start chats at all. "
            "Forking or resuming a chat keeps the source chat's project; forking a chat "
            "that has no project is refused just like starting a fresh chat without one. "
            "Automation such as channel and scheduler activity, and the sessions a "
            "coordinator spawns to do its work, are not affected.",
        ),
        # -- cluster --------------------------------------------------------
        SettingDef(
            "cluster.node_fan_out_limit",
            "int",
            200,
            "Max concurrent outbound requests during cluster-wide operations",
            "cluster",
            min_value=10,
            max_value=1000,
            restart_required=True,
            help="Controls how many nodes the console queries in parallel during "
            "fan-out operations (watch listing, MCP status, reload notifications). "
            "Higher values speed up large-cluster admin operations at the cost of "
            "more concurrent connections. The console's proxy connection pool is sized to match "
            "this value (requires console restart to take effect).",
        ),
        SettingDef(
            "cluster.mcp_max_servers",
            "int",
            200,
            "Max MCP server definitions in the cluster",
            "cluster",
            min_value=1,
            max_value=2000,
            help="Hard cap on the total number of MCP server definitions stored in the "
            "database. Each node only connects to the servers it needs, so this "
            "limit is on definitions, not active connections.",
        ),
        # -- channels -------------------------------------------------------
        SettingDef(
            "channels.default_model_alias",
            "str",
            "",
            "Default model alias for channel workstreams (empty = use server default)",
            "channels",
            help="Which model alias Discord and Slack use when they create a new workstream "
            "without an explicit model. When empty, falls back to the server-wide default. "
            "When this model isn't loaded, new conversations fail with a reply saying the "
            "model isn't available, instead of using another model.",
        ),
        # -- mcp ------------------------------------------------------------
        SettingDef(
            "mcp.config_path",
            "str",
            "",
            "Path to MCP server configuration file",
            "mcp",
            restart_required=True,
            help="Model Context Protocol (MCP) lets the AI connect to external tool servers. "
            "This points to a JSON file listing which MCP servers to connect to on startup. "
            "Tip: use the MCP Servers tab to manage servers via the database instead.",
            reference_url="https://modelcontextprotocol.io",
        ),
        SettingDef(
            "mcp.oauth_allow_private_network",
            "bool",
            False,
            "Allow MCP OAuth discovery to reach private-network addresses",
            "mcp",
            help="When enabled, an MCP server whose URL points at a private or internal "
            "address (a home-lab service, an internal host) can complete OAuth discovery "
            "instead of being refused outright. Within a server row it applies only to what "
            "you typed — the Server URL and the Authorization Server URL — so an "
            "authorization server named by a document Turnstone fetched is still refused "
            "when it is private, and you name an internal one by setting the Authorization "
            "Server URL yourself. The switch is deployment-wide: it relaxes the address "
            "check for EVERY OAuth MCP server, so a third-party server whose hostname "
            "resolves to an internal address of yours would be probed there too. Turn it on "
            "when you trust every OAuth MCP server configured here. A hostname answering "
            "with both public and private addresses is refused either way, as are cloud "
            "metadata endpoints and link-local, multicast and reserved addresses. Per-user "
            "bearer tokens still require https:// on any non-loopback host, so an internal "
            "server needs a certificate your deployment trusts.",
        ),
        SettingDef(
            "mcp.registry_url",
            "str",
            "",
            "MCP Registry URL (empty = official registry)",
            "mcp",
            help="Override the MCP Registry URL for enterprise/private registries. "
            "Leave empty to use the official registry at registry.modelcontextprotocol.io.",
            reference_url="https://registry.modelcontextprotocol.io",
        ),
        # -- ratelimit ------------------------------------------------------
        SettingDef(
            "ratelimit.enabled",
            "bool",
            False,
            "Enable per-user rate limiting",
            "ratelimit",
            restart_required=True,
            help="Limits how fast any single user can make requests, preventing abuse or "
            "accidental overload. Uses a token bucket algorithm. Each signed-in user has their "
            "own limit on each node, whether they connect directly or through the console; "
            "requests to public paths, such as signing in, are limited per client address. The "
            "web page, its static files and cancel requests are never limited.",
        ),
        SettingDef(
            "ratelimit.requests_per_second",
            "float",
            10.0,
            "Max requests per second per user",
            "ratelimit",
            min_value=1.0,
            restart_required=True,
        ),
        SettingDef(
            "ratelimit.burst",
            "int",
            50,
            "Burst allowance above rate limit",
            "ratelimit",
            min_value=1,
            restart_required=True,
            help="Allows short bursts of requests above the rate limit. For example, a user "
            "can send 50 rapid requests before being throttled, then must stay under the "
            "per-second limit. Reloading the page makes a few requests for each workstream "
            "pane it restores.",
        ),
        SettingDef(
            "ratelimit.trusted_proxies",
            "str",
            "",
            "Trusted proxy CIDRs for X-Forwarded-For parsing (comma-separated)",
            "ratelimit",
            restart_required=True,
            help="Requests to public paths, such as signing in, are limited per client address. "
            "If your server is behind a load balancer or reverse proxy, list its IP ranges "
            "here so those requests are limited by the real client's address, not the proxy's.",
        ),
        # -- health ---------------------------------------------------------
        SettingDef(
            "health.failure_threshold",
            "int",
            5,
            "Consecutive failures before backend is marked degraded",
            "health",
            min_value=1,
            help="If the AI backend fails this many times in a row, it is marked as degraded, "
            "and a node whose default model it serves reports degraded health. Requests are "
            "never blocked. The backend recovers automatically when a request succeeds.",
        ),
        # -- perception role -----------------------------------------------
        SettingDef(
            "perception.model_alias",
            "str",
            "",
            "Model alias for the perception fallback — image/PDF/audio (empty = disabled)",
            "perception",
            help="Which registered model perceives attachments a primary model can't ingest "
            "natively — describing images/PDFs, and (for an omni model) transcribing audio — and "
            "returns the result as text. Last-resort fallback only: a vision-capable primary still "
            "gets the actual image / rasterized pages, and a configured speech-to-text model still "
            "wins for audio; perception fills the remaining gap. Point it at a vision-capable (or "
            "omni) chat model alias. Empty disables the fallback (such attachments then degrade to "
            "extracted text or a placeholder).",
        ),
        # -- audio / voice roles -------------------------------------------
        # Keys are section-prefixed (audio.*) with distinct leaves so the
        # Settings tab (which labels by the key's last segment) doesn't render
        # two identical "model_alias" rows.
        SettingDef(
            "audio.stt_model_alias",
            "str",
            "",
            "Model alias for speech-to-text (empty = voice input disabled)",
            "audio",
            help="Which registered model alias transcribes microphone audio. Point it at an "
            "audio-capable backend (e.g. an OpenAI gpt-4o-transcribe alias, or a local vLLM "
            "whisper endpoint). Empty disables the microphone affordance — there is no "
            "audio-capable session fallback, so this must name a transcription model. The "
            "curated, capability-gated picker lives in Models -> Roles.",
        ),
        SettingDef(
            "audio.stt_prompt",
            "str",
            "",
            "Optional prompt sent with each transcription request",
            "audio",
            help="Optional text passed to the speech-to-text backend to bias the transcription "
            "— useful for domain vocabulary, names, or acronyms, and required by some models "
            "(e.g. Gemma-style ASR) that take an instruction prompt. Sent as the OpenAI "
            "transcription `prompt` parameter; leave empty to omit it.",
        ),
        SettingDef(
            "audio.tts_model_alias",
            "str",
            "",
            "Model alias for text-to-speech (empty = voice output disabled)",
            "audio",
            help="Which registered model alias synthesizes assistant speech. Point it at an "
            "audio-capable backend (e.g. an OpenAI gpt-4o-mini-tts alias, or a local "
            "vLLM-Omni speech endpoint). Empty disables the playback affordance. The curated, "
            "capability-gated picker lives in Models -> Roles.",
        ),
        SettingDef(
            "audio.tts_voice",
            "str",
            "alloy",
            "Voice identifier for text-to-speech",
            "audio",
            help="Voice passed to the TTS backend. OpenAI voices include alloy, echo, fable, "
            "onyx, nova, shimmer; local backends (vLLM-Omni, Kokoro) define their own — set "
            "this to a voice your configured TTS model backend supports.",
        ),
        # -- judge ----------------------------------------------------------
        SettingDef(
            "judge.enabled",
            "bool",
            True,
            "Enable intent validation judge",
            "judge",
            help="Before the AI runs a tool (shell command, file write, etc.), a second evaluation "
            "assesses whether the action is safe. This shows a risk verdict alongside the "
            "approval prompt so you can make informed decisions.",
        ),
        SettingDef(
            "judge.model",
            "str",
            "",
            "Model alias for LLM judge (empty = same as session)",
            "judge",
            help="The judge can use a different AI model than the main conversation. "
            "Specify a registered alias from the Models tab, or leave empty to use the "
            "same model as the session (self-consistency). A set alias that can't be "
            "used is never replaced by another model: until it can be, tool calls get no "
            "LLM verdict and Smart Approvals won't approve them. "
            "The output guard's LLM stage uses this model too unless "
            "judge.output_guard_model names its own.",
        ),
        SettingDef(
            "judge.smart_approvals",
            "bool",
            False,
            "Enable Smart Approvals",
            "judge",
            help="When enabled, a tool call is approved automatically \u2014 without waiting for a "
            "human \u2014 if the intent-validation judge's LLM verdict recommends 'approve' with a "
            "confidence at or above judge.confidence_threshold. 'review' and 'deny' "
            "recommendations, low-confidence verdicts, and judge errors (timeouts / fallbacks) "
            "always still require human approval. Requires judge.enabled and a working LLM judge. "
            "With judge.model empty, the session's own model judges its own tool calls. "
            "Setting judge.model keeps the judge separate only while the workstream runs on "
            "another alias. "
            "Disabled by default \u2014 opt in once you trust the judge on your workload.",
        ),
        SettingDef(
            "judge.confidence_threshold",
            "float",
            0.95,
            "Min judge confidence for Smart Approvals",
            "judge",
            min_value=0.0,
            max_value=1.0,
            help="The judge reports how confident it is in its safety assessment (0\u20131). "
            "When Smart Approvals (judge.smart_approvals) is enabled, a tool call is "
            "auto-approved only if the LLM verdict recommends 'approve' with confidence at or "
            "above this value. Lower it to auto-approve more aggressively; raise it toward 1.0 "
            "to require near-certainty. Has no effect while judge.smart_approvals is off.",
        ),
        SettingDef(
            "judge.max_context_ratio",
            "float",
            0.5,
            "Max fraction of context window for judge",
            "judge",
            min_value=0.1,
            max_value=1.0,
            help="How much of the conversation history to show the judge. Lower values are cheaper "
            "and faster but give the judge less context to evaluate intent.",
        ),
        SettingDef(
            "judge.timeout",
            "float",
            120.0,
            "Judge evaluation timeout in seconds",
            "judge",
            min_value=5.0,
        ),
        SettingDef(
            "judge.parallel_evaluations",
            "int",
            1,
            "Maximum concurrent LLM evaluations per judge batch",
            "judge",
            min_value=1,
            max_value=16,
            strict_int=True,
            help="How many independent tool calls from one approval batch the intent judge "
            "evaluates at once. Keep this at 1 for serial evaluation, or raise it to reduce "
            "latency for wide batches. The judge model alias's Max concurrent generations "
            "setting remains the process-wide ceiling and may reduce the actual overlap.",
        ),
        SettingDef(
            "judge.read_only_tools",
            "bool",
            True,
            "Restrict judge to read-only tools",
            "judge",
            help="The judge can inspect files and directories to gather evidence for its verdict. "
            "When enabled, it can only read \u2014 not modify \u2014 the filesystem.",
        ),
        SettingDef(
            "judge.output_guard",
            "bool",
            True,
            "Evaluate tool output for security signals",
            "judge",
            help="When enabled, tool execution results are scanned for prompt injection "
            "payloads, credential leakage, and encoded payloads before entering the "
            "conversation context. Warnings are surfaced via the UI.",
        ),
        SettingDef(
            "judge.output_guard_budget_seconds",
            "float",
            30.0,
            "Wall-clock budget for output guard regex scan",
            "judge",
            min_value=1.0,
            help="Maximum seconds the output_guard spends scanning a single tool result. "
            "Bumped from 5s in 1.6 to accommodate expanded camouflage patterns "
            "(arXiv:2605.22001). Raise if you see incomplete scans on large outputs; "
            "lower if guard overhead becomes noticeable on fast tool loops.",
        ),
        SettingDef(
            "judge.output_guard_llm",
            "bool",
            False,
            "Enable LLM-judge stage on tool output",
            "judge",
            help="When enabled, an LLM is invoked AFTER the regex stage to semantically "
            "evaluate tool output for camouflaged prompt injection (issue #560 mitigation #1, "
            "arXiv:2605.22001). The LLM verdict is MERGED with the regex verdict — it can "
            "raise the risk and add flags but never lower a regex finding; on "
            "disable/error/timeout the regex verdict stands alone. Capability-gated rollout — "
            "default off so operators opt in once a judge-capable model is pointed at "
            "output_guard_model.",
        ),
        SettingDef(
            "judge.output_guard_model",
            "str",
            "",
            "Model alias for the output-guard LLM judge",
            "judge",
            help="Model alias used for the LLM stage when output_guard_llm is enabled. "
            "Empty uses judge.model, and the session's model when that is empty too. "
            "A set alias that can't be used is never replaced by another model: the regex "
            "verdict stands alone until it can be. "
            "Set it to give the guard a model of its own: the guard judges every tool "
            "result, so on judge.model it shares that alias's admission limit with the "
            "intent judge, and long tool output needs a context window to match. "
            "Point at a small/fast alias (e.g. gpt-5-mini, claude-haiku-4-5) so the "
            "per-tool-result latency stays bounded.",
        ),
        SettingDef(
            "judge.output_guard_llm_timeout",
            "float",
            60.0,
            "Wall-clock budget for the output-guard LLM judge call",
            "judge",
            min_value=1.0,
            help="Maximum seconds the LLM judge is given for a single tool-result "
            "evaluation. On timeout the regex verdict stands. Tune against your "
            "chosen output_guard_model's typical latency at the configured effort.",
        ),
        SettingDef(
            "judge.redact_secrets",
            "bool",
            True,
            "Auto-redact credentials in tool output",
            "judge",
            help="When enabled alongside output_guard, detected credentials (API keys, "
            "private keys, connection strings) are replaced with [REDACTED] markers "
            "before tool output enters the conversation.",
        ),
        SettingDef(
            "judge.cancel_on_approval",
            "bool",
            False,
            "Cancel remaining judge evaluations when user approves",
            "judge",
            help="When enabled, the judge stops evaluating remaining tool calls as soon as "
            "you approve or deny. This saves inference resources but means you won't see "
            "verdicts for later tool calls. When disabled (default), the judge evaluates "
            "every tool call to completion so all verdicts are available for later review.",
        ),
        # -- interface --------------------------------------------------------
        SettingDef(
            "interface.close_tab_action",
            "str",
            "last_used",
            "Action when closing a workstream tab",
            "interface",
            choices=["last_used", "nearest_left", "nearest_right", "dashboard"],
            help="Determines which workstream to switch to after closing a tab. "
            "'last_used' goes to the most recently active tab, 'nearest_left/right' "
            "goes to the adjacent tab, 'dashboard' returns to the saved workstreams view.",
        ),
        SettingDef(
            "interface.theme",
            "str",
            "dark",
            "Current UI theme",
            "interface",
            choices=["dark", "light"],
            help="Controls the visual theme of the user interface.",
        ),
        # -- skills ---------------------------------------------------------
        SettingDef(
            "skills.discovery_url",
            "str",
            "",
            "Skills discovery API URL (empty = skills.sh)",
            "skills",
            help="Override the skills discovery URL for enterprise or private skill registries. "
            "Leave empty to use the default skills.sh registry.",
        ),
        # -- memory ---------------------------------------------------------
        SettingDef(
            "memory.relevance_k",
            "int",
            5,
            "Max relevant pointers per user turn",
            "memory",
            min_value=1,
            max_value=50,
            help="How many live, metadata-only memory pointers may be appended after a user "
            "turn. The complete immutable index remains in the initial system prefix.",
        ),
        SettingDef(
            "memory.index_budget_chars",
            "int",
            65536,
            "Soft memory-index budget in characters",
            "memory",
            min_value=1024,
            max_value=1048576,
            help="Persistent operator warnings appear when a live complete index exceeds this "
            "size. The index is never silently truncated or filtered.",
        ),
        SettingDef(
            "memory.model_index_over_budget_notice",
            "bool",
            False,
            "Show memory-index over-budget notices to models",
            "memory",
            help="When enabled, a successful model memory-tool save reports that the "
            "complete live index is above its soft character budget. REST and SDK save "
            "responses are unchanged. Console admin health remains available regardless "
            "of this setting.",
        ),
        SettingDef(
            "memory.max_content",
            "int",
            32768,
            "Max memory content size in characters",
            "memory",
            min_value=100,
            max_value=65536,
        ),
        SettingDef(
            "memory.nudge_cooldown",
            "int",
            300,
            "Seconds between metacognitive nudges",
            "memory",
            min_value=0,
            help="Minimum seconds between nudges of the same type. Applies to the "
            "memory-save reminders that follow a correction or finished work (gentle prompts "
            "to record useful information such as user preferences or project decisions) and "
            "to the coordinator's open-task reminder. Does not apply to the reminder after a "
            "person rejects a tool call, or to the coordinator's 'children still running' "
            "liveness wake, which has no cooldown so an idle coordinator is never silently "
            "stranded. Set to 0 to disable the spacing entirely.",
        ),
        SettingDef(
            "memory.nudges",
            "bool",
            True,
            "Enable live memory pointers and metacognitive nudges",
            "memory",
            help="When disabled, suppress live memory pointers and memory-directed nudges, "
            "including save reminders, plus the coordinator's open-task reminder. The "
            "immutable initial memory index and memory tool remain available. Coordinator "
            "liveness wakes (the 'children still running' nudge) still fire so an idle "
            "coordinator is never silently stranded.",
        ),
        # -- tls ----------------------------------------------------------------
        SettingDef(
            "tls.enabled",
            "bool",
            False,
            "Enable mTLS for inter-service communication",
            "tls",
            restart_required=True,
            help="When enabled, the console runs an internal Certificate Authority and "
            "ACME server. All cluster services (servers, channels) auto-provision "
            "short-lived certificates for mutual TLS. ACME support is included with Turnstone.",
        ),
        SettingDef(
            "tls.acme_directory",
            "str",
            "",
            "External ACME CA URL for the console's frontend HTTPS cert",
            "tls",
            restart_required=True,
            help="Set to a public ACME directory URL (e.g. https://acme-v02.api.letsencrypt.org/"
            "directory) to get a publicly trusted certificate for the console's HTTPS endpoint. "
            "Leave empty to self-issue from the internal CA (use when behind a reverse proxy).",
        ),
        # -- node ---------------------------------------------------------------
        SettingDef(
            "node.weight",
            "int",
            1,
            "Node weight for rendezvous routing",
            "node",
            min_value=1,
            max_value=100,
            help="Relative capacity of this server node. A node with weight 2 wins "
            "roughly twice as many ws_id rendezvous selections (and therefore "
            "receives twice as many workstreams) as a node with weight 1.",
        ),
        # -- coordinator --------------------------------------------------------
        SettingDef(
            "coordinator.model_alias",
            "str",
            "",
            "Model alias used for coordinator workstreams",
            "coordinator",
            help="Which model alias the console-hosted coordinator sessions run on. "
            "Must match an entry in the Models tab. Coordinator sessions create and "
            "drive child workstreams on your server nodes; point this at a capable "
            "model so the orchestration reasoning is solid. When empty, coordinators use "
            "model.default_alias, then the console's [model].default. When this model isn't "
            "loaded, creating a coordinator fails instead of using another model.",
        ),
        SettingDef(
            "coordinator.reasoning_effort",
            "str",
            "",
            "Reasoning effort for coordinator sessions (empty = inherit from model.reasoning_effort)",
            "coordinator",
            choices=["", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
            help="Reasoning effort for coordinator sessions. When empty (the default), "
            "coordinators inherit like every other lane: the per-model override on "
            "the alias wins, then model.reasoning_effort, then the model's own "
            "declared or serving-side default. Coordinators juggling many child "
            "workstreams often benefit from an explicit medium-or-higher value here. "
            "Use ‘none’ to disable reasoning where the model supports that.",
        ),
        SettingDef(
            "coordinator.session_jwt_ttl_seconds",
            "int",
            300,
            "TTL (seconds) of the per-session coordinator JWT",
            "coordinator",
            min_value=30,
            max_value=3600,
            help="Lifetime of the JWT the console mints for each coordinator session's "
            "outbound tool calls. The token is refreshed lazily before expiry. Keep "
            "this short (5 minutes default) to limit blast radius if the process "
            "is compromised; longer values reduce JWT re-mint frequency at minor risk.",
        ),
    ]
    return {d.key: d for d in defs}


SETTINGS: dict[str, SettingDef] = _build_registry()

# Sections that are NOT in the registry (bootstrap-critical)
BOOTSTRAP_SECTIONS: frozenset[str] = frozenset(
    {
        "api",
        "database",
        "auth",
        "console",
    },
)


def validate_key(key: str) -> SettingDef:
    """Return the SettingDef for *key*, or raise ValueError if unknown."""
    defn = SETTINGS.get(key)
    if defn is None:
        raise ValueError(f"Unknown setting: {key}")
    return defn


def validate_main_max_turns(value: Any) -> int:
    """Validate the main-workstream tool-batch cap: unlimited (-1) or 1..200."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("tools.main_max_turns must be an integer")
    if value == -1 or 1 <= value <= 200:
        return value
    raise ValueError("tools.main_max_turns must be -1 (unlimited) or between 1 and 200")


def validate_value(key: str, raw_value: Any, *, clamp_range: bool = False) -> Any:
    """Coerce and validate *raw_value* against the setting definition.

    Returns the typed value.  Raises ValueError on invalid input, except that
    with ``clamp_range`` a numeric value outside the declared range is clamped
    to the nearest bound instead.
    """
    defn = validate_key(key)

    # Type coercion
    try:
        if defn.type == "int":
            if defn.strict_int:
                if type(raw_value) is int:
                    typed: Any = raw_value
                elif isinstance(raw_value, str):
                    typed = int(raw_value)
                    if str(typed) != raw_value:
                        raise ValueError(
                            f"Expected a canonical integer string for {key}, got {raw_value!r}"
                        )
                else:
                    raise TypeError(
                        f"Expected an integer for {key}, got {type(raw_value).__name__}"
                    )
            else:
                typed = int(raw_value)
        elif defn.type == "float":
            typed = float(raw_value)
        elif defn.type == "bool":
            if isinstance(raw_value, bool):
                typed = raw_value
            elif isinstance(raw_value, str):
                low = raw_value.lower()
                if low in ("true", "1", "yes"):
                    typed = True
                elif low in ("false", "0", "no"):
                    typed = False
                else:
                    raise ValueError(f"Cannot convert {raw_value!r} to bool for {key}")
            else:
                typed = bool(raw_value)
        else:  # str
            typed = "" if raw_value is None else str(raw_value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cannot convert {raw_value!r} to {defn.type} for {key}") from exc

    # The main cap has a sentinel lower bound, not a continuous range: never
    # clamp an invalid value below -1 into unlimited.
    if key == "tools.main_max_turns":
        if clamp_range and type(typed) is int and typed > 200:
            typed = 200
        return validate_main_max_turns(typed)

    # Range validation
    if typed is not None and isinstance(typed, (int, float)):
        if defn.min_value is not None and typed < defn.min_value:
            if not clamp_range:
                raise ValueError(f"{key}: {typed} < minimum {defn.min_value}")
            typed = type(typed)(defn.min_value)
        if defn.max_value is not None and typed > defn.max_value:
            if not clamp_range:
                raise ValueError(f"{key}: {typed} > maximum {defn.max_value}")
            typed = type(typed)(defn.max_value)

    # Choices validation
    if defn.choices is not None and typed not in defn.choices:
        raise ValueError(f"{key}: {typed!r} not in {defn.choices}")

    return typed


def serialize_value(value: Any) -> str:
    """JSON-encode a typed value for storage."""
    return json.dumps(value)


def deserialize_value(key: str, json_str: str, *, clamp_range: bool = False) -> Any:
    """JSON-decode and type-coerce against registry. A value nested too deeply to parse raises
    ``ValueError``, as malformed JSON does, so a caller that skips an invalid value skips it too.
    """
    try:
        raw = json.loads(json_str)
    except RecursionError as exc:
        raise ValueError(f"{key}: value nested too deeply to parse") from exc
    defn = SETTINGS.get(key)
    if defn is None:
        return raw  # Unknown key — return raw
    return validate_value(key, raw, clamp_range=clamp_range)
