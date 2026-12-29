"""One model turn over a Turn-IR trajectory — the plant-call primitive.

``model_turn()`` is the single lower-and-sample surface: lower a
``list[Turn]`` to wire dicts, invoke the provider once, and re-ingest the
response as an assistant :class:`~turnstone.core.trajectory.Turn` carrying
the provider-native lane.  Any lane that samples the model belongs here;
a call site that still builds raw OpenAI-dict messages and invokes the
provider directly is migration debt, tracked on #827 (transport retirement #831,
main loop #832).  Grep for callers — not this docstring — for current
coverage, and mirror wire-shaping changes into any straggler until that
list is empty.

Contract, held deliberately narrow:

* **Product recovery.** ``product_recovery=True`` selects one bounded recovery
  policy for empty completions and accepted stream deaths. Eval/optimizer keep
  the raw default. Deadlines, tool execution, usage sinks, and publication belong
  to callers. ``on_chunk`` leaves reissue execution with the streaming owner so
  it can finalize visible attempts before applying the shared controller.
* **Providers stay codegen.**  The provider boundary keeps taking lowered
  wire dicts; Turn IR does not enter the provider Protocol, and
  ``lowering.py`` remains the only wire-mutation owner.  This module
  composes the existing passes; it does not add new wire mutation.
* **Live operator toggles are not snapshotted.**  :class:`ModelLane`
  binds what is stable across a loop (provider, client, model,
  capabilities, extra_params) and carries the registry reference;
  ``model_turn`` re-resolves the per-call operator flags
  (``replay_reasoning_to_model``, the vLLM reasoning attach) on every
  call, preserving mid-session admin-toggle semantics exactly as the
  pre-extraction session methods did.
"""

from __future__ import annotations

import contextlib
import random
import time
import uuid
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from types import EllipsisType

    from turnstone.core.model_registry import ModelConfig, ModelRegistry

from turnstone.core.admission import ModelAdmission
from turnstone.core.completion_recovery import (
    MAX_COMPLETION_REISSUES,
    CompletionRecovery,
    CompletionRecoveryError,
    EmptyCompletionError,
    ModelTurnLocalError,
    completion_cause,
    is_context_overflow,
    local_model_call,
)
from turnstone.core.deadline import DeadlineCancelledError
from turnstone.core.history_decoration import attach_vllm_chat_reasoning_field
from turnstone.core.log import get_logger
from turnstone.core.lowering import (
    restore_provider_tool_ids,
    sanitize_tool_call_arguments,
)

# The provider FACTORY rides the same seam — the session's no-registry
# default construction is the only provider-construction site outside the
# registry — so the provider package stays a plant-layer-only import.
from turnstone.core.providers import create_provider as create_provider
from turnstone.core.providers import replay_family as replay_family
from turnstone.core.providers._protocol import (
    REASONING_BEARING_BLOCK_TYPES,
    CompletionResult,
    ProviderResponseError,
    drain_stream,
    has_reasoning_bearing_block,
    thinking_off_template_kwargs,
)
from turnstone.core.providers._protocol import (
    TRAILING_INFO_SEPARATOR as TRAILING_INFO_SEPARATOR,
)

# Runtime (not TYPE_CHECKING) re-exports via the explicit ``as`` idiom —
# ``ChatSession`` types its provider handles, chunk callback, and
# capabilities against THIS module, so the provider package has one
# import site.
from turnstone.core.providers._protocol import (
    LLMProvider as LLMProvider,
)
from turnstone.core.providers._protocol import (
    ModelCapabilities as ModelCapabilities,
)
from turnstone.core.providers._protocol import (
    ProviderRequestMetrics as ProviderRequestMetrics,
)
from turnstone.core.providers._protocol import (
    StreamChunk as StreamChunk,
)
from turnstone.core.providers._protocol import (
    UsageInfo as UsageInfo,
)
from turnstone.core.providers._protocol import (
    folds_trailing_info as folds_trailing_info,
)
from turnstone.core.providers._protocol import (
    merge_usage as merge_usage,
)
from turnstone.core.providers._protocol import (
    serialized_tool_chars as serialized_tool_chars,
)
from turnstone.core.settings_registry import SETTINGS
from turnstone.core.storage._utils import (
    _CLIENT_TOOL_CALL_BLOCK_TYPES,
    strip_orphan_client_tool_blocks,
)
from turnstone.core.trajectory import (
    NATIVE_TOKENS_CAP,
    NATIVE_TOKENS_META_KEY,
    PROVENANCE_META_KEY,
    ProviderNative,
    TextBlock,
    ToolCall,
    Turn,
    TurnProvenance,
    dicts_from_turns,
    materialize_attachments,
    native_tokens_from,
)

log = get_logger(__name__)

# Product response recovery allowance; raw callers use it only for drain
# failures, retaining parity with the retired non-streaming SDK transport.
_DRAIN_RETRIES = MAX_COMPLETION_REISSUES
# Base for the exponential inter-attempt delay (0.5s → 1s, ±50% jitter) —
# the SDK retry's pacing, minus Retry-After (an in-band stream failure
# carries no header to honor).  An instant re-issue is guaranteed to
# re-hit a still-active rate limit or overload, and at fleet scale
# synchronized re-issues amplify the very condition being retried
# through.  Module-level so tests can zero it.
_DRAIN_RETRY_BASE_DELAY = 0.5
# Native-reasoning block membership lives in providers._protocol
# (REASONING_BEARING_BLOCK_TYPES + has_reasoning_bearing_block, beside the
# drain's double-reasoning check); this layer consumes the shared
# predicate in :func:`synth_reasoning_block`.


class WirePreparationError(RuntimeError):
    """The caller's ``prepare_wire`` hook raised — a session-data fault.

    ``prepare_wire`` is deterministic caller-supplied lowering over the
    caller's own history, so its failure says nothing about the backend.
    Typing it here keeps the retry ladder from recording backend health
    over a bug that fails identically on every attempt.  The original
    exception rides ``__cause__``.
    """


class ModelAdmissionError(RuntimeError):
    """The caller's local admitted-request hook failed before dispatch.

    Unlike ``prepare_wire``, this hook may durably bind request context before
    the serving lane's capacity lease. Its failure is still a local lifecycle
    fault, never evidence that the selected model backend is unhealthy.
    """


class ModelContextLimitError(RuntimeError):
    """A fully prepared local request cannot fit the serving lane's context.

    This is checked after attachment materialization but before the provider
    capacity lease. It is a local request-shape outcome, not backend health.
    """


# --------------------------------------------------------------------------- #
# Lane resolution — the ONE place capability / extra-params / flag lookup
# happens.  ``ChatSession`` delegates its wrappers here; the judges build
# lanes directly (their #826-era mirror resolver is gone).
# --------------------------------------------------------------------------- #
def _get_config_or_none(registry: ModelRegistry | None, alias: str) -> Any | None:
    """One defensive ``get_config`` fetch shared by the lane resolvers.

    A miss (alias deleted or registry hot-reloaded mid-lookup) degrades to
    ``None`` — resolution paths must never crash a caller's construction:
    pre-extraction, a judge constructor read caps off the already-fetched
    ModelConfig and could not fail here, and a raise would stop that judge.
    """
    if not registry or not alias:
        return None
    try:
        return registry.get_config(alias)
    except Exception:
        log.debug("get_config failed for alias=%s; resolving without it", alias, exc_info=True)
        return None


def resolve_capabilities(
    provider: LLMProvider,
    model: str,
    alias: str,
    registry: ModelRegistry | None,
    *,
    cfg: Any | EllipsisType = ...,
) -> ModelCapabilities:
    """Provider static capabilities, merged with registry alias overrides.

    Only keys that name real :class:`ModelCapabilities` fields are applied —
    unknown keys in an operator's ``capabilities`` JSON are ignored rather
    than raising, because the registry accepts free-form dicts, and a
    malformed non-dict value degrades to "no overrides" (inherited from the
    judges' old mirror — capability resolution must never crash a judge
    turn).  *cfg* accepts a pre-fetched ModelConfig so a caller resolving
    several lane facets reads ONE config generation (see
    :func:`resolve_lane`); ``None`` means "fetched and missed" (no second
    lookup), and the ``...`` sentinel default means "fetch defensively for
    me".
    NOTE the window landmine documented on #826:
    ``ModelConfig.context_window`` is a separate top-level column and is
    deliberately NOT merged here; callers that need the operator window
    must read it off the config themselves.
    """
    caps = provider.get_capabilities(model)
    if cfg is ...:
        cfg = _get_config_or_none(registry, alias)
    if cfg is not None:
        caps = apply_capability_overrides(caps, getattr(cfg, "capabilities", None))
    return caps


_CAPABILITY_BOOL_STRINGS = {
    "true": True,
    "yes": True,
    "on": True,
    "1": True,
    "false": False,
    "no": False,
    "off": False,
    "0": False,
    "": False,
}


def apply_capability_overrides(caps: ModelCapabilities, overrides_raw: Any) -> ModelCapabilities:
    """Field-filtered merge of an operator ``capabilities`` dict onto *caps*.

    The ONE merge shared by the request path (:func:`resolve_capabilities`)
    and the admin-UI effort-ladder projection — callers holding a raw
    overrides dict use this directly instead of faking a ModelConfig.
    Unknown keys are ignored (the registry accepts free-form dicts) and a
    non-dict value degrades to "no overrides".

    Values landing on BOOL-defaulted fields are coerced: the capabilities
    dict is hand-edited JSON, and a string ``"false"`` is truthy — left
    raw it would silently FLIP every downstream truthiness read (a
    ``server_parses_reasoning: "false"`` typo turning the inline tag scan
    off is the #940 leak reopened by punctuation).  Recognized spellings
    map to their boolean, ints pass through ``bool()`` (0/1 rows), and an
    unrecognized value drops the key — the field keeps its default, the
    same degrade-not-crash posture as the non-dict case.
    """
    if isinstance(overrides_raw, dict) and overrides_raw:
        by_name = {f.name: f for f in fields(type(caps))}
        overrides: dict[str, Any] = {}
        for key, value in overrides_raw.items():
            fld = by_name.get(key)
            if fld is None:
                continue
            # bool check FIRST — bool is an int subclass, so the int arm
            # below would otherwise claim real booleans.
            if isinstance(fld.default, bool) and not isinstance(value, bool):
                if isinstance(value, int):
                    value = bool(value)
                elif isinstance(value, str) and value.strip().lower() in _CAPABILITY_BOOL_STRINGS:
                    value = _CAPABILITY_BOOL_STRINGS[value.strip().lower()]
                else:
                    continue
            overrides[key] = value
        if overrides:
            caps = replace(caps, **overrides)
    return caps


# Providers whose request shape carries an ``extra_body`` dict, so
# operator ``server_compat`` pins and template-kwarg reasoning levers
# reach the wire through it.  Real Anthropic and Google keep their own
# param paths inside their providers and must never be handed one.  THE
# membership test — shared by :func:`provider_extra_params` and the
# callers that layer their own pins onto a resolved lane, so the two
# cannot disagree about which lanes accept extra_body at all.
EXTRA_BODY_PROVIDERS: tuple[str, ...] = ("openai", "openai-compatible", "anthropic-compatible")


def provider_extra_params(
    provider: LLMProvider,
    registry: ModelRegistry | None,
    alias: str,
    *,
    cfg: Any | EllipsisType = ...,
) -> dict[str, Any] | None:
    """Operator ``server_compat["extra_body"]`` pins for the OpenAI-shaped
    lanes (and the anthropic-compatible lane, whose SDK also takes
    ``extra_body``).  Real Anthropic and Google keep their own param paths
    inside their providers.  Reasoning params (``enable_thinking`` /
    ``effort_param``) are NOT built here — the providers add them via
    ``merge_reasoning_template_kwargs`` from capabilities + the effort knob.
    *cfg* accepts a pre-fetched ModelConfig (see :func:`resolve_lane`).
    """
    from turnstone.core.server_compat import merge_server_compat

    if provider.provider_name not in EXTRA_BODY_PROVIDERS:
        return None
    if cfg is ...:
        cfg = _get_config_or_none(registry, alias)
    server_compat = getattr(cfg, "server_compat", None) if cfg is not None else None
    extra = merge_server_compat(None, server_compat if isinstance(server_compat, dict) else {})
    return extra or None


def _server_type_of(cfg: Any) -> str:
    """``server_compat.server_type`` off a fetched ModelConfig (``""`` on miss).

    Reads ``cfg.server_compat`` (the dedicated dataclass field hoisted by
    both model_registry loader paths) — NOT ``cfg.capabilities``.  The ONE
    reader of the field path: the Phase 5 gate in
    :func:`maybe_attach_vllm_chat_reasoning` and the synth-block source
    tagging in :func:`synth_reasoning_block` both go through here, so a
    loader shape change cannot desync them.
    """
    sc = getattr(cfg, "server_compat", None)
    if isinstance(sc, dict):
        return str(sc.get("server_type") or "")
    return ""


def _store_get_or_none(config_store: Any, key: str) -> Any | None:
    """Best-effort ConfigStore read for a lane rung: value or ``None``.

    A broken store degrades the rung to unset — settings lookups must
    never crash lane resolution.  The registered defaults for the
    sampling keys ARE the unset sentinels (``None`` / ``""``), so a
    never-stored key falls through the ladder instead of manufacturing
    a wire value (``ConfigStore.get`` returns the SettingDef default on
    a miss, never ``None`` for a registered key — the admin UI shows
    that same default, so sentinel defaults keep the UI and the wire in
    agreement).
    """
    try:
        return config_store.get(key)
    except Exception:
        log.debug("config_store %s lookup failed", key, exc_info=True)
        return None


def resolve_temperature_setting(cfg: Any | None, config_store: Any | None) -> float | None:
    """The operator rungs of the temperature assignment scheme.

    ``ModelConfig.temperature`` (the alias's per-model value; ``0.0`` is
    a valid explicit choice) → stored global ``model.temperature`` →
    ``None``.  ``None`` means no operator spoke: the field is omitted
    from the wire and the inference engine's own default applies.  Code
    never supplies a number here — the ONE resolver shared by
    :func:`resolve_lane`, the session factories, and the ``/model``
    switch, so every surface samples identically on the same alias.
    """
    temperature = getattr(cfg, "temperature", None) if cfg is not None else None
    if temperature is None and config_store is not None:
        temperature = _store_get_or_none(config_store, "model.temperature")
    return temperature


# The role rung coordinator sessions resolve reasoning effort through, both at
# creation (the console session factory) and on a ``/model`` switch.
COORDINATOR_EFFORT_KEY = "coordinator.reasoning_effort"


def resolve_effort_setting(
    cfg: Any | None,
    config_store: Any | None,
    *,
    role_key: str = "",
) -> str | None:
    """The operator rungs of the reasoning-effort assignment scheme.

    ``ModelConfig.reasoning_effort`` → *role_key* setting (a role-scoped
    override such as ``coordinator.reasoning_effort``) → stored global
    ``model.reasoning_effort`` → ``None``.  Empty string at any rung
    means "unset" (it is a valid settings choice meaning fall through),
    distinct from the explicit ``"none"`` effort value.  The in-code
    model-definition rung (``caps.default_reasoning_effort``) applies at
    the call site (:func:`model_turn`), NOT here — a lane's resolved
    effort is operator intent only.
    """
    effort = getattr(cfg, "reasoning_effort", None) if cfg is not None else None
    if not effort and config_store is not None and role_key:
        effort = _store_get_or_none(config_store, role_key)
    if not effort and config_store is not None:
        effort = _store_get_or_none(config_store, "model.reasoning_effort")
    return effort or None


def resolve_max_tokens_setting(cfg: Any | None, config_store: Any | None) -> int | None:
    """The operator rungs of the output-cap assignment scheme.

    ``ModelConfig.max_tokens`` (the alias's per-model value) → stored global
    ``model.max_tokens`` → ``None``.  Unlike the sampling keys, the setting's
    registered default is a number, so with a store this resolves to a number
    even when no operator spoke.  A broken store degrades the rung to unset.
    Callers bound the result by the model's advertised maximum output.
    """
    max_tokens = getattr(cfg, "max_tokens", None) if cfg is not None else None
    if max_tokens is None and config_store is not None:
        max_tokens = _store_get_or_none(config_store, "model.max_tokens")
    return max_tokens


def resolve_output_budget(binding: ResolvedModelBinding, config_store: Any | None) -> int:
    """The output cap of a model call that the framework makes: the model's own setting.

    The cap counts a model's reasoning as well as its answer, so no fixed figure suits every
    model: it cuts a thinking model off mid-thought and is arbitrary for one that does not think.
    It follows the model's own setting instead (:func:`resolve_max_tokens_setting`): the alias's
    ``max_tokens``, else the ``model.max_tokens`` setting, else, in a process without a settings
    store, that setting's registered default.  The terminal client is such a process: its
    ``--max-tokens`` reaches these calls as the ``max_tokens`` of the alias that it makes up
    for its model.  The model's advertised maximum output bounds the result.  The operator
    bounds the thinking itself with the effort setting on the alias.

    The result is not fitted to the context window.  The output guard's judge fits it itself;
    the other callers send it as it is, and an alias whose server refuses that needs a
    ``max_tokens``.
    """
    return lane_output_budget(
        binding.lane, resolve_max_tokens_setting(binding.config, config_store)
    )


def lane_output_budget(lane: ModelLane, setting: Any = None) -> int:
    """The rule of :func:`resolve_output_budget` for one lane and one setting.

    A lane without alias or settings store passes what its process has in place of
    ``model.max_tokens``, such as a command's ``--max-tokens``, or nothing.
    """
    ceiling = require_lane_capabilities(lane).max_output_tokens
    limit: int = setting if _counts(setting) else SETTINGS["model.max_tokens"].default
    # An alias's capabilities are free-form: a maximum that is no positive number bounds nothing.
    return min(limit, ceiling) if _counts(ceiling) else limit


def _counts(value: Any) -> bool:
    return isinstance(value, int) and value > 0


def resolve_replay_reasoning_to_model(
    registry: ModelRegistry | None,
    alias: str,
    *,
    caps: ModelCapabilities | None = None,
    cfg: Any | EllipsisType = ...,
) -> bool:
    """Operator ``ModelConfig.replay_reasoning_to_model`` for an alias.

    Miss-fallback is ``False``: with no registry / alias, or a raising
    lookup, the provider-side strip path runs — replaying reasoning text
    against an unknown operator preference is the worse default, and
    ``False`` matches the ``model_definitions`` server default so cold
    workstreams behave like unconfigured ones.

    With *caps* provided the operator flag is AND-gated with
    ``caps.supports_reasoning_replay`` (mirrors the gate in
    ``OpenAIResponsesProvider._build_kwargs``); omitted, the operator flag
    passes through unchanged for callers that haven't threaded caps.
    *cfg* follows the shared sentinel contract (``...`` = fetch for me,
    ``None`` = fetched-and-missed) so ``model_turn`` reads ONE config
    generation per call across both per-call flags.
    """
    if cfg is ...:
        cfg = _get_config_or_none(registry, alias)
    if cfg is None:
        return False
    operator_on = bool(getattr(cfg, "replay_reasoning_to_model", False))
    if caps is None:
        return operator_on
    return operator_on and bool(caps.supports_reasoning_replay)


def maybe_attach_vllm_chat_reasoning(
    messages: list[dict[str, Any]],
    provider: LLMProvider,
    registry: ModelRegistry | None,
    alias: str,
    *,
    cfg: Any | EllipsisType = ...,
) -> list[dict[str, Any]]:
    """Phase 5 of reasoning persistence: attach vLLM's non-standard
    ``reasoning`` field to outgoing assistant messages so a vLLM-served
    reasoning model threads CoT across turns.

    Three gates, all required: Chat-Completions provider (Responses and
    Anthropic have their own replay paths with loud-failure dual-gates);
    ``server_compat.server_type == "vllm"`` (canonical OpenAI / llama.cpp /
    sglang never see the field); operator ``replay_reasoning_to_model``.
    The static ``supports_reasoning_replay`` capability gate guarding
    Paths 1+2 is intentionally NOT applied here — vLLM's chat template
    silently drops ``reasoning`` when the template doesn't read
    ``reasoning_content``, so the gate would add friction without
    preventing the silent-failure misconfiguration it can't detect.

    Returns *messages* unchanged when any gate fails.
    """
    from turnstone.core.providers._openai_chat import OpenAIChatCompletionsProvider

    if not isinstance(provider, OpenAIChatCompletionsProvider):
        return messages
    if cfg is ...:
        cfg = _get_config_or_none(registry, alias)
    if cfg is None:
        return messages
    # Both gate fields read off the single ``cfg`` fetch (no second
    # ``get_config`` round-trip); the field path is owned by _server_type_of.
    if _server_type_of(cfg) != "vllm":
        return messages
    if not bool(getattr(cfg, "replay_reasoning_to_model", False)):
        return messages
    return attach_vllm_chat_reasoning_field(messages)


@dataclass(frozen=True)
class ModelLane:
    """A resolved model lane — what one loop's plant calls have in common.

    Binds the per-run-stable half of a call (provider, client, model,
    capabilities, extra_params) and carries *registry* so ``model_turn``
    can re-resolve the live per-call operator flags.  Frozen: a lane is a
    binding, not a mutable session.  Build one per loop (a ``_run_agent``
    invocation, a judge construction, a utility call site) — a model
    switch or a registry rebind is just a different ``ModelLane``.

    *alias* is the registry alias used for config resolution, ``""`` when
    the lane runs outside the registry (then every registry-backed pass
    degrades to its documented miss behavior). ``registry_generation`` is
    captured with the binding by :func:`resolve_model_binding`; zero is the
    explicit direct-lane value. Together with ``model`` those fields are the
    immutable serving identity stamped on a successful turn.

    *temperature* / *reasoning_effort* are the lane's OPERATOR-resolved
    sampling knobs — the assignment scheme's operator rungs only
    (per-model alias value → stored global setting → ``None``; see
    :func:`resolve_temperature_setting` / :func:`resolve_effort_setting`).
    ``None`` means no operator spoke.  For temperature that is terminal:
    the field is omitted from the wire and the inference engine's own
    default applies.  For effort, :func:`model_turn` applies exactly one
    more rung below the lane — the in-code model definition
    (``caps.default_reasoning_effort``) — before omitting; there is
    deliberately NO caller-supplied default rung (a code-chosen effort
    token is unvetted on local vocabularies).  House rule: code never
    pins either knob; callers pass an explicit value only when relaying
    an operator/user-resolved knob (the session's own value on the
    session-model lanes).
    """

    provider: LLMProvider
    client: Any
    model: str
    alias: str = ""
    capabilities: ModelCapabilities | None = None
    extra_params: dict[str, Any] | None = None
    registry: ModelRegistry | None = None
    # Registry snapshot paired atomically with alias/client/model/config by
    # ``resolve_model_binding``.  Zero is the explicit non-registry value.
    registry_generation: int = 0
    temperature: float | None = None
    reasoning_effort: str | None = None
    # Runtime credential resolver supplied by the host that owns OAuth state.
    # Kept on the lane because this synchronous module has no manager singleton.
    backend_auth_resolver: Callable[[str, ModelConfig | None], str | None] | None = None
    # The immutable model-definition snapshot paired with ``client`` and
    # ``provider``.  Dynamic credentials keep the principal/token live, but
    # audience, scopes, grant mode, and static-key presence must come from the
    # same registry generation as the endpoint they authenticate to. The
    # deployment-wide model.auth_fail_closed switch remains a live per-mint
    # policy read.
    backend_auth_config: ModelConfig | None = None
    # Stable per-alias registry gate.  The gate object survives hot-resizes,
    # so old and newly resolved lanes coordinate through one FIFO.
    admission: ModelAdmission | None = None


@dataclass(frozen=True)
class ResolvedModelBinding:
    """One coherent registry snapshot for a session-owned model binding.

    ``ModelLane`` carries the plant-call facets, including a reference to the
    immutable config snapshot used by dynamic backend authentication.  The full
    model config and registry generation also stay beside it as session
    lifecycle state.  Rebinding replaces this object as a unit.
    """

    lane: ModelLane
    config: ModelConfig | None
    registry_generation: int


@dataclass(frozen=True)
class ModelLaneDiagnostics:
    """Provider-facing diagnostic values projected from a lane."""

    provider_name: str
    provider_type: str
    model: str
    alias: str
    base_url: str


class ModelLaneInvariantError(RuntimeError):
    """A lane reached a plant call without its required resolved facets."""


def require_lane_capabilities(lane: ModelLane) -> ModelCapabilities:
    """Return resolved capabilities or fail through a production-safe check."""
    caps = lane.capabilities
    if caps is None:
        raise ModelLaneInvariantError(
            f"model lane {lane.alias or lane.model!r} has no resolved capabilities"
        )
    return caps


def _lane_window(lane: ModelLane, cfg: Any | None) -> int:
    """The largest window this lane is known to serve, or 0 when neither source names one.

    The capability table's window (a 200k default for any model id the table does not list)
    and the operator's model-definition row are separate facts by design; a bound that trusted
    the table alone would refuse legitimate counts on a lane the operator configured larger.
    A 0 window refuses every count (:func:`replayed_lane_tokens`): the bound fails closed
    rather than inventing a default the operator never set.
    """
    caps = lane.capabilities
    table = caps.context_window if caps is not None else 0
    row = getattr(cfg, "context_window", 0) or 0
    return max(int(table), int(row))


def replayed_lane_tokens(appended: int, lane: ModelLane, *, cfg: Any | None) -> int:
    """The provider's appended count as the turn records it, or 0 when the count is refused.

    A count larger than the lane's own window (:func:`_lane_window`), held under the decoder's
    cap (:data:`turnstone.core.trajectory.NATIVE_TOKENS_CAP`, no context window holds more), is
    a broken report and is refused through one logged warning carrying the bound applied and
    the lane's window, so an operator can tell a broken provider from a window mismatch.  A lane
    whose window neither source names (0) records nothing: the same warning, carrying the 0
    window, says why.

    The count is the input growth across the provider's own sampling passes: the output it fed
    back into its next pass plus the results, taken as reported, with no discount and no
    addition.  The fed-back output is also inside the completion count, so a turn is
    over-charged by that share, bounded by its completion count.  The accepted-turn charge
    (:func:`turnstone.core.compaction.accepted_turn_tokens`: the completion count plus this
    count) reads neither the blocks nor the reasoning-replay posture, which keeps the recorded
    count posture-independent: toggling the replay setting, or moving to a same-provider alias
    with the other setting, changes nothing about a turn already recorded.
    """
    if appended <= 0:
        return 0
    lane_window = _lane_window(lane, cfg)
    window = min(lane_window, NATIVE_TOKENS_CAP)
    if appended > window:
        log.warning(
            "native_lane.count_refused",
            alias=lane.alias,
            appended=appended,
            context_window=window,
            lane_window=lane_window,
        )
        return 0
    return native_tokens_from(appended)


def lane_producer(lane: ModelLane) -> str:
    """The provider name a lane's turns are produced under and replay their native lane to.

    The one spelling of that identity: the completion builder stamps it on the turn
    (``ProviderNative.producer``, ``ModelTurnResult.producer``) and the session's estimators
    compare the replay family of a turn's producer (:func:`replay_family`) against the serving
    lane's to decide whether the provider replays the turn's native lane.  The session never
    reaches into ``lane.provider`` itself.
    """
    return lane.provider.provider_name


def lane_diagnostics(lane: ModelLane) -> ModelLaneDiagnostics:
    """Return value-only diagnostic identity without leaking plant handles."""
    raw_url = str(
        getattr(lane.client, "base_url", None) or getattr(lane.client, "_base_url", None) or "?"
    )
    return ModelLaneDiagnostics(
        provider_name=lane.provider.provider_name,
        provider_type=type(lane.provider).__name__,
        model=lane.model,
        alias=lane.alias,
        base_url=raw_url,
    )


def lane_error_is_retryable(lane: ModelLane, exc: BaseException) -> bool:
    """Whether *exc* is retryable according to the lane that raised it."""
    return type(completion_cause(exc)).__name__ in lane.provider.retryable_error_names


def same_model_lane_binding(left: ModelLane, right: ModelLane) -> bool:
    """Whether two lanes name the same provider/client/model binding.

    Capabilities, extra parameters, and sampling facets deliberately do not
    participate: the owning ``ResolvedModelBinding.config`` value detects those
    changes while a generation-only no-op retains the exact old lane object.
    """
    return (
        left.client is right.client
        and left.provider is right.provider
        and left.model == right.model
        and left.alias == right.alias
        and left.admission is right.admission
    )


def lane_matches_explicit_handles(lane: ModelLane, client: Any, model: str) -> bool:
    """Whether legacy constructor handles describe exactly *lane*.

    ``ChatSession`` accepts the duplicate ``client`` and ``model`` arguments
    for API compatibility, but provider-facing handle inspection stays inside
    this boundary module.  Callers use this predicate only to reject a torn or
    foreign :class:`ResolvedModelBinding`; plant work still receives the lane.
    """
    return lane.client is client and lane.model == model


def lane_thinking_suppressed(lane: ModelLane) -> bool:
    """True when *lane* gets the bounded-artifact no-reasoning posture.

    THE gate for :func:`lane_without_thinking` — exposed so a caller that
    relays its own effort knob (``_utility_completion``'s web-fetch
    relay) can zero the caller rung under exactly the same condition the
    lane rungs are zeroed under, instead of re-deriving it.  False when
    the backend segregates reasoning (``server_parses_reasoning`` —
    reasoning then costs the artifact nothing and the operator's knobs
    stand), when the lane carries no resolved capabilities, or on
    providers that take no ``extra_body`` (real Anthropic/Google shape
    their own thinking params).
    """
    caps = lane.capabilities
    return (
        caps is not None
        and not caps.server_parses_reasoning
        and lane.provider.provider_name in EXTRA_BODY_PROVIDERS
    )


def caps_scan_inline_reasoning(caps: ModelCapabilities | None) -> bool:
    """THE inline tag-scan gate — the single spelling of the #978 rule.

    Scan ``<think>`` tags out of the content stream unless the
    capabilities declare that the server segregates reasoning itself
    (``server_parses_reasoning``); no declaration keeps the
    passthrough-server default: scan.  Shared by the drain seam, the
    interactive display splitter, and the title peel, so no two
    consumers can read one stream differently.
    """
    return caps is None or not caps.server_parses_reasoning


def lane_scans_inline_reasoning(lane: ModelLane | None) -> bool:
    """:func:`caps_scan_inline_reasoning` over a lane (no lane yet = scan)."""
    return caps_scan_inline_reasoning(lane.capabilities if lane is not None else None)


def lane_without_thinking(lane: ModelLane) -> ModelLane:
    """*lane* with every reasoning request it owns turned OFF.

    For the bounded-artifact lanes (the session's ``_utility_completion``:
    title, compaction, web-fetch extraction): a server that does not
    segregate reasoning leaves it in ``content``, and when it arrives
    UNMARKED — no tags, no ``reasoning_content`` — the drain seam cannot
    lift it out, so it lands in the artifact (#940).  Asking for no
    reasoning is the only lever that survives that, so when
    :func:`lane_thinking_suppressed` holds, EVERY channel this lane
    controls goes silent:

    - the declared template toggle is pinned ``False``
      (:func:`thinking_off_template_kwargs` — the alias's OWN key, never
      a guessed one), layered into the already-resolved ``extra_params``
      (no second config fetch) over any operator ``server_compat``
      thinking flag — that flag speaks for the answering lane, and these
      calls are not it.  The provider's own injection only
      ``setdefault``s, so the pin also beats the ``adaptive`` branch's
      unconditional ``true``;
    - the lane's operator effort rung and the model definition's
      ``default_reasoning_effort`` rung are cleared, so ``model_turn``
      resolves NO effective effort and neither the flat
      ``reasoning_effort`` param (effort-passthrough boxes) nor the
      graded template ``effort_param`` is emitted — an effort value
      beside a pinned-off toggle re-requests the reasoning the pin just
      declined, and on toggle-less templates the effort key alone is a
      reasoning request.  Where a box reasons unconditionally (no toggle,
      no effort semantics), omitting the knobs at least never asks for
      MORE — the remediation there is server-side
      (``server_parses_reasoning`` once a parser is configured).

    Callers relaying a caller-rung effort must zero it under the same
    predicate — see :func:`lane_thinking_suppressed`.
    """
    if not lane_thinking_suppressed(lane):
        return lane
    caps = require_lane_capabilities(lane)
    extra = lane.extra_params
    off = thinking_off_template_kwargs(caps.thinking_mode, caps.thinking_param)
    if off:
        extra = dict(lane.extra_params or {})
        raw_ctk = extra.get("chat_template_kwargs")
        ctk = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
        ctk.update(off)
        extra["chat_template_kwargs"] = ctk
    return replace(
        lane,
        extra_params=extra,
        reasoning_effort=None,
        capabilities=replace(caps, default_reasoning_effort=""),
    )


def resolve_lane(
    provider: LLMProvider,
    client: Any,
    model: str,
    *,
    alias: str = "",
    registry: ModelRegistry | None = None,
    registry_generation: int = 0,
    capabilities: ModelCapabilities | None = None,
    extra_params: dict[str, Any] | None | EllipsisType = ...,
    cfg: ModelConfig | None | EllipsisType = ...,
    config_store: Any | None = None,
    backend_auth_resolver: Callable[[str, ModelConfig | None], str | None] | None = None,
    admission: ModelAdmission | None = None,
) -> ModelLane:
    """Build a :class:`ModelLane`, resolving what the caller didn't supply.

    *capabilities* / *extra_params* accept pre-resolved values so callers
    that already ran the resolution (the session's cached primary caps, an
    agent run's per-alias resolution) don't pay for or drift from a second
    pass.  ``...`` (the sentinel default) means "resolve for me" —
    ``None`` is a valid resolved value for *extra_params*.

    The lane sampling knobs resolve through the shared operator rungs
    (:func:`resolve_temperature_setting` / :func:`resolve_effort_setting`
    — the SAME resolvers the session factories and the ``/model`` switch
    use, so a judge or single-shot lane samples exactly like the main
    loop on the same model): the alias's per-model value, else the
    operator's stored global setting when *config_store* is supplied,
    else ``None``.  The registered defaults for both settings are the
    unset sentinels, so an untouched install resolves ``None`` — the
    providers then OMIT the field and the inference engine's own default
    applies.

    All resolved facets read ONE defensively-fetched ModelConfig, so a
    registry hot-reload mid-resolution cannot mix config generations, and
    an alias that raced away degrades every facet to its miss behavior
    instead of raising into the caller's constructor.
    """
    resolved_cfg = _get_config_or_none(registry, alias) if cfg is ... else cfg
    caps = capabilities or resolve_capabilities(provider, model, alias, registry, cfg=resolved_cfg)
    extra = (
        provider_extra_params(provider, registry, alias, cfg=resolved_cfg)
        if extra_params is ...
        else extra_params
    )
    if admission is None and registry is not None and alias:
        # Direct registry-backed lane rebuilds (notably judge sampling lanes)
        # still join the alias's stable gate.  Duck-typed test registries may
        # manufacture attributes dynamically, hence the concrete type check.
        try:
            candidate = registry.get_admission(alias)
        except Exception:
            candidate = None
        if isinstance(candidate, ModelAdmission):
            admission = candidate
    return ModelLane(
        provider=provider,
        client=client,
        model=model,
        alias=alias,
        capabilities=caps,
        extra_params=extra,
        registry=registry,
        registry_generation=registry_generation,
        temperature=resolve_temperature_setting(resolved_cfg, config_store),
        reasoning_effort=resolve_effort_setting(resolved_cfg, config_store),
        backend_auth_resolver=backend_auth_resolver,
        backend_auth_config=resolved_cfg,
        admission=admission,
    )


def resolve_model_binding(
    registry: ModelRegistry,
    alias: str,
    *,
    config_store: Any | None = None,
    backend_auth_resolver: Callable[[str, ModelConfig | None], str | None] | None = None,
) -> ResolvedModelBinding:
    """Resolve every stable session-binding facet from one registry snapshot."""
    # ``ModelRegistry`` accepts the empty spelling as "use the default", but
    # the lane must carry the concrete alias it actually resolved.  Leaving an
    # empty alias on a default binding disables registry-backed live flags and
    # delegated backend authentication on every later plant call.
    effective_alias = alias or registry.default
    resolved: Any = registry.resolve_binding(effective_alias)
    if len(resolved) == 6:
        client, model, cfg, provider, admission, generation = resolved
    else:
        # Compatibility for lightweight registry fakes that predate admission;
        # real ModelRegistry snapshots always take the six-value branch.
        client, model, cfg, provider, generation = resolved
        admission = None
    lane = resolve_lane(
        provider,
        client,
        model,
        alias=effective_alias,
        registry=registry,
        registry_generation=generation,
        cfg=cfg,
        config_store=config_store,
        backend_auth_resolver=backend_auth_resolver,
        admission=admission,
    )
    return ResolvedModelBinding(lane=lane, config=cfg, registry_generation=generation)


# --------------------------------------------------------------------------- #
# Re-ingest helpers — response → assistant Turn with the native lane.
# --------------------------------------------------------------------------- #
def ensure_tool_call_ids(tool_calls: list[dict[str, Any]] | dict[int, dict[str, Any]]) -> None:
    """Fill in missing tool call IDs with synthetic UUIDs.

    Some local servers (llama.cpp, older vLLM) omit or leave the id blank;
    an empty tool_call_id corrupts subsequent turns because the matching
    tool-result message can't reference the call.
    """
    items = tool_calls.values() if isinstance(tool_calls, dict) else tool_calls
    for tc in items:
        if not tc.get("id"):
            tc["id"] = f"call_{uuid.uuid4().hex}"


def _client_tool_blocks(provider_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The native blocks of the calls that run here, in the order of the ``tool_calls`` mirror."""
    return [
        b
        for b in provider_blocks
        if isinstance(b, dict) and b.get("type") in _CLIENT_TOOL_CALL_BLOCK_TYPES
    ]


def backfill_blank_native_tool_ids(
    provider_blocks: list[dict[str, Any]],
    mirror_calls: list[dict[str, Any]],
) -> bool:
    """Manufacture ids for BLANK-id native client tool blocks from the
    uuid-back-filled mirror, restoring the native↔mirror id agreement that
    the blank-id drop rule otherwise enforces by discarding the lane.

    Pairing is positional: the native client tool blocks and the
    ``tool_calls`` mirror are built from the same response in the same
    iteration on every lane (the #825 pairing invariant, the same 1:1
    ordering the durable-subturn re-mint design relies on).  Only a BLANK
    id is ever written — a non-blank provider id may sit under a reasoning
    signature and is never rewritten, which inherently protects the
    signed-lane providers (Anthropic never emits blank ids; the observed
    blank-id servers are Chat-Completions locals and Google's OpenAI-compat
    endpoint, whose fidelity blocks are plain mirror-shaped dicts).

    Returns ``True`` when the pairing matched and every client block now
    carries an id — the caller may then keep the full native lane
    (``thought_signature`` survives, unblocking the Gemini judge's evidence
    loop).  Returns ``False`` on any count mismatch, leaving the caller to
    the total reasoning_text-only drop, which remains the safe fallback the
    #825 review converged on.
    """
    client_blocks = _client_tool_blocks(provider_blocks)
    if len(client_blocks) != len(mirror_calls):
        return False
    for block, tc in zip(client_blocks, mirror_calls, strict=True):
        if not block.get("id"):
            block["id"] = tc["id"]
    return all(b.get("id") for b in client_blocks)


def renumber_repeated_calls(
    mirror_calls: list[dict[str, Any]], provider_blocks: list[dict[str, Any]], taken: set[str]
) -> bool:
    """Give each call whose id is in *taken* an id of its own, for good, and add them all to it.

    Some servers number the calls of every reply from the start (``call_0``), and a model that
    writes its ids itself can write one twice.  Everything stored and shown about a call goes by
    its id: a second ``call_0`` would get the verdict and the output of the first.

    Every later request sends the new id, so the call's native block takes it as well, and a
    conversation that is loaded again needs no record of the server's own.  It has the form of
    the server's: some templates print the id into the prompt, where the model goes on from it
    (``functions.bash:0``), and some refuse any but nine letters and digits.

    Returns ``False`` when a call got a new id and its native block can't be told: that lane has
    to go, as one with blank ids does.
    """
    given = [tc["id"] for tc in mirror_calls]
    for tc in mirror_calls:
        tc["id"] = _next_free_id(tc["id"], taken)
        taken.add(tc["id"])
    client_blocks = _client_tool_blocks(provider_blocks)
    if not client_blocks or given == [tc["id"] for tc in mirror_calls]:
        return True
    if len(client_blocks) != len(mirror_calls):
        return False
    for block, tc in zip(client_blocks, mirror_calls, strict=True):
        block["call_id" if block["type"] == "function_call" else "id"] = tc["id"]
    return True


def _next_free_id(call_id: str, taken: set[str]) -> str:
    """*call_id*, or if that is *taken*, the next free one: the number at its end counts on.

    An id without a number gives up its last character for one.  A longer number makes the id longer.
    """
    stem = call_id.rstrip("0123456789")
    digits = call_id[len(stem) :]
    if not digits:
        stem, digits = stem[:-1], "0"
    number = int(digits)
    while call_id in taken:
        number += 1
        call_id = f"{stem}{number:0{len(digits)}d}"
    return call_id


def synth_reasoning_block(
    provider_blocks: list[dict[str, Any]],
    reasoning_parts: list[str],
    *,
    registry: ModelRegistry | None = None,
    alias: str = "",
    cfg: Any | EllipsisType = ...,
) -> list[dict[str, Any]]:
    """Stamp captured loose reasoning text as a synthetic ``reasoning_text``
    block when no reasoning-bearing block already exists.

    Anthropic (native ``thinking``) and OpenAI Responses (native
    ``reasoning`` items) need no synthesis.  The Chat-Completions lanes
    (vLLM ``--reasoning-parser``, llama.cpp ``reasoning_format``, Gemini's
    OpenAI-compat ``reasoning_content``) surface reasoning only as loose
    text; without this synth it would be visible live and invisible on
    reload.

    Tests for reasoning-bearing types specifically and APPENDS rather than
    replacing: GoogleProvider attaches raw tool_call dicts as
    ``provider_blocks`` for ``thought_signature`` round-trip, and an
    earlier any-blocks bail-out silently lost reasoning on Google turns.
    The synthetic block is ``type="reasoning_text"`` (NOT ``"thinking"``)
    so cross-model resumption onto Anthropic drops it at the shape filter
    instead of 400ing on an unsigned thinking block.  ``source`` tags the
    originating server type — informational metadata for UI rehydration.
    """
    text = "".join(reasoning_parts)
    if not text.strip():
        return provider_blocks
    if has_reasoning_bearing_block(provider_blocks):
        # Routine on native-reasoning lanes: reasoning_delta text is the
        # MIRROR of the native block there, so bailing is the correct
        # no-op, not an anomaly.  The genuinely anomalous shape —
        # inline-EXTRACTED text alongside a native block — is logged at
        # the drain, where extraction is distinguishable.
        return provider_blocks
    block: dict[str, Any] = {"type": "reasoning_text", "text": text}
    if cfg is ...:
        cfg = _get_config_or_none(registry, alias)
    server_type = _server_type_of(cfg) if cfg is not None else ""
    if server_type:
        block["source"] = server_type
    return [*provider_blocks, block]


def finalize_provider_blocks(
    provider_blocks: list[dict[str, Any]],
    reasoning_parts: list[str],
    *,
    has_tool_calls: bool,
    had_blank_ids: bool = False,
    registry: ModelRegistry | None = None,
    alias: str = "",
    cfg: Any | EllipsisType = ...,
) -> list[dict[str, Any]]:
    """Finalize an assistant turn's provider-native block lane.

    Synthesizes the path-3 ``reasoning_text`` block when reasoning arrived
    only as loose text, then enforces the native↔tool_calls mirror in
    memory — a truncation that cleared ``tool_calls`` can leave an orphan
    client ``tool_use`` in the captured blocks, which a same-provider
    replay would send with no matching ``tool_result`` (same gate as
    ``storage._utils.normalize_native_for_save``, the save-time
    chokepoint).

    *had_blank_ids* is the OTHER direction of that mirror: the
    :func:`ensure_tool_call_ids` back-fill reaches only the ``tool_calls``
    mirror, so an id-bearing native block still carrying a blank id
    desyncs from the mirror and the results on replay (Anthropic orphans
    the result and 400s; the Google swap re-fills a fresh id and drops the
    real result) — and on the Messages translator a partially-surviving
    lane REPLACES the rebuilt content wholesale, so a lane missing its
    ``tool_use`` would orphan every mirrored call.  ``model_turn`` first
    attempts the pairwise repair (:func:`backfill_blank_native_tool_ids`,
    manufactured ids written into the blank native blocks) and only passes
    ``had_blank_ids=True`` when the repair could not pair; on that path
    the ONLY block kept is the loose-text ``reasoning_text`` synth: it
    carries no id, it is shape-invalid on the Messages translator by
    design, and real-world blank-id servers are Chat-Completions locals
    whose reasoning IS that loose text.

    The ONE builder every harness shares: the main-loop stream accumulator,
    the sub-agent loop, and (via :func:`model_turn`) the judges finalize
    their captured blocks here, so native-lane assembly cannot drift.
    Returns a possibly-empty list; callers attach it only when non-empty.
    """
    provider_blocks = synth_reasoning_block(
        provider_blocks, reasoning_parts, registry=registry, alias=alias, cfg=cfg
    )
    if not provider_blocks:
        return provider_blocks
    if had_blank_ids:
        # The completion builder charges the lane off this flag: a collapsed lane records no
        # appended count, because the blocks that count paid for are dropped right here.
        return [
            b for b in provider_blocks if isinstance(b, dict) and b.get("type") == "reasoning_text"
        ]
    if not has_tool_calls:
        return strip_orphan_client_tool_blocks(provider_blocks)
    return provider_blocks


# --------------------------------------------------------------------------- #
# The arrow.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ToolOffer:
    """The tools one request offered the model: what a reply to that request may call.

    Built from the tool list the plant call hands the provider for that request (:meth:`of`), so
    no caller records it and none can record a different list, and tool dispatch refuses a call
    that names anything else. *names* is every tool in that list. *deferred* is the part of it
    sent for the provider's own tool search to load rather than shown outright: those tools can
    be called, and a refusal leaves them to tool search instead of listing them.

    The list is read before a provider adapter lowers it. An adapter that turns an entry into a
    feature the provider runs itself (a hosted web search in place of the ``web_search``
    function) leaves the name in the offer: the request offered that tool, in the provider's
    form.
    """

    names: frozenset[str] = frozenset()
    deferred: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        tools: Iterable[Mapping[str, Any]] | None,
        deferred_names: Iterable[str] | None = None,
    ) -> ToolOffer:
        """The offer a request makes by sending *tools*, *deferred_names* of them deferred."""
        names = frozenset(
            name
            for tool in tools or ()
            if isinstance(name := (tool.get("function") or {}).get("name"), str) and name
        )
        return cls(names=names, deferred=frozenset(deferred_names or ()) & names)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    @property
    def shown(self) -> frozenset[str]:
        """The tools offered outright: every one but those left to tool search."""
        return self.names - self.deferred


@dataclass(frozen=True, slots=True)
class ModelTurnResult:
    """One plant call's outcome.

    *turn* is the canonical product — an assistant Turn with minted tool
    ids and the finalized native lane, ready to append to the caller's
    trajectory.  *tool_calls* is the raw wire-shaped mirror (the same
    post-mint dict objects) kept for execution dispatch, which consumes
    ``function.name`` / ``function.arguments`` dicts everywhere today.
    *finish_reason* / *usage* are transport facts, not trajectory content
    — which is why they ride the result, not the Turn.

    *offer* is the tool list of the request this result answers, recorded by the same call that
    sent it. Whoever executes *tool_calls* hands dispatch this offer, never a set of its own: a
    retry sends a rebuilt list, and the offer that counts is the one the model was answering. It
    has no default, so no result exists without it.

    *wire_msgs* is the exact lowered list handed to ``create_streaming``,
    after every pass including the caller's ``prepare_wire`` — the main
    loop's token-table calibration reads it so chars-per-token is
    computed against what the provider actually counted, lowerings the
    caller cannot see included.

    *provenance* is the immutable serving alias / backend model id / registry
    generation / acting-principal tuple. The same JSON-safe value is stamped
    on ``turn.meta.extra["provenance"]`` before this result leaves the plant
    call, so a later registry or shared-workstream rebind cannot relabel an
    accepted turn at commit time. *producer* and *serving_model* remain the
    provider-native and compatibility projections of that serving lane.

    *tool_def_chars* is the serialized size of the final provider-native tool
    definitions handed to that serving lane.  The session's token calibration
    combines it with ``wire_msgs``; carrying both prevents a fallback response
    from being calibrated against the primary lane's different tool posture or
    against the pre-adapter tool schema.
    """

    turn: Turn
    finish_reason: str
    usage: UsageInfo | None
    tool_calls: list[dict[str, Any]]
    offer: ToolOffer
    provenance: TurnProvenance = field(default_factory=TurnProvenance)
    wire_msgs: list[dict[str, Any]] | None = None
    producer: str = ""
    serving_model: str = ""
    tool_def_chars: int | None = None
    # None means the adapter did not report its final request's tool posture.
    native_tools_enabled: bool | None = None
    reasoning_chars: int = 0
    native_reasoning: bool = False

    @property
    def content(self) -> str:
        """The assistant text — convenience mirror of ``turn.text``."""
        return self.turn.text


def is_empty_completion(result: ModelTurnResult) -> bool:
    """An ordinary stop with no answer, tool proposal, or other known output.

    Reasoning alone cannot answer the user. Unknown native blocks are preserved
    as output; this is a structural check, never a judgment of task completion.
    """
    if result.finish_reason != "stop" or result.tool_calls or result.turn.tool_calls:
        return False
    if any(not isinstance(block, TextBlock) or block.text.strip() for block in result.turn.content):
        return False

    def reasoning_or_text(block: Any) -> bool:
        if not isinstance(block, dict):
            return False
        kind = block.get("type")
        if not isinstance(kind, str):
            return False
        if kind in REASONING_BEARING_BLOCK_TYPES:
            return True
        # Known text blocks are replay copies of the canonical answer checked
        # above. They still contain any inline thinking tags the drain parsed
        # out; treating those raw bytes as an answer would bypass recovery.
        return kind in ("text", "output_text") and isinstance(block.get("text"), str)

    for block in result.turn.native.blocks if result.turn.native else ():
        if reasoning_or_text(block):
            continue
        if isinstance(block, dict) and block.get("type") == "message":
            parts = block.get("content")
            if isinstance(parts, list) and all(reasoning_or_text(part) for part in parts):
                continue
        return False
    return True


def cap_tool_calls(result: ModelTurnResult, max_calls: int) -> tuple[list[dict[str, Any]], Turn]:
    """Degenerate-repetition guard shared by the bounded tool loops (eval,
    optimizer analyst): cap the mirror at *max_calls* and return the turn to
    append.  A capped turn is rebuilt WITHOUT its native lane — a full lane
    beside a truncated mirror would replay orphan native tool blocks the
    mirror no longer carries (the same native↔mirror rule
    :func:`finalize_provider_blocks` enforces).
    """
    capped = result.tool_calls[:max_calls]
    turn = result.turn
    if len(result.tool_calls) > len(capped):
        turn = replace(
            turn,
            tool_calls=turn.tool_calls[: len(capped)],
            native=None,
        )
    return capped, turn


def _tee_chunks(
    chunks: Iterator[StreamChunk],
    on_chunk: Callable[[StreamChunk], None],
    *,
    protect_local_errors: bool = False,
) -> Iterator[StreamChunk]:
    """Surface each chunk to *on_chunk* before the drain accumulates it.

    Sits UPSTREAM of ``drain_stream``'s ``transport_guarded`` wrapper, so
    the callback sees exactly the sequence the assembler consumes: no
    more (a transport death raises at ``next()`` and never reaches the
    callback) and no fewer (a callback raise at chunk N — the
    cancellation path — discards N from display and assembly alike).
    Product callback faults are wrapped before transport normalization can
    mistake them for a provider failure. Cancellation passes through untouched.
    """
    for sc in chunks:
        try:
            on_chunk(sc)
        except Exception as error:
            if protect_local_errors and not isinstance(
                error, (ModelTurnLocalError, DeadlineCancelledError)
            ):
                raise ModelTurnLocalError(error, stage="stream callback") from error
            raise
        yield sc


def _raise_if_aborted(cancel_ref: Any, lane: ModelLane) -> None:
    """Refuse to go on with a call whose caller has already gone away (#972).

    Duck-typed on the same ``aborted`` predicate the recovery gate reads, so
    a ``None`` ref — most lanes — and a plain-list ref stay legal.  One
    definition, read at every point in :func:`model_turn` that could spend
    on an abandoned call: entry, after each lowering and admission step,
    immediately before ``create_streaming``, after an accepted result, and
    on every tick of a recovery backoff.  Nothing interrupts a mint already
    under way; the read before dispatch turns an abort during that mint into
    a skipped request rather than a sent one.

    The raised message is control flow, not prose.  ``is_context_overflow``
    classifies an exception class it does not recognize by TEXT, so
    context-window vocabulary here would read downstream as a real
    overflow and send the compaction lane subdividing.
    """
    if not getattr(cancel_ref, "aborted", False):
        return
    log.debug("model_turn.abort_before_dispatch", model=lane.model, alias=lane.alias)
    raise DeadlineCancelledError("cancel_ref aborted before dispatch")


class RefusingModelClient:
    """Base for a lane client no call may reach, such as a held session's (#1359).

    :func:`model_turn` and :func:`lane_call_client` raise its :meth:`refusal`
    before any lowering hook, attachment work, capacity lease or credential
    mint, so a lane carrying one costs nothing before it refuses.
    """

    def refusal(self) -> Exception:
        """The exception a call on this client raises."""
        raise NotImplementedError


def _raise_if_refusing(lane: ModelLane) -> None:
    client = lane.client
    if isinstance(client, RefusingModelClient):
        raise client.refusal()


def lane_call_client(
    lane: ModelLane,
    *,
    backend_auth_token: str | None = None,
    cancel_ref: Any = None,
) -> Any:
    """Return the per-call SDK client for one coherent model lane.

    Dynamic credentials are resolved against the lane's pinned config and
    installed with ``with_options``, which reuses the registry client's
    transport.  The returned clone is therefore not independently closed.
    Cancellation is checked on both sides of the potentially blocking mint.
    A lane whose client refuses calls (:class:`RefusingModelClient`) raises
    its refusal before the mint.
    """
    _raise_if_aborted(cancel_ref, lane)
    _raise_if_refusing(lane)
    resolved_backend_auth = backend_auth_token
    if resolved_backend_auth is None and lane.backend_auth_resolver is not None:
        try:
            resolved_backend_auth = lane.backend_auth_resolver(
                lane.alias,
                lane.backend_auth_config,
            )
        except Exception:
            # Stop owns the boundary even when the blocking mint completes by
            # raising an authentication error. Without this read, the same
            # abort is masked only on successful mints while a failed mint is
            # misreported to the operator as a backend-auth outage.
            _raise_if_aborted(cancel_ref, lane)
            raise
        _raise_if_aborted(cancel_ref, lane)
    call_client = (
        lane.client.with_options(api_key=resolved_backend_auth)
        if resolved_backend_auth
        else lane.client
    )
    _raise_if_aborted(cancel_ref, lane)
    return call_client


def _prepare_wire_for_lane(
    messages: list[dict[str, Any]],
    lane: ModelLane,
    prepare_wire: Callable[[list[dict[str, Any]], ModelLane], list[dict[str, Any]]] | None,
    *,
    cfg: Any | None,
) -> list[dict[str, Any]]:
    """Apply caller lowering and the lane's final deterministic projection.

    Lowering failures retain only the exception class on the wrapper because a
    caller-owned error message can quote stored conversation content. The cause
    remains available to tracebacks without leaking through operator surfaces.
    """
    prepared = messages
    if prepare_wire is not None:
        try:
            prepared = prepare_wire(prepared, lane)
        except (ModelTurnLocalError, DeadlineCancelledError):
            raise
        except Exception as prep_err:
            raise WirePreparationError(type(prep_err).__name__) from prep_err
    return maybe_attach_vllm_chat_reasoning(
        prepared,
        lane.provider,
        lane.registry,
        lane.alias,
        cfg=cfg,
    )


def _ingest_completion(
    result: CompletionResult,
    lane: ModelLane,
    *,
    mint: Callable[[str], str] | None,
    wire_id_map: dict[str, str] | None,
    acting_principal_id: str,
    cfg: Any | None,
    wire_msgs: list[dict[str, Any]],
    request_metrics: ProviderRequestMetrics | None,
    tools: list[dict[str, Any]] | None,
    deferred_names: frozenset[str] | None = None,
    taken_call_ids: Callable[[], set[str]] | None = None,
) -> ModelTurnResult:
    """Build the canonical turn from a completed provider attempt."""
    raw_calls: list[dict[str, Any]] = list(result.tool_calls or [])
    # Record blanks BEFORE the uuid back-fill: a back-filled id exists only
    # in the tool_calls mirror until the pairwise native repair below runs.
    had_blank_ids = any(not tc.get("id") for tc in raw_calls)
    ensure_tool_call_ids(raw_calls)
    if had_blank_ids and backfill_blank_native_tool_ids(result.provider_blocks, raw_calls):
        # The native client blocks now carry the manufactured ids — the
        # mirror, the native lane, and (via the map-restored wire) the tool
        # results agree again, so the lane can be kept: thought_signature
        # survives on Google's blank-id compat responses instead of the
        # turn degrading to loose reasoning text.
        had_blank_ids = False
    if raw_calls and taken_call_ids is not None:
        paired = renumber_repeated_calls(raw_calls, result.provider_blocks, taken_call_ids())
        had_blank_ids = had_blank_ids or not paired
    if mint is not None:
        if wire_id_map is None:
            raise ModelLaneInvariantError("tool-call id minting requires an id recovery map")
        for tc in raw_calls:
            original_id = tc["id"]
            minted = mint(original_id)
            if minted != original_id:
                tc["id"] = minted
                # Recovery is by MAP ONLY — never string-split the mint
                # (parent and original are provider-controlled strings
                # that may themselves contain the delimiter).
                wire_id_map[minted] = original_id

    tool_calls = tuple(
        ToolCall(
            id=tc["id"],
            name=tc.get("function", {}).get("name", ""),
            arguments=tc.get("function", {}).get("arguments", ""),
        )
        for tc in raw_calls
    )
    # Carry the provider-native lane (thinking blocks, signatures, Responses
    # reasoning items, synthesized ``reasoning_text``) so a multi-turn caller
    # keeps its reasoning continuity instead of re-reasoning each turn.
    # ``producer`` is the lane's own provider: a loop is pinned to one
    # provider, so blocks always replay to the backend that produced them
    # (translators' per-block shape filters drop anything foreign).
    native_reasoning = has_reasoning_bearing_block(result.provider_blocks)
    native_blocks = finalize_provider_blocks(
        result.provider_blocks,
        [result.reasoning],
        has_tool_calls=bool(raw_calls),
        had_blank_ids=had_blank_ids,
        registry=lane.registry,
        alias=lane.alias,
        cfg=cfg,
    )
    producer = lane_producer(lane)
    native = (
        ProviderNative(producer=producer, blocks=tuple(native_blocks)) if native_blocks else None
    )
    provenance = TurnProvenance(
        model_alias=lane.alias,
        backend_model_id=lane.model,
        registry_generation=lane.registry_generation,
        acting_principal_id=acting_principal_id,
    )
    turn = Turn.assistant(result.content or "", tool_calls=tool_calls, native=native)
    turn.meta.extra[PROVENANCE_META_KEY] = provenance.to_meta()
    # The native lane's replay cost: what the provider appended inside this
    # response (server-side search results) that the next request carries
    # back with the blocks.  The chars-per-token measure cannot see those
    # blocks, so the turn keeps the provider's own count for the estimators,
    # bounded to what the next request can actually replay.  Recorded only
    # when a lane survives to be replayed: a collapse on unpairable blank ids
    # keeps only the synthesized reasoning block, none of which the count
    # paid for.
    if native is not None and not had_blank_ids and result.usage is not None:
        native_tokens = replayed_lane_tokens(result.usage.appended_prompt_tokens, lane, cfg=cfg)
        if native_tokens:
            turn.meta.extra[NATIVE_TOKENS_META_KEY] = native_tokens
    return ModelTurnResult(
        turn=turn,
        finish_reason=result.finish_reason,
        usage=result.usage,
        tool_calls=raw_calls,
        offer=ToolOffer.of(tools, deferred_names),
        provenance=provenance,
        wire_msgs=wire_msgs,
        producer=producer,
        serving_model=lane.model,
        tool_def_chars=(
            request_metrics.serialized_tool_chars
            if request_metrics
            else serialized_tool_chars(tools)
        ),
        native_tools_enabled=request_metrics.native_tools_enabled if request_metrics else None,
        reasoning_chars=len(result.reasoning or ""),
        native_reasoning=native_reasoning,
    )


def model_turn(
    lane: ModelLane,
    turns: Sequence[Turn],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    mint: Callable[[str], str] | None = None,
    wire_id_map: dict[str, str] | None = None,
    taken_call_ids: Callable[[], set[str]] | None = None,
    resolve_attachments: Callable[[list[str]], dict[str, Any]] | None = None,
    cancel_ref: list[Any] | None = None,
    backend_auth_token: str | None = None,
    acting_principal_id: str = "",
    deferred_names: frozenset[str] | None = None,
    prepare_wire: Callable[[list[dict[str, Any]], ModelLane], list[dict[str, Any]]] | None = None,
    admit_request: Callable[[ModelLane], None] | None = None,
    validate_wire: Callable[[list[dict[str, Any]], ModelLane], None] | None = None,
    on_chunk: Callable[[StreamChunk], None] | None = None,
    clean_trailing_info: Callable[[str], str] | None = None,
    product_recovery: bool = False,
    on_completed: Callable[[UsageInfo | None], None] | None = None,
    admit_reissue: Callable[[], None] | None = None,
) -> ModelTurnResult:
    """Advance a trajectory by one model turn: lower, sample, re-ingest.

    Lowering runs the standard seam passes on every call —
    ``dicts_from_turns`` → ``sanitize_tool_call_arguments`` (a local model
    can emit unterminated/non-object ``arguments`` that a strict renderer
    400s on every replay) → ``restore_provider_tool_ids`` (map minted
    ``::`` sub-tool ids back to provider originals so the native
    ``tool_use`` block, the ``tool_calls`` mirror, and the ``tool_result``
    agree on the wire) → the Phase 5 vLLM reasoning attach.  Re-lowering
    per call is deliberate: the passes are deterministic and copy-on-write,
    so a caller's retry loop just calls again.

    *temperature* / *reasoning_effort* ``None`` (the defaults) inherit the
    lane's operator-resolved knobs (per-model config → stored global
    setting).  When no operator spoke, effort falls through the in-code
    model definition (``caps.default_reasoning_effort``), then both knobs
    are OMITTED from the wire — the inference engine's default rules.
    House rule: never pin either knob in code — there is deliberately no
    caller-supplied default rung, because a code-chosen effort value is
    an unvetted token on local vocabularies (``effort_passthrough``
    forwards it verbatim) and flips template thinking toggles the
    operator never engaged.  Pass an explicit value only to relay an
    operator- or user-resolved knob (the session's own knobs, a CLI flag).

    *resolve_attachments* materializes by-reference ``AttachmentRef`` content
    after a context-first *admit_request* succeeds but before the outer model
    capacity lease (``{type: kind, attachment_id}`` placeholders → inline
    parts; one id may expand to several parts, e.g. a rasterized PDF). Ordinary
    calls preserve their established lowering-before-materialization cadence.
    Keeping nested perception/audio work outside the outer alias's gate avoids
    self-deadlock at a limit of one. Turn IR itself never carries inline media
    bytes.

    *validate_wire* is the final local context backstop. It sees the fully
    materialized and caller-prepared wire immediately before capacity admission;
    a failure propagates without touching backend health or transport state.

    *mint* rewrites each returned tool call's id (provider-original →
    caller-scoped) before the Turn is built; the native blocks keep the
    provider ids verbatim (they are never rewritten — they may sit under a
    reasoning signature).  Every ``minted → original`` pair is recorded
    into *wire_id_map*, which is therefore REQUIRED with *mint* (caller-
    owned, threaded back in on the next call so the restore pass can undo
    the mint on the wire — minted ids without the map are unrestorable and
    would orphan every tool result).  Blank provider ids are
    uuid-back-filled first, then :func:`backfill_blank_native_tool_ids`
    repairs the native lane's blank ids pairwise; only when that repair
    can't pair does the finalize gate drop the lane to its
    ``reasoning_text`` synth (see :func:`finalize_provider_blocks`).

    *taken_call_ids* gives the ids that the conversation's calls have had, and
    is asked when a reply has calls.  A call that repeats one is renumbered for
    good, its native block included, and the reply's ids join the set (see
    :func:`renumber_repeated_calls`).

    *cancel_ref* is the abort seam: the provider appends the live SDK
    stream object (which has ``.close()``) before the first chunk, so a
    deadline daemon can abort the blocked HTTP read from another thread
    instead of abandoning it (transport is a drained ``create_streaming``
    — see :func:`drain_stream`).  Its ``aborted`` predicate gates every
    dispatch, not only a re-issue (:func:`_raise_if_aborted`): an
    abandoned call is not worth a request, and on a delegated-auth alias
    not worth the credential resolve either — hence reads at entry and after
    lowering, ahead of ``lane.backend_auth_resolver``, plus one immediately
    before ``create_streaming`` that keeps bytes off the wire when Stop lands
    during the mint.  A pending abort intentionally masks a pending credential
    failure because the caller is gone.  The reads close nothing: a resolve
    already under way finishes, and an abort landing after the final read
    reaches the in-flight call the way it always did — ``cancel_ref.append``
    closes a handle that has not arrived yet, ``abort`` closes one that has.

    The raise is :class:`~turnstone.core.deadline.DeadlineCancelledError`,
    the deadline module's abandonment vocabulary.  ``GenerationCancelled``
    is deliberately not raised here: it subclasses ``BaseException``, so
    the ``except Exception`` arms around these calls cannot see it, and
    it lives in ``session``, which imports this module.  A caller whose
    ref means something narrower than "this call is abandoned" owns the
    translation — compaction does exactly that, its ``except`` arm
    re-checking the session and raising ``GenerationCancelled`` before it
    reads the error at all, which is what keeps a Stop mid-summary off
    the red-error path.

    *prepare_wire* is the caller's OWN deterministic lowering, called with
    the serving lane so per-lane capability posture is available, composed
    after the seam passes and before the Phase-5 attach: the main loop's
    system-message prepend, times, sender labels, capability-sensitive
    system-turn fold, empty-user drop, and orphan repair live here, each a
    ``lowering.py``-composed pass.  It must be pure lowering — no learned
    selection, no provider calls, no side effects (the session's debug
    request dump, a read-only latch, is the tolerated exception).  The
    list that went to the wire comes back as
    ``ModelTurnResult.wire_msgs``.

    *deferred_names* passes through to ``create_streaming``: the tool-search deferred-loading set
    is per-call state (it grows as the session discovers tools), so it is a parameter and not a
    ``ModelLane`` field. With *tools* it is recorded on the result as ``ModelTurnResult.offer``,
    the tools a reply to this request may call.

    *admit_request* is the request-admission seam used when admission changes
    the cached prefix itself. It runs before ``prepare_wire``, dynamic backend
    authentication, attachment materialization, and the serving lane's capacity
    lease, so a refusal cannot trigger attachment storage/perception work and
    none of that local work occupies a model slot. A successful hook may
    durably bind the prefix before the request queues for model capacity.

    *on_chunk* is the streaming surface (#832): each normalized
    :class:`StreamChunk` reaches the caller as it arrives — via a tee
    UPSTREAM of the drain, so the callback sees exactly the sequence the
    assembler consumes — and the assembled result is returned as usual.
    Chunk→UI translation is the caller's business; the canonical Turn
    always comes from the drain's assembly, never from anything the
    callback accumulated. With *on_chunk*, the streaming caller owns reissue
    so it can finalize visible attempts before replay. Product callback
    failures become :class:`ModelTurnLocalError`; cancellation exceptions
    pass through unchanged.

    *clean_trailing_info* reaches :func:`drain_stream`, which runs it over a
    hosted search's citations footer before folding it into the turn's
    content: the page titles and URLs are text from outside that would
    otherwise replay as the model's own.  A caller whose result is saved as an
    assistant turn passes its cleaner for text from outside; one whose result
    becomes a tool result does not, since the output guard reads that as it
    came and the fold cleans it on the wire.

    Product callers set *product_recovery*: ordinary empty stops and transient
    response failures share two reissues, each requiring the adapter's final
    request posture to explicitly disable native tools. A JSON error body the
    adapter rejects before returning an iterator is a rejected request, not an
    accepted response: nonstreaming callers spend the same allowance on a
    transient one (an unclassified body is terminal) with no replay hazard,
    while with *on_chunk* it propagates raw so the streaming owner's creation
    ladder handles it. Other typed attempt failures escape to
    the streaming owner. The raw default preserves eval/optimizer's
    empty-result and drain-retry contract. SDK creation failures retain their
    existing retry policy and propagate unchanged. An aborted *cancel_ref*
    prevents another dispatch.

    *on_completed* observes the usage of every completed provider attempt
    after capacity release, before canonical ingestion, rejection, or
    cancellation; its errors are local and terminal.
    *admit_reissue* runs before each additional dispatch so an owner can
    charge its existing request limit without renewing deadlines.

    *backend_auth_token* is a delegated-user or app-identity credential for a
    dynamically authenticated backend. When set, the call is issued on
    ``lane.client.with_options(api_key=...)`` — a copy that reuses the
    client's connection pool and HTTP client but swaps the credential, so it
    goes out in the lane's auth header (``x-api-key`` for Anthropic, through
    ``create_client``'s hook, ``Authorization: Bearer`` for OpenAI-style).
    This is deliberately NOT header injection via ``extra_headers``: both SDKs
    merge caller headers over their own case-insensitively, so an injected
    credential header would replace or duplicate the one the SDK emits — every
    adapter refuses credential names in ``extra_headers`` at request assembly
    instead (:func:`~turnstone.core.providers.refuse_credential_headers`).
    ``None`` leaves the lane's static client credential in place. When the
    explicit argument is absent, ``lane.backend_auth_resolver`` resolves it
    after admission for each transport attempt, so a queued call cannot age a
    minted credential before it reaches the wire.

    *acting_principal_id* is the caller's already-pinned effective principal,
    not a live session lookup. It is never used to mint a credential here; it
    only joins the immutable serving identity stamped after a successful
    result. Session-backed CLI, eval, scheduled, and internal lanes pass their
    effective owner credential principal; truly ownerless direct calls pass
    the empty string.
    """
    if mint is not None and wire_id_map is None:
        raise ValueError(
            "model_turn: mint requires wire_id_map — minted ids are "
            "unrestorable on the wire without the recovery map"
        )
    _raise_if_aborted(cancel_ref, lane)
    # A lane no call may reach refuses here, before the admission hook,
    # attachment materialization, the capacity lease or a credential mint.
    _raise_if_refusing(lane)
    # ONE config fetch per plant call feeds both live per-call flags — a
    # registry hot-reload cannot hand the replay gate and the attach gate
    # different config generations within a single request.
    cfg = _get_config_or_none(lane.registry, lane.alias)
    wire = restore_provider_tool_ids(
        sanitize_tool_call_arguments(dicts_from_turns(list(turns))),
        wire_id_map if wire_id_map is not None else {},
    )
    if admit_request is not None:
        try:
            admit_request(lane)
        except (ModelTurnLocalError, DeadlineCancelledError):
            raise
        except Exception as admission_err:
            if product_recovery:
                raise ModelTurnLocalError(
                    admission_err, stage="request admission"
                ) from admission_err
            raise ModelAdmissionError(type(admission_err).__name__) from admission_err
        _raise_if_aborted(cancel_ref, lane)
    else:
        # Ordinary lowering remains once per model_turn, before attachment
        # materialization. Admitted lowering runs per transport attempt below
        # because its prefix does not exist until the hook above succeeds.
        wire = _prepare_wire_for_lane(
            wire,
            lane,
            prepare_wire,
            cfg=cfg,
        )
    # The effort assignment scheme's lower rungs: explicit relay → lane
    # (operator) → in-code model definition → None.  None/unset knobs are
    # OMITTED from the wire so the inference engine's default rules
    # (house rule: a Python-level constant anywhere on this path is a
    # hidden pin).  Direct keyword call (not **kwargs) so strict mypy
    # checks the module's most important invocation against the Protocol.
    effective_effort = (
        reasoning_effort
        or lane.reasoning_effort
        or (lane.capabilities.default_reasoning_effort if lane.capabilities else None)
        or None
    )
    # Materialization may perform storage reads and nested perception/audio
    # sampling. A context-first refusal above performs none of it. A successful
    # request completes it before taking the outer alias's admission slot so a
    # cap of one cannot deadlock on a nested call that needs the same alias.
    with local_model_call(
        "attachment materialization",
        enabled=product_recovery,
        passthrough=(ModelContextLimitError,),
    ):
        served_wire = materialize_attachments(wire, resolve_attachments)
    dispatched_wire = served_wire
    # A partially-surfaced stream is never silently re-issued — the
    # streaming caller owns re-issue.
    max_reissues = 0 if on_chunk is not None else _DRAIN_RETRIES
    recovery = CompletionRecovery(max_reissues=max_reissues)
    while True:
        request_metrics: list[ProviderRequestMetrics] = []
        _raise_if_aborted(cancel_ref, lane)
        if admit_request is not None:
            # Preserve the established per-transport-attempt lowering cadence,
            # but keep it outside the capacity lease.  Admission itself runs
            # once above: its durable prefix cannot change during a same-wire
            # drain retry.
            dispatched_wire = _prepare_wire_for_lane(
                served_wire,
                lane,
                prepare_wire,
                cfg=cfg,
            )
            _raise_if_aborted(cancel_ref, lane)
        else:
            dispatched_wire = served_wire
        if validate_wire is not None:
            with local_model_call(
                "input validation", enabled=product_recovery, passthrough=(ModelContextLimitError,)
            ):
                validate_wire(dispatched_wire, lane)
            _raise_if_aborted(cancel_ref, lane)
        if recovery.reissues and admit_reissue is not None:
            with local_model_call("reissue admission"):
                admit_reissue()
            _raise_if_aborted(cancel_ref, lane)
        lease = lane.admission.acquire(cancel_ref=cancel_ref) if lane.admission else None
        response_error: Exception | None = None
        rejected_request = False
        with lease if lease is not None else contextlib.nullcontext():
            # Dynamic credential mint and the full create+drain remain inside
            # the hold; local request admission completed before this slot was
            # acquired. The context exits before any retry backoff below.
            call_client = lane_call_client(
                lane,
                backend_auth_token=backend_auth_token,
                cancel_ref=cancel_ref,
            )
            _raise_if_aborted(cancel_ref, lane)
            mark_dispatch = getattr(cancel_ref, "mark_dispatch", None)
            if callable(mark_dispatch):
                with contextlib.suppress(Exception):
                    mark_dispatch()
            # SDK creation errors retain the SDK's retry policy. An adapter can
            # also reject a response before returning an iterator (an HTTP-200
            # JSON error body): nothing ran, so it is a rejected request.
            # Nonstreaming product callers spend their shared allowance on it;
            # the streaming owner keeps its own creation ladder for it.
            try:
                chunks = lane.provider.create_streaming(
                    client=call_client,
                    model=lane.model,
                    messages=dispatched_wire,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature if temperature is not None else lane.temperature,
                    reasoning_effort=effective_effort,
                    extra_params=lane.extra_params,
                    deferred_names=deferred_names,
                    cancel_ref=cancel_ref,
                    capabilities=lane.capabilities,
                    replay_reasoning_to_model=resolve_replay_reasoning_to_model(
                        lane.registry, lane.alias, caps=lane.capabilities, cfg=cfg
                    ),
                    # Already materialized above after request admission; provider
                    # translators retain their no-op fallback for direct callers.
                    resolve_attachments=None,
                    request_metrics_ref=request_metrics,
                )
            except ProviderResponseError as exc:
                if not product_recovery or on_chunk is not None:
                    raise
                response_error = exc
                rejected_request = True
            else:
                try:
                    result = drain_stream(
                        _tee_chunks(chunks, on_chunk, protect_local_errors=product_recovery)
                        if on_chunk
                        else chunks,
                        scan_inline_reasoning=lane_scans_inline_reasoning(lane),
                        clean_trailing_info=clean_trailing_info,
                    )
                except Exception as exc:
                    response_error = exc
                finally:
                    close = getattr(chunks, "close", None)
                    if callable(close):
                        with contextlib.suppress(Exception):
                            close()

        if response_error is None and on_completed is not None:
            with local_model_call("completion accounting"):
                on_completed(result.usage)

        if response_error is not None:
            if isinstance(response_error, (ModelTurnLocalError, DeadlineCancelledError)):
                raise response_error
            failure: Exception = response_error
            if product_recovery and (
                isinstance(response_error, ProviderResponseError)
                or lane_error_is_retryable(lane, response_error)
                or is_context_overflow(response_error)
            ):
                cause = response_error.__cause__ or response_error
                failure = CompletionRecoveryError(
                    f"Model response failed ({type(response_error).__name__}: {type(cause).__name__}).",
                    # A rejected request executed nothing, so it carries no
                    # replay hazard whatever the request's tool posture was.
                    native_tools_enabled=(
                        False
                        if rejected_request
                        else (request_metrics[-1].native_tools_enabled if request_metrics else None)
                    ),
                    error=response_error,
                )
                failure.__cause__ = response_error
        else:
            with local_model_call("completion ingestion", enabled=product_recovery):
                completed = _ingest_completion(
                    result,
                    lane,
                    mint=mint,
                    wire_id_map=wire_id_map,
                    acting_principal_id=acting_principal_id,
                    cfg=cfg,
                    wire_msgs=dispatched_wire,
                    request_metrics=request_metrics[-1] if request_metrics else None,
                    tools=tools,
                    deferred_names=deferred_names,
                    taken_call_ids=taken_call_ids,
                )
            if not product_recovery:
                return completed
            empty = is_empty_completion(completed)
            log.info(
                "model_turn.completed",
                model=lane.model,
                alias=lane.alias,
                attempt=recovery.reissues + 1,
                finish_reason=completed.finish_reason,
                content_chars=len(completed.content),
                reasoning_chars=completed.reasoning_chars,
                native_reasoning=completed.native_reasoning,
                native_tools_enabled=completed.native_tools_enabled,
                usage=vars(completed.usage) if completed.usage is not None else None,
                disposition="empty" if empty else "accepted",
            )
            if not empty:
                _raise_if_aborted(cancel_ref, lane)
                return completed
            failure = EmptyCompletionError(completed)

        # The visible-stream owner retains its existing cancellation and billed
        # empty accounting fences. Nonstreaming owners were observed above.
        if product_recovery and on_chunk is None:
            _raise_if_aborted(cancel_ref, lane)
        retry = recovery.consume_reissue(
            failure,
            retryable=lane_error_is_retryable(lane, failure),
            stopped=bool(getattr(cancel_ref, "aborted", False)),
            require_safe_replay=product_recovery,
        )
        if not retry:
            if product_recovery:
                log.warning(
                    "model_turn.recovery_stopped",
                    model=lane.model,
                    alias=lane.alias,
                    error_type=type(completion_cause(failure)).__name__,
                    reissues=recovery.reissues,
                    external=on_chunk is not None,
                )
            raise failure
        delay = _DRAIN_RETRY_BASE_DELAY * (2 ** (recovery.reissues - 1)) * (0.5 + random.random())
        log.warning(
            "model_turn.completion_retry" if product_recovery else "model_turn.drain_retry",
            error_type=type(completion_cause(failure)).__name__,
            attempt=recovery.reissues,
            model=lane.model,
            alias=lane.alias,
            registry_generation=lane.registry_generation,
            retry_in=round(delay, 2),
        )
        if product_recovery and cancel_ref is not None:
            retry_at = time.monotonic() + delay
            while (remaining := retry_at - time.monotonic()) > 0:
                _raise_if_aborted(cancel_ref, lane)
                time.sleep(min(remaining, 0.05))
            _raise_if_aborted(cancel_ref, lane)
        elif delay > 0:
            time.sleep(delay)
        if bool(getattr(cancel_ref, "aborted", False)):
            raise failure
