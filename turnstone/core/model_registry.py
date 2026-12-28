"""Model registry — named model configurations.

Manages multiple LLM API backends so workstreams can select their model at
creation time or switch mid-session.
"""

from __future__ import annotations

import contextlib
import functools
import re
import ssl
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from turnstone.core.oauth.context import oauth_context

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from turnstone.core.rerank import RerankLane, RerankRuntime

from turnstone.core.admission import ModelAdmission
from turnstone.core.config import load_config
from turnstone.core.http_failures import find_tls_error
from turnstone.core.http_headers import HeaderValueError, checked_header_value
from turnstone.core.log import get_logger
from turnstone.core.providers import (
    ANTHROPIC_PROTOCOL_PROVIDERS as ANTHROPIC_PROTOCOL_PROVIDERS,
)
from turnstone.core.providers import (
    LOCAL_PROVIDERS,
    LLMProvider,
    create_client,
    create_provider,
)

log = get_logger(__name__)

# Removed ``[model]`` keys a config.toml still sets, each warned about once per
# process: a node's reloads and the console's coordinator refresh call
# :func:`load_model_registry` again and again. Tests clear it.
_REMOVED_MODEL_KEYS_WARNED: set[str] = set()

# Window used when a model definition leaves ``context_window`` at 0 (the
# Models tab's "auto-detect") and nothing can supply a number: the provider
# has no capability table and its endpoint did not report one. Deliberately
# conservative — an overestimate overflows the real window and hard-fails
# the turn, an underestimate only compacts early.
FALLBACK_CONTEXT_WINDOW = 32768

# Per-endpoint budget for the startup / hot-reload window probe. Shorter than
# the admin Detect button's 10 s: a reachable server answers ``/v1/models``
# in milliseconds, and an unreachable one should not hold boot or a console
# sync for long. Probes run concurrently, so this is also the wall-clock cost
# of a load whose endpoints are all down.
_LOADER_PROBE_TIMEOUT = 5.0


@contextlib.contextmanager
def _deferred_close_actions(actions: list[Callable[[], None]]) -> Iterator[None]:
    """Run collected transport closes after the enclosing registry lock exits."""
    try:
        yield
    finally:
        for close in actions:
            try:
                close()
            except Exception:
                log.warning("rerank.deferred_close_failed", exc_info=True)


MODEL_AUTH_MODES = frozenset({"static", "entra_obo", "entra_app", "rfc8693_obo"})

# One bound for the backend-auth text columns (obo_audience, obo_scopes),
# shared with the console write path's cleaner so the two layers cannot
# drift into "console stores it, registry refuses to load it".
MODEL_AUTH_TEXT_MAX_LEN = 2048

# ``server_compat.anthropic_workspace_id`` becomes the ``anthropic-workspace-id``
# request header on every call the alias makes, so its bound and character
# rule are shared with the console write path (one rule, two layers) the same
# way MODEL_AUTH_TEXT_MAX_LEN is.
ANTHROPIC_WORKSPACE_ID_MAX_LEN = 128

# ``ANTHROPIC_PROTOCOL_PROVIDERS`` (the Messages-API lanes, the only ones on which
# ``server_compat.anthropic_workspace_id`` is ever sent) lives in the provider package, where
# the replay-family rule reads it; it is imported above and the console imports it from here.


def anthropic_workspace_id_error(value: str) -> str | None:
    """Why *value* cannot be sent as the workspace header, or ``None`` if it can.

    A header value must not carry control characters, whitespace or non-ASCII;
    a bounded visible-ASCII token is the whole contract.  The API's own ids are
    ``wrkspc_`` followed by alphanumerics, which this deliberately does not
    hard-code.
    """
    if len(value) > ANTHROPIC_WORKSPACE_ID_MAX_LEN:
        return f"longer than {ANTHROPIC_WORKSPACE_ID_MAX_LEN} characters"
    if any(not (0x21 <= ord(ch) <= 0x7E) for ch in value):
        return "contains whitespace, control or non-ASCII characters"
    return None


# ``model_definitions.max_concurrency`` is an ``INTEGER`` on both supported
# databases.  Keep the public/config/API bound aligned with PostgreSQL's
# signed 32-bit representation so a value accepted on SQLite cannot fail when
# the same definition is moved to PostgreSQL.
MAX_MODEL_CONCURRENCY = 2_147_483_647

# Derived, never hand-listed (fail-safe defaults): any mode later added to
# MODEL_AUTH_MODES lands in this set BY CONSTRUCTION unless it is literally
# "static", so membership tests fail CLOSED for modes nobody classified.
# Import THIS wherever "is a dynamic auth mode" is asked; a hand-spelled
# tuple is a drift seam where one missed site classifies a new mode as
# static and skips the write gate entirely.
DYNAMIC_MODEL_AUTH_MODES = frozenset(MODEL_AUTH_MODES) - {"static"}

# Modes whose mint reads ``obo_scopes`` (the RFC 8693 exchange-leg scope
# request). The console write path refuses a NEW non-empty obo_scopes on any
# other mode, and the session dispatch passes scopes to the mint only for
# members, so a value stored outside this set is inert by construction.
SCOPES_MODEL_AUTH_MODES = frozenset({"rfc8693_obo"})

# Modes that mint as the deployment's own app identity — no acting user
# required. Every OTHER dynamic mode delegates the acting user's credential,
# so the session's no-user-context refusal derives from this set's
# complement: an unclassified future mode demands a user and fails closed
# (loudly wrong for an app-identity mode, silently unsafe never).
APP_IDENTITY_MODEL_AUTH_MODES = frozenset({"entra_app"})

# Required ``[oidc] obo_grant_profile`` per dynamic mode — the type-pairing
# the console validator enforces when a write CHOOSES a pair, and the grant
# leg the session pins at mint time. Values are spelled as literals rather
# than imported from oauth.grants.OBO_GRANT_PROFILES: lightweight consumers
# import this module and must not pull OAuth protocol dependencies with it; the
# registry-vs-legs agreement (and full coverage of the dynamic set) is
# pinned by test_model_auth_mode_profile_map_matches_mint_legs.
MODEL_AUTH_MODE_PROFILES: Mapping[str, str] = MappingProxyType(
    {
        "entra_obo": "entra",
        "entra_app": "entra",
        "rfc8693_obo": "rfc8693",
    }
)


def _is_dynamic_auth_mode(mode: str) -> bool:
    """The one in-module spelling of "this mode mints at runtime".

    ``has_dynamic_auth`` (boot-guard input) and :func:`dynamic_auth_key_error`
    (install/swap-guard input) both delegate here, so the two guards cannot
    disagree about which registries need the encryption key.
    """
    return mode in DYNAMIC_MODEL_AUTH_MODES


class ModelAuthConfigError(ValueError):
    """A model definition contains unsafe or internally inconsistent auth settings."""


class ModelConcurrencyConfigError(ValueError):
    """A model definition has an invalid per-alias concurrency limit."""


class ModelClientConstructionError(ValueError):
    """A registry alias exists but its binding could not be constructed.

    Covers BOTH construction legs: the SDK client (``create_client``) and
    the provider adapter (``create_provider`` refusing the row's provider /
    api_surface pairing, re-typed in :meth:`ModelRegistry.resolve_binding`).

    A ``ValueError`` subclass so the HTTP routes' existing ValueError arms keep
    mapping it unchanged, while in-process callers — the session bind path —
    can distinguish :class:`UnknownModelAliasError` from "the alias is present
    but its binding cannot be built" and surface the construction cause.
    Conflating the two gave self-contradictory diagnoses, e.g. a ``/model``
    switch reporting the alias unknown while listing it as available.
    """


class UnknownModelAliasError(ValueError):
    """A registry lookup named an alias that is not present.

    The ``ValueError`` base preserves route and caller compatibility while the
    structured ``alias`` field lets lifecycle code distinguish an alias-removal
    race from unrelated validation failures without parsing exception text.
    ``retryable`` is True when the alias was left out because its secret store
    didn't answer, so it may load by itself; ``reason`` names the kind of
    failure in words any reader may see (both from
    ``ModelRegistry.unavailable_reason``; empty when the raiser didn't say).
    """

    def __init__(self, alias: str, *, retryable: bool = False, reason: str = "") -> None:
        self.alias = alias
        self.retryable = retryable
        self.reason = reason
        super().__init__(f"Unknown model alias: {alias}")


class DynamicAuthKeyError(RuntimeError):
    """A registry install or swap was refused: dynamic auth present, key absent.

    Deliberately NOT a ``ValueError``: the node reload endpoint maps
    ``ValueError`` to 422 (bad registry arguments), while this is a 503-class
    deployment fault — the same classification the console write validator
    gives the identical state. A distinct type keeps the two exits from being
    conflated by a broad ``except`` arm.
    """


def dynamic_auth_key_error(models: Mapping[str, ModelConfig], app_state: Any) -> str:
    """The dynamic-auth key requirement, shared by every install/swap site.

    One derivation so no two sites can drift: a registry carrying
    dynamic-auth aliases must not become live on a host whose token store is
    absent, or every mint fails per-call while the operator sees nothing.
    Used by the swap chokepoint in :meth:`ModelRegistry.reload` and by the
    console's first-install bootstrap paths. Returns ``""`` when permitted,
    else the refusal message. Token-store presence is process-constant, so a
    refusal here is stable until restart.
    """
    if not any(_is_dynamic_auth_mode(cfg.auth_mode) for cfg in models.values()):
        return ""
    if oauth_context(app_state).token_store is not None:
        return ""
    # Function-local: model_registry is imported by lightweight consumers
    # that never touch crypto; keep the cryptography dependency off this
    # module's import graph.
    from turnstone.core.token_store.crypto import STARTUP_KEY_REQUIRED_HINT

    # Mode list derived from the frozenset above, so a fourth dynamic mode
    # cannot make this refusal name only the modes it was written against.
    return (
        f"dynamic model auth ({'/'.join(sorted(DYNAMIC_MODEL_AUTH_MODES))}) "
        "is configured but " + STARTUP_KEY_REQUIRED_HINT
    )


def profile_mismatched_aliases(
    models: Mapping[str, ModelConfig], obo_grant_profile: str
) -> list[tuple[str, str, str]]:
    """Dynamic aliases whose mode's paired profile is not *obo_grant_profile*.

    Pure projection for the swap/boot visibility warnings: such a row is
    legal to keep (same-pair edits and re-arms pass the write validator) but
    can never mint on this deployment — its mint refuses with
    ``grant_profile_mismatch``. Returns sorted ``(alias, auth_mode,
    required_profile)``. Static and unmapped modes are skipped: static never
    mints, and an unmapped dynamic mode is refused at pair-choose and fails
    closed at dispatch, so neither is a *profile* mismatch.
    """
    rows = [
        (alias, cfg.auth_mode, MODEL_AUTH_MODE_PROFILES[cfg.auth_mode])
        for alias, cfg in models.items()
        if cfg.auth_mode in DYNAMIC_MODEL_AUTH_MODES
        and cfg.auth_mode in MODEL_AUTH_MODE_PROFILES
        and MODEL_AUTH_MODE_PROFILES[cfg.auth_mode] != obo_grant_profile
    ]
    return sorted(rows)


def warn_profile_mismatched_aliases(models: Mapping[str, ModelConfig], app_state: Any) -> None:
    """Warn for every alias whose mode can never mint on this deployment.

    The one spelling of the visibility pass both swap surfaces run —
    :meth:`ModelRegistry.reload` and the lifespan boot — so the wording and
    the profile extraction cannot drift. Not a gate: such a row stays legal
    to keep (same-pair edits pass the write validator), but its mint always
    refuses. No-op unless OIDC is ENABLED and names a grant profile: the
    runtime refuses at the enabled check first (the loaded config defaults
    ``obo_grant_profile`` even when OIDC is off), so a mismatch warning on a
    disabled deployment would name a remedy — flip the profile — that cannot
    make the alias mint. The named cause matches what the alias's mint
    actually records at refusal: the app-identity mint refuses a non-entra
    profile as ``unsupported_grant_profile``; the delegated legs refuse as
    ``grant_profile_mismatch`` — so an operator can grep the runtime
    heartbeat for exactly the token this warning names.
    """
    oidc_config = oauth_context(app_state).oidc_config
    if oidc_config is None or not getattr(oidc_config, "enabled", False):
        return
    profile = str(getattr(oidc_config, "obo_grant_profile", "") or "")
    if not profile:
        return
    for alias, mode, required in profile_mismatched_aliases(models, profile):
        cause = (
            "unsupported_grant_profile"
            if mode in APP_IDENTITY_MODEL_AUTH_MODES
            else "grant_profile_mismatch"
        )
        log.warning(
            "model alias %r auth_mode %r requires obo_grant_profile=%r "
            "(configured: %r) — it will not mint (cause=%s)",
            alias,
            mode,
            required,
            profile,
            cause,
        )


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for a single model endpoint."""

    alias: str
    base_url: str
    api_key: str = field(repr=False)
    model: str
    context_window: int = FALLBACK_CONTEXT_WINDOW
    # True when ``context_window`` came from this definition's own endpoint
    # (auto-detect), so a hot-reload can keep it without asking again. An
    # explicit, table or fallback window is never carried into a later
    # auto-detect resolution.
    context_window_detected: bool = False
    provider: str = "openai"
    capabilities: dict[str, Any] = field(default_factory=dict)
    source: str = ""  # "config", "db", or "" (CLI default)
    # Per-model sampling overrides (None = use global default from ConfigStore)
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    # Per-model reasoning-persistence flags (db-backed, admin-toggleable).
    # surface_persisted_reasoning controls UI rehydration of stored reasoning text in
    # /history responses; replay_reasoning_to_model controls whether
    # reasoning blocks ride the wire on subsequent provider calls.
    surface_persisted_reasoning: bool = True
    replay_reasoning_to_model: bool = False
    # Server compatibility settings for openai-compatible backends.
    # Populated from capabilities["server_compat"] during load.
    server_compat: dict[str, Any] = field(default_factory=dict)
    # Backend credential mode. ``static`` (default) sends ``api_key`` unchanged;
    # ``entra_obo`` mints a caller-delegated Entra token; ``entra_app`` mints a
    # shared app-identity token; ``rfc8693_obo`` mints a caller-delegated token
    # via RFC 8693 token exchange. Dynamic tokens are bound as the SDK
    # credential (x-api-key for Anthropic surfaces, Authorization: Bearer for
    # OpenAI-style). ``obo_audience`` is the exact operator-approved resource
    # identifier; ``obo_scopes`` is the space-separated scope list the
    # rfc8693 exchange leg requests (inert for every other mode).
    auth_mode: str = "static"
    obo_audience: str = ""
    obo_scopes: str = ""
    # Per-process admission limit for this alias.  Zero preserves the
    # historical unlimited behavior.  Operational admission changes do not
    # change binding identity, hence ``compare=False``.
    max_concurrency: int = field(default=0, compare=False)

    def __post_init__(self) -> None:
        # ``bool`` is an ``int`` subclass, so use exact type equality.  A
        # permissive coercion here could turn ``true`` into a one-request cap
        # or a typo into unlimited operation.
        if (
            type(self.max_concurrency) is not int
            or self.max_concurrency < 0
            or self.max_concurrency > MAX_MODEL_CONCURRENCY
        ):
            raise ModelConcurrencyConfigError(
                f"Model {self.alias!r} max_concurrency must be an integer "
                f"between 0 and {MAX_MODEL_CONCURRENCY}"
            )


def strip_control_characters(value: str) -> str:
    """Remove every C0 (U+0000–U+001F) and DEL (U+007F) character.

    The ONE spelling of the control-character class every backend-auth text
    surface guards — the scopes sanitize below, the registry's refuse
    predicate, the mint entry points' audience/alias hygiene, and the
    console's OAuth text cleaner all delegate here, so a later widening of
    the class (or a narrowing) lands everywhere at once instead of silently
    splitting the write path's strip from the load path's refusal.
    """
    return "".join(ch for ch in value if ord(ch) >= 32 and ord(ch) != 127)


def sanitize_backend_auth_scopes(value: Any) -> str:
    """The ONE spelling of the backend-auth scopes sanitize.

    The sanctioned separators — tab, newline, CR — read as spaces FIRST
    (stripping a tab-separated list outright would CONCATENATE the scopes
    the tab separates), then every remaining C0/DEL control character is
    stripped, and finally whitespace runs collapse to single spaces. The
    separator vocabulary deliberately matches the registry guard's: the C0
    separator block (U+001C–U+001F) is a CONTROL here, never a separator —
    a bare ``str.split()`` would silently promote it to one — so a control
    byte inside a token strips-and-joins rather than splitting the token
    into two valid-looking scopes. No length cap and no refusal — policy
    (caps, and refuse-vs-strip on garbage) stays with each consuming
    layer; this function only fixes the shared spelling those policies
    measure, so the console store, the registry load, and the mint request
    can never disagree on what a scopes value *is*.
    """
    blessed = re.sub(r"[\t\n\r]", " ", str(value or ""))
    return " ".join(strip_control_characters(blessed).split())


def _check_auth_text(alias: str, field: str, value: str) -> None:
    """Refuse control characters and over-length in a backend-auth text field.

    The registry's REFUSE policy, shared by the audience and scopes arms of
    :func:`_normalize_auth_mode` so the two cannot drift on wording or
    bounds: the write path sanitizes, this layer refuses what sanitization
    would have prevented, so DB-direct garbage fails loud rather than
    loading.
    """
    if strip_control_characters(value) != value:
        raise ModelAuthConfigError(f"Model '{alias}' {field} contains control characters")
    if len(value) > MODEL_AUTH_TEXT_MAX_LEN:
        raise ModelAuthConfigError(
            f"Model '{alias}' {field} exceeds {MODEL_AUTH_TEXT_MAX_LEN} characters"
        )


def _normalize_workspace_id(
    alias: str, server_compat: dict[str, Any], provider: str
) -> dict[str, Any]:
    """Refuse an unsendable ``anthropic_workspace_id`` at load; drop an inert one.

    The registry's REFUSE policy for header-bound text, twin of
    :func:`_check_auth_text`: the console refuses on write, this layer refuses
    what the console would have, so DB-direct or config.toml garbage fails
    loud instead of loading a header the API rejects on every call.  A scope
    on a provider outside :data:`ANTHROPIC_PROTOCOL_PROVIDERS` is inert (no
    client ever sends it): the console refuses NEW staging, but an already
    stored value must not make the alias unloadable, so it is dropped with a
    warning — the same tolerance a stale audience gets on a static row.
    """
    raw = server_compat.get("anthropic_workspace_id")
    if raw is None or raw == "":
        if "anthropic_workspace_id" in server_compat:
            return {k: v for k, v in server_compat.items() if k != "anthropic_workspace_id"}
        return server_compat
    if provider not in ANTHROPIC_PROTOCOL_PROVIDERS:
        # Dropped before any shape check: a value no client will ever send
        # cannot be allowed to take the whole registry load down.
        log.warning(
            "Model '%s' has anthropic_workspace_id but provider %s never sends it; ignoring",
            alias,
            provider,
        )
        return {k: v for k, v in server_compat.items() if k != "anthropic_workspace_id"}
    if not isinstance(raw, str):
        raise ModelAuthConfigError(f"Model '{alias}' anthropic_workspace_id must be a string")
    reason = anthropic_workspace_id_error(raw)
    if reason:
        raise ModelAuthConfigError(f"Model '{alias}' anthropic_workspace_id {reason}")
    return server_compat


def _anthropic_workspace_id_of(cfg: ModelConfig) -> str:
    """The definition's Anthropic workspace scope, or ``""`` when unscoped.

    Read from ``server_compat`` (an endpoint property, like ``api_surface``);
    the loader has already refused anything the header cannot carry.
    """
    raw = cfg.server_compat.get("anthropic_workspace_id")
    return raw if isinstance(raw, str) else ""


def _normalize_auth_mode(
    alias: str, mode: Any, audience: Any, scopes: Any = ""
) -> tuple[str, str, str]:
    """Validate and normalize one model's backend-auth configuration.

    DB and config.toml rows share this path so a typo cannot silently downgrade
    dynamic authentication to a static key. Audience and scope values remain
    literal: environment expansion would make authorization node-dependent and
    could bypass the admin allow-list and length boundary.

    ``obo_scopes`` gets shape checks only, and — like the audience's shape
    checks — they run REGARDLESS of auth_mode: the write path sanitizes,
    this layer refuses what sanitization would have prevented, so DB-direct
    garbage fails loud rather than loading. What IS mode-tolerant is the
    coupling: a stored value on a mode outside SCOPES_MODEL_AUTH_MODES is
    accepted exactly like a stale audience on a static row — the console
    refuses NEW staging, an already-stored value must not make the alias
    unloadable, and the dispatch never reads it, so it is inert.
    """
    # The alias is the identity every mint-cache, cooldown, cause and purge
    # key derives from, so it takes the same refuse-not-strip guard as the
    # auth text fields: a control-bearing alias would silently collide with
    # its stripped twin at the key builders (which strip controls as a
    # raw-caller seam), merging two definitions onto one identity.
    _check_auth_text(alias, "alias", str(alias or ""))
    normalized_mode = str(mode or "static").strip() or "static"
    normalized_audience = str(audience or "").strip()
    if normalized_mode not in MODEL_AUTH_MODES:
        raise ModelAuthConfigError(
            f"Model '{alias}' has invalid auth_mode {normalized_mode!r}; "
            f"expected one of {sorted(MODEL_AUTH_MODES)}"
        )
    if normalized_mode != "static" and not normalized_audience:
        raise ModelAuthConfigError(
            f"Model '{alias}' requires obo_audience when auth_mode is {normalized_mode!r}"
        )
    _check_auth_text(alias, "obo_audience", normalized_audience)
    # The guard sees the separator-tolerated spelling, NOT the sanitized
    # one: the sanctioned separators — tab/newline/CR, the config spellings
    # the corpus blesses — read as collapsed spaces, while every OTHER C0
    # byte stays visible for the refusal. A bare str.split() would swallow
    # the C0 separator block (U+001C–U+001F counts as Python whitespace)
    # before the guard could see it, silently loading bytes the write path
    # could never have stored (pinned:
    # test_obo_scopes_normalizers_agree_across_modules). Once the guard
    # passes, the spellings converge, so the returned value routes through
    # the shared transform.
    tolerated = re.sub(r"[ \t\n\r]+", " ", str(scopes or "")).strip()
    _check_auth_text(alias, "obo_scopes", tolerated)
    normalized_scopes = sanitize_backend_auth_scopes(scopes)
    return normalized_mode, normalized_audience, normalized_scopes


def _api_surface_of(cfg: ModelConfig) -> str | None:
    """Extract the operator-pinned api_surface from *cfg*, or ``None``.

    Used both at provider-cache lookup time and at reload-eviction time so the
    two sites stay in sync.  Returns ``None`` when the field is absent, blank,
    or not a string — matching the "inherit provider default" semantics.
    """
    raw = cfg.server_compat.get("api_surface") if isinstance(cfg.server_compat, dict) else None
    if isinstance(raw, str) and raw.strip():
        return raw
    return None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# The Roles tab's roles that give a model one narrow job. An alias only these name isn't offered
# to a model choosing where general work runs (``ModelRegistry.offered_aliases``).
UTILITY_ROLE_SETTINGS: tuple[str, ...] = (
    "judge.model",
    "judge.output_guard_model",
    "audio.stt_model_alias",
    "audio.tts_model_alias",
    "perception.model_alias",
    "tools.reranker_alias",
)


def serves_chat(capabilities: Mapping[str, Any], model: str) -> bool:
    """Whether a definition can hold a chat, and so be picked as the default.

    Definitions carry no kind, so the capabilities decide: a reranker
    (``supports_rerank``) or a dedicated speech model
    (:func:`turnstone.core.audio.is_speech_only_model`) can't. Shared by every
    automatic default pick (the loader, the Models tab, the console's first
    model); an alias an operator configures is taken as given.
    """
    if capabilities.get("supports_rerank"):
        return False
    # Imported here: audio imports model_turn, which reaches back to this module.
    from turnstone.core.audio import is_speech_only_model

    return not is_speech_only_model(capabilities, model)


def pick_default_alias(configured: str, defined: Sequence[str]) -> str:
    """The default alias that configuration and the defined models name.

    *configured* (config.toml ``[model] default``) when set, else the model named
    ``default`` when one is defined, else the first defined model, else ``""``,
    all among the chat models.
    *defined* lists every chat model an operator defined (see :func:`serves_chat`),
    in definition order, whether or not it loaded: a load that leaves a
    definition out never moves the default to another model (#1359). Shared by
    the loader and the console's Models tab so the two pick the same alias.
    """
    if configured:
        return configured
    if "default" in defined:
        return "default"
    return defined[0] if defined else ""


@dataclass(frozen=True)
class _RerankRuntimeConfig:
    """Relevant immutable configuration for one cached rerank runtime."""

    base_url: str
    api_key: str = field(repr=False)
    model: str
    provider: str
    auth_mode: str
    obo_audience: str
    obo_scopes: str
    rerank_mode: str
    supports_rerank: bool
    supports_prefill_rerank: bool
    instruction: str


def _rerank_runtime_config(cfg: ModelConfig, instruction: str) -> _RerankRuntimeConfig:
    """Project a model definition onto fields that change rerank behavior."""
    caps = cfg.capabilities
    return _RerankRuntimeConfig(
        base_url=cfg.base_url.strip(),
        api_key=cfg.api_key,
        model=cfg.model.strip(),
        provider=cfg.provider,
        auth_mode=cfg.auth_mode,
        obo_audience=cfg.obo_audience,
        obo_scopes=cfg.obo_scopes,
        rerank_mode=str(caps.get("rerank_mode") or "endpoint"),
        supports_rerank=bool(caps.get("supports_rerank")),
        supports_prefill_rerank=bool(caps.get("supports_prefill_rerank")),
        instruction=instruction.strip(),
    )


@dataclass(frozen=True)
class _RerankRuntimeEntry:
    runtime: RerankRuntime
    config: _RerankRuntimeConfig = field(repr=False)


class ModelRegistry:
    """Holds named model configurations with thread-safe lazy client creation.

    The routing fields hold what configuration names, loaded or not, and never
    the settings: :meth:`effective_default`, :meth:`resolve_agent_alias` and
    :meth:`resolve_agent_effort` apply the ``model.*`` settings when they are
    read, so a changed or cleared setting takes effect at once.

    Args:
        models: Mapping of alias → ModelConfig. An empty mapping is the "no models
            configured yet" state a server boots into before any definition exists;
            every lookup raises until a hot reload adds one.
        default: The loader's default alias (config.toml ``[model] default``, else
            the model named ``default``, else the first defined chat model). It may
            name a model that isn't loaded; the ``model.default_alias`` setting
            overrides it (see :meth:`effective_default`).
        agent_model: Optional alias for the task_agent sub-agent (single-knob
            fallback used when ``task_model`` is unset).
        task_model: Optional alias for the task_agent sub-agent.  Overrides
            ``agent_model`` for task calls; falls back to it when unset.
        task_effort: Reasoning effort for task_agent.  ``None`` means inherit
            the parent session's reasoning effort.
    """

    def __init__(
        self,
        models: dict[str, ModelConfig],
        default: str,
        *,
        agent_model: str | None = None,
        task_model: str | None = None,
        task_effort: str | None = None,
        skipped_aliases: Mapping[str, str] | None = None,
        retryable_skips: Collection[str] | None = None,
    ) -> None:
        self._models = dict(models)
        self.default = default
        self.agent_model = agent_model
        self.task_model = task_model
        self.task_effort = task_effort
        self._clients: dict[str, Any] = {}
        self._providers: dict[str, LLMProvider] = {}
        self._rerank_runtimes: dict[str, _RerankRuntimeEntry] = {}
        self._admissions = {
            alias: ModelAdmission(alias, int(getattr(cfg, "max_concurrency", 0)))
            for alias, cfg in self._models.items()
        }
        self._client_lock = threading.Lock()
        # Monotone count of completed reload() swaps. A counter, not a field
        # diff: sessions re-resolve on ANY difference at the next send, so an
        # in-place swap propagates even when the backend model id is
        # unchanged, and future auth-relevant columns are covered by
        # construction.
        self._generation = 0
        # Aliases the loader recorded as skipped (see ``load_model_registry``), with
        # the reason; empty for a registry built directly. ``adopt_skips`` keeps
        # them current across reloads.
        self.skipped_aliases: dict[str, str] = dict(skipped_aliases or {})
        # The skipped aliases whose failure was the secret store not answering.
        self.retryable_skips: frozenset[str] = frozenset(retryable_skips or ())

    # -- query methods -------------------------------------------------------

    def get_client(self, alias: str) -> Any:
        """Get or lazily create an API client for *alias*. Thread-safe."""
        with self._client_lock:
            return self._get_client_locked(alias)

    def _get_client_locked(self, alias: str) -> Any:
        """``get_client`` body; the caller holds ``_client_lock``."""
        if alias not in self._models:
            raise UnknownModelAliasError(alias)
        if alias not in self._clients:
            cfg = self._models[alias]
            # An entra_obo / entra_app backend authenticates per-call via a
            # minted token bound with ``client.with_options(api_key=...)``, so
            # the cached client only needs to CONSTRUCT — feed a placeholder
            # when no static fallback key is set (the SDKs reject an empty key
            # that also has no env fallback).  The real credential is supplied
            # per call and never rides on this base client object.
            client_key = cfg.api_key
            if not client_key and _is_dynamic_auth_mode(cfg.auth_mode):
                client_key = "backend-auth-placeholder-unused"
            try:
                self._clients[alias] = create_client(
                    cfg.provider,
                    base_url=cfg.base_url,
                    api_key=client_key,
                    workspace_id=_anthropic_workspace_id_of(cfg),
                )
            except ValueError as exc:
                # create_client's own misconfig errors already carry
                # remediation text — keep the message verbatim, add the
                # type so callers can tell "construction failed" from
                # "alias missing".
                raise ModelClientConstructionError(str(exc)) from exc
            except Exception as exc:
                # SDK construction can fail on environment problems the
                # config never sees — e.g. an ``SSL_CERT_FILE`` naming a
                # bundle that has since been deleted (FileNotFoundError).
                # Routes map ValueError to a 503 with the message;
                # anything else surfaces as an opaque 500, so re-type
                # here where the alias is known.  The message text is
                # echoed to HTTP callers, so it carries only the
                # exception TYPE — arbitrary SDK exception text can
                # embed filesystem paths; the full detail goes to the
                # server log instead.
                log.warning(
                    "model_registry.client_construction_failed",
                    alias=alias,
                    provider=cfg.provider,
                    exc_info=True,
                )
                raise ModelClientConstructionError(
                    f"failed to construct {cfg.provider} client for model "
                    f"alias {alias!r}: {type(exc).__name__} (details in server log)"
                ) from exc
        return self._clients[alias]

    def get_provider(self, alias: str) -> LLMProvider:
        """Get the ``LLMProvider`` for *alias*. Thread-safe, cached."""
        with self._client_lock:
            return self._get_provider_locked(alias)

    def _get_provider_locked(self, alias: str) -> LLMProvider:
        """``get_provider`` body; the caller holds ``_client_lock``."""
        if alias not in self._models:
            raise UnknownModelAliasError(alias)
        if alias not in self._providers:
            cfg = self._models[alias]
            self._providers[alias] = create_provider(cfg.provider, api_surface=_api_surface_of(cfg))
        return self._providers[alias]

    def get_config(self, alias: str) -> ModelConfig:
        """Return the ModelConfig for *alias*."""
        if alias not in self._models:
            raise UnknownModelAliasError(alias)
        return self._models[alias]

    def get_admission(self, alias: str) -> ModelAdmission:
        """Return the stable per-alias admission gate."""
        with self._client_lock:
            gate = self._admissions.get(alias)
            if gate is None:
                raise UnknownModelAliasError(alias)
            return gate

    def resolve_rerank_lane(
        self,
        alias: str,
        *,
        instruction: str = "",
        config_version: int = 0,
    ) -> RerankLane:
        """Resolve one coherent endpoint-backed rerank binding.

        Unlike :meth:`resolve_binding`, this path deliberately constructs no
        LLM provider or SDK client: a Cohere/Jina rerank route is not a chat
        model surface. It shares only the alias's stable admission object and
        registry generation with normal model lanes.
        """
        from turnstone.core.rerank import RerankLane, RerankRuntime, resolve_rerank_client

        close_actions: list[Callable[[], None]] = []
        instruction = instruction.strip()
        with _deferred_close_actions(close_actions), self._client_lock:
            cfg = self._models.get(alias)
            if cfg is None:
                raise UnknownModelAliasError(alias)
            if not cfg.base_url.strip() or not cfg.capabilities.get("supports_rerank"):
                raise ValueError(f"Model alias {alias!r} is not a configured reranker")

            runtime_config = _rerank_runtime_config(cfg, instruction)
            entry = self._rerank_runtimes.get(alias)
            if entry is None or entry.config != runtime_config:
                client = resolve_rerank_client(
                    cfg.base_url,
                    model=cfg.model,
                    api_key=cfg.api_key,
                    instruction=instruction,
                )
                if client is None:  # guarded above; retain a fail-closed boundary
                    raise ValueError(f"Model alias {alias!r} has no rerank endpoint")
                replacement = _RerankRuntimeEntry(
                    runtime=RerankRuntime(client, alias=alias, model=cfg.model),
                    config=runtime_config,
                )
                if entry is not None:
                    close = entry.runtime.begin_retirement()
                    if close is not None:
                        close_actions.append(close)
                    log.info("rerank.runtime_retired alias=%s reason=config", alias)
                self._rerank_runtimes[alias] = replacement
                entry = replacement

            # The Reranker role selects one alias per process. Retire a
            # previously selected alias when a settings change resolves its
            # replacement; active calls drain on their old immutable lanes.
            for other_alias, other in list(self._rerank_runtimes.items()):
                if other_alias == alias:
                    continue
                close = other.runtime.begin_retirement()
                if close is not None:
                    close_actions.append(close)
                del self._rerank_runtimes[other_alias]
                log.info("rerank.runtime_retired alias=%s reason=role_change", other_alias)

            lane = RerankLane(
                runtime=entry.runtime,
                alias=alias,
                model=cfg.model,
                admission=self._admissions[alias],
                registry_generation=self._generation,
                config_version=config_version,
            )
        return lane

    def deactivate_rerank_runtime(self) -> None:
        """Retire any selected rerank runtime after the role becomes empty/invalid."""
        close_actions: list[Callable[[], None]] = []
        with _deferred_close_actions(close_actions), self._client_lock:
            for alias, entry in list(self._rerank_runtimes.items()):
                close = entry.runtime.begin_retirement()
                if close is not None:
                    close_actions.append(close)
                log.info("rerank.runtime_retired alias=%s reason=disabled", alias)
            self._rerank_runtimes.clear()

    def has_alias(self, alias: str) -> bool:
        """Check if *alias* exists in the registry."""
        return alias in self._models

    def has_dynamic_auth(self) -> bool:
        """Return whether any alias needs a runtime-minted backend credential."""
        return any(_is_dynamic_auth_mode(cfg.auth_mode) for cfg in self._models.values())

    def list_aliases(self) -> list[str]:
        """Return all registered model aliases."""
        return list(self._models.keys())

    def resolve(self, alias: str | None = None) -> tuple[Any, str, ModelConfig, int]:
        """Resolve *alias* to ``(client, model_name, config, generation)``.

        Uses :attr:`default` when *alias* is ``None``; a caller that wants the
        ``model.default_alias`` setting applied passes :meth:`effective_default`.
        Raises :class:`UnknownModelAliasError` for an alias that isn't loaded. One lock
        acquisition, so config, client and generation all come from the same
        registry snapshot and a caller stamping the returned generation
        beside the returned client holds an exactly-paired binding.
        """
        with self._client_lock:
            alias = alias or self.default
            cfg = self._models.get(alias)
            if cfg is None:
                reason, retryable = self.unavailable_reason(alias)
                raise UnknownModelAliasError(alias, retryable=retryable, reason=reason)
            return self._get_client_locked(alias), cfg.model, cfg, self._generation

    def resolve_binding(
        self, alias: str | None = None
    ) -> tuple[Any, str, ModelConfig, LLMProvider, ModelAdmission, int]:
        """Resolve client, model, config, provider, admission, and generation.

        The session bind primitive: everything a rebind commits, read under
        ONE lock acquisition, so a :meth:`reload` landing between separate
        ``resolve()`` / ``get_provider()`` calls cannot tear the binding by
        pairing old-map client and config with a new-map provider. The
        generation is read in the same hold, so the caller's stamp is
        exactly the snapshot its binding came from.

        Provider-leg construction failures are re-typed to
        :class:`ModelClientConstructionError`, matching the client leg: the
        alias provably exists here, so a plain ``ValueError`` would be
        misread by the bind path as alias-missing.
        """
        with self._client_lock:
            alias = alias or self.default
            cfg = self._models.get(alias)
            if cfg is None:
                reason, retryable = self.unavailable_reason(alias)
                raise UnknownModelAliasError(alias, retryable=retryable, reason=reason)
            client = self._get_client_locked(alias)
            try:
                provider = self._get_provider_locked(alias)
            except ModelClientConstructionError:
                raise
            except ValueError as exc:
                raise ModelClientConstructionError(str(exc)) from exc
            return (
                client,
                cfg.model,
                cfg,
                provider,
                self._admissions[alias],
                self._generation,
            )

    def adopt_skips(self, other: ModelRegistry) -> None:
        """Take *other*'s skip record: the load a reload or refresh just ran.

        A reload swaps models and routing, not this record, so every swap site
        calls this with the registry its load built, keeping the reasons current
        for :meth:`unavailable_reason` and the replies that name them.
        """
        with self._client_lock:
            self.skipped_aliases = dict(other.skipped_aliases)
            self.retryable_skips = other.retryable_skips

    def unavailable_reason(self, alias: str) -> tuple[str, bool]:
        """Why *alias* isn't loaded, in words any reader may see, and whether it
        may load by itself (the secret store not answering).

        The loader's own reason names secret reference paths and store mounts,
        so it stays where admins read it (the Sync result, doctor, the node
        log); this names only the kind of failure.
        """
        if alias in self.retryable_skips:
            return "the secret store holding its API key can't be reached", True
        if alias in self.skipped_aliases:
            return "its definition couldn't be loaded", False
        return "no enabled model definition by that name is loaded", False

    def effective_default(self, config_store: Any | None) -> str:
        """The alias a session that names no model runs on.

        The ``model.default_alias`` setting when it is set, else :attr:`default`.
        Read at use time and never checked against what loaded: resolving an
        alias that isn't loaded raises :class:`UnknownModelAliasError` rather
        than running another model (#1359).
        """
        if config_store is not None:
            setting = str(config_store.get("model.default_alias") or "").strip()
            if setting:
                return setting
        return self.default

    def resolve_agent_alias(self, kind: str, config_store: Any | None = None) -> str | None:
        """Return the configured alias for a sub-agent ``kind``.

        For ``"task"``: the ``model.task_alias`` setting (read from
        *config_store* when one is given), else ``task_model``, else the legacy
        single-knob ``agent_model``.  Any other kind (e.g. ``"agent"``,
        eval/utility paths) returns ``agent_model`` as-is.  ``None`` means
        nothing is configured and the caller runs the sub-agent on the session's
        own model.  The alias is not checked against what loaded.
        """
        if kind == "task":
            if config_store is not None:
                setting = str(config_store.get("model.task_alias") or "").strip()
                if setting:
                    return setting
            return self.task_model or self.agent_model
        return self.agent_model

    def resolve_agent_effort(self, kind: str, config_store: Any | None = None) -> str | None:
        """Return the reasoning effort for a sub-agent ``kind``.

        For ``"task"``: the ``model.task_effort`` setting (read from
        *config_store* when one is given), else ``task_effort``.  ``None``
        tells the caller to inherit the session's effort.
        """
        if kind == "task":
            if config_store is not None:
                setting = str(config_store.get("model.task_effort") or "").strip()
                if setting:
                    return setting
            return self.task_effort
        return None

    def offered_aliases(self, config_store: Any | None = None) -> list[str]:
        """The aliases to offer a model choosing where general work runs, sorted.

        A model that can't hold a chat (:func:`serves_chat`) is never offered.  With
        ``model.hide_utility_aliases`` on, neither is an alias a utility role names
        (:data:`UTILITY_ROLE_SETTINGS`), where an empty role names nothing.  The default stays
        whatever else names it, so a small cluster sharing one model keeps it.  This shapes what
        is offered, not what runs: every role reads its own setting, and naming a hidden alias
        still works.  With no store (the CLI) there is no setting to read, so only the first
        rule applies: a judge set by ``--judge-model`` or ``[judge] model`` stays listed.
        """
        configs = self._models
        offered = {a for a, cfg in configs.items() if serves_chat(cfg.capabilities, cfg.model)}
        if config_store is None or not config_store.get("model.hide_utility_aliases"):
            return sorted(offered)
        utility = {str(config_store.get(key) or "").strip() for key in UTILITY_ROLE_SETTINGS}
        return sorted(offered - (utility - {self.effective_default(config_store)}))

    @property
    def count(self) -> int:
        """Number of registered models."""
        return len(self._models)

    @property
    def generation(self) -> int:
        """Monotone count of completed :meth:`reload` swaps.

        Consumers compare by EQUALITY against the generation their binding
        was resolved from; any difference means "re-resolve everything
        derived from here". Never compare by ordering.
        """
        return self._generation

    @property
    def models(self) -> dict[str, ModelConfig]:
        """Return a copy of the models dict (public accessor for reload)."""
        return dict(self._models)

    # -- lifecycle -----------------------------------------------------------

    def reload(
        self,
        models: dict[str, ModelConfig],
        default: str,
        *,
        agent_model: str | None = None,
        app_state: Any,
        task_model: str | None = None,
        task_effort: str | None = None,
    ) -> None:
        """Hot-reload all model configs. Thread-safe; clears cached clients.

        THE model-registry swap chokepoint (complete mediation): every
        live-registry swap on every host routes through here, so the
        dynamic-auth-needs-key refusal below cannot be forgotten at a call
        site (fail-safe defaults). ``app_state`` is required, so a new call
        site must hand the real one. Raises :class:`DynamicAuthKeyError`
        WITHOUT mutating when refused, and the caller applies per-host
        policy.

        Every completed swap bumps :attr:`generation`; live sessions compare
        it per send and re-resolve on mismatch, so the swap reaches them even
        when an alias keeps its backend model id (see
        ``ChatSession._refresh_model_from_registry``).
        """
        key_err = dynamic_auth_key_error(models, app_state)
        if key_err:
            raise DynamicAuthKeyError(key_err)
        # Visibility, not a gate: a persisted row whose mode names the other
        # grant dialect stays valid to keep, but its mint always refuses on
        # this deployment — say so at every swap chokepoint.
        warn_profile_mismatched_aliases(models, app_state)
        rerank_close_actions: list[Callable[[], None]] = []
        with _deferred_close_actions(rerank_close_actions), self._client_lock:
            # FIRST write inside the lock, deliberately BEFORE the map swap
            # and the client teardown. The per-send refresh reads the maps
            # lock-free and samples the generation AFTER them (see
            # ``ChatSession._refresh_model_from_registry``); with the bump
            # ordered first, that reader can observe new-generation +
            # old-maps — a benign extra rebind, since ``resolve_binding()``
            # takes this lock and lands on the completed swap — but never
            # stale-generation + new-maps, which would let the skip-compare
            # pass and route the turn into a client this reload is about to
            # close. Sessions' STAMPED values come from
            # resolve()/resolve_binding() under this same lock, so a stamp
            # can never be newer than the binding it vouches for. Never
            # bumped on a refused reload: the key guard raises above, before
            # any mutation.
            self._generation += 1
            old_models = self._models
            self._models = dict(models)
            self.default = default
            self.agent_model = agent_model
            self.task_model = task_model
            self.task_effort = task_effort
            # Admission is strictly per alias.  Resize surviving gates in
            # place so live lanes and new resolutions coordinate through the
            # same FIFO even when the alias moves to a different endpoint.
            for alias, cfg in self._models.items():
                limit = int(getattr(cfg, "max_concurrency", 0))
                gate = self._admissions.get(alias)
                if gate is None:
                    self._admissions[alias] = ModelAdmission(alias, limit)
                else:
                    gate.set_limit(limit)
            # Rerank runtimes have their own transport and breaker state. A
            # cap-only or unrelated model reload preserves them; any relevant
            # endpoint/model/auth/capability change retires the old runtime now.
            for alias, entry in list(self._rerank_runtimes.items()):
                rerank_cfg = self._models.get(alias)
                if (
                    rerank_cfg is None
                    or not rerank_cfg.base_url.strip()
                    or not rerank_cfg.capabilities.get("supports_rerank")
                    or entry.config != _rerank_runtime_config(rerank_cfg, entry.config.instruction)
                ):
                    close = entry.runtime.begin_retirement()
                    if close is not None:
                        rerank_close_actions.append(close)
                    del self._rerank_runtimes[alias]
                    log.info("rerank.runtime_retired alias=%s reason=registry_reload", alias)
            # Removed aliases remain as tombstones for this registry's
            # lifetime.  A stale lane may still hold or queue on that object;
            # re-adding the alias must reconfigure the same gate rather than
            # split old and new work across two independent limits.
            # Selective teardown — close + drop only clients whose
            # construction/connection target changed (alias removed, or
            # base_url / api_key / provider / auth_mode / workspace scope
            # differs). Keeps connection pools warm for the common admin-edit
            # case where only ``model`` / ``temperature`` / ``context_window``
            # changed.
            for alias, client in list(self._clients.items()):
                old_cfg = old_models.get(alias)
                new_cfg = self._models.get(alias)
                if (
                    new_cfg is None
                    or old_cfg is None
                    or old_cfg.base_url != new_cfg.base_url
                    or old_cfg.api_key != new_cfg.api_key
                    or old_cfg.provider != new_cfg.provider
                    or old_cfg.auth_mode != new_cfg.auth_mode
                    or _anthropic_workspace_id_of(old_cfg) != _anthropic_workspace_id_of(new_cfg)
                ):
                    if hasattr(client, "close"):
                        client.close()
                    del self._clients[alias]
            # Providers are keyed on alias and depend on (cfg.provider,
            # cfg.server_compat["api_surface"]) — drop when either changes
            # or the alias was removed.
            for alias in list(self._providers.keys()):
                old_cfg = old_models.get(alias)
                new_cfg = self._models.get(alias)
                if (
                    new_cfg is None
                    or old_cfg is None
                    or old_cfg.provider != new_cfg.provider
                    or _api_surface_of(old_cfg) != _api_surface_of(new_cfg)
                ):
                    del self._providers[alias]

    def shutdown(self) -> None:
        """Close all cached client connections."""
        rerank_close_actions: list[Callable[[], None]] = []
        with _deferred_close_actions(rerank_close_actions), self._client_lock:
            for entry in self._rerank_runtimes.values():
                close = entry.runtime.begin_retirement()
                if close is not None:
                    rerank_close_actions.append(close)
            self._rerank_runtimes.clear()
            for client in self._clients.values():
                if hasattr(client, "close"):
                    client.close()
            self._clients.clear()
            self._providers.clear()


# ---------------------------------------------------------------------------
# Loading from config
# ---------------------------------------------------------------------------


# ``${NAME}``: what :func:`_resolve_env_vars` expands and :func:`stored_definition_error` refuses.
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve_env_vars(value: str) -> str:
    """Expand ``${VAR}`` patterns in *value* using environment variables.

    Unresolved variables are replaced with empty strings.
    """
    import os

    def _replace(m: re.Match[str]) -> str:
        return os.environ.get(m.group(1), "")

    return _ENV_PLACEHOLDER_RE.sub(_replace, value)


def stored_definition_error(row: Mapping[str, Any]) -> str:
    """Why a stored model definition *row* cannot load, or ``""``.

    A definition saved through the console is never expanded from the process
    environment: ``${VAR}`` belongs to what the operator writes (config.toml, the
    CLI). The console refuses a ``${VAR}`` in ``api_key`` or ``base_url`` on save,
    and the loader skips a database row that still holds one; both report this
    message. An api_key ``secret://`` reference is left to its resolver, which
    refuses ``${VAR}`` inside one.
    """
    from turnstone.core.secret_refs import is_reference

    for name, instead in (
        (
            "api_key",
            "enter the key itself, store a secret:// reference, or define the model in config.toml",
        ),
        (
            "base_url",
            "enter the URL itself, or define the model in config.toml, where a URL that"
            " carries a credential belongs",
        ),
    ):
        value = str(row.get(name) or "")
        match = _ENV_PLACEHOLDER_RE.search(value)
        if match is None or (name == "api_key" and is_reference(value)):
            continue
        return (
            f"{name} contains {match.group(0)}, which model definitions saved in the "
            f"console do not expand ({instead})"
        )
    return ""


def models_table(alias: str) -> str:
    """The config.toml table header that defines *alias*, as an operator would
    write it: ``[models.local]``, or ``[models."gpt-4.1"]`` when the alias isn't a
    bare TOML key (unquoted, a dot would name a nested table)."""
    import json

    key = alias if re.fullmatch(r"[A-Za-z0-9_-]+", alias) else json.dumps(alias)
    return f"[models.{key}]"


def describe_skipped(skipped: Mapping[str, str]) -> str:
    """``alias: reason`` for each skipped alias, sorted and joined by ``; ``.

    The one summary of ``skipped_aliases`` that the loader's empty-registry error,
    the console's write and reload replies and turnstone-doctor's verdict print.
    """
    return "; ".join(f"{alias}: {reason}" for alias, reason in sorted(skipped.items()))


def materialize_api_key(value: object) -> str:
    """Turn an ``api_key`` into the value a client sends.

    A ``secret://`` reference resolves through the store configured under ``[secrets]``; ``${VAR}``
    is never expanded inside a reference (an unset variable would quietly select a different
    secret). Anything else has its ``${VAR}`` expanded, so a key read from a stored model definition
    must pass :func:`stored_definition_error` first, as :func:`load_model_registry` does; only
    config.toml entries and the CLI's default key may reach the expansion, and a key it empties is
    refused (the empty key would select the provider SDK's own variable, a different credential).
    The result then follows the rule a reference's value does
    (:func:`turnstone.core.http_headers.checked_header_value`). Raises
    :class:`turnstone.core.secret_refs.SecretError` when a reference cannot be resolved, and
    :class:`turnstone.core.http_headers.HeaderValueError` when a literal key cannot be sent; neither
    message quotes the value.
    """
    from turnstone.core.secret_refs import is_reference, resolve

    if isinstance(value, str):
        if is_reference(value):
            return resolve(value)
        expanded = _resolve_env_vars(value)
        if value and not expanded:
            raise HeaderValueError(
                "api_key expands to nothing: a ${VAR} it names is unset or empty"
            )
        value = expanded
    return checked_header_value(value, "api_key")


def probe_api_key(value: str) -> str:
    """The key a one-off probe sends: console Detect and Re-calibrate, admin rerank-calibrate.

    A ``secret://`` reference resolves; ``${VAR}`` is sent as written, never expanded, since a
    probe can aim at an endpoint its caller chose. The value then follows the rule every key does
    (:func:`turnstone.core.http_headers.checked_header_value`). Raises
    :class:`turnstone.core.secret_refs.SecretError` or
    :class:`turnstone.core.http_headers.HeaderValueError`; neither message quotes the value.
    """
    from turnstone.core.secret_refs import resolve

    return checked_header_value(resolve(value), "api_key")


def _materialize_row_key(
    alias: str,
    raw: object,
    *,
    source: str,
    skipped: dict[str, str],
    retryable: set[str],
) -> str | None:
    """Materialise one definition's key, isolating a failure to that alias.

    A key :func:`materialize_api_key` refuses (a reference that cannot be resolved, a literal key
    :func:`turnstone.core.http_headers.checked_header_value` refuses, or one whose ``${VAR}``
    expands to nothing) drops the alias from this load and records the reason in *skipped*; ``None``
    is returned for it. An alias whose failure was the store not answering
    (``SecretError.retryable``) also goes in *retryable*, since it may load by itself once the store
    answers; any other failure takes it out. A store outage is covered one level down: the resolver
    keeps serving the value it fetched last while the store cannot answer, so only a reference this
    process never resolved is dropped by an outage.
    """
    from turnstone.core.secret_refs import SecretError

    try:
        return materialize_api_key(raw)
    except HeaderValueError as exc:
        reason = str(exc)
        may_clear = False
        # config.toml and the environment are read once per process; a stored row reloads.
        hint = (
            "fix the key in config.toml or its environment variable, then restart"
            if source == "config"
            else "fix the key in the Models tab, then Sync to Nodes"
        )
    except SecretError as exc:
        reason = str(exc)
        may_clear = exc.retryable
        hint = "fix the reference or the [secrets] store, then Sync to Nodes"
    # The mark follows the reason kept: a config.toml entry overrides a stored
    # row of the same alias, so its definitive failure replaces the row's
    # retryable one.
    if may_clear:
        retryable.add(alias)
    else:
        retryable.discard(alias)
    skipped[alias] = reason
    log.error("model_registry.alias_skipped", alias=alias, source=source, error=reason, hint=hint)
    return None


def _keep_running_config(
    alias: str, keep: Mapping[str, ModelConfig] | None, configs: dict[str, ModelConfig]
) -> None:
    """Keep *alias*'s running config, whole, when its key could not be materialised.

    Only the secret refresh timer passes *keep*. The config is the one serving
    now, so no key is ever paired with a changed endpoint; the alias then
    counts as loaded, so it is not reported skipped and routing does not move.
    """
    if keep is not None and alias in keep:
        configs[alias] = keep[alias]
        log.warning(
            "model_registry.alias_kept_running",
            alias=alias,
            hint=(
                "this alias's key could not be materialised (see model_registry.alias_skipped); "
                "Sync to Nodes applies the refusal"
            ),
        )


def _resolve_openai_provider(provider: str, base_url: str) -> str:
    """Distinguish commercial OpenAI from local OpenAI-compatible servers.

    When ``provider`` is ``"openai"`` but the ``base_url`` does not point to
    ``api.openai.com``, the model is on a local server (vLLM, llama.cpp, etc.)
    and should use the Chat Completions provider (``"openai-compatible"``).
    """
    if provider == "openai" and base_url and "api.openai.com" not in base_url:
        try:
            from urllib.parse import urlparse

            hostname = urlparse(base_url).hostname or ""
        except Exception:
            hostname = ""
        if hostname.endswith(".googleapis.com"):
            return "google"
        return "openai-compatible"
    return provider


def _coerce_context_window(raw: Any, alias: str) -> int:
    """Read a definition's ``context_window``; garbage and negatives become 0."""
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        log.warning("Model '%s' has invalid context_window %r, auto-detecting", alias, raw)
        return 0
    return max(0, value)


def _coerce_override[N: (int, float)](
    raw: Any,
    convert: Callable[[Any], N],
    alias: str,
    field: str,
    *,
    low: N,
    high: N | None = None,
) -> N | None:
    """Read a definition's ``temperature`` or ``max_tokens``; garbage becomes unset.

    A value that isn't a number, or falls outside the range the console accepts, is
    logged and left unset, as config.toml's overrides are: the definition still
    loads, and unset means the global default. The console refuses such a value
    when it saves one, so only a direct write to the table stores it.
    """
    if raw is None:
        return None
    value: N | None
    try:
        value = convert(raw)
    except (TypeError, ValueError, OverflowError):
        value = None
    # NaN fails every comparison, so the range check refuses it too.
    if value is None or not low <= value or (high is not None and not value <= high):
        log.warning("model_registry.override_invalid", alias=alias, field=field, value=raw)
        return None
    return value


def _probe_context_window(cfg: ModelConfig) -> tuple[int | None, str]:
    """Ask *cfg*'s own endpoint for its window.

    Returns ``(window, note)`` on a hit — *note* is empty, or says the
    number came from a single-model server whose served id differs from
    the definition — and ``(None, why)`` on a miss. Endpoint metadata only
    (vLLM ``max_model_len``, llama.cpp ``n_ctx_train``): the commercial
    OpenAI table is never consulted for a local server, so a model served
    under a commercial id cannot inherit that model's window.

    The round trip runs on a daemon thread under a wall-clock deadline: the
    SDK timeout bounds the socket phases, but a wedged resolver would pin a
    non-daemon worker past process exit.
    """
    from turnstone.core.deadline import DeadlineExceededError, run_with_deadline

    try:
        result = run_with_deadline(
            lambda: probe_model_endpoint(
                cfg.provider,
                cfg.base_url,
                cfg.api_key,
                target_model=cfg.model,
                static_table=False,
                timeout=_LOADER_PROBE_TIMEOUT,
                workspace_id=_anthropic_workspace_id_of(cfg),
            ),
            timeout=_LOADER_PROBE_TIMEOUT + 1.0,
            poll=0.05,
            thread_name="ctx-probe-io",
        )
    except DeadlineExceededError:
        return None, f"the endpoint probe did not answer within {_LOADER_PROBE_TIMEOUT:.0f} s"
    except Exception as exc:  # noqa: BLE001 - a probe failure is a miss, never a boot crash
        return None, f"the endpoint probe raised {type(exc).__name__}"
    if result.get("error"):
        return None, f"the endpoint probe failed ({result['error']})"
    ctx = result.get("context_window")
    if not isinstance(ctx, int) or ctx <= 0:
        return None, "the endpoint does not report a context window"
    if result.get("model_found"):
        return ctx, ""
    # A single-model server is this model whatever it calls itself (vLLM
    # often serves a path, not the alias name); on a multi-model endpoint
    # the number must belong to this model.
    listed = result.get("available_models") or []
    if len(listed) == 1:
        return ctx, f"single-model server, served as {listed[0]!r}"
    return None, f"model {cfg.model!r} is not in the endpoint's model list"


def _same_endpoint(a: ModelConfig, b: ModelConfig) -> bool:
    """Same provider, host, model and workspace scope — a different scope may
    be served by a different backend, so a detected window never crosses it."""
    return (a.provider, a.base_url.rstrip("/"), a.model, _anthropic_workspace_id_of(a)) == (
        b.provider,
        b.base_url.rstrip("/"),
        b.model,
        _anthropic_workspace_id_of(b),
    )


def _detected_before(
    prior: Mapping[str, ModelConfig] | None, alias: str, cfg: ModelConfig
) -> int | None:
    """The window *prior* detected for *alias* from *cfg*'s endpoint, if any."""
    previous = prior.get(alias) if prior else None
    if previous is not None and previous.context_window_detected and _same_endpoint(previous, cfg):
        return previous.context_window
    return None


def _resolve_context_windows(
    configs: dict[str, ModelConfig],
    *,
    detect: bool,
    inherited: int = 0,
    prior: Mapping[str, ModelConfig] | None = None,
    reprobe: bool = True,
) -> dict[str, ModelConfig]:
    """Replace every ``context_window == 0`` with an auto-detected window.

    With *reprobe* False, a definition that *prior* already detected from the
    same endpoint keeps that window without a probe; only new or changed ones
    are asked.

    ``0`` is the Models tab's "auto-detect" sentinel. In order:

    1. A definition with a capability-table provider (anthropic, openai,
       xai) takes its table entry. Google publishes no table, so its
       definitions need an explicit window.
    2. A caller-supplied *inherited* window — the CLI's own bootstrap
       detection or ``--context-window`` — applies to the local-server
       definitions the CLI would otherwise probe.
    3. A local-server definition is asked directly when *detect* is set —
       one ``/v1/models`` round trip against its own endpoint, identical
       definitions sharing one probe, concurrently on bounded daemon
       threads — so a backend restarted with a different window is picked
       up by the next hot-reload.
    4. When that probe misses, a definition the registry being hot-reloaded
       (*prior*) had detected from the same endpoint and model keeps that
       window: a backend mid-restart cannot shrink live sessions. A prior
       that was explicit, or a fallback, is not carried.
    5. Anything still unresolved — an unlisted commercial id, a silent or
       unreachable endpoint — gets :data:`FALLBACK_CONTEXT_WINDOW` and a
       warning naming the alias and the reason. A rerank-only definition has
       no chat window and takes the fallback silently.
    """
    from dataclasses import replace

    from turnstone.core.providers import lookup_model_capabilities

    unresolved: dict[str, str] = {}
    to_probe: list[str] = []
    for alias, cfg in list(configs.items()):
        if cfg.context_window > 0:
            continue
        if cfg.capabilities.get("supports_rerank"):
            configs[alias] = replace(cfg, context_window=FALLBACK_CONTEXT_WINDOW)
            continue
        if cfg.provider not in LOCAL_PROVIDERS:
            try:
                known = lookup_model_capabilities(cfg.provider, cfg.model)
            except ValueError:
                # An unrecognised provider string fails at first use, as it
                # always has; the window must not turn it into a boot crash.
                unresolved[alias] = f"provider {cfg.provider!r} is not recognised"
                continue
            if known is None:
                # The provider default would be a guess that can exceed the
                # real window and hard-fail turns; say so instead.
                unresolved[alias] = f"{cfg.provider} has no capability entry for {cfg.model!r}"
                continue
            configs[alias] = replace(cfg, context_window=int(known["context_window"]))
            continue
        if inherited > 0:
            configs[alias] = replace(cfg, context_window=inherited)
            continue
        if _is_dynamic_auth_mode(cfg.auth_mode):
            unresolved[alias] = "the endpoint needs a per-call credential, so it is not probed"
        elif not cfg.base_url:
            unresolved[alias] = "the definition has no base_url"
        elif not detect:
            unresolved[alias] = "endpoint detection is off in this process"
        elif not reprobe and (detected := _detected_before(prior, alias, cfg)) is not None:
            configs[alias] = replace(cfg, context_window=detected, context_window_detected=True)
        else:
            to_probe.append(alias)

    if to_probe:
        from concurrent.futures import ThreadPoolExecutor

        # Identical definitions (same endpoint, credential, workspace scope
        # and model) share one round trip; each worker only waits on its own
        # deadline-bounded daemon thread, so the pool drains within a few
        # probe budgets however many endpoints are down.
        by_identity: dict[tuple[str, str, str, str, str, str], list[str]] = {}
        for alias in to_probe:
            cfg = configs[alias]
            key = (
                cfg.provider,
                cfg.base_url.rstrip("/"),
                cfg.api_key,
                cfg.auth_mode,
                cfg.model,
                _anthropic_workspace_id_of(cfg),
            )
            by_identity.setdefault(key, []).append(alias)
        groups = list(by_identity.values())
        with ThreadPoolExecutor(
            max_workers=min(16, len(groups)), thread_name_prefix="ctx-probe"
        ) as pool:
            outcomes = list(
                pool.map(_probe_context_window, [configs[aliases[0]] for aliases in groups])
            )
        for aliases, (ctx, note) in zip(groups, outcomes, strict=True):
            for alias in aliases:
                if ctx is None:
                    unresolved[alias] = note
                    continue
                cfg = configs[alias]
                configs[alias] = replace(cfg, context_window=ctx, context_window_detected=True)
                log.info(
                    "Model '%s': context_window %s (detected from %s%s)",
                    alias,
                    f"{ctx:,}",
                    cfg.base_url,
                    f"; {note}" if note else "",
                )

    for alias, why in unresolved.items():
        cfg = configs[alias]
        previous = prior.get(alias) if prior else None
        if (
            previous is not None
            and previous.context_window_detected
            and _same_endpoint(previous, cfg)
        ):
            configs[alias] = replace(
                cfg, context_window=previous.context_window, context_window_detected=True
            )
            log.info(
                "Model '%s': keeping the previously detected context_window %s (%s)",
                alias,
                f"{previous.context_window:,}",
                why,
            )
            continue
        emit = log.warning if detect else log.debug
        emit(
            "Model '%s': context_window is 0 (auto-detect) but %s — using %s until "
            "context_window is set on the model definition",
            alias,
            why,
            f"{FALLBACK_CONTEXT_WINDOW:,}",
        )
        configs[alias] = replace(configs[alias], context_window=FALLBACK_CONTEXT_WINDOW)
    return configs


@functools.lru_cache(maxsize=256)
def _warn_borrowed_row_once(model: str) -> None:
    """Name an ``anthropic`` model that has no capability row of its own.

    Such a model works, on the row of an older release or on the default row, so
    the gap is easy to miss.  Once per name and process: the registry loads again
    on every Sync and secret refresh.
    """
    from turnstone.core.providers._anthropic import borrowed_capability_row

    row = borrowed_capability_row(model)
    if row is not None:
        log.warning(
            "model_registry.borrowed_capability_row",
            model=model,
            capability_row=row,
            hint=(
                "this model has no capability row of its own, and the limits and request settings "
                "of the one it borrows may not fit: check the context window and the capabilities "
                "in its definition, or upgrade if a newer release has a row for it"
            ),
        )


def load_model_registry(
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    context_window: int = 0,
    provider: str = "openai",
    storage: Any | None = None,
    strict: bool = False,
    allow_empty: bool = False,
    detect_context_windows: bool = False,
    prior: Mapping[str, ModelConfig] | None = None,
    keep_refused: Mapping[str, ModelConfig] | None = None,
    max_tokens: int | None = None,
    reprobe_known_windows: bool = True,
) -> ModelRegistry:
    """Build a ModelRegistry from CLI args, ``config.toml``, and database.

    Precedence (highest to lowest):

    1. ``[models.*]`` sections in config.toml define named models
       (``source="config"``).  These override DB entries with the same
       alias in-memory only — the DB rows are never modified.
    2. Database model definitions (``source="db"``), loaded when
       *storage* is provided.
    3. The CLI's ``--base-url`` / ``--api-key`` / ``--model`` synthesize a
       ``"default"`` entry when nothing else defines a model. The server
       passes none of these: its models come from the DB and config.toml only.
    4. ``[model].default``, ``[model].agent_model``, ``[model].task_model``, ``[model].task_effort``
       control routing. ``task_model`` overrides ``agent_model`` for the task sub-agent; it falls
       back to ``agent_model`` when unset. With ``[model].default`` unset, the default is the model
       named ``default``, else the first defined (:func:`pick_default_alias`). Routing aliases are
       kept as configured even when their model didn't load (#1359).

    ``strict``: when True, a storage read failure during the DB-rows step
    re-raises instead of degrading to a config.toml-only registry.
    Callers that hot-reload an existing registry need this so a transient
    DB outage doesn't silently drop every DB-sourced alias when the
    truncated result is applied via ``ModelRegistry.reload``.  The node's
    boot passes it too, so a supervisor restart retries the read instead
    of the node running degraded until a Sync (#1406).  The CLI, doctor
    and the console's coordinator bootstrap keep the config-only fallback.

    ``allow_empty``: when True, returns an empty registry instead of raising
    when no models are defined anywhere.  Server entry points pass this so a
    node boots and registers with no models yet, to be configured live via the
    admin panel.  The CLI leaves it False — a REPL with no model is unusable
    and there's no live panel to fix it.

    ``max_tokens``: the CLI's ``--max-tokens``. The CLI has no stored settings,
    so this stands in for ``model.max_tokens``: it is the reply limit of every
    entry that sets none of its own, the synthesized ``"default"`` included, and
    the framework's own calls on such a model (the judges) take the limit of
    the session's turns. The server passes none.

    ``context_window``: the CLI's bootstrap window. It sizes the synthesized
    ``"default"`` entry and, when non-zero, every
    local-server definition whose own ``context_window`` is ``0``. The
    server passes ``0``, and ``0`` (the Models tab's "auto-detect") is then
    resolved per definition by :func:`_resolve_context_windows` — from the
    provider's capability table, from the registry being hot-reloaded
    (``prior``), or from the definition's own endpoint when
    ``detect_context_windows`` is set (server boot and hot-reload, console,
    doctor). Callers that must not touch the network leave it False and
    unresolved local definitions fall back to :data:`FALLBACK_CONTEXT_WINDOW`.

    ``reprobe_known_windows``: False (the secret refresh timer) probes only
    the definitions whose window *prior* has not already detected from the
    same endpoint; an operator's reload re-probes them all.

    ``keep_refused``: the running registry's models, passed by the secret
    refresh timer. An alias in it whose api_key this load refuses (see
    :func:`_materialize_row_key`) keeps that running config whole (endpoint and
    key as they are serving) instead of being left out, so a refusal changes
    nothing until an operator's Sync applies it.
    """
    import json as _json

    cfg = load_config()
    models_section: dict[str, Any] = cfg.get("models", {})
    model_section: dict[str, Any] = cfg.get("model", {})
    if isinstance(models_section, dict):
        discovered_sections: dict[str, Any] = {}
        static_sections: dict[str, Any] = {}
        for alias, entry in models_section.items():
            if (
                not isinstance(entry, dict)
                or not bool(entry.get("discover"))
                or str(entry.get("model") or "").strip() != "*"
            ):
                static_sections[alias] = entry
                continue
            discovery_base_url = _resolve_env_vars(entry.get("base_url", base_url))
            discovery_provider = _resolve_openai_provider(
                entry.get("provider", "openai"), discovery_base_url
            )
            discovery_key = _materialize_row_key(
                alias,
                entry.get("api_key", api_key),
                source="config",
                skipped={},
                retryable=set(),
            )
            if discovery_key is None or not discovery_base_url:
                log.warning("Model discovery entry '%s' is missing a base URL or key", alias)
                continue
            result = probe_model_endpoint(
                discovery_provider,
                discovery_base_url,
                discovery_key,
                static_table=False,
            )
            available = result.get("available_models") or []
            context_windows = result.get("context_windows") or {}
            if not result.get("reachable") or not available:
                log.warning(
                    "Model discovery entry '%s' failed: %s",
                    alias,
                    result.get("error") or "endpoint returned no models",
                )
                continue
            for model_id in available:
                model_id = str(model_id).strip()
                if not model_id:
                    continue
                discovered_sections[model_id] = {
                    **entry,
                    "model": model_id,
                    "discover": False,
                    "context_window": context_windows.get(model_id, entry.get("context_window", 0)),
                }
        models_section = {**discovered_sections, **static_sections}
    if "fallback" in model_section and "fallback" not in _REMOVED_MODEL_KEYS_WARNED:
        _REMOVED_MODEL_KEYS_WARNED.add("fallback")
        log.warning(
            "model_registry.fallback_ignored",
            hint=(
                "config.toml [model] fallback is ignored: the failover chain was removed "
                "(#1359), and a turn whose model fails no longer moves to another model"
            ),
        )
    api_section = cfg.get("api")
    api_base_url_present = isinstance(api_section, dict) and bool(api_section.get("base_url"))

    configs: dict[str, ModelConfig] = {}
    # Aliases dropped from this load because their api_key could not be
    # materialised (see ``_materialize_row_key``) or their stored row holds a
    # ${VAR} (see ``stored_definition_error``); the registry carries them so
    # reload replies and the console can name them.
    skipped_aliases: dict[str, str] = {}
    # The ${VAR} skips among them, logged once config.toml has had its say.
    placeholder_skips: dict[str, str] = {}
    # The skips whose failure was the secret store not answering.
    retryable_skips: set[str] = set()
    # Every alias an operator defined, in definition order, whether or not it
    # loads, mapped to whether it can hold a chat: the default is picked from
    # the chat ones, so a load that leaves the first definition out does not
    # move the default to the next one (#1359).
    defined: dict[str, bool] = {}

    # 1. Load DB model definitions (lowest priority, overridden by config.toml)
    if storage is not None:
        try:
            for row in storage.list_model_definitions(enabled_only=True):
                alias = row["alias"]
                caps: dict[str, Any] = {}
                if row.get("capabilities"):
                    try:
                        parsed = _json.loads(row["capabilities"])
                        if isinstance(parsed, dict):
                            caps = parsed
                    except (ValueError, TypeError, RecursionError):
                        pass  # falls back to empty capabilities
                defined.setdefault(alias, serves_chat(caps, str(row.get("model") or "")))
                # Extract server_compat from capabilities (namespaced key)
                row_server_compat = caps.pop("server_compat", {})
                if not isinstance(row_server_compat, dict):
                    row_server_compat = {}
                row_base_url = str(row.get("base_url") or "")
                # A stored row is never expanded from the environment: one still
                # holding a ${VAR} is skipped, named, so expansion further down
                # can reach only a caller's default key (the ``or api_key``).
                placeholder_error = stored_definition_error(row)
                if placeholder_error:
                    skipped_aliases[alias] = placeholder_skips[alias] = placeholder_error
                    continue
                row_provider = _resolve_openai_provider(row.get("provider", "openai"), row_base_url)
                row_server_compat = _normalize_workspace_id(alias, row_server_compat, row_provider)
                if row_provider in LOCAL_PROVIDERS and not row_base_url:
                    # The console refuses this at save time; a row that predates
                    # that check would only fail on a user's first turn.
                    log.warning(
                        "Model '%s' is a %s definition without a base_url — set it in "
                        "the Models tab; skipping",
                        alias,
                        row_provider,
                    )
                    continue
                row_model = row["model"]
                # 0 = auto-detect, resolved per definition below
                row_ctx = _coerce_context_window(row.get("context_window"), alias)
                # Per-model sampling overrides (None = use global default)
                row_temperature = _coerce_override(
                    row.get("temperature"), float, alias, "temperature", low=0.0, high=2.0
                )
                row_max_tokens = _coerce_override(
                    row.get("max_tokens"), int, alias, "max_tokens", low=1
                )
                row_reasoning_effort = row.get("reasoning_effort")
                # Per-model reasoning flags. Defaults match the dataclass so a
                # pre-052 row missing these columns degrades gracefully.
                row_surface_persisted_reasoning = bool(row.get("surface_persisted_reasoning", True))
                row_replay_reasoning = bool(row.get("replay_reasoning_to_model", False))
                # Per-user OBO auth (defaults match a pre-068/pre-069 row
                # missing the columns → "static", no audience/scopes →
                # unchanged behaviour).
                row_auth_mode, row_obo_audience, row_obo_scopes = _normalize_auth_mode(
                    alias,
                    row.get("auth_mode"),
                    row.get("obo_audience"),
                    row.get("obo_scopes"),
                )
                row_api_key = _materialize_row_key(
                    alias,
                    row.get("api_key") or api_key,
                    source="db",
                    skipped=skipped_aliases,
                    retryable=retryable_skips,
                )
                if row_api_key is None:
                    _keep_running_config(alias, keep_refused, configs)
                    continue
                configs[alias] = ModelConfig(
                    alias=alias,
                    base_url=row_base_url,
                    api_key=row_api_key,
                    model=row_model,
                    context_window=row_ctx,
                    provider=row_provider,
                    capabilities=caps,
                    source="db",
                    temperature=row_temperature,
                    max_tokens=row_max_tokens,
                    reasoning_effort=row_reasoning_effort
                    if row_reasoning_effort is not None
                    else None,
                    surface_persisted_reasoning=row_surface_persisted_reasoning,
                    replay_reasoning_to_model=row_replay_reasoning,
                    server_compat=row_server_compat,
                    auth_mode=row_auth_mode,
                    obo_audience=row_obo_audience,
                    obo_scopes=row_obo_scopes,
                    max_concurrency=row.get("max_concurrency", 0),
                )
        except (ModelAuthConfigError, ModelConcurrencyConfigError):
            # Configuration errors are authoritative row content, not a
            # transient storage-read failure. Never degrade past them into a
            # config-only registry or provider SDK environment credentials.
            raise
        except Exception:
            if strict:
                raise
            log.warning("Failed to load model definitions from storage", exc_info=True)

    # 2. Build configs from [models.*] sections (overrides DB for same alias)
    for alias, entry in models_section.items():
        if not isinstance(entry, dict):
            continue
        entry_caps_raw = entry.get("capabilities")
        defined.setdefault(
            alias,
            serves_chat(
                entry_caps_raw if isinstance(entry_caps_raw, dict) else {},
                str(entry.get("model") or ""),
            ),
        )
        model_name = entry.get("model", "")
        if not model_name:
            log.warning("Model entry '%s' has no model name, skipping", alias)
            continue
        if not base_url and "base_url" not in entry and "provider" not in entry:
            # No caller endpoint to inherit, and the default provider without
            # a base_url is the commercial OpenAI API: an entry written for a
            # local server would send its prompts there. Refuse it instead.
            log.warning(
                "Model '%s' names neither base_url nor provider — set base_url "
                "(local server) or provider (commercial API) on the [models.%s] "
                "entry; skipping it (a database definition of the same alias, "
                "if any, stays in force)",
                alias,
                alias,
            )
            continue
        entry_base_url = _resolve_env_vars(entry.get("base_url", base_url))
        if "base_url" in entry and not entry_base_url:
            # Same hazard through the back door: an empty value or an unset
            # ${VAR} would resolve to the provider's public endpoint.
            log.warning(
                "Model '%s' has an empty base_url (or its ${VAR} is unset) — set it "
                "on the [models.%s] entry; skipping it (a database definition of "
                "the same alias, if any, stays in force)",
                alias,
                alias,
            )
            continue
        # Per-model sampling overrides from config.toml — invalid values
        # are logged and treated as None (inherit global default).
        entry_temp: float | None = None
        entry_max_tokens: int | None = None
        entry_effort: str | None = None
        raw_temp = entry.get("temperature")
        if raw_temp is not None:
            try:
                entry_temp = float(raw_temp)
                if not 0.0 <= entry_temp <= 2.0:
                    log.warning(
                        "Model '%s' temperature %.2f out of range [0, 2], ignoring",
                        alias,
                        entry_temp,
                    )
                    entry_temp = None
            except (ValueError, TypeError):
                log.warning("Model '%s' has invalid temperature %r, ignoring", alias, raw_temp)
        raw_mt = entry.get("max_tokens")
        if raw_mt is not None:
            try:
                entry_max_tokens = int(raw_mt)
                if entry_max_tokens < 1:
                    log.warning("Model '%s' max_tokens %d < 1, ignoring", alias, entry_max_tokens)
                    entry_max_tokens = None
            except (ValueError, TypeError):
                log.warning("Model '%s' has invalid max_tokens %r, ignoring", alias, raw_mt)
        raw_effort = entry.get("reasoning_effort")
        if raw_effort is not None:
            entry_effort = str(raw_effort)
        entry_caps = (
            dict(entry.get("capabilities", {}))
            if isinstance(entry.get("capabilities"), dict)
            else {}
        )
        entry_server_compat = entry_caps.pop("server_compat", {})
        if not isinstance(entry_server_compat, dict):
            entry_server_compat = {}
        entry_provider = _resolve_openai_provider(entry.get("provider", "openai"), entry_base_url)
        entry_server_compat = _normalize_workspace_id(alias, entry_server_compat, entry_provider)
        if entry_provider in LOCAL_PROVIDERS and not entry_base_url:
            log.warning(
                "Model '%s' is a %s entry without a base_url — set it on the "
                "[models.%s] entry; skipping",
                alias,
                entry_provider,
                alias,
            )
            continue
        if (
            not base_url
            and entry_provider == "openai"
            and "base_url" not in entry
            and api_base_url_present
        ):
            # provider = "openai" with no base_url is the commercial API. A
            # file that still carries [api] base_url was written when such an
            # entry inherited that endpoint; sending its prompts to the
            # commercial API instead is the one outcome to refuse.
            log.warning(
                "Model '%s' names provider \"openai\" without a base_url while "
                "config.toml still carries [api] base_url, which the server no "
                "longer applies — set base_url on the [models.%s] entry (or drop "
                "[api] if the commercial API is intended); skipping",
                alias,
                alias,
            )
            continue
        if (
            not base_url
            and entry_provider not in LOCAL_PROVIDERS
            and entry_provider != "openai"
            and "base_url" not in entry
            and api_base_url_present
        ):
            # Empty base_url is the normal shape for these providers (the
            # SDK default), so the entry loads — but say where it now goes.
            log.warning(
                "Model '%s' (provider %s) has no base_url and config.toml still carries "
                "[api] base_url, which the server no longer applies — the entry targets "
                "the provider's public endpoint; set base_url on [models.%s] if a local "
                "server was intended",
                alias,
                entry_provider,
                alias,
            )
        entry_auth_mode, entry_obo_audience, entry_obo_scopes = _normalize_auth_mode(
            alias,
            entry.get("auth_mode", "static"),
            entry.get("obo_audience", ""),
            entry.get("obo_scopes", ""),
        )
        # From here config.toml's entry is the alias's definition, key or no
        # key, so its kind replaces a stored row's (the row's place is kept).
        defined[alias] = serves_chat(
            entry_caps_raw if isinstance(entry_caps_raw, dict) else {}, str(model_name)
        )
        entry_api_key = _materialize_row_key(
            alias,
            entry.get("api_key", api_key),
            source="config",
            skipped=skipped_aliases,
            retryable=retryable_skips,
        )
        if entry_api_key is None:
            # config.toml overrides the database for this alias even when its key
            # cannot be materialised: a database row must not quietly take over
            # the routing the operator pinned in the file.
            configs.pop(alias, None)
            _keep_running_config(alias, keep_refused, configs)
            continue
        configs[alias] = ModelConfig(
            alias=alias,
            base_url=entry_base_url,
            api_key=entry_api_key,
            model=model_name,
            # 0 = auto-detect, resolved per definition below
            context_window=_coerce_context_window(entry.get("context_window"), alias),
            provider=entry_provider,
            capabilities=entry_caps,
            source="config",
            temperature=entry_temp,
            max_tokens=entry_max_tokens,
            reasoning_effort=entry_effort,
            server_compat=entry_server_compat,
            auth_mode=entry_auth_mode,
            obo_audience=entry_obo_audience,
            obo_scopes=entry_obo_scopes,
            max_concurrency=entry.get("max_concurrency", 0),
        )

    # 3. Back-compat shim: synthesize a "default" alias from CLI/auto-detected
    # ``--base-url`` + ``--model`` only when no DB or config.toml models exist.
    # Auto-creating "default" alongside DB models leaks a non-routing alias
    # into the public list — the LLM picks it in task_agent
    # ``model=`` and silently bypasses the operator's per-role
    # task_alias override (the "default" alias points at
    # whatever --base-url was at boot, not at the configured default).
    # Models recorded in skipped_aliases do not count as absent: the
    # empty-registry error below names them instead.
    if not configs and model and not skipped_aliases:
        configs["default"] = ModelConfig(
            alias="default",
            base_url=base_url,
            api_key=api_key,
            model=model,
            context_window=context_window,
            provider=_resolve_openai_provider(provider, base_url),
        )
        defined.setdefault("default", serves_chat({}, model))

    if max_tokens is not None:
        # The CLI has no stored settings: its limit stands in for ``model.max_tokens`` on
        # every definition that sets none of its own.
        from dataclasses import replace

        for name, definition in list(configs.items()):
            if definition.max_tokens is None:
                configs[name] = replace(definition, max_tokens=max_tokens)

    # A database row recorded as skipped is of no consequence when config.toml
    # serves the alias; only aliases that are really absent count.
    for alias in configs:
        skipped_aliases.pop(alias, None)
    retryable_skips.intersection_update(skipped_aliases)
    for alias, reason in placeholder_skips.items():
        if alias in skipped_aliases:
            log.error("model_registry.alias_skipped", alias=alias, source="db", error=reason)

    # Routing names what configuration says, loaded or not (#1359). The default
    # comes from config.toml and the defined models, never from the set that
    # loaded, and a routing alias that didn't load is kept: resolving it raises
    # UnknownModelAliasError instead of quietly running another model.
    default_alias = pick_default_alias(
        str(model_section.get("default") or "").strip(),
        [alias for alias, chat in defined.items() if chat],
    )
    # Agent model (legacy single-knob fallback for the task_agent sub-agent)
    agent_model = str(model_section.get("agent_model") or "").strip() or None
    # Per-kind sub-agent model — overrides agent_model for the task role
    task_model = str(model_section.get("task_model") or "").strip() or None
    for role, routed in (
        ("default", default_alias),
        ("agent_model", agent_model),
        ("task_model", task_model),
    ):
        if routed and routed not in configs:
            log.warning(
                "model_registry.routing_alias_not_loaded",
                role=role,
                alias=routed,
                defined=routed in defined,
            )

    # Per-kind reasoning effort.  None means task inherits the session.
    # Typos in config.toml shouldn't silently flow to the provider — log and
    # drop unknown values (unlike the routing aliases above, which are kept
    # and fail where they're used).
    valid_efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}

    def _validate_effort(value: Any, key: str) -> str | None:
        if value is None:
            return None
        # Treat empty / whitespace as unset.  Operators commonly write
        # `task_effort = ""` to make "leave it default" explicit; warning
        # on that benign case would just be noise.
        coerced = str(value).strip().lower()
        if not coerced:
            return None
        if coerced not in valid_efforts:
            log.warning(
                "Configured %s '%s' is not a recognised effort level "
                "(expected one of %s), ignoring",
                key,
                coerced,
                sorted(valid_efforts),
            )
            return None
        return coerced

    task_effort = _validate_effort(model_section.get("task_effort"), "task_effort")

    if not configs:
        if not allow_empty:
            if skipped_aliases:
                message = "No model definitions could be loaded. Skipped: " + describe_skipped(
                    skipped_aliases
                )
            else:
                message = (
                    "No model definitions found. Provide --model, configure [models.*] "
                    "in config.toml, or add model definitions in the admin panel."
                )
            raise ValueError(message)
        # Degraded boot: the server starts with no models configured yet and
        # registers normally. Models added via the admin panel hot-reload in
        # without a restart (POST /v1/api/_internal/model-reload). Until then
        # every model lookup raises, so requests fail cleanly rather than the
        # process refusing to start.
        log.warning(
            "No model definitions found — starting with an empty registry. "
            "Add models in the admin panel; they load without a restart."
        )
        return ModelRegistry(
            models={},
            default=default_alias,
            agent_model=agent_model,
            task_model=task_model,
            task_effort=task_effort,
            skipped_aliases=skipped_aliases,
            retryable_skips=retryable_skips,
        )

    for definition in configs.values():
        if definition.provider == "anthropic":
            _warn_borrowed_row_once(definition.model)

    configs = _resolve_context_windows(
        configs,
        detect=detect_context_windows,
        inherited=context_window,
        prior=prior,
        reprobe=reprobe_known_windows,
    )

    return ModelRegistry(
        models=configs,
        default=default_alias,
        agent_model=agent_model,
        task_model=task_model,
        task_effort=task_effort,
        skipped_aliases=skipped_aliases,
        retryable_skips=retryable_skips,
    )


# ---------------------------------------------------------------------------
# Model auto-detection
# ---------------------------------------------------------------------------


def _select_best_model(model_ids: list[str], provider: str) -> str:
    """Pick the best default model from a list of available model IDs.

    - **anthropic**: latest Opus model (highest generation number).
    - **openai**: latest base GPT-N.N model (not mini/nano/pro variants).
    - **other** (local servers): first model in the list.
    """
    import re

    if provider == "anthropic":
        # Prefer opus, then sonnet, then haiku — highest generation first
        opus = [m for m in model_ids if "opus" in m]
        if opus:
            opus.sort(reverse=True)
            return opus[0]
        sonnet = [m for m in model_ids if "sonnet" in m]
        if sonnet:
            sonnet.sort(reverse=True)
            return sonnet[0]
        return model_ids[0]

    if provider == "xai":
        # Prefer base grok-N.N reasoning models (skip image/voice/video
        # variants and dated multi-agent snapshots when a base flagship
        # is available).  Use tuple-of-ints version ordering so
        # ``grok-4.20`` sorts after ``grok-4.3`` — ``float`` would
        # mis-order them (``float("4.20") == 4.2``).
        grok_base_pattern = re.compile(r"^grok-(\d+(?:\.\d+)?)$")
        grok_base_models: list[tuple[tuple[int, ...], str]] = []
        for m in model_ids:
            match = grok_base_pattern.match(m)
            if match:
                grok_base_models.append((_version_tuple(match.group(1)), m))
        if grok_base_models:
            grok_base_models.sort(key=lambda x: x[0], reverse=True)
            return grok_base_models[0][1]
        return model_ids[0]

    if provider == "openai":
        # Prefer base gpt-N.N (not mini/nano/pro/codex/chat variants).
        # Same tuple-of-ints rationale as the xai branch — guards
        # against future ``gpt-5.10`` mis-sorting under ``gpt-5.2``.
        base_pattern = re.compile(r"^gpt-(\d+(?:\.\d+)?)(?:-\d+)?$")
        base_models: list[tuple[tuple[int, ...], str]] = []
        for m in model_ids:
            match = base_pattern.match(m)
            if match:
                base_models.append((_version_tuple(match.group(1)), m))
        if base_models:
            base_models.sort(key=lambda x: x[0], reverse=True)
            return base_models[0][1]
        return model_ids[0]

    return model_ids[0]


def _version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse a dotted version like ``"4.20"`` into ``(4, 20)`` for
    correct numeric ordering.

    ``float`` parsing collapses ``"4.20"`` and ``"4.2"`` to the same
    value, mis-ordering minor-version-20 releases under minor-version-3.
    Tuple comparison treats each component as an integer so
    ``(4, 20) > (4, 3)`` as intended.
    """
    return tuple(int(p) for p in version_str.split("."))


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _extract_context_window(model_obj: Any, provider: str) -> int | None:
    """Extract context window from a model object returned by ``/v1/models``.

    Handles Anthropic and xAI (static capability tables) and the keys the
    OpenAI-compatible servers and gateways put on a model card: vLLM, NIM
    and SGLang (``max_model_len``); OpenRouter, Together and Fireworks
    (``context_length``, OpenRouter also under ``top_provider``); Groq
    (``context_window``); Mistral (``max_context_length``); llama.cpp
    (``meta.n_ctx_train``); LiteLLM gateways configured with per-model
    ``max_input_tokens`` (the model's context window). Ollama, LM Studio
    and DeepSeek put nothing on the OpenAI path, and neither do the
    cloud-hosted paths — Azure OpenAI deployments, Bedrock's and Vertex AI's
    OpenAI-compatible endpoints, OCI Generative AI, Databricks serving — so
    those definitions need an explicit window. Returns ``None`` when not
    available.
    """
    if provider == "anthropic":
        from turnstone.core.providers._anthropic import AnthropicProvider

        return AnthropicProvider().get_capabilities(model_obj.id).context_window
    if provider == "xai":
        from turnstone.core.providers._xai import lookup_grok_capabilities

        return lookup_grok_capabilities(model_obj.id).context_window
    model_data = model_obj.model_dump()
    for key in (
        "max_model_len",
        "context_length",
        "context_window",
        "max_context_length",
        "max_input_tokens",
    ):
        found = _positive_int(model_data.get(key))
        if found is not None:
            return found
    meta = model_data.get("meta")
    if isinstance(meta, dict):
        found = _positive_int(meta.get("n_ctx_train"))
        if found is not None:
            return found
    top_provider = model_data.get("top_provider")
    if isinstance(top_provider, dict):
        found = _positive_int(top_provider.get("context_length"))
        if found is not None:
            return found
    return None


def _probe_litellm_context_windows(
    base_url: str, api_key: str, *, timeout: float
) -> dict[str, int]:
    """Read per-alias context windows from LiteLLM's authenticated model metadata."""
    import json
    import urllib.error
    import urllib.request

    url = f"{base_url.rstrip('/')}/model/info"
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except (OSError, ValueError, RecursionError, urllib.error.URLError):
        return {}

    windows: dict[str, int] = {}
    for item in payload.get("data", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("model_name") or "").strip()
        params = item.get("litellm_params")
        info = item.get("model_info")
        candidates = (
            params.get("max_input_tokens") if isinstance(params, dict) else None,
            info.get("max_input_tokens") if isinstance(info, dict) else None,
        )
        for candidate in candidates:
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
                windows[name] = candidate
                break
    return windows


def detect_model(
    client: Any,
    log_fn: Any = print,
    provider: str = "openai",
    *,
    fatal: bool = True,
) -> tuple[str | None, int | None]:
    """Auto-detect the model and context window from the API's models endpoint.

    Returns ``(model_id, context_window)`` where *context_window* is
    ``None`` when the backend does not expose it.

    For multi-model APIs (Anthropic, OpenAI), selects a sensible default:
    latest Opus for Anthropic, latest base GPT model for OpenAI.
    For local single-model servers (vLLM, llama.cpp), uses the first model.

    Calls ``log_fn`` for informational messages (defaults to ``print``).

    When *fatal* is ``True`` (default), raises ``SystemExit`` on failure.
    When ``False``, returns ``(None, None)`` so the caller can carry on
    without a bootstrap model.
    """
    try:
        # Use a short timeout for startup detection — the default OpenAI client
        # timeout is 600s read which blocks the main thread for minutes when the
        # backend is unreachable (TCP SYN dropped → kernel retransmit timeout).
        # Disable retries (default 2) to avoid compounding the delay.
        fast_client = client.with_options(timeout=10.0, max_retries=0)
        models = fast_client.models.list()
        if not models.data:
            if fatal:
                log_fn("Error: No models found at server. Use --model to specify.")
                raise SystemExit(1)
            log_fn("Warning: No models found at server — starting in degraded mode.")
            return None, None

        all_ids = [x.id for x in models.data]
        selected_id = _select_best_model(all_ids, provider)
        m = next(x for x in models.data if x.id == selected_id)

        if len(models.data) > 1:
            log_fn(f"Available models: {', '.join(all_ids)}")
            log_fn(f"Using: {m.id} (override with --model)")

        ctx = _extract_context_window(m, provider)
        return m.id, ctx
    except SystemExit:
        raise
    except Exception as e:
        if fatal:
            log_fn(f"Error: Could not connect to server: {e}")
            log_fn("Is the model server running? Start it or use --base-url to point elsewhere.")
            raise SystemExit(1) from e
        log_fn(f"Warning: Could not connect to LLM backend: {e}")
        log_fn("Starting in degraded mode — requests will fail until backend is reachable.")
        return None, None


def probe_model_endpoint(
    provider: str,
    base_url: str,
    api_key: str,
    target_model: str = "",
    *,
    static_table: bool = True,
    timeout: float = 10.0,
    workspace_id: str = "",
) -> dict[str, Any]:
    """Stateless probe of a model endpoint.

    Creates a temporary SDK client, calls ``/v1/models``, and returns
    reachability status, available model IDs, detected context window,
    and server type.  Used by the admin *Detect* button and by the
    registry's ``context_window = 0`` resolution — never persists state
    or stores the API key.

    *static_table* lets an OpenAI-compatible endpoint that reports no
    window fall back to the commercial OpenAI table by model id; the
    Detect button shows that number to a human, the registry loader
    passes ``False`` so it is never applied to a local server unseen.
    """
    from turnstone.core.providers import create_client

    result: dict[str, Any] = {
        "reachable": False,
        "model_found": None,
        "available_models": [],
        "context_windows": {},
        "context_window": None,
        "server_type": None,
        "error": None,
    }
    client = None
    try:
        client = create_client(
            provider, base_url=base_url, api_key=api_key, workspace_id=workspace_id
        )
        fast = client.with_options(timeout=timeout, max_retries=0)
        models = fast.models.list()
        if not models.data:
            result["reachable"] = True
            result["error"] = "No models found at endpoint"
            return result

        all_ids = [m.id for m in models.data]
        result["reachable"] = True
        result["available_models"] = all_ids
        if provider in ("openai", "openai-compatible"):
            result["context_windows"] = _probe_litellm_context_windows(
                base_url, api_key, timeout=timeout
            )
            # LiteLLM's authenticated /model/info is the metadata source when
            # the endpoint answers it; an inference-only gateway 404s it, but
            # its /v1/models cards still carry max_input_tokens per model.
            for model_obj in models.data:
                model_id = str(getattr(model_obj, "id", "") or "").strip()
                if model_id and model_id not in result["context_windows"]:
                    card_window = _extract_context_window(model_obj, "openai")
                    if card_window is not None:
                        result["context_windows"][model_id] = card_window

        # Determine which model to inspect for context_window
        if target_model:
            result["model_found"] = target_model in all_ids
            inspect_id = target_model if result["model_found"] else all_ids[0]
        else:
            inspect_id = all_ids[0]

        inspect_obj = next((m for m in models.data if m.id == inspect_id), None)

        # --- context window detection ---
        if provider == "anthropic":
            from turnstone.core.providers import lookup_model_capabilities

            known = lookup_model_capabilities("anthropic", inspect_id)
            if known is not None:
                result["context_window"] = known["context_window"]
            result["server_type"] = "anthropic"
        elif provider == "xai":
            from turnstone.core.providers import lookup_model_capabilities

            known = lookup_model_capabilities("xai", inspect_id)
            if known is not None:
                result["context_window"] = known["context_window"]
            result["server_type"] = "xai"
        elif provider == "anthropic-compatible":
            # No static table for local models; vLLM exposes max_model_len
            # as an extra field the Anthropic SDK preserves (extra="allow").
            if inspect_obj is not None:
                max_len = inspect_obj.model_dump().get("max_model_len")
                if isinstance(max_len, int) and max_len > 0:
                    result["context_window"] = max_len
            result["server_type"] = "anthropic-compatible"
        else:
            # OpenAI-compatible path
            _detect_openai_compat(
                result, inspect_obj, inspect_id, base_url, static_table=static_table
            )
    except Exception as exc:
        # SDKs can replace the TLS verdict with "Connection error." Only surface
        # the certificate verifier's diagnostic, never the raw transport chain.
        tls = find_tls_error(exc)
        if isinstance(tls, ssl.SSLCertVerificationError):
            reason = getattr(tls, "verify_message", "")
            detail = f" ({reason})" if reason else ""
            err_msg = (
                f"TLS certificate verification failed{detail}. "
                "Check the endpoint hostname and the CA certificates trusted by Turnstone."
            )
        else:
            err_msg = str(exc)
        if len(err_msg) > 500:
            err_msg = err_msg[:500] + "..."
        result["error"] = err_msg
    finally:
        if client is not None and hasattr(client, "close"):
            client.close()
    return result


def _detect_openai_compat(
    result: dict[str, Any],
    model_obj: Any,
    model_id: str,
    base_url: str,
    *,
    static_table: bool = True,
) -> None:
    """Fill context_window and server_type for an OpenAI-compatible endpoint."""

    meta: dict[str, Any] | None = None
    owned_by: str = ""
    dumped: dict[str, Any] = {}
    if model_obj is not None:
        dumped = model_obj.model_dump()
        raw_meta = dumped.get("meta")
        if isinstance(raw_meta, dict):
            meta = raw_meta
        owned_by = str(dumped.get("owned_by", ""))

    # Context window: prefer backend metadata, fall back to static table.
    if model_obj is not None:
        ctx = _extract_context_window(model_obj, "openai")
        if ctx is not None:
            result["context_window"] = ctx
    if result["context_window"] is None and static_table:
        from turnstone.core.providers import lookup_model_capabilities

        known = lookup_model_capabilities("openai", model_id)
        if known is not None:
            result["context_window"] = known["context_window"]

    # Server type heuristics
    from urllib.parse import urlparse

    _normalized = (base_url if "://" in base_url else f"https://{base_url}") if base_url else ""
    _hostname = urlparse(_normalized).hostname or "" if _normalized else ""
    if base_url and (_hostname == "api.openai.com" or _hostname.endswith(".openai.com")):
        result["server_type"] = "openai"
    elif base_url and (_hostname == "api.x.ai" or _hostname.endswith(".x.ai")):
        result["server_type"] = "xai"
    elif meta is not None and "n_ctx_train" in meta:
        result["server_type"] = "llama.cpp"
    elif "sglang" in owned_by.lower():
        result["server_type"] = "sglang"
    elif "/" in (model_id or ""):
        result["server_type"] = "vllm"
    else:
        result["server_type"] = "openai-compatible"

    # Suggest capabilities and server compat based on detected server_type
    from turnstone.core.server_compat import suggest_profile

    suggested = suggest_profile(result.get("server_type", ""), model_id)
    if suggested.get("capabilities"):
        result["suggested_capabilities"] = suggested["capabilities"]
    if suggested.get("server_compat"):
        result["suggested_server_compat"] = suggested["server_compat"]
