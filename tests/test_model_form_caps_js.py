"""admin.js: how the model form loads, shows and saves a definition's capabilities.

The capability lookup and the effort-ladder preview (#1366):

An id with no table row shows the provider's default row on the capability tiles,
without the provenance banner or a context-window autofill.  The Thinking mode and
Effort param fields move between a stored definition and the form only on the two
compat lanes: one helper lifts them out at edit-load, and one lays them and the
explicit tiles over the raw JSON for the save and the ladder preview alike.

The response controls: Output verbosity and Reasoning mode show for a model that has
them, Speed and Cache lifetime for every chat model that OpenAI's own API serves.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tests._js_harness_helpers import FAKE_DOM, extract_braced, node_skip, run_node_source
from turnstone.core.audio import is_speech_only_model
from turnstone.core.model_registry import _resolve_openai_provider
from turnstone.core.providers._openai_common import (
    OPENAI_CAPABILITIES,
    PROMPT_CACHE_TTLS,
    REASONING_MODES,
    SERVICE_TIERS,
    VERBOSITY_LEVELS,
)

pytestmark = node_skip

_STATIC = Path(__file__).resolve().parents[1] / "turnstone" / "console" / "static"
_ADMIN = _STATIC / "admin.js"

_ELEMENTS = """
const els = {};
function el(id, props) {
  const heard = [];
  els[id] = Object.assign({
    value: "",
    addEventListener: (type, fn) => heard.push([type, fn]),
    fire: (type, event) => heard.forEach(([t, fn]) => t === type && fn(event)),
  }, props);
}
globalThis.document = { getElementById: (id) => els[id] || null };
"""


def _functions(*signatures: str) -> str:
    source = _ADMIN.read_text()
    return "\n".join(extract_braced(source, signature) for signature in signatures)


def _between(start: str, end: str) -> str:
    """The part of admin.js from *start* up to *end*."""
    source = _ADMIN.read_text()
    return source[source.index(start) : source.index(end)]


def _run(harness: str) -> Any:
    result = run_node_source(harness)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _baseline(payload: dict[str, Any]) -> dict[str, Any]:
    harness = (
        _ELEMENTS
        + """
el("model-shelf", { open: true });
el("model-provider", { value: "anthropic" });
el("model-name", { value: "claude-unknown-9" });
el("model-autofill", { hidden: true });
el("model-autofill-name", { textContent: "" });
el("model-ctx-window", { value: "0" });
const _MODEL_CAP_KEYS = ["supports_vision", "supports_temperature", "supports_effort"];
let _modelCapsSeq = 0;
let _modelCapsBaseline = {};
let rendered = 0;
function _modelRenderTiles() {
  rendered += 1;
}
const payload = __PAYLOAD__;
function authFetch() {
  return Promise.resolve({ json: () => payload });
}
__FUNCTIONS__
_modelCapsRefreshBaseline();
setTimeout(() => {
  console.log(JSON.stringify({
    baseline: _modelCapsBaseline,
    bannerHidden: els["model-autofill"].hidden,
    ctx: els["model-ctx-window"].value,
    name: els["model-autofill-name"].textContent,
    rendered,
  }));
}, 0);
"""
    )
    harness = harness.replace("__PAYLOAD__", json.dumps(payload))
    harness = harness.replace("__FUNCTIONS__", _functions("function _modelCapsRefreshBaseline() {"))
    return _run(harness)


def _preview(provider: str, explicit: dict[str, bool], surface: str = "") -> dict[str, Any]:
    """The body the effort-ladder preview posts."""
    harness = (
        _ELEMENTS
        + """
el("model-shelf", { open: true });
el("model-reasoning-effort", {});
el("model-provider", { value: __PROVIDER__ });
el("model-name", { value: "m" });
el("model-capabilities", { value: "" });
el("model-thinking-mode", { value: "manual" });
el("model-thinking-param", { value: "enable_thinking" });
el("model-effort-param", { value: "reasoning_effort" });
el("model-api-surface", { value: __SURFACE__ });
let _effortLadderSeq = 0;
const _modelCapsExplicit = __EXPLICIT__;
function _modelGetTile(key) {
  return _modelCapsExplicit[key];
}
function _annotateEffortSelect() {}
let sent = null;
function authFetch(url, init) {
  sent = JSON.parse(init.body);
  return Promise.resolve({ ok: false });
}
__FUNCTIONS__
_refreshModelEffortLadder();
console.log(JSON.stringify(sent));
"""
    )
    harness = harness.replace("__PROVIDER__", json.dumps(provider))
    harness = harness.replace("__EXPLICIT__", json.dumps(explicit))
    harness = harness.replace("__SURFACE__", json.dumps(surface))
    harness = harness.replace(
        "__FUNCTIONS__",
        _functions(
            "function _isPlainObject(v) {",
            "function _isCompatLane(provider) {",
            "function _overlayModelFormCaps(caps, provider) {",
            "function _refreshModelEffortLadder() {",
        ),
    )
    return _run(harness)


def _edit_and_save(
    provider: str, stored: dict[str, Any], typed: dict[str, str] | None = None
) -> dict[str, Any]:
    """Edit-load *stored* into the form, type *typed* into its fields, then
    save: the fields, the raw JSON left after the lift, and what is saved."""
    harness = (
        _ELEMENTS
        + """
el("model-thinking-mode", {});
el("model-thinking-param", {});
el("model-effort-param", {});
const _modelCapsExplicit = {};
function _modelGetTile(key) {
  return _modelCapsExplicit[key];
}
__FUNCTIONS__
const provider = __PROVIDER__;
const caps = __STORED__;
_liftModelTemplateFields(caps, provider);
const raw = JSON.parse(JSON.stringify(caps));
const fields = {
  thinking_mode: els["model-thinking-mode"].value,
  thinking_param: els["model-thinking-param"].value,
  effort_param: els["model-effort-param"].value,
};
const typed = __TYPED__;
Object.keys(typed).forEach((id) => {
  els[id].value = typed[id];
});
const saved = JSON.parse(JSON.stringify(raw));
_overlayModelFormCaps(saved, provider);
console.log(JSON.stringify({ fields, raw, saved }));
"""
    )
    harness = harness.replace("__PROVIDER__", json.dumps(provider))
    harness = harness.replace("__STORED__", json.dumps(stored))
    harness = harness.replace("__TYPED__", json.dumps(typed or {}))
    harness = harness.replace(
        "__FUNCTIONS__",
        _functions(
            "function _isCompatLane(provider) {",
            "function _liftModelTemplateFields(capsObj, provider) {",
            "function _overlayModelFormCaps(caps, provider) {",
        ),
    )
    return _run(harness)


_TEMPLATE_FIELDS = {
    "thinking_mode": "manual",
    "thinking_param": "thinking",
    "effort_param": "reasoning_effort",
}


def test_an_unlisted_id_shows_the_default_row_without_banner_or_autofill() -> None:
    outcome = _baseline(
        {
            "known": False,
            "capabilities": {},
            "defaults": {
                "supports_vision": True,
                "supports_temperature": False,
                "supports_effort": True,
                "context_window": 200000,
            },
        }
    )
    assert outcome == {
        "baseline": {
            "supports_vision": True,
            "supports_temperature": False,
            "supports_effort": True,
        },
        "bannerHidden": True,
        "ctx": "0",
        "name": "",
        "rendered": 1,
    }


def test_a_listed_row_keeps_the_banner_and_the_window_autofill() -> None:
    outcome = _baseline(
        {
            "known": True,
            "capabilities": {"supports_vision": True, "context_window": 1000000},
            "defaults": {},
        }
    )
    assert outcome == {
        "baseline": {"supports_vision": True},
        "bannerHidden": False,
        "ctx": 1000000,
        "name": "claude-unknown-9",
        "rendered": 1,
    }


def test_the_preview_sends_the_template_fields_only_on_compat_lanes() -> None:
    assert _preview("anthropic", {})["capabilities"] == {}
    assert _preview("anthropic-compatible", {})["capabilities"] == {
        "thinking_mode": "manual",
        "thinking_param": "enable_thinking",
        "effort_param": "reasoning_effort",
    }


def test_the_preview_carries_an_unchecked_effort_tile() -> None:
    assert _preview("anthropic", {"supports_effort": False})["capabilities"] == {
        "supports_effort": False
    }


def test_the_preview_sends_the_api_surface_only_on_openai_compatible() -> None:
    """The save writes the API surface only for openai-compatible, so a value a
    provider switch leaves in the hidden field must not steer the preview."""
    assert _preview("google", {}, "responses")["api_surface"] == ""
    assert _preview("openai-compatible", {}, "responses")["api_surface"] == "responses"


@pytest.mark.parametrize(
    "provider", ["anthropic", "openai", "openai-compatible", "anthropic-compatible"]
)
@pytest.mark.parametrize(
    "stored",
    [
        _TEMPLATE_FIELDS,
        {"thinking_mode": "budget"},  # a mode the dropdown cannot show
        {"thinking_param": "thinking"},  # a param with no mode
    ],
)
def test_an_unrelated_edit_save_keeps_the_stored_template_fields(
    provider: str, stored: dict[str, str]
) -> None:
    assert _edit_and_save(provider, stored)["saved"] == stored


def test_the_template_fields_move_into_the_form_only_on_compat_lanes() -> None:
    native = _edit_and_save("anthropic", _TEMPLATE_FIELDS)
    assert native["fields"] == {"thinking_mode": "", "thinking_param": "", "effort_param": ""}
    assert native["raw"] == _TEMPLATE_FIELDS
    compat = _edit_and_save("anthropic-compatible", _TEMPLATE_FIELDS)
    assert compat["fields"] == _TEMPLATE_FIELDS
    assert compat["raw"] == {}


def test_a_value_left_in_a_hidden_template_field_is_not_saved() -> None:
    typed = {"model-" + key.replace("_", "-"): value for key, value in _TEMPLATE_FIELDS.items()}
    assert _edit_and_save("anthropic", {}, typed)["saved"] == {}
    assert _edit_and_save("anthropic-compatible", {}, typed)["saved"] == _TEMPLATE_FIELDS


def test_the_form_paths_reach_the_template_fields_only_through_the_helpers() -> None:
    """The round trips above run the helpers; this ties them to the three paths.
    Before #1366 the preview read Effort param on every provider and sent no tiles,
    while the save path gated Effort param and sent the tiles."""
    source = _ADMIN.read_text()
    for signature, helper in (
        ("function showEditModelModal(definitionId) {", "_liftModelTemplateFields("),
        ("function submitCreateModel() {", "_overlayModelFormCaps("),
        ("function _refreshModelEffortLadder() {", "_overlayModelFormCaps("),
    ):
        body = extract_braced(source, signature)
        assert helper in body, signature
        for field in ("model-thinking-mode", "model-thinking-param", "model-effort-param"):
            assert f'"{field}"' not in body, (signature, field)


# --- response controls -------------------------------------------------------

_SELECTS = {
    "verbosity": "model-output-verbosity",
    "reasoning_mode": "model-reasoning-mode",
    "service_tier": "model-service-tier",
    "prompt_cache_ttl": "model-prompt-cache-ttl",
}
_ALL_FOUR = {
    "verbosity": "low",
    "reasoning_mode": "pro",
    "service_tier": "fast",
    "prompt_cache_ttl": "12h",
}


def _speech_rule() -> str:
    """What the page knows about speech models."""
    return _between("const AUDIO_MODEL_HINTS = {", "// Roles sub-tab reads/writes via")


def _edit(
    stored: dict[str, Any] | None,
    *steps: tuple[str, Any],
    provider: str = "openai",
    surface: str = "",
    base_url: str = "",
    model: str = "gpt-6.2-sol",
    explicit: dict[str, bool] | None = None,
    tiles: bool = True,
) -> dict[str, Any]:
    """Open *stored* in the form, or an empty form for ``None``, take *steps*, then save.

    A step fires the page's own listeners.  It is the JSON key of a control with the value chosen
    in it, a capability with the new state of its tile, or an element id with the text typed into
    it.  *explicit* holds the tiles that the stored JSON sets, and *tiles* says whether the model
    has verbosity and the reasoning modes.  Returns what each control shows (``None`` while it is
    hidden), the JSON left for the textarea, and what is saved.
    """
    harness = (
        _ELEMENTS
        + """
globalThis.setTimeout = () => 0;
const selects = __SELECTS__;
Object.values(selects).forEach((id) => {
  el(id, {});
  el(id + "-field", { hidden: true });
});
el("model-response-controls", { hidden: true });
el("model-provider", { value: "openai" });
el("model-name", {});
el("model-base-url", {});
el("model-api-surface", {});
el("model-capabilities", {});
el("model-capgrid", {});
const _modelCapsExplicit = {};
let _modelCapsBaseline = {};
let _modelCapsSeq = 0;
let _capsTimer = null;
function _modelGetTile() {
  return __TILES__;
}
function _modelRenderTiles() {
  _updateModelResponseControls();
}
function _modelCapsRefreshBaseline() {}
function _scheduleEffortLadder() {}
function _refreshModelSuggestions() {}
function _clearDetectResult() {}
function _applyProviderDefaults() {}
__FORM__
_resetModelResponseControls();
const stored = __STORED__;
const caps = stored || {};
if (stored) {
  els["model-provider"].value = __PROVIDER__;
  els["model-name"].value = __MODEL__;
  els["model-base-url"].value = __BASE_URL__;
  els["model-api-surface"].value = __SURFACE__;
  Object.assign(_modelCapsExplicit, __EXPLICIT__);
  _modelResponseInitialIdentity = _modelIdentity();
  _modelResponseCurrentIdentity = _modelResponseInitialIdentity;
  _captureModelResponseControls(caps);
}
_modelRenderTiles();
els["model-capabilities"].value = JSON.stringify(caps);
for (const [target, value] of __STEPS__) {
  if (typeof value === "boolean") {
    const tile = { checked: value, getAttribute: () => target };
    els["model-capgrid"].fire("change", { target: tile });
    continue;
  }
  const id = selects[target] || target;
  els[id].value = value;
  const picked = id !== target || id === "model-provider" || id === "model-api-surface";
  els[id].fire(picked ? "change" : "input");
}
const shown = {};
Object.entries(selects).forEach(([key, id]) => {
  shown[key] = els[id + "-field"].hidden ? null : els[id].value;
});
const saved = JSON.parse(els["model-capabilities"].value);
_mergeModelResponseControls(saved);
console.log(JSON.stringify({
  shown,
  group: !els["model-response-controls"].hidden,
  raw: caps,
  saved,
}));
"""
    )
    form = "\n".join(
        (
            _between("const _MODEL_RESPONSE_CONTROLS = [", "// Roles surfaced in the Models"),
            _functions("function _onModelFieldChange() {"),
            _speech_rule(),
            _between(
                "/* Register listeners once at page load */", "function _flagModelSyncPending("
            ),
        )
    )
    for marker, value in {
        "__SELECTS__": json.dumps(_SELECTS),
        "__TILES__": json.dumps(tiles),
        "__PROVIDER__": json.dumps(provider),
        "__MODEL__": json.dumps(model),
        "__BASE_URL__": json.dumps(base_url),
        "__SURFACE__": json.dumps(surface),
        "__EXPLICIT__": json.dumps(explicit or {}),
        "__STORED__": json.dumps(stored),
        "__STEPS__": json.dumps(steps),
        "__FORM__": form,
    }.items():
        harness = harness.replace(marker, value)
    return _run(harness)


def test_speed_and_cache_lifetime_show_for_every_openai_model() -> None:
    """Also for one that the capability table doesn't know, and in the form for a new one."""
    for stored, model in (({}, "gpt-6.2-sol"), ({}, "chat-latest"), (None, "")):
        outcome = _edit(stored, model=model, tiles=False)
        assert outcome["group"] is True
        assert outcome["shown"] == {
            "verbosity": None,
            "reasoning_mode": None,
            "service_tier": "",
            "prompt_cache_ttl": "",
        }


@pytest.mark.parametrize(
    ("provider", "surface", "on_responses"),
    [
        ("openai-compatible", "responses", True),
        ("openai-compatible", "", False),
        ("anthropic", "", False),
        ("google", "", False),
    ],
)
def test_speed_and_cache_lifetime_are_openais_own(
    provider: str, surface: str, on_responses: bool
) -> None:
    """Under another provider they don't show, and a stored value stays in the JSON."""
    outcome = _edit(_ALL_FOUR, provider=provider, surface=surface)
    assert outcome["shown"] == {
        "verbosity": "low" if on_responses else None,
        "reasoning_mode": "pro" if on_responses else None,
        "service_tier": None,
        "prompt_cache_ttl": None,
    }
    assert outcome["raw"] == (
        {"service_tier": "fast", "prompt_cache_ttl": "12h"} if on_responses else _ALL_FOUR
    )
    assert outcome["saved"] == _ALL_FOUR


@pytest.mark.parametrize(
    "address",
    [
        "",
        "https://api.openai.com/v1",
        "https://eu.api.openai.com/v1",
        "https://API.OPENAI.COM/v1",
        "https://gateway.example.com/v1",
        "http://vllm.example.com:8000/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    ],
)
def test_they_show_where_the_registry_finds_openais_own_api(address: str) -> None:
    """A definition with another address runs as a compatible endpoint, which gets neither."""
    stored = {"service_tier": "fast", "prompt_cache_ttl": "12h"}
    own = _resolve_openai_provider("openai", address) == "openai"
    hidden = dict.fromkeys(stored)
    opened = _edit(stored, base_url=address)
    assert {key: opened["shown"][key] for key in stored} == (stored if own else hidden)
    assert opened["raw"] == ({} if own else stored)
    assert opened["saved"] == stored
    # The fields follow the address while it is typed.
    typed = _edit(stored, ("model-base-url", address))
    assert {key: typed["shown"][key] for key in stored} == (stored if own else hidden)
    back = _edit(stored, ("model-base-url", address), ("model-base-url", " "))
    assert {key: back["shown"][key] for key in stored} == back["saved"] == stored


@pytest.mark.parametrize("model", sorted(OPENAI_CAPABILITIES))
def test_a_speech_model_has_no_speed_and_no_cache_lifetime(model: str) -> None:
    """Its requests go to other endpoints, and "Speed" would read like the speaking rate there."""
    row = OPENAI_CAPABILITIES[model]
    speech = row.supports_transcription or row.supports_speech_synthesis
    assert is_speech_only_model({}, model) is speech
    stored = {"service_tier": "fast"}
    opened = _edit(stored, model=model)
    assert opened["shown"]["service_tier"] == (None if speech else "fast")
    assert opened["raw"] == (stored if speech else {})
    assert opened["saved"] == stored
    typed = _edit(None, ("model-name", model))
    assert typed["shown"]["prompt_cache_ttl"] == (None if speech else "")


@pytest.mark.parametrize(
    ("model", "flags"),
    [
        ("my-voice", {"supports_speech_synthesis": True}),
        ("my-ears", {"supports_transcription": True}),
        ("tts-1", {"supports_speech_synthesis": False}),
        # A chat model that takes audio, and transcribes as well.
        ("omni", {"supports_audio_input": True, "supports_transcription": True}),
    ],
)
def test_a_tile_decides_what_is_a_speech_model(model: str, flags: dict[str, bool]) -> None:
    speech = is_speech_only_model(flags, model)
    stored = {"service_tier": "fast"}
    opened = _edit(stored, model=model, explicit=flags)
    assert opened["shown"]["service_tier"] == (None if speech else "fast")
    assert opened["saved"] == stored
    ticked = _edit(None, ("service_tier", "fast"), ("model-name", model), *flags.items())
    assert ticked["shown"]["service_tier"] == (None if speech else "fast")
    assert ticked["saved"] == ({} if speech else stored)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        *(("verbosity", value) for value in sorted(VERBOSITY_LEVELS)),
        *(("reasoning_mode", value) for value in sorted(REASONING_MODES)),
        *(("service_tier", value) for value in sorted(SERVICE_TIERS)),
        *(("prompt_cache_ttl", value) for value in sorted(PROMPT_CACHE_TTLS)),
    ],
)
def test_a_stored_response_control_shows_and_survives_an_unrelated_save(
    key: str, value: str
) -> None:
    stored = {key: value, "max_output_tokens": 32000}
    # The table row may not have arrived yet, or not list the capability.
    for tiles in (True, False):
        outcome = _edit(stored, tiles=tiles)
        assert outcome["shown"][key] == value
        assert outcome["raw"] == {"max_output_tokens": 32000}
        assert outcome["saved"] == stored


def test_a_value_the_form_has_no_choice_for_stays_in_the_json() -> None:
    stored = {"service_tier": "fastt", "prompt_cache_ttl": ["12h"]}
    outcome = _edit(stored)
    assert outcome["shown"]["service_tier"] == outcome["shown"]["prompt_cache_ttl"] == ""
    assert outcome["raw"] == outcome["saved"] == stored
    chosen = _edit(stored, ("service_tier", "ultrafast"), ("prompt_cache_ttl", ""))
    assert chosen["saved"] == {"service_tier": "ultrafast"}


@pytest.mark.parametrize("key", sorted(_ALL_FOUR))
def test_the_empty_choice_removes_the_stored_value(key: str) -> None:
    saved = _edit(_ALL_FOUR, (key, ""))["saved"]
    assert saved == {k: v for k, v in _ALL_FOUR.items() if k != key}


def test_what_is_typed_into_the_json_wins_over_an_earlier_choice() -> None:
    typed = {"service_tier": "ultrafast", "prompt_cache_ttl": "30m"}
    in_json = ("model-capabilities", json.dumps(typed))
    assert _edit(_ALL_FOUR, in_json)["saved"] == {**_ALL_FOUR, **typed}
    other_id = ("model-name", "gpt-6.3-astra")
    assert _edit({}, other_id, ("service_tier", "fast"), in_json)["saved"] == typed


@pytest.mark.parametrize(
    "before",
    [
        # An existing definition under another model ID, and a new one.
        ({"service_tier": "priority"}, ("model-name", "gpt-6.3-astra")),
        (None, ("model-capabilities", '{"service_tier": "priority"}')),
    ],
)
def test_a_choice_wins_over_an_earlier_key_in_the_json(before: tuple[Any, ...]) -> None:
    assert _edit(*before)["saved"] == {"service_tier": "priority"}
    chosen = (*before, ("service_tier", "fast"))
    assert _edit(*chosen)["saved"] == {"service_tier": "fast"}
    assert _edit(*chosen, ("model-name", "gpt-6.2-astra"))["saved"] == {"service_tier": "fast"}
    assert _edit(*chosen, ("service_tier", ""))["saved"] == {}


def test_a_choice_for_another_model_leaves_the_json_alone() -> None:
    """Verbosity belongs to the model: under a new ID, what was chosen for the old one is gone."""
    outcome = _edit({"verbosity": "loud"}, ("verbosity", "high"), ("model-name", "gpt-6.3-astra"))
    assert outcome["shown"]["verbosity"] == ""
    assert outcome["saved"] == {"verbosity": "loud"}


def test_another_model_id_keeps_speed_and_cache_lifetime() -> None:
    """The other two belong to the model: they empty, and come back with its ID."""
    renamed = _edit(_ALL_FOUR, ("model-name", "gpt-6.3-astra"))
    assert renamed["shown"] == {
        "verbosity": "",
        "reasoning_mode": "",
        "service_tier": "fast",
        "prompt_cache_ttl": "12h",
    }
    assert renamed["saved"] == {"service_tier": "fast", "prompt_cache_ttl": "12h"}
    back = _edit(_ALL_FOUR, ("model-name", "gpt-6.3-astra"), ("model-name", "gpt-6.2-sol"))
    assert back["shown"] == back["saved"] == _ALL_FOUR


def test_another_provider_takes_speed_and_cache_lifetime_off_the_definition() -> None:
    switched = _edit(_ALL_FOUR, ("model-provider", "anthropic"))
    assert set(switched["shown"].values()) == {None}
    assert switched["group"] is False
    assert switched["saved"] == {}
    back = _edit(_ALL_FOUR, ("model-provider", "anthropic"), ("model-provider", "openai"))
    assert back["shown"] == back["saved"] == _ALL_FOUR


def test_the_form_offers_what_the_request_accepts() -> None:
    """The provider drops any other value, and a select can't show one it has no option for."""
    html = (_STATIC / "index.html").read_text()
    table = _ADMIN.read_text().split("const _MODEL_RESPONSE_CONTROLS = [", 1)[1].split("\n];", 1)[0]
    listed = {
        key: set(re.findall(r'"(\w+)"', values))
        for key, values in re.findall(r'key: "(\w+)",.*?values: \[(.*?)\]', table, re.DOTALL)
    }
    offered = {
        key: set(
            re.findall(
                r'<option value="(\w+)">',
                html.split(f'<select id="{id_}">')[1].split("</select>")[0],
            )
        )
        for key, id_ in _SELECTS.items()
    }
    assert listed == offered
    assert listed == {
        "verbosity": VERBOSITY_LEVELS,
        "reasoning_mode": REASONING_MODES,
        "service_tier": SERVICE_TIERS,
        "prompt_cache_ttl": PROMPT_CACHE_TTLS,
    }


def test_the_models_list_names_a_speed_and_a_cache_lifetime_that_are_sent() -> None:
    def row(
        provider: str, tier: Any, ttl: Any, *, model: str = "gpt-6.2-sol", base_url: str = ""
    ) -> dict[str, Any]:
        return {
            "alias": "m",
            "model": model,
            "provider": provider,
            "base_url": base_url,
            "enabled": True,
            "capabilities": json.dumps({"service_tier": tier, "prompt_cache_ttl": ttl}),
        }

    harness = (
        FAKE_DOM
        + """
const list = new FakeElement("div");
document.getElementById = () => list;
document.createTextNode = () => new FakeElement("#text");
const _modelDefaultAlias = "";
const _kebabMenuEl = () => null;
const _isDynamicAuthMode = () => false;
__FUNCTIONS__
const hints = __ROWS__.map((row) => {
  list.replaceChildren();
  _renderModels([row]);
  const hint = list.querySelector(".model-overrides-hint");
  return hint ? hint.textContent : "";
});
console.log(JSON.stringify(hints));
"""
    )
    rows = [
        row("openai", "default", "12h"),
        row("openai", "ultrafast", "30m"),
        row("openai", "fast", ""),
        row("openai", "constructor", ["12h"]),
        row("openai", "fast", "", base_url="https://eu.api.openai.com/v1"),
        row("openai", "fast", "12h", base_url="https://gateway.example.com/v1"),
        row("openai", "fast", "12h", model="tts-1"),
        row("anthropic", "fast", "12h"),
    ]
    harness = harness.replace("__ROWS__", json.dumps(rows))
    functions = _functions(
        "function _isPlainObject(v) {",
        "function _onOpenAIResponses(baseUrl, model, caps) {",
        "function _renderModels(items) {",
    )
    harness = harness.replace("__FUNCTIONS__", functions + _speech_rule())
    assert _run(harness) == [
        "speed=standard, cache=12h",
        "speed=ultrafast, cache=30m",
        "speed=fast",
        "",
        "speed=fast",
        "",
        "",
        "",
    ]
