"""#965 per-lane pins for the optimizer: content arrives IR-clean from the
drain seam, and the emptiness fallbacks are load-bearing.

The optimizer's five private regex strips are gone; these rows pin (a) that
tagged model output still yields clean prompts/systems (the seam does the
work now), and (b) the two ``or``-fallback flips: an all-reasoning pass
keeps the CURRENT observer system / prompt verbatim instead of wiping the
observer system or evaluating an empty-prompt evolution node.
"""

from __future__ import annotations

import pytest

from tests._session_helpers import seam_provider
from turnstone.core.providers._protocol import ModelCapabilities
from turnstone.optimizer import (
    _diversify_prompts,
    _observe_and_update_optimizer,
    _propose_prompt_modification,
    _propose_tool_overrides,
    _run_analyst,
    _unwrap_prompt,
)
from turnstone.prompts import ClientType, SessionContext, compose_system_message

_OBSERVER_SYSTEM = "You observe optimization runs and refine the optimizer system."


def test_observer_tagged_output_yields_clean_system() -> None:
    out = _observe_and_update_optimizer(
        client=object(),
        model="m",
        optimizer_system=_OBSERVER_SYSTEM,
        iterations=[],
        provider=seam_provider("<think>weighing the history</think>Refined observer text."),
        max_tokens=32_768,
    )
    assert out == "Refined observer text."


def test_observer_think_only_keeps_current_system_verbatim() -> None:
    # Before the seam, the private regex emptied the text AFTER the
    # ``or``-fallback check and the observer system was WIPED.
    out = _observe_and_update_optimizer(
        client=object(),
        model="m",
        optimizer_system=_OBSERVER_SYSTEM,
        iterations=[],
        provider=seam_provider("<think>no conclusion reached</think>"),
        max_tokens=32_768,
    )
    assert out == _OBSERVER_SYSTEM


def test_proposal_tagged_output_yields_clean_prompt() -> None:
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt="Old prompt.",
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider("<think>rework section two</think>New prompt text."),
        max_tokens=32_768,
    )
    assert out == "New prompt text."


def test_proposal_think_only_keeps_current_prompt() -> None:
    # An all-reasoning pass reads as "no changes" downstream — never an
    # empty-prompt evolution-tree node.
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt="Old prompt.",
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider("<think>hmm</think>"),
        max_tokens=32_768,
    )
    assert out == "Old prompt."


def test_observer_whitespace_only_content_keeps_current_system() -> None:
    # Falsiness is checked AFTER normalization: whitespace-only content
    # (tag-free, so seam-byte-identical and truthy) must not strip to ""
    # past the fallback and wipe the observer system.
    out = _observe_and_update_optimizer(
        client=object(),
        model="m",
        optimizer_system=_OBSERVER_SYSTEM,
        iterations=[],
        provider=seam_provider("\n\n  \n"),
        max_tokens=32_768,
    )
    assert out == _OBSERVER_SYSTEM


def test_proposal_whitespace_only_content_keeps_current_prompt() -> None:
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt="Old prompt.",
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider("\n\n"),
        max_tokens=32_768,
    )
    assert out == "Old prompt."


def test_proposal_fallback_prompt_is_never_fence_stripped() -> None:
    # The fence-strip normalizes MODEL output only; a no-answer pass keeps
    # a fence-bearing current prompt VERBATIM, never reduced to its fence
    # innards.
    fenced_prompt = "Do the task.\n```python\nexample()\n```\nBe precise."
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt=fenced_prompt,
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider("<think>no conclusion</think>"),
        max_tokens=32_768,
    )
    assert out == fenced_prompt


def test_proposal_model_output_fence_is_unwrapped() -> None:
    # The fence rule applies to MODEL output (only): a fenced proposal
    # yields its innards, and prose outside the fences is discarded.
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt="Old prompt.",
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider("Here you go:\n```\nNew prompt text.\n```\nHope that helps!"),
        max_tokens=32_768,
    )
    assert out == "New prompt text."


def _built_in_prompt() -> str:
    return compose_system_message(
        client_type=ClientType.CLI,
        context=SessionContext(timezone="UTC", username="u"),
        available_tools=frozenset({"bash", "read_file", "edit_file"}),
    ).strip()


EXAMPLE = "Do the task.\n```python\nexample()\n```\nBe precise.\n```\nlast()\n```"


@pytest.mark.parametrize("original", [_built_in_prompt(), EXAMPLE], ids=["built-in", "example"])
@pytest.mark.parametrize(
    "reply",
    [
        "{}",
        "```\n{}\n```",
        "```markdown\n{}\n```",
        "```\n{}```",
        "```\n{}",
        "Here is the modified prompt:\n\n```\n{}\n```",
        "Here you go:\n```\n{}\n```\nI added one pattern:\n```\nbash(command='ls')\n```\nDone.",
    ],
    ids=["bare", "fenced", "tagged", "inline-close", "cut", "intro", "outro-with-code"],
)
def test_a_prompt_keeps_its_own_code_blocks(original: str, reply: str) -> None:
    """The rule for JSON cut the built-in prompt at its first fence, from 5,000 characters to 486."""
    assert "```" in original
    edited = original.replace("You ", "You always ", 1).replace("Be precise", "Be very precise")
    out = _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt=original,
        test_cases=[],
        iteration_result={"cases": {}},
        history=[],
        provider=seam_provider(reply.replace("{}", edited)),
        max_tokens=32_768,
    )
    assert out == edited


def test_a_first_code_block_does_not_replace_the_prompt() -> None:
    original = "Find a file with search. Read it with read_file. Then edit it with edit_file."
    edited = original + "\n```\nsearch(query='x')\n```\nThen run the tests."
    assert _unwrap_prompt(edited, original) == edited


@pytest.mark.parametrize("reply", ["```\n```", "```\n\n```", "Here:\n```\n```"])
def test_an_empty_fence_is_no_prompt(reply: str) -> None:
    assert _unwrap_prompt(reply, EXAMPLE) == ""


@pytest.mark.parametrize(
    ("run", "ceiling", "expected"),
    [
        (32_768, 64_000, 32_768),
        (4_096, 64_000, 4_096),
        (200_000, 64_000, 64_000),
        (32_768, 8_000, 8_000),
    ],
)
def test_every_helper_call_takes_the_runs_reply_limit(
    run: int, ceiling: int, expected: int
) -> None:
    """The limit counts a helper's reasoning as well as its answer, so no call has a small figure
    of its own (8,192, and 16,384 for a proposal).  A helper has no alias and no stored settings:
    the run's ``--max-tokens`` stands in for them, and the helper model's maximum output bounds
    it."""

    def helper(reply: str):
        provider = seam_provider(reply)
        provider.get_capabilities = lambda model: ModelCapabilities(max_output_tokens=ceiling)
        return provider

    case = {"id": "c1", "user_prompt": "hi", "expected": "x"}
    result = {"cases": {}}
    observer, proposal, analyst, tools, diversifier = (
        helper(reply)
        for reply in ("Refined.", "New prompt.", "Analysis.", "{}", '["hello", "hey"]')
    )
    _observe_and_update_optimizer(
        client=object(),
        model="m",
        optimizer_system=_OBSERVER_SYSTEM,
        iterations=[],
        provider=observer,
        max_tokens=run,
    )
    _propose_prompt_modification(
        client=object(),
        model="m",
        current_prompt="Old prompt.",
        test_cases=[],
        iteration_result=result,
        history=[],
        provider=proposal,
        max_tokens=run,
    )
    _run_analyst(object(), "m", [case], result, analyst, max_tokens=run)
    _propose_tool_overrides(
        object(), "m", [], {}, [case], result, "analysis", tools, max_tokens=run
    )
    _diversify_prompts(object(), "m", [case], 2, diversifier, max_tokens=run)
    for provider in (observer, proposal, analyst, tools, diversifier):
        assert provider.create_streaming.call_args.kwargs["max_tokens"] == expected
