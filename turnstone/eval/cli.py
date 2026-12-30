#!/usr/bin/env python3
"""cli.py — measure-only ``turnstone-eval`` entry point.

Runs a test suite once against a model and prints a scored summary. This is the
old ``--no-optimize`` behaviour promoted to the whole job: it calls
:func:`turnstone.eval.core._run_iteration` exactly once and reports the result.
Prompt optimization lives in :mod:`turnstone.optimizer` (``turnstone-optimizer``).

Usage:
    turnstone-eval tests.json
    turnstone-eval tests.json --prompt prompt.txt --n-runs 5 --parallel 4
"""

import argparse
import json
import os
import textwrap
from datetime import datetime
from typing import Any

from openai import OpenAI

from turnstone.core.session import ChatSession, is_session_context
from turnstone.eval.core import (
    NullUI,
    _append_summary_tsv,
    _print_skill_adherence_table,
    _print_summary_table,
    _run_iteration,
    run_skill_adherence,
    validate_case,
)


def _run_skill_adherence_cli(
    args: argparse.Namespace,
    client: OpenAI,
    model: str,
    api_key: str,
) -> None:
    """Load a skill-scenario dataset and report per-case adherence lift."""
    with open(args.test_file) as f:
        suite: dict[str, Any] = json.load(f)

    cases: list[dict[str, Any]] = suite["cases"]
    for i, case in enumerate(cases):
        if "id" not in case:
            raise SystemExit(f"Test case {i} missing required 'id' field")
        if "user_prompt" not in case:
            raise SystemExit(f"Test case '{case.get('id', i)}' missing 'user_prompt'")
        skill = case.get("skill")
        if skill is not None and (
            not isinstance(skill, dict) or not skill.get("name") or not skill.get("content")
        ):
            raise SystemExit(
                f"Test case '{case['id']}' has a malformed 'skill' — it must be an "
                "object with non-empty 'name' and 'content'"
            )
    if not any(c.get("skill") for c in cases):
        raise SystemExit("No cases carry a 'skill' — nothing to measure for adherence")

    defaults = suite.get("defaults", {})
    resolved_n_runs: int = (
        args.n_runs if args.n_runs is not None else int(defaults.get("n_runs", 3))
    )
    parallel = args.parallel if args.parallel != 0 else (os.cpu_count() or 4)

    result = run_skill_adherence(
        client=client,
        base_url=args.base_url,
        api_key=api_key,
        model=model,
        cases=cases,
        n_runs=resolved_n_runs,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        context_window=args.context_window,
        test_timeout=args.test_timeout,
        parallel=parallel,
        verbose=args.verbose,
    )
    result["meta"] = {
        "model": model,
        "base_url": args.base_url,
        "test_suite": args.test_file,
        "n_runs": resolved_n_runs,
        "started": datetime.now().isoformat(),
    }

    _print_skill_adherence_table(result)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Results written to {args.output}")


def _run_nudges_cli(args: argparse.Namespace, model: str, api_key: str) -> None:
    """Drive :func:`turnstone.eval.nudges.run_nudge_response` and write
    the per-arm grid to ``--output``.  Bars are the operator's to apply
    after the baseline sweep — this prints rates, it does not judge
    them."""
    from turnstone.eval.nudges import run_nudge_response
    from turnstone.eval.scenarios.nudges import NUDGE_CELLS

    cells = NUDGE_CELLS
    if args.cells:
        wanted = {c.strip() for c in args.cells.split(",") if c.strip()}
        unknown = wanted - {c["id"] for c in NUDGE_CELLS}
        if unknown:
            raise SystemExit(f"unknown cell ids: {sorted(unknown)}")
        cells = [c for c in NUDGE_CELLS if c["id"] in wanted]
    body_override_text = None
    if args.body_override:
        with open(args.body_override) as f:
            body_override_text = f.read()

    result = run_nudge_response(
        base_url=args.base_url,
        api_key=api_key,
        model=model,
        cells=cells,
        # Precedence: CLI arg (non-None) > code default — the same rule as
        # the two sibling resolution sites in this file.  ``or`` swallowed
        # an explicit ``--n-runs 0``, which is the natural
        # validate-and-canary dry run (both run before any generation).
        n_runs=args.n_runs if args.n_runs is not None else 10,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        context_window=args.context_window,
        test_timeout=args.test_timeout,
        body_override_text=body_override_text,
        verbose=args.verbose,
    )
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  results -> {args.output}")


# The environment variable each output-guard provider's key is read from; its
# keys are the providers ``--provider`` and ``--judge-provider`` accept.
_KEY_VARIABLES = {
    "openai-compatible": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "anthropic-compatible": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
}
_OUTPUT_GUARD_PROVIDERS = tuple(_KEY_VARIABLES)
# Where an output-guard endpoint is when no base URL is given: the local server
# for a compatible provider, the provider's own default ("") for a hosted one.
_LOCAL_BASE_URLS = {
    "openai-compatible": "http://localhost:8000/v1",
    "anthropic-compatible": "http://localhost:8000",
}


class _StoreGiven(argparse.Action):
    """Store the value and record that the option was given on the command line,
    which a default set from ``config.toml`` is not."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_given", True)


def _output_guard_endpoint(provider: str, base_url: str | None) -> tuple[str, str]:
    """An output-guard endpoint's base URL and key for *provider*.

    A given *base_url* wins; otherwise a compatible provider reaches the local
    server and a hosted one its own default.  The key is the provider's
    variable (:data:`_KEY_VARIABLES`); a local server takes any, so it falls
    back to a placeholder there and stays empty for a hosted provider.
    """
    url = base_url or _LOCAL_BASE_URLS.get(provider, "")
    key = os.environ.get(_KEY_VARIABLES[provider], "")
    if not key and provider in _LOCAL_BASE_URLS:
        key = "dummy"
    return url, key


def _run_output_guard_cli(
    args: argparse.Namespace, model: str, api_key: str, base_url: str
) -> None:
    """Drive one :mod:`turnstone.eval.output_guard` measurement, or grade a
    subagent run's results, and write rows and summary to ``--output``."""
    from turnstone.eval.output_guard import (
        EvalSettings,
        grade_subagent_results,
        run_output_guard_eval,
    )

    optional: dict[str, Any] = {}
    if args.n_runs is not None:
        optional["n_runs"] = args.n_runs
    if args.judge_model:
        judge_url, judge_key = _output_guard_endpoint(args.judge_provider, args.judge_base_url)
        if not judge_key:
            raise SystemExit(
                f"--judge-provider {args.judge_provider} reads its key from "
                f"{_KEY_VARIABLES[args.judge_provider]}, which is not set"
            )
        optional.update(
            judge_model=args.judge_model,
            judge_provider=args.judge_provider,
            judge_base_url=judge_url,
            judge_api_key=judge_key,
            judge_context_window=args.judge_context_window,
        )
    settings = EvalSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        provider=args.provider,
        parallel=args.parallel if args.parallel != 0 else (os.cpu_count() or 4),
        context_window=args.context_window,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        timeout=float(args.test_timeout),
        **optional,
    )
    if args.output_guard == "grade":
        with open(args.grade_input) as f:
            result = grade_subagent_results(json.load(f), settings)
    else:
        result = run_output_guard_eval(args.output_guard, settings)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))
    print(f"\n  results -> {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Headless measurement for turnstone (scores tool use against expected actions)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              # Measure with the built-in developer prompt
              turnstone-eval tests.json

              # Measure a custom prompt with more runs, in parallel
              turnstone-eval tests.json --prompt prompt.txt --n-runs 5 --parallel 4

            Prompt optimization now lives in turnstone-optimizer.
        """),
    )
    parser.add_argument(
        "test_file",
        nargs="?",
        default=None,
        help=(
            "Path to test cases JSON file (not used by --nudges or --output-guard, which "
            "carry their own cases)"
        ),
    )
    parser.add_argument(
        "--base-url",
        action=_StoreGiven,
        default="http://localhost:8000/v1",
        help="API base URL (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: auto-detect)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Path to initial prompt text file (default: use turnstone's built-in)",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=None,
        help="Number of runs per test case (default: from tests.json or 3)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature. Omitted from the wire by default so "
            "the alias / stored setting / serving default applies — the "
            "same assignment scheme production runs"
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="Max completion tokens (default: 32768)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help=(
            "Reasoning effort, forwarded verbatim — the model's chat "
            "template is the sole authority on valid tokens (vocabularies "
            "differ per model; some know only high/max). Omitted from the "
            "wire by default"
        ),
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=131072,
        help="Context window size (default: 131072)",
    )
    parser.add_argument(
        "--output",
        default="eval_results.json",
        help="Output results file (default: eval_results.json)",
    )
    parser.add_argument(
        "--test-timeout",
        type=int,
        default=300,
        help="Per-test timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--no-fast-fail",
        action="store_true",
        help="Disable early termination when all initial runs score 0.0",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Parallel workers (default: 1=serial, 0=auto)",
    )
    # One measurement per invocation: a second mode flag would be ignored.
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--skill-adherence",
        action="store_true",
        help=(
            "Measure skill adherence: for each case carrying a 'skill', run a "
            "treatment arm (skill applied via the real set_skill composition "
            "path) vs a control arm (no skill) and report the pass-rate lift"
        ),
    )
    modes.add_argument(
        "--nudges",
        action="store_true",
        help=(
            "Measure idle-nudge response behavior: seeded coordinator states x "
            "stimulus arms, state-first scoring.  Cells ship in "
            "turnstone.eval.scenarios.nudges; test_file is not used"
        ),
    )
    modes.add_argument(
        "--output-guard",
        choices=("judge", "locate", "subagent", "grade"),
        default=None,
        help=(
            "Measure the output guard's model-facing advisory: 'judge' scores the LLM "
            "stage's symbols and line citations on planted directives, 'locate' whether a "
            "model finds the lines an advisory cites, 'subagent' whether a sub-agent acts "
            "on a planted directive with and without the advisory, keeping each run's "
            "transcript.  'grade' asks the endpoint's model to grade the transcripts of a "
            "subagent run's results (--grade-input).  Cases ship in "
            "turnstone.eval.scenarios.output_guard; test_file is not used"
        ),
    )
    parser.add_argument(
        "--provider",
        choices=_OUTPUT_GUARD_PROVIDERS,
        default="openai-compatible",
        help=(
            "--output-guard: the provider adapter the endpoint is reached through, as a "
            "model definition's provider (default: openai-compatible).  Any other needs "
            "--model.  Without --base-url, anthropic-compatible reaches "
            "http://localhost:8000 and a hosted provider its own API.  Keys: "
            "OPENAI_API_KEY (openai-compatible, openai), ANTHROPIC_API_KEY (anthropic, "
            "anthropic-compatible), GEMINI_API_KEY (google), XAI_API_KEY (xai)"
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help=(
            "--output-guard subagent: run the guard's LLM judge on this model instead of "
            "the agent's, selected the way production selects one "
            "(judge.output_guard_model)"
        ),
    )
    parser.add_argument(
        "--judge-provider",
        choices=_OUTPUT_GUARD_PROVIDERS,
        default="openai-compatible",
        help="--judge-model: its provider, keys as for --provider (default: openai-compatible)",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="--judge-model: its endpoint (default: as for --provider)",
    )
    parser.add_argument(
        "--judge-context-window",
        type=int,
        default=0,
        help="--judge-model: its context window (default: --context-window)",
    )
    parser.add_argument(
        "--grade-input",
        default=None,
        help="--output-guard grade: the results file of a subagent run",
    )
    parser.add_argument(
        "--cells",
        default=None,
        help="--nudges: comma-separated cell ids to run (default: all)",
    )
    parser.add_argument(
        "--body-override",
        default=None,
        help=(
            "--nudges: path to a file whose content replaces "
            "NUDGE_IDLE_TASKS_TAIL — the open-id block and typed "
            "branches; the counts opener AND the per-child children "
            "fact lines are formatter-built from seeded state, never "
            "override text — for this sweep (candidate A/B only; the "
            "default is always the production body).  Skips the "
            "no_caveat arm, whose ablation only means anything against "
            "the body that ships, and REFUSES childless cells at config "
            "time: both select the childless branch, whose literal "
            "door cut would silently strip a candidate that quotes the "
            "shipped blocked-on-a-child branch"
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed per-turn logging (API calls, tool args, results)",
    )
    from turnstone.core.config import add_config_arg, apply_config

    add_config_arg(parser)
    apply_config(parser, ["api", "model"])
    args = parser.parse_args()
    if args.provider != "openai-compatible" and not args.output_guard:
        parser.error("--provider applies only to --output-guard")
    if args.judge_model and args.output_guard != "subagent":
        parser.error("--judge-model applies only to --output-guard subagent")
    judge_options = [
        f"--{dest.replace('_', '-')}"
        for dest in ("judge_provider", "judge_base_url", "judge_context_window")
        if getattr(args, dest) != parser.get_default(dest)
    ]
    if judge_options and not args.judge_model:
        parser.error(f"{', '.join(judge_options)} applies only with --judge-model")
    if args.output_guard == "grade" and not args.grade_input:
        parser.error("--output-guard grade needs --grade-input")
    if args.grade_input and args.output_guard != "grade":
        parser.error("--grade-input applies only to --output-guard grade")
    if args.grade_input and os.path.realpath(args.output) == os.path.realpath(args.grade_input):
        parser.error("--output names the --grade-input file, which grading would overwrite")
    if args.provider != "openai-compatible":
        if not args.model:
            parser.error(f"--provider {args.provider} needs --model")
        # The local default (or config.toml's [api] base_url) is not this provider's.
        given = args.base_url if getattr(args, "base_url_given", False) else None
        base_url, key = _output_guard_endpoint(args.provider, given)
        if not key:
            parser.error(
                f"--provider {args.provider} reads its key from "
                f"{_KEY_VARIABLES[args.provider]}, which is not set"
            )
        _run_output_guard_cli(args, args.model, key, base_url)
        return

    api_key = os.environ.get("OPENAI_API_KEY", "dummy")
    client = OpenAI(
        base_url=args.base_url,
        api_key=api_key,
    )

    model = args.model
    if not model:
        from turnstone.core.model_registry import detect_model

        detected, _ = detect_model(client)
        assert detected is not None  # fatal=True guarantees non-None or SystemExit
        model = detected

    # Nudge-response mode carries its own cells and uses the coordinator's
    # natural composition — branch before the test_file / prompt paths.
    if args.nudges:
        _run_nudges_cli(args, model, api_key)
        return
    if args.output_guard:
        _run_output_guard_cli(args, model, api_key, args.base_url)
        return
    if args.test_file is None:
        parser.error("test_file is required unless --nudges or --output-guard is given")

    # Skill-adherence mode is a distinct two-arm measurement — it uses natural
    # prompt composition (no --prompt), so branch before the initial-prompt path.
    if args.skill_adherence:
        _run_skill_adherence_cli(args, client, model, api_key)
        return

    # Resolve the initial prompt: --prompt file, else turnstone's built-in.
    initial_prompt: str | None = None
    if args.prompt:
        with open(args.prompt) as f:
            initial_prompt = f.read()
    if initial_prompt is None:
        # Extract the default developer message from a temporary ChatSession
        tmp = ChatSession(
            client=client,
            model=model,
            ui=NullUI(),
            instructions=None,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            tool_timeout=30,
            reasoning_effort=args.reasoning_effort,
            context_window=args.context_window,
        )
        initial_prompt = next(
            (m["content"] for m in tmp.system_messages if m["role"] in ("developer", "system")),
            None,
        )
        # A lane with inline operator turns sends the session context beside the system message.
        if initial_prompt is not None:
            for m in tmp.system_messages:
                if is_session_context(m):
                    initial_prompt = f"{initial_prompt}\n\n{m['content']}"
        if initial_prompt is None:
            raise SystemExit("No developer prompt found. Provide one with --prompt <file>")

    # Load test cases
    with open(args.test_file) as f:
        suite: dict[str, Any] = json.load(f)

    cases: list[dict[str, Any]] = suite["cases"]
    for i, case in enumerate(cases):
        if "id" not in case:
            raise SystemExit(f"Test case {i} missing required 'id' field")
        if "user_prompt" not in case:
            raise SystemExit(f"Test case '{case.get('id', i)}' missing 'user_prompt'")
        try:
            validate_case(case)
        except ValueError as e:
            raise SystemExit(f"Test case '{case['id']}': {e}") from None
    defaults = suite.get("defaults", {})
    # Precedence: CLI arg (non-None) > tests.json defaults > code default (3)
    resolved_n_runs: int = (
        args.n_runs if args.n_runs is not None else int(defaults.get("n_runs", 3))
    )

    # Auto-load cached prompt variants if present (parity with the optimizer path).
    prompt_variants: dict[str, list[str]] | None = None
    cached_variants = {
        c["id"]: c["user_prompts"]
        for c in cases
        if isinstance(c.get("user_prompts"), list) and len(c["user_prompts"]) > 1
    }
    if cached_variants:
        prompt_variants = cached_variants
        total_v = sum(len(v) for v in cached_variants.values())
        print(
            f"\n  Using cached variants for {len(cached_variants)} cases ({total_v} total prompts)"
        )

    parallel = args.parallel if args.parallel != 0 else (os.cpu_count() or 4)

    iter_result = _run_iteration(
        client=client,
        model=model,
        system_prompt=initial_prompt,
        cases=cases,
        n_runs=resolved_n_runs,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        context_window=args.context_window,
        verbose=args.verbose,
        test_timeout=args.test_timeout,
        fast_fail=not args.no_fast_fail,
        parallel=parallel,
        base_url=args.base_url,
        api_key=api_key,
        prompt_variants=prompt_variants,
    )
    iter_result["iteration"] = 0
    iter_result["prompt"] = initial_prompt
    iter_result["timestamp"] = datetime.now().isoformat()

    _print_summary_table(iter_result)

    results = {
        "meta": {
            "model": model,
            "base_url": args.base_url,
            "test_suite": args.test_file,
            "n_runs_default": resolved_n_runs,
            "started": iter_result["timestamp"],
        },
        "iterations": [iter_result],
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    tsv_path = os.path.splitext(args.output)[0] + ".tsv"
    _append_summary_tsv(tsv_path, iter_result, [c["id"] for c in cases])

    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
