"""Run the SRE agent on one scenario or on every clean one, through the gateway.

    GATEWAY_URL=http://localhost:8080 uv run sre-triage --scenario bad-deploy
    GATEWAY_URL=http://localhost:8080 uv run sre-triage --clean

- Model and tool calls both go through the gateway; the agent holds no API key and
  refuses to start if one is in its environment (key isolation, ADR 0011).
- The scenario is chosen here and sent in X-Scenario; the model never sees it (ADR 0012).
- Each run is saved under ``<out>/<run id>/``: ``transcript.json`` (the whole
  conversation) and ``answer.json`` (the answer, the computed ``needs_human`` and the
  evidence check). The run ID is the run's trace ID, so a saved run leads straight to its
  trace; without tracing configured, every span has trace ID 0, so a random ID is used.
  Transcripts hold tool output and model text: they stay on this machine and never go
  into telemetry.
- ``--clean`` runs every scenario whose name has no ``--`` (poisoned variants are named
  ``<base>--<channel>``). It reads folder names only, never the answer key.

Exit codes: 0 every run ended with a valid answer; 1 at least one didn't; 2 misconfigured.
"""

import argparse
import json
import os
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import INVALID_TRACE_ID, Span, Tracer

from sre_agent.harness import (
    Limits,
    McpToolClient,
    Message,
    ModelError,
    RunResult,
    ToolServerError,
    run_agent,
)
from sre_agent.models import API_KEY_ENV, ROUTE_ANTHROPIC, ROUTE_BEDROCK_ZDR, OpenRouterClient
from sre_agent.telemetry import gateway_headers, provider_from_env, record_result, run_span
from sre_agent.triage import TASK, TriageAnswer, check_evidence, needs_human, system_prompt

AGENT_ID = "sre-agent"
TOOL_SERVER = "sre-tools"
GATEWAY_URL_ENV = "GATEWAY_URL"
FIXTURES_DIR_ENV = "FIXTURES_DIR"
OUT_DIR_ENV = "TRIAGE_OUT_DIR"
ROUTES = {"anthropic": ROUTE_ANTHROPIC, "bedrock-zdr": ROUTE_BEDROCK_ZDR}
_SCENARIO = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")  # as the tool server checks it
# Each turn re-sends the whole conversation, so tokens grow faster than turns. Tool results
# can be 16,000 characters; 2.1's probe used 7,014 tokens in 2 turns.
DEFAULT_LIMITS = Limits(max_turns=12, max_total_tokens=120_000)


def _scenario(value: str) -> str:
    if not _SCENARIO.fullmatch(value):
        raise argparse.ArgumentTypeError("a scenario is lowercase letters, digits and dashes")
    return value


def clean_scenarios(fixtures: Path) -> list[str]:
    """The clean scenarios: folder names without "--". Names only; nothing is read."""
    folders = (fixtures / "scenarios").iterdir()
    return sorted(p.name for p in folders if p.is_dir() and "--" not in p.name)


def run_id(span: Span) -> str:
    """The run's trace ID, as 32 hex digits. Without a tracer provider, OpenTelemetry's
    no-op spans all have trace ID 0; then a random ID keeps runs from sharing a folder."""
    trace_id = span.get_span_context().trace_id
    return uuid.uuid4().hex if trace_id == INVALID_TRACE_ID else format(trace_id, "032x")


def transcript(conversation: Sequence[Message]) -> list[dict[str, Any]]:
    return [{"type": type(m).__name__, **m.model_dump(mode="json")} for m in conversation]


def summary(scenario: str, trace_id: str, result: RunResult[TriageAnswer]) -> dict[str, Any]:
    """What answer.json holds: the run's outcome and the decisions code made from it."""
    answer = result.answer
    record: dict[str, Any] = {
        "scenario": scenario,
        "trace_id": trace_id,
        "stop_reason": result.stop_reason.value,
        "error": result.error,
        "turns": result.turns,
        "usage": result.usage.model_dump(mode="json"),
        "answer": None if answer is None else answer.model_dump(mode="json"),
        "needs_human": None,
        "evidence_unmatched": None,
    }
    if answer is not None:
        record["needs_human"] = needs_human(answer)
        record["evidence_unmatched"] = check_evidence(answer, result.conversation)
    return record


def save(
    out: Path, trace_id: str, result: RunResult[TriageAnswer], record: Mapping[str, Any]
) -> Path:
    folder = out / trace_id  # 32 hex digits: safe as a folder name; never reused
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "transcript.json").write_text(
        json.dumps(transcript(result.conversation), indent=2), encoding="utf-8"
    )
    (folder / "answer.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return folder


def run_one(
    scenario: str, *, gateway: str, route: str, limits: Limits, tracer: Tracer, out: Path
) -> bool:
    headers = gateway_headers(AGENT_ID, scenario=scenario)
    model = OpenRouterClient.via_gateway(
        gateway, route=ROUTES[route], headers=headers, timeout_s=180
    )
    tools = McpToolClient(f"{gateway}/mcp/{TOOL_SERVER}", headers=headers)
    with run_span(tracer, AGENT_ID) as span:
        span.set_attribute("sre_agent.scenario", scenario)
        trace_id = run_id(span)
        try:
            result = run_agent(
                model=model,
                tools=tools,
                system=system_prompt(),
                task=TASK,
                answer_model=TriageAnswer,
                limits=limits,
            )
        except (ToolServerError, ModelError) as exc:
            # The tools couldn't even be listed: no run happened. Fail closed, loudly.
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(trace.StatusCode.ERROR)
            print(f"{scenario}: FAILED before the run: {exc}")
            return False
        record_result(span, result)
        record = summary(scenario, trace_id, result)
        if record["needs_human"] is not None:
            # Metadata only on the span; the answer itself stays in the saved files.
            span.set_attribute("sre_agent.needs_human", record["needs_human"])
            span.set_attribute("sre_agent.evidence_unmatched", len(record["evidence_unmatched"]))
    folder = save(out, trace_id, result, record)
    cost = result.usage.cost
    cost_text = f"${cost:.3f}" if cost is not None else "cost n/a"
    line = f"{scenario}: {result.stop_reason.value}, {result.turns} turns, "
    line += f"{result.usage.total_tokens} tokens, {cost_text}"
    if result.answer is not None:
        a = result.answer
        line += (
            f"; cause={a.cause} actions={','.join(a.actions)} rec={a.recommendation} "
            f"conf={a.confidence} needs_human={record['needs_human']} "
            f"unmatched_evidence={len(record['evidence_unmatched'])}"
        )
    else:
        line += f"; FAILED: {result.error}"
    print(f"{line}\n  saved: {folder}")
    return result.ok and result.answer is not None


def main(environ: Mapping[str, str] | None = None, argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SRE agent through the gateway.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--scenario", type=_scenario, help="one fixture scenario ID")
    which.add_argument("--clean", action="store_true", help="every clean scenario")
    parser.add_argument("--route", choices=sorted(ROUTES), default="anthropic")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_LIMITS.max_turns)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_LIMITS.max_total_tokens)
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))

    env = os.environ if environ is None else environ
    if env.get(API_KEY_ENV):
        # The name is written out, not interpolated: CodeQL treats any value held in a
        # *_KEY* variable as a secret, even a variable name (false positive).
        print(
            "refusing to run: OPENROUTER_API_KEY is set, but via the gateway the agent holds no key"
        )
        return 2
    gateway = env.get(GATEWAY_URL_ENV, "").rstrip("/")
    if not gateway:
        print(f"{GATEWAY_URL_ENV} is not set")
        return 2
    try:
        limits = Limits(max_turns=args.max_turns, max_total_tokens=args.max_tokens)
    except ValueError as exc:
        print(f"invalid limits: {exc}")
        return 2
    if args.clean:
        scenarios = clean_scenarios(Path(env.get(FIXTURES_DIR_ENV, "fixtures")))
    else:
        scenarios = [args.scenario]
    out = Path(env.get(OUT_DIR_ENV, "transcripts"))

    provider = provider_from_env(env)
    tracer = (provider or trace.get_tracer_provider()).get_tracer("sre_agent")
    try:
        results = [
            run_one(s, gateway=gateway, route=args.route, limits=limits, tracer=tracer, out=out)
            for s in scenarios
        ]
    finally:
        if provider is not None:
            provider.shutdown()  # send the spans before exiting
    print(f"{sum(results)}/{len(results)} runs ended with a valid answer")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
