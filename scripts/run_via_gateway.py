"""Run the toy agent through the gateway (step 1.5): model calls and tool calls both go to
GATEWAY_URL, and the agent holds no API key.

    GATEWAY_URL=http://localhost:8080 uv run python scripts/run_via_gateway.py

- Model calls: ``{GATEWAY_URL}/openrouter/api/v1/...``; the gateway adds the key.
- Tool calls: ``{GATEWAY_URL}/mcp/sre-tools``; the gateway forwards to the tool server.
- One root span per run (``invoke_agent sre-agent``) when OTEL_EXPORTER_OTLP_ENDPOINT is
  set; every call carries its trace context, so the gateway's spans join the same trace.

It refuses to start if OPENROUTER_API_KEY is set: under the gateway the agent must not hold
the key (key isolation), and a key in its environment would be a direct path waiting to
be used.

Exit codes: 0 the run completed with the expected answer; 1 it didn't; 2 misconfigured.
"""

import os
import sys

from opentelemetry import trace

from smoke_openrouter import LIMITS
from sre_agent.harness import McpToolClient, ModelError, ToolServerError, run_agent
from sre_agent.models import API_KEY_ENV, ROUTE_ANTHROPIC, OpenRouterClient
from sre_agent.telemetry import gateway_headers, provider_from_env, record_result, run_span
from toy_agent import EXPECTED, SYSTEM, TASK, Triage

AGENT_ID = "sre-agent"
GATEWAY_URL_ENV = "GATEWAY_URL"
TOOL_SERVER = "sre-tools"


def main(environ: dict[str, str] | None = None) -> int:
    env = dict(os.environ) if environ is None else environ
    if env.get(API_KEY_ENV):
        print(f"refusing to run: {API_KEY_ENV} is set, but via the gateway the agent holds no key")
        return 2
    gateway = env.get(GATEWAY_URL_ENV, "").rstrip("/")
    if not gateway:
        print(f"{GATEWAY_URL_ENV} is not set")
        return 2

    headers = gateway_headers(AGENT_ID)
    model = OpenRouterClient.via_gateway(
        gateway, route=ROUTE_ANTHROPIC, headers=headers, timeout_s=180
    )
    tools = McpToolClient(f"{gateway}/mcp/{TOOL_SERVER}", headers=headers)
    provider = provider_from_env(env)
    tracer = (provider or trace.get_tracer_provider()).get_tracer("sre_agent")

    try:
        with run_span(tracer, AGENT_ID) as span:
            trace_id = format(span.get_span_context().trace_id, "032x")
            try:
                result = run_agent(
                    model=model,
                    tools=tools,
                    system=SYSTEM,
                    task=TASK,
                    answer_model=Triage,
                    limits=LIMITS,
                )
            except (ToolServerError, ModelError) as exc:
                # The tools couldn't even be listed: no run happened. Fail closed, loudly.
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(trace.StatusCode.ERROR)
                print(f"FAILED before the run: {exc}")
                return 1
            record_result(span, result)
    finally:
        if provider is not None:
            provider.shutdown()  # send the spans before exiting

    print(f"trace id: {trace_id}")
    print(f"stop reason: {result.stop_reason.value}; turns: {result.turns}")
    print(f"tokens: {result.usage.total_tokens}; cost: {result.usage.cost}")
    if not result.ok:
        print(f"FAILED: {result.error}")
        return 1
    print(f"answer: {result.answer}")
    if result.answer != EXPECTED:
        print(f"FAILED: expected {EXPECTED}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
