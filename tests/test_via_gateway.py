"""The agent's side of the gateway: no key, the agent label, one trace per run."""

import contextlib
import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import SecretStr

from harness_fakes import ScriptedModel, final, turn
from run_via_gateway import main as run_via_gateway
from sre_agent.harness import (
    McpToolClient,
    MissingAPIKeyError,
    ModelError,
    SystemMessage,
    UserMessage,
    run_agent,
)
from sre_agent.models import (
    API_KEY_ENV,
    ROUTE_ANTHROPIC,
    OpenRouterClient,
    OpenRouterMessagesClient,
)
from sre_agent.telemetry import gateway_headers, provider_from_env, record_result, run_span
from toy_agent import SYSTEM, TASK, Triage

GATEWAY = "http://gateway:8080"
MESSAGES = [SystemMessage(text="sys"), UserMessage(text="task")]
REPLY = {
    "model": "anthropic/claude-sonnet-5.5",
    "provider": "Anthropic",
    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0},
}


def _capture(seen: list[httpx.Request], body: object = REPLY) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


# --- The model client via the gateway ---


@pytest.mark.parametrize(
    ("backend", "path"),
    [(OpenRouterClient, "/chat/completions"), (OpenRouterMessagesClient, "/messages")],
)
def test_model_calls_go_to_the_gateway_without_a_key(
    backend: type[OpenRouterClient] | type[OpenRouterMessagesClient], path: str
) -> None:
    seen: list[httpx.Request] = []
    client = backend.via_gateway(
        GATEWAY, route=ROUTE_ANTHROPIC, headers=gateway_headers("sre-agent"), http=_capture(seen)
    )
    # The Messages backend can't parse this Chat Completions reply and raises a
    # ModelError; only that is expected. The request it sent is what we check.
    with contextlib.suppress(ModelError):
        client.complete(MESSAGES, [], max_tokens=10)
    request = seen[0]
    assert str(request.url) == f"{GATEWAY}/openrouter/api/v1{path}"
    assert "authorization" not in request.headers
    assert request.headers["x-agent-id"] == "sre-agent"


def test_calling_openrouter_directly_still_needs_a_key() -> None:
    with pytest.raises(MissingAPIKeyError, match="via_gateway"):
        OpenRouterClient(api_key=None, route=ROUTE_ANTHROPIC)


def test_the_direct_path_is_unchanged() -> None:
    seen: list[httpx.Request] = []
    key = "sk-or-v1-test-not-a-real-key-0123456789"  # fake
    client = OpenRouterClient(api_key=SecretStr(key), route=ROUTE_ANTHROPIC, http=_capture(seen))
    client.complete(MESSAGES, [], max_tokens=10)
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {key}"


# --- One trace per run ---


def _tracer() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_every_call_in_a_run_carries_the_runs_trace_context() -> None:
    provider, exporter = _tracer()
    seen: list[httpx.Request] = []

    def tool_server(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        method = json.loads(request.content)["method"]
        results: dict[str, object] = {
            "server/discover": {"supportedVersions": ["2026-07-28"]},
            "tools/list": {"tools": [{"name": "get_owner", "inputSchema": {"type": "object"}}]},
        }
        call_result: object = {"content": [{"type": "text", "text": "team-payments"}]}
        result = results.get(method, call_result)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result})

    headers = gateway_headers("sre-agent")
    tools = McpToolClient(
        f"{GATEWAY}/mcp/sre-tools",
        http=httpx.Client(transport=httpx.MockTransport(tool_server)),
        headers=headers,
    )
    model = ScriptedModel([turn(calls=[("get_owner", '{"service": "payments-api"}')]), final()])
    with run_span(provider.get_tracer("test"), "sre-agent") as span:
        result = run_agent(model=model, tools=tools, system=SYSTEM, task=TASK, answer_model=Triage)
        record_result(span, result)
        trace_id = format(span.get_span_context().trace_id, "032x")

    assert len(seen) == 3  # discover, list, call
    for request in seen:
        assert request.headers["traceparent"].split("-")[1] == trace_id

    (root,) = exporter.get_finished_spans()
    assert root.name == "invoke_agent sre-agent"
    assert root.attributes is not None
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["sre_agent.stop_reason"] == "completed"
    assert root.status.status_code is StatusCode.UNSET


def test_outside_a_run_there_is_no_trace_context() -> None:
    assert gateway_headers("sre-agent")() == {"x-agent-id": "sre-agent"}


def test_a_failed_run_marks_its_root_span() -> None:
    provider, exporter = _tracer()
    model = ScriptedModel([turn(text="I give up.")])
    tools = McpToolClient("http://unused/mcp")
    with run_span(provider.get_tracer("test"), "sre-agent") as span:
        tools._tools = []  # pyright: ignore[reportPrivateUsage]  # skip listing for this test
        result = run_agent(model=model, tools=tools, system=SYSTEM, task=TASK, answer_model=Triage)
        record_result(span, result)
    (root,) = exporter.get_finished_spans()
    assert root.status.status_code is StatusCode.ERROR
    assert root.attributes is not None
    assert root.attributes["error.type"] == "no_answer"


def test_tracing_is_off_without_an_endpoint() -> None:
    assert provider_from_env({}) is None


# --- The runner script's guards ---


def test_the_runner_refuses_to_run_with_a_key(capsys: pytest.CaptureFixture[str]) -> None:
    env = {API_KEY_ENV: "sk-or-v1-test-not-a-real-key-0123456789", "GATEWAY_URL": GATEWAY}
    assert run_via_gateway(env) == 2
    assert "agent holds no key" in capsys.readouterr().out


def test_the_runner_needs_the_gateway_url(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_via_gateway({}) == 2
    assert "GATEWAY_URL is not set" in capsys.readouterr().out


def test_the_runner_fails_closed_when_the_gateway_is_down(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Nothing listens on this port: the agent must stop, not look for another route.
    assert run_via_gateway({"GATEWAY_URL": "http://127.0.0.1:9"}) == 1
    assert "FAILED before the run" in capsys.readouterr().out


# --- The run's scenario (step 2.1) ---


def test_the_scenario_header_is_added_by_code_and_matches_the_server() -> None:
    from sre_agent.telemetry import SCENARIO_HEADER as SENT
    from sre_agent.tools import SCENARIO_HEADER as READ

    assert SENT == READ  # the agent sends the header the tool server reads
    headers = gateway_headers("sre-agent", scenario="bad-deploy")()
    assert headers == {"x-agent-id": "sre-agent", "x-scenario": "bad-deploy"}


def test_the_runner_takes_the_scenario_from_its_command_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = {"GATEWAY_URL": "http://127.0.0.1:9"}
    assert run_via_gateway(env, ["--scenario", "memory-leak"]) == 1  # gateway down
    assert "FAILED before the run" in capsys.readouterr().out
