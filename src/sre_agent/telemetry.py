"""Tracing for the agent: one root span per run, and its trace context on every call.

The gateway turns each model and tool call into a span (agent-gateway ADR 0011). For those
spans to form one trace per run, the agent starts a root span, ``invoke_agent sre-agent``,
and sends its W3C ``traceparent`` header with every request. The gateway's spans become
its children.

Spans hold metadata only (agent, stop reason, turns, tokens), never prompts or answers.
"""

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, SpanKind, StatusCode, Tracer
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from sre_agent.harness import AnswerModel, HeaderSource, RunResult

SERVICE_NAME = "sre-agent"
AGENT_HEADER = "x-agent-id"
SCENARIO_HEADER = "x-scenario"  # the same name as sre_agent.tools.SCENARIO_HEADER
# GenAI attribute names, pinned here as in agent-gateway (schema 1.45.0): the conventions
# are experimental and moving to their own repository.
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_AGENT_ID = "gen_ai.agent.id"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
_PROPAGATOR = TraceContextTextMapPropagator()


def trace_headers() -> dict[str, str]:
    """The current trace context as headers (empty outside a span)."""
    carrier: dict[str, str] = {}
    _PROPAGATOR.inject(carrier)
    return carrier


def gateway_headers(agent_id: str, scenario: str | None = None) -> HeaderSource:
    """Headers for every call through the gateway: the agent's label, the trace context and,
    in fixture mode, the run's scenario.

    The label is just that: the gateway records it but trusts nothing it says (Phase 3
    replaces it with a token). The scenario is set here, by the agent's code from the run's
    start command; the model never sees it and can't change it (ADR 0012). Until the
    gateway sets it from the agent's identity (3.2/3.3), compromised agent code could send
    another one: an accepted risk.
    """
    fixed = {AGENT_HEADER: agent_id}
    if scenario is not None:
        fixed[SCENARIO_HEADER] = scenario
    return lambda: {**fixed, **trace_headers()}


@contextmanager
def run_span(tracer: Tracer, agent_id: str) -> Generator[Span]:
    """The root span for one agent run; calls made inside it carry its trace context."""
    attributes = {
        GEN_AI_OPERATION_NAME: "invoke_agent",
        GEN_AI_AGENT_ID: agent_id,
        GEN_AI_AGENT_NAME: agent_id,
    }
    with tracer.start_as_current_span(
        f"invoke_agent {agent_id}", kind=SpanKind.INTERNAL, attributes=attributes
    ) as span:
        yield span


def record_result[T: AnswerModel](span: Span, result: RunResult[T]) -> None:
    """How the run ended, on its root span. A run that didn't complete is marked as an error."""
    span.set_attribute("sre_agent.stop_reason", result.stop_reason.value)
    span.set_attribute("sre_agent.turns", result.turns)
    span.set_attribute(GEN_AI_USAGE_INPUT_TOKENS, result.usage.prompt_tokens)
    span.set_attribute(GEN_AI_USAGE_OUTPUT_TOKENS, result.usage.completion_tokens)
    if not result.ok:
        span.set_attribute("error.type", result.stop_reason.value)
        span.set_status(StatusCode.ERROR)


def provider_from_env(environ: Mapping[str, str] | None = None) -> TracerProvider | None:
    """A tracer provider exporting over OTLP/HTTP, or None without an endpoint configured
    (OpenTelemetry's standard OTEL_EXPORTER_OTLP_ENDPOINT)."""
    env = os.environ if environ is None else environ
    if not (
        env.get("OTEL_EXPORTER_OTLP_ENDPOINT") or env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    ):
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider
