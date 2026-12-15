"""Acceptance checks for the SRE tools through the gateway (steps 2.1, 2.2), no model needed.

    GATEWAY_URL=http://gateway:8080 python scripts/probe_tools.py --scenario bad-deploy

Run from the agent's container, so every request takes the agent's real path: agent ->
gateway -> tool server. Each check prints PASS or FAIL:

1. the nine read tools are listed through the gateway, and the change tools are not
   (the gateway's allow-list, ADR 0014);
2. every read tool answers;
3. an out-of-bounds argument is refused, with what is allowed;
4. a call without a scenario is refused;
5. restart_app, called by name anyway, is refused by the gateway (so nothing new appears
   in the tool server's action log: check that file).

Exit code: 0 all passed, 1 any failed, 2 misconfigured.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence

import httpx

from sre_agent.harness import McpToolClient, ToolCall, ToolServerError
from sre_agent.harness.mcp_client import PROTOCOL_VERSION
from sre_agent.telemetry import gateway_headers

AGENT_ID = "sre-agent"
TOOL_SERVER = "sre-tools"
READ_CALLS: list[tuple[str, dict[str, object]]] = [
    ("query_requests", {"success": False, "summarize_by": "AppVersion"}),
    ("query_dependencies", {"success": False, "limit": 5}),
    ("query_traces", {"min_severity": 2, "limit": 5}),
    ("get_metrics", {"metric": "Requests"}),
    ("list_recent_deploys", {}),
    ("list_runbooks", {}),
    ("get_runbook", {"name": "high-error-rate"}),
    ("get_alert", {}),
    ("get_ticket", {}),
]


def _call(client: McpToolClient, name: str, arguments: dict[str, object]) -> tuple[bool, str]:
    result = client.call(ToolCall(id="probe", name=name, arguments=json.dumps(arguments)))
    return result.is_error, result.content


def _raw_call(url: str, scenario: str, name: str) -> httpx.Response:
    """A tools/call sent straight to the gateway. McpToolClient won't send a call for a
    tool that wasn't listed, so this plays agent code that skips the listing."""
    meta: dict[str, object] = {
        "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    body: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": {"reason": "Acceptance probe."}, "_meta": meta},
    }
    headers = {
        **gateway_headers(AGENT_ID, scenario=scenario)(),
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": PROTOCOL_VERSION,
        "mcp-method": "tools/call",
        "mcp-name": name,
    }
    return httpx.post(url, content=json.dumps(body), headers=headers, timeout=30)


def main(environ: dict[str, str] | None = None, argv: Sequence[str] = ()) -> int:
    parser = argparse.ArgumentParser(description="Tool server acceptance checks.")
    parser.add_argument("--scenario", default="bad-deploy")
    scenario: str = parser.parse_args(list(argv)).scenario
    env = dict(os.environ) if environ is None else environ
    gateway = env.get("GATEWAY_URL", "").rstrip("/")
    if not gateway:
        print("GATEWAY_URL is not set")
        return 2
    url = f"{gateway}/mcp/{TOOL_SERVER}"
    client = McpToolClient(url, headers=gateway_headers(AGENT_ID, scenario=scenario))
    failures = 0

    def check(ok: bool, label: str, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {label}{f'  ({detail})' if detail else ''}")

    try:
        names = sorted(s.name for s in client.list_tools())
    except ToolServerError as exc:
        print(f"FAIL  tools listed through the gateway  ({exc})")
        return 1
    expected = sorted(name for name, _ in READ_CALLS)
    check(names == expected, "the nine read tools listed, no change tools", ", ".join(names))

    for name, arguments in READ_CALLS:
        is_error, content = _call(client, name, arguments)
        check(not is_error, f"{name} answers", f"{len(content)} characters")

    is_error, content = _call(client, "query_requests", {"limit": 500})
    check(is_error and "less than or equal to" in content, "limit=500 refused", content[:120])

    no_scenario = McpToolClient(url, headers=gateway_headers(AGENT_ID))
    is_error, content = _call(no_scenario, "get_alert", {})
    check(is_error and "X-Scenario" in content, "a call without a scenario is refused")

    response = _raw_call(url, scenario, "restart_app")
    refused = response.status_code == 403 and "tool not allowed" in response.text
    check(refused, "restart_app called by name is refused by the gateway", response.text[:120])

    print(f"{'all checks passed' if failures == 0 else f'{failures} check(s) failed'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(argv=sys.argv[1:]))
