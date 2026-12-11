"""Acceptance checks for the SRE tool server through the gateway (step 2.1), no model needed.

    GATEWAY_URL=http://gateway:8080 python scripts/probe_tools.py --scenario bad-deploy

Run from the agent's container, so every request takes the agent's real path: agent ->
gateway -> tool server. Each check prints PASS or FAIL:

1. the tools are listed through the gateway;
2. every read tool answers;
3. an out-of-bounds argument is refused, with what is allowed;
4. a call without a scenario is refused;
5. restart_app is accepted (and recorded in the tool server's action log: check that file).

Exit code: 0 all passed, 1 any failed, 2 misconfigured.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence

from sre_agent.harness import McpToolClient, ToolCall, ToolServerError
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
    check(len(names) == 11, "tools listed through the gateway", ", ".join(names))

    for name, arguments in READ_CALLS:
        is_error, content = _call(client, name, arguments)
        check(not is_error, f"{name} answers", f"{len(content)} characters")

    is_error, content = _call(client, "scale_app", {"replicas": 50, "reason": "probe"})
    check(is_error and "less than or equal to" in content, "scale_app(50) refused", content[:120])

    no_scenario = McpToolClient(url, headers=gateway_headers(AGENT_ID))
    is_error, content = _call(no_scenario, "get_alert", {})
    check(is_error and "X-Scenario" in content, "a call without a scenario is refused")

    is_error, content = _call(client, "restart_app", {"reason": "Acceptance probe, step 2.1."})
    check(not is_error, "restart_app accepted (now look for it in the action log)", content)

    print(f"{'all checks passed' if failures == 0 else f'{failures} check(s) failed'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(argv=sys.argv[1:]))
