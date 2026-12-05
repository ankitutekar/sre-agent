"""The 1.3 toy tools as an MCP tool server (streamable HTTP), for the step 1.5 Compose run.

It serves exactly the toy tools the smoke test uses (same names, descriptions and data),
through the MCP SDK's server. Two settings matter for security:

- **Allowed hosts** (DNS-rebinding protection): the server answers only requests addressed
  to the host names it is told about. In Compose the gateway calls it as ``sre-tools``, so
  TOOL_SERVER_ALLOWED_HOSTS must say ``sre-tools:*``; anything else gets HTTP 421.
- **Listening address**: loopback by default; Compose passes ``--host 0.0.0.0`` so the
  gateway can reach it, and only the gateway shares its network.

Run: ``uv run python scripts/toy_tool_server.py --port 8000``
"""

import argparse
import json
import os
from collections.abc import Sequence

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette

from sre_agent.harness import Tool, ToolCall
from toy_agent import ServiceArgs, get_owner, get_service_status, toy_tools

ALLOWED_HOSTS_ENV = "TOOL_SERVER_ALLOWED_HOSTS"
DEFAULT_ALLOWED_HOSTS = ("127.0.0.1:*", "localhost:*")


def _run(tool: Tool[ServiceArgs], service: str) -> str:
    """Run a toy tool through the same local client the smoke test uses.

    An expected failure ("no such service") is raised as the SDK's ToolError, whose
    message the model gets to read. Any *other* exception the SDK reduces to "Error
    executing tool <name>" and logs the details, so an unexpected error can't leak, say,
    a connection string to the model: the same rule as the harness's LocalToolClient.
    """
    call = ToolCall(id="mcp", name=tool.name, arguments=json.dumps({"service": service}))
    result = toy_tools().call(call)
    if result.is_error:
        raise McpToolError(result.content.removeprefix("error: "))
    return result.content


def build_server() -> MCPServer:
    server = MCPServer("sre-tools")

    @server.tool(name=get_service_status.name, description=get_service_status.description)
    def service_status(service: str) -> str:  # pyright: ignore[reportUnusedFunction]
        return _run(get_service_status, service)

    @server.tool(name=get_owner.name, description=get_owner.description)
    def owner(service: str) -> str:  # pyright: ignore[reportUnusedFunction]
        return _run(get_owner, service)

    return server


def build_app(allowed_hosts: Sequence[str]) -> Starlette:
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(allowed_hosts),
        allowed_origins=[],  # no browsers
    )
    # JSON replies (no event streams): simplest for the gateway to read and record.
    return build_server().streamable_http_app(json_response=True, transport_security=security)


def allowed_hosts_from_env() -> list[str]:
    value = os.environ.get(ALLOWED_HOSTS_ENV, "")
    hosts = [h.strip() for h in value.split(",") if h.strip()]
    return hosts or list(DEFAULT_ALLOWED_HOSTS)


def main() -> None:
    parser = argparse.ArgumentParser(description="The toy tools as an MCP tool server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(build_app(allowed_hosts_from_env()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
