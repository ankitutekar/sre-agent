"""A ToolClient that reaches tools over MCP (streamable HTTP), in plain httpx.

Like the model clients (ADR 0008), it uses plain HTTP rather than the MCP SDK: the harness
is synchronous, the SDK client is async-only, and a small readable client shows exactly
what goes over the wire. Contract tests run it against the real SDK server.

It speaks MCP revision 2026-07-28, where every request stands alone (no handshake, no
session). Each request is one POST carrying one JSON-RPC message:

- ``server/discover`` once, to check the server speaks our revision (fail early if not);
- ``tools/list`` for the tools to offer the model;
- ``tools/call`` to run one.

Every request carries a ``_meta`` envelope (protocol version, client info, capabilities)
and repeats its method and tool name in headers (``Mcp-Method``, ``Mcp-Name``), which the
server checks against the body.

In step 1.5 the URL is the gateway's (``/mcp/sre-tools``), never the tool server's own.
"""

import json
from collections.abc import Sequence
from itertools import count

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from sre_agent.harness.messages import HeaderSource, ToolCall, ToolResult, ToolSpec
from sre_agent.harness.tools import TOOL_NAME, error_result

PROTOCOL_VERSION = "2026-07-28"
CLIENT_INFO: dict[str, JsonValue] = {"name": "sre-agent", "version": "0.1.0"}
MAX_LIST_PAGES = 20
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

type JsonObject = dict[str, JsonValue]


class ToolServerError(Exception):
    """The tool server can't be used at all (wrong protocol, bad listing). Raised before a
    run starts, never for a single bad call: those become error results."""


def _object(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


def _messages(response: httpx.Response) -> list[JsonObject]:
    """The JSON-RPC messages in a reply: plain JSON, or "data:" lines of an event stream."""
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        lines = response.text.splitlines()
        chunks = [line[5:].strip() for line in lines if line.startswith("data:")]
    else:
        chunks = [response.text]
    messages: list[JsonObject] = []
    for chunk in chunks:
        try:
            value = _JSON.validate_json(chunk)
        except ValidationError:
            continue
        if isinstance(value, dict):
            messages.append(value)
    return messages


def _text(result: JsonObject) -> str:
    """The tool's output as text: text blocks joined; anything else noted, not passed on."""
    parts: list[str] = []
    content = result.get("content")
    for block in content if isinstance(content, list) else []:
        block = _object(block)
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(str(block["text"]))
        else:
            parts.append(f"[{block.get('type', 'unknown')} content omitted]")
    return "\n".join(parts)


def _strict_schema(schema: JsonObject) -> dict[str, JsonValue]:
    """The tool's input schema, with unknown arguments forbidden.

    Our tools are offered to the model in strict mode (ADR 0008), which needs
    ``additionalProperties: false``. Adding it only narrows what the model may send.
    """
    return {**schema, "additionalProperties": False}


class McpToolClient:
    def __init__(
        self,
        url: str,
        *,
        http: httpx.Client | None = None,
        timeout_s: float = 60.0,
        headers: HeaderSource = dict,
    ) -> None:
        self._url = url
        self._http = http if http is not None else httpx.Client()
        self._timeout_s = timeout_s
        self._headers = headers
        self._ids = count(1)
        self._tools: list[ToolSpec] | None = None
        self._discovered = False

    def __repr__(self) -> str:
        return f"McpToolClient(url={self._url!r})"

    def _post(self, method: str, params: JsonObject, name: str | None = None) -> httpx.Response:
        meta: JsonObject = {
            "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        body = {
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": method,
            "params": {**params, "_meta": meta},
        }
        headers = {
            **self._headers(),
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": PROTOCOL_VERSION,
            "mcp-method": method,
        }
        if name is not None:
            headers["mcp-name"] = name
        return self._http.post(
            self._url, content=json.dumps(body), headers=headers, timeout=self._timeout_s
        )

    def _request(self, method: str, params: JsonObject) -> JsonObject:
        """One request whose failure means the server is unusable: raises ToolServerError."""
        try:
            response = self._post(method, params)
        except httpx.HTTPError as exc:
            raise ToolServerError(f"{method}: request failed ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise ToolServerError(f"{method}: HTTP {response.status_code}")
        for message in _messages(response):
            if "error" in message:
                error = _object(message["error"])
                raise ToolServerError(f"{method}: {error.get('message', 'error')}")
            if "result" in message:
                return _object(message["result"])
        raise ToolServerError(f"{method}: no result in the reply")

    def _discover(self) -> None:
        if self._discovered:
            return
        versions = self._request("server/discover", {}).get("supportedVersions")
        if not isinstance(versions, list) or PROTOCOL_VERSION not in versions:
            raise ToolServerError(f"server does not support MCP {PROTOCOL_VERSION}: {versions}")
        self._discovered = True

    def list_tools(self) -> Sequence[ToolSpec]:
        if self._tools is not None:
            return self._tools
        self._discover()
        specs: list[ToolSpec] = []
        cursor: JsonValue = None
        for _ in range(MAX_LIST_PAGES):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools = result.get("tools")
            for tool in tools if isinstance(tools, list) else []:
                specs.append(self._spec(_object(tool)))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        else:
            raise ToolServerError(f"tools/list did not finish within {MAX_LIST_PAGES} pages")
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ToolServerError(f"tools/list returned duplicate names: {names}")
        self._tools = specs
        return specs

    @staticmethod
    def _spec(tool: JsonObject) -> ToolSpec:
        name = tool.get("name")
        if not isinstance(name, str) or not TOOL_NAME.fullmatch(name):
            raise ToolServerError(f"tools/list returned an invalid tool name: {name!r}")
        description = tool.get("description")
        return ToolSpec(
            name=name,
            description=description if isinstance(description, str) else "",
            parameters=_strict_schema(_object(tool.get("inputSchema"))),
        )

    def call(self, call: ToolCall) -> ToolResult:
        """Run one call. Never raises: every failure becomes an error result for the model."""
        if call.name not in {s.name for s in self.list_tools()}:
            return error_result(call, f"unknown tool {call.name!r}")
        try:
            arguments = _JSON.validate_json(call.arguments or "{}")
        except ValidationError:
            return error_result(call, "invalid arguments: not JSON")
        if not isinstance(arguments, dict):
            return error_result(call, "invalid arguments: not a JSON object")
        try:
            response = self._post(
                "tools/call", {"name": call.name, "arguments": arguments}, name=call.name
            )
        except httpx.HTTPError as exc:
            return error_result(call, f"tool server unreachable ({type(exc).__name__})")
        messages = _messages(response)
        for message in messages:
            if "result" in message:
                result = _object(message["result"])
                is_error = result.get("isError") is True
                return ToolResult(
                    tool_call_id=call.id, name=call.name, content=_text(result), is_error=is_error
                )
            if "error" in message:
                error = _object(message["error"])
                return error_result(call, f"tool server refused the call: {error.get('message')}")
        return error_result(call, f"tool server returned HTTP {response.status_code}")
