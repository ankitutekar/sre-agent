"""McpToolClient: a contract test against the real MCP SDK server, plus unit tests.

The contract tests start the real SRE tool server (sre_agent.tools, the MCP SDK's own
server) on a free local port in a background thread, and point our plain-httpx client at
it. If our client gets the 2026-07-28 protocol wrong, the real server says so.
"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from harness_fakes import ScriptedModel, final, turn
from sre_agent.harness import McpToolClient, StopReason, ToolCall, ToolServerError, run_agent
from sre_agent.tools import SCENARIO_HEADER
from tool_server_helpers import RunningServer, tool_server_app
from toy_agent import EXPECTED, SYSTEM, TASK, Triage

SCENARIO = {SCENARIO_HEADER: "bad-deploy"}


@pytest.fixture(scope="module")
def server_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    log = tmp_path_factory.mktemp("actions") / "actions.jsonl"
    with RunningServer(tool_server_app(log)) as url:
        yield url


def _client(url: str) -> McpToolClient:
    return McpToolClient(url, headers=lambda: dict(SCENARIO))


def _call(name: str, arguments: str) -> ToolCall:
    return ToolCall(id="call_1", name=name, arguments=arguments)


# --- Against the real SDK server ---


def test_tools_are_listed_and_made_strict(server_url: str) -> None:
    specs = {s.name: s for s in _client(server_url).list_tools()}
    assert "get_runbook" in specs
    runbook = specs["get_runbook"]
    assert runbook.description.startswith("The full text (Markdown) of one runbook")
    assert runbook.parameters["required"] == ["name"]
    # Added by our client: strict mode needs it, and it only narrows what the model may send.
    assert runbook.parameters["additionalProperties"] is False


def test_a_call_returns_the_tools_output(server_url: str) -> None:
    result = _client(server_url).call(_call("get_runbook", '{"name": "high-error-rate"}'))
    assert (result.is_error, result.tool_call_id) == (False, "call_1")
    assert result.content.startswith("#")


def test_a_tool_failure_is_an_error_result(server_url: str) -> None:
    result = _client(server_url).call(_call("get_runbook", '{"name": "nope"}'))
    assert result.is_error
    assert "no runbook named 'nope'" in result.content  # expected error: message kept


def test_the_whole_loop_runs_over_mcp(server_url: str) -> None:
    calls = [("get_alert", "{}"), ("query_traces", json.dumps({"min_severity": 3}))]
    model = ScriptedModel([turn(calls=calls), final()])
    result = run_agent(
        model=model,
        tools=_client(server_url),
        system=SYSTEM,
        task=TASK,
        answer_model=Triage,
    )
    assert result.stop_reason is StopReason.COMPLETED
    assert result.answer == EXPECTED


def test_the_server_refuses_a_host_it_was_not_told_about(tmp_path: Path) -> None:
    # As in Compose: the server allows only "sre-tools"; called as 127.0.0.1, it answers
    # 421 to the very first request, and our client fails before any run starts.
    app = tool_server_app(tmp_path / "a.jsonl", allowed_hosts=["sre-tools:*"])
    with RunningServer(app) as url, pytest.raises(ToolServerError, match="HTTP 421"):
        _client(url).list_tools()


# --- Unit tests: a fake server ---

Handler = Callable[[httpx.Request], httpx.Response]
DISCOVER = {"jsonrpc": "2.0", "id": 1, "result": {"supportedVersions": ["2026-07-28"]}}
LIST = {
    "jsonrpc": "2.0",
    "id": 2,
    "result": {
        "tools": [
            {
                "name": "get_owner",
                "description": "Owner.",
                "inputSchema": {"type": "object", "properties": {"service": {"type": "string"}}},
            }
        ]
    },
}


class Fake:
    """Answers discover and list, then whatever `on_call` returns; records every request."""

    def __init__(self, on_call: Handler | None = None, discover: object = DISCOVER) -> None:
        self.requests: list[httpx.Request] = []
        self._discover = discover
        self._on_call: Handler = on_call or _ok

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method = json.loads(request.content)["method"]
        if method == "server/discover":
            return httpx.Response(200, json=self._discover)
        if method == "tools/list":
            return httpx.Response(200, json=LIST)
        return self._on_call(request)

    def client(self, headers: Callable[[], dict[str, str]] = dict) -> McpToolClient:
        http = httpx.Client(transport=httpx.MockTransport(self))
        return McpToolClient("http://gateway/mcp/sre-tools", http=http, headers=headers)


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=_result("ok"))


def _result(text: str, is_error: bool = False) -> dict[str, object]:
    content = [{"type": "text", "text": text}]
    return {"jsonrpc": "2.0", "id": 3, "result": {"content": content, "isError": is_error}}


def test_requests_carry_the_envelope_and_headers() -> None:
    fake = Fake()
    fake.client(lambda: {"x-agent-id": "sre-agent"}).call(_call("get_owner", '{"service": "a"}'))
    call = fake.requests[-1]
    body = json.loads(call.content)
    assert body["method"] == "tools/call"
    assert body["params"]["name"] == "get_owner"
    assert body["params"]["arguments"] == {"service": "a"}
    meta = body["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert call.headers["mcp-method"] == "tools/call"
    assert call.headers["mcp-name"] == "get_owner"  # must match the body (the server checks)
    assert call.headers["x-agent-id"] == "sre-agent"
    assert "authorization" not in call.headers  # the agent has no credential to send


def test_discover_and_list_happen_once() -> None:
    fake = Fake()
    client = fake.client()
    for _ in range(3):
        client.call(_call("get_owner", "{}"))
    methods = [json.loads(r.content)["method"] for r in fake.requests]
    assert methods == ["server/discover", "tools/list", "tools/call", "tools/call", "tools/call"]


def test_a_server_without_our_version_is_refused() -> None:
    old = {"jsonrpc": "2.0", "id": 1, "result": {"supportedVersions": ["2025-11-25"]}}
    with pytest.raises(ToolServerError, match="does not support MCP 2026-07-28"):
        Fake(discover=old).client().list_tools()


def test_unknown_tools_and_bad_arguments_never_reach_the_server() -> None:
    fake = Fake()
    client = fake.client()
    for call in (
        _call("restart_app", "{}"),
        _call("get_owner", "not json"),
        _call("get_owner", "[1, 2]"),
    ):
        assert client.call(call).is_error
    assert all(json.loads(r.content)["method"] != "tools/call" for r in fake.requests)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.Response(200, json=_result("down", is_error=True)), "down"),
        (
            httpx.Response(
                200, json={"jsonrpc": "2.0", "id": 3, "error": {"code": -1, "message": "nope"}}
            ),
            "tool server refused the call: nope",
        ),
        (httpx.Response(502, json={"jsonrpc": "2.0", "id": 3}), "tool server returned HTTP 502"),
        (
            httpx.Response(
                200,
                content=b'data: {"jsonrpc":"2.0","id":3,'
                b'"result":{"content":[],"isError":true}}\n\n',
                headers={"content-type": "text/event-stream"},
            ),
            "",
        ),
    ],
)
def test_failures_become_error_results(reply: httpx.Response, expected: str) -> None:
    result = Fake(lambda r: reply).client().call(_call("get_owner", "{}"))
    assert result.is_error
    assert expected in result.content


def test_an_unreachable_server_is_an_error_result_not_an_exception() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    result = Fake(down).client().call(_call("get_owner", "{}"))
    assert result.is_error
    assert "unreachable (ConnectError)" in result.content


def test_non_text_content_is_not_passed_on() -> None:
    reply = {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {"content": [{"type": "image", "data": "AAAA"}], "isError": False},
    }
    result = Fake(lambda r: httpx.Response(200, json=reply)).client().call(_call("get_owner", "{}"))
    assert result.content == "[image content omitted]"


def test_invalid_tool_names_from_the_server_are_refused() -> None:
    bad = {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "has space"}]}}

    def handler(request: httpx.Request) -> httpx.Response:
        method = json.loads(request.content)["method"]
        return httpx.Response(200, json=DISCOVER if method == "server/discover" else bad)

    client = McpToolClient(
        "http://x/mcp", http=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(ToolServerError, match="invalid tool name"):
        client.list_tools()
