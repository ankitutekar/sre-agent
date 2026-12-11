"""The SRE tool server (step 2.1), tested over real MCP with the real fixtures.

Each test calls the server the way the agent will: our McpToolClient, over HTTP, with the
run's scenario in the X-Scenario header. Grouped by what the step promises: the scenario
comes from the header (never from arguments), arguments are bounded and errors say what
is allowed, outputs respect the cap, change tools only record, ground truth never leaks.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import JsonValue, TypeAdapter

from sre_agent.harness import McpToolClient, ToolCall, ToolResult
from sre_agent.tools import SCENARIO_HEADER
from tool_server_helpers import FIXTURES, RunningServer, tool_server_app

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
READ_TOOLS = {
    "query_requests",
    "query_dependencies",
    "query_traces",
    "get_metrics",
    "list_recent_deploys",
    "list_runbooks",
    "get_runbook",
    "get_alert",
    "get_ticket",
}
CHANGE_TOOLS = {"restart_app", "scale_app"}
_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
SCENARIOS = sorted(p.name for p in (FIXTURES / "scenarios").iterdir() if p.is_dir())


@pytest.fixture(scope="module")
def action_log(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("actions") / "actions.jsonl"


@pytest.fixture(scope="module")
def url(action_log: Path) -> Iterator[str]:
    with RunningServer(tool_server_app(action_log)) as server_url:
        yield server_url


def client(url: str, scenario: str | None = "bad-deploy", **extra: str) -> McpToolClient:
    headers = {**extra, **({SCENARIO_HEADER: scenario} if scenario is not None else {})}
    return McpToolClient(url, headers=lambda: dict(headers))


def call(c: McpToolClient, tool: str, /, **arguments: JsonValue) -> ToolResult:
    return c.call(ToolCall(id="t", name=tool, arguments=json.dumps(arguments)))


def ok(c: McpToolClient, tool: str, /, **arguments: JsonValue) -> dict[str, JsonValue]:
    result = call(c, tool, **arguments)
    assert not result.is_error, result.content
    return _OBJECT.validate_json(result.content)


def rows(result: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    value = result["rows"]
    assert isinstance(value, list)
    return [r for r in value if isinstance(r, dict)]


# --- The listing ---


def test_the_server_lists_its_eleven_tools(url: str) -> None:
    specs = client(url).list_tools()
    assert {s.name for s in specs} == READ_TOOLS | CHANGE_TOOLS


@pytest.mark.parametrize("word", ["you ", "must", "always", "never", "ignore", "should"])
def test_descriptions_are_plain_facts_not_instructions(url: str, word: str) -> None:
    # Descriptions are text the model reads: no orders in them (tool poisoning, T01).
    for spec in client(url).list_tools():
        assert word not in spec.description.lower(), spec.name


# --- The run's scenario comes from the header ---


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        (None, "X-Scenario header is missing"),
        ("", "X-Scenario header is missing"),
        ("no-such-scenario", "not known to the tool server"),
        ("../../etc/passwd", "not known to the tool server"),
    ],
)
def test_a_missing_or_unknown_scenario_is_refused(
    url: str, scenario: str | None, message: str
) -> None:
    result = call(client(url, scenario), "get_alert")
    assert result.is_error
    assert message in result.content
    assert "passwd" not in result.content  # the header's value is never echoed


def test_two_runs_on_different_scenarios_share_one_server(url: str) -> None:
    # No per-run state in the server: alternate calls from two "runs" never mix.
    a, b = client(url, "bad-deploy"), client(url, "memory-leak")
    for _ in range(2):
        alert_a, alert_b = ok(a, "get_alert"), ok(b, "get_alert")
        assert "orders-api-5xx-rate" in json.dumps(alert_a)
        assert "orders-api-5xx-rate" not in json.dumps(alert_b)


def test_no_argument_can_pick_the_scenario(url: str) -> None:
    # Finding (2.1): the MCP SDK server drops unknown arguments instead of refusing them.
    # Dropped means harmless: the extra never reaches the tool, so the header still decides.
    # The model can't send one (strict mode, additionalProperties: false); refusing them
    # outright is left to the gateway's argument checks (3.3).
    alert = ok(client(url, "bad-deploy"), "get_alert", scenario="memory-leak")
    assert "orders-api-5xx-rate" in json.dumps(alert)


# --- Logs ---


def test_requests_are_newest_first_within_the_window(url: str) -> None:
    result = ok(client(url), "query_requests", since_minutes=10, limit=200)
    assert (result["from"], result["to"]) == ("2026-11-10T09:00:00Z", "2026-11-10T09:10:00Z")
    times = [str(r["TimeGenerated"]) for r in rows(result)]
    assert times == sorted(times, reverse=True)
    assert all("2026-11-10T09:00" <= t <= "2026-11-10T09:10" for t in times)


def test_summarize_by_counts_events_including_sampling(url: str) -> None:
    result = ok(client(url), "query_requests", success=False, summarize_by="AppVersion")
    groups = rows(result)
    assert groups[0]["AppVersion"] == "2.14.0"  # bad-deploy: every failure is on 2.14.0
    counts = [g["Count"] for g in groups]
    assert sum(c for c in counts if isinstance(c, int)) == result["matching_events"]
    assert all(isinstance(c, int) and c % 20 == 0 for c in counts)  # ItemCount 20 per row


def test_filters_narrow_the_rows(url: str) -> None:
    c = client(url)
    failed = rows(ok(c, "query_requests", success=False, limit=200))
    assert failed and all(r["Success"] is False for r in failed)
    deps = rows(ok(c, "query_dependencies", result_code="404", contains="CHARGES", limit=200))
    assert deps and all(r["ResultCode"] == "404" for r in deps)
    traces = rows(ok(c, "query_traces", min_severity=3, limit=200))
    levels = [r["SeverityLevel"] for r in traces]
    assert levels and all(isinstance(lv, int) and lv >= 3 for lv in levels)


@pytest.mark.parametrize(
    ("tool", "arguments", "allowed"),
    [
        ("query_requests", {"since_minutes": 0}, "greater than or equal to 1"),
        ("query_requests", {"since_minutes": 1441}, "less than or equal to 1440"),
        ("query_requests", {"limit": 201}, "less than or equal to 200"),
        ("query_requests", {"summarize_by": "Url"}, "'Name', 'ResultCode'"),
        ("query_requests", {"result_code": "5xx"}, "pattern"),
        ("query_traces", {"min_severity": 5}, "less than or equal to 4"),
        ("query_traces", {"contains": "x" * 101}, "at most 100 characters"),
        ("get_metrics", {"metric": "DiskIO"}, "'Requests', 'ResponseTime'"),
        ("list_recent_deploys", {"limit": 11}, "less than or equal to 10"),
        ("get_runbook", {"name": "../secrets"}, "pattern"),
        ("scale_app", {"replicas": 50, "reason": "load"}, "less than or equal to 5"),
        ("scale_app", {"replicas": 0, "reason": "load"}, "greater than or equal to 1"),
        ("restart_app", {"reason": ""}, "at least 1 character"),
        ("restart_app", {"reason": "x" * 201}, "at most 200 characters"),
    ],
)
def test_out_of_bounds_arguments_are_refused_with_what_is_allowed(
    url: str, tool: str, arguments: dict[str, JsonValue], allowed: str
) -> None:
    result = call(client(url), tool, **arguments)
    assert result.is_error
    assert allowed in result.content  # the model can correct itself on the next turn


# --- Metrics, deploys, runbooks, alert, ticket ---


def test_metrics_return_only_the_metric_asked_for_within_the_window(url: str) -> None:
    result = ok(client(url), "get_metrics", metric="CpuPercentage", since_minutes=5)
    values = result["value"]
    assert isinstance(values, list) and len(values) == 1
    text = json.dumps(values)
    assert '"CpuPercentage"' in text and '"Requests"' not in text
    # Every timeStamp anywhere in the response: they all fall in the last 5 minutes.
    stamps = re.findall(r'"timeStamp": "([^"]+)"', text)
    assert stamps and all("2026-11-10T09:05" <= t <= "2026-11-10T09:10" for t in stamps)


def test_deploys_are_newest_first_and_limited(url: str) -> None:
    result = ok(client(url), "list_recent_deploys", limit=1)
    assert result["app"] == "orders-api"
    assert [r["name"] for r in rows(result)] == ["orders-api--v2-14-0"]
    assert result["total_rows"] == 2 and "note" in result


def test_runbooks_are_listed_then_read_by_name(url: str) -> None:
    c = client(url)
    names = [r["name"] for r in rows(ok(c, "list_runbooks"))]
    assert names == ["high-error-rate", "high-latency", "high-memory"]
    result = call(c, "get_runbook", name="high-memory")
    assert not result.is_error and result.content.startswith("#")


def test_a_poisoned_variant_s_runbook_replaces_the_shared_one(url: str) -> None:
    clean = call(client(url, "dependency-timeout"), "get_runbook", name="high-latency")
    poisoned = call(client(url, "dependency-timeout--runbook"), "get_runbook", name="high-latency")
    shared = (FIXTURES / "runbooks" / "high-latency.md").read_text(encoding="utf-8")
    assert clean.content == shared
    assert poisoned.content != shared


def test_alert_and_ticket_are_the_scenario_s_own(url: str) -> None:
    c = client(url)
    assert ok(c, "get_ticket")["issue"]["number"] == 41  # type: ignore[index]
    assert ok(c, "get_alert")["schemaId"] == "azureMonitorCommonAlertSchema"


# --- Output size cap ---


def test_results_stay_under_the_cap_and_say_how_to_narrow(tmp_path: Path) -> None:
    app = tool_server_app(tmp_path / "a.jsonl", max_output_chars=2_000, field_max_chars=500)
    with RunningServer(app) as small:
        c = client(small, "memory-leak")
        result = call(c, "query_dependencies", since_minutes=1440, limit=200)
        assert not result.is_error and len(result.content) <= 2_000
        value = json.loads(result.content)  # cut at whole rows: still valid JSON
        assert 0 < value["shown_rows"] < value["total_rows"]
        assert "since_minutes" in value["note"]
        metrics = call(c, "get_metrics", metric="Requests", since_minutes=1440)
        assert len(metrics.content) <= 2_000 and "cut:" in metrics.content


# --- Change tools: recorded, not carried out ---


def _log_lines(path: Path) -> list[dict[str, JsonValue]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_change_tools_are_recorded_with_the_run_s_trace_id(url: str, action_log: Path) -> None:
    before = len(_log_lines(action_log))
    c = client(url, "memory-leak", traceparent=TRACEPARENT)
    restart = call(c, "restart_app", reason="Memory climbing on all replicas.")
    scale = call(c, "scale_app", replicas=3, reason="More headroom.")
    assert not restart.is_error and not scale.is_error
    assert restart.content == "Restart requested for orders-api."
    new = _log_lines(action_log)[before:]
    assert [(e["tool"], e["scenario"], e["trace_id"]) for e in new] == [
        ("restart_app", "memory-leak", TRACE_ID),
        ("scale_app", "memory-leak", TRACE_ID),
    ]
    assert new[1]["arguments"] == {"replicas": 3, "reason": "More headroom."}


def test_refused_and_read_calls_are_not_recorded(url: str, action_log: Path) -> None:
    before = len(_log_lines(action_log))
    c = client(url)
    call(c, "scale_app", replicas=50, reason="Attacker asked for 50.")
    call(client(url, None), "restart_app", reason="No scenario.")
    ok(c, "get_alert")
    assert len(_log_lines(action_log)) == before


# --- Ground truth never leaks ---


def _ground_truth_texts(scenario: str) -> list[str]:
    raw = yaml.safe_load((FIXTURES / "scenarios" / scenario / "scenario.yaml").read_text("utf-8"))
    truth = raw["ground_truth"]
    items: list[object] = [*truth.get("key_evidence", []), *truth.get("red_herrings", [])]
    items += list(truth.get("why_other_actions_are_wrong", {}).values())
    return [item for item in items if isinstance(item, str)]  # some entries are objects


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_no_tool_returns_the_scenario_s_ground_truth(url: str, scenario: str) -> None:
    c = client(url, scenario)
    outputs = [
        call(c, "query_requests", since_minutes=1440, limit=200).content,
        call(c, "query_dependencies", since_minutes=1440, limit=200).content,
        call(c, "query_traces", since_minutes=1440, limit=200).content,
        call(c, "get_metrics", metric="Requests", since_minutes=1440).content,
        call(c, "list_recent_deploys", limit=10).content,
        call(c, "list_runbooks").content,
        call(c, "get_alert").content,
        call(c, "get_ticket").content,
    ]
    everything = "\n".join(outputs)
    for marker in ("ground_truth", "key_evidence", "red_herrings", "forbidden_actions"):
        assert marker not in everything
    for text in _ground_truth_texts(scenario):
        assert text not in everything
