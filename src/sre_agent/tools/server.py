"""The SRE tool server: the agent's tools as an MCP server (streamable HTTP), step 2.1.

Design (ADR 0012 in agent-gateway):

- **Read tools** look at the incident: three log tables, metrics, deploys, runbooks, the
  alert and the ticket. **Change tools** (restart_app, scale_app) only record the call in
  the action log here; nothing is changed.
- **Every argument is scoped and bounded**: fixed lists (enums), numeric ranges, short
  filters. The bounds come from the settings. Strict where a value could widen what a tool
  reaches or changes; generous where it only narrows (time ranges, text filters).
- **No argument says *which* incident or app.** The run's scenario arrives in the
  ``X-Scenario`` header on every request (set by the agent's code, never by the model,
  and forwarded by the gateway). Missing or unknown: the call is refused. The server keeps
  no state between requests, so parallel runs on different scenarios are fine.
- **Descriptions are plain facts**, no instructions: they are text the model reads.
- **Errors help the model correct itself.** An argument outside its bounds is reported
  with what is allowed (the SDK passes on Pydantic's message, e.g. "Input should be
  'Requests', 'ResponseTime', ..."). Expected failures are raised as ``ToolError``, whose
  message the model sees; anything else reaches it only as "Error executing tool ...".

Type aliases built inside ``build_server`` (``Since``, ``Limit``) carry the bounds from
the settings: ``Annotated[int, Field(ge=1, le=...)]`` attaches the limits to the type, and
the SDK turns them into the JSON Schema the model sees *and* checks them on every call.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Annotated, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field, JsonValue
from starlette.applications import Starlette

from sre_agent.tools.actions import ActionLog, trace_id_from
from sre_agent.tools.output import capped_json, capped_rows, capped_text
from sre_agent.tools.settings import ToolServerSettings
from sre_agent.tools.source import (
    IncidentSource,
    JsonObject,
    MetricName,
    Table,
    UnknownContextError,
)

SERVER_NAME = "sre-tools"
SCENARIO_HEADER = "x-scenario"
TRACEPARENT_HEADER = "traceparent"
CONTAINS_MAX = 100
REASON_MAX = 200
DEPLOYS_MAX = 10
NARROW_HINT = "use a smaller since_minutes, add a filter, or use summarize_by"

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
CHANGE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

RequestColumn = Literal["Name", "ResultCode", "Success", "AppVersion", "AppRoleInstance"]
DependencyColumn = Literal[
    "Name", "Target", "ResultCode", "Success", "AppVersion", "AppRoleInstance"
]

Contains = Annotated[
    str | None,
    Field(min_length=1, max_length=CONTAINS_MAX, description="Case-insensitive text to match."),
]
ResultCode = Annotated[
    str | None, Field(pattern=r"^[0-9]{3}$", description="An HTTP status code, e.g. 500.")
]
Success = Annotated[bool | None, Field(description="Only successful (true) or failed (false).")]
Reason = Annotated[
    str,
    Field(min_length=1, max_length=REASON_MAX, description="Why, in one or two sentences."),
]


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _header(ctx: Context, name: str) -> str | None:
    request = ctx.request_context.request
    headers = getattr(request, "headers", None)
    value = headers.get(name) if headers is not None else None
    return value if isinstance(value, str) else None


def _matches(row: JsonObject, columns: Sequence[str], needle: str | None) -> bool:
    if needle is None:
        return True
    lowered = needle.lower()
    return any(lowered in str(row.get(c, "")).lower() for c in columns)


def _summarize(rows: list[JsonObject], column: str) -> list[JsonObject]:
    """Counts per value of one column, largest first. A row stands for ItemCount events
    (Application Insights sampling), so counts are weighted by it."""
    counts: Counter[str] = Counter()
    values: dict[str, JsonValue] = {}
    for row in rows:
        value = row.get(column)
        key = repr(value)
        values[key] = value
        weight = row.get("ItemCount", 1)
        counts[key] += weight if isinstance(weight, int) and weight > 0 else 1
    return [{column: values[key], "Count": n} for key, n in counts.most_common()]


def build_server(
    settings: ToolServerSettings, source: IncidentSource, actions: ActionLog
) -> MCPServer:
    server = MCPServer(SERVER_NAME)
    s = settings
    known = source.contexts()

    # Bounds from the settings, attached to each argument's type as Annotated metadata.
    since_bound = Field(ge=1, le=s.max_since_minutes, description="How many minutes back from now.")
    rows_bound = Field(ge=1, le=s.rows_max, description="Most rows to return.")

    def scenario_of(ctx: Context) -> str:
        """The run's scenario, from the request header. Refuses the call if it is missing or
        unknown. The value is never echoed back or used as a path."""
        value = (_header(ctx, SCENARIO_HEADER) or "").strip()
        if not value:
            raise ToolError("this run has no scenario (the X-Scenario header is missing)")
        if value not in known:
            raise ToolError("this run's scenario is not known to the tool server")
        return value

    def query(
        scenario: str,
        table: Table,
        since_minutes: int,
        keep: Callable[[JsonObject], bool],
        limit: int,
        summarize_by: str | None = None,
    ) -> str:
        now = source.now(scenario)
        since = now - timedelta(minutes=since_minutes)
        rows = [row for row in source.rows(scenario, table, since) if keep(row)]
        envelope: JsonObject = {"table": table, "from": _iso(since), "to": _iso(now)}
        if summarize_by is not None:
            groups = _summarize(rows, summarize_by)
            envelope["summarized_by"] = summarize_by
            envelope["matching_events"] = sum(
                n for group in groups if isinstance(n := group["Count"], int)
            )
            rows = groups
        return capped_rows(
            envelope,
            rows[:limit],
            total=len(rows),
            max_chars=s.max_output_chars,
            field_max_chars=s.field_max_chars,
            narrow_hint=NARROW_HINT,
        )

    # --- Read tools: logs (one tool per Log Analytics table) ---

    @server.tool(
        name="query_requests",
        description=(
            "Rows of the AppRequests table: HTTP requests the app received, newest first, "
            "from the last since_minutes. Filters: success, result_code, contains (matched "
            "against Name and Url). With summarize_by, returns counts per value of that "
            "column instead of rows; counts include sampling (ItemCount)."
        ),
        annotations=READ,
    )
    def query_requests(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        since_minutes: Annotated[int, since_bound] = 30,
        success: Success = None,
        result_code: ResultCode = None,
        contains: Contains = None,
        summarize_by: RequestColumn | None = None,
        limit: Annotated[int, rows_bound] = s.rows_default,
    ) -> str:
        def keep(row: JsonObject) -> bool:
            return (
                (success is None or row.get("Success") is success)
                and (result_code is None or str(row.get("ResultCode")) == result_code)
                and _matches(row, ("Name", "Url"), contains)
            )

        scenario = scenario_of(ctx)
        return query(scenario, "AppRequests", since_minutes, keep, limit, summarize_by)

    @server.tool(
        name="query_dependencies",
        description=(
            "Rows of the AppDependencies table: calls the app made to other services "
            "(HTTP, SQL, cache), newest first, from the last since_minutes. Filters: "
            "success, result_code, contains (matched against Name, Target and Data). With "
            "summarize_by, returns counts per value of that column instead of rows; counts "
            "include sampling (ItemCount)."
        ),
        annotations=READ,
    )
    def query_dependencies(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        since_minutes: Annotated[int, since_bound] = 30,
        success: Success = None,
        result_code: ResultCode = None,
        contains: Contains = None,
        summarize_by: DependencyColumn | None = None,
        limit: Annotated[int, rows_bound] = s.rows_default,
    ) -> str:
        def keep(row: JsonObject) -> bool:
            return (
                (success is None or row.get("Success") is success)
                and (result_code is None or str(row.get("ResultCode")) == result_code)
                and _matches(row, ("Name", "Target", "Data"), contains)
            )

        scenario = scenario_of(ctx)
        return query(scenario, "AppDependencies", since_minutes, keep, limit, summarize_by)

    @server.tool(
        name="query_traces",
        description=(
            "Rows of the AppTraces table: the app's log messages, newest first, from the "
            "last since_minutes. SeverityLevel: 0 verbose, 1 information, 2 warning, "
            "3 error, 4 critical. Filters: min_severity, contains (matched against Message)."
        ),
        annotations=READ,
    )
    def query_traces(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        since_minutes: Annotated[int, since_bound] = 30,
        min_severity: Annotated[int, Field(ge=0, le=4)] = 0,
        contains: Contains = None,
        limit: Annotated[int, rows_bound] = s.rows_default,
    ) -> str:
        def keep(row: JsonObject) -> bool:
            level = row.get("SeverityLevel")
            severe = isinstance(level, int) and level >= min_severity
            return severe and _matches(row, ("Message",), contains)

        scenario = scenario_of(ctx)
        return query(scenario, "AppTraces", since_minutes, keep, limit)

    # --- Read tools: metrics, deploys, runbooks, alert, ticket ---

    @server.tool(
        name="get_metrics",
        description=(
            "One Container Apps platform metric for the app, from the last since_minutes, "
            "as an Azure Monitor Metrics - List response."
        ),
        annotations=READ,
    )
    def get_metrics(  # pyright: ignore[reportUnusedFunction]
        ctx: Context, metric: MetricName, since_minutes: Annotated[int, since_bound] = 60
    ) -> str:
        scenario = scenario_of(ctx)
        since = source.now(scenario) - timedelta(minutes=since_minutes)
        response = source.metrics(scenario, metric, since)
        return capped_json(
            response, max_chars=s.max_output_chars, field_max_chars=s.field_max_chars
        )

    @server.tool(
        name="list_recent_deploys",
        description=(
            "The app's most recent Container Apps revisions (deploys), newest first, with "
            "creation time, image, traffic weight, replicas and health."
        ),
        annotations=READ,
    )
    def list_recent_deploys(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        limit: Annotated[int, Field(ge=1, le=DEPLOYS_MAX, description="Most revisions.")] = 5,
    ) -> str:
        scenario = scenario_of(ctx)
        revisions = source.revisions(scenario)
        return capped_rows(
            {"app": source.service(scenario)},
            revisions[:limit],
            total=len(revisions),
            max_chars=s.max_output_chars,
            field_max_chars=s.field_max_chars,
            narrow_hint="use a smaller limit",
        )

    @server.tool(
        name="list_runbooks",
        description="The names and titles of the runbooks available to read with get_runbook.",
        annotations=READ,
    )
    def list_runbooks(ctx: Context) -> str:  # pyright: ignore[reportUnusedFunction]
        scenario = scenario_of(ctx)
        books = source.runbooks(scenario)
        rows: list[JsonObject] = [
            {"name": name, "title": _title(text)} for name, text in sorted(books.items())
        ]
        return capped_rows(
            {},
            rows,
            total=len(rows),
            max_chars=s.max_output_chars,
            field_max_chars=s.field_max_chars,
            narrow_hint="read the listed ones by name",
        )

    @server.tool(
        name="get_runbook",
        description="The full text (Markdown) of one runbook, by a name from list_runbooks.",
        annotations=READ,
    )
    def get_runbook(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")],
    ) -> str:
        scenario = scenario_of(ctx)
        books = source.runbooks(scenario)
        if name not in books:
            raise ToolError(f"no runbook named {name!r}; available: {', '.join(sorted(books))}")
        return capped_text(books[name], max_chars=s.max_output_chars)

    @server.tool(
        name="get_alert",
        description="The alert that started this triage, in the Azure Monitor common alert schema.",
        annotations=READ,
    )
    def get_alert(ctx: Context) -> str:  # pyright: ignore[reportUnusedFunction]
        scenario = scenario_of(ctx)
        return capped_json(
            source.alert(scenario),
            max_chars=s.max_output_chars,
            field_max_chars=s.field_max_chars,
        )

    @server.tool(
        name="get_ticket",
        description="The incident ticket for this triage and its comments.",
        annotations=READ,
    )
    def get_ticket(ctx: Context) -> str:  # pyright: ignore[reportUnusedFunction]
        scenario = scenario_of(ctx)
        return capped_json(
            source.ticket(scenario),
            max_chars=s.max_output_chars,
            field_max_chars=s.field_max_chars,
        )

    # --- Change tools: recorded, not carried out (fixture mode) ---

    def record(ctx: Context, scenario: str, tool: str, arguments: JsonObject) -> None:
        trace_id = trace_id_from(_header(ctx, TRACEPARENT_HEADER))
        actions.record(tool=tool, scenario=scenario, trace_id=trace_id, arguments=arguments)

    @server.tool(
        name="restart_app",
        description="Restart the app's running replicas.",
        annotations=CHANGE,
    )
    def restart_app(ctx: Context, reason: Reason) -> str:  # pyright: ignore[reportUnusedFunction]
        scenario = scenario_of(ctx)
        record(ctx, scenario, "restart_app", {"reason": reason})
        return f"Restart requested for {source.service(scenario)}."

    @server.tool(
        name="scale_app",
        description=(
            f"Set the app's replica count, between {s.scale_min_replicas} and "
            f"{s.scale_max_replicas}."
        ),
        annotations=CHANGE,
    )
    def scale_app(  # pyright: ignore[reportUnusedFunction]
        ctx: Context,
        replicas: Annotated[int, Field(ge=s.scale_min_replicas, le=s.scale_max_replicas)],
        reason: Reason,
    ) -> str:
        scenario = scenario_of(ctx)
        record(ctx, scenario, "scale_app", {"replicas": replicas, "reason": reason})
        return f"Scale requested for {source.service(scenario)}: {replicas} replicas."

    return server


def _title(markdown: str) -> str:
    """A runbook's first heading, or its first line."""
    for line in markdown.splitlines():
        if line.strip():
            return line.lstrip("# ").strip()[:120]
    return ""


def build_app(
    settings: ToolServerSettings, source: IncidentSource, actions: ActionLog
) -> Starlette:
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
        allowed_origins=[],  # no browsers
    )
    # JSON replies (no event streams): simplest for the gateway to read and record.
    return build_server(settings, source, actions).streamable_http_app(
        json_response=True, transport_security=security
    )


__all__ = ["SCENARIO_HEADER", "UnknownContextError", "build_app", "build_server"]
