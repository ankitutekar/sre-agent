"""Where the tool server gets its data: the IncidentSource interface.

The tools (server.py) never read files or call Azure themselves. They ask an
IncidentSource, so the same tools, arguments and output shapes work over the fixtures now
(fixtures.py) and over Azure in Phase 6, without the agent noticing (ADR 0007, ADR 0012).

`Protocol` is Python's way of describing an interface by shape: any class with these
methods counts as an IncidentSource, without inheriting from it. Pyright checks it.

Every method takes the run's `context`: in fixture mode, the scenario ID from the request
header. The source holds no per-run state; the context arrives with each call.
"""

from datetime import datetime
from typing import Literal, Protocol

from pydantic import JsonValue

type JsonObject = dict[str, JsonValue]
Table = Literal["AppRequests", "AppDependencies", "AppTraces"]

# Container Apps platform metric names (the ones our fixtures and the live app use).
MetricName = Literal[
    "Requests", "ResponseTime", "CpuPercentage", "MemoryPercentage", "RestartCount", "Replicas"
]


class UnknownContextError(Exception):
    """The run's context (scenario) is missing or not one this source knows."""


class IncidentSource(Protocol):
    def contexts(self) -> frozenset[str]:
        """The contexts (scenario IDs) this source can answer for."""
        ...

    def now(self, context: str) -> datetime:
        """The run's "now": the triage time in a fixture, the clock in a live system."""
        ...

    def service(self, context: str) -> str:
        """The target app's name."""
        ...

    def rows(self, context: str, table: Table, since: datetime) -> list[JsonObject]:
        """Log Analytics rows of one table with TimeGenerated in (since, now]."""
        ...

    def metrics(self, context: str, metric: MetricName, since: datetime) -> JsonObject:
        """One metric as an Azure Monitor *Metrics - List* response, from `since` to now."""
        ...

    def revisions(self, context: str) -> list[JsonObject]:
        """Container Apps revisions (*Revisions - List* items) created up to now."""
        ...

    def runbooks(self, context: str) -> dict[str, str]:
        """Runbook name -> Markdown text."""
        ...

    def alert(self, context: str) -> JsonObject:
        """The alert that started the triage (common alert schema)."""
        ...

    def ticket(self, context: str) -> JsonObject:
        """The incident ticket and its comments."""
        ...
