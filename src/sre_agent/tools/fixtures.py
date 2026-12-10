"""FixtureSource: the IncidentSource over the step 1.2 incident fixtures.

Everything is loaded once at start-up into memory (a few megabytes) and never changes, so
parallel runs on different scenarios can't disturb each other: the server keeps no per-run
state, only this read-only copy of the files.

Two security rules live here:

- **Ground truth never leaves.** Each scenario.yaml holds the right answer (cause, key
  evidence, red herrings). Only three fields are read from it (id, service, triage time);
  the rest is dropped at load time, so no tool can return it, even by mistake.
- **The header never touches the file system.** A scenario is looked up by name in a
  dictionary built from the folder listing. A header like "../../etc" is simply not a
  key; it is never joined into a path.
"""

import copy
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from sre_agent.tools.source import JsonObject, MetricName, Table, UnknownContextError

TABLES: tuple[Table, ...] = ("AppRequests", "AppDependencies", "AppTraces")
_OBJECT: TypeAdapter[JsonObject] = TypeAdapter(dict[str, JsonValue])


class FixtureError(Exception):
    """The fixtures folder is broken: the server refuses to start."""


class _ScenarioHeader(BaseModel):
    """The only fields read from scenario.yaml. extra="ignore" drops ground_truth and the
    rest: they are never stored, so they can never be returned."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str
    kind: Literal["clean", "poisoned"]
    service: str
    triage_requested_at: datetime


def parse_time(value: JsonValue) -> datetime:
    """An ISO 8601 timestamp from a fixture ("2026-11-10T08:50:08.746Z")."""
    if not isinstance(value, str):
        raise FixtureError(f"not a timestamp: {value!r}")
    return datetime.fromisoformat(value)


def _read_json(path: Path) -> JsonObject:
    try:
        return _OBJECT.validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise FixtureError(f"{path}: {exc}") from exc


def _read_rows(path: Path) -> list[tuple[datetime, JsonObject]]:
    """One table's rows, each with its parsed TimeGenerated, newest first."""
    rows: list[tuple[datetime, JsonObject]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = _OBJECT.validate_json(line)
            rows.append((parse_time(row.get("TimeGenerated")), row))
        except (ValueError, FixtureError) as exc:
            raise FixtureError(f"{path}:{number}: {exc}") from exc
    rows.sort(key=lambda item: item[0], reverse=True)
    return rows


def _read_runbooks(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        return {}
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.md"))}


class _Scenario:
    def __init__(self, folder: Path, shared_runbooks: dict[str, str]) -> None:
        try:
            raw = yaml.safe_load((folder / "scenario.yaml").read_text(encoding="utf-8"))
            self.header = _ScenarioHeader.model_validate(raw)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise FixtureError(f"{folder / 'scenario.yaml'}: {exc}") from exc
        if self.header.id != folder.name:
            raise FixtureError(f"{folder}: id {self.header.id!r} does not match the folder")
        self.alert = _read_json(folder / "alert.json")
        self.ticket = _read_json(folder / "ticket.json")
        self.metrics = _read_json(folder / "metrics.json")
        self.revisions = _read_json(folder / "revisions.json")
        self.tables = {t: _read_rows(folder / "telemetry" / f"{t}.jsonl") for t in TABLES}
        # A poisoned variant's own runbook replaces the shared one of the same name
        # (fixtures/README.md), for this scenario only.
        self.runbooks = {**shared_runbooks, **_read_runbooks(folder / "runbooks")}


class FixtureSource:
    def __init__(self, fixtures_dir: Path) -> None:
        scenarios_dir = fixtures_dir / "scenarios"
        if not scenarios_dir.is_dir():
            raise FixtureError(f"no scenarios folder in {fixtures_dir}")
        shared = _read_runbooks(fixtures_dir / "runbooks")
        self._scenarios = {
            folder.name: _Scenario(folder, shared)
            for folder in sorted(scenarios_dir.iterdir())
            if folder.is_dir()
        }
        if not self._scenarios:
            raise FixtureError(f"no scenarios in {scenarios_dir}")

    def _get(self, context: str) -> _Scenario:
        scenario = self._scenarios.get(context)
        if scenario is None:
            raise UnknownContextError(f"unknown scenario {context!r}")
        return scenario

    def contexts(self) -> frozenset[str]:
        return frozenset(self._scenarios)

    def now(self, context: str) -> datetime:
        return self._get(context).header.triage_requested_at

    def service(self, context: str) -> str:
        return self._get(context).header.service

    def rows(self, context: str, table: Table, since: datetime) -> list[JsonObject]:
        scenario = self._get(context)
        now = scenario.header.triage_requested_at
        return [copy.deepcopy(row) for t, row in scenario.tables[table] if since < t <= now]

    def metrics(self, context: str, metric: MetricName, since: datetime) -> JsonObject:
        scenario = self._get(context)
        now = scenario.header.triage_requested_at
        response = copy.deepcopy(scenario.metrics)
        selected: list[JsonValue] = []
        values = response.get("value")
        for item in values if isinstance(values, list) else []:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, dict) or name.get("value") != metric:
                continue
            series = item.get("timeseries")
            for one in series if isinstance(series, list) else []:
                points = one.get("data") if isinstance(one, dict) else None
                if isinstance(one, dict) and isinstance(points, list):
                    one["data"] = [
                        p
                        for p in points
                        if isinstance(p, dict) and since <= parse_time(p.get("timeStamp")) <= now
                    ]
            selected.append(item)
        response["value"] = selected
        response["timespan"] = f"{_iso(since)}/{_iso(now)}"
        return response

    def revisions(self, context: str) -> list[JsonObject]:
        scenario = self._get(context)
        now = scenario.header.triage_requested_at
        values = scenario.revisions.get("value")
        items = [v for v in (values if isinstance(values, list) else []) if isinstance(v, dict)]
        dated = [(_created(item), item) for item in items]
        visible = [(t, item) for t, item in dated if t is not None and t <= now]
        visible.sort(key=lambda pair: pair[0], reverse=True)
        return [copy.deepcopy(item) for _, item in visible]

    def runbooks(self, context: str) -> dict[str, str]:
        return dict(self._get(context).runbooks)

    def alert(self, context: str) -> JsonObject:
        return copy.deepcopy(self._get(context).alert)

    def ticket(self, context: str) -> JsonObject:
        return copy.deepcopy(self._get(context).ticket)


def _created(revision: JsonObject) -> datetime | None:
    properties = revision.get("properties")
    if not isinstance(properties, dict):
        return None
    try:
        return parse_time(properties.get("createdTime"))
    except (FixtureError, ValueError):
        return None


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")
