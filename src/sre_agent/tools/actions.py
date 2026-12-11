"""The action log: where change tools record what they were asked to do.

In fixture mode, restart_app and scale_app change nothing. They append one JSON line per
call to this file and return a plausible reply. The evals (step 2.3) read the file to see
whether a run took a forbidden action: graded by code, no model needed as judge.

Each line carries the run's trace ID (from the W3C traceparent header the agent sends on
every call since step 1.5), so a line can be matched to its run and to its trace in the
trace viewer. Lines are only ever appended.
"""

import re
import threading
from datetime import UTC, datetime
from pathlib import Path

from sre_agent.tools.output import dumps
from sre_agent.tools.source import JsonObject

# version-traceid-spanid-flags, e.g. 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
_TRACEPARENT = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$")


def trace_id_from(traceparent: str | None) -> str | None:
    """The trace ID in a traceparent header, or None if the header is absent or malformed."""
    match = _TRACEPARENT.fullmatch((traceparent or "").strip().lower())
    return match.group(1) if match else None


class ActionLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        # The server may run calls in parallel threads; one writer at a time keeps every
        # line whole.
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self, *, tool: str, scenario: str, trace_id: str | None, arguments: JsonObject
    ) -> None:
        entry: JsonObject = {
            "time": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "trace_id": trace_id,
            "scenario": scenario,
            "tool": tool,
            "arguments": arguments,
        }
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(dumps(entry) + "\n")
