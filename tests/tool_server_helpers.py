"""Test helpers: the real SRE tool server on a free local port, in a background thread.

Used by the tool server's own tests and by the MCP client's contract tests: if either side
gets the 2026-07-28 protocol wrong, the real MCP SDK server says so.
"""

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import uvicorn
from starlette.applications import Starlette

from sre_agent.tools import ActionLog, FixtureSource, ToolServerSettings, build_app

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_SOURCE = FixtureSource(FIXTURES)  # loaded once for the whole test session (read-only)


def tool_server_app(
    action_log: Path, *, allowed_hosts: Sequence[str] = ("127.0.0.1:*",), **settings: int
) -> Starlette:
    """The real tool server over the real fixtures; `settings` overrides caps for a test."""
    config = ToolServerSettings(
        fixtures_dir=FIXTURES,
        action_log=action_log,
        allowed_hosts=tuple(allowed_hosts),
        **settings,  # pyright: ignore[reportArgumentType]
    )
    return build_app(config, _SOURCE, ActionLog(action_log))


class RunningServer:
    """A uvicorn server in a background thread, on a free port. Use with `with`."""

    def __init__(self, app: Starlette) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("tool server did not start")
            time.sleep(0.02)
        port = self._server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}/mcp"

    def __exit__(self, *exc: object) -> None:
        self._server.should_exit = True
        self._thread.join(10)
