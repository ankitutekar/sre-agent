"""Run the SRE tool server: ``uv run python -m sre_agent.tools --port 8000``.

Settings come from environment variables (see settings.py). It refuses to start if a
setting is out of range or the fixtures folder is broken: better to fail at start-up than
halfway through a run.
"""

import argparse
import sys

import uvicorn

from sre_agent.tools.actions import ActionLog
from sre_agent.tools.fixtures import FixtureError, FixtureSource
from sre_agent.tools.server import build_app
from sre_agent.tools.settings import SettingsError, ToolServerSettings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The SRE tool server (MCP, fixture mode).")
    # Loopback by default; Compose passes --host 0.0.0.0 so the gateway can reach it, and
    # only the gateway shares its network.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        settings = ToolServerSettings.from_env()
        source = FixtureSource(settings.fixtures_dir)
    except (SettingsError, FixtureError) as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return 2
    print(
        f"sre-tools: {len(source.contexts())} scenarios from {settings.fixtures_dir}; "
        f"action log {settings.action_log}",
        file=sys.stderr,
    )
    app = build_app(settings, source, ActionLog(settings.action_log))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
