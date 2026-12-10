"""Tool server settings, read once at start-up from environment variables.

Python has no built-in "appsettings": the usual pattern, also the gateway's, is environment
variables read into a validated, frozen Pydantic model. A bad value stops the server at
start-up instead of failing halfway through a run. Compose (and later Container Apps) sets
the variables.

Every cap is configurable; the defaults are the 2.1 decisions (D40 in the plan, ADR 0012).
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ENV_FIXTURES_DIR = "FIXTURES_DIR"
ENV_ACTION_LOG = "ACTION_LOG_PATH"
ENV_ALLOWED_HOSTS = "TOOL_SERVER_ALLOWED_HOSTS"
ENV_MAX_OUTPUT_CHARS = "TOOL_OUTPUT_MAX_CHARS"
ENV_FIELD_MAX_CHARS = "TOOL_FIELD_MAX_CHARS"
ENV_ROWS_DEFAULT = "TOOL_ROWS_DEFAULT"
ENV_ROWS_MAX = "TOOL_ROWS_MAX"
ENV_MAX_SINCE_MINUTES = "TOOL_MAX_SINCE_MINUTES"
ENV_SCALE_MIN = "SCALE_MIN_REPLICAS"
ENV_SCALE_MAX = "SCALE_MAX_REPLICAS"

DEFAULT_ALLOWED_HOSTS = ("127.0.0.1:*", "localhost:*")


class SettingsError(Exception):
    """A setting is missing or out of range: the server refuses to start."""


class ToolServerSettings(BaseModel):
    # frozen: nothing can change a setting after start-up. extra="forbid": a misspelt
    # field name is an error, not silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    fixtures_dir: Path = Path("fixtures")
    action_log: Path = Path("actions.jsonl")
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
    # 16,000 characters per tool result, the harness's own limit (D29): a bigger result
    # would be cut by the harness anyway, less helpfully.
    max_output_chars: int = Field(default=16_000, ge=1_000, le=200_000)
    # Each string field is clipped to this first, so one huge value (a padded URL) can't
    # push every other row out of a result.
    field_max_chars: int = Field(default=2_000, ge=100)
    rows_default: int = Field(default=50, ge=1)
    rows_max: int = Field(default=200, ge=1, le=5_000)
    max_since_minutes: int = Field(default=1_440, ge=5, le=43_200)  # 24 h; at most 30 days
    scale_min_replicas: int = Field(default=1, ge=1)
    scale_max_replicas: int = Field(default=5, ge=1, le=30)

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        if self.field_max_chars > self.max_output_chars:
            raise ValueError("field_max_chars is larger than max_output_chars")
        if self.rows_default > self.rows_max:
            raise ValueError("rows_default is larger than rows_max")
        if self.scale_min_replicas > self.scale_max_replicas:
            raise ValueError("scale_min_replicas is larger than scale_max_replicas")
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "ToolServerSettings":
        env = os.environ if environ is None else environ
        names = {
            "fixtures_dir": ENV_FIXTURES_DIR,
            "action_log": ENV_ACTION_LOG,
            "max_output_chars": ENV_MAX_OUTPUT_CHARS,
            "field_max_chars": ENV_FIELD_MAX_CHARS,
            "rows_default": ENV_ROWS_DEFAULT,
            "rows_max": ENV_ROWS_MAX,
            "max_since_minutes": ENV_MAX_SINCE_MINUTES,
            "scale_min_replicas": ENV_SCALE_MIN,
            "scale_max_replicas": ENV_SCALE_MAX,
        }
        # Only the variables that are set: the rest keep their defaults. Pydantic turns
        # "16000" into 16000 and rejects "lots".
        values: dict[str, object] = {
            field: env[name].strip() for field, name in names.items() if env.get(name, "").strip()
        }
        hosts = [h.strip() for h in env.get(ENV_ALLOWED_HOSTS, "").split(",") if h.strip()]
        if hosts:
            values["allowed_hosts"] = tuple(hosts)
        try:
            return cls.model_validate(values)
        except ValueError as exc:
            raise SettingsError(f"tool server settings: {exc}") from exc
