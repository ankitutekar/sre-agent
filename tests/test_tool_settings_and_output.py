"""Tool server settings (environment variables, checked at start-up) and output shaping."""

import json
from pathlib import Path

import pytest

from sre_agent.tools import FixtureError, FixtureSource, SettingsError, ToolServerSettings
from sre_agent.tools.output import capped_rows, capped_text, clip_strings
from sre_agent.tools.settings import DEFAULT_ALLOWED_HOSTS
from sre_agent.tools.source import JsonObject

# --- Settings ---


def test_defaults_are_the_2_1_decisions() -> None:
    s = ToolServerSettings.from_env({})
    assert (s.max_output_chars, s.rows_default, s.rows_max) == (16_000, 50, 200)
    assert (s.max_since_minutes, s.scale_min_replicas, s.scale_max_replicas) == (1_440, 1, 5)
    assert s.allowed_hosts == DEFAULT_ALLOWED_HOSTS


def test_every_cap_can_be_set_from_the_environment() -> None:
    s = ToolServerSettings.from_env(
        {
            "TOOL_OUTPUT_MAX_CHARS": "8000",
            "TOOL_FIELD_MAX_CHARS": "500",
            "TOOL_ROWS_DEFAULT": "20",
            "TOOL_ROWS_MAX": "100",
            "TOOL_MAX_SINCE_MINUTES": "120",
            "SCALE_MIN_REPLICAS": "2",
            "SCALE_MAX_REPLICAS": "4",
            "FIXTURES_DIR": "/fixtures",
            "ACTION_LOG_PATH": "/actions/actions.jsonl",
            "TOOL_SERVER_ALLOWED_HOSTS": "sre-tools:*, localhost:*",
        }
    )
    assert (s.max_output_chars, s.field_max_chars, s.rows_default, s.rows_max) == (
        8_000,
        500,
        20,
        100,
    )
    assert (s.max_since_minutes, s.scale_min_replicas, s.scale_max_replicas) == (120, 2, 4)
    assert s.fixtures_dir == Path("/fixtures")
    assert s.allowed_hosts == ("sre-tools:*", "localhost:*")


@pytest.mark.parametrize(
    "env",
    [
        {"TOOL_OUTPUT_MAX_CHARS": "lots"},
        {"TOOL_OUTPUT_MAX_CHARS": "10"},
        {"TOOL_ROWS_DEFAULT": "300"},  # larger than rows_max (200)
        {"SCALE_MIN_REPLICAS": "6"},  # larger than scale_max_replicas (5)
        {"SCALE_MAX_REPLICAS": "500"},
        {"TOOL_FIELD_MAX_CHARS": "50000"},  # larger than the whole result
    ],
)
def test_a_bad_setting_stops_the_server_at_start_up(env: dict[str, str]) -> None:
    with pytest.raises(SettingsError):
        ToolServerSettings.from_env(env)


def test_settings_cannot_change_after_start_up() -> None:
    s = ToolServerSettings()
    with pytest.raises(ValueError, match="frozen"):
        s.rows_max = 10_000  # pyright: ignore[reportAttributeAccessIssue]


def test_a_missing_fixtures_folder_stops_the_server(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="no scenarios folder"):
        FixtureSource(tmp_path)


# --- Output shaping ---


def test_one_huge_field_cannot_push_every_other_row_out() -> None:
    # An attacker can make a request URL as long as they like.
    padded: JsonObject = {"Url": "https://example.com/?" + "a" * 50_000, "ResultCode": "200"}
    normal: list[JsonObject] = [{"Url": "https://example.com/orders", "ResultCode": "500"}] * 5
    text = capped_rows(
        {"table": "AppRequests"},
        [padded, *normal],
        total=6,
        max_chars=4_000,
        field_max_chars=500,
        narrow_hint="narrow it",
    )
    value = json.loads(text)
    assert value["shown_rows"] == 6
    assert "clipped" in value["rows"][0]["Url"]
    assert len(text) <= 4_000


def test_rows_are_cut_whole_with_a_note() -> None:
    rows: list[JsonObject] = [{"Message": f"line {i} " + "x" * 80} for i in range(100)]
    text = capped_rows({}, rows, total=500, max_chars=2_000, field_max_chars=500, narrow_hint="h")
    value = json.loads(text)
    assert len(text) <= 2_000
    assert value["total_rows"] == 500 and value["shown_rows"] == len(value["rows"])
    assert value["note"].startswith(f"{500 - value['shown_rows']} matching rows not shown")


def test_clip_strings_reaches_nested_values() -> None:
    clipped = clip_strings({"a": ["x" * 20, {"b": "y" * 20}], "n": 5}, 10)
    assert clipped == {
        "a": ["x" * 10 + "…[clipped 10 characters]", {"b": "y" * 10 + "…[clipped 10 characters]"}],
        "n": 5,
    }


def test_long_text_is_cut_with_a_marker_and_stays_under_the_cap() -> None:
    text = capped_text("z" * 5_000, max_chars=1_000)
    assert len(text) <= 1_000 and "more characters" in text
    assert capped_text("short", max_chars=1_000) == "short"
