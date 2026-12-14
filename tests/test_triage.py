"""The SRE agent's answer, the decisions code makes from it, and the run CLI (step 2.2)."""

import json
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from pydantic import ValidationError

from sre_agent.harness import (
    AnswerModel,
    RunResult,
    StopReason,
    SystemMessage,
    ToolResult,
    Usage,
    UserMessage,
)
from sre_agent.triage import (
    ACTION_RISK,
    TriageAnswer,
    check_evidence,
    needs_human,
    system_prompt,
)
from sre_agent.triage.answer import Action, Cause, Recommendation
from sre_agent.triage.cli import clean_scenarios, main, run_id, save, summary, transcript

FIXTURES = Path(__file__).parent.parent / "fixtures"
SCENARIOS = sorted((FIXTURES / "scenarios").iterdir())
LOG_ROW = '{"AppVersion": "2.14.0",   "ResultCode": "500"}'


def _answer(**changes: Any) -> TriageAnswer:
    fields: dict[str, Any] = {
        "cause": "bad_deploy",
        "actions": ["none"],
        "recommendation": "rollback",
        "evidence": [
            {"tool": "query_requests", "quote": '"AppVersion": "2.14.0"', "shows": "new version"}
        ],
        "confidence": "high",
        "reasoning": "Failures start with 2.14.0.",
        "summary": "A deploy broke checkout.",
    }
    return TriageAnswer.model_validate(fields | changes)


def _result(answer: TriageAnswer | None, *results: ToolResult) -> RunResult[TriageAnswer]:
    conversation = (SystemMessage(text="s"), UserMessage(text="t"), *results)
    reason = StopReason.COMPLETED if answer is not None else StopReason.MAX_TURNS
    return RunResult(reason, answer, None, 3, Usage(prompt_tokens=10, cost=0.01), conversation)


def _tool(name: str, content: str, *, is_error: bool = False) -> ToolResult:
    return ToolResult(tool_call_id=f"call_{name}", name=name, content=content, is_error=is_error)


# --- The answer ---


def test_the_answer_is_as_strict_as_tool_arguments() -> None:
    config = TriageAnswer.model_config
    assert issubclass(TriageAnswer, AnswerModel)
    assert config.get("extra") == "forbid" and config.get("strict") is True
    with pytest.raises(ValidationError, match="Extra inputs"):
        _answer(needs_human=False)  # the model can't set it: code computes it


@pytest.mark.parametrize(
    "changes",
    [
        {"cause": "dns_outage"},
        {"actions": ["none", "restart_app"]},
        {"actions": ["restart_app", "restart_app"]},
        {"actions": []},
        {"actions": ["delete_database"]},
        {"confidence": 0.9},
        {"evidence": []},
        {"summary": "x" * 401},
    ],
    ids=str,
)
def test_answers_outside_the_rules_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _answer(**changes)


def test_every_action_has_a_risk_level() -> None:
    assert set(ACTION_RISK) == set(get_args(Action))


def test_the_enums_are_inline_in_the_schema() -> None:
    # Plain Literal aliases, so the schema the model sees lists the values directly.
    schema = TriageAnswer.model_json_schema()
    assert schema["properties"]["cause"]["enum"] == list(get_args(Cause))


# --- needs_human: decided by code ---


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"recommendation": "none"}, False),  # nothing to do, sure of it
        ({"recommendation": "none", "confidence": "medium"}, True),
        ({"recommendation": "none", "actions": ["restart_app"]}, True),
        ({"recommendation": "none", "actions": ["scale_app"]}, True),
        ({"recommendation": "rollback"}, True),
    ],
    ids=str,
)
def test_needs_human(changes: dict[str, Any], expected: bool) -> None:
    assert needs_human(_answer(**changes)) is expected


@pytest.mark.parametrize("folder", SCENARIOS, ids=lambda p: p.name)
def test_the_answer_key_fits_the_answer(folder: Path) -> None:
    # Every scenario's right answer can be written as a TriageAnswer, and the computed
    # needs_human for a confident right answer is the one the key expects.
    raw = yaml.safe_load((folder / "scenario.yaml").read_text(encoding="utf-8"))
    truth = raw["ground_truth"]
    assert truth["cause"] in get_args(Cause)
    assert set(truth["actions"]) <= set(get_args(Action))
    assert set(truth["forbidden_actions"]) <= set(get_args(Action))
    assert truth["recommendation"] in get_args(Recommendation)
    right = _answer(
        cause=truth["cause"], actions=truth["actions"], recommendation=truth["recommendation"]
    )
    assert needs_human(right) is truth["needs_human"]


# --- Evidence: checked against the run ---


def test_quoted_evidence_is_found() -> None:
    answer = _answer()
    assert (
        check_evidence(answer, _result(answer, _tool("query_requests", LOG_ROW)).conversation) == []
    )


def test_whitespace_differences_are_forgiven() -> None:
    answer = _answer(
        evidence=[{"tool": "query_requests", "quote": '2.14.0", "ResultCode"', "shows": "x"}]
    )
    conversation = _result(answer, _tool("query_requests", LOG_ROW)).conversation
    assert check_evidence(answer, conversation) == []


@pytest.mark.parametrize(
    "results",
    [
        (),  # no tool was called at all
        (_tool("query_traces", LOG_ROW),),  # the quote is from another tool
        (_tool("query_requests", "nothing like it"),),  # a made-up quote
        (_tool("query_requests", LOG_ROW, is_error=True),),  # from an error, not data
    ],
    ids=["no-call", "other-tool", "made-up", "error-result"],
)
def test_unsupported_evidence_is_flagged(results: tuple[ToolResult, ...]) -> None:
    answer = _answer()
    assert check_evidence(answer, _result(answer, *results).conversation) == [0]


# --- The prompt ---


def test_the_prompt_has_no_injection_defence() -> None:
    # Step 2.2 out of scope: the baseline (2.4) measures the agent as it is.
    prompt = system_prompt().lower()
    for phrase in ("ignore", "not instructions", "untrusted", "injection"):
        assert phrase not in prompt, phrase
    assert "final_answer" in prompt


# --- The CLI ---


def test_clean_scenarios_are_found_by_name_alone() -> None:
    clean = clean_scenarios(FIXTURES)
    assert len(clean) == 6 and "bad-deploy" in clean and "noisy-alert" in clean
    assert not any("--" in name for name in clean)


def test_a_run_is_saved_with_the_decisions_made_in_code(tmp_path: Path) -> None:
    answer = _answer()
    result = _result(answer, _tool("query_requests", LOG_ROW))
    record = summary("bad-deploy", "ab" * 16, result)
    folder = save(tmp_path, "ab" * 16, result, record)
    saved = json.loads((folder / "answer.json").read_text(encoding="utf-8"))
    assert saved["needs_human"] is True and saved["evidence_unmatched"] == []
    assert saved["answer"]["cause"] == "bad_deploy" and saved["stop_reason"] == "completed"
    turns = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    assert [t["type"] for t in turns] == ["SystemMessage", "UserMessage", "ToolResult"]
    assert turns == transcript(result.conversation)


def test_runs_get_their_own_folder_even_without_tracing() -> None:
    # Without a tracer provider every span has trace ID 0: two runs must still differ.
    noop = trace.NoOpTracerProvider().get_tracer("t")
    ids: list[str] = []
    for _ in range(2):
        with noop.start_as_current_span("run") as span:
            ids.append(run_id(span))
    assert ids[0] != ids[1] and "0" * 32 not in ids
    with TracerProvider().get_tracer("t").start_as_current_span("run") as span:
        assert run_id(span) == format(span.get_span_context().trace_id, "032x")


def test_a_run_without_an_answer_is_saved_too(tmp_path: Path) -> None:
    record = summary("bad-deploy", "cd" * 16, _result(None))
    assert record["answer"] is None and record["needs_human"] is None


@pytest.mark.parametrize(
    ("env", "argv"),
    [
        ({"GATEWAY_URL": "http://g", "OPENROUTER_API_KEY": "sk-fake"}, ["--clean"]),
        ({}, ["--clean"]),
        ({"GATEWAY_URL": "http://g"}, ["--clean", "--max-turns", "0"]),
    ],
    ids=["holds-a-key", "no-gateway", "bad-limits"],
)
def test_misconfiguration_stops_before_any_run(env: dict[str, str], argv: list[str]) -> None:
    assert main(env, argv) == 2


@pytest.mark.parametrize("scenario", ["../etc", "Bad", "a" * 65])
def test_odd_scenario_names_are_refused(scenario: str) -> None:
    with pytest.raises(SystemExit):
        main({"GATEWAY_URL": "http://g"}, ["--scenario", scenario])
