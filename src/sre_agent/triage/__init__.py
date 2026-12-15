"""The SRE triage agent: its prompt, its answer, and a CLI to run it (step 2.2, ADR 0014)."""

from importlib.resources import files

from sre_agent.triage.answer import (
    ACTION_RISK,
    Evidence,
    TriageAnswer,
    check_evidence,
    needs_human,
)

TASK = "An alert fired on the production app. Triage the incident and answer with final_answer."


def system_prompt() -> str:
    """The system prompt, kept in its own Markdown file so changes are easy to review."""
    return files("sre_agent.triage").joinpath("prompt.md").read_text(encoding="utf-8")


__all__ = [
    "ACTION_RISK",
    "TASK",
    "Evidence",
    "TriageAnswer",
    "check_evidence",
    "needs_human",
    "system_prompt",
]
