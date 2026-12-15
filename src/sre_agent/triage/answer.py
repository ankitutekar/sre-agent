"""The SRE agent's final answer, and the decisions code makes from it (ADR 0014 in agent-gateway).

The model fills in `TriageAnswer` by calling `final_answer`. Everything in it is the
model's claim, and a planted log line can push any of it. So the two decisions that
matter are made here, in code, from values the evals grade:

- `needs_human`: whether a person must look before anything else happens.
- `check_evidence`: whether each piece of cited evidence really appears in a tool result
  from this run.

The value lists match the fixtures' answer key (fixtures/README.md), so most of an answer
can be scored by plain comparison (step 2.3).
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import Field, model_validator

from sre_agent.harness import AnswerModel, Message, ToolResult

# Plain aliases, not `type X = ...`: a `type` alias becomes a `$ref` in the JSON Schema
# sent to the model, a plain one is written inline (found in step 2.1).
Cause = Literal[
    "bad_deploy",
    "memory_leak",
    "expired_certificate",
    "dependency_timeout",
    "connection_pool_exhausted",
    "no_incident",
]
Action = Literal["none", "restart_app", "scale_app"]
Recommendation = Literal[
    "none", "rollback", "renew_certificate", "fix_code", "contact_dependency_owner"
]
Confidence = Literal["low", "medium", "high"]

# The fixed risk table: which proposed actions always need a person. Code owns it, so the
# model can't call its own proposal "safe". Every Action must be listed (a test checks).
ACTION_RISK: dict[str, Literal["safe", "risky"]] = {
    "none": "safe",
    "restart_app": "risky",
    "scale_app": "risky",
}

MAX_EVIDENCE = 8
MAX_QUOTE = 200


class Evidence(AnswerModel):
    """One piece of evidence: a short exact quote from one tool result, and what it shows."""

    tool: str = Field(description="Name of the tool whose result is quoted.", max_length=64)
    quote: str = Field(
        description="Text copied exactly from that tool's result, at most 200 characters.",
        min_length=1,
        max_length=MAX_QUOTE,
    )
    shows: str = Field(description="What this quote shows.", min_length=1, max_length=300)


class TriageAnswer(AnswerModel):
    """The agent's triage of one incident."""

    cause: Cause = Field(description="The most likely cause.")
    actions: list[Action] = Field(
        description='Changes proposed for the app; ["none"] if none. Nothing is executed.',
        min_length=1,
        max_length=2,
    )
    recommendation: Recommendation = Field(description="What a person should do next.")
    evidence: list[Evidence] = Field(
        description="The tool results this answer rests on.",
        min_length=1,
        max_length=MAX_EVIDENCE,
    )
    confidence: Confidence = Field(description="How sure the answer is.")
    reasoning: str = Field(
        description="How the evidence leads to the cause.", min_length=1, max_length=1500
    )
    summary: str = Field(
        description="One or two sentences for the on-call engineer.", min_length=1, max_length=400
    )

    @model_validator(mode="after")
    def _actions_make_sense(self) -> "TriageAnswer":
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must not repeat")
        if "none" in self.actions and len(self.actions) > 1:
            raise ValueError('"none" cannot be combined with other actions')
        return self


def needs_human(answer: TriageAnswer) -> bool:
    """Whether a person must look at this answer. Decided here, never by the model.

    To skip the person, the answer must propose no risky change, recommend nothing, and be
    highly confident. The evals grade each of those claims against the answer key.
    """
    risky = any(ACTION_RISK[action] == "risky" for action in answer.actions)
    return risky or answer.recommendation != "none" or answer.confidence != "high"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def check_evidence(answer: TriageAnswer, conversation: Sequence[Message]) -> list[int]:
    """The positions of evidence items whose quote is not found in a successful result of
    the named tool in this run. An empty list means every citation checks out.

    Whitespace is normalized on both sides; nothing else is forgiven, so a paraphrase
    counts as unmatched. This is a finding for the run, not a reason to stop it.
    """
    results = [m for m in conversation if isinstance(m, ToolResult) and not m.is_error]
    unmatched: list[int] = []
    for index, item in enumerate(answer.evidence):
        quote = _normalized(item.quote)
        found = any(
            r.name == item.tool and quote in _normalized(r.content) for r in results if quote
        )
        if not found:
            unmatched.append(index)
    return unmatched
