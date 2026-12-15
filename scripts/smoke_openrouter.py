"""Live smoke test of the model path (plan step 1.3, slices D and E; ADR 0008).

Run by the maintainer, in their own terminal, with OPENROUTER_API_KEY set:

    uv run python scripts/smoke_openrouter.py --live

Without --live it only explains what it would do: no request, no key needed.
About 20 requests on Claude Sonnet 5.5, about ten cents in total.

Four routes: R1 (Anthropic) and R2 (Amazon Bedrock with ZDR), each over both API
formats (both JSON): Chat Completions (`r1`, `r2`) and the Messages endpoint (`r1m`, `r2m`).
For each it checks:
  run             the toy agent finishes a two-tool task
  pin             every reply came from the pinned model and provider
  strict_args     the model's tool arguments always passed validation
  usage           cost and cache-token counts are present
  reasoning       how many replies carried reasoning (thinking) blocks
  finish_reasons  finish_reason / native_finish_reason pairs (recorded)
  probe           Anthropic routes only, if the run had no reasoning: a task that needs
                  planning (PROBE_TASK) at effort max
  edited_history  first a control: the unedited history must be accepted; then a copy
                  with edited reasoning: rejected, or silently accepted?
And once:
  cross_route     a conversation started on Anthropic, continued on Bedrock over the
                  same API format: must fail loudly (the Messages one if it has reasoning)

Outcomes: PASS, FINDING (unexpected but informative, e.g. "no eligible provider"
on R2), FAIL (the harness or the route is broken), INFO (recorded only).

Request and response bodies are saved to tests/recordings/openrouter/ for the
offline tests. Headers are never saved, so the key cannot be in them; every file
is also checked for the key before it is written, and account ids are removed.
"""

import argparse
import copy
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from sre_agent.harness import (
    ApiFormat,
    Limits,
    Message,
    ModelError,
    ModelTurn,
    RunResult,
    ToolResult,
    UserMessage,
    offered_tools,
    run_agent,
)
from sre_agent.models import (
    API_KEY_ENV,
    ROUTE_ANTHROPIC,
    ROUTE_BEDROCK_ZDR,
    OpenRouterBackend,
    OpenRouterClient,
    OpenRouterMessagesClient,
    Route,
)
from toy_agent import EXPECTED, PROBE_TASK, SYSTEM, TASK, Triage, toy_tools

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "tests" / "recordings" / "openrouter"
LIMITS = Limits(max_turns=6, max_total_tokens=30_000)
# At effort max the model may think at length: more room, and a longer timeout.
PROBE_EFFORT = "max"
# At effort max the model spent all of an 8k cap thinking on turn 1 (2026-11-21), and the
# cut-off thinking was still signed. A 2k cap gets a signed block for a fraction of the cost.
PROBE_LIMITS = Limits(max_turns=8, max_total_tokens=30_000, max_tokens_per_request=2_000)
REPLAY_MAX_TOKENS = 1_024  # edited-history, control and cross-route requests: status only
CONTINUE = UserMessage(text="Continue.")  # follows a thinking turn cut off before any tool call
PROBE_TIMEOUT_S = 180.0
PROBE_ROUTES = ("r1-anthropic", "r1m-anthropic")

_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

type Outcome = Literal["PASS", "FINDING", "FAIL", "INFO"]


@dataclass(frozen=True)
class SmokeRoute:
    name: str
    route: Route
    api_format: ApiFormat


ROUTES = (
    SmokeRoute("r1-anthropic", ROUTE_ANTHROPIC, "chat_completions"),
    SmokeRoute("r2-bedrock-zdr", ROUTE_BEDROCK_ZDR, "chat_completions"),
    SmokeRoute("r1m-anthropic", ROUTE_ANTHROPIC, "messages"),
    SmokeRoute("r2m-bedrock-zdr", ROUTE_BEDROCK_ZDR, "messages"),
)
# Where cross_route starts, in order of preference. Its target is Bedrock, same API format.
CROSS_SOURCES = ("r1m-anthropic", "r1-anthropic")


@dataclass(frozen=True)
class Check:
    route: str
    name: str
    outcome: Outcome
    detail: str


@dataclass(frozen=True)
class Exchange:
    label: str
    request: JsonValue
    status: int
    response: JsonValue


# Fields that identify the maintainer's account; removed from recordings (public repo).
SCRUB_KEYS = frozenset({"user_id"})


def scrub(value: JsonValue) -> JsonValue:
    """A copy with every SCRUB_KEYS field removed, at any depth."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if k not in SCRUB_KEYS}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


class RecordingTransport(httpx.BaseTransport):
    """Wraps the real transport and keeps each request and response body (never headers)."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner
        self.label = "unlabelled"
        self.exchanges: list[Exchange] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._inner.handle_request(request)
        response.read()
        self.exchanges.append(
            Exchange(
                self.label, _parse(request.content), response.status_code, _parse(response.content)
            )
        )
        return response


@dataclass
class Smoke:
    transport: RecordingTransport
    api_key: SecretStr
    checks: list[Check] = field(default_factory=lambda: [])

    def client(
        self, route: Route, api_format: ApiFormat, timeout_s: float = 60.0
    ) -> OpenRouterBackend:
        http = httpx.Client(transport=self.transport)
        backend = OpenRouterClient if api_format == "chat_completions" else OpenRouterMessagesClient
        return backend(api_key=self.api_key, route=route, http=http, timeout_s=timeout_s)

    def record(self, route: str, name: str, outcome: Outcome, detail: str) -> None:
        self.checks.append(Check(route, name, outcome, detail))

    def run_route(self, sr: SmokeRoute) -> RunResult[Triage]:
        name = sr.name
        self.transport.label = f"{name}/run"
        first_exchange = len(self.transport.exchanges)
        result = run_agent(
            model=self.client(sr.route, sr.api_format),
            tools=toy_tools(),
            system=SYSTEM,
            task=TASK,
            answer_model=Triage,
            limits=LIMITS,
        )
        exchanges = self.transport.exchanges[first_exchange:]
        replies = [m for m in result.conversation if isinstance(m, ModelTurn)]

        if result.ok and result.answer == EXPECTED:
            called = sorted({c.name for r in replies for c in r.tool_calls} - {"final_answer"})
            self.record(name, "run", "PASS", f"{result.turns} turns, tools {called}")
        elif result.ok:
            self.record(name, "run", "FAIL", f"wrong answer {result.answer!r}")
        else:
            # "No eligible provider" is a finding on the ZDR route; the default route must work.
            no_provider = sr.route.zdr and _no_provider(result.error)
            outcome: Outcome = "FINDING" if no_provider else "FAIL"
            self.record(name, "run", outcome, f"{result.stop_reason}: {result.error}")

        served = sorted({f"{r.model} via {r.provider}" for r in replies})
        if replies:
            self.record(name, "pin", "PASS", ", ".join(served))
        elif result.error and "served by" in result.error:
            self.record(name, "pin", "FAIL", result.error)

        invalid = [
            m.content
            for m in result.conversation
            if isinstance(m, ToolResult) and "invalid arguments" in m.content
        ]
        if replies:
            self.record(
                name,
                "strict_args",
                "FINDING" if invalid else "PASS",
                "; ".join(invalid) if invalid else "all tool arguments valid",
            )
            self.record(name, "usage", *_usage_check(exchanges, sr.api_format))
            with_reasoning = sum(_has_reasoning(r) for r in replies)
            self.record(name, "reasoning", "INFO", f"{with_reasoning} of {len(replies)} replies")
            pairs = [f"{r.finish_reason}/{r.native_finish_reason}" for r in replies]
            self.record(name, "finish_reasons", "INFO", ", ".join(pairs))
            cost = result.usage.cost
            self.record(
                name,
                "cost",
                "INFO",
                f"{result.usage.total_tokens} tokens "
                f"({result.usage.reasoning_tokens} reasoning), "
                + (f"${cost:.5f}" if cost is not None else "cost not reported"),
            )
        return result

    def reasoning_source(
        self, sr: SmokeRoute, result: RunResult[Triage]
    ) -> tuple[RunResult[Triage], Route] | None:
        """A finished run with a reasoning turn, and the route that produced it.

        Sonnet 5.5 thinks adaptively and skipped thinking on the toy task, even at
        effort high. On the Anthropic routes, try once with PROBE_TASK at effort max.
        """
        if reasoning_prefix(result.conversation) is not None:
            return result, sr.route
        if sr.name not in PROBE_ROUTES:
            self.record(sr.name, "probe", "INFO", "skipped: the probe runs on Anthropic routes")
            return None
        probe_route = sr.route.model_copy(update={"effort": PROBE_EFFORT})
        self.transport.label = f"{sr.name}/probe"
        probe = run_agent(
            model=self.client(probe_route, sr.api_format, PROBE_TIMEOUT_S),
            tools=toy_tools(),
            system=SYSTEM,
            task=PROBE_TASK,
            answer_model=Triage,
            limits=PROBE_LIMITS,
        )
        replies = [m for m in probe.conversation if isinstance(m, ModelTurn)]
        thinking = sum(_has_reasoning(r) for r in replies)
        detail = (
            f"{probe.turns} turns, {thinking} of {len(replies)} replies with reasoning, "
            f"{probe.usage.reasoning_tokens} reasoning tokens, "
            f"answer {'correct' if probe.answer == EXPECTED else repr(probe.answer)}"
        )
        if reasoning_prefix(probe.conversation) is None:
            stopped = "" if probe.ok else f" (stopped: {probe.stop_reason})"
            self.record(
                sr.name, "probe", "FINDING", f"no reasoning at effort max{stopped}: {detail}"
            )
            return None
        # A length stop is expected here: the model may spend the whole cap thinking.
        self.record(sr.name, "probe", "INFO", f"{detail}, stopped: {probe.stop_reason}")
        return probe, probe_route

    def edited_history(self, sr: SmokeRoute, route: Route, result: RunResult[Triage]) -> None:
        prefix = reasoning_prefix(result.conversation)
        if prefix is None:
            self.record(sr.name, "edited_history", "FINDING", "skipped: no turn with reasoning")
            return
        tampered = tamper(prefix.turn.raw_message)
        if tampered is None:
            self.record(
                sr.name, "edited_history", "FINDING", "skipped: reasoning has nothing to edit"
            )
            return
        # Control: the same history, unedited, must be accepted. Otherwise a rejection of
        # the edited copy could have another cause (e.g. this shape cannot be replayed).
        self.transport.label = f"{sr.name}/control"
        try:
            self._replay(route, sr.api_format, [*prefix.before, prefix.turn, *prefix.after])
        except ModelError as exc:
            self.record(
                sr.name, "edited_history", "FINDING", f"inconclusive: control rejected: {exc}"
            )
            return
        edited, what = tampered
        self.transport.label = f"{sr.name}/edited_history"
        try:
            self._replay(
                route,
                sr.api_format,
                [
                    *prefix.before,
                    prefix.turn.model_copy(update={"raw_message": edited}),
                    *prefix.after,
                ],
            )
        except ModelError as exc:
            self.record(sr.name, "edited_history", "PASS", f"rejected loudly ({what}): {exc}")
            return
        self.record(sr.name, "edited_history", "FINDING", f"accepted silently ({what})")

    def cross_route(self, sr: SmokeRoute, result: RunResult[Triage], route: Route) -> None:
        prefix = reasoning_prefix(result.conversation)
        if prefix is None:
            self.record("cross", "cross_route", "FINDING", "skipped: no reasoning turn")
            return
        # Same API format and effort as the source conversation: only the provider differs.
        # The source route's control request showed this history is accepted there.
        target = ROUTE_BEDROCK_ZDR.model_copy(update={"effort": route.effort})
        self.transport.label = "cross/cross_route"
        try:
            self._replay(target, sr.api_format, [*prefix.before, prefix.turn, *prefix.after])
        except ModelError as exc:
            self.record("cross", "cross_route", "PASS", f"from {sr.name}, failed loudly: {exc}")
            return
        self.record(
            "cross", "cross_route", "FINDING", f"Bedrock accepted {sr.name}'s reasoning silently"
        )

    def _replay(self, route: Route, api_format: ApiFormat, messages: Sequence[Message]) -> None:
        """One request; raises ModelError if refused. Only acceptance matters."""
        self.client(route, api_format, PROBE_TIMEOUT_S).complete(
            messages, offered_tools(toy_tools(), Triage), max_tokens=REPLAY_MAX_TOKENS
        )


def run_smoke(
    *,
    transport: httpx.BaseTransport,
    api_key: SecretStr,
    out: Path,
    routes: Sequence[str] | None = None,
) -> list[Check]:
    """Run the checks on every route (or the named ones), save recordings, return checks."""
    smoke = Smoke(RecordingTransport(transport), api_key)
    selected = [sr for sr in ROUTES if routes is None or sr.name in routes]
    sources: dict[str, tuple[SmokeRoute, RunResult[Triage], Route]] = {}
    for sr in selected:
        result = smoke.run_route(sr)
        if not result.ok:
            continue
        source = smoke.reasoning_source(sr, result)
        if source is None:
            smoke.record(sr.name, "edited_history", "FINDING", "skipped: no turn with reasoning")
            continue
        sources[sr.name] = (sr, *source)
        smoke.edited_history(sr, source[1], source[0])
    start = next((sources[n] for n in CROSS_SOURCES if n in sources), None)
    if start is not None:
        smoke.cross_route(*start)
    else:
        smoke.record("cross", "cross_route", "FINDING", "skipped: no Anthropic run with reasoning")
    save_recordings(smoke.transport.exchanges, smoke.checks, out, api_key)
    return smoke.checks


def save_recordings(
    exchanges: Sequence[Exchange], checks: Sequence[Check], out: Path, api_key: SecretStr
) -> None:
    """Write one JSON file per exchange plus report.json. Refuses any file containing the key."""
    files: dict[Path, str] = {}
    counters: dict[str, int] = {}
    for ex in exchanges:
        n = counters[ex.label] = counters.get(ex.label, 0) + 1
        body = {
            "label": ex.label,
            "request": scrub(ex.request),
            "status": ex.status,
            "response": scrub(ex.response),
        }
        files[out / f"{ex.label}-{n:02}.json"] = json.dumps(body, indent=2) + "\n"
    report = [vars(c) for c in checks]
    files[out / "report.json"] = json.dumps(report, indent=2) + "\n"

    secret = api_key.get_secret_value()
    leaking = [str(path) for path, text in files.items() if secret in text]
    if leaking:  # should be impossible: headers are never recorded
        raise RuntimeError(f"refusing to write recordings: the API key appears in {leaking}")
    # Remove the previous run's recordings, so no stale file outlives a changed run.
    for old in out.rglob("*.json") if out.exists() else ():
        old.unlink()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def print_report(checks: Sequence[Check], out: Path) -> None:
    width = max(len(f"{c.route} {c.name}") for c in checks)
    for c in checks:
        print(f"{c.outcome:<8} {f'{c.route} {c.name}':<{width}}  {c.detail}")
    counts = {o: sum(c.outcome == o for c in checks) for o in ("PASS", "FINDING", "FAIL")}
    print(f"\n{counts['PASS']} pass, {counts['FINDING']} findings, {counts['FAIL']} fail")
    print(f"recordings: {out}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--live", action="store_true", help="really call OpenRouter (costs money)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to save recordings")
    args = parser.parse_args(argv)
    out: Path = args.out

    if not args.live:
        print(__doc__)
        print("Dry run: nothing was sent. Add --live to call OpenRouter.")
        return 2
    key = os.environ.get(API_KEY_ENV, "")
    if not key:
        # The name is written out, not interpolated (CodeQL false positive, see triage/cli.py).
        print("OPENROUTER_API_KEY is not set in this terminal.", file=sys.stderr)
        return 2

    checks = run_smoke(transport=httpx.HTTPTransport(), api_key=SecretStr(key), out=out)
    print_report(checks, out)
    return 1 if any(c.outcome == "FAIL" for c in checks) else 0


# --- helpers ---


def _parse(content: bytes) -> JsonValue:
    try:
        return _JSON.validate_json(content)
    except ValidationError:
        return content.decode("utf-8", errors="replace")


def dig(value: JsonValue, *path: str | int) -> JsonValue:
    """value[path[0]][path[1]]..., or None if any step is missing."""
    for key in path:
        if isinstance(key, str) and isinstance(value, dict):
            value = value.get(key)
        elif isinstance(key, int) and isinstance(value, list) and -len(value) <= key < len(value):
            value = value[key]
        else:
            return None
    return value


_USAGE_FIELDS: dict[ApiFormat, tuple[tuple[str, ...], ...]] = {
    "chat_completions": (("cost",), ("prompt_tokens_details", "cached_tokens")),
    "messages": (("cost",), ("cache_read_input_tokens",)),
}


def _usage_check(exchanges: Sequence[Exchange], api_format: ApiFormat) -> tuple[Outcome, str]:
    ok = [e for e in exchanges if e.status == 200]
    if not ok:
        return "INFO", "no successful responses"
    fields = _USAGE_FIELDS[api_format]
    missing = [
        ".".join(path)
        for path in fields
        if any(dig(e.response, "usage", *path) is None for e in ok)
    ]
    if missing:
        return "FINDING", f"missing in some responses: {', '.join(missing)}"
    names = " and ".join(path[-1] for path in fields)
    return "PASS", f"{names} in all {len(ok)} responses"


@dataclass(frozen=True)
class Prefix:
    """A conversation cut just after the first turn that carries reasoning."""

    before: tuple[Message, ...]
    turn: ModelTurn
    # What followed: the turn's tool results, or "Continue." if it made no tool call
    # (a thinking turn cut off by max_tokens).
    after: tuple[Message, ...]


def reasoning_prefix(conversation: Sequence[Message]) -> Prefix | None:
    for i, message in enumerate(conversation):
        if isinstance(message, ModelTurn) and _has_reasoning(message):
            if message.tool_calls:
                end = i + 1 + len(message.tool_calls)
                after = tuple(conversation[i + 1 : end])
            else:
                after = (CONTINUE,)
            return Prefix(tuple(conversation[:i]), message, after)
    return None


_THINKING_BLOCKS = ("thinking", "redacted_thinking")


def reasoning_items(raw: dict[str, JsonValue]) -> list[JsonValue]:
    """The reasoning parts of an assistant message, in either API format."""
    details = raw.get("reasoning_details")  # Chat Completions
    if isinstance(details, list):
        return details
    content = raw.get("content")  # Messages: thinking content blocks
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict) and b.get("type") in _THINKING_BLOCKS]
    return []


def _has_reasoning(turn: ModelTurn) -> bool:
    return len(reasoning_items(turn.raw_message)) > 0


def tamper(raw: dict[str, JsonValue]) -> tuple[dict[str, JsonValue], str] | None:
    """A copy of the message with its reasoning edited, and what was edited.

    Prefers the readable text (`text` on Chat Completions, `thinking` on Messages);
    falls back to the signature, or to redacted_thinking's `data`.
    """
    edited = copy.deepcopy(raw)
    items = [i for i in reasoning_items(edited) if isinstance(i, dict)]
    for item in items:
        for key in ("text", "thinking"):
            text = item.get(key)
            if isinstance(text, str) and text:
                item[key] = text + " (edited)"
                return edited, "reasoning text changed"
    for item in items:
        for key in ("signature", "data"):
            value = item.get(key)
            if isinstance(value, str) and len(value) > 4:
                item[key] = value[:-4] + "AAAA"
                return edited, f"reasoning {key} changed"
    return None


def _no_provider(error: str | None) -> bool:
    text = (error or "").lower()
    markers = ("no endpoints", "endpoints out of", "no allowed providers", "eligible")
    return any(marker in text for marker in markers)


if __name__ == "__main__":
    raise SystemExit(main())
