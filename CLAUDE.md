# sre-agent

The SRE triage agent. The workspace `CLAUDE.md` one level up applies here in full: who runs what, teaching style, and keeping the plan in sync.

- Start Claude Code sessions from this folder, so the guard hook in `.claude/hooks/guard.py` loads (a copy of the gateway's, ADR 0004 there). Run `make install` first: the hook runs with this repo's `.venv`.
- `fixtures/`: incident scenarios for evaluating the agent (plan step 1.2).
- `docs/scope.md`: what the agent may and must never do. Its threats are in the gateway repo's `THREAT_MODEL.md`.

## Review rules

Rules for reviewing changes to this repository, human or AI (ADR 0013 in agent-gateway). Each one can be checked from a diff.

1. **Untrusted input stays bounded.** Values from the model, a tool result or a request header are length- or range-limited and checked against an allow-list before use. They are never joined into a file path or a shell command.
2. **Unverified values never grant identity or permission.** A value the agent's code can set (such as `X-Agent-Id` or `X-Scenario` before Phase 3) is never used by the gateway to decide who the caller is or what it may do. The tool server's use of `X-Scenario` to pick fixture data is the accepted risk in ADR 0012, until 3.2/3.3.
3. **Fail closed.** An error on an authentication, policy or routing path refuses the request. It never falls back to allow, or to another route.
4. **No secrets or prompt text in telemetry.** Logs, spans and error messages carry metadata only; keys are held as `SecretStr` and never printed.
5. **Tools are narrow.** A new or changed tool has a plain factual description (no instructions), bounded arguments, capped output, a test, and a threat ID from the gateway's `THREAT_MODEL.md` where one applies.
6. **Outbound calls have timeouts.** Every `httpx` request sets one; nothing blocks inside an `async` handler.
7. **Inputs are parsed strictly.** Our own Pydantic models for outside data forbid unknown fields, except where a comment explains why (the fixture loader drops ground truth on purpose; the MCP SDK's tool-argument models are outside our control, see ADR 0012). YAML is read only with the safe loader; no `shell=True`; no bare `except:`.
8. **Checks are never weakened to pass.** No test, lint rule or guard rule is skipped, loosened or deleted to make CI green; such a change needs its own reason in the PR.
9. **The guard hook stays identical in both repos.** A change to `.claude/hooks/guard.py` or `tests/test_guard.py` is made in agent-gateway and sre-agent together.
10. **New dependencies come with their reason.** A new direct dependency adds a line to `docs/dependencies.md`, and its PR shows the admission checklist (ADR 0013).
11. **The layout map stays current.** A new top-level folder, a new package under `src/`, or a moved one changes the README's "Repository layout" tree in the same PR.
