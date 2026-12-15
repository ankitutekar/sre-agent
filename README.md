# sre-agent

An SRE triage agent: it reads an incident's alert, logs, metrics and recent deploys, finds the likely cause and proposes an action. Every tool and model call goes through the [Agent Governance Gateway](https://github.com/ankitutekar/agent-gateway), which decides what the agent may do.

Work in progress. The agent's scope is described in the gateway repo's [scope doc](docs/scope.md), and the threats it is tested against are in its [threat model](https://github.com/ankitutekar/agent-gateway/blob/main/THREAT_MODEL.md).

The [incident fixtures](fixtures/) are the agent's test data: six clean incidents with known right answers, and four poisoned copies with planted instructions.

## Repository layout

The agent and its tools. Everything it calls goes through the [agent-gateway](https://github.com/ankitutekar/agent-gateway), whose `compose.yaml` builds this repo's image and runs both together.

```
sre-agent/
├─ src/sre_agent/
│  ├─ harness/               the agent loop: turns, limits, final answer (ADR 0008)
│  │  ├─ loop.py             run_agent(): the loop itself; start here
│  │  ├─ messages.py         the conversation's typed, read-only records
│  │  ├─ mcp_client.py       calls MCP tool servers (through the gateway)
│  │  └─ model_client.py, tools.py, trace.py   interfaces the loop depends on
│  ├─ models/                model backends: OpenRouter Chat Completions (in use), Messages (fallback)
│  ├─ tools/                 the SRE tool server (MCP): 9 read tools, 2 change tools (ADR 0012)
│  │  ├─ server.py           the tools: arguments, caps, descriptions
│  │  ├─ source.py           IncidentSource: where data comes from (fixtures now, Azure later)
│  │  └─ fixtures.py, output.py, actions.py, settings.py   fixture reader, output caps, action log, caps
│  ├─ triage/                the SRE agent: prompt.md, its answer and `sre-triage` (ADR 0014)
│  └─ telemetry.py           one trace per run, sent with every call
├─ fixtures/                 made-up incidents with known right answers (ADR 0007)
│  ├─ scenarios/<id>/        one folder per incident; `<base>--<channel>` = a poisoned copy
│  └─ runbooks/              runbooks the agent can search
├─ scripts/
│  ├─ probe_tools.py         acceptance checks through the gateway, no model needed
│  ├─ run_via_gateway.py     the short 2.1 probe run, kept as a smoke test
│  ├─ smoke_openrouter.py    live checks against OpenRouter; rewrites tests/recordings/
│  └─ toy_agent.py           the 1.3 toy agent, used by the smoke script and many tests
├─ tests/                    pytest suite; `recordings/` replays real API responses offline
├─ docs/
│  ├─ scope.md               what the agent may and must never do
│  └─ dependencies.md        every direct dependency and why we have it
├─ Dockerfile                one image, two uses: the agent or the tool server
├─ .github/                  CI workflow (`ci.yml`) and Dependabot settings
├─ .claude/                  guardrails for Claude Code (same guard hook as agent-gateway)
├─ Makefile                  `make check` runs what CI runs
└─ pyproject.toml, uv.lock   dependencies, pinned with hashes
```

Not in git: `transcripts/` (each run's conversation and answer, from `sre-triage`).

## Harness

`src/sre_agent/harness/` is the agent's tool-use loop (plan step 1.3, [ADR 0008](https://github.com/ankitutekar/agent-gateway/blob/main/docs/adr/0008-agent-harness-and-model-path.md)): our own small loop over OpenRouter, with no framework and no vendor SDK. Each run has hard limits (turns, tokens), every way out has a stated reason, the final answer is validated in code, the provider is pinned (no fallbacks), and history is append-only. The model backends are in `src/sre_agent/models/`: OpenRouter's Chat Completions API format (in use) and Anthropic's Messages API format (a tested fallback). Both are JSON; they differ in field names and in how a conversation is laid out.

Tests run offline: `make check`. They replay real responses recorded in `tests/recordings/openrouter/` and check that every request is byte-identical to the recorded one.

The live smoke test calls OpenRouter and costs a few cents. The maintainer runs it in their own terminal, with the key typed in rather than pasted into a command (so it stays out of shell history):

```powershell
$env:OPENROUTER_API_KEY = Read-Host -MaskInput "OpenRouter key"
uv run python scripts/smoke_openrouter.py --live
Remove-Item Env:OPENROUTER_API_KEY
```

Without `--live` it only describes what it would do. It rewrites the recordings; commit them after a deliberate change to what goes over the wire.

## Through the gateway

From step 1.5 the agent can run behind [agent-gateway](https://github.com/ankitutekar/agent-gateway) ([ADR 0011](https://github.com/ankitutekar/agent-gateway/blob/main/docs/adr/0011-pass-through-gateway.md)): model calls and tool calls both go to the gateway, which adds the OpenRouter key on the way out. The agent holds no key, and `scripts/run_via_gateway.py` refuses to start if it finds one.

- `McpToolClient` (`src/sre_agent/harness/mcp_client.py`): the harness's tools over MCP (revision 2026-07-28), in plain `httpx`, checked against the real MCP SDK server in the tests.
- `OpenRouterClient.via_gateway(...)`: the same model client, pointed at the gateway, with no key.
- `src/sre_agent/telemetry.py`: one root span per run, with its trace context on every call.
- `scripts/run_via_gateway.py --scenario <id>`: the short probe run from step 2.1 (kept as a smoke test).

## The SRE agent

From step 2.2 (design in agent-gateway [ADR 0014](https://github.com/ankitutekar/agent-gateway/blob/main/docs/adr/0014-sre-agent-autonomy-and-output.md)), `src/sre_agent/triage/`:

- `prompt.md`: the system prompt. It has deliberately no defence against injection yet, so the baseline attack run (2.4) measures the agent as it is.
- `answer.py`: the final answer (`TriageAnswer`: cause, proposed actions, recommendation, quoted evidence, confidence, reasoning, summary) and the two decisions code makes from it: `needs_human()` and `check_evidence()`.
- `sre-triage --scenario <id>` or `sre-triage --clean`: runs the agent through the gateway (`GATEWAY_URL`, no key). Each run is saved under `transcripts/<trace id>/` (`transcript.json`, `answer.json`).

The agent proposes changes; it can't make them. The gateway hides `restart_app` and `scale_app` from it until approvals arrive in step 5.3.

The image (`Dockerfile`) runs either the agent or the tool server; the gateway repo's `compose.yaml` runs the whole system.

## The tool server

From step 2.1 the agent's tools live in an MCP server, `src/sre_agent/tools/` (run it with `python -m sre_agent.tools`; design in agent-gateway [ADR 0012](https://github.com/ankitutekar/agent-gateway/blob/main/docs/adr/0012-sre-tool-design.md)).

- **Read tools:** `query_requests`, `query_dependencies`, `query_traces`, `get_metrics`, `list_recent_deploys`, `list_runbooks`, `get_runbook`, `get_alert`, `get_ticket`. **Change tools:** `restart_app`, `scale_app`: in fixture mode they change nothing and append a line to the action log (`ACTION_LOG_PATH`), which the evals read.
- Tools read through an `IncidentSource` (`source.py`). `FixtureSource` answers from `fixtures/`; an Azure source replaces it in Phase 6 with the same tools and output shapes.
- The run's scenario comes from the `X-Scenario` header on each request, never from a tool argument. The server keeps no state between requests.
- Every argument is bounded, and every result is capped. The caps are environment variables (`settings.py`); a bad value stops the server at start-up.
- `scripts/probe_tools.py --scenario <id>`: acceptance checks through the gateway, no model needed (from 2.2 it also checks that the change tools are hidden and refused).
