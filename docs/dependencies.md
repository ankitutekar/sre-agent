# Dependencies

Why each direct dependency is here. Transitive packages (about 55 in `uv.lock`) are not listed; they are covered by the mechanisms below.

## Runtime

| Package | Why we use it |
|---|---|
| httpx | HTTP client for model and MCP calls in the harness (ADR 0008) |
| mcp | The official MCP SDK: the tool server (step 2.1). Young and fast-moving: pinned exactly via the lockfile, with contract tests |
| pydantic | Tool arguments, answers, settings |
| pyyaml | Reading fixture scenario files (safe loader only) |
| uvicorn | The server that runs the tool server |
| opentelemetry-sdk | One root span per agent run |
| opentelemetry-exporter-otlp-proto-http | Sends spans to the trace viewer |

## Development only

| Package | Why we use it |
|---|---|
| pytest | Tests |
| ruff | Formatting and linting, including security rules |
| pyright | Strict type checking |
| types-pyyaml | Type information for pyyaml |

## Before adding a dependency

The admission checklist (ADR 0013). It is shown in the PR, or to the maintainer before `uv add`, for every new direct dependency:

1. **Need:** can the standard library or an existing dependency do it?
2. **Adoption:** widely used?
3. **Maintenance:** a release in the last ~6 months; an organisation or several active maintainers?
4. **Security posture:** a security policy; OpenSSF Scorecard; releases published from CI (PyPI Trusted Publishing)?
5. **Install safety:** prebuilt wheels (we refuse source builds: `no-build` in `pyproject.toml`)?
6. **Licence:** compatible with MIT?
7. **Size:** how many new packages does it pull in (`uv tree`)?

Everything else is controlled by mechanisms, not judgement: exact versions and hashes in `uv.lock`, `uv audit` in CI, Dependabot with a 7-day cooldown.
