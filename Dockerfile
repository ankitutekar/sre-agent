# The SRE agent image (steps 1.5, 2.1). One image, two uses, chosen by compose.yaml's `command`:
#  - the agent:        python scripts/run_via_gateway.py --scenario <id>
#  - the tool server:  python -m sre_agent.tools --host 0.0.0.0 --port 8000
#    (reads the fixtures from FIXTURES_DIR, copied in below)
# Same two-stage pattern as the gateway: locked dependencies, no build tools at runtime,
# non-root user.

# --- Stage 1: build ---
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# --- Stage 2: runtime ---
FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# The scripts run directly (python adds a script's own folder to its import path, so
# toy_agent and smoke_openrouter are found next to them).
COPY scripts ./scripts
# The incident fixtures the tool server answers from (read-only data, no secrets).
COPY fixtures ./fixtures
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER app
CMD ["python", "scripts/run_via_gateway.py"]
