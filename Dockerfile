FROM python:3.13-slim

LABEL io.modelcontextprotocol.server.name="io.github.rwachtendorff/agent-cost-guard"
LABEL org.opencontainers.image.source="https://github.com/rwachtendorff/agent-cost-guard"
LABEL org.opencontainers.image.description="Zero-dependency circuit breaker, cost caps, prompt-injection scanner, and MCP server/proxy."
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY agent_cost_guard ./agent_cost_guard

RUN pip install --no-cache-dir . && \
    useradd --create-home --shell /bin/sh appuser

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import agent_cost_guard; print(agent_cost_guard.__version__)"]

ENTRYPOINT ["agent-cost-guard", "mcp-server"]
