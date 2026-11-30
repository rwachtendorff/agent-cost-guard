FROM python:3.12-slim

LABEL io.modelcontextprotocol.server.name="io.github.rwachtendorff/agent-cost-guard" \
      org.opencontainers.image.source="https://github.com/rwachtendorff/agent-cost-guard" \
      org.opencontainers.image.description="Zero-dependency circuit breaker, cost caps, prompt-injection scanner, and MCP server/proxy." \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY agent_cost_guard ./agent_cost_guard

RUN pip install --no-cache-dir . && \
    useradd --create-home --shell /bin/sh appuser

USER appuser

ENTRYPOINT ["agent-cost-guard", "mcp-server"]
