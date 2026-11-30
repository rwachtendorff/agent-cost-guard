FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY agent_cost_guard ./agent_cost_guard

RUN pip install --no-cache-dir . && \
    useradd --create-home --shell /bin/sh appuser

USER appuser

ENTRYPOINT ["agent-cost-guard", "mcp-server"]
