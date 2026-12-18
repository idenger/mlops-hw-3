
# Образ для domain и agent (стадия runtime, по умолчанию) и для тестов (стадия test).
FROM python:3.14.11-slim AS base

# uv берём из официального образа (версия как на хосте)
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv

WORKDIR /app

# curl нужен только для HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Логи сразу в stdout; uv ставит venv в /app/.venv и не качает свой Python;
# bin venv первым в PATH, чтобы работали uvicorn и python
ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# Сначала только зависимости: слой пересобирается лишь при изменении uv.lock
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project



# Тесты: те же зависимости + группа dev (pytest). Код монтируется в compose, но копируется
# и сюда, чтобы образ работал сам по себе.
FROM base AS test
RUN uv sync --locked --no-install-project
COPY . .
CMD ["pytest"]



# Рабочий образ domain и agent. Последняя стадия - её собирает "build: ." без target.
FROM base AS runtime

# Код, конфиги, промпты, данные (лишнее отсекает .dockerignore)
COPY . .

# Порт для HEALTHCHECK: agent - 8000, у domain в compose задан APP_PORT=8001
ENV APP_PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=5 \
    CMD curl -fsS http://localhost:${APP_PORT}/health || exit 1

CMD ["uvicorn", "nimbus.api.agent:app", "--host", "0.0.0.0", "--port", "8000"]
