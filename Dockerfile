# belt: the HTTP service (src/belt/app.py) and its schema.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"

WORKDIR /app
# Dependencies first, so code edits reuse this layer from the builder's cache.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
# The schema, applied by `python -m belt.db` before the service starts.
COPY migrations ./migrations
RUN uv sync --frozen --no-dev

RUN useradd --uid 1000 --no-create-home belt
USER 1000
EXPOSE 8000

CMD ["uvicorn", "belt.app:app", "--host", "0.0.0.0", "--port", "8000"]
