# belt: the HTTP service (src/belt/app.py) and its schema.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"

# rclone copies capture files to a second place (src/belt/captures.py). Unused unless
# BELT_CAPTURE_BACKUP names somewhere that is not a directory.
RUN apt-get update && apt-get install -y --no-install-recommends rclone ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependencies first, so code edits reuse this layer from the builder's cache.
# LICENSE and NOTICE are named in pyproject.toml, so the build needs them.
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --frozen --no-dev --extra otel --extra hf --no-install-project
COPY src ./src
# The schema, applied by `python -m belt.db` before the service starts.
COPY migrations ./migrations
RUN uv sync --frozen --no-dev --extra otel --extra hf

RUN useradd --uid 1000 --no-create-home belt
USER 1000
EXPOSE 8000

# Telemetry, per the cluster's contract (cyrusae/infra components/otel): started under
# opentelemetry-instrument, which reads the OTEL_* variables the manifest sets. With no
# OTEL_EXPORTER_OTLP_ENDPOINT it exports to localhost and quietly fails, which is harmless.
# Logs stay on stdout as JSON for Alloy to tail.
ENV OTEL_SERVICE_NAME=belt OTEL_LOGS_EXPORTER=none BELT_LOG_FORMAT=json \
    OTEL_PYTHON_FASTAPI_EXCLUDED_URLS="healthz" \
    OTEL_PYTHON_ASGI_EXCLUDE_SPANS="send,receive" \
    OTEL_SEMCONV_STABILITY_OPT_IN=http

CMD ["opentelemetry-instrument", "uvicorn", "belt.app:app", "--host", "0.0.0.0", \
     "--port", "8000", "--no-access-log"]
