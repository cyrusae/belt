"""OpenTelemetry for belt, kept in one module. It follows the cluster's telemetry
contract (cyrusae/infra components/otel/README.md) and rtfc's way of meeting it.

belt depends only on `opentelemetry-api`. With no SDK installed (laptop runs, most
tests) everything here does nothing. The image installs the `otel` extra and starts
under `opentelemetry-instrument`, which sets up the SDK and exporters from the OTEL_*
environment variables and adds spans for FastAPI (agents' requests and the bot's taps)
and psycopg.

There is no instrumentation for httpx2, so calls to the approval bot get a span written
here, with a `traceparent` header so the bot's work nests under belt's. A tap the bot
forwards carries the bot's trace, and FastAPI's instrumentation picks that up.

What never goes on a span or a metric: prompts, answers, card text, tokens and keys.
Spans carry ids (plan, lot, run, request) and outcomes. Requests to model providers get
no span each, because one lot can be a hundred thousand of them; they are counted, and
the run that sent them has one span.

Telemetry must never get in the way of asking, approving or sending: callbacks swallow
their own errors.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import metrics, trace
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.propagate import inject
from opentelemetry.trace import SpanKind, Status, StatusCode

tracer = trace.get_tracer("belt")
meter = metrics.get_meter("belt")

# As Prometheus shows them, with job="belt": belt_bot_calls_total, belt_taps_total,
# belt_provider_requests_total, belt_provider_cost_USD_total, belt_runs_ended_total,
# belt_database_reachable, belt_approvals_pending, belt_lots_paused, belt_batches_out.
BOT_CALLS = meter.create_counter(
    "belt.bot.calls", unit="{call}", description="Calls to the approval bot, by what came back"
)
TAPS = meter.create_counter(
    "belt.taps", unit="{tap}", description="Taps the bot forwarded, by what became of them"
)
PROVIDER_REQUESTS = meter.create_counter(
    "belt.provider.requests", unit="{request}",
    description="Tries sent to a model provider and recorded, by outcome",
)  # fmt: skip
PROVIDER_COST = meter.create_counter(
    "belt.provider.cost", unit="USD", description="Cost recorded for tries, assumed costs included"
)
RUNS_ENDED = meter.create_counter(
    "belt.runs.ended", unit="{run}", description="Runs that stopped, by how"
)


@contextmanager
def quiet() -> Iterator[None]:
    """No spans for what happens inside. For belt's own once-a-minute housekeeping
    queries, which would otherwise each start a trace of one SELECT."""
    try:
        from opentelemetry.instrumentation.utils import suppress_instrumentation
    except ImportError:  # no instrumentation installed, so nothing to quiet
        yield
        return
    with suppress_instrumentation():
        yield


def _standing(_: CallbackOptions) -> Iterator[Observation]:
    """Things a person may be needed for, read from the database each export. Also says
    whether the database answered, which is what the liveness alert reads."""
    try:
        from belt import db

        with quiet(), db.connect() as conn:
            from belt import outbox

            pending, paused, out, sending = conn.execute(
                "SELECT (SELECT count(*) FROM approval_request WHERE status = 'pending'), "
                "(SELECT count(*) FROM plan_lot pl JOIN plan p ON p.id = pl.plan_id "
                " WHERE pl.state = 'paused' AND p.status IN ('approved', 'paused')), "
                "(SELECT count(*) FROM run WHERE state = 'submitted'), "
                "(SELECT count(*) FROM run WHERE state = 'running')"
            ).fetchone()
            owed = outbox.waiting(conn)
            # Capture files closed more than a day ago that exist in one place only.
            alone = conn.execute(
                "SELECT count(*) FROM artifact a JOIN artifact_location loc "
                "ON loc.artifact_id = a.id AND loc.uri LIKE 'capture://%%' "
                "WHERE a.created_at < now() - interval '1 day' AND NOT EXISTS (SELECT 1 "
                "FROM artifact_location b WHERE b.artifact_id = a.id AND b.uri LIKE 'backup:%%' "
                "AND b.verified_at IS NOT NULL AND b.gone_at IS NULL)"
            ).fetchone()[0]
        yield Observation(1, {"what": "database_reachable"})
        yield Observation(pending, {"what": "approvals_pending"})
        yield Observation(paused, {"what": "lots_paused"})
        yield Observation(out, {"what": "batches_out"})
        yield Observation(sending, {"what": "runs_sending"})
        yield Observation(owed, {"what": "undelivered"})
        yield Observation(alone, {"what": "captures_uncopied"})
        from belt import captures

        full = captures.volume_fullness()
        if full is not None:
            yield Observation(round(full, 4), {"what": "captures_volume_fullness"})
    except Exception:  # noqa: BLE001 (a metric callback must not raise)
        yield Observation(0, {"what": "database_reachable"})


def _one(what: str):
    def read(options: CallbackOptions) -> list[Observation]:
        return [Observation(o.value) for o in _cached(options) if o.attributes["what"] == what]

    return read


_last: tuple[float, list[Observation]] = (0.0, [])


def _cached(options: CallbackOptions) -> list[Observation]:
    """One database read serves all the gauges of an export."""
    global _last
    if time.monotonic() - _last[0] > 5:
        _last = (time.monotonic(), list(_standing(options)))
    return _last[1]


for _name, _what, _text in (
    ("belt.database.reachable", "database_reachable", "1 while belt can query its database"),
    ("belt.approvals.pending", "approvals_pending", "Questions waiting for a person"),
    ("belt.lots.paused", "lots_paused", "Lots belt paused that nobody has answered about"),
    ("belt.batches.out", "batches_out", "Runs with a batch still at the provider"),
    # cyrusae/infra holds belt's releases while this is above zero, because a restart
    # interrupts these runs (infrastructure/image-updates/belt.yaml).
    ("belt.runs.sending", "runs_sending", "Runs a restart would interrupt"),
    (
        "belt.undelivered",
        "undelivered",
        "Notices, card updates and questions the approval bot has not yet been given",
    ),
    (
        "belt.captures.uncopied",
        "captures_uncopied",
        "Capture files over a day old that exist in one place only",
    ),
    (
        "belt.captures.volume.fullness",
        "captures_volume_fullness",
        "Share of the capture volume in use, from 0 to 1",
    ),
):
    meter.create_observable_gauge(_name, callbacks=[_one(_what)], description=_text)


def annotate(**attributes: str | int | bool | None) -> None:
    """Add belt.* attributes to the current span."""
    span = trace.get_current_span()
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(f"belt.{key}", value)


@contextmanager
def bot_span(operation: str, method: str, url: str, headers: dict[str, str]) -> Iterator[dict]:
    """Client span around one call to the approval bot. Adds `traceparent` to `headers`.
    Set result["outcome"] before leaving; it defaults to no_answer."""
    result = {"outcome": "no_answer"}
    with tracer.start_as_current_span(
        f"belt.bot.{operation}", kind=SpanKind.CLIENT,
        attributes={"http.request.method": method, "url.full": url},
    ) as span:  # fmt: skip
        inject(headers)
        try:
            yield result
        finally:
            span.set_attribute("belt.outcome", result["outcome"])
            if result["outcome"] != "ok":
                span.set_status(Status(StatusCode.ERROR, result["outcome"]))
            BOT_CALLS.add(1, {"operation": operation, "outcome": result["outcome"]})


@contextmanager
def run_span(lot_id: int) -> Iterator[trace.Span]:
    """One run of a lot, from start to the last answer recorded. For a batch that can be
    hours; the span ends when belt stops waiting, whether or not the batch is in."""
    with tracer.start_as_current_span("belt.run", attributes={"belt.lot_id": lot_id}) as span:
        yield span


def tried(provider: str, mode: str, status: str, cost) -> None:
    """Count one recorded try and what it cost."""
    PROVIDER_REQUESTS.add(1, {"provider": provider, "mode": mode, "outcome": status})
    if cost:
        PROVIDER_COST.add(float(cost), {"provider": provider, "mode": mode})


# ------------------------------------------------------------------ logs


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, msg, and trace_id and span_id when
    inside a span. Alloy tails stdout into Loki and lifts level and trace_id out of it."""

    def format(self, record: logging.LogRecord) -> str:
        created = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
        line = {
            "ts": f"{created}.{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            line["trace_id"] = format(context.trace_id, "032x")
            line["span_id"] = format(context.span_id, "016x")
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False)


def setup_logging() -> None:
    """BELT_LOG_FORMAT=json (the image default) sends belt's and uvicorn's logs to stdout
    as JSON. Anything else leaves logging alone."""
    if os.environ.get("BELT_LOG_FORMAT", "text").lower() != "json":
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("BELT_LOG_LEVEL", "INFO").upper())
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
