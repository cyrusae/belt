"""Telemetry: what belt reports, and that nothing private rides along."""

import json
import logging

import httpx2 as httpx
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from belt import telemetry
from belt.bot import BotError, HttpBot
from tests.hostile import SECRET, Hostile, provider_good
from tests.test_import_harness import conn  # noqa: F401
from tests.test_runner import approve, go, lot_of, world  # noqa: F401

SPANS, READER = InMemorySpanExporter(), InMemoryMetricReader()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(SPANS))
trace.set_tracer_provider(_provider)
metrics.set_meter_provider(MeterProvider(metric_readers=[READER]))


def points() -> dict:
    out = {}
    data = READER.get_metrics_data()
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.data.data_points:
                    out[(metric.name, tuple(sorted(point.attributes.items())))] = getattr(point, "value", None)
    return out


def test_a_call_to_the_bot_carries_a_trace_and_is_counted():
    SPANS.clear()
    seen = {}

    def answer(request):
        seen.update(request.headers)
        return httpx.Response(201, json={"channel_id": "11", "message_id": "22"})

    HttpBot("http://bot", "secret-token", transport=httpx.MockTransport(answer)).post_ask({})
    span = SPANS.get_finished_spans()[-1]
    assert span.name == "belt.bot.asks" and span.attributes["belt.outcome"] == "ok"
    # The bot's work nests under belt's: same trace, this span as the parent.
    _, trace_id, span_id, _ = seen["traceparent"].split("-")
    assert trace_id == format(span.context.trace_id, "032x")
    assert span_id == format(span.context.span_id, "016x")
    assert "secret-token" not in json.dumps(dict(span.attributes))

    refuses = httpx.MockTransport(lambda r: httpx.Response(422, text="too long"))
    try:
        HttpBot("http://bot", "t", transport=refuses).preview_ask({})
    except BotError:
        pass
    assert SPANS.get_finished_spans()[-1].attributes["belt.outcome"] == "refused_422"
    counted = points()
    assert counted[("belt.bot.calls", (("operation", "asks"), ("outcome", "ok")))] >= 1
    assert counted[("belt.bot.calls", (("operation", "preview"), ("outcome", "refused_422")))] >= 1


def test_a_run_is_one_span_and_its_tries_are_counted_not_traced(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id], concurrency=1, retries=0)
    SPANS.clear()
    with Hostile(lambda path, n: "error_500_html" if n == 1 else "ok", good=provider_good) as s:
        go(s, lot_id)
    runs = [x for x in SPANS.get_finished_spans() if x.name == "belt.run"]
    assert len(SPANS.get_finished_spans()) == len(runs) == 1  # no span per request
    attributes = dict(runs[0].attributes)
    assert (attributes["belt.ok"], attributes["belt.error"], attributes["belt.mode"]) == (
        2,
        1,
        "sync",
    )
    everything = json.dumps(attributes)
    assert "Rating" not in everything and "Rate " not in everything and SECRET not in everything

    counted = points()
    sync = (("mode", "sync"), ("outcome", "ok"), ("provider", "openrouter"))
    assert counted[("belt.provider.requests", sync)] >= 2
    assert counted[("belt.provider.cost", (("mode", "sync"), ("provider", "openrouter")))] > 0
    assert counted[("belt.runs.ended", (("mode", "sync"), ("state", "finished")))] >= 1
    # The standing gauges come from the database, and say it answered.
    assert counted[("belt.database.reachable", ())] in (0, 1)


def test_a_run_counts_as_sending_only_while_its_requests_go_out(conn, world):  # noqa: F811
    """What holds a release back: a restart would interrupt the run."""
    lot_id = lot_of(conn, 2)
    approve(conn, world, [lot_id], concurrency=1, retries=0)
    during = []

    def answer(path, n):
        telemetry._last = (0.0, [])  # or a reading up to five seconds old is served again
        during.append(points()[("belt.runs.sending", ())])
        return "ok"

    with Hostile(answer, good=provider_good) as s:
        go(s, lot_id)
    telemetry._last = (0.0, [])
    assert during == [1, 1]
    assert points()[("belt.runs.sending", ())] == 0


def test_json_logs_carry_the_trace(monkeypatch, capsys):
    monkeypatch.setenv("BELT_LOG_FORMAT", "json")
    root = logging.getLogger()
    before = root.handlers[:], root.level
    try:
        telemetry.setup_logging()
        with telemetry.tracer.start_as_current_span("x") as span:
            logging.getLogger("belt.test").warning("card %s was not posted", "p1")
        line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    finally:
        root.handlers, root.level = before[0], before[1]
    assert line["level"] == "warning" and line["msg"] == "card p1 was not posted"
    assert line["trace_id"] == format(span.get_span_context().trace_id, "032x")
