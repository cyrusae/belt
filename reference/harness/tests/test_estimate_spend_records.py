"""Pricing endpoint, estimates, spend ledger, approvals and run records."""

import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from harness.cache import Cache, request_hash
from harness.config import Settings
from harness.models import Batch
from harness.records import RunRecord, read_status
from harness.spend import (
    append_approval,
    append_spend,
    spend_across_repos,
    spend_since_last_approval,
    total_spend,
)
from tests.conftest import FakeAPI, make_batch


def test_estimate_uses_openrouter_prices(settings, fake_api):
    est = make_batch(4).estimate(settings=settings, transport=fake_api.transport)
    # "question N" is 10 chars -> 3 tokens each; max_tokens 50
    assert est.n_to_run == 4 and est.input_tokens == 12 and est.priced
    assert est.worst_output_tokens == 200 and est.typical_output_tokens == 100
    assert est.worst_usd == pytest.approx(12 * 1e-7 + 200 * 4e-7)
    assert est.typical_usd == pytest.approx(12 * 1e-7 + 100 * 4e-7)
    assert not est.exceeds_cap


def test_prices_are_cached_for_a_day(settings, fake_api):
    batch = make_batch(1)
    batch.estimate(settings=settings, transport=fake_api.transport)
    batch.estimate(settings=settings, transport=fake_api.transport)
    assert fake_api.price_calls == 1
    cache = Cache(settings.cache_path)
    assert cache.get_prices("openrouter", now=time.time() + 3600) is not None
    assert cache.get_prices("openrouter", now=time.time() + 25 * 3600) is None


def test_price_override_in_harness_toml(tmp_path):
    (tmp_path / "harness.toml").write_text('[prices."my/model"]\nprompt = 1e-6\ncompletion = 2e-6\n')
    settings = Settings.load(tmp_path / "harness.toml")
    batch = make_batch(1)
    batch.model = "my/model"
    est = batch.estimate(settings=settings, transport=FakeAPI().transport)
    assert est.priced and est.worst_usd == pytest.approx(3e-6 + 50 * 2e-6)


def test_missing_max_tokens_assumes_default(settings, fake_api):
    batch = make_batch(1)
    batch.requests[0].params = {}
    est = batch.estimate(settings=settings, transport=fake_api.transport)
    assert est.worst_output_tokens == 1024


def test_request_hash_depends_on_run_and_pin():
    a, b = make_batch(1), make_batch(1)
    assert request_hash(a, a.requests[0]) == request_hash(b, b.requests[0])
    b.requests[0].run = 1
    assert request_hash(a, a.requests[0]) != request_hash(b, b.requests[0])
    c = make_batch(1, provider_pin=["x"])
    assert request_hash(a, a.requests[0]) != request_hash(c, c.requests[0])


def test_spend_ledger_and_approvals(tmp_path):
    ledger = tmp_path / "spend.jsonl"
    append_spend(ledger, "b", "m", "openrouter", 1.5)
    append_spend(ledger, "b", "m", "openrouter", 2.0)
    assert spend_since_last_approval(ledger) == 3.5
    entry = append_approval(ledger, "go on", user="Cyrus")
    assert entry["user"] == "Cyrus" and entry["spend_before_approval_usd"] == 3.5
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    assert spend_since_last_approval(ledger) == 1.0 and total_spend(ledger) == 4.5


def test_spend_across_sibling_repos(tmp_path):
    for name, amount in [("repo-a", 1.0), ("repo-b", 2.5)]:
        (tmp_path / name).mkdir()
        append_spend(tmp_path / name / "spend.jsonl", "b", "m", "p", amount)
    (tmp_path / "repo-c").mkdir()  # no ledger: ignored
    totals = spend_across_repos(tmp_path / "repo-a")
    assert totals == {"repo-a": 1.0, "repo-b": 2.5}


def test_batchfile_roundtrip(tmp_path):
    batch = make_batch(2, provider_pin=["deepinfra"])
    path = tmp_path / "b.jsonl"
    batch.to_file(path)
    assert json.loads(path.read_text().splitlines()[0])["type"] == "header"
    assert Batch.from_file(path) == batch


def test_run_record_progress_and_stall_flag(tmp_path):
    rec = RunRecord(tmp_path, "g2", total=5)
    rec.log_call({"item_id": "a"})
    rec.count("ok", 0.5)
    rec.count("error", 0, "boom")
    rec.write_progress()
    status = read_status(rec.dir / "progress.json")
    assert status["done"] == 2 and status["errors"] == 1 and status["last_error"] == "boom"
    assert status["spend_usd"] == 0.5 and not status["stalled"]
    later = (datetime.now(UTC) + timedelta(minutes=3)).timestamp()
    assert read_status(rec.dir / "progress.json", now=later)["stalled"]
    rec.finish("finished")
    assert not read_status(rec.dir / "progress.json", now=later)["stalled"]  # finished is not stalled
    manifest = json.loads((rec.dir / "manifest.json").read_text())
    assert manifest["total_cost_usd"] == 0.5 and manifest["counts"]["total"] == 5
    assert (rec.dir / "calls.jsonl").read_text().strip() == '{"item_id": "a"}'
