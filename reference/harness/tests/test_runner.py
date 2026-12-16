"""End-to-end batch tests against the fake server. No network, no money."""

import json

import httpx
import pytest

from harness import RefusedToRun, arun_batch, run_batch
from harness.cache import Cache
from harness.runner import CALL_FIELDS
from harness.spend import append_approval, read_entries, spend_since_last_approval, total_spend
from tests.conftest import FakeAPI, completion, make_batch


def calls(result):
    lines = (result.run_dir / "calls.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_one_line_per_request_with_every_field(settings, fake_api, batch):
    result = run_batch(batch, settings=settings, transport=fake_api.transport)
    rows = calls(result)
    assert len(rows) == 3 and result.state == "finished"
    for row in rows:
        assert set(CALL_FIELDS) <= set(row)  # nothing omitted; missing values are null
        assert row["status"] == "ok"
        assert row["served_by"] == "DeepInfra"
        assert row["response_text"] == "42"
        assert row["cost_usd"] == 0.001 and row["cost_source"] == "reported"
        assert row["prompt_tokens"] == 10 and row["completion_tokens"] == 5
        assert row["temperature"] == 0 and row["finish_reason"] == "stop"
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert manifest["counts"]["done"] == 3 and manifest["state"] == "finished"
    assert manifest["config"]["estimate"]["n_requests"] == 3
    assert (result.run_dir / "progress.json").is_file()


def test_pinning_usage_and_reasoning_are_sent(settings, fake_api):
    batch = make_batch(1, reasoning={"effort": "low"})
    run_batch(batch, settings=settings, transport=fake_api.transport)
    body = fake_api.chat_requests[0]
    assert body["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
    assert body["usage"] == {"include": True}
    assert body["reasoning"] == {"effort": "low"}
    assert body["model"] == "test/model" and body["seed"] == 0 and body["temperature"] == 0
    assert fake_api.chat_headers[0]["authorization"] == "Bearer test-key"


def test_reasoning_fields_are_captured(settings):
    api = FakeAPI(lambda n, b: completion(reasoning="because", reasoning_tokens=7, cost=0.002))
    result = run_batch(make_batch(1), settings=settings, transport=api.transport)
    row = calls(result)[0]
    assert row["reasoning_content"] == "because" and row["reasoning_tokens"] == 7


def test_cost_estimated_from_pricing_when_not_reported(settings):
    api = FakeAPI(lambda n, b: completion(cost=None))
    result = run_batch(make_batch(1), settings=settings, transport=api.transport)
    row = calls(result)[0]
    assert row["cost_source"] == "estimated"
    assert row["cost_usd"] == pytest.approx(10 * 1e-7 + 5 * 4e-7)


def test_retries_429_then_succeeds(settings):
    def behavior(n, body):
        return httpx.Response(429, json={"error": {"message": "slow down"}}) if n <= 2 else completion()

    api = FakeAPI(behavior)
    result = run_batch(make_batch(1), settings=settings, transport=api.transport)
    row = calls(result)[0]
    assert row["status"] == "ok" and row["attempts"] == 3
    assert len(api.chat_requests) == 3


def test_500_after_last_retry_is_a_logged_error_not_a_crash(settings):
    api = FakeAPI(lambda n, b: httpx.Response(500, json={"error": {"message": "boom"}}))
    result = run_batch(make_batch(2), settings=settings, transport=api.transport)
    rows = calls(result)
    assert [r["status"] for r in rows] == ["error", "error"]
    assert "InternalServerError" in rows[0]["error"] and rows[0]["attempts"] == 6
    assert result.counts["errors"] == 2 and result.state == "finished"


def test_timeout_is_retried_and_logged(settings):
    def behavior(n, body):
        raise httpx.ReadTimeout("too slow")

    api = FakeAPI(behavior)
    batch = make_batch(1, max_retries=2)
    row = calls(run_batch(batch, settings=settings, transport=api.transport))[0]
    assert row["status"] == "error" and "Timeout" in row["error"] and row["attempts"] == 3


def test_400_is_not_retried(settings):
    api = FakeAPI(lambda n, b: httpx.Response(400, json={"error": {"message": "bad"}}))
    row = calls(run_batch(make_batch(1), settings=settings, transport=api.transport))[0]
    assert row["status"] == "error" and len(api.chat_requests) == 1


def test_malformed_output_is_an_error_record(settings):
    api = FakeAPI(lambda n, b: httpx.Response(200, text="<html>not json</html>"))
    row = calls(run_batch(make_batch(1, max_retries=1), settings=settings, transport=api.transport))[0]
    assert row["status"] == "error" and row["error"]
    api2 = FakeAPI(lambda n, b: {"id": "x", "choices": []})
    row2 = calls(run_batch(make_batch(1, max_retries=0), settings=settings, transport=api2.transport))[0]
    assert row2["status"] == "error" and "no choices" in row2["error"]


def test_circuit_breaker_aborts_batch(settings):
    api = FakeAPI(lambda n, b: httpx.Response(400, json={"error": {"message": "bad"}}))
    batch = make_batch(30, concurrency=1, circuit_breaker=3)
    result = run_batch(batch, settings=settings, transport=api.transport)
    assert result.state == "aborted_circuit_breaker"
    assert len(api.chat_requests) == 3 and result.not_run == 27


def test_cache_hits_cost_nothing(settings, fake_api, batch):
    first = run_batch(batch, settings=settings, transport=fake_api.transport)
    assert first.total_cost_usd == pytest.approx(0.003)
    second = run_batch(batch, settings=settings, transport=fake_api.transport)
    assert len(fake_api.chat_requests) == 3  # no new calls
    rows = calls(second)
    assert all(r["status"] == "cached" and r["cost_usd"] == 0 for r in rows)
    assert rows[0]["original_cost_usd"] == 0.001 and rows[0]["response_text"] == "42"
    assert second.total_cost_usd == 0 and second.counts["cached"] == 3
    assert batch.estimate(settings=settings, transport=fake_api.transport).n_cached == 3
    assert total_spend(settings.spend_path) == pytest.approx(0.003)


def test_run_number_keeps_repeated_samples_distinct(settings, fake_api):
    batch = make_batch(1)
    run_batch(batch, settings=settings, transport=fake_api.transport)
    batch.requests[0].run = 1
    run_batch(batch, settings=settings, transport=fake_api.transport)
    assert len(fake_api.chat_requests) == 2


def test_resume_after_crash_only_does_missing_items(settings):
    # First run: items 3.. fail hard (breaker trips); the first three were saved to the cache.
    def crashy(n, body):
        return completion() if n <= 3 else httpx.Response(400, json={"error": {"message": "x"}})

    api = FakeAPI(crashy)
    batch = make_batch(6, concurrency=1, circuit_breaker=2)
    first = run_batch(batch, settings=settings, transport=api.transport)
    assert first.state == "aborted_circuit_breaker"
    assert len(Cache(settings.cache_path).db.execute("SELECT * FROM responses").fetchall()) == 3

    healthy = FakeAPI()
    second = run_batch(batch, settings=settings, transport=healthy.transport)
    assert second.state == "finished" and len(healthy.chat_requests) == 3
    statuses = sorted(r["status"] for r in calls(second))
    assert statuses == ["cached"] * 3 + ["ok"] * 3


def test_cap_refusal_and_approve(settings, fake_api):
    big = make_batch(2, name="big")
    for r in big.requests:
        r.params["max_tokens"] = 20_000_000  # worst case about $16 per request
    with pytest.raises(RefusedToRun, match="batch cap"):
        run_batch(big, settings=settings, transport=fake_api.transport)
    assert fake_api.chat_requests == []  # refused before any call
    result = run_batch(big, approve=True, settings=settings, transport=fake_api.transport)
    assert result.state == "finished" and len(fake_api.chat_requests) == 2


def test_unknown_price_refuses_unless_approved(settings, fake_api):
    batch = make_batch(1)
    batch.model = "unlisted/model"
    with pytest.raises(RefusedToRun, match="No price known"):
        run_batch(batch, settings=settings, transport=fake_api.transport)
    assert run_batch(batch, approve=True, settings=settings, transport=fake_api.transport)


def test_checkpoint_stops_cleanly_then_needs_approval(settings, tmp_path):
    (tmp_path / "harness.toml").write_text(
        "backoff_base_s = 0\ncheckpoint_usd = 0.0025\nprogress_interval_s = 0.05\n"
    )
    from harness.config import Settings

    settings = Settings.load(tmp_path / "harness.toml")
    api = FakeAPI()
    batch = make_batch(10, concurrency=1)
    result = run_batch(batch, settings=settings, transport=api.transport)
    assert result.state == "stopped_checkpoint"
    assert len(api.chat_requests) == 3 and result.not_run == 7
    with pytest.raises(RefusedToRun, match="harness approve"):
        run_batch(batch, settings=settings, transport=api.transport)
    append_approval(settings.spend_path, "ok to continue", user="Cyrus")
    assert spend_since_last_approval(settings.spend_path) == 0
    again = run_batch(batch, settings=settings, transport=api.transport)
    assert again.counts["cached"] == 3 and again.counts["done"] >= 4  # resumes where it left off


def test_local_provider_needs_no_key_and_is_free(settings, monkeypatch):
    monkeypatch.setenv("HARNESS_LOCAL_BASE_URL", "http://localhost:9999/v1")
    api = FakeAPI(lambda n, b: completion())
    batch = make_batch(1, provider_pin=None)
    batch.provider = "local"
    result = run_batch(batch, settings=settings, transport=api.transport)
    row = calls(result)[0]
    assert row["status"] == "ok"
    assert "usage" not in api.chat_requests[0]  # cost-reporting request only on OpenRouter


def test_missing_api_key_gives_clear_message(settings, fake_api, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        run_batch(make_batch(1), settings=settings, transport=fake_api.transport)


def test_pin_on_unsupported_provider_is_an_error(settings, fake_api):
    batch = make_batch(1, provider_pin=["x"])
    batch.provider = "local"
    with pytest.raises(ValueError, match="pinning"):
        run_batch(batch, settings=settings, transport=fake_api.transport)


async def test_async_entrypoint_and_progress_file(settings, fake_api, batch):
    result = await arun_batch(batch, settings=settings, transport=fake_api.transport)
    progress = json.loads((result.run_dir / "progress.json").read_text())
    assert progress["done"] == 3 and progress["total"] == 3 and progress["state"] == "finished"
    assert progress["spend_usd"] == pytest.approx(0.003) and "heartbeat" in progress


def _manifest(result):
    import json

    return json.loads((result.run_dir / "manifest.json").read_text())


def test_status_completed_with_errors_and_failed(settings):
    ok_then_bad = FakeAPI(
        lambda n, b: completion(cost=0.001) if n == 1 else httpx.Response(400, json={"error": {"message": "x"}})
    )
    result = run_batch(make_batch(3, concurrency=1), settings=settings, transport=ok_then_bad.transport)
    assert result.status == "completed_with_errors" and result.exit_code == 1
    assert _manifest(result)["status"] == "completed_with_errors"

    settings.cache_path.unlink()  # forget the one good answer so every request is sent again
    all_bad = FakeAPI(lambda n, b: httpx.Response(400, json={"error": {"message": "x"}}))
    result = run_batch(make_batch(3, name="bad", concurrency=1), settings=settings, transport=all_bad.transport)
    assert result.state == "finished" and result.status == "failed" and result.exit_code == 2
    assert _manifest(result)["status"] == "failed"


def test_status_completed_and_breaker_is_failed(settings, fake_api):
    result = run_batch(make_batch(2), settings=settings, transport=fake_api.transport)
    assert result.status == "completed" and result.exit_code == 0
    assert _manifest(result)["status"] == "completed"
    api = FakeAPI(lambda n, b: httpx.Response(400, json={"error": {"message": "bad"}}))
    result = run_batch(make_batch(30, name="brk", concurrency=1, circuit_breaker=3),
                       settings=settings, transport=api.transport)
    assert result.status == "failed" and result.exit_code == 2


def test_modal_cost_is_gpu_time_and_endpoint_per_model(tmp_path, monkeypatch):
    import httpx

    from harness.config import Settings

    (tmp_path / "harness.toml").write_text(
        'backoff_base_s = 0\n[modal]\ncold_start_s = 100\nscaledown_s = 80\n'
        '[modal.endpoints]\n"test/model" = "https://m.example/v1"\n'
        '[modal.revisions]\n"test/model" = "abc123"\n'
    )
    s = Settings.load(tmp_path / "harness.toml")
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test/model", "root": "test/model", "max_model_len": 4096}]})
        return httpx.Response(200, json=completion())

    batch = make_batch(2, provider_pin=None).model_copy(update={"provider": "modal"})
    transport = httpx.MockTransport(handler)
    result = run_batch(batch, settings=s, transport=transport)
    assert all(u.startswith("https://m.example/v1") for u in seen)
    spend = [e for e in read_entries(s.spend_path) if e["type"] == "spend"]
    assert len(spend) == 1 and spend[0]["cost_source"] == "modal_gpu_estimated"
    # L4 at $0.7992/hr x (wall + 180 s overhead) / 3600
    assert 0.7992 * 180 / 3600 <= spend[0]["cost_usd"] < 0.7992 * 200 / 3600
    modal = _manifest(result)["extra"]["modal"]
    assert modal["pinned_revision"] == "abc123" and modal["served_model"]["root"] == "test/model"
    again = run_batch(batch, settings=s, transport=transport)  # all cached: no GPU spend
    assert again.counts["cached"] == 2
    assert len([e for e in read_entries(s.spend_path) if e["type"] == "spend"]) == 1


def test_non_openai_params_are_routed_through_extra_body(settings, fake_api):
    """top_k etc. would crash the openai client if passed as kwargs (grounding-gap report)."""
    batch = make_batch(1)
    batch.requests[0].params.update(
        {"top_k": 40, "min_p": 0.05, "extra_body": {"repetition_penalty": 1.1}}
    )
    result = run_batch(batch, settings=settings, transport=fake_api.transport)
    assert result.state == "finished"
    body = fake_api.chat_requests[0]
    assert body["top_k"] == 40 and body["min_p"] == 0.05 and body["repetition_penalty"] == 1.1
    assert body["temperature"] == 0 and body["max_tokens"] == 50
    assert "extra_body" not in body
