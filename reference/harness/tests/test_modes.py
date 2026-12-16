"""Flex and batch modes against fake OpenRouter servers (no network, no money)."""

import json

import httpx
import pytest
from typer.testing import CliRunner

from harness import run_batch
from harness.cli import app
from harness.engine import RefusedToRun
from harness.modes.batch import BatchApiError
from harness.spend import read_entries
from tests.conftest import FakeAPI, completion, listing_response, make_batch


def rows_of(result):
    return [json.loads(x) for x in (result.run_dir / "calls.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- flex ----------------------


def flex_completion(tier="flex"):
    body = completion(cost=0.001)
    body["service_tier"] = tier
    return body


def test_flex_sends_service_tier_and_logs_reported_tier(settings):
    api = FakeAPI(lambda n, b: flex_completion("flex"))
    result = run_batch(make_batch(2, mode="flex"), settings=settings, transport=api.transport)
    assert all(b["service_tier"] == "flex" for b in api.chat_requests)
    assert [r["service_tier"] for r in rows_of(result)] == ["flex", "flex"]
    assert settings.flex_timeout_s == 600
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert "warnings" not in manifest["extra"]


def test_flex_warns_when_model_has_no_flex_endpoint(settings):
    api = FakeAPI(lambda n, b: flex_completion("default"))
    result = run_batch(make_batch(1, mode="flex"), settings=settings, transport=api.transport)
    assert rows_of(result)[0]["service_tier"] == "default"
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert "flex_not_honored" in manifest["extra"]["warnings"]


def capacity_error(n, body):
    if body.get("service_tier") == "flex":
        return httpx.Response(429, json={"error": {"message": "flex capacity exhausted"}})
    return flex_completion("default")


def test_flex_capacity_error_never_falls_back_silently(settings):
    api = FakeAPI(capacity_error)
    batch = make_batch(2, mode="flex", max_retries=2)
    result = run_batch(batch, settings=settings, transport=api.transport)
    assert [r["status"] for r in rows_of(result)] == ["error", "error"]
    assert "RateLimitError" in rows_of(result)[0]["error"]
    assert len(api.chat_requests) == 6  # 3 tries each, all of them flex
    assert all(b.get("service_tier") == "flex" for b in api.chat_requests)


def test_flex_fallback_is_opt_in_and_logged(settings):
    api = FakeAPI(capacity_error)
    batch = make_batch(1, mode="flex", flex_fallback=True, max_retries=1)
    result = run_batch(batch, settings=settings, transport=api.transport)
    row = rows_of(result)[0]
    assert row["status"] == "ok" and row["flex_fallback"] is True and row["service_tier"] == "default"
    assert "service_tier" not in api.chat_requests[-1]
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert "flex_fallback" in manifest["extra"]["warnings"]


def test_flex_403_is_surfaced_clearly_and_stops(settings):
    api = FakeAPI(lambda n, b: httpx.Response(403, json={"error": {"message": "no"}}))
    result = run_batch(
        make_batch(5, mode="flex", concurrency=1), settings=settings, transport=api.transport
    )
    assert result.state == "aborted_flex_forbidden" and len(api.chat_requests) == 1
    assert "does not allow service_tier 'flex'" in rows_of(result)[0]["error"]


def test_modes_need_a_provider_that_supports_them(settings, fake_api):
    batch = make_batch(1, mode="flex", provider_pin=None)
    batch.provider = "local"
    with pytest.raises(ValueError, match="flex"):
        run_batch(batch, settings=settings, transport=fake_api.transport)
    batch = make_batch(1, mode="batch", provider_pin=["novita"])
    batch.provider = "hf"
    with pytest.raises(ValueError, match="sync mode only"):
        run_batch(batch, settings=settings, transport=fake_api.transport)


def test_estimate_keeps_full_price_for_cap_and_shows_expected(settings, fake_api):
    sync = make_batch(4).estimate(settings=settings, transport=fake_api.transport)
    batch = make_batch(4, mode="batch").estimate(settings=settings, transport=fake_api.transport)
    assert batch.worst_usd == pytest.approx(sync.worst_usd)
    assert batch.expected_usd == pytest.approx(sync.typical_usd * 0.5)
    assert sync.expected_usd == pytest.approx(sync.typical_usd) and batch.mode == "batch"


# ---------------------------------------------------------------- batch ---------------------


class FakeBatchAPI:
    """Fakes OpenRouter's /batches endpoints.

    Statuses go validating -> in_progress -> completed over successive polls. Results are
    served newest-first and two per page, so ordering and pagination are both exercised.
    """

    def __init__(self, max_requests=None, post_status=None, break_polling=False):
        self.max_requests = max_requests
        self.post_status = post_status
        self.break_polling = break_polling
        self.posts: list[dict] = []
        self.raw_posts: list[bytes] = []
        self.batches: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self.result_pages = 0
        self.batch_cost = 0.01
        self.fail_item: str | None = None
        self.not_found_first = 0  # live: a just-submitted batch can 404 on the first polls
        self.transport = httpx.MockTransport(self.handle)

    def result_for(self, item):
        text = f"answer to {item['custom_id'][:6]}"
        body = completion(text, served_by="DeepInfra")
        # weights: longer prompts -> more tokens, so cost shares differ
        n = len(item["body"]["messages"][0]["content"])
        body["usage"] = {"prompt_tokens": n, "completion_tokens": 10, "total_tokens": n + 10}
        status = 200
        error = None
        if self.fail_item and item["body"]["messages"][0]["content"] == self.fail_item:
            status, error = 400, {"message": "bad request"}
        return {"custom_id": item["custom_id"], "response": {"status_code": status, "body": body},
                "error": error}  # fmt: skip

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        listing = listing_response(request)
        if listing is not None:
            return listing
        if request.method == "POST" and path.endswith("/batches"):
            self.raw_posts.append(request.content)
            body = json.loads(request.content)
            self.posts.append(body)
            if self.post_status:
                return httpx.Response(self.post_status, json={"error": "nope"})
            if self.max_requests and len(body["requests"]) > self.max_requests:
                return httpx.Response(413, json={"error": "too many requests"})
            batch_id = f"batch_{len(self.batches) + 1}"
            self.batches[batch_id] = body
            return httpx.Response(200, json={"id": batch_id, "status": "validating"})
        batch_id = path.split("/batches/")[1].split("/")[0]
        if path.endswith("/results"):
            return self.results(request, batch_id)
        if self.break_polling:
            raise RuntimeError("process killed while polling")
        if self.not_found_first > 0:
            self.not_found_first -= 1
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        n = len(self.batches[batch_id]["requests"])
        status = ["validating", "in_progress", "completed"][min(self.polls[batch_id] - 1, 2)]
        data = {"id": batch_id, "status": status,
                "request_counts": {"total": n, "completed": n if status == "completed" else 0,
                                   "failed": 0}}  # fmt: skip
        if status == "completed":
            data["usage"] = {"cost": self.batch_cost * n / 3}
        return httpx.Response(200, json=data)

    def results(self, request, batch_id):
        self.result_pages += 1
        items = [self.result_for(i) for i in reversed(self.batches[batch_id]["requests"])]
        cursor = int(request.url.params.get("cursor", 0))
        page = items[cursor : cursor + 2]
        more = cursor + 2 < len(items)
        return httpx.Response(200, json={"data": page, "has_more": more,
                                         "next_cursor": str(cursor + 2) if more else None})  # fmt: skip


def test_batch_poll_tolerates_brief_404_after_submit(settings):
    api = FakeBatchAPI()
    api.not_found_first = 3
    result = run_batch(make_batch(2, mode="batch"), settings=settings, transport=api.transport)
    assert result.state == "finished" and result.counts["done"] == 2


def test_batch_full_lifecycle(settings):
    api = FakeBatchAPI()
    batch = make_batch(3, mode="batch", reasoning={"effort": "low"})
    result = run_batch(batch, settings=settings, transport=api.transport)

    assert result.state == "finished" and result.counts["done"] == 3
    # submit body: required key order, pinning shape, request_hash as custom_id
    sent = json.loads(api.raw_posts[0])
    assert list(sent) == ["endpoint", "model", "provider", "completion_window", "requests"]
    assert sent["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
    assert sent["completion_window"] == "24h" and sent["model"] == "test/model"
    ids = [r["custom_id"] for r in sent["requests"]]
    assert ids == [row["request_hash"] for row in sorted(rows_of(result), key=lambda r: r["item_id"])]
    assert sent["requests"][0]["body"]["reasoning"] == {"effort": "low"}
    # polled through validating, in_progress, completed; results paginated (2 pages for 3 items)
    assert api.polls["batch_1"] == 3 and api.result_pages == 2
    # out-of-order results matched back by custom_id
    rows = {r["item_id"]: r for r in rows_of(result)}
    for item_id, row in rows.items():
        assert row["status"] == "ok" and row["response_text"].startswith("answer to")
        assert row["request_hash"][:6] in row["response_text"], item_id
    # cost: batch-level 0.01 shared by token count
    assert sum(r["cost_usd"] for r in rows.values()) == pytest.approx(0.01)
    assert {r["cost_source"] for r in rows.values()} == {"batch_apportioned"}
    assert rows["s00"]["cost_usd"] == pytest.approx(0.01 / 3)  # equal token counts here
    assert sum(e["cost_usd"] for e in read_entries(settings.spend_path)) == pytest.approx(0.01)
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert manifest["extra"]["batches"][0]["id"] == "batch_1" and manifest["state"] == "finished"
    assert manifest["extra"]["batches"][0]["collected"] is True


def test_cost_is_shared_by_token_count():
    from harness.modes.batch import BatchMode

    parsed = {
        "a": {"prompt_tokens": 10, "completion_tokens": 10},
        "b": {"prompt_tokens": 30, "completion_tokens": 30},
    }
    BatchMode._apportion_cost(parsed, 0.04)
    assert parsed["a"]["cost_usd"] == pytest.approx(0.01)
    assert parsed["b"]["cost_usd"] == pytest.approx(0.03)
    assert parsed["a"]["cost_source"] == "batch_apportioned"


def test_cache_hits_are_excluded_before_submitting(settings, fake_api):
    run_batch(make_batch(1), settings=settings, transport=fake_api.transport)  # sync, item s00
    api = FakeBatchAPI()
    result = run_batch(make_batch(3, mode="batch"), settings=settings, transport=api.transport)
    assert len(api.posts[0]["requests"]) == 2
    statuses = sorted(r["status"] for r in rows_of(result))
    assert statuses == ["cached", "ok", "ok"]


def test_resume_from_persisted_batch_id_does_not_resubmit(settings):
    broken = FakeBatchAPI(break_polling=True)
    batch = make_batch(3, mode="batch")
    with pytest.raises(RuntimeError, match="killed"):
        run_batch(batch, settings=settings, transport=broken.transport)
    run_dirs = list((settings.root / "runs" / batch.name).iterdir())
    assert len(run_dirs) == 1
    saved = json.loads((run_dirs[0] / "manifest.json").read_text())
    assert saved["extra"]["batches"][0]["id"] == "batch_1"  # saved right after submit
    progress = json.loads((run_dirs[0] / "progress.json").read_text())
    assert progress["batch_ids"] == ["batch_1"]
    shown = CliRunner().invoke(app, ["status", str(settings.root)])
    assert "batch_1" in shown.output

    # Back later: the server still knows batch_1. A second run must poll, not POST.
    healthy = FakeBatchAPI()
    healthy.batches["batch_1"] = broken.batches["batch_1"]
    result = run_batch(batch, settings=settings, transport=healthy.transport)
    assert healthy.posts == [] and result.run_dir == run_dirs[0]
    assert result.counts["done"] == 3 and result.state == "finished"
    assert len(list((settings.root / "runs" / batch.name).iterdir())) == 1


def test_batch_collect_command_finishes_a_run(settings):
    broken = FakeBatchAPI(break_polling=True)
    batch = make_batch(2, mode="batch")
    with pytest.raises(RuntimeError):
        run_batch(batch, settings=settings, transport=broken.transport)
    run_dir = next((settings.root / "runs" / batch.name).iterdir())
    assert (run_dir / "batch.json").is_file()  # what batch-collect reads
    healthy = FakeBatchAPI()
    healthy.batches["batch_1"] = broken.batches["batch_1"]
    from harness.models import Batch

    saved = Batch.model_validate_json((run_dir / "batch.json").read_text())
    result = run_batch(saved, settings=settings, transport=healthy.transport, resume_dir=run_dir)
    assert result.counts["done"] == 2 and healthy.posts == []
    missing = CliRunner().invoke(app, ["batch-collect", str(settings.root)])
    assert missing.exit_code == 1


def test_413_splits_the_batch_and_collects_every_part(settings):
    api = FakeBatchAPI(max_requests=2)
    result = run_batch(make_batch(5, mode="batch"), settings=settings, transport=api.transport)
    sizes = [len(p["requests"]) for p in api.posts]
    assert sizes == [5, 2, 3, 1, 2]  # 5 too big -> 2 ok, 3 too big -> 1 and 2
    assert len(api.batches) == 3 and result.counts["done"] == 5
    assert sorted(r["item_id"] for r in rows_of(result)) == [f"s{i:02d}" for i in range(5)]
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert len(manifest["extra"]["batches"]) == 3
    assert result.total_cost_usd == pytest.approx(0.01 * 5 / 3)


def test_batch_402_insufficient_balance(settings):
    api = FakeBatchAPI(post_status=402)
    with pytest.raises(BatchApiError, match="402"):
        run_batch(make_batch(2, mode="batch"), settings=settings, transport=api.transport)
    run_dir = next((settings.root / "runs" / "test-batch").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["state"] == "failed" and "402" in manifest["extra"]["error"]


def test_batch_item_errors_are_logged_not_cached(settings):
    api = FakeBatchAPI()
    api.fail_item = "question 1"
    result = run_batch(make_batch(3, mode="batch"), settings=settings, transport=api.transport)
    rows = {r["item_id"]: r for r in rows_of(result)}
    assert rows["s01"]["status"] == "error" and "bad request" in rows["s01"]["error"]
    assert result.counts["errors"] == 1
    again = FakeBatchAPI()
    run_batch(make_batch(3, mode="batch"), settings=settings, transport=again.transport)
    assert len(again.posts[0]["requests"]) == 1  # only the failed item is re-sent


def test_batch_cap_uses_full_sync_price(settings):
    api = FakeBatchAPI()
    big = make_batch(2, mode="batch")
    for r in big.requests:
        r.params["max_tokens"] = 20_000_000
    with pytest.raises(RefusedToRun, match="batch cap"):
        run_batch(big, settings=settings, transport=api.transport)
    assert api.posts == []


# ------------------------------------------- service_tier "batch" and the parse-bug safety net -----


def anthropic_style_api(tier="batch"):
    """OpenRouter results for Anthropic models say service_tier: "batch"."""
    api = FakeBatchAPI()
    original = api.result_for

    def with_tier(item):
        line = original(item)
        line["response"]["body"]["service_tier"] = tier
        return line

    api.result_for = with_tier
    return api


def ledger_for(settings, batch_id):
    return [e for e in read_entries(settings.spend_path) if e.get("batch_id") == batch_id]


def test_anthropic_style_service_tier_batch_parses(settings):
    api = anthropic_style_api("batch")
    result = run_batch(make_batch(3, mode="batch"), settings=settings, transport=api.transport)
    rows = rows_of(result)
    assert result.status == "completed" and result.counts["errors"] == 0
    assert {r["status"] for r in rows} == {"ok"}
    assert {r["service_tier"] for r in rows} == {"batch"}  # the raw value is kept in the log
    assert all(r["response_text"].startswith("answer to") for r in rows)


def test_unknown_service_tier_does_not_break_sync_or_flex(settings):
    for mode in ("sync", "flex"):
        api = FakeAPI(lambda n, body: {**completion(cost=0.001), "service_tier": "batch"})
        result = run_batch(
            make_batch(2, mode=mode, name=f"t-{mode}"), settings=settings, transport=api.transport
        )
        assert result.counts["errors"] == 0, mode
        assert {r["service_tier"] for r in rows_of(result)} == {"batch"}


def break_parser(monkeypatch):
    from harness.modes.batch import BatchMode

    def boom(item, prices):
        raise ValueError("simulated parse bug")

    monkeypatch.setattr(BatchMode, "_parse_item", staticmethod(boom))


def test_raw_output_saved_before_parsing_and_spend_survives_parse_failure(settings, monkeypatch):
    api = FakeBatchAPI()
    api.batch_cost = 0.03  # batch cost = 0.03 * n / 3 = 0.03 for 3 requests
    break_parser(monkeypatch)
    result = run_batch(make_batch(3, mode="batch"), settings=settings, transport=api.transport)
    assert result.counts["errors"] == 3 and result.status == "failed"
    raw = [json.loads(x) for x in (result.run_dir / "batch_output.jsonl").read_text().splitlines()]
    assert len(raw) == 3
    sent = {r["custom_id"] for r in api.batches["batch_1"]["requests"]}
    assert {r["custom_id"] for r in raw} == sent
    assert all(r["response"]["body"]["choices"][0]["message"]["content"] for r in raw)
    # real batch cost recorded once even though every row failed to parse
    entries = ledger_for(settings, "batch_1")
    assert len(entries) == 1 and entries[0]["cost_usd"] == pytest.approx(0.03)
    assert entries[0]["cost_source"] == "batch_reported"


def test_recollect_recovers_errors_without_double_counting(settings, monkeypatch):
    api = anthropic_style_api("batch")
    batch = make_batch(3, mode="batch")
    with monkeypatch.context() as m:
        break_parser(m)
        broken = run_batch(batch, settings=settings, transport=api.transport)
    assert broken.counts["errors"] == 3
    # now the "fix" is in: re-collect the same run folder
    fixed = run_batch(batch, settings=settings, transport=api.transport, resume_dir=broken.run_dir)
    assert len(api.posts) == 1  # nothing was resubmitted
    assert fixed.counts["errors"] == 0 and fixed.counts["done"] == 3
    assert fixed.status == "completed" and fixed.exit_code == 0
    lines = rows_of(fixed)
    assert [r["status"] for r in lines] == ["error"] * 3 + ["ok"] * 3  # history kept, appended
    assert len(ledger_for(settings, "batch_1")) == 1  # no double count
    assert len((fixed.run_dir / "batch_output.jsonl").read_text().splitlines()) == 3
    # a third pass is a no-op
    again = run_batch(batch, settings=settings, transport=api.transport, resume_dir=fixed.run_dir)
    assert len(rows_of(again)) == 6 and len(ledger_for(settings, "batch_1")) == 1
    assert again.counts["done"] == 3 and again.counts["errors"] == 0
    manifest = json.loads((fixed.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_offline_reparse_uses_saved_output_and_no_network(settings, monkeypatch):
    api = anthropic_style_api("batch")
    batch = make_batch(3, mode="batch")
    with monkeypatch.context() as m:
        break_parser(m)
        broken = run_batch(batch, settings=settings, transport=api.transport)
    calls_before = api.polls["batch_1"], api.result_pages
    # no transport and the autouse fixture forbids sockets: any network use fails the test
    fixed = run_batch(batch, settings=settings, resume_dir=broken.run_dir, offline=True)
    assert (api.polls["batch_1"], api.result_pages) == calls_before
    assert fixed.counts["errors"] == 0 and fixed.status == "completed"
    assert {r["status"] for r in list(rows_of(fixed))[3:]} == {"ok"}
    assert len(ledger_for(settings, "batch_1")) == 1  # cost came from the manifest, once


def test_offline_without_saved_output_is_refused(settings):
    api = FakeBatchAPI(break_polling=True)
    batch = make_batch(2, mode="batch")
    with pytest.raises(RuntimeError):
        run_batch(batch, settings=settings, transport=api.transport)
    run_dir = next((settings.root / "runs" / batch.name).iterdir())
    with pytest.raises(ValueError, match="batch_output.jsonl"):
        run_batch(batch, settings=settings, resume_dir=run_dir, offline=True)
