"""The native Anthropic provider against a fake Messages API (httpx2 transport; no network)."""

import json

import httpx2
import pytest
from typer.testing import CliRunner

from harness import run_batch
from harness.anthropic_api import map_params, map_reasoning, model_info, read_message
from harness.cli import app
from harness.config import load_providers
from harness.engine import RefusedToRun
from harness.models import Batch, Request
from harness.reparse import reparse_run
from harness.spend import read_entries

PROVIDER = load_providers()["anthropic"]
MODEL = "claude-haiku-5-5"


def usage(inp=1000, out=500, thinking=None, **extra):
    u = {"input_tokens": inp, "output_tokens": out, "cache_creation_input_tokens": 0,
         "cache_read_input_tokens": 0, "service_tier": "standard", **extra}  # fmt: skip
    if thinking is not None:
        u["output_tokens_details"] = {"thinking_tokens": thinking}
    return u


def message(text="42", thinking=None, model=MODEL, redacted=False, **kw):
    content = []
    if thinking:
        content.append({"type": "thinking", "thinking": thinking, "signature": "sig=="})
    if redacted:
        content.append({"type": "redacted_thinking", "data": "ENC"})
    content.append({"type": "text", "text": text})
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": "end_turn", "stop_sequence": None,
            "usage": kw.pop("usage_", usage(**kw))}  # fmt: skip


class FakeAnthropic:
    """Pretends to be api.anthropic.com: messages, message batches and the models list."""

    def __init__(self, behavior=None, polls_before_end=1, model_found=True):
        self.behavior = behavior or (lambda n, body: message())
        self.messages: list[dict] = []
        self.headers: list = []
        self.batches: dict[str, list[dict]] = {}
        self.batch_creates = 0
        self.polls = 0
        self.polls_before_end = polls_before_end
        self.model_found = model_found
        self.models_calls = 0
        self.result_overrides: dict[str, dict] = {}
        self.transport = httpx2.MockTransport(self.handle)

    def handle(self, request):
        path, method = request.url.path, request.method
        if path.startswith("/v1/models/"):
            self.models_calls += 1
            if not self.model_found:
                return httpx2.Response(404, json={"type": "error", "error": {
                    "type": "not_found_error", "message": "model: nope"}})  # fmt: skip
            return httpx2.Response(200, json={"id": path.split("/")[-1], "type": "model",
                                              "display_name": "Fake", "created_at": "2026-01-01T00:00:00Z"})  # fmt: skip
        if path == "/v1/messages" and method == "POST":
            body = json.loads(request.content)
            self.messages.append(body)
            self.headers.append(request.headers)
            result = self.behavior(len(self.messages), body)
            if isinstance(result, httpx2.Response):
                return result
            return httpx2.Response(200, json=result, headers={"request-id": "req_1"})
        if path == "/v1/messages/batches" and method == "POST":
            self.batch_creates += 1
            bid = f"msgbatch_{self.batch_creates}"
            self.batches[bid] = json.loads(request.content)["requests"]
            return httpx2.Response(200, json=self.batch_obj(bid, "in_progress"))
        if path.startswith("/v1/messages/batches/") and path.endswith("/results"):
            bid = path.split("/")[-2]
            lines = []
            for item in self.batches[bid]:
                cid = item["custom_id"]
                result = self.result_overrides.get(cid) or {
                    "type": "succeeded", "message": self.behavior(1, item["params"])}
                lines.append(json.dumps({"custom_id": cid, "result": result}))
            return httpx2.Response(200, text="\n".join(lines) + "\n",
                                   headers={"content-type": "application/binary"})  # fmt: skip
        if path.startswith("/v1/messages/batches/") and method == "GET":
            bid = path.split("/")[-1]
            self.polls += 1
            ended = self.polls > self.polls_before_end
            return httpx2.Response(200, json=self.batch_obj(bid, "ended" if ended else "in_progress"))
        return httpx2.Response(500, json={"error": f"unhandled {method} {path}"})

    def batch_obj(self, bid, status):
        n = len(self.batches.get(bid, []))
        return {"id": bid, "type": "message_batch", "processing_status": status,
                "created_at": "2026-12-02T00:00:00Z", "expires_at": "2026-12-03T00:00:00Z",
                "ended_at": None, "archived_at": None, "cancel_initiated_at": None,
                "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"
                if status == "ended" else None,
                "request_counts": {"processing": 0 if status == "ended" else n,
                                   "succeeded": n if status == "ended" else 0,
                                   "errored": 0, "canceled": 0, "expired": 0}}  # fmt: skip


@pytest.fixture(autouse=True)
def anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


def make(n=2, name="ant", model=MODEL, **kw) -> Batch:
    kw.setdefault("provider", "anthropic")
    reqs = [
        Request(item_id=f"s{i}", condition="c", run=0, seed=i,
                messages=[{"role": "system", "content": "Be brief."},
                          {"role": "user", "content": f"q{i}"}],
                params={"max_tokens": 100, "stop": "END"})
        for i in range(n)
    ]  # fmt: skip
    return Batch(name=name, model=model, requests=reqs, **kw)


def rows(result):
    return [json.loads(x) for x in (result.run_dir / "calls.jsonl").read_text().splitlines()]


def manifest(result):
    return json.loads((result.run_dir / "manifest.json").read_text())


# ------------------------------------------------------------------ mapping ----------------


SAMPLING_MODEL = "claude-opus-4-8"  # accepts temperature/top_p/top_k


def test_params_map_to_messages_api():
    out = map_params({"temperature": 0.2, "top_p": 0.9, "top_k": 5, "max_tokens": 7, "stop": "X"},
                     model_info(PROVIDER, SAMPLING_MODEL), SAMPLING_MODEL)  # fmt: skip
    assert out == {"temperature": 0.2, "top_p": 0.9, "top_k": 5, "max_tokens": 7,
                   "stop_sequences": ["X"]}  # fmt: skip
    assert map_params({"stop": ["a", "b"]}, model_info(PROVIDER, MODEL), MODEL)["stop_sequences"] == ["a", "b"]
    assert map_params({}, model_info(PROVIDER, MODEL), MODEL)["max_tokens"] == 1024


def test_unknown_params_and_sampling_refused():
    with pytest.raises(RefusedToRun, match=r"\['presence_penalty'\]"):
        map_params({"presence_penalty": 1}, model_info(PROVIDER, MODEL), MODEL)
    with pytest.raises(RefusedToRun, match="rejects sampling params"):
        map_params({"temperature": 0}, model_info(PROVIDER, "claude-opus-5-5"), "claude-opus-5-5")
    for m in ("claude-haiku-5-5", "claude-sonnet-5-5"):  # API 400s on temperature (grounding-gap, 2026-12-02)
        with pytest.raises(RefusedToRun, match="rejects sampling params"):
            map_params({"temperature": 0}, model_info(PROVIDER, m), m)
    assert model_info(PROVIDER, "claude-opus-4-5-20251101")["input"] == 5.0


@pytest.mark.parametrize("setting,expected", [
    (None, {}),
    ({"effort": "low"}, {"thinking": {"type": "adaptive", "display": "summarized"},
                         "output_config": {"effort": "low"}}),
    ({"effort": "minimal"}, {"thinking": {"type": "adaptive", "display": "summarized"},
                             "output_config": {"effort": "low"}}),
    ({"effort": "max"}, {"thinking": {"type": "adaptive", "display": "summarized"},
                         "output_config": {"effort": "max"}}),
    ({"effort": "none"}, {"thinking": {"type": "disabled"}}),
    ({"enabled": False}, {"thinking": {"type": "disabled"}}),
    ({"enabled": True}, {"thinking": {"type": "adaptive", "display": "summarized"}}),
])  # fmt: skip
def test_reasoning_mapping_adaptive(setting, expected):
    assert map_reasoning(setting, model_info(PROVIDER, MODEL), MODEL, 4000) == expected


def test_reasoning_mapping_refusals():
    opus = model_info(PROVIDER, "claude-opus-5-5")
    with pytest.raises(RefusedToRun, match="mandatory"):
        map_reasoning({"effort": "none"}, opus, "claude-opus-5-5", 1000)
    with pytest.raises(RefusedToRun, match="no exact equivalent"):
        map_reasoning({"max_tokens": 2048}, opus, "claude-opus-5-5", 8000)
    with pytest.raises(RefusedToRun, match="Unsupported reasoning key"):
        map_reasoning({"exclude": True}, opus, "claude-opus-5-5", 8000)
    with pytest.raises(RefusedToRun, match="does not accept effort 'xhigh'"):
        map_reasoning({"effort": "xhigh"}, model_info(PROVIDER, "claude-opus-4-6"), "claude-opus-4-6", 8000)


def test_reasoning_mapping_budget_model_uses_openrouter_formula():
    info = model_info(PROVIDER, "claude-haiku-4-5")
    low = map_reasoning({"effort": "low"}, info, "claude-haiku-4-5", 10000)
    assert low == {"thinking": {"type": "enabled", "budget_tokens": 2000}}
    assert map_reasoning({"effort": "max"}, info, "claude-haiku-4-5", 10000)["thinking"]["budget_tokens"] == 9500
    assert map_reasoning({"effort": "minimal"}, info, "claude-haiku-4-5", 2000)["thinking"]["budget_tokens"] == 1024  # floor
    assert map_reasoning({"max_tokens": 4096}, info, "claude-haiku-4-5", 8000)["thinking"]["budget_tokens"] == 4096
    with pytest.raises(RefusedToRun, match="strictly higher"):
        map_reasoning({"effort": "low"}, info, "claude-haiku-4-5", 1024)


# ------------------------------------------------------------------ sync -------------------


def test_sync_sends_native_request_and_logs_everything(settings):
    api = FakeAnthropic(lambda n, b: message("hello", thinking="pondering",
                                             usage_=usage(1000, 500, thinking=200)))
    batch = make(2, reasoning={"effort": "low"})
    result = run_batch(batch, settings=settings, transport=api.transport)
    sent = api.messages[0]
    assert sent["model"] == MODEL and sent["system"] == "Be brief."
    assert sent["messages"] == [{"role": "user", "content": sent["messages"][0]["content"]}]
    assert sent["stop_sequences"] == ["END"] and sent["max_tokens"] == 100 and "temperature" not in sent
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": "low"}
    assert "seed" not in sent and "stream" not in sent
    assert api.headers[0]["authorization"] == "Bearer sk-ant-test"
    r = rows(result)[0]
    assert (r["status"], r["provider"], r["served_by"], r["served_model"]) == ("ok", "anthropic", "Anthropic", MODEL)
    assert r["response_text"] == "hello" and r["reasoning_content"] == "pondering"
    assert r["reasoning_kind"] == "summary" and r["reasoning_tokens"] == 200
    assert r["reasoning_tokens_source"] == "reported"
    assert r["reasoning_details"][0]["type"] == "reasoning.summary"
    assert r["reasoning_details"][0]["signature"] == "sig=="
    assert (r["prompt_tokens"], r["completion_tokens"], r["finish_reason"]) == (1000, 500, "stop")
    assert r["reasoning_setting"] == {"effort": "low"} and r["stop_reason"] == "end_turn"
    assert r["cost_source"] == "estimated_from_usage"
    assert r["cost_usd"] == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6)
    assert result.total_cost_usd == pytest.approx(2 * r["cost_usd"])
    responses = (result.run_dir / "responses.jsonl").read_text().splitlines()
    assert len(responses) == 2 and json.loads(responses[0])["body"]["type"] == "message"
    extra = manifest(result)["extra"]
    assert extra["anthropic"]["mapping_version"] == "openrouter-equivalent-v1"
    assert extra["anthropic"]["reasoning_setting"] == {"effort": "low"}
    assert extra["anthropic"]["sent_for_last_request"]["output_config"] == {"effort": "low"}
    assert extra["anthropic"]["served_models"] == [MODEL]
    assert extra["anthropic"]["price_table_date"] == "2026-11-03"
    assert "seed_ignored" in extra["warnings"]
    led = [e for e in read_entries(settings.spend_path) if e.get("provider") == "anthropic"]
    assert led and led[-1]["cost_source"] == {"estimated_from_usage": 2}


def test_redacted_thinking_is_kept_and_served_model_mismatch_warns(settings):
    api = FakeAnthropic(lambda n, b: message("x", redacted=True, model="claude-haiku-5-5-20261001"))
    result = run_batch(make(1), settings=settings, transport=api.transport)
    r = rows(result)[0]
    assert r["reasoning_kind"] == "encrypted_only" and r["reasoning_details"][0]["data"] == "ENC"
    assert r["served_model"] == "claude-haiku-5-5-20261001"
    assert "served_model_differs" in manifest(result)["extra"]["warnings"]


def test_cache_read_write_and_long_prompt_cost():
    u = usage(1000, 100, cache_read_input_tokens=2000, cache_creation_input_tokens=400,
              cache_creation={"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 100})  # fmt: skip
    got = read_message(message(usage_=u), PROVIDER, "claude-opus-5-5")
    expected = (1000 * 4 + 2000 * 4 * 0.1 + 300 * 4 * 1.25 + 100 * 4 * 2.0 + 100 * 20) / 1e6
    assert got["cost_usd"] == pytest.approx(expected)
    assert got["prompt_tokens"] == 3400 and (got["cache_read_tokens"], got["cache_write_tokens"]) == (2000, 400)
    assert read_message(message(usage_=u), PROVIDER, "claude-opus-5-5", batch=True)["cost_usd"] == pytest.approx(expected / 2)
    long = read_message(message(usage_=usage(150_000, 1000)), PROVIDER, MODEL)
    assert long["cost_usd"] == pytest.approx((150_000 * 0.50 + 1000 * 2.50) / 1e6)
    assert read_message(message(), PROVIDER, "claude-unknown-9")["cost_usd"] is None


def test_sync_retries_429_with_retry_after_and_529(settings):
    def behavior(n, body):
        if n == 1:
            return httpx2.Response(429, headers={"retry-after": "0"},
                                   json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})  # fmt: skip
        if n == 2:
            return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        return message()

    api = FakeAnthropic(behavior)
    result = run_batch(make(1), settings=settings, transport=api.transport)
    r = rows(result)[0]
    assert r["status"] == "ok" and r["attempts"] == 3
    statuses = [json.loads(x)["status_code"] for x in (result.run_dir / "responses.jsonl").read_text().splitlines()]
    assert statuses == [429, 529, 200]


def test_sync_400_is_not_retried_and_auth_error_stops_run(settings):
    api = FakeAnthropic(lambda n, b: httpx2.Response(400, json={"type": "error", "error": {
        "type": "invalid_request_error", "message": "bad"}}))  # fmt: skip
    result = run_batch(make(1), settings=settings, transport=api.transport)
    assert rows(result)[0]["status"] == "error" and len(api.messages) == 1
    auth = FakeAnthropic(lambda n, b: httpx2.Response(401, json={"type": "error", "error": {
        "type": "authentication_error", "message": "invalid x-api-key"}}))  # fmt: skip
    result = run_batch(make(5, name="auth", concurrency=1), settings=settings, transport=auth.transport, strict_preflight=False)
    assert result.state == "aborted_auth_error" and len(auth.messages) < 5


def test_refusals_before_any_call(settings):
    api = FakeAnthropic()
    with pytest.raises(ValueError, match="no flex tier"):
        run_batch(make(1, mode="flex"), settings=settings, transport=api.transport)
    with pytest.raises(ValueError, match="no routing"):
        run_batch(make(1, provider_pin=["anthropic"]), settings=settings, transport=api.transport)
    with pytest.raises(RefusedToRun, match="OpenRouter model id"):
        run_batch(make(1, model="anthropic/claude-opus-5.5"), settings=settings, transport=api.transport)
    with pytest.raises(RefusedToRun, match="mandatory"):
        run_batch(make(1, model="claude-sonnet-5-5", reasoning={"effort": "none"}),
                  settings=settings, transport=api.transport)  # fmt: skip
    assert api.messages == [] and api.batch_creates == 0


def test_cache_key_differs_from_openrouter(settings):
    from harness.cache import request_hash

    a = make(1)
    b = a.model_copy(update={"provider": "openrouter"})
    assert request_hash(a, a.requests[0]) != request_hash(b, b.requests[0])


def test_unpriced_model_needs_approval(settings):
    api = FakeAnthropic()
    with pytest.raises(RefusedToRun, match="No price known"):
        run_batch(make(1, model="claude-unknown-9"), settings=settings, transport=api.transport)


def test_batch_cap_default_is_ten_dollars(settings):
    limits = settings.source_limits("anthropic")
    assert (limits.batch_cap_usd, limits.checkpoint_usd) == (10.0, 25.0)


# ------------------------------------------------------------------ preflight --------------


def test_preflight_uses_models_api(settings):
    api = FakeAnthropic()
    run_batch(make(1), settings=settings, transport=api.transport)
    assert api.models_calls == 1
    gone = FakeAnthropic(model_found=False)
    with pytest.raises(RefusedToRun, match="not served on anthropic"):
        run_batch(make(1, name="gone", model="claude-haiku-9-9"), settings=settings, transport=gone.transport, approve=True)
    assert gone.messages == []


def test_preflight_without_key_warns_and_runs_into_key_error(settings, monkeypatch, caplog):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    report = make(1).preflight(settings=settings, transport=FakeAnthropic().transport)
    assert report.skipped and "ANTHROPIC_API_KEY" in report.skipped
    with pytest.raises(RefusedToRun, match="strict_preflight"):
        make(1).preflight(settings=settings, transport=FakeAnthropic().transport, strict_preflight=True)


def test_check_command_reports_flex_refusal(settings, tmp_path):
    batch = make(1, mode="flex")
    path = tmp_path / "b.jsonl"
    batch.to_file(path)
    out = CliRunner().invoke(app, ["check", str(path), "--config", str(settings.root / "harness.toml")])
    assert out.exit_code != 0


# ------------------------------------------------------------------ batch ------------------


def batch_of(n=3, **kw):
    return make(n, mode="batch", **kw)


def test_batch_lifecycle(settings):
    api = FakeAnthropic(lambda n, b: message("hi", thinking="t", usage_=usage(1000, 500, thinking=100)))
    result = run_batch(batch_of(3, reasoning={"effort": "high"}), settings=settings, transport=api.transport)
    assert api.batch_creates == 1 and len(api.batches["msgbatch_1"]) == 3
    item = api.batches["msgbatch_1"][0]
    assert len(item["custom_id"]) == 64 and item["params"]["system"] == "Be brief."
    assert item["params"]["output_config"] == {"effort": "high"}
    assert (result.run_dir / "batch_output.jsonl").is_file()
    raw = [json.loads(x) for x in (result.run_dir / "batch_output.jsonl").read_text().splitlines()]
    assert len(raw) == 3 and raw[0]["result"]["type"] == "succeeded"
    rs = rows(result)
    assert [r["status"] for r in rs] == ["ok"] * 3
    one = (1000 * 0.10 + 500 * 0.50) / 1e6 * 0.5
    assert rs[0]["cost_usd"] == pytest.approx(one) and rs[0]["cost_source"] == "estimated_from_usage"
    assert rs[0]["service_tier"] == "batch" and rs[0]["reasoning_content"] == "t"
    assert result.status == "completed"
    spends = [e for e in read_entries(settings.spend_path) if e.get("batch_id") == "msgbatch_1"]
    assert len(spends) == 1 and spends[0]["cost_usd"] == pytest.approx(3 * one)
    assert spends[0]["cost_source"] == "estimated_from_usage" and spends[0]["provider"] == "anthropic"
    m = manifest(result)
    assert m["extra"]["batches"][0]["collected"] is True
    assert m["extra"]["batches"][0]["cost_usd"] == pytest.approx(3 * one)
    assert m["extra"]["anthropic"]["batch_discount"] == 0.5
    assert m["extra"]["anthropic"]["served_models"] == ["claude-haiku-5-5"]  # live: was [] in batch mode


def test_batch_errored_expired_items_become_error_rows_and_are_not_billed(settings):
    api = FakeAnthropic()
    first = {}

    orig = api.handle

    def handle(request):
        resp = orig(request)
        if request.url.path == "/v1/messages/batches" and not first:
            first["ids"] = [i["custom_id"] for i in api.batches["msgbatch_1"]]
            api.result_overrides[first["ids"][0]] = {"type": "errored", "error": {
                "type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}}  # fmt: skip
            api.result_overrides[first["ids"][1]] = {"type": "expired"}
        return resp

    api.transport = httpx2.MockTransport(handle)
    result = run_batch(batch_of(3), settings=settings, transport=api.transport)
    rs = rows(result)
    assert sorted(r["status"] for r in rs) == ["error", "error", "ok"]
    assert any("expired" in (r["error"] or "") for r in rs) and any("nope" in (r["error"] or "") for r in rs)
    spend = [e for e in read_entries(settings.spend_path) if e.get("batch_id")]
    assert spend[0]["cost_usd"] == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6 * 0.5)


def test_batch_resume_does_not_resubmit_and_offline_reparse(settings):
    api = FakeAnthropic()
    result = run_batch(batch_of(2), settings=settings, transport=api.transport)
    # Simulate a process that died after submit: forget collection and the calls.
    mpath = result.run_dir / "manifest.json"
    m = json.loads(mpath.read_text())
    m["extra"]["batches"][0]["collected"] = False
    mpath.write_text(json.dumps(m))
    (result.run_dir / "calls.jsonl").write_text("")
    again = run_batch(batch_of(2), settings=settings, transport=api.transport)
    assert api.batch_creates == 1 and again.run_dir == result.run_dir
    assert [r["status"] for r in rows(again)] == ["ok", "ok"]
    # Offline: only re-parse the saved file, no network at all.
    dead = httpx2.MockTransport(lambda r: pytest.fail("network used offline"))
    off = run_batch(batch_of(2), settings=settings, transport=dead, resume_dir=result.run_dir, offline=True)
    assert off.run_dir == result.run_dir
    n_spend = [e for e in read_entries(settings.spend_path) if e.get("batch_id") == "msgbatch_1"]
    assert len(n_spend) == 1  # cost recorded once per batch


def test_batch_collect_cli(settings, tmp_path):
    api = FakeAnthropic()
    result = run_batch(batch_of(2), settings=settings, transport=api.transport)
    out = CliRunner().invoke(app, ["batch-collect", str(result.run_dir), "--offline"])
    assert out.exit_code == 0, out.output


def test_reparse_reads_anthropic_raw_files(settings):
    api = FakeAnthropic(lambda n, b: message("a", thinking="deep"))
    sync = run_batch(make(1, name="s"), settings=settings, transport=api.transport)
    assert reparse_run(sync.run_dir)["unchanged"] == 1
    bat = run_batch(batch_of(1, name="b", reasoning={"effort": "low"}), settings=settings, transport=api.transport)
    assert reparse_run(bat.run_dir)["unchanged"] == 1
