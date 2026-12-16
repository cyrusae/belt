"""reasoning_details, reasoning_kind, <think> splitting, responses.jsonl and `harness reparse`."""

import json

from typer.testing import CliRunner

from harness import run_batch
from harness.cli import app
from harness.engine import read_body, split_think
from harness.reparse import reparse_run
from tests.conftest import FakeAPI, completion, make_batch


def calls(run_dir):
    return [json.loads(x) for x in (run_dir / "calls.jsonl").read_text().splitlines()]


def with_details(details, text="ans", reasoning=None, tokens=9):
    body = completion(text=text, cost=0.001, reasoning=reasoning, reasoning_tokens=tokens)
    body["choices"][0]["message"]["reasoning_details"] = details
    return body


TEXT = {"type": "reasoning.text", "text": "step one. ", "signature": "s", "index": 0}
TEXT2 = {"type": "reasoning.text", "text": "step two.", "index": 1}
SUMMARY = {"type": "reasoning.summary", "summary": "short summary", "index": 0}
ENC = {"type": "reasoning.encrypted", "data": "AAAA", "index": 0}


def test_details_text_fills_reasoning_content():
    r = read_body(with_details([TEXT, TEXT2, ENC]), None)
    assert r["reasoning_content"] == "step one. step two."
    assert r["reasoning_kind"] == "raw"
    assert r["reasoning_details"] == [TEXT, TEXT2, ENC]  # raw list, every entry kept
    assert r["reasoning_tokens_source"] == "reported"


def test_details_summary():
    r = read_body(with_details([SUMMARY]), None)
    assert r["reasoning_content"] == "short summary" and r["reasoning_kind"] == "summary"


def test_details_encrypted_only():
    r = read_body(with_details([ENC]), None)
    assert r["reasoning_content"] is None and r["reasoning_kind"] == "encrypted_only"
    assert r["reasoning_details"] == [ENC]


def test_plain_reasoning_field_wins_and_no_reasoning_is_none():
    r = read_body(with_details([SUMMARY], reasoning="own text"), None)
    assert r["reasoning_content"] == "own text" and r["reasoning_kind"] == "summary"
    r = read_body(completion(cost=0.001), None)
    assert r["reasoning_kind"] == "none" and r["reasoning_details"] is None
    assert r["reasoning_tokens_source"] is None


def test_think_split():
    body = completion(text="<think>\nhmm\n</think>\n\nThe answer", cost=0.001)
    assert read_body(body, None)["response_text"].startswith("<think>")  # off by default
    r = read_body(body, None, split_think_tags=True)
    assert r["response_text"] == "The answer" and r["reasoning_content"] == "hmm"
    assert r["reasoning_kind"] == "raw" and r["reasoning_tokens_source"] == "estimated"
    assert r["reasoning_tokens"] == 1  # 5 completion tokens x 3/(3+10) chars
    # a reported count is kept
    body = completion(text="<think>a</think>b", reasoning_tokens=40)
    r = read_body(body, None, split_think_tags=True)
    assert r["reasoning_tokens"] == 40 and r["reasoning_tokens_source"] == "reported"


def test_split_think_edge_cases():
    assert split_think("no tags") == (None, "no tags")
    assert split_think("only thought</think>answer") == ("only thought", "answer")
    assert split_think("<think>cut off") == ("cut off", "")
    assert split_think("pre <think>x</think> post") == ("x", "pre  post")


def test_think_split_default_per_provider(settings):
    api = FakeAPI(lambda n, b: completion(text="<think>t</think>a", cost=0.001))
    res = run_batch(make_batch(1), settings=settings, transport=api.transport)
    assert calls(res.run_dir)[0]["response_text"] == "<think>t</think>a"  # openrouter: off
    on = make_batch(1, name="on", split_think_tags=True)
    on.requests[0].run = 1  # a new request, so it is not served from the cache
    res = run_batch(on, settings=settings, transport=api.transport)
    assert calls(res.run_dir)[0]["response_text"] == "a"


def test_sync_saves_raw_responses_and_warns(settings):
    def behavior(n, body):
        return with_details([ENC], tokens=12)

    api = FakeAPI(behavior)
    res = run_batch(make_batch(2), settings=settings, transport=api.transport)
    rows = calls(res.run_dir)
    assert rows[0]["reasoning_kind"] == "encrypted_only" and rows[0]["reasoning_details"] == [ENC]
    raw = [json.loads(x) for x in (res.run_dir / "responses.jsonl").read_text().splitlines()]
    assert len(raw) == 2
    assert {r["request_hash"] for r in raw} == {r["request_hash"] for r in rows}
    assert raw[0]["status_code"] == 200 and raw[0]["attempt"] == 1
    assert raw[0]["body"]["choices"][0]["message"]["reasoning_details"] == [ENC]
    assert res.reasoning_unsaved == 2  # reasoning tokens but no readable text
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["extra"]["reasoning_unsaved"] == 2


def test_no_warning_when_text_saved(settings):
    api = FakeAPI(lambda n, b: with_details([TEXT]))
    assert run_batch(make_batch(1), settings=settings, transport=api.transport).reasoning_unsaved == 0


def test_retry_attempts_are_saved(settings):
    import httpx

    api = FakeAPI(
        lambda n, b: httpx.Response(500, json={"error": "boom"}) if n == 1 else completion(cost=0.1)
    )
    res = run_batch(make_batch(1), settings=settings, transport=api.transport)
    raw = [json.loads(x) for x in (res.run_dir / "responses.jsonl").read_text().splitlines()]
    assert [(r["attempt"], r["status_code"]) for r in raw] == [(1, 500), (2, 200)]
    assert raw[0]["body"] == {"error": "boom"}


def test_batch_mode_details_from_batch_output(tmp_path):
    from harness.modes.batch import BatchMode

    item = {"custom_id": "x", "response": {"status_code": 200, "body": with_details([TEXT])}}
    r = BatchMode._parse_item(item, None)
    assert r["reasoning_content"] == "step one. " and r["reasoning_kind"] == "raw"


def test_reparse_from_responses_jsonl(settings):
    api = FakeAPI(lambda n, b: with_details([SUMMARY], text="<think>t</think>a"))
    res = run_batch(
        make_batch(2, name="rp"), settings=settings, transport=api.transport
    )
    # Simulate an old harness: strip the new parsed fields from the logged rows.
    path = res.run_dir / "calls.jsonl"
    old = []
    for r in calls(res.run_dir):
        r.update(reasoning_content=None, reasoning_details=None, reasoning_kind=None)
        old.append(json.dumps(r))
    path.write_text("\n".join(old) + "\n")
    out = reparse_run(res.run_dir)
    assert out == {"source": "responses.jsonl", "appended": 2, "unchanged": 0, "no_raw": 0}
    from harness.records import latest_rows

    rows = latest_rows(path).values()
    assert all(r["reasoning_content"] == "short summary" for r in rows)
    assert all(r["reasoning_kind"] == "summary" for r in rows)
    assert len(path.read_text().splitlines()) == 4  # old lines kept, corrected lines appended
    assert reparse_run(res.run_dir)["appended"] == 0  # idempotent
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["extra"]["reparses"][0]["rows_appended"] == 2


def test_reparse_calls_jsonl_fallback_splits_think(settings):
    api = FakeAPI(lambda n, b: completion(text="<think>why</think>yes", cost=0.001))
    res = run_batch(make_batch(1, name="fb"), settings=settings, transport=api.transport)
    (res.run_dir / "responses.jsonl").unlink()  # a run from before raw responses were saved
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    manifest["config"]["batch"]["provider"] = "modal"  # the split default depends on provider
    (res.run_dir / "manifest.json").write_text(json.dumps(manifest))
    out = reparse_run(res.run_dir)
    assert out["source"] == "calls.jsonl" and out["appended"] == 1 and out["no_raw"] == 1
    last = calls(res.run_dir)[-1]
    assert last["response_text"] == "yes" and last["reasoning_content"] == "why"
    assert last["reasoning_kind"] == "raw" and last["reasoning_tokens_source"] == "estimated"


def test_reparse_from_batch_output(settings):
    b = make_batch(1, name="bo")
    res = run_batch(b, settings=settings, transport=FakeAPI().transport)
    key = calls(res.run_dir)[0]["request_hash"]
    (res.run_dir / "responses.jsonl").unlink()
    item = {"custom_id": key, "response": {"status_code": 200, "body": with_details([TEXT])}}
    (res.run_dir / "batch_output.jsonl").write_text(json.dumps(item) + "\n")
    out = reparse_run(res.run_dir)
    assert out["source"] == "batch_output.jsonl" and out["appended"] == 1
    assert calls(res.run_dir)[-1]["reasoning_content"] == "step one. "
    assert calls(res.run_dir)[-1]["cost_usd"] == 0.001  # cost untouched


def test_reparse_cli(settings, tmp_path):
    res = run_batch(make_batch(1, name="cli"), settings=settings, transport=FakeAPI().transport)
    result = CliRunner().invoke(app, ["reparse", str(res.run_dir)])
    assert result.exit_code == 0 and "reparsed from responses.jsonl" in result.output
    missing = CliRunner().invoke(app, ["reparse", str(tmp_path / "nope")])
    assert missing.exit_code == 1


