"""Sending to Anthropic's Messages API: what is built, what is read, what is refused."""

import json
import re
from decimal import Decimal

import pytest

from belt import approvals, prices, runner, submit
from belt.providers import anthropic
from tests.hostile import AnthropicBatches, Hostile
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import approve, world  # noqa: F401

MODEL = "claude-haiku-5-5"
KEY = "sk-ant-test-0123456789abcdef"
PRICE = {"prompt_usd": Decimal("0.0000001"), "completion_usd": Decimal("0.0000005")}
SETUP = {"api_provider": "anthropic", "model": MODEL, "reasoning": {"effort": "low"}}
STORED = {"route_model_id": MODEL, "sampling": {}, "reasoning": {"effort": "low"},
          "backend": "anthropic-version 2026-10-21"}  # fmt: skip
ASK = [{"role": "system", "content": "Answer with one number."},
       {"role": "user", "content": "Rate the word 'stone' from 1 to 7."}]  # fmt: skip


def message(text: str | None = "6", **changes) -> dict:
    """What the Messages API sends back for one request."""
    body = {
        "id": "msg_01", "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                    *([{"type": "text", "text": text}] if text is not None else [])],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 30, "cache_creation_input_tokens": 0,
                  "cache_read_input_tokens": 0, "output_tokens": 12, "service_tier": "standard"},
    }  # fmt: skip
    body.update(changes)
    return body


def good(path: str) -> bytes:
    return json.dumps(message()).encode()


def lot(conn, order="ratings", setup=SETUP, messages=ASK, n=2, **item):  # noqa: F811
    items = [{"item_key": f"w{i}", "messages": [*messages[:-1], {
        "role": "user", "content": f"{messages[-1]['content']} ({i})"}], **item} for i in range(n)]  # fmt: skip
    return submit.submit_lot(conn, "trial", "scratch", order, setup, items,
                             {"max_tokens": 64})["lot_id"]  # fmt: skip


@pytest.fixture
def priced(conn, world):  # noqa: F811
    prices.record(conn, "anthropic", MODEL, PRICE["prompt_usd"], PRICE["completion_usd"], "test")
    conn.commit()
    return world


# ---- building -------------------------------------------------------------------------------


def test_the_request_is_what_the_messages_api_takes():
    sent = anthropic.build(STORED, {"messages": ASK}, {"max_tokens": 64}, seed=7)
    assert sent == {
        "model": MODEL, "max_tokens": 64, "system": "Answer with one number.",
        "messages": [ASK[1]], "output_config": {"effort": "low"},
    }  # fmt: skip  (no seed, no stream, no fallbacks, no sampling)
    assert anthropic.headers(KEY, STORED) == {"x-api-key": KEY, "anthropic-version": "2026-10-21"}


def test_sampling_settings_go_on_the_api_version_that_still_takes_them():
    old = {"route_model_id": "claude-sonnet-4-6", "sampling": {"temperature": 0.2},
           "backend": "anthropic-version 2023-06-01"}  # fmt: skip
    sent = anthropic.build(old, {"messages": ASK[1:]}, {"max_tokens": 8}, None)
    assert sent["temperature"] == 0.2 and "system" not in sent
    assert anthropic.headers(KEY, old)["anthropic-version"] == "2023-06-01"
    assert anthropic.check_setup({"sampling": {"top_p": 0.9}}) == {
        "backend": "anthropic-version 2023-06-01"}  # fmt: skip
    assert anthropic.check_setup({}) == {"backend": "anthropic-version 2026-10-21"}
    for bad, why in (
        ({"sampling": {"temperature": 0}, "api_version": "2026-10-21"}, "rejects temperature"),
        ({"sampling": {"seed": 1}}, "may set only"),
        ({"inference_provider": "Someone"}, "only one serving"),
        ({"reasoning": {"budget": 5}}, "'reasoning' for Anthropic"),
        ({"api_version": "2024-01-01"}, "is one of"),
    ):
        with pytest.raises(ValueError, match=why):
            anthropic.check_setup(bad)


# ---- reading --------------------------------------------------------------------------------


def test_an_answer_is_read_and_its_cost_worked_out_from_tokens():
    got = anthropic.read(message(), STORED, PRICE)
    assert (got["status"], got["response_text"], got["finish_reason"]) == ("ok", "6", "end_turn")
    assert (got["prompt_tokens"], got["completion_tokens"]) == (30, 12)
    assert got["cost_usd"] == 30 * PRICE["prompt_usd"] + 12 * PRICE["completion_usd"]
    assert got["cost_source"] == "worked out from tokens at the recorded price"
    assert (got["served_by"], got["served_model"], got["service_tier"]) == (
        "anthropic", MODEL, "standard")  # fmt: skip
    assert got["flags"] == [] and got["reasoning_text"] is None  # thinking came back empty

    dated = anthropic.read(message(model=MODEL + "-20261001"), STORED, PRICE)
    assert dated["status"] == "ok"
    shown = message()
    shown["content"][0]["thinking"] = "Stone is concrete."
    assert anthropic.read(shown, STORED, PRICE)["reasoning_text"] == "Stone is concrete."
    assert got["reasoning_tokens"] is None
    shown["usage"]["output_tokens_details"] = {"thinking_tokens": 9}
    assert anthropic.read(shown, STORED, PRICE)["reasoning_tokens"] == 9
    assert anthropic.read(shown, STORED, PRICE)["cost_usd"] == got["cost_usd"]  # counted once
    shown["usage"]["output_tokens_details"] = {"thinking_tokens": "many"}
    assert anthropic.read(shown, STORED, PRICE)["reasoning_tokens"] is None
    asks = {**STORED, "reasoning": {"thinking": {"type": "adaptive", "display": "summarized"},
                                    "effort": "high"}}  # fmt: skip
    sent = anthropic.build(asks, {"messages": ASK}, {"max_tokens": 50}, None)
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": "high"}
    assert anthropic.read(message(), STORED, None)["cost_usd"] is None  # caller assumes the worst


@pytest.mark.parametrize(("changes", "flag", "text"), [
    ({"stop_reason": "max_tokens"}, "truncated", "6"),
    ({"stop_reason": "refusal", "content": [],
      "stop_details": {"type": "refusal", "category": None}}, "refusal", ""),
])  # fmt: skip
def test_what_the_model_chose_to_say_is_an_answer_with_a_flag(changes, flag, text):
    got = anthropic.read(message(**changes), STORED, PRICE)
    assert got["status"] == "ok" and flag in got["flags"] and got["response_text"] == text


@pytest.mark.parametrize(("body", "why"), [
    (message(model="claude-haiku-5-5-mini"), "answered by model"),
    (message(model=None), "answered by model"),
    (message(None), "no answer text .only thinking"),
    (message(None, stop_reason="max_tokens"), "no answer text"),
    (message("  "), "no answer text"),
    (message(content="6"), "no content list"),
    (message(content=[{"type": "text"}]), "has no text"),
    (message(content=[{"type": "fallback"}, {"type": "text", "text": "6"}]), "another model"),
    (message(stop_reason="pause_turn"), "not an answer"),
    (message(type="error", error={"type": "overloaded_error"}), "error in the body"),
    ({"completion": "6"}, "not an assistant message"),
])  # fmt: skip
def test_what_is_not_an_answer_is_an_error(body, why):
    got = anthropic.read(body, STORED, PRICE)
    assert got["status"] == "error"
    assert re.search(why, got["error"]), got["error"]


def test_odd_usage_never_understates_the_cost():
    none = anthropic.read(message(usage=None), STORED, PRICE)
    assert none["status"] == "ok" and none["cost_usd"] is None and none["flags"] == ["no_usage"]
    bad = anthropic.read(message(usage={"input_tokens": -1, "output_tokens": 5}), STORED, PRICE)
    assert bad["cost_usd"] is None and bad["flags"] == ["bad_usage"]
    # Cache counts belt did not ask for are priced at their highest and flagged.
    usage = {"input_tokens": 10, "cache_creation_input_tokens": 100,
             "cache_read_input_tokens": 50, "output_tokens": 4}  # fmt: skip
    cached = anthropic.read(message(usage=usage), STORED, PRICE)
    assert cached["prompt_tokens"] == 160 and "cache_tokens" in cached["flags"]
    assert cached["cost_usd"] == 260 * PRICE["prompt_usd"] + 4 * PRICE["completion_usd"]
    # Haiku 5.5 costs five times as much once the prompt passes 100,000 tokens.
    long = anthropic.read(message(usage={"input_tokens": 100_001, "output_tokens": 10}),
                          STORED, PRICE)  # fmt: skip
    assert long["cost_usd"] == 5 * (100_001 * PRICE["prompt_usd"] + 10 * PRICE["completion_usd"])
    assert "long_prompt_price" in long["flags"]
    big = {"messages": [{"role": "user", "content": "x" * 250_000}]}
    assert anthropic.worst_cost(PRICE, big, 10, MODEL) == 5 * anthropic.worst_cost(PRICE, big, 10)


# ---- submitting -----------------------------------------------------------------------------


def test_a_lot_that_anthropic_cannot_take_is_refused_when_submitted(conn, priced):  # noqa: F811
    late_system = [ASK[1], {"role": "assistant", "content": "6"}, ASK[0], ASK[1]]
    prefill = [ASK[1], {"role": "assistant", "content": "Rating:"}]
    for kwargs, why in (
        ({"item": {"seed": 3}}, "takes none"),
        ({"messages": late_system}, "system message comes after"),
        ({"setup": {**SETUP, "sampling": {"temperature": 0}, "api_version": "2026-10-21"}},
         "rejects temperature"),
        ({"setup": {**SETUP, "inference_provider": "Bedrock"}}, "only one serving"),
    ):  # fmt: skip
        item = kwargs.pop("item", {})
        with pytest.raises(approvals.NotAllowed, match=why):
            lot(conn, **kwargs, **item)
    with pytest.raises(approvals.NotAllowed, match="prefilled"):
        submit.submit_lot(conn, "trial", "scratch", "p", SETUP,
                          [{"item_key": "a", "messages": prefill}], {"max_tokens": 8})  # fmt: skip
    with pytest.raises(approvals.NotAllowed, match="may not set thinking for anthropic"):
        submit.submit_lot(conn, "trial", "scratch", "p", SETUP,
                          [{"item_key": "a", "messages": ASK}],
                          {"max_tokens": 8, "thinking": {"type": "adaptive"}})  # fmt: skip
    assert count(conn, "SELECT count(*) FROM lot") == 0

    # The API version is stored with the setup and is part of what the setup is.
    plain, warm = lot(conn, "plain"), lot(conn, "warm", {
        "api_provider": "anthropic", "model": "claude-sonnet-4-6",
        "sampling": {"temperature": 0.2}})  # fmt: skip
    assert conn.execute("SELECT backend FROM setup ORDER BY id").fetchall() == [
        ("anthropic-version 2026-10-21",), ("anthropic-version 2023-06-01",)]  # fmt: skip
    assert plain != warm
    with pytest.raises(approvals.NotAllowed, match="as sync or batch so far, not as flex"):
        approvals.create_plan(conn, "trial", [{"lot_id": plain, "mode": "flex"}], 1)


# ---- sending --------------------------------------------------------------------------------


def run(server, lot_id, bot=None):
    return runner.run_lot(lot_id, bot, runner.Settings(url=server.url, key=KEY, backoff_s=0.01))


def test_a_lot_is_sent_to_anthropic_and_recorded(conn, priced):  # noqa: F811
    lot_id = lot(conn)
    approve(conn, priced, [lot_id])
    with Hostile("ok", good=good) as server:
        done = run(server, lot_id, priced)
        sent = json.loads(server.requests[0][2])
        head = server.headers[0]
    assert (done["ok"], done["sealed"], done.get("plan_completed")) == (2, True, True)
    assert head["x-api-key"] == KEY and head["anthropic-version"] == "2026-10-21"
    assert "authorization" not in head
    assert sent["model"] == MODEL and sent["system"] == ASK[0]["content"]
    assert sent["output_config"] == {"effort": "low"} and sent["max_tokens"] == 64
    assert not {"stream", "fallbacks", "seed", "temperature", "provider", "usage"} & set(sent)
    each = 30 * PRICE["prompt_usd"] + 12 * PRICE["completion_usd"]
    assert Decimal(done["cost_usd"]) == 2 * each
    row = conn.execute(
        "SELECT response_text, cost_source, served_by, served_model, prompt_tokens, "
        "extra->'raw'->>'id' FROM response WHERE status = 'ok' LIMIT 1"
    ).fetchone()
    assert row == ("6", "worked out from tokens at the recorded price", "anthropic", MODEL, 30,
                   "msg_01")  # fmt: skip
    assert KEY not in json.dumps(conn.execute("SELECT extra FROM response").fetchall())


def test_overloaded_is_tried_again_and_a_missing_price_or_key_stops_the_run(conn, priced, monkeypatch):  # noqa: F811
    lot_id = lot(conn, n=1)
    approve(conn, priced, [lot_id])
    with Hostile(lambda path, n: "error_529" if n == 0 else "ok", good=good) as server:
        assert run(server, lot_id)["ok"] == 1
    assert conn.execute("SELECT attempt, status, cost_usd FROM response ORDER BY id").fetchall()[
        0] == (1, "error", None)  # fmt: skip  (a refusal costs nothing)

    other = lot(conn, "unpriced", {"api_provider": "anthropic", "model": "claude-opus-5-6"}, n=1)
    with pytest.raises(approvals.NotAllowed, match="no price for claude-opus-5-6 via anthropic"):
        approvals.create_plan(conn, "trial", [{"lot_id": other}], 1)
    plan = approvals.create_plan(conn, "trial", [{"lot_id": other, "allocation_usd": 1}], 1)
    assert plan
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    third = lot(conn, "keyless", n=1)
    approve(conn, priced, [third])
    with pytest.raises(approvals.NotAllowed, match="ANTHROPIC_API_KEY is not set"):
        runner.run_lot(third, None, runner.Settings(url="http://127.0.0.1:9"))


# ---- batches --------------------------------------------------------------------------------


def batch(conn, bot, n=4, **delivery):  # noqa: F811
    lot_id = lot(conn, n=n)
    plan_id = approvals.create_plan(conn, "trial", [
        {"lot_id": lot_id, "mode": "batch", "delivery": delivery}], 1)  # fmt: skip
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return lot_id


def collect(server, lot_id, **kw):
    return runner.run_lot(lot_id, None, runner.Settings(
        url=server.url, key=KEY, backoff_s=0.01, batch_poll_s=0.01, batch_http_s=1.0, **kw))  # fmt: skip


def test_a_batch_is_sent_whole_waited_for_and_costed_at_half_price(conn, priced):  # noqa: F811
    lot_id = batch(conn, priced)
    fake = AnthropicBatches(polls_before_done=2)
    with fake.serve() as server:
        done = collect(server, lot_id)
        sent = json.loads(next(r[2] for r in server.requests if r[:2] == ("POST", "/batches")))
        head = next(h for r, h in zip(server.requests, server.headers, strict=True)
                    if r[:2] == ("POST", "/batches"))  # fmt: skip
        paths = [r[1] for r in server.requests]
    assert (done["state"], done["ok"], done["sealed"], done["requests_sent"]) == (
        "finished", 4, True, 4)  # fmt: skip
    # Each request is whole, under an id that names this run, on the setup's API version.
    assert list(sent) == ["requests"] and len(sent["requests"]) == 4
    first = sent["requests"][0]
    assert re.fullmatch(r"b\d+-r\d+", first["custom_id"])
    assert first["params"]["model"] == MODEL and first["params"]["max_tokens"] == 64
    assert first["params"]["output_config"] == {"effort": "low"} and "stream" not in first["params"]
    assert head["x-api-key"] == KEY.lower() and head["anthropic-version"] == "2026-10-21"
    assert paths.count("/batches/msgbatch_1") == 3 and paths.count("/batches/msgbatch_1/results") == 1
    rows = conn.execute("SELECT cost_usd, cost_source, service_tier, status FROM response").fetchall()
    half = (30 * PRICE["prompt_usd"] + 12 * PRICE["completion_usd"]) / 2
    assert {r[1:] for r in rows} == {
        ("worked out from tokens at half the recorded price (batch)", "batch", "ok")}  # fmt: skip
    assert all(Decimal(str(r[0])) == half for r in rows)
    state, mode, ids, reserved = conn.execute(
        "SELECT state, mode, provider_batch_ids, reserved_usd FROM run").fetchone()  # fmt: skip
    assert (state, mode, ids, reserved) == ("finished", "batch", ["msgbatch_1"], 0)
    assert KEY not in json.dumps(conn.execute("SELECT legacy FROM run").fetchall())


def test_what_the_batch_did_not_carry_out_costs_nothing_and_stays_open(conn, priced):  # noqa: F811
    lot_id = batch(conn, priced, n=5)
    kinds = iter([
        {"type": "errored", "error": {"type": "invalid_request_error", "message": "no"}},
        {"type": "expired"}, {"type": "canceled"}, None, {"type": "something_new"}])  # fmt: skip
    answers: dict = {}
    fake = AnthropicBatches(result=lambda cid, params: answers.setdefault(cid, next(kinds)))
    with fake.serve() as server:
        done = collect(server, lot_id)
    assert (done["state"], done["ok"], done["error"], done["sealed"]) == ("finished", 0, 5, False)
    rows = conn.execute("SELECT cost_usd, cost_source, extra->'flags' FROM response").fetchall()
    by_source = sorted((str(r[1]), float(r[0]) > 0, r[2]) for r in rows)
    assert by_source == [
        # no line for it, and a kind belt does not know: nobody said it was free
        ("assumed worst case: no usage", True, []),
        ("assumed worst case: no usage", True, ["no_batch_result"]),
        # the three Anthropic says it does not bill
        ("not billed: the batch ran out of time before this request was sent", False, ["batch_expired"]),
        ("not billed: the batch reported an error", False, ["batch_errored"]),
        ("not billed: the batch was cancelled before this request was sent", False, ["batch_canceled"]),
    ]  # fmt: skip
    assert count(conn, "SELECT reserved_usd FROM run") == 0
    # Running the lot again sends what is still unanswered, as a new batch: as much of it
    # as the lot's allocation still covers, after the two counted at their worst case.
    with AnthropicBatches().serve() as server:
        again = collect(server, lot_id)
    assert (again["ok"], again["requests_sent"]) == (3, 3)


def test_a_batch_is_collected_later_if_belt_stops_waiting(conn, priced):  # noqa: F811
    # Stopped while waiting: the same batch is collected later, and nothing is sent twice.
    lot_id = batch(conn, priced, n=3)
    refusing = {"on": True}
    fake = AnthropicBatches(spoil=lambda path, n: "error_401"
                            if refusing["on"] and path.startswith("/batches/") else None)  # fmt: skip
    with fake.serve() as server:
        waiting = collect(server, lot_id)
        assert waiting["state"] == "submitted" and "was refused" in waiting["note"]
        refusing["on"] = False
        done = collect(server, lot_id)
        assert [r[1] for r in server.requests if r[0] == "POST"] == ["/batches"]
    assert (done["state"], done["ok"]) == ("finished", 3)


def test_a_batch_whose_submit_never_answered_is_found_by_its_own_ids(conn, priced):  # noqa: F811
    # The batch is found in the list by the ids in its results. Someone else's batch,
    # made in the same minutes, is left alone.
    other = submit.submit_lot(conn, "trial", "scratch", "lost", SETUP, [
        {"item_key": f"k{i}", "messages": [{"role": "user", "content": f"Again {i}"}]}
        for i in range(3)], {"max_tokens": 64})["lot_id"]  # fmt: skip
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": other, "mode": "batch"}], 1)
    request_id = approvals.request_approval(conn, priced, plan_id)
    approvals.handle_tap(conn, tap(request_id, priced.asks[-1]["content_hash"]))
    fake = AnthropicBatches(spoil=lambda path, n: "closes_in_the_body"
                            if path == "/batches" and n == 0 else None)  # fmt: skip
    with fake.serve() as server:
        fake.list_status = "in_progress"
        waiting = collect(server, other)
        assert waiting["state"] == "submitted" and "1 batch(es) still running could be it" in waiting["note"]
        assert count(conn, "SELECT count(*) FROM in_flight") == 3
        fake.list_status = None
        fake.batches["msgbatch_theirs"] = [{**r, "custom_id": "b999-r1"} for r in fake.batches["msgbatch_1"][:1]]
        fake.listing["msgbatch_theirs"] = {**fake.listing["msgbatch_1"], "n": 1}
        done = collect(server, other)
        assert [r[1] for r in server.requests if r[0] == "POST"] == ["/batches"]
    assert (done["state"], done["ok"], done["error"]) == ("finished", 3, 0)
    parts = count(conn, "SELECT legacy->'batches' FROM run ORDER BY id DESC LIMIT 1")
    assert [(p["id"], p.get("found_by_looking")) for p in parts] == [("msgbatch_1", True)]
    assert count(conn, "SELECT count(*) FROM in_flight") == 0


def test_a_large_lot_goes_as_several_batches_inside_anthropics_limits(conn, priced, monkeypatch):  # noqa: F811
    from belt import batch as batches

    monkeypatch.setattr(batches, "ANTHROPIC_MOST", 2)
    lot_id = batch(conn, priced, n=5)
    fake = AnthropicBatches()
    with fake.serve() as server:
        done = collect(server, lot_id)
    assert [len(b) for b in fake.batches.values()] == [2, 2, 1] and done["ok"] == 5
    assert count(conn, "SELECT provider_batch_ids FROM run") == [
        "msgbatch_1", "msgbatch_2", "msgbatch_3"]  # fmt: skip
