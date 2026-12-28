"""Sending to Anthropic's Messages API: what is built, what is read, what is refused."""

import json
import re
from decimal import Decimal

import pytest

from belt import approvals, prices, runner, submit
from belt.providers import anthropic
from tests.hostile import Hostile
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
    with pytest.raises(approvals.NotAllowed, match="as sync so far, not as batch"):
        approvals.create_plan(conn, "trial", [{"lot_id": plain, "mode": "batch"}], 1)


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
