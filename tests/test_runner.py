"""The runner against a provider that answers badly (tests/hostile.py). No test here
reaches a real provider or spends anything."""

import json
import time
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from belt import api, approvals, checkpoints, clients, prices, runner, submit
from belt.app import app
from belt.providers import openrouter
from tests.hostile import (
    ENDLESS,
    MODEL,
    PINNED,
    PROVIDER_BAD,
    PROVIDER_OK,
    REFUSALS,
    SECRET,
    Hostile,
    completion,
    provider_good,
)  # fmt: skip
from tests.test_approvals import FakeBot, tap
from tests.test_import_harness import conn, count  # noqa: F401

PRICE = {"prompt_usd": Decimal("0.001"), "completion_usd": Decimal("0.01")}
SETUP = {"api_provider": "openrouter", "model": MODEL, "inference_provider": PINNED,
         "sampling": {"temperature": 0.7}}  # fmt: skip
PARAMS = {"max_tokens": 16}


def items(n: int) -> list[dict]:
    return [{"item_key": f"noun-{i}", "messages": [{"role": "user", "content": f"Rate {i}."}]}
            for i in range(n)]  # fmt: skip


WORST = openrouter.worst_cost(PRICE, {"messages": items(1)[0]["messages"]}, 16)


@pytest.fixture
def world(conn, monkeypatch):  # noqa: F811
    info = conn.info
    monkeypatch.setenv(
        "BELT_DSN",
        f"postgresql://{info.user}:{info.password}@{info.host}:{info.port}/{info.dbname}",
    )
    monkeypatch.setenv("BELT_TAP_TOKEN", "from-the-bot")
    monkeypatch.delenv(openrouter.KEY_ENV, raising=False)
    submit.create_project(conn, "trial")
    protocol_id = submit.draft_protocol(conn, "trial", "scratch")
    bot = FakeBot()
    request_id = approvals.request_registration(conn, bot, protocol_id, "scratch")
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    prices.record(conn, "openrouter", MODEL, PRICE["prompt_usd"], PRICE["completion_usd"], "test")
    conn.commit()
    return bot


def lot_of(conn, n=3, order="ratings", **kw):  # noqa: F811
    return submit.submit_lot(conn, "trial", "scratch", order, kw.pop("setup", SETUP),
                             kw.pop("items", items(n)), kw.pop("params", PARAMS))["lot_id"]  # fmt: skip


def approve(conn, bot, lot_ids, allocation=1, ceiling=5, **delivery):  # noqa: F811
    delivery.setdefault("timeout_s", 1)
    plan_id = approvals.create_plan(
        conn,
        "trial",
        [{"lot_id": i, "allocation_usd": allocation, "delivery": delivery} for i in lot_ids],
        ceiling,
    )
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return plan_id


def go(server, lot_id, bot=None, **kw):
    kw.setdefault("backoff_s", 0.01)
    return runner.run_lot(lot_id, bot, runner.Settings(url=server.url, key=SECRET, **kw))


def serving(body) -> Hostile:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return Hostile("ok", good=lambda path: raw)


# ---- the ordinary case ----------------------------------------------------------------------


def test_a_lot_is_sent_recorded_and_never_sent_twice(conn, world):  # noqa: F811
    same = {"item_key": "noun-0-again", "messages": items(1)[0]["messages"]}
    lot_id = lot_of(conn, items=[*items(3), same])
    approve(conn, world, [lot_id, lot_of(conn, 2, order="later")])  # the plan stays open
    with Hostile("ok", good=provider_good) as server:
        first = go(server, lot_id)
        assert len(server.requests) == 3  # two items ask the same thing: sent once
        sent = json.loads(server.requests[0][2])
        again = go(server, lot_id)
        assert len(server.requests) == 3  # everything is answered; nothing is sent

    assert first["state"] == "finished" and first["status"] == "completed"
    assert (first["ok"], first["error"], first["cached"]) == (4, 0, 0)
    assert Decimal(first["cost_usd"]) == Decimal("0.00006")
    assert (again["ok"], again["cached"], again["requests_sent"]) == (0, 4, 0)

    assert sent["model"] == MODEL and sent["max_tokens"] == 16 and sent["temperature"] == 0.7
    assert sent["provider"] == {"only": [PINNED], "allow_fallbacks": False}
    assert sent["usage"] == {"include": True} and "stream" not in sent
    row = conn.execute(
        "SELECT response_text, cost_source, served_by, served_model, prompt_tokens, attempt, "
        "extra->'raw'->>'id' FROM response WHERE status = 'ok' LIMIT 1"
    ).fetchone()
    assert row == ("Rating: 7", "reported", PINNED, MODEL, 12, 1, "gen-1")
    assert count(conn, "SELECT reserved_usd FROM run ORDER BY id LIMIT 1") == 0


def test_nothing_is_sent_without_an_approved_plan(conn, world):  # noqa: F811
    lot_id = lot_of(conn)
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed, match="No approved plan"):
            go(server, lot_id)
        plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1}], 5)
        request_id = approvals.request_approval(conn, world, plan_id)
        with pytest.raises(approvals.NotAllowed, match="No approved plan"):
            go(server, lot_id)  # asked, not answered
        digest = world.asks[-1]["content_hash"]
        approvals.handle_tap(conn, tap(request_id, digest))
        approvals.handle_tap(conn, tap(request_id, digest, "pause_all"))
        with pytest.raises(approvals.NotAllowed, match="Resume"):
            go(server, lot_id)
        conn.execute("DELETE FROM price")
        conn.commit()
        approvals.handle_tap(conn, tap(request_id, digest, "resume"))
        with pytest.raises(approvals.NotAllowed, match="no price"):
            go(server, lot_id)
        assert server.requests == []
    assert count(conn, "SELECT count(*) FROM run") == 0


def test_a_run_needs_a_key_and_one_run_per_lot(conn, world):  # noqa: F811
    lot_id = lot_of(conn)
    approve(conn, world, [lot_id])
    with pytest.raises(approvals.NotAllowed, match="OPENROUTER_API_KEY"):
        runner.run_lot(lot_id)
    conn.execute("SELECT pg_advisory_lock(%s, %s)", (runner.LOCK_SPACE, lot_id))
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed, match="already being run"):
            go(server, lot_id)
        assert server.requests == []


# ---- what the provider can do to an answer --------------------------------------------------


@pytest.mark.parametrize("name", sorted(PROVIDER_OK))
def test_an_answer_is_kept_whatever_else_is_odd_about_it(conn, world, name):  # noqa: F811
    body, flag = PROVIDER_OK[name]
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id])
    with serving(body) as server:
        done = go(server, lot_id)
    assert (done["ok"], done["error"], done["state"]) == (1, 0, "finished")
    status, text, cost, source, flags = conn.execute(
        "SELECT status, response_text, cost_usd, cost_source, extra->'flags' FROM response"
    ).fetchone()
    assert status == "ok" and text is not None and "\x00" not in text
    if flag:
        assert flag in flags
    # Whatever the provider claimed, a cost is on record and it is a real number.
    assert cost is not None and cost >= 0 and source
    if "bad_cost" in flags or "bad_usage" in flags or "no_usage" in flags:
        assert source != "reported" or "bad_usage" in flags


@pytest.mark.parametrize("name", sorted(PROVIDER_BAD))
def test_a_non_answer_is_an_error_and_the_request_stays_open(conn, world, name):  # noqa: F811
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id])
    with serving(PROVIDER_BAD[name]) as server:
        done = go(server, lot_id)
        assert (done["ok"], done["error"], done["status"]) == (0, 1, "incomplete")
        status, error, cost = conn.execute(
            "SELECT status, error, cost_usd FROM response"
        ).fetchone()
        assert status == "error" and error and cost is not None and cost >= 0
        assert len(server.requests) == 1  # a bad answer is not asked for again by itself
    # Not cached: a later run sends it again.
    with Hostile("ok", good=provider_good) as server:
        assert go(server, lot_id)["ok"] == 1


@pytest.mark.parametrize("scenario", sorted(REFUSALS))
def test_broken_http_from_a_provider_is_an_error_not_a_hang(conn, world, scenario):  # noqa: F811
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id], retries=0)
    started = time.monotonic()
    with Hostile(scenario, good=provider_good) as server:
        done = go(server, lot_id)
    assert time.monotonic() - started < 4
    assert (done["ok"], done["error"], done["state"]) == (0, 1, "finished")
    status, error, cost, source = conn.execute(
        "SELECT status, error, cost_usd, cost_source FROM response"
    ).fetchone()
    assert status == "error" and error.isprintable() and len(error) < 700
    if cost is not None:  # unknown whether it was billed: the worst case is on record
        assert Decimal(str(cost)) == WORST and source.startswith("assumed worst case")
    assert count(conn, "SELECT reserved_usd FROM run") == 0
    if scenario != "ok_but_an_error_inside" and (
        scenario in ENDLESS or scenario.startswith(("ok_but", "closes"))
    ):
        assert cost is not None


def test_the_key_is_never_stored(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 2)
    approve(conn, world, [lot_id])
    leak = json.dumps({"error": f"Invalid key Bearer {SECRET}"}).encode()
    with Hostile("error_400_quoting_what_was_sent", good=lambda path: leak) as server:
        go(server, lot_id)
    with serving(completion(f"Your key is {SECRET}", debug={"authorization": SECRET})) as server:
        go(server, lot_id)
    stored = conn.execute("SELECT string_agg(to_jsonb(r)::text, ' ') FROM response r").fetchone()[0]
    assert "key removed" in stored and SECRET not in stored


# ---- retries --------------------------------------------------------------------------------


def test_only_a_clean_not_now_is_tried_again(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id])
    with Hostile(lambda path, n: "error_429" if n == 0 else "ok", good=provider_good) as server:
        assert go(server, lot_id)["ok"] == 1
    assert conn.execute("SELECT attempt, status FROM response ORDER BY id").fetchall() == [
        (1, "error"), (2, "ok")]  # fmt: skip

    for scenario, tries in (("error_503_retry_after", 3), ("error_500_html", 1),
                            ("closes_in_the_body", 1), ("ok_but_cut_short", 1)):  # fmt: skip
        ask = [{"item_key": "x", "messages": [{"role": "user", "content": scenario}]}]
        other = lot_of(conn, order=scenario.replace("_", "-"), items=ask)
        approve(conn, world, [other])
        started = time.monotonic()
        with Hostile(scenario, good=provider_good) as server:
            assert go(server, other)["error"] == 1
            assert len(server.requests) == tries
        assert time.monotonic() - started < 3  # "Retry-After: 86400" is not obeyed


# ---- money ----------------------------------------------------------------------------------


def test_spending_stops_before_the_allocation_is_passed(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 8)
    plan_id = approve(conn, world, [lot_id], allocation=1)
    honest = completion(usage={"prompt_tokens": 12, "completion_tokens": 16,
                               "cost": float(WORST) - 0.001})  # fmt: skip
    with serving(honest) as server:
        done = go(server, lot_id, world)
        affordable = int(Decimal(1) / WORST)
        assert 0 < affordable < 8 and len(server.requests) == affordable
    assert done["state"] == "stopped_allocation" and done["not_sent"] == 8 - affordable
    assert approvals.lot_spend(conn, lot_id, plan_id) <= 1
    assert world.notices[-1]["title"].endswith("stopped at its limit")
    assert not approvals.may_start(conn, lot_id, WORST)[0]


def test_the_ceiling_holds_across_lots_even_after_an_overcharge(conn, world):  # noqa: F811
    a, b = lot_of(conn, 4, order="a"), lot_of(conn, 4, order="b")
    approve(conn, world, [a, b], allocation="0.5", ceiling=1, concurrency=1)
    dear = completion(usage={"prompt_tokens": 12, "completion_tokens": 16, "cost": 0.9})
    with serving(dear) as server:
        first, second = go(server, a), go(server, b)
        assert len(server.requests) == 1
    assert first["state"] == "stopped_allocation"
    assert (second["state"], second["requests_sent"]) == ("stopped_ceiling", 0)


def test_a_provider_that_overcharges_is_stopped_after_the_fact(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 8)
    approve(conn, world, [lot_id], allocation=1, concurrency=2)
    with serving(completion(usage={"prompt_tokens": 1, "completion_tokens": 1, "cost": 50})) as s:
        done = go(s, lot_id)
        assert len(s.requests) <= 2  # only what was already in flight
    assert done["state"] == "stopped_allocation"


def test_money_a_dead_run_cannot_account_for_stays_set_aside(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approve(conn, world, [lot_id], allocation=1)
    conn.execute(
        "INSERT INTO run (lot_id, plan_id, state, reserved_usd) VALUES (%s, %s, 'running', 0.99)",
        (lot_id, plan_id),
    )
    conn.commit()
    with Hostile("ok", good=provider_good) as server:
        assert go(server, lot_id)["state"] == "stopped_allocation" and not server.requests
    assert conn.execute("SELECT state, reserved_usd FROM run ORDER BY id").fetchall() == [
        ("interrupted", Decimal("0.99")), ("stopped_allocation", 0)]  # fmt: skip


# ---- trouble --------------------------------------------------------------------------------


def pause_tap(conn, bot, action):  # noqa: F811
    ask = bot.asks[-1]
    return approvals.handle_tap(conn, tap(ask["request_id"], ask["content_hash"], action))


def test_failures_in_a_row_pause_the_lot_and_ask_a_person(conn, world):  # noqa: F811
    lot_id, other = lot_of(conn, 9), lot_of(conn, 2, order="other")
    plan_id = approve(conn, world, [lot_id, other], concurrency=1)
    with Hostile("error_500_html", good=provider_good) as server:
        done = go(server, lot_id, world)
        assert len(server.requests) == 5 and done["state"] == "paused_failures"
        assert done["error"] == 5 and done["not_sent"] == 4
        with pytest.raises(approvals.NotAllowed, match="paused under plan"):
            go(server, lot_id)  # an agent cannot simply start it again
    # The plan carries on; only this lot waits.
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "approved"
    ask = world.asks[-1]
    assert ask["title"] == "Lot paused: ratings" and "500" in ask["sections"][1]["text"]
    assert [b["action"] for b in ask["buttons"]] == ["resume", "keep_paused", "halt"]
    assert ask["why"][0]["provenance"] == "ratified" and "pause after 5" in ask["why"][0]["text"]
    assert "expires_at" not in ask  # it waits; silence does not resume anything
    with Hostile("ok", good=provider_good) as server:
        assert go(server, other)["ok"] == 2

        kept = pause_tap(conn, world, "keep_paused")
        assert kept["status"] == "still stopped" and len(kept["buttons"]) == 3
        assert pause_tap(conn, world, "approve")["status"] == "waiting"  # not an answer here
        with pytest.raises(approvals.NotAllowed, match="paused under plan"):
            go(server, lot_id)

        assert pause_tap(conn, world, "resume")["status"] == "resumed"
        assert (
            pause_tap(conn, world, "halt")["status"] == "carried on"
        )  # too late: already answered
        done = go(server, lot_id, world)
    # Two of the nine were answered meanwhile by the other lot, which asks the same things.
    assert (done["ok"] + done["cached"], done["state"], done["sealed"]) == (9, "finished", True)


def test_halting_a_lot_ends_it_under_that_plan_only(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id], concurrency=1, pause_after=1)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, world)
    assert pause_tap(conn, world, "halt")["status"] == "halted"
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed, match="was halted"):
            go(server, lot_id)
        assert not approvals.may_start(conn, lot_id)[0]
        approve(conn, world, [lot_id], ceiling=6)  # a new plan, a new approval
        assert go(server, lot_id)["ok"] == 3


def test_a_pause_with_no_bot_can_be_asked_about_again(conn, world):  # noqa: F811
    from belt import checkpoints

    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id], concurrency=1, pause_after=1)
    asks = len(world.asks)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, None)  # no bot to ask through
    assert len(world.asks) == asks
    assert count(conn, "SELECT state FROM plan_lot WHERE lot_id = %s", lot_id) == "paused"
    checkpoints.ask_again(conn, world, lot_id)
    assert world.asks[-1]["title"] == "Lot paused: ratings"
    with pytest.raises(approvals.NotAllowed, match="already posted"):
        checkpoints.ask_again(conn, world, lot_id)
    assert pause_tap(conn, world, "resume")["status"] == "resumed"
    with pytest.raises(approvals.NotAllowed, match="not stopped"):
        checkpoints.ask_again(conn, world, lot_id)


# ---- seals, dependencies and holds ----------------------------------------------------------


def plan_with(conn, bot, lots):  # noqa: F811
    for x in lots:
        x.setdefault("allocation_usd", 1)
        x.setdefault("delivery", {"timeout_s": 1, "concurrency": 1})
    plan_id = approvals.create_plan(conn, "trial", lots, 5)
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return plan_id


def test_a_lot_seals_when_complete_and_dependents_wait_for_it(conn, world):  # noqa: F811
    first, second = lot_of(conn, 3, order="generate"), lot_of(conn, 2, order="code")
    plan_with(conn, world, [{"lot_id": first}, {"lot_id": second, "depends_on": [first]}])
    with Hostile(lambda path, n: "error_500_html" if n == 0 else "ok", good=provider_good) as s:
        with pytest.raises(approvals.NotAllowed, match="waits for 1 lot.*generate"):
            go(s, second)
        partly = go(s, first)
        assert (partly["ok"], partly["error"], partly["sealed"]) == (2, 1, False)
        with pytest.raises(approvals.NotAllowed, match="waits for"):
            go(s, second)  # incomplete is not sealed
        assert "seals when every item" in approvals.may_start(conn, second)[1]
        rest = go(s, first)
        assert (rest["ok"], rest["cached"], rest["sealed"]) == (1, 2, True)
        assert go(s, first)["sealed"] is False  # sealed once
        assert go(s, second)["sealed"]
    sealed_at, by = conn.execute(
        "SELECT sealed_at, sealed_run_id FROM lot WHERE id = %s", (first,)
    ).fetchone()
    assert sealed_at is not None and by == rest["run_id"]


def test_a_plan_is_completed_when_every_lot_is_sealed_or_halted(conn, world):  # noqa: F811
    a, b, c = (lot_of(conn, 2, order=x) for x in ("a", "b", "c"))
    plan_id = plan_with(conn, world, [{"lot_id": a}, {"lot_id": b}, {"lot_id": c}])
    status = lambda: count(conn, "SELECT status FROM plan WHERE id = %s", plan_id)
    with Hostile("ok", good=provider_good) as server:
        assert "plan_completed" not in go(server, a, world) and status() == "approved"
        checkpoints.halt_lot(conn, world, plan_id, b, "not needed", "tester")
        assert status() == "approved"  # c is neither sealed nor halted
        conn.execute("INSERT INTO run (lot_id, plan_id, state, reserved_usd, started_at) "
                     "VALUES (%s, %s, 'submitted', 0.25, now())", (a, plan_id))  # fmt: skip
        conn.commit()
        assert go(server, c, world)["sealed"] and status() == "approved"  # a batch is still out
        conn.execute("UPDATE run SET state = 'finished', reserved_usd = 0 "
                     "WHERE state = 'submitted'")  # fmt: skip
        conn.commit()
        assert checkpoints.complete_finished(conn, world) == [plan_id]
        assert checkpoints.complete_finished(conn, world) == []  # once
        assert status() == "completed"
        notice = world.notices[-1]
        assert notice["title"] == f"Plan {plan_id} completed" and notice["tone"] == "good"
        assert [f["value"] for f in notice["sections"][0]["facts"]] == [
            "2 lot(s) sealed, 1 halted", "under $0.01", "$5.00"]  # fmt: skip
        footer = world.statuses[-1][1]
        assert footer["status"] == "completed" and not footer.get("buttons")
        # It covers nothing further, cannot be cancelled, and says why.
        with pytest.raises(approvals.NotAllowed):
            go(server, a)
        assert "is completed" in approvals.may_start(conn, a)[1]
        with pytest.raises(approvals.NotAllowed, match="already completed"):
            approvals.cancel_plan(conn, world, plan_id, "late")
        assert len(server.requests) == 2  # lots a and c ask the same things: sent once


def test_a_plan_holding_for_a_look_is_not_completed_until_released(conn, world):  # noqa: F811
    only = lot_of(conn, 2, order="pilot-lot")
    plan_id = plan_with(conn, world, [{"lot_id": only, "hold_after": True}])
    with Hostile("ok", good=provider_good) as server:
        assert go(server, only, world)["holding"]
    assert checkpoints.complete_finished(conn, world) == []
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "paused"
    pause_tap(conn, world, "resume")
    assert checkpoints.complete_finished(conn, world) == [plan_id]


def test_a_hold_stops_the_plan_for_a_look_until_someone_continues(conn, world):  # noqa: F811
    first, second = lot_of(conn, 2, order="pilot-lot"), lot_of(conn, 2, order="main-lot")
    plan_id = plan_with(conn, world, [{"lot_id": first, "hold_after": True}, {"lot_id": second}])
    with Hostile("ok", good=provider_good) as server:
        done = go(server, first, world)
        assert done["sealed"] and done["holding"]
        ask = world.asks[-1]
        assert ask["title"] == f"Plan {plan_id} holding: pilot-lot sealed"
        assert [b["label"] for b in ask["buttons"]] == [
            "Continue the plan", "Keep holding", "Stop the plan here"]  # fmt: skip
        with pytest.raises(approvals.NotAllowed, match="holding for a look"):
            go(server, second)
        assert pause_tap(conn, world, "keep_paused")["status"] == "still stopped"
        with pytest.raises(approvals.NotAllowed, match="holding for a look"):
            go(server, second)
        assert pause_tap(conn, world, "resume")["status"] == "continuing"
        assert go(server, second)["sealed"]
        assert len(world.asks) == world.asks.index(ask) + 1  # the hold is asked about once


def test_stopping_at_a_hold_cancels_the_rest(conn, world):  # noqa: F811
    first, second = lot_of(conn, 2, order="pilot-lot"), lot_of(conn, 2, order="main-lot")
    plan_id = plan_with(conn, world, [{"lot_id": first, "hold_after": True}, {"lot_id": second}])
    with Hostile("ok", good=provider_good) as server:
        go(server, first, world)
        assert pause_tap(conn, world, "halt")["status"] == "stopped here"
        with pytest.raises(approvals.NotAllowed, match="No approved plan"):
            go(server, second)
        assert len(server.requests) == 2
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "cancelled"
    assert count(conn, "SELECT count(*) FROM response WHERE status = 'ok'") == 2  # kept


def test_a_stale_or_forged_tap_on_a_pause_question_does_nothing(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id], concurrency=1, pause_after=1)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, world)
    ask, plan_card = world.asks[-1], world.asks[-2]
    wrong = approvals.handle_tap(conn, tap(ask["request_id"], plan_card["content_hash"], "resume"))
    assert wrong["status"] == "stale card"
    # The plan card's own buttons do not answer the lot's question.
    approvals.handle_tap(conn, tap(plan_card["request_id"], plan_card["content_hash"], "resume"))
    assert count(conn, "SELECT state FROM plan_lot WHERE lot_id = %s", lot_id) == "paused"


def test_a_success_resets_the_count(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 12)
    approve(conn, world, [lot_id], concurrency=1)
    pattern = lambda path, n: "ok" if n % 4 == 3 else "error_500_html"
    with Hostile(pattern, good=provider_good) as server:
        done = go(server, lot_id)
    assert (done["state"], done["ok"], done["error"]) == ("finished", 3, 9)


def test_pause_all_stops_a_run_that_is_under_way(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 6)
    plan_id = approve(conn, world, [lot_id], concurrency=1)
    info = conn.info

    def pause_on_the_second(path, n):
        if n == 1:
            import psycopg

            with psycopg.connect(f"postgresql://{info.user}:{info.password}@{info.host}:"
                                 f"{info.port}/{info.dbname}") as other:  # fmt: skip
                other.execute("UPDATE plan SET status = 'paused' WHERE id = %s", (plan_id,))
        return "ok"

    with Hostile(pause_on_the_second, good=provider_good) as server:
        done = go(server, lot_id)
        assert len(server.requests) == 2
    assert (done["state"], done["ok"], done["not_sent"]) == ("plan_paused", 2, 4)


# ---- what may be submitted ------------------------------------------------------------------


BAD_LOTS = {
    "no max_tokens": {"params": {}},
    "max_tokens absurd": {"params": {"max_tokens": 10**9}},
    "asks to stream": {"params": {"max_tokens": 16, "stream": True}},
    "asks for tools": {"params": {"max_tokens": 16, "tools": [{"type": "function"}]}},
    "names another model in params": {"params": {"max_tokens": 16, "model": "other/model"}},
    "unpins the provider": {"params": {"max_tokens": 16, "provider": {"allow_fallbacks": True}}},
    "picks its own service tier": {"params": {"max_tokens": 16, "service_tier": "priority"}},
    "another api provider": {"setup": {**SETUP, "api_provider": "somewhere"}},
    "no items": {"items": []},
    "an item twice": {"items": items(1) * 2},
    "a NUL in a prompt": {"items": [{"item_key": "a", "messages": [
        {"role": "user", "content": "Rate\x00 this."}]}]},
    "half a character in a prompt": {"items": [{"item_key": "a", "messages": [
        {"role": "user", "content": "Rate \ud83d this."}]}]},
    "a tool message": {"items": [{"item_key": "a", "messages": [
        {"role": "tool", "content": "done"}]}]},
    "content is not text": {"items": [{"item_key": "a", "messages": [
        {"role": "user", "content": [{"type": "image_url"}]}]}]},
    "messages is text": {"items": [{"item_key": "a", "messages": "Rate this."}]},
    "an item is a string": {"items": ["Rate this."]},
    "an unregistered protocol": {"protocol": "not-yet"},
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(BAD_LOTS))
def test_a_lot_that_cannot_be_sent_safely_is_refused_whole(conn, world, name):  # noqa: F811
    submit.draft_protocol(conn, "trial", "not-yet")
    change = dict(BAD_LOTS[name])
    with pytest.raises(approvals.NotAllowed):
        submit.submit_lot(conn, "trial", change.pop("protocol", "scratch"), "ratings",
                          change.pop("setup", SETUP), change.pop("items", items(2)),
                          change.pop("params", PARAMS))  # fmt: skip
    assert count(conn, "SELECT count(*) FROM lot") == 0
    assert count(conn, "SELECT count(*) FROM request") == 0


def test_the_same_content_is_the_same_lot_and_a_replicate_is_not(conn, world):  # noqa: F811
    first, again = lot_of(conn), lot_of(conn)
    assert first == again
    second_sample = [{**i, "sample_index": 1} for i in items(3)]
    other = lot_of(conn, items=second_sample)
    assert other != first
    assert count(conn, "SELECT count(*) FROM request") == 6  # asked again on purpose: new requests


# ---- over HTTP ------------------------------------------------------------------------------


def test_an_agent_can_submit_and_run_but_not_before_a_tap(conn, world):  # noqa: F811
    with Hostile("ok", good=provider_good) as server:
        app.dependency_overrides[api.get_bot] = lambda: world
        app.dependency_overrides[api.get_run_settings] = lambda: runner.Settings(
            url=server.url, key=SECRET)  # fmt: skip
        try:
            http = TestClient(app)
            http.headers["Authorization"] = "Bearer " + clients.add(conn, "agent", True, "trial")
            made = http.post("/lots", json={"project": "trial", "protocol": "scratch",
                                            "order": "ratings", "setup": SETUP,
                                            "items": items(3), "params": PARAMS})  # fmt: skip
            assert made.status_code == 201 and made.json()["n_items"] == 3
            lot_id = made.json()["lot_id"]
            refused = http.post(f"/lots/{lot_id}/run")
            assert refused.status_code == 409 and "only a person can approve" in refused.text
            assert server.requests == []

            plan = http.post("/plans", json={"project": "trial", "ceiling_usd": "1",
                                             "lots": [{"lot_id": lot_id, "delivery": {"timeout_s": 2}}]}).json()  # fmt: skip
            assert plan["lots"][0]["delivery"] == {"concurrency": 4, "pause_after": 5,
                                                   "retries": 2, "timeout_s": 2}  # fmt: skip
            assert Decimal(plan["lots"][0]["allocation_usd"]) > 0  # belt's own worst case
            asked = http.post(f"/plans/{plan['plan_id']}/request-approval").json()
            approvals.handle_tap(conn, {**tap(asked["request_id"], plan["content_hash"]),
                                        "tapped_at": datetime.now(UTC)})  # fmt: skip
            run_id = http.post(f"/lots/{lot_id}/run").json()["run_id"]
            for _ in range(100):
                state = http.get(f"/runs/{run_id}").json()
                if state["state"] != "running":
                    break
                time.sleep(0.05)
            assert (state["state"], state["ok"], state["status"]) == ("finished", 3, "completed")
            assert http.post("/lots", json={"project": "grounding-gap", "protocol": "scratch",
                                            "order": "x", "setup": SETUP, "items": items(1),
                                            "params": PARAMS}).status_code == 403  # fmt: skip
        finally:
            app.dependency_overrides.clear()


# ---- how a lot is sent is the plan's to say ------------------------------------------------


def test_a_plan_states_how_it_is_sent_and_the_card_shows_it(conn, world):  # noqa: F811
    from tests.test_approvals import flat

    a, b = lot_of(conn, 2, order="a"), lot_of(conn, 2, order="b")
    lots = [{"lot_id": a, "allocation_usd": 1}, {"lot_id": b, "allocation_usd": 1}]
    plain = approvals.create_plan(conn, "trial", lots, 5)
    assert approvals.create_plan(conn, "trial", [{**x, "delivery": {}} for x in lots], 5) == plain
    spelled = [{**x, "delivery": dict(approvals.DELIVERY_DEFAULTS)} for x in lots]
    assert approvals.create_plan(conn, "trial", spelled, 5) == plain  # written out or not: same
    stored = conn.execute("SELECT DISTINCT delivery FROM plan_lot").fetchall()
    assert stored == [(approvals.DELIVERY_DEFAULTS,)]  # nothing is left to the runner

    approvals.request_approval(conn, world, plain)
    head = flat(world.asks[-1]["sections"][0])
    assert "Sending 4 at a time, pause after 5 failures in a row" in head
    assert "belt's defaults" in head and "CHANGED" not in head

    # A change is a different plan, and the card says what changed and from what.
    faster = approvals.create_plan(
        conn, "trial", [{**x, "delivery": {"concurrency": 16}} for x in lots], 5, supersedes=plain
    )
    assert faster != plain
    approvals.request_approval(conn, world, faster)
    card = world.asks[-1]
    assert "CHANGED: 16 at a time (default 4)" in flat(card["sections"][0])
    assert "concurrency 4 -> 16" in flat(card["sections"][1])
    assert "16 at a time default 4" in flat(card["sections"][2])  # and on each lot

    mixed = approvals.create_plan(
        conn, "trial", [lots[0], {**lots[1], "delivery": {"pause_after": 1}}], 5, supersedes=faster
    )
    approvals.request_approval(conn, world, mixed)
    assert "CHANGED for 1 of 2 lots" in flat(world.asks[-1]["sections"][0])


@pytest.mark.parametrize(
    "delivery",
    [{"concurrency": 0}, {"concurrency": 1000}, {"concurrency": "4"}, {"concurrency": True},
     {"retries": -1}, {"retries": 50}, {"pause_after": 0}, {"timeout_s": 0}, {"timeout_s": 1e9},
     {"speed": "ludicrous"}, {"concurrency": None}],
)  # fmt: skip
def test_delivery_settings_out_of_range_are_refused(conn, world, delivery):  # noqa: F811
    lot_id = lot_of(conn, 1)
    with pytest.raises(approvals.NotAllowed, match="delivery"):
        approvals.create_plan(
            conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1, "delivery": delivery}], 5
        )


def test_the_runner_sends_the_way_the_plan_says(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 6)
    approve(conn, world, [lot_id], pause_after=2, retries=1, concurrency=1)
    with Hostile("error_503_retry_after", good=provider_good) as server:
        done = go(server, lot_id)
        assert len(server.requests) == 4  # two requests, each tried twice, then the pause
    assert (done["state"], done["error"], done["not_sent"]) == ("paused_failures", 2, 4)


# ---- flex -----------------------------------------------------------------------------------


def test_flex_asks_for_the_cheap_tier_and_says_when_it_was_not_given(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approvals.create_plan(
        conn, "trial",
        [{"lot_id": lot_id, "allocation_usd": 1, "mode": "flex",
          "delivery": {"timeout_s": 1, "concurrency": 1}}], 5)  # fmt: skip
    request_id = approvals.request_approval(conn, world, plan_id)
    approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
    bodies = iter([completion(service_tier="flex"), completion(service_tier="default")])
    with Hostile("ok", good=lambda path: json.dumps(next(bodies)).encode()) as server:
        assert go(server, lot_id)["ok"] == 2
        assert all(json.loads(r[2])["service_tier"] == "flex" for r in server.requests)
    rows = conn.execute("SELECT service_tier, extra->'flags' FROM response ORDER BY id").fetchall()
    assert rows == [("flex", []), ("default", ["flex_not_honored"])]
    assert count(conn, "SELECT mode FROM run") == "flex"


def test_a_refusal_inside_a_200_costs_nothing_and_a_rate_limit_is_tried_again(conn, world):  # noqa: F811
    limited = {"id": "gen-1", "error": {"code": 429, "message": "rate-limited upstream"}}
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id])
    bodies = iter([limited, completion()])
    with Hostile("ok", good=lambda path: json.dumps(next(bodies)).encode()) as server:
        assert go(server, lot_id)["ok"] == 1
    rows = conn.execute(
        "SELECT status, cost_usd, extra->'flags' FROM response ORDER BY id"
    ).fetchall()
    assert rows[0] == ("error", None, ["no_usage", "refused_inside_a_200"]) and rows[1][0] == "ok"

    other = lot_of(conn, order="gone", items=[
        {"item_key": "x", "messages": [{"role": "user", "content": "other"}]}])  # fmt: skip
    approve(conn, world, [other])
    gone = {"error": {"code": 404, "message": "No allowed providers"}}
    with serving(gone) as server:
        assert go(server, other)["error"] == 1
        assert len(server.requests) == 1  # not a "not now": asked once
    assert count(conn, "SELECT cost_usd FROM response ORDER BY id DESC LIMIT 1") is None


# ---- a model with no charge -----------------------------------------------------------------


def test_a_free_model_runs_under_a_plan_of_nothing_and_a_charge_stops_it(conn, world):  # noqa: F811
    free = MODEL + ":free"
    prices.record(conn, "openrouter", free, 0, 0, "openrouter listing")
    setup = {"api_provider": "openrouter", "model": free}
    lot_id = lot_of(conn, order="free", setup=setup)
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "delivery": {"timeout_s": 1}}], 0)
    request_id = approvals.request_approval(conn, world, plan_id)
    approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
    # OpenRouter answers with the plain model id; the ":free" is not repeated.
    answer = completion(provider="Someone")
    answer["usage"]["cost"] = 0
    with serving(answer) as server:
        done = go(server, lot_id, world)
    assert (done["ok"], done["sealed"], done["cost_usd"]) == (3, True, "0")
    # Another lot, and this time the provider charges: nothing more goes out.
    asks = [{"item_key": f"k{i}", "messages": [{"role": "user", "content": f"Again {i}."}]}
            for i in range(3)]  # fmt: skip
    other = lot_of(conn, order="free-charged", setup=setup, items=asks)
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": other, "delivery": {"timeout_s": 1, "concurrency": 1}}], 0)
    request_id = approvals.request_approval(conn, world, plan_id)
    approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
    with serving(completion(provider="Someone")) as server:
        done = go(server, other, world)
        assert len(server.requests) == 1
    assert done["ok"] == 1 and not done["sealed"]
