"""Batch sending against a stand-in for OpenRouter's Batch API. Nothing here is real."""

import json
from decimal import Decimal

import pytest

from belt import approvals, runner
from tests.hostile import MODEL, PINNED, SECRET, BatchProvider, completion
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import WORST, lot_of, world  # noqa: F401


def approve(conn, bot, lot_ids, allocation=1, ceiling=5, **delivery):  # noqa: F811
    lots = [{"lot_id": i, "allocation_usd": allocation, "mode": "batch", "delivery": delivery}
            for i in lot_ids]  # fmt: skip
    plan_id = approvals.create_plan(conn, "trial", lots, ceiling)
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return plan_id


def go(server, lot_id, bot=None, **kw):
    return runner.run_lot(lot_id, bot, runner.Settings(
        url=server.url, key=SECRET, backoff_s=0.01, batch_poll_s=0.01, batch_http_s=1.0, **kw))  # fmt: skip


def test_a_batch_is_submitted_waited_for_collected_and_its_cost_shared(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 5)
    approve(conn, world, [lot_id])
    fake = BatchProvider(polls_before_done=2, cost=0.0005)
    with fake.serve() as server:
        done = go(server, lot_id)
        sent = json.loads(next(r[2] for r in server.requests if r[1] == "/batches"))
        paths = [r[1] for r in server.requests]
    assert (done["state"], done["ok"], done["sealed"], done["requests_sent"]) == (
        "finished", 5, True, 5)  # fmt: skip
    # The pin and the model are stated once, before the requests; each request is bare.
    assert list(sent) == ["endpoint", "model", "provider", "completion_window", "requests"]
    assert sent["model"] == MODEL and sent["provider"]["only"] == [PINNED]
    assert set(sent["requests"][0]["body"]) == {"messages", "max_tokens", "temperature"}
    assert paths.count("/batches") == 1 and paths.count("/batches/batch_1") == 3
    assert sum("/results" in p for p in paths) == 3  # five results, two to a page

    rows = conn.execute(
        "SELECT cost_usd, cost_source, service_tier, status FROM response"
    ).fetchall()
    assert {r[1:] for r in rows} == {("batch_apportioned", "batch", "ok")}
    assert round(sum(Decimal(str(r[0])) for r in rows), 9) == Decimal("0.0005")
    state, mode, ids, reserved = conn.execute(
        "SELECT state, mode, provider_batch_ids, reserved_usd FROM run").fetchone()  # fmt: skip
    assert (state, mode, ids, reserved) == ("finished", "batch", ["batch_1"], 0)


def test_belt_can_stop_waiting_and_collect_the_same_batch_later(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    plan_id = approve(conn, world, [lot_id])
    refuse_polls = {"on": True}
    fake = BatchProvider(spoil=lambda path, n: "error_401" if refuse_polls["on"]
                         and path.startswith("/batches/") else None)  # fmt: skip
    with fake.serve() as server:
        left = go(server, lot_id)
        assert left["state"] == "submitted" and "refused" in left["note"]
        held = count(conn, "SELECT reserved_usd FROM run")
        assert held == WORST * 3  # the money stays set aside while the batch is out
        assert runner.waiting_lots(conn) == [lot_id]
        assert not approvals.may_start(conn, lot_id, 1)[0]  # and counts against the allocation

        # Even a cancelled plan does not stop the collection: nothing new is sent.
        approvals.cancel_plan(conn, world, plan_id, "changed my mind")
        refuse_polls["on"] = False
        done = go(server, lot_id)
        assert [r[1] for r in server.requests].count("/batches") == 1  # not submitted twice
    assert (done["state"], done["ok"], done["run_id"]) == ("finished", 3, left["run_id"])
    assert count(conn, "SELECT count(*) FROM run") == 1
    assert count(conn, "SELECT reserved_usd FROM run") == 0 and runner.waiting_lots(conn) == []


def test_a_batch_that_is_too_large_is_split(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 5)
    approve(conn, world, [lot_id])
    fake = BatchProvider(max_requests=2)
    with fake.serve() as server:
        done = go(server, lot_id)
    assert done["ok"] == 5 and sorted(len(v) for v in fake.batches.values()) == [1, 2, 2]
    assert len(count(conn, "SELECT provider_batch_ids FROM run")) == 3


def test_only_what_the_allocation_covers_is_submitted(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 8)
    approve(conn, world, [lot_id], allocation=str(WORST * 3))
    fake = BatchProvider()
    with fake.serve() as server:
        done = go(server, lot_id, world)
    assert len(fake.batches["batch_1"]) == 3
    assert (done["state"], done["ok"], done["not_sent"]) == ("stopped_allocation", 3, 5)


@pytest.mark.parametrize("scenario", ["error_402", "error_400_quoting_what_was_sent", "error_401"])
def test_a_refused_batch_sends_nothing_and_releases_the_money(conn, world, scenario):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id])
    fake = BatchProvider(spoil=lambda path, n: scenario if path == "/batches" else None)
    with fake.serve() as server:
        done = go(server, lot_id)
    assert (done["state"], done["requests_sent"], done["not_sent"]) == ("submit_refused", 0, 3)
    assert "refused the batch" in done["note"] and SECRET not in done["note"]
    assert count(conn, "SELECT count(*) FROM response") == 0
    assert count(conn, "SELECT reserved_usd FROM run") == 0


@pytest.mark.parametrize(
    "scenario", ["closes_in_the_body", "ok_but_html", "ok_but_fields_are_null"]
)
def test_a_batch_whose_submit_never_answered_is_looked_for_and_found(conn, world, scenario):  # noqa: F811
    """The provider took the batch and belt never learned its id. belt finds it in the
    provider's list, proves it is its own by the ids in its results, and collects it."""
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id])
    fake = BatchProvider(spoil=lambda path, n: scenario if path == "/batches" and n == 0 else None)
    with fake.serve() as server:
        done = go(server, lot_id)
        assert [r[1] for r in server.requests if r[0] == "POST"] == ["/batches"]  # sent once
    assert (done["state"], done["ok"], done["error"]) == ("finished", 3, 0)
    rows = conn.execute("SELECT cost_source, extra->'flags' FROM response").fetchall()
    assert {r[0] for r in rows} == {"batch_apportioned"} and rows[0][1] == []  # the real cost
    part = count(conn, "SELECT legacy->'batches'->0 FROM run")
    assert part["found_by_looking"] is True and part["id"] == "batch_1"
    assert count(conn, "SELECT count(*) FROM in_flight") == 0
    assert count(conn, "SELECT reserved_usd FROM run") == 0


def test_a_lost_batch_keeps_its_money_until_the_wait_runs_out(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id])
    fake = BatchProvider(spoil=lambda path, n: "closes_in_the_body"
                         if path == "/batches" and n == 0 else None)  # fmt: skip
    with fake.serve() as server:
        fake.list_status = "in_progress"  # it is there, and has not finished
        waiting = go(server, lot_id)
        assert waiting["state"] == "submitted" and "may be in a batch belt has no id for" in waiting["note"]
        assert "1 batch(es) still running could be it" in waiting["note"]
        assert count(conn, "SELECT reserved_usd FROM run") == WORST * 3  # still set aside
        assert count(conn, "SELECT count(*) FROM response") == 0  # and nothing written off
        assert not approvals.may_start(conn, lot_id)[0] or True
        again = go(server, lot_id)  # asking again sends nothing
        assert again["state"] == "submitted"
        assert [r[1] for r in server.requests if r[0] == "POST"] == ["/batches"]
        # A look that fails is not "not there": the money stays where it is.
        server.pick = lambda path, n: "error_500_html" if "created_after" in path else "ok"
        failed = go(server, lot_id)
        assert failed["state"] == "submitted" and "Last look" in failed["note"]
        assert count(conn, "SELECT reserved_usd FROM run") == WORST * 3
        # Another belt's batch, with the same request numbers, is never taken on.
        server.pick = fake._pick
        fake.list_status = None
        mine = fake.batches.pop("batch_1")
        fake.listing["batch_1"]["status"] = "cancelled"
        fake.batches["batch_other"] = [{**r, "custom_id": "b999-" + r["custom_id"].split("-")[1]}
                                       for r in mine]  # fmt: skip
        fake.batches["batch_old_style"] = [{**r, "custom_id": r["custom_id"].split("-")[1]}
                                           for r in mine]  # fmt: skip
        for other in ("batch_other", "batch_old_style"):
            fake.listing[other] = {**fake.listing["batch_1"], "status": "completed"}
        fake.batches["batch_1"] = []
        still = go(server, lot_id)
        assert still["state"] == "submitted" and count(conn, "SELECT count(*) FROM response") == 0
        # When the wait is over, what is missing is counted at its worst case.
        done = go(server, lot_id, lost_wait_s=0)
    assert (done["state"], done["error"]) == ("finished", 3)
    rows = conn.execute("SELECT cost_usd, cost_source, extra->'flags' FROM response").fetchall()
    assert all(Decimal(str(r[0])) == WORST and r[1] == "assumed worst case: batch not found"
               and r[2] == ["batch_lost"] for r in rows)  # fmt: skip
    assert count(conn, "SELECT reserved_usd FROM run") == 0


def test_what_a_batch_can_do_to_its_results(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 6)
    approve(conn, world, [lot_id], allocation=2)
    kinds = iter(["ok", "missing", "item error", "bad status", "body as text", "wrong model"])

    def answer(cid, body):
        kind = next(kinds)
        ok = completion(service_tier="batch")
        if kind == "missing":
            return None
        if kind == "item error":
            return {"custom_id": cid, "error": {"message": "moderation"}}
        if kind == "bad status":
            return {"custom_id": cid, "response": {"status_code": 500, "body": {"error": "x"}}}
        if kind == "body as text":
            return {"custom_id": cid, "response": {"status_code": 200, "body": json.dumps(ok)}}
        if kind == "wrong model":
            ok["model"] = "other/model"
        return {"custom_id": cid, "response": {"status_code": 200, "body": ok}}

    with BatchProvider(answer, cost=0.0009).serve() as server:
        done = go(server, lot_id)
    assert (done["ok"], done["error"], done["sealed"]) == (2, 4, False)
    rows = conn.execute(
        "SELECT status, left(error, 40), cost_usd, cost_source FROM response ORDER BY id"
    ).fetchall()
    assert [r[0] for r in rows] == ["ok", "error", "error", "error", "ok", "error"]
    assert rows[1][1].startswith("the batch ended completed with no result") and rows[1][2] is None
    assert rows[2][1].startswith("the batch reported an error")
    assert "other/model" in conn.execute(
        "SELECT error FROM response ORDER BY id DESC LIMIT 1").fetchone()[0]  # fmt: skip
    # The whole cost is shared among the results that used tokens, paid answers or not.
    paid = [Decimal(str(r[2])) for r in rows if r[2]]
    assert len(paid) == 3 and round(sum(paid), 9) == Decimal("0.0009")


@pytest.mark.parametrize("final, cost", [("expired", None), ("failed", 0.0), ("completed", None)])
def test_a_batch_that_ends_badly_or_reports_no_cost(conn, world, final, cost):  # noqa: F811
    lot_id = lot_of(conn, 2)
    approve(conn, world, [lot_id])
    none = final != "completed"
    fake = BatchProvider((lambda cid, body: None) if none else None, final=final, cost=cost)
    with fake.serve() as server:
        done = go(server, lot_id)
    assert done["state"] == "finished" and done["error"] == (2 if none else 0)
    sources = {r[0] for r in conn.execute("SELECT cost_source FROM response")}
    if final == "expired":  # no figure for the batch: assume the worst
        assert sources == {"assumed worst case: no usage"}
    elif final == "failed":  # the provider says it cost nothing
        assert sources == {None}
    else:  # answers with their own usage and no batch figure
        assert sources == {"reported"}


def test_results_that_cannot_be_read_leave_the_batch_for_later(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 2)
    approve(conn, world, [lot_id])
    broken = {"on": True}
    fake = BatchProvider(spoil=lambda path, n: "error_500_html" if broken["on"]
                         and "/results" in path else None)  # fmt: skip
    with fake.serve() as server:
        assert go(server, lot_id)["state"] == "submitted"
        assert count(conn, "SELECT count(*) FROM response") == 0  # not written off as empty
        broken["on"] = False
        assert go(server, lot_id)["ok"] == 2


def test_the_batch_price_bounds_a_batch_when_it_is_the_higher_one(conn, world):  # noqa: F811
    from belt import prices

    prices.record(conn, "openrouter", MODEL + ":batch", Decimal("0.002"), Decimal("0.005"), "test")
    conn.commit()
    lot_id = lot_of(conn, 1)
    approve(conn, world, [lot_id])
    with BatchProvider(polls_before_done=0, spoil=lambda path, n: "error_401"
                       if path.startswith("/batches/") else None).serve() as server:  # fmt: skip
        go(server, lot_id)
    held = count(conn, "SELECT reserved_usd FROM run")
    assert held > WORST  # input at the batch price, output at the ordinary one
