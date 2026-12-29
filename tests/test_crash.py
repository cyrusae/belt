"""belt killed in the middle of sending: what was in flight may still be billed, so it
must go on counting against what a person approved. The provider here is a stand-in."""

import os
import signal
import subprocess
import sys
import threading
import time
from decimal import Decimal

import pytest

from belt import approvals, runner
from tests.hostile import SECRET, BatchProvider, Hostile, provider_good
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import WORST, approve, go, lot_of, world  # noqa: F401

CHILD = """
import sys
from belt import runner
runner.run_lot(int(sys.argv[1]), None, runner.Settings(
    url=sys.argv[2], key=sys.argv[3], backoff_s=0.01, batch_poll_s=0.01, batch_http_s=30.0))
"""


class Holding:
    """Answers the first `let` requests, then takes requests in and answers none of them
    until `open` is set. `took` counts the ones held."""

    def __init__(self, path: str | None = None, let: int = 0):
        self.open, self.path, self.took, self.let = threading.Event(), path, 0, let

    def __call__(self, path: str, n: int) -> str:
        if (self.path is None or path == self.path) and n >= self.let:
            self.took += 1
            self.open.wait(20)
        return "ok"


def kill_while_in_flight(server, holding, lot_id, expected):
    """Run the lot in a process of its own and kill it once `expected` requests are out."""
    before = holding.took
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(lot_id), server.url, SECRET],
                             env=os.environ, stderr=subprocess.PIPE)  # fmt: skip
    deadline = time.monotonic() + 15
    while holding.took - before < expected and child.poll() is None:
        assert time.monotonic() < deadline, "the requests never arrived"
        time.sleep(0.02)
    if not expected:
        child.wait(15)  # nothing left that it may send, so it ends by itself
    elif child.poll() is None:
        child.send_signal(signal.SIGKILL)
    child.communicate()
    return holding.took - before


def wait_until_dead(conn, lot_id):  # noqa: F811
    """Postgres notices a killed client a moment later, and then frees its lock."""
    for _ in range(200):
        if runner._lock(conn, lot_id):
            conn.execute("SELECT pg_advisory_unlock(%s, %s)", (runner.LOCK_SPACE, lot_id))
            conn.commit()
            return
        time.sleep(0.02)
    raise AssertionError("the dead run still holds its lot")


def recorded(conn) -> Decimal:  # noqa: F811
    return Decimal(str(count(conn, "SELECT COALESCE(sum(cost_usd::numeric), 0) FROM response")))


def test_kills_and_restarts_never_send_more_than_was_approved(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 8)
    allocation = WORST * 8
    approve(conn, world, [lot_id], allocation=str(allocation), concurrency=4, timeout_s=30)
    holding = Holding()
    with Hostile(holding, good=provider_good) as server:
        for expected in (4, 4, 0, 0):
            assert kill_while_in_flight(server, holding, lot_id, expected) == expected
            wait_until_dead(conn, lot_id)
        # Were every request billed at its worst case, the bill would be the allocation.
        assert len(server.requests) * WORST == allocation
        holding.open.set()
        assert runner.sweep_dead(conn) == 0
        done = go(server, lot_id)
        assert (done["state"], done["requests_sent"]) == ("stopped_allocation", 0)
    assert recorded(conn) == allocation
    assert count(conn, "SELECT count(*) FROM in_flight") == 0
    assert count(conn, "SELECT sum(reserved_usd) FROM run") == 0


def test_the_archive_says_which_requests_were_lost(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 6)
    plan_id = approve(conn, world, [lot_id], allocation=5, concurrency=2, timeout_s=30)
    holding = Holding()
    with Hostile(holding, good=provider_good) as server:
        kill_while_in_flight(server, holding, lot_id, 2)
        wait_until_dead(conn, lot_id)
        assert count(conn, "SELECT count(*) FROM in_flight") == 2
        assert runner.sweep_dead(conn) == 1
        assert runner.sweep_dead(conn) == 0
        lost = conn.execute(
            "SELECT status, cost_usd::numeric, cost_source, attempt, extra->'flags', "
            "started_at IS NOT NULL, ended_at FROM response").fetchall()  # fmt: skip
        assert lost == [("error", WORST, "assumed worst case: belt stopped before the answer",
                         1, ["belt_stopped"], True, None)] * 2  # fmt: skip
        assert count(conn, "SELECT count(*) FROM run_item WHERE outcome = 'error' "
                           "AND response_id IS NOT NULL") == 2  # fmt: skip
        assert conn.execute("SELECT state, reserved_usd FROM run").fetchall() == [
            ("interrupted", 0)]  # fmt: skip
        assert approvals.lot_spend(conn, lot_id, plan_id) == WORST * 2
        holding.open.set()
        done = go(server, lot_id)  # there is room, so the rest and the lost two are sent
    assert (done["state"], done["ok"], done["sealed"]) == ("finished", 6, True)


def test_a_crash_inside_belt_keeps_what_was_in_flight(conn, world, monkeypatch):  # noqa: F811
    lot_id = lot_of(conn, 3)
    plan_id = approve(conn, world, [lot_id], concurrency=3)

    def broken(*args, **kw):
        raise RuntimeError("a bug")

    monkeypatch.setattr(runner, "_record", broken)
    with Hostile("ok", good=provider_good) as server, pytest.raises(RuntimeError):
        go(server, lot_id)
    assert conn.execute("SELECT state, reserved_usd FROM run").fetchall() == [("crashed", 0)]
    assert approvals.lot_spend(conn, lot_id, plan_id) == WORST * 3


def approve_batch(conn, bot, lot_id, allocation):  # noqa: F811
    plan_id = approvals.create_plan(conn, "trial", [
        {"lot_id": lot_id, "allocation_usd": str(allocation), "mode": "batch"}], 5)  # fmt: skip
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return plan_id


def test_a_batch_whose_id_was_never_kept_still_counts(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve_batch(conn, world, lot_id, WORST * 3)
    fake, holding = BatchProvider(), Holding("/batches")
    with fake.serve() as server:
        server.pick = holding
        assert kill_while_in_flight(server, holding, lot_id, 1) == 1
        wait_until_dead(conn, lot_id)
        holding.open.set()
        done = go(server, lot_id, batch_poll_s=0.01)
    # The provider had taken the batch. belt finds it and collects it: nothing is sent a
    # second time and the real cost replaces the worst case.
    assert (done["state"], done["ok"], done["error"]) == ("finished", 3, 0)
    assert len(fake.batches) == 1 and count(conn, "SELECT count(*) FROM in_flight") == 0
    assert count(conn, "SELECT reserved_usd FROM run") == 0
    assert 0 < recorded(conn) < WORST * 3


def test_a_batch_split_in_two_and_killed_between_them(conn, world):  # noqa: F811
    """The first half is collected, and the second, whose id was never kept, is found."""
    lot_id = lot_of(conn, 4)
    approve_batch(conn, world, lot_id, WORST * 4)
    fake = BatchProvider(max_requests=2, polls_before_done=0)
    arrived, release = threading.Event(), threading.Event()
    with fake.serve() as server:
        ordinary = server.pick

        def pick(path, n):
            if path == "/batches" and n == 2:  # 0: all four, too large; 1: the first half
                arrived.set()
                release.wait(20)
            return ordinary(path, n)

        server.pick = pick
        child = subprocess.Popen([sys.executable, "-c", CHILD, str(lot_id), server.url, SECRET],
                                 env=os.environ)  # fmt: skip
        assert arrived.wait(15)
        child.kill()
        child.wait()
        wait_until_dead(conn, lot_id)
        release.set()
        assert runner.sweep_dead(conn) == 0 and runner.waiting_lots(conn) == [lot_id]
        done = go(server, lot_id, batch_poll_s=0.01)
    assert (done["state"], done["ok"], done["error"]) == ("finished", 4, 0)
    assert count(conn, "SELECT reserved_usd FROM run") == 0
    assert len(fake.batches) == 2  # nothing was submitted again
    found = count(conn, "SELECT legacy->'batches' FROM run ORDER BY id LIMIT 1")
    assert [bool(p.get("found_by_looking")) for p in found] == [False, True]


def test_a_refused_half_releases_the_half_never_submitted(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 4)
    approve_batch(conn, world, lot_id, WORST * 4)
    fake = BatchProvider(max_requests=2, spoil=lambda path, n: "error_402"
                         if path == "/batches" and n == 1 else None)  # fmt: skip
    with fake.serve() as server:
        done = go(server, lot_id, batch_poll_s=0.01)
    assert (done["state"], done["requests_sent"], done["not_sent"]) == ("submit_refused", 0, 4)
    assert count(conn, "SELECT count(*) FROM response") == 0
    assert count(conn, "SELECT count(*) FROM in_flight") == 0


def test_a_lost_request_can_be_sent_again_on_hardware_of_your_own(conn, world):  # noqa: F811
    """The limits a plan gets by default cover the lot once. Sending a lost request again
    is still that request, so it does not need room for another. This matters at the end
    of a lot, when every place is taken."""
    from tests import test_vllm as own

    lot_id = own.lot(conn, n=6)
    own.approve(conn, world, [{"lot_id": lot_id,
                               "delivery": {"timeout_s": 30, "concurrency": 2}}])  # fmt: skip
    holding = Holding("/v1/chat/completions", let=4)
    with Hostile(holding, good=own.serving()) as server:
        own.register(conn, server)
        kill_while_in_flight(server, holding, lot_id, 2)
        wait_until_dead(conn, lot_id)
        holding.open.set()
        done = own.go(lot_id)
    assert (done["state"], done["ok"], done["sealed"]) == ("finished", 2, True) and done["cached"] == 4


def test_lost_requests_still_use_up_the_limits_for_the_others(conn, world):  # noqa: F811
    from tests import test_vllm as own

    lot_id = own.lot(conn, n=6)
    own.approve(conn, world, [{"lot_id": lot_id, "request_limit": 3, "token_limit": 250,
                               "delivery": {"timeout_s": 30, "concurrency": 2}}])  # fmt: skip
    holding = Holding("/v1/chat/completions")
    with Hostile(holding, good=own.serving(tokens=50)) as server:
        own.register(conn, server)
        kill_while_in_flight(server, holding, lot_id, 2)
        wait_until_dead(conn, lot_id)
        holding.open.set()
        done = own.go(lot_id)
    # Three different requests and no fourth; the two lost ones count 100 tokens for good.
    assert (done["state"], done["ok"], done["not_sent"]) == ("stopped_limit", 3, 3)
