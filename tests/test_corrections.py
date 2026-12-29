"""Correcting costs belt had to assume: asked for by anyone, applied only by a tap."""

import json
import sqlite3
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from belt import approvals, bill, clients, corrections, snapshot
from belt.app import app
from tests.hostile import SECRET, Hostile, completion, provider_good
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import WORST, approve, go, lot_of, world  # noqa: F401

EACH = Decimal("0.00002")  # what the stand-in provider reports for one answer


def asking(what: str, n: int) -> list[dict]:
    return [{"item_key": f"{what}-{i}", "messages": [{"role": "user", "content": f"{what} {i}."}]}
            for i in range(n)]  # fmt: skip


def no_usage(path: str) -> bytes:
    body = completion()
    del body["usage"]
    return json.dumps(body).encode()


@pytest.fixture
def spent(conn, world):  # noqa: F811
    """Three answers with a reported cost, and two whose cost had to be assumed."""
    known, assumed = lot_of(conn, 3), lot_of(conn, order="lost", items=asking("Weigh", 2))
    plan_id = approve(conn, world, [known, assumed])
    with Hostile("ok", good=provider_good) as server:
        go(server, known)
    with Hostile("ok", good=no_usage) as server:
        go(server, assumed)
    assert count(conn, "SELECT count(*) FROM response WHERE cost_source LIKE 'assumed%%'") == 2
    return plan_id, known, assumed


def key_says(usd) -> Hostile:
    return Hostile("ok", good=lambda path: json.dumps({"data": {"usage": float(usd)}}).encode())


def propose(conn, bot, usd, note="The two lost answers were never charged."):  # noqa: F811
    with key_says(usd) as key:
        return corrections.propose(conn, bot, SECRET, note, url=key.url,
                                   requester={"token": "agent"})  # fmt: skip


def answer(conn, bot, action="approve", request_id=None):  # noqa: F811
    ask = bot.asks[-1]
    return approvals.handle_tap(conn, tap(request_id or ask["request_id"], ask["content_hash"],
                                          action=action))  # fmt: skip


def test_a_correction_is_asked_for_shown_and_applied_only_by_a_tap(conn, world, spent, tmp_path):  # noqa: F811
    plan_id, known, assumed = spent
    before = approvals.lot_spend(conn, assumed, plan_id)
    assert before == WORST * 2

    asked = propose(conn, world, EACH * 3)  # the key was charged for the three known only
    assert asked["responses"] == 2 and Decimal(asked["true_usd"]) == 0
    assert Decimal(asked["freed_usd"]) == WORST * 2
    card = json.dumps(world.asks[-1])
    assert "Correct 2 assumed costs" in card and "cost nothing" in card
    assert "belt is the only thing using this key. belt cannot check that" in card
    assert SECRET not in card
    # Asking changed nothing.
    assert count(conn, "SELECT count(*) FROM cost_correction") == 0
    assert approvals.lot_spend(conn, assumed, plan_id) == before
    with pytest.raises(approvals.NotAllowed, match="already waiting"):
        propose(conn, world, EACH * 3)

    done = answer(conn, world)
    assert done["status"] == "corrected" and "is free again" in done["detail"]
    rows = conn.execute("SELECT original_usd, corrected_usd, is_share, how_known, "
                        "approved_by_name FROM cost_correction").fetchall()  # fmt: skip
    assert [(r[0], r[1], r[2], r[4]) for r in rows] == [(WORST, 0, False, "cyrus")] * 2
    assert "left nothing" in rows[0][3]
    # The response rows keep what was first recorded.
    assert count(conn, "SELECT count(*) FROM response WHERE cost_source LIKE 'assumed%%' "
                       "AND cost_usd > 0") == 2  # fmt: skip
    # Everything that adds up money now agrees on the corrected figure.
    assert approvals.lot_spend(conn, assumed, plan_id) == 0
    assert approvals.lot_spend(conn, known, plan_id) == EACH * 3
    recorded = bill.recorded(conn, SECRET)
    assert recorded["total"] == EACH * 3 and recorded["assumed"] == 0
    assert recorded["first_recorded"] == EACH * 3 + WORST * 2
    assert recorded["by_source"]["corrected (was assumed)"]["tries"] == 2
    snapshot.take(conn, "trial", tmp_path)
    with sqlite3.connect(tmp_path / "trial.sqlite") as lite:
        assert lite.execute("SELECT sum(cost_usd) FROM lot_summary").fetchone()[0] == pytest.approx(
            float(EACH * 3))  # fmt: skip
        assert lite.execute("SELECT count(*), sum(corrected_usd) FROM cost_correction"
                            ).fetchone() == (2, 0)  # fmt: skip
        assert "approved_by" not in {r[1] for r in lite.execute("PRAGMA table_info(cost_correction)")}
    assert answer(conn, world)["detail"] == "Already approved."  # a second tap does nothing
    with pytest.raises(approvals.NotAllowed, match="No assumed cost"):
        propose(conn, world, EACH * 3)


def test_a_total_that_is_not_zero_is_shared_out_and_says_so(conn, world, spent):  # noqa: F811
    asked = propose(conn, world, EACH * 3 + WORST)  # the two cost one worst case between them
    assert Decimal(asked["true_usd"]) == WORST
    assert "Nobody knows how that divides" in json.dumps(world.asks[-1])
    answer(conn, world)
    rows = conn.execute("SELECT corrected_usd, is_share, how_known FROM cost_correction").fetchall()
    assert [(r[0], r[1]) for r in rows] == [(WORST / 2, True)] * 2 and "a share" in rows[0][2]

    # More than was assumed is possible, is said plainly, and raises what was spent.
    conn.execute("DELETE FROM cost_correction")
    conn.commit()
    propose(conn, world, EACH * 3 + WORST * 3)
    assert "MORE than" in json.dumps(world.asks[-1])
    assert "more was spent" in answer(conn, world)["detail"]


def test_what_cannot_be_worked_out_is_refused_and_a_stale_sum_is_not_applied(conn, world, spent):  # noqa: F811
    plan_id, _, assumed = spent
    with pytest.raises(approvals.NotAllowed, match="less than the .* belt knows"):
        propose(conn, world, EACH * 2)
    with pytest.raises(approvals.NotAllowed, match="Say why"):
        propose(conn, world, EACH * 3, note=" ")
    with Hostile("error_500_html") as down, pytest.raises(approvals.NotAllowed, match="key report"):
        corrections.propose(conn, world, SECRET, "why", url=down.url)
    # Something still out on the key: its cost is not in the total yet.
    run_id = count(conn, "SELECT max(id) FROM run")
    request_id = count(conn, "SELECT max(id) FROM request")
    conn.execute("INSERT INTO in_flight (run_id, request_id, worst_usd) VALUES (%s, %s, 0.01)",
                 (run_id, request_id))  # fmt: skip
    conn.commit()
    with pytest.raises(approvals.NotAllowed, match="still out on this key"):
        propose(conn, world, EACH * 3)
    conn.execute("DELETE FROM in_flight")
    conn.commit()

    # Worked out, then belt spends more on the key before the tap: the sum no longer holds.
    propose(conn, world, EACH * 3)
    more = lot_of(conn, order="later", items=asking("Name", 1))
    approve(conn, world_bot := type(world)(), [more], ceiling=6)
    with Hostile("ok", good=provider_good) as server:
        go(server, more)
    stale = answer(conn, world)
    assert stale["status"] == "out of date" and "Nothing was changed" in stale["detail"]
    assert count(conn, "SELECT count(*) FROM cost_correction") == 0
    assert count(conn, "SELECT status FROM approval_request WHERE kind = 'correction'") == "cancelled"
    assert world_bot.asks
    # Denied: nothing changes either.
    propose(conn, world, EACH * 4)
    assert answer(conn, world, "deny")["status"] == "denied"
    assert approvals.lot_spend(conn, assumed, plan_id) == WORST * 2


def test_no_route_applies_a_correction(conn, world, spent, monkeypatch):  # noqa: F811
    from belt import api

    everywhere = {"Authorization": "Bearer " + clients.add(conn, "agent", True)}
    scoped = {"Authorization": "Bearer " + clients.add(conn, "one-project", True, "trial")}
    conn.commit()
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    app.dependency_overrides[api.get_bot] = lambda: world
    try:
        with key_says(EACH * 3) as key, TestClient(app) as http:
            monkeypatch.setattr(bill, "KEY_URL", key.url)
            assert http.post("/corrections", json={"note": "why"}, headers=scoped).status_code == 403
            asked = http.post("/corrections", json={"note": "why"}, headers=everywhere)
            assert asked.status_code == 202 and asked.json()["responses"] == 2
            assert http.get("/corrections", headers=everywhere).json() == []  # nothing applied
            listed = http.get("/approvals", headers=everywhere).json()
            assert listed[0]["kind"] == "correction" and listed[0]["project"] is None
            assert all(r["kind"] != "correction"
                       for r in http.get("/approvals", headers=scoped).json())  # fmt: skip
            # Every way of writing to corrections is a way of asking.
            paths = [p for p, methods in app.openapi()["paths"].items()
                     if "correction" in p for m in methods if m != "get"]  # fmt: skip
            assert paths == ["/corrections"]
            answer(conn, world)
            now = http.get("/corrections", headers=everywhere).json()
            assert len(now) == 2 and Decimal(now[0]["corrected_usd"]) == 0
            assert Decimal(now[0]["original_usd"]) == WORST and now[0]["is_share"] is False
    finally:
        app.dependency_overrides.clear()
