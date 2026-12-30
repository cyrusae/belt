"""The running totals the budget check reads, held against the records."""

import pytest

from belt import approvals, ledger
from tests.hostile import Hostile, completion, provider_good
from tests.test_corrections import EACH, answer, propose, spent  # noqa: F401
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import WORST, approve, go, lot_of, world  # noqa: F401


def kept(conn, lot_id):  # noqa: F811
    return conn.execute("SELECT spent_usd, used_tokens, used_requests FROM plan_lot "
                        "WHERE lot_id = %s ORDER BY plan_id DESC LIMIT 1", (lot_id,)).fetchone()  # fmt: skip


def test_the_totals_follow_every_response_and_every_correction(conn, world, spent):  # noqa: F811
    plan_id, known, assumed = spent
    assert kept(conn, known)[0] == EACH * 3 and kept(conn, assumed)[0] == WORST * 2
    assert ledger.check(conn) == []
    # A correction moves the total with it.
    propose(conn, world, EACH * 3)
    answer(conn, world)
    assert kept(conn, assumed)[0] == 0 and approvals.lot_spend(conn, assumed, plan_id) == 0
    assert ledger.check(conn, plan_id) == [] and ledger.main(["check"]) == 0


def test_a_total_that_drifts_is_caught_stops_the_plan_and_can_be_put_right(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 4)
    plan_id = approve(conn, world, [lot_id, lot_of(conn, 1, order="later")], concurrency=1)
    with Hostile("ok", good=provider_good) as server:
        conn.execute("UPDATE plan_lot SET spent_usd = spent_usd - 1 WHERE lot_id = %s", (lot_id,))
        conn.commit()  # as a bug would: the total now reads a dollar low
        done = go(server, lot_id, world)
        assert done["ok"] == 4
        wrong = ledger.check(conn, plan_id)
        assert len(wrong) == 1 and wrong[0]["lot_id"] == lot_id
        assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "paused"
        assert "disagree with its records" in world.notices[-1]["title"]
        with pytest.raises(approvals.NotAllowed, match="ledger repair"):
            go(server, lot_id)
        assert ledger.main(["check"]) == 1
        assert ledger.repair(conn) == 1 and ledger.check(conn) == []
    assert float(kept(conn, lot_id)[0]) == pytest.approx(completion()["usage"]["cost"] * 4)
