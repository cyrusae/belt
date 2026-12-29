"""The running totals belt checks budgets against, and a check of them against the record.

    uv run python -m belt.ledger check      (compare every live plan's totals with its records)
    uv run python -m belt.ledger repair     (set the totals to what the records say)

The record is the responses. The totals on `plan_lot` (spent, tokens used, requests used)
are kept by the database as responses and corrections are written, so that the check
before each request reads a few rows however large the lot is. They are a convenience and
never the truth: `check` adds the records up the long way and says where the two differ,
and belt runs it whenever a run ends. A difference means a bug. belt then pauses the plan
and says so, because a total that reads low could let a lot spend more than was approved.
"""

from __future__ import annotations

import argparse

import psycopg

from belt import db

# For each lot under a plan: the totals as kept, and the same figures from the records.
COMPARE = (
    "SELECT pl.plan_id, pl.lot_id, pl.spent_usd, pl.used_tokens, pl.used_requests, "
    "COALESCE((SELECT sum(cost_now(x)) FROM run u JOIN response x ON x.run_id = u.id "
    " WHERE u.plan_id = pl.plan_id AND u.lot_id = pl.lot_id), 0), "
    "CASE WHEN pl.token_limit IS NULL THEN 0 ELSE COALESCE((SELECT sum(CASE "
    " WHEN x.completion_tokens IS NOT NULL THEN x.completion_tokens "
    " WHEN x.cost_source LIKE 'assumed worst case%%' "
    " THEN COALESCE((l.params->>'max_tokens')::bigint, 0) ELSE 0 END) "
    " FROM run u JOIN response x ON x.run_id = u.id JOIN lot l ON l.id = u.lot_id "
    " WHERE u.plan_id = pl.plan_id AND u.lot_id = pl.lot_id), 0) END, "
    "(SELECT count(*) FROM lot_place p WHERE p.plan_id = pl.plan_id AND p.lot_id = pl.lot_id) "
    "FROM plan_lot pl"
)


def check(conn: psycopg.Connection, plan_id: int | None = None) -> list[dict]:
    """Where a lot's running totals differ from what its records add up to. Empty when
    they agree. With no plan given, every plan that is approved or paused."""
    where = (" WHERE pl.plan_id = %s" if plan_id is not None else
             " JOIN plan p ON p.id = pl.plan_id WHERE p.status IN ('approved', 'paused')")  # fmt: skip
    rows = conn.execute(COMPARE + where, (plan_id,) if plan_id is not None else ()).fetchall()
    wrong = []
    for plan, lot, spent, tokens, requests, true_spent, true_tokens, places in rows:
        if spent != true_spent or tokens != true_tokens or requests != places:
            wrong.append({"plan_id": plan, "lot_id": lot,
                          "spent_usd": (str(spent), str(true_spent)),
                          "used_tokens": (tokens, int(true_tokens)),
                          "used_requests": (requests, places)})  # fmt: skip
    return wrong


def repair(conn: psycopg.Connection, plan_id: int | None = None) -> int:
    """Set the totals to what the records say. Returns how many lots were changed."""
    wrong = check(conn, plan_id)
    for w in wrong:
        conn.execute(
            "UPDATE plan_lot SET spent_usd = %s, used_tokens = %s, used_requests = %s "
            "WHERE plan_id = %s AND lot_id = %s",
            (w["spent_usd"][1], w["used_tokens"][1], w["used_requests"][1],
             w["plan_id"], w["lot_id"]))  # fmt: skip
    conn.commit()
    return len(wrong)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="belt's running totals against its records.")
    parser.add_argument("what", choices=["check", "repair"])
    parser.add_argument("--plan", type=int)
    args = parser.parse_args(argv)
    with db.connect() as conn:
        if args.what == "repair":
            print(f"corrected the totals of {repair(conn, args.plan)} lot(s)")
            return 0
        wrong = check(conn, args.plan)
        for w in wrong:
            print(f"plan {w['plan_id']} lot {w['lot_id']}: kept, then from the records: "
                  f"spent {w['spent_usd']}, tokens {w['used_tokens']}, "
                  f"requests {w['used_requests']}")  # fmt: skip
        print("The totals agree with the records." if not wrong
              else f"{len(wrong)} lot(s) disagree. `repair` sets them to what the records say.")
        return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
