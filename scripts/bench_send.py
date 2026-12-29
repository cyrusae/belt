"""Time belt's own work when sending a lot, against a stand-in provider that answers at once.

    uv run python scripts/bench_send.py --requests 4000 --concurrency 4

Whatever time this shows is belt's bookkeeping, not a provider's latency: the budget
check before each request, storing each answer, and the round trips to the database.
It makes a throwaway database beside the one in BELT_DSN and drops it afterwards.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.hostile import MODEL, PINNED, SECRET, Hostile, provider_good
from tests.test_approvals import FakeBot, tap

from belt import approvals, db, prices, runner, submit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=4000)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    name, base = f"belt_bench_{os.getpid()}", db.dsn().rsplit("/", 1)[0]
    admin = psycopg.connect(db.dsn(), autocommit=True)
    admin.execute(f"CREATE DATABASE {name}")
    os.environ["BELT_DSN"] = f"{base}/{name}"
    os.environ["BELT_ROUTE_CHECK"] = "off"
    try:
        conn = psycopg.connect(os.environ["BELT_DSN"])
        db.migrate(conn)
        submit.create_project(conn, "bench")
        bot = FakeBot()
        protocol_id = submit.draft_protocol(conn, "bench", "scratch")
        request_id = approvals.request_registration(conn, bot, protocol_id, "scratch")
        approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
        prices.record(conn, "openrouter", MODEL, "0.000001", "0.000001", "bench")
        conn.commit()
        items = [{"item_key": f"i{n}", "messages": [{"role": "user", "content": f"Rate {n}."}]}
                 for n in range(args.requests)]  # fmt: skip
        setup = {"api_provider": "openrouter", "model": MODEL, "inference_provider": PINNED}
        lot_id = submit.submit_lot(conn, "bench", "scratch", "bench", setup, items,
                                   {"max_tokens": 16})["lot_id"]  # fmt: skip
        plan_id = approvals.create_plan(conn, "bench", [
            {"lot_id": lot_id, "allocation_usd": 1000,
             "delivery": {"concurrency": args.concurrency}}], 1000)  # fmt: skip
        request_id = approvals.request_approval(conn, bot, plan_id)
        approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
        conn.close()
        with Hostile("ok", good=provider_good) as server:
            started = time.perf_counter()
            done = runner.run_lot(lot_id, None, runner.Settings(url=server.url, key=SECRET))
            took = time.perf_counter() - started
        with psycopg.connect(os.environ["BELT_DSN"]) as check:
            rows = check.execute(
                "SELECT extract(epoch FROM started_at) FROM response ORDER BY id").fetchall()
        stamps = [float(r[0]) for r in rows]
        tenth = max(len(stamps) // 10, 1)
        first = tenth / max(stamps[tenth - 1] - stamps[0], 1e-9)
        last = tenth / max(stamps[-1] - stamps[-tenth], 1e-9)
        print(f"{args.requests} requests, {args.concurrency} at a time: {took:.1f}s, "
              f"{args.requests / took:,.0f}/s overall; first tenth {first:,.0f}/s, "
              f"last tenth {last:,.0f}/s; ok {done['ok']}")  # fmt: skip
    finally:
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
