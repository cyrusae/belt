"""Stopping belt by hand, with no agent and no approval bot.

    python -m belt.stop status
    python -m belt.stop cancel <plan> "why"
    python -m belt.stop pause-all "why"

On the cluster: kubectl -n belt exec deploy/belt -c belt -- python -m belt.stop status

Starting anything needs a person's tap through the approval bot. Stopping never does:
these act on the database, take effect before they return, and tell the approval channel
afterwards if it can be reached (and later if it cannot).

There is no resume here on purpose. A paused plan resumes by its Resume button.
"""

from __future__ import annotations

import argparse
import os

from belt import approvals, db, grants
from belt.bot import HttpBot

WHO = {"client": "the owner, from the command line"}


def _bot():
    if os.environ.get("BELT_BOT_URL") and os.environ.get("BELT_BOT_TOKEN"):
        return HttpBot()
    return None


def status(conn) -> list[str]:
    lines = []
    plans = conn.execute(
        "SELECT p.id, j.slug, p.status, p.ceiling_usd, (SELECT count(*) FROM plan_lot "
        "WHERE plan_id = p.id) FROM plan p JOIN project j ON j.id = p.project_id "
        "WHERE p.status IN ('approved', 'paused') ORDER BY p.id"
    ).fetchall()
    standing = grants.live(conn)
    if not plans and not standing:
        lines.append("No plan is approved or paused, so nothing can be sent.")
    for grant_id, project, ceiling, ends in standing:
        lines.append(f"grant {grant_id} ({project}): small plans may start without asking, up to "
                     f"${ceiling}, until {ends:%Y-%m-%d %H:%M} UTC")  # fmt: skip
    for plan_id, project, state, ceiling, lots in plans:
        left = approvals.outstanding(conn, plan_id)
        lines.append(
            f"plan {plan_id} ({project}): {state}, {lots} lot(s), ceiling ${ceiling}; "
            f"{left['runs_sending']} run(s) sending, {left['batches_at_the_provider']} "
            f"batch(es) at the provider, ${left['worst_case_still_to_come_usd']} set aside"
        )
    from belt import outbox

    owed = outbox.waiting(conn)
    if owed:
        lines.append(f"{owed} message(s) for the approval channel not yet delivered.")
    refused = conn.execute(
        "SELECT count(*) FROM owed_notice WHERE refused_at > now() - interval '7 days'"
    ).fetchone()[0]
    if refused:
        lines.append(f"{refused} notice(s) in the last week were refused by the bot and never "
                     "posted (see owed_notice.last_error).")  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stop belt by hand. Needs no approval bot.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="what could send right now, and what is outstanding")
    c = sub.add_parser("cancel", help="cancel one plan for good")
    c.add_argument("plan", type=int)
    c.add_argument("reason")
    a = sub.add_parser("pause-all", help="end every grant and pause every approved plan (Resume is a tap)")
    a.add_argument("reason")
    args = p.parse_args(argv)
    with db.connect() as conn:
        if args.cmd == "status":
            print("\n".join(status(conn)))
            return 0
        if args.cmd == "cancel":
            try:
                left = approvals.cancel_plan(conn, _bot(), args.plan, args.reason, WHO)
            except approvals.NotAllowed as refusal:
                print(refusal)
                return 1
            print(f"Plan {args.plan} is cancelled. Nothing new will be sent under it.")
            print(
                f"Not recalled: {left['runs_sending']} run(s) finishing requests in flight, "
                f"{left['batches_at_the_provider']} batch(es) at the provider, at most "
                f"${left['worst_case_still_to_come_usd']} more."
            )
        else:
            standing = [g[0] for g in grants.live(conn)]
            plans = approvals.pause_everything(conn, _bot(), args.reason)
            if standing:
                print(f"Ended grant(s) {', '.join(map(str, standing))}.")
            if not plans:
                print("No plan was approved, so there was nothing to pause.")
            else:
                print(
                    f"Paused plan(s) {', '.join(map(str, plans))}. Nothing new will be sent. "
                    "Each resumes by the Resume button on its card."
                )
        from belt import outbox

        owed = outbox.waiting(conn)
        print("The approval channel has been told." if not owed else
              f"The approval channel could not be told yet ({owed} message(s) owed); belt "
              "will deliver them when the bot is reachable.")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
