"""When belt stops something and asks a person what to do.

Two things stop on their own. A lot is paused when its requests keep failing; the rest
of the plan carries on. A plan is held when a lot marked "hold after" seals; nothing
more is sent under it until someone has looked.

Either way belt posts a question with the same three answers: carry on, leave it
stopped, or end it. Only a tap answers. An agent can ask for the question to be posted
again (if the bot was down), and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime

import psycopg

from belt import outbox
from belt.approvals import DELIVERY, NotAllowed, _fact, _outcome, _spent
from belt.bot import Bot, BotError

BUTTONS = {
    "failures": [{"action": "resume", "label": "Resume this lot", "style": "success"},
                 {"action": "keep_paused", "label": "Keep paused", "style": "secondary"},
                 {"action": "halt", "label": "Halt this lot", "style": "danger"}],
    "hold_point": [{"action": "resume", "label": "Continue the plan", "style": "success"},
                   {"action": "keep_paused", "label": "Keep holding", "style": "secondary"},
                   {"action": "halt", "label": "Stop the plan here", "style": "danger"}],
}  # fmt: skip


def lot_is_complete(conn: psycopg.Connection, lot_id: int) -> bool:
    """Every item has an answer."""
    return not conn.execute(
        "SELECT 1 FROM lot_item li WHERE li.lot_id = %s AND NOT EXISTS (SELECT 1 FROM response r "
        "WHERE r.request_id = li.request_id AND r.status = 'ok') LIMIT 1",
        (lot_id,),
    ).fetchone()


def seal_if_complete(conn: psycopg.Connection, lot_id: int, run_id: int) -> bool:
    """Seal the lot if it just became complete. True only the first time."""
    if not lot_is_complete(conn, lot_id):
        return False
    sealed = conn.execute(
        "UPDATE lot SET sealed_at = now(), sealed_run_id = %s WHERE id = %s AND sealed_at IS NULL "
        "RETURNING id",
        (run_id, lot_id),
    ).fetchone()
    conn.commit()
    return sealed is not None


def complete_finished(conn: psycopg.Connection, bot: Bot | None = None) -> list[int]:
    """Mark as completed every approved plan with nothing left to do: each lot sealed or
    halted, no run sending, no batch at a provider, no question waiting. A completed plan
    covers no further sending. The card's footer and a notice are owed in the same
    transaction. Returns the plans completed."""
    from belt.approvals import deliver_owed

    rows = conn.execute(
        "UPDATE plan p SET status = 'completed', completed_at = now() WHERE p.status = 'approved' "
        "AND EXISTS (SELECT 1 FROM plan_lot pl WHERE pl.plan_id = p.id) "
        "AND NOT EXISTS (SELECT 1 FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id "
        "WHERE pl.plan_id = p.id AND pl.state <> 'halted' AND l.sealed_at IS NULL) "
        "AND NOT EXISTS (SELECT 1 FROM run r WHERE r.plan_id = p.id "
        "AND r.state IN ('running', 'submitted')) "
        "AND NOT EXISTS (SELECT 1 FROM approval_request q WHERE q.plan_id = p.id "
        "AND q.kind = 'pause' AND q.status = 'pending') "
        "RETURNING p.id, p.content_hash, p.ceiling_usd"
    ).fetchall()
    for plan_id, plan_hash, ceiling in rows:
        sealed, halted = conn.execute(
            "SELECT count(*) FILTER (WHERE pl.state <> 'halted'), "
            "count(*) FILTER (WHERE pl.state = 'halted') FROM plan_lot pl WHERE pl.plan_id = %s",
            (plan_id,),
        ).fetchone()
        spent = conn.execute(
            "SELECT COALESCE(sum(cost_now(x)), 0) FROM run r JOIN response x "
            "ON x.run_id = r.id WHERE r.plan_id = %s",
            (plan_id,),
        ).fetchone()[0]
        lots = f"{sealed} lot(s) sealed" + (f", {halted} halted" if halted else "")
        detail = f"Completed: {lots}. Spent {_spent(spent)} of {_spent(ceiling)} approved."
        card = None
        for request_id, message_id in conn.execute(
            "SELECT id, message_id FROM approval_request WHERE plan_id = %s AND kind = 'plan' "
            "AND status = 'approved' ORDER BY requested_at",
            (plan_id,),
        ).fetchall():
            outbox.owe_status(conn, request_id, "completed", "good", detail)
            card = message_id or card
        outbox.owe_notice(conn, plan_id, {
            **({"reply_to": card} if card else {}),
            "request_id": f"d{plan_id}-{uuid.uuid4().hex[:12]}", "content_hash": plan_hash,
            "title": f"Plan {plan_id} completed", "status": "completed", "tone": "good",
            "requester": [{"label": "client", "value": "belt", "trust": "client"}],
            "sections": [{"provenance": "computed", "title": "Result", "facts": [
                              _fact(lots, "Lots"), _fact(_spent(spent), "Spent", "money"),
                              _fact(_spent(ceiling), "Approved", "money")]},
                         {"provenance": "computed", "title": "Effect",
                          "text": "Nothing is left to send under this plan, and it covers no "
                                  "further sending. Sending any of its lots again needs a new "
                                  "plan and a new approval."}],
        })  # fmt: skip
    conn.commit()
    if rows and bot is not None:
        deliver_owed(conn, bot)
    return [r[0] for r in rows]


def waiting_on(conn: psycopg.Connection, plan_id: int, lot_id: int) -> list[str]:
    """Names of the lots this one depends on, under this plan, that have not sealed."""
    rows = conn.execute(
        "SELECT o.slug FROM plan_lot pl JOIN lot d ON d.id = ANY(pl.depends_on) "
        'JOIN "order" o ON o.id = d.order_id WHERE pl.plan_id = %s AND pl.lot_id = %s '
        "AND d.sealed_at IS NULL ORDER BY o.slug",
        (plan_id, lot_id),
    ).fetchall()
    return [r[0] for r in rows]


def stop_and_ask(conn: psycopg.Connection, bot: Bot | None, plan_id: int, lot_id: int,
                 trigger: str, note: str, facts: list[dict] | None = None) -> str:  # fmt: skip
    """Record the stop and the question together, then try to post the question. The
    stop is what matters. If the bot cannot be reached the question stays owed and is
    posted when it can be (`deliver_questions`), with no agent involved."""
    if trigger == "failures":
        conn.execute(
            "UPDATE plan_lot SET state = 'paused', state_note = %s WHERE plan_id = %s "
            "AND lot_id = %s AND state = 'active'",
            (note[:900], plan_id, lot_id),
        )
    else:
        conn.execute(
            "UPDATE plan SET status = 'paused', pause_note = %s WHERE id = %s "
            "AND status = 'approved'",
            (note[:900], plan_id),
        )
    request_id = _question(conn, plan_id, lot_id, trigger, note, facts or [])
    conn.commit()
    if bot is not None:
        try:
            _post_question(conn, bot, request_id)
        except BotError:
            pass  # still owed
    return request_id


def _stopped(conn: psycopg.Connection, lot_id: int):
    row = conn.execute(
        "SELECT pl.plan_id, pl.state, pl.state_note, p.status, p.pause_note FROM plan_lot pl "
        "JOIN plan p ON p.id = pl.plan_id WHERE pl.lot_id = %s "
        "AND p.status IN ('approved', 'paused') ORDER BY p.id DESC LIMIT 1",
        (lot_id,),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"No live plan covers lot {lot_id}.")
    plan_id, state, state_note, plan_status, pause_note = row
    if state == "paused":
        return plan_id, "failures", state_note
    if plan_status == "paused" and pause_note:
        return plan_id, "hold_point", pause_note
    raise NotAllowed(f"Lot {lot_id} is not stopped waiting for an answer "
                     f"(lot {state}, plan {plan_id} {plan_status}).")  # fmt: skip


def ask_again(conn: psycopg.Connection, bot: Bot, lot_id: int) -> str:
    """Post the question now for a lot that is stopped with no card anyone can answer.
    belt does this itself once a minute; this is for not waiting."""
    plan_id, trigger, note = _stopped(conn, lot_id)
    found = conn.execute(
        "SELECT id, message_id FROM approval_request WHERE plan_id = %s AND kind = 'pause' "
        "AND trigger = %s AND status = 'pending' AND (trigger = 'hold_point' OR lot_id = %s) "
        "ORDER BY requested_at DESC LIMIT 1",
        (plan_id, trigger, lot_id),
    ).fetchone()
    if found and found[1]:
        raise NotAllowed("That question is already posted and waiting for a person.")
    if found:
        request_id = found[0]
    else:  # stopped before questions were kept when they could not be posted
        request_id = _question(conn, plan_id, lot_id, trigger, note or "", [])
        conn.commit()
    _post_question(conn, bot, request_id)
    return request_id


def deliver_questions(conn: psycopg.Connection, bot: Bot) -> dict:
    """Post pause questions that could not be posted when they were raised. One that no
    longer applies (the plan was cancelled, the lot resumed some other way) is closed
    and never posted."""
    done = {"questions": 0, "dropped": 0, "failed": None}
    rows = conn.execute(
        "SELECT r.id, r.trigger, pl.state, p.status, p.pause_note FROM approval_request r "
        "JOIN plan p ON p.id = r.plan_id JOIN plan_lot pl ON pl.plan_id = r.plan_id "
        "AND pl.lot_id = r.lot_id WHERE r.kind = 'pause' AND r.status = 'pending' "
        "AND r.message_id IS NULL ORDER BY r.requested_at"
    ).fetchall()
    for request_id, trigger, lot_state, plan_status, pause_note in rows:
        live = plan_status in ("approved", "paused")
        stands = live and (lot_state == "paused" if trigger == "failures"
                           else plan_status == "paused" and pause_note is not None)  # fmt: skip
        if not stands:
            conn.execute(
                "UPDATE approval_request SET status = 'cancelled', "
                "note = 'never posted: no longer applied by the time the bot was reachable' "
                "WHERE id = %s",
                (request_id,),
            )
            conn.commit()
            done["dropped"] += 1
            continue
        try:
            _post_question(conn, bot, request_id)
        except BotError as error:
            done["failed"] = str(error)[:200]
            break
        done["questions"] += 1
    return done


def _post_question(conn: psycopg.Connection, bot: Bot, request_id: str) -> None:
    ask = conn.execute(
        "SELECT rendered FROM approval_request WHERE id = %s", (request_id,)
    ).fetchone()[0]
    posted = bot.post_ask(ask)
    conn.execute(
        "UPDATE approval_request SET channel_id = %s, message_id = %s, thread_id = %s "
        "WHERE id = %s",
        (posted["channel_id"], posted["message_id"], posted.get("thread_id"), request_id),
    )
    conn.commit()


def _question(conn, plan_id: int, lot_id: int, trigger: str, note: str,
              facts: list[dict]) -> str:  # fmt: skip
    """Record the question as a pending request. No commit: it rides with the stop."""
    plan_hash, project_id, delivery, slug, decided_at = conn.execute(
        "SELECT p.content_hash, p.project_id, pl.delivery, o.slug, (SELECT max(r.decided_at) "
        "FROM approval_request r WHERE r.plan_id = p.id AND r.kind = 'plan' "
        "AND r.status = 'approved') FROM plan p JOIN plan_lot pl ON pl.plan_id = p.id "
        'JOIN lot l ON l.id = pl.lot_id JOIN "order" o ON o.id = l.order_id '
        "WHERE p.id = %s AND pl.lot_id = %s",
        (plan_id, lot_id),
    ).fetchone()
    request_id = f"s{plan_id}-{uuid.uuid4().hex[:12]}"
    digest = hashlib.sha256(f"{plan_hash}:{lot_id}:{trigger}:{request_id}".encode()).hexdigest()
    approved = f"approved {decided_at:%Y-%m-%d}" if decided_at else "as approved"
    if trigger == "failures":
        title = f"Lot paused: {slug}"
        ignored = (f"This lot stays paused. The other lots in plan {plan_id} carry on. "
                   "Halting ends this lot under this plan; what it has collected is kept.")  # fmt: skip
        why = (f"Plan {plan_id}, {approved}, says: "
               f"{DELIVERY['pause_after'][3].format(delivery['pause_after'])}.")  # fmt: skip
    else:
        title = f"Plan {plan_id} holding: {slug} sealed"
        ignored = (f"Nothing more is sent under plan {plan_id} until someone continues it. "
                   "Stopping here cancels the rest of the plan; what was collected is kept.")  # fmt: skip
        why = f"Plan {plan_id}, {approved}, says to stop for a look once this lot seals."
    sections = [{"provenance": "computed", "title": "What happened", "text": note[:900]}]
    if facts:
        sections.insert(0, {"provenance": "computed", "title": "Run", "facts": facts})
    sections.append({"provenance": "computed", "title": "If ignored", "text": ignored})
    card = conn.execute(
        "SELECT message_id FROM approval_request WHERE plan_id = %s AND kind = 'plan' "
        "AND message_id IS NOT NULL ORDER BY requested_at DESC LIMIT 1",
        (plan_id,),
    ).fetchone()
    ask = {
        "request_id": request_id, "content_hash": digest, "title": title[:100],
        "requester": [], "sections": sections,
        "why": [{"provenance": "ratified", "text": why}], "buttons": BUTTONS[trigger],
        **({"reply_to": card[0]} if card else {}),
    }  # fmt: skip
    conn.execute(
        "INSERT INTO approval_request (id, project_id, kind, trigger, plan_id, lot_id, "
        "content_hash, numbers, rendered, requester) VALUES (%s, %s, 'pause', %s, %s, %s, %s, "
        "%s, %s, '{}')",
        (request_id, project_id, trigger, plan_id, lot_id, digest, json.dumps({"lot": slug}),
         json.dumps(ask)),
    )  # fmt: skip
    return request_id


def halt_lot(conn: psycopg.Connection, bot: Bot | None, plan_id: int, lot_id: int,
             reason: str, who: str) -> dict:  # fmt: skip
    """End one lot under its plan, by hand, without the approval bot. The rest of the plan
    carries on. A run of it that is sending stops before its next request. Sending the lot
    again needs a new plan and a new approval."""
    from belt.approvals import deliver_owed, outstanding

    row = conn.execute(
        "SELECT pl.state, p.status, p.content_hash, o.slug FROM plan_lot pl JOIN plan p "
        'ON p.id = pl.plan_id JOIN lot l ON l.id = pl.lot_id JOIN "order" o ON o.id = l.order_id '
        "WHERE pl.plan_id = %s AND pl.lot_id = %s FOR UPDATE OF pl",
        (plan_id, lot_id),
    ).fetchone()
    if row is None or row[1] not in ("approved", "paused"):
        conn.rollback()
        raise NotAllowed(f"Lot {lot_id} is not under a live plan {plan_id}.")
    state, _, plan_hash, slug = row
    if state == "halted":
        conn.rollback()
        raise NotAllowed(f"Lot {slug} is already halted under plan {plan_id}.")
    conn.execute(
        "UPDATE plan_lot SET state = 'halted', state_note = %s WHERE plan_id = %s AND lot_id = %s",
        (f"halted by {who}: {reason}"[:900], plan_id, lot_id),
    )
    # Any question about this lot is answered by this.
    for (request_id,) in conn.execute(
        "UPDATE approval_request SET status = 'denied', decided_at = now(), decided_via = %s, "
        "note = %s WHERE plan_id = %s AND lot_id = %s AND kind = 'pause' "
        "AND trigger = 'failures' AND status = 'pending' RETURNING id",
        (who[:40], reason[:500], plan_id, lot_id),
    ).fetchall():
        outbox.owe_status(conn, request_id, "halted", "bad", f"Halted by {who}.")
    card = conn.execute(
        "SELECT message_id FROM approval_request WHERE plan_id = %s AND kind = 'plan' "
        "AND message_id IS NOT NULL ORDER BY requested_at DESC LIMIT 1",
        (plan_id,),
    ).fetchone()
    outbox.owe_notice(conn, plan_id, {
        **({"reply_to": card[0]} if card else {}),
        "request_id": f"h{plan_id}-{uuid.uuid4().hex[:12]}", "content_hash": plan_hash,
        "title": f"Lot halted: {slug}"[:100], "status": "halted", "tone": "bad",
        "requester": [{"label": "client", "value": who[:120], "trust": "client"}],
        "sections": [{"provenance": "computed", "title": "Effect",
                      "text": f"No further requests are sent for this lot under plan {plan_id}. "
                              "The plan's other lots carry on."}],
        "why": [{"provenance": "fresh", "text": reason[:1000]}],
    })  # fmt: skip
    conn.commit()
    deliver_owed(conn, bot)
    complete_finished(conn, bot)  # that may have been the plan's last unfinished lot
    return outstanding(conn, plan_id)


def handle_tap(conn: psycopg.Connection, tap: dict, row: tuple, now: datetime) -> tuple[str, dict]:
    """A tap on one of these questions. `row` is (status, trigger, plan_id, lot_id,
    approver_name). Returns what to log and what the card should now show."""
    status, trigger, plan_id, lot_id, approver_name = row
    action, who = tap["action"], tap.get("user_name") or tap["user_id"]
    buttons = BUTTONS[trigger]
    if status != "pending":
        said = {"approved": "carried on", "denied": "ended"}.get(status, status)
        by = f" by {approver_name}" if approver_name else ""
        return "repeat", _outcome(said, "neutral", f"Already {said}{by}.", [])
    if action == "keep_paused":
        return "applied", _outcome("still stopped", "warn", f"Left as it is by {who}.", buttons)
    if action not in ("resume", "halt"):
        return "not_allowed", _outcome("waiting", "pending",
                                       f"'{action}' does nothing here.", buttons)  # fmt: skip
    decided = "approved" if action == "resume" else "denied"
    conn.execute(
        "UPDATE approval_request SET status = %s, decided_at = %s, decided_via = %s, "
        "approver = %s, approver_name = %s WHERE id = %s",
        (decided, now, tap.get("via", "discord"), tap["user_id"], tap.get("user_name"),
         tap["request_id"]),
    )
    if trigger == "failures":
        new = "active" if action == "resume" else "halted"
        conn.execute(
            "UPDATE plan_lot SET state = %s WHERE plan_id = %s AND lot_id = %s "
            "AND state = 'paused'",
            (new, plan_id, lot_id),
        )
        if action == "resume":
            return "applied", _outcome("resumed", "good", "The lot may be run again.", [])
        return "applied", _outcome("halted", "bad", "This lot is ended under this plan.", [])
    if action == "resume":
        conn.execute(
            "UPDATE plan SET status = 'approved', pause_note = NULL WHERE id = %s "
            "AND status = 'paused'",
            (plan_id,),
        )
        return "applied", _outcome("continuing", "good", "Lots may start again.", [])
    conn.execute(
        "UPDATE plan SET status = 'cancelled' WHERE id = %s AND status IN ('approved', 'paused')",
        (plan_id,),
    )
    conn.execute(
        "UPDATE approval_request SET status = 'cancelled', note = 'plan stopped at a hold point' "
        "WHERE plan_id = %s AND id <> %s AND status IN ('pending', 'approved')",
        (plan_id, tap["request_id"]),
    )
    return "applied", _outcome("stopped here", "bad", "The rest of the plan is cancelled.", [])


def run_facts(summary: dict, slug: str) -> list[dict]:
    return [
        _fact(slug, "Lot", "id"),
        _fact(f"{summary['ok'] + summary['cached']:,} of {summary['items']:,}", "Answered"),
        _fact(f"{summary['error']:,}", "Failed"),
        _fact(f"{summary['not_sent']:,}", "Not sent"),
        _fact(_spent(summary["cost_usd"]), "Spent in this run", "money"),
    ]  # fmt: skip
