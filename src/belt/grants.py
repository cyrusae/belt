"""Grants: a standing approval for small scratch work.

A grant is asked for like anything else and only a tap approves it. Once approved, a
plan that fits its terms starts without a card of its own. Every such plan is announced
under the grant's card, and the card keeps a Revoke button that stops all of them.

The terms, all checked when a plan asks to use the grant:

- the plan is in the grant's project and every lot is under the grant's scratch protocol;
- the plan was made by the client the grant names;
- the grant is approved and its time has not run out;
- no lot's allocation is above the per-lot limit, nor its request count if one was set;
- this plan's ceiling, plus what earlier plans under the grant hold or spent, fits the
  grant's ceiling.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg

from belt import outbox
from belt.approvals import (
    APPROVE,
    DENY,
    HASH_PREFIX,
    NotAllowed,
    _fact,
    _money,
    _money_fact,
    _outcome,
    _post,
    _requester_lines,
    _spent,
    deliver_owed,
)  # fmt: skip
from belt.bot import Bot, BotError

REVOKE = {"action": "revoke", "label": "Revoke grant", "style": "danger"}
SHORTEST, LONGEST = timedelta(minutes=5), timedelta(days=7)
ASK_EXPIRY = timedelta(hours=24)


def request_grant(conn: psycopg.Connection, bot: Bot, project: str, protocol: str, ceiling_usd,
                  *, lasts: timedelta, funding_source: str, note: str, client: str,
                  per_lot_usd=None, per_lot_requests: int | None = None,
                  requester: dict | None = None, now: datetime | None = None) -> int:  # fmt: skip
    """Ask a person for a grant. Nothing is allowed until they tap."""
    now = now or datetime.now(UTC)
    ceiling = Decimal(str(ceiling_usd))
    per_lot = Decimal(str(per_lot_usd)) if per_lot_usd is not None else (ceiling / 10)
    per_lot = per_lot.quantize(Decimal("0.0001"), rounding="ROUND_DOWN")
    if ceiling <= 0 or per_lot <= 0:
        raise NotAllowed("A grant's ceiling, and a tenth of it, must be at least $0.0001.")
    if per_lot > ceiling:
        raise NotAllowed("The per-lot limit cannot be above the grant's ceiling.")
    if not SHORTEST <= lasts <= LONGEST:
        raise NotAllowed("A grant lasts between five minutes and seven days.")
    if per_lot_requests is not None and (type(per_lot_requests) is not int or per_lot_requests < 1):
        raise NotAllowed("per_lot_requests is a whole number of at least 1.")
    if not funding_source or not note or not note.strip():
        raise NotAllowed("A grant names its funding source and says what it is for.")
    row = conn.execute(
        "SELECT p.id, p.label, p.registered_at, j.id FROM protocol p JOIN project j "
        "ON j.id = p.project_id WHERE j.slug = %s AND p.slug = %s",
        (project, protocol),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"Project {project!r} has no protocol called {protocol!r}.")
    protocol_id, label, registered_at, project_id = row
    if label != "scratch" or registered_at is None:
        raise NotAllowed(f"Grants are for registered scratch protocols; {protocol} is {label}. "
                         "Pilot and main work is approved plan by plan.")  # fmt: skip
    minutes = int(lasts.total_seconds() // 60)
    span = (f"{minutes} minutes" if minutes < 120 else
            f"{minutes // 60} hours" if minutes < 48 * 60 else f"{minutes // 1440} days")  # fmt: skip
    terms = {"project": project, "protocol": protocol, "client": client,
             "ceiling_usd": f"{ceiling:.4f}", "per_lot_usd": f"{per_lot:.4f}",
             "per_lot_requests": per_lot_requests, "funding_source": funding_source,
             "lasts_minutes": minutes, "note": note}  # fmt: skip
    digest = hashlib.sha256(json.dumps(terms, sort_keys=True).encode()).hexdigest()
    grant_id = conn.execute(
        "INSERT INTO spend_grant (project_id, protocol_id, client, ceiling_usd, per_lot_usd, "
        "per_lot_requests, funding_source, lasts, content_hash, requester, note) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (project_id, protocol_id, client, ceiling, per_lot, per_lot_requests, funding_source,
         lasts, digest, json.dumps(requester or {}), note),
    ).fetchone()[0]  # fmt: skip
    request_id = f"g{grant_id}-{uuid.uuid4().hex[:12]}"
    facts = [
        _fact(project, "Project", "id"), _fact(protocol, "Protocol", "id", "scratch"),
        _fact(client, "For", "id", "the only token that may use it"),
        _money_fact(ceiling, "Ceiling", "for everything under this grant"),
        _money_fact(per_lot, "Each lot at most",
                    f"and {per_lot_requests:,} requests" if per_lot_requests
                    else "no request limit"),
        _fact(funding_source, "Funding", "id"),
        _fact(span, "Good for", note="counted from when you approve"),
        _fact(digest[:HASH_PREFIX], "Hash", "id"),
    ]  # fmt: skip
    ask = {
        "request_id": request_id, "content_hash": digest,
        "title": f"Grant {grant_id}: up to {_money(ceiling)} of scratch work in {project}"[:100],
        "requester": _requester_lines(requester or {}),
        "sections": [
            {"provenance": "computed", "title": "Grant", "facts": facts},
            {"provenance": "computed", "title": "What this allows",
             "text": "Plans that fit these terms start without asking. Each one is announced "
                     "under this card. Revoke stops all of them and ends the grant."},
            {"provenance": "computed", "title": "If ignored",
             "text": "No grant. Every plan asks on its own, as now."},
        ],
        "why": [{"provenance": "fresh", "text": note[:1500]}],
        "buttons": [{**APPROVE, "label": f"Grant up to {_money(ceiling)}"}, DENY],
        "expires_at": (now + ASK_EXPIRY).isoformat(),
    }  # fmt: skip
    conn.execute(
        "INSERT INTO approval_request (id, project_id, kind, trigger, grant_id, content_hash, "
        "numbers, rendered, requester, expires_at) VALUES (%s, %s, 'grant', 'grant', %s, %s, "
        "%s, %s, %s, %s)",
        (request_id, project_id, grant_id, digest, json.dumps({"ceiling_usd": str(ceiling)}),
         json.dumps(ask), json.dumps(requester or {}), now + ASK_EXPIRY),
    )  # fmt: skip
    conn.commit()
    try:
        _post(conn, bot, request_id, ask, [])
    except BotError:
        conn.execute("UPDATE spend_grant SET status = 'expired' WHERE id = %s", (grant_id,))
        conn.commit()
        raise
    return grant_id


def held(conn: psycopg.Connection, grant_id: int) -> Decimal:
    """What plans under the grant hold: a live plan holds its whole ceiling; a plan that
    has ended holds only what it spent."""
    rows = conn.execute(
        "SELECT p.status, p.ceiling_usd, COALESCE((SELECT sum(cost_now(x)) FROM run u "
        "JOIN response x ON x.run_id = u.id WHERE u.plan_id = p.id), 0) FROM plan p "
        "WHERE p.grant_id = %s",
        (grant_id,),
    ).fetchall()
    return sum((ceiling if status in ("approved", "paused") else Decimal(spent)
                for status, ceiling, spent in rows), Decimal(0))  # fmt: skip


def start_under(conn: psycopg.Connection, bot: Bot, plan_id: int, grant_id: int, client: str,
                now: datetime | None = None) -> str:  # fmt: skip
    """Approve a draft plan under a grant, if it fits, and announce it. The grant's tap is
    the approval; this adds none of its own."""
    now = now or datetime.now(UTC)
    grant = conn.execute(
        "SELECT g.project_id, g.protocol_id, g.client, g.ceiling_usd, g.per_lot_usd, "
        "g.per_lot_requests, g.expires_at, g.status, p.slug FROM spend_grant g "
        "JOIN protocol p ON p.id = g.protocol_id WHERE g.id = %s FOR UPDATE OF g",
        (grant_id,),
    ).fetchone()
    if grant is None:
        conn.rollback()
        raise NotAllowed(f"There is no grant {grant_id}.")
    (project_id, protocol_id, for_client, ceiling, per_lot, per_lot_requests, expires_at,
     status, protocol) = grant  # fmt: skip
    plan = conn.execute(
        "SELECT project_id, status, ceiling_usd, content_hash FROM plan WHERE id = %s FOR UPDATE",
        (plan_id,),
    ).fetchone()

    def refuse(why: str):
        conn.rollback()
        raise NotAllowed(f"Plan {plan_id} cannot start under grant {grant_id}: {why} "
                         "It can still ask for approval on its own.")  # fmt: skip

    if plan is None:
        conn.rollback()
        raise NotAllowed(f"There is no plan {plan_id}.")
    plan_project, plan_status, plan_ceiling, plan_hash = plan
    if plan_status != "draft":
        refuse(f"the plan is {plan_status}, not a draft.")
    if status != "approved":
        refuse(f"the grant is {status}.")
    if expires_at is None or expires_at <= now:
        refuse(f"the grant ran out at {expires_at:%Y-%m-%d %H:%M} UTC.")
    if client != for_client:
        refuse(f"the grant is for {for_client}, and this is {client}.")
    if plan_project != project_id:
        refuse("the plan is in another project.")
    lots = conn.execute(
        "SELECT o.slug, o.protocol_id, pl.allocation_usd, l.n_items, "
        "(pl.estimate->>'to_send')::int FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id "
        'JOIN "order" o ON o.id = l.order_id WHERE pl.plan_id = %s ORDER BY o.slug',
        (plan_id,),
    ).fetchall()
    for slug, lot_protocol, allocation, n_items, to_send in lots:
        if lot_protocol != protocol_id:
            refuse(f"lot {slug} is not under protocol {protocol}.")
        if allocation > per_lot:
            refuse(f"lot {slug} is allocated ${allocation}, above the per-lot limit of ${per_lot}.")
        requests = to_send if to_send is not None else n_items
        if per_lot_requests is not None and requests > per_lot_requests:
            refuse(f"lot {slug} would send {requests:,} requests, above the per-lot limit of "
                   f"{per_lot_requests:,}.")  # fmt: skip
    already = held(conn, grant_id)
    if already + plan_ceiling > ceiling:
        refuse(f"its ceiling of ${plan_ceiling} does not fit: ${already} of the grant's "
               f"${ceiling} is already held or spent.")  # fmt: skip

    card = conn.execute(
        "SELECT message_id, approver, approver_name FROM approval_request WHERE grant_id = %s "
        "AND status = 'approved' ORDER BY decided_at DESC LIMIT 1",
        (grant_id,),
    ).fetchone()
    request_id = f"p{plan_id}-{uuid.uuid4().hex[:12]}"
    left = ceiling - already - plan_ceiling
    notice = {
        **({"reply_to": card[0]} if card and card[0] else {}),
        "request_id": request_id, "content_hash": plan_hash,
        "title": f"Plan {plan_id} started under grant {grant_id}"[:100],
        "status": "started under grant", "tone": "good", "requester": [],
        "sections": [{"provenance": "computed", "title": "Plan", "facts": [
            _fact(f"{len(lots)}", "Lots"), _money_fact(plan_ceiling, "Ceiling"),
            _fact(_spent(left), "Left in the grant", "money"),
            _fact(", ".join(x[0] for x in lots)[:80], "Named", "id"),
        ]}],
    }  # fmt: skip
    conn.execute("UPDATE plan SET status = 'approved', grant_id = %s WHERE id = %s",
                 (grant_id, plan_id))  # fmt: skip
    conn.execute(
        "INSERT INTO approval_request (id, project_id, kind, trigger, plan_id, content_hash, "
        "numbers, rendered, status, decided_at, decided_via, approver, approver_name, "
        "amount_approved, note) VALUES (%s, %s, 'plan', 'under_grant', %s, %s, %s, %s, "
        "'approved', %s, 'grant', %s, %s, %s, %s)",
        (request_id, project_id, plan_id, plan_hash, json.dumps({"grant_id": grant_id}),
         json.dumps(notice), now, card[1] if card else None, card[2] if card else None,
         plan_ceiling, f"under grant {grant_id}"),
    )  # fmt: skip
    # Announced after the fact: the grant already allowed it, and a bot that is down must
    # not be able to undo an approval. The announcement is owed until it is delivered.
    outbox.owe_notice(conn, plan_id, notice)
    conn.commit()
    deliver_owed(conn, bot)
    return request_id


def handle_tap(conn: psycopg.Connection, tap: dict, status: str, grant_id: int,
               numbers: dict, now: datetime) -> tuple[str, dict]:  # fmt: skip
    """A tap on a grant's card: approve, deny, or (once approved) revoke."""
    action = tap["action"]
    grant_status, lasts = conn.execute(
        "SELECT status, lasts FROM spend_grant WHERE id = %s FOR UPDATE", (grant_id,)
    ).fetchone()
    expires_at = now + lasts  # the clock starts at the tap

    def decide(request_status: str, new_grant: str) -> None:
        conn.execute(
            "UPDATE approval_request SET status = %s, decided_at = %s, decided_via = %s, "
            "approver = %s, approver_name = %s, amount_approved = %s WHERE id = %s",
            (request_status, now, tap.get("via", "discord"), tap["user_id"], tap.get("user_name"),
             numbers.get("ceiling_usd") if request_status == "approved" else None,
             tap["request_id"]),
        )  # fmt: skip
        conn.execute("UPDATE spend_grant SET status = %s WHERE id = %s", (new_grant, grant_id))

    if action in ("approve", "deny"):
        if status != "pending":
            return "repeat", _outcome(grant_status, "neutral", f"Already {grant_status}.",
                                      [REVOKE] if grant_status == "approved" else [])  # fmt: skip
        if action == "deny":
            decide("denied", "denied")
            return "applied", _outcome("denied", "bad", None, [])
        decide("approved", "approved")
        conn.execute("UPDATE spend_grant SET expires_at = %s WHERE id = %s",
                     (expires_at, grant_id))  # fmt: skip
        return "applied", _outcome(
            "granted", "good",
            f"Up to ${Decimal(numbers['ceiling_usd']):,.2f} until {expires_at:%Y-%m-%d %H:%M} UTC.",
            [REVOKE])  # fmt: skip
    if action == "revoke" and grant_status == "approved":
        conn.execute("UPDATE spend_grant SET status = 'revoked' WHERE id = %s", (grant_id,))
        stopped = conn.execute(
            "UPDATE plan SET status = 'cancelled' WHERE grant_id = %s "
            "AND status IN ('approved', 'paused') RETURNING id",
            (grant_id,),
        ).fetchall()
        conn.execute(
            "UPDATE approval_request SET status = 'cancelled', note = 'grant revoked' "
            "WHERE plan_id = ANY(%s) AND status IN ('pending', 'approved')",
            ([r[0] for r in stopped],),
        )
        return "applied", _outcome("revoked", "bad",
                                   f"{len(stopped)} plan(s) under it were stopped.", [])  # fmt: skip
    return "not_allowed", _outcome(grant_status, "neutral",
                                   f"'{action}' does nothing on a grant that is {grant_status}.",
                                   [REVOKE] if grant_status == "approved" else [])  # fmt: skip


def live(conn: psycopg.Connection) -> list[tuple]:
    """Grants a plan could start under right now: id, project, ceiling and end."""
    return conn.execute(
        "SELECT g.id, j.slug, g.ceiling_usd, g.expires_at FROM spend_grant g JOIN project j "
        "ON j.id = g.project_id WHERE g.status = 'approved' AND g.expires_at > now() "
        "ORDER BY g.id"
    ).fetchall()


def end_all(conn: psycopg.Connection, reason: str) -> list[int]:
    """End every live grant, by hand and without the approval bot. Part of pausing
    everything: a grant left alive would let a new plan start a moment later. The plans
    already under one are paused with the rest, not cancelled. No commit."""
    ended = [r[0] for r in conn.execute(
        "UPDATE spend_grant SET status = 'revoked' WHERE status = 'approved' "
        "AND expires_at > now() RETURNING id")]  # fmt: skip
    for (request_id,) in conn.execute(
        "SELECT id FROM approval_request WHERE grant_id = ANY(%s) AND kind = 'grant' "
        "AND status = 'approved'", (ended,)
    ).fetchall():  # fmt: skip
        outbox.owe_status(conn, request_id, "revoked", "bad",
                          f"Ended when everything was paused: {reason}"[:300], [])  # fmt: skip
    return ended


def show(conn: psycopg.Connection, grant_id: int) -> dict:
    row = conn.execute(
        "SELECT j.slug, p.slug, g.client, g.ceiling_usd, g.per_lot_usd, g.per_lot_requests, "
        "g.funding_source, g.expires_at, g.status, g.note FROM spend_grant g JOIN project j "
        "ON j.id = g.project_id JOIN protocol p ON p.id = g.protocol_id WHERE g.id = %s",
        (grant_id,),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"There is no grant {grant_id}.")
    keys = ("project", "protocol", "client", "ceiling_usd", "per_lot_usd", "per_lot_requests",
            "funding_source", "expires_at", "status", "note")  # fmt: skip
    out = {"grant_id": grant_id, **dict(zip(keys, row, strict=True))}
    used = held(conn, grant_id)
    out.update(ceiling_usd=str(row[3]), per_lot_usd=str(row[4]), held_usd=str(used),
               left_usd=str(row[3] - used),
               usable=row[8] == "approved" and row[7] is not None
               and row[7] > datetime.now(UTC),
               plans=[r[0] for r in conn.execute(
                   "SELECT id FROM plan WHERE grant_id = %s ORDER BY id", (grant_id,))])  # fmt: skip
    return out
