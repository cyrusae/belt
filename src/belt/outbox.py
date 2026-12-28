"""What belt still owes the approval channel, and delivering it.

belt records that something is owed in the same transaction as the change it reports,
then tries to deliver it. If the bot cannot be reached, the record stays and a loop in
the service tries again each minute. So a cancel notice, a card's new footer or a pause
question is never lost to an outage or a restart, and nothing waits on the bot to take
effect.

Three kinds, each with its own rule:

- A card's footer: only the newest for each card is ever sent.
- A notice: always sent, however late, saying when the thing actually happened.
- A pause question (checkpoints.py): sent only if what it asks about still stands.

Plan and grant asks are not here. An ask that cannot be posted is refused at once, to
the agent that made it, and the plan stays a draft.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import psycopg

from belt.bot import Bot, BotError

LATE = timedelta(minutes=2)
log = logging.getLogger(__name__)


def _said_no(error: BotError) -> bool:
    """The bot answered and refused this one message, as opposed to being down, busy or
    not recognising belt at all. Only such a refusal is final for the message."""
    return error.status is not None and 400 <= error.status < 500 and error.status not in (
        401, 403, 408, 429)  # fmt: skip


def owe_status(conn: psycopg.Connection, request_id: str, status: str, tone: str,
               detail: str | None = None, buttons: list | None = None) -> None:  # fmt: skip
    """The card for this request should now show this. No commit: it rides with the change."""
    conn.execute(
        "UPDATE approval_request SET card_owed = %s WHERE id = %s AND message_id IS NOT NULL",
        (json.dumps({"status": status[:60], "tone": tone, "detail": detail and detail[:300],
                     "buttons": buttons or []}), request_id),
    )  # fmt: skip


def owe_notice(conn: psycopg.Connection, plan_id: int, body: dict) -> None:
    """A notice to post. No commit: it rides with the change."""
    conn.execute(
        "INSERT INTO owed_notice (project_id, plan_id, body) "
        "SELECT project_id, id, %s FROM plan WHERE id = %s",
        (json.dumps(body), plan_id),
    )


def waiting(conn: psycopg.Connection) -> int:
    """How many things are owed and not delivered."""
    return conn.execute(
        "SELECT (SELECT count(*) FROM approval_request WHERE card_owed IS NOT NULL) "
        "+ (SELECT count(*) FROM owed_notice WHERE delivered_at IS NULL AND refused_at IS NULL) "
        "+ (SELECT count(*) FROM approval_request WHERE kind = 'pause' AND status = 'pending' "
        "   AND message_id IS NULL)"
    ).fetchone()[0]


def deliver(conn: psycopg.Connection, bot: Bot, now: datetime | None = None) -> dict:
    """Send footers and notices that are owed. Stops at the first failure: if the bot is
    down, the rest would only wait out the same timeout. Returns counts."""
    now = now or datetime.now(UTC)
    done = {"statuses": 0, "notices": 0, "refused": 0, "failed": None}
    cards = conn.execute(
        "SELECT id, content_hash, channel_id, message_id, card_owed FROM approval_request "
        "WHERE card_owed IS NOT NULL AND message_id IS NOT NULL ORDER BY requested_at"
    ).fetchall()
    for request_id, digest, channel_id, message_id, owed in cards:
        try:
            bot.put_status(message_id, {"channel_id": channel_id, "request_id": request_id,
                                        "content_hash": digest, **owed})  # fmt: skip
        except BotError as error:
            if not _said_no(error):
                done["failed"] = str(error)[:200]
                return done
            # The bot answered and refused (the card is gone, say). Asking again will not
            # change that, and the database already holds the truth. Let it go.
            log.warning("card for %s could not be updated, and will not be: %s", request_id, error)
            done["refused"] += 1
        # Clear it only if nothing newer was recorded while this one was being sent.
        conn.execute(
            "UPDATE approval_request SET card_owed = NULL WHERE id = %s AND card_owed = %s",
            (request_id, json.dumps(owed)),
        )
        conn.commit()
        done["statuses"] += 1
    notices = conn.execute(
        "SELECT id, body, happened_at FROM owed_notice WHERE delivered_at IS NULL "
        "AND refused_at IS NULL ORDER BY id"
    ).fetchall()
    for notice_id, body, happened_at in notices:
        if now - happened_at > LATE:
            body = {**body, "sections": [*body.get("sections", []), {
                "provenance": "computed", "title": "Delivered late",
                "text": f"This happened at {happened_at:%H:%M} UTC on {happened_at:%Y-%m-%d}. "
                        "The approval bot could not be reached until now."}]}  # fmt: skip
        try:
            bot.post_notice(body)
        except BotError as error:
            refused = _said_no(error)
            conn.execute(
                "UPDATE owed_notice SET attempts = attempts + 1, last_error = %s, "
                "refused_at = CASE WHEN %s THEN now() END WHERE id = %s",
                (str(error)[:300], refused, notice_id),
            )
            conn.commit()
            if refused:  # set aside with its reason; the ones behind it still go
                log.warning("notice %s was refused by the bot and set aside: %s", notice_id, error)
                done["refused"] += 1
                continue
            done["failed"] = str(error)[:200]
            return done
        conn.execute("UPDATE owed_notice SET delivered_at = now(), attempts = attempts + 1 "
                     "WHERE id = %s", (notice_id,))  # fmt: skip
        conn.commit()
        done["notices"] += 1
    return done
