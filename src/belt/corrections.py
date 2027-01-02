"""Correcting costs belt had to assume.

When an answer is lost or carries no usage, belt records the most the request could
have cost. That keeps every budget safe and is usually too high. For one provider key
the truth can be worked out afterwards as a total:

    what the assumed requests really cost = what the provider says the key has used
                                            - what belt knows it was charged

This holds only if belt alone uses the key and nothing is in flight on it. belt can
check the second and cannot check the first, so the card says so and a person decides.

A correction lowers what a plan has spent, which frees approved money. So an agent can
ask for one and nothing more: only a person's tap applies it. The corrected figures are
added beside the responses; the original rows are never changed.

If the total is zero, each of those requests cost nothing, and that is a fact about each
one. If it is not zero, nobody knows how it divides, so each request gets a share in
proportion to what was assumed for it, labelled as a share.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg

from belt import bill
from belt.approvals import (
    APPROVE,
    DENY,
    HASH_PREFIX,
    NotAllowed,
    _fact,
    _outcome,
    _post,
    _requester_lines,
    _spent,
)
from belt.bot import Bot
from belt.runner import key_tag

ASK_EXPIRY = timedelta(hours=24)
HAIR = Decimal("0.000001")  # rounding in the provider's report
ASSUMED = "x.cost_source LIKE 'assumed%%'"
# Every try through OpenRouter on this key under a plan, with what it costs now.
ON_KEY = ("FROM response x JOIN run u ON u.id = x.run_id JOIN request q ON q.id = x.request_id "
          "JOIN setup s ON s.id = q.setup_id WHERE u.plan_id IS NOT NULL "
          "AND s.api_provider = 'openrouter' AND u.key_tag = %s")  # fmt: skip
UNCORRECTED = "NOT EXISTS (SELECT 1 FROM cost_correction c WHERE c.response_id = x.id)"


def figures(conn: psycopg.Connection, key: str, billed: Decimal) -> dict:
    """What a correction for this key would be, from the provider's total and belt's own
    records. Raises NotAllowed if one cannot be worked out now."""
    tag = key_tag(key)
    out_now = conn.execute(
        "SELECT (SELECT count(*) FROM in_flight f JOIN run u ON u.id = f.run_id "
        "WHERE u.key_tag = %s), (SELECT count(*) FROM run WHERE key_tag = %s "
        "AND state IN ('running', 'submitted'))", (tag, tag)).fetchone()  # fmt: skip
    if out_now[0] or out_now[1]:
        raise NotAllowed(
            f"{out_now[0]} request(s) and {out_now[1]} run(s) are still out on this key. Their "
            "cost is not in the provider's total yet, so the sum would be wrong. Ask again "
            "when nothing is in flight.")  # fmt: skip
    rows = conn.execute(
        f"SELECT x.id, x.cost_usd::numeric {ON_KEY} AND {ASSUMED} AND {UNCORRECTED} "
        "ORDER BY x.id", (tag,)).fetchall()  # fmt: skip
    if not rows:
        raise NotAllowed("No assumed cost on this key is waiting to be corrected.")
    known = Decimal(conn.execute(
        f"SELECT COALESCE(sum(cost_now(x)), 0) {ON_KEY} AND NOT ({ASSUMED} AND {UNCORRECTED})",
        (tag,)).fetchone()[0])  # fmt: skip
    assumed = sum((Decimal(r[1] or 0) for r in rows), Decimal(0))
    true = billed - known
    if true < -HAIR:
        raise NotAllowed(
            f"The provider says this key has used ${billed:.6f}, which is less than the "
            f"${known:.6f} belt knows it was charged. The two records disagree, so nothing "
            "can be worked out from them. Run `python -m belt.bill` and look into it first.")  # fmt: skip
    true = max(true, Decimal(0))
    untagged = conn.execute(
        "SELECT count(*) FROM run WHERE plan_id IS NOT NULL AND key_tag IS NULL").fetchone()[0]  # fmt: skip
    return {"key_tag": tag, "billed_usd": str(billed), "known_usd": str(known),
            "assumed_usd": str(assumed), "true_usd": str(true),
            "freed_usd": str(assumed - true), "responses": [r[0] for r in rows],
            "untagged_runs": untagged}  # fmt: skip


def propose(conn: psycopg.Connection, bot: Bot, key: str, note: str, *,
            requester: dict | None = None, now: datetime | None = None,
            url: str | None = None, transport=None) -> dict:  # fmt: skip
    """Ask a person to correct the assumed costs on this key. Changes nothing itself."""
    now = now or datetime.now(UTC)
    if not note or not note.strip():
        raise NotAllowed("Say why the correction is being asked for.")
    pending = conn.execute(
        "SELECT id FROM approval_request WHERE kind = 'correction' AND status = 'pending' "
        "AND numbers->>'key_tag' = %s AND expires_at > %s", (key_tag(key), now)).fetchone()  # fmt: skip
    if pending:
        raise NotAllowed(f"A correction for this key is already waiting for an answer "
                         f"({pending[0]}).")  # fmt: skip
    try:
        billed = bill.usage(key, url or bill.KEY_URL, transport)
    except RuntimeError as error:
        raise NotAllowed(str(error)) from error
    numbers = {**figures(conn, key, billed), "read_at": now.isoformat(timespec="seconds")}
    n = len(numbers["responses"])
    assumed, true = Decimal(numbers["assumed_usd"]), Decimal(numbers["true_usd"])
    freed = assumed - true
    digest = hashlib.sha256(json.dumps(numbers, sort_keys=True).encode()).hexdigest()
    request_id = f"k{numbers['key_tag']}-{uuid.uuid4().hex[:12]}"
    if true == 0:
        finding = f"Those {n:,} requests cost nothing: each is corrected to $0."
    elif freed >= 0:
        finding = (f"Those {n:,} requests cost {_spent(true)} between them. Nobody knows how "
                   "that divides, so each gets a share in proportion to what was assumed for "
                   "it, and is marked as a share.")  # fmt: skip
    else:
        finding = (f"Those {n:,} requests cost {_spent(true)} between them, which is MORE than "
                   f"the {_spent(assumed)} assumed. Approving raises what was spent.")  # fmt: skip
    rests = ("belt is the only thing using this key. belt cannot check that; if anything else "
             "has spent on it, the true cost is lower than shown here. Nothing was in flight "
             "on the key when the figure was read.")  # fmt: skip
    if numbers["untagged_runs"]:
        rests += (f" {numbers['untagged_runs']} older run(s) have no key on record; if any were "
                  "sent on this key, the figure is too high by what they cost.")  # fmt: skip
    ask = {
        "request_id": request_id, "content_hash": digest,
        "title": f"Correct {n:,} assumed costs: {_spent(assumed)} to {_spent(true)}"[:100],
        "requester": _requester_lines(requester or {}),
        "sections": [
            {"provenance": "computed", "title": "Correction", "facts": [
                _fact(numbers["key_tag"], "Key", "id", "a fingerprint, not the key"),
                _fact(_spent(billed), "Provider says used", "money", "read just now"),
                _fact(_spent(Decimal(numbers["known_usd"])), "belt knows charged", "money"),
                _fact(_spent(assumed), "Assumed", "money", f"{n:,} tries at their worst case"),
                _fact(_spent(true), "Their true cost", "money", "used minus known"),
                _fact(_spent(abs(freed)), "Frees" if freed >= 0 else "Adds", "money"),
                _fact(digest[:HASH_PREFIX], "Hash", "id")]},
            {"provenance": "computed", "title": "What was found", "text": finding},
            {"provenance": "computed", "title": "What this rests on", "text": rests},
            {"provenance": "computed", "title": "What approving does",
             "text": "Adds a corrected cost beside each of those responses. The original "
                     "figures stay as they were recorded. Budgets, grants and reports then "
                     "count the corrected amounts."},
            {"provenance": "computed", "title": "If ignored",
             "text": "Nothing changes. The worst-case figures stand."},
        ],
        "why": [{"provenance": "fresh", "text": note[:1500]}],
        "buttons": [{**APPROVE, "label": f"Correct to {_spent(true)}"[:80]}, DENY],
        "expires_at": (now + ASK_EXPIRY).isoformat(),
    }  # fmt: skip
    conn.execute(
        "INSERT INTO approval_request (id, kind, trigger, content_hash, numbers, rendered, "
        "requester, expires_at) VALUES (%s, 'correction', 'correction', %s, %s, %s, %s, %s)",
        (request_id, digest, json.dumps(numbers), json.dumps(ask),
         json.dumps(requester or {}), now + ASK_EXPIRY))  # fmt: skip
    conn.commit()
    _post(conn, bot, request_id, ask, [])
    return {"request_id": request_id, **{k: v for k, v in numbers.items() if k != "responses"},
            "responses": n}  # fmt: skip


def handle_tap(conn: psycopg.Connection, tap: dict, status: str, numbers: dict,
               now: datetime) -> tuple[str, dict]:  # fmt: skip
    """A tap on a correction's card. The only place a correction is applied."""
    if status != "pending":
        return "repeat", _outcome(status, "neutral", f"Already {status}.", [])

    def decide(new: str) -> None:
        conn.execute(
            "UPDATE approval_request SET status = %s, decided_at = %s, decided_via = %s, "
            "approver = %s, approver_name = %s WHERE id = %s",
            (new, now, tap.get("via", "discord"), tap["user_id"], tap.get("user_name"),
             tap["request_id"]))  # fmt: skip

    if tap["action"] == "deny":
        decide("denied")
        return "applied", _outcome("denied", "bad", "The worst-case figures stand.", [])
    if tap["action"] != "approve":
        return "not_allowed", _outcome("pending", "pending",
                                       f"'{tap['action']}' does nothing here.", None)  # fmt: skip
    # The sum was right when it was read. If belt has recorded anything on the key since,
    # or corrected any of these, it is no longer the sum that was shown.
    tag, ids = numbers["key_tag"], numbers["responses"]
    rows = conn.execute(
        "SELECT x.id, x.cost_usd::numeric FROM response x WHERE x.id = ANY(%s) AND "
        f"{UNCORRECTED} ORDER BY x.id FOR UPDATE OF x", (ids,)).fetchall()  # fmt: skip
    known = Decimal(conn.execute(
        f"SELECT COALESCE(sum(cost_now(x)), 0) {ON_KEY} AND NOT (x.id = ANY(%s))",
        (tag, ids)).fetchone()[0])  # fmt: skip
    out_now = conn.execute("SELECT count(*) FROM in_flight f JOIN run u ON u.id = f.run_id "
                           "WHERE u.key_tag = %s", (tag,)).fetchone()[0]  # fmt: skip
    if len(rows) != len(ids) or known != Decimal(numbers["known_usd"]) or out_now:
        decide("cancelled")
        return "stale", _outcome(
            "out of date", "warn",
            "belt has sent or recorded more on this key since this was worked out, so the "
            "sum no longer holds. Nothing was changed. Ask for the correction again.", [])  # fmt: skip
    assumed, true = Decimal(numbers["assumed_usd"]), Decimal(numbers["true_usd"])
    is_share = true != 0
    evidence = {k: numbers[k] for k in ("key_tag", "billed_usd", "known_usd", "assumed_usd",
                                        "true_usd", "read_at", "untagged_runs")}  # fmt: skip
    evidence["tries"] = len(ids)
    for response_id, original in rows:
        original = Decimal(original or 0)
        share = (true * original / assumed) if assumed else true / len(rows)
        conn.execute(
            "INSERT INTO cost_correction (response_id, original_usd, corrected_usd, how_known, "
            "is_share, evidence, request_id, approved_by, approved_by_name, approved_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (response_id, original, share,
             "a share of the key's total, in proportion to what was assumed" if is_share
             else "the key's total left nothing for the assumed requests",
             is_share, json.dumps(evidence), tap["request_id"], tap["user_id"],
             tap.get("user_name"), now))  # fmt: skip
    decide("approved")
    freed = assumed - true
    return "applied", _outcome(
        "corrected", "good",
        f"{len(rows):,} costs corrected from {_spent(assumed)} to {_spent(true)}; "
        + (f"{_spent(freed)} is free again." if freed >= 0 else f"{_spent(-freed)} more was spent."),
        [])  # fmt: skip


def listing(conn: psycopg.Connection, limit: int = 200) -> list[dict]:
    """Corrections in effect, newest first, with the figure each replaced."""
    rows = conn.execute(
        "SELECT c.response_id, c.original_usd, c.corrected_usd, c.how_known, c.is_share, "
        "c.request_id, c.approved_by_name, c.approved_at FROM cost_correction c "
        "ORDER BY c.id DESC LIMIT %s", (limit,)).fetchall()  # fmt: skip
    keys = ("response_id", "original_usd", "corrected_usd", "how_known", "is_share",
            "request_id", "approved_by", "approved_at")  # fmt: skip
    return [dict(zip(keys, (str(v) if isinstance(v, Decimal) else v for v in r), strict=True))
            for r in rows]  # fmt: skip
