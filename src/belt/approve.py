"""Approving on a page of belt's own, for belt on one machine with no approval bot.

The same rule as with the bot: only a person approves, and nothing an agent can call does.
On one machine the agent and the person share a computer, so what tells them apart is
something the person knows. Every decision on this page needs the owner's passphrase,
typed again each time. belt keeps only a salted hash of it.

What this holds against, and what it does not:

* An agent using belt's tools or its HTTP routes cannot approve: no tool or client route
  does, and this page refuses anyone without the passphrase.
* Guessing is slowed until it is hopeless: five wrong tries lock the page for a minute,
  and each one after that doubles the wait, up to an hour.
* It is not asked for once and remembered. There is no session for another program, or an
  agent driving a browser, to pick up afterwards.
* An agent that can run Docker commands or read belt's settings file could go around belt
  altogether: change the database, or use the provider key directly. Nothing inside belt
  can prevent that. The setup therefore denies an agent both, and the limit set on the key
  at the provider is what holds if everything else fails.

This module is served only by belt.local. The service that runs on a cluster (belt.app)
has no such page.
"""

from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import UTC, datetime, timedelta
from html import escape
from urllib.parse import parse_qs

import psycopg
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from belt import approvals, db
from belt.checkpoints import BUTTONS as PAUSE_BUTTONS
from belt.grants import REVOKE
from belt.panel import _page

router = APIRouter(include_in_schema=False)
LEAST_CHARS = 10
TRIES = 5
LONGEST_LOCK = timedelta(hours=1)
SAMPLE_CHARS = 1500  # of each message shown from a lot's first request
SAMPLE_LOTS = 12
SAMPLE_ARMS = 30
CHANGES_SHOWN = 200
ASKS_SHOWN = 50
MAX_FORM_BYTES = 10_000
LOOK_AGAIN_S = 15
GO = "background:#0a5d1e;border-color:#0a5d1e"
_COST = {"n": 2**15, "r": 8, "p": 1, "maxmem": 2**26}


class PageBot:
    """Stands where the approval bot would. A card needs no posting: it is already in the
    database, and the page shows it from there. Notices are kept with the plan."""

    def _id(self) -> str:
        return str(10**17 + secrets.randbelow(9 * 10**17))

    def post_ask(self, ask: dict) -> dict:
        return {"channel_id": "0", "message_id": self._id(), "thread_id": None}

    def preview_ask(self, ask: dict) -> dict:
        return {"body_chars": 0}

    def post_notice(self, notice: dict) -> dict:
        return {"channel_id": "0", "message_id": self._id(), "thread_id": None}

    def put_status(self, message_id: str, update: dict) -> None:
        return None

    def post_thread(self, message_id: str, channel_id: str, sections: list[dict]) -> dict:
        return {"thread_id": None}


# ---- the passphrase ------------------------------------------------------------------------


def _hash(passphrase: str, salt: bytes) -> str:
    return hashlib.scrypt(passphrase.encode(), salt=salt, **_COST).hex()


def set_owner(conn: psycopg.Connection, name: str, passphrase: str) -> None:
    """Name the owner and set the passphrase, replacing any before. Called only from a
    terminal (belt.local); no route reaches it."""
    if not name.strip():
        raise ValueError("The owner needs a name, to put on approvals.")
    if len(passphrase) < LEAST_CHARS:
        raise ValueError(f"A passphrase needs at least {LEAST_CHARS} characters. "
                         "A few unrelated words are easy to remember and hard to guess.")  # fmt: skip
    salt = secrets.token_bytes(16)
    conn.execute(
        "INSERT INTO owner (name, passphrase) VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET "
        "name = EXCLUDED.name, passphrase = EXCLUDED.passphrase, wrong_in_a_row = 0, "
        "locked_until = NULL, set_at = now()",
        (name.strip()[:80], f"{salt.hex()}${_hash(passphrase, salt)}"),
    )
    conn.commit()


def owner(conn: psycopg.Connection) -> str | None:
    row = conn.execute("SELECT name FROM owner").fetchone()
    return row[0] if row else None


class Wrong(ValueError):
    """Not the owner's passphrase, or not now. The message is for the person."""


def check(conn: psycopg.Connection, given: str, now: datetime | None = None) -> str:
    """The owner's name if this is their passphrase. Counts wrong tries, across restarts."""
    now = now or datetime.now(UTC)
    row = conn.execute(
        "SELECT name, passphrase, wrong_in_a_row, locked_until FROM owner FOR UPDATE"
    ).fetchone()
    if row is None:
        conn.rollback()
        raise Wrong("No passphrase is set yet. Set one from a terminal first.")
    name, kept, wrong, locked_until = row
    if locked_until and locked_until > now:
        conn.rollback()
        minutes = int((locked_until - now).total_seconds() // 60) + 1
        raise Wrong(f"Too many wrong tries. Try again in {minutes} minute(s). If they were not "
                    "yours, something on this computer is guessing: stop your agent and look at "
                    "what it did. Setting a new passphrase from a terminal unlocks this at once.")  # fmt: skip
    salt, digest = kept.split("$")
    if given and hmac.compare_digest(_hash(given, bytes.fromhex(salt)), digest):
        conn.execute("UPDATE owner SET wrong_in_a_row = 0, locked_until = NULL")
        conn.commit()
        return name
    wrong += 1
    lock = None
    if wrong >= TRIES:
        lock = now + min(timedelta(minutes=2 ** min(wrong - TRIES, 10)), LONGEST_LOCK)
    conn.execute("UPDATE owner SET wrong_in_a_row = %s, locked_until = %s", (wrong, lock))
    conn.commit()
    raise Wrong("That is not the passphrase. Nothing was changed.")


# ---- the page ------------------------------------------------------------------------------

# Some of what is on a card was chosen by an agent: its note, and names such as a model's or
# a condition's. Two rules keep that from passing for belt's own words. Anything an agent
# wrote as prose is in a box of its own that says so. Every single value is on a tint of
# its own, so that "20 of 20 (approved earlier)" typed into a name is seen to be a name.
STYLE = """<style>
.v,.agent>div{unicode-bidi:isolate}
.v{background:#8883;border-radius:.2rem;padding:0 .3rem;overflow-wrap:anywhere}
.agent{border:2px dashed #9a4b00;border-radius:.4rem;padding:.5rem .7rem;margin:.7rem 0}
.agent>div{white-space:pre-wrap;overflow-wrap:anywhere;max-height:24rem;overflow:auto}
</style>"""


# Sections belt puts together from names an agent chose or errors a server sent.
QUOTES_OTHERS = ("Changes since plan", "What happened")


def _v(value) -> str:
    return f"<span class=v>{escape(str(value))}</span>"


def _agents(title: str, text: str) -> str:
    return (f"<div class=agent><b>{escape(title)}</b> <small class=warn>Everything in this box was "
            f"written by the agent. belt has not checked it.</small><div>{escape(text)}</div></div>")  # fmt: skip


def _fact(f: dict) -> str:
    label = f"<span class=k>{escape(f['label'])}</span> " if f.get("label") else ""
    note = f" <small>({escape(str(f['note']))})</small>" if f.get("note") else ""
    return f"{label}{_v(f.get('value', ''))}{note}"


def _section(s: dict) -> str:
    if s.get("provenance") == "fresh":
        body = _agents(str(s.get("title", "")), str(s.get("text", "")))
        return (f"<details><summary>{escape(str(s.get('title', '')))}</summary>{body}</details>"
                if s.get("place") == "thread" else body)  # fmt: skip
    title = f"<b>{escape(str(s.get('title', '')))}</b>"
    if "facts" in s:
        body = "<br>".join(_fact(f) for f in s["facts"])
    elif "rows" in s:
        body = "<br>".join(f"<b>{_v(r.get('title', ''))}</b> "
                           + "; ".join(_fact(f) for f in r.get("facts", []))
                           for r in s["rows"])  # fmt: skip
    elif str(s.get("title", "")).startswith(QUOTES_OTHERS):
        body = "<br>".join(_v(line) for line in str(s.get("text", "")).split("\n"))
    else:
        body = f"<span style='white-space:pre-wrap'>{escape(str(s.get('text', '')))}</span>"
    if s.get("place") == "thread":
        return f"<details><summary>{title}</summary>{body}</details>"
    return f"<p>{title}<br>{body}</p>"


def _first_requests(conn: psycopg.Connection, plan_id: int) -> str:
    """What the first request of each lot really says, and how many of each condition there
    are. A template that was filled in wrong shows here and in none of the numbers."""
    lots = conn.execute(
        'SELECT l.id, o.slug FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id JOIN "order" o '
        "ON o.id = l.order_id WHERE pl.plan_id = %s ORDER BY o.slug, l.id", (plan_id,)
    ).fetchall()  # fmt: skip
    out = []
    for lot_id, slug in lots[:SAMPLE_LOTS]:
        arms = conn.execute(
            "SELECT condition, count(*) FROM lot_item WHERE lot_id = %s GROUP BY 1 ORDER BY 1",
            (lot_id,),
        ).fetchall()
        key, condition, body = conn.execute(
            "SELECT li.item_key, li.condition, q.body FROM lot_item li JOIN request q "
            "ON q.id = li.request_id WHERE li.lot_id = %s ORDER BY li.id LIMIT 1", (lot_id,)
        ).fetchone()  # fmt: skip
        said = body.get("messages") or [{"role": "prompt", "content": body.get("prompt", "")}]
        text = "".join(
            f"<b>{escape(m['role'])}</b>\n{escape(m['content'][:SAMPLE_CHARS])}"
            f"{' […]' if len(m['content']) > SAMPLE_CHARS else ''}\n\n"
            for m in said
        )
        counts = "".join(f"<tr><td>{n:,}</td><td>{_v(c) if c else 'no condition'}</td></tr>"
                         for c, n in arms[:SAMPLE_ARMS])  # fmt: skip
        if len(arms) > SAMPLE_ARMS:
            counts += f"<tr><td colspan=2 class=warn>and {len(arms) - SAMPLE_ARMS} more</td></tr>"
        which = _v(key) + (f" {_v(condition)}" if condition else "")
        out.append(f"<details><summary>{escape(slug)}: the first request, word for word</summary>"
                   f"<p class=k>Items by condition</p><table style='width:auto'>{counts}</table>"
                   f"<p><span class=k>Shown</span> {which}</p><div class=agent><small class=warn>"
                   f"From here to the end of the box is the request itself.</small><div>{text}"
                   "</div></div></details>")  # fmt: skip
    if len(lots) > SAMPLE_LOTS:
        out.append(f"<p><small>{len(lots) - SAMPLE_LOTS} more lots are not shown here.</small></p>")
    return "".join(out)


def _since_last(conn: psycopg.Connection, protocol_id: int) -> str:
    """What differs from the protocol registered before this one, so that a study which is
    changing shape says so at the moment it changes."""
    project_id, spec, role = conn.execute(
        "SELECT project_id, spec, role FROM protocol WHERE id = %s", (protocol_id,)
    ).fetchone()
    last = conn.execute(
        "SELECT slug, label, spec, registered_at FROM protocol WHERE project_id = %s "
        "AND role = %s AND id <> %s AND registered_at IS NOT NULL "
        "ORDER BY registered_at DESC LIMIT 1", (project_id, role, protocol_id)
    ).fetchone()  # fmt: skip
    kind = "scoring" if role == "instrument" else "asking"
    if last is None:
        return f"<p><b>Changes</b><br>This is the first protocol for {kind} in this project.</p>"
    before, after = _in_lines(last[2]), _in_lines(spec)
    # The first two lines name the two sides; nothing after them does, however it looks.
    changed = [f"{d[0]} {d[1:]}" for d in
               list(difflib.unified_diff(before, after, lineterm="", n=0))[2:] if d[0] in "+-"]  # fmt: skip
    head = (f"<b>Changes since {escape(last[0])}</b>, the last one for {kind} "
            f"({last[1]}, registered {last[3]:%Y-%m-%d})")  # fmt: skip
    if not changed:
        same = "The text is the same." if last[2] == spec else "Only spacing or line breaks differ."
        return f"<p>{head}<br>{same}</p>"
    lines = "\n".join(escape(line) for line in changed[:CHANGES_SHOWN])
    more = (f"<p class=bad>{len(changed) - CHANGES_SHOWN:,} more changed lines are not shown here. "
            "Read the whole protocol above before you decide.</p>"
            if len(changed) > CHANGES_SHOWN else "")  # fmt: skip
    return (f"<details open><summary>{head}: {len(changed):,} lines</summary>{more}<div class=agent>"
            f"<small class=warn>- is what it said, + is what it says now. The agent's words."
            f"</small><div>{lines}</div></div></details>")  # fmt: skip


def _in_lines(spec) -> list[str]:
    """A protocol's text in short lines, one sentence or value to each, so that a change
    inside a long prompt shows as the sentence that changed and nothing is cut off."""
    out = []
    for line in json.dumps(spec or {}, indent=1, sort_keys=True, ensure_ascii=False).split("\n"):
        for part in re.split(r"(?<=[.!?])\s+|\\n", line):
            out += [part[i : i + 300] for i in range(0, len(part), 300)] or [""]
    return out


def _waiting(conn: psycopg.Connection) -> list[tuple]:
    """Cards with something a person can press: unanswered questions, plans that can be
    paused or resumed, grants that can be revoked."""
    return conn.execute(
        "SELECT r.id, r.kind, r.trigger, r.status, r.content_hash, r.rendered, r.expires_at, "
        "p.status, g.status, r.plan_id, r.protocol_id, p.pause_note FROM approval_request r "
        "LEFT JOIN plan p ON p.id = r.plan_id LEFT JOIN spend_grant g ON g.id = r.grant_id "
        "WHERE (r.status = 'pending' AND (r.expires_at IS NULL OR r.expires_at > now())) "
        "OR (r.kind = 'plan' AND r.status = 'approved' AND p.status IN ('approved', 'paused')) "
        "OR (r.kind = 'grant' AND r.status = 'approved' AND g.status = 'approved' "
        "    AND g.expires_at > now()) "
        "ORDER BY r.requested_at DESC"
    ).fetchall()


def _buttons(kind, trigger, status, rendered, plan_status, pause_note) -> list[dict]:
    if status == "pending":
        return PAUSE_BUTTONS[trigger] if kind == "pause" else rendered.get("buttons", [])
    if kind == "grant":
        return [REVOKE]
    if plan_status == "paused":  # a hold is answered on its own card
        return [] if pause_note else [approvals.RESUME]
    return [approvals.PAUSE_ALL]


TRUST = {"verified": "belt checked this", "claimed": "its own claim, not checked",
         "client": "as given"}  # fmt: skip


def _card(conn, row) -> str:
    (request_id, kind, trigger, status, digest, ask, expires_at, plan_status, _, plan_id,
     protocol_id, pause_note) = row  # fmt: skip
    buttons = _buttons(kind, trigger, status, ask, plan_status, pause_note)
    title = f"<b>{escape(str(ask.get('title', '')))}</b>"
    if status != "pending":
        state = plan_status if kind == "plan" else status
        body = (f"<span class={'warn' if state == 'paused' else 'ok'}>{escape(state)}</span>")
    else:
        who = "".join(f"<tr><td class=k>{escape(str(x['label']))}</td><td>{_v(x['value'])}</td>"
                      f"<td>{TRUST.get(x['trust'], escape(str(x['trust'])))}</td></tr>"
                      for x in ask.get("requester", []))  # fmt: skip
        why = "".join(_agents("Why", str(w.get("text", ""))) if w.get("provenance") == "fresh"
                      else f"<p><b>Under</b><br>{escape(str(w.get('text', '')))}</p>"
                      for w in ask.get("why", []))  # fmt: skip
        extra = _first_requests(conn, plan_id) if kind == "plan" else (
            _since_last(conn, protocol_id) if kind == "registration" else "")  # fmt: skip
        until = f"<p><small>Waits until {expires_at:%Y-%m-%d %H:%M} UTC.</small></p>" if expires_at else ""  # fmt: skip
        body = ((f"<p class=k>Asked by</p><table>{who}</table>" if who else "") + why
                + "".join(_section(s) for s in ask.get("sections", [])) + extra + until)  # fmt: skip
    if not buttons:
        return f"<div class=card>{title}<br>{body}</div>"
    look = {"danger": "", "success": f" style='{GO}'"}
    pressed = "".join(f"<button type=submit name=action value='{escape(b['action'])}'"
                      f"{look.get(b.get('style'), ' class=quiet')}>"
                      f"{escape(b['label'])}</button>" for b in buttons)  # fmt: skip
    # The disabled button comes first on purpose: it is what the Enter key presses, so
    # finishing the passphrase with Enter decides nothing.
    return (f"<div class=card>{title}<br>{body}<form method=post action='/approve'>"
            "<button type=submit disabled style='display:none'></button>"
            f"<input type=hidden name=request_id value='{escape(request_id)}'>"
            f"<input type=hidden name=hash_prefix value='{digest[:approvals.HASH_PREFIX]}'>"
            "<label>Your passphrase<br><input type=password name=passphrase required "
            "autocomplete=off style='font:inherit;width:100%;box-sizing:border-box;padding:.5rem'>"
            f"</label>{pressed}</form></div>")  # fmt: skip


def _guard(request: Request) -> None:
    """Only this machine's own browser, at the address belt gives. A page on another site
    that points its own name at this machine sends that name, and is refused."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].lower()
    if host not in ("localhost", "127.0.0.1", "[::1]"):
        raise HTTPException(403, "Open this page at http://localhost.")


@router.get("/approve", response_class=HTMLResponse)
def show(request: Request) -> HTMLResponse:
    _guard(request)
    with db.connect() as conn:
        if owner(conn) is None:
            return _page("belt: approvals", "<p class=warn>No passphrase is set yet, so nothing "
                         "can be approved. In a terminal, in belt's folder:</p><p><code>docker "
                         "compose exec belt python -m belt.local setup</code></p>")  # fmt: skip
        rows = _waiting(conn)
        asks = [r for r in rows if r[3] == "pending"]
        n, asks = len(asks), [_card(conn, r) for r in asks[:ASKS_SHOWN]]
        live = [_card(conn, r) for r in rows if r[3] != "pending"]
    html = STYLE + "<h2>Waiting for you</h2>"
    if n > ASKS_SHOWN:
        html += (f"<p class=warn>{n} requests are waiting, which is unusual. The newest {ASKS_SHOWN} "
                 "are shown. Ask your agent what it is doing.</p>")  # fmt: skip
    html += "".join(asks) or "<p class=ok>Nothing is waiting.</p>"
    if live:  # all of them, however many: this is where they are ended
        html += "<h2>Approved and still live</h2>" + "".join(live)
    if os.environ.get("BELT_PANEL") == "on":
        html += ("<p><a class='btn quiet' href='/panel'>What is running, and how to stop it</a>"
                 "<br><small>Stopping never needs the passphrase.</small></p>")  # fmt: skip
    # Nothing waiting: look again by itself. Something waiting: never, or it would wipe a
    # half-typed passphrase and move the buttons under the person's hand.
    return _page(f"({n}) belt: approvals" if asks else "belt: approvals", html,
                 again_s=None if asks else LOOK_AGAIN_S)  # fmt: skip


@router.post("/approve", response_class=HTMLResponse)
async def decide(request: Request) -> HTMLResponse:
    _guard(request)
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        raise HTTPException(403, "This came from another site.")
    raw = await request.body()
    if len(raw) > MAX_FORM_BYTES:
        raise HTTPException(413, "That is more than this form sends.")
    form = {k: v[0] for k, v in parse_qs(raw.decode("utf-8", "replace")).items()}
    back = "<a class='btn quiet' href='/approve'>Back</a>"
    with db.connect() as conn:
        try:
            name = check(conn, form.get("passphrase", ""))
        except Wrong as no:
            return _page("Not done", f"<p class=warn>{escape(str(no))}</p>{back}", 403)
        outcome = approvals.handle_tap(conn, {
            "request_id": form.get("request_id", "")[:40], "action": form.get("action", "")[:24],
            "hash_prefix": form.get("hash_prefix", ""), "user_id": "owner", "user_name": name,
            "tapped_at": datetime.now(UTC), "via": "page"})  # fmt: skip
    tone = {"good": "ok", "bad": "bad", "warn": "warn"}.get(outcome["tone"], "k")
    return _page("belt: approvals", f"<p class={tone}>{escape(outcome['status'].capitalize())}."
                                    f"</p><p>{escape(outcome.get('detail') or '')}</p>{back}")  # fmt: skip
