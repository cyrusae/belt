"""The break-glass page: what is running, what it has spent, and buttons that stop it.

For a phone on cell data when Discord, the approval bot or an agent is not to hand. It is
plain HTML made here, with forms and no script, so it has nothing to load and nothing to
break.

It can stop anything and start nothing. There is no approve, resume or grant on it, and
no route here that could do one: starting stays a tap through the approval bot.

It shows counts and money, never a prompt or an answer.

Who may see it: Cloudflare Access signs the person in, and belt checks that sign-in
itself on every request. Access puts a signed token on each request it lets through;
belt verifies the signature against Cloudflare's published keys, and that the token was
issued for this page (its audience tag) by this team and has not expired. So a request
that reaches the pod without going through Access, from the home network for instance,
is refused: the address being reachable is not enough.

A request that did not come through Cloudflare at all can only have come from the home
network or the tailnet, because the page's address is private and the tunnel refuses
whatever Access has not signed. With BELT_PANEL_TRUST_DIRECT=on such a request is let in
with no sign-in: being on the network is the login. belt tells the two apart by the
headers Cloudflare's edge adds to everything it carries, which a caller on the internet
cannot remove; so if the tunnel were ever set up without Access, those requests would
still be refused here.

Settings: BELT_PANEL=on switches the page on. BELT_PANEL_ACCESS_TEAM is the Cloudflare
team name and BELT_PANEL_ACCESS_AUD the Access application's audience tag; with a team
set and no tag the page refuses everyone, so a half-finished setup is closed, not open.
BELT_PANEL_ACCESS_EMAILS optionally narrows the Access side to listed addresses. With no team set
(the dev copy, reached by port-forward) there is no sign-in check. BELT_PANEL_HOST makes
the page answer only for that host name.

On top of that, a stop needs a second step, a reason, and a token that binds it to this
page and expires, and a request that says it came from another site is refused.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from html import escape
from urllib.parse import parse_qs

import jwt
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from belt import approvals, checkpoints, db, grants, outbox
from belt.bot import Bot, from_env
from belt.outside import OutsideError, fetch_json

router = APIRouter(include_in_schema=False)
WHO = "the owner, from the panel"
TOKEN_LIFE_S = 15 * 60
_SECRET = secrets.token_bytes(32)  # per process: a restart only means reloading the page
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                               "form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}  # fmt: skip
STYLE = """
body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;max-width:42rem;padding:1rem;color:#111;background:#fff}
h1{font-size:1.3rem;margin:.2rem 0 1rem}h2{font-size:1.05rem;margin:1.6rem 0 .5rem;border-bottom:1px solid #ccc}
.card{border:1px solid #bbb;border-radius:.5rem;padding:.7rem .8rem;margin:.6rem 0}
.k{color:#555}.warn{color:#9a4b00;font-weight:600}.bad{color:#a40000;font-weight:600}.ok{color:#0a5d1e}
table{border-collapse:collapse;width:100%}td{padding:.15rem .5rem .15rem 0;vertical-align:top}
a.btn,button{display:inline-block;font:inherit;padding:.75rem 1rem;border-radius:.5rem;border:1px solid #a40000;
background:#a40000;color:#fff;text-decoration:none;margin:.4rem .4rem 0 0}
a.btn.quiet,button.quiet{background:#fff;color:#111;border-color:#888}
a.btn.big{display:block;text-align:center;font-size:1.1rem;padding:1rem}
textarea{width:100%;font:inherit;min-height:4.5rem;box-sizing:border-box}small{color:#555}
@media (prefers-color-scheme:dark){body{background:#111;color:#eee}.card{border-color:#555}.k,small{color:#aaa}
a.btn.quiet,button.quiet{background:#111;color:#eee}h2{border-color:#444}}
"""


# Added by Cloudflare's edge to every request it carries. Their absence means the request
# did not come through Cloudflare.
CLOUDFLARE_HEADERS = ("cf-ray", "cf-connecting-ip", "cdn-loop", "cf-visitor")
_keys: tuple[float, dict] = (0.0, {})  # when fetched, and Cloudflare's keys by key id
KEYS_FOR_S = 3600


def _access_keys(team: str) -> dict:
    """Cloudflare's signing keys for this team, fetched at most hourly. If they cannot be
    fetched, the last ones are kept; with none at all nobody can be let in."""
    global _keys
    if time.monotonic() - _keys[0] < KEYS_FOR_S and _keys[1]:
        return _keys[1]
    try:
        found = fetch_json("GET", f"https://{team}.cloudflareaccess.com/cdn-cgi/access/certs",
                           deadline_s=5.0).get("keys")  # fmt: skip
        keys = {k["kid"]: jwt.PyJWK(k).key for k in found if isinstance(k, dict) and k.get("kid")}
    except (OutsideError, jwt.PyJWTError, TypeError, KeyError):
        return _keys[1]
    if keys:
        _keys = (time.monotonic(), keys)
    return _keys[1]


def _signed_in(request: Request) -> None:
    """Refuse unless Cloudflare Access let this request through, for this page."""
    team = os.environ.get("BELT_PANEL_ACCESS_TEAM")
    if not team:
        return  # no sign-in configured: the dev copy, reached by port-forward
    audience = os.environ.get("BELT_PANEL_ACCESS_AUD")
    token = (request.headers.get("cf-access-jwt-assertion")
             or request.cookies.get("CF_Authorization"))  # fmt: skip
    through_cloudflare = any(h in request.headers for h in CLOUDFLARE_HEADERS)
    if not token and not through_cloudflare:
        # Straight to Traefik: the home network or the tailnet. Trusted only if told to.
        if os.environ.get("BELT_PANEL_TRUST_DIRECT", "off") == "on":
            return
        raise HTTPException(403, "Open this page through Cloudflare Access.")
    if not token:
        raise HTTPException(403, "This came through Cloudflare without an Access sign-in.")
    if not audience:
        raise HTTPException(503, "The panel's sign-in is not set up (no audience tag).")
    try:
        key = _access_keys(team).get(jwt.get_unverified_header(token).get("kid"))
        if key is None:
            raise HTTPException(503, "belt cannot check Cloudflare's sign-in right now.")
        claims = jwt.decode(token, key, algorithms=["RS256"], audience=audience,
                            issuer=f"https://{team}.cloudflareaccess.com",
                            options={"require": ["exp", "iat", "aud", "iss"]})  # fmt: skip
    except jwt.PyJWTError:
        raise HTTPException(403, "That sign-in is not valid for this page.") from None
    allowed = [e.strip().lower() for e in
               os.environ.get("BELT_PANEL_ACCESS_EMAILS", "").split(",") if e.strip()]  # fmt: skip
    if allowed and str(claims.get("email", "")).lower() not in allowed:
        raise HTTPException(403, "That account may not use this page.")


def _guard(request: Request) -> None:
    if os.environ.get("BELT_PANEL", "off") != "on":
        raise HTTPException(404)
    host = os.environ.get("BELT_PANEL_HOST")
    if host:
        seen = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
        if seen.split(":")[0].lower() != host.lower():
            raise HTTPException(404)
    _signed_in(request)


def _token(action: str, target: str, moment: int | None = None) -> str:
    moment = int(time.time()) if moment is None else moment
    sig = hmac.new(_SECRET, f"{action}|{target}|{moment}".encode(), hashlib.sha256).hexdigest()
    return f"{moment}.{sig}"


def _token_ok(token: str, action: str, target: str) -> bool:
    try:
        moment = int(token.split(".", 1)[0])
    except ValueError:
        return False
    fresh = 0 <= time.time() - moment <= TOKEN_LIFE_S
    return fresh and hmac.compare_digest(token, _token(action, target, moment))


def _page(title: str, body: str, status: int = 200, again_s: int | None = None) -> HTMLResponse:
    """`again_s`: load the page again by itself after so many seconds."""
    html = ("<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'>"
            + (f"<meta http-equiv=refresh content={again_s}>" if again_s else "")
            + f"<title>{escape(title)}</title><style>{STYLE}</style>"
            f"<h1>{escape(title)}</h1>{body}")  # fmt: skip
    return HTMLResponse(html, status_code=status, headers=HEADERS)


def _money(value) -> str:
    return escape(approvals._spent(value))


def _bot() -> Bot | None:
    return from_env()


def _on_page() -> bool:
    return os.environ.get("BELT_APPROVALS") == "page"


def _bot_health() -> tuple[str, str]:
    """One quick look at the approval bot. It must not hold the page up."""
    if _on_page():
        return "ok", "approvals are asked for on this machine's own page"
    url = os.environ.get("BELT_BOT_URL")
    if not url:
        return "warn", "no approval bot is configured"
    try:
        fetch_json("GET", url.rstrip("/") + "/readyz", deadline_s=2.0)
    except OutsideError as error:
        if error.status == 503:
            return "bad", "the approval bot is up but not connected to Discord"
        return "bad", "the approval bot cannot be reached"
    return "ok", "the approval bot is reachable and connected"


@router.get("/panel", response_class=HTMLResponse)
def panel(request: Request) -> HTMLResponse:
    _guard(request)
    out = []
    try:
        with db.connect() as conn:
            out.append(_now(conn))
            out.append(_recent(conn))
            out.append(_protocols(conn))
    except Exception as error:  # noqa: BLE001 (say so plainly; this page is for bad days)
        return _page("belt", f"<p class=bad>belt cannot read its database, so it can show "
                             f"nothing and stop nothing from here: {escape(type(error).__name__)}."
                             "</p><p>Nothing can be sent either while this lasts: every request "
                             "is checked against the database first.</p>", 503)  # fmt: skip
    return _page("belt", "".join(out))


def _now(conn) -> str:
    plans = conn.execute(
        "SELECT p.id, j.slug, p.status, p.ceiling_usd, p.pause_note, "
        "COALESCE((SELECT sum(cost_now(x)) FROM run u JOIN response x ON x.run_id = u.id "
        " WHERE u.plan_id = p.id), 0), "
        "COALESCE((SELECT sum(reserved_usd) FROM run WHERE plan_id = p.id), 0) "
        "FROM plan p JOIN project j ON j.id = p.project_id "
        "WHERE p.status IN ('approved', 'paused') ORDER BY p.id DESC"
    ).fetchall()
    sending, batches = conn.execute(
        "SELECT count(*) FILTER (WHERE state = 'running'), "
        "count(*) FILTER (WHERE state = 'submitted') FROM run"
    ).fetchone()
    day = conn.execute(
        "SELECT COALESCE(sum(cost_now(response)), 0) FROM response WHERE run_id IN "
        "(SELECT id FROM run WHERE plan_id IS NOT NULL) AND ended_at > now() - interval '24 hours'"
    ).fetchone()[0]
    tone, said = _bot_health()
    owed = outbox.waiting(conn)
    html = [f"<p><b>{sending}</b> run(s) sending now, <b>{batches}</b> batch(es) at a provider. "
            f"Spent in the last 24 hours: <b>{_money(day)}</b>.</p>"
            f"<p class={tone}>{escape(said.capitalize())}."
            + (f" <span class=warn>{owed} message(s) for the approvals channel are waiting to "
               "be delivered.</span>" if owed else "") + "</p>"]  # fmt: skip
    approved = [p for p in plans if p[2] == "approved"]
    standing = grants.live(conn)
    if approved or standing:
        what = [f"{len(approved)} approved plan{'s' if len(approved) > 1 else ''}"] if approved else []
        what += [f"{len(standing)} standing grant{'s' if len(standing) > 1 else ''}"] if standing else []
        html.append(f"<a class='btn big' href='/panel/confirm?do=pause-all'>Pause everything "
                    f"({', '.join(what)})</a>")  # fmt: skip
    html.append("<h2>What could send right now</h2>")
    for grant_id, project, ceiling, ends in standing:
        html.append(f"<div class=card><b>Grant {grant_id}</b> <span class=k>in {escape(project)}: "
                    f"small plans may start without asking, up to</span> "
                    f"{escape(approvals._money(ceiling))} <span class=k>until</span> "
                    f"{ends:%m-%d %H:%M} UTC</div>")  # fmt: skip
    if not plans and not standing:
        html.append("<p class=ok>No plan is approved or paused, so nothing can be sent.</p>")
    for plan_id, project, status, ceiling, pause_note, spent, set_aside in plans:
        state = "approved" if status == "approved" else (
            "holding for a look" if pause_note else "paused")  # fmt: skip
        html.append(
            f"<div class=card><b>Plan {plan_id}</b> <span class=k>in {escape(project)}</span> "
            f"<span class={'ok' if status == 'approved' else 'warn'}>{state}</span><br>"
            f"<span class=k>Spent</span> {_money(spent)} <span class=k>of up to</span> "
            f"{escape(approvals._money(ceiling))}"
            + (f"; <span class=warn>{_money(set_aside)} set aside for requests already "
               "sent</span>" if set_aside else "") + "<table>")  # fmt: skip
        lots = conn.execute(
            "SELECT pl.lot_id, o.slug, pl.state, pl.mode, l.n_items, l.sealed_at IS NOT NULL, "
            "(SELECT state FROM run WHERE lot_id = pl.lot_id AND plan_id = pl.plan_id "
            " ORDER BY id DESC LIMIT 1) FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id "
            'JOIN "order" o ON o.id = l.order_id WHERE pl.plan_id = %s ORDER BY o.slug LIMIT 40',
            (plan_id,),
        ).fetchall()
        for lot_id, slug, lot_state, mode, n_items, sealed, last_run in lots:
            doing = {"running": "sending now", "submitted": "batch at the provider"}.get(
                last_run, "sealed" if sealed else "not finished")  # fmt: skip
            mark = "" if lot_state == "active" else f" <span class=warn>{lot_state}</span>"
            halt = ""
            if lot_state != "halted" and not sealed:
                halt = (f" <a class='btn quiet' href='/panel/confirm?do=halt&amp;plan={plan_id}"
                        f"&amp;lot={lot_id}'>Halt</a>")  # fmt: skip
            html.append(f"<tr><td>{escape(slug)}{mark}<br><small>{n_items:,} items, {mode}, "
                        f"{doing}</small></td><td>{halt}</td></tr>")  # fmt: skip
        html.append(f"</table><a class=btn href='/panel/confirm?do=cancel&amp;plan={plan_id}'>"
                    f"Cancel plan {plan_id}</a></div>")  # fmt: skip
    where = "on <a href='/approve'>the approvals page</a>" if _on_page() else "a tap in Discord"
    html.append("<p><small>Nothing here can start, resume or approve anything. That stays "
                f"{where}.</small></p>")  # fmt: skip
    return "".join(html)


RUN_WORDS = {
    "finished": "finished", "paused_failures": "paused after repeated failures",
    "stopped_allocation": "stopped at its lot's budget", "stopped_ceiling": "stopped at the plan's ceiling",
    "plan_paused": "stopped: plan paused", "plan_cancelled": "stopped: plan cancelled",
    "lot_halted": "stopped: lot halted", "lot_paused": "stopped: lot paused",
    "submitted": "batch at the provider", "running": "sending", "interrupted": "interrupted",
    "crashed": "failed inside belt", "submit_refused": "batch refused by the provider",
}  # fmt: skip


def _decision(kind, trigger, status, plan_id, who) -> str:
    by = f" by {who}" if who else ""
    plan = f"plan {plan_id}" if plan_id else ""
    if kind == "plan":
        said = "started under a grant" if trigger == "under_grant" else status
        return f"Plan {plan_id} {said}{by}"
    if kind == "pause":
        what = "hold on" if trigger == "hold_point" else "paused lot in"
        answer = {"approved": "carried on", "denied": "ended", "pending": "waiting for you",
                  "cancelled": "closed"}.get(status, status)  # fmt: skip
        return f"Question about a {what} {plan}: {answer}{by}"
    if kind == "grant":
        return f"Grant {status}{by}"
    return f"Protocol registration {status}{by}"


def _recent(conn) -> str:
    runs = conn.execute(
        "SELECT COALESCE(u.ended_at, u.started_at), u.id, o.slug, u.state FROM run u "
        'JOIN lot l ON l.id = u.lot_id JOIN "order" o ON o.id = l.order_id '
        "WHERE u.plan_id IS NOT NULL AND COALESCE(u.ended_at, u.started_at) IS NOT NULL "
        "ORDER BY 1 DESC LIMIT 12"
    ).fetchall()
    asks = conn.execute(
        "SELECT COALESCE(decided_at, requested_at), kind, trigger, status, plan_id, "
        "CASE WHEN decided_via IN ('discord', 'page') THEN approver_name END FROM approval_request "
        "ORDER BY 1 DESC LIMIT 12"
    ).fetchall()
    rows = [(at, f"Run {run_id} of {slug}: {RUN_WORDS.get(state, state or 'unknown')}")
            for at, run_id, slug, state in runs]  # fmt: skip
    rows += [(at, _decision(kind, trigger, status, plan_id, who))
             for at, kind, trigger, status, plan_id, who in asks]  # fmt: skip
    rows.sort(key=lambda r: r[0], reverse=True)
    if not rows:
        return ""
    lines = "".join(f"<tr><td><small>{at:%m-%d %H:%M}</small></td><td>{escape(what)}</td></tr>"
                    for at, what in rows[:18])  # fmt: skip
    return f"<h2>Lately (times in UTC)</h2><table>{lines}</table>"


def _protocols(conn) -> str:
    rows = conn.execute(
        "SELECT j.slug, p.slug, p.label, p.registered_at FROM protocol p JOIN project j "
        "ON j.id = p.project_id WHERE p.label IN ('scratch', 'pilot', 'main') "
        "AND p.registered_at IS NOT NULL ORDER BY j.slug, p.registered_at DESC LIMIT 60"
    ).fetchall()
    if not rows:
        return ""
    lines = "".join(f"<tr><td>{escape(project)}</td><td>{escape(protocol)}</td><td>{label}</td>"
                    f"<td><small>{when:%Y-%m-%d}</small></td></tr>"
                    for project, protocol, label, when in rows)  # fmt: skip
    return f"<h2>Registered protocols</h2><table>{lines}</table>"


ACTIONS = {
    "pause-all": "Pause everything",
    "cancel": "Cancel plan",
    "halt": "Halt lot",
}


def _target(do: str, plan: str | None, lot: str | None) -> str:
    if do not in ACTIONS:
        raise HTTPException(404)
    if do == "pause-all":
        return "all"
    if not (plan or "").isdigit() or (do == "halt" and not (lot or "").isdigit()):
        raise HTTPException(404)
    return f"{plan}/{lot}" if do == "halt" else plan


@router.get("/panel/confirm", response_class=HTMLResponse)
def confirm(request: Request, do: str, plan: str | None = None,
            lot: str | None = None) -> HTMLResponse:  # fmt: skip
    """The second step. Looking at this changes nothing."""
    _guard(request)
    target = _target(do, plan, lot)
    what = {"pause-all": "End every standing grant and pause every approved plan. Each plan "
                         "resumes only by the Resume button on its card"
                         + ("." if _on_page() else " in Discord."),
            "cancel": f"Cancel plan {plan} for good. Sending its lots again needs a new plan "
                      "and a new approval.",
            "halt": f"Halt this one lot under plan {plan}. The plan's other lots carry on. "
                    "Sending it again needs a new plan and a new approval."}[do]  # fmt: skip
    hidden = "".join(
        f"<input type=hidden name={k} value='{escape(v)}'>"
        for k, v in (
            ("do", do),
            ("plan", plan or ""),
            ("lot", lot or ""),
            ("token", _token(do, target)),
        )
    )
    return _page(ACTIONS[do], (
        f"<p>{escape(what)}</p><p>Requests already sent, and batches at a provider, are not "
        "recalled and may still be billed.</p>"
        f"<form method=post action='/panel/do'>{hidden}"
        "<p><label>Why (goes in the record and the notice)<br>"
        "<textarea name=reason required maxlength=500>Stopped from the panel.</textarea>"
        f"</label></p><button type=submit>{escape(ACTIONS[do])} now</button> "
        "<a class='btn quiet' href='/panel'>Back, change nothing</a></form>"))  # fmt: skip


@router.post("/panel/do", response_class=HTMLResponse)
async def do_it(request: Request) -> HTMLResponse:
    _guard(request)
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        raise HTTPException(403, "This came from another site.")
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items()}
    do, plan, lot = form.get("do", ""), form.get("plan") or None, form.get("lot") or None
    target = _target(do, plan, lot)
    if not _token_ok(form.get("token", ""), do, target):
        return _page("Not done", "<p class=warn>That page had gone stale, so nothing was "
                                 "changed.</p><a class='btn quiet' href='/panel'>Back</a>", 400)  # fmt: skip
    reason = (form.get("reason") or "").strip()[:500] or "Stopped from the panel."
    with db.connect() as conn:
        try:
            if do == "pause-all":
                standing = [g[0] for g in grants.live(conn)]
                plans = approvals.pause_everything(conn, _bot(), reason)
                said = (f"Paused plan(s) {', '.join(map(str, plans))}." if plans
                        else "No plan was approved, so there was nothing to pause.")  # fmt: skip
                if standing:
                    said += f" Ended grant(s) {', '.join(map(str, standing))}."
                left = None
            elif do == "cancel":
                left = approvals.cancel_plan(conn, _bot(), int(plan), reason, {"client": WHO})
                said = f"Plan {plan} is cancelled."
            else:
                left = checkpoints.halt_lot(conn, _bot(), int(plan), int(lot), reason, WHO)
                said = f"The lot is halted under plan {plan}."
        except approvals.NotAllowed as refusal:
            return _page("Not done", f"<p class=warn>{escape(str(refusal))}</p>"
                                     "<a class='btn quiet' href='/panel'>Back</a>", 409)  # fmt: skip
        owed = outbox.waiting(conn)
    more = ""
    if left and (left["runs_sending"] or left["batches_at_the_provider"]):
        more = (f"<p class=warn>Not recalled: {left['runs_sending']} run(s) finishing requests "
                f"already sent and {left['batches_at_the_provider']} batch(es) at a provider, "
                f"at most {_money(left['worst_case_still_to_come_usd'])} more.</p>")  # fmt: skip
    told = ("The approvals channel has been told." if not owed else
            "The approvals channel could not be told yet; belt will post it when the bot is back.")  # fmt: skip
    return _page("Done", f"<p class=ok>{escape(said)} Nothing new will be sent.</p>{more}"
                         f"<p>{told}</p><a class='btn quiet' href='/panel'>Back</a>")  # fmt: skip
