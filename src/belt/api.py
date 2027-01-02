"""What agents may call. There is deliberately no route here that approves anything:
approval arrives only as a tap forwarded by the approval bot (see app.py).

Refusals are written for the agent: what was refused and what to do instead.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as NotYet
from datetime import timedelta
from decimal import Decimal
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from belt import (
    approvals,
    captures,
    checkpoints,
    clients,
    corrections,
    db,
    endpoints,
    estimate,
    grants,
    outbox,
    reading,
    routes,
    runner,
    study,
    submit,
)
from belt.bot import Bot, BotError, from_env

router = APIRouter()
log = logging.getLogger(__name__)
TELL_WAIT_S = 2.0
_bearer = HTTPBearer(auto_error=False)


def get_conn() -> Iterator[psycopg.Connection]:
    with db.connect() as conn:
        yield conn


def get_bot() -> Bot:
    bot = from_env()
    if bot is None:
        raise HTTPException(503, "The approval bot is not configured (BELT_BOT_URL, "
                                 "BELT_BOT_TOKEN), so belt cannot ask for approval.")  # fmt: skip
    return bot


Conn = Annotated[psycopg.Connection, Depends(get_conn)]


def reader(
    conn: Conn, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> clients.Client:
    client = clients.lookup(conn, credentials.credentials) if credentials else None
    if client is None:
        raise HTTPException(401, "Send your belt client token as a bearer token.")
    return client


def writer(client: Annotated[clients.Client, Depends(reader)]) -> clients.Client:
    if not client.can_write:
        raise HTTPException(403, f"The token for {client.name} is read-only. It can look at "
                                 "plans and approvals but cannot create, ask or cancel.")  # fmt: skip
    return client


Reader = Annotated[clients.Client, Depends(reader)]
Writer = Annotated[clients.Client, Depends(writer)]


def _scope(client: clients.Client, project: str) -> None:
    if client.project is not None and client.project != project:
        raise HTTPException(403, f"The token for {client.name} only covers project "
                                 f"{client.project}, not {project}.")  # fmt: skip


def _plan_project(conn: psycopg.Connection, plan_id: int) -> str:
    row = conn.execute(
        "SELECT j.slug FROM plan p JOIN project j ON j.id = p.project_id WHERE p.id = %s",
        (plan_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"There is no plan {plan_id}.")
    return row[0]


class Asked(BaseModel):
    """What a client may send. A field belt does not know is refused, not dropped: a
    misspelt setting, or one sent to an older belt, would otherwise do nothing and say
    nothing."""

    model_config = ConfigDict(extra="forbid")


class PlanLot(Asked):
    lot_id: int
    # Leave out to use belt's worst-case estimate for the lot.
    allocation_usd: Decimal | None = Field(default=None, ge=0)
    depends_on: list[int] = []
    hold_after: bool = False
    mode: Literal["sync", "flex", "batch"] = "sync"
    # Only for a lot on your own hardware, which has no price per request: how many
    # requests may be sent and how many output tokens produced. Left out: all of the lot.
    request_limit: int | None = Field(default=None, gt=0)
    token_limit: int | None = Field(default=None, gt=0)
    # Only for a lot that asks for log probabilities or token ids: where they are kept
    # ("database", the default, or "files") and the most bytes they may take. The limit
    # may be left out for a small lot; belt says when it must be given.
    store_captures: Literal["database", "files"] | None = None
    storage_limit_bytes: int | None = Field(default=None, gt=0)
    # Any of concurrency, pause_after, retries, timeout_s. What is left out gets belt's
    # default; the card shows all four and marks any that were changed.
    delivery: dict = {}


class NewPlan(Asked):
    project: str
    lots: list[PlanLot] = Field(min_length=1)
    ceiling_usd: Decimal = Field(ge=0)
    funding_source: str | None = None
    note: str | None = Field(default=None, max_length=1500)
    supersedes: int | None = None
    model: str | None = Field(default=None, max_length=120)  # self-reported by the agent


class Cancel(Asked):
    reason: str = Field(min_length=1, max_length=1000)


@router.post("/plans", status_code=201)
def create_plan(body: NewPlan, conn: Conn, client: Writer) -> dict:
    """Record a plan as a draft. This asks nobody; call request-approval when it is final."""
    _scope(client, body.project)
    requester = {"token": client.name, **({"model": body.model} if body.model else {})}
    try:
        plan_id = approvals.create_plan(
            conn, body.project, [x.model_dump() for x in body.lots], body.ceiling_usd,
            funding_source=body.funding_source, requester=requester, note=body.note,
            supersedes=body.supersedes,
        )  # fmt: skip
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    return get_plan(plan_id, conn, client)


@router.get("/plans/{plan_id}")
def get_plan(plan_id: int, conn: Conn, client: Reader) -> dict:
    _scope(client, _plan_project(conn, plan_id))
    status, digest, ceiling, supersedes = conn.execute(
        "SELECT status, content_hash, ceiling_usd, supersedes_id FROM plan WHERE id = %s",
        (plan_id,),
    ).fetchone()
    lots = conn.execute(
        "SELECT pl.lot_id, o.slug, pl.allocation_usd, pl.hold_after, pl.delivery, pl.state, "
        "pl.depends_on, l.sealed_at FROM plan_lot pl "
        'JOIN lot l ON l.id = pl.lot_id JOIN "order" o ON o.id = l.order_id '
        "WHERE pl.plan_id = %s ORDER BY o.slug",
        (plan_id,),
    ).fetchall()
    requests = conn.execute(
        "SELECT id, status, requested_at, decided_at, expires_at FROM approval_request "
        "WHERE plan_id = %s ORDER BY requested_at",
        (plan_id,),
    ).fetchall()
    return {
        "plan_id": plan_id, "status": status, "content_hash": digest,
        "hash_prefix": digest[: approvals.HASH_PREFIX], "ceiling_usd": str(ceiling),
        "supersedes": supersedes,
        "lots": [{"lot_id": a, "order": b, "allocation_usd": str(c), "hold_after": d,
                  "delivery": e, "state": f, "depends_on": g, "sealed_at": h,
                  "spent_usd": str(approvals.lot_spend(conn, a, plan_id))}
                 for a, b, c, d, e, f, g, h in lots],
        "requests": [{"request_id": a, "status": b, "requested_at": c, "decided_at": d,
                      "expires_at": e} for a, b, c, d, e in requests],
    }  # fmt: skip


def get_route_check():
    """Checking who serves a model needs the internet; BELT_ROUTE_CHECK=off skips it."""
    return None if os.environ.get("BELT_ROUTE_CHECK", "on") == "off" else routes.check_plan


@router.post("/plans/{plan_id}/request-approval", status_code=202)
def request_approval(plan_id: int, conn: Conn, client: Writer,
                     bot: Annotated[Bot, Depends(get_bot)],
                     route_check: Annotated[object, Depends(get_route_check)],
                     grant_id: int | None = None,
                     expires_in_minutes: Annotated[int | None, Query(ge=1, le=7 * 24 * 60)] = None,
                     ) -> dict:  # fmt: skip
    """Post the plan's card. The answer comes later, from a person; poll GET /plans/{id}.

    With `grant_id`, the plan starts at once if it fits that grant's terms, and is
    announced. If it does not fit, this refuses and says which term; ask without it.

    The card waits 24 hours for an answer unless `expires_in_minutes` says otherwise.
    Before posting, belt checks that each lot's route is served; one that is not is
    refused here, with what is served instead."""
    _scope(client, _plan_project(conn, plan_id))
    if grant_id is not None:
        try:
            request_id = grants.start_under(conn, bot, plan_id, grant_id, client.name)
        except approvals.NotAllowed as refusal:
            raise HTTPException(409, str(refusal)) from refusal
        return {"request_id": request_id, "status": "approved",
                "note": f"Started under grant {grant_id}, as a person allowed in advance."}  # fmt: skip
    try:
        expires_in = (timedelta(minutes=expires_in_minutes) if expires_in_minutes
                      else approvals.DEFAULT_EXPIRY)  # fmt: skip
        request_id = approvals.request_approval(conn, bot, plan_id, expires_in=expires_in,
                                                route_check=route_check)  # fmt: skip
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(502, f"The card was not posted, so nothing is pending: {error}. "
                                 "The plan is still a draft; try again later.") from error  # fmt: skip
    return {"request_id": request_id, "status": "pending",
            "note": "Sent. A person decides; unanswered means no."}  # fmt: skip


@router.post("/plans/{plan_id}/cancel")
def cancel_plan(plan_id: int, body: Cancel, conn: Conn, client: Writer,
                bot: Annotated[Bot | None, Depends(_optional_bot)]) -> dict:  # fmt: skip
    """Stop a plan. Allowed for agents, and always posted where approvals are.

    The stop takes effect before this answers and does not need the approval bot: the
    notice is delivered when the bot can be reached. Requests already sent, and batches
    at the provider, are not recalled; the answer says how much may still come in."""
    _scope(client, _plan_project(conn, plan_id))
    try:
        left = approvals.cancel_plan(conn, None, plan_id, body.reason, {"token": client.name})
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    # Tell the channel in the background, and give it a moment: with the bot up the
    # notice is out before this answers, and with it down the agent is not kept waiting.
    telling = _notify.submit(deliver_owed, bot)
    try:
        telling.result(timeout=TELL_WAIT_S)
    except NotYet:
        pass
    owed = outbox.waiting(conn)
    return {"plan_id": plan_id, "status": "cancelled", "outstanding": left,
            "note": "No new requests are sent. " + (
                "The approval channel has been told." if not owed else
                "The approval channel could not be told yet; belt will post the notice as "
                "soon as the bot can be reached.")}  # fmt: skip


@router.get("/approvals")
def list_approvals(conn: Conn, client: Reader, status: str | None = None) -> list[dict]:
    rows = conn.execute(
        "SELECT r.id, r.kind, r.status, j.slug, r.plan_id, r.protocol_id, r.requested_at, "
        "r.decided_at, r.expires_at, r.numbers FROM approval_request r "
        # A correction is about a provider key, not a project: only a token for every
        # project sees it.
        "LEFT JOIN project j ON j.id = r.project_id WHERE (%s::text IS NULL OR r.status = %s) "
        "AND (%s::text IS NULL OR j.slug = %s) ORDER BY r.requested_at DESC LIMIT 200",
        (status, status, client.project, client.project),
    ).fetchall()
    keys = ("request_id", "kind", "status", "project", "plan_id", "protocol_id", "requested_at",
            "decided_at", "expires_at", "numbers")  # fmt: skip
    return [dict(zip(keys, row, strict=True)) for row in rows]


@router.get("/lots/{lot_id}/may-start")
def may_start(lot_id: int, conn: Conn, client: Reader, next_cost_usd: Decimal = Decimal(0)) -> dict:
    ok, reason = approvals.may_start(conn, lot_id, next_cost_usd)
    return {"lot_id": lot_id, "may_start": ok, "reason": reason}


@router.get("/lots/{lot_id}/estimate")
def estimate_lot(lot_id: int, conn: Conn, client: Reader,
                 mode: Literal["sync", "flex", "batch"] = "sync") -> dict:  # fmt: skip
    """What sending this lot could cost. Reads prices on record; spends nothing."""
    try:
        return estimate.estimate_lot(conn, lot_id, mode=mode)
    except ValueError as missing:
        raise HTTPException(404, str(missing)) from missing


# ---- new work, and sending it ---------------------------------------------------------------


class NewProtocol(Asked):
    project: str
    slug: str
    spec: dict = {}
    role: Literal["elicitation", "instrument"] = "elicitation"


class Registration(Asked):
    label: Literal["scratch", "pilot", "main"]
    note: str | None = Field(default=None, max_length=1500)
    model: str | None = Field(default=None, max_length=120)


class NewLot(Asked):
    project: str
    protocol: str
    order: str
    setup: dict
    items: list[dict] = Field(min_length=1)
    params: dict = {}
    kind: Literal["elicitation", "coding", "probe", "calibration"] = "elicitation"
    seed_base: int | None = None


@router.post("/protocols", status_code=201)
def draft_protocol(body: NewProtocol, conn: Conn, client: Writer) -> dict:
    """Record a protocol as a draft. Nothing can be submitted under it until a person
    registers it."""
    _scope(client, body.project)
    try:
        protocol_id = submit.draft_protocol(conn, body.project, body.slug, body.spec, body.role)
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    return {"protocol_id": protocol_id, "label": "draft"}


@router.post("/protocols/{protocol_id}/request-registration", status_code=202)
def request_registration(protocol_id: int, body: Registration, conn: Conn, client: Writer,
                         bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    row = conn.execute(
        "SELECT j.slug FROM protocol p JOIN project j ON j.id = p.project_id WHERE p.id = %s",
        (protocol_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"There is no protocol {protocol_id}.")
    _scope(client, row[0])
    requester = {"token": client.name, **({"model": body.model} if body.model else {})}
    try:
        request_id = approvals.request_registration(
            conn, bot, protocol_id, body.label, requester=requester, note=body.note
        )
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(502, f"The card was not posted, so nothing is pending: "
                                 f"{error}") from error  # fmt: skip
    return {"request_id": request_id, "status": "pending",
            "note": "Sent. A person decides; unanswered means no."}  # fmt: skip


@router.post("/lots", status_code=201)
def submit_lot(body: NewLot, conn: Conn, client: Writer) -> dict:
    """Freeze a set of requests as a lot. This sends nothing and asks nobody."""
    _scope(client, body.project)
    try:
        return submit.submit_lot(conn, body.project, body.protocol, body.order, body.setup,
                                 body.items, body.params, body.kind, body.seed_base)  # fmt: skip
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal


class NewLotFile(Asked):
    project: str
    protocol: str
    order: str
    setup: dict
    items_file: str = Field(min_length=1, max_length=400)
    params: dict = {}
    kind: Literal["elicitation", "coding", "probe", "calibration"] = "elicitation"
    seed_base: int | None = None


class Export(Asked):
    file: str = Field(min_length=1, max_length=400)
    overwrite: bool = False


@router.post("/lots/from-file", status_code=201)
def submit_lot_file(body: NewLotFile, conn: Conn, client: Writer) -> dict:
    """Freeze a lot whose items are in a JSON Lines file in the study folder. The same as
    submitting them; sends nothing and asks nobody. Only where belt has a study folder."""
    _scope(client, body.project)
    try:
        items, digest = study.read_items(body.items_file)
        made = submit.submit_lot(conn, body.project, body.protocol, body.order, body.setup,
                                 items, body.params, body.kind, body.seed_base)  # fmt: skip
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    return {**made, "items_file": body.items_file, "items_file_sha256": digest}


@router.post("/lots/{lot_id}/export", status_code=201)
def export_lot(lot_id: int, body: Export, conn: Conn, client: Writer) -> dict:
    """Write a lot's items and answers to a file in the study folder."""
    _scope(client, _lot_project(conn, lot_id))
    try:
        return study.export(conn, lot_id, body.file, body.overwrite)
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    except OSError as error:
        raise HTTPException(500, "The file could not be written in the study folder: "
                                 f"{error.strerror or type(error).__name__}.") from error  # fmt: skip


def _lot_project(conn: psycopg.Connection, lot_id: int) -> str:
    row = conn.execute(
        'SELECT j.slug FROM lot l JOIN "order" o ON o.id = l.order_id JOIN protocol p '
        "ON p.id = o.protocol_id JOIN project j ON j.id = p.project_id WHERE l.id = %s",
        (lot_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"There is no lot {lot_id}.")
    return row[0]


_runs = ThreadPoolExecutor(8, thread_name_prefix="belt-run")
_notify = ThreadPoolExecutor(2, thread_name_prefix="belt-tell")


def deliver_owed(bot: Bot | None) -> None:
    """Send what is owed to the approval channel. Runs in the background."""
    try:
        with db.connect() as conn:
            approvals.deliver_owed(conn, bot)
    except Exception:
        log.exception("delivering to the approval channel failed")


def get_run_settings() -> runner.Settings:
    return runner.Settings()


def bot_or_none() -> Bot | None:
    try:
        return get_bot()
    except HTTPException:
        return None  # a run or a stop does not need the bot; asking does


def _optional_bot(request: Request) -> Bot | None:
    """The bot if one is set up, honouring a stand-in put in place for tests."""
    provider = request.app.dependency_overrides.get(get_bot, get_bot)
    try:
        return provider()
    except HTTPException:
        return None


@router.post("/lots/{lot_id}/run", status_code=202)
def run_lot(lot_id: int, conn: Conn, client: Writer,
            settings: Annotated[runner.Settings, Depends(get_run_settings)],
            bot: Annotated[Bot | None, Depends(_optional_bot)]) -> dict:  # fmt: skip
    """Start sending what is left of a lot. Refused unless an approved plan covers it.
    The run carries on in the background; poll GET /runs/{id}."""
    _scope(client, _lot_project(conn, lot_id))
    settings.account = settings.account or client.name
    started: Future = Future()
    _runs.submit(runner.run_lot, lot_id, bot, settings, started)
    try:
        run_id = started.result(timeout=20)
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    except NotYet:
        raise HTTPException(503, "belt is busy with other runs; try again shortly.") from None
    return {"run_id": run_id, "state": "running"}


@router.get("/responses/{response_id}/captures")
def get_captures(response_id: int, conn: Conn, client: Reader) -> dict:
    """One response's log probabilities and token ids, as the provider sent them, from
    wherever they are kept. They are large, so they are read one response at a time."""
    row = conn.execute("SELECT u.lot_id FROM response r JOIN run u ON u.id = r.run_id "
                       "WHERE r.id = %s", (response_id,)).fetchone()  # fmt: skip
    if row is None:
        raise HTTPException(404, f"There is no response {response_id}.")
    _scope(client, _lot_project(conn, row[0]))
    try:
        found = captures.read(conn, response_id)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(503, f"The captures could not be read: {error}") from error
    if found is None:
        raise HTTPException(404, f"Response {response_id} has no log probabilities or token ids.")
    return found


@router.get("/runs/{run_id}")
def get_run(run_id: int, conn: Conn, client: Reader) -> dict:
    row = conn.execute(
        "SELECT lot_id, plan_id, state, status, started_at, ended_at, note, reserved_usd "
        "FROM run WHERE id = %s",
        (run_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"There is no run {run_id}.")
    _scope(client, _lot_project(conn, row[0]))
    counts = dict(conn.execute(
        "SELECT outcome, count(*) FROM run_item WHERE run_id = %s GROUP BY outcome", (run_id,)
    ).fetchall())  # fmt: skip
    items = conn.execute("SELECT n_items FROM lot WHERE id = %s", (row[0],)).fetchone()[0]
    spent = conn.execute(
        "SELECT COALESCE(sum(cost_now(response)), 0) FROM response WHERE run_id = %s", (run_id,)
    ).fetchone()[0]
    keys = ("lot_id", "plan_id", "state", "status", "started_at", "ended_at", "note")
    return {"run_id": run_id, **dict(zip(keys, row, strict=False)), "items": items,
            "ok": counts.get("ok", 0), "error": counts.get("error", 0),
            "cached": counts.get("cached", 0), "spent_usd": f"{Decimal(str(spent)):.6f}",
            "set_aside_usd": str(row[7])}  # fmt: skip


@router.post("/lots/{lot_id}/ask-again", status_code=202)
def ask_again(lot_id: int, conn: Conn, client: Writer,
              bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    """For a lot that belt stopped when the question could not be posted (the bot was
    down). This posts the question; it answers nothing."""
    _scope(client, _lot_project(conn, lot_id))
    try:
        request_id = checkpoints.ask_again(conn, bot, lot_id)
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(502, f"The question was not posted: {error}") from error
    return {"request_id": request_id, "status": "pending",
            "note": "Posted. A person decides."}  # fmt: skip


# ---- looking -------------------------------------------------------------------------------


def _read(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except approvals.NotAllowed as missing:
        raise HTTPException(404, str(missing)) from missing


@router.get("/projects/{project}/orders")
def list_orders(project: str, conn: Conn, client: Reader, kind: str | None = None,
                contains: str | None = None, limit: int = 100, offset: int = 0) -> dict:  # fmt: skip
    """A project's orders with their setups and lot ids. Start here to find a lot."""
    _scope(client, project)
    return _read(reading.orders, conn, project, kind, contains, limit, offset)


@router.get("/endpoints")
def list_endpoints(conn: Conn, client: Reader) -> list[dict]:
    """The servers of the researcher's own that may be sent to now. Never the address or
    where the key is kept: an agent names a server by provider and model, not by address."""
    return [{"name": e["name"], "api_provider": e["api_provider"], "model": e["model"],
             "lapses_at": e["expires_at"].isoformat() if e["expires_at"] else None}
            for e in endpoints.live(conn)]  # fmt: skip


@router.get("/projects/{project}/spend")
def project_spend(project: str, conn: Conn, client: Reader) -> dict:
    _scope(client, project)
    return _read(reading.spend, conn, project)


@router.get("/lots/{lot_id}")
def get_lot(lot_id: int, conn: Conn, client: Reader) -> dict:
    """What a lot is: its order, setup, size, seal and runs."""
    _scope(client, _lot_project(conn, lot_id))
    return _read(reading.lot, conn, lot_id)


@router.get("/lots/{lot_id}/stats")
def lot_stats(lot_id: int, conn: Conn, client: Reader) -> dict:
    """Counts only. Look here before asking for answers."""
    _scope(client, _lot_project(conn, lot_id))
    return _read(reading.stats, conn, lot_id)


@router.get("/lots/{lot_id}/items")
def lot_items(lot_id: int, conn: Conn, client: Reader, limit: int = 20, offset: int = 0) -> dict:
    """What a lot asks, word for word, with each answer if there is one; sent or not."""
    _scope(client, _lot_project(conn, lot_id))
    return _read(reading.items, conn, lot_id, limit, offset)


@router.get("/lots/{lot_id}/answers")
def lot_answers(lot_id: int, conn: Conn, client: Reader, limit: int = 20, offset: int = 0,
                sample: bool = False, contains: str | None = None, flag: str | None = None,
                unanswered: bool = False, full: bool = False, reasoning: bool = False) -> dict:  # fmt: skip
    """Items with their answers, 20 at a time unless asked (200 at most). Long text is cut
    unless full=true; reasoning is left out unless reasoning=true."""
    _scope(client, _lot_project(conn, lot_id))
    return _read(reading.answers, conn, lot_id, limit=limit, offset=offset, sample=sample,
                 contains=contains, flag=flag, unanswered=unanswered, full=full,
                 reasoning=reasoning)  # fmt: skip


@router.get("/lots/{lot_id}/repeats")
def lot_repeats(lot_id: int, conn: Conn, client: Reader, examples: int = 5) -> dict:
    """How often the same request, answered more than once, got different answers."""
    _scope(client, _lot_project(conn, lot_id))
    return _read(reading.repeats, conn, lot_id, examples)


# ---- grants --------------------------------------------------------------------------------


class NewGrant(Asked):
    project: str
    protocol: str
    ceiling_usd: Decimal = Field(gt=0)
    lasts_minutes: int = Field(ge=5, le=7 * 24 * 60)
    funding_source: str = Field(min_length=1, max_length=60)
    note: str = Field(min_length=1, max_length=1500)
    # Left out: a tenth of the ceiling.
    per_lot_usd: Decimal | None = Field(default=None, gt=0)
    per_lot_requests: int | None = Field(default=None, ge=1)
    model: str | None = Field(default=None, max_length=120)


class NewCorrection(Asked):
    # Why it is being asked for; shown on the card.
    note: str = Field(min_length=1, max_length=1500)
    model: str | None = Field(default=None, max_length=120)


@router.post("/corrections", status_code=202)
def request_correction(body: NewCorrection, conn: Conn, client: Writer,
                       bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    """Ask a person to correct costs belt had to assume, from the provider's own total
    for belt's key. Changes nothing: only their tap applies a correction."""
    if client.project is not None:
        raise HTTPException(403, "A correction is about the provider key, which every project "
                                 "shares. Only a token for every project may ask for one.")  # fmt: skip
    key = os.environ.get(runner.openrouter.KEY_ENV)
    if not key:
        raise HTTPException(422, f"{runner.openrouter.KEY_ENV} is not set where belt runs.")
    requester = {"token": client.name, **({"model": body.model} if body.model else {})}
    try:
        return corrections.propose(conn, bot, key, body.note, requester=requester)
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(503, f"The approval bot could not be asked: {error}") from error


@router.get("/corrections")
def list_corrections(conn: Conn, client: Reader) -> list[dict]:
    """Corrections in effect: which responses, from what figure to what, and who approved."""
    if client.project is not None:
        raise HTTPException(403, "Corrections are listed for a token for every project.")
    return corrections.listing(conn)


@router.post("/grants", status_code=202)
def request_grant(body: NewGrant, conn: Conn, client: Writer,
                  bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    """Ask a person for a standing approval for small scratch work by this token. Nothing
    is allowed until they tap."""
    _scope(client, body.project)
    requester = {"token": client.name, **({"model": body.model} if body.model else {})}
    try:
        grant_id = grants.request_grant(
            conn,
            bot,
            body.project,
            body.protocol,
            body.ceiling_usd,
            lasts=timedelta(minutes=body.lasts_minutes),
            funding_source=body.funding_source,
            note=body.note,
            client=client.name,
            per_lot_usd=body.per_lot_usd,
            per_lot_requests=body.per_lot_requests,
            requester=requester,
        )
    except approvals.NotAllowed as refusal:
        raise HTTPException(422, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(502, f"The card was not posted, so there is no grant: "
                                 f"{error}") from error  # fmt: skip
    return {"grant_id": grant_id, "status": "pending",
            "note": "Sent. A person decides; unanswered means no."}  # fmt: skip


@router.get("/grants/{grant_id}")
def get_grant(grant_id: int, conn: Conn, client: Reader) -> dict:
    found = _read(grants.show, conn, grant_id)
    _scope(client, found["project"])
    return found
