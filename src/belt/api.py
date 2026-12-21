"""What agents may call. There is deliberately no route here that approves anything:
approval arrives only as a tap forwarded by the approval bot (see app.py).

Refusals are written for the agent: what was refused and what to do instead.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from decimal import Decimal
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from belt import approvals, clients, db, estimate
from belt.bot import Bot, BotError, HttpBot

router = APIRouter()
_bearer = HTTPBearer(auto_error=False)


def get_conn() -> Iterator[psycopg.Connection]:
    with db.connect() as conn:
        yield conn


def get_bot() -> Bot:
    if not os.environ.get("BELT_BOT_URL") or not os.environ.get("BELT_BOT_TOKEN"):
        raise HTTPException(503, "The approval bot is not configured (BELT_BOT_URL, "
                                 "BELT_BOT_TOKEN), so belt cannot ask for approval.")  # fmt: skip
    return HttpBot()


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


class PlanLot(BaseModel):
    lot_id: int
    # Leave out to use belt's worst-case estimate for the lot.
    allocation_usd: Decimal | None = Field(default=None, ge=0)
    depends_on: list[int] = []
    hold_after: bool = False
    mode: Literal["sync", "flex", "batch"] = "sync"


class NewPlan(BaseModel):
    project: str
    lots: list[PlanLot] = Field(min_length=1)
    ceiling_usd: Decimal = Field(ge=0)
    funding_source: str | None = None
    note: str | None = Field(default=None, max_length=1500)
    supersedes: int | None = None
    model: str | None = Field(default=None, max_length=120)  # self-reported by the agent


class Cancel(BaseModel):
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
        'SELECT pl.lot_id, o.slug, pl.allocation_usd, pl.hold_after FROM plan_lot pl '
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
                  "spent_usd": str(approvals.lot_spend(conn, a, plan_id))}
                 for a, b, c, d in lots],
        "requests": [{"request_id": a, "status": b, "requested_at": c, "decided_at": d,
                      "expires_at": e} for a, b, c, d, e in requests],
    }  # fmt: skip


@router.post("/plans/{plan_id}/request-approval", status_code=202)
def request_approval(plan_id: int, conn: Conn, client: Writer,
                     bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    """Post the plan's card. The answer comes later, from a person; poll GET /plans/{id}."""
    _scope(client, _plan_project(conn, plan_id))
    try:
        request_id = approvals.request_approval(conn, bot, plan_id)
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    except BotError as error:
        raise HTTPException(502, f"The card was not posted, so nothing is pending: {error}. "
                                 "The plan is still a draft; try again later.") from error  # fmt: skip
    return {"request_id": request_id, "status": "pending",
            "note": "Sent. A person decides; unanswered means no."}  # fmt: skip


@router.post("/plans/{plan_id}/cancel")
def cancel_plan(plan_id: int, body: Cancel, conn: Conn, client: Writer,
                bot: Annotated[Bot, Depends(get_bot)]) -> dict:  # fmt: skip
    """Stop a plan. Allowed for agents, and always posted where approvals are."""
    _scope(client, _plan_project(conn, plan_id))
    try:
        approvals.cancel_plan(conn, bot, plan_id, body.reason, {"token": client.name})
    except approvals.NotAllowed as refusal:
        raise HTTPException(409, str(refusal)) from refusal
    return {"plan_id": plan_id, "status": "cancelled"}


@router.get("/approvals")
def list_approvals(conn: Conn, client: Reader, status: str | None = None) -> list[dict]:
    rows = conn.execute(
        "SELECT r.id, r.kind, r.status, j.slug, r.plan_id, r.protocol_id, r.requested_at, "
        "r.decided_at, r.expires_at, r.numbers FROM approval_request r "
        "JOIN project j ON j.id = r.project_id WHERE (%s::text IS NULL OR r.status = %s) "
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
