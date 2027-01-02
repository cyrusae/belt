"""belt's HTTP service.

So far: health endpoints, and the endpoint the approval bot calls when a button is
tapped. Design notes: Notion, Homelab > belt: design notes.
"""

import asyncio
import contextlib
import hmac
import logging
import os
from datetime import datetime
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from belt import api, approvals, captures, checkpoints, db, outbox, panel, runner, telemetry
from belt.bot import from_env

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 1_000_000
MAX_LOT_BYTES = 20_000_000  # a lot carries its prompts
BATCH_CHECK_S = 300
EXPIRY_CHECK_S = 60.0


def expire_once() -> int:
    """Close requests nobody answered in time. Returns how many."""
    with telemetry.quiet(), db.connect() as conn:
        due = conn.execute(
            "SELECT 1 FROM approval_request WHERE status = 'pending' AND expires_at <= now() "
            "LIMIT 1"
        ).fetchone()
    if not due:
        return 0
    with db.connect() as conn:  # traced: closing a request and editing its card is real work
        return approvals.expire_due(conn, api.get_bot())


def complete_once() -> list[int]:
    """Mark finished plans completed: the catch-all for a plan whose last lot finished
    some way the runner did not see, such as a hold being released."""
    with telemetry.quiet(), db.connect() as conn:
        return checkpoints.complete_finished(conn)


def deliver_once() -> dict | None:
    """Send whatever belt still owes the approval channel. Returns what was done, or
    None when nothing was owed."""
    with telemetry.quiet(), db.connect() as conn:
        if not outbox.waiting(conn):
            return None
    with db.connect() as conn:
        return approvals.deliver_owed(conn, api.get_bot())


async def _expiry_loop() -> None:
    while True:
        try:
            closed = await asyncio.to_thread(expire_once)
            if closed:
                log.info("expired %s unanswered approval request(s)", closed)
            finished = await asyncio.to_thread(complete_once)
            if finished:
                log.info("plan(s) completed: %s", finished)
            done = await asyncio.to_thread(deliver_once)
            if done and done.get("failed"):
                log.warning("still owed to the approval channel: %s", done["failed"])
        except Exception:  # keep the loop alive; the next pass tries again
            log.exception("expiry check failed")
        await asyncio.sleep(EXPIRY_CHECK_S)


def pick_up_batches() -> int:
    """Start collecting any batch that is at the provider with nobody waiting on it, for
    instance after belt was restarted. A lot already being collected refuses a second run."""
    with telemetry.quiet(), db.connect() as conn:
        closed = runner.sweep_dead(conn)  # runs belt was stopped in the middle of
        captures.register_orphans(conn)  # and any capture files they left unrecorded
        if closed:
            log.info("closed %s run(s) that were interrupted", closed)
        # Whichever provider a batch is at; a lot whose key is not set is refused quietly.
        lots = runner.waiting_lots(conn)
    for lot_id in lots:
        api._runs.submit(_collect_quietly, lot_id)
    return len(lots)


def _collect_quietly(lot_id: int) -> None:
    try:
        runner.run_lot(lot_id, api.bot_or_none())
    except approvals.NotAllowed:
        pass  # already being collected
    except Exception:
        log.exception("collecting the batch for lot %s failed", lot_id)


async def _batch_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(pick_up_batches)
        except Exception:
            log.exception("looking for waiting batches failed")
        await asyncio.sleep(BATCH_CHECK_S)


BACKUP_CHECK_S = 600


def backup_once() -> dict:
    """Copy capture files that have no checked copy yet to BELT_CAPTURE_BACKUP."""
    with telemetry.quiet(), db.connect() as conn:
        return captures.backup(conn)


def make_room_once() -> dict:
    with telemetry.quiet(), db.connect() as conn:
        return captures.make_room(conn)


async def _backup_loop() -> None:
    while True:
        try:
            done = await asyncio.to_thread(backup_once)
            if done["copied"]:
                log.info("copied %s capture file(s) to the backup", done["copied"])
            for failed in done["failed"]:
                log.warning("capture file %s was not copied: %s", failed["file"], failed["why"])
            room = await asyncio.to_thread(make_room_once)
            if room["removed"]:
                log.info("removed %s copied capture file(s) from the volume, %s bytes",
                         room["removed"], room["freed_bytes"])  # fmt: skip
            if room.get("still_too_full"):
                log.warning("the capture volume is fuller than it should be and nothing "
                            "more may be removed from it yet")  # fmt: skip
        except Exception:
            log.exception("copying capture files failed")
        await asyncio.sleep(BACKUP_CHECK_S)


def snapshot_once() -> list[dict]:
    """Write a snapshot of each project that has something new, into BELT_SNAPSHOT_DIR."""
    from pathlib import Path

    from belt import snapshot

    with telemetry.quiet(), db.connect() as conn:
        return snapshot.take_all(conn, Path(os.environ["BELT_SNAPSHOT_DIR"]))


async def _snapshot_loop() -> None:
    every_s = 60 * float(os.environ.get("BELT_SNAPSHOT_EVERY_MIN", "1440"))
    while True:
        try:
            done = await asyncio.to_thread(snapshot_once)
            for d in done:
                if d["written"]:
                    log.info("snapshot of %s written: %s bytes", d["project"], d["bytes"])
        except Exception:
            log.exception("writing snapshots failed")
        await asyncio.sleep(max(every_s, 60))


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    # Without a bot there is nothing to ask and so nothing to expire.
    task = None
    if from_env() is not None:
        task = asyncio.create_task(_expiry_loop())
    batches = asyncio.create_task(_batch_loop())
    snapshots = asyncio.create_task(_snapshot_loop()) if os.environ.get(
        "BELT_SNAPSHOT_DIR") else None  # fmt: skip
    backups = asyncio.create_task(_backup_loop()) if captures.destination() else None
    yield
    batches.cancel()
    if snapshots:
        snapshots.cancel()
    if backups:
        backups.cancel()
    if task:
        task.cancel()


telemetry.setup_logging()
app = FastAPI(title="belt", version=version("belt"), lifespan=lifespan)
app.include_router(api.router)
app.include_router(panel.router)


class BodyLimit:
    """Refuse a request body over MAX_BODY_BYTES before any route reads it. Plans and taps
    are a few kilobytes. Only a lot, which carries its prompts, may be larger."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        most = MAX_LOT_BYTES if scope["path"] == "/lots" else MAX_BODY_BYTES
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        body, more = b"", True
        too_big = declared.isdigit() and int(declared) > most
        while more and not too_big:
            message = await receive()
            if message["type"] != "http.request":
                return None  # the client went away
            body += message.get("body", b"")
            more = message.get("more_body", False)
            too_big = len(body) > most
        if too_big:
            await send({"type": "http.response.start", "status": 413,
                        "headers": [(b"content-type", b"application/json")]})  # fmt: skip
            await send({"type": "http.response.body",
                        "body": b'{"detail":"Request body too large."}'})  # fmt: skip
            return None
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.inner(scope, replay, send)


app.add_middleware(BodyLimit)


@app.exception_handler(RequestValidationError)
async def _refuse_without_echo(_, error: RequestValidationError) -> JSONResponse:
    """Say which field was wrong and why, without sending the value back: the value is
    whatever the sender chose, and it may be huge or not even encodable."""
    problems = [{"where": ".".join(str(x) for x in e["loc"]), "problem": e["msg"]}
                for e in error.errors()[:20]]  # fmt: skip
    return JSONResponse({"detail": problems}, status_code=422)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness and readiness probe target."""
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "belt", "version": app.version}


class Tap(BaseModel):
    """What the approval bot sends when a button is tapped (rtfc's contract). The patterns
    are rtfc's own; a tap that does not fit them did not come from a card belt posted."""

    caller: str = Field(max_length=40)
    request_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,40}$")
    hash_prefix: str = Field(pattern=rf"^[0-9a-f]{{{approvals.HASH_PREFIX}}}$")
    action: str = Field(pattern=r"^[a-z0-9_]{1,24}$")
    user_id: str = Field(pattern=r"^[0-9]{1,20}$")
    user_name: str | None = Field(default=None, max_length=100, pattern=r"^[^\x00]*$")
    tapped_at: datetime
    channel_id: str | None = Field(default=None, pattern=r"^[0-9]{1,20}$")
    message_id: str | None = Field(default=None, pattern=r"^[0-9]{1,20}$")


_bearer = HTTPBearer(auto_error=False)


def _from_bot(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Only the approval bot may deliver taps. No token configured means no taps accepted."""
    expected = os.environ.get("BELT_TAP_TOKEN")
    if not expected:
        raise HTTPException(503, "BELT_TAP_TOKEN is not set, so taps cannot be accepted.")
    given = credentials.credentials if credentials else ""
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(401, "Not the approval bot.")


@app.post("/approvals/taps", dependencies=[Depends(_from_bot)])
def approvals_tap(tap: Tap) -> dict:
    """Apply a tap and answer with what the card should now show."""
    telemetry.annotate(request_id=tap.request_id, action=tap.action)
    if tap.caller != os.environ.get("BELT_CALLER_NAME", "belt"):
        telemetry.TAPS.add(1, {"result": "wrong_caller"})
        raise HTTPException(403, "This tap is addressed to another caller.")
    with db.connect() as conn:
        outcome = approvals.handle_tap(conn, tap.model_dump())
        result = conn.execute(
            "SELECT result FROM approval_tap WHERE request_id = %s ORDER BY id DESC LIMIT 1",
            (tap.request_id,),
        ).fetchone()
    telemetry.annotate(result=result and result[0], status=outcome.get("status"))
    telemetry.TAPS.add(1, {"result": result[0] if result else "unrecorded"})
    return outcome
