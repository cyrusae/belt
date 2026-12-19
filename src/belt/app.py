"""belt's HTTP service.

So far: health endpoints, and the endpoint the approval bot calls when a button is
tapped. Design notes: Notion, Homelab > belt: design notes.
"""

import hmac
import os
from datetime import datetime
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from belt import api, approvals, db

app = FastAPI(title="belt", version=version("belt"))
app.include_router(api.router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness and readiness probe target."""
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "belt", "version": app.version}


class Tap(BaseModel):
    """What the approval bot sends when a button is tapped (rtfc's contract)."""

    caller: str
    request_id: str
    hash_prefix: str
    action: str
    user_id: str
    user_name: str | None = None
    tapped_at: datetime
    channel_id: str | None = None
    message_id: str | None = None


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
    with db.connect() as conn:
        return approvals.handle_tap(conn, tap.model_dump())
