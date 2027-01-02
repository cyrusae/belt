"""belt on one machine: for a researcher with Docker and no cluster, bot or domain.

    docker compose up -d --build
    docker compose exec belt python -m belt.local setup

One process serves everything on http://localhost:8642:

    /approve   the page where the owner approves, with their passphrase (approve.py)
    /panel     what is running, and how to stop it (panel.py)
    /mcp       belt's tools for an agent, over HTTP, with the agent's own token
    the rest   the same API as anywhere else

The service a cluster runs is belt.app, which has none of the first and third. Nothing
here is reachable from another machine: the compose file publishes the port on this
computer alone.

`setup` and `passphrase` insist on a terminal with a person at it. An agent's shell has
none, so it cannot choose the passphrase before its owner does.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import json
import logging
import os
import re
import sys
from importlib.resources import files
from pathlib import Path

import httpx2 as httpx
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Mount, Route

from belt import approve, clients, db, mcp_server, prices, study, submit
from belt.app import BodyLimit
from belt.app import app as belt_app

URL = "http://localhost"
AT_ONCE = 16


def port() -> str:
    return os.environ.get("BELT_PORT", "8642")


# ---- the service ---------------------------------------------------------------------------


class Tools:
    """belt's tools over HTTP. The caller's token is checked here, then travels with the
    call into belt's own routes, which check it again and decide what it may do."""

    def __init__(self):
        self.app = None
        self.room = None

    @contextlib.asynccontextmanager
    async def running(self):
        self.room = asyncio.Semaphore(AT_ONCE)
        self.app = mcp_server.server.streamable_http_app(
            streamable_http_path="/mcp", stateless_http=True, json_response=True,
            transport_security=TransportSecuritySettings(
                allowed_hosts=["localhost:*", "127.0.0.1:*"],
                allowed_origins=["http://localhost:*", "http://127.0.0.1:*"]),
        )  # fmt: skip
        async with mcp_server.server.session_manager.run():
            yield
        self.app = None

    async def __call__(self, scope, receive, send):
        given = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        token = given[7:].strip() if given[:7].lower() == "bearer " else ""
        with db.connect() as conn:
            known = clients.lookup(conn, token) if token else None
        if known is None:
            refusal = JSONResponse({"detail": "Send your belt client token as a bearer token."}, 401)
            return await refusal(scope, receive, send)
        mark = mcp_server.serving.set((token, Few(belt_app, self.room)))
        try:
            return await self.app(scope, receive, send)
        finally:
            mcp_server.serving.reset(mark)


class Few(httpx.ASGITransport):
    """Straight into belt, a few calls at a time. Each call holds a database connection,
    and a client that sent hundreds at once would use up what the database allows."""

    def __init__(self, inner, room: asyncio.Semaphore):
        super().__init__(app=inner)
        self.room = room

    async def handle_async_request(self, request):
        async with self.room:
            return await super().handle_async_request(request)


class OnlyHere:
    """Answer only requests made to this machine by its own name. A web page elsewhere can
    point a name of its own at this machine and have a browser here send requests; those
    carry that name, and stop here. Nothing sits in front of belt on one machine, so a
    header that claims to pass on another host's name is dropped."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            host = dict(scope["headers"]).get(b"host", b"").decode("latin-1").lower()
            if re.sub(r":\d+$", "", host) not in ("localhost", "127.0.0.1", "[::1]"):
                refusal = JSONResponse({"detail": "belt answers at http://localhost."}, 403)
                return await refusal(scope, receive, send)
            scope = {**scope, "headers": [h for h in scope["headers"] if h[0] != b"x-forwarded-host"]}
        return await self.inner(scope, receive, send)


tools = Tools()


@contextlib.asynccontextmanager
async def lifespan(_):
    async with belt_app.router.lifespan_context(belt_app), tools.running():
        yield


async def _home(_):
    return RedirectResponse("/approve")


def _approvals():
    from fastapi import FastAPI

    page = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    page.include_router(approve.router)
    page.add_middleware(BodyLimit)
    return page


_page = _approvals()
app = Starlette(
    routes=[
        Route("/", _home),
        Route("/approve", _page, methods=["GET", "POST"]),
        Route("/mcp", tools, methods=["GET", "POST", "DELETE"]),
        Mount("/", belt_app),
    ],
    lifespan=lifespan,
    middleware=[Middleware(OnlyHere)],
)


# ---- setting up ----------------------------------------------------------------------------


class NotDone(RuntimeError):
    """Setup stopped. The message is for the person at the terminal."""


def _person() -> None:
    if not sys.stdin.isatty():
        raise NotDone("This has to be typed by a person at a terminal, because it decides who "
                      "can approve spending. If an agent asked you to, run it yourself.")  # fmt: skip


def _ask(question: str, default: str | None = None) -> str:
    said = input(f"{question}{f' [{default}]' if default else ''}: ").strip()
    return said or default or ""


def _new_passphrase(conn, name: str) -> None:
    print("\nChoose a passphrase. You type it each time you approve something, so that an "
          "agent on\nthis computer cannot. A few unrelated words are good. Do not save it in "
          "your browser,\nand never give it to an agent.")  # fmt: skip
    while True:
        first = getpass.getpass("Passphrase (nothing shows as you type): ")
        try:
            if first != getpass.getpass("The same again: "):
                raise ValueError("Those two were different.")
            approve.set_owner(conn, name, first)
            return
        except ValueError as error:
            print(error)


def _template(name: str) -> str:
    return (files("belt") / "study_folder" / name).read_text(encoding="utf-8")


def write_folder(folder: Path, project: str, token: str) -> list[str]:
    """Put what an agent needs into the study's folder. A file that is already there is
    never changed. Returns what was written."""
    wanted = {
        ".mcp.json": json.dumps({"mcpServers": {"belt": _server(token)}}, indent=2) + "\n",
        ".claude/settings.json": _template("settings.json"),
        ".gitignore": _template("gitignore"),
        "CLAUDE.md": _template("CLAUDE.md").replace("{project}", project),
        "belt-log.md": _template("belt-log.md").replace("{project}", project),
    }  # fmt: skip
    written = []
    for name, text in wanted.items():
        path = folder / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(name)
    for name in ("lots", "results"):
        (folder / name).mkdir(exist_ok=True)
    return written


def _connection(folder: Path) -> dict | None:
    """The belt entry in the study folder's .mcp.json, or None if there is none to read."""
    try:
        found = json.loads((folder / ".mcp.json").read_text(encoding="utf-8-sig"))
        entry = found["mcpServers"]["belt"]
        return entry if isinstance(entry["headers"]["Authorization"], str) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _known_token(conn, folder: Path) -> str | None:
    """The token in the study folder, if this belt knows it. After the database is deleted
    and made again, it does not."""
    entry = _connection(folder)
    token = entry["headers"]["Authorization"].removeprefix("Bearer ") if entry else ""
    return token if token and clients.lookup(conn, token) else None


def connected(conn, folder: Path) -> bool:
    """Whether an agent started in the study folder would reach this belt."""
    token = _known_token(conn, folder)
    return token is not None and _connection(folder).get("url") == _server(token)["url"]


def connect_folder(folder: Path, token: str) -> None:
    """Point a folder that already has an .mcp.json at this belt. Other servers in the
    file are kept."""
    path = folder / ".mcp.json"
    whole = json.loads(path.read_text(encoding="utf-8-sig"))
    whole.setdefault("mcpServers", {})["belt"] = _server(token)
    path.write_text(json.dumps(whole, indent=2) + "\n", encoding="utf-8")


def _server(token: str) -> dict:
    return {"type": "http", "url": f"{URL}:{port()}/mcp",
            "headers": {"Authorization": f"Bearer {token}"}}  # fmt: skip


def _make_token(conn, project: str) -> str:
    client = f"{project}-agent"
    clients.revoke(conn, client)
    taken = conn.execute("SELECT count(*) FROM client WHERE name = %s OR name LIKE %s",
                         (client, client + "-%")).fetchone()[0]  # fmt: skip
    return clients.add(conn, f"{client}-{taken + 1}" if taken else client, True, project)


def setup() -> None:
    _person()
    folder = study.directory()
    if folder is None or not os.access(folder, os.W_OK):
        raise NotDone("belt cannot write to the study folder. Check BELT_STUDY in .env, "
                      "and that Docker may use that folder.")  # fmt: skip
    with db.connect() as conn:
        db.migrate(conn)
        name = approve.owner(conn)
        if name:
            print(f"The owner is {name}. (To change the passphrase: python -m belt.local passphrase)")
        else:
            _new_passphrase(conn, _ask("Your name, as it should appear on approvals"))
        if connected(conn, folder):
            print("The study folder is already connected to this belt.")
        elif token := _known_token(conn, folder):  # the port was changed
            connect_folder(folder, token)
            print("The study folder now has belt's new address.")
        else:
            project = _ask("\nA short name for this study (lower-case letters, digits, -)")
            submit.create_project(conn, project, _ask("Its title", project))
            token = _make_token(conn, project)
            before = (folder / ".mcp.json").exists()
            written = write_folder(folder, project, token)
            if before:  # someone's own file, or one from a belt that is gone
                connect_folder(folder, token)
                written.append(".mcp.json (belt's entry in it)")
            print("Written to the study folder:", ", ".join(written))
        try:
            print(f"Read {prices.fetch_openrouter(conn):,} model prices from OpenRouter.")
        except prices.PriceListError as error:
            print(f"Prices were not read ({error}). Later: python -m belt.prices fetch-openrouter")
    print()
    check()
    print(f"\nNext:\n  1. Open {URL}:{port()}/approve and keep it open. Approvals appear there.\n"
          "  2. Open a terminal in your study folder, start `claude`, and say yes when it asks "
          "about\n     the belt tools.\n  3. Tell it what you want to find out.")  # fmt: skip


def findings() -> list[tuple[bool, str]]:
    """What is in order and what is not. Says which keys are set, never what they are."""
    out = []
    try:
        with db.connect() as conn:
            out.append((True, "the database answers"))
            name = approve.owner(conn)
            out.append((bool(name), f"approvals: {name} holds the passphrase" if name
                        else "no passphrase is set, so nothing can be approved"))  # fmt: skip
            n, newest = conn.execute("SELECT count(DISTINCT route_model_id), max(recorded_at) "
                                     "FROM price WHERE api_provider = 'openrouter'").fetchone()  # fmt: skip
            out.append((bool(n), f"prices for {n:,} OpenRouter models, read {newest:%Y-%m-%d}" if n
                        else "no prices: python -m belt.prices fetch-openrouter"))  # fmt: skip
            own = conn.execute("SELECT count(*) FROM price WHERE api_provider = 'anthropic'"
                               ).fetchone()[0]  # fmt: skip
    except Exception as error:  # noqa: BLE001 (this is the command that says what is wrong)
        return [*out, (False, f"the database cannot be used: {type(error).__name__}")]
    keys = {"OPENROUTER_API_KEY": "OpenRouter", "ANTHROPIC_API_KEY": "Anthropic"}
    have = [said for key, said in keys.items() if os.environ.get(key)]
    out.append((bool(have), f"provider keys: {', '.join(have)}" if have
                else "no provider key: put one in .env, then `up -d` again"))  # fmt: skip
    if "Anthropic" in have and not own:
        out.append((False, ("Anthropic has no prices here, so belt will not send to it: "
                           "python -m belt.prices set anthropic <model> --prompt … --completion …")))  # fmt: skip
    folder = study.directory()
    usable = bool(folder and folder.is_dir() and os.access(folder, os.W_OK))
    out.append((usable, "the study folder can be read and written" if usable
                else "the study folder cannot be written"))  # fmt: skip
    if usable:
        with db.connect() as conn:
            ready = connected(conn, folder)
        out.append((ready, "the study folder is connected to this belt" if ready
                    else "the study folder is not connected to this belt: "
                         "python -m belt.local setup"))  # fmt: skip
    return out


def check() -> bool:
    found = findings()
    for good, said in found:
        print(f"  {'ok     ' if good else 'PROBLEM'} {said}")
    return all(good for good, _ in found)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m belt.local", description="belt on one machine.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="choose a passphrase and prepare the study folder")
    sub.add_parser("check", help="what is in order and what is not")
    sub.add_parser("passphrase", help="replace the passphrase (also unlocks the page)")
    args = p.parse_args(argv)
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # not a person's business here
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if args.cmd == "setup":
            setup()
        elif args.cmd == "check":
            return 0 if check() else 1
        else:
            _person()
            with db.connect() as conn:
                _new_passphrase(conn, _ask("Your name", approve.owner(conn)))
            print("Changed.")
    except (NotDone, submit.NotAllowed) as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
