"""Where the researcher's own model servers are, and a check of what each is serving.

    uv run python -m belt.endpoints add pod-a --provider runpod_vllm --model Qwen/Qwen3-14B \
        --url https://abc123-8000.proxy.runpod.net --key-env VLLM_API_KEY --hourly 1.89
    uv run python -m belt.endpoints list
    uv run python -m belt.endpoints check pod-a
    uv run python -m belt.endpoints retire pod-a

Only a person registers an endpoint, here, at a terminal. No route does it: belt sends
prompts to this address, so an agent must not be able to choose it.

A rented pod's address is new each time it starts and may later belong to someone else,
so an endpoint lapses a day after it is registered unless `--lasts` says otherwise or
`--permanent` is given (a machine at home).
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg

from belt import db, providers
from belt.outside import OutsideError, fetch_json

DEFAULT_LASTS = timedelta(hours=24)
CHECK_S = 20.0
KEYS = ("id", "name", "api_provider", "model", "url", "key_env", "hourly_usd", "registered_at",
        "expires_at")  # fmt: skip


class NotServing(RuntimeError):
    """The server is not serving what the setup says. Written for an agent to read."""


def add(conn: psycopg.Connection, name: str, api_provider: str, model: str, url: str, *,
        key_env: str | None = None, hourly_usd=None, lasts: timedelta | None = DEFAULT_LASTS,
        now: datetime | None = None) -> int:  # fmt: skip
    """Register a server. An earlier endpoint of the same name is retired."""
    if not providers.own_hardware(api_provider):
        raise ValueError(f"--provider is one of {', '.join(providers.vllm.NAMES)}.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,60}", name):
        raise ValueError("A name is lower-case letters, digits, dots and dashes.")
    if not re.fullmatch(r"https?://[^\s/?#]+(:\d+)?(/[^\s?#]*)?", url):
        raise ValueError("--url is the server's base address, such as https://host:8000.")
    if key_env is not None and not re.fullmatch(r"[A-Z][A-Z0-9_]{0,80}", key_env):
        raise ValueError("--key-env is the NAME of an environment variable, not a key.")
    now = now or datetime.now(UTC)
    conn.execute("UPDATE endpoint SET retired_at = %s WHERE name = %s AND retired_at IS NULL",
                 (now, name))  # fmt: skip
    endpoint_id = conn.execute(
        "INSERT INTO endpoint (name, api_provider, model, url, key_env, hourly_usd, "
        "registered_at, expires_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (name, api_provider, model, url.rstrip("/"), key_env, hourly_usd, now,
         None if lasts is None else now + lasts),
    ).fetchone()[0]  # fmt: skip
    conn.commit()
    return endpoint_id


def retire(conn: psycopg.Connection, name: str) -> bool:
    done = conn.execute("UPDATE endpoint SET retired_at = now() WHERE name = %s "
                        "AND retired_at IS NULL RETURNING id", (name,)).fetchone()  # fmt: skip
    conn.commit()
    return done is not None


def live(conn: psycopg.Connection, now: datetime | None = None) -> list[dict]:
    rows = conn.execute(
        f"SELECT {', '.join(KEYS)} FROM endpoint WHERE retired_at IS NULL "
        "AND (expires_at IS NULL OR expires_at > %s) ORDER BY registered_at DESC, id DESC",
        (now or datetime.now(UTC),),
    ).fetchall()
    return [dict(zip(KEYS, r, strict=True)) for r in rows]


def pick(conn: psycopg.Connection, api_provider: str, model: str,
         now: datetime | None = None) -> dict | None:  # fmt: skip
    """The newest live endpoint serving this model on this kind of host, if there is one."""
    for e in live(conn, now):
        if e["api_provider"] == api_provider and e["model"] == model:
            return e
    return None


def key_of(endpoint: dict) -> str:
    """The server's key, from the environment. Raises LookupError if it should be there
    and is not."""
    if not endpoint["key_env"]:
        return ""
    key = os.environ.get(endpoint["key_env"])
    if not key:
        raise LookupError(f"{endpoint['key_env']} is not set where belt runs; endpoint "
                          f"{endpoint['name']} says its key is there.")  # fmt: skip
    return key


def check_served(endpoint: dict, setup: dict, key: str = "", transport=None) -> dict:
    """Ask the server what it is serving and compare it with the setup. Returns what was
    seen, to keep with the run. Raises NotServing if the model is not loaded there or the
    vLLM version is not the one the setup states."""
    auth = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        listing = fetch_json("GET", endpoint["url"] + "/v1/models", deadline_s=CHECK_S,
                             headers=auth, transport=transport, max_bytes=2_000_000)  # fmt: skip
    except OutsideError as error:
        raise NotServing(f"Endpoint {endpoint['name']} did not say what it is serving: its "
                         f"model list {error}. Is the server up, and the address current?") from error  # fmt: skip
    entries = listing.get("data") if isinstance(listing.get("data"), list) else []
    served = [m for m in entries if isinstance(m, dict) and isinstance(m.get("id"), str)]
    match = next((m for m in served if m["id"] == setup["route_model_id"]), None)
    if match is None:
        names = ", ".join(m["id"][:80] for m in served[:5]) or "nothing"
        raise NotServing(f"Endpoint {endpoint['name']} is serving {names}, not "
                         f"{setup['route_model_id']}.")  # fmt: skip
    try:
        version = fetch_json("GET", endpoint["url"] + "/version", deadline_s=CHECK_S,
                             headers=auth, transport=transport, max_bytes=10_000).get("version")  # fmt: skip
    except OutsideError:
        version = None
    version = version[:60] if isinstance(version, str) else None
    stated = str(setup.get("backend") or "").removeprefix("vllm ").strip()
    if stated and version != stated:
        raise NotServing(f"Endpoint {endpoint['name']} runs vLLM {version or '(not stated)'}; "
                         f"the setup says {stated}. A different version is a different setup.")  # fmt: skip
    return {"endpoint": endpoint["name"], "url": endpoint["url"], "model": match["id"],
            "vllm_version": version,
            "listing": {k: match[k] for k in ("root", "parent", "max_model_len", "owned_by")
                        if isinstance(match.get(k), (str, int))}}  # fmt: skip


def _lasts(text: str) -> timedelta:
    found = re.fullmatch(r"(\d+)\s*([hd])", text.strip().lower())
    if not found:
        raise argparse.ArgumentTypeError("a number of hours or days, such as 12h or 3d")
    return timedelta(**{"hours" if found[2] == "h" else "days": int(found[1])})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register the model servers belt may send to.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("add")
    new.add_argument("name")
    new.add_argument("--provider", required=True, choices=providers.vllm.NAMES)
    new.add_argument("--model", required=True, help="the id the server answers to")
    new.add_argument("--url", required=True, help="the server's base address")
    new.add_argument("--key-env", help="NAME of the environment variable holding its key")
    new.add_argument("--hourly", type=Decimal, help="what the hardware costs an hour (advisory)")
    new.add_argument("--lasts", type=_lasts, default=DEFAULT_LASTS, help="default 24h")
    new.add_argument("--permanent", action="store_true", help="never lapses (a machine at home)")
    sub.add_parser("list")
    for cmd in ("check", "retire"):
        sub.add_parser(cmd).add_argument("name")
    args = parser.parse_args(argv)
    with db.connect() as conn:
        if args.cmd == "add":
            try:
                add(conn, args.name, args.provider, args.model, args.url, key_env=args.key_env,
                    hourly_usd=args.hourly, lasts=None if args.permanent else args.lasts)  # fmt: skip
            except ValueError as error:
                print(error)
                return 1
            print(f"registered {args.name}")
            return 0
        if args.cmd == "retire":
            print("retired" if retire(conn, args.name) else f"no live endpoint called {args.name}")
            return 0
        found = live(conn)
        if args.cmd == "list":
            for e in found:
                until = "permanent" if e["expires_at"] is None else f"until {e['expires_at']:%Y-%m-%d %H:%M} UTC"
                rate = f", ${e['hourly_usd']}/hour" if e["hourly_usd"] is not None else ""
                print(f"{e['name']}: {e['model']} on {e['api_provider']} at {e['url']} ({until}{rate})")
            if not found:
                print("no live endpoints")
            return 0
        endpoint = next((e for e in found if e["name"] == args.name), None)
        if endpoint is None:
            print(f"no live endpoint called {args.name}")
            return 1
        try:
            seen = check_served(endpoint, {"route_model_id": endpoint["model"]}, key_of(endpoint))
        except (NotServing, LookupError) as error:
            print(error)
            return 1
        print(f"{args.name} is serving {seen['model']} on vLLM {seen['vllm_version'] or '(not stated)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
