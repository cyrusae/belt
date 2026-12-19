"""Per-client tokens. belt stores a hash; the token itself is shown once, when made.

    uv run python -m belt.clients add claude-code --write [--project grounding-gap]
    uv run python -m belt.clients revoke claude-code
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
from dataclasses import dataclass

import psycopg

from belt import db


@dataclass(frozen=True)
class Client:
    name: str
    can_write: bool
    project: str | None  # None: every project


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def add(conn: psycopg.Connection, name: str, can_write: bool, project: str | None = None) -> str:
    token = "belt_" + secrets.token_urlsafe(32)
    project_id = None
    if project:
        row = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
        if row is None:
            raise ValueError(f"There is no project called {project!r}.")
        project_id = row[0]
    conn.execute(
        "INSERT INTO client (name, token_hash, can_write, project_id) VALUES (%s, %s, %s, %s)",
        (name, _hash(token), can_write, project_id),
    )
    conn.commit()
    return token


def revoke(conn: psycopg.Connection, name: str) -> bool:
    done = conn.execute(
        "UPDATE client SET revoked_at = now() WHERE name = %s AND revoked_at IS NULL", (name,)
    ).rowcount
    conn.commit()
    return bool(done)


def lookup(conn: psycopg.Connection, token: str) -> Client | None:
    row = conn.execute(
        "SELECT c.name, c.can_write, p.slug FROM client c LEFT JOIN project p "
        "ON p.id = c.project_id WHERE c.token_hash = %s AND c.revoked_at IS NULL",
        (_hash(token),),
    ).fetchone()
    return Client(*row) if row else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Manage client tokens.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("--write", action="store_true")
    a.add_argument("--project")
    sub.add_parser("revoke").add_argument("name")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        if args.cmd == "add":
            token = add(conn, args.name, args.write, args.project)
            print(f"Token for {args.name} (shown once):\n{token}")
        else:
            print("revoked" if revoke(conn, args.name) else "no such active client")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
