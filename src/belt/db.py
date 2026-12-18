"""Database connection and migrations.

Migrations are plain SQL files in `migrations/`, applied in name order, each once.
"""

from __future__ import annotations

import os
from pathlib import Path

import psycopg

DEFAULT_DSN = "postgresql://belt:belt@localhost:54329/belt"
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def dsn() -> str:
    return os.environ.get("BELT_DSN", DEFAULT_DSN)


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or dsn())


def migrate(conn: psycopg.Connection, folder: Path = MIGRATIONS) -> list[str]:
    """Apply migrations not yet recorded. Returns the names applied."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migration "
        "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    done = {row[0] for row in conn.execute("SELECT name FROM schema_migration")}
    applied = []
    for path in sorted(folder.glob("*.sql")):
        if path.name in done:
            continue
        conn.execute(path.read_text(encoding="utf-8"))
        conn.execute("INSERT INTO schema_migration (name) VALUES (%s)", (path.name,))
        applied.append(path.name)
    conn.commit()
    return applied


if __name__ == "__main__":
    with connect() as c:
        print("applied:", migrate(c) or "nothing new")
