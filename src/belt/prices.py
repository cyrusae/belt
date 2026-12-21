"""Token prices. belt keeps every price it has been told, with where it came from.

    uv run python -m belt.prices fetch-openrouter
    uv run python -m belt.prices set anthropic claude-haiku-5-5 --prompt 1.0 --completion 5.0
                                            (US dollars per million tokens)
"""

from __future__ import annotations

import argparse
from decimal import Decimal

import httpx2 as httpx
import psycopg

from belt import db

OPENROUTER_MODELS = "https://openrouter.ai/api/v1/models"


def record(conn: psycopg.Connection, api_provider: str, route_model_id: str, prompt_usd,
           completion_usd, origin: str, inference_provider: str | None = None) -> int:  # fmt: skip
    """Add a price (per token). Earlier prices are kept."""
    return conn.execute(
        "INSERT INTO price (api_provider, route_model_id, inference_provider, prompt_usd, "
        "completion_usd, origin) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (api_provider, route_model_id, inference_provider, prompt_usd, completion_usd, origin),
    ).fetchone()[0]


def lookup(conn: psycopg.Connection, api_provider: str, route_model_id: str,
           inference_provider: str | None = None) -> dict | None:  # fmt: skip
    """The newest price for this route; one for the exact inference provider wins."""
    row = conn.execute(
        "SELECT id, prompt_usd, completion_usd, origin, recorded_at FROM price "
        "WHERE api_provider = %s AND route_model_id = %s "
        "AND (inference_provider = %s OR inference_provider IS NULL) "
        "ORDER BY (inference_provider IS NOT NULL) DESC, recorded_at DESC, id DESC LIMIT 1",
        (api_provider, route_model_id, inference_provider),
    ).fetchone()
    if row is None:
        return None
    return dict(zip(("id", "prompt_usd", "completion_usd", "origin", "recorded_at"), row,
                    strict=True))  # fmt: skip


def fetch_openrouter(conn: psycopg.Connection, transport=None) -> int:
    """Read OpenRouter's public model list and record each model's price. No key needed."""
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.get(OPENROUTER_MODELS)
        response.raise_for_status()
    n = 0
    for row in response.json().get("data", []):
        pricing = row.get("pricing") or {}
        try:
            prompt, completion = Decimal(pricing["prompt"]), Decimal(pricing["completion"])
        except (KeyError, TypeError, ArithmeticError):
            continue
        if prompt < 0 or completion < 0:  # the listing uses -1 for "varies"
            continue
        record(conn, "openrouter", row["id"], prompt, completion, "openrouter listing")
        n += 1
    conn.commit()
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Record token prices.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-openrouter")
    s = sub.add_parser("set", help="enter a price by hand, in dollars per million tokens")
    s.add_argument("api_provider")
    s.add_argument("route_model_id")
    s.add_argument("--prompt", type=Decimal, required=True)
    s.add_argument("--completion", type=Decimal, required=True)
    s.add_argument("--inference-provider")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        if args.cmd == "fetch-openrouter":
            print(f"recorded {fetch_openrouter(conn)} prices")
        else:
            record(conn, args.api_provider, args.route_model_id, args.prompt / 1_000_000,
                   args.completion / 1_000_000, "entered by hand", args.inference_provider)  # fmt: skip
            conn.commit()
            print("recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
