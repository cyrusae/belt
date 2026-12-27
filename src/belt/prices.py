"""Token prices. belt keeps every price it has been told, with where it came from.

    uv run python -m belt.prices fetch-openrouter
    uv run python -m belt.prices set anthropic claude-haiku-5-5 --prompt 1.0 --completion 5.0
                                            (US dollars per million tokens)
"""

from __future__ import annotations

import argparse
from decimal import Decimal

import psycopg

from belt import db
from belt.outside import OutsideError, fetch_json

OPENROUTER_MODELS = "https://openrouter.ai/api/v1/models"
DEADLINE_S = 30.0
MAX_LIST_BYTES = 20_000_000
# One cent a token is $10,000 per million, far above anything sold. A price above it is
# a mistake in the listing, and a wrong price makes every estimate wrong.
MAX_USD_PER_TOKEN = Decimal("0.01")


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


class PriceListError(RuntimeError):
    """The price list could not be read. Nothing was recorded."""


def _price(value) -> Decimal | None:
    """A per-token price, or None if it is not one. A listing is someone else's data:
    "NaN", "Infinity", -1 for "varies" and a misplaced decimal point all turn up."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    if isinstance(value, str) and len(value) > 40:
        return None
    try:
        price = Decimal(str(value))
    except ArithmeticError:
        return None
    if not price.is_finite() or not 0 <= price <= MAX_USD_PER_TOKEN:
        return None
    return price


def fetch_openrouter(conn: psycopg.Connection, transport=None, url: str = OPENROUTER_MODELS) -> int:
    """Read OpenRouter's public model list and record each model's price. No key needed.
    Rows that are not a model with a believable price are skipped; an unreadable list
    records nothing."""
    try:
        listing = fetch_json("GET", url, deadline_s=DEADLINE_S, transport=transport,
                             max_bytes=MAX_LIST_BYTES)  # fmt: skip
    except OutsideError as error:
        raise PriceListError(f"OpenRouter's price list {error}") from error
    rows = listing.get("data")
    if not isinstance(rows, list):
        raise PriceListError("OpenRouter's price list has no list of models in it")
    n = 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("pricing"), dict):
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not 0 < len(model_id) <= 200 or "\x00" in model_id:
            continue
        prompt = _price(row["pricing"].get("prompt"))
        completion = _price(row["pricing"].get("completion"))
        if prompt is None or completion is None:
            continue
        record(conn, "openrouter", model_id, prompt, completion, "openrouter listing")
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
