"""Compare what belt recorded with what the provider says it charged.

    uv run --env-file .env python -m belt.bill

OpenRouter reports a key's total usage. belt's side is every try sent by its own runner
through OpenRouter. The two should agree if the key is used by belt alone; belt's figure
runs higher by whatever it recorded as an assumed worst case.
"""

from __future__ import annotations

import os
from decimal import Decimal

import psycopg

from belt import db
from belt.outside import OutsideError, fetch_json
from belt.providers import openrouter
from belt.runner import key_tag

KEY_URL = "https://openrouter.ai/api/v1/key"


def recorded(conn: psycopg.Connection, key: str) -> dict:
    """belt's own sending through OpenRouter on this key, by how each cost is known. Runs
    sent on another key, or before belt recorded which key, are counted apart."""
    tag = key_tag(key)
    rows = conn.execute(
        # A corrected cost is no longer an assumption: it is counted under its own heading,
        # at the corrected figure, with what was first recorded kept alongside.
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM cost_correction c WHERE c.response_id = x.id) "
        "THEN 'corrected (was assumed)' ELSE COALESCE(x.cost_source, '(none)') END, count(*), "
        "COALESCE(sum(cost_now(x)), 0), COALESCE(sum(x.cost_usd::numeric), 0) "
        "FROM response x JOIN run u ON u.id = x.run_id JOIN request q ON q.id = x.request_id "
        "JOIN setup s ON s.id = q.setup_id WHERE u.plan_id IS NOT NULL "
        "AND s.api_provider = 'openrouter' AND u.key_tag = %s GROUP BY 1 ORDER BY 3 DESC",
        (tag,),
    ).fetchall()
    elsewhere = conn.execute(
        "SELECT count(DISTINCT u.id), COALESCE(sum(cost_now(x)), 0) FROM run u "
        "LEFT JOIN response x ON x.run_id = u.id WHERE u.plan_id IS NOT NULL "
        "AND u.key_tag IS DISTINCT FROM %s",
        (tag,),
    ).fetchone()
    by = {source: {"tries": n, "usd": Decimal(usd), "first_recorded_usd": Decimal(first)}
          for source, n, usd, first in rows}  # fmt: skip
    total = sum((v["usd"] for v in by.values()), Decimal(0))
    assumed = sum((v["usd"] for k, v in by.items() if k.startswith("assumed")), Decimal(0))
    return {"by_source": by, "total": total, "assumed": assumed,
            "first_recorded": sum((v["first_recorded_usd"] for v in by.values()), Decimal(0)),
            "other_runs": elsewhere[0], "other_usd": Decimal(elsewhere[1])}  # fmt: skip


def _report(key: str, url: str = KEY_URL, transport=None) -> dict:
    try:
        answer = fetch_json("GET", url, deadline_s=30, transport=transport,
                            headers={"Authorization": f"Bearer {key}"})  # fmt: skip
    except OutsideError as error:
        raise RuntimeError(f"OpenRouter's key report {error}".replace(key, "[key]")) from None
    data = answer.get("data")
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, bool) or not isinstance(usage, (int, float)) or usage < 0:
        raise RuntimeError("OpenRouter's key report has no usable usage figure.")
    return data


def usage(key: str, url: str = KEY_URL, transport=None) -> Decimal:
    """What the provider says this key has used, in dollars."""
    return Decimal(str(_report(key, url, transport)["usage"]))


def compare(conn: psycopg.Connection, key: str, url: str = KEY_URL, transport=None) -> dict:
    data = _report(key, url, transport)
    mine, billed = recorded(conn, key), Decimal(str(data["usage"]))
    low, high = mine["total"] - mine["assumed"], mine["total"]
    limit = data.get("limit")
    return {
        "billed_usd": billed,
        "recorded_usd": high,
        "of_which_assumed_usd": mine["assumed"],
        "first_recorded_usd": mine["first_recorded"],
        # The bill should fall between what belt knows was charged and that plus its
        # assumptions. A hair of slack covers rounding in the report.
        "agrees": low - Decimal("0.000001") <= billed <= high + Decimal("0.000001"),
        "key_limit_usd": None if limit is None else Decimal(str(limit)),
        "by_source": mine["by_source"],
        "other_runs": mine["other_runs"], "other_usd": mine["other_usd"],
    }  # fmt: skip


def main() -> int:
    key = os.environ.get(openrouter.KEY_ENV)
    if not key:
        print(f"{openrouter.KEY_ENV} is not set.")
        return 2
    with db.connect() as conn:
        result = compare(conn, key)
    print(f"OpenRouter says this key has used  ${result['billed_usd']:.6f}")
    print(f"belt recorded                      ${result['recorded_usd']:.6f}")
    if result["first_recorded_usd"] != result["recorded_usd"]:
        print(f"  as first recorded, before corrections ${result['first_recorded_usd']:.6f}")
    if result["of_which_assumed_usd"]:
        print(f"  of which assumed, not reported   ${result['of_which_assumed_usd']:.6f}")
    for source, v in result["by_source"].items():
        print(f"  {v['tries']:>7,} tries  ${v['usd']:.6f}  {source}")
    if result["other_runs"]:
        print(f"Not counted: {result['other_runs']} run(s) sent on another key, or before belt "
              f"recorded which key (${result['other_usd']:.6f}).")  # fmt: skip
    if result["key_limit_usd"] is not None:
        print(f"The key's limit is ${result['key_limit_usd']:.2f}.")
    print("They agree." if result["agrees"] else
          "They DO NOT agree. Either the key is used outside belt, or belt missed something.")  # fmt: skip
    return 0 if result["agrees"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
