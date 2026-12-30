"""What a lot could cost, before anything is sent.

Worst case: every request that still has to be sent uses its whole output limit, and its
input is counted at one token per two bytes (about double what English text needs). It is
the same bound the runner sets aside before sending each request. That is the figure an
allocation defaults to. Typical: where the same order has answered before, the average
tokens it actually used; otherwise half the output limit.

Requests that already have an answer in this project are not sent again and cost nothing.
"""

from __future__ import annotations

import json
from decimal import Decimal

import psycopg

from belt import captures, prices, providers
from belt.providers import openrouter

# What the cheaper ways of sending usually cost, as a share of the full price. Assumed, not
# quoted by a provider: in the imported grounding-gap runs, flex and batch calls cost
# between 0.4 and 0.55 of full-price calls per token for the same model.
MODE_SHARE = {"sync": Decimal(1), "flex": Decimal("0.5"), "batch": Decimal("0.5")}
DEFAULT_MAX_TOKENS = 1024  # assumed when neither the lot nor the request sets a limit
CENT = Decimal("0.0001")


def _chars(body: dict | None) -> int:
    if not body:
        return 0
    if "messages" in body:
        total = 0
        for message in body["messages"]:
            content = message.get("content") or ""
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            total += len(str(content))
        return total
    if isinstance(body.get("prompt"), str):
        return len(body["prompt"])
    return len(json.dumps(body, ensure_ascii=False))


def estimate_lot(conn: psycopg.Connection, lot_id: int, as_if_new: bool = False,
                 mode: str = "sync") -> dict:  # fmt: skip
    """`mode` only affects `expected_usd`: the worst case is always the full price, because
    a cheaper mode can fall back to it.

    `as_if_new` prices every request as though none had been answered. It is for checking
    the estimator against lots that have already run."""
    row = conn.execute(
        "SELECT l.params, l.order_id, s.api_provider, s.route_model_id, s.inference_provider "
        'FROM lot l JOIN "order" o ON o.id = l.order_id JOIN setup s ON s.id = o.setup_id '
        "WHERE l.id = %s",
        (lot_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"There is no lot {lot_id}.")
    lot_params, order_id, api_provider, model, inference_provider = row
    # One row per distinct request: identical requests in a lot are sent once.
    requests = conn.execute(
        "SELECT DISTINCT ON (q.id) q.id, q.body, q.params, "
        "EXISTS (SELECT 1 FROM response r WHERE r.request_id = q.id AND r.status = 'ok') "
        "FROM lot_item li JOIN request q ON q.id = li.request_id WHERE li.lot_id = %s",
        (lot_id,),
    ).fetchall()
    to_send = [
        (body, params) for _, body, params, answered in requests if as_if_new or not answered
    ]
    limit_default = lot_params.get("max_tokens") or lot_params.get("max_completion_tokens")
    input_tokens = worst_output = 0
    for body, params in to_send:
        params = params or {}
        input_tokens += (providers.get(api_provider) or openrouter).input_tokens_at_most(body)
        worst_output += int(limit_default or params.get("max_tokens")
                            or params.get("max_completion_tokens") or DEFAULT_MAX_TOKENS)  # fmt: skip
    seen = conn.execute(
        "SELECT avg(r.prompt_tokens), avg(r.completion_tokens), count(*) FROM lot l "
        "JOIN run u ON u.lot_id = l.id JOIN response r ON r.run_id = u.id "
        "WHERE l.order_id = %s AND r.status = 'ok' AND r.completion_tokens IS NOT NULL",
        (order_id,),
    ).fetchone()
    from_history = bool(seen[2])
    if from_history:
        typical_input = int(Decimal(seen[0] or 0) * len(to_send))
        typical_output = int(Decimal(seen[1]) * len(to_send))
    else:
        typical_input, typical_output = input_tokens, worst_output // 2

    out = {
        "lot_id": lot_id, "requests": len(requests), "already_answered": len(requests) - len(to_send),
        "to_send": len(to_send), "input_tokens": input_tokens, "worst_output_tokens": worst_output,
        "typical_from": f"{seen[2]} earlier responses in this order" if from_history
                        else "half the output limit",
        "priced": False, "worst_usd": None, "typical_usd": None, "expected_usd": None,
        # Log probabilities and token ids, if the lot asks for them: what, and the most
        # room they could take.
        "capture": captures.asked(lot_params),
        "capture_worst_bytes": captures.per_request(lot_params, worst_output, input_tokens),
        "mode": mode, "price": None,
        "route": {"api_provider": api_provider, "model": model,
                  "inference_provider": inference_provider},
    }  # fmt: skip
    price = prices.lookup(conn, api_provider, model, inference_provider)
    if price is not None:
        worst = input_tokens * price["prompt_usd"] + worst_output * price["completion_usd"]
        typical = typical_input * price["prompt_usd"] + typical_output * price["completion_usd"]
        out.update(
            priced=True,
            worst_usd=str(worst.quantize(CENT, rounding="ROUND_UP")),
            typical_usd=str(typical.quantize(CENT, rounding="ROUND_UP")),
            expected_usd=str((typical * MODE_SHARE[mode]).quantize(CENT, rounding="ROUND_UP")),
            price={"id": price["id"], "origin": price["origin"],
                   "recorded_at": price["recorded_at"].isoformat(),
                   "prompt_usd_per_mtok": str((price["prompt_usd"] * 1_000_000).normalize()),
                   "completion_usd_per_mtok": str((price["completion_usd"] * 1_000_000).normalize())},
        )  # fmt: skip
    return out
