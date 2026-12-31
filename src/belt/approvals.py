"""Plans and approvals: how belt asks before it spends.

Design: Notion, "Approval layer". The rules this module holds to:

* The approval target is a plan: lots, an allocation for each, and a total ceiling. The
  plan's hash covers all of it, so what was approved is exactly what may run.
* Agents can create a plan and ask. Only a tap forwarded by the approval bot can approve.
  There is no function here that approves without a tap.
* Unanswered means no. A pending request never becomes approved by waiting.
* An edit is a new plan that supersedes the old one. The new card shows the difference.
* A tap on a card whose hash is no longer current does nothing. Repeat taps are harmless.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import psycopg

from belt import estimate, outbox, providers
from belt.bot import Bot, BotError

HASH_PREFIX = 12  # characters of the hash that travel in a button (rtfc's contract)
CARD_LOT_LINES = 12  # up to this many lots are listed on the card; more, and the card
# carries a summary while every lot goes in the thread, so the list is never split
CARD_MODEL_LINES = 10
DEFAULT_EXPIRY = timedelta(hours=24)

APPROVE = {"action": "approve", "label": "Approve", "style": "success"}
DENY = {"action": "deny", "label": "Deny", "style": "danger"}
PAUSE_ALL = {"action": "pause_all", "label": "Pause all", "style": "danger"}
RESUME = {"action": "resume", "label": "Resume", "style": "success"}


class NotAllowed(ValueError):
    """A request belt refuses. The message is written for the agent that made it."""


CENT = Decimal("0.01")


def up_to_cent(value) -> Decimal:
    """Rounded up to the next whole cent. Any amount above nothing is at least a cent."""
    return Decimal(str(value)).quantize(CENT, rounding="ROUND_CEILING")


def _money(value) -> str:
    """A budget or an estimate, for a person to read: rounded up to the cent. "Up to
    $0.01" is true of two hundredths of a cent, and "$0.00" would not be. Only what is
    shown is rounded; what is stored and enforced is exact."""
    return f"${up_to_cent(value):,.2f}"


def _rider(value) -> str | None:
    """ "or under" for a real amount below a cent, which is shown as $0.01. It says that
    the cent is a ceiling on the figure, so ten of them need not add up to ten cents."""
    return "or under" if 0 < Decimal(str(value)) < CENT else None


def _budget(value) -> str:
    """A budget in a sentence: "$0.01 or under" below a cent, else as `_money`."""
    return _money(value) + (" or under" if _rider(value) else "")


def _spent(value) -> str:
    """Money that actually went, or is actually left: rounded the ordinary way, except
    that a real amount under a cent says so and never reads as $0.00."""
    value = Decimal(str(value))
    if 0 < value < CENT:
        return "under $0.01"
    return f"${value.quantize(CENT, rounding='ROUND_HALF_UP'):,.2f}"


# How a lot is sent. A plan may leave any of these out; belt fills in the default, stores
# the result, hashes it and shows it on the card, so a tap always covers all four.
DELIVERY = {  # name: (default, least, most, how the card says it)
    "concurrency": (4, 1, 128, "{} at a time"),
    "pause_after": (5, 1, 1000, "pause after {} failures in a row"),
    "retries": (2, 0, 5, "{} retries if busy"),
    "timeout_s": (300, 1, 3600, "{} s each"),
}
DELIVERY_DEFAULTS = {name: spec[0] for name, spec in DELIVERY.items()}
# A paid API is sent to a few requests at a time, out of caution with someone else's rate
# limits. A vLLM server of your own is built to take many at once and batches them on the
# GPU, so a few at a time would leave it mostly idle.
OWN_HARDWARE_CONCURRENCY = 32


def resolve_delivery(given: dict | None, lot_id=None, own_hardware: bool = False) -> dict:
    """All four settings, with defaults filled in. Refuses unknown names and odd values.
    On the researcher's own hardware the default is more requests at a time."""
    given = given or {}
    where = f"Lot {lot_id}: " if lot_id is not None else ""
    unknown = sorted(set(given) - set(DELIVERY))
    if unknown:
        raise NotAllowed(f"{where}delivery has no setting called {', '.join(map(str, unknown))}. "
                         f"The settings are {', '.join(DELIVERY)}.")  # fmt: skip
    out = {}
    for name, (default, least, most, _) in DELIVERY.items():
        if own_hardware and name == "concurrency":
            default = OWN_HARDWARE_CONCURRENCY
        value = given.get(name, default)
        if type(value) is not int or not least <= value <= most:
            raise NotAllowed(f"{where}delivery.{name} is a whole number from {least} to {most}.")
        out[name] = value
    return out


def delivery_words(delivery: dict, only_changed: bool = False) -> list[str]:
    return [DELIVERY[name][3].format(delivery[name]) for name in DELIVERY
            if not only_changed or delivery[name] != DELIVERY_DEFAULTS[name]]  # fmt: skip


def plan_hash(lots: list[dict], ceiling_usd) -> str:
    """Hash of everything an approval binds to. `lots`: lot_hash, allocation_usd,
    depends_on (lot hashes), hold_after."""
    body = {
        "ceiling_usd": f"{Decimal(ceiling_usd):.4f}",
        "lots": sorted(
            (
                {
                    "lot": x["lot_hash"],
                    "allocation_usd": f"{Decimal(x['allocation_usd']):.4f}",
                    "depends_on": sorted(x.get("depends_on", [])),
                    "hold_after": bool(x.get("hold_after", False)),
                    "mode": x.get("mode", "sync"),
                    "delivery": resolve_delivery(x.get("delivery")),
                    # Only for lots on the researcher's own hardware, so every other
                    # plan hashes as it always did.
                    **({"limits": {"requests": x["request_limit"], "tokens": x["token_limit"]}}
                       if x.get("token_limit") is not None else {}),
                    # Only for lots that ask for log probabilities or token ids.
                    **({"captures": {"store": x["capture_store"], "bytes": x["storage_limit"]}}
                       if x.get("capture_store") else {}),
                }
                for x in lots
            ),
            key=lambda x: x["lot"],
        ),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def create_plan(
    conn: psycopg.Connection,
    project: str,
    lots: list[dict],
    ceiling_usd,
    *,
    funding_source: str | None = None,
    requester: dict | None = None,
    note: str | None = None,
    supersedes: int | None = None,
) -> int:
    """Record a plan as a draft. `lots`: lot_id, allocation_usd, and optionally depends_on
    (lot ids) and hold_after. Creating a plan asks nobody; see request_approval."""
    if not lots:
        raise NotAllowed("A plan needs at least one lot.")
    row = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
    if row is None:
        raise NotAllowed(f"There is no project called {project!r}.")
    project_id = row[0]
    ids = [x["lot_id"] for x in lots]
    if len(set(ids)) != len(ids):
        raise NotAllowed("A lot is listed twice in this plan.")
    known = dict(
        conn.execute(
            'SELECT l.id, l.content_hash FROM lot l JOIN "order" o ON o.id = l.order_id '
            "JOIN protocol p ON p.id = o.protocol_id WHERE p.project_id = %s AND l.id = ANY(%s)",
            (project_id, ids),
        ).fetchall()
    )
    missing = sorted(set(ids) - set(known))
    if missing:
        raise NotAllowed(f"These lots are not in project {project!r}: {missing}.")
    # belt's own figures for each lot. An allocation left out defaults to the worst case.
    lots = [dict(x) for x in lots]
    claimed: dict = {}  # room for captures this plan's lots have asked for so far, by store
    for x in lots:
        x.setdefault("mode", "sync")
        if x["mode"] not in estimate.MODE_SHARE:
            raise NotAllowed(f"Lot {x['lot_id']}: mode must be sync, flex or batch.")
        x["estimate"] = estimate.estimate_lot(conn, x["lot_id"], mode=x["mode"])
        x["delivery"] = resolve_delivery(
            x.get("delivery"), x["lot_id"],
            providers.own_hardware(x["estimate"]["route"]["api_provider"]))  # fmt: skip
        via = providers.get(x["estimate"]["route"]["api_provider"])
        if via is not None and x["mode"] not in via.MODES:
            raise NotAllowed(f"Lot {x['lot_id']}: belt can send to {via.NAME} as "
                             f"{' or '.join(via.MODES)} so far, not as {x['mode']}.")  # fmt: skip
        own = providers.own_hardware(x["estimate"]["route"]["api_provider"])
        if own:
            # No price per request, so the lot is bounded by what may be sent and produced.
            if Decimal(str(x.get("allocation_usd") or 0)) != 0:
                raise NotAllowed(f"Lot {x['lot_id']} runs on your own hardware, which has no "
                                 "price per request. Leave allocation_usd out; bound it with "
                                 "request_limit and token_limit.")  # fmt: skip
            x["allocation_usd"] = 0
            for limit, default in (("request_limit", x["estimate"]["to_send"]),
                                   ("token_limit", x["estimate"]["worst_output_tokens"])):  # fmt: skip
                value = default if x.get(limit) is None else x[limit]
                if type(value) is not int or not 0 < value <= 10**12:
                    raise NotAllowed(f"Lot {x['lot_id']}: {limit} is a whole number above zero"
                                     + (" (nothing in this lot is left to send)." if not default
                                        else "."))  # fmt: skip
                x[limit] = value
        elif x.get("request_limit") is not None or x.get("token_limit") is not None:
            raise NotAllowed(f"Lot {x['lot_id']} is paid for per request, so dollars bound it. "
                             "request_limit and token_limit are for lots on your own hardware.")  # fmt: skip
        else:
            x["request_limit"] = x["token_limit"] = None
        _captures(conn, x, via, claimed)
        if x.get("allocation_usd") is None:
            if not x["estimate"]["priced"]:
                route = x["estimate"]["route"]
                raise NotAllowed(
                    f"belt has no price for {route['model']} via {route['api_provider']}, so it "
                    f"cannot work out an allocation for lot {x['lot_id']}. Give allocation_usd "
                    "for that lot yourself, or have a price recorded (belt.prices)."
                )
            x["allocation_usd"] = x["estimate"]["worst_usd"]
    total = sum(Decimal(str(x["allocation_usd"])) for x in lots)
    if total > Decimal(str(ceiling_usd)):
        raise NotAllowed(
            f"The lots' allocations add up to {_money(total)}, which is more than the "
            f"plan's ceiling of {_money(ceiling_usd)}. Raise the ceiling or lower an allocation."
        )
    for x in lots:
        outside = sorted(set(x.get("depends_on", [])) - set(ids))
        if outside:
            raise NotAllowed(f"Lot {x['lot_id']} depends on lots outside this plan: {outside}.")
    digest = plan_hash(
        [
            {
                "lot_hash": known[x["lot_id"]],
                "allocation_usd": x["allocation_usd"],
                "depends_on": [known[d] for d in x.get("depends_on", [])],
                "hold_after": x.get("hold_after", False),
                "mode": x["mode"],
                "delivery": x["delivery"],
                "request_limit": x["request_limit"],
                "token_limit": x["token_limit"],
                "capture_store": x["capture_store"],
                "storage_limit": x["storage_limit"],
            }
            for x in lots
        ],
        ceiling_usd,
    )
    # A plan that is over does not count: what was denied or lapsed may be asked for again,
    # on a new card, which says what was decided before.
    existing = conn.execute(
        "SELECT id FROM plan WHERE project_id = %s AND content_hash = %s "
        "AND status IN ('draft', 'pending', 'approved', 'paused')", (project_id, digest)
    ).fetchone()  # fmt: skip
    if existing:
        return existing[0]
    plan_id = conn.execute(
        "INSERT INTO plan (project_id, content_hash, ceiling_usd, funding_source, requester, "
        "note, supersedes_id) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (project_id, digest, ceiling_usd, funding_source, json.dumps(requester or {}), note,
         supersedes),
    ).fetchone()[0]  # fmt: skip
    conn.cursor().executemany(
        "INSERT INTO plan_lot (plan_id, lot_id, allocation_usd, depends_on, hold_after, "
        "estimate, mode, delivery, request_limit, token_limit, capture_store, storage_limit) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [(plan_id, x["lot_id"], x["allocation_usd"], x.get("depends_on", []),
          x.get("hold_after", False), json.dumps(x["estimate"]), x["mode"],
          json.dumps(x["delivery"]), x["request_limit"], x["token_limit"],
          x["capture_store"], x["storage_limit"]) for x in lots],
    )  # fmt: skip
    conn.commit()
    return plan_id


# ---- the card ------------------------------------------------------------------------------


def _captures(conn: psycopg.Connection, x: dict, via, claimed: dict) -> None:
    """Settle where a lot's log probabilities and token ids are kept and how much room
    they may take. They can dwarf the answers, so the room is approved like the money."""
    from belt import captures

    want, worst = x["estimate"].get("capture"), x["estimate"].get("capture_worst_bytes") or 0
    store, limit = x.pop("store_captures", None), x.pop("storage_limit_bytes", None)
    lot = f"Lot {x['lot_id']}"
    if not want:
        if store or limit:
            raise NotAllowed(f"{lot} asks for no log probabilities or token ids, so it has "
                             "nothing to store. Leave store_captures and storage_limit_bytes out.")  # fmt: skip
        x["capture_store"] = x["storage_limit"] = None
        return
    store = store or "database"
    if store == "files":
        if captures.directory() is None:
            raise NotAllowed(f"{lot}: keeping captures in files needs BELT_CAPTURE_DIR set "
                             "where belt runs. Use the database, or have a person set it.")  # fmt: skip
        if x["mode"] != "sync":
            raise NotAllowed(f"{lot}: captures can be kept in files only for sync lots so far.")
    what = "log probabilities" + (f" with {want['top_logprobs']} alternatives per token"
                                  if want["top_logprobs"] else "") if want["logprobs"] \
        else "token ids"  # fmt: skip
    if limit is None:
        if worst > captures.ASK_ABOVE:
            raise NotAllowed(
                f"{lot} asks for {what}, which could take up to {captures.human(worst)}. Above "
                f"{captures.human(captures.ASK_ABOVE)} the plan must say how much room they may "
                "take: give storage_limit_bytes for this lot. Fewer alternatives per token, a "
                "lower max_tokens, or store_captures \"files\" all make it cheaper to keep.")  # fmt: skip
        limit = max(worst, 1)
    elif x["mode"] == "batch" and limit < worst:
        raise NotAllowed(f"{lot} is a batch, which is submitted whole, so its captures cannot "
                         f"be stopped part way. Its storage limit must cover all of it: "
                         f"{captures.human(worst)}.")  # fmt: skip
    free = captures.free_bytes(conn, store)
    if free is not None:
        # What other plans have already been promised, and this plan's earlier lots, come
        # out of what is free: two plans must not both be told the same room is theirs.
        promised = captures.committed_bytes(conn, store) + claimed.get(store, 0)
        free = max(free - promised, 0)
    if free is not None and min(limit, worst) > free * captures.SHARE_OF_FREE:
        where = "capture files' disk" if store == "files" else "database's volume"
        raise NotAllowed(
            f"{lot} could store up to {captures.human(min(limit, worst))} of {what}, and the "
            f"{where} has {captures.human(free)} free"
            + (f" once the {captures.human(promised)} promised to other lots is set aside"
               if promised else "")
            + ". belt plans to fill at most half of what "
            "is free. Ask for fewer alternatives, set a lower storage_limit_bytes, "
            + ("or have the disk grown." if store == "files"
               else "keep them in files, or have the volume grown."))  # fmt: skip
    x["capture_store"], x["storage_limit"] = store, int(limit)
    claimed[store] = claimed.get(store, 0) + min(int(limit), worst)


def _plan_lots(conn: psycopg.Connection, plan_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT l.id, l.content_hash, l.n_items, l.params, o.id, o.slug, o.kind, "
        "s.route_model_id, s.api_provider, s.inference_provider, pl.allocation_usd, "
        "pl.hold_after, p.slug, p.label, p.registered_at, pl.estimate, pl.mode, pl.delivery, "
        "pl.request_limit, pl.token_limit, pl.capture_store, pl.storage_limit "
        'FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id JOIN "order" o ON o.id = l.order_id '
        "JOIN setup s ON s.id = o.setup_id JOIN protocol p ON p.id = o.protocol_id "
        "WHERE pl.plan_id = %s ORDER BY o.slug, l.id",
        (plan_id,),
    ).fetchall()
    keys = ("lot_id", "lot_hash", "n_items", "params", "order_id", "order", "kind", "model",
            "api_provider", "inference_provider", "allocation_usd", "hold_after", "protocol",
            "label", "registered_at", "estimate", "mode", "delivery", "request_limit",
            "token_limit", "capture_store", "storage_limit")  # fmt: skip
    lots = [dict(zip(keys, row, strict=True)) for row in rows]
    if any(x["token_limit"] is not None for x in lots):
        from belt import endpoints

        for x in lots:  # where it would be sent right now, for the advisory rate
            if x["token_limit"] is not None:
                x["endpoint"] = endpoints.pick(conn, x["api_provider"], x["model"])
    return lots


def shared_name(names: list[str]) -> tuple[str, str]:
    """The start and end every name shares, cut at a separator. ("", "") if too short to help."""
    if len(names) < 2:
        return "", ""
    prefix = os.path.commonprefix(names)
    prefix = prefix[: max(prefix.rfind("-"), prefix.rfind("_")) + 1]
    rest = [n[len(prefix) :] for n in names]
    suffix = os.path.commonprefix([r[::-1] for r in rest])[::-1]
    cut = min((i for i in (suffix.find("-"), suffix.find("_")) if i >= 0), default=len(suffix))
    suffix = suffix[cut:]
    return (prefix if len(prefix) >= 4 else ""), (suffix if len(suffix) >= 4 else "")


def _fact(value, label: str | None = None, role: str = "plain", note: str | None = None) -> dict:
    """One labelled value in rtfc's `facts` shape. belt sends no markup; rtfc formats."""
    out = {"value": str(value)[:80], "role": role}
    if label:
        out["label"] = label[:30]
    if note:
        out["note"] = note[:120]
    return out


def _money_fact(value, label: str | None = None, note: str | None = None) -> dict:
    """A budget or estimate as a fact: rounded up to the cent, with "or under" when the
    real figure is below a cent."""
    rider = _rider(value)
    return _fact(_money(value), label, "money", "; ".join(x for x in (rider, note) if x) or None)


def _lot_row(x: dict, prefix: str = "", suffix: str = "") -> dict:
    """A lot as one row: its distinguishing name, then model, route, size and money."""
    route = x["api_provider"] + (f" > {x['inference_provider']}" if x["inference_provider"] else "")
    name = x["order"][len(prefix) : len(x["order"]) - len(suffix)] or x["order"]
    facts = [_fact(x["model"], role="id"), _fact(route, "via"), _fact(f"{x['n_items']:,} items")]
    if x.get("token_limit") is not None:  # own hardware: bounded by what is sent, not by money
        facts.append(_fact(f"{x['request_limit']:,} requests, {x['token_limit']:,} output tokens",
                           "limit"))  # fmt: skip
    else:
        facts.append(_money_fact(x["allocation_usd"]))
    if x["mode"] != "sync":
        facts.append(_fact(x["mode"]))
    if x["hold_after"]:
        facts.append(_fact("hold after"))
    for setting in DELIVERY:  # only what differs from the default; the head has the rest
        if x["delivery"][setting] != DELIVERY_DEFAULTS[setting]:
            usual = (setting == "concurrency" and x.get("token_limit") is not None
                     and x["delivery"][setting] == OWN_HARDWARE_CONCURRENCY)  # fmt: skip
            facts.append(_fact(DELIVERY[setting][3].format(x["delivery"][setting])[:80],
                               note="the default on your own hardware" if usual
                               else f"default {DELIVERY_DEFAULTS[setting]}"))  # fmt: skip
    return {"title": name[:80], "facts": facts[:6]}


def _quoted(value) -> str:
    """A setting's value on one line, text in quotes, so it reads as a value."""
    said = json.dumps(value, ensure_ascii=False)
    return said if len(said) <= 60 else said[:60] + "…"


def plan_diff(old: list[dict], new: list[dict], old_ceiling, new_ceiling) -> list[str]:
    """What changed between two plans, as lines for a card."""
    lines = []
    if Decimal(old_ceiling) != Decimal(new_ceiling):
        lines.append(f"ceiling {_budget(old_ceiling)} -> {_budget(new_ceiling)}")
    before = {x["lot_id"]: x for x in old}
    after = {x["lot_id"]: x for x in new}
    old_by_order = {x["order_id"]: x for x in old if x["lot_id"] not in after}
    changed = 0
    for lot_id, x in after.items():
        if lot_id in before:
            if before[lot_id]["mode"] != x["mode"]:
                lines.append(f"{x['order'][:40]}: sent as {before[lot_id]['mode']} -> {x['mode']}")
            for name in DELIVERY:
                was, now = before[lot_id]["delivery"][name], x["delivery"][name]
                if was != now:
                    lines.append(f"{x['order'][:40]}: {name} {was} -> {now}")
            if before[lot_id]["allocation_usd"] != x["allocation_usd"]:
                lines.append(f"{x['order'][:40]}: allocation "
                             f"{_budget(before[lot_id]['allocation_usd'])} -> "
                             f"{_budget(x['allocation_usd'])}")  # fmt: skip
            continue
        prior = old_by_order.pop(x["order_id"], None)
        if prior is None:
            lines.append(f"added: {x['order'][:50]} ({x['n_items']} items)")
            continue
        changed += 1
        parts = []
        if prior["n_items"] != x["n_items"]:
            parts.append(f"items {prior['n_items']} -> {x['n_items']}")
        for key in sorted(set(prior["params"]) | set(x["params"])):
            if prior["params"].get(key) != x["params"].get(key):
                parts.append(f"{key} {_quoted(prior['params'].get(key))} -> "
                             f"{_quoted(x['params'].get(key))}")  # fmt: skip
        if prior["allocation_usd"] != x["allocation_usd"]:
            parts.append(f"allocation {_budget(prior['allocation_usd'])} -> "
                         f"{_budget(x['allocation_usd'])}")  # fmt: skip
        lines.append(f"changed: {x['order'][:40]}: {', '.join(parts) or 'different requests'}")
    lines += [f"removed: {x['order'][:50]}" for x in old_by_order.values()]
    unchanged = sum(1 for lot_id in after if lot_id in before)
    lines.insert(0, f"{changed} changed, {unchanged} unchanged, of {len(after)} lots")
    return lines


def _history(conn: psycopg.Connection, plan_id: int, lot_ids: list[int]) -> list[str]:
    rows = conn.execute(
        "SELECT r.status, count(DISTINCT pl.lot_id), max(r.decided_at) FROM approval_request r "
        "JOIN plan_lot pl ON pl.plan_id = r.plan_id WHERE r.plan_id <> %s "
        "AND pl.lot_id = ANY(%s) AND r.status IN ('approved', 'denied') GROUP BY 1 ORDER BY 1",
        (plan_id, lot_ids),
    ).fetchall()
    return [f"{n} of these {len(lot_ids)} lots were in a plan {status} earlier "
            f"(last {when:%Y-%m-%d %H:%M} UTC)" for status, n, when in rows]  # fmt: skip


def _requester_lines(requester: dict) -> list[dict]:
    trust = {"token": "verified", "client": "client", "model": "claimed", "agent": "claimed"}
    return [{"label": key, "value": str(requester[key])[:120], "trust": level}
            for key, level in trust.items() if requester.get(key)]  # fmt: skip


def build_plan_card(conn: psycopg.Connection, plan_id: int, request_id: str,
                    expires_at: datetime, summarise: bool = False,
                    routes: dict | None = None) -> tuple[dict, list[dict], dict]:  # fmt: skip
    """The ask for a plan, sections that overflow into the thread, and the numbers shown.

    `summarise` puts every lot in the thread even when there are few of them."""
    plan = conn.execute(
        "SELECT p.content_hash, p.ceiling_usd, p.funding_source, p.requester, p.note, "
        "p.supersedes_id, j.slug FROM plan p JOIN project j ON j.id = p.project_id "
        "WHERE p.id = %s",
        (plan_id,),
    ).fetchone()
    digest, ceiling, funding, requester, note, supersedes_id, project = plan
    lots = _plan_lots(conn, plan_id)
    total = sum(x["allocation_usd"] for x in lots)
    orders = {x["order_id"] for x in lots}
    head = [
        _fact(project, "Project", "id"),
        _fact(f"{len(lots)} in {len(orders)} orders", "Lots"),
        _money_fact(ceiling, "Ceiling", f"allocations {_budget(total)}"),
    ]
    own = [x for x in lots if x.get("token_limit") is not None]
    if own:
        # The hardware costs by the hour whatever is sent. The rate is advice, not a limit.
        rates = sorted({f"${e['hourly_usd']:.2f}/hour on {e['name']}" for e in
                        (x.get("endpoint") for x in own) if e and e["hourly_usd"] is not None})  # fmt: skip
        waiting = sum(1 for x in own if not x.get("endpoint"))
        rate = "; ".join(rates) or "no hourly rate on record"
        if waiting:
            rate += f"; {waiting} with no server registered yet"
        head.append(_fact(
            f"{len(own)} lot(s), {sum(x['request_limit'] for x in own):,} requests, "
            f"{sum(x['token_limit'] for x in own):,} output tokens"[:80],
            "Own hardware", note=f"limits, not dollars. Advisory: {rate}"[:120]))  # fmt: skip
    kept = [x for x in lots if x.get("capture_store")]
    if kept:
        from belt import captures

        tops = sorted({(x["estimate"].get("capture") or {}).get("top_logprobs", 0) for x in kept})
        where = sorted({x["capture_store"] for x in kept})
        head.append(_fact(
            f"up to {captures.human(sum(x['storage_limit'] for x in kept))} in "
            f"{' and '.join('the database' if w == 'database' else 'files' for w in where)}"[:80],
            "Stored captures",
            note=(f"{len(kept)} lot(s) keep log probabilities or token ids; alternatives per "
                  f"token: {', '.join(map(str, tops))}")[:120]))  # fmt: skip
    estimates = [x["estimate"] or {} for x in lots]
    priced = [e for e in estimates if e.get("priced")]
    if priced:
        worst = sum(Decimal(e["worst_usd"]) for e in priced)
        expected = sum(Decimal(e.get("expected_usd") or e["typical_usd"]) for e in priced)
        unpriced = len(lots) - len(priced)
        head.append(_money_fact(worst, "Worst case",
                                f"belt's estimate; {unpriced} lots have no price on record"
                                if unpriced else "belt's estimate, at full price"))  # fmt: skip
        head.append(_money_fact(expected, "Expected"))
    else:
        head.append(_fact("none on record", "Prices",
                          note="allocations are the requester's figures"))  # fmt: skip
    modes = sorted({x["mode"] for x in lots})
    if modes != ["sync"]:
        counts = ", ".join(f"{sum(1 for x in lots if x['mode'] == m)} {m}" for m in modes)
        head.append(_fact(counts, "Sent as", note="flex and batch assumed at half price"))
    # How it is sent: always shown, and always says whether anything was changed.
    changed = [x for x in lots if x["delivery"] != DELIVERY_DEFAULTS]
    same = all(x["delivery"] == lots[0]["delivery"] for x in lots)
    if not changed:
        head.append(_fact(", ".join(delivery_words(DELIVERY_DEFAULTS))[:80], "Sending",
                          note="belt's defaults"))  # fmt: skip
    elif same:
        differs = "; ".join(
            f"{w} (default {DELIVERY_DEFAULTS[n]})"
            for n, w in zip(
                [n for n in DELIVERY if lots[0]["delivery"][n] != DELIVERY_DEFAULTS[n]],
                delivery_words(lots[0]["delivery"], only_changed=True),
                strict=True,
            )
        )
        head.append(_fact(", ".join(delivery_words(lots[0]["delivery"]))[:80], "Sending",
                          note=f"CHANGED: {differs}"[:120]))  # fmt: skip
    else:
        head.append(_fact(", ".join(delivery_words(DELIVERY_DEFAULTS))[:80], "Sending",
                          note=f"CHANGED for {len(changed)} of {len(lots)} lots; "
                               "marked on each lot"))  # fmt: skip
    if routes:  # what OpenRouter's listing said, moments ago, about who serves these
        if routes["warnings"]:
            head.append(_fact(f"{len(routes['warnings'])} warning(s)", "Routes",
                              note="; ".join(routes["warnings"])))  # fmt: skip
        elif routes["unchecked"]:
            head.append(_fact("not checked", "Routes", note=routes["unchecked"]))
        elif routes["checked"]:
            head.append(_fact("all served as pinned", "Routes",
                              note="per OpenRouter's listing just now"))  # fmt: skip
        # Precision, where the listing states it. It is not always stated.
        stated = sorted({p for r in routes.get("seen", {}).values() for p in r["precision"]})
        silent = [r for r in routes.get("seen", {}).values()
                  if r["some_not_stated"] or not r["precision"]]  # fmt: skip
        if stated or silent:
            some = None
            if stated and silent:
                some = f"not stated for {len(silent)} of {len(routes['seen'])} lots"
            head.append(_fact(", ".join(stated) or "not stated by the listing", "Precision",
                              note=some))  # fmt: skip
    answered = sum(e.get("already_answered", 0) for e in estimates)
    if answered:
        head.append(_fact(f"{answered:,} requests", "Already answered", note="not sent again"))
    if funding:
        head.append(_fact(funding, "Funding", "id", "as the requester put it"))
    holds = sum(1 for x in lots if x["hold_after"])
    if holds:
        head.append(_fact(f"after {holds} lot(s) seal", "Stops for a look"))
    prefix, suffix = shared_name([x["order"] for x in lots])
    if prefix or suffix:
        head.append(_fact(f"{prefix}…{suffix}"[:80], "All named", "id"))
    in_thread = lots if summarise or len(lots) > CARD_LOT_LINES else []
    if in_thread:
        by_model: dict[str, list] = {}
        for x in lots:
            by_model.setdefault(x["model"], []).append(x["allocation_usd"])
        ranked = sorted(by_model.items(), key=lambda kv: (-sum(kv[1]), kv[0]))
        listing = [{"title": model[:80], "facts": [
            _fact(f"{len(v)} lot{'s' if len(v) > 1 else ''}"), _money_fact(sum(v)),
        ]} for model, v in ranked[:CARD_MODEL_LINES]]  # fmt: skip
        if len(ranked) > CARD_MODEL_LINES:
            more = ranked[CARD_MODEL_LINES:]
            listing.append({"title": f"and {len(more)} more models", "facts": [
                _money_fact(sum(sum(v) for _, v in more))]})  # fmt: skip
        lots_title = f"{len(lots)} lots across {len(by_model)} models (each listed in the thread)"
    else:
        listing = [_lot_row(x, prefix, suffix) for x in lots]
        lots_title = "Lots"
    sections = [
        {"provenance": "computed", "title": "Plan", "facts": head},
        {"provenance": "computed", "title": lots_title, "rows": listing},
    ]
    if supersedes_id:
        old_ceiling = conn.execute(
            "SELECT ceiling_usd FROM plan WHERE id = %s", (supersedes_id,)
        ).fetchone()[0]
        diff = plan_diff(_plan_lots(conn, supersedes_id), lots, old_ceiling, ceiling)
        sections.insert(1, {"provenance": "computed", "title": f"Changes since plan {supersedes_id}",
                            "text": "\n".join(diff[:15])})  # fmt: skip
    history = _history(conn, plan_id, [x["lot_id"] for x in lots])
    if history:
        sections.append({"provenance": "computed", "title": "Earlier decisions",
                         "text": "\n".join(history)})  # fmt: skip
    sections.append({"provenance": "computed", "title": "If ignored",
                     "text": "Nothing runs. Unanswered means no."})  # fmt: skip

    why = []
    protocols = {(x["protocol"], x["label"], x["registered_at"]) for x in lots}
    if all(registered for _, _, registered in protocols):
        why.append({"provenance": "ratified", "text": "; ".join(
            f"protocol {slug} ({label}), registered {registered:%Y-%m-%d}"
            for slug, label, registered in sorted(protocols))})  # fmt: skip
    if note:
        why.append({"provenance": "fresh", "text": note})
    if not why:
        raise NotAllowed(
            "Every ask carries a why. These lots are not under a registered protocol, so "
            "create the plan with a note saying what this is for."
        )
    title = f"Plan {plan_id}: {len(lots)} lots, up to {_money(ceiling)}"
    if supersedes_id:
        title += f" (replaces plan {supersedes_id})"
    ask = {
        "request_id": request_id,
        "content_hash": digest,
        "title": title[:100],
        "requester": _requester_lines(requester),
        "sections": sections,
        "why": why,
        "buttons": [{**APPROVE, "label": f"Approve up to {_money(ceiling)}"}, DENY],
        "expires_at": expires_at.isoformat(),
    }
    # Past the tipping point every lot goes under the card, in the same ask: the hash
    # covers them too.
    overflow = [{"provenance": "computed", "place": "thread",
                 "title": f"Lots {i + 1}-{min(i + 60, len(in_thread))}",
                 "rows": [_lot_row(x, prefix, suffix) for x in in_thread[i:i + 60]]}
                for i in range(0, len(in_thread), 60)]  # fmt: skip
    ask["sections"] += overflow
    numbers = {"ceiling_usd": str(ceiling), "allocations_usd": str(total), "lots": len(lots),
               "orders": len(orders)}  # fmt: skip
    return ask, overflow, numbers


# ---- asking --------------------------------------------------------------------------------


def _mark_superseded(conn: psycopg.Connection, bot: Bot, old_plan: int, by: str) -> None:
    """The old plan and its live requests stop counting; their cards say so."""
    rows = conn.execute(
        "UPDATE approval_request SET status = 'superseded', superseded_by = %s "
        "WHERE plan_id = %s AND status IN ('pending', 'approved') "
        "RETURNING id, content_hash, channel_id, message_id",
        (by, old_plan),
    ).fetchall()
    conn.execute(
        "UPDATE plan SET status = 'superseded' WHERE id = %s AND status NOT IN "
        "('denied', 'cancelled', 'expired', 'completed')",
        (old_plan,),
    )
    conn.commit()
    for request_id, digest, channel_id, message_id in rows:
        if message_id:
            outbox.owe_status(conn, request_id, "superseded", "neutral",
                              f"Replaced by request {by}.")  # fmt: skip
    conn.commit()
    deliver_owed(conn, bot)


def deliver_owed(conn: psycopg.Connection, bot: Bot | None,
                 now: datetime | None = None) -> dict:  # fmt: skip
    """Send whatever is owed to the approval channel: footers, notices, pause questions.
    Never raises for the bot being down; what cannot be sent stays owed."""
    if bot is None:
        return {"failed": "the approval bot is not configured"}
    from belt import checkpoints

    done = outbox.deliver(conn, bot, now)
    if not done["failed"]:
        done.update(checkpoints.deliver_questions(conn, bot))
    return done


def request_approval(
    conn: psycopg.Connection,
    bot: Bot,
    plan_id: int,
    *,
    trigger: str = "job_start",
    expires_in: timedelta = DEFAULT_EXPIRY,
    now: datetime | None = None,
    route_check=None,
) -> str:
    """Post the plan's card and record the pending request. Returns the request id.

    `route_check(conn, plan_id)` (belt.routes.check_plan) looks up whether each lot's
    route is served. A lot that cannot be served is refused here, before anyone is asked."""
    row = conn.execute(
        "SELECT project_id, status, supersedes_id, requester FROM plan WHERE id = %s", (plan_id,)
    ).fetchone()
    if row is None:
        raise NotAllowed(f"There is no plan {plan_id}.")
    project_id, status, supersedes_id, requester = row
    if status != "draft":
        raise NotAllowed(
            f"Plan {plan_id} is {status}, not a draft. A plan is asked about once. To ask for "
            "the same again after it lapsed or was refused, or to change what is approved, "
            "create a new plan (with supersedes if this one is still live)."
        )
    routes = route_check(conn, plan_id) if route_check else None
    if routes and routes["blocking"]:
        raise NotAllowed(
            f"Plan {plan_id} was not sent for approval, because part of it cannot be "
            "served: " + " ".join(routes["blocking"][:5])
        )
    for lot_id, route in (routes or {}).get("seen", {}).items():
        conn.execute("UPDATE plan_lot SET route_seen = %s WHERE plan_id = %s AND lot_id = %s",
                     (json.dumps(route), plan_id, lot_id))  # fmt: skip
    request_id = f"p{plan_id}-{uuid.uuid4().hex[:12]}"
    expires_at = (now or datetime.now(UTC)) + expires_in
    ask, overflow, numbers = build_plan_card(conn, plan_id, request_id, expires_at,
                                             routes=routes)  # fmt: skip
    if not overflow:
        # A dozen long-named lots may not fit on a card. Ask the bot how long this one is,
        # and fall back to the summary layout if it would be refused. A bot that cannot
        # be reached is found out by the post itself.
        try:
            bot.preview_ask(ask)
        except BotError as error:
            if error.status == 422:
                ask, overflow, numbers = build_plan_card(
                    conn, plan_id, request_id, expires_at, summarise=True, routes=routes
                )
    if supersedes_id:
        # Post the new version under the card it replaces, when that card is known.
        prior = conn.execute(
            "SELECT message_id FROM approval_request WHERE plan_id = %s AND kind = 'plan' "
            "AND message_id IS NOT NULL ORDER BY requested_at DESC LIMIT 1",
            (supersedes_id,),
        ).fetchone()
        if prior:
            ask["reply_to"] = prior[0]
    conn.execute(
        "INSERT INTO approval_request (id, project_id, kind, trigger, plan_id, content_hash, "
        "numbers, rendered, requester, expires_at) "
        "VALUES (%s, %s, 'plan', %s, %s, %s, %s, %s, %s, %s)",
        (request_id, project_id, trigger, plan_id, ask["content_hash"], json.dumps(numbers),
         json.dumps(ask), json.dumps(requester), expires_at),
    )  # fmt: skip
    conn.execute("UPDATE plan SET status = 'pending' WHERE id = %s", (plan_id,))
    conn.commit()
    _post(conn, bot, request_id, ask, overflow, undo_plan=plan_id)
    if supersedes_id:
        _mark_superseded(conn, bot, supersedes_id, request_id)
    return request_id


def _post(conn, bot: Bot, request_id: str, ask: dict, overflow: list[dict],
          undo_plan: int | None = None) -> None:  # fmt: skip
    try:
        posted = bot.post_ask(ask)
    except BotError as error:
        # Nobody saw a card, so nobody can answer it. Leave no pending request behind.
        conn.execute(
            "UPDATE approval_request SET status = 'cancelled', note = %s WHERE id = %s",
            (f"not posted: {error}", request_id),
        )
        if undo_plan is not None:
            conn.execute("UPDATE plan SET status = 'draft' WHERE id = %s", (undo_plan,))
        conn.commit()
        raise
    conn.execute(
        "UPDATE approval_request SET channel_id = %s, message_id = %s, thread_id = %s "
        "WHERE id = %s",
        (posted["channel_id"], posted["message_id"], posted.get("thread_id"), request_id),
    )
    conn.commit()


def request_registration(
    conn: psycopg.Connection,
    bot: Bot,
    protocol_id: int,
    label: str,
    *,
    requester: dict | None = None,
    note: str | None = None,
    expires_in: timedelta = DEFAULT_EXPIRY,
    now: datetime | None = None,
) -> str:
    """Ask to register a protocol under a label (scratch, pilot or main)."""
    if label not in ("scratch", "pilot", "main"):
        raise NotAllowed("A protocol is registered as scratch, pilot or main.")
    row = conn.execute(
        "SELECT p.project_id, p.slug, p.label, p.spec, p.registered_at, j.slug FROM protocol p "
        "JOIN project j ON j.id = p.project_id WHERE p.id = %s",
        (protocol_id,),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"There is no protocol {protocol_id}.")
    project_id, slug, current, spec, registered_at, project = row
    if registered_at is not None:
        raise NotAllowed(
            f"Protocol {slug} was registered on {registered_at:%Y-%m-%d} as {current}. A "
            "registered protocol does not change; propose an amended protocol instead."
        )
    if conn.execute(
        "SELECT 1 FROM approval_request WHERE protocol_id = %s AND status = 'pending'",
        (protocol_id,),
    ).fetchone():
        raise NotAllowed(f"Protocol {slug} already has a registration request waiting.")
    digest = hashlib.sha256(
        json.dumps({"slug": slug, "label": label, "spec": spec}, sort_keys=True).encode()
    ).hexdigest()
    request_id = f"r{protocol_id}-{uuid.uuid4().hex[:12]}"
    expires_at = (now or datetime.now(UTC)) + expires_in
    clauses = (spec or {}).get("recovery") or []
    summary = [
        _fact(slug, "Protocol", "id"), _fact(project, "Project", "id"),
        _fact(label, "Register as"),
        _fact(digest[:HASH_PREFIX], "Hash", "id", "match this to the one in your conversation"),
        _fact(str(len(clauses)), "Recovery clauses",
              note=None if clauses else "no patches, no resampling; asks on everything"),
    ]  # fmt: skip
    sections = [
        {"provenance": "computed", "title": "Registration", "facts": summary},
        {
            "provenance": "computed",
            "title": "If ignored",
            "text": "The protocol stays unregistered. Unanswered means no.",
        },
    ]
    if spec:
        # The full text goes under the card. The hash above covers it.
        sections.insert(1, {"provenance": "fresh", "title": "Protocol as drafted",
                            "place": "thread",
                            "text": json.dumps(spec, indent=1, sort_keys=True)})  # fmt: skip
    ask = {
        "request_id": request_id, "content_hash": digest,
        "title": f"Register protocol {slug} as {label}"[:100],
        "requester": _requester_lines(requester or {}), "sections": sections,
        "why": [{"provenance": "fresh", "text": note or f"Registration of {slug} was requested."}],
        "buttons": [{**APPROVE, "label": f"Register as {label}"}, DENY],
        "expires_at": expires_at.isoformat(),
    }  # fmt: skip
    conn.execute(
        "INSERT INTO approval_request (id, project_id, kind, trigger, protocol_id, content_hash, "
        "numbers, rendered, requester, expires_at) "
        "VALUES (%s, %s, 'registration', 'protocol_registration', %s, %s, %s, %s, %s, %s)",
        (request_id, project_id, protocol_id, digest, json.dumps({"label": label}),
         json.dumps(ask), json.dumps(requester or {}), expires_at),
    )  # fmt: skip
    conn.execute("UPDATE protocol SET proposed_label = %s, content_hash = %s WHERE id = %s",
                 (label, digest, protocol_id))  # fmt: skip
    conn.commit()
    _post(conn, bot, request_id, ask, [])
    return request_id


# ---- taps ----------------------------------------------------------------------------------


def _outcome(status: str, tone: str, detail: str | None = None, buttons: list | None = None):
    return {"status": status[:60], "tone": tone, "detail": detail and detail[:300],
            "buttons": buttons}  # fmt: skip


def handle_tap(conn: psycopg.Connection, tap: dict, now: datetime | None = None) -> dict:
    """Apply a tap forwarded by the bot and say what the card should now show.

    This is the only place a request becomes approved.
    """
    now = now or datetime.now(UTC)
    request_id, action = tap["request_id"], tap["action"]

    def done(result: str, outcome: dict) -> dict:
        conn.execute(
            "INSERT INTO approval_tap (request_id, hash_prefix, action, user_id, user_name, "
            "tapped_at, result) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (request_id, tap["hash_prefix"], action, tap["user_id"], tap.get("user_name"),
             tap["tapped_at"], result),
        )  # fmt: skip
        conn.commit()
        return outcome

    row = conn.execute(
        "SELECT kind, status, content_hash, plan_id, protocol_id, expires_at, numbers, "
        "approver_name, decided_at, trigger, lot_id, grant_id FROM approval_request "
        "WHERE id = %s "
        "FOR UPDATE",
        (request_id,),
    ).fetchone()
    if row is None:
        return done("unknown", _outcome("unknown request", "warn",
                                        "belt has no record of this request.", []))  # fmt: skip
    kind, status, digest, plan_id, protocol_id, expires_at, numbers, approver_name = row[:8]
    # Exactly the prefix the buttons carry. Anything shorter would match any content.
    if tap["hash_prefix"] != digest[:HASH_PREFIX]:
        return done("stale", _outcome("stale card", "warn",
                                      "This card shows older content. Nothing was changed.", []))  # fmt: skip

    if kind == "pause":  # belt stopped something and asked; see checkpoints.py
        from belt import checkpoints

        return done(*checkpoints.handle_tap(
            conn, tap, (status, row[9], plan_id, row[10], approver_name), now))  # fmt: skip

    if kind == "correction" and not (status == "pending" and expires_at <= now):
        from belt import corrections

        return done(*corrections.handle_tap(conn, tap, status, numbers, now))

    if kind == "grant" and not (status == "pending" and expires_at <= now):
        from belt import grants

        return done(*grants.handle_tap(conn, tap, status, row[11], numbers, now))

    if status == "pending" and expires_at is not None and expires_at <= now:
        _decide(conn, request_id, "expired", None, None, now)
        _set_target(conn, kind, plan_id, protocol_id, "expired", numbers)
        return done("applied", _outcome("expired", "neutral",
                                        "Not answered in time. Unanswered means no.", []))  # fmt: skip

    if action in ("approve", "deny"):
        if status != "pending":
            # A second tap, or a tap after the fact: show what already happened.
            who = f" by {approver_name}" if approver_name else ""
            return done("repeat", _outcome(status, _tone(status), f"Already {status}{who}.",
                                           _standing(conn, kind, plan_id)))  # fmt: skip
        new = "approved" if action == "approve" else "denied"
        _decide(conn, request_id, new, tap["user_id"], tap.get("user_name"), now,
                amount=numbers.get("ceiling_usd") if new == "approved" else None,
                via=tap.get("via", "discord"))  # fmt: skip
        _set_target(conn, kind, plan_id, protocol_id, new, numbers)
        detail = None
        if new == "approved" and kind == "plan":
            detail = f"Up to ${Decimal(numbers['ceiling_usd']):,.2f}."
        return done("applied", _outcome(new, _tone(new), detail, _standing(conn, kind, plan_id)))

    if action in ("pause_all", "resume") and kind == "plan" and status == "approved":
        current = conn.execute("SELECT status FROM plan WHERE id = %s", (plan_id,)).fetchone()[0]
        want = "paused" if action == "pause_all" else "approved"
        if current in ("approved", "paused"):
            conn.execute("UPDATE plan SET status = %s, pause_note = NULL WHERE id = %s",
                         (want, plan_id))  # fmt: skip
            shown = "paused" if want == "paused" else "approved"
            detail = ("No new requests are sent. Requests already in flight finish."
                      if want == "paused" else "Runs may start again.")  # fmt: skip
            return done("applied" if current != want else "repeat",
                        _outcome(shown, "warn" if want == "paused" else "good", detail,
                                 _standing(conn, kind, plan_id)))  # fmt: skip

    return done("not_allowed", _outcome(status, _tone(status),
                                        f"'{action}' does nothing on a request that is {status}.",
                                        _standing(conn, kind, plan_id)))  # fmt: skip


def _tone(status: str) -> str:
    return {"approved": "good", "denied": "bad", "pending": "pending"}.get(status, "neutral")


def _standing(conn, kind: str, plan_id: int | None) -> list[dict]:
    """Buttons that stay on a decided card: an approved plan keeps a way to stop everything."""
    if kind != "plan":
        return []
    status = conn.execute("SELECT status FROM plan WHERE id = %s", (plan_id,)).fetchone()[0]
    return {"approved": [PAUSE_ALL], "paused": [RESUME]}.get(status, [])


def _decide(conn, request_id, status, user_id, user_name, now, amount=None,
            via="discord") -> None:  # fmt: skip
    conn.execute(
        "UPDATE approval_request SET status = %s, decided_at = %s, decided_via = %s, "
        "approver = %s, approver_name = %s, amount_approved = %s WHERE id = %s",
        (status, now, via if user_id else "expiry", user_id, user_name, amount, request_id),
    )


def _set_target(conn, kind, plan_id, protocol_id, status, numbers) -> None:
    if kind == "correction":  # unanswered: nothing was changed, so nothing to undo
        return
    if kind == "grant":  # only reached when the ask went unanswered
        conn.execute(
            "UPDATE spend_grant SET status = 'expired' WHERE status = 'pending' AND id IN "
            "(SELECT grant_id FROM approval_request WHERE kind = 'grant' AND status = 'expired')"
        )
    elif kind == "plan":
        conn.execute("UPDATE plan SET status = %s WHERE id = %s", (status, plan_id))
    elif status == "approved":
        conn.execute(
            "UPDATE protocol SET label = %s, registered_at = now(), proposed_label = NULL "
            "WHERE id = %s",
            (numbers["label"], protocol_id),
        )
    else:
        conn.execute("UPDATE protocol SET proposed_label = NULL WHERE id = %s", (protocol_id,))


# ---- everything that is not a tap ----------------------------------------------------------


def expire_due(conn: psycopg.Connection, bot: Bot, now: datetime | None = None) -> int:
    """Close pending requests past their expiry. Unanswered means no."""
    now = now or datetime.now(UTC)
    rows = conn.execute(
        "SELECT id, kind, plan_id, protocol_id, content_hash, channel_id, message_id, numbers "
        "FROM approval_request WHERE status = 'pending' AND expires_at <= %s",
        (now,),
    ).fetchall()
    for request_id, kind, plan_id, protocol_id, digest, channel_id, message_id, numbers in rows:
        _decide(conn, request_id, "expired", None, None, now)
        _set_target(conn, kind, plan_id, protocol_id, "expired", numbers)
        outbox.owe_status(conn, request_id, "expired", "neutral",
                          "Not answered in time. Unanswered means no.")  # fmt: skip
        conn.commit()
    if rows:
        deliver_owed(conn, bot)
    return len(rows)


def outstanding(conn: psycopg.Connection, plan_id: int) -> dict:
    """What a stop does not undo: requests already sent and batches at the provider may
    still finish and be billed. The money set aside for them is their worst case."""
    in_flight, batches, set_aside = conn.execute(
        "SELECT count(*) FILTER (WHERE state = 'running'), "
        "count(*) FILTER (WHERE state = 'submitted'), "
        "COALESCE(sum(reserved_usd), 0)::numeric(14, 6) "
        "FROM run WHERE plan_id = %s AND state IN ('running', 'submitted')",
        (plan_id,),
    ).fetchone()
    return {"runs_sending": in_flight, "batches_at_the_provider": batches,
            "worst_case_still_to_come_usd": str(set_aside)}  # fmt: skip


def cancel_plan(conn: psycopg.Connection, bot: Bot | None, plan_id: int, reason: str,
                requester: dict | None = None) -> dict:  # fmt: skip
    """Stop a plan. Agents may do this, and every cancel is posted where approvals are.

    The stop takes effect here, in the database, and does not wait for the approval bot
    or need it: the notice and the card's new footer are recorded as owed in the same
    transaction and delivered when the bot can be reached. Returns what is still
    outstanding."""
    row = conn.execute(
        "SELECT status, content_hash FROM plan WHERE id = %s FOR UPDATE", (plan_id,)
    ).fetchone()
    if row is None:
        conn.rollback()
        raise NotAllowed(f"There is no plan {plan_id}.")
    if row[0] in ("cancelled", "denied", "expired", "superseded", "completed"):
        conn.rollback()
        raise NotAllowed(f"Plan {plan_id} is already {row[0]}.")
    requests = conn.execute(
        "UPDATE approval_request SET status = 'cancelled', note = %s WHERE plan_id = %s "
        "AND status IN ('pending', 'approved') RETURNING id, message_id",
        (reason, plan_id),
    ).fetchall()
    conn.execute("UPDATE plan SET status = 'cancelled' WHERE id = %s", (plan_id,))
    for request_id, _ in requests:
        outbox.owe_status(conn, request_id, "cancelled", "neutral",
                          "Cancelled; see the notice below.")  # fmt: skip
    left = outstanding(conn, plan_id)
    effect = "No further requests are sent under this plan."
    if left["runs_sending"] or left["batches_at_the_provider"]:
        effect += (f" Already sent and not recalled: {left['runs_sending']} run(s) finishing "
                   f"their requests in flight and {left['batches_at_the_provider']} batch(es) "
                   f"at the provider, at most {_money(left['worst_case_still_to_come_usd'])} "
                   "more.")  # fmt: skip
    under = next((m for _, m in reversed(requests) if m), None)
    outbox.owe_notice(conn, plan_id, {
        **({"reply_to": under} if under else {}),
        "request_id": f"c{plan_id}-{uuid.uuid4().hex[:12]}", "content_hash": row[1],
        "title": f"Plan {plan_id} cancelled", "status": "cancelled", "tone": "neutral",
        "requester": _requester_lines(requester or {}),
        "sections": [{"provenance": "computed", "title": "Effect", "text": effect}],
        "why": [{"provenance": "fresh", "text": reason}],
    })  # fmt: skip
    conn.commit()  # the stop, and the record of what is owed, together
    deliver_owed(conn, bot)
    return left


def pause_everything(conn: psycopg.Connection, bot: Bot | None, reason: str) -> list[int]:
    """Pause every approved plan, as a Pause all tap on each would, and end every live
    grant, so that nothing new starts under one. For when Discord or the approval bot is
    not there to tap. A paused plan resumes only by its Resume button; a grant that was
    ended has to be asked for again."""
    from belt import grants

    grants.end_all(conn, reason)
    plans = [r[0] for r in conn.execute(
        "UPDATE plan SET status = 'paused', pause_note = NULL WHERE status = 'approved' "
        "RETURNING id")]  # fmt: skip
    for plan_id in plans:
        card = conn.execute(
            "SELECT id FROM approval_request WHERE plan_id = %s AND kind = 'plan' "
            "AND status = 'approved' ORDER BY requested_at DESC LIMIT 1",
            (plan_id,),
        ).fetchone()
        if card:
            outbox.owe_status(conn, card[0], "paused", "warn",
                              f"Paused from the command line: {reason}"[:300], [RESUME])  # fmt: skip
    conn.commit()
    deliver_owed(conn, bot)
    return plans


def lot_spend(conn: psycopg.Connection, lot_id: int, plan_id: int) -> Decimal:
    """What runs of this lot have cost under this plan."""
    value = conn.execute(
        "SELECT COALESCE(sum(cost_now(x)), 0) FROM run r JOIN response x ON x.run_id = r.id "
        "WHERE r.lot_id = %s AND r.plan_id = %s",
        (lot_id, plan_id),
    ).fetchone()[0]
    return Decimal(str(value))


def start_refusal(conn, plan_id: int, lot_id: int, plan_status: str, lot_state: str,
                  pause_note: str | None) -> str | None:  # fmt: skip
    """Why a lot under a live plan may not send right now, or None. Each of these is
    undone only by a person's tap."""
    from belt import checkpoints

    if plan_status == "paused" and pause_note:
        return (f"Plan {plan_id} is holding for a look: {pause_note} It continues when a "
                "person taps Continue on that question.")  # fmt: skip
    if plan_status != "approved":
        return f"Plan {plan_id} is {plan_status}. It resumes when its Resume button is tapped."
    if lot_state == "paused":
        return (f"Lot {lot_id} is paused under plan {plan_id} after repeated failures. A person "
                "decides whether it resumes; if no question is posted, ask for it again "
                f"(POST /lots/{lot_id}/ask-again).")  # fmt: skip
    if lot_state == "halted":
        return (f"Lot {lot_id} was halted under plan {plan_id}. Sending it again needs a new "
                "plan and a new approval.")  # fmt: skip
    waiting = checkpoints.waiting_on(conn, plan_id, lot_id)
    if waiting:
        return (f"Lot {lot_id} waits for {len(waiting)} lot(s) in plan {plan_id} to seal first: "
                f"{', '.join(waiting[:5])}. A lot seals when every item in it has an answer.")  # fmt: skip
    return None


def may_start(conn: psycopg.Connection, lot_id: int, next_cost_usd=0) -> tuple[bool, str]:
    """May a run of this lot send requests now? The reason is written for an agent."""
    rows = conn.execute(
        "SELECT p.id, p.status, pl.allocation_usd, p.ceiling_usd, pl.state, p.pause_note "
        "FROM plan_lot pl JOIN plan p ON p.id = pl.plan_id WHERE pl.lot_id = %s "
        "ORDER BY p.id DESC",
        (lot_id,),
    ).fetchall()
    if not rows:
        return False, (f"Lot {lot_id} is not in any plan. Create a plan that lists it and "
                       "request approval.")  # fmt: skip
    live = [r for r in rows if r[1] in ("approved", "paused")]
    if not live and rows[0][1] == "completed":
        return False, (f"Plan {rows[0][0]} is completed: nothing was left to send under it. "
                       f"Sending lot {lot_id} again needs a new plan and a new approval.")  # fmt: skip
    if not live:
        states = ", ".join(f"plan {r[0]} is {r[1]}" for r in rows[:3])
        return False, (f"No approved plan covers lot {lot_id} ({states}). Only a person can "
                       "approve a plan; the request is waiting or was refused.")  # fmt: skip
    plan_id, status, allocation, ceiling, lot_state, pause_note = live[0]
    refusal = start_refusal(conn, plan_id, lot_id, status, lot_state, pause_note)
    if refusal:
        return False, refusal
    spent = lot_spend(conn, lot_id, plan_id)
    # Money set aside for requests already sent (a batch at the provider, say) is as
    # good as spent until the answers are in.
    set_aside = conn.execute(
        "SELECT COALESCE(sum(reserved_usd), 0) FROM run WHERE lot_id = %s AND plan_id = %s",
        (lot_id, plan_id),
    ).fetchone()[0]
    if spent + set_aside + Decimal(str(next_cost_usd)) > allocation:
        return False, (
            f"Lot {lot_id} has spent {_spent(spent)} of its {_budget(allocation)} allocation in "
            f"plan {plan_id}; the next step would pass it. This needs a budget checkpoint: "
            "create a superseding plan with a larger allocation and request approval."
        )
    plan_spent = conn.execute(
        "SELECT COALESCE(sum(cost_now(x)), 0) FROM run r JOIN response x ON x.run_id = r.id "
        "WHERE r.plan_id = %s",
        (plan_id,),
    ).fetchone()[0]
    if Decimal(str(plan_spent)) + Decimal(str(next_cost_usd)) > ceiling:
        return False, f"Plan {plan_id} has reached its ceiling of {_money(ceiling)}."
    return True, f"Covered by plan {plan_id}."
