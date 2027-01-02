"""Creating new work: a project, a protocol draft, and a lot of requests under an order.

Nothing here sends anything or asks anybody. A lot is frozen and hashed when submitted;
sending it needs a plan and a person's approval (approvals.py), then the runner.
"""

from __future__ import annotations

import hashlib
import json
import re

import psycopg

from belt import providers
from belt.approvals import NotAllowed

HASH_SCHEME = "belt-v1"
SLUG = re.compile(r"[a-z0-9][a-z0-9._-]{0,79}")
PARAM = re.compile(r"[a-z][a-z0-9_]{0,63}")
MAX_ITEMS = 200_000
ROLES = ("system", "user", "assistant")


def _sha(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _slug(value, what: str) -> str:
    if not isinstance(value, str) or not SLUG.fullmatch(value):
        raise NotAllowed(f"{what} must be lower-case letters, digits, '.', '_' or '-', "
                         f"at most 80 characters; got {str(value)[:40]!r}.")  # fmt: skip
    return value


def _storable(text: str, what: str) -> None:
    """Postgres cannot hold a NUL, and a lone surrogate is not text. Refuse both here, so
    what is hashed, stored and sent are the same bytes."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise NotAllowed(f"{what} contains half of a character pair (a lone surrogate).") from None
    if "\x00" in text:
        raise NotAllowed(f"{what} contains a NUL character.")


def create_project(conn: psycopg.Connection, slug: str, title: str | None = None) -> int:
    """Projects are made by the owner (from the command line), not by agents."""
    row = conn.execute(
        "INSERT INTO project (slug, title) VALUES (%s, %s) ON CONFLICT (slug) DO UPDATE "
        "SET title = COALESCE(EXCLUDED.title, project.title) RETURNING id",
        (_slug(slug, "A project's name"), title),
    ).fetchone()
    conn.commit()
    return row[0]


def draft_protocol(conn: psycopg.Connection, project: str, slug: str, spec: dict | None = None,
                   role: str = "elicitation") -> int:  # fmt: skip
    """Record a protocol as a draft. It becomes usable when a person registers it."""
    owner = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
    if owner is None:
        raise NotAllowed(f"There is no project called {project!r}.")
    found = conn.execute(
        "SELECT id, label FROM protocol WHERE project_id = %s AND slug = %s", (owner[0], slug)
    ).fetchone()
    if found:
        raise NotAllowed(f"Project {project} already has a protocol called {slug} "
                         f"({found[1]}). A registered protocol is never edited; draft a new one.")  # fmt: skip
    body = json.dumps(spec or {}, ensure_ascii=False)
    _storable(body, "The protocol")
    row = conn.execute(
        "INSERT INTO protocol (project_id, slug, label, role, spec) "
        "VALUES (%s, %s, 'draft', %s, %s) RETURNING id",
        (owner[0], _slug(slug, "A protocol's name"), role, body),
    ).fetchone()
    conn.commit()
    return row[0]


SETUP_KEYS = ("api_provider", "model", "inference_provider", "precision", "backend",
              "weights_revision", "reasoning", "sampling", "api_version")  # fmt: skip
ITEM_KEYS = ("item_key", "messages", "prompt", "sample_index", "seed", "condition")


def _only(given: dict, known: tuple, what: str) -> None:
    """Refuse a key belt does not know. Dropping it would leave a misspelt setting doing
    nothing, with nothing said."""
    unknown = sorted(str(k)[:40] for k in given if k not in known)
    if unknown:
        raise NotAllowed(f"{what} has {', '.join(repr(k) for k in unknown)}, which belt does "
                         f"not know. It takes: {', '.join(known)}.")  # fmt: skip


def _setup(conn: psycopg.Connection, setup: dict) -> tuple[int, str]:
    _only(setup, SETUP_KEYS, "The setup")
    provider = providers.get(setup.get("api_provider"))
    if provider is None:
        raise NotAllowed(f"api_provider must be one of {', '.join(providers.BY_NAME)}; those "
                         "are the ones belt can send to so far.")  # fmt: skip
    model = setup.get("model")
    if not isinstance(model, str) or not 0 < len(model) <= 200:
        raise NotAllowed("A setup needs 'model': the model's id as the route spells it.")
    sampling = setup.get("sampling") or {}
    if not isinstance(sampling, dict):
        raise NotAllowed("'sampling' is an object.")
    try:
        added = provider.check_setup({**setup, "sampling": sampling})
    except ValueError as error:
        raise NotAllowed(str(error)) from error
    # Same fields, same order of meaning, as the importer's setups, so the same setup
    # imported and submitted is one row.
    spec = {
        "route_model_id": model, "api_provider": setup["api_provider"],
        "inference_provider": setup.get("inference_provider"),
        "reasoning": setup.get("reasoning"), "sampling": sampling,
    }  # fmt: skip
    if setup.get("precision"):
        spec["precision"] = setup["precision"]
    if added.get("backend"):
        spec["backend"] = added["backend"]  # Anthropic: the API version. vLLM: its version
    if added.get("weights_revision"):
        spec["weights_revision"] = added["weights_revision"]
    digest = _sha(spec)
    _storable(json.dumps(spec, ensure_ascii=False), "The setup")
    row = conn.execute(
        "INSERT INTO setup (content_hash, route_model_id, api_provider, inference_provider, "
        "precision, reasoning, sampling, backend, weights_revision) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (content_hash) DO UPDATE SET content_hash = EXCLUDED.content_hash "
        "RETURNING id",
        (digest, model, setup["api_provider"], spec["inference_provider"],
         setup.get("precision"),
         None if spec["reasoning"] is None else json.dumps(spec["reasoning"]),
         json.dumps(sampling), added.get("backend"), added.get("weights_revision")),
    ).fetchone()  # fmt: skip
    return row[0], digest


def _messages(item: dict, where: str) -> list[dict]:
    messages = item.get("messages")
    if not isinstance(messages, list) or not messages:
        raise NotAllowed(f"{where} needs 'messages': a list with at least one message.")
    for m in messages:
        if (not isinstance(m, dict) or m.get("role") not in ROLES
                or not isinstance(m.get("content"), str) or set(m) - {"role", "content"}):  # fmt: skip
            raise NotAllowed(f"{where}: each message is {{'role': one of {', '.join(ROLES)}, "
                             "'content': text}} and nothing else.")  # fmt: skip
        _storable(m["content"], where)
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def seed_for(seed_base: int, item_key: str, sample_index: int) -> int:
    """The seed belt draws for one request of a lot that gave a base.

    Each item gets a starting number from the base and its key, and its samples count up
    from there. So two samples of one item never share a seed, the same lot drawn again
    from the same base gets the same seeds, and a seed fits in 31 bits, which every
    server takes. Two different items may land on the same seed; that does no harm, since
    what they ask differs.
    """
    start = int.from_bytes(hashlib.sha256(f"{seed_base}\x00{item_key}".encode()).digest()[:8], "big")
    return (start + sample_index) % 2**31


def _body(item: dict, where: str) -> dict:
    """What is asked: a conversation, or a bare prompt for a model to continue."""
    if "prompt" not in item:
        return {"messages": _messages(item, where)}
    if "messages" in item:
        raise NotAllowed(f"{where} has both 'messages' and 'prompt'. Give one: a conversation, "
                         "or text for a base model to continue.")  # fmt: skip
    prompt = item["prompt"]
    if not isinstance(prompt, str) or not prompt:
        raise NotAllowed(f"{where}: 'prompt' is text, and not empty.")
    _storable(prompt, where)
    return {"prompt": prompt}


def submit_lot(conn: psycopg.Connection, project: str, protocol: str, order: str, setup: dict,
               items: list[dict], params: dict | None = None,
               kind: str = "elicitation", seed_base: int | None = None) -> dict:  # fmt: skip
    """Freeze a set of requests as a lot under an order. Submitting the same content again
    returns the same lot.

    An item is {"item_key", "messages", optional "sample_index", "seed", "condition"}.
    In place of "messages" an item may give "prompt": text sent as it is, with no chat
    template, for a base model to continue. Only a server of the researcher's own takes one.
    `params` are lot-level settings that are not part of the subject, such as max_tokens.
    `seed_base` asks belt to draw every request's seed from that one number (seed_for);
    the items then give none of their own.
    """
    params = dict(params or {})
    provider = providers.get((setup or {}).get("api_provider") if isinstance(setup, dict) else None)
    bad = [k for k in params if provider is not None and k in provider.NOT_SENDABLE]
    if bad:
        raise NotAllowed(f"'params' may not set {', '.join(bad)} for {setup['api_provider']}.")
    if provider is not None:
        try:
            provider.check_params(params)
        except ValueError as error:
            raise NotAllowed(str(error)) from error
    if seed_base is not None:
        if type(seed_base) is not int or not 0 <= seed_base < 2**63:
            raise NotAllowed("'seed_base' is a whole number from 0.")
        if provider is not None and not provider.SEED:
            raise NotAllowed(f"{setup['api_provider']} takes no seed, so a lot for it has no "
                             "seed_base. Leave it out; use sample_index to ask again.")  # fmt: skip
    odd = [str(k)[:40] for k in params if not PARAM.fullmatch(str(k))]
    if odd:
        raise NotAllowed(f"'params' has {', '.join(map(repr, odd))}. A setting's name is lower-case "
                         "letters, digits and '_'.")  # fmt: skip
    limit = params.get("max_tokens")
    if type(limit) is not int or not 0 < limit <= 200_000:
        raise NotAllowed("'params' must set max_tokens (a whole number up to 200,000): it is "
                         "what bounds the cost of each request.")  # fmt: skip
    if not isinstance(items, list) or not 0 < len(items) <= MAX_ITEMS:
        raise NotAllowed(f"A lot has between 1 and {MAX_ITEMS:,} items.")
    row = conn.execute(
        "SELECT p.id, p.label, p.registered_at, j.id FROM protocol p JOIN project j "
        "ON j.id = p.project_id WHERE j.slug = %s AND p.slug = %s",
        (project, protocol),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"Project {project!r} has no protocol called {protocol!r}.")
    protocol_id, label, registered_at, project_id = row
    if label not in ("scratch", "pilot", "main") or registered_at is None:
        raise NotAllowed(f"Protocol {protocol} is {label}, not registered. Only a person can "
                         "register it; request registration and wait.")  # fmt: skip
    _slug(order, "An order's name")
    try:
        setup_id, setup_hash = _setup(conn, setup)
        members, rows, seen = [], [], set()
        for n, item in enumerate(items):
            where = f"Item {n}"
            if not isinstance(item, dict):
                raise NotAllowed(f"{where} is not an object.")
            _only(item, ITEM_KEYS, where)
            key, sample = item.get("item_key"), item.get("sample_index", 0)
            seed = item.get("seed")
            if not isinstance(key, str) or not 0 < len(key) <= 200:
                raise NotAllowed(f"{where} needs an item_key of 1 to 200 characters.")
            _storable(key, where)
            if type(sample) is not int or not 0 <= sample < 100_000:
                raise NotAllowed(f"{where}: sample_index is a whole number from 0.")
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
                raise NotAllowed(f"{where}: seed is a whole number.")
            if seed_base is not None:
                if seed is not None:
                    raise NotAllowed(f"{where} sets a seed, and the lot gives a seed_base. Give "
                                     "one or the other: belt draws the seeds, or you do.")  # fmt: skip
                seed = seed_for(seed_base, key, sample)
            if (key, sample) in seen:
                raise NotAllowed(f"{where} repeats item_key {key!r} with sample_index {sample}. To "
                                 "ask the same thing again, use the next sample_index; for "
                                 "another condition, put the condition in the item_key.")  # fmt: skip
            seen.add((key, sample))
            condition = item.get("condition")
            if condition is not None and (not isinstance(condition, str) or not condition.strip()
                                          or len(condition) > 100 or not condition.isprintable()):  # fmt: skip
                raise NotAllowed(f"{where}: 'condition' is a short label on one line, at most 100 "
                                 "characters.")  # fmt: skip
            body = _body(item, where)
            if seed is not None and not provider.SEED:
                raise NotAllowed(f"{where} sets a seed, and {setup['api_provider']} takes none. Leave it "
                                 "out; use sample_index to ask the same thing again.")  # fmt: skip
            why_not = provider.unsendable(body)
            if why_not:
                raise NotAllowed(f"{where} cannot be sent to {setup['api_provider']}: {why_not}.")
            # sample_index is part of what a request is: asking the same thing a second
            # time on purpose is a second request, not a cache hit.
            digest = _sha({"setup": setup_hash, "params": params, "body": body,
                           "sample_index": sample, "seed": seed})  # fmt: skip
            members.append([key, sample, digest])
            rows.append((digest, sample, seed, body, key, item.get("condition")))
        # The order is part of a lot's identity: the same requests under another order
        # are another lot, with its own place in a plan.
        lot_hash = _sha({"project": project, "protocol": protocol, "order": order,
                         "members": sorted(members), "params": params})  # fmt: skip

        found = conn.execute(
            'SELECT id, setup_id, kind FROM "order" WHERE protocol_id = %s AND slug = %s',
            (protocol_id, order),
        ).fetchone()
        if found and found[1] != setup_id:
            raise NotAllowed(f"Order {order} already exists with a different setup. An order "
                             "is one template with one setup; use a new order name.")  # fmt: skip
        order_id = found[0] if found else conn.execute(
            'INSERT INTO "order" (protocol_id, setup_id, slug, kind) VALUES (%s, %s, %s, %s) '
            "RETURNING id",
            (protocol_id, setup_id, order, kind),
        ).fetchone()[0]  # fmt: skip
        lot = conn.execute(
            "SELECT id FROM lot WHERE order_id = %s AND content_hash = %s", (order_id, lot_hash)
        ).fetchone()
        created = lot is None
        if created:
            lot = conn.execute(
                "INSERT INTO lot (order_id, content_hash, hash_scheme, params, n_items, seed_base) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (order_id, lot_hash, HASH_SCHEME, json.dumps(params), len(rows), seed_base),
            ).fetchone()
            for digest, sample, seed, body, key, condition in rows:
                request_id = conn.execute(
                    "INSERT INTO request (project_id, setup_id, hash_scheme, request_hash, "
                    "sample_index, seed, body) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (project_id, hash_scheme, request_hash) DO UPDATE "
                    "SET request_hash = EXCLUDED.request_hash RETURNING id",
                    (project_id, setup_id, HASH_SCHEME, digest, sample, seed,
                     json.dumps(body, ensure_ascii=False)),
                ).fetchone()[0]  # fmt: skip
                conn.execute(
                    "INSERT INTO lot_item (lot_id, request_id, item_key, sample_index, condition) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (lot[0], request_id, key, sample, condition),
                )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"lot_id": lot[0], "order_id": order_id, "content_hash": lot_hash,
            "n_items": len(rows), "created": created}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    import argparse

    from belt import db

    p = argparse.ArgumentParser(description="Create a project (the owner's job, not an agent's).")
    p.add_argument("slug")
    p.add_argument("--title")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        print(f"project {args.slug} is id {create_project(conn, args.slug, args.title)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
