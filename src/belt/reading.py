"""Looking at what belt holds. Everything here only reads.

Smallest first: counts for a lot, then a sample of its answers, then pages of them. An
item's answer is the newest `ok` response to its request, which is the same rule the
runner uses to decide a request needs no sending.
"""

from __future__ import annotations

from decimal import Decimal

import psycopg

from belt.approvals import NotAllowed

TEXT_SHOWN = 2000
PAGE_MAX = 200


def _project_id(conn: psycopg.Connection, project: str) -> int:
    row = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
    if row is None:
        raise NotAllowed(f"There is no project called {project!r}.")
    return row[0]


def orders(conn: psycopg.Connection, project: str, kind: str | None = None,
           contains: str | None = None, limit: int = 100, offset: int = 0) -> dict:  # fmt: skip
    project_id = _project_id(conn, project)
    where = "p.project_id = %s AND (%s::text IS NULL OR o.kind = %s) " \
            "AND (%s::text IS NULL OR position(lower(%s) in lower(o.slug)) > 0)"  # fmt: skip
    args = (project_id, kind, kind, contains, contains)
    total = conn.execute(
        f'SELECT count(*) FROM "order" o JOIN protocol p ON p.id = o.protocol_id WHERE {where}',
        args,
    ).fetchone()[0]
    rows = conn.execute(
        "SELECT o.id, o.slug, o.kind, p.slug, p.label, s.route_model_id, s.api_provider, "
        "s.inference_provider, s.reasoning, (SELECT array_agg(l.id ORDER BY l.id) FROM lot l "
        'WHERE l.order_id = o.id) FROM "order" o JOIN protocol p ON p.id = o.protocol_id '
        f"JOIN setup s ON s.id = o.setup_id WHERE {where} ORDER BY o.slug LIMIT %s OFFSET %s",
        (*args, min(max(limit, 1), PAGE_MAX), max(offset, 0)),
    ).fetchall()
    keys = ("order_id", "order", "kind", "protocol", "label", "model", "api_provider",
            "inference_provider", "reasoning", "lot_ids")  # fmt: skip
    return {"project": project, "total": total,
            "orders": [dict(zip(keys, r, strict=True)) for r in rows]}  # fmt: skip


def lot(conn: psycopg.Connection, lot_id: int) -> dict:
    row = conn.execute(
        "SELECT l.id, o.slug, o.kind, p.slug, p.label, j.slug, l.content_hash, l.hash_scheme, "
        "l.params, l.n_items, l.sealed_at, l.relation, l.related_lot_id, s.route_model_id, "
        "s.api_provider, s.inference_provider, s.precision, s.reasoning, s.sampling "
        'FROM lot l JOIN "order" o ON o.id = l.order_id JOIN protocol p ON p.id = o.protocol_id '
        "JOIN project j ON j.id = p.project_id JOIN setup s ON s.id = o.setup_id WHERE l.id = %s",
        (lot_id,),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"There is no lot {lot_id}.")
    keys = ("lot_id", "order", "kind", "protocol", "label", "project", "content_hash",
            "hash_scheme", "params", "n_items", "sealed_at", "relation", "related_lot_id")  # fmt: skip
    out = dict(zip(keys, row[:13], strict=True))
    out["setup"] = dict(zip(("model", "api_provider", "inference_provider", "precision",
                             "reasoning", "sampling"), row[13:], strict=True))  # fmt: skip
    runs = conn.execute(
        "SELECT id, plan_id, mode, state, status, started_at, ended_at, cost_usd, note, "
        "legacy->'route_seen' FROM run "
        "WHERE lot_id = %s ORDER BY id",
        (lot_id,),
    ).fetchall()
    run_keys = ("run_id", "plan_id", "mode", "state", "status", "started_at", "ended_at",
                "cost_usd", "note", "route_seen")  # fmt: skip
    out["runs"] = [dict(zip(run_keys, r, strict=True)) for r in runs]
    return out


# One row per item of a lot, with its answer (the newest ok response to its request).
_ITEMS = (
    "FROM lot_item li LEFT JOIN LATERAL (SELECT r.* FROM response r WHERE r.request_id = "
    "li.request_id AND r.status = 'ok' ORDER BY r.id DESC LIMIT 1) a ON true"
)
_ANSWERS = _ITEMS + " WHERE li.lot_id = %s"


def stats(conn: psycopg.Connection, lot_id: int) -> dict:
    """Counts for a lot: how much is answered, how the answers ended, who served them,
    what was flagged, and what every try under this lot's runs cost."""
    lot(conn, lot_id)
    items, answered, shortest, median, longest, tokens_in, tokens_out = conn.execute(
        "SELECT count(*), count(a.id), min(length(a.response_text)), "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY length(a.response_text)), "
        f"max(length(a.response_text)), sum(a.prompt_tokens), sum(a.completion_tokens) {_ANSWERS}",
        (lot_id,),
    ).fetchone()

    def tally(expr: str) -> dict:
        rows = conn.execute(
            f"SELECT COALESCE({expr}, '(none)'), count(*) {_ANSWERS} AND a.id IS NOT NULL "
            "GROUP BY 1 ORDER BY 2 DESC LIMIT 30",
            (lot_id,),
        ).fetchall()
        return dict(rows)

    flags = dict(conn.execute(
        f"SELECT f, count(*) {_ITEMS} CROSS JOIN LATERAL "
        "jsonb_array_elements_text(COALESCE(a.extra->'flags', '[]')) f WHERE li.lot_id = %s "
        "GROUP BY 1 ORDER BY 2 DESC",
        (lot_id,),
    ).fetchall())  # fmt: skip
    tries = conn.execute(
        "SELECT x.status, count(*), COALESCE(sum(x.cost_usd::numeric), 0) FROM run u "
        "JOIN response x ON x.run_id = u.id WHERE u.lot_id = %s GROUP BY 1",
        (lot_id,),
    ).fetchall()
    errors = conn.execute(
        "SELECT left(x.error, 120), count(*) FROM run u JOIN response x ON x.run_id = u.id "
        "WHERE u.lot_id = %s AND x.status = 'error' GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
        (lot_id,),
    ).fetchall()
    return {
        "lot_id": lot_id, "items": items, "answered": answered, "unanswered": items - answered,
        "finish_reasons": tally("a.finish_reason"), "served_by": tally("a.served_by"),
        "served_models": tally("a.served_model"), "flags": flags,
        "answer_chars": {"shortest": shortest, "median": median, "longest": longest},
        "answer_tokens": {"prompt": tokens_in, "completion": tokens_out},
        "tries_under_this_lot": {s: {"n": n, "cost_usd": f"{Decimal(c):.6f}"}
                                 for s, n, c in tries},
        "commonest_errors": [{"error": e, "n": n} for e, n in errors],
    }  # fmt: skip


def answers(conn: psycopg.Connection, lot_id: int, *, limit: int = 20, offset: int = 0,
            sample: bool = False, contains: str | None = None, flag: str | None = None,
            unanswered: bool = False, full: bool = False, reasoning: bool = False) -> dict:  # fmt: skip
    """Items of a lot with their answers. `sample` picks at random (the same picks each
    time for a given lot); otherwise in item order, paged."""
    lot(conn, lot_id)
    limit = min(max(limit, 1), PAGE_MAX)
    where, args = "", [lot_id]
    if unanswered:
        where += " AND a.id IS NULL"
    if contains:
        where += " AND position(lower(%s) in lower(a.response_text)) > 0"
        args.append(contains)
    if flag:
        where += " AND a.extra->'flags' ? %s"
        args.append(flag)
    matching = conn.execute(f"SELECT count(*) {_ANSWERS}{where}", args).fetchone()[0]
    order = "md5(li.id::text)" if sample else "li.id"
    rows = conn.execute(
        "SELECT li.item_key, li.sample_index, li.condition, a.id, a.response_text, "
        "a.reasoning_text, a.finish_reason, a.served_by, a.served_model, a.prompt_tokens, "
        f"a.completion_tokens, a.cost_usd, a.extra->'flags', a.run_id {_ANSWERS}{where} "
        f"ORDER BY {order} LIMIT %s OFFSET %s",
        (*args, limit, max(offset, 0)),
    ).fetchall()

    def cut(text: str | None) -> str | None:
        if text is None or full or len(text) <= TEXT_SHOWN:
            return text
        return text[:TEXT_SHOWN] + f" [... {len(text) - TEXT_SHOWN:,} more characters; full=true]"

    out = []
    for r in rows:
        row = {"item_key": r[0], "sample_index": r[1], "condition": r[2], "response_id": r[3],
               "text": cut(r[4]), "finish_reason": r[6], "served_by": r[7], "served_model": r[8],
               "prompt_tokens": r[9], "completion_tokens": r[10], "cost_usd": r[11],
               "flags": r[12] or [], "run_id": r[13]}  # fmt: skip
        if reasoning:
            row["reasoning"] = cut(r[5])
        elif r[5]:
            row["reasoning_chars"] = len(r[5])
        out.append(row)
    return {"lot_id": lot_id, "matching": matching, "offset": offset, "sample": sample,
            "answers": out}  # fmt: skip


def repeats(conn: psycopg.Connection, lot_id: int, examples: int = 5) -> dict:
    """Where the very same request was answered more than once: how often the answers
    differ. Says how repeatable a setup is, for example a coder at temperature zero."""
    lot(conn, lot_id)
    n_requests, repeated, differing, n_answers = conn.execute(
        "WITH per AS (SELECT r.request_id, count(*) AS n, count(DISTINCT md5(COALESCE("
        "r.response_text, ''))) AS kinds FROM response r WHERE r.status = 'ok' "
        "AND r.request_id IN (SELECT request_id FROM lot_item WHERE lot_id = %s) GROUP BY 1) "
        "SELECT count(*), count(*) FILTER (WHERE n > 1), count(*) FILTER (WHERE kinds > 1), "
        "COALESCE(sum(n) FILTER (WHERE n > 1), 0) FROM per",
        (lot_id,),
    ).fetchone()
    shown = conn.execute(
        "SELECT (SELECT min(li.item_key) FROM lot_item li WHERE li.lot_id = %s "
        "AND li.request_id = r.request_id), array_agg(DISTINCT left(r.response_text, 300)) "
        "FROM response r WHERE r.status = 'ok' AND r.request_id IN (SELECT request_id "
        "FROM lot_item WHERE lot_id = %s) GROUP BY r.request_id "
        "HAVING count(DISTINCT md5(COALESCE(r.response_text, ''))) > 1 "
        "ORDER BY r.request_id LIMIT %s",
        (lot_id, lot_id, min(max(examples, 0), 50)),
    ).fetchall()
    return {
        "lot_id": lot_id, "requests_answered": n_requests, "answered_more_than_once": repeated,
        "answers_to_those": int(n_answers), "with_differing_answers": differing,
        "share_differing": round(differing / repeated, 4) if repeated else None,
        "examples": [{"item_key": k, "answers": v} for k, v in shown],
    }  # fmt: skip


def spend(conn: psycopg.Connection, project: str) -> dict:
    """What every stored try cost, by who billed it and how the figure is known."""
    project_id = _project_id(conn, project)
    rows = conn.execute(
        "SELECT s.api_provider, COALESCE(x.cost_source, '(no cost recorded)'), count(*), "
        "COALESCE(sum(x.cost_usd::numeric), 0) FROM response x JOIN request q "
        "ON q.id = x.request_id JOIN setup s ON s.id = q.setup_id WHERE q.project_id = %s "
        "GROUP BY 1, 2 ORDER BY 4 DESC",
        (project_id,),
    ).fetchall()
    return {"project": project,
            "total_usd": f"{sum((Decimal(r[3]) for r in rows), Decimal(0)):.6f}",
            "by_provider_and_source": [
                {"api_provider": a, "cost_source": b, "tries": n,
                 "cost_usd": f"{Decimal(c):.6f}"} for a, b, n, c in rows]}  # fmt: skip
