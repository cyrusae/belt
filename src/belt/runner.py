"""The runner: sends a lot's requests and records what comes back. This is the only code
in belt that spends money.

Rules it keeps:

- Before each request it sets aside that request's worst-case cost. Money spent plus
  money set aside may never pass the lot's allocation or the plan's ceiling. The check
  locks the plan's row, so it also sees a Pause all tap or a cancel at once.
- Every try is stored as its own response, failures included, with what it cost. Where
  the cost is unknown (the answer was lost or unreadable) the worst case is recorded.
- Which requests are out is written down before they are sent (`in_flight`). If belt is
  killed, whatever was out is recorded as a lost answer at its worst case, so a restart
  cannot spend that money a second time.
- A request already answered in this project is not sent again.
- Trouble pauses and asks. After several failures in a row the runner pauses the whole
  plan, which only a Resume tap undoes, and says why on the plan's card.

It retries one thing only: a refusal that says "not now" (429 or 503) or a connection
that was never made. A lost or unreadable answer is not retried, because the request
may have been carried out and billed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

import psycopg

from belt import (
    captures,
    checkpoints,
    db,
    endpoints,
    outbox,
    prices,
    providers,
    routes,
    telemetry,
)
from belt.approvals import NotAllowed, deliver_owed, start_refusal
from belt.bot import Bot
from belt.outside import OutsideError, fetch_json
from belt.providers import openrouter

log = logging.getLogger(__name__)

BACKOFF_S = 2.0
BACKOFF_MAX_S = 30.0
MAX_ANSWER_BYTES = 5_000_000
LOCK_SPACE = 7001  # advisory-lock namespace: one live run per lot


@dataclass
class Settings:
    """Where to send and with what key. How a lot is sent (requests at a time, when to
    pause, retries, the time limit) is not here: the runner takes those from the plan, so
    they are what the approval covered."""

    backoff_s: float = BACKOFF_S
    batch_poll_s: float = 60.0  # how often a submitted batch is asked about
    batch_window: str = "24h"  # how long the provider may take
    batch_http_s: float = 120.0  # for one call about a batch
    # How long belt looks for a batch it may have submitted but has no id for, before it
    # gives up and counts those requests at their worst case.
    lost_wait_s: float = field(
        default_factory=lambda: 3600 * float(os.environ.get("BELT_LOST_BATCH_WAIT_H") or 48))
    url: str | None = None  # default: the provider's own address
    key: str | None = None  # default: the environment
    account: str | None = None


@dataclass
class _Work:
    request_id: int
    body: dict
    seed: int | None
    lot_item_ids: list[int]
    worst: Decimal
    tokens: int = 0  # the output limit, for a lot bounded by tokens and not by money
    nbytes: int = 0  # the most its log probabilities and token ids could take, if kept
    tries: list[dict] = field(default_factory=list)


def _clean(value, secret: str):
    """Make text from outside storable and free of the key: no NUL, no half characters."""
    if isinstance(value, str):
        text = value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
        return text.replace(secret, "[key removed]") if secret else text
    if isinstance(value, dict):
        return {_clean(k, secret): _clean(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v, secret) for v in value]
    return value


def _address(via, s: Settings, request_body: dict) -> str:
    """Where one request goes. A server of the researcher's own has two doors: one for a
    conversation and one for a bare prompt."""
    if getattr(via, "OWN_HARDWARE", False):
        return s.url + via.path(request_body)
    return s.url or via.URL


def _send(work: _Work, setup: dict, lot_params: dict, price: dict, s: Settings, key: str,
          delivery: dict, mode: str = "sync") -> None:  # fmt: skip
    """Runs in a worker thread. Touches no database; fills in `work.tries`."""
    via = providers.get(setup["api_provider"])
    payload = via.build(setup, work.body, lot_params, work.seed, mode)
    # Log probabilities make an answer many times larger: room for each token and its
    # alternatives, on top of the ordinary cap.
    room = MAX_ANSWER_BYTES
    if payload.get("logprobs"):
        room += int(lot_params.get("max_tokens") or 0) * (1 + int(lot_params.get("top_logprobs") or 0)) * 400
    for attempt in range(1, delivery["retries"] + 2):
        started = datetime.now(UTC)
        retry_after = None
        try:
            body = fetch_json("POST", _address(via, s, work.body), deadline_s=delivery["timeout_s"],
                              body=payload, headers=via.headers(key, setup),
                              max_bytes=room)  # fmt: skip
        except OutsideError as error:
            # A clean refusal costs nothing. So does a connection that was never made.
            # Anything else may have been carried out: record the worst case.
            refused = error.status is not None and error.status >= 300
            free = refused or not error.reached
            answer = {"status": "error", "error": str(error), "flags": [],
                      "cost_usd": None if free else work.worst,
                      "cost_source": None if free else "assumed worst case: answer unusable",
                      "raw": None}  # fmt: skip
            again = error.status in via.NOT_NOW or not error.reached
            retry_after = getattr(error, "retry_after", None)
        else:
            more = ({"top": int(lot_params.get("top_logprobs") or 0)}
                    if getattr(via, "OWN_HARDWARE", False) else {})  # fmt: skip
            answer = via.read(body, setup, price, mode, **more)
            answer["raw"] = body
            refused = answer.pop("refused", None)
            if refused is not None:
                answer["flags"].append("refused_inside_a_200")  # costs nothing
            elif answer["cost_usd"] is None:
                answer.update(cost_usd=work.worst, cost_source="assumed worst case: no usage")
            elif answer["cost_usd"] > work.worst:
                answer["flags"].append("cost_above_worst_case")
            again = refused in via.NOT_NOW
            if answer["status"] == "ok":  # asked for and not given: say so on the response
                if payload.get("logprobs") and not answer.get("logprobs"):
                    answer["flags"].append("logprobs_not_returned")
                if payload.get("return_token_ids") and not answer.get("token_ids"):
                    answer["flags"].append("token_ids_not_returned")
        answer.update(attempt=attempt, started_at=started, ended_at=datetime.now(UTC))
        work.tries.append(_clean(answer, key))
        if not again or attempt > delivery["retries"]:
            return
        time.sleep(min(retry_after or s.backoff_s * 2 ** (attempt - 1), BACKOFF_MAX_S))


def _covering_plan(conn: psycopg.Connection, lot_id: int):
    return conn.execute(
        "SELECT p.id, p.status, pl.allocation_usd, p.ceiling_usd, pl.mode, pl.delivery, "
        "pl.state, p.pause_note, pl.hold_after FROM plan_lot pl "
        "JOIN plan p ON p.id = pl.plan_id WHERE pl.lot_id = %s "
        "AND p.status IN ('approved', 'paused') ORDER BY p.id DESC LIMIT 1",
        (lot_id,),
    ).fetchone()


def _reserve(conn: psycopg.Connection, run_id: int, plan_id: int, lot_id: int,
             works: list[_Work]) -> str | None:  # fmt: skip
    """Set the worst case of all of `works` aside and note them as in flight, or say why
    not. One transaction, holding the plan's row, so two runs under one plan cannot both
    take the last of the ceiling.

    What has been spent comes from running totals the database keeps as each response is
    written (migration 0029), and what is set aside from the plan's runs. Neither grows
    with the size of the lot, and all of it is read in one query. belt.ledger checks the
    totals against the records."""
    amount = sum((w.worst for w in works), Decimal(0))
    tokens = sum(w.tokens for w in works)
    nbytes = sum(w.nbytes for w in works)
    row = conn.execute(
        "SELECT p.status, p.ceiling_usd, pl.allocation_usd, pl.state, pl.request_limit, "
        "pl.token_limit, pl.storage_limit, pl.spent_usd, pl.used_tokens, pl.used_requests, "
        "(SELECT COALESCE(sum(o.spent_usd), 0) FROM plan_lot o WHERE o.plan_id = p.id), "
        "h.usd, h.lot_usd, h.lot_tokens, h.lot_bytes FROM plan p "
        "LEFT JOIN plan_lot pl ON pl.plan_id = p.id AND pl.lot_id = %(lot)s "
        "CROSS JOIN LATERAL (SELECT COALESCE(sum(r.reserved_usd), 0) AS usd, "
        "COALESCE(sum(r.reserved_usd) FILTER (WHERE r.lot_id = %(lot)s), 0) AS lot_usd, "
        "COALESCE(sum(r.reserved_tokens) FILTER (WHERE r.lot_id = %(lot)s), 0) AS lot_tokens, "
        "COALESCE(sum(r.stored_bytes + r.reserved_bytes) FILTER (WHERE r.lot_id = %(lot)s), 0) "
        "AS lot_bytes FROM run r WHERE r.plan_id = p.id) h "
        "WHERE p.id = %(plan)s FOR UPDATE OF p",
        {"plan": plan_id, "lot": lot_id},
    ).fetchone()
    (status, ceiling, allocation, lot_state, request_limit, token_limit, storage_limit,
     spent_lot, used_tokens, used_requests, spent_plan, held, held_lot, held_tokens,
     taken_bytes) = row  # fmt: skip
    if status != "approved":
        conn.rollback()
        return f"plan_{status}"
    if lot_state != "active":  # halted or paused by a person while this run was sending
        conn.rollback()
        return f"lot_{lot_state}"
    if spent_lot + held_lot + amount > allocation:
        conn.rollback()
        return "stopped_allocation"
    if spent_plan + held + amount > ceiling:
        conn.rollback()
        return "stopped_ceiling"
    places = 0
    if token_limit is not None:
        # A lot on the researcher's own hardware: bounded by requests and output tokens.
        # A try whose answer could not be read counts as the whole output limit; a clean
        # refusal counts as nothing. A request has one place among those the lot may send:
        # taken when it is first sent, and kept if the send counted for anything, so a
        # request lost when belt was stopped is sent again in the place it already has.
        # Its tokens count each time.
        places = conn.execute(
            "INSERT INTO lot_place (plan_id, lot_id, request_id) SELECT %s, %s, "
            "unnest(%s::bigint[]) ON CONFLICT DO NOTHING",
            (plan_id, lot_id, [w.request_id for w in works]),
        ).rowcount
        if used_tokens + held_tokens + tokens > token_limit \
                or used_requests + places > request_limit:  # fmt: skip
            conn.rollback()  # gives the places back
            return "stopped_limit"
    if storage_limit is not None and nbytes and taken_bytes + nbytes > storage_limit:
        # Room for log probabilities and token ids, approved in bytes.
        conn.rollback()
        return "stopped_storage"
    counted = token_limit is not None
    conn.execute(
        "WITH aside AS (UPDATE run SET reserved_usd = reserved_usd + %(usd)s, "
        "reserved_tokens = reserved_tokens + %(tokens)s, "
        "reserved_bytes = reserved_bytes + %(bytes)s WHERE id = %(run)s), "
        "placed AS (UPDATE plan_lot SET used_requests = used_requests + %(places)s "
        "WHERE plan_id = %(plan)s AND lot_id = %(lot)s AND %(places)s > 0) "
        "INSERT INTO in_flight (run_id, request_id, worst_usd, tokens, nbytes) "
        "SELECT %(run)s, * FROM unnest(%(ids)s::bigint[], %(worst)s::numeric[], "
        "%(each_tokens)s::bigint[], %(each_bytes)s::bigint[])",
        {"usd": amount, "tokens": tokens if counted else 0,
         "bytes": nbytes if storage_limit is not None else 0, "run": run_id, "plan": plan_id,
         "lot": lot_id, "places": places, "ids": [w.request_id for w in works],
         "worst": [w.worst for w in works],
         "each_tokens": [w.tokens if counted else 0 for w in works],
         "each_bytes": [w.nbytes if storage_limit is not None else 0 for w in works]},
    )  # fmt: skip
    conn.commit()
    return None


def _landed(conn: psycopg.Connection, run_id: int, works: list[_Work], stored: int = 0) -> None:
    """These are no longer out: give back exactly what was set aside for them, and add
    what their log probabilities took. One statement. Does not commit, so that it happens
    together with whatever is stored about them."""
    conn.execute(
        "WITH gone AS (DELETE FROM in_flight WHERE run_id = %(run)s "
        "AND request_id = ANY(%(ids)s) RETURNING request_id, worst_usd, tokens, nbytes), "
        # A batch submitted before belt kept these rows has none: go by what is known now.
        "known AS (SELECT * FROM unnest(%(ids)s::bigint[], %(worst)s::numeric[], "
        "%(tokens)s::bigint[], %(bytes)s::bigint[]) AS k(request_id, worst_usd, tokens, nbytes)), "
        "held AS (SELECT COALESCE(sum(COALESCE(g.worst_usd, k.worst_usd)), 0) AS usd, "
        "COALESCE(sum(COALESCE(g.tokens, k.tokens)), 0) AS tokens, "
        "COALESCE(sum(COALESCE(g.nbytes, k.nbytes)), 0) AS nbytes "
        "FROM known k LEFT JOIN gone g USING (request_id)) "
        "UPDATE run SET reserved_usd = GREATEST(reserved_usd - held.usd, 0), "
        "reserved_tokens = GREATEST(reserved_tokens - held.tokens, 0), "
        "reserved_bytes = GREATEST(reserved_bytes - held.nbytes, 0), "
        "stored_bytes = stored_bytes + %(stored)s FROM held WHERE id = %(run)s",
        {"run": run_id, "ids": [w.request_id for w in works], "worst": [w.worst for w in works],
         "tokens": [w.tokens for w in works], "bytes": [w.nbytes for w in works],
         "stored": stored},
    )  # fmt: skip


def _write_off(conn: psycopg.Connection, run_id: int) -> int:
    """Record everything this run still has in flight as a lost answer at its worst case,
    and return how many that was. Only for a run that nothing is sending any more. Does
    not commit."""
    return conn.execute(
        "WITH lost AS (DELETE FROM in_flight WHERE run_id = %(run)s RETURNING *), "
        "told AS (INSERT INTO response (request_id, run_id, status, error, cost_usd, "
        "cost_source, started_at, attempt, extra) SELECT request_id, run_id, 'error', "
        "'belt stopped before the answer came back; it may have been carried out', worst_usd, "
        "'assumed worst case: belt stopped before the answer', set_aside_at, 1, "
        "'{\"flags\": [\"belt_stopped\"]}' FROM lost RETURNING id, request_id), "
        "items AS (INSERT INTO run_item (run_id, lot_item_id, outcome, response_id) "
        "SELECT %(run)s, li.id, 'error', told.id FROM told JOIN lot_item li "
        "ON li.request_id = told.request_id "
        "AND li.lot_id = (SELECT lot_id FROM run WHERE id = %(run)s) "
        "ON CONFLICT (run_id, lot_item_id) DO UPDATE "
        "SET outcome = EXCLUDED.outcome, response_id = EXCLUDED.response_id), "
        "freed AS (UPDATE run SET "
        "reserved_usd = GREATEST(reserved_usd - (SELECT COALESCE(sum(worst_usd), 0) FROM lost), 0), "
        "reserved_tokens = GREATEST(reserved_tokens - (SELECT COALESCE(sum(tokens), 0) FROM lost), 0), "
        # A lost answer brought nothing back, so the room held for its captures is free.
        "reserved_bytes = GREATEST(reserved_bytes - (SELECT COALESCE(sum(nbytes), 0) FROM lost), 0) "
        "WHERE id = %(run)s) SELECT count(*) FROM lost",
        {"run": run_id},
    ).fetchone()[0]


def _check_totals(conn: psycopg.Connection, bot: Bot | None, plan_id: int) -> None:
    """Add this plan's records up the long way and compare them with the running totals
    the budget check reads. They can only differ through a bug. If they do, the plan is
    paused and a notice is owed: a total that reads low could let a lot overspend."""
    from belt import ledger

    wrong = ledger.check(conn, plan_id)
    conn.rollback()
    if not wrong:
        return
    log.error("plan %s: running totals disagree with the records: %s", plan_id, wrong)
    told = "; ".join(
        f"lot {w['lot_id']}: spent {w['spent_usd'][0]} kept against {w['spent_usd'][1]} recorded"
        for w in wrong[:3])  # fmt: skip
    plan_hash = conn.execute(
        "UPDATE plan SET status = 'paused', pause_note = %s WHERE id = %s "
        "AND status = 'approved' RETURNING content_hash",
        (("belt's running totals disagree with its records. Run `python -m belt.ledger "
          "repair`, then resume."), plan_id)).fetchone()  # fmt: skip
    if plan_hash:
        outbox.owe_notice(conn, plan_id, {
            "request_id": f"l{plan_id}-{uuid.uuid4().hex[:12]}", "content_hash": plan_hash[0],
            "title": f"Plan {plan_id} paused: belt's totals disagree with its records"[:100],
            "status": "paused", "tone": "bad", "requester": [],
            "sections": [
                {"provenance": "computed", "title": "What happened",
                 "text": "belt keeps running totals of what each lot has spent, so the check "
                         "before each request is quick. They no longer match what the "
                         f"responses add up to ({told}). That should not be possible and "
                         "means a bug in belt."[:900]},
                {"provenance": "computed", "title": "Effect",
                 "text": "Nothing more is sent under this plan. The responses are the record "
                         "and are untouched. `python -m belt.ledger repair` sets the totals to "
                         "what the records say; then Resume."}]})  # fmt: skip
    conn.commit()
    deliver_owed(conn, bot)


def _close_dead(conn: psycopg.Connection, run_id: int) -> int:
    """Close a run belt was stopped in the middle of. The caller holds its lot's lock.
    Money set aside that no in-flight row explains stays set aside: nobody knows what it
    was for, so nobody can say it was not spent."""
    if conn.execute("SELECT state FROM run WHERE id = %s", (run_id,)).fetchone()[0] != "running":
        return 0  # already closed, or a batch that is out: nothing here is dead
    lost_batch = conn.execute(
        "UPDATE run SET state = 'submitted', legacy = legacy || jsonb_build_object("
        "'lost_since', to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"+00:00\"'), "
        "'lost_why', 'belt stopped while submitting'), note = 'belt stopped while a batch was "
        "being submitted; looking for it' WHERE id = %s AND state = 'running' AND mode = 'batch' "
        "AND EXISTS (SELECT 1 FROM in_flight f WHERE f.run_id = run.id)",
        (run_id,),
    ).rowcount
    if lost_batch:
        # The provider may have taken a batch whose id was never kept. The money stays set
        # aside and the batch is looked for (belt.batch) before anything is written off.
        return lost_batch
    _write_off(conn, run_id)
    return conn.execute(
        "UPDATE run SET state = 'interrupted', status = 'incomplete', "
        "ended_at = COALESCE(ended_at, now()), note = 'belt stopped while this was running' "
        "WHERE id = %s AND state = 'running'",
        (run_id,),
    ).rowcount


MOVED = "kept in this response's own column"


def _without_captured(raw, t: dict):
    """The raw answer without what was stored in columns of its own, so log probabilities
    and token ids are not kept twice."""
    if not isinstance(raw, dict) or not (t.get("logprobs") or t.get("token_ids")
                                         or t.get("prompt_token_ids")):  # fmt: skip
        return raw
    raw = dict(raw)
    if t.get("prompt_token_ids") and "prompt_token_ids" in raw:
        raw["prompt_token_ids"] = "kept beside this raw answer"
    choices = raw.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = dict(choices[0])
        if t.get("logprobs") and "logprobs" in first:
            first["logprobs"] = MOVED
        if t.get("prompt_token_ids") and "prompt_token_ids" in first:
            first["prompt_token_ids"] = "kept beside this raw answer"
        if t.get("token_ids") and "token_ids" in first:
            first["token_ids"] = MOVED
        raw["choices"] = [first, *choices[1:]]
    return raw


def _record(conn: psycopg.Connection, run_id: int, work: _Work, mode: str = "sync",
            provider: str = openrouter.NAME, writer: captures.Writer | None = None) -> bool:  # fmt: skip
    """Store every try, release the money set aside, and say whether the request is answered.
    Log probabilities and token ids go to `writer`'s files if there is one, else into the
    response's own columns; either way in the compact layout."""
    response_id, stored = None, 0
    for t in work.tries:
        extra = {"flags": t["flags"]}
        logprobs = captures.compact(t["logprobs"]) if t.get("logprobs") else None
        token_ids, prompt_ids = t.get("token_ids") or None, t.get("prompt_token_ids") or None
        captured = logprobs is not None or token_ids is not None or prompt_ids is not None
        stored += captures.size_of(logprobs, token_ids, prompt_ids) if captured else 0
        if prompt_ids and writer is None:
            extra["prompt_token_ids"] = prompt_ids
        if t.get("raw") is not None:
            extra["raw"] = _without_captured(t["raw"], t)
        response_id = conn.execute(
            "INSERT INTO response (request_id, run_id, status, response_text, reasoning_text, "
            "finish_reason, error, prompt_tokens, completion_tokens, reasoning_tokens, cost_usd, "
            "cost_source, served_by, served_model, service_tier, started_at, ended_at, attempt, "
            "extra, logprobs, token_ids) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
            "%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (work.request_id, run_id, t["status"], t.get("response_text"), t.get("reasoning_text"),
             t.get("finish_reason"), t.get("error"), t.get("prompt_tokens"),
             t.get("completion_tokens"), t.get("reasoning_tokens"),
             None if t["cost_usd"] is None else float(t["cost_usd"]), t.get("cost_source"),
             t.get("served_by"), t.get("served_model"), t.get("service_tier"), t["started_at"],
             t["ended_at"], t["attempt"], json.dumps(extra, ensure_ascii=False),
             None if logprobs is None or writer else json.dumps(logprobs, ensure_ascii=False),
             None if writer else token_ids),
        ).fetchone()[0]  # fmt: skip
        if captured and writer is not None:
            try:
                if writer.failed:
                    raise OSError(writer.failed)
                pointer = writer.write(response_id, work.request_id, logprobs, token_ids,
                                       prompt_ids)  # fmt: skip
                conn.execute(
                    "UPDATE response SET extra = jsonb_set(extra, '{captured}', %s::jsonb) "
                    "WHERE id = %s", (json.dumps(pointer), response_id))  # fmt: skip
            except OSError as error:
                # The capture file could not be written (a full disk, most likely). The
                # answer is paid for and must not be lost over where its log probabilities
                # were going: keep them in the database, and say so on the response.
                writer.failed = writer.failed or f"{type(error).__name__}: {error}"[:200]
                log.warning("run %s: capture file not written (%s); kept in the database",
                            run_id, writer.failed)  # fmt: skip
                conn.execute(
                    "UPDATE response SET logprobs = %s, token_ids = %s, extra = jsonb_set("
                    "jsonb_set(extra, '{flags}', (extra->'flags') || "
                    "'[\"captures_kept_in_database\"]'::jsonb), '{prompt_token_ids}', %s::jsonb) "
                    "WHERE id = %s",
                    (None if logprobs is None else json.dumps(logprobs, ensure_ascii=False),
                     token_ids, json.dumps(prompt_ids), response_id))  # fmt: skip
        telemetry.tried(provider, mode, t["status"], t["cost_usd"])
    ok = bool(work.tries) and work.tries[-1]["status"] == "ok"
    if work.lot_item_ids:
        conn.execute(
            "INSERT INTO run_item (run_id, lot_item_id, outcome, response_id) "
            "SELECT %s, unnest(%s::bigint[]), %s, %s ON CONFLICT (run_id, lot_item_id) DO UPDATE "
            "SET outcome = EXCLUDED.outcome, response_id = EXCLUDED.response_id",
            (run_id, work.lot_item_ids, "ok" if ok else "error", response_id),
        )
    _landed(conn, run_id, [work], stored)
    if work.tokens and not any(t["status"] == "ok" or t.get("cost_source") for t in work.tries):
        # Refused cleanly every time: it was never carried out, so it gives its place back,
        # unless an earlier send of it under this plan counted for something.
        freed = conn.execute(
            "DELETE FROM lot_place p USING run u WHERE u.id = %s AND p.plan_id = u.plan_id "
            "AND p.lot_id = u.lot_id AND p.request_id = %s AND NOT EXISTS (SELECT 1 "
            "FROM response x JOIN run o ON o.id = x.run_id WHERE x.request_id = p.request_id "
            "AND o.plan_id = p.plan_id AND o.lot_id = p.lot_id "
            "AND (x.status = 'ok' OR x.cost_source IS NOT NULL)) RETURNING p.plan_id, p.lot_id",
            (run_id, work.request_id),
        ).fetchone()
        if freed:
            conn.execute("UPDATE plan_lot SET used_requests = used_requests - 1 "
                         "WHERE plan_id = %s AND lot_id = %s", freed)  # fmt: skip
    conn.commit()
    return ok


STOPPED = {
    "stopped_allocation": "The next request could pass this lot's allocation. Sending it needs "
                          "a superseding plan with a larger allocation, and approval.",
    "stopped_ceiling": "The next request could pass the plan's ceiling.",
    "stopped_limit": "The next request could pass this lot's limit of requests or output "
                     "tokens. Sending it needs a superseding plan with a larger limit, and "
                     "approval.",
    "stopped_storage": "The next answer's log probabilities or token ids could pass the room "
                       "this lot was approved to take. Sending it needs a superseding plan "
                       "with a larger storage limit, and approval.",
    "stopped_capture_files": "The files this lot's log probabilities go to could not be "
                             "written, most likely because the capture volume is full. "
                             "What had been sent was kept, with its log probabilities in the "
                             "database. Nothing more is sent until there is room.",
    "plan_paused": "The plan was paused. Requests already sent were allowed to finish.",
    "plan_cancelled": "The plan was cancelled. Requests already sent were allowed to finish.",
    "submit_refused": "The provider refused the batch. Nothing was sent.",
    "lot_halted": "This lot was halted. Requests already sent were allowed to finish.",
    "lot_paused": "This lot was paused. Requests already sent were allowed to finish.",
}  # fmt: skip


def run_lot(lot_id: int, bot: Bot | None = None, settings: Settings | None = None,
            started: Future | None = None) -> dict:  # fmt: skip
    """Send what is left of a lot under its approved plan. Returns the run's summary.

    Raises NotAllowed, with a reason written for an agent, if the run may not start.
    `started`, if given, receives the run id (or the refusal) as soon as it is known.
    """
    s = settings or Settings()
    conn = db.connect()
    try:
        try:
            run_id, ctx = _begin(conn, lot_id, s)
        except BaseException as error:
            if started is not None:
                started.set_exception(error)
            raise
        if started is not None:
            started.set_result(run_id)
        try:
            with telemetry.run_span(lot_id) as span:
                summary = _carry_out(conn, run_id, lot_id, bot, s, ctx)
                for key in ("run_id", "plan_id", "state", "ok", "error", "cached", "requests_sent"):
                    if summary.get(key) is not None:
                        span.set_attribute(f"belt.{key}", summary[key])
                span.set_attribute("belt.mode", ctx["mode"])
            telemetry.RUNS_ENDED.add(1, {"mode": ctx["mode"], "state": summary["state"]})
            return summary
        except BaseException as error:
            conn.rollback()
            # A run with a batch at the provider keeps its state and its money set aside:
            # the answers are still coming and can be collected by running the lot again.
            # Any other run has nothing coming: what it had sent is written off.
            if conn.execute(
                "UPDATE run SET state = 'crashed', status = 'incomplete', ended_at = now() "
                "WHERE id = %s AND state <> 'submitted'", (run_id,),
            ).rowcount:  # fmt: skip
                _write_off(conn, run_id)
            conn.execute("UPDATE run SET note = %s WHERE id = %s",
                         (f"belt failed: {type(error).__name__}: {error}"[:500], run_id))  # fmt: skip
            conn.commit()
            raise
    finally:
        conn.close()  # also gives up the lot's lock


def key_tag(key: str) -> str:
    """A short fingerprint of a provider key, for telling runs on one key from runs on
    another. Not the key, and not reversible."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def _lock(conn: psycopg.Connection, lot_id: int) -> bool:
    got = conn.execute("SELECT pg_try_advisory_lock(%s, %s)", (LOCK_SPACE, lot_id)).fetchone()[0]
    conn.commit()
    return got


def _price(conn: psycopg.Connection, setup: dict, mode: str) -> dict | None:
    """The price that bounds a request. OpenRouter lists batch prices under `<model>:batch`,
    and they are not always the lower ones, so a batch is bounded by the higher of the two."""
    price = prices.lookup(conn, setup["api_provider"], setup["route_model_id"],
                          setup["inference_provider"])  # fmt: skip
    if price is None or mode != "batch" or setup["api_provider"] != openrouter.NAME:
        return price
    other = prices.lookup(conn, "openrouter", setup["route_model_id"] + ":batch",
                          setup["inference_provider"])  # fmt: skip
    if other is None:
        return price
    return {**price, "prompt_usd": max(price["prompt_usd"], other["prompt_usd"]),
            "completion_usd": max(price["completion_usd"], other["completion_usd"])}  # fmt: skip


def _begin(conn: psycopg.Connection, lot_id: int, s: Settings) -> tuple[int, dict]:
    row = conn.execute(
        "SELECT l.params, s.id, s.route_model_id, s.api_provider, s.inference_provider, "
        's.precision, s.reasoning, s.sampling, s.backend FROM lot l '
        'JOIN "order" o ON o.id = l.order_id '
        "JOIN setup s ON s.id = o.setup_id WHERE l.id = %s",
        (lot_id,),
    ).fetchone()
    if row is None:
        raise NotAllowed(f"There is no lot {lot_id}.")
    lot_params = row[0]
    setup = dict(zip(("id", "route_model_id", "api_provider", "inference_provider", "precision",
                      "reasoning", "sampling", "backend"), row[1:], strict=True))  # fmt: skip
    via = providers.get(setup["api_provider"])
    if via is None:
        raise NotAllowed(f"Lot {lot_id} goes through {setup['api_provider']}; belt can send to "
                         f"{', '.join(providers.BY_NAME)} so far.")  # fmt: skip
    own = providers.own_hardware(setup["api_provider"])
    endpoint = None
    if own:
        # The address comes from an endpoint a person registered, never from the lot.
        endpoint = endpoints.pick(conn, setup["api_provider"], setup["route_model_id"])
        if endpoint is None:
            raise NotAllowed(
                f"No server is registered for {setup['route_model_id']} on "
                f"{setup['api_provider']}, or the last one has lapsed. A person registers one "
                "with `python -m belt.endpoints add`; a rented pod's address is new each time "
                "it starts.")  # fmt: skip
        try:
            key = s.key if s.key is not None else endpoints.key_of(endpoint)
        except LookupError as error:
            raise NotAllowed(str(error)) from error
    else:
        key = s.key or os.environ.get(via.KEY_ENV)
    waiting = conn.execute(
        "SELECT u.id, u.plan_id, pl.delivery, pl.hold_after FROM run u JOIN plan_lot pl "
        "ON pl.plan_id = u.plan_id AND pl.lot_id = u.lot_id WHERE u.lot_id = %s "
        # Also a batch run belt was stopped in the middle of: it may have submitted a
        # batch whose id it never kept, so it is looked for and not sent again.
        "AND (u.state = 'submitted' OR (u.state = 'running' AND u.mode = 'batch' AND EXISTS "
        "(SELECT 1 FROM in_flight f WHERE f.run_id = u.id))) ORDER BY u.id DESC LIMIT 1",
        (lot_id,),
    ).fetchone()
    if waiting:
        # A batch is at the provider. Collecting it sends nothing new, so it goes ahead
        # whatever has happened to the plan since.
        if not key:
            raise NotAllowed(f"{via.KEY_ENV} is not set where belt runs.")
        if not _lock(conn, lot_id):
            raise NotAllowed(f"Lot {lot_id} is already being run.")
        _close_dead(conn, waiting[0])  # holding the lock: if it says running, it is not
        conn.commit()
        price = _price(conn, setup, "batch")
        return waiting[0], {"plan_id": waiting[1], "setup": setup, "lot_params": lot_params,
                            "price": price, "key": key, "limit": lot_params.get("max_tokens") or 0,
                            "delivery": waiting[2], "hold_after": waiting[3], "mode": "batch",
                            "resume": True}  # fmt: skip
    plan = _covering_plan(conn, lot_id)
    if plan is None:
        raise NotAllowed(f"No approved plan covers lot {lot_id}. Create a plan that lists it "
                         "and request approval; only a person can approve.")  # fmt: skip
    plan_id, status, _, _, mode, delivery, lot_state, pause_note, hold_after = plan
    refusal = start_refusal(conn, plan_id, lot_id, status, lot_state, pause_note)
    if refusal:
        raise NotAllowed(refusal)
    if mode not in via.MODES:
        raise NotAllowed(f"Lot {lot_id} is planned as {mode}; belt can send to {via.NAME} as "
                         f"{' or '.join(via.MODES)} so far.")  # fmt: skip
    limit = lot_params.get("max_tokens")
    if type(limit) is not int or limit <= 0:
        raise NotAllowed(f"Lot {lot_id} sets no max_tokens, so the cost of a request has no "
                         "bound. Imported lots cannot be re-sent as they are.")  # fmt: skip
    price = via.FREE if own else _price(conn, setup, mode)
    if price is None:
        raise NotAllowed(f"belt has no price for {setup['route_model_id']} on {via.NAME}, so it "
                         "cannot bound what a request costs. Record one first.")  # fmt: skip
    if not key and not own:
        raise NotAllowed(f"{via.KEY_ENV} is not set where belt runs.")
    seen = None
    if own:
        # Nothing else vouches for what a rented machine came up with.
        try:
            seen = endpoints.check_served(endpoint, setup, key)
        except endpoints.NotServing as error:
            raise NotAllowed(str(error)) from error
        s.url = endpoint["url"]
    if not _lock(conn, lot_id):
        raise NotAllowed(f"Lot {lot_id} is already being run.")
    # Holding the lock means any other run of this lot marked as running is dead.
    for (dead,) in conn.execute(
        "SELECT id FROM run WHERE lot_id = %s AND state = 'running'", (lot_id,)
    ).fetchall():
        _close_dead(conn, dead)
    run_id = conn.execute(
        "INSERT INTO run (lot_id, plan_id, mode, account, started_at, state, key_tag) "
        "VALUES (%s, %s, %s, %s, now(), 'running', %s) RETURNING id",
        (lot_id, plan_id, mode, s.account, key_tag(key)),
    ).fetchone()[0]
    if endpoint:
        conn.execute(
            "UPDATE run SET endpoint_id = %s, legacy = jsonb_set(legacy, '{endpoint_seen}', "
            "%s::jsonb) WHERE id = %s", (endpoint["id"], json.dumps(seen), run_id))  # fmt: skip
    conn.commit()
    _note_route(conn, run_id, setup, mode)
    return run_id, {"plan_id": plan_id, "setup": setup, "lot_params": lot_params,
                    "price": price, "key": key, "limit": limit, "delivery": delivery,
                    "hold_after": hold_after, "mode": mode, "own": own,
                    "hourly_usd": endpoint and endpoint["hourly_usd"]}  # fmt: skip


def _note_route(conn: psycopg.Connection, run_id: int, setup: dict, mode: str) -> None:
    """Keep what OpenRouter's listing says about this route as the run starts: above all
    the precision, which no response reports. Never holds a run up."""
    if os.environ.get("BELT_ROUTE_CHECK", "on") == "off" \
            or setup["api_provider"] != openrouter.NAME:  # fmt: skip
        return
    try:
        route = routes.seen(setup["route_model_id"], setup["inference_provider"], mode)
    except Exception:  # noqa: BLE001 (a record worth having, not worth failing a run for)
        return
    if route:
        conn.execute("UPDATE run SET legacy = jsonb_set(legacy, '{route_seen}', %s::jsonb) "
                     "WHERE id = %s", (json.dumps(route), run_id))  # fmt: skip
        conn.commit()


def _sync(conn, run_id: int, lot_id: int, s: Settings, ctx: dict, todo: dict) -> tuple:
    """Send one request at a time, several at once. Returns why it stopped (or None), how
    many were sent, and the run of failures it ended on."""
    plan_id, setup, price = ctx["plan_id"], ctx["setup"], ctx["price"]
    delivery = ctx["delivery"]
    pending = list(todo.values())
    flying: dict[Future, _Work] = {}
    stop, failures_in_a_row, last_error, sent = None, 0, None, 0
    with ThreadPoolExecutor(delivery["concurrency"]) as pool:
        while flying or (pending and not stop):
            while pending and not stop and len(flying) < delivery["concurrency"]:
                if ctx.get("writer") is not None and ctx["writer"].failed:
                    stop = "stopped_capture_files"  # those in flight finish; no more go
                    break
                stop = _reserve(conn, run_id, plan_id, lot_id, pending[:1])
                if stop:
                    break
                work = pending.pop(0)
                sent += 1
                flying[pool.submit(_send, work, setup, ctx["lot_params"], price, s,
                                   ctx["key"], delivery, ctx["mode"])] = work  # fmt: skip
            if not flying:
                break
            done, _ = wait(flying, return_when=FIRST_COMPLETED)
            for future in done:
                work = flying.pop(future)
                crash = future.exception()
                if crash is not None:  # a bug in belt, not an answer: the request was sent
                    now = datetime.now(UTC)
                    work.tries.append({
                        "status": "error", "flags": [], "attempt": len(work.tries) + 1,
                        "error": f"belt failed reading the answer: {type(crash).__name__}",
                        "cost_usd": work.worst, "started_at": now, "ended_at": now,
                        "cost_source": "assumed worst case: answer unusable"})  # fmt: skip
                if _record(conn, run_id, work, ctx["mode"], ctx["setup"]["api_provider"],
                           ctx.get("writer")):  # fmt: skip
                    failures_in_a_row = 0
                else:
                    failures_in_a_row += 1
                    last_error = work.tries[-1].get("error")
                    if failures_in_a_row >= delivery["pause_after"] and not stop:
                        stop = "paused_failures"
    return stop, sent, failures_in_a_row, last_error


def _carry_out(conn, run_id: int, lot_id: int, bot: Bot | None, s: Settings, ctx: dict) -> dict:
    plan_id, price = ctx["plan_id"], ctx["price"]
    project_wide = conn.execute(
        "SELECT li.id, q.id, q.body, q.seed, (SELECT max(r.id) FROM response r "
        "WHERE r.request_id = q.id AND r.status = 'ok') FROM lot_item li "
        "JOIN request q ON q.id = li.request_id WHERE li.lot_id = %s ORDER BY li.id",
        (lot_id,),
    ).fetchall()
    todo: dict[int, _Work] = {}
    cached, already = 0, []  # items answered before this run, noted in one statement below
    via = providers.get(ctx["setup"]["api_provider"])
    for lot_item_id, request_id, body, seed, answered_by in project_wide:
        if answered_by is not None:
            already.append((lot_item_id, answered_by))
            cached += 1
        elif request_id in todo:
            todo[request_id].lot_item_ids.append(lot_item_id)
        else:
            worst = (via.worst_cost(
                price, body, ctx["limit"], ctx["setup"]["route_model_id"])
                if price else Decimal(0))  # fmt: skip
            todo[request_id] = _Work(
                request_id, body, seed, [lot_item_id], worst,
                ctx["limit"] if ctx.get("own") else 0,
                captures.per_request(ctx["lot_params"], ctx["limit"],
                                     via.input_tokens_at_most(body)))  # fmt: skip
    if already:
        conn.execute(
            "INSERT INTO run_item (run_id, lot_item_id, outcome, response_id) "
            "SELECT %s, i, 'cached', r FROM unnest(%s::bigint[], %s::bigint[]) AS a(i, r) "
            "ON CONFLICT DO NOTHING",
            (run_id, [a[0] for a in already], [a[1] for a in already]),
        )
    conn.commit()
    # Where this lot's log probabilities and token ids go, as its plan says.
    store, project, project_id = conn.execute(
        "SELECT pl.capture_store, j.slug, j.id FROM plan_lot pl JOIN plan p ON p.id = pl.plan_id "
        "JOIN project j ON j.id = p.project_id WHERE pl.plan_id = %s AND pl.lot_id = %s",
        (plan_id, lot_id)).fetchone()  # fmt: skip
    if store == "files" and todo and ctx["mode"] == "sync":
        root = captures.directory()
        if root is None:
            raise NotAllowed("This lot's plan keeps its captures in files, and "
                             "BELT_CAPTURE_DIR is not set where belt runs.")  # fmt: skip
        ctx["writer"] = captures.Writer(conn, run_id, lot_id, project, project_id, root)

    if ctx["mode"] == "batch":
        from belt import batch

        outcome = batch.carry_out(conn, run_id, lot_id, s, ctx, todo)
        if isinstance(outcome, str):  # still at the provider; run the lot again to collect
            return {"run_id": run_id, "lot_id": lot_id, "plan_id": plan_id, "state": "submitted",
                    "status": "incomplete", "note": outcome}  # fmt: skip
        stop, sent, batch_note = outcome
        lost = _write_off(conn, run_id)
        if lost and not stop:
            batch_note = (f"belt stopped while submitting {lost} of these requests and kept no "
                          "batch id for them, so they are recorded at their worst case.")  # fmt: skip
        failures_in_a_row, last_error = 0, None
    else:
        try:
            stop, sent, failures_in_a_row, last_error = _sync(conn, run_id, lot_id, s, ctx, todo)
        finally:
            if ctx.get("writer"):
                try:  # close the capture file and record it with its hash
                    ctx["writer"].close()
                except Exception:  # left on disk; `belt.captures register` picks it up
                    conn.rollback()
                    log.exception("could not register the capture file of run %s", run_id)
        batch_note = None

    counts = dict(conn.execute(
        "SELECT outcome, count(*) FROM run_item WHERE run_id = %s GROUP BY outcome", (run_id,)
    ).fetchall())  # fmt: skip
    cost = Decimal(str(conn.execute(
        "SELECT COALESCE(sum(cost_usd::numeric), 0) FROM response WHERE run_id = %s", (run_id,)
    ).fetchone()[0]))  # fmt: skip
    left = len(project_wide) - sum(counts.values())
    complete = left == 0 and not counts.get("error")
    note = None
    if stop == "paused_failures":
        note = (f"{failures_in_a_row} requests in a row failed, so belt paused this lot. "
                f"The last failure: {last_error}")[:900]  # fmt: skip
    elif stop:
        note = batch_note or STOPPED.get(stop, f"The plan is {stop.removeprefix('plan_')}.")
    else:
        note = batch_note
    conn.execute(
        "UPDATE run SET state = %s, status = %s, ended_at = now(), cost_usd = %s, "
        "reserved_usd = 0, reserved_tokens = 0, reserved_bytes = 0, note = %s WHERE id = %s",
        (stop or "finished", "completed" if complete else "incomplete", float(cost), note, run_id),
    )
    advisory = None
    if ctx.get("own") and ctx.get("hourly_usd") is not None:
        # What the hardware cost for as long as this run took, at the rate on record.
        # Advice, kept apart from money spent: nothing was charged per request.
        advisory = conn.execute(
            "UPDATE run SET legacy = jsonb_set(legacy, '{advisory}', jsonb_build_object("
            "'hourly_usd', %s::numeric, 'seconds', round(extract(epoch FROM ended_at - started_at)), "
            "'usd', round(%s::numeric * extract(epoch FROM ended_at - started_at)::numeric / 3600, 4), "
            "'note', 'the hardware''s hourly rate for the time this run took; not a charge')) "
            "WHERE id = %s RETURNING legacy->'advisory'",
            (ctx["hourly_usd"], ctx["hourly_usd"], run_id),
        ).fetchone()[0]
    conn.commit()
    _check_totals(conn, bot, plan_id)
    sealed = complete and checkpoints.seal_if_complete(conn, lot_id, run_id)
    summary = {"run_id": run_id, "lot_id": lot_id, "plan_id": plan_id,
               "state": stop or "finished", "status": "completed" if complete else "incomplete",
               "items": len(project_wide), "ok": counts.get("ok", 0),
               "error": counts.get("error", 0), "cached": counts.get("cached", 0),
               "not_sent": left, "requests_sent": sent, "cost_usd": str(cost), "note": note,
               "sealed": sealed, **({"advisory": advisory} if advisory else {})}  # fmt: skip
    slug = conn.execute(
        'SELECT o.slug FROM lot l JOIN "order" o ON o.id = l.order_id WHERE l.id = %s', (lot_id,)
    ).fetchone()[0]
    facts = checkpoints.run_facts(summary, slug)
    if stop == "paused_failures":
        # The lot stops and a person is asked. The rest of the plan carries on.
        checkpoints.stop_and_ask(conn, bot, plan_id, lot_id, "failures", note, facts)
    elif stop in ("stopped_allocation", "stopped_ceiling", "stopped_limit", "stopped_storage",
                  "stopped_capture_files"):  # fmt: skip
        _tell(conn, bot, summary, facts)
    if sealed and ctx["hold_after"]:
        held = (f"Lot {slug} sealed with all {len(project_wide):,} items answered. "
                f"Plan {plan_id} said to stop here for a look.")  # fmt: skip
        checkpoints.stop_and_ask(conn, bot, plan_id, lot_id, "hold_point", held, facts)
        summary["holding"] = True
    if sealed and plan_id in checkpoints.complete_finished(conn, bot):
        summary["plan_completed"] = True
    return summary


def _tell(conn: psycopg.Connection, bot: Bot | None, summary: dict, facts: list[dict]) -> None:
    """Say under the plan's card that a run stopped at its limit. Recorded as owed and
    delivered when the approval bot can be reached."""
    card = conn.execute(
        "SELECT content_hash, message_id FROM approval_request WHERE plan_id = %s "
        "AND kind = 'plan' AND message_id IS NOT NULL ORDER BY requested_at DESC LIMIT 1",
        (summary["plan_id"],),
    ).fetchone()
    outbox.owe_notice(conn, summary["plan_id"], {
        **({"reply_to": card[1]} if card else {}),
        "request_id": f"r{summary['run_id']}-{uuid.uuid4().hex[:12]}",
        "content_hash": card[0] if card else uuid.uuid4().hex * 2,
        "title": f"Run {summary['run_id']} stopped at its limit",
        "status": "stopped", "tone": "warn", "requester": [],
        "sections": [{"provenance": "computed", "title": "Run", "facts": facts},
                     {"provenance": "computed", "title": "Why it stopped",
                      "text": summary["note"][:900]}],
    })  # fmt: skip
    conn.commit()
    deliver_owed(conn, bot)


def sweep_dead(conn: psycopg.Connection) -> int:
    """Close runs marked as sending that nothing is sending any more (belt was stopped
    mid-run), recording what they had in flight as lost at its worst case. A live run holds
    its lot's lock, so a lot whose lock is free has no live run."""
    closed = 0
    for run_id, lot_id in conn.execute(
        "SELECT id, lot_id FROM run WHERE state = 'running' ORDER BY id"
    ).fetchall():
        if not _lock(conn, lot_id):
            continue
        try:
            closed += _close_dead(conn, run_id)
            conn.commit()
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s, %s)", (LOCK_SPACE, lot_id))
            conn.commit()
    return closed


def waiting_lots(conn: psycopg.Connection) -> list[int]:
    """Lots with a batch still at the provider."""
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT lot_id FROM run WHERE state = 'submitted' ORDER BY 1")]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Send what is left of a lot under its approved plan.")
    p.add_argument("lot_id", type=int)
    args = p.parse_args(argv)
    try:
        print(json.dumps(run_lot(args.lot_id), indent=1))
    except NotAllowed as refusal:
        print(refusal)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
