"""Batch sending: submit a file of requests, wait (up to a day), collect the answers.
Through OpenRouter's Batch API, and through Anthropic's Message Batches API.

What is different from sending one request at a time:

- All the money is set aside before the batch is submitted, because once it is submitted
  it cannot be recalled. Pause all and cancel stop nothing that is already at the provider.
- The batch's id is stored the moment the provider returns it. If belt stops while
  waiting, running the lot again collects the same batch; nothing is submitted twice.
- OpenRouter reports one cost for the whole batch. belt shares it out across the answers
  by token count and labels each share `batch_apportioned`. Anthropic reports tokens for
  each answer and no money; belt works each cost out at half the recorded price, which is
  what a batch is charged, and counts a request the batch did not carry out (an error, a
  cancellation, an expiry) at nothing, because Anthropic does not bill those.
- If the submit gets no usable answer, belt cannot know whether a batch exists. Every
  request in it is recorded as an error at its worst-case cost. The same goes for a batch
  belt was killed in the middle of submitting, whose id it never got to keep.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from belt import providers
from belt.outside import OutsideError, fetch_json, fetch_lines
from belt.providers import anthropic, openrouter
from belt.runner import _clean, _landed, _record, _reserve, _Work

log = logging.getLogger(__name__)

FINAL = {"completed", "failed", "expired", "cancelled", "ended"}
WHOLE = {"completed", "ended"}  # ended with its results there to read
# Anthropic takes 100,000 requests or 256 MB in one batch. belt stays well inside both, so
# that one batch's results are a file it can hold.
ANTHROPIC_MOST, ANTHROPIC_BYTES = 10_000, 100_000_000
PAGE = 100
MAX_PAGE_BYTES = 200_000_000
NOT_FOUND_TRIES = 6  # a batch can 404 for a moment right after it is submitted
POLL_FAILURES = 20  # in a row, before belt stops asking and leaves the batch for later


LIST_PAGES = 20  # of 100 batches each, when looking for a lost one
# How far either side of the moment the money was set aside a lost batch may have been
# created: the submit call can take a while, and clocks differ.
BEFORE_S, AFTER_S = 300, 3600


def _cid(run_id: int, request_id: int) -> str:
    """A request's id inside a batch. The run is in it because every belt on one
    OpenRouter workspace numbers its requests from 1, and a batch that is found by looking
    has to be told from another belt's."""
    return f"b{run_id}-r{request_id}"


class _Later(Exception):
    """The batch is still at the provider and belt has stopped waiting for now."""


def _base(url: str) -> str:
    return url.removesuffix("/chat/completions").rstrip("/")


def _api(ctx: dict) -> str:
    """Whose batch API this is. The two differ in every body and agree in every step."""
    return anthropic.NAME if ctx["setup"]["api_provider"] == anthropic.NAME else openrouter.NAME


def _status(info: dict, api: str):
    return info.get("processing_status" if api == anthropic.NAME else "status")


def _when(value) -> datetime | None:
    """When a listed batch was made: OpenRouter gives seconds, Anthropic a written time."""
    if type(value) is int:
        return datetime.fromtimestamp(value, UTC)
    try:
        made = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return made.replace(tzinfo=made.tzinfo or UTC) if made else None


def _chunks(ctx: dict, works: list[_Work]) -> list[list[_Work]]:
    """OpenRouter is told it is too large and belt halves. Anthropic's limits are known,
    so belt keeps inside them from the start."""
    if _api(ctx) != anthropic.NAME:
        return [works]
    out, size = [[]], 0
    for work in works:
        each = len(json.dumps(work.body, ensure_ascii=False).encode()) + 2_000
        if out[-1] and (len(out[-1]) >= ANTHROPIC_MOST or size + each > ANTHROPIC_BYTES):
            out.append([])
            size = 0
        out[-1].append(work)
        size += each
    return out


def _parts(conn, run_id: int) -> list[dict]:
    return conn.execute("SELECT legacy FROM run WHERE id = %s", (run_id,)).fetchone()[0].get(
        "batches", [])  # fmt: skip


def _save(conn, run_id: int, parts: list[dict]) -> None:
    conn.execute(
        "UPDATE run SET legacy = jsonb_set(legacy, '{batches}', %s::jsonb), "
        "provider_batch_ids = %s, state = 'submitted' WHERE id = %s",
        (json.dumps(parts), [p["id"] for p in parts], run_id),
    )
    conn.commit()


def carry_out(conn, run_id: int, lot_id: int, s, ctx: dict, todo: dict[int, _Work]):
    """Returns (why it stopped or None, requests submitted, a note), or a string saying
    why the batch is still out."""
    via = providers.get(ctx["setup"]["api_provider"]) or openrouter
    headers = via.headers(ctx["key"], ctx["setup"])
    base = _base(s.url or via.URL)
    parts = _parts(conn, run_id)
    stop, note = None, None
    if not ctx.get("resume"):
        chosen, stop = _set_aside(conn, run_id, ctx["plan_id"], lot_id, list(todo.values()))
        chunks = _chunks(ctx, chosen) if chosen else []
        for n, chunk in enumerate(chunks):
            refused = _submit(conn, run_id, s, ctx, base, headers, chunk, parts)
            if refused:
                stop, note = "submit_refused", refused
                for never_sent in chunks[n + 1 :]:
                    _release(conn, run_id, never_sent)
                break
    sent = sum(len(p["requests"]) for p in parts)
    try:
        for part in parts:
            if not part.get("collected"):
                _collect(conn, run_id, s, ctx, base, headers, part, parts, todo)
        _look_for_lost(conn, run_id, s, ctx, base, headers, parts, todo)
    except _Later as why:
        conn.execute("UPDATE run SET note = %s WHERE id = %s", (str(why)[:500], run_id))
        conn.commit()
        return str(why)
    return stop, sent, note


def _set_aside(conn, run_id, plan_id, lot_id, pending: list[_Work]) -> tuple[list[_Work], str]:
    """Set aside the worst case for as many requests as fit, all at once if possible."""
    if not pending:
        return [], None
    stop = _reserve(conn, run_id, plan_id, lot_id, pending)
    if stop is None:
        return pending, None
    if stop.startswith(("plan_", "lot_")):
        return [], stop
    chosen = []
    for work in pending:
        stop = _reserve(conn, run_id, plan_id, lot_id, [work])
        if stop:
            break
        chosen.append(work)
    return chosen, stop


def _release(conn, run_id: int, works: list[_Work]) -> None:
    _landed(conn, run_id, works)
    conn.commit()


def _submit(conn, run_id, s, ctx, base, headers, works: list[_Work], parts: list[dict]):
    """Submit `works` as one batch, halving on "too large". Returns a refusal in words if
    the provider said no (nothing sent, money released), else None."""
    setup, api = ctx["setup"], _api(ctx)
    if api == anthropic.NAME:
        # Each request is whole, model and all. Anthropic checks them only as it works
        # through the batch, so a request it cannot take comes back as an error result.
        body: dict = {"requests": [
            {"custom_id": _cid(run_id, work.request_id),
             "params": anthropic.build(setup, work.body, ctx["lot_params"], None, "batch")}
            for work in works]}  # fmt: skip
    else:
        body = {"endpoint": "/v1/chat/completions", "model": setup["route_model_id"]}
        requests = []
        for work in works:
            item = openrouter.build(setup, work.body, ctx["lot_params"], work.seed, "batch")
            pin = item.pop("provider", None)
            if pin:
                body["provider"] = pin  # stated once for the batch; must come before `requests`
            for key in ("model", "usage"):
                item.pop(key, None)
            requests.append({"custom_id": _cid(run_id, work.request_id), "body": item})
        body["completion_window"] = s.batch_window
        body["requests"] = requests
    delay = s.backoff_s
    for attempt in range(ctx["delivery"]["retries"] + 1):
        started = datetime.now(UTC)
        try:
            answer = fetch_json("POST", base + "/batches", deadline_s=s.batch_http_s, body=body,
                                headers=headers)  # fmt: skip
        except OutsideError as error:
            if error.status == 413 and len(works) > 1:
                mid = len(works) // 2
                refused = _submit(conn, run_id, s, ctx, base, headers, works[:mid], parts)
                if refused:
                    _release(conn, run_id, works[mid:])  # never submitted
                    return refused
                return _submit(conn, run_id, s, ctx, base, headers, works[mid:], parts)
            if error.status == 429 and attempt < ctx["delivery"]["retries"]:
                time.sleep(min(delay, 30))
                delay *= 2
                continue
            clean = (error.status is not None and error.status >= 300) or not error.reached
            if clean:
                _release(conn, run_id, works)
                return f"The provider refused the batch, so nothing was sent: {error}"[:700]
            _unknown(conn, run_id, works, ctx["key"], str(error), started)
            return None
        batch_id = answer.get("id")
        if not isinstance(batch_id, str) or not 0 < len(batch_id) <= 200:
            _unknown(conn, run_id, works, ctx["key"],
                     "the provider accepted a batch and gave no usable id for it", started)  # fmt: skip
            return None
        parts.append({"id": batch_id, "requests": [w.request_id for w in works],
                      "submitted_at": started.isoformat(), "status": _status(answer, api),
                      "collected": False, "ids": 2, "api": api})  # fmt: skip
        _save(conn, run_id, parts)  # at once, so a restart finds it
        return None
    return None


def _unknown(conn, run_id, works, key, why: str, started) -> None:
    """A submit with no usable answer may have created a batch belt has no id for. The
    requests stay in flight, with their money set aside, and the batch is looked for
    (`_look_for_lost`) before anything is written off."""
    conn.execute(
        "UPDATE run SET state = 'submitted', legacy = legacy || jsonb_build_object("
        "'lost_since', COALESCE(legacy->>'lost_since', %s), 'lost_why', %s::text) WHERE id = %s",
        (started.isoformat(), _clean(why, key)[:300], run_id),
    )
    conn.commit()


def _listed(s, base, headers, after: datetime, before: datetime,
            api: str = openrouter.NAME) -> list[dict]:  # fmt: skip
    """The workspace's batches created in a window. Raises OutsideError. OpenRouter is
    asked for the window; Anthropic's list takes no dates, so belt reads it and keeps
    what falls inside."""
    found, cursor = [], None
    for _ in range(LIST_PAGES):
        if api == anthropic.NAME:
            url = f"{base}/batches?limit={PAGE}" + (f"&after_id={cursor}" if cursor else "")
        else:
            url = (f"{base}/batches?limit={PAGE}&created_after={int(after.timestamp())}"
                   f"&created_before={int(before.timestamp()) + 1}")  # fmt: skip
            if cursor:
                url += f"&after={cursor}"
        page = fetch_json("GET", url, deadline_s=s.batch_http_s, headers=headers,
                          max_bytes=MAX_PAGE_BYTES)  # fmt: skip
        items = page.get("data")
        if not isinstance(items, list):
            raise OutsideError("answered with no list of batches")
        for b in items:
            if not isinstance(b, dict) or not isinstance(b.get("id"), str):
                continue
            if api == anthropic.NAME:
                made = _when(b.get("created_at"))
                if made is None or not after <= made <= before + timedelta(seconds=1):
                    continue
                counts = b.get("request_counts") if isinstance(b.get("request_counts"), dict) else {}
                whole = [v for v in counts.values() if type(v) is int]
                b = {**b, "status": b.get("processing_status"), "model": None,
                     "request_counts": {"total": sum(whole)} if whole else {}}  # fmt: skip
            found.append(b)
        cursor = page.get("last_id")
        if not page.get("has_more") or not isinstance(cursor, str) or not items:
            break
    return found


def _look_for_lost(conn, run_id, s, ctx, base, headers, parts, todo) -> None:
    """Requests still in flight that no known batch covers may be in a batch belt has no
    id for: the submit never answered, or belt was stopped before it kept the id. Look
    for it in the provider's list. A batch is taken on only once it has ended and every
    request in its results carries this run's id, so another belt's batch, or a guess, is
    never adopted. Until the wait runs out the money stays set aside and nothing is sent
    again; after it, what is still missing is counted at its worst case.

    Raises _Later while there is still something to wait for."""
    covered = {r for p in parts for r in p["requests"]}
    rows = conn.execute(
        "SELECT request_id, worst_usd, set_aside_at FROM in_flight WHERE run_id = %s", (run_id,)
    ).fetchall()
    lost = {r[0]: r for r in rows if r[0] not in covered}
    if not lost:
        return
    legacy = conn.execute("SELECT legacy FROM run WHERE id = %s", (run_id,)).fetchone()[0]
    since = datetime.fromisoformat(legacy.get("lost_since") or datetime.now(UTC).isoformat())
    mine = {_cid(run_id, request_id): request_id for request_id in lost}
    moments = [r[2] for r in lost.values()]
    problem, pending, api = None, 0, _api(ctx)
    try:
        listed = _listed(s, base, headers, min(moments) - timedelta(seconds=BEFORE_S),
                         max(moments) + timedelta(seconds=AFTER_S), api)  # fmt: skip
    except OutsideError as error:
        listed, problem = [], f"the provider's list of batches {error}"
    for found in listed:
        counts = found.get("request_counts") if isinstance(found.get("request_counts"), dict) else {}
        # An Anthropic batch names no model of its own; its requests each carry one.
        other_model = api != anthropic.NAME and found.get("model") != ctx["setup"]["route_model_id"]
        if other_model \
                or (type(counts.get("total")) is int and counts["total"] > len(mine)) \
                or conn.execute("SELECT 1 FROM run WHERE %s = ANY(provider_batch_ids)",
                                (found["id"],)).fetchone():  # fmt: skip
            continue
        if found.get("status") not in FINAL:
            pending += 1  # could be it; its requests' ids show only in its results
            continue
        try:
            ids = set(_results(s, base, headers, {"id": found["id"], "status": found["status"],
                                                  "api": api}))  # fmt: skip
        except _Later as why:
            problem = str(why)
            continue
        if not ids or not ids <= set(mine):
            continue  # another belt's, or nothing to tell by
        created = found.get("created_at")
        parts.append({
            "id": found["id"], "requests": sorted(mine.pop(i) for i in ids), "ids": 2,
            "submitted_at": (_when(created) or since).isoformat(), "api": api,
            "status": found["status"], "collected": False, "found_by_looking": True})  # fmt: skip
        _save(conn, run_id, parts)
        log.info("run %s: found its lost batch %s", run_id, found["id"])
        _collect(conn, run_id, s, ctx, base, headers, parts[-1], parts, todo)
    if not mine:
        return
    waited = (datetime.now(UTC) - since).total_seconds()
    if waited < s.lost_wait_s:
        until = since + timedelta(seconds=s.lost_wait_s)
        raise _Later(
            f"{len(mine)} request(s) may be in a batch belt has no id for. belt is looking for "
            f"it and will not send them again; if it is not found by {until:%Y-%m-%d %H:%M} UTC "
            "they are counted at their worst case."
            + (f" {pending} batch(es) still running could be it." if pending else "")
            + (f" Last look: {problem}." if problem else ""))  # fmt: skip
    now = datetime.now(UTC)
    for request_id in mine.values():
        work = todo.get(request_id) or _Work(request_id, {}, None, [], Decimal(0))
        work.worst = lost[request_id][1]
        work.tries = [_clean({
            "status": "error", "flags": ["batch_lost"], "attempt": 1, "raw": None,
            "error": "the batch this was in could not be found at the provider; it may have "
                     f"been carried out ({legacy.get('lost_why') or 'no id was kept'})",
            "cost_usd": work.worst,
            "cost_source": "assumed worst case: batch not found",
            "started_at": lost[request_id][2], "ended_at": now}, ctx["key"])]  # fmt: skip
        _record(conn, run_id, work, "batch")


def _poll(conn, run_id, s, base, headers, part, parts) -> dict:
    not_found = failures = 0
    while True:
        try:
            info = fetch_json("GET", f"{base}/batches/{part['id']}", deadline_s=s.batch_http_s,
                              headers=headers)  # fmt: skip
        except OutsideError as error:
            if error.status == 404 and not_found < NOT_FOUND_TRIES:
                not_found += 1
            elif error.status is not None and 400 <= error.status < 500 and error.status != 429:
                raise _Later(f"Asking about batch {part['id']} was refused: {error}") from None
            else:
                failures += 1
                if failures >= POLL_FAILURES:
                    raise _Later(f"Batch {part['id']} could not be asked about: {error}") from None
            time.sleep(min(s.batch_poll_s, 5) if error.status == 404 else s.batch_poll_s)
            continue
        failures = 0
        status = _status(info, part.get("api") or openrouter.NAME)
        if status != part.get("status"):
            part["status"] = status if isinstance(status, str) else None
            _save(conn, run_id, parts)
        if part["status"] in FINAL:
            return info
        time.sleep(s.batch_poll_s)


def _results(s, base, headers, part) -> dict[str, dict]:
    """Every result, by custom_id. A finished batch whose results cannot be read is left
    for later, never treated as empty."""
    found: dict[str, dict] = {}
    if part.get("api") == anthropic.NAME:
        # One file, a result on each line, in no particular order.
        try:
            lines = fetch_lines("GET", f"{base}/batches/{part['id']}/results",
                                deadline_s=s.batch_http_s, headers=headers,
                                max_bytes=MAX_PAGE_BYTES)  # fmt: skip
        except OutsideError as error:
            raise _Later(f"The results of batch {part['id']} could not be read: {error}") from None
        return {x["custom_id"]: x for x in lines if isinstance(x.get("custom_id"), str)}
    cursor = None
    for _ in range(100_000):
        url = f"{base}/batches/{part['id']}/results?limit={PAGE}"
        if cursor:
            url += f"&cursor={cursor}"
        try:
            page = fetch_json("GET", url, deadline_s=s.batch_http_s, headers=headers,
                              max_bytes=MAX_PAGE_BYTES)  # fmt: skip
        except OutsideError as error:
            if part["status"] not in WHOLE and error.status in (400, 404, 409, 410, 422):
                return found  # a failed or expired batch may have no results at all
            raise _Later(f"The results of batch {part['id']} could not be read: {error}") from None
        items = page.get("data") or page.get("results") or []
        if not isinstance(items, list):
            raise _Later(f"The results of batch {part['id']} are not a list.")
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("custom_id"), str):
                found[item["custom_id"]] = item
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not isinstance(cursor, str) or not items:
            break
    return found


NOT_BILLED = {"errored": "the batch reported an error", "canceled": "the batch was cancelled "
              "before this request was sent", "expired": "the batch ran out of time before "
              "this request was sent"}  # fmt: skip


def _anthropic_try(item: dict, ctx: dict) -> dict:
    """One line of an Anthropic batch's results as a try. Anthropic bills only a request
    that succeeded; the other three kinds cost nothing and stay unanswered."""
    result = item.get("result") if isinstance(item.get("result"), dict) else {}
    kind = result.get("type")
    if kind == "succeeded" and isinstance(result.get("message"), dict):
        return {**anthropic.read(result["message"], ctx["setup"], ctx["price"], "batch"),
                "raw": item}  # fmt: skip
    if kind in NOT_BILLED:
        said = f": {str(result.get('error'))[:300]}" if result.get("error") else ""
        return {"status": "error", "flags": [f"batch_{kind}"], "raw": item,
                "error": NOT_BILLED[kind] + said, "cost_usd": Decimal(0),
                "cost_source": f"not billed: {NOT_BILLED[kind]}"}  # fmt: skip
    return {"status": "error", "flags": [], "raw": item, "cost_usd": None,
            "error": f"the batch result is of a kind belt does not know ({str(kind)[:60]!r})"}


def _batch_cost(info: dict) -> Decimal | None:
    usage = info.get("usage")
    cost = usage.get("cost") if isinstance(usage, dict) else None
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    return Decimal(str(cost)) if math.isfinite(cost) and cost >= 0 else None


def _collect(conn, run_id, s, ctx, base, headers, part, parts, todo) -> None:
    info = _poll(conn, run_id, s, base, headers, part, parts)
    results = _results(s, base, headers, part)
    total, now = _batch_cost(info), datetime.now(UTC)
    started = datetime.fromisoformat(part["submitted_at"])
    tries: dict[int, dict] = {}
    for request_id in part["requests"]:
        # Batches submitted before the run was part of the id used "r<request>".
        item = results.get(_cid(run_id, request_id) if part.get("ids") == 2 else f"r{request_id}")
        if item is None:
            tries[request_id] = {"status": "error", "flags": ["no_batch_result"], "raw": None,
                                 "error": f"the batch ended {part['status']} with no result "
                                          "for this request", "cost_usd": None}  # fmt: skip
            continue
        if part.get("api") == anthropic.NAME:
            tries[request_id] = _anthropic_try(item, ctx)
            continue
        response = item.get("response") if isinstance(item.get("response"), dict) else {}
        body = response.get("body")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                body = None
        if item.get("error") or response.get("status_code", 200) != 200:
            said = item.get("error") or body
            tries[request_id] = {"status": "error", "flags": [], "raw": item, "cost_usd": None,
                                 "error": f"the batch reported an error: {str(said)[:300]}"}  # fmt: skip
        elif not isinstance(body, dict):
            tries[request_id] = {"status": "error", "flags": [], "raw": item, "cost_usd": None,
                                 "error": "the batch result has no readable body"}  # fmt: skip
        else:
            tries[request_id] = {**openrouter.read(body, ctx["setup"], ctx["price"], "batch"),
                                 "raw": item}  # fmt: skip
            tries[request_id].pop("refused", None)

    if total is not None:
        # One figure for the whole batch: share it by tokens, or evenly if none are counted.
        weight = {k: (t.get("prompt_tokens") or 0) + (t.get("completion_tokens") or 0)
                  for k, t in tries.items() if t["raw"] is not None}  # fmt: skip
        whole = sum(weight.values())
        for k, t in tries.items():
            if k in weight:
                share = Decimal(weight[k]) / whole if whole else Decimal(1) / len(weight)
                t.update(cost_usd=total * share, cost_source="batch_apportioned")
            else:
                t.update(cost_usd=None, cost_source=None)
        if not weight and total > 0:  # a cost and nothing to pin it on: keep it visible
            first = tries[part["requests"][0]]
            first.update(cost_usd=total, cost_source="batch_apportioned")

    # What was set aside for each when it was submitted; the price may have changed since.
    held = dict(conn.execute(
        "SELECT request_id, worst_usd FROM in_flight WHERE run_id = %s", (run_id,)
    ).fetchall())  # fmt: skip
    for request_id, t in tries.items():
        work = todo.get(request_id) or _Work(request_id, {}, None, [], Decimal(0))
        work.worst = held.get(request_id, work.worst)
        if total is None and t["cost_usd"] is None:
            # No batch figure and no way to work one out for this request.
            t.update(cost_usd=work.worst, cost_source="assumed worst case: no usage")
        elif t["cost_usd"] is not None and work.worst and t["cost_usd"] > work.worst:
            t["flags"].append("cost_above_worst_case")
        t.update(attempt=1, started_at=started, ended_at=now)
        work.tries = [_clean(t, ctx["key"])]
        _record(conn, run_id, work, "batch")
    part.update(collected=True, cost_usd=None if total is None else str(total))
    _save(conn, run_id, parts)
