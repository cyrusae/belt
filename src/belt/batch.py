"""Batch sending through OpenRouter's Batch API: submit a file of requests, wait (up to a
day), collect the answers.

What is different from sending one request at a time:

- All the money is set aside before the batch is submitted, because once it is submitted
  it cannot be recalled. Pause all and cancel stop nothing that is already at the provider.
- The batch's id is stored the moment the provider returns it. If belt stops while
  waiting, running the lot again collects the same batch; nothing is submitted twice.
- The provider reports one cost for the whole batch. belt shares it out across the
  answers by token count and labels each share `batch_apportioned`.
- If the submit gets no usable answer, belt cannot know whether a batch exists. Every
  request in it is recorded as an error at its worst-case cost. The same goes for a batch
  belt was killed in the middle of submitting, whose id it never got to keep.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import UTC, datetime
from decimal import Decimal

from belt.outside import OutsideError, fetch_json
from belt.providers import openrouter
from belt.runner import _clean, _landed, _record, _reserve, _Work

log = logging.getLogger(__name__)

FINAL = {"completed", "failed", "expired", "cancelled"}
PAGE = 100
MAX_PAGE_BYTES = 200_000_000
NOT_FOUND_TRIES = 6  # a batch can 404 for a moment right after it is submitted
POLL_FAILURES = 20  # in a row, before belt stops asking and leaves the batch for later


class _Later(Exception):
    """The batch is still at the provider and belt has stopped waiting for now."""


def _base(url: str) -> str:
    return url.removesuffix("/chat/completions").rstrip("/")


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
    headers = {"Authorization": f"Bearer {ctx['key']}"}
    base = _base(s.url or openrouter.URL)
    parts = _parts(conn, run_id)
    stop, note = None, None
    if not ctx.get("resume"):
        chosen, stop = _set_aside(conn, run_id, ctx["plan_id"], lot_id, list(todo.values()))
        if chosen:
            refused = _submit(conn, run_id, s, ctx, base, headers, chosen, parts)
            if refused:
                stop, note = "submit_refused", refused
    sent = sum(len(p["requests"]) for p in parts)
    try:
        for part in parts:
            if not part.get("collected"):
                _collect(conn, run_id, s, ctx, base, headers, part, parts, todo)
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
    setup = ctx["setup"]
    body: dict = {"endpoint": "/v1/chat/completions", "model": setup["route_model_id"]}
    requests = []
    for work in works:
        item = openrouter.build(setup, work.body, ctx["lot_params"], work.seed, "batch")
        pin = item.pop("provider", None)
        if pin:
            body["provider"] = pin  # stated once for the batch; must come before `requests`
        for key in ("model", "usage"):
            item.pop(key, None)
        requests.append({"custom_id": f"r{work.request_id}", "body": item})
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
                      "submitted_at": started.isoformat(), "status": answer.get("status"),
                      "collected": False})  # fmt: skip
        _save(conn, run_id, parts)  # at once, so a restart finds it
        return None
    return None


def _unknown(conn, run_id, works, key, why: str, started) -> None:
    """A submit with no usable answer may have created a batch belt cannot find. Record
    each request as failed at its worst-case cost."""
    for work in works:
        work.tries.append(_clean({
            "status": "error", "flags": ["batch_submit_unknown"], "attempt": 1, "raw": None,
            "error": f"batch submit: {why}", "cost_usd": work.worst,
            "cost_source": "assumed worst case: answer unusable",
            "started_at": started, "ended_at": datetime.now(UTC)}, key))  # fmt: skip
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
        status = info.get("status")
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
    cursor = None
    for _ in range(100_000):
        url = f"{base}/batches/{part['id']}/results?limit={PAGE}"
        if cursor:
            url += f"&cursor={cursor}"
        try:
            page = fetch_json("GET", url, deadline_s=s.batch_http_s, headers=headers,
                              max_bytes=MAX_PAGE_BYTES)  # fmt: skip
        except OutsideError as error:
            if part["status"] != "completed" and error.status in (400, 404, 409, 410, 422):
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
        item = results.get(f"r{request_id}")
        if item is None:
            tries[request_id] = {"status": "error", "flags": ["no_batch_result"], "raw": None,
                                 "error": f"the batch ended {part['status']} with no result "
                                          "for this request", "cost_usd": None}  # fmt: skip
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
