"""batch mode: the OpenRouter Batch API (asynchronous, typically 50% off, up to 24 hours).

Flow: submit -> save the batch id in manifest.json at once -> poll until a final status ->
fetch results (out of order, matched by custom_id) -> apportion the batch-level cost.
If the process dies, running the same batch again (or `harness batch-collect <run_dir>`)
finds the saved batch id and resumes polling instead of paying for a second submission.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from harness.engine import MalformedResponse, read_body
from harness.models import Batch
from harness.modes import Mode
from harness.records import latest_rows, row_identity
from harness.spend import append_batch_spend_once, now_iso

FINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}
RESULTS_PAGE = 500
ENDPOINT = "/v1/chat/completions"
NOT_FOUND_RETRIES = 6  # a just-submitted batch may 404 briefly
RAW_OUTPUT = "batch_output.jsonl"  # results exactly as received, saved before any parsing


class BatchApiError(Exception):
    """OpenRouter's Batch API said no (for example 402: not enough balance)."""


def find_resumable_run(root, batch: Batch, hashes: set[str]):
    """Newest run folder of this batch that has a submitted-but-not-collected OpenRouter batch."""
    folder = root / batch.out_dir / batch.name
    for manifest_path in sorted(folder.glob("*/manifest.json"), reverse=True):
        extra = json.loads(manifest_path.read_text(encoding="utf-8")).get("extra", {})
        parts = extra.get("batches", [])
        pending = [p for p in parts if not p.get("collected")]
        if pending and all(set(p["hashes"]) <= hashes for p in parts):
            return manifest_path.parent
    return None


class BatchMode(Mode):
    name = "batch"

    async def run(self, ctx) -> None:
        self.ctx = ctx
        if ctx.offline:  # re-parse batch_output.jsonl; no network, nothing submitted
            self.http = None
            parts = ctx.record.manifest_extra.get("batches", [])
            if not parts:
                raise BatchApiError("Nothing to re-parse offline: this run has no saved batch ids.")
            by_hash = self._unique_requests(ctx)
            for part in parts:
                await self._finish_part(ctx, part, by_hash)
            return
        headers = {"Authorization": f"Bearer {ctx.provider.resolve_api_key()}"}
        base = ctx.provider.resolve_base_url()
        async with httpx.AsyncClient(
            transport=ctx.transport, base_url=base, headers=headers, timeout=60
        ) as http:
            self.http = http
            batch_file = ctx.record.dir / "batch.json"  # lets `harness batch-collect` finish later
            if not batch_file.is_file():
                batch_file.write_text(ctx.batch.model_dump_json(), encoding="utf-8")
            parts = ctx.record.manifest_extra.setdefault("batches", [])
            by_hash = self._unique_requests(ctx)
            if not parts:  # fresh run: log cache hits, submit the rest
                to_send = {}
                for key, reqs in by_hash.items():
                    if ctx.log_if_cached(reqs[0], key):
                        for dup in reqs[1:]:
                            ctx.log_if_cached(dup, key)
                    else:
                        to_send[key] = reqs
                ctx.remaining = sum(len(r) for r in to_send.values())
                if to_send:
                    await self._submit(ctx, [(k, r[0]) for k, r in to_send.items()])
            good = self._good_hashes(ctx)
            for part in parts:
                # Also revisit a collected part whose rows are not all good (errors from an
                # earlier parse bug): re-fetching results is a free GET, and nothing is resubmitted.
                if not part.get("collected") or any(h not in good for h in part["hashes"]):
                    await self._finish_part(ctx, part, by_hash)

    def _unique_requests(self, ctx) -> dict[str, list]:
        by_hash: dict[str, list] = {}
        for req in ctx.batch.requests:
            by_hash.setdefault(ctx.hash_of(req), []).append(req)
        return by_hash

    # --- submitting -------------------------------------------------------------------

    def _body(self, ctx, keyed) -> dict:
        batch = ctx.batch
        body: dict = {  # key order matters: everything before `requests`, or OpenRouter says 400
            "endpoint": ENDPOINT,
            "model": batch.model,
        }
        if batch.provider_pin:
            body["provider"] = {"only": batch.provider_pin, "allow_fallbacks": False}
        body["completion_window"] = ctx.settings.batch_completion_window
        requests = []
        for key, req in keyed:
            params = dict(req.params)
            params.update(params.pop("extra_body", None) or {})  # batch bodies are raw JSON: flatten
            item = {"messages": req.messages, **params}
            if req.seed is not None:
                item["seed"] = req.seed
            if batch.reasoning is not None:
                item["reasoning"] = batch.reasoning
            requests.append({"custom_id": key, "body": item})
        body["requests"] = requests
        return body

    async def _post_with_backoff(self, ctx, body):
        for attempt in range(ctx.max_retries + 1):
            resp = await self.http.post("/batches", json=body)
            if resp.status_code != 429 or attempt == ctx.max_retries:
                return resp
            await asyncio.sleep(ctx.settings.backoff_base_s * 2**attempt)

    async def _submit(self, ctx, keyed) -> None:
        """POST the batch. On 413 (too big) split in half and submit the parts."""
        resp = await self._post_with_backoff(ctx, self._body(ctx, keyed))
        if resp.status_code == 413 and len(keyed) > 1:
            mid = len(keyed) // 2
            await self._submit(ctx, keyed[:mid])
            await self._submit(ctx, keyed[mid:])
            return
        if resp.status_code == 402:
            raise BatchApiError("HTTP 402: insufficient OpenRouter balance for this batch.")
        if resp.status_code == 429:
            raise BatchApiError("HTTP 429: too many OpenRouter batches in flight; try later.")
        if resp.status_code >= 400:
            raise BatchApiError(f"Batch submit failed: HTTP {resp.status_code} {resp.text[:300]}")
        data = resp.json()
        part = {
            "id": data["id"], "hashes": [k for k, _ in keyed],
            "submitted_at": now_iso(), "status": data.get("status"), "collected": False,
        }  # fmt: skip
        ctx.record.manifest_extra["batches"].append(part)
        self._publish_progress(ctx)
        ctx.record.write_manifest("submitted")  # saved immediately so a restart can resume

    def _publish_progress(self, ctx, counts: dict | None = None) -> None:
        parts = ctx.record.manifest_extra["batches"]
        ctx.record.progress_extra["batch_ids"] = [p["id"] for p in parts if not p.get("collected")]
        ctx.record.progress_extra["batch_status"] = {p["id"]: p.get("status") for p in parts}
        if counts:
            ctx.record.progress_extra["batch_request_counts"] = counts  # lags; an estimate only
        ctx.record.write_progress()

    # --- polling ----------------------------------------------------------------------

    async def _poll(self, ctx, part) -> dict:
        wait = ctx.settings.batch_poll_s
        delay = wait
        not_found = 0
        while True:
            resp = await self.http.get(f"/batches/{part['id']}")
            if resp.status_code == 404 and not_found < NOT_FOUND_RETRIES:
                # Seen live: a batch can 404 for a moment right after the submit returned its id.
                not_found += 1
                await asyncio.sleep(min(wait, 5))
                continue
            if resp.status_code == 429:
                delay = max(delay * 2, 1.0) if wait else 0  # back off when told to slow down
                await asyncio.sleep(delay)
                continue
            if resp.status_code >= 400:
                raise BatchApiError(f"Polling batch {part['id']} failed: HTTP {resp.status_code}")
            delay = wait
            data = resp.json()
            part["status"] = data.get("status")
            self._publish_progress(ctx, data.get("request_counts"))
            ctx.record.write_manifest("submitted")
            if part["status"] in FINAL_STATUSES:
                return data
            await asyncio.sleep(wait)

    # --- results ----------------------------------------------------------------------

    async def _fetch_results(self, ctx, part) -> dict[str, dict]:
        """GET every results page, appending each page's lines to batch_output.jsonl first."""
        raw_path = ctx.record.dir / RAW_OUTPUT
        saved = set(self._read_raw(raw_path))
        results: dict[str, dict] = {}
        cursor = None
        while True:
            params = {"limit": RESULTS_PAGE}
            if cursor:
                params["cursor"] = cursor
            resp = await self.http.get(f"/batches/{part['id']}/results", params=params)
            if resp.status_code >= 400:
                break  # a failed or expired batch may have no results at all
            page = resp.json()
            items = page.get("data") or page.get("results") or []
            with raw_path.open("a", encoding="utf-8") as f:  # saved before anything is parsed
                for item in items:
                    cid = item.get("custom_id") if isinstance(item, dict) else None
                    if cid is None or cid not in saved:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        saved.add(cid)
                f.flush()
            for item in items:
                results[item["custom_id"]] = item
            if not page.get("has_more"):
                break
            cursor = page.get("next_cursor")
        return results

    @staticmethod
    def _read_raw(path) -> dict[str, dict]:
        """custom_id -> result line from batch_output.jsonl (the last line for an id wins)."""
        results: dict[str, dict] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    results[item.get("custom_id")] = item
        return results

    def _record_batch_spend(self, ctx, part) -> None:
        """The batch's real cost goes to spend.jsonl once, whether or not any row parses."""
        cost = part.get("cost_usd")
        if cost is None:
            return
        if append_batch_spend_once(
            ctx.settings.spend_path, part["id"], ctx.batch.name, ctx.batch.model,
            ctx.batch.provider, float(cost),
        ):  # fmt: skip
            ctx.since_approval += float(cost)

    @staticmethod
    def _reported_cost(part, info) -> None:
        """OpenRouter reports one cost for the whole batch in the batch status."""
        cost = (info.get("usage") or {}).get("cost")
        if cost is not None:
            part["cost_usd"] = float(cost)
            part["usage"] = info.get("usage")

    def _parse(self, ctx, item) -> dict:
        return self._parse_item(item, ctx.prices, ctx.split_think_tags)

    def _settle_cost(self, part, parsed) -> None:
        self._apportion_cost(parsed, part.get("cost_usd"))

    @staticmethod
    def _parse_item(item, prices, split_think_tags=False) -> dict:
        """One result line -> logged fields. Raises BatchItemError with a readable message."""
        response = item.get("response") or {}
        if item.get("error") or response.get("status_code", 200) != 200:
            raise ValueError(f"BatchError: {item.get('error') or response.get('body')}")
        body = response.get("body")
        if isinstance(body, str):
            body = json.loads(body)
        return read_body(body, prices, split_think_tags)

    async def _finish_part(self, ctx, part, by_hash) -> None:
        if ctx.offline:
            results = self._read_raw(ctx.record.dir / RAW_OUTPUT)
            if not results:
                raise BatchApiError(f"No {RAW_OUTPUT} in {ctx.record.dir}; cannot re-parse offline.")
            info = {}
        else:
            info = await self._poll(ctx, part)
            results = await self._fetch_results(ctx, part)  # raw lines hit the disk here
            self._reported_cost(part, info)
            ctx.record.write_manifest("submitted")
        self._record_batch_spend(ctx, part)  # independent of row parsing
        latest = latest_rows(ctx.record.calls_path)
        good = {r["request_hash"] for r in latest.values() if r["status"] in ("ok", "cached")}
        old_rows: dict[str, list[dict]] = {}
        for r in latest.values():
            if r["status"] == "error":
                old_rows.setdefault(r["request_hash"], []).append(r)
        parsed: dict[str, dict] = {}
        errors: dict[str, str] = {}
        for key in part["hashes"]:
            if key in good:
                continue
            item = results.get(key)
            if item is None:
                errors[key] = f"BatchError: no result returned (batch {part['status']})"
                continue
            try:
                parsed[key] = self._parse(ctx, item)
            except (MalformedResponse, ValueError, KeyError, TypeError, AttributeError) as exc:
                msg = str(exc)
                errors[key] = msg if msg.startswith("BatchError") else f"{type(exc).__name__}: {msg}"
        self._settle_cost(part, parsed)
        self._record_batch_spend(ctx, part)  # again: a no-op if the batch cost was already known
        end = now_iso()
        for key in part["hashes"]:
            if key in good:
                continue
            old = old_rows.get(key, [])
            if key not in parsed and any(o.get("error") == errors[key] for o in old):
                continue  # same failure as already logged; don't pad the history
            for o in old:  # the new row supersedes it in the counts; calls.jsonl keeps both
                ctx.record.uncount(o["status"], o.get("cost_usd") or 0.0)
            first, *dups = by_hash[key]
            row = ctx.base_row(first, key)
            row.update(timestamp_start=part["submitted_at"], timestamp_end=end, attempts=1)
            if key in parsed:
                row.update(parsed[key], status="ok")
                ctx.cache.put(key, {k: row[k] for k in parsed[key]})
            else:
                row.update(status="error", error=errors[key])
            ctx.finish_row(row, ledger=False)
            for dup in dups:  # identical requests were sent once; the rest are free repeats
                if row_identity(ctx.base_row(dup, key)) not in latest:
                    ctx.log_if_cached(dup, key)
        part["collected"] = True
        ctx.record.manifest_extra.pop("error", None)  # an earlier interrupted attempt's error
        self._publish_progress(ctx)
        ctx.record.write_manifest("submitted")

    @staticmethod
    def _good_hashes(ctx) -> set[str]:
        rows = latest_rows(ctx.record.calls_path).values()
        return {r["request_hash"] for r in rows if r["status"] in ("ok", "cached")}

    @staticmethod
    def _apportion_cost(parsed: dict[str, dict], batch_cost) -> None:
        """Only the whole batch's cost is reported, so share it out by token count."""
        if batch_cost is None or not parsed:
            return
        weights = {
            k: (v["prompt_tokens"] or 0) + (v["completion_tokens"] or 0) for k, v in parsed.items()
        }
        total = sum(weights.values())
        for key, result in parsed.items():
            share = weights[key] / total if total else 1 / len(parsed)
            result["cost_usd"] = float(batch_cost) * share
            result["cost_source"] = "batch_apportioned"
