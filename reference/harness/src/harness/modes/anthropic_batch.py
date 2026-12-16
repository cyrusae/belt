"""batch mode for the Anthropic provider: the Message Batches API (50% off, up to 24 hours).

Same lifecycle as the OpenRouter batch mode (modes/batch.py, which this extends): submit, save
the batch id in manifest.json at once, poll `processing_status` until `ended`, save every raw
result line to batch_output.jsonl BEFORE parsing, then parse. `harness batch-collect` and
`--offline` re-parse work from the saved file. Unlike OpenRouter, Anthropic reports no cost, so
each row's cost is computed from its own usage (exact, not apportioned) and the batch total is
written to spend.jsonl once, with cost_source "estimated_from_usage".
"""

from __future__ import annotations

import asyncio
import json
import random

import anthropic

from harness import anthropic_api
from harness.modes.batch import (
    NOT_FOUND_RETRIES,
    RAW_OUTPUT,
    BatchApiError,
    BatchMode,
)
from harness.spend import append_batch_spend_once, now_iso

MAX_BATCH_REQUESTS = 100_000  # Anthropic limit per batch
MAX_BATCH_BYTES = 200_000_000  # Anthropic limit is 256 MB; stay under it


class AnthropicBatchMode(BatchMode):
    name = "batch"

    async def run(self, ctx) -> None:
        self.ctx = ctx
        parts = ctx.record.manifest_extra.setdefault("batches", [])
        by_hash = self._unique_requests(ctx)
        if ctx.offline:  # re-parse batch_output.jsonl; no network, nothing submitted
            if not parts:
                raise BatchApiError("Nothing to re-parse offline: this run has no saved batch ids.")
            for part in parts:
                await self._finish_part(ctx, part, by_hash)
            return
        batch_file = ctx.record.dir / "batch.json"  # lets `harness batch-collect` finish later
        if not batch_file.is_file():
            batch_file.write_text(ctx.batch.model_dump_json(), encoding="utf-8")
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
            if not part.get("collected") or any(h not in good for h in part["hashes"]):
                await self._finish_part(ctx, part, by_hash)

    # --- submitting -------------------------------------------------------------------

    def _chunks(self, ctx, keyed):
        """Split into groups under Anthropic's per-batch request and byte limits."""
        group, size = [], 0
        for key, req in keyed:
            item = {"custom_id": key, "params": anthropic_api.build_kwargs(ctx.batch, ctx.provider, req)}
            n = len(json.dumps(item))
            if group and (len(group) >= MAX_BATCH_REQUESTS or size + n > MAX_BATCH_BYTES):
                yield group
                group, size = [], 0
            group.append((key, item))
            size += n
        if group:
            yield group

    async def _submit(self, ctx, keyed) -> None:
        for group in self._chunks(ctx, keyed):
            await self._submit_group(ctx, group)

    async def _submit_group(self, ctx, group) -> None:
        requests = [item for _, item in group]
        attempt = 0
        while True:
            try:
                created = await ctx.client.messages.batches.create(requests=requests)
                break
            except anthropic.APIStatusError as exc:
                if exc.status_code == 413 and len(group) > 1:
                    mid = len(group) // 2
                    await self._submit_group(ctx, group[:mid])
                    await self._submit_group(ctx, group[mid:])
                    return
                fatal = anthropic_api._fatal(exc)
                if fatal is not None:
                    raise BatchApiError(f"Batch submit failed: {fatal}") from exc
                if not anthropic_api.is_retryable(exc) or attempt >= ctx.max_retries:
                    raise BatchApiError(f"Batch submit failed: HTTP {exc.status_code} {exc}") from exc
                await self._backoff(ctx, exc, attempt)
                attempt += 1
            except anthropic.APIConnectionError as exc:
                if attempt >= ctx.max_retries:
                    raise BatchApiError(f"Batch submit failed: {exc}") from exc
                await self._backoff(ctx, exc, attempt)
                attempt += 1
        part = {
            "id": created.id, "hashes": [k for k, _ in group], "submitted_at": now_iso(),
            "status": created.processing_status, "collected": False,
        }  # fmt: skip
        ctx.record.manifest_extra["batches"].append(part)
        self._publish_progress(ctx)
        ctx.record.write_manifest("submitted")  # saved immediately so a restart can resume

    @staticmethod
    async def _backoff(ctx, exc, attempt) -> None:
        delay = ctx.settings.backoff_base_s * (2**attempt) * (0.5 + random.random() / 2)
        await asyncio.sleep(max(delay, anthropic_api.retry_after_s(exc) or 0.0))

    # --- polling ----------------------------------------------------------------------

    async def _poll(self, ctx, part):
        wait = ctx.settings.batch_poll_s
        not_found = errors = 0
        while True:
            try:
                info = await ctx.client.messages.batches.retrieve(part["id"])
            except anthropic.NotFoundError as exc:
                if not_found >= NOT_FOUND_RETRIES:  # a just-submitted batch may 404 briefly
                    raise BatchApiError(f"Batch {part['id']} not found: {exc}") from exc
                not_found += 1
                await asyncio.sleep(min(wait, 5))
                continue
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
                fatal = anthropic_api._fatal(exc)
                if fatal is not None or not anthropic_api.is_retryable(exc) or errors >= ctx.max_retries:
                    raise BatchApiError(f"Polling batch {part['id']} failed: {exc}") from exc
                await self._backoff(ctx, exc, errors)
                errors += 1
                continue
            errors = 0
            part["status"] = info.processing_status
            self._publish_progress(ctx, info.request_counts.model_dump())
            ctx.record.write_manifest("submitted")
            if info.processing_status == "ended":
                return info
            await asyncio.sleep(wait)

    # --- results ----------------------------------------------------------------------

    async def _fetch_results(self, ctx, part) -> dict[str, dict]:
        """Stream the JSONL results, appending each line to batch_output.jsonl first."""
        raw_path = ctx.record.dir / RAW_OUTPUT
        saved = set(self._read_raw(raw_path))
        results: dict[str, dict] = {}
        try:
            decoder = await ctx.client.messages.batches.results(part["id"])
            with raw_path.open("a", encoding="utf-8") as f:  # saved before anything is parsed
                async for entry in decoder:
                    item = entry.model_dump(mode="json")
                    if item["custom_id"] not in saved:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f.flush()
                        saved.add(item["custom_id"])
                    results[item["custom_id"]] = item
        except anthropic.APIStatusError:
            pass  # a canceled or expired batch may have no results at all
        return results

    def _reported_cost(self, part, info) -> None:
        pass  # Anthropic reports no cost; it is computed from usage (see _record_batch_spend)

    def _parse(self, ctx, item) -> dict:
        result = item.get("result") or {}
        if result.get("type") != "succeeded":
            detail = result.get("error")
            raise ValueError(
                f"BatchError: {result.get('type')}" + (f": {json.dumps(detail)}" if detail else "")
            )
        parsed = anthropic_api.read_message(
            result["message"], ctx.provider, ctx.batch.model, ctx.prices, batch=True
        )
        anthropic_api.note_served(ctx, parsed["served_model"])
        return parsed

    def _settle_cost(self, part, parsed) -> None:
        pass  # row costs are exact (computed per request from its usage), nothing to apportion

    def _record_batch_spend(self, ctx, part) -> None:
        """The batch's cost (sum of per-request usage costs) goes to spend.jsonl once."""
        total, seen = 0.0, False
        raw = self._read_raw(ctx.record.dir / RAW_OUTPUT)
        for key in part["hashes"]:
            result = (raw.get(key) or {}).get("result") or {}
            if result.get("type") != "succeeded":
                continue  # errored, canceled and expired requests are not billed
            cost = anthropic_api.cost_from_usage(
                result["message"].get("usage") or {}, ctx.provider, ctx.batch.model, ctx.prices, True
            )
            if cost is not None:
                total, seen = total + cost, True
        if not seen:
            return
        part["cost_usd"] = total
        if append_batch_spend_once(
            ctx.settings.spend_path, part["id"], ctx.batch.name, ctx.batch.model,
            ctx.batch.provider, total, cost_source="estimated_from_usage",
        ):  # fmt: skip
            ctx.since_approval += total
