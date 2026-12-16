"""sync mode: ordinary chat requests, several at once."""

from __future__ import annotations

import asyncio
import time

from harness.models import DecisionRequest
from harness.modes import Mode
from harness.spend import now_iso


class SyncMode(Mode):
    name = "sync"

    async def call(self, ctx, req, row) -> tuple[dict, int]:
        """Make the request. Flex mode overrides this."""
        if ctx.provider.api == "anthropic":
            from harness import anthropic_api

            return await anthropic_api.call_with_retries(ctx, req)
        if isinstance(req, DecisionRequest):
            return await ctx.decision_with_retries(req)
        return await ctx.call_with_retries(req)

    async def run(self, ctx) -> None:
        sem = asyncio.Semaphore(ctx.concurrency)
        await asyncio.gather(*(self.process(ctx, r, sem) for r in ctx.batch.requests))

    async def process(self, ctx, req, sem) -> None:
        key = ctx.hash_of(req)
        if ctx.log_if_cached(req, key):
            return
        async with sem:
            if ctx.stop:
                return
            row = ctx.base_row(req, key)
            row["timestamp_start"] = now_iso()
            t0 = time.monotonic()
            try:
                result, attempts = await self.call(ctx, req, row)
                row.update(result, status="ok", attempts=attempts)
                ctx.consecutive_failures = 0
                ctx.cache.put(key, {k: row[k] for k in result})
            except Exception as exc:  # noqa: BLE001 - every failure becomes a logged record
                row.update(
                    status="error", error=f"{type(exc).__name__}: {exc}",
                    attempts=getattr(exc, "attempts", 1),
                )  # fmt: skip
                ctx.consecutive_failures += 1
                if ctx.consecutive_failures >= ctx.breaker:
                    ctx.stop = "aborted_circuit_breaker"
                if getattr(exc, "fatal_state", None):
                    ctx.stop = exc.fatal_state
            row["latency_ms"] = round((time.monotonic() - t0) * 1000)
            row["timestamp_end"] = now_iso()
        ctx.finish_row(row)
