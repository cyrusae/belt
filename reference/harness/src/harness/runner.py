"""run_batch: sends a batch through one OpenAI-compatible client, safely.

Safety features: per-request timeout, retries with backoff, a circuit breaker,
a cache so nothing is paid for twice, a per-batch cost cap, and a cumulative
spend checkpoint that needs a human `harness approve`. The way requests are sent
(sync, flex or batch) lives in harness/modes/.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
import httpx
import openai

from harness import anthropic_api, modal_cost
from harness.cache import Cache, request_hash
from harness.config import Provider, Settings, load_env
from harness.engine import CALL_FIELDS, MalformedResponse, RefusedToRun, RunContext
from harness.estimate import Estimate, estimate_batch, model_prices
from harness.models import Batch
from harness.modes import get_mode
from harness.modes.batch import BatchApiError, find_resumable_run
from harness.pins import require_pin
from harness.preflight import check_mode, preflight
from harness.records import RunRecord, exit_code_for
from harness.spend import append_budget_override, append_spend, spend_since_last_approval

__all__ = [
    "CALL_FIELDS", "BatchApiError", "BatchResult", "MalformedResponse", "RefusedToRun",
    "arun_batch", "check_checkpoint", "run_batch",
]  # fmt: skip


@dataclass
class BatchResult:
    state: str  # "finished", "aborted_circuit_breaker", "stopped_checkpoint", ...
    run_dir: Path
    estimate: Estimate
    counts: dict
    total_cost_usd: float
    not_run: int
    status: str = "completed"  # completed | completed_with_errors | failed
    reasoning_unsaved: int = 0  # ok rows with reasoning_tokens > 0 but no saved reasoning text

    @property
    def exit_code(self) -> int:
        """0 = fine, 1 = finished with some errors, 2 = all errored or stopped early."""
        return exit_code_for(self.status, self.state, self.counts)


def check_checkpoint(settings: Settings, source: str = "openrouter") -> None:
    checkpoint = settings.source_limits(source).checkpoint_usd
    if checkpoint is None:
        return
    since = spend_since_last_approval(settings.spend_path, source)
    if since >= checkpoint:
        raise RefusedToRun(
            f"${since:.2f} has been spent on {source} since the last approval (the {source} "
            f"checkpoint is ${checkpoint:.2f}). A human must run: "
            f"harness approve --source {source} --note \"...\""
        )


async def arun_batch(
    batch: Batch,
    approve: bool = False,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    resume_dir: Path | None = None,
    strict_preflight: bool | None = None,
    offline: bool = False,
    over_budget: bool = False,
) -> BatchResult:
    """Run a batch. Raises RefusedToRun if it needs a human's OK first.

    `over_budget=True` lets a batch run although its worst case crosses the source's total budget
    (`[spend.<source>] budget_usd`); the override is written to spend.jsonl. Caps and checkpoints
    still apply.

    `offline=True` (batch mode, with `resume_dir`) only re-parses the saved batch_output.jsonl:
    no network calls at all.
    """
    settings = settings or Settings.load()
    load_env(settings.root)
    if batch.provider not in settings.providers:
        raise ValueError(f"Unknown provider '{batch.provider}'. Known: {sorted(settings.providers)}")
    provider: Provider = settings.providers[batch.provider]
    check_mode(batch, provider)
    require_pin(batch, provider)
    mapping = anthropic_api.validate_batch(batch, provider) if provider.api == "anthropic" else None

    if resume_dir is None and batch.mode == "batch":
        # An earlier pass may have submitted this batch already: poll it, don't pay twice.
        hashes = {request_hash(batch, r) for r in batch.requests}
        resume_dir = find_resumable_run(settings.root, batch, hashes)
    if offline and (resume_dir is None or batch.mode != "batch"):
        raise ValueError("offline re-parsing needs a batch-mode run folder (resume_dir).")
    if offline and not (Path(resume_dir) / "batch_output.jsonl").is_file():
        raise ValueError(f"No batch_output.jsonl in {resume_dir}; cannot re-parse offline.")
    resuming = resume_dir is not None
    if not resuming:
        check_checkpoint(settings, batch.provider)
    if offline:
        est = Estimate(len(batch.requests), 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, "batch", False, 0.0, False)
    else:
        preflight(batch, settings, transport, strict_preflight)  # model/pin/mode exist upstream?
        est = estimate_batch(batch, settings=settings, transport=transport, preflight_check=False)
    if not resuming:
        if est.n_to_run and not est.priced and not provider.free and not approve:
            raise RefusedToRun(
                f"No price known for model '{batch.model}', so the cost cannot be checked. "
                "Add it under [prices] in harness.toml, or re-run with approve=True / --approve."
            )
        if est.exceeds_cap and not approve:
            raise RefusedToRun(
                f"Worst-case cost ${est.worst_usd:.2f} is over the ${est.batch_cap_usd:.2f} "
                f"{est.source} batch cap. Re-run with approve=True / --approve once a human agrees."
            )
        if est.exceeds_budget:
            if not over_budget:
                raise RefusedToRun(
                    f"Worst-case cost ${est.worst_usd:.2f} on top of ${est.spent_usd:.2f} already "
                    f"spent would cross the ${est.budget_usd:.2f} {est.source} budget. Re-run with "
                    "over_budget=True / --over-budget once a human agrees."
                )
            append_budget_override(
                settings.spend_path, batch.name, est.source, est.worst_usd, est.spent_usd,
                est.budget_usd,
            )  # fmt: skip
        if est.exceeds_personal_budget:
            if not over_budget:
                raise RefusedToRun(
                    f"Worst-case cost ${est.worst_usd:.2f} on top of ${est.personal_spent_usd:.2f} "
                    f"already spent by account '{est.account}' on {est.source} (all repos) would "
                    f"cross your ${est.personal_budget_usd:.2f} personal budget "
                    "(HARNESS_BUDGET_*_USD). Re-run with over_budget=True / --over-budget once "
                    "a human agrees."
                )
            append_budget_override(
                settings.spend_path, batch.name, est.source, est.worst_usd,
                est.personal_spent_usd, est.personal_budget_usd, scope="account",
            )  # fmt: skip

    mode = get_mode(batch.mode, provider)
    timeout_s = batch.timeout_s or mode.default_timeout(settings)
    cache = Cache(settings.cache_path)
    if provider.api == "anthropic":
        client = anthropic.AsyncAnthropic(
            api_key="offline" if offline else provider.resolve_api_key(),
            base_url=provider.resolve_base_url(),  # explicit: ignores ANTHROPIC_BASE_URL
            max_retries=0,  # the harness retries itself (honouring retry-after, logging attempts)
            timeout=timeout_s,
            http_client=anthropic.DefaultAsyncHttpxClient(transport=transport) if transport else None,
        )
    else:
        client = openai.AsyncOpenAI(
            base_url="http://offline.invalid/v1" if offline
            else provider.resolve_base_url(batch.model, settings.modal.get("endpoints")),
            api_key="offline" if offline else provider.resolve_api_key(),
            default_headers=provider.default_headers or None,
            max_retries=0,
            timeout=timeout_s,
            http_client=httpx.AsyncClient(transport=transport) if transport else None,
        )
    prices = None if offline else model_prices(batch, settings, cache, transport)
    record = RunRecord(
        settings.root, batch.name, batch.out_dir, total=len(batch.requests),
        config={"batch": batch.model_dump(exclude={"requests"}), "n_requests": len(batch.requests),
                "estimate": est.to_dict(), "approved": approve},
        resume_dir=resume_dir or None, trackio_project=settings.trackio_project,
    )  # fmt: skip
    ctx = RunContext(batch, settings, provider, record, cache, client, prices, est, timeout_s)
    ctx.transport = transport
    ctx.offline = offline
    if mapping is not None:  # which reasoning mapping / price table this run used
        record.manifest_extra.setdefault("anthropic", mapping)
    ticker = asyncio.create_task(_ticker(ctx))
    state = None
    t_run = time.monotonic()
    try:
        await mode.run(ctx)
    except BatchApiError as exc:
        state = "failed"
        record.manifest_extra["error"] = str(exc)
        raise
    finally:
        ctx.rollup.flush()  # the run's total reaches the ledger on every exit path
        ticker.cancel()
        await client.close()
        cache.close()
        if state:
            record.finish(state)
    if provider.billing == "gpu_time":
        _record_modal(ctx, str(client.base_url).rstrip("/"), time.monotonic() - t_run, transport)
    state = ctx.stop or "finished"
    not_run = max(len(batch.requests) - record.counts["done"], 0)
    if ctx.reasoning_unsaved:
        msg = (
            f"{ctx.reasoning_unsaved} row(s) used reasoning tokens but have no saved reasoning "
            "text (the model returned none, or only an encrypted block). See `reasoning_kind`."
        )
        ctx.warn_once("reasoning_unsaved", msg)
        record.manifest_extra["reasoning_unsaved"] = ctx.reasoning_unsaved
    record.finish(state, not_run=not_run)
    return BatchResult(
        state, record.dir, est, record.counts, record.counts["spend_usd"], not_run, record.status,
        ctx.reasoning_unsaved,
    )


def _record_modal(ctx: RunContext, base_url: str, wall_s: float, transport) -> None:
    """Modal bills GPU time: log the served model + pinned revision and an estimated cost."""
    settings, batch, record = ctx.settings, ctx.batch, ctx.record
    served = modal_cost.fetch_served_model(base_url, ctx.client.api_key, batch.model, transport)
    info: dict = {
        "base_url": base_url, "served_model": served,
        "pinned_revision": (settings.modal.get("revisions") or {}).get(batch.model),
    }  # fmt: skip
    if served and served.get("root") not in (None, batch.model):
        ctx.warn_once("modal_root", f"Server reports root {served['root']!r}, expected {batch.model!r}.")
    if not info["pinned_revision"]:
        ctx.warn_once("modal_revision", f"No pinned revision for {batch.model} in [modal.revisions].")
    sent = record.counts["done"] - record.counts["cached"]
    if sent > 0:
        est = modal_cost.estimate_cost_usd(settings, batch.model, wall_s)
        info["cost"] = est
        append_spend(
            settings.spend_path, batch.name, batch.model, batch.provider, est["cost_usd"],
            cost_source="modal_gpu_estimated", gpu=est["gpu"], wall_s=est["wall_s"],
        )  # fmt: skip
        record.counts["spend_usd"] += est["cost_usd"]
    record.manifest_extra["modal"] = info


async def _ticker(ctx: RunContext) -> None:
    while True:
        ctx.record.write_progress()
        await asyncio.sleep(ctx.settings.progress_interval_s)


def run_batch(
    batch: Batch,
    approve: bool = False,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    resume_dir: Path | None = None,
    strict_preflight: bool | None = None,
    offline: bool = False,
    over_budget: bool = False,
) -> BatchResult:
    """Blocking version of arun_batch for scripts."""
    return asyncio.run(
        arun_batch(
            batch, approve, settings, transport, resume_dir, strict_preflight, offline, over_budget
        )
    )
