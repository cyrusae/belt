"""Cost estimate for a batch, before any money is spent.

Prices come from OpenRouter's public model list (cached for one day) or from the
[prices] table in harness.toml. Input tokens are guessed as characters / 4, which
errs on the high side. The cap check always uses the full sync price as the worst case,
even for flex and batch (conservative on purpose); `expected_usd` shows the discounted figure.
Output is guessed from max_tokens: the worst case uses all of it, the typical case half.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import httpx

from harness.cache import Cache, request_hash
from harness.config import Provider, Settings, load_env
from harness.models import Batch, DecisionRequest, Request

BATCH_DISCOUNT = 0.5  # OpenRouter batch is typically 50% off
DEFAULT_MAX_TOKENS = 1024  # assumed when a request sets no max_tokens


@dataclass
class Estimate:
    n_requests: int
    n_cached: int
    n_to_run: int
    input_tokens: int
    worst_output_tokens: int
    typical_output_tokens: int
    worst_usd: float
    typical_usd: float
    expected_usd: float  # typical case at the mode's discount (batch: about 50%)
    mode: str
    priced: bool  # False if no price was found for the model
    batch_cap_usd: float | None  # cap for this batch's funding source; None = free, no cap
    exceeds_cap: bool
    source: str = ""  # funding source (provider name) the money comes from
    spent_usd: float = 0.0  # spent so far from this source (all time, this repo)
    budget_usd: float | None = None  # optional total budget for this source
    remaining_after_usd: float | None = None  # budget - spent - worst case; None without a budget
    exceeds_budget: bool = False  # spent + worst case would cross the budget
    account: str = ""  # whose keys pay (HARNESS_ACCOUNT)
    personal_budget_usd: float | None = None  # HARNESS_BUDGET_<SOURCE>_USD, if set
    personal_spent_usd: float = 0.0  # this account's spend on this source, all sibling repos
    personal_remaining_after_usd: float | None = None
    exceeds_personal_budget: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def fetch_prices(
    provider: Provider, settings: Settings, cache: Cache, transport=None, decisions: bool = False
) -> dict:
    """Per-token prices {model_id: {"prompt": float, "completion": float}}, cached one day.

    `decisions=True` lists with `?output_modalities=all`: OpenRouter's default listing hides
    decision models (TypeSafe Jev).
    """
    if not provider.supports_pricing_api:
        return {}
    cache_key = f"{provider.name}:all-modalities" if decisions else provider.name
    cached = cache.get_prices(cache_key)
    if cached is not None:
        return cached
    try:
        with httpx.Client(transport=transport, timeout=30) as client:
            resp = client.get(
                f"{provider.resolve_base_url()}/models",
                params={"output_modalities": "all"} if decisions else None,
            )
            resp.raise_for_status()
            rows = resp.json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        return {}  # price list unavailable; the estimate will say "unpriced"
    prices = {}
    for row in rows:
        if provider.pin_style == "model_suffix":  # HF: one price per (model, provider), per 1M tokens
            for entry in row.get("providers", []):
                p = entry.get("pricing") or {}
                try:
                    prices[f"{row['id']}:{entry['provider']}"] = {
                        "prompt": float(p["input"]) / 1e6, "completion": float(p["output"]) / 1e6,
                    }  # fmt: skip
                except (KeyError, TypeError, ValueError):
                    continue
            continue
        p = row.get("pricing") or {}
        try:
            prices[row["id"]] = {"prompt": float(p["prompt"]), "completion": float(p["completion"])}
        except (KeyError, TypeError, ValueError):
            continue
    cache.put_prices(cache_key, prices)
    return prices


def model_prices(batch: Batch, settings: Settings, cache: Cache, transport=None) -> dict | None:
    """{"prompt":..., "completion":...} per token for this batch's model, or None if unknown."""
    provider = settings.providers[batch.provider]
    if provider.api == "anthropic" and batch.model in provider.price_table:
        row = provider.price_table[batch.model]  # USD per million tokens, standard (non-batch) rate
        return {"prompt": row["input"] / 1e6, "completion": row["output"] / 1e6}
    if batch.model in settings.prices:
        return settings.prices[batch.model]
    if provider.api_model(batch.model, batch.provider_pin) in settings.prices:
        return settings.prices[provider.api_model(batch.model, batch.provider_pin)]
    if provider.free:
        return {"prompt": 0.0, "completion": 0.0}
    key = provider.api_model(batch.model, batch.provider_pin)
    return fetch_prices(provider, settings, cache, transport, batch.is_decision).get(key)


def input_tokens_guess(req: Request | DecisionRequest) -> int:
    if isinstance(req, DecisionRequest):
        # Measured live: about 0.45 tokens per character plus ~200 fixed tokens (Jev's own
        # tokenizer, JSON structure). chars / 2 + 300 stays above that, so the estimate is safe.
        return len(json.dumps([req.state, req.questions], ensure_ascii=False)) // 2 + 300
    chars = 0
    for message in req.messages:
        content = message.get("content") or ""
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        chars += len(str(content))
    return -(-chars // 4)  # ceiling division


def max_tokens_of(req: Request | DecisionRequest) -> int:
    if isinstance(req, DecisionRequest):
        return 0  # decision models bill input tokens only; the answer is small and priced at $0
    return int(
        req.params.get("max_tokens") or req.params.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
    )


def _finish(est: Estimate, settings: Settings, source: str) -> Estimate:
    """Fill in the funding-source fields: cap, spent so far, budget and what is left."""
    from harness.spend import account_source_spend, current_account, personal_budget, total_spend

    limits = settings.source_limits(source)
    est.source = source
    est.batch_cap_usd = limits.batch_cap_usd
    est.exceeds_cap = limits.batch_cap_usd is not None and est.worst_usd > limits.batch_cap_usd
    est.spent_usd = total_spend(settings.spend_path, source)
    est.budget_usd = limits.budget_usd
    if limits.budget_usd is not None:
        est.remaining_after_usd = limits.budget_usd - est.spent_usd - est.worst_usd
        est.exceeds_budget = est.remaining_after_usd < 0
    est.account = current_account(settings.root)
    est.personal_budget_usd = personal_budget(source)
    if est.personal_budget_usd is not None:
        est.personal_spent_usd = account_source_spend(settings.root, est.account, source)
        est.personal_remaining_after_usd = (
            est.personal_budget_usd - est.personal_spent_usd - est.worst_usd
        )
        est.exceeds_personal_budget = est.personal_remaining_after_usd < 0
    return est


def estimate_batch(
    batch: Batch,
    settings: Settings | None = None,
    transport=None,
    strict_preflight: bool | None = None,
    preflight_check: bool = True,
) -> Estimate:
    settings = settings or Settings.load()
    load_env(settings.root)
    if batch.provider not in settings.providers:
        raise ValueError(f"Unknown provider '{batch.provider}'. Known: {sorted(settings.providers)}")
    if preflight_check:  # refuse a model/provider/mode that does not exist upstream
        from harness.preflight import preflight

        preflight(batch, settings, transport, strict_preflight)
    cache = Cache(settings.cache_path)
    try:
        prices = model_prices(batch, settings, cache, transport)
        n_cached = in_tok = worst_out = typical_out = 0
        for req in batch.requests:
            if cache.get(request_hash(batch, req)) is not None:
                n_cached += 1
                continue
            in_tok += input_tokens_guess(req)
            worst_out += max_tokens_of(req)
            typical_out += max_tokens_of(req) // 2
    finally:
        cache.close()
    provider = settings.providers[batch.provider]
    if provider.billing == "gpu_time":  # Modal: GPU time, not tokens
        from harness import modal_cost

        n_run = len(batch.requests) - n_cached
        mean_max = worst_out / n_run if n_run else 0
        conc = batch.concurrency or settings.concurrency
        wall = modal_cost.pre_run_wall_s(n_run, conc, mean_max)
        gpu_usd = modal_cost.estimate_cost_usd(settings, batch.model, wall)["cost_usd"] if n_run else 0.0
        return _finish(Estimate(
            n_requests=len(batch.requests), n_cached=n_cached, n_to_run=n_run,
            input_tokens=in_tok, worst_output_tokens=worst_out,
            typical_output_tokens=typical_out, worst_usd=gpu_usd, typical_usd=gpu_usd,
            expected_usd=gpu_usd, mode=batch.mode, priced=True,
            batch_cap_usd=None, exceeds_cap=False,
        ), settings, batch.provider)  # fmt: skip
    p = prices or {"prompt": 0.0, "completion": 0.0}
    worst = in_tok * p["prompt"] + worst_out * p["completion"]
    typical = in_tok * p["prompt"] + typical_out * p["completion"]
    return _finish(Estimate(
        n_requests=len(batch.requests),
        n_cached=n_cached,
        n_to_run=len(batch.requests) - n_cached,
        input_tokens=in_tok,
        worst_output_tokens=worst_out,
        typical_output_tokens=typical_out,
        worst_usd=worst,
        typical_usd=typical,
        expected_usd=typical * (provider.batch_discount if provider.api == "anthropic" else BATCH_DISCOUNT)
        if batch.mode == "batch" else typical,
        mode=batch.mode,
        priced=prices is not None,
        batch_cap_usd=None,
        exceeds_cap=False,
    ), settings, batch.provider)
