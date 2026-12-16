"""Preflight: refuse a bad model/provider/mode combination before any paid call.

Only free GET listing calls are made (cached for an hour in the repo-local cache):
- OpenRouter sync/flex: `GET /models/<id>/endpoints`. A row is a flex endpoint when
  `service_tier == "flex"` or its `tag` ends in `/flex`.
- OpenRouter batch: `GET /models/<id>:batch/endpoints`. Batch pricing is listed as a separate
  `<id>:batch` model (in `GET /models` it has `endpoints == ["/api/v1/batches"]`); its endpoint
  rows are exactly the providers that serve the model in batch. No batch variant gives
  an empty list (the listing answers 200 with `endpoints: []`).
- HF: `GET /v1/models` lists each model's `providers`. Sync only.
- Modal: config only (no call; a call would cold-start a GPU).
- Decision models (System One, e.g. TypeSafe Jev; `output_modalities == ["decisions"]`) are hidden
  from the default `GET /models`; they are read with `GET /models?output_modalities=all`.
  They are served on `POST /api/alpha/decisions` only: sync mode, DecisionRequest only, and a
  chat batch aimed at one is refused (and vice versa).
If a listing cannot be read the check is skipped with a loud warning, or refused when strict.
"""

from __future__ import annotations

import logging
from contextlib import closing
from dataclasses import dataclass

import httpx

from harness.cache import Cache
from harness.config import Provider, Settings, load_env
from harness.engine import RefusedToRun
from harness.models import Batch
from harness.pins import _names_of_endpoint

log = logging.getLogger("harness")

LISTING_MAX_AGE_S = 60 * 60
MODES = ("sync", "flex", "batch")


@dataclass
class Support:
    """Which providers serve one model in which mode. `None` for a mode means 'not checkable'."""

    model: str
    provider: str
    sync: set[str] | None = None
    flex: set[str] | None = None
    batch: set[str] | None = None
    decision_only: bool | None = None  # True: output_modalities == ["decisions"]; None: unknown
    output_modalities: list[str] | None = None
    note: str = ""  # e.g. the Modal endpoint URL, or why nothing could be checked


@dataclass
class PreflightReport:
    ok: bool = True
    skipped: str = ""  # non-empty when the listing could not be read and the check was skipped
    support: Support | None = None


def check_mode(batch: Batch, provider: Provider) -> None:
    """Provider-level restrictions (hf and local are sync only, and so on)."""
    if batch.is_decision:
        if not provider.supports_decisions:
            raise RefusedToRun(
                f"Provider '{batch.provider}' has no decisions endpoint; DecisionRequest "
                "batches (System One models such as typesafe/jev-1.14) are OpenRouter-only."
            )
        if batch.mode != "sync":
            raise RefusedToRun(
                f"Decision batches run in sync mode only (got mode='{batch.mode}'): "
                "/api/alpha/decisions has no flex tier and no batch API."
            )
    if batch.provider_pin and not provider.supports_provider_pin:
        hint = " (the Anthropic API has no routing: omit provider_pin)" if provider.api == "anthropic" else ""
        raise ValueError(f"Provider '{batch.provider}' does not support provider pinning{hint}.")
    if batch.mode == "flex" and provider.api == "anthropic":
        raise ValueError(
            "The anthropic provider has no flex tier. Use mode='sync', or mode='batch' "
            "(Message Batches, 50% off)."
        )
    if batch.mode == "flex" and not provider.supports_service_tier:
        raise ValueError(
            f"Provider '{batch.provider}' supports sync mode only; flex is OpenRouter-only."
        )
    if batch.mode == "batch" and not provider.supports_batch_api:
        raise ValueError(
            f"Provider '{batch.provider}' supports sync mode only; batch is OpenRouter-only."
        )


def _get(provider: Provider, path: str, transport, allow_404: bool = False):
    """GET one listing; the parsed JSON, `{}` for an allowed 404, raises on anything else."""
    headers = {}
    try:
        headers = {"Authorization": f"Bearer {provider.resolve_api_key()}"}
    except ValueError:
        pass
    with httpx.Client(transport=transport, timeout=30, headers=headers) as client:
        resp = client.get(f"{provider.resolve_base_url()}{path}")
        if resp.status_code == 404 and allow_404:
            return {}
        resp.raise_for_status()
        return resp.json()


def _cached(cache: Cache, key: str, fetch):
    hit = cache.get_prices(key, max_age_s=LISTING_MAX_AGE_S)
    if hit is not None:
        return hit
    value = fetch()
    cache.put_prices(key, value)
    return value


def _or_endpoint_rows(model: str, provider: Provider, cache: Cache, transport) -> list[dict]:
    """Slim endpoint rows {provider_name, tag, service_tier} for one OpenRouter model id."""

    return _or_endpoint_info(model, provider, cache, transport)["rows"]


def _or_endpoint_info(model: str, provider: Provider, cache: Cache, transport) -> dict:
    """{"rows": [...], "output_modalities": [...] | None} from `GET /models/<id>/endpoints`."""

    def fetch():
        body = _get(provider, f"/models/{model}/endpoints", transport, allow_404=True)
        data = body.get("data") or {}
        rows = data.get("endpoints") or []
        return {
            "rows": [{k: r.get(k) for k in ("provider_name", "tag", "service_tier")} for r in rows],
            "output_modalities": (data.get("architecture") or {}).get("output_modalities"),
        }

    return _cached(cache, f"preflight:{provider.name}:endpoints:{model}", fetch)


def _decision_entry(model: str, provider: Provider, cache: Cache, transport) -> dict:
    """The model's row from `GET /models?output_modalities=all` (the default listing hides
    decision models): {"found", "output_modalities", "endpoints"}."""

    def fetch():
        rows = _get(provider, "/models?output_modalities=all", transport)["data"]
        hit = next((m for m in rows if model in (m.get("id"), m.get("canonical_slug"))), None)
        if hit is None:
            return {"found": False, "output_modalities": None, "endpoints": None}
        return {
            "found": True,
            "output_modalities": (hit.get("architecture") or {}).get("output_modalities"),
            "endpoints": hit.get("endpoints"),
        }

    return _cached(cache, f"preflight:{provider.name}:all-modalities:{model}", fetch)


def is_decision_listing(modalities, endpoints=None) -> bool | None:
    if modalities is None and endpoints is None:
        return None
    return list(modalities or []) == ["decisions"] or list(endpoints or []) == [
        "/api/alpha/decisions"
    ]


def _names(rows: list[dict]) -> set[str]:
    return set().union(*(_names_of_endpoint(r) for r in rows)) if rows else set()


def _is_flex(row: dict) -> bool:
    return row.get("service_tier") == "flex" or str(row.get("tag") or "").lower().endswith("/flex")


def _hf_providers(model: str, provider: Provider, cache: Cache, transport) -> set[str]:
    def fetch():
        rows = [m for m in _get(provider, "/models", transport)["data"] if m.get("id") == model]
        names = {str(p.get("provider", "")).lower() for m in rows for p in m.get("providers", [])}
        return {"names": sorted(names)}

    return set(_cached(cache, f"preflight:{provider.name}:models:{model}", fetch)["names"])


def load_support(batch: Batch, settings: Settings, cache: Cache, transport=None) -> Support:
    """Read what providers serve `batch.model` (raises httpx/KeyError/ValueError if unreadable)."""
    provider = settings.providers[batch.provider]
    sup = Support(batch.model, batch.provider)
    if provider.api == "anthropic":
        from harness import anthropic_api

        info = _cached(
            cache, f"preflight:{provider.name}:model:{batch.model}",
            lambda: anthropic_api.model_exists(provider, batch.model, transport),
        )
        names = {"anthropic"} if info["found"] else set()
        sup.sync, sup.batch, sup.flex = names, set(names), set()
    elif provider.name == "openrouter" or (
        provider.supports_service_tier and provider.pin_style == "body"
    ):
        info = _or_endpoint_info(batch.model, provider, cache, transport)
        sync_rows = info["rows"]
        sup.sync = _names(sync_rows)
        sup.output_modalities = info.get("output_modalities")
        sup.decision_only = is_decision_listing(sup.output_modalities)
        if batch.is_decision or sup.decision_only:
            entry = _decision_entry(batch.model, provider, cache, transport)
            if entry["found"]:
                sup.output_modalities = entry["output_modalities"]
                sup.decision_only = is_decision_listing(entry["output_modalities"], entry["endpoints"])
            return sup  # decisions: sync only, so there are no flex or batch listings to read
        sup.flex = _names([r for r in sync_rows if _is_flex(r)])
        sup.batch = _names(_or_endpoint_rows(f"{batch.model}:batch", provider, cache, transport))
    elif provider.pin_style == "model_suffix":
        sup.sync = _hf_providers(batch.model, provider, cache, transport)
    elif provider.billing == "gpu_time":
        endpoints = settings.modal.get("endpoints") or {}
        try:
            sup.note = provider.resolve_base_url(batch.model, endpoints)
        except ValueError:
            sup.note = ""
        sup.sync = {"modal"} if sup.note else set()
    return sup


def _fmt(names) -> str:
    return ", ".join(sorted(names)) if names else "none"


def _alternatives(sup: Support, skip: str) -> str:
    parts = []
    for mode in MODES:
        names = getattr(sup, mode)
        if mode != skip and names:
            parts.append(f"mode={mode} (available on: {_fmt(names)})")
    return " or ".join(parts) if parts else "no other mode is available for this model"


def _verify(batch: Batch, provider: Provider, sup: Support, settings: Settings) -> None:
    """Raise RefusedToRun if the pin/mode cannot be served, naming what is available."""
    model, pins = batch.model, [p.lower().replace(" ", "-") for p in batch.provider_pin or []]
    if provider.billing == "gpu_time":
        if not sup.note:
            configured = sorted(settings.modal.get("endpoints") or {})
            raise RefusedToRun(
                f"Modal has no endpoint URL configured for '{model}'. Models with an endpoint "
                f"in [modal.endpoints]: {_fmt(configured)}. Add one in harness.toml "
                f"(see docs/MODAL.md) or set {provider.base_url_env}."
            )
        return
    if sup.decision_only and not batch.is_decision:
        raise RefusedToRun(
            f"'{model}' is a decision-only (System One) model: output_modalities "
            f"{sup.output_modalities}, endpoint /api/alpha/decisions. It cannot take chat "
            "messages; send DecisionRequest items (state + questions) instead."
        )
    if batch.is_decision and sup.decision_only is False:
        raise RefusedToRun(
            f"'{model}' is not a decision model (output_modalities {sup.output_modalities}); "
            "DecisionRequest needs one such as typesafe/jev-1.14."
        )
    if sup.sync is None:
        return
    mode_names = getattr(sup, batch.mode)
    if batch.mode == "sync" or provider.pin_style == "model_suffix":
        if not sup.sync:
            raise RefusedToRun(
                f"'{model}' is not served on {provider.name} at all (unknown model?); "
                "no provider lists it."
            )
        missing = [p for p in pins if p not in sup.sync]
        if missing:
            raise RefusedToRun(
                f"Pinned provider(s) {sorted(missing)} do not serve '{model}' on "
                f"{provider.name}. Serving providers: {sorted(sup.sync) or 'none (unknown model?)'}."
            )
        return
    if not sup.sync and not mode_names:
        raise RefusedToRun(f"'{model}' is not served on {provider.name} at all (unknown model?).")
    what = {"flex": "flex endpoint", "batch": "batch endpoint"}[batch.mode]
    if not mode_names:
        extra = "no batch variant at all" if batch.mode == "batch" else "no flex endpoint at all"
        raise RefusedToRun(f"{model} has {extra}; try {_alternatives(sup, batch.mode)}.")
    missing = [p for p in pins if p not in mode_names]
    if missing:
        raise RefusedToRun(
            f"{model} has no {what} on {', '.join(missing)}; "
            f"{batch.mode}-capable providers for this model: {_fmt(mode_names)}."
        )


def preflight(
    batch: Batch,
    settings: Settings | None = None,
    transport=None,
    strict_preflight: bool | None = None,
    cache: Cache | None = None,
) -> PreflightReport:
    """Check that this model, provider pin and mode exist upstream. Free: GET listings only.

    Raises RefusedToRun with the valid alternatives. If the listing is unreachable it warns
    loudly and skips, or raises when `strict_preflight` (default: harness.toml) is true.
    """
    settings = settings or Settings.load()
    load_env(settings.root)
    if batch.provider not in settings.providers:
        raise ValueError(
            f"Unknown provider '{batch.provider}'. Known: {sorted(settings.providers)}"
        )
    provider = settings.providers[batch.provider]
    check_mode(batch, provider)
    strict = settings.strict_preflight if strict_preflight is None else strict_preflight
    report = PreflightReport()
    own = cache is None
    cache = cache or Cache(settings.cache_path)
    try:
        try:
            report.support = load_support(batch, settings, cache, transport)
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            report.skipped = f"{type(exc).__name__}: {exc}"
            msg = (
                f"PREFLIGHT NOT DONE: could not read the {provider.name} listing for "
                f"'{batch.model}' ({report.skipped}). Provider/mode support is UNVERIFIED."
            )
            if strict:
                raise RefusedToRun(msg + " Refusing because strict_preflight is on.") from exc
            log.warning("%s Continuing anyway (use --strict-preflight to refuse).", msg)
            return report
        try:
            _verify(batch, provider, report.support, settings)
        except RefusedToRun:
            report.ok = False
            raise
    finally:
        if own:
            cache.close()
    return report


def check_table(batch: Batch, settings: Settings, transport=None) -> Support:
    """What `harness check` prints: the support listing for the batch's model (may raise httpx)."""
    load_env(settings.root)
    with closing(Cache(settings.cache_path)) as cache:
        return load_support(batch, settings, cache, transport)


__all__ = ["PreflightReport", "Support", "check_mode", "check_table", "load_support", "preflight"]
