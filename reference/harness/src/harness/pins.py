"""Provider pinning: every OpenRouter and HF batch must name the exact provider.

Pins are checked against the provider's own model listing before any request is sent.
OpenRouter pins in the request body (`provider.only`); HF pins with a model-id suffix.
"""

from __future__ import annotations

import logging

import httpx

from harness.cache import Cache
from harness.config import Provider
from harness.engine import RefusedToRun
from harness.models import Batch

log = logging.getLogger("harness")

POLICY_SUFFIXES = {"fastest", "cheapest", "preferred", "auto"}  # these fail over: never allowed


def require_pin(batch: Batch, provider: Provider) -> None:
    """Refuse to run a batch that does not say which provider serves it."""
    if provider.pin_style == "model_suffix" and ":" in batch.model:
        raise RefusedToRun(
            f"Model '{batch.model}' already has a ':' suffix. Give the bare model id and set "
            "provider_pin=['novita'] (or another provider); the harness adds the suffix."
        )
    if not provider.requires_pin:
        return
    if not batch.provider_pin:
        raise RefusedToRun(
            f"Provider '{provider.name}' needs provider_pin (the exact serving provider, e.g. "
            "['deepinfra'] on openrouter or ['novita'] on hf). Fallbacks are not allowed."
        )
    if provider.pin_style == "model_suffix":
        if len(batch.provider_pin) != 1:
            raise RefusedToRun("HF pinning takes exactly one provider, e.g. provider_pin=['novita'].")
        if batch.provider_pin[0].lower() in POLICY_SUFFIXES:
            raise RefusedToRun(
                f"'{batch.provider_pin[0]}' is a routing policy that can fail over; "
                "name one specific provider such as 'novita'."
            )


def _names_of_endpoint(endpoint: dict) -> set[str]:
    """Pin names of one OpenRouter endpoint row.

    Real rows look like {"provider_name": "Google Vertex", "tag": "google-vertex/us",
    "service_tier": null, "name": "Google Vertex | model-slug"}. The pin is the part of `tag`
    before "/" (so "openai/flex" is the pin "openai"); `provider_name` gives the same thing in
    display form. The `name` field ("Provider | model") is deliberately not used.
    """
    names = set()
    for field in ("provider_name", "tag"):
        value = str(endpoint.get(field) or "").lower().split("/")[0].strip()
        if value:
            names.add(value.replace(" ", "-"))
            names.add(value.replace(" ", ""))
    return names


def serving_providers(batch: Batch, provider: Provider, cache: Cache, transport=None):
    """Names of providers serving the model, or None if the listing could not be read."""
    key = f"{provider.name}-providers:{batch.model}"
    cached = cache.get_prices(key)
    if cached is not None:
        return set(cached["names"])
    base = provider.resolve_base_url()
    headers = {}
    try:
        headers = {"Authorization": f"Bearer {provider.resolve_api_key()}"}
    except ValueError:
        pass
    try:
        with httpx.Client(transport=transport, timeout=30, headers=headers) as client:
            if provider.pin_style == "model_suffix":
                resp = client.get(f"{base}/models")
                resp.raise_for_status()
                rows = [m for m in resp.json()["data"] if m.get("id") == batch.model]
                names = {
                    str(p.get("provider", "")).lower() for m in rows for p in m.get("providers", [])
                }
            else:
                resp = client.get(f"{base}/models/{batch.model}/endpoints")
                if resp.status_code == 404:
                    return set()
                resp.raise_for_status()
                endpoints = resp.json()["data"].get("endpoints", [])
                names = set().union(*(_names_of_endpoint(e) for e in endpoints)) if endpoints else set()
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        return None
    cache.put_prices(key, {"names": sorted(names)})
    return names


def validate_pin(batch: Batch, provider: Provider, cache: Cache, transport=None) -> None:
    """Fail fast if the pinned provider does not serve the model."""
    if not batch.provider_pin or not provider.supports_provider_pin:
        return
    served = serving_providers(batch, provider, cache, transport)
    if served is None:
        log.warning("Could not check that %s serves %s; continuing.", batch.provider_pin, batch.model)
        return
    wanted = {p.lower().replace(" ", "-") for p in batch.provider_pin}
    missing = {w for w in wanted if w not in served}
    if missing:
        raise RefusedToRun(
            f"Pinned provider(s) {sorted(missing)} do not serve '{batch.model}' on "
            f"{provider.name}. Serving providers: {sorted(served) or 'none (unknown model?)'}."
        )
