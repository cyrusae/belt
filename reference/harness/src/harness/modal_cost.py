"""Modal bills GPU seconds, not tokens, so cost is estimated from wall-clock time.

estimated cost = GPU $/hour x (measured batch wall time + overhead) / 3600
where overhead = a cold-start allowance + the idle tail before the container scales down.
Prices come from harness.toml `[modal.gpu_prices_usd_per_hr]`, else the built-in table below.
"""

from __future__ import annotations

import math

import httpx

PRICES_CHECKED = "2026-11-30"  # modal.com/pricing, per-second price x 3600
DEFAULT_GPU_PRICES_USD_PER_HR = {
    "T4": 0.5904, "L4": 0.7992, "A10": 1.1016, "L40S": 1.9512,
    "A100-40GB": 2.0988, "A100-80GB": 2.4984, "H100": 3.9492, "H200": 4.5396, "B200": 6.2496,
}  # fmt: skip
DEFAULT_COLD_START_S = 120.0  # allowance: container start + weight load (weights cached in a Volume)
DEFAULT_SCALEDOWN_S = 180.0  # the container stays (and bills) this long after the last request
ASSUMED_TOKENS_PER_S = 20.0  # per request stream, for the pre-run estimate only


def gpu_for(settings, model: str) -> str:
    return (settings.modal.get("gpus") or {}).get(model) or settings.modal.get("gpu") or "L4"


def rate_per_hr(settings, gpu: str) -> float:
    table = {**DEFAULT_GPU_PRICES_USD_PER_HR, **(settings.modal.get("gpu_prices_usd_per_hr") or {})}
    key = gpu.upper().replace("_", "-")
    for name, price in table.items():
        if name.upper() == key:
            return float(price)
    raise ValueError(
        f"No Modal price for GPU '{gpu}'. Add it under [modal.gpu_prices_usd_per_hr] in harness.toml."
    )


def overhead_s(settings) -> float:
    return float(settings.modal.get("cold_start_s", DEFAULT_COLD_START_S)) + float(
        settings.modal.get("scaledown_s", DEFAULT_SCALEDOWN_S)
    )


def estimate_cost_usd(settings, model: str, wall_s: float) -> dict:
    gpu = gpu_for(settings, model)
    rate = rate_per_hr(settings, gpu)
    total_s = wall_s + overhead_s(settings)
    return {
        "gpu": gpu, "gpu_usd_per_hr": rate, "wall_s": round(wall_s, 2),
        "overhead_s": overhead_s(settings), "prices_checked": PRICES_CHECKED,
        "cost_usd": rate * total_s / 3600,
    }  # fmt: skip


def pre_run_wall_s(n_to_run: int, concurrency: int, max_tokens: float) -> float:
    """Rough wall time for the pre-run estimate: waves of `concurrency` requests."""
    if n_to_run <= 0:
        return 0.0
    return math.ceil(n_to_run / max(concurrency, 1)) * (max_tokens / ASSUMED_TOKENS_PER_S)


def fetch_served_model(base_url: str, api_key: str, model: str, transport=None) -> dict | None:
    """Ask the vLLM server what it serves (GET /v1/models: id, root, max_model_len)."""
    try:
        with httpx.Client(transport=transport, timeout=60) as client:
            resp = client.get(
                f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}
            )
            resp.raise_for_status()
            rows = resp.json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        return None
    row = next((r for r in rows if r.get("id") == model), rows[0] if rows else None)
    if row is None:
        return None
    return {k: row.get(k) for k in ("id", "root", "max_model_len", "owned_by")}
