"""Listing shapes recorded from the live OpenRouter and HF APIs on 2026-11-30 (stripped, no keys).

These guard the pin check and price reading against the real field names, which v1 had only guessed.
"""

import json
from pathlib import Path

import httpx

from harness.cache import Cache
from harness.estimate import fetch_prices
from harness.models import Batch
from harness.pins import serving_providers

FIX = Path(__file__).parent / "fixtures"


def transport_for(fixture: str):
    body = json.loads((FIX / fixture).read_text())
    return httpx.MockTransport(lambda request: httpx.Response(200, json=body))


def test_real_openrouter_endpoints_give_clean_pin_names(tmp_path, settings):
    cache = Cache(tmp_path / "c.sqlite")
    batch = Batch(name="x", model="openai/gpt-5-nano", provider_pin=["openai"], requests=[])
    names = serving_providers(
        batch, settings.providers["openrouter"], cache, transport_for("openrouter_endpoints_real.json")
    )
    # "openai/flex" tag counts as pin "openai"; the "Azure | slug" display name must not leak in
    assert names == {"openai", "azure"}


def test_real_hf_listing_gives_pins_and_per_million_prices(tmp_path, settings):
    cache = Cache(tmp_path / "c.sqlite")
    hf = settings.providers["hf"]
    batch = Batch(
        name="x", model="meta-llama/Llama-3.2-3B-Instruct", provider="hf",
        provider_pin=["parasail"], requests=[],
    )  # fmt: skip
    t = transport_for("hf_models_real.json")
    assert serving_providers(batch, hf, cache, t) == {"parasail"}
    prices = fetch_prices(hf, settings, cache, t)
    p = prices["meta-llama/Llama-3.2-3B-Instruct:parasail"]
    assert p["prompt"] == 0.05 / 1e6 and p["completion"] == 0.33 / 1e6


def test_real_anthropic_shapes_haiku_55_live_2026_12_02(settings):
    """Message bodies recorded live from claude-haiku-5-5 (signature scrubbed); costs checked by hand."""
    import pytest

    from harness import anthropic_api

    prov = settings.providers["anthropic"]
    prices = prov.price_table["claude-haiku-5-5"]
    msg = json.loads((FIX / "anthropic_message_thinking_real.json").read_text())
    r = anthropic_api.read_message(msg, prov, "claude-haiku-5-5", prices)
    assert r["response_text"] == "410" and r["reasoning_kind"] == "summary"
    assert r["reasoning_tokens"] == 17 and r["reasoning_tokens_source"] == "reported"
    assert r["prompt_tokens"] == 29 and r["completion_tokens"] == 20
    assert r["cost_usd"] == pytest.approx((29 * 0.10 + 20 * 0.50) / 1e6)
    item = json.loads((FIX / "anthropic_batch_result_real.json").read_text())
    b = anthropic_api.read_message(item["result"]["message"], prov, "claude-haiku-5-5", prices, batch=True)
    assert b["served_model"] == "claude-haiku-5-5" and b["service_tier"] == "batch"
    assert b["cost_usd"] == pytest.approx((19 * 0.10 + 5 * 0.50) / 1e6 * 0.5)
