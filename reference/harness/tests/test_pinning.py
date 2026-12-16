"""Provider pinning is mandatory on openrouter and hf; the pin is checked before running."""

import json

import pytest

from harness import RefusedToRun, run_batch
from harness.models import Batch, Request
from tests.conftest import FakeAPI, completion, make_batch

HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def hf_batch(pin=("novita",), model=HF_MODEL, **kwargs) -> Batch:
    req = Request(item_id="s01", messages=[{"role": "user", "content": "hi"}],
                  params={"max_tokens": 20})  # fmt: skip
    return Batch(name="hf-test", model=model, provider="hf",
                 provider_pin=list(pin) if pin else None, requests=[req], **kwargs)  # fmt: skip


@pytest.fixture
def hf_settings(settings, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    return settings


def test_openrouter_without_pin_is_refused_before_any_call(settings, fake_api):
    with pytest.raises(RefusedToRun, match="needs provider_pin"):
        run_batch(make_batch(1, provider_pin=None), settings=settings, transport=fake_api.transport)
    assert fake_api.chat_requests == []


def test_hf_without_pin_is_refused_bare_id(hf_settings, fake_api):
    with pytest.raises(RefusedToRun, match="needs provider_pin"):
        run_batch(hf_batch(pin=None), settings=hf_settings, transport=fake_api.transport)
    assert fake_api.chat_requests == []


def test_hf_pin_becomes_model_suffix(hf_settings):
    api = FakeAPI(lambda n, b: completion())
    result = run_batch(hf_batch(), settings=hf_settings, transport=api.transport)
    body = api.chat_requests[0]
    assert body["model"] == f"{HF_MODEL}:novita"
    assert "provider" not in body and "usage" not in body  # no OpenRouter-only fields
    assert api.chat_headers[0]["authorization"] == "Bearer hf-test-token"
    row = json.loads((result.run_dir / "calls.jsonl").read_text().splitlines()[0])
    assert row["model"] == HF_MODEL and row["provider_pin"] == ["novita"]
    assert row["cost_source"] == "estimated"  # price from the HF /v1/models listing
    assert row["cost_usd"] == pytest.approx(10 * 0.2e-6 + 5 * 0.6e-6)


@pytest.mark.parametrize("policy", ["fastest", "cheapest", "Preferred"])
def test_hf_policy_suffixes_are_rejected(hf_settings, fake_api, policy):
    with pytest.raises(RefusedToRun, match="routing policy"):
        run_batch(hf_batch(pin=(policy,)), settings=hf_settings, transport=fake_api.transport)


def test_hf_model_id_with_suffix_already_is_rejected(hf_settings, fake_api):
    with pytest.raises(RefusedToRun, match="suffix"):
        run_batch(hf_batch(model=f"{HF_MODEL}:fastest"), settings=hf_settings,
                  transport=fake_api.transport)  # fmt: skip


def test_hf_takes_exactly_one_provider(hf_settings, fake_api):
    with pytest.raises(RefusedToRun, match="exactly one"):
        run_batch(hf_batch(pin=("novita", "together")), settings=hf_settings,
                  transport=fake_api.transport)  # fmt: skip


@pytest.mark.parametrize("mode", ["flex", "batch"])
def test_hf_supports_sync_only(hf_settings, fake_api, mode):
    with pytest.raises(ValueError, match="sync mode only"):
        run_batch(hf_batch(mode=mode), settings=hf_settings, transport=fake_api.transport)


def test_invalid_openrouter_pin_fails_fast(settings, fake_api):
    batch = make_batch(2, provider_pin=["groq"])  # the mocked endpoints list only DeepInfra, Together
    with pytest.raises(RefusedToRun, match="do not serve"):
        run_batch(batch, settings=settings, transport=fake_api.transport)
    assert fake_api.chat_requests == []


def test_valid_pins_pass_validation_by_name_or_tag(settings):
    api = FakeAPI(lambda n, b: completion())
    run_batch(make_batch(1, provider_pin=["Together"]), settings=settings, transport=api.transport)
    assert api.chat_requests[0]["provider"] == {"only": ["Together"], "allow_fallbacks": False}
    run_batch(make_batch(1, provider_pin=["deepinfra"], name="b2"), settings=settings,
              transport=api.transport)  # fmt: skip


def test_invalid_hf_pin_fails_fast(hf_settings, fake_api):
    with pytest.raises(RefusedToRun, match="do not serve"):
        run_batch(hf_batch(pin=("fireworks",)), settings=hf_settings, transport=fake_api.transport)
    assert fake_api.chat_requests == []


def test_openrouter_batch_mode_pin_shape_and_validation(settings):
    from tests.test_modes import FakeBatchAPI

    api = FakeBatchAPI()
    with pytest.raises(RefusedToRun, match="no batch endpoint on nope"):
        run_batch(make_batch(1, mode="batch", provider_pin=["nope"]), settings=settings,
                  transport=api.transport)  # fmt: skip
    assert api.posts == []
