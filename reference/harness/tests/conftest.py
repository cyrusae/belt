"""Shared test tools: a fake OpenAI-compatible server and a ready-made repo folder."""

from __future__ import annotations

import json
import os
import tempfile

import httpx
import pytest

from harness.config import Settings
from harness.models import Batch, Request

# Trackio reads its folder when first imported, so point it at a throwaway one now.
os.environ.setdefault("TRACKIO_DIR", tempfile.mkdtemp(prefix="trackio-test-"))

PRICES_BODY = {
    "data": [
        {"id": "test/model", "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}},
    ]
}


ENDPOINTS_BODY = {
    "data": {
        "id": "test/model",
        "endpoints": [
            {"provider_name": "DeepInfra", "tag": "deepinfra/fp8"},
            {"provider_name": "DeepInfra", "tag": "deepinfra/fp8/flex", "service_tier": "flex"},
            {"provider_name": "Together", "tag": "together"},
        ],
    }
}

HF_MODELS_BODY = {
    "data": [
        {
            "id": "Qwen/Qwen2.5-7B-Instruct",
            "providers": [
                {"provider": "novita", "status": "live", "pricing": {"input": 0.2, "output": 0.6}},
                {"provider": "together", "status": "live", "pricing": {"input": 0.3, "output": 0.9}},
            ],
        }
    ]
}


def listing_response(request):
    """Answer the model/pricing/endpoints listing calls, or return None for anything else."""
    path = request.url.path
    if request.method != "GET":
        return None
    if path.endswith("/endpoints"):
        return httpx.Response(200, json=ENDPOINTS_BODY)
    if path.endswith("/models"):
        hf = request.url.host == "router.huggingface.co"
        return httpx.Response(200, json=HF_MODELS_BODY if hf else PRICES_BODY)
    return None


def completion(text="42", cost=None, served_by="DeepInfra", reasoning=None, reasoning_tokens=None):
    """A chat completion body like OpenRouter returns."""
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    if cost is not None:
        usage["cost"] = cost
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    message = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning"] = reasoning
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0, "model": "test/model",
        "provider": served_by,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": usage,
    }  # fmt: skip


class FakeAPI:
    """Pretends to be an OpenAI-compatible server. Records every request it gets.

    `behavior(call_number, body)` may return an httpx.Response, a body dict (sent as 200),
    or raise an httpx error (e.g. httpx.ReadTimeout). The default answers every call.
    """

    def __init__(self, behavior=None):
        self.behavior = behavior or (lambda n, body: completion(cost=0.001))
        self.chat_requests: list[dict] = []
        self.chat_headers: list[httpx.Headers] = []
        self.price_calls = 0
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        listing = listing_response(request)
        if listing is not None:
            self.price_calls += request.url.path.endswith("/models")
            return listing
        body = json.loads(request.content)
        self.chat_requests.append(body)
        self.chat_headers.append(request.headers)
        result = self.behavior(len(self.chat_requests), body)
        if isinstance(result, httpx.Response):
            return result
        return httpx.Response(200, json=result)


@pytest.fixture
def fake_api():
    return FakeAPI()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings for a throwaway repo; retries are instant."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    (tmp_path / "harness.toml").write_text("backoff_base_s = 0\nprogress_interval_s = 0.05\nbatch_poll_s = 0\n")
    return Settings.load(tmp_path / "harness.toml")


def make_batch(n=3, name="test-batch", **kwargs) -> Batch:
    kwargs.setdefault("provider_pin", ["deepinfra"])  # pinning is mandatory on openrouter
    requests = [
        Request(item_id=f"s{i:02d}", condition="c", run=0, seed=i,
                messages=[{"role": "user", "content": f"question {i}"}],
                params={"temperature": 0, "max_tokens": 50})
        for i in range(n)
    ]  # fmt: skip
    return Batch(name=name, model="test/model", provider="openrouter", requests=requests, **kwargs)


@pytest.fixture
def batch():
    return make_batch()


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch, request):
    """Any attempt to open a real network connection fails the test (live test excepted)."""
    if "test_live" in request.node.nodeid:
        return
    import socket

    def refuse(self, *args, **kwargs):
        raise AssertionError("test tried to open a real network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture(autouse=True)
def trackio_off_by_default(monkeypatch):
    """Tracking is on by default in real use; tests opt in (see test_track.py)."""
    monkeypatch.setenv("TRACKIO", "0")
