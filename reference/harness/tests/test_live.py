"""Opt-in live smoke test: two tiny requests to a cheap OpenRouter model (under $0.01).

Skipped unless HARNESS_LIVE=1 and OPENROUTER_API_KEY are set. Never runs in CI.
"""

import os

import pytest

from harness import Batch, Request, run_batch
from harness.config import Settings

pytestmark = pytest.mark.skipif(
    os.environ.get("HARNESS_LIVE") != "1", reason="set HARNESS_LIVE=1 to run live"
)


def test_live_two_requests(tmp_path):
    (tmp_path / "harness.toml").write_text("batch_cap_usd = 0.01\n")
    settings = Settings.load(tmp_path / "harness.toml")
    requests = [
        Request(item_id=f"live{i}", messages=[{"role": "user", "content": "Reply with the word OK."}],
                params={"temperature": 0, "max_tokens": 5}, seed=i)
        for i in range(2)
    ]  # fmt: skip
    batch = Batch(name="live-smoke", model="meta-llama/llama-3.2-1b-instruct", requests=requests,
                  provider_pin=[os.environ.get("HARNESS_LIVE_PIN", "deepinfra")])
    result = run_batch(batch, settings=settings)
    assert result.counts["errors"] == 0 and result.total_cost_usd < 0.01
