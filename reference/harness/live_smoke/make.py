"""Build the tiny live-smoke batchfiles (run from live_smoke/: uv run python make.py)."""
from harness import Batch, Request


def reqs(n=2, off=0):
    return [Request(item_id=f"s{i}", condition="live", run=0, seed=i,
                    messages=[{"role": "user", "content": f"Reply with the single word OK{i}."}],
                    params={"temperature": 0, "max_tokens": 20}) for i in range(off, off + n)]

R = {"effort": "minimal"}
Batch(name="live-sync", model="openai/gpt-4.1-nano", provider_pin=["azure"], requests=reqs()).to_file("sync.jsonl")
Batch(name="live-flex", model="openai/gpt-5-nano", provider_pin=["openai"], mode="flex", reasoning=R, requests=reqs()).to_file("flex.jsonl")
Batch(name="live-batch", model="openai/gpt-5-nano", provider_pin=["openai"], mode="batch", reasoning=R, requests=reqs(off=10)).to_file("batch.jsonl")
Batch(name="live-hf", model="meta-llama/Llama-3.2-3B-Instruct", provider="hf", provider_pin=["parasail"], requests=reqs()).to_file("hf.jsonl")
Batch(name="live-badpin", model="openai/gpt-4.1-nano", provider_pin=["deepinfra"], requests=reqs()).to_file("badpin.jsonl")
Batch(name="live-modal-qwen7b", model="Qwen/Qwen2.5-7B-Instruct", provider="modal", timeout_s=900, concurrency=2, requests=reqs()).to_file("modal.jsonl")

# Anthropic native (2026-12-02). No sampling params: Haiku 5.5 rejects them.
def areqs(n=2, off=0, params=None):
    return [Request(item_id=f"a{i}", condition="live", run=0, seed=i,
                    messages=[{"role": "user", "content": f"Reply with the single word OK{i}."}],
                    params=params or {"max_tokens": 20}) for i in range(off, off + n)]

Batch(name="live-anthropic-sync", model="claude-haiku-5-5", provider="anthropic", requests=areqs()).to_file("anthropic_sync.jsonl")
Batch(name="live-anthropic-reason", model="claude-haiku-5-5", provider="anthropic", reasoning={"effort": "low"},
      requests=areqs(n=1, off=20, params={"max_tokens": 1024})).to_file("anthropic_reason.jsonl")
Batch(name="live-anthropic-batch", model="claude-haiku-5-5", provider="anthropic", mode="batch", requests=areqs(off=30)).to_file("anthropic_batch.jsonl")
Batch(name="live-anthropic-temp", model="claude-haiku-5-5", provider="anthropic",
      requests=areqs(n=1, off=40, params={"temperature": 0, "max_tokens": 20})).to_file("anthropic_temp.jsonl")

# Thinking only appears when the prompt needs it; a trivial prompt gives 0 thinking tokens at low effort.
for eff in ("low", "high"):
    Batch(name=f"live-anthropic-think-{eff}", model="claude-haiku-5-5", provider="anthropic", reasoning={"effort": eff},
          requests=[Request(item_id="t0", condition="live", run=0, seed=0,
                            messages=[{"role": "user", "content": "What is 17 * 23 + 19? Answer with just the number."}],
                            params={"max_tokens": 1024})]).to_file(f"anthropic_think_{eff}.jsonl")
