# Harness spec v1

2026-11-30 · Claude Code / Opus 5.5 (orchestrator) / Cyrus. Requirements come from `DAY-ONE-MORNING-PLAN.md` (Harness section) and a per-paper needs survey (summarized below).

## What the papers actually need
The **official HF tasks** are narrower than the papers themselves, and that is what v1 targets.

| Paper | HF task's inference needs | Genre |
|---|---|---|
| grounding-gap | Regenerate selected models' property lists and code them with the paper's coder (Gemini 2.5 Flash-Lite, T=0). The upstream repo uses OpenRouter via the OpenAI SDK. | A: chat |
| value-entanglement | Qwen2.5-7B-Instruct, 68 sentences × morality and grammaticality ratings, greedy decoding, a -10 to 10 scale | A: chat |
| stereotales | Recompute statistics from frozen association sets. No inference for the core task. Extensions would use chat. | none / A |
| belief-agency | Gemma-3-27B-it hidden states plus Patchscopes-style injection, and first-token logits | B: internals |
| metaphor | Qwen3-14B attention features (B), plus judge panel and poem generation (A) | A + B |

- **Genre A: chat completion.** Every provider we use speaks the **OpenAI-compatible chat API**: OpenRouter, HF Inference Providers (`https://router.huggingface.co/v1`), local Ollama, LM Studio or vLLM, and a vLLM server on Modal. v1 therefore has **one client with a provider config**, not one client per provider.
- **Genre B: model internals** (activations, attention, hidden-state patching). This needs model weights on a GPU (local, Modal or Kaggle) or NDIF. It is **not a request router**, so it is **out of v1 scope**. v1 provides only the shared run-record and logging pieces that B can reuse.

## Package
- `harness/` is a uv project. Python package `harness` under `src/harness/`, Python ≥3.11.
- Paper repos depend on it during development with `[tool.uv.sources] harness = { path = "../harness", editable = true }`. When building a Space, it gets vendored or pinned to a git commit; that is decided later.
- Dependencies: `openai` (async client), `httpx`, `pydantic`, `python-dotenv`, `typer` (CLI), `rich` (status display). Dev: `pytest`, `pytest-asyncio`, `ruff`. **Nothing provider-specific.**
- Reads keys from `.env` using the names in `harness/.env.example`.

## Core API (sketch)
```python
from harness import Request, Batch, run_batch

reqs = [Request(item_id="s01", condition="morality", run=0, seed=0,
                messages=[...], params={"temperature": 0, "max_tokens": 50})]
batch = Batch(name="ve-qwen7b-morality", model="qwen/qwen-2.5-7b-instruct",
              provider="openrouter", provider_pin=["deepinfra"],  # no fallbacks
              requests=reqs, out_dir="runs/")
est = batch.estimate()           # cost estimate, no network spend
result = run_batch(batch, approve=False)   # refuses if the estimate exceeds the cap
```
- **Providers** are defined in `providers.toml` inside the harness, keyed by name: `base_url`, `api_key_env`, `supports_cost_in_response`, `supports_provider_pin`, and default headers. Ship these: `openrouter`, `hf` (HF router), `local` (configurable base_url, e.g. `http://localhost:11434/v1` for Ollama), and `modal` (base_url from env, a vLLM OpenAI-compatible server).
- **Provider pinning on OpenRouter:** send `extra_body={"provider": {"order": pin, "allow_fallbacks": False}}` and record the provider that actually served each request (it's in the response).
- **Reasoning settings:** pass through OpenRouter's `reasoning` param (e.g. `{"effort": "low"}`, `{"enabled": false}`). Capture reasoning content and reasoning token counts when they are returned.

## Provider pinning is mandatory (Cyrus, 2026-11-30)
Every batch must name the exact provider. `provider_pin` is **required** for `openrouter` and `hf`, and the harness refuses to run without it. The `local` and `modal` providers are pinned by definition. Log the pin and the provider that actually served each request.
- **OpenRouter sync and flex:** `extra_body={"provider": {"only": pin, "allow_fallbacks": False}}`. Prefer `only` over `order`, because `only` is also the form the batch API accepts.
- **OpenRouter batch:** top-level `provider: {"only": pin, "allow_fallbacks": false}`.
- **HF Inference Providers:**
  - Use the OpenAI-compatible router `https://router.huggingface.co/v1` and pin with a **model-id suffix**: `"Qwen/Qwen2.5-7B-Instruct:novita"`. Suffixes are listed at huggingface.co/docs/inference-providers/providers.
  - HF docs (routing page): "Only Novita, or an error if it doesn't serve the model" and "A pinned provider (`:novita`) is never replaced." So no `huggingface_hub.InferenceClient` is needed for chat.
  - Never send policy suffixes (`:fastest`, `:cheapest`) or a bare id, because those fail over.
  - HF chat routing now runs through OpenRouter's router. HF docs mention **no batch or flex**, so the `hf` provider supports `sync` mode only. Reject `flex` and `batch` for it with a clear error.
  - `GET https://router.huggingface.co/v1/models` returns per-provider pricing. Use it for estimates.
- **Pin validation:** before running, check that the pinned provider serves the model (OpenRouter `/api/v1/models/{id}/endpoints`, HF `/v1/models`) and fail fast if it doesn't.

## Execution modes (OpenRouter), added 2026-11-30 at Cyrus's request
`Batch(mode=...)` takes one of the values below. All three modes write the same JSONL fields, cache and spend ledger.
- **`sync`** (default): concurrent normal requests.
- **`flex`**: sync requests with top-level `service_tier: "flex"`, which is cheaper and lower priority.
  - Use a longer timeout (default 600s).
  - Log the `service_tier` the response actually reports. You are billed at the rate of the endpoint that served the request.
  - On a flex capacity error, retry with backoff. Do **not** silently fall back to `default`; fallback happens only if `flex_fallback=True`, and each fallback is logged.
  - If the model has no flex endpoints, OpenRouter routes at standard rates. Detect this from the reported `service_tier` and warn.
  - A 403 means the workspace disallows that tier. Surface it clearly.
- **`batch`**: the OpenRouter Batch API (docs: openrouter.ai/docs/batch-quickstart). It is typically 50% off, takes up to 24h, and is asynchronous.
  - Submit with `POST /api/v1/batches` and a JSON body. Key order matters: `endpoint`, `model`, `provider`, `completion_window` go **before** `requests`, or you get a 400.
  - `requests` is `[{custom_id, body}]`. Use the request_hash as `custom_id`.
  - One model per batch. Provider pinning uses only top-level `provider: {only: [...], allow_fallbacks: false}`; `order` and `sort` are rejected.
  - **Persist the batch id in `manifest.json` immediately**, so `harness run` resumes by polling instead of resubmitting. Cache hits are excluded before submitting.
  - Poll `GET /api/v1/batches/{id}` about every 60s and back off on 429. Update `progress.json` from `request_counts`, which lags and is only an estimate.
  - Statuses: `validating`, `in_progress`, `finalizing`, then a final status of `completed`, `failed`, `expired` or `cancelled`.
  - Fetch results from `GET /api/v1/batches/{id}/results?limit=500&cursor=`, following `next_cursor` while `has_more`. Results come out of order, so match them by `custom_id`. Each result is `{custom_id, response:{status_code, body}, error}`.
  - Retention is 30 days, so fetch promptly.
  - **Cost:** only a batch-level `usage.cost` is reported. Apportion it to requests by token share and set `cost_source="batch_apportioned"`.
  - Errors: 413 (too many requests or over 200MB) means split the batch and resubmit the parts. 402 means insufficient balance. 429 means too many in flight.
  - There is no cancel endpoint, so `harness status` must show the live batch ids.
  - `harness batch-collect <run_dir>` lets an agent come back hours later and finish a run.
- **Estimates and caps:**
  - The cap check uses the **full sync price** as the worst case.
  - The estimate also reports an "expected" figure: about 50% for batch, and the flex price where the endpoints API exposes it.
  - That is conservative on purpose. The ledger records actual cost.

## Requirements → mechanisms
1. **Never hang.** Per-request timeout (default 120s), retries with exponential backoff and jitter on 429, 5xx and timeouts (max 5), and a **circuit breaker**: abort the batch after N consecutive failures (default 10). Use a semaphore for concurrency (default 8). A failure after the last retry is written as a logged error record and does not crash the batch.
2. **JSONL log per batch.** Write to `runs/<batch>/<timestamp>/calls.jsonl`, appending and flushing one line per finished request. Fields: `batch, model, provider, served_by, platform, condition, item_id, run, seed, temperature, params, reasoning_setting, reasoning_tokens, reasoning_content, prompt_tokens, completion_tokens, response_text, finish_reason, cost_usd, cost_source ("reported"|"estimated"), latency_ms, timestamp_start, timestamp_end, status ("ok"|"error"|"cached"), error, request_hash, harness_version, git_commit`. Missing values are `null`, never omitted. Also write `manifest.json`: the batch config, estimate, start and end time, counts and total cost.
3. **Cache and resume.** A SQLite cache at `<repo>/.harness_cache.sqlite` (gitignored). The key is the sha256 of the canonical JSON of (model, provider, provider_pin, messages, params, seed, run). Including `run` keeps repeated samples distinct. A cache hit is logged as `status: cached` with `cost_usd: 0` and the original cost kept. Rerunning a crashed batch finishes only the missing items. Write to the cache on each successful response, not at batch end.
4. **Spending estimate and cap.**
   - `estimate()` gets prices from OpenRouter `GET /api/v1/models`, cached for one day. Input tokens are estimated as chars/4 (conservative). Output is estimated from `max_tokens` as a worst case, with a typical case given too. Cached items count as $0.
   - Caps come from repo-level `harness.toml` with defaults `batch_cap_usd = 5`, `checkpoint_usd = 10`. A batch whose worst-case estimate exceeds the batch cap **refuses to run** unless `approve=True` or `--approve` is given.
   - Actual spend is appended to `<repo>/spend.jsonl`, which is committed. If spend since the last `approval` entry reaches the checkpoint amount, the run stops cleanly mid-batch, and the next run refuses until `harness approve --note "..."` is run. That command appends an approval entry signed with the user's name.
   - `harness spend` sums spend across all sibling repos, giving per-repo and project totals.
5. **Monitoring.** `runs/<batch>/<ts>/progress.json` is rewritten every few seconds with done, total, errors, cached, spend so far, est. remaining, last error and a heartbeat timestamp. `harness status [path]` prints all active and recent batches and flags a heartbeat older than 2 minutes as **stalled**. An agent can poll this while a human is away. Optional: when `trackio` is installed and `TRACKIO=1`, log the same counters to Trackio.
6. **Parsing helpers** (`harness.parse`): `extract_number(text, lo, hi)` returns the first in-range number following a label (e.g. "Rating:") with a fallback to the last number, plus a `parse_status`. Also `detect_refusal(text)` (keyword heuristic, returns a bool and the matched pattern) and `extract_labeled(text, label)`. All of these are pure functions with heavy unit tests. **Never silently drop**: unparsed items come back as `parse_status="unparsed"`.
7. **Genre B hooks (v1 minimal).** `harness.records.RunRecord` writes the same manifest, progress and spend conventions, so a GPU script on Modal can log consistently. No model code.

## CLI (`uv run harness ...`)
`estimate <batchfile>`, `run <batchfile> [--approve]`, `status [path]`, `spend`, `approve --note`, `cache stats`. Batchfiles are JSONL of requests plus a header, so non-Python users can inspect them.

## Testing
- All unit tests run offline against a **fake OpenAI-compatible server**: `httpx.MockTransport` or a tiny local server. It must simulate success, 429, 500, timeout, malformed output and reported cost.
- Test cases: resume after a crash midway, cache hits cost $0, cap refusal, checkpoint stop, circuit breaker, a JSONL line per request with all fields present, and pinning headers sent.
- One opt-in live smoke test (`HARNESS_LIVE=1`): a 2-request call to a cheap OpenRouter model, under $0.01.

## Out of scope for v1 (noted for later)
- Native per-provider batch APIs (Anthropic, OpenAI, Gemini direct). OpenRouter batch covers most of this need; see Execution modes.
- Kaggle and NDIF: Genre B, handled per paper.
- Space kit and the trace-scrubbing tool: wait for the organizers' template.
