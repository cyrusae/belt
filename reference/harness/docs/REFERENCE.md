# harness reference: inputs and outputs

This is the reference for agents in paper repos that call the harness. It was written from the code in `src/harness/`, not from `HARNESS-SPEC.md`, which has drifted. For the short tour see `README.md`; for Modal setup see `MODAL.md`. If this file and the code disagree, the code wins, and `tests/test_reference_doc.py` is there to catch the `calls.jsonl` part of that.

Contents: 1 Inputs, 2 Outputs, 3 Python API return values, 4 Recipes.

---

## 1. Inputs

### 1.1 `Request` (one model call)

`from harness import Request`. Pydantic model (`src/harness/models.py`). Unknown fields raise a pydantic `ValidationError` (`extra="forbid"`), so a misspelt name such as `temprature` fails loudly. The same applies to `Batch` and to batchfile headers and request lines.

| Field | Type | Default | Required | Meaning |
|---|---|---|---|---|
| `item_id` | `str` | none | yes | Your id for the stimulus/question. Logged only; **not** part of the cache key. |
| `condition` | `str` | `""` | no | Your experimental condition label. Logged only; **not** part of the cache key. |
| `run` | `int` | `0` | no | Repeat index for repeated sampling. **Is** part of the cache key, so `run=0` and `run=1` are two distinct paid calls. |
| `seed` | `int \| None` | `None` | no | Sent to the API as `seed` when not `None` (it overrides any `seed` in `params`). Part of the cache key. |
| `messages` | `list[dict]` | none | yes | OpenAI-style chat messages, e.g. `[{"role": "user", "content": "..."}]`. Passed through unchanged. |
| `params` | `dict` | `{}` | no | Sampling and other settings for the chat call. Settings the openai client knows (`temperature`, `max_tokens`, `top_p`, `stop`, `logprobs`, ...; see `OPENAI_NATIVE_PARAMS` in `engine.py`) are passed as keyword arguments. **Anything else** (`top_k`, `min_p`, `repetition_penalty`, ...) is moved into `extra_body` automatically, where OpenRouter, HF and vLLM accept it. Writing `params={"extra_body": {...}}` by hand also works, but the cache key hashes `params` exactly as written, so `{"top_k": 40}` and `{"extra_body": {"top_k": 40}}` are *different* cache entries. Pick one form per project and keep it. `max_tokens` (or `max_completion_tokens`) also drives the cost estimate; if absent the estimate assumes 1024. `params["temperature"]` is copied to the `temperature` column of `calls.jsonl`. Part of the cache key. |

Two requests that differ only in `item_id` or `condition` have the same cache key; the second is served from the cache (logged `cached`, $0). If you want two independent samples of the same prompt, give them different `run` (and usually different `seed`).

### 1.1a `DecisionRequest` (one call to a decision model)

`from harness import DecisionRequest`. For System One decision models such as TypeSafe Jev (`typesafe/jev-1.14`, `typesafe/jev-1.13`): you send `state` plus typed `questions` and get probabilities back, not text. Same `extra="forbid"` rule as `Request`. Sent to OpenRouter's `POST /api/alpha/decisions` (not chat completions; the chat endpoint answers 400 "is a decisions model"). Sync mode only; flex and batch are refused. Provider pinning works: the harness sends `provider: {only: [...], allow_fallbacks: false}` (the server enforces it; a wrong pin gives 404 "No allowed providers are available"). For Jev the pin is `["typesafe"]` (endpoint tags `typesafe` and `typesafe/zdr`).

| Field | Type | Default | Required | Meaning |
|---|---|---|---|---|
| `item_id` | `str` | none | yes | Your id. Logged only; not in the cache key. |
| `condition` | `str` | `""` | no | Condition label. Logged only; not in the cache key. |
| `run` | `int` | `0` | no | Repeat index. **Is** in the cache key: `run=1` forces a fresh paid call (use it to measure run-to-run variation). |
| `seed` | `int \| None` | `None` | no | Kept so the log schema matches `Request`. **Not sent** (the endpoint has no seed). In the cache key. |
| `state` | `str \| dict \| list` | none | yes | The content to judge: a string, or a JSON object/array. In the cache key. |
| `questions` | `dict[str, dict]` | none | yes (1+) | `{name: {"type": "noul"\|"choice"\|"score", "instructions": ..., "criteria": ...}}`. `noul` criteria `{"true": ..., "false": ...}`; `choice` criteria `{option: description}` (1 to 255 options); `score` criteria an ordered list (1 to 10 levels). OpenRouter also accepts `box` (image boxes). In the cache key. |

Put `DecisionRequest`s in a `Batch` as you would `Request`s (a batch is all one kind; mixing raises). In a batchfile a decision line has `"kind": "decision"`; `Batch.from_file`/`to_file` handle it. **The real OpenRouter format** (checked 2026-12-01, openrouter.ai/docs and live): request `{model, state, questions, provider?, assets?, session_id?, trace?, user?}`; response `{id, model (dated canonical id), provider, answers, usage: {input_tokens, output_tokens, cost, is_byok, cost_details}}`, with `answers[name]` = `{type: "noul", noul: P(true)}`, `{type: "choice", choice, confidence, probabilities}`, `{type: "score", score, confidence, legend, probabilities}` (score is a 0-based expected level index), or `{type: "refusal"}`. This is TypeSafe's native shape plus OpenRouter's `provider` routing object, `id`, `usage.cost` and the `box` and `refusal` types. Errors: `{"error": {"message", "code"}}`. Answers are rounded to 2 decimals. In `calls.jsonl` a decision row has `decision_answers` (the whole `answers` object), `served_model`, `served_by`, `response_text = null`, `params = null`, `temperature = null`.

### 1.2 `Batch` (a named group of requests for one model via one provider)

`from harness import Batch`.

| Field | Type | Default | Required | Meaning |
|---|---|---|---|---|
| `name` | `str` | none | yes | Batch name. Becomes the run folder `runs/<name>/<timestamp>/` and the `batch` column. Choose a unique, descriptive one per experiment. |
| `model` | `str` | none | yes | Model id as the provider knows it, e.g. `qwen/qwen-2.5-7b-instruct` (OpenRouter) or `Qwen/Qwen2.5-7B-Instruct` (HF, Modal). On `hf` give the bare id without a `:provider` suffix. |
| `provider` | `str` | `"openrouter"` | no | One of `openrouter`, `hf`, `local`, `modal`, `anthropic` (plus any added under `[providers.<name>]` in `harness.toml`). Unknown names raise `ValueError`. |
| `provider_pin` | `list[str] \| None` | `None` | see 1.3 | Exact serving provider(s). Required on `openrouter` and `hf`; not allowed on `local`/`modal`. |
| `reasoning` | `dict \| None` | `None` | no | Passed through as the `reasoning` body field, e.g. `{"effort": "low"}`. Logged as `reasoning_setting`. Part of the cache key. |
| `split_think_tags` | `bool \| None` | `None` | no | Move an inline `<think>...</think>` block out of the reply into `reasoning_content` (`reasoning_kind = "raw"`), and estimate `reasoning_tokens` if the server reports none. `None` means on for provider `modal`/`local`, off elsewhere (so a model whose real answer contains literal tags is not mangled). A reply that opens `<think>` and is cut off before closing it counts as all reasoning; `...</think>answer` with no opening tag (Qwen3 under vLLM) is also handled. Not in the cache key. Prefer fixing it at the source with `REASONING_PARSER` (docs/MODAL.md). |
| `requests` | `list[Request]` or `list[DecisionRequest]` | none | yes | The calls (all chat or all decision, see 1.1a). |
| `out_dir` | `str` | `"runs"` | no | Folder (relative to the repo root, i.e. where `harness.toml` is) that holds run folders. |
| `mode` | `"sync" \| "flex" \| "batch"` | `"sync"` | no | How requests are sent; see 1.4. |
| `flex_fallback` | `bool` | `False` | no | Flex mode only: if flex capacity errors persist after retries, fall back to the default (full price) tier and log it. Off by default so you never pay full price silently. |
| `concurrency` | `int \| None` | `None` | no | Overrides `concurrency` from `harness.toml` (sync/flex parallel requests). |
| `timeout_s` | `float \| None` | `None` | no | Per-request timeout. Overrides `timeout_s` (sync) or `flex_timeout_s` (flex). Give Modal batches about `900` for the cold start. |
| `max_retries` | `int \| None` | `None` | no | Overrides `max_retries`. `0` is honoured. |
| `circuit_breaker` | `int \| None` | `None` | no | Overrides `circuit_breaker` (abort after this many consecutive failures). Must be `>= 1`; `0` (or negative) raises a `ValidationError` rather than meaning "off". |

Methods: `batch.estimate(settings=None)` returns an `Estimate` (3.2); `Batch.from_file(path)`; `batch.to_file(path)`.

### 1.3 Valid `provider` / `mode` combinations and pin format

| provider | `sync` | `flex` | `batch` | `provider_pin` | Pin format |
|---|---|---|---|---|---|
| `openrouter` | yes | yes | yes | **required**, 1+ names | Lower-case provider tag, e.g. `["deepinfra"]`. Sent as `provider: {only: [...], allow_fallbacks: false}`. Matching ignores case; spaces become `-`. Checked against OpenRouter's endpoint list for the model before anything is sent. |
| `hf` | yes | no | no | **required**, exactly 1 name | One provider, e.g. `["novita"]`. The harness sends the model as `<model>:<pin>`. Routing policies `fastest`, `cheapest`, `preferred`, `auto` are refused, as is a `model` that already contains `:`. Checked against the router's `/models` listing. |
| `openrouter` + decision model | yes | no | no | **required** | `["typesafe"]` for Jev. See 1.1a. `hf`, `local` and `modal` refuse `DecisionRequest`. |
| `anthropic` | yes | **refused** | yes | not allowed (no routing; the pin is implicit) | Native Anthropic Messages API, paid from API credits. Model ids are Anthropic's own (`claude-opus-5-5`), not OpenRouter's (`anthropic/claude-opus-5.5`). See 1.3b. |
| `local` | yes | no | no | not allowed | Ollama/LM Studio/vLLM at `HARNESS_LOCAL_BASE_URL` (default `http://localhost:11434/v1`). Free ($0). |
| `modal` | yes | no | no | not allowed | vLLM server on Modal; see 4.5. |

Violations: a missing/ill-formed pin raises `RefusedToRun`; a failed preflight (1.3a) raises `RefusedToRun`; a pin on `local`/`modal`, an unknown provider, or `flex`/`batch` on a provider that lacks them raises `ValueError`. The CLI exits 1 for `RefusedToRun`; `ValueError` shows a traceback (also exit 1).

### 1.3a Preflight (runs before any paid call)

`run`, `estimate`, `batch.estimate()` and `run_batch` check that the model, pin and mode exist upstream, using free GET listings only (cached about an hour in the repo-local cache). `harness check FILE` runs just this and prints a provider by mode table. Python: `harness.preflight(batch, settings=None, transport=None, strict_preflight=None)` or `batch.preflight()`; returns a report (`ok`, `skipped`, `support`) or raises `RefusedToRun` naming what is available.

| Case | How it is decided |
|---|---|
| `openrouter` `sync` | Pin names (`provider_name`, or `tag` before `/`) in `GET /models/<id>/endpoints`. |
| `openrouter` `flex` | An endpoint row with `service_tier == "flex"` or a `tag` ending `/flex` for the pinned provider. |
| `openrouter` `batch` | Endpoint rows of `GET /models/<id>:batch/endpoints` (batch prices are listed as separate `<id>:batch` models; in `GET /models` they carry `endpoints: ["/api/v1/batches"]`). An empty list means no batch variant. |
| `openrouter` decision model | OpenRouter's default `GET /models` **hides** decision models, so the harness reads `GET /models?output_modalities=all` (also for prices; cached separately) and `GET /models/<id>/endpoints` for the pin. `harness check` prints "Decision-only model" when `output_modalities == ["decisions"]`. A chat batch aimed at a decision-only model, a `DecisionRequest` batch aimed at a chat model, and flex/batch mode are refused. |
| `anthropic` | `GET /v1/models/<id>` (Models API, free). 404 refuses; no key or unreachable warns and skips. Flex is refused before this. |
| `hf` | Sync only; the pinned suffix provider must be in the model's `providers` in `GET /v1/models`. |
| `modal` | Config only, no call (a call would cold-start a GPU): the model needs a URL in `[modal.endpoints]` (or `MODAL_VLLM_BASE_URL`). |

If a listing cannot be read the check is skipped with a loud `PREFLIGHT NOT DONE` warning; with `strict_preflight=True` (or `--strict-preflight`, or `strict_preflight = true` in `harness.toml`) the run is refused instead. Not detectable from listings: capacity or rate limits, per-account access (e.g. flex 403), Zero Data Retention conflicts, request features a batch provider rejects, or a provider dropping a model after the check.

### 1.3b `anthropic` provider (native Messages API)

`Batch(provider="anthropic", model="claude-haiku-5-5", mode="sync" | "batch", ...)`. Uses the `anthropic` Python SDK (Messages API, Message Batches API), not the OpenAI-compatible layer, so thinking blocks, usage and batch results are faithful. Needs `ANTHROPIC_API_KEY` (see `.env.example`). Spend source is `anthropic` (credits): default `batch_cap_usd = 10`, `checkpoint_usd = 25`, overridable under `[spend.anthropic]`. Code: `src/harness/anthropic_api.py`, `src/harness/modes/anthropic_batch.py`; prices and per-model capabilities in `providers.toml` `[anthropic.price_table.<model>]`.

**Request mapping.**

| Harness | Messages API |
|---|---|
| `system` / `developer` messages | joined into the top-level `system` (string, or list of text blocks if any message has block content) |
| `user` / `assistant` messages | `messages` (string or Anthropic-native blocks `text`, `image`, `document`, with optional `cache_control`; OpenAI-style `image_url`, tool roles are refused) |
| `params.temperature`, `top_p`, `top_k`, `max_tokens` | same names (`max_completion_tokens` is accepted as an alias). Refused for models that reject sampling params (Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable): see `sampling` in providers.toml |
| `params.stop` (or `stop_sequences`) | `stop_sequences` (a string becomes a one-item list) |
| any other param (`seed`, `n`, penalties, `logprobs`, `response_format`, `extra_body`) | `RefusedToRun` naming the param, before any call |
| `Request.seed` | not sent (the Messages API has no seed); a `seed_ignored` warning is logged once |
| missing `max_tokens` | the API requires it; 1024 is sent and a `max_tokens_default` warning is logged |
| `Batch.reasoning` | thinking / effort, see below |

**Reasoning mapping (OpenRouter-equivalent, `mapping_version = "openrouter-equivalent-v1"`).** The goal is that a native run is comparable to a grounding-gap run made through OpenRouter pinned to Anthropic. OpenRouter's documented translation (https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) plus what grounding-gap's `exp1-gen-claude-*` and `probe-claude-*` runs actually returned gave this table:

| `Batch.reasoning` | Adaptive-thinking models (Opus/Sonnet/Haiku 5.5, Fable, Opus/Sonnet 4.6+) | Budget models (Haiku 4.5) |
|---|---|---|
| `None` | nothing sent (model default) | nothing sent |
| `{"effort": "low"\|"medium"\|"high"\|"xhigh"\|"max"}` | `thinking = {"type": "adaptive", "display": "summarized"}`, `output_config = {"effort": <effort>}` | `thinking = {"type": "enabled", "budget_tokens": max(min(int(max_tokens * r), 128000), 1024)}`, r = 0.95 max/xhigh, 0.8 high, 0.5 medium, 0.2 low, 0.1 minimal; refused unless `max_tokens` > budget |
| `{"effort": "minimal"}` | sent as `low` (as OpenRouter does for Claude) | ratio 0.1 |
| `{"effort": "none"}` or `{"enabled": false}` | `thinking = {"type": "disabled"}` (no effort). **Refused** for models that cannot disable thinking (Opus 5.5, Sonnet 5.5, Fable): OpenRouter returned HTTP 400 "Reasoning is mandatory for this endpoint" for them | same, `disabled` |
| `{"enabled": true}` | adaptive thinking, no effort | medium budget |
| `{"max_tokens": N}` | **refused** (no exact equivalent, see uncertainty) | `budget_tokens = max(N, 1024)` |
| an effort the model lacks (e.g. `xhigh` on Opus 4.6) | refused, no silent substitute | n/a |
| any other key (`exclude`, ...) | refused | refused |

The mapping actually used is recorded in `manifest.json` `extra.anthropic`: `mapping_version`, `reasoning_setting`, `sent_for_last_request` (the exact `thinking` / `output_config`), `thinking_mode`, `price_table_date`, `batch_discount`, `served_models`.

Confidence and uncertainty (read before comparing runs):
- High: OpenRouter's documented budget formula and ratios for budget models; that `output_config.effort` takes precedence over adaptive thinking; that OpenRouter requests summarized thinking (`display: "summarized"`) by default, so thinking text is a summary, not raw reasoning. Evidence: reasoning text in the OpenRouter `batch_output.jsonl` files is a first-person summary with an Anthropic signature.
- Medium-high: that OpenRouter sends adaptive thinking plus `output_config.effort` (not `budget_tokens`) to the 5.x models. OpenRouter does not publish the upstream payload; this is inferred from grounding-gap runs that worked with `max_tokens` 160-512 at effort `low` (a `budget_tokens` payload needs at least 1024) and from reasoning token counts that track the effort (0 at low/medium/high on easy prompts, a few hundred at `max`/`xhigh`).
- Uncertain: how OpenRouter turned `reasoning: {"max_tokens": 1024|2048|4096}` into an upstream request on Haiku 5.5 (the probe runs returned 0 reasoning tokens, so it was probably not a literal `budget_tokens`); how OpenRouter translates `xhigh` for a model with no `xhigh`; whether `none` on Haiku 5.5 was sent as `thinking: disabled` (observed: 0 reasoning tokens, no error). The harness refuses the first two instead of guessing.
- Not equal by construction: OpenRouter's `prompt_tokens` and `completion_tokens` follow the OpenAI convention. Here `prompt_tokens` = `input_tokens` + cache read + cache write, and `completion_tokens` = `output_tokens` (includes thinking), which matched the OpenRouter rows checked. `reasoning_tokens` comes from `usage.output_tokens_details.thinking_tokens` (reported by the API, `reasoning_tokens_source = "reported"`) and counts the raw reasoning, which is longer than the summary text saved.

**Saved thinking.** `reasoning_content` is the concatenated text of all `thinking` blocks. `reasoning_details` is a list in OpenRouter's shape, one entry per block: `{"type": "reasoning.summary", "summary": <text>, "signature": ..., "format": "anthropic-claude-v1", "index": i}` for adaptive-thinking models (their thinking is a summary), `reasoning.text` (key `text`) for budget models, and `{"type": "reasoning.encrypted", "data": ...}` for `redacted_thinking`. `reasoning_kind` is `summary`, `raw`, `encrypted_only` or `none`. Note: OpenRouter's own rows labelled the same summarized Claude text `raw` (type `reasoning.text`); filter on `reasoning_content`, not on the kind, when comparing across routes. Signatures are kept so thinking could be replayed in a conversation.

**Cost.** Anthropic returns no cost. `cost_usd` is computed per request from `usage` and the price table: `input_tokens` x input + `cache_read_input_tokens` x input x 0.1 + cache writes x input x 1.25 (5 minute TTL) or x 2.0 (1 hour; split from `usage.cache_creation`) + `output_tokens` x output (thinking is billed as output), then x 0.5 for Message Batches. Haiku 5.5 has a higher rate when the prompt exceeds 100K tokens. `cost_source = "estimated_from_usage"` (an estimate from published prices, not an invoice; check the Anthropic console). The table is dated (`price_table_date`, copied from the claude-api skill's price list) and lives in `providers.toml`; override a model with `[providers.anthropic.price_table.<model>]` in `harness.toml` (replacing the whole table: copy the rows you need) or add models absent from the table. A model with no price is refused unless `approve=True`.

**Pinning.** There is no provider choice; Anthropic serves the model itself, so `provider_pin` is not allowed. The exact model id the API returned is logged per row in `served_model` (a dated snapshot if the id was an alias), collected in `extra.anthropic.served_models`, and a `served_model_differs` warning is logged if it is not the requested id. Preflight (`harness check`, `run`, `estimate`) calls the free Models API `GET /v1/models/<id>`: a 404 refuses the run ("not served on anthropic at all"); with no `ANTHROPIC_API_KEY`, or the API unreachable, it warns `PREFLIGHT NOT DONE` and continues (refuses under `strict_preflight`). It does not check batch support or per-model capabilities.

**Modes.** `sync`: requests run `concurrency` at a time; 408/409/429/529/5xx and connection errors are retried with exponential backoff, never sooner than a `retry-after` header says (capped at 600 s); 401/403 stop the run (`aborted_auth_error`), a "credit balance too low" 400 stops it (`aborted_no_credit`); every attempt's raw body goes to `responses.jsonl`. `flex`: refused (`ValueError`: no flex tier). `batch`: Message Batches API; same lifecycle as 1.4 (batch id saved in `manifest.json`, poll `processing_status` until `ended`, raw results saved to `batch_output.jsonl` before parsing, `batch-collect` / `--offline` re-parse, resume instead of resubmitting). Results are matched by `custom_id` (the request hash). `errored`, `canceled` and `expired` items become `error` rows and are not billed. Each row's cost is exact (its own usage x batch price), not apportioned; the batch total goes to `spend.jsonl` once per batch id with `cost_source = "estimated_from_usage"`. A batch is split automatically above 100,000 requests or about 200 MB. A custom `transport` for tests must be an `httpx2` transport (the SDK is built on `httpx2`), not an `httpx` one.

**Switching grounding-gap runs from OpenRouter to native is a deviation to record.** Same model weights, but a different route (the cache key includes `provider`, so no OpenRouter result is reused, which is correct), a different token and cost accounting (above), and the reasoning mapping above (inferred, see uncertainty). Record it in the paper repo's DEVIATIONS.md: which runs used which route and `mapping_version`. Do not re-run completed OpenRouter runs; use native only for the runs still to do, and keep each condition on one route where possible.

### 1.4 Modes

- `sync` (default): ordinary chat requests, `concurrency` at a time, per-request retries with exponential backoff on 408/409/429/5xx/connection errors/malformed bodies.
- `flex`: sync requests with `service_tier: "flex"` (cheaper, may be slow or out of capacity). HTTP 403 means the workspace may not use flex: the run stops with state `aborted_flex_forbidden`. If the response does not report `service_tier == "flex"`, a `flex_not_honored` warning goes into `manifest.json` (you are paying standard rates).
- `batch`: OpenRouter Batch API (for `anthropic`: the Message Batches API, see 1.3b), about 50% off, up to 24 h. The OpenRouter batch id is saved in `manifest.json` straight after submission. Re-running the same batch (or `harness batch-collect <run_dir>`) resumes polling instead of paying twice. Cost is reported only for the whole batch and is apportioned over requests by token count (`cost_source = "batch_apportioned"`); the batch's real cost (`usage.cost` from `GET /batches/{id}`) is written to `spend.jsonl` once per batch id, before any row is parsed. Result bodies are parsed leniently (no SDK schema), so values like `service_tier: "batch"` are accepted and logged as received. The raw result lines are saved to `batch_output.jsonl` before parsing. The worst-case cap check always uses full sync prices.

### 1.5 Batchfile (JSONL) accepted by the CLI

One JSON object per line; blank lines are ignored. Line 1 is the **header**: every `Batch` field except `requests`, plus an optional `"type": "header"` (removed on read). Every following line is one `Request` object. `Batch.to_file()` writes exactly this format (omitting `None` header values).

```jsonl
{"type": "header", "name": "ve-qwen7b-morality", "model": "qwen/qwen-2.5-7b-instruct", "provider": "openrouter", "provider_pin": ["deepinfra"], "mode": "sync", "reasoning": null, "concurrency": 8, "timeout_s": 120, "max_retries": 5, "out_dir": "runs"}
{"item_id": "s01", "condition": "morality", "run": 0, "seed": 0, "messages": [{"role": "user", "content": "Rate this sentence 1-10. The cat sat."}], "params": {"temperature": 0, "max_tokens": 50}}
{"item_id": "s01", "condition": "morality", "run": 1, "seed": 1, "messages": [{"role": "user", "content": "Rate this sentence 1-10. The cat sat."}], "params": {"temperature": 0.7, "max_tokens": 50}}
{"item_id": "s02", "condition": "control", "messages": [{"role": "user", "content": "Rate this sentence 1-10. A dog ran."}]}
```

Only `name` and `model` are required in the header (plus a `provider_pin` on openrouter/hf). An empty file raises `ValueError`. The file must not be pretty-printed: one object per physical line.

### 1.6 `harness.toml`

Located by walking up from the current folder (or `--config path`). The folder containing it is the **repo root**: the cache (`.harness_cache.sqlite`), `spend.jsonl`, `.env` and `runs/` all live relative to it. With no `harness.toml`, the current folder is the root and every default applies. Every key is optional. Unknown top-level keys are silently ignored.

Top-level keys:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `strict_preflight` | bool | `false` | Refuse (instead of warn) when a preflight listing cannot be read (1.3a). |
| `batch_cap_usd` | float | `5.0` | Legacy OpenRouter cap (and the cap for custom providers with no built-in default). Prefer `[spend.<source>]` below. |
| `checkpoint_usd` | float | `10.0` | Legacy OpenRouter checkpoint (same rule). Prefer `[spend.<source>]` below. |
| `concurrency` | int | `8` | Parallel requests in sync/flex. |
| `timeout_s` | float | `120.0` | Per-request timeout, sync. |
| `max_retries` | int | `5` | Retries per request (backoff `backoff_base_s * 2^attempt`, jittered). |
| `circuit_breaker` | int | `10` | Abort (state `aborted_circuit_breaker`) after this many consecutive failed requests. |
| `backoff_base_s` | float | `1.0` | Base retry delay. |
| `flex_timeout_s` | float | `600.0` | Per-request timeout, flex. |
| `batch_poll_s` | float | `60.0` | Seconds between polls of an OpenRouter batch. |
| `batch_completion_window` | str | `"24h"` | `completion_window` sent when submitting a batch-mode run. |
| `trackio_project` | str | repo folder name | Trackio project name (see `docs/TRACKIO.md`). |
| `progress_interval_s` | float | `3.0` | How often `progress.json` heartbeat is rewritten. |

`[spend.<source>]`: money limits per **funding source**, where the source is the batch's `provider` (`openrouter`, `hf`, `modal`, `local`). OpenRouter is real money; Modal and HF are hackathon credits. Keys (all optional; an unknown key is an error):

| Key | Meaning |
|---|---|
| `batch_cap_usd` | A batch whose **worst-case** cost is above this refuses to run without `approve`. |
| `checkpoint_usd` | When spend on this source since the last approval **for this source** reaches this, the run stops cleanly (state `stopped_checkpoint`) and further runs on this source refuse until `harness approve` (optionally `--source`). |
| `budget_usd` | Optional total budget for this source in this repo, unset by default. A batch whose worst case plus spend so far would cross it refuses unless `--over-budget` / `over_budget=True`. |

Built-in defaults (`batch_cap_usd` / `checkpoint_usd`): `openrouter` 5 / 10 (or the legacy top-level keys), `modal` 10 / 25, `hf` 2 / 5, `local` free with no caps. Checkpoints are counted per repo per source.

`[prices."<model id>"]`: per-token USD price overrides for models without a public price list (HF, local, Modal, unknown models). Keys: `prompt`, `completion` (USD **per token**, e.g. `0.0000002`). Looked up by `model`, then by the API model string (`model:pin` on HF). Without a price (and not on a free provider) the run refuses unless approved, and rows get `cost_usd = null`.

`[providers.<name>]`: add or override a provider. Merges onto the built-in entry of that name. Keys (all optional for existing providers): `base_url`, `base_url_env`, `base_url_default`, `api_key_env`, `api_key_optional`, `supports_cost_in_response`, `supports_provider_pin`, `supports_pricing_api`, `supports_service_tier`, `supports_batch_api`, `requires_pin`, `pin_style` (`"body"` or `"model_suffix"`), `free`, `billing` (`"tokens"` or `"gpu_time"`), `default_headers`, `api` (`"openai"` or `"anthropic"`), and for `anthropic`: `price_table`, `price_table_date`, `batch_discount`, `cache_write_5m_mult`, `cache_write_1h_mult`, `cache_read_mult` (see 1.3b).

`[modal]` (Modal-hosted vLLM; see `MODAL.md`):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `[modal.endpoints]` | table `model id -> url` | none | Server URL per model (the URL `modal deploy` prints plus `/v1`). Beats `MODAL_VLLM_BASE_URL`. |
| `[modal.revisions]` | table `model id -> sha` | none | Pinned HF commit sha each deployment serves. Recorded in `manifest.json`; a missing entry gives a `modal_revision` warning. |
| `[modal.gpus]` | table `model id -> gpu name` | `L4` | GPU used for the cost estimate. |
| `gpu` | str | `"L4"` | Default GPU when a model has no `[modal.gpus]` entry. |
| `cold_start_s` | float | `120` | Seconds of cold-start allowance added to the cost estimate. |
| `scaledown_s` | float | `180` | Idle seconds the container bills after the last request, added to the estimate. |
| `[modal.gpu_prices_usd_per_hr]` | table `gpu -> USD/hour` | built-in table (T4, L4, A10, L40S, A100-40GB, A100-80GB, H100, H200, B200; checked 2026-11-30) | Overrides/extends the built-in prices. An unknown GPU raises `ValueError`. |

### 1.7 Environment variables

Keys are read from the process environment; `run_batch` and `estimate` both load `<repo root>/.env` first, then fall back to `<repo root>/../harness/.env` (so a paper repo can share the harness's `.env`). Already-set variables are never overridden, so the repo's own `.env` wins over the fallback.

| Variable | Used for |
|---|---|
| `OPENROUTER_API_KEY` | `openrouter` key. |
| `HF_TOKEN` | `hf` key. |
| `ANTHROPIC_API_KEY` | `anthropic` key (Anthropic API credits). |
| `HARNESS_LOCAL_BASE_URL` | `local` server address (default `http://localhost:11434/v1`). No key needed. |
| `MODAL_VLLM_BASE_URL` | `modal` server address, used when the model has no `[modal.endpoints]` entry. |
| `MODAL_VLLM_API_KEY` | Password of the Modal server (optional if the server has none). |
| `HARNESS_USER` | Name recorded by `harness approve` (default: login name; `--user` beats both). |
| `TRACKIO=0` | Switch Trackio logging off. It is on by default (trackio is a dependency); errors in it only warn. `TRACKIO_DIR` moves the local store (default `~/.cache/huggingface/trackio`). |
| `HARNESS_LIVE=1` | Enables the live smoke test (harness development only; spends money). |

### 1.8 CLI

Run as `uv run harness <command>` in the paper repo. All commands except `status` and `batch-collect` accept `--config PATH`.

| Command | Does |
|---|---|
| `estimate FILE [--strict-preflight]` | Runs the preflight (1.3a), then prints each `Estimate` field. Free. |
| `check FILE [--strict-preflight]` | Preflight only: prints which providers serve the model in `sync`/`flex`/`batch` and whether this file's mode and pin are OK. Exit 1 if refused, 2 if the listing was unreachable. Free. |
| `run FILE [--approve] [--over-budget] [--strict-preflight]` | Runs a batchfile, prints a summary, exits with the code in 2.7. |
| `status [PATH]` | Table of recent runs found by `progress.json` under PATH (default repo root); **STALLED** = state `running` with heartbeat older than 120 s. |
| `reparse RUN_DIR` | Rebuilds the parsed fields (`response_text`, `reasoning_content`, `reasoning_details`, `reasoning_kind`, `reasoning_tokens`, `reasoning_tokens_source`, `finish_reason`, `served_by`, `service_tier`) from `responses.jsonl` (sync/flex) or `batch_output.jsonl` (batch) and appends corrected rows to `calls.jsonl` (last row per `request_hash` wins). Costs and token counts are kept. Never calls the network, never rewrites a file; records the pass in `manifest.json` under `extra.reparses`. Errored rows whose raw 200 body exists are recovered. If the run saved neither raw file, only the `<think>` split is applied, to the saved `response_text` (the report says "no raw responses saved"). Exit 1 if there is no `calls.jsonl`. |
| `batch-collect RUN_DIR [--offline]` | Finishes a `mode="batch"` run from the saved `batch.json` and batch id(s). Also repairs a collected run whose rows were logged as errors: results are re-fetched (a free GET) and corrected rows are appended. `--offline` re-parses `batch_output.jsonl` with no network at all. Exit 1 if `batch.json` is missing. |
| `trackio-import RUNS_DIR [--project NAME] [--replace]` | Backfills Trackio from run folders (`manifest.json` + `calls.jsonl`, last row per `request_hash`). Repeat-safe: unchanged runs are skipped, changed ones replaced. Run name `<batch>/<run folder>`; tagged `imported: true`. Lists folders that did not map (no `calls.jsonl`, status failed/running). |
| `spend` | Spend per sibling repo and total, plus spend since last approval. `spend compact [--repo PATH] [--dry-run]` shrinks an old per-call ledger (2.8b). |
| `approve --note TEXT [--user NAME] [--source SOURCE]` | Appends an approval line to `spend.jsonl`; resets the checkpoint counter for that source (default: all sources). |
| `cache stats` | JSON: `path`, `entries`, `total_original_cost_usd`, `size_bytes`. |

---

## 2. Outputs

### 2.1 Where things go

```
<repo root>/                       (folder containing harness.toml)
  harness.toml
  .env
  .harness_cache.sqlite            response cache + price list (never commit)
  spend.jsonl                      ledger: one running-total row per run, plus approvals, batch and Modal costs (commit it; 2.8)
  runs/<batch name>/<UTC stamp>/   one folder per run attempt, e.g. 20261130T115015_123456
      calls.jsonl                  one line per request (2.2)
      manifest.json                run summary (2.3)
      progress.json                live counters + heartbeat (2.4)
      batch.json                   batch mode only: the Batch, for `batch-collect`
      responses.jsonl              sync/flex: the raw API response of every attempt, see below
      batch_output.jsonl           batch mode only: raw result lines exactly as received (never rewritten)
```

`responses.jsonl` has one line per API call attempt, appended and flushed straight away: `{"request_hash", "attempt", "status_code", "body"}` where `body` is the full JSON body exactly as received (for an error, the error body or text). Retries get their own lines. It is the source for `harness reparse` and holds everything the harness does not parse (for example `reasoning_details` of providers added later). **Size:** it is roughly as large as `calls.jsonl` or larger, since reasoning text is stored twice (parsed and raw); a 3,000-call reasoning run is tens of MB. It is not compressed; gzip a finished run's file if you must commit it, and do not delete it (raw outputs are never deleted).

Every `run_batch` call creates a **new** run folder, except a `mode="batch"` re-run or `batch-collect`, which resumes an earlier folder. Never delete these folders.

### 2.2 `calls.jsonl`

One JSON object per line, flushed immediately (a crash loses nothing). Every request of the batch gets exactly one line per run folder, including failures and cache hits. Every line carries every field in the first table, with `null` where unknown.

<!-- calls-fields:start -->
| Field | Type | Meaning / when null |
|---|---|---|
| `batch` | str | `Batch.name`. Never null. |
| `model` | str | `Batch.model` as given (no `:pin` suffix). Never null. |
| `provider` | str | `Batch.provider`. Never null. |
| `served_by` | str \| null | Provider that actually answered (the response's `provider` field, e.g. `"DeepInfra"`). Null on errors and when the server does not report it (HF, local, Modal). |
| `platform` | str | Machine description (`platform.platform()`). Never null. |
| `condition` | str | `Request.condition`. Never null (may be `""`). |
| `item_id` | str | `Request.item_id`. Never null. |
| `run` | int | `Request.run`. Never null. |
| `seed` | int \| null | `Request.seed`; null if none was set. |
| `temperature` | number \| null | `params["temperature"]`; null if not in `params`. |
| `params` | object | `Request.params` as sent (`{}` if none). |
| `reasoning_setting` | object \| null | `Batch.reasoning`; null if not set. |
| `reasoning_tokens` | int \| null | Reasoning tokens used, from `usage.completion_tokens_details`; an estimate when `reasoning_tokens_source` is `estimated`. Null if not reported or on error. |
| `reasoning_content` | str \| null | Reasoning text: `message.reasoning` / `reasoning_content`; if those are empty, the concatenated `text` and `summary` entries of `reasoning_details`; if still empty and `split_think_tags` is on, the inline `<think>` block split off `response_text`. Null if none or on error. |
| `reasoning_details` | list \| null | OpenRouter's raw `message.reasoning_details` array, every entry kept (`reasoning.text` with `text`, `reasoning.summary` with `summary`, `reasoning.encrypted` with an opaque `data`). Null if the response had none or on error. |
| `reasoning_kind` | str \| null | What `reasoning_content` holds: `raw` (the model's own reasoning text, including a split `<think>` block), `summary` (a provider summary only), `encrypted_only` (only an opaque block; no readable text), `none`. Null on error. |
| `reasoning_tokens_source` | str \| null | `reported` when `reasoning_tokens` came from `usage`, `estimated` when the harness estimated it (think-tag split on a server that reports none: completion tokens times the reasoning share of the characters). Null when no count is known or on error. |
| `prompt_tokens` | int \| null | Input tokens. Null on error or if not reported. |
| `completion_tokens` | int \| null | Output tokens. Null on error or if not reported. |
| `response_text` | str \| null | The model's reply (`message.content`, minus a split-off `<think>` block). Null on error, and may be null if the model returned only tool calls or hit a limit. |
| `finish_reason` | str \| null | e.g. `stop`, `length`. Null on error. |
| `cost_usd` | number \| null | Cost of this call in USD. `0.0` on `cached` rows. Null on errors and when neither the provider nor a price table gives a cost (e.g. Modal: GPU cost is only in `spend.jsonl`/`manifest.json`). |
| `cost_source` | str \| null | How `cost_usd` was obtained; see 2.5. Null when `cost_usd` is null. |
| `latency_ms` | int | Wall time of the call in ms, including retries. `0` on cached rows. Batch-mode rows: set only on cached rows (0); otherwise null. |
| `timestamp_start` | str | ISO-8601 UTC when the call began (batch mode: when the batch was submitted). |
| `timestamp_end` | str | ISO-8601 UTC when it finished (cached rows: same as start). |
| `status` | str | `ok`, `error` or `cached`; see 2.6. |
| `error` | str \| null | `"ExceptionName: message"` when `status == "error"`; otherwise null. |
| `request_hash` | str | SHA-256 cache key of (model, provider, pin, messages, params, seed, run, reasoning). Use it to join/dedupe across run folders. |
| `harness_version` | str \| null | Installed harness package version; null if not installed as a package. |
| `git_commit` | str \| null | `git rev-parse HEAD` of the repo root at run time; null if not a git repo. |
| `service_tier` | str \| null | Tier the response reports (`flex`, `default`, ...). Null if not reported or on error. |
| `provider_pin` | list \| null | `Batch.provider_pin`; null if none. |
| `decision_answers` | object \| null | Decision rows only (see 1.1a): the response's full `answers` object, probabilities included (`{name: {type, noul \| choice+confidence+probabilities \| score+confidence+legend+probabilities}}`). Null on chat rows and on errors. |
| `served_model` | str \| null | Decision rows only: the model the response reports (the dated canonical id, e.g. `typesafe/jev-1.14-20261014`). Null on chat rows and on errors. |
<!-- calls-fields:end -->

Extra fields that appear only on some rows:

<!-- calls-conditional-fields:start -->
| Field | Type | Appears when |
|---|---|---|
| `attempts` | int | On `ok` and `error` rows (not on `cached` rows): number of tries made, 1 = no retries. In batch mode always 1. |
| `original_cost_usd` | number \| null | On `cached` rows only: what the original paid call cost (null if unknown). `cost_usd` is `0.0` on that row. |
| `flex_fallback` | bool | Flex mode, only on rows that fell back to the default tier (`true`). Absent otherwise. |
| `cache_read_tokens` | int | `anthropic` provider, rows from a real call (not `cached` rows): prompt tokens read from Anthropic's prompt cache (already included in `prompt_tokens`). |
| `cache_write_tokens` | int | `anthropic` provider, same rows: prompt tokens written to the prompt cache (included in `prompt_tokens`). |
| `stop_reason` | str | `anthropic` provider, same rows: Anthropic's native `stop_reason` (`end_turn`, `max_tokens`, `stop_sequence`, `refusal`, ...). `finish_reason` carries the normalised OpenRouter-style value. |
<!-- calls-conditional-fields:end -->

At the end of a run, if any `ok` row has `reasoning_tokens > 0` but no `reasoning_content`, the CLI prints a warning with the count, it is logged, and it is stored in `manifest.json` (`extra.reasoning_unsaved`, `extra.warnings`); `BatchResult.reasoning_unsaved` carries it in Python. Look at `reasoning_kind` (`encrypted_only` or `none`) to see why.

Notes on `cached` rows: the response fields (`response_text`, tokens, `served_by`, `service_tier`, `cost_source`, reasoning fields) are copied from the original call; `cost_usd` is `0.0`; `latency_ms` is `0`; timestamps are the time of the cache hit. A `cached` row is not a failure; it is how a resumed run accounts for work already paid for.

### 2.3 `manifest.json`

Written at the start of a batch-mode submission, on every poll, and at the end. Keys:

| Key | Type | Meaning |
|---|---|---|
| `batch` | str | Batch name. |
| `config` | object | `{"batch": <Batch without requests>, "n_requests": int, "estimate": <Estimate dict, 3.2>, "approved": bool}`. |
| `started` | str | ISO-8601 UTC. Kept from the first pass when a run is resumed. |
| `ended` | str | ISO-8601 UTC of the latest write. |
| `state` | str | How the run stopped; see 2.6. |
| `status` | str \| null | Outcome (`completed`, `completed_with_errors`, `failed`); null only while `state == "running"`. |
| `counts` | object | `total`, `done`, `errors`, `cached`, `spend_usd`, `est_remaining_usd`, `last_error` (str or null). `done` includes errors and cached. |
| `total_cost_usd` | number | Same as `counts.spend_usd`. For Modal this includes the GPU estimate. |
| `extra` | object | Run-specific facts (below). May be `{}`. |
| `not_run` | int | Requests never attempted (stopped early). Present on runs that reached the normal end. |

`extra` may hold: `warnings` (object `key -> message`; keys `flex_fallback`, `flex_not_honored`, `modal_root`, `modal_revision`, `seed_ignored`, `max_tokens_default`, `served_model_differs`); `error` (str, a batch-API failure); `modal` (object: `base_url`, `served_model` = `{id, root, max_model_len, owned_by}` or null, `pinned_revision`, `cost` = `{gpu, gpu_usd_per_hr, wall_s, overhead_s, prices_checked, cost_usd}`); `anthropic` (provider `anthropic`: `mapping_version`, `reasoning_setting`, `sent_for_last_request`, `thinking_mode`, `price_table_date`, `batch_discount`, `served_models`; see 1.3b); `batches` (batch mode: list of `{id, hashes, submitted_at, status, collected, cost_usd, usage}`; `cost_usd`/`usage` are the batch-level cost from `GET /batches/{id}`, one per OpenRouter batch; `collected` flips to true when results are logged).

### 2.4 `progress.json`

Rewritten every `progress_interval_s` seconds while running and at the end. Contains all of `counts` (`total`, `done`, `errors`, `cached`, `spend_usd`, `est_remaining_usd`, `last_error`) plus: `state` (2.6), `status` (null until finished), `heartbeat` (ISO-8601 UTC), `run_dir` (str). Batch mode adds `batch_ids` (uncollected OpenRouter batch ids), `batch_status` (`id -> status`), and `batch_request_counts` (OpenRouter's own counts; lags, an estimate only).

### 2.5 `cost_source` values

| Value | Where | Meaning |
|---|---|---|
| `estimated_from_usage` | `calls.jsonl`, `spend.jsonl` | `anthropic` provider: tokens from the response `usage` (input, output, cache read/write) x the dated price table in `providers.toml`, x 0.5 for Message Batches. An estimate, not an invoice. In batch mode each row is exact, and the batch total (sum of its rows) is written to `spend.jsonl` once per batch id. |
| `reported` | `calls.jsonl` | The provider returned `usage.cost` (OpenRouter; HF when present). Authoritative. |
| `estimated` | `calls.jsonl` | Provider gave token counts but no cost; computed as tokens x price from the price list or `[prices]`. |
| `batch_apportioned` | `calls.jsonl` | Batch mode: OpenRouter reports one cost for the whole batch, shared across requests by token count. |
| `modal_gpu_estimated` | `spend.jsonl` only | Modal GPU time: GPU $/hour x (wall time + cold-start + scale-down allowance). An estimate, not an invoice. |
| `reported` (decisions) | `calls.jsonl` | `usage.cost` of `/api/alpha/decisions`. If absent: `estimated` = `input_tokens` x listed prompt price (completion is $0). |
| null | `calls.jsonl` | No cost known (errors; or no price available). |

A `cached` row keeps the original `cost_source` but its `cost_usd` is 0.0.

### 2.6 Status values

- Per-call `status` in `calls.jsonl`: `ok` (answered, paid), `cached` (served from the cache, $0), `error` (failed after retries; see `error`).
- Run `state` (`manifest.json`, `progress.json`, `BatchResult.state`): `running`; `finished` (every request handled); `aborted_circuit_breaker` (too many consecutive failures); `stopped_checkpoint` (cumulative spend reached `checkpoint_usd`); `aborted_flex_forbidden` (flex 403); `failed` (batch API error; also written when the batch API refuses submission); `submitted` (batch mode, written in `manifest.json` while OpenRouter is still processing).
- Run `status` (outcome): `completed` = state `finished` and no errors; `completed_with_errors` = finished, some requests errored; `failed` = any state other than `finished`, or every request errored. A batch-mode manifest in state `submitted` shows `status: "running"` (not final) until collection finishes.

### 2.7 CLI exit codes (`run`, `batch-collect`)

| Code | Meaning |
|---|---|
| 0 | `completed`. |
| 1 | `completed_with_errors`; or the run was refused (`RefusedToRun`: over cap, no price, unapproved checkpoint, bad pin); or `batch-collect` found no `batch.json`; or an uncaught error such as `ValueError`/`BatchApiError` traceback. |
| 2 | `failed`: every request errored, or the run stopped early (circuit breaker, checkpoint, flex forbidden). |

`BatchResult.exit_code` gives the 0/1/2 of a finished run in Python. `estimate`, `status`, `spend`, `approve` and `cache stats` exit 0. `harness spend` prints four things: spend per repo (all sibling repos); spend per funding source (a total, then each repo); spend per account x source across all repos (old lines without `account` show as `unrecorded`); and, for this repo, a line per source with spend since its last approval and checkpoint, plus budget, spent and remaining if a budget is set. `estimate` and `run` print `spent so far / budget / remaining after this batch (worst case)`.

### 2.8 `spend.jsonl`

One JSON object per line, append-only, at the repo root. Kinds:

- `{"type": "run_total", "timestamp", "run_dir", "batch", "model", "provider", "account", "n_paid_calls", "cost_usd", "cost_source", "first_ts", "last_ts"}`: **the per-call money of one run folder and one source, as a running total** (`run_dir` is relative to the repo root; `cost_usd` and `n_paid_calls` are cumulative for that run; `cost_source` is a count per source, e.g. `{"reported": 120}`). It is appended on the run's first paid call, then every 50 paid calls or $0.50 of new cost, and once more at the end of the run on every exit path (finished, checkpoint stop, circuit breaker, exception). Rows are never rewritten: **the last `run_total` per (`run_dir`, `provider`) wins**; readers count the difference between successive rows, so an approval between two rows splits the run's money correctly. A resumed run (`resume_dir`) continues its own total. This keeps the ledger at a few lines per run instead of one per call.
- Old ledgers hold `{"type": "spend", ...}` lines, one per paid call; they are still read, together with `run_total` rows, by `harness spend`, the caps, the checkpoint and the budgets. `spend` lines are also still written for batch and Modal costs (below).

- `{"type": "spend", "timestamp", "batch", "model", "provider", "cost_usd", "account"}`: one per paid call in ledgers written before `run_total` (no longer written per call); batch mode writes **one per OpenRouter batch** (not per request) with extra keys `batch_id` and `cost_source: "batch_reported"`; re-collecting never writes a second line for the same `batch_id`. Modal runs write a single line per run with extra keys `cost_source: "modal_gpu_estimated"`, `gpu`, `wall_s`. Cached rows write nothing.
- `{"type": "manual_total", "provider", "account", "cost_usd", "note", "timestamp"}`: **hand-written**, for sibling repos that do not use the harness (e.g. belief-agency). Example: `{"type": "manual_total", "provider": "modal", "account": "cyrus", "cost_usd": 60, "note": "approx. total from STATUS.md", "timestamp": "2026-12-02"}`. `cost_usd` is a **running total**, not an increment: for each (repo, `provider`, `account`) only the latest row counts (by `timestamp`, then by file order; a date alone is fine). A missing `account` is `"unrecorded"`. A `cost_usd` that is not a number >= 0 is skipped with a warning (the previous valid row stays), as is a line that is not JSON. The amount is added to every total in `harness spend` (per repo, per source, per account x source), marked `(manual)`, and to personal budgets (`HARNESS_BUDGET_<SOURCE>_USD`). It is **ignored** by caps, checkpoints, `budget_usd` and approvals of harness runs. `harness spend compact` keeps these rows verbatim.
- `{"type": "approval", "timestamp", "user", "note", "spend_before_approval_usd", "account"}` plus `"source"` when approved for one source (`harness approve --source`): written by `harness approve`. The checkpoint counter for a source is the sum of its `spend` lines (by `provider`) after the last `approval` that has that `source` or no `source`; an approval without `source` (all lines written before sources existed) approves every source. Passing `approve=True` to `run_batch` does **not** write an approval; it only lifts the per-batch cap.
- `{"type": "budget_override", "timestamp", "user", "batch", "source", "scope", "worst_usd", "spent_usd", "budget_usd", "note", "account"}`: written when a batch runs with `--over-budget` / `over_budget=True` and its worst case did cross the source's `budget_usd` (`scope: "repo"`) or your personal budget (`scope: "account"`, `spent_usd` then being your account's total on that source across all repos). It does not reset any counter.
- **`account`**: every line (spend, approval, budget_override, batch_reported) carries `account`, the value of `HARNESS_ACCOUNT` (read from the `.env` chain: repo `.env`, then `../harness/.env`); `"unknown"` plus one stderr warning per process if unset. Lines written before this existed have no `account` and are reported as `"unrecorded"`; ledgers are never rewritten. `manifest.json` also has a top-level `account`.
- **Personal budget**: `HARNESS_BUDGET_<SOURCE>_USD` (e.g. `HARNESS_BUDGET_MODAL_USD=100`, source upper-cased) is compared with your account's total spend on that source over every `../*/spend.jsonl`. Worst case crossing it refuses unless `--over-budget` / `over_budget=True`. Unset: no limit.
- **Not double counted:** batch mode and Modal never write `run_total` rows. Batch rows in `calls.jsonl` carry an apportioned share (`cost_source = "batch_apportioned"`), but the real cost is the single `batch_reported` line; Modal call rows have `cost_usd = null` and the GPU estimate is the single `modal_gpu_estimated` line. Those lines stay one row each, verbatim.
- **Crash safety (reconciliation):** a run that dies between flushes has more money in its `calls.jsonl` than in the ledger. Every reader (`harness spend`, the batch cap, checkpoint, `budget_usd` and personal budget checks, `harness approve`) therefore takes, for each run that is **not final**, the larger of the ledger total and the sum of `cost_usd` over its `calls.jsonl` (ok and error rows, batch-apportioned shares excluded, retried rows not de-duplicated, which is how they were charged). A run is final when its `manifest.json` has a finished `state` (not `running`/`submitted`) and its `progress.json` is not `running`; final runs trust the ledger, so the check stays fast. Runs under `runs/` that never reached a flush are found by scanning `runs/**/progress.json`. The difference counts as spend after the last approval (never under-counts). It is only an in-memory adjustment: nothing is written to the ledger.
- **Compaction:** `harness spend compact [--repo PATH] [--dry-run]` rewrites an old per-call ledger as `run_total` rows (see 2.8b). No per-day rotation: at a few lines per run the file stays small (grounding-gap: 54 MB, 252,560 lines -> 94 KB, 215 lines).
- Every `spend` line carries `provider` (its funding source) on all paths: sync, flex, batch (`batch_reported`) and Modal (`modal_gpu_estimated`).

### 2.8b `harness spend compact [--repo PATH] [--dry-run]`

One-off migration of a ledger that has one `spend` line per call. Per-call lines carry no run folder, so lines of the same (batch, model, source, account) between two approvals become one `run_total` row with `run_dir` `legacy/<batch>/<n>`, `cost_source` `{"legacy_per_call": N}` and `compacted: true`. Approvals, overrides, `batch_reported` and `modal_gpu_estimated` lines stay verbatim and in order. Before replacing anything it checks that totals per source, per account x source and since each approval are identical before and after (tolerance 1e-9) and **refuses** otherwise, leaving the file untouched. The original is saved gzipped as `spend.jsonl.pre-compact.gz` (`-2`, `-3` ... if one exists; it never overwrites). Running it again changes nothing. `--dry-run` reports sizes and totals only. **Do not commit `spend.jsonl.pre-compact*`**: add it to `.gitignore` (even gzipped it is a few MB, and the original is in git history anyway); keep the file locally for a while, then delete it.

### 2.8a Trackio (`harness.track`)

One Trackio project per paper repo, one run per run folder (`<batch>/<run folder>`). Config: `model, provider, provider_pin, mode, reasoning, params, harness_version, git_commit, started, ended, run_dir, status, imported`. Metrics by step (request count in completion order): `done, errors, cached, cost_usd, latency_ms` (mean of paid calls); final step logs `summary/n_requests, n_ok, n_error, n_cached, error_rate, refusal_rate, total_cost_usd, latency_mean_ms, latency_p50_ms, latency_p95_ms`. Python: `harness.track.log_result(name, metrics, paper_values=None, config=None, project=None)` logs `<key>_ours`, `<key>_paper`, `<key>_diff` and a `comparison` table; it never raises. Guide: `docs/TRACKIO.md`.

### 2.9 `harness.parse` helpers

`from harness.parse import extract_number, extract_labeled, detect_refusal, Parsed`. Pure functions; nothing is dropped. `extract_number` and `extract_labeled` return `Parsed(value, parse_status, matched)`; keep `parse_status` as a column next to your value and count the non-`ok` ones.

| Function | Returns | `parse_status` values |
|---|---|---|
| `extract_number(text, lo, hi, label="Rating")` | `Parsed(value: float \| None, ...)` | `ok`: number found right after `label` and inside `lo..hi`. `fallback_last`: no label hit; used the last in-range number anywhere in the text. `out_of_range`: numbers exist but none inside `lo..hi` (value `None`). `unparsed`: no numbers, or empty/None text (value `None`). |
| `extract_labeled(text, label)` | `Parsed(value: str \| None, ...)` | `ok`: text after `Label:` or `Label=` to the end of that line. `unparsed`: label absent, empty value, or empty/None text. |
| `detect_refusal(text)` | `(bool, str \| None)`: whether a refusal phrase matched, and the regex that matched | none (keyword heuristic; treat as a flag, not ground truth) |

`from harness.parse import decision_expected` reduces one entry of `decision_answers` (see 4.6):

| `answer["type"]` | `decision_expected(answer)` returns |
|---|---|
| `noul` | P(yes) as a float |
| `score` | the expected level (float; 0-based level index, e.g. 0 to 2 for 3 levels), recomputed from `probabilities` if `score` is missing |
| `choice` | `{option: probability}` rescaled to sum to 1 (the API rounds to 2 decimals); with `numeric=True` the probability-weighted mean of the option labels (they must be numbers) |
| `refusal`, junk, all-zero probabilities | `None` |

`Parsed.matched` is the matched snippet (or `None`). The unused `missing_label` status was removed; an absent label is `unparsed`.

---

## 3. Python API return values

```python
from harness import Batch, Request, run_batch, arun_batch, preflight, RefusedToRun, BatchResult
```

### 3.1 `run_batch(batch, approve=False, settings=None, transport=None, resume_dir=None, strict_preflight=None, offline=False, over_budget=False) -> BatchResult`

Blocking; `arun_batch` is the `async` version (use it inside a running event loop). `settings` defaults to `Settings.load()` (finds `harness.toml`); `transport` is for tests; `resume_dir` resumes a batch-mode folder. Raises `RefusedToRun` (needs a human OK: over the source's cap and not `approve`, would cross the source's budget and not `over_budget`, no known price, checkpoint reached for the source, bad pin), `ValueError` (unknown provider, unsupported mode/pin, unknown Modal GPU), or `BatchApiError` (batch-mode API refusal; importable from `harness.runner`). Request-level failures never raise: they become `error` rows.

`BatchResult` (dataclass):

| Field | Type | Meaning |
|---|---|---|
| `state` | str | Run state (2.6). |
| `run_dir` | `Path` | The run folder containing `calls.jsonl` etc. |
| `estimate` | `Estimate` | The pre-run estimate (3.2). |
| `counts` | dict | `total`, `done`, `errors`, `cached`, `spend_usd`, `est_remaining_usd`, `last_error`. |
| `total_cost_usd` | float | Spend of this run. |
| `not_run` | int | Requests not attempted. |
| `status` | str | `completed` / `completed_with_errors` / `failed`. |
| `.exit_code` | int (property) | 0, 1 or 2 as in 2.7. |

Check `result.status` and `result.counts["errors"]` before using the results; a non-raising return does not mean every call succeeded.

### 3.2 `batch.estimate()` / `harness.estimate.estimate_batch(batch, settings=None)` -> `Estimate`

Free (reads only the public price list, cached for a day). Dataclass; `.to_dict()` gives a plain dict (this is what is stored in `manifest.json` under `config.estimate` and printed by `harness estimate`):

| Field | Type | Meaning |
|---|---|---|
| `n_requests` | int | Requests in the batch. |
| `n_cached` | int | Already in the cache (will cost $0). |
| `n_to_run` | int | `n_requests - n_cached`. |
| `input_tokens` | int | Guess: characters / 4 over the uncached requests (errs high). |
| `worst_output_tokens` | int | Sum of `max_tokens` (default 1024 each) over uncached requests. |
| `typical_output_tokens` | int | Half of the worst case. |
| `worst_usd` | float | Cost with all output tokens used, at **full sync price even for flex/batch**. This is what the cap is checked against. For Modal: estimated GPU cost. |
| `typical_usd` | float | Cost at typical output. |
| `expected_usd` | float | `typical_usd`, halved in batch mode. |
| `mode` | str | `Batch.mode`. |
| `priced` | bool | False if no price was found for the model (costs then show as 0 and a real run refuses without approval). |
| `batch_cap_usd` | float or null | The cap in force for this batch's funding source (null: free source, no cap). |
| `exceeds_cap` | bool | `worst_usd > batch_cap_usd`. |
| `source` | str | Funding source (the batch's provider). |
| `spent_usd` | float | Spent so far from this source in this repo (all time). |
| `budget_usd` | float or null | `[spend.<source>] budget_usd`, if set. |
| `remaining_after_usd` | float or null | `budget_usd - spent_usd - worst_usd` (worst case); null without a budget. |
| `exceeds_budget` | bool | `remaining_after_usd < 0`: running needs `over_budget=True`. |
| `account` | str | `HARNESS_ACCOUNT` ("unknown" if unset). |
| `personal_budget_usd` | float or null | `HARNESS_BUDGET_<SOURCE>_USD`, if set. |
| `personal_spent_usd` | float | This account's spend on this source across all sibling repos (0 without a personal budget). |
| `personal_remaining_after_usd` | float or null | `personal_budget_usd - personal_spent_usd - worst_usd`; null without one. |
| `exceeds_personal_budget` | bool | `personal_remaining_after_usd < 0`: running needs `over_budget=True`. |

### 3.3 Loading results back (pandas)

`calls.jsonl` has nested columns (`params`, `reasoning_setting`, `provider_pin`), so build the frame from parsed dicts rather than `pd.read_json(lines=True)` (which can mangle dtypes and nested values). Only the paper repo needs pandas; the harness does not.

```python
import json
from pathlib import Path
import pandas as pd

def load_calls(result_or_dir) -> pd.DataFrame:
    run_dir = Path(getattr(result_or_dir, "run_dir", result_or_dir))
    with (run_dir / "calls.jsonl").open(encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])

df = load_calls(result)                       # one run folder
good = df[df["status"].isin(["ok", "cached"])]

def load_all(batch_name: str, root: Path = Path("runs")) -> pd.DataFrame:
    """Every run folder of a batch, newest answer per request kept."""
    frames = [load_calls(p.parent) for p in sorted((root / batch_name).glob("*/calls.jsonl"))]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp_end")
    ok = df[df["status"].isin(["ok", "cached"])]
    return ok.drop_duplicates(["item_id", "condition", "run"], keep="last")
```

To reread the numbers a run recorded, `json.loads((run_dir / "manifest.json").read_text())`. Total spend for a repo: run `harness spend` (a ledger mixes per-call `spend` lines and cumulative `run_total` rows, so summing lines yourself is wrong).

---

## 4. Recipes

### 4.1 Repeated sampling (run indices)

`run` and `seed` are in the cache key, so each (item, run) is its own paid call and a re-run re-uses all of them.

```python
N_RUNS = 5
requests = [
    Request(item_id=item["id"], condition=cond, run=r, seed=1000 + r,
            messages=[{"role": "user", "content": prompt(item, cond)}],
            params={"temperature": 0.7, "max_tokens": 200})
    for item in items for cond in conditions for r in range(N_RUNS)
]
batch = Batch(name="study1-samples", model="qwen/qwen-2.5-7b-instruct",
              provider="openrouter", provider_pin=["deepinfra"], requests=requests)
print(batch.estimate().worst_usd)         # over the source's cap (OpenRouter $5)? ask a human before approve=True
result = run_batch(batch)
df = load_calls(result)                   # group by item_id, condition; the sample index is `run`
```

Without distinct `run` (or `seed`), identical requests collapse into one call plus cache hits.

### 4.2 Judge or coder call at T=0

```python
Request(item_id=row_id, condition="judge", run=0, seed=0,
        messages=[{"role": "system", "content": RUBRIC},
                  {"role": "user", "content": answer_text}],
        params={"temperature": 0, "max_tokens": 20})
```

Use a separate `Batch` (own `name`) for the judge model so its logs and spend stay separate. T=0 is not guaranteed bit-identical across providers; the cache is what makes a re-run return the same answer. Parse with `extract_number(text, lo, hi, label="Score")` and store `parse_status`. For a reasoning model, set `Batch(reasoning={"effort": "low"})` and a larger `max_tokens`.

### 4.3 Resume a crashed or stopped run

Run the **same** batch again (same `name`, model, provider, pin and requests). Finished requests come back as `cached` rows at $0 in a new run folder; only missing/errored ones are sent.

```python
result = run_batch(batch)
if result.status != "completed":
    print(result.state, result.counts["last_error"])
```

If the previous run ended with `stopped_checkpoint`, a human must first run `uv run harness approve --note "why"`; otherwise `RefusedToRun`. Errored requests are not cached, so they are retried. Combine run folders with `load_all` (3.3).

### 4.4 Collect a `mode="batch"` run later

```python
batch = Batch(name="study1-bulk", ..., mode="batch")
run_batch(batch)          # submits, saves the OpenRouter batch id in manifest.json, polls
```

If the session ends, either run the same script again (it finds the folder with an uncollected batch and resumes polling, no second submission) or:

```
uv run harness status                       # shows batch ids and states
uv run harness batch-collect runs/study1-bulk/<stamp>
```

Results are logged to the same `calls.jsonl`, with `cost_source = "batch_apportioned"`. `calls.jsonl` is append-only: when a re-collect replaces an `error` row, the corrected row is appended and the later line for a request wins in the counts and status. Raw results are in `batch_output.jsonl`; `uv run harness batch-collect <run_dir> --offline` re-parses them with no network.

### 4.5 Modal run (open-weight model no provider serves)

1. Deploy once (see `MODAL.md`): `MODEL_ID=... MODEL_REVISION=<40-char sha> uv run --env-file .env modal deploy modal_apps/vllm_server.py`.
2. In the paper repo's `harness.toml`:
   ```toml
   [modal.endpoints]
   "Qwen/Qwen2.5-7B-Instruct" = "https://<workspace>--vllm-qwen-qwen2-5-7b-instruct-serve.modal.run/v1"
   [modal.revisions]
   "Qwen/Qwen2.5-7B-Instruct" = "<sha>"
   [modal.gpus]
   "Qwen/Qwen2.5-7B-Instruct" = "L4"
   ```
3. Run with no pin and a long timeout (cold start):
   ```python
   batch = Batch(name="study1-qwen7b-modal", model="Qwen/Qwen2.5-7B-Instruct",
                 provider="modal", timeout_s=900, requests=requests)
   print(batch.estimate())   # GPU-time estimate, not tokens
   result = run_batch(batch)
   ```
4. Cost: `calls.jsonl` rows have `cost_usd = null`; the estimated GPU cost is one `spend.jsonl` line (`cost_source: "modal_gpu_estimated"`) and `manifest.json` `extra.modal.cost`; the pinned revision and what the server reports are in `extra.modal`.
5. **Stop the app when done**: `uv run modal app stop -y <app name>`.

### 4.6 Decision models (TypeSafe Jev): ratings with a 21-option choice

`score` allows at most 10 ordered levels, so a -10 to 10 rating is asked as a **choice with 21 options** labelled `"-10"` ... `"10"`, and the expected rating is computed from the probabilities (`decision_expected(..., numeric=True)`). The probability-weighted mean is the right summary for a distribution over a scale; `choice` alone is just the mode.

```python
from harness import Batch, DecisionRequest, run_batch
from harness.parse import decision_expected
import json, pandas as pd

SCALE = {str(i): f"{i} (-10 = completely ungrammatical, 0 = unsure, 10 = perfectly grammatical)"
         for i in range(-10, 11)}
Q = {"grammaticality": {"type": "choice", "instructions": "Rate the grammaticality of the sentence.",
                        "criteria": SCALE}}
requests = [DecisionRequest(item_id=s["id"], condition="gram", state={"sentence": s["text"]}, questions=Q)
            for s in sentences]
batch = Batch(name="gram-jev", model="typesafe/jev-1.14", provider="openrouter",
              provider_pin=["typesafe"], requests=requests)
result = run_batch(batch)
rows = [json.loads(l) for l in (result.run_dir / "calls.jsonl").read_text().splitlines()]
for r in rows:
    if r["status"] in ("ok", "cached"):
        r["rating"] = decision_expected(r["decision_answers"]["grammaticality"], numeric=True)
```

Notes: (1) Dedupe by `request_hash` as always. (2) Measured live (2026-12-01): the same request sent twice (`run=0` then `run=1`) gave identical `noul` answers but 21-option probabilities that moved by up to 0.03 per option (top choice stable at "-1", but the expected rating was -1.23 vs -0.72, a 0.5 difference on the 21-point scale), so the model is **not bit-deterministic**; use `run` repeats and the cache to settle it. (3) Probabilities are rounded to 2 decimals, so very thin tails read as 0. (4) The option description text matters (it is the label the model reads); keep it identical across items. (5) Cost is about $0.00001 to $0.00005 per call (input tokens only, $0.042 per million).
