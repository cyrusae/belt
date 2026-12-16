# Running open-weight models on Modal

For models that no provider on OpenRouter or the HF router serves (for example `Qwen/Qwen2.5-7B-Instruct`, or the gated `google/gemma-3-4b-it`), we rent a GPU on Modal and run a small server on it. The server speaks the same "OpenAI-style" chat protocol as every other provider, so the harness uses it like any other provider (`provider="modal"`). Weights are full precision (bf16, no quantisation).

Everything below runs from the `harness/` folder. Keys live in `.env` (never commit it): `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`, `MODAL_VLLM_API_KEY`.

## One-time setup (already done for this team)
Two Modal secrets hold the keys inside Modal: `harness-vllm-api-key` (the password the server demands) and `harness-hf-token` (to download gated models). To recreate them from `.env` without printing the values:
```
set -a; . ./.env; set +a
uv run modal secret create harness-vllm-api-key MODAL_VLLM_API_KEY="$MODAL_VLLM_API_KEY" --force
uv run modal secret create harness-hf-token HF_TOKEN="$HF_TOKEN" --force
```

## 1. Deploy a model
Pick the model and its exact weights version (a 40-character "commit sha", so results can be reproduced; a branch name is refused):
```
curl -s https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct | python3 -c "import json,sys;print(json.load(sys.stdin)['sha'])"
MODEL_ID=Qwen/Qwen2.5-7B-Instruct MODEL_REVISION=<that sha> \
  uv run --env-file .env modal deploy modal_apps/vllm_server.py
```
For a **thinking model** (Qwen3, DeepSeek-R1 style) also set `REASONING_PARSER=<name>` (see "Thinking models" below).
Optional: `GPU=L4` (default; right for models up to about 8B in bf16; use `A100-80GB` for bigger ones), `MAX_MODEL_LEN=4096`. Each model gets its own app named after it (`vllm-qwen-qwen2-5-7b-instruct`) and its own URL. Deploying does not start a GPU; it only registers the app.

## 2. Get the URL
`modal deploy` prints a line like `https://<workspace>--vllm-qwen-qwen2-5-7b-instruct-serve.us-east.modal.run`. Add `/v1` and put it in the paper repo's `harness.toml`, together with the sha and the GPU:
```
[modal.endpoints]
"Qwen/Qwen2.5-7B-Instruct" = "https://....modal.run/v1"
[modal.revisions]
"Qwen/Qwen2.5-7B-Instruct" = "<sha>"
[modal.gpus]
"Qwen/Qwen2.5-7B-Instruct" = "L4"
```
(`harness.toml.example` has the full template. For a single model you can use `MODAL_VLLM_BASE_URL` in `.env` instead.)

## 3. Run a batch
Make a batch with `provider="modal"` (no `provider_pin` needed), and give it `timeout_s=900` because the first request waits for the cold start:
```
Batch(name="ve-qwen7b", model="Qwen/Qwen2.5-7B-Instruct", provider="modal", timeout_s=900, requests=...)
```
then `uv run harness estimate batch.jsonl` and `uv run harness run batch.jsonl`. The first request wakes the GPU (minutes); later ones are fast. Use temperature 0 for repeatable answers.

## Thinking models (`REASONING_PARSER`)
Without a parser, vLLM returns a thinking model's reasoning inline as `<think>...</think>` at the start of `message.content`, and `reasoning_tokens` is 0 (seen in the Qwen3-8B pilot). Setting `REASONING_PARSER` at deploy time adds `--reasoning-parser <name>` to `vllm serve`, and the reasoning then arrives in `message.reasoning` (older vLLM called it `reasoning_content`; the harness reads both). Per vLLM's reasoning-outputs docs (checked 2026-12-01), `--reasoning-parser` is the only flag needed: `--enable-reasoning` is not mentioned there any more (not tested live on 0.33.0; if a deploy rejects the flag, say so in STATUS.md).

| Model family | `REASONING_PARSER` |
|---|---|
| Qwen3 (Qwen/Qwen3-8B etc., thinking on by default) | `qwen3` |
| DeepSeek-R1, R1-distills, QwQ-32B | `deepseek_r1` |
| DeepSeek-V3.1 | `deepseek_v3` (thinking off by default; enable via `chat_template_kwargs`) |
| Gemma 4 | `gemma4` (thinking off by default) |
| GLM-4.5 | `glm45` |
| Granite 3.2 / 4.2 | `granite` / `granite_thinking_parser` |
| Non-thinking models (Qwen2.5, Gemma 3, Llama) | leave unset |

The full list is in the vLLM docs (docs.vllm.ai, "Reasoning Outputs"). A parser changes only how the reply is split, not what the model generates, but it is part of the deployment: note it in STATUS.md. The harness also has a fallback for deployments without a parser: for `provider="modal"` and `"local"` it splits an inline `<think>` block into `reasoning_content` and estimates `reasoning_tokens` (`reasoning_tokens_source = "estimated"`); see `split_think_tags` in docs/REFERENCE.md. Responses are saved raw in `responses.jsonl`, so `harness reparse <run_dir>` can redo the split offline.

## 4. STOP the app when you are done
```
uv run --env-file .env modal app stop vllm-qwen-qwen2-5-7b-instruct
```
Stopping removes the app and the URL (redeploy to get it back; the downloaded weights stay in the Modal Volume `harness-hf-weights`). Check with `uv run --env-file .env modal app list`. If you forget, the GPU still shuts itself down about 3 minutes after the last request, so a forgotten app costs nothing while idle.

## Cost model
Modal charges for GPU seconds, not tokens. The harness estimates:

`cost = GPU price per hour x (batch wall time + cold-start allowance + idle tail) / 3600`

- GPU prices are in `harness.toml` `[modal.gpu_prices_usd_per_hr]` (defaults built in; checked on modal.com/pricing on 2026-11-30: L4 $0.80/hr, A10 $1.10, L40S $1.95, A100-80GB $2.50, H100 $3.95).
- Allowances: `cold_start_s` (default 120) and `scaledown_s` (default 180, the idle time before the container is released).
- It is written to `spend.jsonl` with `cost_source="modal_gpu_estimated"`, one line per batch (not per request), and into `manifest.json` under `extra.modal` along with the pinned revision and what the server reports about itself (`/v1/models`). A batch that is fully cached costs $0.
- It is an estimate: the real bill is on modal.com/settings (usage). Compare after the first runs.

## Gotchas
- **Cold start**: the first request after idle takes minutes (container start plus loading about 15 GB of weights; the very first deploy also downloads them). Do not run several sequential small batches with gaps over 3 minutes, as each pays a cold start.
- **One GPU at a time** (`max_containers=1`): requests queue rather than scale out. Keep `concurrency` modest.
- **Gated models** (Gemma): Cyrus must accept the license on the model's HF page with the account that owns `HF_TOKEN`, or the download fails.
- **The server is public but password-protected** with `MODAL_VLLM_API_KEY`. Never paste the key or the `.env` into chats or commits.
- **Changing the model or revision means a new deploy**; the cache key includes the model id but not the revision, so record the revision in `harness.toml` and do not reuse a cache across revisions.
- Outputs at temperature 0 are normally identical across runs, but GPU batching can very rarely change a token; the harness cache hides this on re-runs.
- vLLM is pinned to one version in `modal_apps/vllm_server.py` (`VLLM_VERSION`); changing it can change outputs, so note it in STATUS.md.
