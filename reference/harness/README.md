# harness

The shared "model-call desk" for our hackathon repos. Every request to a model goes through it, so we get the same safety and the same logs everywhere: timeouts and retries, a cache (never pay twice), a spending cap, and one log line per call.

**Full input/output reference** (every field, file and exit code): [`docs/REFERENCE.md`](docs/REFERENCE.md).

## 1. Add it to a paper repo

In the paper repo, run `uv add --editable ../harness` (this writes the `[tool.uv.sources]` line for you). Copy `../harness/harness.toml.example` to `harness.toml` in the paper repo root; the cache, `spend.jsonl` and `runs/` will live next to it. Put your keys in that repo's `.env` (names are in `.env.example`, e.g. `OPENROUTER_API_KEY`). Never commit `.env`.

## 2. Minimal example

```python
from harness import Batch, Request, run_batch

requests = [
    Request(item_id="s01", condition="morality", run=0, seed=0,
            messages=[{"role": "user", "content": "Rate this sentence 1-10. ..."}],
            params={"temperature": 0, "max_tokens": 50}),
]
batch = Batch(name="ve-qwen7b-morality", model="qwen/qwen-2.5-7b-instruct",
              provider="openrouter", provider_pin=["deepinfra"], requests=requests)

print(batch.estimate())          # cost estimate, spends nothing
result = run_batch(batch)        # refuses if worst case is over the cap
print(result.run_dir)            # runs/<batch>/<timestamp>/calls.jsonl
```

**Pinning is required.** On `openrouter` and `hf` you must name the exact provider with `provider_pin`; the harness checks that provider really serves the model and refuses to run otherwise. On `hf` use one provider (e.g. `provider_pin=["novita"]`, sent as `Qwen/Qwen2.5-7B-Instruct:novita`); `fastest`/`cheapest` are rejected.

**Modes** (`Batch(mode=...)`, OpenRouter only except sync): `sync` (default), `flex` (cheaper, slower, add `flex_fallback=True` only if you accept full-price fallback), `batch` (about 50% off, can take up to 24 hours). A batch-mode run saves its OpenRouter batch id at once; if your session ends, run the same command again, or `uv run harness batch-collect runs/<batch>/<time>`, and it picks up the results without paying twice. `harness status` shows the live batch ids.

Providers: `openrouter`, `hf`, `local` (Ollama etc., set `HARNESS_LOCAL_BASE_URL`), `modal` (set `MODAL_VLLM_BASE_URL`), `anthropic` (native Claude on Anthropic API credits, see below). To turn model replies into numbers, use `harness.parse` (`extract_number`, `extract_labeled`, `detect_refusal`); items it cannot read come back as `unparsed`, never dropped.

## 3. Commands

Run these in the paper repo, with `uv run harness ...`:

| Command | What it does |
|---|---|
| `check batch.jsonl` | Preflight only: shows which providers serve the model in sync, flex and batch mode and whether your mode and pin are valid. Free. `run` and `estimate` do this check first; add `--strict-preflight` to refuse when the listing is unreachable. |
| `estimate batch.jsonl` | Show the expected cost. Spends nothing. |
| `run batch.jsonl [--approve] [--over-budget]` | Run a batch file. |
| `status` | Show running and recent batches; **STALLED** means no heartbeat for 2 minutes. |
| `spend` | Money spent per repo and in total. |
| `spend compact [--repo PATH] [--dry-run]` | Shrinks an old one-row-per-call `spend.jsonl` to one row per run (totals checked identical; original kept as `spend.jsonl.pre-compact.gz`, do not commit it). |
| `approve --note "why" [--source openrouter]` | A human OKs more spending (one source, or all). |
| `reparse <run_dir>` | Rebuild parsed fields (reasoning text, `reasoning_details`, `<think>` split) from the run's saved raw responses (`responses.jsonl` or `batch_output.jsonl`), appending corrected rows. No network. |
| `cache stats` | How many answers are saved. |

**Raw responses and reasoning.** Sync and flex runs save the full JSON body of every API call to `responses.jsonl` in the run folder (batch runs already have `batch_output.jsonl`); expect it to be about as big as `calls.jsonl` or bigger. `calls.jsonl` rows carry OpenRouter's `reasoning_details` array, a `reasoning_kind` (`raw`, `summary`, `encrypted_only`, `none`), and `reasoning_content` is filled from the details when the plain field is empty. A run that ends with reasoning tokens but no saved reasoning text prints a warning with the count. For `modal`/`local`, inline `<think>` blocks are split out of the answer (`split_think_tags`).

**Exit codes of `run`:** 0 = all fine (`completed`), 1 = finished but some requests errored (`completed_with_errors`) or the run was refused, 2 = every request errored, or the run was stopped early by the circuit breaker or the spending checkpoint (`failed`). The same word is written to `manifest.json` as `status` and shown by `harness status`. The summary line lists ok, cached and errored counts.

## Decision models (TypeSafe Jev)

"System One" models such as `typesafe/jev-1.14` do not write text: you send `state` plus typed `questions` (`noul` = yes/no, `choice`, `score`) and get probabilities back. Use `DecisionRequest` instead of `Request`, pin the provider to `["typesafe"]`, sync mode only:

```python
from harness import Batch, DecisionRequest, run_batch
from harness.parse import decision_expected

q = {"ok": {"type": "noul", "instructions": "Is the sentence grammatical?",
            "criteria": {"true": "Grammatical.", "false": "Not grammatical."}}}
batch = Batch(name="jev-demo", model="typesafe/jev-1.14", provider_pin=["typesafe"],
              requests=[DecisionRequest(item_id="a", state={"sentence": "The cats is sleeping."}, questions=q)])
run_batch(batch)   # calls.jsonl: decision_answers (full probabilities), served_model; response_text is null
```

`harness check` reports such models as decision-only. For a -10 to 10 rating (score allows only 10 levels) use a 21-option choice and `decision_expected(answer, numeric=True)`: see `docs/REFERENCE.md` 1.1a and 4.6.

## Open-weight models on Modal
Models that no provider serves (e.g. `Qwen/Qwen2.5-7B-Instruct`, later `google/gemma-3-4b-it`) run on a rented GPU through `modal_apps/vllm_server.py` (vLLM, pinned version and pinned HF revision, full bf16 precision). One deployment and one URL per model: set it under `[modal.endpoints]` in `harness.toml` (falls back to `MODAL_VLLM_BASE_URL`), use `provider="modal"`. Modal bills GPU time, so the harness writes an estimate (GPU $/hour x wall time + cold-start allowance) to `spend.jsonl` with `cost_source="modal_gpu_estimated"`, and records the pinned revision and what the server reports in `manifest.json`. **Stop the app when done** (`modal app stop -y <name>`). Full guide: `docs/MODAL.md`.

## 4. Spending: estimate, approve, continue

**Native Anthropic API.** `Batch(provider="anthropic", model="claude-haiku-5-5", mode="sync"|"batch", reasoning={"effort": "low"}, ...)` runs Claude on your Anthropic API credits instead of OpenRouter cash (set `ANTHROPIC_API_KEY`; model ids are Anthropic's own, no `provider_pin`, no `flex`). `batch` uses the Message Batches API at 50% off. Anthropic returns no cost, so it is computed from usage x a dated price table (`cost_source="estimated_from_usage"`). The `reasoning` setting is translated the way OpenRouter does it, so runs are comparable; the mapping, its uncertainty and what to record when switching a paper repo's remaining Claude runs from OpenRouter are in `docs/REFERENCE.md` section 1.3b.

Limits are per **funding source** (the provider), because OpenRouter is real money while Modal and HF are hackathon credits:

| Source | Batch cap (needs `--approve` above it) | Check-in every |
|---|---|---|
| openrouter | $5 | $10 |
| modal | $10 | $25 |
| hf | $2 | $5 |
| anthropic | $10 | $25 |
| local | free, no caps | none |

1. **Estimate first.** Run `estimate` (or `batch.estimate()`). Worst case over the source's cap? The run refuses, naming the source and cap, until a human agrees and you add `--approve` (or `approve=True`).
2. **Check-in per source.** Real spend is logged in `spend.jsonl` (with its `provider`). When a source reaches its check-in amount since its last approval, the run stops cleanly, and nothing runs on that source until a human types `uv run harness approve --source openrouter --note "OK, continuing because ..."`. Without `--source` the approval covers all sources.
3. **Optional budget.** Set `[spend.openrouter] budget_usd = 40` (or `modal`, `hf`) in `harness.toml`. `estimate` and `run` then show spent so far, budget, and what is left after the batch (worst case). A batch that would cross it refuses unless you add `--over-budget` (`over_budget=True`); the override is written to `spend.jsonl`. Caps and check-ins still apply. Override any cap in the same table; see `harness.toml.example`.
4. **See the money.** `uv run harness spend` shows spend per repo, per source across all repos, per account x source, and this repo's check-in and budget status per source.
5. **Whose keys pay.** Set `HARNESS_ACCOUNT=<your name>` in your `.env` (who pays: your own keys, your name). It is stamped as `account` on every `spend.jsonl` line (unset: `"unknown"`, with a warning). Old lines without it show as `unrecorded`.
6. **Optional personal budget.** `HARNESS_BUDGET_<SOURCE>_USD=100` in your `.env` (e.g. `HARNESS_BUDGET_MODAL_USD`) caps your account's total on that source across all sibling repos. It behaves like the repo budget: `estimate` shows what is left, `run` refuses unless `--over-budget`, and the override is logged. Unset: no limit.
7. **Rerunning is free for finished items.** Answers are cached, so after a crash or a stop, run the same batch again and only the missing items are sent.
8. Every call, including failures, is a line in `runs/<batch>/<time>/calls.jsonl`. Never delete these.

Developers of the harness itself: `uv run ruff check` and `uv run pytest` (all offline). The live smoke test only runs with `HARNESS_LIVE=1`.
