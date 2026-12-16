# AGENTS.md: harness

> Standard template from `harness/templates/AGENTS.md`. Edit the template and re-sync; keep paper-specific material in the **This paper** section at the bottom.

## Orientation
- This is a two-person team (Cyrus, the lead, and AJ) doing a **HuggingFace NeurIPS 2026 reproduction hackathon**, Nov 30 – Dec 13, 2026. **The deadline is Dec 13. Changes after it don't count.**
- Each submission is one public HF Space per paper. It contains: one script that runs the experiment from start to finish; the exact environment (`uv.lock`); results (the paper's number next to ours); full logs of every run, failed ones included; a verdict (verified, falsified or inconclusive, with reasons); and the agent trace saved to a Hub dataset.
- Sibling repos sit in the same parent folder: `harness`, `belief-agency`, `grounding-gap`, `metaphor`, `stereotales`, `value-entanglement`. **`belief-agency` is independent of the harness:** it is set up with HF's ML Intern and has its own conventions, and it is not part of the harness spend ledger, so `harness spend` totals exclude it.
- **`../harness`** holds the shared request router (it sends every model call to the right inference provider) and the shared tooling. Useful docs: `harness/DAY-ONE-MORNING-PLAN.md` (the master plan) and `harness/docs/hf-layout-recon.md` (the provisional Space layout).
- **Priority order:** first reproduce the core claim and the assigned task exactly as HF phrased them (see below). Extensions come after that, and only once a human says go.

## The humans
- Neither Cyrus nor AJ writes Python, though both can read some of it. Explain code changes in plain language.
- Their backgrounds are linguistics, CS and poetry, and both are new to ML research. **Gloss technical and statistical terms the first time you use them** in a session (e.g., "McNemar test, a significance test for paired yes/no outcomes").
- **If you are about to make an assumption about methods, data, or anything else that affects results, stop and ask a human.** Write the open question in `STATUS.md` if nobody is around to answer it.

## Hard rules
- Use `uv` for all Python (`uv add`, `uv run`). Don't use pip or conda, and don't install anything globally.
- Lint (`uv run ruff check`) and test (`uv run pytest`) before every commit. Prefer deterministic checks over eyeballing.
- Don't assume an operating system. Use `pathlib`, and never hardcode `/Users/...` or similar paths.
- Never commit secrets (`.env`) or license-restricted data. Key names are standardized in `harness/.env.example`.
- **All model and inference calls go through the harness.** Don't write one-off API clients; if the harness lacks something you need, note it in `STATUS.md`.
- Code must be able to run in an HF Space in the end. Keep the entrypoint a single script.
- Commit and push your own work in small, descriptive commits.

## Spending
- **Estimate the cost before sending any batch.** A batch estimated over its source's cap (OpenRouter **$5**, Modal $10, HF $2) needs a human's OK first.
- **Get a check-in at each source's checkpoint** of spend since Cyrus last approved it (OpenRouter **$10**, Modal $25, HF $5). The harness enforces this through `spend.jsonl`. Run `uv run harness spend` to see it per repo and per source. If `harness.toml` sets a `budget_usd` for a source, **never pass `--over-budget` or `--approve` without a human's explicit OK.**
- Set `HARNESS_ACCOUNT` in your `.env` to your name; charges go to whoever's keys run the batch.
- `spend.jsonl` keeps one running-total row per run (not per call), so it stays small. If yours is huge (old per-call rows), run `uv run harness spend compact --dry-run`, then without `--dry-run`. Add `spend.jsonl.pre-compact*` to `.gitignore`; don't commit the backup.
- Never re-pay for a request that has already been paid for. Rely on the harness cache and resume.

## Reproduction honesty
- Log every run, including failed and aborted ones. Never overwrite or delete raw outputs; write new files instead.
- Record every deviation from the paper in `DEVIATIONS.md` (fewer items, other models, other seeds, other providers, changed prompts, and so on), each with a reason.
- Verdicts are judged against the official claim text below. "Inconclusive, with clear reasons" is a legitimate result.
- Report numbers honestly, including null and contrary results. A clearly argued falsification can win a prize; massaged numbers can't.

## Using the harness (lessons so far; updated 2026-11-30)
- **At the start of every session, run `git -C ../harness pull`.** The harness changes often. Its `STATUS.md` log lists recent changes, and `docs/REFERENCE.md` is the authoritative input/output reference.
- **Before building a batch, run `uv run harness check <batchfile>`.** It shows which modes (sync, flex, batch) and pinned providers actually exist for the model.
- **When reading `calls.jsonl`, keep only the last row per `request_hash`.** Recovered or retried runs append corrected rows after the old error rows, so taking every row double-counts.
- **Write `params` the same way throughout a project.** The cache key hashes `params` exactly as written, so `{"top_k": 40}` and `{"extra_body": {"top_k": 40}}` are different requests, and switching between them pays twice. Non-OpenAI params like `top_k` are moved into `extra_body` automatically.
- **Keys load from `../harness/.env`.** No per-repo `.env` is needed.

## Experiment tracking (Trackio)
- The hackathon expects Trackio. The harness logs every batch to a local Trackio project named after this repo automatically (`TRACKIO=0` turns it off). Old runs can be backfilled with `uv run harness trackio-import runs/`, which is safe to re-run.
- **Log every headline result** with `harness.track.log_result(name, metrics, paper_values=...)`, so the dashboard shows our numbers next to the paper's. This covers analyses that make no model calls, e.g. recomputations.
- View the dashboard with `uv run trackio show --project <this repo>`. Publishing goes to a **private** Space `cyrusae/<repo>-runs`, which is made public at submission. Only do it when a human says so; the commands are in `../harness/docs/TRACKIO.md`.

## Handoff protocol (agents switch often because of usage limits)
- **`STATUS.md` is the source of truth.** Read it first. Update it before you stop, even mid-task, with what you did, what's next, what's blocked, open questions for the humans, and the spend ledger.
- **Sign every STATUS/doc entry** with a timestamp, tool, model and user, e.g. `2026-11-30 10:00 · Claude Code / Opus 5.5 / Cyrus`.
- Don't delete agent session logs. They are a required deliverable and will be scrubbed of personal data at the end.
- Keep a human-involvement note: when a human made a decision or intervened, add one line to `STATUS.md`. The submission form will ask how much we helped the agent.

## This paper
This repo is the shared harness, not a paper. See DAY-ONE-MORNING-PLAN.md (Harness section) for requirements.
