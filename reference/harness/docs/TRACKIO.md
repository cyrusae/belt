# Trackio: seeing our runs on a dashboard

Trackio is Hugging Face's small experiment tracker. It stores numbers in a file on this computer and shows them as charts in a browser. Nothing leaves your machine unless you publish it (last section).

## What a "run" is in our setup
- One **project** per paper repo. Its name is the repo folder name (for example `grounding-gap`). Change it with `trackio_project = "name"` in `harness.toml`.
- One **run** per harness run folder, that is one batch. The run is named `<batch>/<run folder>`.
- Each run records: the settings (model, provider, pin, mode, reasoning, parameters, harness version, git commit, real start and end time, the folder path, and `imported: true/false`), charts of progress (requests done, errors, cached, cost so far, average latency), and final numbers (`summary/n_ok`, `n_error`, `refusal_rate`, `total_cost_usd`, latency average, median and 95th percentile).
- Analysis results are runs too: `harness.track.log_result("table7", {"mean_r": 0.41}, paper_values={"mean_r": 0.45})` shows ours, the paper's and the difference side by side.

## Live logging
Automatic whenever a batch runs. Turn it off with `TRACKIO=0`. If Trackio fails, the batch carries on and prints a warning.

## Backfilling older runs
```
uv run harness trackio-import runs
```
(in a paper repo; `--project NAME` overrides the project). Safe to repeat: runs already there are skipped, a run whose folder changed since (for example a recovered batch) is replaced. Only the **last** row per request is counted, so old error rows that were later fixed do not show. Imported runs carry `imported: true`; Trackio stamps them with the import time, so the real start and end are in the run's settings (`started`, `ended`). Folders with no `calls.jsonl`, and runs whose status is failed or still running, are listed so you can look at them.

## Looking at it locally
```
uv run trackio show --project grounding-gap
```
It opens a dashboard in your browser. The data lives in `~/.cache/huggingface/trackio` (set `TRACKIO_DIR` to somewhere else if you prefer). It is outside the repos, so nothing gets committed.

## Publishing later (needs Cyrus's OK; creates things on the Hub)
**Not run yet.** Trackio can sync a local project to a Space. The commands below assume you are logged in (`hf auth login`) and `hf` is installed.

Option A, a private Space per paper that holds its own data:
```
uv run trackio sync --project grounding-gap --space-id <org>/grounding-gap-runs --private
```
Without `--private` the new Space is **public**. `trackio sync --all` syncs every project that has a configured Space. For live logging straight to a Space instead, `trackio.init(..., space_id=...)` does that (not wired in; ask first).

Option B, as in the org example (a dashboard Space plus a bucket mounted at `/data` that holds the database): create the bucket and a Space whose `app.py` is
```
import trackio
trackio.show()
```
with `requirements.txt` containing `trackio<1.0`, mount the bucket at `/data`, then copy the local database (`~/.cache/huggingface/trackio/<project>.db`) into the bucket's `trackio/` folder. See `docs/hf-layout-recon.md` for the org example (`hjerpe-empiria-runs`).

Before either: decide the names (`<org>/<paper>-runs`?) and public vs private.
