# HF submission layout recon (2026-11-30)

Source: Claude Code orchestrator session (Cyrus), via a Sonnet subagent reading public org items. No official template, participant guide or verdict/results schema has been published yet. Paper claiming on the papers Space is still a placeholder ("Claim this paper is a placeholder until claiming opens").

## Observed
- **Space `hjerpe-empiria-runs`**: a Trackio dashboard only (`app.py` = `import trackio; trackio.show()`, `requirements.txt` = `trackio<1.0`). The bucket is mounted read/write at `/data` and holds `trackio/*.db`. README front-matter: title, emoji, colorFrom, colorTo, `sdk: gradio`, app_file, pinned, `hf_oauth: true`.
- **Dataset `mindguard-table2-repro`**: `results/<model>.jsonl`, one row per item (`id, pSafe, pUnsafe, score, score_loose, label, conversation`). It has no card and is a copy of the bucket `mindguard-repro-out`. This suggests the pattern: jobs write to a bucket, then results are published as a dataset.
- **Model `ns128-five-way-fno`**: the closest thing to a full writeup. The README has "Built with ML Intern" badges, the title "Table N of <paper> — reproduction attempt", a `## Verdict` section with a bold verdict and numbered reasons, an assets table and a "what can be reconstructed" section. Its scripts are `*_repro.py` and `*_stats.py`. Tag: `arxiv:<id>`. It notes that `hf_jobs` and `hf_sandbox` returned 403.
- **Dataset `papers`** columns: arxiv_id, title, authors, presentation, track, difficulty, background, method, **claim**, claim_source, metric, comparison, **falsification_criterion**, image, image_kind, caption, arxiv_url, openreview_url, ... The per-paper JSON on the Space adds `details`: Metric, "The paper reports", "Counts as reproduced if", Author code, Compute. **Define each verdict against the official claim and falsification_criterion strings.**

## Provisional per-paper Space layout (inferred; replace when the official template lands)
```
README.md          front-matter + ## Verdict + paper-vs-ours table + links (trace dataset, bucket)
run_experiment.py  single end-to-end entrypoint (or run.sh)
uv.lock / requirements.txt (+ Dockerfile if needed)
results/results.json   {claim, paper_value, our_value, metric, seeds, verdict}   # our schema
results/*.jsonl        per-item raw outputs
logs/                  one file per run, failed runs included
verdict.json           {verdict, reason, claim_id}                              # our schema
app.py                 optional (trackio.show() or Gradio explainer)
```
Companion Hub repos: `<name>-trace` dataset (agent traces) and `<name>-out` bucket (raw outputs, Trackio DB, mounted at /data).
