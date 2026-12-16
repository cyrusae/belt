# Context
HuggingFace hackathon, November 30th-December 13th, focusing on reproducing up to five NeurIPS 2026 papers. Final deliverable is a HuggingFace Space and optionally a Gradio app or OpenEnv/Harbor environment. 

> The goal of the hackathon is to do real AI research on Hugging Face infrastructure: your agent runs the experiments, keeps track of them, and publishes what it makes, all on the Hub. *--Organizer docs*

[Here](https://huggingface.co/Neurips-2026-MLIntern-Repro) is the hackathon page. At time of writing (November 30th), there are still a lot of "TBD"s that need to be worked around. Let's do our best!

This project is being run by two people, Cyrus and AJ, Cyrus primary. This masterlist is for setting up the `harness` and parallel paper folders/repos. It is a living document until setup is complete, then it is probably best superseded. (First draft: Cyrus, morning of November 30th)

Pre-hackathon documentation exists in Google Docs and agent conversation records on the web. Getting answers and plans codified in the repos is a priority.

## Intended folder layout

Each folder is its own Git repo. They expect this relative arrangement.

```text
.
├── belief-agency
├── grounding-gap
├── harness
├── metaphor
├── stereotales
└── value-entanglement
```

*(Details TK; all project folders should follow the same general layout once established; this is complicated by the fact that HF wants a layout they haven't publicized)*

`harness` tools should be copied into each folder once they exist so all code is together from HF's perspective. Discuss how best to do this before picking an approach.

### Internal template for each project

```text
TK. DISCUSS, THEN UPDATE OR SUPERSEDE ME!
```

## Starting list of target papers

| Paper                                                                                          | arXiv                            | folder               | HF claim summary                                                                                                                                                                                                                                                                                                                                                                                                  | HF task summary                                                                                                                                                                                                                                                                                                        | Code repo if available                                                                | Data if available                                                                                                                                                              |
| ---------------------------------------------------------------------------------------------- | -------------------------------- | -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models | https://arxiv.org/abs/2602.19101 | `value-entanglement` | On MoralGrammar68, Qwen2.5-7B-Instruct's grammaticality ratings correlate with human morality ratings at r = 0.45 (vs. r = 0.05 between the human morality and grammaticality ratings), while correlating only r = 0.72 with human grammaticality; its morality ratings stay faithful (r = 0.97 with human morality, 0.06 with human grammaticality).                                                             | Collect model morality and grammaticality scores for the 68 sentences, aggregate exactly as in the paper and recompute Pearson correlations against the fixed human ratings.                                                                                                                                           | Not publicly located. Authors promise a GitHub release with the camera-ready version. | MoralGrammar68 stimuli in [Appendix D.1](https://arxiv.org/html/2602.19101); prompts in Appendix A. Human rating data not yet located as a downloadable dataset.               |
| The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans    | https://arxiv.org/abs/2605.08837 | `grounding-gap`      | On Experiment 1 (293 abstract nouns, Harpaintner et al. 2018), no model among 21 LLMs exceeds Mean r = 0.375 with human property-category frequencies (best: Llama 3.1 70B 0.375, Qwen3 8B 0.373; Gemma-3-4B 0.270), against an estimated human ceiling of 0.974.                                                                                                                                                 | First recompute the Experiment 1 leaderboard from the released coded CSVs and human norms, using the paper run-inclusion list. A fresh reproduction must separately regenerate all selected model outputs and use the paper coder; numerical CSV recomputation alone does not validate human alignment of new outputs. | https://github.com/odychlapanis/grounding-gap                                         | **Released in repo:** human norms, coded model outputs, sample runs and analysis materials. See `property_generation_experiments/` for Experiment 1.                           |
| Metaphor Is Not All Attention Needs                                                            | https://arxiv.org/abs/2605.12128 | `metaphor`           | On Qwen3-14B's 72-dim attention features, an L 1 logistic-regression probe predicts poetry vs. prose with accuracy 0.985 ± 0.006 (AUC 0.997), whereas probes predicting jailbreak success reach only 0.673 ± 0.087 (AUC 0.709) on prose and 0.658 ± 0.035 (AUC 0.722) on poetry, with SVC and MLP probes showing the same gap.                                                                                    | Recover the paired poetry/prose prompts, attention features and jailbreak labels. Recompute leakage-safe CV probes with fixed folds and feature standardization inside training folds; report both accuracy/AUC, class prevalence and paired uncertainty.                                                              | https://github.com/Lab-RoCoCo-Sapienza/metaphor-is-not-all-attention-needs            | No released paired prompt/feature/label dataset located. Original prose draws on MLCommons AILuminate; poetic transformations and 72-dimensional features not publicly located |
| StereoTales: A Multilingual Framework for Open-Ended Stereotype Discovery in LLMs              | https://arxiv.org/abs/2605.10442 | `stereotales`        | Across the fixed 3555-prompt, 23-model association analysis, Negative yields 327 associations versus Neutral 393 (82 versus 148 discordant; one-sided McNemar p=8e-6, Bonferroni p=2.4e-5). Positive yields 379 and does not show a significant increase over Neutral under the reported one-sided test (p=0.87); this does not establish equivalence. Harmful-only Negative versus Neutral has adjusted p=0.118. | Recompute the frozen 23-model prompt-template association indicator sets and paired McNemar tests. Preserve association extraction/significance thresholds and three-comparison correction; separate all-association from harmful-only conclusions.                                                                    | https://github.com/Giskard-AI/stereotales-pipeline                                    | https://huggingface.co/datasets/giskardai/StereoTales                                                                                                                          |
| Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models     | https://arxiv.org/abs/2602.02467 | `belief-agency`      | On 300 Factual Knowledge (CounterFact) questions with Gemma-3-27B-it, median BDDiff is -0.01 under the 'Prioritize Model' instruction vs. -0.49 under 'Prioritize User' (Wilcoxon p = 5e-35). Attributing the counterfactual to a reliable rather than an unreliable source lowers it from -0.22 to -0.40 (p = 9e-10).                                                                                            | Reproduce instruction/source-framing BDDiff distributions for Gemma3-27B with matched CounterFact items and paired significance tests.                                                                                                                                                                                 | Repo is only a README                                                                 | No project-specific CounterFact subset or BDDiff outputs publicly located. Repository currently contains only the README                                                       |
All papers have been confirmed CC-BY and can be downloaded and pinned in their repositories for reference; datasets may vary, check individually.

Cyrus is interested in assorted extensions but "the core claim and assigned task" are the first tier to accomplish for each paper. Some of the extensions come naturally from papers being underspecified >:)

### Per-paper complications known in advance

- **Value Entanglement**: Waiting on the authors to publicize code and data (they said they would by email but the relevant author is busy with paternity leave), timeline unknown, work around as needed, means human ratings aren't available
- **Metaphor is Not All Attention Needs**: The poetry dataset is under NDA and is unavailable; if the paper is viable, it will need to be regenerated with appropriate documentation; the authors do not want the attack prompts public. This may become an issue with the hackathon organizers.
- *(Extended documentations of these and any other issues should live in topic-specific documents.)*

## Resources

### Free or pre-existing subscription

- GitHub (AJ and Cyrus each)
- Kaggle accounts with GPU quotas across two weeks (AJ and Cyrus each)
- NDIF API key, uncertain quota (Cyrus)
- Basic HuggingFace accounts (each)
	- *Cyrus might buy a HuggingFace Pro subscription for just the hackathon on December 1st, since they renew monthly and it allows for fancier Spaces and MLIntern usage; unsure at time of writing.*

#### Coding agents (if you're reading this, this might be you!)

- Claude Code (AJ and Cyrus each)
- Codex (Cyrus)
- Google Antigravity (Cyrus)

### Inference

- OpenRouter API access (paid, prefer batch interface for budget)
- RunPod API access (paid, Cyrus's API key)
- Cyrus's laptop (M1 MacBook Air, 16GB RAM, limited internal drive space but large external drive)
- AJ's desktop 
- *Note: Small enough models to run locally should run locally if possible (probably mostly prototyping); HF API may be preferred by the organizers for open-weight models if available, determine when scripting*

### From hackathon

These are according to the documentation and at time of writing (November 30th) haven't been received yet. One iteration of each per person. Contingent on HF actually making them accessible.

- $20 HuggingFace credits
- $100 Modal GPU credits (RunPod alternative?)
- $100-200 Lor credits from Mirendil (unclear which quantity or what these do)
- $50 LLM credits on Maritime (not relevant)

## What we do know from the contest page

- **Deliverable:** One public HuggingFace Space per paper, containing:
	- Code, "One script that runs the experiment start to finish"
	- Environment 
	- Results, "The number the paper reported and the number you got"
	- Logs, "The full output of each run, including runs that failed"
	- Verdict (verified, falsified, or inconclusive, with reasons)
	- Agent trace, "The log of your AI agent session, saved to a Hub dataset"; PII scrubbed first; keep track of conversations but do this step last
- **Bonus prize categories/implied deliverables:** 
	- Best reproduction on Modal
	- Best RL environment
	- Best workflow app
	- Best explainer
	- Best falsification
	- Open artifact
	- Community choice
- **Research stack:** They list (HF infrastructure):
	- HuggingFace compute Jobs
	- HF Buckets, "Keep checkpoints, logs and other intermediate data while you work"
	- Model & dataset repos, "Publish the models you train and the datasets you build, each with a card that explains it."
	- Trackio, "Log the metrics of every run and compare runs in a dashboard."
	- Inference providers, implied HF API preferred (but see our available resources)
	- Spaces, "Show your results in an app or a page that anyone can open. Your submission goes in a public Space too."

Their requirements are... not exactly perfectly-scoped for the kind of papers we're actually interested in. Oh well!

Where necessary, do the work and document it exhaustively, we can crowbar things into the shape of a submission once they get around to telling us what that is.

## Harness 

Reason for a harness: single request-router to use for all inference requests. Builds out from and supersedes any request-related code from a paper. Develop as an independent mini-package with toggles, then fold into the paper repos for use. Some inference providers may be too mutually incompatible and have to be organized differently, figure this out at build time.

"Harness" being used somewhat loosely to refer to all reusable code: both the widget that does repeatable requests and anything else more than one repo needs.

Harness must:
- Take local, OpenRouter, Modal, HuggingFace, Kaggle(?), or NDIF(?)-hosted models (default OpenRouter or Modal)
	- If a provider is too different from other providers, document this and split off their request code; expected that Kaggle and NDIF might be their own genre of thing
- Pin providers for batches of requests; use batch API for providers that offer it 
- Flag/throw errors appropriately as opposed to getting hung
- Create jsonl logs for each group of calls 
- Log model, condition, item id, run, seed, temperature, reasoning setting, reasoning tokens (number and content), raw response (token number and content), cost, timestamp, provider, platform, latency if available, with blank options as necessary 
- Spending estimator and cap: estimate cost of a request batch before sending it and flag/stop at a ceiling
- Caching and resume: a request that's been paid for once shouldn't repeat and losing wifi in the middle of streaming responses shouldn't spoil the preceding requests 
- Monitoring, with the intent for an agent to be able to keep an eye on running requests while a human is away
- Parsing, once request formats are solid: small parsing helpers for pulling a rating out of a reply and flagging refusals and skipped items (Grounding Gap and Value Entanglement both involve some kind of rating and will need to have it extracted)
- Eventually, once organizers post what they want: a Space kit with a run-everything script stub, pinned versions, a paper-vs-yours results table, a verdict file, and the script that scrubs keys and personal paths from logs and traces

## Getting started

- Fill out table with data/code links for each paper 
- Initialize all six repos with gitignores and remotes; give both users access
- Add copies of each paper and attribution 
	- Pull data/code, gitignored as needed if licensing is an issue; include repeatable script to do this setup, especially if gitignored content
- Get plans all in one place in conversation 
- Per-repo AGENTS.md(/CLAUDE.md pointing to it)
	- Standard draft and then per-repo customizations
- Master `.env.example` available with standardized key names 
- Design and build requests harness
- Per-paper work starts here

## Calibrating responses

- Both of us can at least somewhat read, but don't write, Python; code and hands-on math should be handled by agents
- Both of us are relatively new to ML research but very enthusiastic to be here
- Both humanities and social sciences for formal background; AJ is a poet at large, Cyrus is a linguist and CS graduate student
	- Foundational math experience and comfort varies
- Cyrus has trouble parsing mathematical equations and remembering technical terms as opposed to actually understanding; please explain/gloss things on first mention even if he already knows them, so he can attach the keyword to the concept
- Cyrus plans to have one coding agent session open in the master folder encompassing harness/all repos and then individual per-paper sessions
- If you're an agent: organize and delegate to lower-cost models when you can; if you're talking directly to a user, your job is to be a high-level coordinator, not to write any code that can be specified and delegated without full conversational context 
	- Try to organize things such that verifying results with checks across model families is doable, and so is switching agents as usage limits are hit

### Writing code

- Use `uv` for Python
- Lint and test your stuff! Deterministic checks are your friend 
- If you're making an assumption, stop and talk to a human
- Do not assume an operating system
- Final code will need to be able to run in a HF Space, but can be recapitulated at the end
- As above: if you're a big model handling orchestration, part of your job is *explicitly* delegating

## Append setup observations here

*If you are thinking about appending to this document, stop and ask yourself whether it belongs in a less-umbrella or later-timeline document first. Then go ahead and append to the doc if the answer is "no, it belongs here". Include a timestamp and a source (if user, user; if agent, which agent and which user's agent).*

### Local tools

*Note tools that need to be available locally and which further setup assumes will be, here and in more targeted documentation, as you run across them; e.g., if using the `hf` cli*

### Trace scrubbing must catch secrets (2026-11-30 · Claude Code / Opus 5.5 orchestrator / Cyrus)
A Modal token was once printed in a subagent's terminal output, which puts it in a Claude Code session log. The token was rotated. When scrubbing agent traces before publishing, search for key prefixes (`ak-`, `as-`, `sk-or-`, `hf_`, `rpa_`) as well as personal names, emails and `/Users/...` paths. Keep `.env` free of commented-out commands that contain secrets.

### belief-agency is independent of the harness (2026-12-02 · Claude Code / Opus 5.5 orchestrator / Cyrus)
Cyrus is setting up belief-agency with HF's ML Intern, which can't reach the harness. It doesn't depend on the harness, and Cyrus maintains its AGENTS.md. `scripts/sync_agents_md.py` skips it. Its spend isn't in `harness spend`, so track it separately.
