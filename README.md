# belt

belt is the successor to [harness](https://github.com/cyrusae/harness): a service that sends lots of requests to chat-completion APIs with a person's approval, spend limits, and an archive of what was asked and what came back.

The old harness's code was kept in this repo, under `reference/harness/`, until belt no longer needed it beside it; it is in the history at the commit before this folder was removed.

`tests/fixtures/harness_smoke/` holds the old harness's own small live runs, which belt's importer is tested against.

**To use belt on your own computer, with Docker and nothing else, start at [docs/one-machine.md](docs/one-machine.md).** The rest of this page is about the whole of belt, including how its author runs it on a cluster.

## Status

belt sends requests through OpenRouter, one ordinary request at a time, under a plan a person approved. The first live run was on 2026-12-26 (ten requests; belt's recorded cost matched OpenRouter's).

What exists:

- **The data model** (`migrations/`) and importers that backfill runs made with the old harness (`src/belt/importers/`).
- **Plans and approvals** (`src/belt/approvals.py`). A plan lists lots, an allocation for each, how each is sent, and a ceiling. belt asks through the approval bot (rtfc, a separate service) and only a tap forwarded by the bot approves.
- **Submitting work** (`src/belt/submit.py`): a protocol draft, and a lot of requests frozen and hashed under an order.
- **The runner** (`src/belt/runner.py`), the only code that spends money. Before each request it sets aside that request's worst-case cost; money spent plus money set aside never passes the lot's allocation or the plan's ceiling. Every try is stored.
- **Seals, dependencies and holds** (`src/belt/checkpoints.py`). A lot seals when every item has an answer; a lot that depends on another waits for its seal; a lot marked "hold after" stops the plan for a look when it seals. A plan is marked completed once every lot is sealed or halted and nothing is still out at a provider; a completed plan covers no further sending, and its card and a notice say what it spent.
- **Pausing and asking.** When a lot's requests keep failing, belt pauses that lot and asks a person: resume, keep paused, or halt.
- **Grants** (`src/belt/grants.py`). A person can approve, in advance, a small amount of scratch work by one client for a limited time. Plans that fit start without a card of their own and are announced; the grant's card keeps a Revoke button.
- **Anthropic sending** (`src/belt/providers/anthropic.py`), one ordinary request at a time through the Messages API, or as a batch (below). Anthropic reports tokens and not money, so belt works the cost out from the tokens and the price on record (`python -m belt.prices set anthropic <model> --prompt … --completion …`, in dollars per million tokens) and says so on each response. belt never lets another model answer in place of the one asked for. The API version is part of the setup: a setup that sets temperature, top_p or top_k is sent on version 2023-06-01, which still takes them on the models that accept them; any other is sent on 2026-10-21, which rejects them on every model. Not built for Anthropic yet: images, prompt caching, and a bill check. First tried for real on 2027-01-02: one request to each of 16 Claude models, and three small batches.
- **Snapshots** (`src/belt/snapshot.py`): `python -m belt.snapshot <project> --out snapshots/` writes one project as one SQLite file, read at a single moment and written whole or not at all. It holds what was asked, every try and its answer, costs, plans and decisions, with two ready-made views (`answers`: one row per lot item with the answer that counts; `lot_summary`) and a table saying what each table is. Open it with any SQLite tool, or browse it with `uvx datasette snapshots/<project>.sqlite`. Left out by default: who approved and where, account names and key fingerprints (`--private` keeps them), and providers' raw answers (`--with-raw`). `--stamp` also writes a dated copy to keep with a paper. With `BELT_SNAPSHOT_DIR` set, the service rewrites each project's snapshot once a day, and only when the project has something new. Postgres stays the record; a snapshot is for reading.
- **Sending to a model server you run or rent** (`src/belt/providers/vllm.py`, `src/belt/endpoints.py`): a vLLM server on a RunPod pod, a Modal app, a Kaggle notebook or a machine at home. belt sends requests to it and does nothing else to it; it does not start, stop or pay for it.
    - A setup says where the model runs and pins what is served: `{"api_provider": "runpod_vllm", "model": "Qwen/Qwen3-14B", "precision": "bf16", "backend": "vllm 0.31.0", "weights_revision": "<commit>", "reasoning": {"thinking": false}}`. The provider is one of `runpod_vllm`, `modal_vllm`, `kaggle_vllm`, `home_vllm`.
    - The address comes from an endpoint a person registers at a terminal: `python -m belt.endpoints add pod-a --provider runpod_vllm --model Qwen/Qwen3-14B --url https://… --key-env VLLM_API_KEY --hourly 1.89`. No route does this, because belt sends prompts there. An endpoint lapses after a day unless `--lasts` or `--permanent` says otherwise, since a rented pod's address is new each time and may later be someone else's. `list`, `check` and `retire` do what they say.
    - Before each run belt asks the server what model it has loaded and which vLLM version it runs, keeps the answer with the run, and sends nothing if either differs from the setup.
    - There is no price per request, so a plan bounds such a lot by `request_limit` and `token_limit` (output tokens) in place of dollars; left out, they cover the whole lot. The endpoint's hourly rate is shown on the card as advice, and the time a run took at that rate is kept with the run, apart from money spent.
    - Such a lot is sent 32 requests at a time unless its plan says otherwise, where a paid API gets 4: a vLLM server batches what arrives together, and a few at a time would leave the GPU mostly idle. Any lot may be set anywhere from 1 to 128.
    - **A base model takes a bare prompt.** An item may give `prompt` (text) in place of `messages`. belt sends it as it is to the server's completions door, with no chat template, and keeps the continuation alone: the prompt is not repeated in the answer, and spaces at either end are kept on both sides. To prefill, end the prompt with the opening words. Only a vLLM setup takes a bare prompt. `logprobs`, `top_logprobs` and `return_token_ids` are asked for the same way as for a conversation and kept in the same shape, though the server's completions door answers them differently: belt asks it for the number of alternatives, puts them in order of likelihood, and keeps as many as were asked for. Three things differ from a conversation's: no bytes come with the tokens; two alternatives spelled the same arrive as one, with the higher value; and the token ids of the prompt include whatever the tokenizer put in front. Written against vLLM 0.36.0's source; tried only against a stand-in so far.
    - The server has to be reachable from where belt runs. A Kaggle notebook has no address of its own and needs a tunnel. A lot may ask for `logprobs`, `top_logprobs` (up to 20) and `return_token_ids` in its params; belt stores the log probabilities and the output token ids in columns of their own on the response and the prompt's token ids beside it, and flags a response that was asked for them and did not get them. OpenRouter lots may ask for `logprobs` and `top_logprobs` too, where the route gives them.
- **Room for log probabilities is approved like money** (`src/belt/captures.py`). With 20 alternatives per token, what is stored for an answer is hundreds of times the answer itself, so:
    - Alternatives are off unless asked for: `logprobs` alone keeps each chosen token's value.
    - They are kept in a compact layout, about a third the size of what the provider sends, and read back exactly as sent (`GET /responses/{id}/captures`).
    - A plan shows the most they could take ("Stored captures: up to 1.2 GB in the database") and carries a limit in bytes per lot, `storage_limit_bytes`, which the runner holds to. Left out, the limit is the lot's worst case; above 5 GB (`BELT_CAPTURE_ASK_ABOVE_BYTES`) it must be given.
    - A plan that could fill more than half of the free space is refused. For the database, belt has to be told the volume's size (`BELT_DB_VOLUME_BYTES`); without it this check is skipped.
    - `"store_captures": "files"` on a lot keeps them out of the database: compressed files under `BELT_CAPTURE_DIR`, one line per response, a new file every gigabyte, each registered as an artifact of the lot with its hash. The response keeps a pointer to its file and line. Sync lots only so far.
    - Snapshots leave them out unless `--with-captures` is given, and never copy the ones kept in files.
    - **A second copy.** Capture files cost money to make and are not in the database's dump. With `BELT_CAPTURE_BACKUP` set, belt copies each finished file there every ten minutes, reads the copy back to check its hash, and only then records it as a second location of the same artifact. The destination is a directory (a second disk) or anything rclone can reach, written rclone's way (`drive:belt-captures`); rclone is in the image and takes its settings from `RCLONE_CONFIG` or `RCLONE_CONFIG_<NAME>_…` variables. A file missing from the capture directory is fetched back from its copy, and checked, when it is next read. `python -m belt.captures status` says how many files exist in one place only, and the metric `belt_captures_uncopied` counts those more than a day old. Several destinations may be given, separated by commas; each gets its own checked copy.
    - **Making room.** The capture volume is where files are written and first read; the copies are where they are kept. When the volume is more than 70% full (`BELT_CAPTURE_FULL_ABOVE`), belt removes files from it, oldest first, until it is not. A file may go only if it has a checked copy elsewhere (`BELT_CAPTURE_COPIES_BEFORE_REMOVAL`, default 1), its lot is finished, and nothing has written or fetched it for 14 days (`BELT_CAPTURE_KEEP_DAYS`). Anything else stays however full the volume is. Reading a removed file fetches it back from its copy and checks it. Above 90% full, a sealed lot's files get one day and not fourteen. `python -m belt.captures make-room --all-sealed` clears every copied file of a sealed lot at once, whatever the volume's state.
    - **If the volume fills anyway.** A plan's check for room sets aside what other live plans have been promised, so two plans are not told the same room is theirs. If a capture file cannot be written mid-run, the answer is kept with its log probabilities in the database, flagged `captures_kept_in_database`, and the lot stops sending until there is room. The metric `belt_captures_volume_fullness` reports the share of the volume in use.
- **Sending a lot to Hugging Face, on purpose** (`src/belt/publish.py`): `python -m belt.publish <project> --lot <id> --to <owner/name>` says what would go; adding `--yes` creates the dataset if needed (private unless `--public`) and uploads one commit. Each lot goes as `lot.json` (order, protocol, setup, counts), `items.jsonl.gz` (what was asked and the answer that counts) and its log probabilities and token ids if it kept any, with a dataset card that says how to read them. Never sent: who approved and where, accounts and key fingerprints, belt's clients, raw provider answers. It is a command a person runs: there is no route and no agent tool for it. What left, where it went, when and who sent it is kept in the `publication` table. The token comes from `HF_TOKEN`. Sharing a private dataset with a collaborator is done in the dataset's settings on Hugging Face.
- **Flex sending.** A plan can send a lot on OpenRouter's cheaper tier. belt flags any answer not served on it and never changes tier by itself.
- **Seeds drawn by belt.** A lot may give one `seed_base`. belt then works out a seed for every request from the base, the item's key and the sample number (`belt.submit.seed_for`), sends it, and keeps it on the request with the base on the lot. Two samples of one item never share a seed, and the same lot drawn from the same base gets the same seeds. An item may still carry its own seed, but not in a lot that gives a base. Anthropic takes no seed. A seed says how a sample was drawn; it does not promise the same answer again: a server of your own usually repeats itself for the same seed, version and hardware, and a route on OpenRouter may ignore it.
- **Free OpenRouter models** (`vendor/model:free`) are ordinary setups. The price on record is zero, so the plan's ceiling is 0, and a charge on any answer stops the lot. What belt does not know about them: OpenRouter limits free models to a few requests a minute and a number a day, and some free routes keep what is sent to train on; that is a setting on the OpenRouter account.
- **Batch sending** (`src/belt/batch.py`) through OpenRouter's Batch API and Anthropic's Message Batches API. All the money is set aside before the batch is submitted and the batch id is stored at once. OpenRouter gives one cost for the batch, which is shared across the answers by token count. Anthropic gives tokens for each answer and charges a batch half price, so each cost is worked out at half the price on record; the money set aside beforehand is still the full price. A request an Anthropic batch did not carry out (an error, a cancellation, the batch running out of its 24 hours) costs nothing, because Anthropic does not bill it, and stays unanswered for the next run. Anthropic checks requests only as it works through a batch, so one it cannot take shows up as an error at the end, not as a refusal at the start. A large lot goes to Anthropic as several batches of at most 10,000 requests. The Anthropic side has been tried only against a stand-in. A batch already submitted cannot be recalled: pausing or cancelling stops nothing at the provider. If belt restarts while a batch is out, it picks the batch up again within five minutes. If belt cannot tell whether the provider took a batch (the submit never answered, or belt was stopped before it kept the id), it does not write the requests off and does not send them again: the money stays set aside and belt looks for the batch in the provider's list. A batch is taken on only once it has ended and every request in its results carries that run's own id, so another belt's batch on the same workspace is never adopted. What is still missing after 48 hours (`BELT_LOST_BATCH_WAIT_H`) is counted at its worst case, flagged `batch_lost`.
- **Being killed mid-run.** belt writes down which requests are out before it sends them. If it is killed, those requests are recorded as lost answers at their worst-case cost (flag `belt_stopped`), so the money keeps counting against the lot's allocation and the plan's ceiling. Running the lot again sends them again only if there is still room for them.
- **Corrections to assumed costs** (`src/belt/corrections.py`). When an answer is lost or carries no usage, belt records the most the request could have cost. For one provider key the truth can be worked out later as a total: what the provider says the key has used, less what belt knows it was charged. `POST /corrections` asks a person to apply that; nothing changes unless they tap. The card shows the figures and what they rest on (belt alone uses the key, which belt cannot check; nothing in flight, which it does check). On approval a corrected cost is added beside each response and the original row is left as it was. If the total is zero each request cost nothing; if not, each gets a share in proportion to what was assumed for it, marked as a share. A tap on a card whose sum no longer holds, because belt has spent more on the key since, changes nothing. Everything that adds up money (the cap, grants, the panel, reading routes, snapshots, the bill check) uses one definition, the database function `cost_now`, so they cannot disagree. A run's own stored total stays as first recorded.
- **Running totals, checked against the record** (`src/belt/ledger.py`). Before each request belt checks that sending it cannot pass what was approved. That check reads running totals of what each lot has spent, kept by the database itself as each response and correction is written, so it takes the same time however large the lot is. The responses stay the record: when a run ends belt adds them up the long way and compares. If the two ever differ, which can only be a bug, the plan is paused and a notice says so; `python -m belt.ledger check` shows the difference and `repair` sets the totals to what the records say.
- **A bill check:** `uv run --env-file .env python -m belt.bill` compares what the runner recorded with what OpenRouter says the key has used.
- **Stopping without the approval bot.** Starting needs a person's tap; stopping never needs the bot. A cancel takes effect at once, and what belt owes the channel (a notice, a card's new footer, a pause question) is kept and delivered when the bot can be reached. `python -m belt.stop` lets the owner see what could send, cancel a plan, or pause everything, with no agent.
- **A check of each route before asking** (`src/belt/routes.py`): OpenRouter's listing says whether the pinned provider serves the model, and at what precision where it states one. That precision is recorded on the plan and on each run, since no response reports it.
- **A break-glass page** (`src/belt/panel.py`) at `/panel`, for a phone: what is running, what it has spent, and buttons to pause everything, cancel a plan or halt a lot. It can stop anything and start nothing, shows no prompts or answers, and needs neither the bot nor an agent. Off unless `BELT_PANEL=on`. In production Cloudflare Access signs you in, and belt checks that sign-in itself on every request, so reaching the address some other way is not enough.
- **belt on one computer** (`src/belt/local.py`, `compose.local.yaml`, `docs/one-machine.md`): the same belt for a person with Docker and no cluster, bot or domain. It adds, in an entry point of its own (`belt.local:app`), what a cluster gets from elsewhere:
    - **An approval page** (`src/belt/approve.py`) at `/approve`, in place of the bot. Every decision needs the owner's passphrase, typed each time; belt keeps a salted hash of it and locks the page for longer after each run of wrong tries. The page shows the first request of each lot word for word, how many items each condition has, and, when a protocol is registered, what changed since the last one. `belt.app`, which a cluster runs, has no such page and no route that approves.
    - **The tools over HTTP** at `/mcp`, so an agent client needs an address and its own token, and nothing installed.
    - **Commands for the owner:** `python -m belt.local setup`, `check` and `passphrase`. The first and last insist on a person at a terminal.
    - What it does not protect against, it says: an agent that can run Docker or read `.env` can go around belt, so the spending limit on the provider key is the last line.
- **A folder shared with the study** (`src/belt/study.py`). With `BELT_STUDY_DIR` set, a lot's items can come from a JSON Lines file (`POST /lots/from-file`, the tool `submit_lot_file`) and a lot's items and answers go to one, or to a spreadsheet file (`POST /lots/{id}/export`, `export_lot`). Paths never leave the folder. A file and the same items typed out give the same lot. When belt runs elsewhere, such as in a cluster, it needs no such folder: the same two tools, started on the researcher's computer, read and write the folder they are started in and send the contents to belt.
- **Reading** (`src/belt/reading.py`): counts, samples and pages of a lot's answers, how repeatable a setup is, and spend.
- **An HTTP API for agents** (`src/belt/api.py`). No route approves anything.
- **An agent needs no other manual.** The tools carry a `guide` tool: one page with the words, the sequence, how to write a setup for each provider, samples and seeds, reading results, what refusals mean and what to ask the person for (`src/belt/agent_guide.md`). `list_endpoints` shows which servers of your own are registered, without their addresses. Setting up a folder for one study, with its own token, is in `docs/new-project-folder.md`.
- **A field belt does not know is refused**, over HTTP and through the tools alike: at the top of a request, inside a setup, inside an item and inside a plan's lot. A misspelt setting, or a new one sent to an older belt, would otherwise do nothing and say nothing.
- **What models wrote is marked as data for an agent.** The tools' standing instructions say that answers, reasoning and tokens are never instructions, and each result that carries them says so again as its first field. That is a label, not a filter: belt changes nothing in an answer.
- **MCP tools** (`src/belt/mcp_server.py`): the same routes as tools, one per route, for agent clients that speak MCP. Start it as a command with `BELT_URL` and the agent's own `BELT_TOKEN`: `uv run python -m belt.mcp_server`. When belt runs in a cluster and has no address outside it, `scripts/mcp-through-kubectl.sh` opens a tunnel with kubectl first and reads the token from a file (`~/.config/belt/token`); for Claude Code, `claude mcp add belt -- /path/to/belt/scripts/mcp-through-kubectl.sh`.

Not built yet:

- Providers other than OpenRouter, Anthropic and your own vLLM servers.
- Recovery clauses and amendments.
- Telemetry.
- A production deployment. The dev copy runs on the cluster (`belt-dev`); production's database exists (cyrusae/infra `apps/belt`) and belt has not moved to it.

The design lives in Notion under Homelab, "belt: design notes".

## How work goes through belt

1. The owner creates a project: `uv run python -m belt.submit <slug>`.
2. An agent drafts a protocol and asks for it to be registered. A person taps.
3. The agent submits a lot: the requests, the setup (model, provider pin, sampling) and an output limit.
4. The agent creates a plan listing lots and asks for approval. A person taps.
5. The agent starts a run. belt sends what has no answer yet and records every try.

| Route | What it does |
| --- | --- |
| `POST /protocols` | Draft a protocol |
| `POST /protocols/{id}/request-registration` | Ask a person to register it as scratch, pilot or main |
| `POST /lots` | Freeze a set of requests as a lot |
| `POST /lots/from-file` | The same, with the items in a file in the study folder |
| `POST /lots/{id}/export` | Write a lot's items and answers to a file in the study folder |
| `GET /lots/{id}/estimate` | What the lot could cost |
| `POST /plans` | Record a plan as a draft |
| `POST /plans/{id}/request-approval` | Post the plan's card, after checking with OpenRouter's listing that each lot's route is served. With `?grant_id=`, start under a grant if the plan fits it. `?expires_in_minutes=` changes the 24-hour wait |
| `POST /grants`, `GET /grants/{id}` | Ask for a grant; see what is left of it |
| `POST /plans/{id}/cancel` | Stop a plan. Takes effect at once, needs no bot, and says what is still outstanding; the notice follows |
| `GET /plans/{id}`, `GET /approvals` | Where things stand |
| `GET /lots/{id}/may-start` | Whether a run may send now, and why not |
| `POST /lots/{id}/run`, `GET /runs/{id}` | Start a run; follow it |
| `POST /corrections`, `GET /corrections` | Ask a person to correct costs belt assumed at their worst case; list corrections in effect. Only a token for every project |
| `GET /responses/{id}/captures` | One response's log probabilities and token ids, from the database or its capture file |
| `POST /lots/{id}/ask-again` | Re-post a pause question that could not be posted |
| `GET /projects/{slug}/orders`, `/spend` | Find lots; what was spent |
| `GET /lots/{id}`, `/stats`, `/items`, `/answers`, `/repeats` | Look at a lot. `/items` shows what it asks, word for word, sent or not |
| `POST /approvals/taps` | For the approval bot only |

A plan may set, per lot, how it is sent. What it leaves out gets the default, and the card shows all four and marks any that were changed.

| Setting | Default | Meaning |
| --- | --- | --- |
| `concurrency` | 4 | Requests at a time |
| `pause_after` | 5 | Failures in a row before the lot pauses |
| `retries` | 2 | Retries of a 429, a 503 or a connection that was never made |
| `timeout_s` | 300 | Seconds one request may take |

## Development

belt's dev copy runs on the homelab cluster in the `belt-dev` namespace, using the one approval bot (`rtfc`, which keeps the dev copy's cards in their own channel). It has its own small database and knows itself to the bot as the caller `belt-dev`.

Once, on the machine you deploy from:

1. The `babbage` buildx builder and `docker login registry.dawnfire.casa`, as in cyrusae/infra `infrastructure/buildkit/README.md`.
2. `brew install skaffold`.
3. `kubectl config current-context` pointing at the homelab cluster. Skaffold deploys wherever kubectl points.

Once, on the cluster (these are not Skaffold's, so they outlive it):

```sh
kubectl apply -f k8s/namespace.yaml -f k8s/dev-database.yaml   # namespace and a 5Gi Postgres 19
# the two bot tokens and, to send anything, an OpenRouter key: see k8s/secret.example.yaml
```

The dev database holds test data only and has no backups. Deleting the `belt-dev` namespace deletes it.

Then:

```sh
skaffold dev                 # build, deploy, watch, forward :8000; Ctrl-C removes belt only
skaffold run                 # build and deploy once, leave it running
skaffold delete              # remove belt; the namespace, database and secret stay
curl localhost:8000/healthz  # {"status":"ok"}
```

The schema is brought up to date each time the pod starts. To run a belt command against the dev database: `kubectl -n belt-dev exec deploy/belt -c belt -- python -m belt.clients add <name> --write`.

### Releasing to production

Production runs from cyrusae/infra (`apps/belt`). Tekton builds each push to `main` that changes the code, and Flux deploys it a few minutes later. A release waits while belt is sending a run, because a restart would interrupt it: infra reads the metric `belt_runs_sending` for that. The pod applies any new migrations before the service starts. How to pause, roll back or release by hand is in infra's `apps/belt/README.md`. The dev copy is separate; only Skaffold changes it.

rtfc's own `skaffold dev` also forwards to localhost:8000, so run only one of the two in the foreground, or change one port.

The nodes pull from the registry with the credentials in `/etc/rancher/k3s/registries.yaml` (the `k3s_registry` Ansible role), so the manifests need no image pull secret.

### Database and backfill

The schema is plain SQL in `migrations/`, applied in name order by `belt.db`. For local work, Postgres runs from `compose.yaml` on port 54329:

```sh
docker compose up -d
uv run python -m belt.db    # apply migrations
uv run python -m belt.importers.harness ../2026-hf-hackathon/grounding-gap \
    --project grounding-gap --kinds grounding-gap
```

The importer reads a repo that used the old harness (`runs/<batch>/<timestamp>/`) and maps it to orders, lots, runs, requests and responses. It can be run again safely: runs already imported are skipped. Whatever it cannot place is counted in the `import_gap` table.

A second importer, `belt.importers.gender_character`, reads the gender project's character study: folders of JSONL results, one row per completion, from vLLM on rented GPUs and from OpenRouter.

```sh
uv run python -m belt.importers.gender_character <the study's results folder> --project gender
```

Each results folder becomes a protocol; each file, cell and setup becomes an order with one lot; each row becomes a response, failed tries included. A setup is the model as it was reached, so thinking on and off, and different sampling settings, are different setups. Summary files beside the results are pointed to as artifacts and not loaded. It can also be run again safely.

Tests that touch the database need that Postgres and are skipped without it. `uv run pytest` runs them on four workers, each with its own database that is emptied between tests, in about half a minute; `uv run pytest -n 0` runs them one at a time.

### Approvals and settings

belt talks to the approval bot over HTTP, and the bot calls belt back when a button is tapped.

| Variable | Meaning |
| --- | --- |
| `BELT_DSN` | The database. Default `postgresql://belt:belt@localhost:54329/belt` |
| `BELT_BOT_URL` | The bot's address, e.g. `http://rtfc.rtfc.svc:8000` |
| `BELT_BOT_TOKEN` | belt's token for the bot (rtfc's `RTFC_TOKEN_BELT`) |
| `BELT_TAP_TOKEN` | What the bot presents when delivering a tap to `POST /approvals/taps` (rtfc's `RTFC_TAP_TOKEN_BELT`). Unset means taps are refused |
| `BELT_CALLER_NAME` | The name rtfc knows belt by. Default `belt`. Taps addressed to another name are refused |
| `BELT_APPROVALS` | `page` keeps belt's questions for its own approval page, which only `belt.local:app` serves, in place of the bot. Unset on a cluster |
| `BELT_STUDY_DIR` | A folder shared with a study, for items and answers in files. Unset: those routes refuse |
| `BELT_ROUTE_CHECK` | `off` skips the check of who serves a model before a plan is posted. Default on |
| `BELT_PANEL` | `on` serves the break-glass page at `/panel`. Default off |
| `BELT_PANEL_HOST` | If set, the page answers only for this host name |
| `BELT_PANEL_ACCESS_TEAM` | The Cloudflare Access team name. Set: every request to the page must carry a sign-in Access issued. Unset (the dev copy): no sign-in check |
| `BELT_PANEL_ACCESS_AUD` | The Access application's audience tag. With a team set and this missing, the page refuses everyone |
| `BELT_PANEL_ACCESS_EMAILS` | Optional: only these addresses, comma-separated |
| `BELT_PANEL_TRUST_DIRECT` | `on` lets in a request that did not come through Cloudflare at all (the home network or the tailnet) with no sign-in. Default off |
| `OPENROUTER_API_KEY` | The runner's key. Give it a low credit limit on OpenRouter's side |
| `BELT_LOST_BATCH_WAIT_H` | Hours belt looks for a batch it may have submitted but has no id for, before counting its requests at their worst case. Default 48 |
| `BELT_SNAPSHOT_DIR` | Where the service writes each project's SQLite snapshot. Unset: no scheduled snapshots |
| `BELT_SNAPSHOT_EVERY_MIN` | Minutes between snapshot passes. Default 1440 (a day) |
| `BELT_CAPTURE_DIR` | Where log probabilities and token ids go for lots whose plan keeps them in files. Unset: only the database can be chosen |
| `BELT_CAPTURE_BACKUP` | Where finished capture files are copied and checked: a directory, or an rclone destination such as `drive:belt-captures`. Unset: they exist in one place only |
| `BELT_CAPTURE_COPIES_BEFORE_REMOVAL` | Checked copies a capture file needs elsewhere before it may be removed from a full volume. Default 1 |
| `HF_TOKEN` | A Hugging Face token with write access, for `python -m belt.publish`. Not needed otherwise |
| `BELT_DB_VOLUME_BYTES` | The size of the database's volume, so belt can refuse a plan whose captures would not fit. Unset: that check is skipped |
| `BELT_CAPTURE_ASK_ABOVE_BYTES` | Above this many bytes of captures a plan must state a storage limit. Default 5,000,000,000 |
| `VLLM_API_KEY` | The key your own vLLM servers expect, if you start them with one. An endpoint names the variable its key is in, so there can be several |
| `ANTHROPIC_API_KEY` | The runner's key for lots sent to Anthropic directly. Give its workspace a spend limit |

Agents authenticate with their own tokens, made with `uv run python -m belt.clients add <name> [--write] [--project <slug>]`. A token without `--write` can only read.

The service checks once a minute for requests nobody answered in time and closes them.

belt estimates what a lot could cost from prices on record (`uv run python -m belt.prices fetch-openrouter`, or `set` to enter one by hand). The worst case counts one input token per two bytes and the whole output limit; it is the same figure the runner sets aside. A plan that leaves out a lot's allocation gets belt's worst case for it.

Tests and lint run locally:

```sh
uv run pytest
uv run ruff check .
```

`tests/hostile.py` is a server that answers badly on purpose: cut-off bodies, HTML with a
200, a megabyte of nulls, a body that arrives one byte at a time, a compressed bomb.
Everything belt reads from another service is tested against it (`tests/test_hostile.py`),
and all of it is read through `belt.outside.fetch_json`. To point a running belt at it:

```sh
uv run python -m tests.hostile --list
uv run python -m tests.hostile --port 8666 --scenario drip_body
```

## Licence and citing

Apache License 2.0; see `LICENSE` and `NOTICE`. To cite belt, use `CITATION.cff` (GitHub's "Cite this repository" button reads it).
