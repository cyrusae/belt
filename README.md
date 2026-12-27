# belt

belt is the successor to [harness](https://github.com/cyrusae/harness): a service for running batches against chat-completion APIs (OpenRouter, Anthropic and others), with approvals, spend checkpoints and an archive of what was asked for and what was sent.

`reference/harness/` is a copy of cyrusae/harness at commit 2cbfd1e, kept so the original code is easy to read while belt is written. The harness repo itself stays as the archive and is not changed from here.

## Status

belt can send a lot of requests through OpenRouter, one ordinary request at a time, under an approved plan. What exists:

- **The data model** (`migrations/`) and importers that backfill runs made with the old harness (`src/belt/importers/`).
- **Plans and approvals** (`src/belt/approvals.py`): a plan lists lots, an allocation for each and a ceiling; belt asks through the approval bot ([rtfc](../rtfc)) and only a tap forwarded by the bot approves.
- **Submitting work** (`src/belt/submit.py`): a protocol draft, and a lot of requests frozen and hashed under an order.
- **The runner** (`src/belt/runner.py`): the only code that spends money. Before each request it sets aside that request's worst-case cost, and money spent plus money set aside never passes the lot's allocation or the plan's ceiling. Every try is stored. After five failures in a row it pauses the plan, which only a Resume tap undoes.
- **An HTTP API for agents** (`src/belt/api.py`): draft a protocol, submit a lot, create a plan, ask, run, cancel, look. No route approves.

Not built yet: flex and batch sending, providers other than OpenRouter, recovery clauses, sealing, amendments and grants.

The design lives in Notion under Homelab, "belt: design notes".

## Development

`skaffold dev` builds the image on the BuildKit pod on Babbage, pushes it to `registry.dawnfire.casa`, deploys it to the `belt-dev` namespace and forwards http://localhost:8000. It rebuilds and redeploys when anything the image is built from changes. Ctrl-C deletes what it deployed, namespace included (`--cleanup=false` keeps it).

One-time setup on the machine you run it from:

1. The `babbage` buildx builder and `docker login registry.dawnfire.casa`, as in cyrusae/infra `infrastructure/buildkit/README.md`.
2. `brew install skaffold`.
3. `kubectl config current-context` pointing at the homelab cluster. Skaffold deploys wherever kubectl points.

Then:

```sh
skaffold dev                 # build, deploy, watch, forward :8000
curl localhost:8000/healthz  # {"status":"ok"}
skaffold run                 # build and deploy once, leave it running
skaffold delete              # remove it
```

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

Tests that touch the database need that Postgres and are skipped without it.

### Approvals

belt talks to the approval bot over HTTP, and the bot calls belt back when a button is tapped.

| Variable | Meaning |
| --- | --- |
| `BELT_BOT_URL` | The bot's address, e.g. `http://rtfc.rtfc.svc:8000` |
| `BELT_BOT_TOKEN` | belt's token for the bot (rtfc's `RTFC_TOKEN_BELT`) |
| `BELT_TAP_TOKEN` | What the bot presents when delivering a tap to `POST /approvals/taps` (rtfc's `RTFC_TAP_TOKEN_BELT`). Unset means taps are refused |

Agents authenticate with their own tokens, made with `uv run python -m belt.clients add <name> [--write] [--project <slug>]`. A token without `--write` can only read.

The service checks once a minute for requests nobody answered in time and closes them.

belt estimates what a lot could cost from prices on record (`uv run python -m belt.prices fetch-openrouter`, or `set` to enter one by hand). A plan that leaves out a lot's allocation gets belt's worst case for it.

Not built yet: anything that sends requests to a model, grants, and recovery clauses. This has not been run against a live bot.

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
