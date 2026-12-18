# belt

belt is the successor to [harness](https://github.com/cyrusae/harness): a service for running batches against chat-completion APIs (OpenRouter, Anthropic and others), with approvals, spend checkpoints and an archive of what was asked for and what was sent.

`reference/harness/` is a copy of cyrusae/harness at commit 2cbfd1e, kept so the original code is easy to read while belt is written. The harness repo itself stays as the archive and is not changed from here.

## Status

The service in `src/belt/` is a placeholder: two endpoints (`/` and `/healthz`) so the image build and the Skaffold loop work before the real API exists. The design lives in Notion under Homelab, "belt: design notes".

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

The importer tests need that Postgres and are skipped without it.

Tests and lint run locally:

```sh
uv run pytest
uv run ruff check .
```
