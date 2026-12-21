#!/bin/sh
# Rebuild the grounding-gap backfill from scratch in the local dev database.
# Usage: scripts/backfill-grounding-gap.sh <path to the grounding-gap repo>
set -eu
GG=${1:?path to the grounding-gap repo}
run() { echo "== $*"; uv run python -m "$@"; }
run belt.importers.harness "$GG" --project grounding-gap --kinds grounding-gap
run belt.importers.upstream_grounding_gap "$GG"
run belt.importers.link_sources --project grounding-gap
run belt.importers.link_sources --project grounding-gap --external
run belt.importers.link_sources --project grounding-gap --units-for jev_coder
run belt.importers.link_sources --project grounding-gap --gold coding-human-ground-truth
run belt.importers.recover --project grounding-gap --prompts "$GG/prompts"
run belt.importers.link_traces "$GG"
