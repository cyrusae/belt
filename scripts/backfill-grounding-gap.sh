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
# The owner confirmed these groupings on 2026-12-21: Claude via OpenRouter and direct is one
# model (only Anthropic serves it); DeepSeek V4.1 Flash and GPT-OSS 120B on Hugging Face and
# OpenRouter are each one model (both pin DeepInfra).
run belt.importers.recover --project grounding-gap --prompts "$GG/prompts" \
    --models-reviewed "groupings confirmed by owner 2026-12-21"
run belt.importers.link_traces "$GG"
