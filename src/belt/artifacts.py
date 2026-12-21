"""Artifacts: files belt points at and never stores.

A GPU job writes a manifest next to its outputs; belt reads the manifest afterwards. The
job needs no belt credentials and no route to belt.

Manifest (JSON):

    {"location": {"uri": "hf://datasets/me/acts/run1", "checkable": true},
     "produced_by": {"code_commit": "abc123", "host": "runpod"},
     "files": [{"path": "layer_all.safetensors", "sha256": "...", "bytes": 123,
                "format": "safetensors", "describes": "last-token hidden state, every layer",
                "capture": "prompt_only",
                "rows": [{"row": 0, "request_hash": "..."},
                         {"row": 1, "response_id": 42, "tokens": [0, 57]}]}]}

A row names what it is about by `request_hash`, `response_id`, `lot_id` or `unit_id`.

    uv run python -m belt.artifacts <manifest.json> --project <slug>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import psycopg

from belt import db

CAPTURES = ("prompt_only", "same_pass", "replay")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BadManifest(ValueError):
    pass


def ingest(conn: psycopg.Connection, project: str, manifest: dict) -> Counter:
    """Record a manifest's artifacts, locations and links. Safe to run again."""
    stats: Counter = Counter()
    row = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
    if row is None:
        raise BadManifest(f"There is no project called {project!r}.")
    project_id = row[0]
    location = manifest.get("location") or {}
    for entry in manifest.get("files", []):
        digest = entry.get("sha256", "")
        if not SHA256.match(digest):
            raise BadManifest(f"{entry.get('path')}: sha256 must be 64 lowercase hex characters.")
        capture = entry.get("capture")
        if capture is not None and capture not in CAPTURES:
            raise BadManifest(f"{entry.get('path')}: capture must be one of {CAPTURES}.")
        rows = entry.get("rows", [])
        if capture == "prompt_only" and any("response_id" in r for r in rows):
            raise BadManifest(
                f"{entry.get('path')}: a prompt_only capture is about requests, not responses."
            )

        # Resolve request hashes in one query.
        hashes = [r["request_hash"] for r in rows if "request_hash" in r]
        known = {}
        if hashes:
            known = {h: (rid, sid) for h, rid, sid in conn.execute(
                "SELECT request_hash, id, setup_id FROM request WHERE project_id = %s "
                "AND request_hash = ANY(%s)", (project_id, hashes))}  # fmt: skip
        setups = {sid for _, sid in known.values()}
        artifact_id = conn.execute(
            "INSERT INTO artifact (project_id, sha256, bytes, format, describes, setup_id, "
            "produced_by) VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (project_id, sha256) DO UPDATE SET sha256 = EXCLUDED.sha256 "
            "RETURNING id, (xmax = 0)",
            (project_id, digest, entry.get("bytes"), entry.get("format"), entry.get("describes"),
             setups.pop() if len(setups) == 1 else None,
             json.dumps(manifest.get("produced_by") or {})),
        ).fetchone()  # fmt: skip
        stats["artifacts_new" if artifact_id[1] else "artifacts_already_known"] += 1
        artifact_id = artifact_id[0]
        if len(setups) > 1:
            stats["artifacts_spanning_several_setups"] += 1
        if location.get("uri"):
            uri = location["uri"].rstrip("/") + "/" + entry["path"]
            conn.execute(
                "INSERT INTO artifact_location (artifact_id, uri, checkable) VALUES (%s, %s, %s) "
                "ON CONFLICT (artifact_id, uri) DO NOTHING",
                (artifact_id, uri, bool(location.get("checkable", False))),
            )
        if conn.execute(
            "SELECT 1 FROM artifact_link WHERE artifact_id = %s LIMIT 1", (artifact_id,)
        ).fetchone():
            stats["rows_skipped_artifact_already_linked"] += len(rows)
            continue
        links = []
        for r in rows:
            selector = {k: r[k] for k in ("row", "key", "tokens") if k in r}
            target = {"request_id": None, "response_id": None, "lot_id": None, "unit_id": None}
            if "request_hash" in r:
                if r["request_hash"] not in known:
                    stats["rows_naming_an_unknown_request"] += 1
                    continue
                target["request_id"] = known[r["request_hash"]][0]
            else:
                named = [k for k in ("response_id", "lot_id", "unit_id") if k in r]
                if len(named) != 1:
                    raise BadManifest(f"{entry.get('path')}: each row names exactly one target.")
                target[named[0]] = r[named[0]]
            links.append((artifact_id, *target.values(), json.dumps(selector), capture))
        with conn.cursor().copy(
            "COPY artifact_link (artifact_id, request_id, response_id, lot_id, unit_id, "
            "selector, capture) FROM STDIN"
        ) as copy:
            for link in links:
                copy.write_row(link)
        stats["rows_linked"] += len(links)
    conn.commit()
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Record a GPU job's artifact manifest.")
    p.add_argument("manifest", type=Path)
    p.add_argument("--project", required=True)
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        stats = ingest(conn, args.project, json.loads(args.manifest.read_text(encoding="utf-8")))
    for key, n in sorted(stats.items()):
        print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
