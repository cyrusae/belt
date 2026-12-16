"""SQLite cache of finished requests, so nothing is ever paid for twice.

Also stores the model price list (refreshed once a day).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from harness.models import Batch, DecisionRequest, Request

PRICE_MAX_AGE_S = 24 * 60 * 60


def request_hash(batch: Batch, req: Request | DecisionRequest) -> str:
    """sha256 of the canonical JSON of everything that changes the answer."""
    payload = {
        "model": batch.model,
        "provider": batch.provider,
        "provider_pin": batch.provider_pin,
        "seed": req.seed,
        "run": req.run,
        "reasoning": batch.reasoning,
    }
    if isinstance(req, DecisionRequest):  # chat hashes stay exactly as before
        payload.update(kind="decision", state=req.state, questions=req.questions)
    else:
        payload.update(messages=req.messages, params=req.params)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS responses (hash TEXT PRIMARY KEY, record TEXT, created REAL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS prices (provider TEXT PRIMARY KEY, data TEXT, fetched REAL)"
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT record FROM responses WHERE hash = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, record: dict) -> None:
        """Written immediately after each successful response, not at the end of the batch."""
        self.db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
            (key, json.dumps(record), time.time()),
        )
        self.db.commit()

    def get_prices(
        self, provider: str, now: float | None = None, max_age_s: float = PRICE_MAX_AGE_S
    ) -> dict | None:
        row = self.db.execute(
            "SELECT data, fetched FROM prices WHERE provider = ?", (provider,)
        ).fetchone()
        if not row or (now or time.time()) - row[1] > max_age_s:
            return None
        return json.loads(row[0])

    def put_prices(self, provider: str, prices: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO prices VALUES (?, ?, ?)",
            (provider, json.dumps(prices), time.time()),
        )
        self.db.commit()

    def stats(self) -> dict:
        count, total = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(json_extract(record, '$.cost_usd')), 0) FROM responses"
        ).fetchone()
        return {
            "path": str(self.path),
            "entries": count,
            "total_original_cost_usd": total,
            "size_bytes": self.path.stat().st_size,
        }
