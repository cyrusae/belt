"""RunRecord: the run folder, calls.jsonl, progress.json and manifest.json.

The batch runner uses this, and so can a GPU script on Modal, so every kind of
run is logged the same way. It contains no model code.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from harness.spend import current_account, now_iso

STALL_AFTER_S = 120


def outcome_status(state: str, counts: dict) -> str:
    """Overall outcome: "completed", "completed_with_errors" or "failed".

    "running" means a submitted batch that is still in progress. "failed" means the run stopped early (circuit breaker, checkpoint, ...) or every
    request errored (nothing succeeded and nothing was served from the cache).
    """
    if state == "submitted":  # batch mode, still processing upstream: not final
        return "running"
    if state != "finished":
        return "failed"
    errors = counts.get("errors", 0)
    if errors == 0:
        return "completed"
    if errors >= counts.get("done", 0):
        return "failed"
    return "completed_with_errors"


def exit_code_for(status: str, state: str, counts: dict) -> int:
    """0 = all fine, 1 = finished with some errors, 2 = all errored or stopped early."""
    if status == "completed":
        return 0
    return 1 if status == "completed_with_errors" else 2


def row_identity(row: dict) -> tuple:
    return (row.get("request_hash"), row.get("item_id"), row.get("condition"),
            row.get("run"), row.get("seed"))  # fmt: skip


def latest_rows(calls_path: Path) -> dict[tuple, dict]:
    """The newest row per request in calls.jsonl (later lines supersede earlier ones)."""
    rows: dict[tuple, dict] = {}
    if calls_path.is_file():
        for line in calls_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row_identity(row)] = row
    return rows


class RunRecord:
    def __init__(
        self, root: Path, name: str, out_dir: str = "runs", total: int = 0, config=None,
        resume_dir: Path | None = None, trackio_project: str | None = None,
    ):  # fmt: skip
        if resume_dir is not None:
            self.dir = Path(resume_dir)
        else:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
            self.dir = root / out_dir / name / stamp
            self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.config = config or {}
        self.started = now_iso()
        self.counts = {
            "total": total, "done": 0, "errors": 0, "cached": 0,
            "spend_usd": 0.0, "est_remaining_usd": 0.0, "last_error": None,
        }  # fmt: skip
        self.state = "running"
        self.status: str | None = None  # completed | completed_with_errors | failed, once finished
        # Extra facts kept in manifest.json and progress.json (e.g. OpenRouter batch ids).
        self.manifest_extra: dict = {}
        self.progress_extra: dict = {}
        self.resumed = resume_dir is not None
        if resume_dir is not None:
            self._reload()
        from harness.track import LiveTracker, project_name

        self._trackio = LiveTracker(
            project_name(root, trackio_project), f"{self.dir.parent.name}/{self.dir.name}",
            {"model": self.config.get("batch", {}).get("model"),
             "provider": self.config.get("batch", {}).get("provider"),
             "provider_pin": self.config.get("batch", {}).get("provider_pin"),
             "mode": self.config.get("batch", {}).get("mode"),
             "reasoning": self.config.get("batch", {}).get("reasoning"),
             "started": self.started, "run_dir": str(self.dir.relative_to(root))
             if self.dir.is_relative_to(root) else str(self.dir), "imported": False,
             "n_requests": total},
        )

    def _reload(self) -> None:
        """Pick up where an earlier pass over this run folder stopped."""
        manifest_path = self.dir / "manifest.json"
        if manifest_path.is_file():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.started = old.get("started", self.started)
            self.manifest_extra = old.get("extra", {})
        # calls.jsonl is append-only: a later row for the same request supersedes an earlier one
        # (e.g. an error row replaced by a recovered result), so count only the latest.
        for row in latest_rows(self.calls_path).values():
            self.count(row["status"], row.get("cost_usd") or 0.0, row.get("error"))

    @property
    def calls_path(self) -> Path:
        return self.dir / "calls.jsonl"

    def log_call(self, row: dict) -> None:
        """Append one line and flush straight away so a crash loses nothing."""
        with self.calls_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        self._trackio.call(row)

    @property
    def responses_path(self) -> Path:
        return self.dir / "responses.jsonl"

    def log_response(self, request_hash: str, attempt: int, status_code: int, body) -> None:
        """Append the raw API response (one line per attempt) and flush at once."""
        line = {"request_hash": request_hash, "attempt": attempt,
                "status_code": status_code, "body": body}  # fmt: skip
        with self.responses_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()

    def count(self, status: str, cost_usd: float = 0.0, error: str | None = None) -> None:
        self.counts["done"] += 1
        self.counts["spend_usd"] += cost_usd
        if status == "cached":
            self.counts["cached"] += 1
        if status == "error":
            self.counts["errors"] += 1
            self.counts["last_error"] = error

    def uncount(self, status: str, cost_usd: float = 0.0) -> None:
        """Undo `count` for a row that a newer row is about to supersede."""
        self.counts["done"] -= 1
        self.counts["spend_usd"] -= cost_usd
        if status == "cached":
            self.counts["cached"] -= 1
        if status == "error":
            self.counts["errors"] -= 1
            if not self.counts["errors"]:
                self.counts["last_error"] = None

    def write_progress(self) -> None:
        data = {
            **self.counts, **self.progress_extra, "state": self.state, "status": self.status,
            "heartbeat": now_iso(), "run_dir": str(self.dir),
        }  # fmt: skip
        (self.dir / "progress.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._trackio.progress(self.counts)

    def write_manifest(self, state: str | None = None, **extra) -> None:
        """Write manifest.json now (also called early, e.g. right after a batch is submitted)."""
        manifest = {
            "batch": self.name,
            "account": current_account(),
            "config": self.config,
            "started": self.started,
            "ended": now_iso(),
            "state": state or self.state,
            "status": outcome_status(state or self.state, self.counts)
            if (state or self.state) != "running" else None,
            "counts": self.counts,
            "total_cost_usd": self.counts["spend_usd"],
            "extra": self.manifest_extra,
            **extra,
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def finish(self, state: str, **extra) -> None:
        self.state = state
        self.status = outcome_status(state, self.counts)
        self.write_progress()
        self.write_manifest(state, **extra)
        self._trackio.finish(self.calls_path, self.counts)


def find_progress_files(path: Path) -> list[Path]:
    return sorted(path.glob("**/progress.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def read_status(progress_file: Path, now: float | None = None) -> dict:
    """Progress data plus a `stalled` flag (running but heartbeat older than 2 minutes)."""
    data = json.loads(progress_file.read_text(encoding="utf-8"))
    beat = datetime.fromisoformat(data["heartbeat"]).timestamp()
    data["stalled"] = data["state"] == "running" and (now or time.time()) - beat > STALL_AFTER_S
    return data
