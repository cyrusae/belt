"""Trackio experiment tracking: live logging, backfill import and analysis results.

Setup (one Trackio *project* per paper repo, one *run* per harness run folder):
- project = repo folder name, or `trackio_project` in harness.toml;
- run name = `<batch>/<run folder>`, e.g. `exp1-code-foo/20261201T021520_219284`;
- live logging, the importer and `log_result` all use the same metric names.

Tracking must never hurt a batch: every Trackio call here is wrapped, and an error only
produces a warning. Set `TRACKIO=0` to switch it off; it is on whenever trackio is installed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path

from harness.parse import detect_refusal
from harness.records import latest_rows

MAX_POINTS = 400  # at most this many progress points per imported run


def available() -> bool:
    try:
        import trackio  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def enabled() -> bool:
    """On by default when trackio is installed; `TRACKIO=0` (or false/off/no) opts out."""
    if os.environ.get("TRACKIO", "1").strip().lower() in ("0", "false", "off", "no", ""):
        return False
    return available()


def project_name(root: Path, configured: str | None = None) -> str:
    return configured or Path(root).resolve().name


def _warn(what: str, exc: Exception) -> None:
    warnings.warn(f"Trackio {what} failed ({exc!r}); continuing without it.", stacklevel=3)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank-with-interpolation percentile (q in 0..100); None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summary_metrics(rows: list[dict]) -> dict:
    """Final per-run numbers from the last row of each request (n_ok includes cached rows)."""
    n_error = sum(r.get("status") == "error" for r in rows)
    n_cached = sum(r.get("status") == "cached" for r in rows)
    lat = [r["latency_ms"] for r in rows if r.get("status") == "ok" and r.get("latency_ms")]
    texts = [r for r in rows if r.get("status") in ("ok", "cached")]
    refusals = sum(detect_refusal(r.get("response_text"))[0] for r in texts)
    out = {
        "n_requests": len(rows),
        "n_ok": len(rows) - n_error,
        "n_error": n_error,
        "n_cached": n_cached,
        "error_rate": n_error / len(rows) if rows else 0.0,
        "refusal_rate": refusals / len(texts) if texts else 0.0,
        "total_cost_usd": sum(r.get("cost_usd") or 0.0 for r in rows),
    }
    if lat:
        out |= {
            "latency_mean_ms": sum(lat) / len(lat),
            "latency_p50_ms": percentile(lat, 50),
            "latency_p95_ms": percentile(lat, 95),
        }
    return out


def progress_series(rows: list[dict], max_points: int = MAX_POINTS) -> list[tuple[int, dict]]:
    """(step, metrics) points: cumulative counts after each request, in completion order.

    Metric names match the live logger: done, errors, cached, cost_usd, latency_ms
    (mean latency of the paid calls so far).
    """
    ordered = sorted(rows, key=lambda r: r.get("timestamp_end") or "")
    every = max(1, math.ceil(len(ordered) / max_points))
    points, errors, cached, cost, lat_sum, lat_n = [], 0, 0, 0.0, 0.0, 0
    for i, r in enumerate(ordered, 1):
        errors += r.get("status") == "error"
        cached += r.get("status") == "cached"
        cost += r.get("cost_usd") or 0.0
        if r.get("status") == "ok" and r.get("latency_ms"):
            lat_sum += r["latency_ms"]
            lat_n += 1
        if i % every == 0 or i == len(ordered):
            m = {"done": i, "errors": errors, "cached": cached, "cost_usd": cost}
            if lat_n:
                m["latency_ms"] = lat_sum / lat_n
            points.append((i, m))
    return points


def _short_config(batch_cfg: dict) -> dict:
    keys = ["model", "provider", "provider_pin", "mode", "reasoning", "concurrency"]
    return {k: batch_cfg.get(k) for k in keys}


# ---------------------------------------------------------------- live logging

class LiveTracker:
    """Logs one harness run to Trackio while it runs. Every method is failure-safe."""

    def __init__(self, project: str, name: str, config: dict):
        self.ok = False
        self._lat: list[float] = []
        self._t = None
        if not enabled():
            return
        try:
            import trackio

            trackio.init(project=project, name=name, config=config, resume="allow")
            self._t = trackio
            self.ok = True
        except Exception as exc:  # noqa: BLE001
            _warn("init", exc)

    def _safe(self, what: str, fn, *a, **kw) -> None:
        if not self.ok:
            return
        try:
            fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001
            self.ok = False  # stop after the first failure so a batch is never slowed
            _warn(what, exc)

    def call(self, row: dict) -> None:
        if row.get("status") == "ok" and row.get("latency_ms"):
            self._lat.append(row["latency_ms"])

    def progress(self, counts: dict) -> None:
        m = {"done": counts["done"], "errors": counts["errors"], "cached": counts["cached"],
             "cost_usd": counts["spend_usd"]}  # fmt: skip
        if self._lat:
            m["latency_ms"] = sum(self._lat) / len(self._lat)
        self._safe("log", lambda: self._t.log(m, step=counts["done"]))

    def finish(self, calls_path: Path, counts: dict) -> None:
        def go():
            rows = list(latest_rows(calls_path).values())
            summ = {f"summary/{k}": v for k, v in summary_metrics(rows).items()}
            self._t.log(summ, step=counts["done"] + 1)
            self._t.finish()

        self._safe("finish", go)


# ---------------------------------------------------------------- importer

def _fingerprint(manifest: dict, rows: list[dict]) -> str:
    key = json.dumps([manifest.get("ended"), manifest.get("state"), len(rows),
                      sorted(r.get("request_hash") or "" for r in rows)])  # fmt: skip
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _unique_last_by_hash(calls_path: Path) -> list[dict]:
    """The last row for each request_hash (later lines supersede earlier error rows)."""
    last: dict = {}
    for line in calls_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            last[row.get("request_hash") or f"line{len(last)}"] = row
    return list(last.values())


def find_run_dirs(runs_dir: Path) -> list[Path]:
    return sorted({p.parent for p in Path(runs_dir).glob("**/manifest.json")})


def run_config(run_dir: Path, manifest: dict, rows: list[dict], root: Path) -> dict:
    batch_cfg = (manifest.get("config") or {}).get("batch") or {}
    try:
        rel = str(run_dir.resolve().relative_to(root.resolve()))
    except ValueError:
        rel = str(run_dir)
    first = rows[0] if rows else {}
    ends = [r["timestamp_end"] for r in rows if r.get("timestamp_end")]
    return {
        **_short_config(batch_cfg),
        "params": first.get("params"),
        "harness_version": first.get("harness_version"),
        "git_commit": first.get("git_commit"),
        "started": manifest.get("started"),
        "ended": manifest.get("ended") or (max(ends) if ends else None),
        "run_dir": rel,
        "status": manifest.get("status"),
        "imported": True,
        "fingerprint": _fingerprint(manifest, rows),
    }


def import_runs(
    runs_dir: Path, project: str, root: Path | None = None, replace: bool = False
) -> dict:  # fmt: skip
    """Backfill Trackio from run folders. Safe to repeat.

    Returns {"imported": [...], "skipped": [...], "replaced": [...], "problems": [(dir, why)]}.
    A run already in the project is skipped when its folder is unchanged (same fingerprint),
    replaced when the folder changed since (e.g. a batch was resumed or recovered), and never
    overwritten when it was logged live (`imported: false`) unless `replace=True`.
    """
    import trackio
    from trackio.sqlite_storage import SQLiteStorage

    runs_dir = Path(runs_dir)
    root = Path(root) if root else runs_dir.parent
    result: dict = {"imported": [], "skipped": [], "replaced": [], "problems": []}
    for run_dir in find_run_dirs(runs_dir):
        calls = run_dir / "calls.jsonl"
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            if not calls.is_file():
                raise ValueError("no calls.jsonl")
            rows = _unique_last_by_hash(calls)
            if not rows:
                raise ValueError("calls.jsonl is empty")
            name = f"{run_dir.parent.name}/{run_dir.name}"
            cfg = run_config(run_dir, manifest, rows, root)
            existing = SQLiteStorage.get_runs(project)
            if name in existing:
                old = SQLiteStorage.get_run_config(project, name) or {}
                same = old.get("fingerprint") == cfg["fingerprint"]
                if not replace and (same or old.get("imported") is False):
                    result["skipped"].append(name)
                    continue
                SQLiteStorage.delete_run(project, name)
                result["replaced"].append(name)
            trackio.init(project=project, name=name, config=cfg)
            try:
                for step, metrics in progress_series(rows):
                    trackio.log(metrics, step=step)
                summ = {f"summary/{k}": v for k, v in summary_metrics(rows).items()}
                trackio.log(summ, step=len(rows) + 1)
            finally:
                trackio.finish()
            if name not in result["replaced"]:
                result["imported"].append(name)
            if manifest.get("status") not in ("completed", "completed_with_errors"):
                result["problems"].append((str(run_dir), f"status={manifest.get('status')}"))
        except Exception as exc:  # noqa: BLE001
            result["problems"].append((str(run_dir), repr(exc)))
    return result


# ---------------------------------------------------------------- analysis results

def log_result(
    name: str,
    metrics: dict,
    paper_values: dict | None = None,
    config: dict | None = None,
    project: str | None = None,
) -> None:
    """Log an analysis result as a Trackio run, next to the paper's numbers.

    `metrics` = our numbers, e.g. {"mean_r": 0.41}. `paper_values` uses the same keys
    ({"mean_r": 0.45}). Logs `<key>_ours`, `<key>_paper` and `<key>_diff` per shared key,
    and a comparison table. Never raises: a Trackio problem only warns.
    """
    if not enabled():
        return
    try:
        import trackio

        proj = project or project_name(*_root_and_name())
        paper = paper_values or {}
        flat: dict = {}
        for k, v in metrics.items():
            flat[f"{k}_ours" if k in paper else k] = v
        rows = []
        for k, v in paper.items():
            flat[f"{k}_paper"] = v
            ours = metrics.get(k)
            if isinstance(ours, int | float) and isinstance(v, int | float):
                flat[f"{k}_diff"] = ours - v
            rows.append([k, ours, v])
        trackio.init(project=proj, name=name, config={**(config or {}), "kind": "analysis_result",
                                                      "imported": False}, resume="allow")  # fmt: skip
        try:
            if rows:
                flat["comparison"] = trackio.Table(
                    columns=["metric", "ours", "paper"], data=rows)
            trackio.log(flat)
        finally:
            trackio.finish()
    except Exception as exc:  # noqa: BLE001
        _warn("log_result", exc)


def _root_and_name() -> tuple[Path, str | None]:
    from harness.config import Settings

    s = Settings.load()
    return s.root, s.trackio_project
