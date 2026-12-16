"""spend.jsonl: the committed ledger of real money spent, plus approval entries.

Paid requests are rolled up: one cumulative {"type": "run_total", ...} line per run folder and
source (the last one wins), appended every ~50 paid calls or $0.50 and at the end of the run.
Old ledgers hold one {"type": "spend"} line per call; both are read together. A human (or agent acting for
one) runs `harness approve --note "..."` to add an {"type": "approval", ...} line
which resets the checkpoint counter, for one funding source (`--source`) or for all of them.
Each spend line's `provider` is its funding source. An approval line with no `source` (every
line written before sources existed) approves all sources. A {"type": "budget_override"} line
records a batch run past a source's total budget. A hand-written {"type": "manual_total"} row
(latest per provider and account wins) adds money from repos without the harness to reports and
personal budgets only, never to caps or checkpoints.
"""

from __future__ import annotations

import getpass
import gzip
import json
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def read_entries(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    entries = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                entry = json.loads(line)
            except ValueError:
                _warn_once(path, n, "not valid JSON")
                continue
            if isinstance(entry, dict):
                entries.append(entry)
            else:
                _warn_once(path, n, "not a JSON object")
    return entries


_warned_lines: set[tuple[str, int, str]] = set()


def _warn_once(path: Path, line_no: int, why: str) -> None:
    key = (str(path), line_no, why)
    if key not in _warned_lines:
        _warned_lines.add(key)
        print(f"warning: {path} line {line_no}: {why}; skipped.", file=sys.stderr)


_warned_account = False


def current_account(root: Path | None = None) -> str:
    """Whose keys pay: `HARNESS_ACCOUNT` from the environment (loading the .env chain from
    `root` if given). Unset gives "unknown", with one warning per process."""
    global _warned_account
    if root is not None:
        from harness.config import load_env

        load_env(root)
    account = (os.environ.get("HARNESS_ACCOUNT") or "").strip()
    if account:
        return account
    if not _warned_account:
        _warned_account = True
        print(
            "warning: HARNESS_ACCOUNT is not set; ledger lines are stamped account=\"unknown\". "
            "Set it in your .env to your name (who pays: your own keys -> your name).",
            file=sys.stderr,
        )
    return "unknown"


def account_of(entry: dict) -> str:
    """Account on a ledger line; "unrecorded" for old lines written before accounts existed."""
    return entry.get("account") or "unrecorded"


def budget_env_name(source: str) -> str:
    return "HARNESS_BUDGET_" + re.sub(r"[^A-Za-z0-9]+", "_", source).upper() + "_USD"


def personal_budget(source: str) -> float | None:
    """Personal budget for a source from `HARNESS_BUDGET_<SOURCE>_USD`; None if unset."""
    raw = (os.environ.get(budget_env_name(source)) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{budget_env_name(source)}={raw!r} is not a number (dollars).") from exc


def _append(path: Path, entry: dict) -> None:
    entry = {**entry, "account": current_account(path.parent)}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()


def append_spend(
    path: Path, batch: str, model: str, provider: str, cost_usd: float, **extra
) -> None:
    _append(
        path,
        {
            **extra,
            "type": "spend",
            "timestamp": now_iso(),
            "batch": batch,
            "model": model,
            "provider": provider,
            "cost_usd": cost_usd,
        },
    )


def append_batch_spend_once(
    path: Path, batch_id: str, batch: str, model: str, provider: str, cost_usd: float,
    cost_source: str = "batch_reported", **extra,
) -> bool:
    """Ledger entry for one provider batch's real cost; a second call for the same id is a no-op.

    Returns True if a line was written. Idempotent so re-collecting never double counts.
    """
    for entry in read_entries(path):
        if entry.get("type") == "spend" and entry.get("batch_id") == batch_id:
            return False
    append_spend(
        path, batch, model, provider, cost_usd,
        batch_id=batch_id, cost_source=cost_source, **extra,
    )  # fmt: skip
    return True


def append_approval(path: Path, note: str, user: str | None = None, source: str | None = None) -> dict:
    """Record a human approval for one `source` (provider), or for all sources if None."""
    entry = {
        "type": "approval",
        "timestamp": now_iso(),
        "user": user or os.environ.get("HARNESS_USER") or getpass.getuser(),
        "note": note,
        "spend_before_approval_usd": spend_since_last_approval(path, source),
    }
    if source:
        entry["source"] = source
    _append(path, entry)
    return entry


def append_budget_override(
    path: Path, batch: str, source: str, worst_usd: float, spent_usd: float, budget_usd: float,
    user: str | None = None, scope: str = "repo",
) -> dict:  # fmt: skip
    """Record that a batch was run although its worst case crosses a source budget.

    `scope` is "repo" (harness.toml budget) or "account" (personal HARNESS_BUDGET_<SOURCE>_USD)."""
    entry = {
        "type": "budget_override",
        "timestamp": now_iso(),
        "user": user or os.environ.get("HARNESS_USER") or getpass.getuser(),
        "batch": batch,
        "source": source,
        "scope": scope,
        "worst_usd": worst_usd,
        "spent_usd": spent_usd,
        "budget_usd": budget_usd,
        "note": (
            f"--over-budget: worst case ${worst_usd:.2f} on top of ${spent_usd:.2f} already spent "
            f"crosses the ${budget_usd:.2f} {source} {'personal ' if scope == 'account' else ''}budget"
        ),
    }
    _append(path, entry)
    return entry


def source_of(entry: dict) -> str:
    """Funding source of a spend line: its `provider` ("unknown" if an old line lacks it)."""
    return entry.get("provider") or "unknown"


# ---------------------------------------------------------------- run_total rollup ------

FLUSH_EVERY_CALLS = 50
FLUSH_EVERY_USD = 0.50
NON_FINAL_STATES = ("running", "submitted")


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _run_rel(root: Path, run_dir: Path) -> str:
    run_dir, root = Path(run_dir), Path(root)
    try:
        return run_dir.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return run_dir.as_posix()


def last_run_totals(entries: list[dict]) -> dict[tuple[str, str], dict]:
    """The last `run_total` row per (run_dir, source): the one that counts."""
    last: dict[tuple[str, str], dict] = {}
    for e in entries:
        if e.get("type") == "run_total":
            last[(e["run_dir"], source_of(e))] = e
    return last


def calls_paid_total(run_dir: Path) -> tuple[float, int]:
    """(cost, paid calls) of the per-call money in a run folder's calls.jsonl.

    Every logged call is counted, with no de-duplication of retried rows (that is how the ledger
    charged them). Batch-apportioned shares are skipped: the real batch cost is its own ledger line.
    """
    path = Path(run_dir) / "calls.jsonl"
    cost, n = 0.0, 0
    if not path.is_file():
        return cost, n
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a half-written last line after a crash
        c = row.get("cost_usd") or 0.0
        if row.get("status") in ("ok", "error") and c and row.get("cost_source") != "batch_apportioned":
            cost += c
            n += 1
    return cost, n


def run_is_final(run_dir: Path) -> bool:
    """A run folder is final when its manifest has a finished state and nothing is still running."""
    manifest = _read_json(Path(run_dir) / "manifest.json")
    if manifest is None or manifest.get("state") in NON_FINAL_STATES:
        return False
    progress = _read_json(Path(run_dir) / "progress.json")
    return not (progress and progress.get("state") == "running")


class RunRollup:
    """Accumulates one run's paid calls and appends cumulative `run_total` rows to the ledger."""

    def __init__(self, path: Path, run_dir: Path, batch: str, model: str, provider: str,
                 resume: bool = False) -> None:  # fmt: skip
        self.path = path
        self.run_dir = Path(run_dir)
        self.rel = _run_rel(path.parent, run_dir)
        self.batch, self.model, self.provider = batch, model, provider
        self.n, self.cost, self.mix = 0, 0.0, {}
        self.first_ts: str | None = None
        self.last_ts: str | None = None
        self._flushed_n, self._flushed_cost = 0, 0.0
        if resume:  # continue a run's running total instead of restarting it from zero
            prev = last_run_totals(read_entries(path)).get((self.rel, provider))
            if prev:
                self.n, self.cost = prev["n_paid_calls"], prev["cost_usd"]
                self.mix = dict(prev.get("cost_source") or {})
                self.first_ts = prev.get("first_ts")
                calls_cost, calls_n = calls_paid_total(self.run_dir)
                if calls_cost > self.cost:  # an earlier crash lost its last flush
                    self.n, self.cost = max(self.n, calls_n), calls_cost
                self._flushed_n, self._flushed_cost = self.n, self.cost

    def add(self, cost: float, cost_source: str | None = None) -> None:
        now = now_iso()
        self.first_ts = self.first_ts or now
        self.last_ts = now
        self.n += 1
        self.cost += cost
        key = cost_source or "unknown"
        self.mix[key] = self.mix.get(key, 0) + 1
        first = self._flushed_n == 0 and self.n == 1
        if (first or self.n - self._flushed_n >= FLUSH_EVERY_CALLS
                or self.cost - self._flushed_cost >= FLUSH_EVERY_USD):  # fmt: skip
            self.flush()

    def flush(self) -> None:
        """Append the running total if anything is unwritten (cheap; safe to call at every stop)."""
        if self.n == self._flushed_n and self.cost == self._flushed_cost:
            return
        _append(self.path, {
            "type": "run_total", "timestamp": now_iso(), "run_dir": self.rel,
            "batch": self.batch, "model": self.model, "provider": self.provider,
            "n_paid_calls": self.n, "cost_usd": self.cost, "cost_source": self.mix,
            "first_ts": self.first_ts, "last_ts": self.last_ts,
        })  # fmt: skip
        self._flushed_n, self._flushed_cost = self.n, self.cost


# ---------------------------------------------------------------- reading the ledger ------

def _reconciliation(root: Path, entries: list[dict]) -> list[dict]:
    """Extra spend lines for runs that are not final and whose calls.jsonl shows more money than
    the ledger: a run that died between flushes. Applies the max of ledger and calls.jsonl."""
    last = last_run_totals(entries)
    out: list[dict] = []
    seen: set[Path] = set()
    candidates = [(root / rel, rel, src) for (rel, src) in last]
    for progress in sorted(root.glob("runs/**/progress.json")):
        rel = _run_rel(root, progress.parent)
        candidates.append((progress.parent, rel, None))  # no ledger row at all: source from calls
    for run_dir, rel, src in candidates:
        if run_dir in seen or not run_dir.is_dir() or run_is_final(run_dir):
            continue
        seen.add(run_dir)
        cost, _ = calls_paid_total(run_dir)
        if not cost:
            continue
        if src is None:
            first = next((r for r in _iter_calls(run_dir)), {})
            src = first.get("provider") or "unknown"
        prev = last.get((rel, src))
        gap = cost - (prev["cost_usd"] if prev else 0.0)
        if gap > 1e-12:
            manifest = _read_json(run_dir / "manifest.json") or {}
            out.append({
                "type": "spend", "provider": src, "cost_usd": gap, "reconciled": True,
                "run_dir": rel, "account": (prev or {}).get("account") or manifest.get("account"),
            })  # fmt: skip
    return out


def _iter_calls(run_dir: Path):
    path = Path(run_dir) / "calls.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def normalize(entries: list[dict]) -> list[dict]:
    """Turn raw ledger lines into plain `spend` lines whose `cost_usd` is the money added.

    A `run_total` line is cumulative, so its added money is its cost minus the previous total for
    the same (run_dir, source). Other lines pass through unchanged."""
    prev: dict[tuple[str, str], float] = {}
    out = []
    for e in entries:
        if e.get("type") == "run_total":
            key = (e["run_dir"], source_of(e))
            delta = e["cost_usd"] - prev.get(key, 0.0)
            prev[key] = e["cost_usd"]
            out.append({**e, "type": "spend", "cost_usd": delta})
        else:
            out.append(e)
    return out


def events(path: Path, reconcile: bool = True) -> list[dict]:
    """Every ledger line in order, as plain `spend` / `approval` / ... lines (see `normalize`).

    With `reconcile`, unfinished runs whose calls.jsonl holds more than their ledger total add one
    synthetic `spend` line at the end, so a cap or checkpoint never under-counts after a crash."""
    raw = read_entries(path)
    ev = normalize(raw)
    if reconcile:
        ev += _reconciliation(path.parent, raw)
    return ev


def total_spend(path: Path, source: str | None = None) -> float:
    return sum(
        e["cost_usd"]
        for e in events(path)
        if e.get("type") == "spend" and (source is None or source_of(e) == source)
    )


def spend_by_source(path: Path) -> dict[str, float]:
    """Total spend per funding source in one ledger."""
    return _by_source(events(path))


def _by_source(ev: list[dict]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for e in ev:
        if e.get("type") == "spend":
            totals[source_of(e)] = totals.get(source_of(e), 0.0) + e["cost_usd"]
    return totals


def since_approval_by_source(path: Path) -> dict[str, float]:
    """Spend per source since that source's last approval (an approval without `source` resets all)."""
    return _since_approval(events(path))


def _since_approval(ev: list[dict]) -> dict[str, float]:
    since: dict[str, float] = {}
    for entry in ev:
        if entry.get("type") == "approval":
            if entry.get("source"):
                since[entry["source"]] = 0.0
            else:
                since = dict.fromkeys(since, 0.0)
        elif entry.get("type") == "spend":
            since[source_of(entry)] = since.get(source_of(entry), 0.0) + entry["cost_usd"]
    return since


def _by_account_source(ev: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for e in ev:
        if e.get("type") == "spend":
            per = out.setdefault(account_of(e), {})
            per[source_of(e)] = per.get(source_of(e), 0.0) + e["cost_usd"]
    return out


def spend_since_last_approval(path: Path, source: str | None = None) -> float:
    """Spend since the last approval: for one source, or (None) summed over all sources."""
    by_source = since_approval_by_source(path)
    return by_source.get(source, 0.0) if source else sum(by_source.values())


def spend_across_repos(root: Path) -> dict[str, float]:
    """Total spend per sibling repo (every folder next to `root` that has a spend.jsonl)."""
    totals = {}
    for ledger in sorted(root.parent.glob("*/spend.jsonl")):
        totals[ledger.parent.name] = total_spend(ledger) + sum(manual_totals(ledger).values())
    return totals


def spend_by_repo_source(root: Path) -> dict[str, dict[str, float]]:
    """{repo: {source: total}} across sibling repos."""
    out: dict[str, dict[str, float]] = {}
    for ledger in sorted(root.parent.glob("*/spend.jsonl")):
        per = spend_by_source(ledger)
        for src, amount in manual_spend_by_source(ledger).items():
            per[src] = per.get(src, 0.0) + amount
        out[ledger.parent.name] = per
    return out


def _ledgers(root: Path) -> list[Path]:
    return sorted(root.parent.glob("*/spend.jsonl"))


def spend_by_account_source(root: Path) -> dict[str, dict[str, float]]:
    """{account: {source: total}} across all sibling repos. Old lines count as "unrecorded"."""
    out: dict[str, dict[str, float]] = {}
    for ledger in _ledgers(root):
        for acct, per_source in _by_account_source(events(ledger)).items():
            mine = out.setdefault(acct, {})
            for src, amount in per_source.items():
                mine[src] = mine.get(src, 0.0) + amount
        for (src, acct), amount in manual_totals(ledger).items():
            mine = out.setdefault(acct, {})
            mine[src] = mine.get(src, 0.0) + amount
    return out


def account_source_spend(root: Path, account: str, source: str) -> float:
    """Total spend of one account on one source across all sibling repos (manual totals included)."""
    return spend_by_account_source(root).get(account, {}).get(source, 0.0)


# ---------------------------------------------------------------- manual totals ------
# Hand-written {"type": "manual_total", "provider", "account", "cost_usd", "note", "timestamp"}
# rows for repos that do not use the harness. Only the latest row per (provider, account) counts.
# They are never part of events(): caps, checkpoints and repo budgets of harness runs ignore them.
# Reports and personal budgets add them via the functions below.


def _ts_key(value) -> datetime:
    try:
        ts = datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def manual_totals(path: Path) -> dict[tuple[str, str], float]:
    """{(source, account): usd} from the latest valid `manual_total` row per (provider, account).

    Latest by timestamp, then by file order. A row whose `cost_usd` is not a finite number >= 0 is
    skipped with a warning. A missing `account` is "unrecorded"."""
    best: dict[tuple[str, str], tuple[datetime, int, float]] = {}
    if not path.is_file():
        return {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue  # reported by read_entries
        if not isinstance(e, dict) or e.get("type") != "manual_total":
            continue
        cost = e.get("cost_usd")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            _warn_once(path, n, f"manual_total has a bad cost_usd ({cost!r})")
            continue
        key = (source_of(e), account_of(e))
        rank = (_ts_key(e.get("timestamp")), n)
        if key not in best or rank >= best[key][:2]:
            best[key] = (*rank, float(cost))
    return {k: v[2] for k, v in best.items()}


def manual_spend_by_source(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for (src, _acct), amount in manual_totals(path).items():
        out[src] = out.get(src, 0.0) + amount
    return out


def manual_by_repo_source(root: Path) -> dict[str, dict[str, float]]:
    """{repo: {source: usd}} of manual totals only (repos without any are left out)."""
    found = {ledger.parent.name: manual_spend_by_source(ledger) for ledger in _ledgers(root)}
    return {repo: per for repo, per in found.items() if per}


def manual_by_account_source(root: Path) -> dict[str, dict[str, float]]:
    """{account: {source: usd}} of manual totals only."""
    out: dict[str, dict[str, float]] = {}
    for ledger in _ledgers(root):
        for (src, acct), amount in manual_totals(ledger).items():
            per = out.setdefault(acct, {})
            per[src] = per.get(src, 0.0) + amount
    return out


# ---------------------------------------------------------------- compaction ------

class CompactError(RuntimeError):
    pass


def _is_per_call(e: dict) -> bool:
    """An old one-row-per-call line (not a batch_reported or modal_gpu_estimated line)."""
    return e.get("type") == "spend" and not e.get("batch_id") and not e.get("cost_source")


def _signature(ev: list[dict]) -> dict:
    return {
        "by_source": _by_source(ev),
        "by_account_source": _by_account_source(ev),
        "since_approval": _since_approval(ev),
        "total": math.fsum(e["cost_usd"] for e in ev if e.get("type") == "spend"),
    }


def _same(a, b, tol: float = 1e-9) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    return abs(a - b) <= tol


def compact_lines(lines: list[str]) -> list[str]:
    """Rewrite a per-call ledger as run_total rows. Non-per-call lines stay verbatim and in order.

    Per-call lines carry no run folder, so each group (batch, model, source, account) between two
    approvals becomes one row with a synthetic `run_dir` "legacy/<batch>/<n>"."""
    items = [(ln, json.loads(ln)) for ln in lines if ln.strip()]
    groups: dict[tuple, list[int]] = {}
    span = 0
    for i, (_, e) in enumerate(items):
        if e.get("type") == "approval":
            span += 1
        elif _is_per_call(e):
            key = (span, e.get("batch"), e.get("model"), source_of(e), e.get("account"))
            groups.setdefault(key, []).append(i)
    counter: dict[str, int] = {}
    out: list[str] = []
    placed = {idxs[-1]: (key, idxs) for key, idxs in groups.items()}
    for i, (ln, e) in enumerate(items):
        if _is_per_call(e) and i not in placed:
            continue  # folded into the group's row
        if i in placed:
            key, idxs = placed[i]
            members = [items[j][1] for j in idxs]
            batch = key[1] or "unknown"
            n = counter[batch] = counter.get(batch, 0) + 1
            row = {
                "type": "run_total", "timestamp": members[-1].get("timestamp"),
                "run_dir": f"legacy/{batch}/{n}", "batch": key[1], "model": key[2],
                "provider": key[3], "n_paid_calls": len(members),
                "cost_usd": math.fsum(m["cost_usd"] for m in members),
                "cost_source": {"legacy_per_call": len(members)},
                "first_ts": members[0].get("timestamp"), "last_ts": members[-1].get("timestamp"),
                "compacted": True,
            }  # fmt: skip
            if key[4]:
                row["account"] = key[4]
            out.append(json.dumps(row))
        else:
            out.append(ln.rstrip("\n"))
    return out


def compact_ledger(path: Path, dry_run: bool = False) -> dict:
    """Compact one spend.jsonl in place. Refuses (CompactError) unless totals per source, account
    and since-last-approval are unchanged. The original goes to spend.jsonl.pre-compact.gz."""
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    new = compact_lines(lines)
    before = _signature(normalize([json.loads(ln) for ln in lines]))
    after = _signature(normalize([json.loads(ln) for ln in new]))
    if not _same(before, after):
        raise CompactError(f"totals would change; refusing. before={before} after={after}")
    info = {
        "lines_before": len(lines), "lines_after": len(new),
        "bytes_before": len(text.encode("utf-8")),
        "bytes_after": sum(len(ln.encode("utf-8")) + 1 for ln in new),
        "totals": before, "changed": new != lines, "backup": None,
    }  # fmt: skip
    if dry_run or not info["changed"]:
        return info
    backup = path.with_name(path.name + ".pre-compact.gz")
    n = 1
    while backup.exists():  # never overwrite an earlier original
        n += 1
        backup = path.with_name(f"{path.name}.pre-compact-{n}.gz")
    with gzip.open(backup, "wt", encoding="utf-8") as f:
        f.write(text)
    tmp = path.with_name(path.name + ".compact-tmp")
    tmp.write_text("\n".join(new) + "\n", encoding="utf-8")
    check = _signature(normalize(read_entries(tmp)))
    if not _same(before, check):
        tmp.unlink()
        raise CompactError("rewritten file does not match; original left untouched")
    tmp.replace(path)
    info["backup"] = str(backup)
    return info
