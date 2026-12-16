"""Per-run `run_total` ledger rows: rollup, crash reconciliation, old/new mixing, compaction."""

import gzip
import json

import pytest
from typer.testing import CliRunner

from harness import run_batch
from harness import spend as sp
from harness.cli import app
from harness.spend import (
    RunRollup,
    append_approval,
    append_batch_spend_once,
    append_spend,
    compact_ledger,
    read_entries,
    since_approval_by_source,
    spend_by_source,
    total_spend,
)
from tests.conftest import FakeAPI, completion, make_batch

cli = CliRunner()


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("HARNESS_ACCOUNT", "tester")


def totals(path):
    return [e for e in read_entries(path) if e["type"] == "run_total"]


def test_run_writes_few_rows_not_one_per_call(settings):
    api = FakeAPI(lambda n, b: completion("42", cost=0.001))
    res = run_batch(make_batch(8), settings=settings, transport=api.transport)
    rows = read_entries(settings.spend_path)
    assert not [e for e in rows if e["type"] == "spend"]
    rt = totals(settings.spend_path)
    assert 1 <= len(rt) <= 2  # first paid call flushes, then the end of the run
    last = rt[-1]
    assert last["n_paid_calls"] == 8 and last["cost_usd"] == pytest.approx(0.008)
    assert last["provider"] == "openrouter" and last["account"] == "tester"
    assert last["run_dir"] == res.run_dir.relative_to(settings.root).as_posix()
    assert last["first_ts"] <= last["last_ts"] and sum(last["cost_source"].values()) == 8
    assert total_spend(settings.spend_path) == pytest.approx(0.008)  # last row wins, no double count


def test_rollup_flushes_every_50_calls_and_50_cents(tmp_path):
    p = tmp_path / "spend.jsonl"
    r = RunRollup(p, tmp_path / "runs" / "a", "b", "m", "openrouter")
    for _ in range(120):
        r.add(0.0001, "reported")
    assert len(totals(p)) == 1 + 2  # call 1, call 51, call 101
    r.flush()
    assert total_spend(p) == pytest.approx(0.012) and totals(p)[-1]["n_paid_calls"] == 120
    r.flush()  # nothing new: no extra row
    assert len(totals(p)) == 4
    p2 = tmp_path / "two" / "spend.jsonl"
    p2.parent.mkdir()
    r = RunRollup(p2, tmp_path / "runs" / "b", "b", "m", "openrouter")
    for _ in range(4):
        r.add(0.2, "reported")
    assert len(totals(p2)) == 1 + 1  # first call, then $0.60 since


def test_crash_between_flushes_is_reconciled_from_calls_jsonl(tmp_path):
    ledger = tmp_path / "spend.jsonl"
    run = tmp_path / "runs" / "b" / "t1"
    run.mkdir(parents=True)
    r = RunRollup(ledger, run, "b", "m", "openrouter")
    calls = []
    for i in range(30):
        r.add(0.01, "reported")
        calls.append({"status": "ok", "cost_usd": 0.01, "cost_source": "reported", "provider": "openrouter"})
    (run / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n{half")
    assert totals(ledger)[-1]["cost_usd"] == pytest.approx(0.01)  # only the first call flushed
    # no manifest: the run did not finish, so calls.jsonl wins
    assert total_spend(ledger) == pytest.approx(0.30)
    assert since_approval_by_source(ledger)["openrouter"] == pytest.approx(0.30)
    # progress.json says running, manifest says finished (a resumed run): still not final
    (run / "manifest.json").write_text(json.dumps({"state": "finished"}))
    (run / "progress.json").write_text(json.dumps({"state": "running"}))
    assert total_spend(ledger) == pytest.approx(0.30)
    # finished for real: the ledger is the record
    (run / "progress.json").write_text(json.dumps({"state": "finished"}))
    assert total_spend(ledger) == pytest.approx(0.01)
    # a run that crashed before ever flushing is found by scanning runs/
    run2 = tmp_path / "runs" / "c" / "t2"
    run2.mkdir(parents=True)
    (run2 / "progress.json").write_text(json.dumps({"state": "running"}))
    (run2 / "calls.jsonl").write_text(json.dumps(calls[0] | {"cost_usd": 0.5}) + "\n")
    assert total_spend(ledger, "openrouter") == pytest.approx(0.51)


def test_reconciliation_counts_toward_checkpoint(settings, tmp_path):
    from harness import RefusedToRun

    run = settings.root / "runs" / "x" / "t"
    run.mkdir(parents=True)
    (run / "progress.json").write_text(json.dumps({"state": "running"}))
    (run / "calls.jsonl").write_text(
        json.dumps({"status": "ok", "cost_usd": 11.0, "provider": "openrouter"}) + "\n"
    )
    with pytest.raises(RefusedToRun, match="since the last approval"):
        run_batch(make_batch(1), settings=settings, transport=FakeAPI().transport)


def test_resume_continues_the_runs_total(settings):
    api = FakeAPI(lambda n, b: completion("42", cost=0.001))
    first = run_batch(make_batch(3), settings=settings, transport=api.transport)
    run_batch(make_batch(3), settings=settings, transport=api.transport, resume_dir=first.run_dir)
    assert total_spend(settings.spend_path) == pytest.approx(0.003)  # cached: nothing new
    rel = first.run_dir.relative_to(settings.root).as_posix()
    assert totals(settings.spend_path)[-1]["run_dir"] == rel


def test_mixed_old_and_new_ledger_and_batch_rows(tmp_path):
    p = tmp_path / "spend.jsonl"
    append_spend(p, "old", "m", "openrouter", 1.0)
    append_spend(p, "old", "m", "hf", 0.25)
    append_batch_spend_once(p, "bid1", "bt", "m", "openrouter", 2.0)
    append_approval(p, "ok", "me")
    r = RunRollup(p, tmp_path / "runs" / "n", "new", "m", "openrouter")
    r.add(0.5, "reported")
    r.flush()
    append_approval(p, "again", "me", source="hf")
    r.add(0.75, "reported")
    r.flush()  # cumulative 1.25, of which 0.75 came after the hf approval
    assert append_batch_spend_once(p, "bid1", "bt", "m", "openrouter", 2.0) is False
    assert spend_by_source(p) == {"openrouter": pytest.approx(4.25), "hf": pytest.approx(0.25)}
    since = since_approval_by_source(p)
    assert since["openrouter"] == pytest.approx(1.25) and since["hf"] == 0.0


def build_old_ledger(p):
    for i in range(40):
        append_spend(p, "b1", "m", "openrouter", 0.01 * (i % 3 + 1))
        if i % 4 == 0:
            append_spend(p, "b2", "m", "hf", 0.002)
    append_batch_spend_once(p, "bid", "b3", "m", "openrouter", 1.5)
    append_approval(p, "first", "me", source="openrouter")
    for i in range(25):
        append_spend(p, "b1", "m", "openrouter", 0.003)
    append_spend(p, "mod", "m", "modal", 0.4, cost_source="modal_gpu_estimated", gpu="L4", wall_s=3)
    p.open("a").write(json.dumps({"type": "spend", "batch": "x", "provider": "openrouter",
                                  "cost_usd": 0.1, "account": "other"}) + "\n")


def test_compact_preserves_totals_order_and_is_idempotent(tmp_path):
    p = tmp_path / "spend.jsonl"
    build_old_ledger(p)
    before_lines = p.read_text().splitlines()
    sig = (spend_by_source(p), since_approval_by_source(p))
    info = compact_ledger(p, dry_run=True)
    assert p.read_text().splitlines() == before_lines and not (tmp_path / "spend.jsonl.pre-compact.gz").exists()
    info = compact_ledger(p)
    assert info["lines_after"] < info["lines_before"]
    after = [json.loads(x) for x in p.read_text().splitlines()]
    for key, val in sig[0].items():
        assert spend_by_source(p)[key] == pytest.approx(val)
    for key, val in sig[1].items():
        assert since_approval_by_source(p)[key] == pytest.approx(val)
    # approval, batch_reported and modal lines are verbatim and in order
    keep = [x for x in before_lines if json.loads(x)["type"] != "spend" or json.loads(x).get("cost_source") or json.loads(x).get("batch_id")]
    assert [x for x in p.read_text().splitlines() if json.dumps(json.loads(x)) in
            {json.dumps(json.loads(k)) for k in keep}] == keep
    assert all(e["type"] != "spend" or e.get("cost_source") or e.get("batch_id") for e in after)
    with gzip.open(tmp_path / "spend.jsonl.pre-compact.gz", "rt") as f:
        assert f.read().splitlines() == before_lines
    again = compact_ledger(p)
    assert again["changed"] is False
    assert [json.loads(x) for x in p.read_text().splitlines()] == after


def test_compact_refuses_when_totals_would_differ(tmp_path, monkeypatch):
    p = tmp_path / "spend.jsonl"
    build_old_ledger(p)
    original = p.read_text()
    monkeypatch.setattr(sp, "compact_lines", lambda lines: lines[:-3])
    with pytest.raises(sp.CompactError):
        compact_ledger(p)
    assert p.read_text() == original and not list(tmp_path.glob("*.gz"))


def test_cli_spend_still_reports_and_compact_runs(tmp_path):
    cfg = tmp_path / "harness.toml"
    cfg.write_text("")
    build_old_ledger(tmp_path / "spend.jsonl")
    out = cli.invoke(app, ["spend", "--config", str(cfg)])
    assert out.exit_code == 0 and "since last approval" in out.output
    out = cli.invoke(app, ["spend", "compact", "--repo", str(tmp_path), "--dry-run"])
    assert out.exit_code == 0 and "Dry run" in out.output
    out = cli.invoke(app, ["spend", "compact", "--repo", str(tmp_path)])
    assert out.exit_code == 0 and (tmp_path / "spend.jsonl.pre-compact.gz").exists()
