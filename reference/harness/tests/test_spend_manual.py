"""Hand-written manual_total rows: latest per (provider, account) wins; reports and personal
budgets count them, caps and checkpoints do not; compaction keeps them verbatim."""

import json

import pytest
from typer.testing import CliRunner

from harness import run_batch, spend
from harness.cli import app
from harness.config import Settings
from harness.runner import RefusedToRun
from harness.spend import (
    append_spend,
    compact_ledger,
    manual_totals,
    spend_across_repos,
    spend_by_account_source,
    spend_by_repo_source,
    spend_since_last_approval,
    total_spend,
)
from tests.conftest import FakeAPI, make_batch

cli = CliRunner()


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("HARNESS_ACCOUNT", "cyrus")
    monkeypatch.setattr(spend, "_warned_account", False)


def repo(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    (d / "harness.toml").write_text("backoff_base_s = 0\nbatch_poll_s = 0\n")
    return Settings.load(d / "harness.toml")


def write(path, *rows):
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def man(cost, ts="2026-12-02", provider="modal", account="cyrus", **kw):
    return {"type": "manual_total", "provider": provider, "account": account,
            "cost_usd": cost, "timestamp": ts, **kw}  # fmt: skip


def test_latest_by_timestamp_then_file_order(tmp_path):
    s = repo(tmp_path, "r")
    write(s.spend_path, man(60, "2026-12-02"), man(40, "2026-12-01"), man(70, "2026-12-03"),
          man(10, "2026-12-03"))  # fmt: skip
    assert manual_totals(s.spend_path) == {("modal", "cyrus"): 10.0}  # tie: later in file


def test_running_total_not_increment_and_per_provider_account(tmp_path):
    s = repo(tmp_path, "r")
    write(s.spend_path, man(10, "2026-12-01"), man(25, "2026-12-02"),
          man(5, provider="hf"), man(7, account="aj"))  # fmt: skip
    assert manual_totals(s.spend_path) == {
        ("modal", "cyrus"): 25.0, ("hf", "cyrus"): 5.0, ("modal", "aj"): 7.0}


def test_missing_account_is_unrecorded(tmp_path):
    s = repo(tmp_path, "r")
    row = man(3)
    del row["account"]
    write(s.spend_path, row)
    assert spend_by_account_source(s.root) == {"unrecorded": {"modal": 3.0}}


@pytest.mark.parametrize("bad", ["abc", -1, None, True, [1], float("nan")])
def test_bad_cost_is_skipped_with_warning(tmp_path, capsys, bad):
    s = repo(tmp_path, "r")
    write(s.spend_path, man(20, "2026-12-01"), man(bad, "2026-12-02"))
    assert manual_totals(s.spend_path) == {("modal", "cyrus"): 20.0}  # earlier valid row stays
    assert "bad cost_usd" in capsys.readouterr().err


def test_garbage_lines_do_not_crash(tmp_path, capsys):
    s = repo(tmp_path, "r")
    write(s.spend_path, "{not json", "[1, 2]", man(4))
    assert spend_by_account_source(s.root) == {"cyrus": {"modal": 4.0}}
    assert "skipped" in capsys.readouterr().err


def test_reports_add_manual_but_events_do_not(tmp_path):
    a, b = repo(tmp_path, "a"), repo(tmp_path, "b")
    append_spend(a.spend_path, "x", "m", "modal", 2.0)
    write(b.spend_path, man(60))
    assert spend_across_repos(a.root) == {"a": 2.0, "b": 60.0}
    assert spend_by_repo_source(a.root) == {"a": {"modal": 2.0}, "b": {"modal": 60.0}}
    assert spend_by_account_source(a.root) == {"cyrus": {"modal": 62.0}}
    write(a.spend_path, man(5), *[json.loads(x) for x in a.spend_path.read_text().splitlines()])
    assert total_spend(a.spend_path) == 2.0  # caps/checkpoints: harness money only
    assert spend_since_last_approval(a.spend_path) == 2.0


def test_report_marks_manual(tmp_path):
    a, b = repo(tmp_path, "a"), repo(tmp_path, "b")
    append_spend(a.spend_path, "x", "m", "modal", 2.0)
    write(b.spend_path, man(60))
    out = cli.invoke(app, ["spend", "--config", str(a.root / "harness.toml")]).output
    assert "b (manual)" in out and "modal (manual)" in out and "62.000000" in out
    assert "a (manual)" not in out and "hand-written manual_total" in out


def test_checkpoint_ignores_manual_but_personal_budget_counts_it(tmp_path, monkeypatch):
    a, b = repo(tmp_path, "a"), repo(tmp_path, "b")
    write(a.spend_path, man(1000, provider="openrouter"))  # far above any cap/checkpoint
    write(b.spend_path, man(10, provider="openrouter"))
    monkeypatch.delenv("HARNESS_BUDGET_OPENROUTER_USD", raising=False)
    run_batch(make_batch(1), settings=a, transport=FakeAPI().transport)  # no refusal
    monkeypatch.setenv("HARNESS_BUDGET_OPENROUTER_USD", "1000")
    batch = make_batch(1)
    est = batch.estimate(settings=a, transport=FakeAPI().transport)
    assert est.spent_usd < 1 and est.personal_spent_usd >= 1010 and est.exceeds_personal_budget
    with pytest.raises(RefusedToRun, match="personal budget"):
        run_batch(batch, settings=a, transport=FakeAPI().transport)


def test_compact_keeps_manual_rows_verbatim(tmp_path):
    s = repo(tmp_path, "r")
    lines = [json.dumps(man(60, note="by hand")), json.dumps(man(80, "2026-12-03"))]
    per_call = [json.dumps({"type": "spend", "timestamp": "t", "batch": "b", "model": "m",
                            "provider": "modal", "cost_usd": 1.0, "account": "cyrus"})] * 3
    s.spend_path.write_text("\n".join([lines[0], *per_call, lines[1]]) + "\n")
    info = compact_ledger(s.spend_path)
    assert info["changed"]
    out = s.spend_path.read_text().splitlines()
    assert out[0] == lines[0] and out[-1] == lines[1] and len(out) == 3
    assert manual_totals(s.spend_path) == {("modal", "cyrus"): 80.0}
