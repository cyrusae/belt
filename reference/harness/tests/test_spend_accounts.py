"""Who paid: account stamping, the unknown warning, old lines, the report and personal budgets."""

import json

import pytest
from typer.testing import CliRunner

from harness import run_batch, spend
from harness.cli import app
from harness.config import Settings
from harness.runner import RefusedToRun
from harness.spend import (
    append_approval,
    append_batch_spend_once,
    append_budget_override,
    append_spend,
    read_entries,
    spend_by_account_source,
)
from tests.conftest import FakeAPI, make_batch

cli = CliRunner()


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("HARNESS_ACCOUNT", "cyrus")
    monkeypatch.setattr(spend, "_warned_account", False)


def repo(tmp_path, name, toml=""):
    (tmp_path / name).mkdir()
    (tmp_path / name / "harness.toml").write_text(
        "backoff_base_s = 0\nprogress_interval_s = 0.05\n" + toml
    )
    return Settings.load(tmp_path / name / "harness.toml")


def test_every_ledger_line_type_is_stamped(tmp_path):
    ledger = tmp_path / "spend.jsonl"
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    append_batch_spend_once(ledger, "id1", "b", "m", "openrouter", 2.0)
    append_approval(ledger, "ok", user="C")
    append_budget_override(ledger, "b", "openrouter", 1.0, 2.0, 3.0)
    entries = read_entries(ledger)
    assert [e["type"] for e in entries] == ["spend", "spend", "approval", "budget_override"]
    assert all(e["account"] == "cyrus" for e in entries)


def test_run_batch_stamps_spend_and_manifest(tmp_path):
    s = repo(tmp_path, "r")
    result = run_batch(make_batch(1), settings=s, transport=FakeAPI().transport)
    assert all(e["account"] == "cyrus" for e in read_entries(s.spend_path))
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert manifest["account"] == "cyrus"


def test_unset_account_is_unknown_and_warns_once(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HARNESS_ACCOUNT")
    ledger = tmp_path / "spend.jsonl"
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    assert [e["account"] for e in read_entries(ledger)] == ["unknown", "unknown"]
    assert capsys.readouterr().err.count("HARNESS_ACCOUNT is not set") == 1


def test_account_read_from_dotenv_chain(tmp_path, monkeypatch):
    monkeypatch.delenv("HARNESS_ACCOUNT")
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness" / ".env").write_text("HARNESS_ACCOUNT=aj\n")
    (tmp_path / "paper").mkdir()
    ledger = tmp_path / "paper" / "spend.jsonl"
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    monkeypatch.delenv("HARNESS_ACCOUNT")
    assert read_entries(ledger)[0]["account"] == "aj"


def test_old_lines_are_unrecorded_and_not_rewritten(tmp_path):
    s = repo(tmp_path, "r")
    old = {"type": "spend", "timestamp": "t", "batch": "b", "model": "m",
           "provider": "modal", "cost_usd": 4.0}  # fmt: skip
    text = json.dumps(old) + "\n"
    s.spend_path.write_text(text)
    assert spend_by_account_source(s.root) == {"unrecorded": {"modal": 4.0}}
    assert s.spend_path.read_text() == text


def test_spend_report_has_account_by_source_table(tmp_path):
    a, b = repo(tmp_path, "a"), repo(tmp_path, "b")
    append_spend(a.spend_path, "x", "m", "modal", 3.0)
    append_spend(b.spend_path, "x", "m", "modal", 2.0)
    append_spend(b.spend_path, "x", "m", "openrouter", 1.0)
    b.spend_path.open("a").write(json.dumps(
        {"type": "spend", "provider": "hf", "cost_usd": 0.5}) + "\n")  # old line, no account
    out = cli.invoke(app, ["spend", "--config", str(a.root / "harness.toml")]).output
    assert "Per account x source" in out
    section = out.split("Per account x source")[1]
    assert "cyrus" in section and "5.000000" in section  # modal 3 + 2 across repos
    assert "unrecorded" in section and "0.500000" in section


def test_personal_budget_refuses_then_override_is_logged(tmp_path, monkeypatch):
    a, b = repo(tmp_path, "a"), repo(tmp_path, "b")
    append_spend(b.spend_path, "x", "m", "openrouter", 10.0)  # other repo, same account
    other = b.spend_path.open("a")
    other.write(json.dumps({"type": "spend", "provider": "openrouter", "cost_usd": 5.0,
                            "account": "aj"}) + "\n")  # someone else's money: not counted
    other.close()
    monkeypatch.setenv("HARNESS_BUDGET_OPENROUTER_USD", "10")
    batch = make_batch(1)
    est = batch.estimate(settings=a, transport=FakeAPI().transport)
    assert est.account == "cyrus" and est.personal_spent_usd == pytest.approx(10.0)
    assert est.personal_budget_usd == 10 and est.exceeds_personal_budget
    with pytest.raises(RefusedToRun, match="personal budget"):
        run_batch(batch, settings=a, transport=FakeAPI().transport)
    run_batch(batch, settings=a, transport=FakeAPI().transport, over_budget=True)
    overrides = [e for e in read_entries(a.spend_path) if e["type"] == "budget_override"]
    assert len(overrides) == 1
    assert overrides[0]["scope"] == "account" and overrides[0]["account"] == "cyrus"


def test_no_personal_budget_means_no_limit(tmp_path, monkeypatch):
    a = repo(tmp_path, "a")
    monkeypatch.delenv("HARNESS_BUDGET_OPENROUTER_USD", raising=False)
    append_spend(a.spend_path, "x", "m", "openrouter", 999.0)
    est = make_batch(1).estimate(settings=a, transport=FakeAPI().transport)
    assert est.personal_budget_usd is None and not est.exceeds_personal_budget
