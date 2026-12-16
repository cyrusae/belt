"""Per-source caps and checkpoints, optional total budgets, and the per-source spend report."""

import json

import httpx
import pytest
from typer.testing import CliRunner

from harness import run_batch
from harness.cli import app
from harness.config import Settings
from harness.runner import RefusedToRun
from harness.spend import (
    append_approval,
    append_batch_spend_once,
    append_spend,
    read_entries,
    since_approval_by_source,
    spend_by_source,
    spend_since_last_approval,
    total_spend,
)
from tests.conftest import FakeAPI, completion, make_batch
from tests.test_modes import flex_completion

cli = CliRunner()


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def load(tmp_path, toml=""):
    (tmp_path / "harness.toml").write_text("backoff_base_s = 0\nprogress_interval_s = 0.05\n" + toml)
    return Settings.load(tmp_path / "harness.toml")


# ---------------------------------------------------------------- defaults and config ------

def test_default_caps_per_source(tmp_path):
    s = load(tmp_path)
    got = {k: (s.source_limits(k).batch_cap_usd, s.source_limits(k).checkpoint_usd)
           for k in ("openrouter", "modal", "hf", "local")}  # fmt: skip
    assert got == {"openrouter": (5, 10), "modal": (10, 25), "hf": (2, 5), "local": (None, None)}
    assert s.source_limits("openrouter").budget_usd is None


def test_spend_table_overrides_and_legacy_keys(tmp_path):
    s = load(tmp_path, "batch_cap_usd = 3\n[spend.hf]\nbatch_cap_usd = 1\nbudget_usd = 20\n"
                       "[spend.openrouter]\nbudget_usd = 40\n")  # fmt: skip
    assert s.source_limits("hf").batch_cap_usd == 1 and s.source_limits("hf").checkpoint_usd == 5
    assert s.source_limits("hf").budget_usd == 20
    assert s.source_limits("openrouter").batch_cap_usd == 3  # legacy top-level key = openrouter
    assert s.source_limits("openrouter").budget_usd == 40


def test_unknown_spend_key_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="budget_usd"):
        load(tmp_path, "[spend.hf]\nbudgt_usd = 5\n")


# ---------------------------------------------------------------- ledger ----------------

def test_approval_per_source_and_old_approvals_approve_all(tmp_path):
    ledger = tmp_path / "spend.jsonl"
    append_spend(ledger, "b", "m", "openrouter", 4.0)
    append_spend(ledger, "b", "m", "modal", 6.0)
    append_approval(ledger, "only openrouter", user="C", source="openrouter")
    assert since_approval_by_source(ledger) == {"openrouter": 0.0, "modal": 6.0}
    assert spend_since_last_approval(ledger) == 6.0
    append_spend(ledger, "b", "m", "openrouter", 1.0)
    append_approval(ledger, "everything", user="C")
    assert spend_since_last_approval(ledger) == 0.0
    assert total_spend(ledger) == 11.0 and total_spend(ledger, "modal") == 6.0


def test_old_ledger_without_sources_still_works(tmp_path):
    """A ledger written before sources existed: approvals have no `source` key."""
    ledger = tmp_path / "spend.jsonl"
    lines = [
        {"type": "spend", "timestamp": "t", "batch": "b", "model": "m", "provider": "openrouter", "cost_usd": 7.0},
        {"type": "approval", "timestamp": "t", "user": "C", "note": "n", "spend_before_approval_usd": 7.0},
        {"type": "spend", "timestamp": "t", "batch": "b", "model": "m", "provider": "openrouter", "cost_usd": 2.0},
        {"type": "spend", "timestamp": "t", "batch": "b", "cost_usd": 1.0},  # no provider at all
    ]  # fmt: skip
    ledger.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert spend_since_last_approval(ledger, "openrouter") == 2.0
    assert spend_by_source(ledger) == {"openrouter": 9.0, "unknown": 1.0}
    s = load(tmp_path)
    assert s.source_limits("openrouter").checkpoint_usd == 10


def test_every_spend_path_writes_provider(tmp_path):
    # sync + flex + modal through run_batch, batch_reported through the helper
    sources = {}
    for mode, api in (("sync", FakeAPI()), ("flex", FakeAPI(lambda n, b: flex_completion("flex")))):
        (tmp_path / mode).mkdir()
        s = load(tmp_path / mode)
        run_batch(make_batch(1, mode=mode), settings=s, transport=api.transport)
        sources[mode] = [e for e in read_entries(s.spend_path) if e["type"] in ("spend", "run_total")]
    assert all(e["provider"] == "openrouter" for rows in sources.values() for e in rows)
    assert all(sources[m] for m in sources)

    ledger = tmp_path / "batchled.jsonl"
    assert append_batch_spend_once(ledger, "id1", "b", "m", "openrouter", 1.0)
    assert read_entries(ledger)[0]["provider"] == "openrouter"
    assert read_entries(ledger)[0]["cost_source"] == "batch_reported"

    (tmp_path / "modal").mkdir()
    s = load(tmp_path / "modal", '[modal.endpoints]\n"test/model" = "https://m.example/v1"\n')

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test/model", "root": "test/model"}]})
        return httpx.Response(200, json=completion())

    batch = make_batch(1, provider_pin=None).model_copy(update={"provider": "modal"})
    run_batch(batch, settings=s, transport=httpx.MockTransport(handler))
    row = next(e for e in read_entries(s.spend_path) if e["type"] == "spend")
    assert row["provider"] == "modal" and row["cost_source"] == "modal_gpu_estimated"


# ---------------------------------------------------------------- per-source checkpoints ----

def test_checkpoint_is_per_source(tmp_path):
    s = load(tmp_path)
    # $12 of modal money is under modal's $25 checkpoint, so an OpenRouter batch is not blocked.
    append_spend(s.spend_path, "b", "m", "modal", 12.0)
    api = FakeAPI()
    assert run_batch(make_batch(1), settings=s, transport=api.transport).state == "finished"
    # $10 of OpenRouter money hits the OpenRouter checkpoint.
    append_spend(s.spend_path, "b", "m", "openrouter", 10.0)
    with pytest.raises(RefusedToRun, match="openrouter checkpoint is \\$10.00"):
        run_batch(make_batch(1, name="x"), settings=s, transport=api.transport)
    # Approving a different source does not help; approving openrouter does.
    append_approval(s.spend_path, "modal only", user="C", source="modal")
    with pytest.raises(RefusedToRun, match="--source openrouter"):
        run_batch(make_batch(1, name="x"), settings=s, transport=api.transport)
    append_approval(s.spend_path, "ok", user="C", source="openrouter")
    assert run_batch(make_batch(1, name="x"), settings=s, transport=api.transport)


def test_cap_refusal_names_source_and_cap(tmp_path):
    s = load(tmp_path, "[spend.openrouter]\nbatch_cap_usd = 0.00000001\n")
    with pytest.raises(RefusedToRun, match="openrouter batch cap") as err:
        run_batch(make_batch(2), settings=s, transport=FakeAPI().transport)
    assert "$0.00 openrouter" in str(err.value)


def test_local_provider_has_no_caps(tmp_path):
    s = load(tmp_path)
    append_spend(s.spend_path, "b", "m", "local", 500.0)
    from harness.runner import check_checkpoint

    check_checkpoint(s, "local")  # never raises


# ---------------------------------------------------------------- budgets ---------------

def test_estimate_shows_budget_and_remaining(tmp_path):
    s = load(tmp_path, "[spend.openrouter]\nbudget_usd = 1\n")
    append_spend(s.spend_path, "b", "m", "openrouter", 0.25)
    est = make_batch(2).estimate(settings=s, transport=FakeAPI().transport)
    assert est.source == "openrouter" and est.spent_usd == 0.25 and est.budget_usd == 1
    assert est.remaining_after_usd == pytest.approx(0.75 - est.worst_usd)
    assert not est.exceeds_budget
    (tmp_path / "x").mkdir()
    est2 = make_batch(2).estimate(settings=load(tmp_path / "x"), transport=FakeAPI().transport)
    assert est2.budget_usd is None and est2.remaining_after_usd is None and not est2.exceeds_budget


def test_over_budget_refuses_unless_overridden_and_is_recorded(tmp_path):
    s = load(tmp_path, "[spend.openrouter]\nbudget_usd = 0.5\n")
    append_spend(s.spend_path, "b", "m", "openrouter", 0.499999)
    api = FakeAPI()
    with pytest.raises(RefusedToRun, match="openrouter budget"):
        run_batch(make_batch(2), settings=s, transport=api.transport)
    assert api.chat_requests == []
    result = run_batch(make_batch(2), settings=s, transport=api.transport, over_budget=True)
    assert result.state == "finished"
    overrides = [e for e in read_entries(s.spend_path) if e["type"] == "budget_override"]
    assert len(overrides) == 1 and overrides[0]["source"] == "openrouter"
    assert "--over-budget" in overrides[0]["note"]


def test_over_budget_still_respects_cap(tmp_path):
    s = load(tmp_path, "[spend.openrouter]\nbudget_usd = 0.0001\n")
    big = make_batch(2, name="big")
    for r in big.requests:
        r.params["max_tokens"] = 20_000_000
    with pytest.raises(RefusedToRun, match="batch cap"):
        run_batch(big, settings=s, transport=FakeAPI().transport, over_budget=True)


def test_over_budget_still_respects_checkpoint(tmp_path):
    s = load(tmp_path, "[spend.openrouter]\nbudget_usd = 0.0001\n")
    append_spend(s.spend_path, "b", "m", "openrouter", 10.0)
    with pytest.raises(RefusedToRun, match="harness approve"):
        run_batch(make_batch(1), settings=s, transport=FakeAPI().transport, over_budget=True)


# ---------------------------------------------------------------- CLI -------------------

def test_cli_approve_source_and_spend_report(tmp_path):
    cfg = tmp_path / "me" / "harness.toml"
    cfg.parent.mkdir()
    cfg.write_text("[spend.openrouter]\nbudget_usd = 40\n")
    append_spend(tmp_path / "me" / "spend.jsonl", "b", "m", "openrouter", 3.0)
    append_spend(tmp_path / "me" / "spend.jsonl", "b", "m", "modal", 1.5)
    (tmp_path / "other").mkdir()
    append_spend(tmp_path / "other" / "spend.jsonl", "b", "m", "openrouter", 2.0)
    out = cli.invoke(app, ["approve", "--note", "n", "--user", "AJ", "--source", "modal", "--config", str(cfg)])
    assert out.exit_code == 0 and "Approved modal" in out.output
    assert read_entries(cfg.parent / "spend.jsonl")[-1]["source"] == "modal"
    out = cli.invoke(app, ["approve", "--note", "n", "--user", "AJ", "--config", str(cfg)])
    assert "all sources" in out.output
    assert "source" not in read_entries(cfg.parent / "spend.jsonl")[-1]
    out = cli.invoke(app, ["spend", "--config", str(cfg)], terminal_width=200)
    text = out.output
    assert out.exit_code == 0 and "project total" in text and "Per funding source" in text
    assert "5.000000" in text  # openrouter total over both repos
    assert "openrouter:" in text and "budget $40.00" in text and "remaining $37.000000" in text
