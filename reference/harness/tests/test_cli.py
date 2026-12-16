import importlib
import json

from typer.testing import CliRunner

from harness.cli import app
from harness.spend import append_spend
from tests.conftest import make_batch

runner = CliRunner()


def offline_listings(monkeypatch):
    """Answer the preflight's listing calls from the fake server instead of the network."""
    import httpx

    pf = importlib.import_module("harness.preflight")
    from tests.conftest import FakeAPI

    real_get = pf._get
    api = FakeAPI()
    monkeypatch.setattr(pf, "_get", lambda provider, path, transport=None, allow_404=False:
                        real_get(provider, path, api.transport, allow_404))  # fmt: skip
    assert httpx  # (imported to make the dependency explicit)


def repo(tmp_path):
    (tmp_path / "harness.toml").write_text("checkpoint_usd = 1\n")
    path = tmp_path / "b.jsonl"
    make_batch(2).to_file(path)
    return tmp_path / "harness.toml", path


def test_estimate_prices_unknown_model_does_not_crash(tmp_path, monkeypatch):
    # Prices come from harness.toml here, so no network is needed.
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg, path = repo(tmp_path)
    (tmp_path / "harness.toml").write_text('[prices."test/model"]\nprompt=1e-7\ncompletion=4e-7\n')
    offline_listings(monkeypatch)
    out = runner.invoke(app, ["estimate", str(path), "--config", str(cfg)])
    assert out.exit_code == 0 and "n_requests: 2" in out.output


def test_approve_spend_status_and_cache(tmp_path):
    cfg, _ = repo(tmp_path)
    append_spend(tmp_path / "spend.jsonl", "b", "m", "p", 0.75)
    out = runner.invoke(app, ["spend", "--config", str(cfg)])
    assert out.exit_code == 0 and "0.7500" in out.output and "project total" in out.output
    out = runner.invoke(app, ["approve", "--note", "fine", "--user", "AJ", "--config", str(cfg)])
    assert out.exit_code == 0 and "AJ" in out.output
    last = json.loads((tmp_path / "spend.jsonl").read_text().splitlines()[-1])
    assert last["type"] == "approval" and last["note"] == "fine"
    assert "No batches" in runner.invoke(app, ["status", str(tmp_path)]).output
    out = runner.invoke(app, ["cache", "stats", "--config", str(cfg)])
    assert out.exit_code == 0 and '"entries": 0' in out.output


def test_run_refuses_when_checkpoint_reached(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg, path = repo(tmp_path)
    append_spend(tmp_path / "spend.jsonl", "b", "m", "openrouter", 1.5)
    out = runner.invoke(app, ["run", str(path), "--config", str(cfg)])
    assert out.exit_code == 1 and "harness approve" in out.output.replace("\n", " ")


def _run_with(monkeypatch, behavior):
    import harness.cli as cli_mod
    from tests.conftest import FakeAPI

    api = FakeAPI(behavior)
    from harness.runner import run_batch as real
    monkeypatch.setattr(cli_mod, "run_batch", lambda b, **kw: real(b, **{**kw, "transport": api.transport}))


def test_cli_exit_codes_and_summary(tmp_path, monkeypatch):
    import httpx

    from tests.conftest import completion

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg, path = repo(tmp_path)
    cfg.write_text("backoff_base_s = 0\n[prices.\"test/model\"]\nprompt=1e-7\ncompletion=4e-7\n")
    bad = httpx.Response(400, json={"error": {"message": "x"}})

    _run_with(monkeypatch, lambda n, b: completion(cost=0.001))
    out = runner.invoke(app, ["run", str(path), "--config", str(cfg)])
    assert out.exit_code == 0 and "completed" in out.output and "ok: 2" in out.output

    (tmp_path / ".harness_cache.sqlite").unlink()
    _run_with(monkeypatch, lambda n, b: completion(cost=0.001) if n == 1 else bad)
    out = runner.invoke(app, ["run", str(path), "--config", str(cfg)])
    assert out.exit_code == 1 and "completed_with_errors" in out.output and "errored: 1" in out.output

    (tmp_path / ".harness_cache.sqlite").unlink()
    _run_with(monkeypatch, lambda n, b: bad)
    out = runner.invoke(app, ["run", str(path), "--config", str(cfg)])
    assert out.exit_code == 2 and "failed" in out.output and "errored: 2" in out.output

    monkeypatch.setenv("COLUMNS", "250")  # keep the table from wrapping
    out = runner.invoke(app, ["status", str(tmp_path)])
    assert "failed" in out.output and "completed_with_errors" in out.output


def test_estimate_loads_env_file(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("ESTIMATE_ENV_PROBE", raising=False)
    cfg, path = repo(tmp_path)
    (tmp_path / "harness.toml").write_text('[prices."test/model"]\nprompt=1e-7\ncompletion=4e-7\n')
    (tmp_path / ".env").write_text("ESTIMATE_ENV_PROBE=yes\n")
    offline_listings(monkeypatch)
    out = runner.invoke(app, ["estimate", str(path), "--config", str(cfg)])
    assert out.exit_code == 0
    assert os.environ.get("ESTIMATE_ENV_PROBE") == "yes"
    monkeypatch.delenv("ESTIMATE_ENV_PROBE", raising=False)
