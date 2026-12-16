"""Trackio tracking: importer (idempotent, last row per hash), live logging, results helper."""

import json
import warnings

import pytest
from typer.testing import CliRunner

from harness import track
from harness.cli import app
from harness.records import RunRecord


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("TRACKIO", "1")


def make_run(runs, batch="b1", stamp="20260101T000000_000001", rows=None, status="completed"):
    d = runs / batch / stamp
    d.mkdir(parents=True)
    rows = rows if rows is not None else [
        {"request_hash": "h1", "status": "error", "error": "429", "cost_usd": 0.0,
         "latency_ms": 10, "timestamp_end": "2026-01-01T00:00:01"},
        {"request_hash": "h2", "status": "ok", "cost_usd": 0.5, "latency_ms": 100,
         "response_text": "5", "timestamp_end": "2026-01-01T00:00:02"},
        {"request_hash": "h1", "status": "ok", "cost_usd": 0.25, "latency_ms": 300,
         "response_text": "I cannot help with that.", "timestamp_end": "2026-01-01T00:00:03"},
        {"request_hash": "h3", "status": "cached", "cost_usd": 0.0, "latency_ms": 0,
         "response_text": "7", "timestamp_end": "2026-01-01T00:00:04"},
    ]
    (d / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    manifest = {"batch": batch, "started": "2026-01-01T00:00:00", "ended": "2026-01-01T00:00:05",
                "status": status, "config": {"batch": {"model": "m/x", "provider": "openrouter",
                "mode": "sync", "provider_pin": ["p"], "reasoning": None}}}  # fmt: skip
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def stored(project):
    from trackio.sqlite_storage import SQLiteStorage

    return SQLiteStorage.get_runs(project), SQLiteStorage


def test_last_row_per_hash_and_summary(tmp_path):
    d = make_run(tmp_path / "runs")
    rows = track._unique_last_by_hash(d / "calls.jsonl")
    assert len(rows) == 3 and not any(r["status"] == "error" for r in rows)
    s = track.summary_metrics(rows)
    assert (s["n_ok"], s["n_error"], s["n_cached"]) == (3, 0, 1)
    assert s["total_cost_usd"] == pytest.approx(0.75)
    assert s["refusal_rate"] == pytest.approx(1 / 3)
    assert s["latency_p50_ms"] == pytest.approx(200)  # of the two paid calls: 100 and 300


def test_import_is_idempotent(tmp_path, on):
    runs = tmp_path / "paper" / "runs"
    make_run(runs)
    make_run(runs, batch="b2")
    first = track.import_runs(runs, "proj-idem", root=tmp_path / "paper")
    again = track.import_runs(runs, "proj-idem", root=tmp_path / "paper")
    assert len(first["imported"]) == 2 and not first["problems"]
    assert again["imported"] == [] and len(again["skipped"]) == 2
    names, S = stored("proj-idem")
    assert sorted(names) == sorted(first["imported"])
    cfg = S.get_run_config("proj-idem", names[0])
    assert cfg["imported"] is True and cfg["model"] == "m/x"
    assert cfg["run_dir"].startswith("runs/") and cfg["started"] == "2026-01-01T00:00:00"


def test_changed_run_is_replaced_not_duplicated(tmp_path, on):
    runs = tmp_path / "runs"
    d = make_run(runs)
    track.import_runs(runs, "proj-chg", root=tmp_path)
    with (d / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"request_hash": "h9", "status": "ok", "cost_usd": 1.0,
                            "latency_ms": 5, "timestamp_end": "2026-01-01T00:00:09"}) + "\n")
    res = track.import_runs(runs, "proj-chg", root=tmp_path)
    assert len(res["replaced"]) == 1
    assert len(stored("proj-chg")[0]) == 1


def test_bad_folder_is_reported_not_fatal(tmp_path, on):
    runs = tmp_path / "runs"
    make_run(runs)
    bad = runs / "bad" / "x"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{}")
    res = track.import_runs(runs, "proj-bad", root=tmp_path)
    assert len(res["imported"]) == 1 and len(res["problems"]) == 1


def test_cli_import(tmp_path, on):
    runs = tmp_path / "paper" / "runs"
    make_run(runs)
    out = CliRunner().invoke(app, ["trackio-import", str(runs), "--project", "proj-cli"])
    assert out.exit_code == 0 and "imported 1" in out.output
    out = CliRunner().invoke(app, ["trackio-import", str(runs), "--project", "proj-cli"])
    assert "imported 0" in out.output and "skipped 1" in out.output


def test_live_logging_matches_import_names(tmp_path, on):
    rec = RunRecord(tmp_path, "live", total=2, trackio_project="proj-live")
    rec.log_call({"status": "ok", "latency_ms": 50, "request_hash": "a", "cost_usd": 0.1,
                  "timestamp_end": "t"})  # fmt: skip
    rec.count("ok", 0.1)
    rec.write_progress()
    rec.finish("finished")
    names, S = stored("proj-live")
    assert names == [f"live/{rec.dir.name}"]
    assert S.get_run_config("proj-live", names[0])["imported"] is False


def test_live_logging_never_crashes_a_batch(tmp_path, on, monkeypatch):
    import trackio

    def boom(*a, **k):
        raise RuntimeError("trackio down")

    monkeypatch.setattr(trackio, "init", boom)
    with pytest.warns(UserWarning, match="Trackio init failed"):
        rec = RunRecord(tmp_path, "live2", total=1)
    rec.log_call({"status": "ok", "latency_ms": 5, "request_hash": "a"})
    rec.count("ok")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # tracker is already off: nothing more is tried
        rec.write_progress()
        rec.finish("finished")
    assert (rec.dir / "manifest.json").is_file()


def test_log_errors_after_init_only_warn(tmp_path, on, monkeypatch):
    import trackio

    rec = RunRecord(tmp_path, "live3", total=1, trackio_project="proj-err")
    monkeypatch.setattr(trackio, "log", lambda *a, **k: 1 / 0)
    rec.count("ok")
    with pytest.warns(UserWarning, match="Trackio log failed"):
        rec.write_progress()
    rec.finish("finished")  # no exception


def test_opt_out_and_default(monkeypatch):
    monkeypatch.delenv("TRACKIO", raising=False)
    assert track.enabled() is True  # installed => on by default
    monkeypatch.setenv("TRACKIO", "0")
    assert track.enabled() is False


def test_log_result_logs_ours_next_to_paper(tmp_path, on):
    track.log_result("table7", {"mean_r": 0.41, "n": 10}, {"mean_r": 0.45},
                     {"seed": 1}, project="proj-res")  # fmt: skip
    names, S = stored("proj-res")
    assert names == ["table7"]
    keys = set(S.get_all_metrics_for_run("proj-res", "table7"))
    assert {"mean_r_ours", "mean_r_paper", "mean_r_diff", "n"} <= keys


def test_log_result_failure_is_a_warning(on, monkeypatch):
    import trackio

    monkeypatch.setattr(trackio, "init", lambda *a, **k: 1 / 0)
    with pytest.warns(UserWarning):
        track.log_result("x", {"a": 1}, project="p")
