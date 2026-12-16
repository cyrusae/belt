import importlib

"""Preflight: model/provider/mode checks against real-shape listings, fully offline."""

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from harness import RefusedToRun, preflight
from harness.cli import app
from harness.config import Settings
from harness.models import Batch, Request

FIX = Path(__file__).parent / "fixtures"
runner = CliRunner()


def fx(name):
    return json.loads((FIX / name).read_text())


# Real listings (recorded 2026-11-30), keyed by the path that is asked for.
OR = {
    "/models/openai/gpt-5-nano/endpoints": fx("openrouter_endpoints_real.json"),
    "/models/openai/gpt-5-nano:batch/endpoints": fx("or_endpoints_gpt5nano_batch.json"),
    "/models/openai/gpt-4.1-nano/endpoints": fx("or_endpoints_gpt41nano.json"),
    "/models/openai/gpt-4.1-nano:batch/endpoints": fx("or_endpoints_gpt41nano_batch.json"),
    "/models/deepseek/deepseek-v4.1-flash/endpoints": fx("or_endpoints_deepseek.json"),
    "/models/deepseek/deepseek-v4.1-flash:batch/endpoints": fx("or_endpoints_deepseek_batch.json"),
}


class Listings:
    def __init__(self, down=False):
        self.paths: list[str] = []
        self.down = down
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        assert request.method == "GET"
        path = request.url.path.removeprefix("/api/v1")
        self.paths.append(path)
        if self.down:
            return httpx.Response(503)
        if request.url.host == "router.huggingface.co":
            return httpx.Response(200, json=fx("hf_models_listing.json"))
        if path in OR:
            return httpx.Response(200, json=OR[path])
        return httpx.Response(404, json={"error": {"message": "no such model"}})


def make(model, mode="sync", pin=None, provider="openrouter"):
    reqs = [Request(item_id="a", messages=[{"role": "user", "content": "hi"}])]
    return Batch(
        name="t", model=model, provider=provider, mode=mode, provider_pin=pin, requests=reqs
    )


def test_batch_ok_on_batch_capable_provider(settings):
    api = Listings()
    report = preflight(make("openai/gpt-5-nano", "batch", ["openai"]), settings, api.transport)
    assert report.ok and report.support.batch == {"openai"}


def test_batch_refused_on_provider_without_batch_endpoint(settings):
    with pytest.raises(RefusedToRun) as exc:
        preflight(make("openai/gpt-5-nano", "batch", ["azure"]), settings, Listings().transport)
    assert "has no batch endpoint on azure; batch-capable providers for this model: openai" in str(
        exc.value
    )


def test_batch_refused_when_no_variant_and_names_other_modes(settings):
    # gpt-4.1-nano:batch answers 200 with endpoints: [] (no variant); only azure serves sync.
    with pytest.raises(RefusedToRun) as exc:
        preflight(make("openai/gpt-4.1-nano", "batch", ["azure"]), settings, Listings().transport)
    msg = str(exc.value)
    assert "no batch variant at all" in msg and "mode=sync (available on: azure)" in msg
    assert "mode=flex" not in msg


def test_no_variant_suggests_flex_when_available(settings, tmp_path):
    api = Listings()
    OR["/models/openai/gpt-5-nano:batch/endpoints"], saved = (
        {"data": {"endpoints": []}},
        OR["/models/openai/gpt-5-nano:batch/endpoints"],
    )
    try:
        with pytest.raises(RefusedToRun, match=r"mode=flex \(available on: openai\)"):
            preflight(make("openai/gpt-5-nano", "batch", ["openai"]), settings, api.transport)
    finally:
        OR["/models/openai/gpt-5-nano:batch/endpoints"] = saved


def test_flex_detected_by_service_tier_and_by_tag(settings):
    api = Listings()
    assert preflight(make("openai/gpt-5-nano", "flex", ["openai"]), settings, api.transport).ok
    # deepseek: the flex row is tagged 'deepinfra/fp8/flex' with service_tier 'flex'
    assert preflight(
        make("deepseek/deepseek-v4.1-flash", "flex", ["deepinfra"]), settings, api.transport
    ).ok
    with pytest.raises(
        RefusedToRun, match="no flex endpoint on azure; flex-capable providers.*: openai"
    ):
        preflight(make("openai/gpt-5-nano", "flex", ["azure"]), settings, api.transport)


def test_flex_none_at_all_names_alternatives(settings):
    with pytest.raises(RefusedToRun) as exc:
        preflight(make("openai/gpt-4.1-nano", "flex", ["azure"]), settings, Listings().transport)
    assert "no flex endpoint at all" in str(exc.value) and "mode=sync" in str(exc.value)


def test_sync_pin_check_unchanged(settings):
    api = Listings()
    assert preflight(make("openai/gpt-4.1-nano", "sync", ["azure"]), settings, api.transport).ok
    with pytest.raises(
        RefusedToRun, match="Pinned provider.*'openai'.*Serving providers: \\['azure'\\]"
    ):
        preflight(make("openai/gpt-4.1-nano", "sync", ["openai"]), settings, api.transport)


def test_unknown_model_refused(settings):
    with pytest.raises(RefusedToRun, match="not served on openrouter at all"):
        preflight(make("nope/nothing", "sync", ["openai"]), settings, Listings().transport)


def test_hf_suffix_provider_must_serve_model(settings):
    api = Listings()
    ok = make("meta-llama/Llama-3.2-3B-Instruct", provider="hf", pin=["parasail"])
    assert preflight(ok, settings, api.transport).ok
    bad = make("meta-llama/Llama-3.2-3B-Instruct", provider="hf", pin=["novita"])
    with pytest.raises(RefusedToRun, match=r"Serving providers: \['parasail'\]"):
        preflight(bad, settings, api.transport)
    with pytest.raises(ValueError, match="sync mode only"):  # hf restriction kept
        preflight(
            make("meta-llama/Llama-3.2-3B-Instruct", "batch", ["parasail"], "hf"),
            settings,
            api.transport,
        )


def test_modal_checks_config_only_and_makes_no_call(tmp_path, monkeypatch):
    monkeypatch.delenv("MODAL_VLLM_BASE_URL", raising=False)
    (tmp_path / "harness.toml").write_text('[modal.endpoints]\n"a/b" = "https://x.modal.run/v1"\n')
    settings = Settings.load(tmp_path / "harness.toml")
    api = Listings()
    assert preflight(make("a/b", provider="modal"), settings, api.transport).ok
    with pytest.raises(RefusedToRun, match=r"no endpoint URL configured for 'c/d'.*a/b"):
        preflight(make("c/d", provider="modal"), settings, api.transport)
    assert api.paths == []


def test_unreachable_listing_warns_loudly_then_strict_refuses(settings, caplog):
    api = Listings(down=True)
    batch = make("openai/gpt-5-nano", "batch", ["openai"])
    report = preflight(batch, settings, api.transport)
    assert report.skipped and "PREFLIGHT NOT DONE" in caplog.text
    with pytest.raises(RefusedToRun, match="strict_preflight"):
        preflight(batch, settings, api.transport, strict_preflight=True)


def test_listings_are_cached_for_an_hour(settings):
    api = Listings()
    batch = make("openai/gpt-5-nano", "batch", ["openai"])
    preflight(batch, settings, api.transport)
    n = len(api.paths)
    preflight(batch, settings, api.transport)
    assert len(api.paths) == n  # second call served from the repo-local cache


def test_estimate_runs_preflight(settings):
    with pytest.raises(RefusedToRun, match="no batch endpoint on azure"):
        make("openai/gpt-5-nano", "batch", ["azure"]).estimate(settings, Listings().transport)


def test_check_cli_prints_table(tmp_path, monkeypatch):
    pf = importlib.import_module("harness.preflight")

    api = Listings()
    real = pf._get
    monkeypatch.setattr(
        pf,
        "_get",
        lambda prov, path, transport=None, allow_404=False: real(
            prov, path, api.transport, allow_404
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    (tmp_path / "harness.toml").write_text("")
    path = tmp_path / "b.jsonl"
    make("openai/gpt-5-nano", "batch", ["azure"]).to_file(path)
    out = runner.invoke(app, ["check", str(path), "--config", str(tmp_path / "harness.toml")])
    assert out.exit_code == 1
    assert "azure" in out.output and "openai" in out.output and "Preflight refused" in out.output
    make("openai/gpt-5-nano", "batch", ["openai"]).to_file(path)
    out = runner.invoke(app, ["check", str(path), "--config", str(tmp_path / "harness.toml")])
    assert out.exit_code == 0 and "OK" in out.output


def test_models_listing_marks_batch_variants_by_endpoints_field():
    # Cross-check of the real GET /models shape: `<id>:batch` rows list only /api/v1/batches.
    rows = {m["id"]: m["endpoints"] for m in fx("or_models_batch_variants.json")["data"]}
    assert rows["openai/gpt-5-nano:batch"] == ["/api/v1/batches"]
    assert "openai/gpt-4.1-nano:batch" not in rows  # gpt-4.1-nano has no batch variant
