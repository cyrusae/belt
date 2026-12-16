from harness.config import Settings, find_config, load_providers


def test_finds_harness_toml_by_walking_up(tmp_path):
    (tmp_path / "harness.toml").write_text("batch_cap_usd = 2\n")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert find_config(deep) == tmp_path / "harness.toml"
    s = Settings.load(start=deep)
    assert s.root == tmp_path.resolve()
    assert s.batch_cap_usd == 2 and s.checkpoint_usd == 10
    assert s.cache_path == tmp_path.resolve() / ".harness_cache.sqlite"
    assert s.spend_path == tmp_path.resolve() / "spend.jsonl"


def test_explicit_config_path(tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "harness.toml").write_text("checkpoint_usd = 3\n")
    s = Settings.load(other / "harness.toml")
    assert s.checkpoint_usd == 3 and s.root == other.resolve()


def test_defaults_without_a_config_file(tmp_path):
    s = Settings.load(start=tmp_path)
    assert (s.batch_cap_usd, s.checkpoint_usd) == (5, 10)
    assert s.root == tmp_path.resolve()


def test_shipped_providers():
    p = load_providers()
    assert set(p) == {"openrouter", "hf", "local", "modal", "anthropic"}
    assert p["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert p["hf"].base_url == "https://router.huggingface.co/v1"
    assert p["openrouter"].supports_cost_in_response and p["openrouter"].supports_provider_pin


def test_local_base_url_from_env_with_default(monkeypatch):
    local = load_providers()["local"]
    monkeypatch.delenv("HARNESS_LOCAL_BASE_URL", raising=False)
    assert local.resolve_base_url() == "http://localhost:11434/v1"
    monkeypatch.setenv("HARNESS_LOCAL_BASE_URL", "http://box:8000/v1")
    assert local.resolve_base_url() == "http://box:8000/v1"
    assert local.resolve_api_key() == "not-needed"


def test_modal_needs_its_url(monkeypatch):
    monkeypatch.delenv("MODAL_VLLM_BASE_URL", raising=False)
    try:
        load_providers()["modal"].resolve_base_url()
    except ValueError as e:
        assert "MODAL_VLLM_BASE_URL" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_repo_can_add_a_provider(tmp_path):
    (tmp_path / "harness.toml").write_text('[providers.mine]\nbase_url = "http://x/v1"\n')
    assert "mine" in Settings.load(tmp_path / "harness.toml").providers


def test_load_env_falls_back_to_sibling_harness_env(tmp_path, monkeypatch):
    from harness.config import load_env

    for k in ("FALLBACK_ONLY_KEY", "SHARED_KEY"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "harness").mkdir()
    (tmp_path / "paper").mkdir()
    (tmp_path / "harness" / ".env").write_text("FALLBACK_ONLY_KEY=a\nSHARED_KEY=harness\n")
    (tmp_path / "paper" / ".env").write_text("SHARED_KEY=paper\n")
    load_env(tmp_path / "paper")
    import os

    assert os.environ["FALLBACK_ONLY_KEY"] == "a"
    assert os.environ["SHARED_KEY"] == "paper"  # repo root wins
    monkeypatch.delenv("FALLBACK_ONLY_KEY")
    monkeypatch.delenv("SHARED_KEY")
