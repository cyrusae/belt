"""Settings: finds harness.toml, loads providers.toml, and holds the defaults.

The repo root is the folder that contains harness.toml. The cache, spend.jsonl
and runs/ all live relative to that root.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

CONFIG_NAME = "harness.toml"


@dataclass
class Provider:
    """One inference provider, as described in providers.toml."""

    name: str
    base_url: str | None = None
    base_url_env: str | None = None
    base_url_default: str | None = None
    api_key_env: str | None = None
    api_key_optional: bool = False
    supports_cost_in_response: bool = False
    supports_provider_pin: bool = False
    supports_pricing_api: bool = False
    supports_service_tier: bool = False  # flex mode
    supports_batch_api: bool = False  # batch mode
    supports_decisions: bool = False  # DecisionRequest (POST /api/alpha/decisions)
    requires_pin: bool = False  # refuse to run without provider_pin
    pin_style: str = "body"  # "body" (OpenRouter) or "model_suffix" (HF router)
    free: bool = False
    billing: str = "tokens"  # "gpu_time" = billed per GPU second, not per token (Modal)
    default_headers: dict[str, str] = field(default_factory=dict)
    api: str = "openai"  # "openai" (chat completions) or "anthropic" (native Messages API)
    # Anthropic only: per-model USD per million tokens and capabilities (see providers.toml).
    price_table: dict[str, dict] = field(default_factory=dict)
    price_table_date: str | None = None
    batch_discount: float = 1.0  # Message Batches multiplier on every token price
    cache_write_5m_mult: float = 1.25
    cache_write_1h_mult: float = 2.0
    cache_read_mult: float = 0.1

    def api_model(self, model: str, pin: list[str] | None) -> str:
        """The model string sent to the API: HF gets 'model:provider', others the bare id."""
        if self.pin_style == "model_suffix" and pin:
            return f"{model}:{pin[0]}"
        return model

    def resolve_base_url(self, model: str | None = None, endpoints: dict | None = None) -> str:
        """Server address. A per-model entry in `endpoints` (harness.toml [modal.endpoints])
        wins over the environment variable."""
        if model and endpoints and endpoints.get(model):
            return str(endpoints[model]).rstrip("/")
        if self.base_url_env and os.environ.get(self.base_url_env):
            return os.environ[self.base_url_env]
        url = self.base_url or self.base_url_default
        if not url:
            raise ValueError(
                f"Provider '{self.name}' needs the environment variable "
                f"{self.base_url_env} to be set (its server address)."
            )
        return url.rstrip("/")

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return "not-needed"
        key = os.environ.get(self.api_key_env)
        if key:
            return key
        if self.api_key_optional or self.free:
            return "not-needed"
        raise ValueError(
            f"Provider '{self.name}' needs the key {self.api_key_env}. "
            "Put it in this repo's .env file (see harness/.env.example)."
        )


def load_providers(extra: dict | None = None) -> dict[str, Provider]:
    text = (resources.files("harness") / "providers.toml").read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    for name, values in (extra or {}).items():
        raw[name] = {**raw.get(name, {}), **values}
    return {name: Provider(name=name, **values) for name, values in raw.items()}


def find_config(start: Path | None = None) -> Path | None:
    """Walk up from `start` (default: the current folder) looking for harness.toml."""
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        candidate = folder / CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


# Built-in per-source defaults: (batch_cap_usd, checkpoint_usd). OpenRouter is real money; Modal and
# HF are hackathon credits. None means no cap (free). A repo overrides them under [spend.<source>].
DEFAULT_SOURCE_CAPS: dict[str, tuple[float | None, float | None]] = {
    "openrouter": (5.0, 10.0),
    "modal": (10.0, 25.0),
    "hf": (2.0, 5.0),
    "anthropic": (10.0, 25.0),  # API credits, not cash
    "local": (None, None),
}
SPEND_KEYS = {"batch_cap_usd", "checkpoint_usd", "budget_usd"}


@dataclass
class SourceLimits:
    """The money limits in force for one funding source (provider)."""

    source: str
    batch_cap_usd: float | None  # None: no cap
    checkpoint_usd: float | None  # None: no checkpoint
    budget_usd: float | None = None  # None: no total budget set


@dataclass
class Settings:
    root: Path
    batch_cap_usd: float = 5.0
    checkpoint_usd: float = 10.0
    concurrency: int = 8
    timeout_s: float = 120.0
    max_retries: int = 5
    circuit_breaker: int = 10
    backoff_base_s: float = 1.0
    flex_timeout_s: float = 600.0
    batch_poll_s: float = 60.0
    batch_completion_window: str = "24h"
    progress_interval_s: float = 3.0
    trackio_project: str | None = None  # Trackio project name (default: the repo folder name)
    strict_preflight: bool = False  # refuse (not just warn) when a preflight listing is unreachable
    # Optional per-token price overrides: {"model-id": {"prompt": 1e-7, "completion": 4e-7}}
    prices: dict[str, dict[str, float]] = field(default_factory=dict)
    providers: dict[str, Provider] = field(default_factory=dict)
    # [modal] table: endpoints / revisions / gpus per model id, gpu_prices_usd_per_hr, overheads.
    modal: dict = field(default_factory=dict)
    # [spend.<source>] tables: batch_cap_usd / checkpoint_usd / budget_usd per funding source.
    spend: dict[str, dict[str, float]] = field(default_factory=dict)

    def source_limits(self, source: str) -> SourceLimits:
        """Caps and budget for a funding source. Precedence: [spend.<source>], then the built-in
        default for that source. A source with no built-in default (a custom provider) uses the
        top-level `batch_cap_usd` / `checkpoint_usd` (OpenRouter's values), or none if free."""
        provider = self.providers.get(source)
        if source in DEFAULT_SOURCE_CAPS:
            cap, checkpoint = DEFAULT_SOURCE_CAPS[source]
            if source == "openrouter":  # the old top-level keys always meant OpenRouter
                cap, checkpoint = self.batch_cap_usd, self.checkpoint_usd
        elif provider is not None and provider.free:
            cap, checkpoint = None, None
        else:
            cap, checkpoint = self.batch_cap_usd, self.checkpoint_usd
        over = self.spend.get(source, {})
        return SourceLimits(
            source, over.get("batch_cap_usd", cap), over.get("checkpoint_usd", checkpoint),
            over.get("budget_usd"),
        )

    @property
    def cache_path(self) -> Path:
        return self.root / ".harness_cache.sqlite"

    @property
    def spend_path(self) -> Path:
        return self.root / "spend.jsonl"

    @classmethod
    def load(cls, config_path: Path | str | None = None, start: Path | None = None) -> Settings:
        """Load settings from an explicit harness.toml, or walk up from `start`/cwd.

        With no harness.toml anywhere, the current folder is the root and defaults apply.
        """
        path = Path(config_path).resolve() if config_path else find_config(start)
        raw: dict = {}
        if path is not None:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
            root = path.parent
        else:
            root = (start or Path.cwd()).resolve()
        provider_overrides = raw.pop("providers", {})
        prices = raw.pop("prices", {})
        modal = raw.pop("modal", {})
        spend = raw.pop("spend", {})
        for source, table in spend.items():
            bad = set(table) - SPEND_KEYS if isinstance(table, dict) else SPEND_KEYS
            if bad:
                raise ValueError(
                    f"[spend.{source}] in harness.toml: unknown or malformed keys {sorted(bad)}. "
                    f"Allowed: {sorted(SPEND_KEYS)}."
                )
        known = set(cls.__dataclass_fields__) - {"root", "prices", "providers", "modal", "spend"}
        settings = cls(
            root=root, prices=prices, modal=modal, spend=spend,
            **{k: v for k, v in raw.items() if k in known},
        )  # fmt: skip
        settings.providers = load_providers(provider_overrides)
        return settings


def load_env(root: Path) -> None:
    """Load `<root>/.env`, then `<root>/../harness/.env` as a fallback.

    Values already in the environment (or loaded from the first file) are never overridden,
    so a paper repo can share the harness's `.env` instead of copying it.
    """
    from dotenv import load_dotenv

    load_dotenv(root / ".env")
    load_dotenv(root.parent / "harness" / ".env")
