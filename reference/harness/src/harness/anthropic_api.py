"""Native Anthropic Messages API support (provider "anthropic").

Everything specific to Anthropic lives here: turning a harness `Request` into Messages API
arguments (messages, params, reasoning), reading a Message back into the logged fields,
pricing from usage, retry rules, and the Models API check. The sync path
(`call_with_retries`) and the Message Batches path (`modes/anthropic_batch.py`) share these.

Reasoning mapping (`map_reasoning`) reproduces what OpenRouter sends Anthropic for the
`reasoning` setting, so native runs are comparable to the OpenRouter runs. See
docs/REFERENCE.md ("Anthropic provider") for the table and its uncertainty.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import anthropic

from harness.engine import MalformedResponse, RefusedToRun

MAPPING_VERSION = "openrouter-equivalent-v1"
MAX_TOKENS_DEFAULT = 1024  # the Messages API requires max_tokens; same default as the estimator
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# OpenRouter's documented effort -> budget ratios (budget_tokens models only).
BUDGET_RATIOS = {"max": 0.95, "xhigh": 0.95, "high": 0.8, "medium": 0.5, "low": 0.2, "minimal": 0.1}
REASONING_KEYS = {"effort", "enabled", "max_tokens"}
ALLOWED_PARAMS = (
    "temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "stop", "stop_sequences",
)  # fmt: skip
SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
FINISH_REASONS = {
    "end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
    "tool_use": "tool_calls", "refusal": "content_filter",
}  # fmt: skip
RETRY_AFTER_CAP_S = 600.0


class AnthropicFatal(Exception):
    """An error that will repeat for every request (bad key, no credit): stop the whole run."""

    def __init__(self, message: str, fatal_state: str):
        super().__init__(message)
        self.fatal_state = fatal_state


# --- model table -------------------------------------------------------------------------


def model_info(provider, model: str) -> dict:
    """The price/capability row for `model` from providers.toml (defaults for unknown models)."""
    row = provider.price_table.get(model) or {}
    return {
        "thinking": "adaptive", "efforts": list(EFFORTS), "can_disable": True, "sampling": True,
        **row,
    }  # fmt: skip


def check_model_id(model: str) -> None:
    if "/" in model or "." in model:
        fixed = model.split("/")[-1].replace(".", "-")
        raise RefusedToRun(
            f"'{model}' looks like an OpenRouter model id. The Anthropic API uses ids like "
            f"'{fixed}' (no vendor prefix, dashes instead of dots)."
        )


# --- request mapping ---------------------------------------------------------------------


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def to_anthropic_messages(messages: list[dict]) -> tuple[str | list | None, list[dict]]:
    """OpenAI-style messages -> (top-level `system`, Anthropic messages).

    system/developer messages are joined into `system`. Content may be a string or a list of
    Anthropic-native blocks (text, image, document, with optional cache_control); OpenAI-only
    shapes (image_url, tool roles) are refused rather than silently altered.
    """
    system_parts: list[Any] = []
    out: list[dict] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_audio", "file"):
                    raise RefusedToRun(
                        f"Message content type '{part['type']}' is OpenAI-style; give Anthropic-native "
                        "blocks (type text, image, document) for the anthropic provider."
                    )
        if role in ("system", "developer"):
            system_parts.append(content)
        elif role in ("user", "assistant"):
            out.append({"role": role, "content": content})
        else:
            raise RefusedToRun(
                f"Message role '{role}' is not supported by the anthropic provider "
                "(use system, user and assistant)."
            )
    system: str | list | None = None
    if system_parts:
        if all(isinstance(p, str) for p in system_parts):
            system = "\n\n".join(system_parts)
        else:
            system = [
                b for p in system_parts
                for b in ([{"type": "text", "text": p}] if isinstance(p, str) else p)
            ]
    return system, out


def map_params(params: dict, info: dict, model: str) -> dict:
    """Harness `params` -> Messages API arguments. Unknown params are refused by name."""
    unknown = sorted(set(params) - set(ALLOWED_PARAMS))
    if unknown:
        raise RefusedToRun(
            f"Param(s) {unknown} are not supported by the anthropic provider. Supported: "
            f"{list(ALLOWED_PARAMS)} (stop is sent as stop_sequences). The Messages API has no "
            "seed, penalties, n, logprobs or response_format."
        )
    out: dict = {}
    if not info["sampling"]:
        bad = [p for p in SAMPLING_PARAMS if p in params]
        if bad:
            raise RefusedToRun(
                f"{model} rejects sampling params ({bad}); remove them (the API returns HTTP 400)."
            )
    for name in SAMPLING_PARAMS:
        if params.get(name) is not None:
            out[name] = params[name]
    max_tokens = params.get("max_tokens", params.get("max_completion_tokens"))
    out["max_tokens"] = int(max_tokens) if max_tokens is not None else MAX_TOKENS_DEFAULT
    if "stop" in params and "stop_sequences" in params:
        raise RefusedToRun("Give either stop or stop_sequences, not both.")
    stop = params.get("stop", params.get("stop_sequences"))
    if stop:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    return out


def map_reasoning(reasoning: dict | None, info: dict, model: str, max_tokens: int) -> dict:
    """Harness `Batch.reasoning` -> {"thinking": ..., "output_config": ...} (keys only if sent).

    Mirrors OpenRouter's translation for Anthropic (see REFERENCE.md):
    - adaptive models (4.6+ and all 5.x): effort -> thinking {adaptive, display summarized} +
      output_config {effort}; "minimal" is sent as "low"; effort "none" / enabled false ->
      thinking disabled (refused for models that cannot disable it).
    - budget models (Haiku 4.5): effort -> thinking {enabled, budget_tokens} with
      budget = max(min(max_tokens * ratio, 128000), 1024), ratios 0.95 max/xhigh, 0.8 high,
      0.5 medium, 0.2 low, 0.1 minimal; reasoning.max_tokens is the budget directly (min 1024).
    - None -> nothing is sent (the model's own default).
    """
    if reasoning is None:
        return {}
    unknown = sorted(set(reasoning) - REASONING_KEYS)
    if unknown:
        raise RefusedToRun(
            f"Unsupported reasoning key(s) {unknown} for the anthropic provider. Supported: "
            f"{sorted(REASONING_KEYS)}."
        )
    effort, enabled, budget = reasoning.get("effort"), reasoning.get("enabled"), reasoning.get("max_tokens")
    levels = {*EFFORTS, "minimal"}
    if effort is not None and effort != "none" and effort not in levels:
        raise RefusedToRun(
            f"Unknown reasoning effort '{effort}'. Use one of {[*EFFORTS, 'minimal', 'none']}."
        )
    if effort == "minimal":
        effort = "low"  # OpenRouter sends minimal as low for Claude
    if effort in EFFORTS and effort not in info["efforts"]:
        raise RefusedToRun(
            f"{model} does not accept effort '{effort}' (it accepts {info['efforts']}). "
            "The harness does not guess a substitute."
        )
    if effort == "none" or enabled is False:
        if not info["can_disable"]:
            raise RefusedToRun(
                f"{model} cannot run with thinking disabled (reasoning is mandatory; the API "
                "returns HTTP 400). Use a low effort instead."
            )
        out: dict = {"thinking": {"type": "disabled"}}
        if effort in EFFORTS:  # OpenRouter still forwards the effort when thinking is disabled
            out["output_config"] = {"effort": effort}
        return out
    if info["thinking"] == "adaptive":
        if budget is not None:
            raise RefusedToRun(
                f"reasoning.max_tokens (a token budget) has no exact equivalent on {model}, which "
                "uses adaptive thinking with an effort level. Use reasoning={'effort': ...}."
            )
        out = {"thinking": {"type": "adaptive", "display": "summarized"}}
        if effort in EFFORTS:
            out["output_config"] = {"effort": effort}
        return out
    # budget_tokens models
    if budget is None:
        ratio = BUDGET_RATIOS[effort or "medium"]
        budget = max(min(int(max_tokens * ratio), 128000), 1024)
    else:
        budget = max(int(budget), 1024)
    if max_tokens <= budget:
        raise RefusedToRun(
            f"max_tokens ({max_tokens}) must be strictly higher than the reasoning budget "
            f"({budget}) for {model}; raise max_tokens."
        )
    return {"thinking": {"type": "enabled", "budget_tokens": budget}}


def build_kwargs(batch, provider, req) -> dict:
    """Complete `messages.create` arguments for one request (also the batch `params`)."""
    check_model_id(batch.model)
    info = model_info(provider, batch.model)
    system, messages = to_anthropic_messages(req.messages)
    kwargs: dict = {"model": batch.model, **map_params(req.params, info, batch.model)}
    kwargs["messages"] = messages
    if system is not None:
        kwargs["system"] = system
    kwargs.update(map_reasoning(batch.reasoning, info, batch.model, kwargs["max_tokens"]))
    return kwargs


def validate_batch(batch, provider) -> dict:
    """Refuse a batch the Messages API cannot take, before any call. Returns the mapping record."""
    check_model_id(batch.model)
    if not batch.requests:
        return mapping_record(batch, provider, None)
    kwargs = None
    for req in batch.requests:  # every request: params and budgets can differ per request
        kwargs = build_kwargs(batch, provider, req)
    return mapping_record(batch, provider, kwargs)


def mapping_record(batch, provider, kwargs: dict | None) -> dict:
    """What goes into manifest.json under extra.anthropic (the reasoning mapping that was used)."""
    sent = {k: kwargs[k] for k in ("thinking", "output_config") if kwargs and k in kwargs}
    return {
        "mapping_version": MAPPING_VERSION,
        "reasoning_setting": batch.reasoning,
        "sent_for_last_request": sent,
        "thinking_mode": model_info(provider, batch.model)["thinking"],
        "price_table_date": provider.price_table_date,
        "batch_discount": provider.batch_discount if batch.mode == "batch" else 1.0,
        "served_models": [],
    }


# --- reading a response ------------------------------------------------------------------


def _g(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else default


def cost_from_usage(usage: dict, provider, model: str, prices: dict | None, batch: bool):
    """USD from usage x price table (x batch discount). None when the model has no price."""
    row = provider.price_table.get(model)
    if row:
        inp, out = float(row["input"]), float(row["output"])
        total_in = (
            (usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
        )
        if row.get("long_threshold") and total_in > row["long_threshold"]:
            inp, out = float(row["long_input"]), float(row["long_output"])
        per = 1e-6
    elif prices:  # a [prices] override in harness.toml (per token)
        inp, out, per = prices["prompt"], prices["completion"], 1.0
    else:
        return None
    cc = usage.get("cache_creation") or {}
    w5, w1 = cc.get("ephemeral_5m_input_tokens"), cc.get("ephemeral_1h_input_tokens")
    if w5 is None and w1 is None:
        w5, w1 = usage.get("cache_creation_input_tokens") or 0, 0
    cost = (
        (usage.get("input_tokens") or 0) * inp
        + (usage.get("cache_read_input_tokens") or 0) * inp * provider.cache_read_mult
        + (w5 or 0) * inp * provider.cache_write_5m_mult
        + (w1 or 0) * inp * provider.cache_write_1h_mult
        + (usage.get("output_tokens") or 0) * out
    ) * per
    return cost * (provider.batch_discount if batch else 1.0)


def read_message(body, provider, model: str, prices: dict | None = None, batch: bool = False) -> dict:
    """A Messages API response (dict) -> the fields logged in calls.jsonl.

    Thinking blocks go to `reasoning_content` (text), `reasoning_details` (OpenRouter-style
    entries, signatures kept so the thinking could be replayed) and `reasoning_kind`.
    """
    if not isinstance(body, dict) or body.get("type") != "message" or "content" not in body:
        raise MalformedResponse("response was not a Messages API message")
    info = model_info(provider, model)
    # Adaptive-thinking models return a summary of their thinking; budget models the full text.
    kind_type, text_key = (
        ("reasoning.summary", "summary") if info["thinking"] == "adaptive" else ("reasoning.text", "text")
    )
    texts, thoughts, details = [], [], []
    for block in body.get("content") or []:
        btype = _g(block, "type")
        if btype == "text":
            texts.append(block.get("text") or "")
        elif btype == "thinking":
            thoughts.append(block.get("thinking") or "")
            details.append({
                "type": kind_type, text_key: block.get("thinking") or "",
                "signature": block.get("signature"), "format": "anthropic-claude-v1",
                "index": len(details),
            })  # fmt: skip
        elif btype == "redacted_thinking":
            details.append({
                "type": "reasoning.encrypted", "data": block.get("data"),
                "format": "anthropic-claude-v1", "index": len(details),
            })  # fmt: skip
    thinking_text = "".join(t for t in thoughts if t) or None
    if thinking_text:
        kind = "summary" if kind_type == "reasoning.summary" else "raw"
    else:
        kind = "encrypted_only" if any(d["type"] == "reasoning.encrypted" for d in details) else "none"
    usage = _g(body, "usage", {}) or {}
    thinking_tokens = _g(usage.get("output_tokens_details"), "thinking_tokens")
    if thinking_tokens is None and not details:
        thinking_tokens = 0  # no thinking blocks at all
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_write = usage.get("cache_creation_input_tokens") or 0
    prompt_tokens = (usage.get("input_tokens") or 0) + cache_read + cache_write
    cost = cost_from_usage(usage, provider, model, prices, batch)
    stop = body.get("stop_reason")
    return {
        "served_by": "Anthropic",
        "served_model": body.get("model"),
        "service_tier": "batch" if batch else usage.get("service_tier"),
        "response_text": "".join(texts),
        "reasoning_content": thinking_text,
        "reasoning_details": details or None,
        "reasoning_kind": kind,
        "reasoning_tokens": thinking_tokens,
        "reasoning_tokens_source": "reported" if thinking_tokens is not None else None,
        "prompt_tokens": prompt_tokens if usage else None,
        "completion_tokens": usage.get("output_tokens") if usage else None,
        "finish_reason": FINISH_REASONS.get(stop, stop),
        "cost_usd": cost,
        "cost_source": "estimated_from_usage" if cost is not None else None,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "stop_reason": stop,
    }


def note_served(ctx, served_model) -> None:
    """Log the exact model id the API served, and warn once if it is not the requested one."""
    info = ctx.record.manifest_extra.setdefault("anthropic", {})
    served = info.setdefault("served_models", [])
    if served_model and served_model not in served:
        served.append(served_model)
    if served_model and served_model != ctx.batch.model:
        ctx.warn_once(
            "served_model_differs",
            f"Requested '{ctx.batch.model}' but the API served '{served_model}' "
            "(an alias resolved to a dated snapshot, or the model was redirected).",
        )


# --- sync call with retries --------------------------------------------------------------


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429, 529) or exc.status_code >= 500
    return isinstance(exc, anthropic.APIConnectionError | MalformedResponse)


def retry_after_s(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    value = resp.headers.get("retry-after") if resp is not None else None
    try:
        return min(float(value), RETRY_AFTER_CAP_S) if value is not None else None
    except ValueError:
        return None


def _fatal(exc: Exception) -> AnthropicFatal | None:
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return AnthropicFatal(f"{type(exc).__name__}: {exc}", "aborted_auth_error")
    if isinstance(exc, anthropic.BadRequestError) and "credit balance" in str(exc).lower():
        return AnthropicFatal(f"{type(exc).__name__}: {exc}", "aborted_no_credit")
    return None


def _error_body(response):
    try:
        return response.json()
    except ValueError:
        return response.text


async def call_with_retries(ctx, req) -> tuple[dict, int]:
    """One Messages call, retried on 408/409/429/5xx/529 and connection errors.

    A `retry-after` header is honoured (never retried sooner than it says). The raw JSON body of
    every attempt, errors included, goes to responses.jsonl. Returns (fields, attempts).
    """
    kwargs = build_kwargs(ctx.batch, ctx.provider, req)
    if req.seed is not None:
        ctx.warn_once("seed_ignored", "The Messages API has no seed parameter; request seeds are not sent.")
    if "max_tokens" not in req.params and "max_completion_tokens" not in req.params:
        ctx.warn_once(
            "max_tokens_default",
            f"A request set no max_tokens; the Messages API requires one, so {MAX_TOKENS_DEFAULT} was sent.",
        )
    # The current SDK has no temperature/top_p/top_k arguments (removed on newer models); models
    # that still accept them get them through extra_body, exactly as batch params carry them.
    sampling = {k: kwargs.pop(k) for k in SAMPLING_PARAMS if k in kwargs}
    if sampling:
        kwargs["extra_body"] = sampling
    key = ctx.hash_of(req)
    attempt = 0
    while True:
        try:
            raw = await ctx.client.messages.with_raw_response.create(**kwargs)
            body = raw.http_response.json()
            ctx.record.log_response(key, attempt + 1, raw.http_response.status_code, body)
            result = read_message(body, ctx.provider, ctx.batch.model, ctx.prices)
            note_served(ctx, result["served_model"])
            return result, attempt + 1
        except Exception as exc:
            if isinstance(exc, anthropic.APIStatusError):
                ctx.record.log_response(key, attempt + 1, exc.status_code, _error_body(exc.response))
            fatal = _fatal(exc)
            if fatal is not None:
                fatal.attempts = attempt + 1  # type: ignore[attr-defined]
                raise fatal from exc
            if not is_retryable(exc) or attempt >= ctx.max_retries:
                exc.attempts = attempt + 1  # type: ignore[attr-defined]
                raise
            delay = ctx.settings.backoff_base_s * (2**attempt) * (0.5 + random.random() / 2)
            await asyncio.sleep(max(delay, retry_after_s(exc) or 0.0))
            attempt += 1


# --- Models API (preflight) --------------------------------------------------------------


def model_exists(provider, model: str, transport=None) -> dict:
    """GET /v1/models/<id> (free). {"found": bool, "display_name", "max_tokens"}.

    Raises ValueError on anything but 200/404 (no key, bad key, network) so the preflight can
    skip with a warning instead of refusing.
    """
    key = provider.resolve_api_key()  # ValueError when ANTHROPIC_API_KEY is missing
    http = anthropic.DefaultHttpxClient(transport=transport) if transport else None
    client = anthropic.Anthropic(
        api_key=key, base_url=provider.resolve_base_url(), max_retries=1, timeout=30, http_client=http
    )
    try:
        info = client.models.retrieve(model)
        return {
            "found": True, "id": info.id, "display_name": info.display_name,
            "max_tokens": getattr(info, "max_tokens", None),
        }
    except anthropic.NotFoundError:
        return {"found": False}
    except anthropic.APIError as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        client.close()
