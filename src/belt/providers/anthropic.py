"""Anthropic's Messages API: build the request, read the answer.

The same rules as for OpenRouter. A response is `ok` only if it answers the request that
was sent, from the model that was asked for; what the model chose to say is never an
error. Three things differ:

- Anthropic reports tokens, not money. The cost is worked out here from the tokens and
  the price belt has on record, and says so in `cost_source`.
- One model, never a stand-in. belt does not send `fallbacks`: an answer from another
  model would be an answer from another setup.
- The API version is part of the setup. Version 2026-10-21 rejects temperature, top_p
  and top_k on every model; 2023-06-01 still takes them on the models that accept them.
  A setup that sets any of them is sent on 2023-06-01, any other on 2026-10-21, and the
  version is stored with the setup and covered by its hash.

belt talks to the API directly and not through Anthropic's SDK, on purpose: the SDK
retries by itself, and belt has to store every try and never resend an answered request.
"""

from __future__ import annotations

import re
from decimal import Decimal

NAME = "anthropic"
URL = "https://api.anthropic.com/v1/messages"
KEY_ENV = "ANTHROPIC_API_KEY"
MODES = ("sync", "batch")
BATCH_SHARE = Decimal("0.5")  # a batch is charged at half the listed price, every kind of token
SEED = False  # the Messages API has no seed
# Worth another try: rate limited, or overloaded. Neither was carried out.
NOT_NOW = (429, 503, 529)
VERSION = "2026-10-21"
VERSION_WITH_SAMPLING = "2023-06-01"
VERSIONS = (VERSION, VERSION_WITH_SAMPLING)
SAMPLING = ("temperature", "top_p", "top_k")
# Keys a lot may not set. belt reads one whole answer per request, runs no tools, lets no
# other model answer, and sends nothing whose price it cannot bound (caching, fast mode).
NOT_SENDABLE = ("stream", "tools", "tool_choice", "model", "messages", "system", "fallbacks",
                "speed", "service_tier", "thinking", "output_config", "cache_control",
                "mcp_servers", "container", "context_management", "thread", "inference_geo",
                "betas", *SAMPLING)  # fmt: skip
MAX_TOKENS_SANE = 10_000_000
# Models priced by prompt length: above this many input tokens the whole request costs
# this many times the listed price. From Anthropic's pricing page, read 2026-12-28.
LONG_PROMPT = {"claude-haiku-5-5": (100_000, 5)}
CACHE_WRITE_AT_MOST = 2  # times the input price; belt asks for no caching


def headers(key: str, setup: dict) -> dict:
    return {"x-api-key": key, "anthropic-version": version_of(setup)}


def version_of(setup: dict) -> str:
    """The API version a setup is sent on: the one stored with it, else by its sampling."""
    stored = str(setup.get("backend") or "")
    for version in VERSIONS:
        if stored.endswith(version):
            return version
    return VERSION_WITH_SAMPLING if setup.get("sampling") else VERSION


def check_setup(setup: dict) -> dict:
    """Refuse a setup that cannot be sent as written. Returns what to add to the setup:
    the API version, stored as its `backend`. Raises ValueError with the reason."""
    if setup.get("inference_provider") or setup.get("precision"):
        raise ValueError("A setup sent to Anthropic directly has no inference_provider and no "
                         "precision: Anthropic is the only one serving.")  # fmt: skip
    sampling = setup.get("sampling") or {}
    extra = [k for k in sampling if k not in SAMPLING]
    if extra:
        raise ValueError(f"'sampling' for Anthropic may set only {', '.join(SAMPLING)}; "
                         f"not {', '.join(extra)}.")  # fmt: skip
    reasoning = setup.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict) or set(reasoning) - {"thinking", "effort"}:
            raise ValueError("'reasoning' for Anthropic is {\"thinking\": {...}, \"effort\": "
                             "\"low|medium|high|xhigh|max\"}, either part optional.")  # fmt: skip
        if "thinking" in reasoning and not isinstance(reasoning["thinking"], dict):
            raise ValueError("'reasoning.thinking' is an object, as the Messages API takes it.")
        if "effort" in reasoning and not isinstance(reasoning["effort"], str):
            raise ValueError("'reasoning.effort' is a word, such as \"low\".")
    version = setup.get("api_version") or (VERSION_WITH_SAMPLING if sampling else VERSION)
    if version not in VERSIONS:
        raise ValueError(f"'api_version' for Anthropic is one of {', '.join(VERSIONS)}.")
    if sampling and version == VERSION:
        raise ValueError(f"API version {VERSION} rejects {', '.join(SAMPLING)} on every model. "
                         f"Leave 'sampling' empty, or use api_version {VERSION_WITH_SAMPLING}.")  # fmt: skip
    return {"backend": f"anthropic-version {version}"}


def check_params(params: dict) -> None:
    """Refuse lot parameters that cannot be sent as written. Raises ValueError."""
    for key in ("logprobs", "top_logprobs", "return_token_ids"):
        if key in params:
            raise ValueError(f"'{key}' is not something the Messages API offers.")


def _blocks(content) -> list[dict] | str | None:
    """Message content as Anthropic takes it: text, or a list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        and set(p) <= {"type", "text"} for p in content
    ):  # fmt: skip
        return content
    return None


def unsendable(request_body: dict) -> str | None:
    """Why this request cannot be sent to Anthropic as it is, or None if it can."""
    if isinstance(request_body, dict) and "prompt" in request_body:
        return ("it is a bare prompt, which belt sends only to a vLLM server of your own; "
                "give 'messages' here")  # fmt: skip
    messages = request_body.get("messages") if isinstance(request_body, dict) else None
    if not isinstance(messages, list) or not messages:
        return "it has no messages"
    seen_other = False
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("system", "user", "assistant"):
            return f"a message has role {role!r}; Anthropic takes system, user and assistant"
        if _blocks(m.get("content")) is None:
            return "a message's content is not text (images and other parts are not built yet)"
        if role == "system" and seen_other:
            return "a system message comes after the conversation starts"
        seen_other = seen_other or role != "system"
    turns = [m for m in messages if m["role"] != "system"]
    if not turns or turns[0]["role"] != "user":
        return "the conversation does not start with a user message"
    if turns[-1]["role"] == "assistant":
        return "it ends with an assistant message, and current models reject a prefilled answer"
    return None


def build(setup: dict, request_body: dict, lot_params: dict, seed: int | None,
          mode: str = "sync") -> dict:  # fmt: skip
    """The JSON to send. Leading system messages become the `system` field. A seed is not
    sent: the Messages API has none."""
    payload = {k: v for k, v in lot_params.items() if k not in NOT_SENDABLE}
    payload.pop("max_completion_tokens", None)
    payload["max_tokens"] = int(lot_params.get("max_tokens")
                                or lot_params.get("max_completion_tokens") or 0)  # fmt: skip
    payload.update({k: v for k, v in (setup.get("sampling") or {}).items() if k in SAMPLING})
    system = [m for m in request_body["messages"] if m.get("role") == "system"]
    turns = [m for m in request_body["messages"] if m.get("role") != "system"]
    if system:
        parts = []
        for m in system:
            content = m["content"]
            parts.extend([{"type": "text", "text": content}] if isinstance(content, str)
                         else content)  # fmt: skip
        payload["system"] = parts[0]["text"] if len(parts) == 1 else parts
    payload["model"] = setup["route_model_id"]
    payload["messages"] = [{"role": m["role"], "content": m["content"]} for m in turns]
    reasoning = setup.get("reasoning") or {}
    if reasoning.get("thinking") is not None:
        payload["thinking"] = reasoning["thinking"]
    if reasoning.get("effort") is not None:
        payload["output_config"] = {"effort": reasoning["effort"]}
    return payload


def _count(value) -> int | None:
    if type(value) is int and 0 <= value <= MAX_TOKENS_SANE:
        return value
    return None


def _same_model(asked: str, served) -> bool:
    """An alias may be answered under its dated id (claude-x-20260101). A longer name is a
    different model."""
    if not isinstance(served, str):
        return False
    base, got = asked.lower(), served.lower()
    return got.startswith(base) and re.fullmatch(r"[-.@\d]*", got[len(base) :]) is not None


def _rate(model: str, input_tokens: int) -> int:
    """How many times the listed price this request pays, by the length of its prompt."""
    for name, (threshold, times) in LONG_PROMPT.items():
        if model.lower().startswith(name) and input_tokens > threshold:
            return times
    return 1


def read(body: dict, setup: dict, price: dict | None, mode: str = "sync") -> dict:
    """Turn a 2xx JSON body into the fields of a response row.

    `cost_usd` may come back None; the caller then assumes the worst case. `flags` lists
    everything unusual, whether or not it made the response an error.
    """
    flags: list[str] = []
    out = {"status": "ok", "error": None, "response_text": None, "reasoning_text": None,
           "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
           "reasoning_tokens": None, "cost_usd": None, "cost_source": None,
           "served_by": NAME, "served_model": None, "service_tier": None, "flags": flags}  # fmt: skip

    def fail(reason: str) -> dict:
        out.update(status="error", error=reason)
        return out

    if isinstance(body.get("model"), str):
        out["served_model"] = body["model"][:200]

    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    fresh, written, cached = (_count(usage.get(k)) for k in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))  # fmt: skip
    out["completion_tokens"] = _count(usage.get("output_tokens"))
    details = usage.get("output_tokens_details")
    if isinstance(details, dict):  # part of output_tokens, not on top of them
        out["reasoning_tokens"] = _count(details.get("thinking_tokens"))
    if isinstance(usage.get("service_tier"), str):
        out["service_tier"] = usage["service_tier"][:60]
    if not usage:
        flags.append("no_usage")
    elif fresh is None or out["completion_tokens"] is None:
        flags.append("bad_usage")
    else:
        # Every input token, however it was billed. belt asks for no caching, so the two
        # cache counts should be zero; if they are not, they are priced at their highest.
        out["prompt_tokens"] = fresh + (written or 0) + (cached or 0)
        if written or cached:
            flags.append("cache_tokens")
        if price:
            times = _rate(setup["route_model_id"], out["prompt_tokens"])
            share = BATCH_SHARE if mode == "batch" else 1
            out["cost_usd"] = share * times * (
                (fresh + (cached or 0) + CACHE_WRITE_AT_MOST * (written or 0)) * price["prompt_usd"]
                + out["completion_tokens"] * price["completion_usd"])  # fmt: skip
            out["cost_source"] = ("worked out from tokens at half the recorded price (batch)"
                                  if mode == "batch"
                                  else "worked out from tokens at the recorded price")  # fmt: skip
            if times > 1:
                flags.append("long_prompt_price")

    if body.get("type") == "error" or body.get("error"):
        return fail(f"error in the body of a successful answer: {str(body.get('error'))[:300]}")
    if body.get("type") != "message" or body.get("role") != "assistant":
        return fail("the answer is not an assistant message")
    content = body.get("content")
    if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
        return fail("the answer has no content list in it")
    stop = body.get("stop_reason")
    out["finish_reason"] = stop[:60] if isinstance(stop, str) else None

    texts = [b.get("text") for b in content if b.get("type") == "text"]
    if any(not isinstance(t, str) for t in texts):
        return fail("a text block in the answer has no text")
    text = "".join(texts) if texts else None
    out["response_text"] = text
    thinking = "".join(b["thinking"] for b in content
                       if b.get("type") == "thinking" and isinstance(b.get("thinking"), str))  # fmt: skip
    if thinking:
        out["reasoning_text"] = thinking
    kinds = {b.get("type") for b in content}
    if "fallback" in kinds:
        return fail("another model answered in place of the one asked for")
    if kinds & {"tool_use", "server_tool_use"}:
        flags.append("tool_calls")
    if "redacted_thinking" in kinds:
        flags.append("redacted_thinking")

    if not _same_model(setup["route_model_id"], body.get("model")):
        return fail(f"answered by model {out['served_model']!r}, not {setup['route_model_id']!r}")

    if out["finish_reason"] == "max_tokens":
        flags.append("truncated")
    if out["finish_reason"] == "refusal":
        flags.append("refusal")  # declined by the model or its safeguards: an outcome
        out["response_text"] = text or ""
    elif out["finish_reason"] in ("pause_turn", "tool_use", "schema_enforcement_failed"):
        return fail(f"stopped with stop_reason {out['finish_reason']!r}, which is not an answer")
    elif text is None or not text.strip():
        what = "only thinking" if "thinking" in kinds or "redacted_thinking" in kinds \
            else "nothing"  # fmt: skip
        return fail(f"no answer text ({what}, stop_reason {out['finish_reason']!r})")
    return out


def input_tokens_at_most(request_body: dict) -> int:
    """An upper bound on the input tokens: one per two bytes of UTF-8, plus a little for
    each message's wrapping. English runs near one per three bytes on Claude's current
    tokenizer, so this is about half again too many."""
    messages = request_body.get("messages", []) if request_body else []
    size = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        size += len(str(content or "").encode("utf-8", "replace"))
    return -(-size // 2) + 8 * len(messages) + 16


def worst_cost(price: dict, request_body: dict, limit: int, model: str = "") -> Decimal:
    """The most one request can cost: the input bound plus the whole output limit, at the
    long-prompt price if the bound reaches it."""
    tokens = input_tokens_at_most(request_body)
    return _rate(model, tokens) * (tokens * price["prompt_usd"] + limit * price["completion_usd"])
