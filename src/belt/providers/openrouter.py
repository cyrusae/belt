"""OpenRouter chat completions: build the request, read the answer.

Reading is strict about what makes an answer usable and lenient about everything else.
A response is `ok` only if it is an answer to the request that was sent, from the setup
that was asked for. Everything else is an `error`, kept with whatever came back, and the
request stays unanswered. What a model chose to say is never an error: a refusal, a
filtered answer and an answer cut off at the token limit are all `ok`, with a flag.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal

NAME = "openrouter"
URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_ENV = "OPENROUTER_API_KEY"
MODES = ("sync", "flex", "batch")
NOT_NOW = (429, 503)  # worth another try: neither was carried out
SEED = True
# Keys a lot may not set: belt reads one whole answer per request and runs no tools.
NOT_SENDABLE = ("stream", "n", "tools", "tool_choice", "functions", "model", "messages",
                "provider", "usage", "service_tier")  # fmt: skip
MAX_TOKENS_SANE = 10_000_000
BARE_PROMPT = ("it is a bare prompt, which belt sends only to a vLLM server of your own; "
               "give 'messages' here")  # fmt: skip


def headers(key: str, setup: dict) -> dict:
    return {"Authorization": f"Bearer {key}"}


def check_setup(setup: dict) -> dict:
    """Refuse a setup that cannot be sent as written; returns what to add to it."""
    if any(k in (setup.get("sampling") or {}) for k in NOT_SENDABLE):
        raise ValueError(f"'sampling' may not set any of {', '.join(NOT_SENDABLE)}.")
    return {}


def check_params(params: dict) -> None:
    """Refuse lot parameters that cannot be sent as written. Raises ValueError."""
    _check_capture(params)


def _check_capture(params: dict, most: int = 20) -> None:
    if "logprobs" in params and type(params["logprobs"]) is not bool:
        raise ValueError("'logprobs' is true or false.")
    top = params.get("top_logprobs")
    if top is not None:
        if type(top) is not int or not 0 <= top <= most:
            raise ValueError(f"'top_logprobs' is a whole number from 0 to {most}.")
        if top and not params.get("logprobs"):
            raise ValueError("'top_logprobs' needs 'logprobs': true.")


def unsendable(request_body: dict) -> str | None:
    """Why this request cannot be sent as it is, or None."""
    if "prompt" in request_body:
        return BARE_PROMPT
    return None


def max_tokens(lot_params: dict, default: int) -> int:
    return int(lot_params.get("max_tokens") or lot_params.get("max_completion_tokens") or default)


def build(setup: dict, request_body: dict, lot_params: dict, seed: int | None,
          mode: str = "sync") -> dict:  # fmt: skip
    """The JSON to send. `setup` is the setup row as a dict. `mode` flex asks for the
    cheaper, slower tier; the answer says which tier actually served it."""
    payload = {**(setup.get("sampling") or {}), **lot_params}
    for key in NOT_SENDABLE:
        payload.pop(key, None)
    payload.update(model=setup["route_model_id"], messages=request_body["messages"],
                   usage={"include": True})  # fmt: skip
    if setup.get("inference_provider"):
        # One provider, no fallback: a different provider is a different setup.
        pin = {"only": [setup["inference_provider"]], "allow_fallbacks": False}
        if setup.get("precision"):
            pin["quantizations"] = [setup["precision"]]
        payload["provider"] = pin
    if setup.get("reasoning") is not None:
        payload["reasoning"] = setup["reasoning"]
    if seed is not None:
        payload["seed"] = seed
    if mode == "flex":
        payload["service_tier"] = "flex"
    return payload


def _text(content) -> str | None:
    """Message content as text. A list of parts is joined; anything else is no text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if parts and all(isinstance(p, str) for p in parts):
            return "".join(parts)
    return None


def _count(value) -> int | None:
    if type(value) is int and 0 <= value <= MAX_TOKENS_SANE:
        return value
    return None


def _same_model(asked: str, served) -> bool:
    """OpenRouter may answer with a dated id (vendor/model-2026-01-01) and drops a variant
    suffix (vendor/model:nitro). Both are the model that was asked for. A longer name is
    not: vendor/model-mini is a different model."""
    if not isinstance(served, str):
        return True  # not stated; nothing to compare
    base, got = asked.split(":")[0].lower(), served.split(":")[0].lower()
    return got.startswith(base) and re.fullmatch(r"[-.@\d]*", got[len(base) :]) is not None


def _same_provider(pinned: str, served) -> bool:
    if not isinstance(served, str):
        return False
    squash = lambda s: "".join(c for c in s.lower() if c.isalnum())
    return squash(served) == squash(pinned)


def read(body: dict, setup: dict, price: dict | None, mode: str = "sync") -> dict:
    """Turn a 2xx JSON body into the fields of a response row.

    `cost_usd` may come back None; the caller then assumes the worst case. `flags` lists
    everything unusual, whether or not it made the response an error.
    """
    flags: list[str] = []
    out = {"status": "ok", "error": None, "response_text": None, "reasoning_text": None,
           "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
           "reasoning_tokens": None, "cost_usd": None, "cost_source": None,
           "served_by": None, "served_model": None, "service_tier": None, "flags": flags}  # fmt: skip

    def fail(reason: str) -> dict:
        out.update(status="error", error=reason)
        return out

    for key, column in (("provider", "served_by"), ("model", "served_model"),
                        ("service_tier", "service_tier")):  # fmt: skip
        if isinstance(body.get(key), str):
            out[column] = body[key][:200]

    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    out["prompt_tokens"] = _count(usage.get("prompt_tokens"))
    out["completion_tokens"] = _count(usage.get("completion_tokens"))
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        out["reasoning_tokens"] = _count(details.get("reasoning_tokens"))
    if not usage:
        flags.append("no_usage")
    elif out["prompt_tokens"] is None or out["completion_tokens"] is None:
        flags.append("bad_usage")
    reported = usage.get("cost")
    if isinstance(reported, (int, float)) and not isinstance(reported, bool) \
            and math.isfinite(reported) and reported >= 0:  # fmt: skip
        out.update(cost_usd=Decimal(str(reported)), cost_source="reported")
    else:
        if reported is not None:
            flags.append("bad_cost")
        if price and out["prompt_tokens"] is not None and out["completion_tokens"] is not None:
            out.update(cost_source="estimated from tokens",
                       cost_usd=out["prompt_tokens"] * price["prompt_usd"]
                       + out["completion_tokens"] * price["completion_usd"])  # fmt: skip

    if body.get("error"):
        # OpenRouter sends some refusals as a 200 with only an error in it (a rate limit
        # upstream, for one). With no choices and no usage, nothing ran and nothing is owed.
        code = body["error"].get("code") if isinstance(body["error"], dict) else None
        if type(code) is int and 400 <= code < 600 and not usage and "choices" not in body:
            out["refused"] = code
        return fail(f"error in the body of a successful answer: {str(body['error'])[:300]}")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return fail("the answer has no choices in it")
    if len(choices) > 1:
        flags.append("more_than_one_choice")
    choice = choices[0]
    if choice.get("error"):
        return fail(f"the provider reported an error: {str(choice['error'])[:300]}")
    message = choice.get("message")
    if not isinstance(message, dict):
        return fail("the answer has no message in it")
    finish = choice.get("finish_reason")
    out["finish_reason"] = finish[:60] if isinstance(finish, str) else None
    if out["finish_reason"] == "error":
        return fail("the provider stopped with finish_reason 'error'")

    # Log probabilities and token ids, where the request asked for them and the route gave
    # them. Kept in columns of their own; the runner takes them out of the stored raw answer.
    given = choice.get("logprobs")
    if isinstance(given, dict) and isinstance(given.get("content"), list) and given["content"]:
        out["logprobs"] = given["content"]
    ids = choice.get("token_ids")
    if isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < 2**31 for i in ids):
        out["token_ids"] = ids
    ids = body.get("prompt_token_ids")
    if isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < 2**31 for i in ids):
        out["prompt_token_ids"] = ids

    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        out["reasoning_text"] = reasoning
    text = _text(message.get("content"))
    out["response_text"] = text
    if message.get("tool_calls"):
        flags.append("tool_calls")

    if not _same_model(setup["route_model_id"], body.get("model")):
        return fail(f"answered by model {out['served_model']!r}, not {setup['route_model_id']!r}")
    pin = setup.get("inference_provider")
    if pin and mode == "batch" and body.get("provider") is None:
        flags.append("provider_not_stated")  # the pin was sent with the batch itself
    elif pin and not _same_provider(pin, body.get("provider")):
        return fail(f"served by {out['served_by']!r}, not the pinned provider {pin!r}")

    if out["finish_reason"] == "length":
        flags.append("truncated")
    if mode == "flex" and out["service_tier"] != "flex":
        # Asked for the cheap tier and did not get it: this one was billed at full price.
        flags.append("flex_not_honored")
    if text is None or not text.strip():
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            flags.append("refusal_field")  # the model's own refusal: an answer
            out["response_text"] = ""
        elif out["finish_reason"] == "content_filter":
            flags.append("content_filter")  # the route's filter: an outcome, not a fault
            out["response_text"] = text or ""
        else:
            what = "only reasoning" if out["reasoning_text"] else "nothing"
            if text is None and message.get("content") is not None:
                what = f"content of type {type(message['content']).__name__}"
            return fail(f"no answer text ({what}, finish_reason {out['finish_reason']!r})")
    return out


def input_tokens_at_most(request_body: dict) -> int:
    """An upper bound on the input tokens: one per two bytes of UTF-8, plus a little for
    each message's wrapping. English runs near one per four bytes, so this is about double."""
    messages = request_body.get("messages", []) if request_body else []
    size = sum(len(str(m.get("content") or "").encode("utf-8", "replace")) for m in messages)
    size += len(str((request_body or {}).get("prompt") or "").encode("utf-8", "replace"))
    return -(-size // 2) + 8 * len(messages) + 8


def worst_cost(price: dict, request_body: dict, limit: int, model: str = "") -> Decimal:
    """The most one request can cost: the input bound plus the whole output limit."""
    return (input_tokens_at_most(request_body) * price["prompt_usd"]
            + limit * price["completion_usd"])  # fmt: skip
