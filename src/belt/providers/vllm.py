"""A vLLM server the researcher runs or rents: build the request, read the answer.

vLLM speaks the same chat format as OpenRouter, so reading is shared. What differs:

- There is no price per request. The hardware costs by the hour whatever is sent, so a
  response's cost is zero and says why; a plan bounds such a lot by requests and output
  tokens, and an hourly rate is shown as advice only.
- Nothing vouches for what is loaded. The setup has to state the precision and the vLLM
  version, and belt checks what the server says before each run (belt.endpoints).
- The address comes from an endpoint a person registered, never from the lot.
- A request may be a bare prompt in place of a conversation: text sent as it is, with no
  chat template, for a base model to continue. It goes to the server's completions door.
  The answer is the continuation alone; the prompt is not repeated in it.
"""

from __future__ import annotations

import re
from decimal import Decimal

from belt.providers import openrouter

NAME = "vllm"
# Where the server runs is part of the route, and so of the setup.
NAMES = ("runpod_vllm", "modal_vllm", "kaggle_vllm", "home_vllm")
OWN_HARDWARE = True
URL = None  # from the registered endpoint
PATH = "/v1/chat/completions"
PROMPT_PATH = "/v1/completions"
KEY_ENV = "VLLM_API_KEY"
MODES = ("sync",)
NOT_NOW = (429, 503)
SEED = True
# Keys a lot may not set. A lot may ask for `logprobs`, `top_logprobs` and
# `return_token_ids`, which belt stores. `return_tokens_as_token_ids` is refused: it
# rewrites every token as "token_id:N", and the ids are better asked for outright.
NOT_SENDABLE = ("stream", "n", "tools", "tool_choice", "functions", "model", "messages",
                "chat_template_kwargs", "chat_template", "return_tokens_as_token_ids",
                "prompt_logprobs", "logprob_token_ids", "echo", "service_tier", "usage",
                "provider")  # fmt: skip
FREE = {"prompt_usd": Decimal(0), "completion_usd": Decimal(0)}
NO_CHARGE = "own hardware: no charge per request"


def headers(key: str, setup: dict) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def check_setup(setup: dict) -> dict:
    """Refuse a setup that does not pin what is served. Returns what to store with it."""
    if setup.get("inference_provider"):
        raise ValueError("A setup served by your own vLLM has no inference_provider: the "
                         "api_provider already says where it runs.")  # fmt: skip
    capture = ("logprobs", "top_logprobs", "return_token_ids")  # asked for per lot
    if any(k in (setup.get("sampling") or {}) for k in (*NOT_SENDABLE, *capture)):
        raise ValueError(f"'sampling' may not set any of {', '.join((*NOT_SENDABLE, *capture))}.")
    precision, backend = setup.get("precision"), setup.get("backend")
    if not isinstance(precision, str) or not precision:
        raise ValueError("A setup served by your own vLLM must state 'precision' (bf16, fp8, "
                         "awq-int4 ...): a different precision is a different model.")  # fmt: skip
    if not isinstance(backend, str) or not re.fullmatch(r"vllm \d+(\.\d+)+\S*", backend):
        raise ValueError("A setup served by your own vLLM must state 'backend' as "
                         "\"vllm <version>\", for example \"vllm 0.31.0\". belt checks it "
                         "against the server before each run.")  # fmt: skip
    reasoning = setup.get("reasoning")
    if reasoning is not None and (not isinstance(reasoning, dict) or set(reasoning) != {"thinking"}
                                  or type(reasoning["thinking"]) is not bool):  # fmt: skip
        raise ValueError("'reasoning' for vLLM is {\"thinking\": true} or {\"thinking\": false}; "
                         "leave it out for a model with no thinking switch.")  # fmt: skip
    revision = setup.get("weights_revision")
    if revision is not None and (not isinstance(revision, str) or not 0 < len(revision) <= 200):
        raise ValueError("'weights_revision' is text, such as a Hugging Face commit.")
    return {"backend": backend, **({"weights_revision": revision} if revision else {})}


def check_params(params: dict) -> None:
    """Refuse lot parameters that cannot be sent as written. Raises ValueError."""
    openrouter._check_capture(params)
    if "return_token_ids" in params and type(params["return_token_ids"]) is not bool:
        raise ValueError("'return_token_ids' is true or false.")


def unsendable(request_body: dict) -> str | None:
    return None


def path(request_body: dict) -> str:
    return PROMPT_PATH if "prompt" in request_body else PATH


# Not built for a bare prompt yet: the completions door answers these in another shape.
NOT_WITH_PROMPT = ("logprobs", "top_logprobs", "return_token_ids")


def build(setup: dict, request_body: dict, lot_params: dict, seed: int | None,
          mode: str = "sync") -> dict:  # fmt: skip
    payload = {**(setup.get("sampling") or {}), **lot_params}
    for key in NOT_SENDABLE:
        payload.pop(key, None)
    payload["model"] = setup["route_model_id"]
    bare = "prompt" in request_body
    if bare:
        payload["prompt"] = request_body["prompt"]
    else:
        payload["messages"] = request_body["messages"]
    reasoning = setup.get("reasoning")
    if not bare and isinstance(reasoning, dict) and "thinking" in reasoning:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(reasoning["thinking"])}
    if seed is not None:
        payload["seed"] = seed
    return payload


def read(body: dict, setup: dict, price: dict | None, mode: str = "sync") -> dict:
    """As for OpenRouter, with three differences: the server must name exactly the model
    asked for, the cost is zero, and thinking left inside the answer is flagged. The answer
    to a bare prompt carries its text as `text`; it is read as the same thing."""
    choices = body.get("choices")
    if (body.get("object") == "text_completion" and isinstance(choices, list) and choices
            and all(isinstance(c, dict) for c in choices)):  # fmt: skip
        body = {**body, "choices": [{**c, "message": {"role": "assistant", "content": c.get("text")}}
                                    for c in choices]}  # fmt: skip
    out = openrouter.read({k: v for k, v in body.items() if k != "provider"},
                          {**setup, "inference_provider": None}, None, "sync")  # fmt: skip
    out["served_by"] = setup.get("api_provider")
    counted = out["prompt_tokens"] is not None and out["completion_tokens"] is not None
    # With no usage the caller assumes the whole output limit was produced.
    out.update(cost_usd=Decimal(0) if counted else None,
               cost_source=NO_CHARGE if counted else None)  # fmt: skip
    if out["status"] == "ok" and body.get("model") != setup["route_model_id"]:
        out.update(status="error",
                   error=f"answered by model {body.get('model')!r}, not "
                         f"{setup['route_model_id']!r}")  # fmt: skip
    if out["status"] == "ok" and "<think>" in (out["response_text"] or "")[:40]:
        out["flags"].append("thinking_inside_the_answer")  # the server has no reasoning parser
    return out


input_tokens_at_most = openrouter.input_tokens_at_most


def worst_cost(price: dict, request_body: dict, limit: int, model: str = "") -> Decimal:
    return Decimal(0)
