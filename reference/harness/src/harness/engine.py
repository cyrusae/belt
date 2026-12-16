"""Pieces every execution mode shares: log rows, cost reading, retries, spend bookkeeping."""

from __future__ import annotations

import asyncio
import logging
import platform
import random
import re
import subprocess
from importlib import metadata
from pathlib import Path

import openai

from harness.cache import request_hash
from harness.models import DecisionRequest, Request
from harness.spend import RunRollup, now_iso, spend_since_last_approval

log = logging.getLogger("harness")

CALL_FIELDS = [
    "batch", "model", "provider", "served_by", "platform", "condition", "item_id", "run", "seed",
    "temperature", "params", "reasoning_setting", "reasoning_tokens", "reasoning_content",
    "reasoning_details", "reasoning_kind", "reasoning_tokens_source", "prompt_tokens", "completion_tokens", "response_text", "finish_reason", "cost_usd",
    "cost_source", "latency_ms", "timestamp_start", "timestamp_end", "status", "error",
    "request_hash", "harness_version", "git_commit", "service_tier", "provider_pin",
    "decision_answers", "served_model",
]  # fmt: skip



# Chat-completion kwargs the openai client accepts directly; anything else goes in extra_body.
OPENAI_NATIVE_PARAMS = frozenset({
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "n",
    "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs",
    "response_format", "seed", "tools", "tool_choice", "parallel_tool_calls", "user",
    "service_tier", "reasoning_effort", "metadata", "store", "modalities", "prediction",
})

class RefusedToRun(Exception):
    """The batch was not started because it needs a human's OK first."""


class MalformedResponse(Exception):
    """The server answered 200 but the body was not a usable chat completion."""


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, cwd=root,
            capture_output=True, text=True, timeout=10,
        )  # fmt: skip
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def harness_version() -> str | None:
    try:
        return metadata.version("harness")
    except metadata.PackageNotFoundError:
        return None


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return isinstance(
        exc, openai.APIConnectionError | openai.APIResponseValidationError | MalformedResponse
    )


def _extra(obj) -> dict:
    return getattr(obj, "model_extra", None) or {}


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_think(text: str | None) -> tuple[str | None, str | None]:
    """Split inline `<think>...</think>` blocks off a reply: (reasoning, answer), or (None, text).

    Handles a reply that begins with or contains complete blocks, and the common vLLM/Qwen3
    case where the chat template already opened the tag so only `...</think>answer` comes back.
    A reply that opens `<think>` and never closes it (cut off by max_tokens) is all reasoning.
    """
    if not isinstance(text, str):
        return None, text
    blocks = THINK_BLOCK.findall(text)
    if blocks:
        rest = THINK_BLOCK.sub("", text).strip()
        return "\n".join(b.strip() for b in blocks), rest
    stripped = text.lstrip()
    if stripped.startswith("<think>") and "</think>" not in text:  # cut off mid-thought
        return stripped.removeprefix("<think>").strip(), ""
    if "</think>" in text and "<think>" not in text:
        head, _, rest = text.partition("</think>")
        return head.strip(), rest.strip()
    return None, text


def reasoning_from_details(details) -> tuple[str | None, str]:
    """(text, kind) from OpenRouter's `reasoning_details` list.

    Entries are `reasoning.text` (`text`), `reasoning.summary` (`summary`) and
    `reasoning.encrypted` (`data`, opaque). kind is raw | summary | encrypted_only | none.
    """
    if not isinstance(details, list):
        return None, "none"
    parts, kinds = [], set()
    for d in details:
        if not isinstance(d, dict):
            continue
        kind = d.get("type")
        if kind == "reasoning.text" and d.get("text"):
            parts.append(d["text"])
            kinds.add("raw")
        elif kind == "reasoning.summary" and d.get("summary"):
            parts.append(d["summary"])
            kinds.add("summary")
        elif kind == "reasoning.encrypted":
            kinds.add("encrypted_only")
    text = "".join(parts) or None
    if text:
        return text, "raw" if "raw" in kinds else "summary"
    return None, "encrypted_only" if "encrypted_only" in kinds else "none"


def _reasoning_fields(message: dict, reasoning_tokens, completion_tokens, split_think_tags) -> dict:
    """reasoning_content / details / kind / token source, from one response message (a dict)."""
    details = message.get("reasoning_details") or None
    text = message.get("reasoning") or message.get("reasoning_content") or None
    d_text, d_kind = reasoning_from_details(details)
    content = message.get("content")
    if text:
        kind = d_kind if d_kind in ("raw", "summary") else "raw"
    elif d_text:
        text, kind = d_text, d_kind
    else:
        kind = d_kind
    source = "reported" if reasoning_tokens is not None else None
    if not text and split_think_tags:
        think, rest = split_think(content)
        if think:
            text, kind, content = think, "raw", rest
            if not reasoning_tokens:  # the server did not count them: estimate from character share
                total = len(think) + len(rest or "")
                if completion_tokens:
                    reasoning_tokens = round(completion_tokens * len(think) / total)
                else:
                    reasoning_tokens = round(len(think) / 4)
                source = "estimated"
    return {
        "response_text": content, "reasoning_content": text, "reasoning_details": details,
        "reasoning_kind": kind, "reasoning_tokens": reasoning_tokens,
        "reasoning_tokens_source": source,
    }  # fmt: skip


def read_body(body, prices: dict | None, split_think_tags: bool = False) -> dict:
    """Leniently pull the logged fields out of a raw chat-completion body (a dict).

    Deliberately no schema validation: OpenRouter returns values the openai SDK's enums do not
    know (e.g. `service_tier: "batch"`), and one unknown value must never throw away a paid
    answer. Anything missing becomes None; `service_tier` is kept exactly as received.
    `split_think_tags` moves an inline `<think>` block out of the reply (Modal/vLLM fallback).
    """
    body = _d(body)
    choices = body.get("choices")
    if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise MalformedResponse("response had no choices")
    choice = choices[0]
    message = _d(choice.get("message"))
    usage = _d(body.get("usage"))
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    details = _d(usage.get("completion_tokens_details"))
    reported = usage.get("cost")
    if reported is not None:
        cost, source = float(reported), "reported"
    elif prices is not None and prompt_tokens is not None and completion_tokens is not None:
        cost = prompt_tokens * prices["prompt"] + completion_tokens * prices["completion"]
        source = "estimated"
    else:
        cost, source = None, None
    return {
        "served_by": body.get("provider"),
        "service_tier": body.get("service_tier"),
        **_reasoning_fields(
            message, details.get("reasoning_tokens"), completion_tokens, split_think_tags
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": choice.get("finish_reason"),
        "cost_usd": cost,
        "cost_source": source,
    }


def decisions_url(base_url: str) -> str:
    """`https://openrouter.ai/api/v1` -> `https://openrouter.ai/api/alpha/decisions`."""
    root = base_url.rstrip("/")
    root = root.removesuffix("/v1")
    return f"{root}/alpha/decisions"


def read_decision_body(body, prices: dict | None) -> dict:
    """Pull the logged fields out of a /api/alpha/decisions response (a dict).

    `usage.cost` is used when present (`reported`); otherwise input_tokens x the listed prompt
    price plus output_tokens x the completion price (`estimated`).
    """
    body = _d(body)
    answers = body.get("answers")
    if not isinstance(answers, dict) or not answers:
        raise MalformedResponse("response had no answers")
    usage = _d(body.get("usage"))
    in_tok, out_tok = usage.get("input_tokens"), usage.get("output_tokens")
    reported = usage.get("cost")
    if reported is not None:
        cost, source = float(reported), "reported"
    elif prices is not None and in_tok is not None:
        cost = in_tok * prices["prompt"] + (out_tok or 0) * prices["completion"]
        source = "estimated"
    else:
        cost, source = None, None
    return {
        "served_by": body.get("provider"),
        "served_model": body.get("model"),
        "decision_answers": answers,
        "response_text": None,
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "cost_usd": cost,
        "cost_source": source,
    }


def _error_body(response):
    try:
        return response.json()
    except ValueError:
        return response.text


def split_think_enabled(batch) -> bool:
    """`Batch.split_think_tags`, defaulting to True for provider modal/local, else False."""
    flag = getattr(batch, "split_think_tags", None)
    return flag if flag is not None else batch.provider in ("modal", "local")


class RunContext:
    """Everything one batch run needs, shared by the mode that executes it."""

    def __init__(self, batch, settings, provider, record, cache, client, prices, est, timeout_s):
        self.batch, self.settings, self.provider = batch, settings, provider
        self.record, self.cache, self.client, self.prices = record, cache, client, prices
        self.est = est
        self.api_model = provider.api_model(batch.model, batch.provider_pin)
        self.timeout_s = timeout_s
        self.concurrency = batch.concurrency or settings.concurrency
        self.max_retries = settings.max_retries if batch.max_retries is None else batch.max_retries
        self.breaker = batch.circuit_breaker or settings.circuit_breaker
        self.consecutive_failures = 0
        self.stop: str | None = None  # a state name once the batch must stop early
        self.source = batch.provider
        self.checkpoint_usd = settings.source_limits(self.source).checkpoint_usd
        self.since_approval = spend_since_last_approval(settings.spend_path, self.source)
        # One cumulative ledger row per run folder, appended every ~50 paid calls / $0.50 and at
        # the end (runner.py flushes it); a crash between flushes is reconciled from calls.jsonl.
        self.rollup = RunRollup(
            settings.spend_path, record.dir, batch.name, batch.model, batch.provider,
            resume=record.resumed,
        )  # fmt: skip
        self.git_commit = git_commit(settings.root)
        self.version = harness_version()
        self.worst_per_item = est.worst_usd / est.n_to_run if est.n_to_run else 0.0
        self.remaining = est.n_to_run
        self.offline = False  # True: batch-collect --offline, no network at all
        self.split_think_tags = split_think_enabled(batch)
        self.reasoning_unsaved = 0  # ok rows with reasoning_tokens > 0 but no saved text

    def warn_once(self, key: str, message: str) -> None:
        warnings = self.record.manifest_extra.setdefault("warnings", {})
        if key not in warnings:
            warnings[key] = message
            log.warning(message)

    def base_row(self, req: Request, key: str) -> dict:
        row = dict.fromkeys(CALL_FIELDS)
        is_dec = isinstance(req, DecisionRequest)
        row.update(
            batch=self.batch.name, model=self.batch.model, provider=self.batch.provider,
            platform=platform.platform(), condition=req.condition, item_id=req.item_id,
            run=req.run, seed=req.seed,
            temperature=None if is_dec else req.params.get("temperature"),
            params=None if is_dec else req.params, reasoning_setting=self.batch.reasoning, request_hash=key,
            provider_pin=self.batch.provider_pin,
            harness_version=self.version, git_commit=self.git_commit,
        )  # fmt: skip
        return row

    def hash_of(self, req: Request) -> str:
        return request_hash(self.batch, req)

    def log_if_cached(self, req: Request, key: str) -> bool:
        """If this request is in the cache, log it as `cached` ($0) and return True."""
        hit = self.cache.get(key)
        if hit is None:
            return False
        now = now_iso()
        row = self.base_row(req, key)
        row.update({k: v for k, v in hit.items() if k in CALL_FIELDS})
        row.update(
            status="cached", original_cost_usd=hit.get("cost_usd"), cost_usd=0.0,
            latency_ms=0, timestamp_start=now, timestamp_end=now,
        )  # fmt: skip
        self.record.log_call(row)
        self.record.count("cached")
        return True

    def finish_row(self, row: dict, ledger: bool = True) -> None:
        """Log a finished (ok or error) request, count it, and record its spend.

        `ledger=False` is for batch rows, whose cost is an apportioned share of a batch-level
        cost that goes to spend.jsonl once per batch instead.
        Other costs are rolled up into the run's `run_total` ledger row.
        """
        cost = row.get("cost_usd") or 0.0
        if (
            row["status"] == "ok"
            and (row.get("reasoning_tokens") or 0) > 0
            and not row.get("reasoning_content")
        ):
            self.reasoning_unsaved += 1
        self.record.log_call(row)
        self.record.count(row["status"], cost, row["error"])
        self.remaining -= 1
        self.record.counts["est_remaining_usd"] = max(self.remaining, 0) * self.worst_per_item
        if cost and ledger:
            self.rollup.add(cost, row.get("cost_source"))
            self.since_approval += cost
            if (
                self.checkpoint_usd is not None
                and self.since_approval >= self.checkpoint_usd
                and not self.stop
            ):
                self.stop = "stopped_checkpoint"

    def chat_kwargs(self, req: Request, extra_body: dict | None = None) -> dict:
        body: dict = {}
        if self.provider.supports_cost_in_response:
            body["usage"] = {"include": True}
        if self.batch.provider_pin and self.provider.pin_style == "body":
            body["provider"] = {"only": self.batch.provider_pin, "allow_fallbacks": False}
        if self.batch.reasoning is not None:
            body["reasoning"] = self.batch.reasoning
        body.update(extra_body or {})
        # The openai client rejects params it doesn't know (e.g. top_k, min_p,
        # repetition_penalty). Route those into extra_body, where OpenRouter, HF and
        # vLLM accept them. A user-supplied "extra_body" param is merged in too.
        kwargs = {}
        for name, value in req.params.items():
            if name == "extra_body":
                body.update(value)
            elif name in OPENAI_NATIVE_PARAMS:
                kwargs[name] = value
            else:
                body[name] = value
        if req.seed is not None:
            kwargs["seed"] = req.seed
        if body:
            kwargs["extra_body"] = body
        return kwargs

    async def call_with_retries(self, req: Request, extra_body: dict | None = None) -> tuple:
        """One chat call, retried with backoff. Returns (result_dict, attempts).

        The raw JSON body of every attempt (errors too) is appended to responses.jsonl.
        """
        attempt = 0
        key = self.hash_of(req)
        while True:
            try:
                raw = await self.client.chat.completions.with_raw_response.create(
                    model=self.api_model, messages=req.messages,
                    **self.chat_kwargs(req, extra_body),
                )  # fmt: skip
                status = raw.http_response.status_code
                try:
                    body = raw.http_response.json()
                except ValueError as exc:
                    self.record.log_response(key, attempt + 1, status, raw.http_response.text)
                    raise MalformedResponse(f"response was not JSON: {exc}") from exc
                self.record.log_response(key, attempt + 1, status, body)
                return read_body(body, self.prices, self.split_think_tags), attempt + 1
            except Exception as exc:
                if isinstance(exc, openai.APIStatusError):
                    self.record.log_response(
                        key, attempt + 1, exc.status_code, _error_body(exc.response)
                    )
                if not is_retryable(exc) or attempt >= self.max_retries:
                    exc.attempts = attempt + 1  # type: ignore[attr-defined]
                    raise
                delay = self.settings.backoff_base_s * (2**attempt)
                await asyncio.sleep(delay * (0.5 + random.random() / 2))
                attempt += 1

    def decision_body(self, req: DecisionRequest) -> dict:
        body: dict = {"model": self.api_model, "state": req.state, "questions": req.questions}
        if self.batch.provider_pin and self.provider.pin_style == "body":
            body["provider"] = {"only": self.batch.provider_pin, "allow_fallbacks": False}
        return body

    async def decision_with_retries(self, req: DecisionRequest) -> tuple:
        """One POST to /api/alpha/decisions, retried with backoff. Returns (result_dict, attempts).

        No seed or temperature is sent: the endpoint has neither.
        """
        url = decisions_url(str(self.client.base_url))
        attempt = 0
        key = self.hash_of(req)
        while True:
            try:
                body = await self.client.post(url, body=self.decision_body(req), cast_to=object)
                self.record.log_response(key, attempt + 1, 200, body)
                return read_decision_body(body, self.prices), attempt + 1
            except Exception as exc:
                if isinstance(exc, openai.APIStatusError):
                    self.record.log_response(
                        key, attempt + 1, exc.status_code, _error_body(exc.response)
                    )
                if not is_retryable(exc) or attempt >= self.max_retries:
                    exc.attempts = attempt + 1  # type: ignore[attr-defined]
                    raise
                delay = self.settings.backoff_base_s * (2**attempt)
                await asyncio.sleep(delay * (0.5 + random.random() / 2))
                attempt += 1
