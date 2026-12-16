"""Request and Batch: the plain data a paper repo hands to the harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Request(BaseModel):
    """One model call. `item_id`, `condition` and `run` identify it in the logs."""

    model_config = ConfigDict(extra="forbid")  # a typo like `temprature` must fail loudly

    item_id: str
    condition: str = ""
    run: int = 0
    seed: int | None = None
    messages: list[dict[str, Any]]
    params: dict[str, Any] = Field(default_factory=dict)


class DecisionRequest(BaseModel):
    """One call to a System One decision model (TypeSafe Jev): `state` plus typed `questions`.

    The answer is probabilities, not text. `seed` is kept so the log schema matches `Request`,
    but it is NOT sent (the endpoint has no seed parameter). `run` still matters: it is part of
    the cache key, so `run=1` forces a fresh call, e.g. to test determinism.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["decision"] = "decision"
    item_id: str
    condition: str = ""
    run: int = 0
    seed: int | None = None
    state: str | dict[str, Any] | list[Any]
    questions: dict[str, dict[str, Any]]  # {name: {type: noul|choice|score, instructions, criteria}}

    @model_validator(mode="after")
    def _questions_not_empty(self):
        if not self.questions:
            raise ValueError("a decision request needs at least one question")
        return self


class Batch(BaseModel):
    """A named group of requests sent to one model through one provider."""

    model_config = ConfigDict(extra="forbid")

    name: str
    model: str
    provider: str = "openrouter"
    provider_pin: list[str] | None = None  # e.g. ["deepinfra"]; no fallbacks
    reasoning: dict[str, Any] | None = None  # passed through, e.g. {"effort": "low"}
    requests: list[Request | DecisionRequest]
    out_dir: str = "runs"
    mode: Literal["sync", "flex", "batch"] = "sync"  # OpenRouter execution mode
    # Move an inline <think>...</think> block out of the reply into reasoning_content. None means
    # "on for provider modal/local, off elsewhere". Not part of the cache key.
    split_think_tags: bool | None = None
    flex_fallback: bool = False  # flex only: allow (and log) falling back to the default tier
    # Optional per-batch overrides of the harness.toml defaults.
    concurrency: int | None = None
    timeout_s: float | None = None
    max_retries: int | None = None
    circuit_breaker: int | None = Field(default=None, ge=1)  # 0 is rejected, not "off"

    @model_validator(mode="after")
    def _one_kind(self):
        kinds = {isinstance(r, DecisionRequest) for r in self.requests}
        if len(kinds) > 1:
            raise ValueError("A batch is all chat requests or all decision requests, not a mix.")
        return self

    @property
    def is_decision(self) -> bool:
        """True when the requests are DecisionRequests (System One models, sync mode only)."""
        return bool(self.requests) and isinstance(self.requests[0], DecisionRequest)

    def estimate(self, settings=None, transport=None, strict_preflight=None):
        """Cost estimate. Only reads (free) listings; never spends money. Runs the preflight."""
        from harness.estimate import estimate_batch

        return estimate_batch(
            self, settings=settings, transport=transport, strict_preflight=strict_preflight
        )

    def preflight(self, settings=None, transport=None, strict_preflight=None):
        """Check model, provider pin and mode exist upstream; raises RefusedToRun if not."""
        from harness.preflight import preflight

        return preflight(self, settings, transport, strict_preflight)

    @classmethod
    def from_file(cls, path: Path | str) -> Batch:
        """Read a JSONL batchfile: a header line, then one request per line."""
        lines = [
            line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if not lines:
            raise ValueError(f"Batchfile {path} is empty.")
        header = json.loads(lines[0])
        header.pop("type", None)
        requests = []
        for line in lines[1:]:
            data = json.loads(line)
            requests.append(
                DecisionRequest(**data) if data.get("kind") == "decision" else Request(**data)
            )
        return cls(**header, requests=requests)

    def to_file(self, path: Path | str) -> None:
        header = self.model_dump(exclude={"requests"}, exclude_none=True)
        out = [json.dumps({"type": "header", **header})]
        out += [r.model_dump_json() for r in self.requests]
        Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
