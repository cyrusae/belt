"""`harness reparse`: rebuild parsed fields of a finished run from its saved raw responses.

Offline only. Sources, best first: responses.jsonl (sync/flex), batch_output.jsonl (batch),
and, as a special case for runs that saved neither, the `response_text` already in calls.jsonl
(only the `<think>` split can be applied then). Corrected rows are appended to calls.jsonl
(never rewritten); the last row per request wins, as with `batch-collect`.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness.engine import MalformedResponse, _reasoning_fields, read_body
from harness.records import latest_rows
from harness.spend import now_iso

# Fields rebuilt from a raw body. Cost and token counts of the existing row are kept (batch rows
# carry an apportioned cost that the raw body does not know).
REPARSED = (
    "served_by", "service_tier", "response_text", "reasoning_content", "reasoning_details",
    "reasoning_kind", "reasoning_tokens", "reasoning_tokens_source", "finish_reason",
)  # fmt: skip


def _jsonl(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def _raw_bodies(run_dir: Path) -> tuple[dict[str, dict], str | None]:
    """request_hash -> raw 200 body (last wins), and the file they came from."""
    bodies: dict[str, dict] = {}
    responses = run_dir / "responses.jsonl"
    if responses.is_file():
        for line in _jsonl(responses):
            if line.get("status_code") == 200 and isinstance(line.get("body"), dict):
                bodies[line["request_hash"]] = line["body"]
        return bodies, "responses.jsonl"
    output = run_dir / "batch_output.jsonl"
    if output.is_file():
        for item in _jsonl(output):
            if "result" in item:  # Anthropic Message Batches line
                res = item["result"] or {}
                if res.get("type") == "succeeded":
                    bodies[item.get("custom_id")] = res["message"]
                continue
            resp = item.get("response") or {}
            body = resp.get("body")
            if isinstance(body, str):
                body = json.loads(body)
            if not item.get("error") and resp.get("status_code", 200) == 200 and body:
                bodies[item.get("custom_id")] = body
        return bodies, "batch_output.jsonl"
    return bodies, None


def _split_flag(run_dir: Path) -> bool:
    from harness.engine import split_think_enabled
    from harness.models import Batch

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest.get("config", {}).get("batch", {})
    if not cfg:
        raise ValueError(f"{run_dir}/manifest.json has no batch config.")
    return split_think_enabled(
        Batch.model_construct(
            provider=cfg.get("provider"), split_think_tags=cfg.get("split_think_tags")
        )
    )


def _read_anthropic(run_dir: Path, body: dict, is_batch: bool) -> dict:
    from harness import anthropic_api
    from harness.config import load_providers

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest.get("config", {}).get("batch", {})
    provider = load_providers()[cfg.get("provider") or "anthropic"]
    return anthropic_api.read_message(body, provider, cfg.get("model") or body.get("model"), None, is_batch)


def reparse_run(run_dir: Path) -> dict:
    calls = run_dir / "calls.jsonl"
    if not calls.is_file():
        raise FileNotFoundError(f"No calls.jsonl in {run_dir}.")
    split = _split_flag(run_dir)
    bodies, source = _raw_bodies(run_dir)
    appended = unchanged = no_raw = 0
    out: list[dict] = []
    for row in latest_rows(calls).values():
        if row.get("status") == "cached" or row.get("decision_answers") is not None:
            continue
        key = row["request_hash"]
        if key in bodies:
            try:
                if bodies[key].get("type") == "message":  # Anthropic Messages API body
                    new = _read_anthropic(run_dir, bodies[key], source == "batch_output.jsonl")
                else:
                    new = read_body(bodies[key], None, split)
            except MalformedResponse:
                continue
            fields = {k: new[k] for k in REPARSED}
            if row.get("status") == "error":  # the raw answer exists: recover it
                fields.update(
                    prompt_tokens=new["prompt_tokens"], completion_tokens=new["completion_tokens"],
                    cost_usd=new["cost_usd"], cost_source=new["cost_source"],
                    status="ok", error=None,
                )  # fmt: skip
        elif row.get("status") == "ok" and row.get("response_text") is not None:
            no_raw += 1  # special case: only the saved response_text is left
            if not split or row.get("reasoning_content"):
                continue
            message = {"content": row["response_text"]}
            fields = _reasoning_fields(
                message, row.get("reasoning_tokens"), row.get("completion_tokens"), True
            )
            if fields["reasoning_content"] is None:
                continue
            fields = {k: fields[k] for k in REPARSED if k in fields}
        else:
            if row.get("status") == "error":
                no_raw += 1
            continue
        if all(row.get(k) == v for k, v in fields.items()):
            unchanged += 1
            continue
        out.append({**row, **fields})
    if out:
        with calls.open("a", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
        appended = len(out)
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("extra", {}).setdefault("reparses", []).append(
            {"at": now_iso(), "source": source or "calls.jsonl", "rows_appended": appended}
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "source": source or "calls.jsonl", "appended": appended, "unchanged": unchanged,
        "no_raw": no_raw,
    }
