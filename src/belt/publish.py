"""Send a lot's data to a Hugging Face dataset, on purpose.

    uv run python -m belt.publish gender --lot 412 --lot 413 --to someone/gender-character
    uv run python -m belt.publish gender --lot 412 --to someone/gender-character --yes

Without --yes it only says what would be sent. With it, the dataset is created if it is
not there (private unless --public) and the files are uploaded as one commit.

This is the one place belt sends study data somewhere other people can read it, so it is
a command a person runs and nothing else: there is no route and no tool for it, and it
never happens by itself. What was sent, where and when is kept in `publication`.

What goes, for each lot:

    lot-<id>/lot.json            the order, protocol, setup and counts
    lot-<id>/items.jsonl.gz      one line per item: what was asked and the answer that counts
    lot-<id>/captures/*.jsonl.gz log probabilities and token ids, if the lot kept any

What never goes: who approved what and where, account names and key fingerprints, belt's
clients, and providers' raw answers.

The token comes from HF_TOKEN. Sharing a private dataset with a collaborator is done on
Hugging Face, in the dataset's settings.
"""

from __future__ import annotations

import argparse
import getpass
import gzip
import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import psycopg

from belt import captures, db

CARD = """---
pretty_name: "{project}: lots {lots}"
---

# {project}: lots {lots}

Exported from [belt](https://github.com/cyrusae/belt) {belt} on {when}.

Each `lot-<id>/` folder is one lot: a fixed set of requests sent to one model setup.

- `lot.json`: the order, protocol, model setup and counts.
- `items.jsonl.gz`: one line per item, with the messages that were sent and the answer
  that counts for it. `response` is null where an item has no answer.
- `captures/*.jsonl.gz`: log probabilities and token ids, one line per response, where
  the lot kept any. Join to items on `response_id`.

## Reading the log probabilities

They are stored compactly: `tokens` and `logprobs` are parallel lists, and `top_tokens`
and `top_logprobs` hold each position's alternatives. A token's bytes are listed under
`bytes` only where they are not simply its text in UTF-8.

```python
import gzip, json

for line in gzip.open("lot-{first}/captures/part-0001.jsonl.gz", "rt"):
    row = json.loads(line)
    lp = row["logprobs"]
    if lp and lp.get("v") == 1:
        for token, logprob in zip(lp["tokens"], lp["logprobs"]):
            ...
```

Costs are in US dollars. A cost that was first assumed and later corrected appears as
corrected.
"""


class NotPublishable(ValueError):
    pass


def _api():
    """The Hugging Face client. A function, so a test can stand in for it."""
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise NotPublishable("The Hugging Face library is not installed where this is "
                             "running (the image has it; locally: uv sync --extra hf).") from error  # fmt: skip
    return HfApi()


def _plain(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _lot(conn: psycopg.Connection, project_id: int, lot_id: int) -> dict:
    row = conn.execute(
        "SELECT l.id, l.content_hash, l.hash_scheme, l.params, l.n_items, l.sealed_at, o.slug, "
        "o.kind, o.facets, p.slug, p.label, s.route_model_id, s.api_provider, "
        "s.inference_provider, s.precision, s.backend, s.weights_revision, s.reasoning, "
        's.sampling, l.seed_base FROM lot l JOIN "order" o ON o.id = l.order_id JOIN protocol p '
        "ON p.id = o.protocol_id JOIN setup s ON s.id = o.setup_id "
        "WHERE l.id = %s AND p.project_id = %s", (lot_id, project_id)).fetchone()  # fmt: skip
    if row is None:
        raise NotPublishable(f"Lot {lot_id} is not in this project.")
    keys = ("lot_id", "content_hash", "hash_scheme", "params", "n_items", "sealed_at", "order",
            "kind", "facets", "protocol", "protocol_label")  # fmt: skip
    out = {k: _plain(v) for k, v in zip(keys, row[:11], strict=True)}
    out["setup"] = dict(zip(("model", "api_provider", "inference_provider", "precision",
                             "backend", "weights_revision", "reasoning", "sampling"),
                            row[11:19], strict=True))  # fmt: skip
    out["seed_base"] = row[19]
    return out


def build(conn: psycopg.Connection, project: str, lot_ids: list[int], out: Path) -> list[dict]:
    """Write everything that would be sent under `out`. Returns the files, with sizes and
    hashes. Reads only; sends nothing."""
    found = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
    if found is None:
        raise NotPublishable(f"There is no project {project!r}.")
    if not lot_ids:
        raise NotPublishable("Name at least one lot with --lot.")
    root = captures.directory()
    for lot_id in sorted(set(lot_ids)):
        info = _lot(conn, found[0], lot_id)
        folder = out / f"lot-{lot_id}"
        (folder / "captures").mkdir(parents=True)
        answered = kept = 0
        with gzip.open(folder / "items.jsonl.gz", "wt", encoding="utf-8") as items, \
                conn.cursor(name=f"publish_{lot_id}") as rows:  # fmt: skip
            rows.execute(
                "SELECT li.item_key, li.sample_index, li.condition, q.body, r.id, r.status, "
                "r.response_text, r.reasoning_text, r.finish_reason, r.extra->'flags', "
                "r.prompt_tokens, r.completion_tokens, cost_now(r), r.served_model, r.started_at, "
                "r.logprobs, r.token_ids, r.extra->'prompt_token_ids', r.extra->'captured', q.seed "
                "FROM lot_item li LEFT JOIN request q ON q.id = li.request_id "
                "LEFT JOIN response r ON r.id = COALESCE(li.source_response_id, (SELECT max(x.id) "
                "FROM response x WHERE x.request_id = li.request_id AND x.status = 'ok')) "
                "WHERE li.lot_id = %s ORDER BY li.id", (lot_id,))  # fmt: skip
            inline = None
            for (key, sample, condition, body, rid, status, text, reasoning, finish, flags,
                 ptok, ctok, cost, served, started, logprobs, token_ids, prompt_ids,
                 pointer, seed) in rows:  # fmt: skip
                response = None
                if rid is not None:
                    answered += 1
                    response = {"response_id": rid, "status": status, "text": text,
                                "reasoning": reasoning, "finish_reason": finish, "flags": flags,
                                "prompt_tokens": ptok, "completion_tokens": ctok,
                                "cost_usd": _plain(cost), "served_model": served,
                                "started_at": _plain(started)}  # fmt: skip
                    if logprobs is not None or token_ids is not None or prompt_ids is not None:
                        # Kept in the database: written out in the capture files' own shape.
                        inline = inline or gzip.open(folder / "captures" / "from-database.jsonl.gz",  # noqa: SIM115 (opened on first use, closed below)
                                                     "wt", encoding="utf-8")  # fmt: skip
                        inline.write(json.dumps({
                            "response_id": rid, "logprobs": logprobs, "token_ids": token_ids,
                            "prompt_token_ids": prompt_ids}, ensure_ascii=False) + "\n")  # fmt: skip
                        kept += 1
                    elif pointer:
                        kept += 1
                items.write(json.dumps({
                    "item_key": key, "sample_index": sample, "seed": seed, "condition": condition,
                    "messages": (body or {}).get("messages"),
                    **({"prompt": body["prompt"]} if "prompt" in (body or {}) else {}),
                    "response": response,
                }, ensure_ascii=False) + "\n")  # fmt: skip
            if inline:
                inline.close()
        # Kept in files: the files themselves, fetched back from their copy if need be.
        for (uri,) in conn.execute(
            "SELECT loc.uri FROM artifact_link k JOIN artifact_location loc "
            "ON loc.artifact_id = k.artifact_id AND loc.uri LIKE 'capture://%%' "
            "WHERE k.lot_id = %s ORDER BY loc.uri", (lot_id,)).fetchall():  # fmt: skip
            relative = uri.removeprefix("capture://")
            if root is None:
                raise NotPublishable("This lot keeps captures in files, and BELT_CAPTURE_DIR is "
                                     "not set here. Run this where belt runs.")  # fmt: skip
            if not (root / relative).is_file() and not captures.restore(conn, relative, root):
                raise NotPublishable(f"{relative} is not on the capture volume and has no "
                                     "usable copy, so the lot cannot be sent whole.")  # fmt: skip
            name = "-".join(Path(relative).parts[-2:])  # run-7-part-0001.jsonl.gz
            shutil.copyfile(root / relative, folder / "captures" / name)
        if not any((folder / "captures").iterdir()):
            (folder / "captures").rmdir()
        info.update(items_answered=answered, responses_with_captures=kept)
        (folder / "lot.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    lots = ", ".join(str(i) for i in sorted(set(lot_ids)))
    (out / "README.md").write_text(CARD.format(
        project=project, lots=lots, belt=version("belt"), first=min(lot_ids),
        when=datetime.now(UTC).strftime("%Y-%m-%d")))  # fmt: skip
    files = []
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        files.append({"path": str(path.relative_to(out)), "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})  # fmt: skip
    return files


def publish(conn: psycopg.Connection, project: str, lot_ids: list[int], repo: str, *,
            public: bool = False, by: str | None = None) -> dict:  # fmt: skip
    """Build the export and upload it as one commit. Records what was sent."""
    if repo.count("/") != 1 or not all(repo.split("/")):
        raise NotPublishable("--to is a dataset's name on Hugging Face, as owner/name.")
    with tempfile.TemporaryDirectory(prefix="belt-publish-") as tmp:
        files = build(conn, project, lot_ids, Path(tmp))
        conn.rollback()
        api = _api()
        api.create_repo(repo, repo_type="dataset", private=not public, exist_ok=True)
        lots = ", ".join(str(i) for i in sorted(set(lot_ids)))
        done = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=tmp,
                                 commit_message=f"belt: {project}, lots {lots}")  # fmt: skip
    revision, url = getattr(done, "oid", None), getattr(done, "commit_url", None)
    publication_id = conn.execute(
        "INSERT INTO publication (project_id, destination, lot_ids, public, revision, url, "
        "files, published_by) SELECT id, %s, %s, %s, %s, %s, %s, %s FROM project "
        "WHERE slug = %s RETURNING id",
        (f"hf://datasets/{repo}", sorted(set(lot_ids)), public, revision, url,
         json.dumps(files), by, project)).fetchone()[0]  # fmt: skip
    conn.commit()
    return {"publication_id": publication_id, "destination": f"hf://datasets/{repo}",
            "revision": revision, "url": url, "files": files, "public": public}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send lots to a Hugging Face dataset.")
    parser.add_argument("project")
    parser.add_argument("--lot", type=int, action="append", default=[], help="repeat for each")
    parser.add_argument("--to", required=True, help="the dataset, as owner/name")
    parser.add_argument("--public", action="store_true",
                        help="create the dataset public (default: private)")  # fmt: skip
    parser.add_argument("--yes", action="store_true", help="send it; without this, only say")
    args = parser.parse_args(argv)
    with db.connect() as conn:
        try:
            if not args.yes:
                with tempfile.TemporaryDirectory(prefix="belt-publish-") as tmp:
                    files = build(conn, args.project, args.lot, Path(tmp))
                total = sum(f["bytes"] for f in files)
                print(f"Would send {len(files)} file(s), {captures.human(total)}, to the "
                      f"{'PUBLIC' if args.public else 'private'} dataset {args.to}:")  # fmt: skip
                for f in files:
                    print(f"  {f['path']}  ({captures.human(f['bytes'])})")
                print("Nothing was sent. Run again with --yes to send it.")
                return 0
            done = publish(conn, args.project, args.lot, args.to, public=args.public,
                           by=getpass.getuser())  # fmt: skip
        except NotPublishable as error:
            print(error)
            return 1
    print(f"Sent {len(done['files'])} file(s) to {done['destination']}"
          + (f" as {done['revision'][:12]}" if done["revision"] else ""))
    if done["url"]:
        print(done["url"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
