"""Backfill runs written by the old harness (cyrusae/harness) into belt.

A harness repo holds `runs/<batch name>/<timestamp>/{manifest.json,calls.jsonl}` and,
for most batches, a batchfile with the rendered requests. The mapping:

    batch name            -> order   (one template x one setup, as far as the data shows)
    distinct request set  -> lot
    timestamp folder      -> run
    request_hash          -> request (content identity, harness scheme)
    ok / error call row   -> response, owned by the run that collected it
    every call row        -> run_item (ok, error, or cached with a pointer to the response)

Anything the importer cannot place is counted in `import_gap`, never dropped silently.

    uv run python -m belt.importers.harness <repo> --project <slug>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from belt import db

HASH_SCHEME = "harness-v1"
LOT_SCHEME = "harness-import-v1"
# In the request hash but not part of what makes a subject.
LOT_PARAMS = ("max_tokens", "max_completion_tokens")

# (pattern, order kind), tried on the batch name and on the harness `condition`.
# First match wins; default elicitation.
GROUNDING_GAP_KINDS = [
    (r"probe", "probe"),
    (r"^coder_bench|^jev_bench", "calibration"),
    (r"code|coder|moves|verdict", "coding"),
]


def harness_request_hash(batch: dict, req: dict) -> str:
    """The harness cache key (reference/harness/src/harness/cache.py), reproduced."""
    payload = {
        "model": batch.get("model"),
        "provider": batch.get("provider", "openrouter"),
        "provider_pin": batch.get("provider_pin"),
        "seed": req.get("seed"),
        "run": req.get("run", 0),
        "reasoning": batch.get("reasoning"),
    }
    if req.get("kind") == "decision":
        payload.update(kind="decision", state=req["state"], questions=req["questions"])
    else:
        payload.update(messages=req["messages"], params=req.get("params") or {})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sha(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _js(obj) -> str | None:
    """JSON text Postgres will accept (jsonb rejects the NUL escape)."""
    return None if obj is None else json.dumps(obj, ensure_ascii=False).replace("\\u0000", "")


def _txt(value) -> str | None:
    if value is None:
        return None
    return (value if isinstance(value, str) else json.dumps(value)).replace("\x00", "")


def latest_rows(calls_path: Path) -> list[dict]:
    """calls.jsonl is append-only: the newest row per request identity wins."""
    rows: dict[tuple, dict] = {}
    with calls_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                key = (row.get("request_hash"), row.get("item_id"), row.get("condition"),
                       row.get("run"), row.get("seed"))  # fmt: skip
                rows[key] = row
    return list(rows.values())


def classify(condition: str | None, rules: Iterable[tuple[str, str]], name: str = "") -> str:
    for pattern, kind in rules:
        if re.search(pattern, condition or "") or re.search(pattern, name):
            return kind
    return "elicitation"


@dataclass
class Report:
    runs: int = 0
    skipped_runs: int = 0
    orders: int = 0
    lots: int = 0
    requests: int = 0
    responses: int = 0
    run_items: int = 0
    gaps: Counter = field(default_factory=Counter)

    def lines(self) -> list[str]:
        head = (
            f"runs {self.runs} (already imported: {self.skipped_runs}), orders {self.orders}, "
            f"lots {self.lots}, requests {self.requests}, responses {self.responses}, "
            f"run items {self.run_items}"
        )
        return [head, *(f"  gap {kind}: {n}" for kind, n in sorted(self.gaps.items()))]


class Importer:
    def __init__(
        self,
        conn: psycopg.Connection,
        root: Path,
        project: str,
        kind_rules: Iterable[tuple[str, str]] = (),
        store_bodies: bool = True,
        log: Callable[[str], None] = lambda _: None,
    ):
        self.conn, self.root, self.kind_rules = conn, Path(root).resolve(), list(kind_rules)
        self.store_bodies, self.log, self.report = store_bodies, log, Report()
        self.project_id = self._one(
            "INSERT INTO project (slug) VALUES (%s) ON CONFLICT (slug) DO UPDATE "
            "SET slug = EXCLUDED.slug RETURNING id",
            (project,),
        )
        self.protocol_id = self._one(
            "INSERT INTO protocol (project_id, slug, label, spec) VALUES (%s, 'harness-import', "
            "'imported', %s) ON CONFLICT (project_id, slug) DO UPDATE SET slug = EXCLUDED.slug "
            "RETURNING id",
            (self.project_id, _js({"source": str(self.root), "note": "predates belt"})),
        )
        # request_hash -> (request id, id of its newest ok response or None)
        self.known: dict[str, list] = {}
        rows = conn.execute(
            "SELECT q.request_hash, q.id, (SELECT max(r.id) FROM response r "
            "WHERE r.request_id = q.id AND r.status = 'ok') FROM request q "
            "WHERE q.project_id = %s AND q.hash_scheme = %s",
            (self.project_id, HASH_SCHEME),
        )
        for request_hash, request_id, response_id in rows:
            self.known[request_hash] = [request_id, response_id]
        self.batchfiles: dict[str, Path] = {}
        self.setups: dict[str, int] = {}
        self.orders: dict[tuple[str, int], int] = {}

    def _one(self, sql: str, args: tuple):
        return self.conn.execute(sql, args).fetchone()[0]

    def gap(self, kind: str, n: int = 1, path: Path | None = None, **detail) -> None:
        self.report.gaps[kind] += n
        self.conn.execute(
            "INSERT INTO import_gap (project_id, source_path, kind, n, detail) "
            "VALUES (%s, %s, %s, %s, %s)",
            (self.project_id, str(path) if path else None, kind, n, _js(detail)),
        )

    # ---- sources -------------------------------------------------------------------------

    def index_batchfiles(self, folders: Iterable[str]) -> None:
        for folder in folders:
            for path in sorted((self.root / folder).rglob("*.jsonl")):
                with path.open(encoding="utf-8") as f:
                    header = json.loads(f.readline() or "{}")
                if header.get("type") == "header" and header.get("name"):
                    self.batchfiles[header["name"]] = path

    def _bodies(self, name: str, run_dir: Path) -> dict[str, dict]:
        """request_hash -> request body, for requests whose stored content reproduces the hash."""
        batch, requests = None, []
        if (run_dir / "batch.json").is_file():
            batch = json.loads((run_dir / "batch.json").read_text(encoding="utf-8"))
            requests = batch.get("requests", [])
        elif name in self.batchfiles:
            with self.batchfiles[name].open(encoding="utf-8") as f:
                batch = json.loads(f.readline())
                requests = [json.loads(line) for line in f if line.strip()]
        if batch is None:
            return {}
        out = {}
        for req in requests:
            body = {k: req[k] for k in ("messages", "state", "questions", "kind") if k in req}
            out[harness_request_hash(batch, req)] = body
        return out

    def attempts(self, runs_dir: str) -> list[tuple[str, Path, dict]]:
        found = []
        for manifest_path in (self.root / runs_dir).glob("*/*/manifest.json"):
            if manifest_path.name.startswith("._"):
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            found.append((manifest.get("started") or "", manifest_path.parent, manifest))
        found.sort(key=lambda a: (a[0], str(a[1])))  # oldest first, so origins precede reuse
        return found

    # ---- entities ------------------------------------------------------------------------

    def _setup(self, cfg: dict, sampling: dict) -> int:
        spec = {
            "route_model_id": cfg.get("model"),
            "api_provider": cfg.get("provider", "openrouter"),
            "inference_provider": (cfg.get("provider_pin") or [None])[0],
            "reasoning": cfg.get("reasoning"),
            "sampling": sampling,
        }
        digest = _sha(spec)
        if digest not in self.setups:
            self.setups[digest] = self._one(
                "INSERT INTO setup (content_hash, route_model_id, api_provider, "
                "inference_provider, reasoning, sampling) VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (content_hash) DO UPDATE SET content_hash = EXCLUDED.content_hash "
                "RETURNING id",
                (digest, spec["route_model_id"], spec["api_provider"], spec["inference_provider"],
                 _js(spec["reasoning"]), _js(sampling)),
            )  # fmt: skip
        return self.setups[digest]

    def _order(self, name: str, setup_id: int, kind: str, condition: str | None) -> int:
        key = (name, setup_id)
        if key not in self.orders:
            found = self.conn.execute(
                'SELECT id FROM "order" WHERE protocol_id = %s AND setup_id = %s '
                "AND (slug = %s OR slug LIKE %s)",
                (self.protocol_id, setup_id, name, name + "~%"),
            ).fetchone()
            if found:
                self.orders[key] = found[0]
            else:
                taken = self._one(
                    'SELECT count(*) FROM "order" WHERE protocol_id = %s '
                    "AND (slug = %s OR slug LIKE %s)",
                    (self.protocol_id, name, name + "~%"),
                )
                if taken:
                    self.gap("order_name_reused_with_new_setup", name=name)
                slug = name if not taken else f"{name}~{taken + 1}"
                self.orders[key] = self._one(
                    'INSERT INTO "order" (protocol_id, setup_id, slug, kind, facets) '
                    "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                    (self.protocol_id, setup_id, slug, kind, _js({"condition": condition})),
                )
                self.report.orders += 1
        return self.orders[key]

    def _lot(self, order_id: int, items: dict, params: dict) -> tuple[int, bool]:
        members = sorted(f"{k[0]}\t{k[1]}\t{row['request_hash']}" for k, row in items.items())
        digest = _sha({"members": members, "params": params})
        found = self.conn.execute(
            "SELECT id FROM lot WHERE order_id = %s AND content_hash = %s", (order_id, digest)
        ).fetchone()
        if found:
            return found[0], False
        relation = previous = None
        last = self.conn.execute(
            "SELECT id FROM lot WHERE order_id = %s ORDER BY id DESC LIMIT 1", (order_id,)
        ).fetchone()
        if last:
            previous = last[0]
            old = {
                (r[0], r[1])
                for r in self.conn.execute(
                    "SELECT item_key, sample_index FROM lot_item WHERE lot_id = %s", (previous,)
                )
            }
            relation = "extends" if old <= set(items) else "supersedes"
        lot_id = self._one(
            "INSERT INTO lot (order_id, content_hash, hash_scheme, params, n_items, relation, "
            "related_lot_id) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (order_id, digest, LOT_SCHEME, _js(params), len(items), relation, previous),
        )
        self.report.lots += 1
        return lot_id, True

    def _requests(self, rows: list[dict], setup_id: int, bodies: dict[str, dict]) -> None:
        new = {}
        for row in rows:
            if row["request_hash"] not in self.known:
                new.setdefault(row["request_hash"], row)
        if not new:
            return
        self.conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS new_request (request_hash text, sample_index int, "
            "seed bigint, params text, body text) ON COMMIT DELETE ROWS"
        )
        with self.conn.cursor().copy("COPY new_request FROM STDIN") as copy:
            for request_hash, row in new.items():
                body = bodies.get(request_hash) if self.store_bodies else None
                copy.write_row((request_hash, row.get("run") or 0, row.get("seed"),
                                _js(row.get("params")), _js(body)))  # fmt: skip
        inserted = self.conn.execute(
            "INSERT INTO request (project_id, setup_id, hash_scheme, request_hash, sample_index, "
            "seed, params, body) SELECT %s, %s, %s, request_hash, sample_index, seed, "
            "params::jsonb, body::jsonb FROM new_request RETURNING request_hash, id",
            (self.project_id, setup_id, HASH_SCHEME),
        ).fetchall()
        for request_hash, request_id in inserted:
            self.known[request_hash] = [request_id, None]
        self.report.requests += len(inserted)
        missing = sum(1 for h in new if h not in bodies)
        if missing:
            self.report.gaps["request_content_not_recovered"] += missing

    # ---- one run -------------------------------------------------------------------------

    def import_attempt(self, run_dir: Path, manifest: dict) -> None:
        source = str(run_dir.relative_to(self.root.parent))
        if self.conn.execute("SELECT 1 FROM run WHERE source_path = %s", (source,)).fetchone():
            self.report.skipped_runs += 1
            return
        name = manifest.get("batch") or run_dir.parent.name
        cfg = (manifest.get("config") or {}).get("batch") or {}
        calls_path = run_dir / "calls.jsonl"
        rows = latest_rows(calls_path) if calls_path.is_file() else []
        rows = [r for r in rows if r.get("request_hash")]
        if not rows:
            self.gap("run_without_calls", path=run_dir, state=manifest.get("state"))
            return

        # Split harness params into the subject's sampling settings and the lot's parameters.
        variants = Counter(_js({**(r.get("params") or {}), "temperature": r.get("temperature")})
                           for r in rows)  # fmt: skip
        if len(variants) > 1:
            self.gap("mixed_params_in_one_batch", path=run_dir, variants=len(variants))
        merged = json.loads(variants.most_common(1)[0][0])
        params = {k: merged[k] for k in LOT_PARAMS if k in merged}
        sampling = {k: v for k, v in merged.items() if k not in LOT_PARAMS and v is not None}
        conditions = Counter(r.get("condition") for r in rows)
        if len(conditions) > 1:
            self.gap("several_conditions_in_one_batch", path=run_dir, conditions=dict(conditions))
        condition = conditions.most_common(1)[0][0]

        setup_id = self._setup(cfg, sampling)
        kind = classify(condition, self.kind_rules, name)
        order_id = self._order(name, setup_id, kind, condition)

        items: dict[tuple[str, int], dict] = {}
        for row in rows:
            key = (row.get("item_id") or "", row.get("run") or 0)
            if key in items:
                self.report.gaps["duplicate_item_in_one_batch"] += 1
            items[key] = row
        rows = list(items.values())

        self._requests(rows, setup_id, self._bodies(name, run_dir))
        lot_id, is_new = self._lot(order_id, items, params)
        if is_new:
            with self.conn.cursor().copy(
                "COPY lot_item (lot_id, request_id, item_key, sample_index, condition, "
                "source_key) FROM STDIN"
            ) as copy:
                for (item_key, sample), row in items.items():
                    copy.write_row((
                        lot_id, self.known[row["request_hash"]][0], _txt(item_key), sample,
                        row.get("condition"), _txt(item_key) if kind == "coding" else None,
                    ))  # fmt: skip
            if kind == "coding":
                self.report.gaps["coding_item_source_unresolved"] += len(items)
        item_ids = {
            (r[0], r[1]): r[2]
            for r in self.conn.execute(
                "SELECT item_key, sample_index, id FROM lot_item WHERE lot_id = %s", (lot_id,)
            )
        }

        extra = manifest.get("extra") or {}
        legacy = {k: v for k, v in manifest.items() if k != "extra"}
        legacy["extra"] = {k: v for k, v in extra.items() if k != "batches"}
        legacy["calls"] = {
            key: sorted({str(r.get(key)) for r in rows})
            for key in ("harness_version", "git_commit", "platform")
        }
        run_id = self._one(
            "INSERT INTO run (lot_id, mode, account, started_at, ended_at, state, status, "
            "cost_usd, source_path, provider_batch_ids, legacy) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (lot_id, cfg.get("mode"), manifest.get("account"), manifest.get("started"),
             manifest.get("ended"), manifest.get("state"), manifest.get("status"),
             manifest.get("total_cost_usd"), source,
             [b.get("id") for b in extra.get("batches", []) if b.get("id")], _js(legacy)),
        )  # fmt: skip
        self.report.runs += 1

        # Responses this run collected itself: one per paid call. A batch that holds the same
        # request several times sent it several times, so each call keeps its own response.
        paid = [(key, row) for key, row in items.items() if row.get("status") != "cached"]
        ids = [r[0] for r in self.conn.execute(
            "SELECT nextval(pg_get_serial_sequence('response', 'id')) FROM generate_series(1, %s)",
            (len(paid),),
        )] if paid else []  # fmt: skip
        own = {key: response_id for (key, _), response_id in zip(paid, ids, strict=True)}
        if paid:
            with self.conn.cursor().copy(
                "COPY response (id, request_id, run_id, status, response_text, reasoning_text, "
                "finish_reason, error, prompt_tokens, completion_tokens, reasoning_tokens, "
                "cost_usd, cost_source, served_by, served_model, service_tier, started_at, "
                "ended_at, extra) FROM STDIN"
            ) as copy:
                for key, row in paid:
                    more = {k: row[k] for k in (
                        "latency_ms", "attempts", "reasoning_kind", "reasoning_tokens_source",
                        "cache_read_tokens", "cache_write_tokens", "stop_reason",
                        "decision_answers", "reasoning_details",
                    ) if row.get(k) is not None}  # fmt: skip
                    copy.write_row((
                        own[key], self.known[row["request_hash"]][0], run_id,
                        "ok" if row.get("status") == "ok" else "error",
                        _txt(row.get("response_text")), _txt(row.get("reasoning_content")),
                        row.get("finish_reason"), _txt(row.get("error")), row.get("prompt_tokens"),
                        row.get("completion_tokens"), row.get("reasoning_tokens"),
                        row.get("cost_usd"), row.get("cost_source"), row.get("served_by"),
                        row.get("served_model"), row.get("service_tier"),
                        row.get("timestamp_start"), row.get("timestamp_end"), _js(more),
                    ))  # fmt: skip
            self.report.responses += len(paid)

        unknown = 0
        with self.conn.cursor().copy(
            "COPY run_item (run_id, lot_item_id, outcome, response_id) FROM STDIN"
        ) as copy:
            for key, row in items.items():
                if row.get("status") == "cached":
                    outcome, response_id = "cached", self.known[row["request_hash"]][1]
                    unknown += response_id is None
                else:
                    outcome = "ok" if row.get("status") == "ok" else "error"
                    response_id = own[key]
                copy.write_row((run_id, item_ids[key], outcome, response_id))
        for key, row in paid:
            if row.get("status") == "ok":
                self.known[row["request_hash"]][1] = own[key]
        self.report.run_items += len(items)
        if unknown:
            self.gap("cached_from_unknown_origin", unknown, path=run_dir)
        if (run_dir / "responses.jsonl").is_file():
            self.report.gaps["raw_response_file_not_imported"] += 1
        self.conn.commit()

    def run(self, runs_dir: str = "runs", batch_dirs: Iterable[str] = ("batches",),
            only: str | None = None) -> Report:  # fmt: skip
        self.index_batchfiles(batch_dirs)
        attempts = self.attempts(runs_dir)
        if only:
            attempts = [a for a in attempts if re.search(only, a[1].parent.name)]
        for n, (_, run_dir, manifest) in enumerate(attempts, 1):
            self.import_attempt(run_dir, manifest)
            if n % 50 == 0:
                self.log(f"{n}/{len(attempts)} runs")
        # Gaps counted in bulk are written once, at the end.
        for kind in ("request_content_not_recovered", "coding_item_source_unresolved",
                     "duplicate_item_in_one_batch", "raw_response_file_not_imported"):  # fmt: skip
            if self.report.gaps[kind]:
                n = self.report.gaps.pop(kind)
                self.gap(kind, n)
        self.conn.commit()
        return self.report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", type=Path, help="the harness-using repo (contains runs/)")
    p.add_argument("--project", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--batch-dir", action="append", default=None)
    p.add_argument("--only", help="regex on batch names")
    p.add_argument("--no-bodies", action="store_true", help="skip storing request content")
    p.add_argument("--kinds", choices=["grounding-gap"], help="order-kind rules to apply")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        importer = Importer(
            conn, args.root, args.project,
            kind_rules=GROUNDING_GAP_KINDS if args.kinds else (),
            store_bodies=not args.no_bodies, log=lambda m: print(m, flush=True),
        )  # fmt: skip
        report = importer.run(args.runs_dir, args.batch_dir or ["batches"], args.only)
    print("\n".join(report.lines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
