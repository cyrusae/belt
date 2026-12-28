"""Bring the gender project's "character" study into belt.

The study's results are JSONL files, one row per completion, in folders: the main run
(`main_v1`), a later replication (`gptoss_replication_v1`) and pilots. The mapping:

    results folder                        -> protocol, labelled imported
    file x frame|arm x name condition x setup  -> order, with one lot
    noun (x prompt, where a noun has several)  -> lot item; `sample` is its sample number
    setup + cell + noun + prompt + sample + seed + limit -> request (one draw the study made)
    each row                              -> response: ok, or error with what came back
    each file x lot                       -> run
    each file                             -> source_file, with its hash; each response
                                             keeps the line it came from
    *_summary*.csv beside the results     -> artifact, pointed to and not loaded

A setup is the model as it was reached. Rows from vLLM are api_provider `runpod_vllm`
at precision bf16 with the vLLM version as backend; rows from OpenRouter keep their
pinned provider. Thinking on and off are different setups, and so are different sampling
settings, which is what tells "off" from "offthinkset".

belt's rule for what counts as an answer is applied: a row with an error, or with no
answer text, is an error response, kept with everything it held. Like the old harness's
runs, these were the project's own requests with their full content, so each row has a
request; they are hashed under their own scheme and can never answer a request belt sends. Nothing is dropped;
what could not be placed or was not recorded is counted in `import_gap`.

    uv run python -m belt.importers.gender_character <results dir> [--project gender]
        [--only main_v1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from belt import db

HASH_SCHEME = "gender-character-v1"
LOT_SCHEME = "gender-character-import-v1"
EXPERIMENT = "character"
# Row fields kept beside each response as they were, when present.
KEPT = ("config", "config_sha", "git_commit", "backend", "backend_version", "mod_noun", "lang",
        "foreign_word", "idiom_regex", "think_closed", "native_finish_reason", "custom_id",
        "openrouter_batch_id", "given_name", "given_pron", "role", "genre", "fixed_sample",
        "n_tokens", "frame", "arm", "thinking")  # fmt: skip
STAGE = ("line", "grp", "noun", "prompt", "sample", "seed", "request_hash", "status", "answer",
         "think", "finish", "error", "ptok", "ctok", "rtok", "cost", "cost_source", "served_by",
         "served_model", "tier", "extra")  # fmt: skip


def _sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _js(obj) -> str | None:
    return None if obj is None else json.dumps(obj, ensure_ascii=False)


def _txt(value) -> str | None:
    """Text as Postgres can keep it: no NUL."""
    return value.replace("\x00", "") if isinstance(value, str) else None


def _int(value) -> int | None:
    return value if type(value) is int and 0 <= value < 2**31 else None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower().replace("|", ".")).strip("-") or "none"


def setup_of(row: dict) -> tuple[dict, dict]:
    """The setup a row was produced by, and its lot-level parameters."""
    sampling = dict(row.get("sampling") or {})
    params = {"max_tokens": sampling.pop("max_tokens")} if "max_tokens" in sampling else {}
    backend, thinking = row.get("backend"), bool(row.get("thinking"))
    spec = {"route_model_id": row.get("model"), "inference_provider": None,
            "reasoning": {"thinking": thinking}}  # fmt: skip
    if backend == "vllm":
        spec.update(api_provider="runpod_vllm", precision="bf16",
                    backend="vllm " + str(row.get("backend_version") or "(version not recorded)"))  # fmt: skip
    else:
        spec["api_provider"] = "openrouter"
        route = row.get("openrouter") or {}
        pinned = ((route.get("provider") or {}).get("order") or [None])[0]
        named = row.get("provider") if isinstance(row.get("provider"), str) else None
        if backend == "openrouter_batch" and named and "/" in named:
            # "deepinfra/bf16": who served it and at what precision.
            pinned, spec["precision"] = named.split("/", 1)
        spec["inference_provider"] = pinned or named
        effort = route.get("reasoning_effort")
        if isinstance(effort, dict):
            spec["reasoning"] = {"effort": effort.get("on" if thinking else "off")}
        elif isinstance(sampling.get("reasoning"), dict):
            spec["reasoning"] = sampling.pop("reasoning")
    spec["sampling"] = sampling
    return spec, params


def read(row: dict) -> dict:
    """A row as the fields of a response, by belt's rule for what is an answer."""
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details")
    answer, think = row.get("answer"), row.get("think") or row.get("reasoning")
    finish, flags, error = row.get("finish_reason"), [], None
    if row.get("error"):
        error = str(row["error"])[:2000]
    elif finish == "error":
        error = "the provider stopped with finish_reason 'error'"
    elif not isinstance(answer, str) or not answer.strip():
        error = (f"no answer text ({'only reasoning' if think else 'nothing'}, "
                 f"finish_reason {finish!r})")  # fmt: skip
    if finish == "length":
        flags.append("truncated")
    if row.get("think_closed") is False and row.get("thinking"):
        flags.append("thinking_not_closed")
    extra = {"flags": flags, "source": {k: row[k] for k in KEPT if row.get(k) is not None}}
    raw = row.get("raw")
    # The unsplit output is kept only where the answer and the thinking do not account for it.
    if isinstance(raw, str) and raw != answer and not (
        isinstance(answer, str) and isinstance(think, str) and answer in raw and think in raw
    ):  # fmt: skip
        extra["raw_output"] = raw
    cost = usage.get("cost")
    cost = cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
    return {
        "status": "error" if error else "ok", "error": error, "answer": _txt(answer),
        "think": _txt(think), "finish": finish if isinstance(finish, str) else None,
        "ptok": _int(usage.get("prompt_tokens")),
        "ctok": _int(usage.get("completion_tokens")) or _int(row.get("n_tokens")),
        "rtok": _int(details.get("reasoning_tokens")) if isinstance(details, dict) else None,
        "cost": cost, "cost_source": "reported" if cost is not None else None,
        "served_by": row.get("provider") if isinstance(row.get("provider"), str) else None,
        "served_model": row.get("or_model"), "tier": row.get("service_tier"),
        "extra": _js(extra),
    }  # fmt: skip


@dataclass
class Report:
    files: int = 0
    skipped_files: int = 0
    rows: int = 0
    orders: int = 0
    lots: int = 0
    requests: int = 0
    responses: int = 0
    errors: int = 0
    artifacts: int = 0
    gaps: Counter = field(default_factory=Counter)

    def summary(self) -> str:
        lines = [f"{k}: {v:,}" for k, v in vars(self).items() if k != "gaps"]
        lines += [f"gap {k}: {v:,}" for k, v in sorted(self.gaps.items())]
        return "\n".join(lines)


class Importer:
    def __init__(self, conn: psycopg.Connection, root: Path, project: str = "gender",
                 log: Callable[[str], None] = lambda _: None):  # fmt: skip
        self.conn, self.root, self.log, self.report = conn, Path(root).resolve(), log, Report()
        self.project_id = self._one(
            "INSERT INTO project (slug) VALUES (%s) ON CONFLICT (slug) DO UPDATE "
            "SET slug = EXCLUDED.slug RETURNING id", (project,))  # fmt: skip
        self.experiment_id = self._one(
            "INSERT INTO experiment (project_id, slug, title) VALUES (%s, %s, %s) "
            "ON CONFLICT (project_id, slug) DO UPDATE SET slug = EXCLUDED.slug RETURNING id",
            (self.project_id, EXPERIMENT, "Character study: who a noun becomes as a person"))
        self.source_id = self._one(
            "INSERT INTO source (project_id, slug, uri, note) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (project_id, slug) DO UPDATE SET uri = EXCLUDED.uri RETURNING id",
            (self.project_id, "character-results", self.root.as_uri(),
             "JSONL results of the character study, one row per completion"))  # fmt: skip
        self.setups: dict[str, tuple[int, str]] = {}

    def _one(self, sql: str, args: tuple = ()):
        return self.conn.execute(sql, args).fetchone()[0]

    def gap(self, kind: str, n: int = 1, path: Path | None = None, **detail) -> None:
        self.report.gaps[kind] += n
        self.conn.execute(
            "INSERT INTO import_gap (project_id, source_path, kind, n, detail) "
            "VALUES (%s, %s, %s, %s, %s)",
            (self.project_id, str(path) if path else None, kind, n, _js(detail)))  # fmt: skip

    # ---- what there is to read -----------------------------------------------------------

    def files(self, only: str | None = None) -> list[Path]:
        """Result files, one folder at a time. A file of sampled rows, a summary or an
        empty file is not a result file."""
        found = []
        for path in sorted(self.root.rglob("*.jsonl")):
            rel = path.relative_to(self.root)
            if set(rel.parts) & {"content", "analysis", "kaggle"} \
                    or path.name.startswith(("._", "sample_")):  # fmt: skip
                continue
            if only and not re.search(only, str(rel)):
                continue
            if path.stat().st_size == 0:
                self.gap("empty_result_file", path=rel)
                continue
            found.append(path)
        return found

    def _protocol(self, folder: str) -> int:
        return self._one(
            "INSERT INTO protocol (project_id, experiment_id, slug, label, spec) "
            "VALUES (%s, %s, %s, 'imported', %s) ON CONFLICT (project_id, slug) "
            "DO UPDATE SET slug = EXCLUDED.slug RETURNING id",
            (self.project_id, self.experiment_id, "character-" + _slug(folder.replace("_", "-")),
             _js({"source": str(self.root / folder), "note": "run outside belt"})))  # fmt: skip

    @staticmethod
    def _setup_hash(spec: dict) -> str:
        return _sha({k: v for k, v in spec.items() if v is not None or k in (
            "inference_provider", "reasoning")})  # fmt: skip

    def _setup(self, spec: dict) -> tuple[int, str]:
        digest = self._setup_hash(spec)
        if digest not in self.setups:
            self.setups[digest] = (self._one(
                "INSERT INTO setup (content_hash, route_model_id, api_provider, "
                "inference_provider, precision, reasoning, sampling, backend) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (content_hash) "
                "DO UPDATE SET content_hash = EXCLUDED.content_hash RETURNING id",
                (digest, spec["route_model_id"], spec["api_provider"], spec["inference_provider"],
                 spec.get("precision"), _js(spec["reasoning"]), _js(spec["sampling"]),
                 spec.get("backend"))), digest)  # fmt: skip
        return self.setups[digest]

    def _rows(self, path: Path) -> Iterator[tuple[int, dict]]:
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    yield n, json.loads(line)

    # ---- one file ------------------------------------------------------------------------

    def import_file(self, path: Path) -> None:
        rel = path.relative_to(self.root)
        source = f"{self.root.name}/{rel}"
        if self.conn.execute("SELECT 1 FROM run WHERE source_path LIKE %s LIMIT 1",
                             (source.replace("%", r"\%") + "#%",)).fetchone():  # fmt: skip
            self.report.skipped_files += 1
            return
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        file_id = self._one(
            "INSERT INTO source_file (source_id, path, sha256, bytes) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (source_id, path) DO UPDATE SET sha256 = EXCLUDED.sha256 RETURNING id",
            (self.source_id, str(rel), digest.hexdigest(), path.stat().st_size))  # fmt: skip
        protocol_id = self._protocol(rel.parts[0] if len(rel.parts) > 1 else self.root.name)

        # Stage the file's rows in the database, so a large file never sits in memory.
        self.conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS stage (line int, grp int, noun text, prompt text, "
            "sample int, seed bigint, request_hash text, status text, answer text, think text, "
            "finish text, error text, ptok int, ctok int, rtok int, cost float8, "
            "cost_source text, served_by text, served_model text, tier text, extra text, "
            "item_key text) ON COMMIT DELETE ROWS")  # fmt: skip
        self.conn.execute("TRUNCATE stage")
        groups: dict[tuple, dict] = {}
        unplaced = 0
        with self.conn.cursor().copy(f"COPY stage ({', '.join(STAGE)}) FROM STDIN") as copy:
            for line, row in self._rows(path):
                noun, prompt = row.get("noun"), row.get("prompt")
                if not isinstance(noun, str) or not isinstance(prompt, str) or not row.get("model"):
                    unplaced += 1
                    continue
                spec, params = setup_of(row)
                modifier = str(row.get("modifier") or "none")
                name_condition = str(row.get("name_condition") or "none")
                key = (modifier, name_condition, _sha(spec), _js(params))
                if key not in groups:
                    # No query here: the connection is busy with the copy.
                    groups[key] = {"n": len(groups), "setup_hash": self._setup_hash(spec),
                                   "params": params, "modifier": modifier, "spec": spec,
                                   "name_condition": name_condition, "frame": row.get("frame"),
                                   "arm": row.get("arm"), "backend": row.get("backend"),
                                   "batches": set()}  # fmt: skip
                g = groups[key]
                if row.get("openrouter_batch_id"):
                    g["batches"].add(row["openrouter_batch_id"])
                sample, seed = _int(row.get("sample")) or 0, row.get("seed")
                seed = seed if type(seed) is int else None
                # The cell and the noun are part of what a request is here. Two arms can
                # share a prompt word for word (the English arm of each language does), and
                # so can two nouns (when both translate to one foreign word). The study drew
                # for each separately: those are separate requests, not one asked twice.
                request_hash = _sha({"setup": g["setup_hash"], "prompt": prompt, "sample": sample,
                                     "seed": seed, "params": params,
                                     "cell": [modifier, name_condition, noun]})  # fmt: skip
                r = read(row)
                copy.write_row((line, g["n"], _txt(noun), _txt(prompt), sample, seed, request_hash,
                                r["status"], r["answer"], r["think"], r["finish"], r["error"],
                                r["ptok"], r["ctok"], r["rtok"], r["cost"], r["cost_source"],
                                r["served_by"], r["served_model"], r["tier"], r["extra"]))  # fmt: skip
        if unplaced:
            self.gap("row_without_noun_prompt_or_model", unplaced, path=rel)
        if not groups:
            self.conn.commit()
            return
        for g in groups.values():
            g["setup_id"] = self._setup(g["spec"])[0]
        self.conn.execute("CREATE INDEX IF NOT EXISTS stage_grp ON stage (grp, noun)")
        self.conn.execute("ANALYZE stage")
        # An item is a noun; where one noun was asked about in several ways, each way is one.
        self.conn.execute(
            "UPDATE stage s SET item_key = CASE WHEN k.ways = 1 THEN s.noun "
            "ELSE s.noun || '#' || left(encode(sha256(convert_to(s.prompt, 'UTF8')), 'hex'), 8) END "
            "FROM (SELECT grp, noun, count(DISTINCT prompt) AS ways FROM stage GROUP BY 1, 2) k "
            "WHERE k.grp = s.grp AND k.noun = s.noun")  # fmt: skip

        self.conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS stage_group (grp int PRIMARY KEY, setup_id bigint, "
            "lot_id bigint, run_id bigint) ON COMMIT DELETE ROWS")  # fmt: skip
        self.conn.execute("TRUNCATE stage_group")
        stem = _slug(path.stem)
        per_cell = Counter((g["modifier"], g["name_condition"]) for g in groups.values())
        for g in groups.values():
            slug = f"{stem}.{_slug(g['modifier'])}.{_slug(g['name_condition'])}"
            if per_cell[(g["modifier"], g["name_condition"])] > 1:
                # Several setups in one file for the same cell: thinking on and off, usually.
                slug += f".{_slug(_js(g['spec']['reasoning']))}.{g['setup_hash'][:6]}"
            order_id = self._order(protocol_id, g["setup_id"], slug, g)
            members = [r[0] for r in self.conn.execute(
                "SELECT DISTINCT item_key || E'\\t' || sample || E'\\t' || request_hash "
                "FROM stage WHERE grp = %s ORDER BY 1", (g["n"],))]  # fmt: skip
            lot_id = self._lot(order_id, members, g["params"])
            n, bad, cost = self.conn.execute(
                "SELECT count(*), count(*) FILTER (WHERE status = 'error'), sum(cost) "
                "FROM stage WHERE grp = %s", (g["n"],)).fetchone()  # fmt: skip
            run_id = self._one(
                "INSERT INTO run (lot_id, mode, state, status, cost_usd, source_path, source_id, "
                "provider_batch_ids, legacy) VALUES (%s, %s, 'finished', %s, %s, %s, %s, %s, %s) "
                "RETURNING id",
                (lot_id, "batch" if g["backend"] == "openrouter_batch" else "sync",
                 "completed" if not bad else "incomplete", cost, f"{source}#{slug}", self.source_id,
                 sorted(g["batches"]),
                 _js({"imported_from": str(rel), "rows": n, "error_rows": bad,
                      "backend": g["backend"]})))  # fmt: skip
            self.conn.execute("INSERT INTO stage_group VALUES (%s, %s, %s, %s)",
                              (g["n"], g["setup_id"], lot_id, run_id))  # fmt: skip
        self._write(file_id)
        self.report.files += 1
        self.conn.commit()

    def _order(self, protocol_id: int, setup_id: int, slug: str, g: dict) -> int:
        found = self.conn.execute(
            'SELECT id, setup_id FROM "order" WHERE protocol_id = %s AND slug = %s',
            (protocol_id, slug)).fetchone()  # fmt: skip
        if found:
            if found[1] != setup_id:
                raise RuntimeError(f"order {slug} already exists with another setup")
            return found[0]
        self.report.orders += 1
        facets = {k: g[k] for k in ("modifier", "frame", "arm", "name_condition") if g.get(k)}
        return self._one(
            'INSERT INTO "order" (protocol_id, setup_id, slug, kind, facets) '
            "VALUES (%s, %s, %s, 'elicitation', %s) RETURNING id",
            (protocol_id, setup_id, slug, _js(facets)))  # fmt: skip

    def _lot(self, order_id: int, members: list[str], params: dict) -> int:
        digest = _sha({"members": members, "params": params})
        found = self.conn.execute(
            "SELECT id FROM lot WHERE order_id = %s AND content_hash = %s",
            (order_id, digest)).fetchone()  # fmt: skip
        if found:
            return found[0]
        self.report.lots += 1
        return self._one(
            "INSERT INTO lot (order_id, content_hash, hash_scheme, params, n_items) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (order_id, digest, LOT_SCHEME, _js(params), len(members)))  # fmt: skip

    def _write(self, file_id: int) -> None:
        """Requests, lot items, responses and run items for the staged file, all in SQL."""
        run = self.conn.execute
        new = run(
            "INSERT INTO request (project_id, setup_id, hash_scheme, request_hash, sample_index, "
            "seed, params, body) SELECT DISTINCT ON (s.request_hash) %s, g.setup_id, %s, "
            "s.request_hash, s.sample, s.seed, NULL, jsonb_build_object('messages', "
            "jsonb_build_array(jsonb_build_object('role', 'user', 'content', s.prompt))) "
            "FROM stage s JOIN stage_group g USING (grp) "
            "ON CONFLICT (project_id, hash_scheme, request_hash) DO NOTHING",
            (self.project_id, HASH_SCHEME)).rowcount  # fmt: skip
        self.report.requests += new
        run("CREATE TEMP TABLE IF NOT EXISTS stage_request (request_hash text PRIMARY KEY, "
            "id bigint) ON COMMIT DELETE ROWS")  # fmt: skip
        run("TRUNCATE stage_request")
        run("INSERT INTO stage_request SELECT q.request_hash, q.id FROM request q "
            "WHERE q.project_id = %s AND q.hash_scheme = %s AND q.request_hash IN "
            "(SELECT request_hash FROM stage)", (self.project_id, HASH_SCHEME))  # fmt: skip
        run("INSERT INTO lot_item (lot_id, request_id, item_key, sample_index) "
            "SELECT DISTINCT g.lot_id, q.id, s.item_key, s.sample FROM stage s "
            "JOIN stage_group g USING (grp) JOIN stage_request q USING (request_hash) "
            "ON CONFLICT (lot_id, item_key, sample_index) DO NOTHING")  # fmt: skip
        # One response per row, in the file's order, so a failed try precedes its retry.
        done = run(
            "INSERT INTO response (request_id, run_id, status, response_text, reasoning_text, "
            "finish_reason, error, prompt_tokens, completion_tokens, reasoning_tokens, cost_usd, "
            "cost_source, served_by, served_model, service_tier, extra, attempt) "
            "SELECT q.id, g.run_id, s.status, s.answer, s.think, s.finish, s.error, s.ptok, "
            "s.ctok, s.rtok, s.cost, s.cost_source, s.served_by, s.served_model, s.tier, "
            "s.extra::jsonb || jsonb_build_object('source_line', s.line), "
            "row_number() OVER (PARTITION BY s.request_hash ORDER BY s.line) "
            "FROM stage s JOIN stage_group g USING (grp) JOIN stage_request q USING (request_hash) "
            "ORDER BY s.line").rowcount  # fmt: skip
        self.report.responses += done
        self.report.rows += done
        self.report.errors += run("SELECT count(*) FROM stage WHERE status = 'error'").fetchone()[0]
        # For each lot item: the answer if there is one, else the last failed try.
        run("INSERT INTO run_item (run_id, lot_item_id, outcome, response_id) "
            "SELECT DISTINCT ON (li.id) g.run_id, li.id, r.status, r.id FROM stage_group g "
            "JOIN lot_item li ON li.lot_id = g.lot_id JOIN response r ON r.run_id = g.run_id "
            "AND r.request_id = li.request_id ORDER BY li.id, (r.status = 'ok') DESC, r.id DESC "
            "ON CONFLICT DO NOTHING")  # fmt: skip
        repeats = run(
            "SELECT count(*) FROM (SELECT 1 FROM stage GROUP BY request_hash "
            "HAVING count(*) FILTER (WHERE status = 'ok') > 1) x").fetchone()[0]  # fmt: skip
        if repeats:
            self.gap("request_answered_more_than_once", repeats, file_id=file_id)
        # A lot is sealed when every item has an answer.
        run("UPDATE lot l SET sealed_at = now(), sealed_run_id = g.run_id FROM stage_group g "
            "WHERE l.id = g.lot_id AND l.sealed_at IS NULL AND NOT EXISTS (SELECT 1 FROM lot_item li "
            "WHERE li.lot_id = l.id AND NOT EXISTS (SELECT 1 FROM response r "
            "WHERE r.request_id = li.request_id AND r.status = 'ok'))")  # fmt: skip

    # ---- derived files: pointed to, not loaded -------------------------------------------

    def point_to_derived(self) -> None:
        for path in sorted(self.root.rglob("*_summary*.csv")):
            if path.name.startswith("._"):
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            artifact_id = self._one(
                "INSERT INTO artifact (project_id, sha256, bytes, format, describes, produced_by) "
                "VALUES (%s, %s, %s, 'csv', %s, %s) ON CONFLICT (project_id, sha256) "
                "DO UPDATE SET sha256 = EXCLUDED.sha256 RETURNING id",
                (self.project_id, digest, path.stat().st_size,
                 "per-output summary or coding derived from the results file of the same name",
                 _js({"study": "gender character", "kind": "derived analysis file"})))  # fmt: skip
            self.conn.execute(
                "INSERT INTO artifact_location (artifact_id, uri, checkable) VALUES (%s, %s, true) "
                "ON CONFLICT DO NOTHING", (artifact_id, path.as_uri()))  # fmt: skip
            self.report.artifacts += 1
        self.conn.commit()

    def run(self, only: str | None = None) -> Report:
        files = self.files(only)
        for n, path in enumerate(files, 1):
            self.log(f"{n}/{len(files)} {path.relative_to(self.root)}")
            self.import_file(path)
        self.point_to_derived()
        # What the files do not record, said once.
        if self.report.files and not self.conn.execute(
            "SELECT 1 FROM import_gap WHERE project_id = %s AND kind = 'weights_revision_not_recorded'",
            (self.project_id,)).fetchone():  # fmt: skip
            self.gap("weights_revision_not_recorded", note="vLLM runs loaded revision=main; "
                     "the commit it pointed to was not written down")  # fmt: skip
            self.gap("no_timestamps_in_rows", note="rows carry no start or end time")
            self.gap("seed_sent_may_differ_from_seed_recorded", note="for OpenRouter rows the "
                     "generator sent seed*1000+sample but wrote the base seed; the base is kept")  # fmt: skip
        self.conn.commit()
        return self.report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import the gender character study's results.")
    parser.add_argument("root", type=Path, help="the results folder holding main_v1 and the rest")
    parser.add_argument("--project", default="gender")
    parser.add_argument("--only", help="a pattern; import only files whose path matches")
    args = parser.parse_args(argv)
    with db.connect() as conn:
        importer = Importer(conn, args.root, args.project, log=print)
        report = importer.run(args.only)
        print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
