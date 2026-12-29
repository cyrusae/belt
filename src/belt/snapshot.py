"""A project as one SQLite file, for analysis and for browsing in Datasette.

uv run python -m belt.snapshot grounding-gap --out snapshots/
uv run python -m belt.snapshot grounding-gap --out snapshots/ --stamp   (also a dated copy)
uvx datasette snapshots/grounding-gap.sqlite

A snapshot is a copy, read at one moment, of everything belt holds about one project:
what was asked, every try and its answer, what it cost, and what was approved. Postgres
stays the record; a snapshot is for reading. Analysis code can open it with nothing but
SQLite, and a reader of a paper needs no belt at all.

Left out always: belt's clients and their token hashes, taps, and what belt still owes
the approval channel. Left out unless `private=True`: who approved and where (Discord
ids and names), who asked, provider account names and key fingerprints. Left out unless
`with_raw=True`: the provider's whole raw answer, which is most of the bytes. Left out
unless `with_captures=True`: log probabilities and token ids, which can be far larger
still; those kept in files are never copied, only pointed to.

Money is stored as plain numbers here. The exact amounts are in Postgres.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import psycopg

from belt import db

BATCH = 5000
LOTS = ('SELECT l.id FROM lot l JOIN "order" o ON o.id = l.order_id '
        "JOIN protocol p ON p.id = o.protocol_id WHERE p.project_id = %(p)s")  # fmt: skip
ORDERS = 'SELECT o.id FROM "order" o JOIN protocol p ON p.id = o.protocol_id WHERE p.project_id = %(p)s'
SETUPS = (f'SELECT setup_id FROM "order" WHERE id IN ({ORDERS}) '
          "UNION SELECT setup_id FROM request WHERE project_id = %(p)s")  # fmt: skip
REQUESTS = "SELECT id FROM request WHERE project_id = %(p)s"
RESPONSES = f"SELECT id FROM response WHERE request_id IN ({REQUESTS})"
SOURCES = "SELECT id FROM source WHERE project_id = %(p)s"
UNITS = ("SELECT u.id FROM unit u JOIN derivation d ON d.id = u.derivation_id "
         "WHERE d.project_id = %(p)s")  # fmt: skip
ARTIFACTS = "SELECT id FROM artifact WHERE project_id = %(p)s"
PLANS = "SELECT id FROM plan WHERE project_id = %(p)s"

# (table in Postgres, name in the snapshot, which rows, what it is)
TABLES = [
    ("project", "project", "id = %(p)s", "The project this snapshot is of."),
    ("experiment", "experiment", "project_id = %(p)s", "Experiments in the project."),
    ("protocol", "protocol", "project_id = %(p)s",
     "Protocols: a registered way of asking. label is scratch, pilot, main or draft."),
    ("model", "model", f"id IN (SELECT model_id FROM setup WHERE id IN ({SETUPS}))",
     "Models, as belt identifies them across routes."),
    ("setup", "setup", f"id IN ({SETUPS})",
     "A model as it was reached: route, provider, precision, thinking, sampling."),
    ("template", "template", "project_id = %(p)s", "Prompt templates."),
    ("order", "orders", f"id IN ({ORDERS})",
     ("An order: one template with one setup, under a protocol. (Named `orders` here "
      "because `order` is a word in SQL.)")),
    ("lot", "lot", f"id IN ({LOTS})",
     ("A lot: a frozen, hashed set of requests under an order. sealed_at is set when "
      "every item has an answer.")),
    ("request", "request", "project_id = %(p)s",
     "One thing asked of one setup. body holds the messages as sent."),
    ("lot_item", "lot_item", f"lot_id IN ({LOTS})",
     "The members of each lot: an item key and sample number pointing at a request."),
    ("run", "run", f"lot_id IN ({LOTS})", "Each time a lot was sent, or imported."),
    ("response", "response", f"request_id IN ({REQUESTS})",
     ("Every try at every request, failures included, with tokens and cost. status is ok "
      "or error; flags lists anything unusual.")),
    ("run_item", "run_item", f"run_id IN (SELECT id FROM run WHERE lot_id IN ({LOTS}))",
     "What each run did for each lot item: sent, cached, or left."),
    ("plan", "plan", "project_id = %(p)s", "Plans: lots put forward for approval together."),
    ("plan_lot", "plan_lot", f"plan_id IN ({PLANS})",
     "Each lot's budget, mode and delivery settings under a plan."),
    ("approval_request", "approval", "project_id = %(p)s",
     "Every question put to a person and how it was answered."),
    ("spend_grant", "spend_grant", "project_id = %(p)s", "Standing permissions to spend."),
    ("source", "source", "project_id = %(p)s", "Where imported data came from."),
    ("source_file", "source_file", f"source_id IN ({SOURCES})", "Files read on import."),
    ("item_set", "item_set", f"source_id IN ({SOURCES})", "Sets of stimulus items."),
    ("item", "item", f"item_set_id IN (SELECT id FROM item_set WHERE source_id IN ({SOURCES}))",
     "Stimulus items and their facets."),
    ("lot_item_ref", "lot_item_ref",
     f"lot_item_id IN (SELECT id FROM lot_item WHERE lot_id IN ({LOTS}))",
     "Which stimulus items each lot item is about."),
    ("derivation", "derivation", "project_id = %(p)s", "Ways answers were parsed into units."),
    ("unit", "unit", f"id IN ({UNITS})", "Units derived from answers."),
    ("unit_source", "unit_source", f"unit_id IN ({UNITS})", "Which answer each unit came from."),
    ("lot_item_unit", "lot_item_unit", f"unit_id IN ({UNITS})",
     "Which units each lot item is about."),
    ("artifact", "artifact", "project_id = %(p)s",
     "Files kept outside belt, such as activations: hash, size and what they describe."),
    ("artifact_location", "artifact_location", f"artifact_id IN ({ARTIFACTS})",
     "Where each artifact can be found."),
    ("artifact_link", "artifact_link", f"artifact_id IN ({ARTIFACTS})",
     "What each artifact belongs to: a request, a response, an item, a lot or a unit."),
    ("setup_artifact", "setup_artifact", f"artifact_id IN ({ARTIFACTS})",
     "Artifacts that are part of a setup, such as a steering vector."),
    ("import_gap", "import_gap", "project_id = %(p)s",
     "What an import could not recover, counted."),
    ("cost_correction", "cost_correction", f"response_id IN ({RESPONSES})",
     ("Costs first assumed at their worst case and later corrected by a person. The response "
      "row keeps the first figure; is_share says the new one is a share of a total.")),
    ("price", "price", "true", "Every price belt has been told, with where it came from."),
]  # fmt: skip
# Columns that say who or where, or that identify an account. Left out unless private.
PERSONAL = {
    "approval_request": {"approver", "approver_name", "channel_id", "message_id", "thread_id",
                         "requester", "rendered", "card_owed", "decided_via"},
    "plan": {"requester"}, "spend_grant": {"requester", "client"},
    "run": {"account", "key_tag", "source_path"},
    "cost_correction": {"approved_by", "approved_by_name", "evidence", "request_id"},
}  # fmt: skip
# What each response cost: its newest correction if it has one, else what was recorded.
COST = ("COALESCE((SELECT c.corrected_usd FROM cost_correction c WHERE c.response_id = r.id "
        "ORDER BY c.id DESC LIMIT 1), r.cost_usd)")  # fmt: skip
VIEWS = {
    "answers": (
        "One row per lot item with the answer that counts for it, if there is one.",
        ("SELECT li.id AS lot_item_id, li.lot_id, p.slug AS protocol, p.label AS protocol_label, "
        "o.slug AS order_slug, o.kind AS order_kind, li.item_key, li.sample_index, li.condition, "
        "s.route_model_id AS model, s.api_provider, s.inference_provider, s.precision, "
        "r.id AS response_id, r.response_text, r.reasoning_text, r.finish_reason, r.flags, "
        f"r.prompt_tokens, r.completion_tokens, {COST} AS cost_usd, r.served_model, r.started_at "
        "FROM lot_item li JOIN lot l ON l.id = li.lot_id JOIN orders o ON o.id = l.order_id "
        "JOIN protocol p ON p.id = o.protocol_id JOIN setup s ON s.id = o.setup_id "
        "LEFT JOIN response r ON r.id = COALESCE(li.source_response_id, (SELECT max(x.id) "
        "FROM response x WHERE x.request_id = li.request_id AND x.status = 'ok'))"),
    ),
    "lot_summary": (
        "One row per lot: its size, how much of it is answered, and what its tries cost.",
        ("SELECT l.id AS lot_id, p.slug AS protocol, o.slug AS order_slug, "
        "s.route_model_id AS model, l.n_items, l.sealed_at, "
        "(SELECT count(*) FROM answers a WHERE a.lot_id = l.id AND a.response_id IS NOT NULL) "
        "AS answered, (SELECT count(*) FROM run u WHERE u.lot_id = l.id) AS runs, "
        "(SELECT count(*) FROM response r JOIN run u ON u.id = r.run_id WHERE u.lot_id = l.id) "
        "AS tries, (SELECT count(*) FROM response r JOIN run u ON u.id = r.run_id "
        "WHERE u.lot_id = l.id AND r.status = 'error') AS failed_tries, "
        f"(SELECT COALESCE(sum({COST}), 0) FROM response r JOIN run u ON u.id = r.run_id "
        "WHERE u.lot_id = l.id) AS cost_usd FROM lot l JOIN orders o ON o.id = l.order_id "
        "JOIN protocol p ON p.id = o.protocol_id JOIN setup s ON s.id = o.setup_id"),
    ),
}
FINGERPRINT = (
    f"SELECT (SELECT count(*) FROM response WHERE request_id IN ({REQUESTS})), "
    f"(SELECT COALESCE(max(id), 0) FROM response WHERE request_id IN ({REQUESTS})), "
    f"(SELECT count(*) FROM run WHERE lot_id IN ({LOTS}) AND ended_at IS NOT NULL), "
    f"(SELECT count(*) FROM lot WHERE id IN ({LOTS}) AND sealed_at IS NOT NULL), "
    f"(SELECT count(*) FROM lot_item WHERE lot_id IN ({LOTS})), "
    "(SELECT count(*) FROM approval_request WHERE project_id = %(p)s AND decided_at IS NOT NULL), "
    "(SELECT count(*) FROM plan WHERE project_id = %(p)s AND status = 'completed'), "
    f"(SELECT count(*) FROM artifact_link WHERE artifact_id IN ({ARTIFACTS}))"
)


class NoSuchProject(ValueError):
    pass


def _affinity(pg_type: str) -> str:
    if pg_type in ("bigint", "integer", "smallint", "boolean"):
        return "INTEGER"
    if pg_type in ("numeric", "double precision", "real"):
        return "REAL"
    return "TEXT"


def _plain(value):
    """A value as SQLite keeps it: numbers, text, or JSON as text."""
    if value is None or isinstance(value, (int, float, str)):
        return int(value) if isinstance(value, bool) else value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, (bytes, memoryview)):
        return bytes(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def fingerprint(conn: psycopg.Connection, project_id: int) -> str:
    """Changes whenever the project has something new worth a snapshot."""
    return json.dumps(list(conn.execute(FINGERPRINT, {"p": project_id}).fetchone()))


def info(path: Path) -> dict | None:
    """What a snapshot file says about itself, or None if it is not one."""
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as lite:
            return dict(lite.execute("SELECT key, value FROM snapshot_info").fetchall())
    except sqlite3.Error:
        return None


def take(conn: psycopg.Connection, project: str, out_dir: Path, *, private: bool = False,
         with_raw: bool = False, with_captures: bool = False, stamp: bool = False,
         only_if_changed: bool = False,
         now: datetime | None = None) -> dict:  # fmt: skip
    """Write `<out_dir>/<project>.sqlite`. Everything is read in one transaction, so the
    file is the project at one moment. The file appears whole or not at all."""
    now = now or datetime.now(UTC)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{project}.sqlite"
    conn.rollback()
    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    try:
        row = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()
        if row is None:
            raise NoSuchProject(f"There is no project {project!r}.")
        project_id = row[0]
        mark = fingerprint(conn, project_id)
        said = {"private": private, "with_raw": with_raw, "with_captures": with_captures}
        if only_if_changed and final.exists():
            old = info(final) or {}
            if old.get("fingerprint") == mark and old.get("options") == json.dumps(said):
                return {"project": project, "path": str(final), "written": False,
                        "taken_at": old.get("taken_at")}  # fmt: skip
        types = {}
        for table, column, pg_type in conn.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position"
        ).fetchall():
            types.setdefault(table, []).append((column, pg_type))
        level = conn.execute("SELECT max(name) FROM schema_migration").fetchone()[0]

        partial = out_dir / f".{project}.sqlite.{os.getpid()}.partial"
        partial.unlink(missing_ok=True)
        lite = sqlite3.connect(partial)
        try:
            lite.execute("PRAGMA journal_mode = OFF")
            lite.execute("PRAGMA synchronous = OFF")
            lite.execute("CREATE TABLE snapshot_info (key TEXT PRIMARY KEY, value TEXT)")
            lite.execute("CREATE TABLE snapshot_table (name TEXT PRIMARY KEY, kind TEXT, "
                         "rows INTEGER, about TEXT)")  # fmt: skip
            counts = {}
            for table, name, where, about in TABLES:
                counts[name] = _copy(conn, lite, table, name, where, types[table], project_id,
                                     private, with_raw, with_captures)  # fmt: skip
                lite.execute("INSERT INTO snapshot_table VALUES (?, 'table', ?, ?)",
                             (name, counts[name], about))  # fmt: skip
            for name, (about, select) in VIEWS.items():
                lite.execute(f"CREATE VIEW {name} AS {select}")
                lite.execute("INSERT INTO snapshot_table VALUES (?, 'view', NULL, ?)", (name, about))
            facts = {
                "project": project, "taken_at": now.isoformat(timespec="seconds"),
                "belt_version": version("belt"), "schema": level, "fingerprint": mark,
                "options": json.dumps(said),
                "about": "A read-only copy of one belt project. Postgres is the record; money "
                         "here is rounded to ordinary numbers. See snapshot_table for what "
                         "each table is.",
                "left_out": "clients, taps, owed notices"
                            + ("" if private else "; who approved and where; accounts and keys")
                            + ("" if with_raw else "; providers' raw answers")
                            + ("" if with_captures else "; log probabilities and token ids"),
            }  # fmt: skip
            lite.executemany("INSERT INTO snapshot_info VALUES (?, ?)", facts.items())
            lite.commit()
            lite.execute("PRAGMA optimize")
        finally:
            lite.close()
    finally:
        conn.rollback()
    os.replace(partial, final)
    out = {"project": project, "path": str(final), "written": True,
           "taken_at": facts["taken_at"], "bytes": final.stat().st_size, "rows": counts}  # fmt: skip
    if stamp:
        dated = out_dir / f"{project}-{now:%Y%m%dT%H%M%SZ}.sqlite"
        with sqlite3.connect(final) as src, sqlite3.connect(dated) as dst:
            src.backup(dst)
        out["dated_copy"] = str(dated)
    return out


def _copy(conn, lite, table: str, name: str, where: str, columns: list, project_id: int,
          private: bool, with_raw: bool, with_captures: bool = False) -> int:  # fmt: skip
    hidden = set() if private else set(PERSONAL.get(table, set()))
    if table == "response" and not with_captures:
        hidden |= {"logprobs", "token_ids"}
    keep = [(c, t) for c, t in columns if c not in hidden]
    # JSON and arrays are asked for as text. Otherwise each value would be parsed into
    # Python on the way in and written back out as JSON on the way to SQLite, which for
    # a million request bodies is most of the time a snapshot takes.
    select = [f'"{c}"::text' if t in ("jsonb", "json")
              else f'to_jsonb("{c}")::text' if t == "ARRAY" else f'"{c}"' for c, t in keep]  # fmt: skip
    made = [f'"{c}" {_affinity(t)}' for c, t in keep]
    if table == "response":
        # Flags get a column of their own; the raw answer goes only if asked for.
        at = [c for c, _ in keep].index("extra")
        select[at] = "(extra->'flags')::text"
        made[at] = '"flags" TEXT'
        if with_raw:
            select.append("(extra->'raw')::text")
            made.append('"raw" TEXT')
    key = ' PRIMARY KEY' if keep[0][0] == "id" else ""  # fmt: skip
    made[0] += key
    lite.execute(f'CREATE TABLE "{name}" ({", ".join(made)})')
    put = f'INSERT INTO "{name}" VALUES ({", ".join("?" * len(made))})'
    n = 0
    with conn.cursor(name=f"snap_{name}") as rows:
        rows.itersize = BATCH
        rows.execute(f'SELECT {", ".join(select)} FROM "{table}" WHERE {where}', {"p": project_id})
        while batch := rows.fetchmany(BATCH):
            lite.executemany(put, [[_plain(v) for v in row] for row in batch])
            n += len(batch)
    for column, _ in keep[1:]:
        if column.endswith("_id") or column in ("status", "item_key", "slug"):
            lite.execute(f'CREATE INDEX "{name}_{column}" ON "{name}" ("{column}")')
    return n


def take_all(conn: psycopg.Connection, out_dir: Path, **options) -> list[dict]:
    """A snapshot of every project that has any lot, skipping those with nothing new."""
    conn.rollback()
    slugs = [r[0] for r in conn.execute(
        "SELECT DISTINCT j.slug FROM project j JOIN protocol p ON p.project_id = j.id "
        'JOIN "order" o ON o.protocol_id = p.id JOIN lot l ON l.order_id = o.id ORDER BY 1'
    ).fetchall()]  # fmt: skip
    conn.rollback()
    return [take(conn, slug, out_dir, only_if_changed=True, **options) for slug in slugs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a project as one SQLite file.")
    parser.add_argument("project", help="the project's name, or 'all'")
    parser.add_argument("--out", type=Path, default=Path("snapshots"))
    parser.add_argument("--private", action="store_true",
                        help="keep who approved and where, accounts and key fingerprints")  # fmt: skip
    parser.add_argument("--with-raw", action="store_true",
                        help="keep each provider's whole raw answer (much larger)")  # fmt: skip
    parser.add_argument("--with-captures", action="store_true",
                        help="keep log probabilities and token ids held in the database")  # fmt: skip
    parser.add_argument("--stamp", action="store_true", help="also write a dated copy")
    args = parser.parse_args(argv)
    options = {"private": args.private, "with_raw": args.with_raw,
               "with_captures": args.with_captures}  # fmt: skip
    with db.connect() as conn:
        try:
            done = (take_all(conn, args.out, **options) if args.project == "all"
                    else [take(conn, args.project, args.out, stamp=args.stamp, **options)])  # fmt: skip
        except NoSuchProject as error:
            print(error)
            return 1
    for d in done:
        if d["written"]:
            print(f"{d['project']}: {d['path']} ({d['bytes'] / 1e6:,.1f} MB, "
                  f"{d['rows']['response']:,} responses)")  # fmt: skip
        else:
            print(f"{d['project']}: nothing new since {d['taken_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
