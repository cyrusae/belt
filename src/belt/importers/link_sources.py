"""Link imported coding items to the responses they code.

Harness coding batches name their source only by a label in `item_id`
(`subject|sample|word`) and by the batch name (`exp1-code-<source>-<coder>`). This pass
proposes a source order from the name, then accepts a link only when the coder request
actually contains the properties found in the source response. Nothing is linked on the
name alone.

    uv run python -m belt.importers.link_sources --project grounding-gap
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict

import psycopg

from belt import db

CODE_PREFIX, GEN_PREFIX = "exp1-code-", "exp1-gen-"


def propose_sources(coding: dict[int, str], elicitation: dict[int, str]) -> dict[int, int]:
    """coding order id -> elicitation order id, by longest shared name stem."""
    stems = {slug[len(GEN_PREFIX):]: oid for oid, slug in elicitation.items()
             if slug.startswith(GEN_PREFIX)}  # fmt: skip
    out = {}
    for oid, slug in coding.items():
        if not slug.startswith(CODE_PREFIX):
            continue
        stem = slug[len(CODE_PREFIX) :]
        fits = [s for s in stems if stem == s or stem.startswith(s + "-")]
        if fits:
            out[oid] = stems[max(fits, key=len)]
    return out


def listed_properties(prompt: str) -> list[str]:
    """The properties a coder prompt asks about: the last line, after its label."""
    lines = [line for line in (prompt or "").splitlines() if line.strip()]
    if not lines or ":" not in lines[-1]:
        return []
    return [p.strip().lower() for p in lines[-1].split(":", 1)[1].split(",") if p.strip()]


def codes(prompt: str, response_text: str | None) -> bool:
    props = listed_properties(prompt)
    text = re.sub(r"\s+", " ", (response_text or "").lower())
    return bool(props) and all(p in text for p in props)


def link(conn: psycopg.Connection, project: str, log=lambda _: None) -> Counter:
    stats: Counter = Counter()
    project_id = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()[0]
    orders = conn.execute(
        'SELECT o.id, o.slug, o.kind FROM "order" o JOIN protocol p ON p.id = o.protocol_id '
        "WHERE p.project_id = %s",
        (project_id,),
    ).fetchall()
    coding = {oid: slug for oid, slug, kind in orders if kind == "coding"}
    elicitation = {oid: slug for oid, slug, kind in orders if kind == "elicitation"}
    proposed = propose_sources(coding, elicitation)
    stats["coding_orders"] = len(coding)
    stats["orders_with_a_proposed_source"] = len(proposed)

    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS link (lot_item_id bigint, response_id bigint) ON COMMIT DELETE ROWS"
    )
    for n, (coding_id, source_id) in enumerate(sorted(proposed.items()), 1):
        # Every ok response the source order holds, newest first, by (word, sample).
        answers = defaultdict(list)
        for word, sample, response_id, text in conn.execute(
            "SELECT DISTINCT li.item_key, li.sample_index, r.id, r.response_text "
            "FROM lot l JOIN lot_item li ON li.lot_id = l.id "
            "JOIN response r ON r.request_id = li.request_id AND r.status = 'ok' "
            "WHERE l.order_id = %s ORDER BY r.id DESC",
            (source_id,),
        ):
            answers[(word, sample)].append((response_id, text))
        rows = conn.execute(
            "SELECT li.id, li.source_key, q.body->'messages'->-1->>'content' "
            "FROM lot l JOIN lot_item li ON li.lot_id = l.id "
            "JOIN request q ON q.id = li.request_id "
            "WHERE l.order_id = %s AND li.source_response_id IS NULL",
            (coding_id,),
        ).fetchall()
        found = []
        for item_id, key, prompt in rows:
            parts = (key or "").split("|")
            if len(parts) != 3 or not parts[1].lstrip("-").isdigit():
                stats["items_with_unreadable_label"] += 1
                continue
            candidates = answers.get((parts[2], int(parts[1])), [])
            match = next((rid for rid, text in candidates if codes(prompt, text)), None)
            if match is not None:
                found.append((item_id, match))
            elif candidates:
                stats["items_where_text_did_not_match"] += 1
            else:
                stats["items_with_no_source_response"] += 1
        stats["items_examined"] += len(rows)
        stats["items_linked"] += len(found)
        if found:
            with conn.cursor().copy("COPY link FROM STDIN") as copy:
                for row in found:
                    copy.write_row(row)
            conn.execute(
                "UPDATE lot_item li SET source_response_id = k.response_id "
                "FROM link k WHERE k.lot_item_id = li.id"
            )
            conn.execute("TRUNCATE link")
        conn.commit()
        if n % 25 == 0:
            log(f"{n}/{len(proposed)} orders")
    return stats


def link_external(conn: psycopg.Connection, project: str, prefix: str = "upstream-gen-") -> Counter:
    """Link coding items to imported external responses, by subject label and property match.

    External responses carry a parsed property list (`extra.properties`) and no text.
    """
    stats: Counter = Counter()
    project_id = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()[0]
    answers = {}
    for slug, word, sample, response_id, props in conn.execute(
        "SELECT o.slug, li.item_key, li.sample_index, r.id, r.extra->'properties' FROM \"order\" o "
        "JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id "
        "JOIN lot_item li ON li.lot_id = l.id JOIN run_item ri ON ri.lot_item_id = li.id "
        "JOIN response r ON r.id = ri.response_id "
        "WHERE p.project_id = %s AND p.label = 'external' AND o.kind = 'elicitation'",
        (project_id,),
    ):
        answers[(slug.removeprefix(prefix), sample, word)] = (
            response_id, {unit_text_key(x) for x in props or []},
        )  # fmt: skip
    found = []
    for item_id, key, prompt in conn.execute(
        "SELECT li.id, li.source_key, q.body->'messages'->-1->>'content' FROM \"order\" o "
        "JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id "
        "JOIN lot_item li ON li.lot_id = l.id JOIN request q ON q.id = li.request_id "
        "WHERE p.project_id = %s AND o.kind = 'coding' AND li.source_key IS NOT NULL "
        "AND li.source_response_id IS NULL "
        "AND NOT EXISTS (SELECT 1 FROM lot_item_unit u WHERE u.lot_item_id = li.id)",
        (project_id,),
    ):
        parts = key.split("#")[0].split("|")
        stats["items_examined"] += 1
        if len(parts) != 3 or not parts[1].isdigit():
            stats["items_with_unreadable_label"] += 1
            continue
        hit = answers.get((parts[0], int(parts[1]), parts[2]))
        if hit is None:
            stats["items_with_no_external_response"] += 1
        elif (props := listed_properties(prompt)) and {unit_text_key(x) for x in props} <= hit[1]:
            found.append((item_id, hit[0]))
        else:
            stats["items_where_properties_did_not_match"] += 1
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS ext_link (lot_item_id bigint, response_id bigint) ON COMMIT DELETE ROWS"
    )
    with conn.cursor().copy("COPY ext_link FROM STDIN") as copy:
        for row in found:
            copy.write_row(row)
    conn.execute(
        "UPDATE lot_item li SET source_response_id = k.response_id "
        "FROM ext_link k WHERE k.lot_item_id = li.id"
    )
    conn.commit()
    stats["items_linked"] = len(found)
    return stats


def link_gold(conn: psycopg.Connection, project: str, item_set: str) -> Counter:
    """Point calibration items at the gold-standard rows (`word|property`) they ask about."""
    stats: Counter = Counter()
    project_id = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()[0]
    gold = {}
    for item_id, key in conn.execute(
        "SELECT i.id, i.item_key FROM item i JOIN item_set s ON s.id = i.item_set_id "
        "JOIN source x ON x.id = s.source_id WHERE s.slug = %s "
        "AND (x.project_id = %s OR x.project_id IS NULL)",
        (item_set, project_id),
    ):
        word, _, prop = key.partition("|")
        gold[(word, unit_text_key(prop))] = item_id
    refs = set()
    for item_id, key, body in conn.execute(
        'SELECT li.id, li.item_key, q.body FROM "order" o JOIN protocol p ON p.id = o.protocol_id '
        "JOIN lot l ON l.order_id = o.id JOIN lot_item li ON li.lot_id = l.id "
        "JOIN request q ON q.id = li.request_id "
        "WHERE p.project_id = %s AND o.kind = 'calibration'",
        (project_id,),
    ):
        stats["items_examined"] += 1
        parts = key.split("|")
        if "state" in (body or {}):  # one pair per request: `index|word|property`
            word, props = parts[-2], [parts[-1]]
        else:  # a chat prompt listing several properties: `word|chunk`
            word = parts[0]
            props = listed_properties(((body or {}).get("messages") or [{}])[-1].get("content"))
        hits = [gold[(word, unit_text_key(x))] for x in props if (word, unit_text_key(x)) in gold]
        if props and len(hits) == len(props):
            refs.update((item_id, h) for h in hits)
            stats["items_linked"] += 1
        else:
            stats["items_not_fully_matched"] += 1
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS new_ref (lot_item_id bigint, item_id bigint) ON COMMIT DELETE ROWS"
    )
    with conn.cursor().copy("COPY new_ref FROM STDIN") as copy:
        for row in refs:
            copy.write_row(row)
    stats["refs_added"] = conn.execute(
        "INSERT INTO lot_item_ref SELECT * FROM new_ref ON CONFLICT DO NOTHING"
    ).rowcount
    conn.commit()
    return stats


PROPS_LINE = re.compile(r"^\s*\**\s*properties\s*\**\s*:", re.IGNORECASE)


def unit_text_key(text: str) -> str:
    """Lower case, letters and digits only, single spaces (grounding-gap's norm_key)."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


def split_properties(response_text: str | None) -> list[str]:
    """The comma-separated entries of the last "properties:" line. Strict parse only."""
    last = None
    for line in (response_text or "").splitlines():
        m = PROPS_LINE.match(line)
        if m:
            last = line[m.end() :]
    if last is None:
        return []
    return [p for p in (x.strip().strip("*_").strip() for x in last.split(",")) if p]


def link_units(conn: psycopg.Connection, project: str, condition: str) -> Counter:
    """Give coding items keyed `...|word|property` a unit, and each unit its source responses."""
    stats: Counter = Counter()
    project_id = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()[0]
    derivation_id = conn.execute(
        "INSERT INTO derivation (project_id, slug, parser, parser_version, note) "
        "VALUES (%s, 'word-property', 'belt.importers.link_sources.split_properties', '1', %s) "
        "ON CONFLICT (project_id, slug) DO UPDATE SET slug = EXCLUDED.slug RETURNING id",
        (project_id, "Last 'properties:' line split on commas; no lenient recovery."),
    ).fetchone()[0]

    found: dict[str, set[int]] = defaultdict(set)
    rows = conn.execute(
        "SELECT DISTINCT li.item_key, r.id, r.response_text, r.extra->'properties' FROM \"order\" o "
        "JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id "
        "JOIN lot_item li ON li.lot_id = l.id "
        "JOIN response r ON r.request_id = li.request_id AND r.status = 'ok' "
        "WHERE p.project_id = %s AND o.kind = 'elicitation' "
        # Responses belt did not collect have no request; reach them through their run.
        "UNION SELECT li.item_key, r.id, r.response_text, r.extra->'properties' "
        'FROM "order" o JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id '
        "JOIN lot_item li ON li.lot_id = l.id JOIN run_item ri ON ri.lot_item_id = li.id "
        "JOIN response r ON r.id = ri.response_id AND r.request_id IS NULL "
        "WHERE p.project_id = %s AND o.kind = 'elicitation'",
        (project_id, project_id),
    )
    for word, response_id, text, parsed in rows:
        stats["source_responses_parsed"] += 1
        for prop in parsed if parsed is not None else split_properties(text):
            found[f"{word}\t{unit_text_key(prop)}"].add(response_id)

    items = conn.execute(
        'SELECT li.id, li.item_key FROM "order" o JOIN protocol p ON p.id = o.protocol_id '
        "JOIN lot l ON l.order_id = o.id JOIN lot_item li ON li.lot_id = l.id "
        "WHERE p.project_id = %s AND o.facets->>'condition' = %s "
        "AND NOT EXISTS (SELECT 1 FROM lot_item_unit u WHERE u.lot_item_id = li.id)",
        (project_id, condition),
    ).fetchall()
    keys: dict[str, list[int]] = defaultdict(list)
    for item_id, item_key in items:
        parts = item_key.split("|")
        if len(parts) < 3:
            stats["items_with_unreadable_label"] += 1
            continue
        keys[f"{parts[-2]}\t{unit_text_key(parts[-1])}"].append(item_id)
    stats["items_examined"] = len(items)

    conn.execute("CREATE TEMP TABLE IF NOT EXISTS new_unit (unit_key text) ON COMMIT DELETE ROWS")
    with conn.cursor().copy("COPY new_unit FROM STDIN") as copy:
        for key in keys:
            copy.write_row((key,))
    conn.execute(
        "INSERT INTO unit (derivation_id, unit_key, facets) "
        "SELECT %s, unit_key, jsonb_build_object('word', split_part(unit_key, E'\t', 1), "
        "'property', split_part(unit_key, E'\t', 2)) FROM new_unit "
        "ON CONFLICT (derivation_id, unit_key) DO NOTHING",
        (derivation_id,),
    )
    unit_ids = dict(
        conn.execute(
            "SELECT unit_key, id FROM unit WHERE derivation_id = %s", (derivation_id,)
        ).fetchall()
    )
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS item_unit (lot_item_id bigint, unit_id bigint) ON COMMIT DELETE ROWS"
    )
    with conn.cursor().copy("COPY item_unit FROM STDIN") as copy:
        for key, item_ids in keys.items():
            for item_id in item_ids:
                copy.write_row((item_id, unit_ids[key]))
    conn.execute("INSERT INTO lot_item_unit SELECT * FROM item_unit ON CONFLICT DO NOTHING")
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS new_source (unit_id bigint, response_id bigint) ON COMMIT DELETE ROWS"
    )
    with conn.cursor().copy("COPY new_source FROM STDIN") as copy:
        for key, unit_id in unit_ids.items():
            for response_id in found.get(key, ()):
                copy.write_row((unit_id, response_id))
    stats["unit_source_links_added"] = conn.execute(
        "INSERT INTO unit_source SELECT unit_id, response_id FROM new_source ON CONFLICT DO NOTHING"
    ).rowcount
    conn.commit()
    stats["units"] = len(unit_ids)
    stats["units_with_a_source_response"] = sum(1 for k in unit_ids if k in found)
    stats["items_given_a_unit"] = sum(len(v) for v in keys.values())
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project", required=True)
    p.add_argument(
        "--units-for",
        metavar="CONDITION",
        help="link items of this harness condition to word-property units instead",
    )
    p.add_argument(
        "--gold",
        metavar="ITEM_SET",
        help="point calibration items at rows of this item set instead",
    )
    p.add_argument(
        "--external",
        action="store_true",
        help="link coding items to imported external responses instead",
    )
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        if args.gold:
            stats = link_gold(conn, args.project, args.gold)
        elif args.external:
            stats = link_external(conn, args.project)
        elif args.units_for:
            stats = link_units(conn, args.project, args.units_for)
        else:
            stats = link(conn, args.project, log=lambda m: print(m, flush=True))
    for key, n in sorted(stats.items()):
        print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
