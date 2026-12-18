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
        stem = slug[len(CODE_PREFIX):]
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

    conn.execute("CREATE TEMP TABLE link (lot_item_id bigint, response_id bigint)")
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project", required=True)
    args = p.parse_args(argv)
    with db.connect() as conn:
        stats = link(conn, args.project, log=lambda m: print(m, flush=True))
    for key, n in sorted(stats.items()):
        print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
