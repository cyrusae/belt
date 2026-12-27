"""Recover what imported orders only imply: their prompt template and their model.

Templates: a batch stored rendered prompts with no pointer to the template file. Each
template file with `{placeholders}` is turned into a pattern; an order gets a template
when every sampled request matches it exactly. Orders that match no file get an unnamed
skeleton (the lines their requests share), so orders with the same wording still group.

Models: each route spells a model's id its own way. Ids are grouped by a normalised name
and the grouping is stored as unreviewed.

    uv run python -m belt.importers.recover --project grounding-gap --prompts <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import psycopg

from belt import db

PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
SAMPLE = 25


def template_pattern(text: str) -> re.Pattern:
    """A regex matching any rendering of `text`; a repeated placeholder must repeat its value."""
    seen, out, pos = set(), [], 0
    for m in PLACEHOLDER.finditer(text):
        out.append(re.escape(text[pos : m.start()]))
        name = m.group(1)
        out.append(f"(?P={name})" if name in seen else f"(?P<{name}>.+?)")
        seen.add(name)
        pos = m.end()
    out.append(re.escape(text[pos:]))
    return re.compile("".join(out), re.DOTALL)


def request_text(body: dict | None) -> str | None:
    """The prompt as one string: a single chat message, or a decision request's parts."""
    if not body:
        return None
    if "messages" in body:
        return "\n".join(
            m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
            for m in body["messages"]
        ) if len(body["messages"]) == 1 else json.dumps(
            [[m.get("role"), m.get("content")] for m in body["messages"]], ensure_ascii=False
        )  # fmt: skip
    if "questions" in body:
        state = body.get("state")
        state = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
        return json.dumps(body["questions"], sort_keys=True, ensure_ascii=False) + "\n" + state
    return None


def skeleton(texts: list[str]) -> list:
    """Lines shared by every text; a line that varies keeps its shared start and end."""
    split = [t.split("\n") for t in texts]
    if len({len(s) for s in split}) != 1:
        split = [[t] for t in texts]
    out = []
    for lines in zip(*split, strict=True):
        if len(set(lines)) == 1:
            out.append(lines[0])
            continue
        prefix = os.path.commonprefix(lines)
        suffix = os.path.commonprefix([x[len(prefix) :][::-1] for x in lines])[::-1]
        out.append({"start": prefix, "end": suffix})
    return out


def recover_templates(conn: psycopg.Connection, project: str, prompts: Path | None) -> Counter:
    stats: Counter = Counter()
    project_id = conn.execute("SELECT id FROM project WHERE slug = %s", (project,)).fetchone()[0]
    files = []
    for path in sorted(prompts.rglob("*.txt")) if prompts else []:
        text = path.read_text(encoding="utf-8").strip()
        if PLACEHOLDER.search(text):
            files.append((str(path.relative_to(prompts)), text, template_pattern(text)))

    def template_id(name: str | None, body: dict) -> int:
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return conn.execute(
            "INSERT INTO template (project_id, name, content_hash, body) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (project_id, content_hash) DO UPDATE SET name = "
            "COALESCE(template.name, EXCLUDED.name) RETURNING id",
            (project_id, name, digest, json.dumps(body)),
        ).fetchone()[0]

    orders = conn.execute(
        'SELECT o.id, (SELECT max(l.id) FROM lot l WHERE l.order_id = o.id) FROM "order" o '
        "JOIN protocol p ON p.id = o.protocol_id WHERE p.project_id = %s "
        "AND o.template_id IS NULL",
        (project_id,),
    ).fetchall()
    for order_id, lot_id in orders:
        bodies = conn.execute(
            "SELECT q.body FROM lot_item li JOIN request q ON q.id = li.request_id "
            "WHERE li.lot_id = %s AND q.body IS NOT NULL LIMIT %s",
            (lot_id, SAMPLE),
        ).fetchall()
        texts = [t for (b,) in bodies if (t := request_text(b)) is not None]
        if not texts:
            stats["orders_without_request_content"] += 1
            continue
        fits = [(name, text) for name, text, pat in files
                if all(pat.fullmatch(t.strip()) for t in texts)]  # fmt: skip
        if fits:
            name, text = fits[0]
            tid = template_id(
                name, {"text": text, "blanks": sorted(set(PLACEHOLDER.findall(text)))}
            )
            stats["orders_matched_to_a_file"] += 1
            stats["orders_matching_several_files"] += len(fits) > 1
        else:
            tid = template_id(None, {"skeleton": skeleton(texts), "sampled": len(texts)})
            stats["orders_given_a_skeleton"] += 1
        conn.execute('UPDATE "order" SET template_id = %s WHERE id = %s', (tid, order_id))
    conn.commit()
    stats["templates"] = conn.execute(
        "SELECT count(*) FROM template WHERE project_id = %s", (project_id,)
    ).fetchone()[0]
    return stats


def model_slug(route_model_id: str, api_provider: str | None = None) -> str:
    """A normalised name for grouping route ids. A proposal, not a fact.

    Two rules come from the project owner (2026-12-18): a quantised build is a different
    model from the full-precision one, and models in someone else's shipped data are never
    grouped with our own.
    """
    name, _, tag = route_model_id.lower().partition(":")
    s = name.split("/")[-1].replace(".", "-")
    s = re.sub(r"-(gguf|instruct|a3b)(?=-|$)", "", s)
    s = re.sub(r"-20\d{6}$", "", s)
    s = re.sub(r"^(meta|openai)-(?=llama|gpt)", "", s)
    if tag:
        s += "-" + tag.replace("_", "-")
    return f"external/{s}" if api_provider == "external" else s


def propose_models(conn: psycopg.Connection, reviewed_note: str | None = None) -> Counter:
    """(Re)propose identities for every setup whose model has not been reviewed.

    `reviewed_note` marks the result as reviewed. Use it only for a frozen data set whose
    groupings a person has confirmed, and say who and when.
    """
    stats: Counter = Counter()
    conn.execute(
        "UPDATE setup SET model_id = NULL WHERE model_id IN "
        "(SELECT id FROM model WHERE NOT reviewed)"
    )
    conn.execute("DELETE FROM model WHERE NOT reviewed")
    for setup_id, route_id, api_provider in conn.execute(
        "SELECT id, route_model_id, api_provider FROM setup WHERE model_id IS NULL"
    ).fetchall():
        model_id = conn.execute(
            "INSERT INTO model (slug, basis) VALUES (%s, 'normalised route id') "
            "ON CONFLICT (slug) DO UPDATE SET slug = EXCLUDED.slug RETURNING id",
            (model_slug(route_id, api_provider),),
        ).fetchone()[0]
        tag = route_id.partition(":")[2] or None
        conn.execute(
            "UPDATE setup SET model_id = %s, precision = COALESCE(precision, %s) WHERE id = %s",
            (model_id, tag, setup_id),
        )
        stats["setups_assigned"] += 1
    if reviewed_note:
        conn.execute(
            "UPDATE model SET reviewed = true, basis = basis || '; ' || %s WHERE NOT reviewed",
            (reviewed_note,),
        )
    conn.commit()
    stats["models"] = conn.execute("SELECT count(*) FROM model").fetchone()[0]
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project", required=True)
    p.add_argument("--prompts", type=Path, help="folder of template files with {placeholders}")
    p.add_argument(
        "--models-reviewed",
        metavar="NOTE",
        help="mark the proposed model identities as reviewed, with this note",
    )
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        for name, stats in (("templates", recover_templates(conn, args.project, args.prompts)),
                            ("models", propose_models(conn, args.models_reviewed))):  # fmt: skip
            for key, n in sorted(stats.items()):
                print(f"{name}: {key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
