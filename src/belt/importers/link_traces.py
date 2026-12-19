"""Link grounding-gap's reasoning-trace coding runs to what they code.

Three kinds, each one step further from the elicitation response:

  verdicts            one request per reasoning trace: `subject|sample|word` -> that response
  moves               one request per ~20 sentences of sampled traces -> sentence units
  verdict-candidates  one request per <=4 candidate words taken from verdict answers
                      -> (word, candidate) units whose sources are verdict responses

    uv run python -m belt.importers.link_traces <grounding-gap repo>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import psycopg

from belt import db
from belt.importers.link_sources import listed_properties, unit_text_key

# moves order prefix -> the batchfile whose request order numbers the sampled traces
MOVES_SAMPLES = {"moves-sample-": "verdicts-v2-sample300", "moves-sweep2-": "verdicts-v2-sweep2"}
ITEM_LINE = re.compile(r'^\{"item_id": "(\d+)\.(\d+)"', re.MULTILINE)


class Linker:
    def __init__(self, conn: psycopg.Connection, repo: Path, project: str):
        self.conn, self.repo, self.stats = conn, Path(repo), Counter()
        self.project_id = conn.execute(
            "SELECT id FROM project WHERE slug = %s", (project,)
        ).fetchone()[0]
        # (elicitation order slug, word, sample) -> (response id, reasoning text)
        self.answers = {}
        for slug, word, sample, response_id, reasoning in conn.execute(
            'SELECT o.slug, li.item_key, li.sample_index, r.id, r.reasoning_text FROM "order" o '
            "JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id "
            "JOIN lot_item li ON li.lot_id = l.id "
            "JOIN response r ON r.request_id = li.request_id AND r.status = 'ok' "
            "WHERE p.project_id = %s AND p.label = 'imported' AND o.kind = 'elicitation' "
            "ORDER BY r.id",
            (self.project_id,),
        ):
            self.answers[(slug, word, sample)] = (response_id, reasoning)

    def items(self, condition: str, like: str = "%"):
        return self.conn.execute(
            'SELECT li.id, o.slug, li.item_key, q.body->\'messages\'->-1->>\'content\', li.request_id '
            'FROM "order" o JOIN protocol p ON p.id = o.protocol_id '
            "JOIN lot l ON l.order_id = o.id JOIN lot_item li ON li.lot_id = l.id "
            "JOIN request q ON q.id = li.request_id WHERE p.project_id = %s "
            "AND o.facets->>'condition' = %s AND o.slug LIKE %s",
            (self.project_id, condition, like),
        ).fetchall()

    def derivation(self, slug: str, parser: str, note: str, reproducible: bool = True) -> int:
        return self.conn.execute(
            "INSERT INTO derivation (project_id, slug, parser, parser_version, note, "
            "reproducible) VALUES (%s, %s, %s, '1', %s, %s) ON CONFLICT (project_id, slug) "
            "DO UPDATE SET slug = EXCLUDED.slug RETURNING id",
            (self.project_id, slug, parser, note, reproducible),
        ).fetchone()[0]

    def store_units(self, derivation_id: int, units: dict, item_units: set) -> None:
        """units: key -> (facets, {response ids}); item_units: {(lot item id, key)}."""
        c = self.conn
        c.execute("CREATE TEMP TABLE u (k text, f text) ON COMMIT DROP")
        with c.cursor().copy("COPY u FROM STDIN") as copy:
            for key, (facets, _) in units.items():
                copy.write_row((key, json.dumps(facets)))
        c.execute(
            "INSERT INTO unit (derivation_id, unit_key, facets) SELECT %s, k, f::jsonb FROM u "
            "ON CONFLICT (derivation_id, unit_key) DO NOTHING",
            (derivation_id,),
        )
        ids = dict(c.execute(
            "SELECT unit_key, id FROM unit WHERE derivation_id = %s", (derivation_id,)
        ).fetchall())  # fmt: skip
        c.execute("CREATE TEMP TABLE s (a bigint, b bigint) ON COMMIT DROP")
        with c.cursor().copy("COPY s FROM STDIN") as copy:
            for key, (_, responses) in units.items():
                for response_id in responses:
                    copy.write_row((ids[key], response_id))
        c.execute("INSERT INTO unit_source SELECT DISTINCT a, b FROM s ON CONFLICT DO NOTHING")
        c.execute("CREATE TEMP TABLE iu (a bigint, b bigint) ON COMMIT DROP")
        with c.cursor().copy("COPY iu FROM STDIN") as copy:
            for item_id, key in item_units:
                copy.write_row((item_id, ids[key]))
        c.execute("INSERT INTO lot_item_unit SELECT DISTINCT a, b FROM iu ON CONFLICT DO NOTHING")
        c.commit()

    def verdicts(self) -> None:
        """A verdict request quotes one reasoning trace; accept the link only if it does."""
        found = []
        for item_id, _, key, prompt, _ in self.items("verdicts"):
            self.stats["verdict_items"] += 1
            parts = key.split("|")
            hit = self.answers.get((f"exp1-gen-{parts[0]}", parts[-1], int(parts[1]))) \
                if len(parts) == 3 and parts[1].isdigit() else None  # fmt: skip
            if hit is None:
                self.stats["verdict_items_without_a_source"] += 1
            elif hit[1] and hit[1].strip()[:200] in (prompt or ""):
                found.append((item_id, hit[0]))
            else:
                self.stats["verdict_items_where_trace_did_not_match"] += 1
        self.conn.cursor().executemany(
            "UPDATE lot_item SET source_response_id = %s WHERE id = %s",
            [(response_id, item_id) for item_id, response_id in found],
        )
        self.conn.commit()
        self.stats["verdict_items_linked"] = len(found)

    def moves(self) -> None:
        """Sentence units `sample/trace.sentence`, each sourced from the traced response."""
        derivation_id = self.derivation(
            "trace-sentence", "grounding_gap.thinking.split_sentences",
            "Sentences of sampled reasoning traces. Split by the original project's code; "
            "belt holds the numbering, not the splitter.",
            reproducible=False,
        )  # fmt: skip
        units, item_units = {}, set()
        for prefix, sample in MOVES_SAMPLES.items():
            path = self.repo / "batches" / f"{sample}.jsonl"
            with path.open(encoding="utf-8") as f:
                next(f)  # header
                traces = [json.loads(line)["item_id"] for line in f if line.strip()]
            for item_id, _, _, prompt, _ in self.items("moves", prefix + "%"):
                self.stats["moves_items"] += 1
                for trace, sentence in ITEM_LINE.findall(prompt or ""):
                    name, rep, word = traces[int(trace)].split("|")
                    hit = self.answers.get((f"exp1-gen-{name}", word, int(rep)))
                    key = f"{sample}/{trace}.{sentence}"
                    units[key] = (
                        {"sample": sample, "trace": int(trace), "sentence": int(sentence),
                         "word": word, "subject": name, "sample_index": int(rep)},
                        {hit[0]} if hit else set(),
                    )  # fmt: skip
                    item_units.add((item_id, key))
        self.stats["moves_items_not_covered"] = len(self.items("moves")) - self.stats["moves_items"]
        self.stats["sentence_units"] = len(units)
        self.stats["sentence_units_with_a_source"] = sum(1 for u in units.values() if u[1])
        self.store_units(derivation_id, units, item_units)

    def candidates(self) -> None:
        """(word, candidate) units; a source is any verdict answer naming that candidate."""
        derivation_id = self.derivation(
            "verdict-candidate", "belt.importers.link_traces (candidate fields of verdict JSON)",
            "Candidate answers a model considered in its reasoning, as extracted by the "
            "verdict runs. Matched by normalised text within a word.",
        )  # fmt: skip
        named = defaultdict(set)  # (word, normalised candidate) -> verdict response ids
        for word, response_id, text in self.conn.execute(
            'SELECT split_part(li.item_key, \'|\', 3), r.id, r.response_text FROM "order" o '
            "JOIN protocol p ON p.id = o.protocol_id JOIN lot l ON l.order_id = o.id "
            "JOIN lot_item li ON li.lot_id = l.id "
            "JOIN response r ON r.request_id = li.request_id AND r.status = 'ok' "
            "WHERE p.project_id = %s AND o.facets->>'condition' = 'verdicts'",
            (self.project_id,),
        ):
            for candidate in re.findall(r'"candidate"\s*:\s*"((?:[^"\\]|\\.)*)"', text or ""):
                named[(word, unit_text_key(candidate))].add(response_id)
        units, item_units = {}, set()
        for item_id, _, key, prompt, _ in self.items("verdict-candidates"):
            self.stats["candidate_items"] += 1
            word = key.split("|")[0]
            for prop in listed_properties(prompt):
                norm = unit_text_key(prop)
                ukey = f"{word}\t{norm}"
                units[ukey] = ({"word": word, "candidate": norm}, named.get((word, norm), set()))
                item_units.add((item_id, ukey))
        self.stats["candidate_units"] = len(units)
        self.stats["candidate_units_with_a_source"] = sum(1 for u in units.values() if u[1])
        self.store_units(derivation_id, units, item_units)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("repo", type=Path)
    p.add_argument("--project", default="grounding-gap")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        linker = Linker(conn, args.repo, args.project)
        linker.verdicts()
        linker.moves()
        linker.candidates()
    for key, n in sorted(linker.stats.items()):
        print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
