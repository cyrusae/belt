"""Import the data the grounding-gap authors shipped (the `upstream/` submodule).

It holds, for 21 models x 10 runs x 293 words: the parsed property lists (no raw
response text, no prompt as sent) and the labels the authors' coder gave them. It also
holds the human norms per word and the human-labelled coding benchmark.

    uv run python -m belt.importers.upstream_grounding_gap <grounding-gap repo>
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import psycopg

from belt import db

EXP = "property_generation_experiments"
SCHEME = "external-v1"


def _list(cell: str) -> list[str]:
    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return []
    return [str(x).strip() for x in value] if isinstance(value, list | tuple) else []


def _js(obj) -> str:
    return json.dumps(obj).replace("\\u0000", "")  # jsonb rejects the NUL escape


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Upstream:
    def __init__(self, conn: psycopg.Connection, repo: Path, project: str):
        self.conn, self.root = conn, (Path(repo) / "upstream").resolve()
        self.project_id = self._one("SELECT id FROM project WHERE slug = %s", (project,))
        git = ["git", "-C", str(self.root)]
        commit = subprocess.run(  # noqa: PLW1510
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True
        )
        remote = subprocess.run(  # noqa: PLW1510
            [*git, "remote", "get-url", "origin"], capture_output=True, text=True
        )
        self.source_id = self._one(
            "INSERT INTO source (project_id, slug, uri, revision, note) VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (project_id, slug) DO UPDATE SET revision = EXCLUDED.revision "
            "RETURNING id",
            (self.project_id, "authors-upstream", remote.stdout.strip() or None,
             commit.stdout.strip() or None, "The paper authors' repo, as a submodule."),
        )  # fmt: skip
        self.protocol_id = self._one(
            "INSERT INTO protocol (project_id, slug, label, spec) VALUES (%s, 'authors-upstream', "
            "'external', '{}') ON CONFLICT (project_id, slug) DO UPDATE SET slug = EXCLUDED.slug "
            "RETURNING id",
            (self.project_id,),
        )

    def _one(self, sql: str, args: tuple):
        return self.conn.execute(sql, args).fetchone()[0]

    def file(self, path: Path) -> int:
        data = path.read_bytes()
        return self._one(
            "INSERT INTO source_file (source_id, path, sha256, bytes) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (source_id, path) DO UPDATE SET sha256 = EXCLUDED.sha256 RETURNING id",
            (self.source_id, str(path.relative_to(self.root)), hashlib.sha256(data).hexdigest(),
             len(data)),
        )  # fmt: skip

    def item_set(self, slug: str, path: Path, rows: list[tuple[str, dict]], note: str) -> int:
        set_id = self._one(
            "INSERT INTO item_set (source_id, source_file_id, slug, note) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (source_id, slug) DO UPDATE SET note = EXCLUDED.note RETURNING id",
            (self.source_id, self.file(path), slug, note),
        )
        self.conn.cursor().executemany(
            "INSERT INTO item (item_set_id, item_key, facets) VALUES (%s, %s, %s) "
            "ON CONFLICT (item_set_id, item_key) DO NOTHING",
            [(set_id, key, json.dumps(facets)) for key, facets in rows],
        )
        return len(rows)

    def _order(self, slug: str, model: str, kind: str, n: int, path: str, facets: dict):
        """An order, one lot and one import run for a set of shipped rows. None if present."""
        if self.conn.execute("SELECT 1 FROM run WHERE source_path = %s", (path,)).fetchone():
            return None
        spec = {"route_model_id": model, "api_provider": "external", "via": "authors-upstream"}
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        setup_id = self._one(
            "INSERT INTO setup (content_hash, route_model_id, api_provider) VALUES (%s, %s, "
            "'external') ON CONFLICT (content_hash) DO UPDATE SET content_hash = "
            "EXCLUDED.content_hash RETURNING id",
            (digest, model),
        )
        order_id = self._one(
            'INSERT INTO "order" (protocol_id, setup_id, slug, kind, facets) '
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (self.protocol_id, setup_id, slug, kind, json.dumps(facets)),
        )
        lot_id = self._one(
            "INSERT INTO lot (order_id, content_hash, hash_scheme, n_items) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (order_id, hashlib.sha256(path.encode()).hexdigest(), SCHEME, n),
        )
        run_id = self._one(
            "INSERT INTO run (lot_id, mode, state, status, source_path, source_id) "
            "VALUES (%s, 'import', 'finished', 'completed', %s, %s) RETURNING id",
            (lot_id, path, self.source_id),
        )
        return setup_id, lot_id, run_id

    def _store(self, ids, rows: list[dict], sources: dict | None = None) -> dict:
        """rows: item_key, sample, extra, source_key. Returns (item_key, sample) -> response id."""
        setup_id, lot_id, run_id = ids
        out = {}
        for row in rows:
            digest = hashlib.sha256(
                f"{lot_id}|{row['item_key']}|{row['sample']}".encode()
            ).hexdigest()
            request_id = self._one(
                "INSERT INTO request (project_id, setup_id, hash_scheme, request_hash, "
                "sample_index) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (self.project_id, setup_id, SCHEME, digest, row["sample"]),
            )
            response_id = self._one(
                "INSERT INTO response (request_id, run_id, status, extra) "
                "VALUES (%s, %s, 'ok', %s) RETURNING id",
                (request_id, run_id, _js(row["extra"])),
            )
            source = (sources or {}).get((row["item_key"], row["sample"]))
            item_id = self._one(
                "INSERT INTO lot_item (lot_id, request_id, item_key, sample_index, "
                "source_response_id) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (lot_id, request_id, row["item_key"], row["sample"], source),
            )
            self.conn.execute(
                "INSERT INTO run_item (run_id, lot_item_id, outcome, response_id) "
                "VALUES (%s, %s, 'ok', %s)",
                (run_id, item_id, response_id),
            )
            out[(row["item_key"], row["sample"])] = response_id
        return out

    def run(self) -> dict:
        stats = {"generation_rows": 0, "coded_rows": 0, "models": 0}
        data = self.root / EXP / "data" / "experiment_1"
        norms = _rows(data / "human_norms.csv")
        stats["words"] = self.item_set(
            "words-with-human-norms", data / "human_norms.csv",
            [(r["word"], {k: float(v) for k, v in r.items() if k != "word"}) for r in norms],
            "The 293 abstract words with the human share per category.",
        )  # fmt: skip
        gold = _rows(data / "coding_human_ground_truth.csv")
        stats["gold_labels"] = self.item_set(
            "coding-human-ground-truth", data / "coding_human_ground_truth.csv",
            [(f"{r['word']}|{r['property']}", {"label": r["label"]}) for r in gold],
            "Human labels for word-property pairs: the coder benchmark's gold standard.",
        )  # fmt: skip
        for name in ("generation_prompt.txt", "coding_prompt.txt"):
            self.file(data / name)

        gen_dir = self.root / EXP / "generations" / "exp1"
        models = sorted({re.sub(r"_run_\d+\.csv$", "", p.name) for p in gen_dir.glob("*.csv")})
        for model in models:
            rows = []
            for path in sorted(gen_dir.glob(f"{model}_run_*.csv")):
                sample = int(re.search(r"_run_(\d+)\.csv$", path.name).group(1))
                self.file(path)
                for r in _rows(path):
                    extra = {"properties": _list(r["properties"]), "parsed_only": True}
                    if r.get("response"):
                        extra["response"] = r["response"]
                    rows.append({"item_key": r["word"].strip(), "sample": sample, "extra": extra})
            ids = self._order(f"upstream-gen-{model}", model, "elicitation", len(rows),
                              f"upstream:generations/exp1/{model}", {"subject": model})  # fmt: skip
            if ids is None:
                continue
            answers = self._store(ids, rows)
            stats["generation_rows"] += len(rows)
            stats["models"] += 1

            coded = []
            for path in sorted((self.root / EXP / "coded_generations" / "exp1" / model).glob("*.csv")):
                m = re.search(r"_coded_with_(.+)_run_(\d+)\.csv$", path.name)
                self.file(path)
                for r in _rows(path):
                    coded.append({
                        "item_key": r["word"].strip(), "sample": int(m.group(2)),
                        "extra": {"properties": _list(r["properties"]), "codes": _list(r["codes"]),
                                  "frequencies": _list(r["frequencies"]), "parsed_only": True},
                    })  # fmt: skip
            if coded:
                ids = self._order(f"upstream-code-{model}-{m.group(1)}", m.group(1), "coding",
                                  len(coded), f"upstream:coded_generations/exp1/{model}",
                                  {"subject": model})  # fmt: skip
                self._store(ids, coded, sources=answers)
                stats["coded_rows"] += len(coded)
            self.conn.commit()
        self.conn.commit()
        return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("repo", type=Path)
    p.add_argument("--project", default="grounding-gap")
    args = p.parse_args(argv)
    with db.connect() as conn:
        db.migrate(conn)
        for key, n in Upstream(conn, args.repo, args.project).run().items():
            print(f"{key}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
