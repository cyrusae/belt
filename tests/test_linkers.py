"""Linker tests on a tiny harness-style repo built on disk. Need Postgres, like the importer's."""

import json

import pytest

from belt.importers.harness import GROUNDING_GAP_KINDS, Importer, harness_request_hash
from belt.importers.link_sources import link, link_gold, link_units
from belt.importers.recover import propose_models, recover_templates
from tests.test_import_harness import conn, count  # noqa: F401  (conn is a fixture)

GEN = "For the word '{word}', give four properties.\nword: sympathy\nproperties: a, b, c, d"
CODE = "Classify each property.\n\nAbstract word: {word}\nProperties: {properties}"


def write_run(root, name, stamp, header, requests, answers):
    """One harness run folder. `answers`: item_id -> response text (None = error row)."""
    folder = root / "runs" / name / stamp
    folder.mkdir(parents=True)
    batch = {"name": name, **header}
    (folder / "batch.json").write_text(json.dumps({**batch, "requests": requests}))
    rows = []
    for req in requests:
        text = answers[req["item_id"]]
        rows.append({
            "batch": name, "item_id": req["item_id"], "condition": req["condition"],
            "run": req["run"], "seed": req.get("seed"), "params": req.get("params"),
            "temperature": 0, "status": "ok" if text is not None else "error",
            "response_text": text, "request_hash": harness_request_hash(batch, req),
            "cost_usd": 0.001, "timestamp_start": f"2026-12-01T00:00:{len(rows):02d}+00:00",
        })  # fmt: skip
    (folder / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (folder / "manifest.json").write_text(json.dumps({
        "batch": name, "account": "t", "config": {"batch": batch}, "state": "finished",
        "status": "completed", "started": f"2026-12-01T00:00:00.{stamp}+00:00",
        "total_cost_usd": 0.001 * len(rows),
    }))  # fmt: skip


def chat(item_id, condition, text, run=0):
    return {"item_id": item_id, "condition": condition, "run": run, "seed": 0,
            "messages": [{"role": "user", "content": text}], "params": {"temperature": 0}}  # fmt: skip


@pytest.fixture
def repo(tmp_path, conn):  # noqa: F811
    root = tmp_path / "study"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "gen.txt").write_text(GEN)
    (root / "prompts" / "code.txt").write_text(CODE)
    subject = {"model": "lab/Subject-1", "provider": "hf", "provider_pin": ["x"]}
    coder = {"model": "lab/coder", "provider": "openrouter", "provider_pin": ["y"]}
    write_run(root, "exp1-gen-m1", "1", subject,
              [chat(w, "exp1_gen", GEN.replace("{word}", w), run=1) for w in ("joy", "grief")],
              {"joy": "word: joy\nproperties: sun, hug, smile, laugh",
               "grief": "word: grief\nproperties: tears, loss, black, rain"})  # fmt: skip

    def code(word, props):
        return CODE.replace("{word}", word).replace("{properties}", props)

    write_run(root, "exp1-code-m1-coder", "2", coder,
              [chat("m1|1|joy", "exp1_code", code("joy", "sun, hug, smile, laugh")),
               # Claims to code grief, but lists properties grief's response never gave.
               chat("m1|1|grief", "exp1_code", code("grief", "tears, loss, black, storm"))],
              {"m1|1|joy": "sun: Association", "m1|1|grief": "tears: Association"})  # fmt: skip
    write_run(
        root,
        "coder_bench_coder",
        "3",
        coder,
        [chat("joy|0", "coder_bench", code("joy", "sun, hug"))],
        {"joy|0": "sun: A"},
    )
    jev = {"model": "lab/jev", "provider": "openrouter", "provider_pin": ["z"]}
    write_run(root, "jev-label-all", "4", jev,
              [{"kind": "decision", "item_id": f"000{i}|joy|{p}", "condition": "jev_coder",
                "run": 0, "seed": None, "state": f"Abstract word: joy\nProperty: {p}",
                "questions": {"category": {"type": "choice"}}}
               for i, p in enumerate(("Sun", "moon"))],
              {"0000|joy|Sun": "{}", "0001|joy|moon": "{}"})  # fmt: skip
    Importer(conn, root, "study", kind_rules=GROUNDING_GAP_KINDS).run()
    return root


def test_link_accepts_only_items_whose_properties_match_the_source(conn, repo):  # noqa: F811
    stats = link(conn, "study")
    assert stats["items_linked"] == 1
    assert stats["items_where_text_did_not_match"] == 1
    linked = conn.execute(
        "SELECT li.item_key, r.response_text FROM lot_item li "
        "JOIN response r ON r.id = li.source_response_id"
    ).fetchall()
    assert linked == [("m1|1|joy", "word: joy\nproperties: sun, hug, smile, laugh")]


def test_link_units_gives_each_pair_a_unit_and_its_source_responses(conn, repo):  # noqa: F811
    stats = link_units(conn, "study", "jev_coder")
    assert stats["units"] == 2
    assert stats["units_with_a_source_response"] == 1  # "moon" was never given for joy
    assert count(conn, "SELECT count(*) FROM lot_item_unit") == 2
    sources = conn.execute(
        "SELECT u.unit_key, r.response_text FROM unit u JOIN unit_source s ON s.unit_id = u.id "
        "JOIN response r ON r.id = s.response_id"
    ).fetchall()
    assert [(k, t.split("\n")[0]) for k, t in sources] == [("joy\tsun", "word: joy")]
    assert link_units(conn, "study", "jev_coder")["items_examined"] == 0  # repeatable


def test_link_gold_points_calibration_items_at_gold_rows(conn, repo):  # noqa: F811
    source = conn.execute("INSERT INTO source (slug) VALUES ('shared') RETURNING id").fetchone()[0]
    item_set = conn.execute(
        "INSERT INTO item_set (source_id, slug) VALUES (%s, 'gold') RETURNING id", (source,)
    ).fetchone()[0]
    for key in ("joy|Sun", "joy|hug", "grief|tears"):
        conn.execute("INSERT INTO item (item_set_id, item_key) VALUES (%s, %s)", (item_set, key))
    stats = link_gold(conn, "study", "gold")
    assert stats["items_linked"] == 1 and stats["refs_added"] == 2
    used = conn.execute(
        "SELECT i.item_key FROM lot_item_ref r JOIN item i ON i.id = r.item_id ORDER BY 1"
    ).fetchall()
    assert sorted(used) == [("joy|Sun",), ("joy|hug",)]


def test_recover_matches_template_files_and_proposes_models(conn, repo):  # noqa: F811
    stats = recover_templates(conn, "study", repo / "prompts")
    assert stats["orders_matched_to_a_file"] == 3
    assert stats["orders_given_a_skeleton"] == 1  # the decision-style order has no file
    names = dict(conn.execute(
        'SELECT o.slug, t.name FROM "order" o JOIN template t ON t.id = o.template_id'
    ).fetchall())  # fmt: skip
    assert names["exp1-gen-m1"] == "gen.txt"
    assert names["exp1-code-m1-coder"] == names["coder_bench_coder"] == "code.txt"
    propose_models(conn)
    assert count(conn, "SELECT count(*) FROM setup WHERE model_id IS NULL") == 0
    assert count(conn, "SELECT count(*) FROM model WHERE slug = 'subject-1'") == 1


def test_responses_from_someone_elses_data_have_no_request(conn, repo):  # noqa: F811
    from belt.importers.link_sources import link_external
    from belt.importers.upstream_grounding_gap import Upstream

    exp = repo / "upstream" / "property_generation_experiments"
    data = exp / "data" / "experiment_1"
    data.mkdir(parents=True)
    (data / "human_norms.csv").write_text("word,SM\njoy,0.5\n")
    (data / "coding_human_ground_truth.csv").write_text(
        "word,property,label\njoy,sun,association\n"
    )
    (data / "generation_prompt.txt").write_text("p")
    (data / "coding_prompt.txt").write_text("p")
    (exp / "generations" / "exp1").mkdir(parents=True)
    (exp / "generations" / "exp1" / "old-model_run_1.csv").write_text(
        "word,response,properties\njoy,,\"['sun', 'hug', 'smile', 'laugh']\"\n"
    )
    (exp / "coded_generations" / "exp1" / "old-model").mkdir(parents=True)
    (
        exp / "coded_generations" / "exp1" / "old-model" / "old-model_coded_with_c_run_1.csv"
    ).write_text('word,properties,codes,frequencies\njoy,"[\'sun\']","[\'association\']","[1.0]"\n')
    stats = Upstream(conn, repo, "study").run()
    assert stats["generation_rows"] == 1 and stats["coded_rows"] == 1
    rows = conn.execute(
        "SELECT r.request_id, f.path FROM response r JOIN source_file f ON f.id = r.source_file_id"
    ).fetchall()
    assert sorted(path.split("/")[1] for _, path in rows) == ["coded_generations", "generations"]
    assert all(request_id is None for request_id, _ in rows)
    assert count(conn, "SELECT count(*) FROM request WHERE hash_scheme = 'external-v1'") == 0
    # The authors' coded row points at the generation row it codes.
    assert (
        count(
            conn,
            "SELECT count(*) FROM lot_item li JOIN response r "
            "ON r.id = li.source_response_id WHERE r.request_id IS NULL",
        )
        == 1
    )
    # A response must come from a request or from a file, never neither.
    import psycopg

    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO response (run_id, status) SELECT min(id), 'ok' FROM run")
    conn.rollback()
    link_external(conn, "study")  # runs cleanly over request-less responses
