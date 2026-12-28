"""Importer tests against the harness's own smoke runs (reference/harness/live_smoke).

They need a Postgres server (docker compose up -d); without one they are skipped.
"""

import json
import os
from pathlib import Path

import psycopg
import pytest

from belt import db
from belt.importers.harness import Importer, classify, harness_request_hash

FIXTURE = Path(__file__).resolve().parents[1] / "reference" / "harness" / "live_smoke"


@pytest.fixture
def conn():
    name = f"belt_test_{os.getpid()}"
    try:
        admin = psycopg.connect(db.dsn(), autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("no Postgres at BELT_DSN")
    admin.execute(f"DROP DATABASE IF EXISTS {name}")
    admin.execute(f"CREATE DATABASE {name}")
    c = psycopg.connect(db.dsn().rsplit("/", 1)[0] + "/" + name)
    db.migrate(c)
    yield c
    c.close()
    admin.execute(f"DROP DATABASE {name}")
    admin.close()


def count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def test_request_hash_matches_what_the_harness_logged():
    lines = (FIXTURE / "anthropic_sync.jsonl").read_text(encoding="utf-8").splitlines()
    header, requests = json.loads(lines[0]), [json.loads(x) for x in lines[1:] if x.strip()]
    logged = set()
    for calls in (FIXTURE / "runs" / header["name"]).glob("*/calls.jsonl"):
        logged |= {json.loads(x)["request_hash"] for x in calls.read_text().splitlines() if x}
    assert logged
    assert {harness_request_hash(header, r) for r in requests} == logged


def test_classify_uses_first_matching_rule():
    rules = [("probe", "probe"), ("code", "coding")]
    assert classify("reasoning-probe", rules) == "probe"
    assert classify("exp1_code", rules) == "coding"
    assert classify("exp1_gen", rules) == "elicitation"
    assert (
        classify("jev_coder", [("^jev_bench", "calibration")], "jev_bench_paper") == "calibration"
    )


def test_import_smoke_runs(conn):
    report = Importer(conn, FIXTURE, "smoke").run(batch_dirs=["."])
    assert report.runs == 19
    assert count(conn, "SELECT count(*) FROM run") == 19
    # Every row of every run is accounted for, and every cached row points at a response.
    assert count(conn, "SELECT count(*) FROM run_item") == report.run_items
    assert count(conn, "SELECT count(*) FROM run_item WHERE response_id IS NULL") == 0
    # A cached row's response was collected by a different, earlier run.
    assert (
        count(
            conn,
            "SELECT count(*) FROM run_item i JOIN response r ON r.id = i.response_id "
            "WHERE i.outcome = 'cached' AND r.run_id = i.run_id",
        )
        == 0
    )
    # Two runs of identical content are two runs of one lot.
    assert (
        count(
            conn,
            "SELECT count(DISTINCT u.lot_id) FROM run u JOIN lot l ON l.id = u.lot_id "
            'JOIN "order" o ON o.id = l.order_id WHERE o.slug = %s',
            "live-anthropic-sync",
        )
        == 1
    )


def test_import_is_idempotent(conn):
    Importer(conn, FIXTURE, "smoke").run(batch_dirs=["."])
    before = count(conn, "SELECT count(*) FROM response")
    again = Importer(conn, FIXTURE, "smoke").run(batch_dirs=["."])
    assert again.runs == 0 and again.skipped_runs == 19
    assert count(conn, "SELECT count(*) FROM response") == before


def test_propose_sources_takes_the_longest_matching_stem():
    from belt.importers.link_sources import propose_sources

    elicitation = {1: "exp1-gen-gemma-3-4b-it", 2: "exp1-gen-gemma-3-4b-it-temp0.55"}
    coding = {
        10: "exp1-code-gemma-3-4b-it-flashlite",
        11: "exp1-code-gemma-3-4b-it-temp0.55-flashlite",
        12: "exp1-code-gemma-3-4b-it-temp0.55",
        13: "exp1-recode-gemma-3-4b-it-flashlite",
    }
    assert propose_sources(coding, elicitation) == {10: 1, 11: 2, 12: 2}


def test_a_link_needs_the_properties_to_appear_in_the_source_response():
    from belt.importers.link_sources import codes

    prompt = "Classify each property.\n\nAbstract word: ability\nProperties: skill, test, athlete"
    assert codes(prompt, "word: ability\nproperties: Skill, test,  athlete, practice")
    assert not codes(prompt, "word: ability\nproperties: skill, exam, athlete, practice")
    assert not codes("no label line", "anything")


def test_split_properties_reads_the_last_properties_line():
    from belt.importers.link_sources import split_properties, unit_text_key

    text = "properties: hug, friends, joy, sun\nword: ability\n**Properties:** Skill, *test* , a-b"
    assert split_properties(text) == ["Skill", "test", "a-b"]
    assert split_properties("no such line") == []
    assert unit_text_key(" Rabbit’s  Foot ") == "rabbit s foot"


def test_template_pattern_matches_renderings_only():
    from belt.importers.recover import template_pattern

    pat = template_pattern("For '{word}', list four.\nWord: {word}\nProperties: {properties}")
    assert pat.fullmatch("For 'joy', list four.\nWord: joy\nProperties: a, b")
    assert not pat.fullmatch("For 'joy', list four.\nWord: grief\nProperties: a, b")
    assert not pat.fullmatch("For 'joy', list five.\nWord: joy\nProperties: a, b")


def test_skeleton_keeps_shared_lines_and_marks_varying_ones():
    from belt.importers.recover import skeleton

    assert skeleton(["Rate it.\nWord: joy.", "Rate it.\nWord: grief."]) == [
        "Rate it.", {"start": "Word: ", "end": "."},
    ]  # fmt: skip


def test_model_slug_groups_route_spellings():
    from belt.importers.recover import model_slug

    assert model_slug("anthropic/claude-haiku-5.5") == model_slug("claude-haiku-5-5")
    assert model_slug("deepseek-ai/DeepSeek-V4.1-Flash-1017") == "deepseek-v4-1-flash-1017"
    # A quantised build is its own model; so is anything from someone else's shipped data.
    assert (
        model_slug("lmstudio-community/Meta-Llama-3.1-70B-Instruct-GGUF:Q8_0")
        == "llama-3-1-70b-q8-0"
    )
    assert model_slug("meta-llama/llama-3.1-70b-instruct") == "llama-3-1-70b"
    assert model_slug("llama-3.1-70b", "external") == "external/llama-3-1-70b"
