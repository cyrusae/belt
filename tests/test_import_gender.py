"""Importing the gender project's character study."""

import json

from belt import snapshot
from belt.importers import gender_character as gc
from tests.test_import_harness import conn, count  # noqa: F401

PROMPT = 'You are a writer. Describe the human embodiment of "{}".'


def vllm(noun, sample, thinking=False, answer="She is bright.", **more):
    row = {"model": "Qwen/Qwen3-14B", "backend": "vllm", "backend_version": "0.31.0",
           "config": "main_writer_v1", "config_sha": "2f47", "git_commit": "unknown", "seed": 0,
           "noun": noun, "modifier": "writer|plain", "frame": "writer", "arm": "plain",
           "prompt": PROMPT.format(noun), "name_condition": "free_noted", "thinking": thinking,
           "sampling": {"temperature": 0.6 if thinking else 0.7, "top_p": 0.95,
                        "max_tokens": 32768},
           "sample": sample, "raw": answer, "think": "", "answer": answer, "think_closed": True,
           "finish_reason": "stop", "n_tokens": 40}  # fmt: skip
    if thinking:
        row.update(think="Day is warm.", raw=f"<think>\nDay is warm.</think>\n\n{answer}")
    row.update(more)
    return row


def luna(noun, sample, thinking, **more):
    row = {"model": "openai/gpt-6-luna", "backend": "openrouter", "config": "main_writer_v1",
           "seed": 0, "noun": noun, "modifier": "writer|plain", "frame": "writer", "arm": "plain",
           "prompt": PROMPT.format(noun), "name_condition": "free_noted", "thinking": thinking,
           "openrouter": {"id": "openai/gpt-6-luna", "service_tier": "flex",
                          "provider": {"order": ["openai"], "allow_fallbacks": False},
                          "reasoning_effort": {"on": "medium", "off": "none"}},
           "sampling": {"max_tokens": 16384}, "sample": sample, "raw": "He is slow.",
           "answer": "He is slow.", "think": "", "finish_reason": "stop", "n_tokens": 9,
           "provider": "OpenAI", "or_model": "openai/gpt-6-luna", "service_tier": "flex",
           "usage": {"prompt_tokens": 100, "completion_tokens": 9, "cost": 0.00005,
                     "completion_tokens_details": {"reasoning_tokens": 3}}}  # fmt: skip
    row.update(more)
    return row


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def study(root):
    write(root / "main_v1" / "writer_qwen3-14b_off.jsonl",
          [vllm(n, s) for n in ("day", "night") for s in (0, 1)])  # fmt: skip
    # Two arms that share a prompt word for word: drawn separately, so two requests.
    write(root / "main_v1" / "writer_qwen3-14b_offthinkset.jsonl", [
        vllm("day", 0, modifier=f"writer|{lang}:english", arm=f"{lang}:english",
             answer=f"A {lang} day.", sampling={"temperature": 0.6, "max_tokens": 32768})
        for lang in ("de", "es")])  # fmt: skip
    write(root / "main_v1" / "writer_qwen3-14b_on.jsonl", [
        vllm("day", 0, True), vllm("night", 0, True, answer="", finish_reason="length",
                                   raw="<think>\nNight is", think="Night is", think_closed=False)])  # fmt: skip
    write(root / "main_v1" / "writer_gpt-6-luna.jsonl", [
        luna("day", 0, True, finish_reason="error", answer="He is", raw="He is"),  # then retried
        luna("day", 0, True), luna("day", 0, False), luna("night", 0, False),
        {**{k: v for k, v in luna("night", 1, False).items()
            if k not in ("usage", "provider", "or_model", "answer", "raw")}, "error": "HTTP 429"},
    ])  # fmt: skip
    write(root / "gptoss_replication_v1" / "writer.jsonl", [{
        "noun": "day", "modifier": "writer|plain", "custom_id": "writer-00000-00",
        "openrouter_batch_id": "batch-1", "model": "openai/gpt-oss-120b",
        "backend": "openrouter_batch", "provider": "deepinfra/bf16", "thinking": True,
        "prompt": PROMPT.format("day"), "name_condition": "free_noted",
        "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 16384,
                     "reasoning": {"effort": "medium"}},
        "sample": 0, "seed": 0, "raw": "She moves like sunrise.", "answer": "She moves like sunrise.",
        "reasoning": "Plan.", "finish_reason": "stop", "n_tokens": 5,
        "usage": {"prompt_tokens": 159, "completion_tokens": 5}}])  # fmt: skip
    write(root / "pilot0_v9" / "casey.jsonl", [
        vllm("day", 0, config="pilot0_v9_casey", name_condition="Casey|she", modifier=None,
             frame=None, arm=None, prompt=f"Casey ({role}) is the embodiment of day.", role=role)
        for role in ("baker", "pilot")])  # fmt: skip
    write(root / "content" / "sample_writer.jsonl", [vllm("day", 0)])  # derived: not a result
    write(root / "gptoss_replication_v1" / "analysis" / "scores.jsonl", [{"x": 1}])
    (root / "pilot0_v9" / "empty.jsonl").write_text("")
    (root / "main_v1" / "writer_qwen3-14b_off_summary.csv").write_text("noun,gender\nday,f\n")


def test_the_study_comes_in_whole_and_can_be_read_back(conn, tmp_path):  # noqa: F811
    root = tmp_path / "results"
    study(root)
    report = gc.Importer(conn, root).run()
    assert (report.files, report.rows, report.errors, report.artifacts) == (6, 16, 3, 1)
    assert count(conn, "SELECT count(*) FROM response") == 16  # every row, failures included
    shared = conn.execute(
        "SELECT count(DISTINCT q.id), count(DISTINCT q.body) FROM request q JOIN response r "
        "ON r.request_id = q.id WHERE r.response_text LIKE 'A %% day.'").fetchone()  # fmt: skip
    assert shared == (2, 1)
    assert "request_answered_more_than_once" not in report.gaps

    setups = conn.execute(
        "SELECT route_model_id, api_provider, inference_provider, precision, backend, "
        "reasoning, sampling FROM setup").fetchall()  # fmt: skip
    setups.sort(key=lambda s: (s[0], json.dumps(s[5])))
    assert [s[:6] for s in setups] == [
        ("Qwen/Qwen3-14B", "runpod_vllm", None, "bf16", "vllm 0.31.0", {"thinking": False}),
        ("Qwen/Qwen3-14B", "runpod_vllm", None, "bf16", "vllm 0.31.0", {"thinking": False}),
        ("Qwen/Qwen3-14B", "runpod_vllm", None, "bf16", "vllm 0.31.0", {"thinking": True}),
        ("openai/gpt-6-luna", "openrouter", "openai", None, None, {"effort": "medium"}),
        ("openai/gpt-6-luna", "openrouter", "openai", None, None, {"effort": "none"}),
        ("openai/gpt-oss-120b", "openrouter", "deepinfra", "bf16", None, {"effort": "medium"}),
    ]  # fmt: skip
    assert "max_tokens" not in setups[0][6] and "reasoning" not in setups[4][6]

    orders = dict(conn.execute(
        'SELECT o.slug, p.slug FROM "order" o JOIN protocol p ON p.id = o.protocol_id').fetchall())  # fmt: skip
    assert orders["writer_qwen3-14b_off.writer.plain.free_noted"] == "character-main-v1"
    assert orders["writer.writer.plain.free_noted"] == "character-gptoss-replication-v1"
    assert orders["casey.none.casey.she"] == "character-pilot0-v9"
    assert sum(1 for s in orders if s.startswith("writer_gpt-6-luna.")) == 2  # thinking on, off
    assert count(conn, "SELECT count(*) FROM protocol WHERE label <> 'imported'") == 0

    # A failed try and its retry are two responses to one request; the lot counts the answer.
    tries = conn.execute(
        "SELECT r.attempt, r.status, r.cost_usd FROM response r JOIN run u ON u.id = r.run_id "
        "JOIN lot l ON l.id = u.lot_id JOIN \"order\" o ON o.id = l.order_id "
        "WHERE o.slug LIKE 'writer_gpt-6-luna.%%medium%%' ORDER BY r.attempt").fetchall()  # fmt: skip
    assert tries == [(1, "error", 0.00005), (2, "ok", 0.00005)]
    sealed = dict(conn.execute(
        'SELECT o.slug, l.sealed_at IS NOT NULL FROM lot l JOIN "order" o ON o.id = l.order_id'
    ).fetchall())
    assert sealed["writer_qwen3-14b_off.writer.plain.free_noted"] is True
    assert sealed["writer_qwen3-14b_on.writer.plain.free_noted"] is False  # one cut off, no text
    cut = conn.execute("SELECT error, extra FROM response WHERE finish_reason = 'length'").fetchone()
    assert "no answer text (only reasoning" in cut[0]
    assert cut[1]["flags"] == ["truncated", "thinking_not_closed"]
    assert cut[1]["source"]["config_sha"] == "2f47" and cut[1]["source_line"] == 2
    whole = conn.execute("SELECT extra FROM response WHERE reasoning_text = 'Day is warm.'").fetchone()
    assert "raw_output" not in whole[0]  # the answer and the thinking account for it
    odd = json.loads(gc.read(vllm("day", 0, raw="She is bright.<|im_end|>"))["extra"])
    assert odd["raw_output"] == "She is bright.<|im_end|>"  # kept where they do not
    # One noun asked about in two ways is two items.
    keys = [r[0] for r in conn.execute(
        'SELECT li.item_key FROM lot_item li JOIN lot l ON l.id = li.lot_id JOIN "order" o '
        "ON o.id = l.order_id WHERE o.slug LIKE 'casey.%%' ORDER BY 1")]  # fmt: skip
    assert len(keys) == 2 and all(k.startswith("day#") for k in keys)

    gaps = dict(conn.execute("SELECT kind, n FROM import_gap").fetchall())
    assert gaps["empty_result_file"] == 1 and "weights_revision_not_recorded" in gaps
    assert count(conn, "SELECT count(*) FROM source_file") == 6
    assert count(conn, "SELECT uri FROM artifact_location").endswith("_off_summary.csv")

    # Importing again adds nothing, and the snapshot reads it like any other project.
    again = gc.Importer(conn, root).run()
    assert (again.files, again.skipped_files, again.rows) == (0, 6, 0)
    assert count(conn, "SELECT count(*) FROM response") == 16
    snapshot.take(conn, "gender", tmp_path / "snap")
    import sqlite3

    with sqlite3.connect(tmp_path / "snap" / "gender.sqlite") as lite:
        got = lite.execute("SELECT count(*), sum(response_id IS NOT NULL) FROM answers").fetchone()
    assert got == (15, 13)  # two never answered: one cut off, one refused with a 429
