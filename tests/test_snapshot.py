"""A project as one SQLite file."""

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from belt import snapshot, submit
from tests.hostile import Hostile, provider_good
from tests.test_approvals import FakeBot
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import approve, go, lot_of, world  # noqa: F401


def asking(what: str, n: int) -> list[dict]:
    return [{"item_key": f"{what}-{i}", "messages": [{"role": "user", "content": f"{what} {i}."}]}
            for i in range(n)]  # fmt: skip


def rows(path, sql, *args):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as lite:
        return lite.execute(sql, args).fetchall()


@pytest.fixture
def ran(conn, world):  # noqa: F811
    """One lot answered after a failed try, one lot untouched, and another project."""
    lot_id = lot_of(conn, 3)
    approve(conn, world, [lot_id, lot_of(conn, order="later", items=asking("Name", 2))])
    with Hostile(lambda path, n: "error_429" if n == 0 else "ok", good=provider_good) as server:
        go(server, lot_id)
    submit.create_project(conn, "elsewhere")
    conn.commit()
    return lot_id


def test_a_snapshot_holds_the_project_and_can_be_read_with_nothing_but_sqlite(conn, ran, tmp_path):  # noqa: F811
    done = snapshot.take(conn, "trial", tmp_path)
    path = tmp_path / "trial.sqlite"
    assert done["written"] and done["path"] == str(path) and done["rows"]["response"] == 4
    assert not list(tmp_path.glob(".*partial"))  # the file appears whole

    assert rows(path, "SELECT count(*), sum(status = 'ok') FROM response") == [(4, 3)]
    asked = rows(path, "SELECT body FROM request ORDER BY id LIMIT 1")[0][0]
    assert json.loads(asked)["messages"][0]["content"] == "Rate 0."
    # One row per lot item, with the answer that counts, and unanswered items kept.
    answers = rows(path, "SELECT order_slug, item_key, response_text, model, cost_usd "
                         "FROM answers ORDER BY lot_item_id")  # fmt: skip
    assert len(answers) == 5 and answers[0][:3] == ("ratings", "noun-0", "Rating: 7")
    assert answers[0][4] == pytest.approx(0.00002) and answers[4][2] is None
    summary = rows(path, "SELECT order_slug, n_items, answered, tries, failed_tries, "
                         "sealed_at IS NOT NULL FROM lot_summary ORDER BY lot_id")  # fmt: skip
    assert summary == [("ratings", 3, 3, 4, 1, 1), ("later", 2, 0, 0, 0, 0)]
    assert rows(path, "SELECT flags FROM response WHERE status = 'ok' LIMIT 1") == [("[]",)]
    # It says what it is.
    said = snapshot.info(path)
    assert said["project"] == "trial" and said["schema"].startswith("00")
    assert "raw answers" in said["left_out"] and "who approved" in said["left_out"]
    described = dict(rows(path, "SELECT name, about FROM snapshot_table"))
    assert "frozen, hashed set of requests" in described["lot"] and "answers" in described
    with pytest.raises(sqlite3.OperationalError):  # opened for reading only
        rows(path, "DELETE FROM response")


def test_what_is_personal_or_secret_stays_out_unless_asked_for(conn, ran, tmp_path):  # noqa: F811
    snapshot.take(conn, "trial", tmp_path)
    path = tmp_path / "trial.sqlite"
    tables = {r[0] for r in rows(path, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & {"client", "approval_tap", "owed_notice", "approval_request"}
    columns = lambda t: {r[1] for r in rows(path, f"PRAGMA table_info({t})")}
    assert not columns("approval") & {"approver", "approver_name", "channel_id", "message_id"}
    assert not columns("run") & {"account", "key_tag"} and "raw" not in columns("response")
    assert rows(path, "SELECT status, kind FROM approval ORDER BY requested_at")[-1] == (
        "approved", "plan")  # fmt: skip
    everything = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert b"sk-or-test" not in everything and b"cyrus" not in everything

    snapshot.take(conn, "trial", tmp_path, private=True, with_raw=True)
    assert {"approver", "channel_id"} <= columns("approval") and "key_tag" in columns("run")
    raw = rows(path, "SELECT raw FROM response WHERE status = 'ok' LIMIT 1")[0][0]
    assert json.loads(raw)["id"] == "gen-1"
    assert rows(path, "SELECT approver_name FROM approval WHERE kind = 'plan'") == [("cyrus",)]


def test_only_this_project_and_only_when_something_changed(conn, ran, tmp_path):  # noqa: F811
    first = snapshot.take_all(conn, tmp_path)
    assert [d["project"] for d in first] == ["trial"]  # "elsewhere" has no lots
    assert rows(tmp_path / "trial.sqlite", "SELECT slug FROM project") == [("trial",)]
    again = snapshot.take_all(conn, tmp_path)
    assert again[0]["written"] is False and again[0]["taken_at"] == first[0]["taken_at"]

    other = lot_of(conn, order="more", items=asking("Weigh", 1))
    approve(conn, FakeBot(), [other], ceiling=6)
    with Hostile("ok", good=provider_good) as server:
        go(server, other)
    third = snapshot.take_all(conn, tmp_path)
    assert third[0]["written"] and third[0]["rows"]["response"] == 5

    stamped = snapshot.take(conn, "trial", tmp_path, stamp=True,
                            now=datetime(2027, 1, 2, 3, 4, 5, tzinfo=UTC))  # fmt: skip
    assert stamped["dated_copy"].endswith("trial-20270102T030405Z.sqlite")
    assert rows(stamped["dated_copy"], "SELECT count(*) FROM response") == [(5,)]
    with pytest.raises(snapshot.NoSuchProject):
        snapshot.take(conn, "nowhere", tmp_path)
    assert snapshot.main(["nowhere", "--out", str(tmp_path)]) == 1


def test_the_service_writes_snapshots_where_it_is_told(conn, ran, tmp_path, monkeypatch):  # noqa: F811
    from belt import app

    monkeypatch.setenv("BELT_SNAPSHOT_DIR", str(tmp_path / "out"))
    assert [d["written"] for d in app.snapshot_once()] == [True]
    assert [d["written"] for d in app.snapshot_once()] == [False]  # nothing new
    assert (tmp_path / "out" / "trial.sqlite").exists()
