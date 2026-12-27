"""Looking at what a lot holds: counts, samples, repeats, spend."""

import json

from fastapi.testclient import TestClient

from belt import clients, reading
from belt.app import app
from tests.hostile import Hostile, completion, provider_good
from tests.test_import_harness import conn  # noqa: F401
from tests.test_runner import approve, go, lot_of, world  # noqa: F401


def test_counts_samples_and_pages_of_a_lot(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 6)
    approve(conn, world, [lot_id], concurrency=1)
    long = json.dumps(completion("word " * 1000)).encode()
    cut = json.dumps(
        {
            **completion("Rating"),
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "Rating", "reasoning": "hm " * 10},
                }
            ],
        }
    )
    bodies = [provider_good(""), long, cut.encode()]
    turn = iter(range(100))
    with Hostile(lambda path, n: "error_500_html" if n == 3 else "ok",
                 good=lambda path: bodies[next(turn) % 3]) as server:  # fmt: skip
        go(server, lot_id)

    seen = reading.stats(conn, lot_id)
    assert (seen["items"], seen["answered"], seen["unanswered"]) == (6, 5, 1)
    assert seen["finish_reasons"] == {"stop": 3, "length": 2} and seen["flags"] == {"truncated": 2}
    assert seen["tries_under_this_lot"]["error"]["n"] == 1
    assert "500" in seen["commonest_errors"][0]["error"]

    page = reading.answers(conn, lot_id, limit=2)
    assert page["matching"] == 6 and [a["item_key"] for a in page["answers"]] == [
        "noun-0",
        "noun-1",
    ]
    assert "more characters; full=true" in page["answers"][1]["text"]
    assert len(reading.answers(conn, lot_id, limit=2, full=True)["answers"][1]["text"]) == 5000
    assert reading.answers(conn, lot_id, unanswered=True)["matching"] == 1
    assert reading.answers(conn, lot_id, flag="truncated")["matching"] == 2
    assert reading.answers(conn, lot_id, contains="RATING: 7")["matching"] == 1
    flagged = reading.answers(conn, lot_id, flag="truncated")["answers"][0]
    assert flagged["reasoning_chars"] == 30 and "reasoning" not in flagged
    assert reading.answers(conn, lot_id, flag="truncated", reasoning=True)["answers"][0][
        "reasoning"
    ]
    picks = [a["item_key"] for a in reading.answers(conn, lot_id, sample=True)["answers"]]
    assert sorted(picks) == [f"noun-{i}" for i in range(6)] and picks != sorted(picks)
    assert picks == [a["item_key"] for a in reading.answers(conn, lot_id, sample=True)["answers"]]

    assert reading.lot(conn, lot_id)["runs"][0]["state"] == "finished"
    spent = reading.spend(conn, "trial")
    assert spent["total_usd"] == "0.000100" and spent["by_provider_and_source"][0]["tries"] == 5
    found = reading.orders(conn, "trial", contains="RATING")
    assert found["total"] == 1 and found["orders"][0]["lot_ids"] == [lot_id]


def test_repeats_show_how_often_the_same_request_got_different_answers(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 4)
    approve(conn, world, [lot_id], concurrency=1)
    with Hostile("ok", good=provider_good) as server:
        go(server, lot_id)
    assert reading.repeats(conn, lot_id)["answered_more_than_once"] == 0
    # The old harness kept every paid call, so imported requests can have several answers.
    conn.execute(
        "INSERT INTO response (request_id, run_id, status, response_text) SELECT request_id, "
        "run_id, 'ok', CASE WHEN id % 2 = 0 THEN 'Rating: 3' ELSE response_text END "
        "FROM response"
    )
    conn.commit()
    again = reading.repeats(conn, lot_id)
    assert (again["answered_more_than_once"], again["with_differing_answers"]) == (4, 2)
    assert again["share_differing"] == 0.5
    assert sorted(again["examples"][0]["answers"]) == ["Rating: 3", "Rating: 7"]


def test_reading_is_scoped_to_the_tokens_project(conn, world):  # noqa: F811
    from belt import submit

    lot_id = lot_of(conn, 2)
    submit.create_project(conn, "elsewhere")
    http = TestClient(app)
    mine = {"Authorization": "Bearer " + clients.add(conn, "reader", False, "trial")}
    theirs = {"Authorization": "Bearer " + clients.add(conn, "outsider", False, "elsewhere")}
    for path in (f"/lots/{lot_id}", f"/lots/{lot_id}/stats", f"/lots/{lot_id}/answers",
                 f"/lots/{lot_id}/repeats", "/projects/trial/orders", "/projects/trial/spend"):  # fmt: skip
        assert http.get(path).status_code == 401
        assert http.get(path, headers=theirs).status_code == 403
        assert http.get(path, headers=mine).status_code == 200, path
    assert http.get("/lots/999999/stats", headers=mine).status_code == 404
    assert http.get(f"/lots/{lot_id}/answers?limit=100000", headers=mine).status_code == 200
