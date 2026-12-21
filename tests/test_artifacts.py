"""Artifact manifests. Need Postgres."""

import pytest

from belt import artifacts
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_linkers import repo  # noqa: F401

SHA = "ab" * 32


def manifest(conn, **file):  # noqa: F811
    hashes = [r[0] for r in conn.execute(
        'SELECT q.request_hash FROM request q JOIN lot_item li ON li.request_id = q.id '
        'JOIN lot l ON l.id = li.lot_id JOIN "order" o ON o.id = l.order_id '
        "WHERE o.slug = 'exp1-gen-m1' ORDER BY q.id")]  # fmt: skip
    rows = [{"row": i, "request_hash": h} for i, h in enumerate(hashes)]
    return {"location": {"uri": "hf://datasets/me/acts", "checkable": True},
            "produced_by": {"code_commit": "abc"},
            "files": [{"path": "h.safetensors", "sha256": SHA, "bytes": 10,
                       "format": "safetensors", "capture": "prompt_only", "rows": rows, **file}]}  # fmt: skip


def test_a_manifest_links_rows_to_requests_and_takes_their_setup(conn, repo):  # noqa: F811
    m = manifest(conn)
    m["files"][0]["rows"].append({"row": 9, "request_hash": "0" * 64})
    stats = artifacts.ingest(conn, "study", m)
    assert stats["artifacts_new"] == 1 and stats["rows_linked"] == 2
    assert stats["rows_naming_an_unknown_request"] == 1
    setup, uri, checkable = conn.execute(
        "SELECT s.route_model_id, l.uri, l.checkable FROM artifact a JOIN setup s "
        "ON s.id = a.setup_id JOIN artifact_location l ON l.artifact_id = a.id"
    ).fetchone()
    assert (setup, uri, checkable) == ("lab/Subject-1", "hf://datasets/me/acts/h.safetensors", True)
    assert conn.execute("SELECT selector, capture FROM artifact_link ORDER BY id").fetchall() == [
        ({"row": 0}, "prompt_only"), ({"row": 1}, "prompt_only"),
    ]  # fmt: skip


def test_the_same_file_seen_again_gains_a_location_not_a_copy(conn, repo):  # noqa: F811
    artifacts.ingest(conn, "study", manifest(conn))
    moved = manifest(conn)
    moved["location"] = {"uri": "file://external-drive/acts"}
    stats = artifacts.ingest(conn, "study", moved)
    assert stats["artifacts_already_known"] == 1 and stats["rows_linked"] == 0
    assert count(conn, "SELECT count(*) FROM artifact") == 1
    assert count(conn, "SELECT count(*) FROM artifact_link") == 2
    assert conn.execute("SELECT checkable FROM artifact_location ORDER BY id").fetchall() == [
        (True,), (False,)]  # fmt: skip


def test_bad_manifests_are_refused(conn, repo):  # noqa: F811
    with pytest.raises(artifacts.BadManifest, match="sha256"):
        artifacts.ingest(conn, "study", manifest(conn, sha256="nope"))
    with pytest.raises(artifacts.BadManifest, match="capture must be"):
        artifacts.ingest(conn, "study", manifest(conn, capture="later"))
    with pytest.raises(artifacts.BadManifest, match="about requests, not responses"):
        artifacts.ingest(conn, "study", manifest(conn, rows=[{"row": 0, "response_id": 1}]))


def test_output_token_captures_attach_to_a_response_with_a_token_range(conn, repo):  # noqa: F811
    response_id = conn.execute("SELECT min(id) FROM response").fetchone()[0]
    m = manifest(conn, capture="replay",
                 rows=[{"row": 0, "response_id": response_id, "tokens": [0, 12]}])  # fmt: skip
    assert artifacts.ingest(conn, "study", m)["rows_linked"] == 1
    assert conn.execute("SELECT response_id, selector, capture FROM artifact_link").fetchone() == (
        response_id, {"row": 0, "tokens": [0, 12]}, "replay")  # fmt: skip
