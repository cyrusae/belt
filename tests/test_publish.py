"""Sending a lot to a Hugging Face dataset: only on purpose, and never the private parts."""

import gzip
import json
import shutil

import pytest

from belt import captures, publish
from belt.app import app
from tests.hostile import Hostile
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import world  # noqa: F401
from tests.test_vllm import LP, approve, capture_lot, capturing, go, register


class FakeHub:
    """Stands in for Hugging Face: keeps what it is given."""

    def __init__(self, keep):
        self.keep, self.created, self.uploads = keep, [], []

    def create_repo(self, repo, **kw):
        self.created.append((repo, kw))

    def upload_folder(self, **kw):
        shutil.copytree(kw["folder_path"], self.keep / kw["repo_id"].replace("/", "__"))
        self.uploads.append(kw)
        return type("Commit", (), {"oid": "abc123def4567890", "commit_url": "https://hf.example/c/abc"})()


@pytest.fixture
def lots(conn, world, monkeypatch, tmp_path):  # noqa: F811
    """One lot with captures in files, one with captures in the database."""
    monkeypatch.setenv("BELT_CAPTURE_DIR", str(tmp_path / "captures"))
    in_files, in_db = capture_lot(conn, "files-lot", n=2), capture_lot(conn, "db-lot", n=2, top=2)
    approve(conn, world, [{"lot_id": in_files, "store_captures": "files"}, {"lot_id": in_db}])
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        assert go(in_files, world)["ok"] == 2
        assert go(in_db, world)["ok"] == 2
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(publish, "_api", lambda: hub)
    return in_files, in_db, hub


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_saying_what_would_go_sends_nothing(conn, lots, capsys):  # noqa: F811
    in_files, _, hub = lots
    assert publish.main(["trial", "--lot", str(in_files), "--to", "someone/study"]) == 0
    said = capsys.readouterr().out
    assert "Would send" in said and "private dataset someone/study" in said
    assert f"lot-{in_files}/items.jsonl.gz" in said and "Nothing was sent" in said
    assert not hub.created and not hub.uploads
    assert count(conn, "SELECT count(*) FROM publication") == 0


def test_a_lot_is_sent_whole_private_and_without_what_is_personal(conn, lots, tmp_path):  # noqa: F811
    in_files, in_db, hub = lots
    done = publish.publish(conn, "trial", [in_files, in_db], "someone/study", by="cyrus")
    assert hub.created == [("someone/study", {"repo_type": "dataset", "private": True,
                                              "exist_ok": True})]  # fmt: skip
    assert hub.uploads[0]["repo_type"] == "dataset" and "lots" in hub.uploads[0]["commit_message"]
    sent = tmp_path / "hub" / "someone__study"
    info = json.loads((sent / f"lot-{in_files}" / "lot.json").read_text())
    assert info["order"] == "files-lot" and info["setup"]["api_provider"] == "runpod_vllm"
    assert info["setup"]["backend"] == "vllm 0.31.0" and info["items_answered"] == 2
    items = read(sent / f"lot-{in_files}" / "items.jsonl.gz")
    assert items[0]["messages"] == [{"role": "user", "content": "Describe 0."}]
    assert items[0]["response"]["text"] and items[0]["response"]["cost_usd"] == 0
    # Captures from files and from the database arrive in the same shape.
    from_files = [r for p in sorted((sent / f"lot-{in_files}" / "captures").iterdir())
                  for r in read(p)]  # fmt: skip
    from_db = read(sent / f"lot-{in_db}" / "captures" / "from-database.jsonl.gz")
    assert len(from_files) == 2 and len(from_db) == 2
    assert captures.expand(from_files[0]["logprobs"]) == LP
    assert captures.expand(from_db[0]["logprobs"]) == LP and from_db[0]["token_ids"]
    assert from_files[0]["response_id"] == items[0]["response"]["response_id"]
    card = (sent / "README.md").read_text()
    assert "Reading the log probabilities" in card and f"lot-{min(in_files, in_db)}" in card
    # Nothing personal, and no key.
    everything = b"".join(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
                          for p in sent.rglob("*") if p.is_file())  # fmt: skip
    # (The approver in these tests is "cyrus"; the card's link to belt's repo is the one
    # place that word may appear.)
    assert everything.count(b"cyrus") == everything.count(b"github.com/cyrusae/belt")
    for private in (b"approver", b"key_tag", b"pod-key", b"channel_id", b"requester"):
        assert private not in everything
    # belt keeps what left, where it went and who sent it.
    row = conn.execute("SELECT destination, lot_ids, public, revision, published_by, files "
                       "FROM publication").fetchone()  # fmt: skip
    assert row[:5] == ("hf://datasets/someone/study", sorted([in_files, in_db]), False,
                       "abc123def4567890", "cyrus")  # fmt: skip
    assert {f["path"] for f in row[5]} == {f["path"] for f in done["files"]}
    assert all(len(f["sha256"]) == 64 for f in row[5])


def test_what_cannot_be_sent_whole_is_not_sent(conn, lots, monkeypatch, tmp_path):  # noqa: F811
    in_files, in_db, hub = lots
    for args, why in (
        (("trial", [], "someone/study"), "at least one lot"),
        (("trial", [999], "someone/study"), "not in this project"),
        (("nowhere", [in_db], "someone/study"), "no project"),
        (("trial", [in_db], "just-a-name"), "as owner/name"),
    ):
        with pytest.raises(publish.NotPublishable, match=why):
            publish.publish(conn, *args)
    # A capture file that is gone, with no copy, stops the whole thing.
    for part in (tmp_path / "captures").rglob("part-*.jsonl.gz"):
        part.unlink()
    with pytest.raises(publish.NotPublishable, match="has no usable copy"):
        publish.publish(conn, "trial", [in_files], "someone/study")
    assert not hub.uploads and count(conn, "SELECT count(*) FROM publication") == 0
    assert publish.main(["trial", "--lot", "999", "--to", "someone/study", "--yes"]) == 1
    # Public only when asked, in so many words.
    publish.publish(conn, "trial", [in_db], "someone/open", public=True)
    assert hub.created[-1][1]["private"] is False
    # No route and no agent tool publishes.
    from belt import mcp_server

    assert not [p for p in app.openapi()["paths"] if "publi" in p.lower()]
    assert not [name for name in dir(mcp_server) if "publi" in name.lower()]
