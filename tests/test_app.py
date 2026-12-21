from fastapi.testclient import TestClient

from belt.app import app

client = TestClient(app)


def test_healthz() -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_reports_version() -> None:
    body = client.get("/").json()
    assert body["service"] == "belt"
    assert body["version"]


def test_taps_are_refused_without_the_bot_token(monkeypatch) -> None:
    body = {"caller": "belt", "request_id": "x", "hash_prefix": "0" * 12, "action": "approve",
            "user_id": "1", "tapped_at": "2026-12-18T12:00:00Z"}  # fmt: skip
    monkeypatch.delenv("BELT_TAP_TOKEN", raising=False)
    assert client.post("/approvals/taps", json=body).status_code == 503
    monkeypatch.setenv("BELT_TAP_TOKEN", "secret")
    assert client.post("/approvals/taps", json=body).status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/approvals/taps", json=body, headers=wrong).status_code == 401
