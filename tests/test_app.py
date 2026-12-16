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
